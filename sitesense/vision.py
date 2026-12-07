"""Photo inspection: concrete crack detection served with ONNX Runtime (no PyTorch at serving time).

Pipeline for one uploaded photo:
  validate (size, format, pixel bomb) -> fix EXIF rotation -> RGB
  -> tiles             (a phone photo is ~4000 px; the model was trained on ~227 px close-ups,
                        so a crack would vanish if we just shrank the whole photo)
  -> crack probability = max over tiles, plus which tiles fired (coarse localisation)
  -> familiarity       = median out-of-distribution distance over tiles
  -> routing: confident & familiar -> auto; uncertain or unfamiliar -> human review

`preprocess` is the single source of truth for pixels -> tensor. Training evaluation
(sitesense/vision_train.py) calls this same function, so train/serve skew is impossible
for the evaluation path.
"""
from __future__ import annotations

import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

INPUT_SIZE = 224
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)   # ImageNet stats (pretrained backbone)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# Upload guardrails
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PIXELS = 50_000_000            # refuse decompression bombs before decoding
MIN_SIDE = 64
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP"}

# Tiling: resize so the long side is at most TILE_LONG_SIDE, then cut INPUT_SIZE tiles
TILE_LONG_SIDE = 896               # -> at most 4 x 4 = 16 tiles
TILE_MIN_SIDE = 2 * INPUT_SIZE     # images smaller than this are scored as one tile


class PhotoRejected(ValueError):
    """The upload is not an image we are willing to score."""


def load_image(data: bytes) -> Image.Image:
    """Decode an upload safely. Raises PhotoRejected with a user-facing reason."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise PhotoRejected(f"File too large ({len(data) / 1e6:.1f} MB > {MAX_UPLOAD_BYTES / 1e6:.0f} MB)")
    try:
        probe = Image.open(io.BytesIO(data))
        fmt, (w, h) = probe.format, probe.size
        if w * h > MAX_PIXELS:
            raise PhotoRejected(f"Image has too many pixels ({w}x{h})")
        probe.verify()                          # structural check without full decode
        img = Image.open(io.BytesIO(data))      # verify() invalidates the object; reopen
        img.load()
    except PhotoRejected:
        raise
    except Exception as e:                      # PIL raises many types for corrupt / non-image data
        raise PhotoRejected("Not a readable image") from e
    if fmt not in ALLOWED_FORMATS:
        raise PhotoRejected(f"Unsupported format {fmt}; use JPEG, PNG or WEBP")
    if min(w, h) < MIN_SIDE:
        raise PhotoRejected(f"Image too small ({w}x{h}); minimum side is {MIN_SIDE} px")
    img = ImageOps.exif_transpose(img)          # phones store rotation in EXIF
    return img.convert("RGB")                   # drops alpha and all metadata (incl. GPS)


def preprocess(img: Image.Image) -> np.ndarray:
    """PIL RGB image -> float32 CHW tensor, resized to INPUT_SIZE and ImageNet-normalised."""
    img = img.convert("RGB").resize((INPUT_SIZE, INPUT_SIZE), Image.BILINEAR)
    x = np.asarray(img, dtype=np.float32) / 255.0
    x = (x - MEAN) / STD
    return x.transpose(2, 0, 1)


def make_tiles(img: Image.Image) -> list[tuple[tuple[int, int, int, int], Image.Image]]:
    """Cut a large photo into a grid of tiles near the training scale. Boxes are in original pixels."""
    w, h = img.size
    if max(w, h) < TILE_MIN_SIDE:
        return [((0, 0, w, h), img)]
    scale = min(1.0, TILE_LONG_SIDE / max(w, h))
    rw, rh = max(INPUT_SIZE, round(w * scale)), max(INPUT_SIZE, round(h * scale))
    small = img.resize((rw, rh), Image.BILINEAR)
    nx, ny = max(1, round(rw / INPUT_SIZE)), max(1, round(rh / INPUT_SIZE))
    tiles = []
    for j in range(ny):
        for i in range(nx):
            x0, y0 = i * rw // nx, j * rh // ny
            x1, y1 = (i + 1) * rw // nx, (j + 1) * rh // ny
            box = tuple(round(v / scale) for v in (x0, y0, x1, y1))
            tiles.append((box, small.crop((x0, y0, x1, y1))))
    return tiles


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


@dataclass
class VisionConfig:
    crack_threshold: float        # tuned on validation for crack recall
    confident_threshold: float    # at or above: confident crack (tuned for precision)
    clear_threshold: float        # below: confident no-crack
    ood_threshold: float          # Mahalanobis distance above which a photo is "unfamiliar"
    model_name: str
    version: str
    trained_at: str


class CrackDetector:
    """Loads the ONNX model + out-of-distribution statistics produced by vision_train.py."""

    def __init__(self, model_dir: Path):
        import onnxruntime as ort

        meta = json.loads((model_dir / "vision_meta.json").read_text())
        self.cfg = VisionConfig(**meta["config"])
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2               # leave cores for the other API workers
        self.session = ort.InferenceSession(str(model_dir / "crack_detector.onnx"), opts,
                                            providers=["CPUExecutionProvider"])
        ood = np.load(model_dir / "ood_stats.npz")
        self.ood_mean, self.ood_precision = ood["mean"], ood["precision"]

    def _run(self, batch: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        logit, features = self.session.run(["logit", "features"], {"image": batch.astype(np.float32)})
        return sigmoid(logit.reshape(-1)), features

    def ood_distance(self, features: np.ndarray) -> np.ndarray:
        d = features - self.ood_mean
        return np.sqrt(np.einsum("ij,jk,ik->i", d, self.ood_precision, d))

    def predict_image(self, img: Image.Image) -> dict:
        t = time.perf_counter()
        tiles = make_tiles(img)
        tiled = len(tiles) > 1
        tile_p, feats = self._run(np.stack([preprocess(tile) for _, tile in tiles]))
        # Familiarity is judged per tile (at training scale): a shrunken whole photo always looks unfamiliar.
        dist = float(np.median(self.ood_distance(feats)))
        p = float(tile_p.max())
        c = self.cfg

        reasons = []
        if dist > c.ood_threshold:
            reasons.append("Photo looks unlike the concrete surfaces the model was trained on")
        if c.clear_threshold <= p < c.confident_threshold:
            reasons.append(f"Uncertain ({p:.0%} crack probability)")
        crack = p >= c.crack_threshold
        return {
            "crack_detected": crack,
            "crack_probability": round(p, 4),
            "confidence": "high" if (p >= c.confident_threshold or p < c.clear_threshold) else "low",
            "suggested_category": "Structural" if crack else None,
            "route": "human_review" if reasons else "auto_assign",
            "route_reasons": reasons,
            "ood_distance": round(dist, 2),
            "tiles": [{"box": list(box), "crack_probability": round(float(q), 4)}
                      for (box, _), q in zip(tiles, tile_p)] if tiled else [],
            "image_size": list(img.size),
            "model": c.model_name,
            "model_version": c.version,
            "inference_ms": round((time.perf_counter() - t) * 1000, 2),
        }

    def predict_bytes(self, data: bytes) -> dict:
        return self.predict_image(load_image(data))
