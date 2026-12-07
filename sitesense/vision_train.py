"""Train, select, evaluate and export the photo crack detector.

    pip install -r requirements-vision.txt
    python data/download_vision_data.py
    python -m sitesense.vision_train                 # ~25 min on a 4-core laptop CPU
    python -m sitesense.vision_train --skip-train    # re-evaluate / re-export cached checkpoints

Candidates (both start from an ImageNet-pretrained MobileNetV3-Small):
  linear_probe  frozen backbone, logistic-regression head on the pooled 576-d features
  finetune      all layers fine-tuned with augmentation that mimics phone photos

Selection uses validation only. Every reported test number is measured on the exported ONNX
model through the same serving code the API uses (sitesense.vision.CrackDetector).

Produces in artifacts/vision/: crack_detector.onnx, ood_stats.npz, vision_meta.json,
vision_metrics.json, VISION_MODEL_CARD.md
"""
from __future__ import annotations

import argparse
import io
import json
import random
import time
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageEnhance, ImageFilter
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from . import __version__
from .config import (RANDOM_STATE, VISION_ARTIFACT_DIR, VISION_CLEAR_TARGET_RECALL, VISION_CONFIDENT_PRECISION,
                     VISION_CRACK_TARGET_RECALL, VISION_DATA_DIR, VISION_OOD_PERCENTILE)
from .triage import expected_calibration_error
from .vision import INPUT_SIZE, CrackDetector, preprocess

CACHE = VISION_DATA_DIR / "runs"
BACKBONE = "mobilenet_v3_small"


def log(msg: str) -> None:
    print(f"[vision] {msg}", flush=True)


def seed_everything(seed: int = RANDOM_STATE) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------- data
def load_split(name: str) -> list[tuple[bytes, int]]:
    """Read JPEG bytes straight from the zip: label 1 = Positive (crack)."""
    with zipfile.ZipFile(VISION_DATA_DIR / f"{name}.zip") as z:
        return [(z.read(n), int("/Positive/" in n)) for n in sorted(z.namelist()) if n.endswith(".jpg")]


def load_shift() -> list[tuple[Image.Image, int]]:
    """Domain-shift set: different source; label = crack mask is non-empty."""
    out = []
    for img_path in sorted((VISION_DATA_DIR / "shift" / "images").glob("*.jpg")):
        mask = np.asarray(Image.open(VISION_DATA_DIR / "shift" / "masks" / (img_path.stem + ".png")))
        out.append((Image.open(img_path).convert("RGB"), int(mask.max() > 0)))
    return out


def decode(b: bytes) -> Image.Image:
    return Image.open(io.BytesIO(b)).convert("RGB")


# Augmentation that mimics phone photos of site surfaces: any orientation, framing, lighting, focus
TRAIN_AUG = T.Compose([
    T.RandomResizedCrop(INPUT_SIZE, scale=(0.5, 1.0), ratio=(0.8, 1.25)),
    T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
    T.RandomApply([T.RandomRotation((90, 90))], p=0.5),
    T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.3, hue=0.03),
    T.RandomGrayscale(p=0.1),
    T.RandomApply([T.GaussianBlur(5, sigma=(0.1, 1.5))], p=0.2),
])


class Patches(Dataset):
    def __init__(self, items: list[tuple[bytes, int]], train: bool):
        self.items, self.train = items, train

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i):
        b, y = self.items[i]
        img = decode(b)
        if self.train:
            img = TRAIN_AUG(img)
        return torch.from_numpy(preprocess(img)), torch.tensor(y, dtype=torch.float32)


# ---------------------------------------------------------------- model
class CrackNet(nn.Module):
    """MobileNetV3-Small trunk -> pooled 576-d features -> 1 logit. Exports both outputs."""

    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = torchvision.models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        base = torchvision.models.mobilenet_v3_small(weights=weights)
        self.features, self.pool = base.features, base.avgpool
        self.head = nn.Sequential(nn.Dropout(0.2), nn.Linear(576, 1))

    def embed(self, x):
        return torch.flatten(self.pool(self.features(x)), 1)

    def forward(self, x):
        f = self.embed(x)
        return self.head(f).squeeze(1), f


@torch.no_grad()
def run_model(model: CrackNet, loader) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    probs, feats, ys = [], [], []
    for x, y in loader:
        logit, f = model(x)
        probs.append(torch.sigmoid(logit).numpy()), feats.append(f.numpy()), ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(feats), np.concatenate(ys).astype(int)


@torch.no_grad()
def torch_probs(model: CrackNet, images: list[Image.Image], bs: int = 128) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(images), bs):
        x = torch.from_numpy(np.stack([preprocess(im) for im in images[i:i + bs]]))
        out.append(torch.sigmoid(model(x)[0]).numpy())
    return np.concatenate(out)


def train_linear_probe(train_items, val_loader, n_train: int) -> tuple[CrackNet, dict]:
    """Baseline: frozen ImageNet features + logistic regression, copied into the torch head."""
    t = time.time()
    rng = random.Random(RANDOM_STATE)
    subset = rng.sample(train_items, n_train)
    model = CrackNet()
    loader = DataLoader(Patches(subset, train=False), batch_size=128, num_workers=3)
    _, f_tr, y_tr = run_model(model, loader)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(f_tr, y_tr)
    with torch.no_grad():
        model.head[1].weight.copy_(torch.from_numpy(lr.coef_.astype(np.float32)))
        model.head[1].bias.copy_(torch.from_numpy(lr.intercept_.astype(np.float32)))
    p_val, _, y_val = run_model(model, val_loader)
    log(f"linear_probe: {n_train} train images, {time.time() - t:.0f}s")
    return model, {"train_images": n_train, "train_seconds": round(time.time() - t), **score(y_val, p_val)}


def train_finetune(train_items, val_loader, epochs: int) -> tuple[CrackNet, dict]:
    t = time.time()
    model = CrackNet()
    loader = DataLoader(Patches(train_items, train=True), batch_size=64, shuffle=True, num_workers=3,
                        drop_last=True, persistent_workers=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=epochs * len(loader), pct_start=0.1)
    loss_fn = nn.BCEWithLogitsLoss()
    history = []
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for step, (x, y) in enumerate(loader, 1):
            logit, _ = model(x)
            loss = loss_fn(logit, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            running += loss.item()
            if step % 75 == 0:
                log(f"finetune epoch {epoch + 1}/{epochs} step {step}/{len(loader)} loss {running / step:.4f}")
        p_val, _, y_val = run_model(model, val_loader)
        history.append({"epoch": epoch + 1, "train_loss": round(running / len(loader), 4), **score(y_val, p_val)})
        log(f"finetune epoch {epoch + 1}: {history[-1]}")
    return model, {"train_images": len(train_items), "epochs": epochs, "train_seconds": round(time.time() - t),
                   "history": history, **{k: v for k, v in history[-1].items() if k not in ("epoch", "train_loss")}}


# ---------------------------------------------------------------- metrics & thresholds
def score(y: np.ndarray, p: np.ndarray, t: float = 0.5) -> dict:
    pred = (p >= t).astype(int)
    out = {"auc": round(float(roc_auc_score(y, p)), 5) if len(set(y)) > 1 else None,
           "accuracy": round(float((pred == y).mean()), 4),
           "precision": round(float(precision_score(y, pred, zero_division=0)), 4),
           "recall": round(float(recall_score(y, pred, zero_division=0)), 4),
           "f1": round(float(f1_score(y, pred, zero_division=0)), 4),
           "n": int(len(y))}
    return out


def threshold_for_recall(y, p, target: float) -> float:
    """Highest threshold whose recall still meets the target (keeps precision as high as possible)."""
    pos = np.sort(p[y == 1])
    k = int(np.floor((1 - target) * len(pos)))          # positives we may miss
    return float(pos[k]) if len(pos) else 0.5


def threshold_for_precision(y, p, target: float, floor: float) -> float:
    """Lowest threshold >= floor whose precision meets the target."""
    for t in np.unique(np.concatenate([[floor], p[p >= floor]])):
        pred = p >= t
        if pred.sum() and y[pred].mean() >= target:
            return float(t)
    return 1.0


def evaluate_detector(det: CrackDetector, images: list[Image.Image], y: np.ndarray) -> dict:
    res = [det.predict_image(img) for img in images]
    p = np.array([r["crack_probability"] for r in res])
    auto = np.array([r["route"] == "auto_assign" for r in res])
    pred = np.array([r["crack_detected"] for r in res]).astype(int)
    out = score(y, p, det.cfg.crack_threshold)
    out["ece"] = round(float(expected_calibration_error(np.stack([1 - p, p], 1), y)), 4)
    out["ood_flag_rate"] = round(float(np.mean([r["ood_distance"] > det.cfg.ood_threshold for r in res])), 4)
    out["auto_assign_rate"] = round(float(auto.mean()), 4)
    out["auto_assign_accuracy"] = round(float((pred[auto] == y[auto]).mean()), 4) if auto.any() else None
    out["missed_cracks_auto_cleared"] = int(((pred == 0) & (y == 1) & auto).sum())
    out["positives"] = int(y.sum())
    out["mean_inference_ms"] = round(float(np.mean([r["inference_ms"] for r in res])), 2)
    return out


PERTURBATIONS = {
    "clean": lambda im: im,
    "blur": lambda im: im.filter(ImageFilter.GaussianBlur(2)),
    "jpeg_q15": lambda im: Image.open(_jpeg(im, 15)).convert("RGB"),
    "dark_0.5": lambda im: ImageEnhance.Brightness(im).enhance(0.5),
    "bright_1.6": lambda im: ImageEnhance.Brightness(im).enhance(1.6),
    "low_res_x0.33": lambda im: im.resize((im.width // 3, im.height // 3)).resize(im.size),
    "rotate_45": lambda im: im.rotate(45, resample=Image.BILINEAR, fillcolor=tuple(np.asarray(im).reshape(-1, 3).mean(0).astype(int))),
    "noise": lambda im: Image.fromarray(np.clip(np.asarray(im, np.float32) + np.random.default_rng(0).normal(0, 20, (im.height, im.width, 3)), 0, 255).astype(np.uint8)),
}


def _jpeg(im: Image.Image, q: int) -> io.BytesIO:
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    b.seek(0)
    return b


def make_mosaics(items, n: int, grid: int = 4, rng_seed: int = RANDOM_STATE):
    """Simulate a wide site photo: grid x grid clean patches, with ONE crack patch in positive mosaics."""
    rng = random.Random(rng_seed)
    neg = [b for b, y in items if y == 0]
    pos = [b for b, y in items if y == 1]
    images, labels = [], []
    for k in range(n):
        label = k % 2
        cells = [decode(b) for b in rng.sample(neg, grid * grid)]
        if label:
            cells[rng.randrange(grid * grid)] = decode(rng.choice(pos))
        s = cells[0].width
        m = Image.new("RGB", (s * grid, s * grid))
        for i, c in enumerate(cells):
            m.paste(c.resize((s, s)), ((i % grid) * s, (i // grid) * s))
        images.append(m)
        labels.append(label)
    return images, np.array(labels)


def recalibration_experiment(p: np.ndarray, y: np.ndarray, current_t: float, k: int = 50, repeats: int = 50) -> dict:
    """New site, same model: label k photos from it, re-tune only the threshold, test on the rest.

    Threshold = lowest crack score among the labelled sample's cracks (recall 100% on the sample),
    i.e. the 99%-recall rule with fewer than 100 positives.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    rec, prec = [], []
    for _ in range(repeats):
        idx = rng.permutation(len(y))
        cal, rest = idx[:k], idx[k:]
        t = float(p[cal][y[cal] == 1].min())
        s = score(y[rest], p[rest], t)
        rec.append(s["recall"])
        prec.append(s["precision"])
    before = score(y, p, current_t)
    return {"labelled_photos": k, "repeats": repeats,
            "before": {"recall": before["recall"], "precision": before["precision"]},
            "after_mean": {"recall": round(float(np.mean(rec)), 4), "precision": round(float(np.mean(prec)), 4)},
            "after_worst_recall": round(float(np.min(rec)), 4)}


def synthetic_off_domain(n: int = 40) -> list[Image.Image]:
    """Inputs that are clearly not concrete: flat colours, gradients, noise, a text 'screenshot'."""
    rng = np.random.default_rng(RANDOM_STATE)
    out = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            arr = np.full((300, 300, 3), rng.integers(0, 255, 3), np.uint8)
        elif kind == 1:
            g = np.linspace(0, 255, 300)
            arr = np.stack([np.tile(g, (300, 1)), np.tile(g[:, None], (1, 300)), np.full((300, 300), rng.integers(0, 255))], -1).astype(np.uint8)
        elif kind == 2:
            arr = rng.integers(0, 255, (300, 300, 3)).astype(np.uint8)
        else:
            from PIL import ImageDraw
            im = Image.new("RGB", (300, 300), "white")
            d = ImageDraw.Draw(im)
            for row in range(12):
                d.text((10, 10 + row * 24), "Site diary entry %d - concrete pour level %d" % (i, row), fill="black")
            out.append(im)
            continue
        out.append(Image.fromarray(arr))
    return out


# ---------------------------------------------------------------- export
def export_onnx(model: CrackNet, path: Path) -> None:
    model.eval()
    dummy = torch.from_numpy(np.stack([preprocess(Image.new("RGB", (INPUT_SIZE, INPUT_SIZE)))] * 2))
    torch.onnx.export(model, dummy, str(path), input_names=["image"], output_names=["logit", "features"],
                      dynamic_axes={"image": {0: "batch"}, "logit": {0: "batch"}, "features": {0: "batch"}},
                      opset_version=17, dynamo=False)


def benchmark(det: CrackDetector, img: Image.Image, n: int = 50) -> dict:
    for _ in range(5):
        det.predict_image(img)
    ms = []
    for _ in range(n):
        t = time.perf_counter()
        det.predict_image(img)
        ms.append((time.perf_counter() - t) * 1000)
    return {"p50_ms": round(float(np.percentile(ms, 50)), 2), "p95_ms": round(float(np.percentile(ms, 95)), 2)}


# ---------------------------------------------------------------- main
def main(argv=None) -> dict:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--probe-images", type=int, default=8000)
    ap.add_argument("--skip-train", action="store_true", help="reuse checkpoints in data/vision/runs")
    args = ap.parse_args(argv)
    seed_everything()
    torch.set_num_threads(4)
    t0 = time.time()
    CACHE.mkdir(parents=True, exist_ok=True)
    VISION_ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    train_items, val_items, test_items = load_split("train"), load_split("validation"), load_split("test")
    log(f"train={len(train_items)} val={len(val_items)} test={len(test_items)}")
    val_loader = DataLoader(Patches(val_items, train=False), batch_size=128, num_workers=3)

    # 1. Candidates, selected on validation
    candidates = {}
    for name in ("linear_probe", "finetune"):
        ckpt = CACHE / f"{name}.pt"
        if args.skip_train and ckpt.exists():
            saved = torch.load(ckpt, weights_only=False)
            model = CrackNet(pretrained=False)
            model.load_state_dict(saved["state"])
            candidates[name] = (model, saved["val"])
            continue
        if name == "linear_probe":
            model, val = train_linear_probe(train_items, val_loader, args.probe_images)
        else:
            model, val = train_finetune(train_items, val_loader, args.epochs)
        torch.save({"state": model.state_dict(), "val": val}, ckpt)
        candidates[name] = (model, val)
    # Clean validation is near-saturated on this dataset, so it cannot separate candidates. Select on
    # validation images under the phone-photo corruptions instead (still validation data only).
    sel_rng = np.random.default_rng(RANDOM_STATE + 1)
    sel_idx = sel_rng.choice(len(val_items), min(1000, len(val_items)), replace=False)
    sel_imgs = [decode(val_items[i][0]) for i in sel_idx]
    sel_y = np.array([val_items[i][1] for i in sel_idx])
    for name, (m, val) in candidates.items():
        per = {k: score(sel_y, torch_probs(m, [fn(im) for im in sel_imgs]))
               for k, fn in PERTURBATIONS.items() if k != "clean"}
        val["corrupted"] = {k: {"auc": v["auc"], "f1": v["f1"], "recall": v["recall"]} for k, v in per.items()}
        val["corrupted_mean_f1"] = round(float(np.mean([v["f1"] for v in per.values()])), 4)
        val["corrupted_mean_auc"] = round(float(np.mean([v["auc"] for v in per.values()])), 5)
        log(f"VAL {name}: clean auc={val['auc']} f1={val['f1']} | corrupted mean auc={val['corrupted_mean_auc']} "
            f"f1={val['corrupted_mean_f1']}")
    best = max(candidates, key=lambda k: (candidates[k][1]["corrupted_mean_f1"], candidates[k][1]["corrupted_mean_auc"]))
    model = candidates[best][0]
    log(f"selected: {best}")

    # 2. Thresholds and OOD reference, from validation (never test)
    p_val, f_val, y_val = run_model(model, val_loader)
    crack_t = threshold_for_recall(y_val, p_val, VISION_CRACK_TARGET_RECALL)
    clear_t = min(crack_t, threshold_for_recall(y_val, p_val, VISION_CLEAR_TARGET_RECALL))
    confident_t = max(crack_t, threshold_for_precision(y_val, p_val, VISION_CONFIDENT_PRECISION, crack_t))
    probe_rng = random.Random(RANDOM_STATE)
    ref_items = probe_rng.sample(train_items, min(6000, len(train_items)))
    _, f_ref, _ = run_model(model, DataLoader(Patches(ref_items, train=False), batch_size=128, num_workers=3))
    lw = LedoitWolf().fit(f_ref)
    mean, precision = lw.location_.astype(np.float32), lw.precision_.astype(np.float32)
    d_val = np.sqrt(np.einsum("ij,jk,ik->i", f_val - mean, precision, f_val - mean))
    ood_t = float(np.percentile(d_val, VISION_OOD_PERCENTILE))
    log(f"thresholds: clear={clear_t:.4f} crack={crack_t:.4f} confident={confident_t:.4f} ood={ood_t:.2f}")

    # 3. Export and load through the serving code
    onnx_path = VISION_ARTIFACT_DIR / "crack_detector.onnx"
    export_onnx(model, onnx_path)
    np.savez_compressed(VISION_ARTIFACT_DIR / "ood_stats.npz", mean=mean, precision=precision)
    trained_at = datetime.now(timezone.utc).isoformat()
    meta = {"config": {"crack_threshold": round(crack_t, 6), "confident_threshold": round(confident_t, 6),
                       "clear_threshold": round(clear_t, 6), "ood_threshold": round(ood_t, 4),
                       "model_name": f"{BACKBONE}_{best}", "version": __version__, "trained_at": trained_at},
            "input": {"size": INPUT_SIZE, "normalisation": "imagenet"}}
    (VISION_ARTIFACT_DIR / "vision_meta.json").write_text(json.dumps(meta, indent=2))
    det = CrackDetector(VISION_ARTIFACT_DIR)

    # parity: torch vs ONNX on the same preprocessed tensors
    x = torch.from_numpy(np.stack([preprocess(decode(b)) for b, _ in val_items[:64]]))
    with torch.no_grad():
        p_torch = torch.sigmoid(model(x)[0]).numpy()
    p_onnx, _ = det._run(x.numpy())
    parity = float(np.abs(p_torch - p_onnx).max())
    log(f"torch vs onnx max |dp| = {parity:.2e}")

    # 4. Test-set evaluation of the exported model (single-patch photos)
    test_imgs = [decode(b) for b, _ in test_items]
    y_test = np.array([y for _, y in test_items])
    test = evaluate_detector(det, test_imgs, y_test)
    log(f"TEST {test}")

    # 5. Robustness: phone-photo corruptions on a fixed 2,000-image test subset
    idx = np.random.default_rng(RANDOM_STATE).choice(len(test_imgs), 2000, replace=False)
    robustness = {}
    for name, fn in PERTURBATIONS.items():
        r = evaluate_detector(det, [fn(test_imgs[i]) for i in idx], y_test[idx])
        robustness[name] = {k: r[k] for k in ("auc", "recall", "precision", "f1", "ood_flag_rate", "auto_assign_rate")}
        log(f"robustness {name}: {robustness[name]}")

    # 6. Domain shift: a different dataset, never used for training or tuning
    shift_items = load_shift()
    shift = evaluate_detector(det, [im for im, _ in shift_items], np.array([y for _, y in shift_items]))
    log(f"SHIFT {shift}")
    shift_p = np.array([det.predict_image(im)["crack_probability"] for im, _ in shift_items])
    shift_y = np.array([y for _, y in shift_items])
    recal = recalibration_experiment(shift_p, shift_y, det.cfg.crack_threshold)
    log(f"RECALIBRATION {recal}")

    # 7. Wide photos: one crack patch hidden in a 4x4 mosaic; tiled inference vs naive downscale
    mos_imgs, mos_y = make_mosaics(test_items, 300)
    tiled = evaluate_detector(det, mos_imgs, mos_y)
    naive_p = np.array([det._run(preprocess(m)[None])[0][0] for m in mos_imgs])
    naive = score(mos_y, naive_p, det.cfg.crack_threshold)
    log(f"MOSAIC tiled {tiled} | naive {naive}")

    # 8. Out-of-distribution inputs
    off = [det.predict_image(im) for im in synthetic_off_domain()]
    kinds = ["flat_colour", "gradient", "random_noise", "text_document"]
    off_domain = {"n": len(off), "ood_flag_rate": round(float(np.mean([r["ood_distance"] > ood_t for r in off])), 4),
                  "routed_to_human_rate": round(float(np.mean([r["route"] == "human_review" for r in off])), 4),
                  "flag_rate_by_kind": {k: round(float(np.mean([r["ood_distance"] > ood_t for r in off[i::4]])), 2)
                                        for i, k in enumerate(kinds)}}
    log(f"OFF-DOMAIN {off_domain}")

    # 9. Latency of the full serving path (decode excluded, tiling + preprocessing + inference included)
    small = test_imgs[0]
    phone = mos_imgs[0].resize((4032, 3024))
    latency = {"single_patch_227px": benchmark(det, small), "phone_photo_4032x3024": benchmark(det, phone, 20)}
    log(f"latency {latency}")

    metrics = {
        "version": __version__, "trained_at": trained_at, "backbone": BACKBONE, "selected": best,
        "data": {"train": len(train_items), "val": len(val_items), "test": len(test_items),
                 "source": "Özgenel 2019, Concrete Crack Images for Classification (CC BY 4.0)",
                 "shift_source": "Vizuara/concrete-crack-dataset (800 photos, label = non-empty crack mask)"},
        "model_selection_val": {k: v for k, (_, v) in candidates.items()},
        "thresholds": meta["config"],
        "onnx_parity_max_abs_diff": parity,
        "onnx_size_mb": round(onnx_path.stat().st_size / 1e6, 2),
        "test": test, "robustness": robustness, "domain_shift": shift, "domain_shift_recalibration": recal,
        "wide_photo_mosaic": {"tiled": tiled, "naive_downscale": naive},
        "off_domain": off_domain, "latency": latency,
        "total_seconds": round(time.time() - t0),
    }
    (VISION_ARTIFACT_DIR / "vision_metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))
    write_model_card(metrics)
    log(f"done in {metrics['total_seconds']}s -> {VISION_ARTIFACT_DIR}")
    return metrics


def write_model_card(m: dict) -> None:
    sel = "\n".join(f"| {k} | {v['train_images']} | {v['auc']:.4f} | {v['f1']:.4f} | {v['corrupted_mean_auc']:.4f} | {v['corrupted_mean_f1']:.4f} | {v['train_seconds']} s |"
                    for k, v in m["model_selection_val"].items())
    rob = "\n".join(f"| {k} | {v['auc']:.4f} | {v['recall']:.3f} | {v['precision']:.3f} | {v['ood_flag_rate']:.1%} | {v['auto_assign_rate']:.0%} |"
                    for k, v in m["robustness"].items())
    t, s, th = m["test"], m["domain_shift"], m["thresholds"]
    mt, mn = m["wide_photo_mosaic"]["tiled"], m["wide_photo_mosaic"]["naive_downscale"]
    r = m["domain_shift_recalibration"]
    card = f"""# Model Card - SiteSense Photo Crack Detector v{m['version']}

Trained: {m['trained_at']} | Backbone: {m['backbone']} (ImageNet-pretrained) | Selected: `{m['selected']}`
Served as ONNX ({m['onnx_size_mb']} MB) with ONNX Runtime on CPU. Torch vs ONNX max |Δp| = {m['onnx_parity_max_abs_diff']:.1e}

## Intended use
Flag likely cracks in photos attached to concrete defect reports, so the report is routed to the right
trade and nothing is cleared without a second look when the model is unsure. It is a triage aid, **not** a
structural assessment: it does not measure crack width or judge structural significance.

## Data
- Train / val / test: {m['data']['source']}: {m['data']['train']} / {m['data']['val']} / {m['data']['test']} balanced 227x227 patches.
- Domain-shift test: {m['data']['shift_source']}. Never used for training or tuning.

## Model selection (validation)
Clean validation is near-saturated, so the selection metric is mean F1 on validation images under the
7 phone-photo corruptions listed below (blur, JPEG, dark, bright, low resolution, 45° rotation, noise).

| Candidate | Train images | Clean AUC | Clean F1 | Corrupted AUC | Corrupted F1 (selection) | Train time (4-core CPU) |
|---|---|---|---|---|---|---|
{sel}

## Thresholds (tuned on validation)
- crack_threshold {th['crack_threshold']:.4f}: target crack recall 99%
- clear_threshold {th['clear_threshold']:.4f} / confident_threshold {th['confident_threshold']:.4f}: between them -> human review
- ood_threshold {th['ood_threshold']:.2f}: Mahalanobis distance on pooled features, 99.5th pct of validation

## Results (exported ONNX model, through the serving code)
| Set | AUC | Recall | Precision | F1 | Auto-assigned | Auto accuracy | Missed cracks auto-cleared |
|---|---|---|---|---|---|---|---|
| Test (same source) | {t['auc']:.4f} | {t['recall']:.3f} | {t['precision']:.3f} | {t['f1']:.3f} | {t['auto_assign_rate']:.1%} | {t['auto_assign_accuracy']:.1%} | {t['missed_cracks_auto_cleared']} of {t['positives']} cracks |
| Domain shift | {s['auc']:.4f} | {s['recall']:.3f} | {s['precision']:.3f} | {s['f1']:.3f} | {s['auto_assign_rate']:.1%} | {s['auto_assign_accuracy']:.1%} | {s['missed_cracks_auto_cleared']} of {s['positives']} cracks |
| Wide photo, tiled | {mt['auc']:.4f} | {mt['recall']:.3f} | {mt['precision']:.3f} | {mt['f1']:.3f} | {mt['auto_assign_rate']:.1%} | {mt['auto_assign_accuracy']:.1%} | {mt['missed_cracks_auto_cleared']} of {mt['positives']} cracks |
| Wide photo, naive downscale | {mn['auc']:.4f} | {mn['recall']:.3f} | {mn['precision']:.3f} | {mn['f1']:.3f} | - | - | - |

**Domain shift is the main risk.** On the new source the model still *ranks* photos almost perfectly (AUC above), but the
threshold tuned on the training source is too strict, so recall falls to {s['recall']:.1%}. Re-tuning only the threshold on
{r['labelled_photos']} labelled photos from the new source (model unchanged; {r['repeats']} random draws, tested on the other
{s['n'] - r['labelled_photos']}) restores recall to {r['after_mean']['recall']:.1%} on average (worst draw {r['after_worst_recall']:.1%})
at {r['after_mean']['precision']:.1%} precision. Each new site or camera type needs this calibration step before go-live.

Test ECE {t['ece']:.4f}. Domain-shift OOD flag rate {s['ood_flag_rate']:.1%}; synthetic non-concrete inputs flagged {m['off_domain']['ood_flag_rate']:.0%}.

## Robustness (2,000 test images under phone-photo corruptions)
| Corruption | AUC | Recall | Precision | OOD flagged | Auto-assigned |
|---|---|---|---|---|---|
{rob}

## Latency (CPU, full serving path excluding upload decode)
- Single 227 px patch: p50 {m['latency']['single_patch_227px']['p50_ms']} ms, p95 {m['latency']['single_patch_227px']['p95_ms']} ms
- 4032x3024 phone photo (12 tiles): p50 {m['latency']['phone_photo_4032x3024']['p50_ms']} ms, p95 {m['latency']['phone_photo_4032x3024']['p95_ms']} ms

## Limitations & risks
- A threshold tuned on one photo source does not transfer to another (recall {s['recall']:.1%} on the shift set), and the
  OOD check flags only {s['ood_flag_rate']:.1%} of those photos, so it will not warn you. Calibrate per site (see above).
- Pure random noise is not flagged as unfamiliar (it resembles grainy concrete to the backbone).
- The training set is close-up, well-lit concrete patches and is known to be easy (near-perfect scores are common).
  The domain-shift and corruption results are the better guide to real-world performance, and real site photos must be
  labelled and evaluated before any use.
- Binary crack / no-crack only: no width, depth, crack type or structural significance. A hairline shrinkage crack and a
  structural crack look alike to this model.
- Tiling assumes the photo is taken from roughly arm's length; very distant shots make cracks sub-pixel.
- The OOD check catches obviously unfamiliar inputs, not every subtle shift. Monitoring OOD and uncertainty rates in
  production is the main defence.
"""
    (VISION_ARTIFACT_DIR / "VISION_MODEL_CARD.md").write_text(card, encoding="utf-8")


if __name__ == "__main__":
    main()
