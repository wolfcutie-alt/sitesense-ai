"""Photo crack detector: upload guardrails, tiling, the exported ONNX model and the API endpoints.

Fixture photos in tests/fixtures/ are from Özgenel (2019), Concrete Crack Images for Classification,
CC BY 4.0, test split (never used for training or threshold tuning).
"""
import io
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app.main import app
from sitesense.config import VISION_ARTIFACT_DIR
from sitesense.vision import (INPUT_SIZE, MAX_UPLOAD_BYTES, CrackDetector, PhotoRejected, load_image, make_tiles,
                              preprocess)

FIX = Path(__file__).parent / "fixtures"
CRACKS = sorted(FIX.glob("crack_*.jpg"))
CLEAR = sorted(FIX.glob("clear_*.jpg"))


def encode(img: Image.Image, fmt: str = "JPEG") -> bytes:
    b = io.BytesIO()
    img.save(b, fmt)
    return b.getvalue()


def mosaic(crack_at: int | None, grid: int = 4) -> Image.Image:
    """A wide 'site photo': clean concrete tiles, optionally with one crack tile."""
    cells = [Image.open(CLEAR[i % len(CLEAR)]).convert("RGB") for i in range(grid * grid)]
    if crack_at is not None:
        cells[crack_at] = Image.open(CRACKS[0]).convert("RGB")
    s = cells[0].width
    m = Image.new("RGB", (s * grid, s * grid))
    for i, c in enumerate(cells):
        m.paste(c, ((i % grid) * s, (i // grid) * s))
    return m


@pytest.fixture(scope="module")
def detector():
    return CrackDetector(VISION_ARTIFACT_DIR)


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


# ---------------------------------------------------------------- guardrails
def test_rejects_non_image():
    with pytest.raises(PhotoRejected, match="Not a readable image"):
        load_image(b"%PDF-1.7 definitely not a photo")


def test_rejects_oversized_upload():
    with pytest.raises(PhotoRejected, match="too large"):
        load_image(b"\xff" * (MAX_UPLOAD_BYTES + 1))


def test_rejects_tiny_and_unsupported_images():
    with pytest.raises(PhotoRejected, match="too small"):
        load_image(encode(Image.new("RGB", (20, 20))))
    with pytest.raises(PhotoRejected, match="Unsupported format"):
        load_image(encode(Image.new("RGB", (300, 300)), "GIF"))


def test_exif_rotation_and_metadata_are_handled():
    img = Image.new("RGB", (400, 200), "grey")
    exif = Image.Exif()
    exif[0x0112] = 6                       # "rotate 90° CW to display" - how phones store portrait shots
    b = io.BytesIO()
    img.save(b, "JPEG", exif=exif)
    out = load_image(b.getvalue())
    assert out.size == (200, 400)          # upright, as the reporter saw it
    assert not out.getexif()               # metadata (incl. any GPS) is dropped


# ---------------------------------------------------------------- preprocessing & tiling
def test_preprocess_shape_and_normalisation():
    x = preprocess(Image.new("RGB", (227, 227), (124, 116, 104)))   # ~ImageNet mean colour
    assert x.shape == (3, INPUT_SIZE, INPUT_SIZE) and x.dtype == np.float32
    assert abs(float(x.mean())) < 0.05


def test_small_photo_is_one_tile_and_phone_photo_is_tiled():
    assert len(make_tiles(Image.new("RGB", (227, 227)))) == 1
    tiles = make_tiles(Image.new("RGB", (4032, 3024)))
    assert len(tiles) == 12                                          # 4 x 3 grid near training scale
    assert all(t.size[0] >= INPUT_SIZE - 1 for _, t in tiles)
    assert tuple(tiles[-1][0][2:]) == (4032, 3024)                    # grid covers the whole photo


# ---------------------------------------------------------------- model behaviour
def test_detects_cracks_and_clears_clean_concrete(detector):
    for p in CRACKS:
        r = detector.predict_image(Image.open(p))
        assert r["crack_detected"], p.name
    for p in CLEAR:
        r = detector.predict_image(Image.open(p))
        assert not r["crack_detected"], p.name
        assert r["route"] == "auto_assign"


def test_finds_one_crack_in_a_wide_photo_and_points_to_it(detector):
    r = detector.predict_image(mosaic(crack_at=6))
    assert r["crack_detected"]
    hottest = max(range(len(r["tiles"])), key=lambda i: r["tiles"][i]["crack_probability"])
    assert hottest == 6
    assert not detector.predict_image(mosaic(crack_at=None))["crack_detected"]


def test_unfamiliar_input_goes_to_a_person(detector):
    r = detector.predict_image(Image.new("RGB", (300, 300), (40, 160, 220)))   # flat blue, not concrete
    assert r["route"] == "human_review"
    assert any("unlike the concrete" in x for x in r["route_reasons"])


# ---------------------------------------------------------------- API
def test_inspect_photo_endpoint(client):
    r = client.post("/inspect/photo", files={"photo": ("c.jpg", CRACKS[0].read_bytes(), "image/jpeg")})
    assert r.status_code == 200
    body = r.json()
    assert body["crack_detected"] and body["suggested_category"] == "Structural"
    assert body["latency_ms"] < 1000


def test_inspect_photo_rejects_bad_upload(client):
    r = client.post("/inspect/photo", files={"photo": ("x.jpg", b"not an image", "image/jpeg")})
    assert r.status_code == 422


def test_text_and_photo_disagreement_goes_to_review(client):
    r = client.post("/triage/with-photo", data={"text": "paint scuffed on wall in bedroom"},
                    files={"photo": ("c.jpg", CRACKS[0].read_bytes(), "image/jpeg")}).json()
    assert r["photo"]["crack_detected"]
    assert r["route"] == "human_review"
    assert any("Photo shows a likely crack" in x for x in r["route_reasons"])


def test_photo_requests_are_monitored(client):
    client.post("/inspect/photo", files={"photo": ("c.jpg", CLEAR[0].read_bytes(), "image/jpeg")})
    live = client.get("/metrics").json()["live"]
    assert live["photo_requests"] >= 1 and live["photo_latency_p95_ms"] is not None
    assert client.get("/health").json()["vision_model"].startswith("mobilenet_v3_small")
