"""Download the public datasets used to train and evaluate the photo crack detector.

    python data/download_vision_data.py

1. Concrete Crack Images for Classification (Özgenel, 2019; CC BY 4.0), 40,000 RGB 227x227 patches,
   balanced crack / no-crack, mirrored on Hugging Face with fixed train / validation / test splits.
   -> data/vision/{train,validation,test}.zip   (~245 MB, read directly from the zips)
2. Vizuara concrete-crack-dataset: 800 256x256 photos from a different source, with crack masks.
   An empty mask means no crack. Used ONLY as a held-out domain-shift test set, never for training.
   -> data/vision/shift/{images,masks}/
"""
from __future__ import annotations

import json
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "vision"
HF = "https://huggingface.co"
MAIN = "mohammadnajeeb/concrete_crack_images"
SHIFT = "Vizuara/concrete-crack-dataset"


def fetch(url: str, dest: Path) -> None:
    if dest.exists() and dest.stat().st_size > 0:
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=600) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    tmp.rename(dest)


def main() -> None:
    for split in ("train", "validation", "test"):
        print(f"downloading {split}.zip ...", flush=True)
        fetch(f"{HF}/datasets/{MAIN}/resolve/main/data/{split}.zip", ROOT / f"{split}.zip")

    with urllib.request.urlopen(f"{HF}/api/datasets/{SHIFT}", timeout=60) as r:
        files = [s["rfilename"] for s in json.load(r)["siblings"]
                 if s["rfilename"].startswith(("images/", "masks/"))]
    print(f"downloading {len(files)} domain-shift files ...", flush=True)
    with ThreadPoolExecutor(16) as pool:
        list(pool.map(lambda f: fetch(f"{HF}/datasets/{SHIFT}/resolve/main/{f}", ROOT / "shift" / f), files))
    print(f"done -> {ROOT}")


if __name__ == "__main__":
    sys.exit(main())
