"""Production monitoring: request logging, latency, and data/prediction drift.

We usually do NOT have labels in production (they arrive days later via reviewer feedback),
so drift is detected from label-free signals:
  * PSI of the predicted-category distribution vs the reference (validation) window
  * out-of-vocabulary rate - share of words the model never saw in training
  * mean model confidence - drops when inputs look unfamiliar
"""
from __future__ import annotations

import json
import threading
import time
from collections import Counter, deque
from pathlib import Path

import numpy as np

from .config import OOV_ALERT_DELTA, PSI_ALERT
from .text import tokenize


def psi(expected: dict[str, float], actual: dict[str, float], eps: float = 1e-4) -> float:
    """Population Stability Index. <0.1 stable, 0.1-0.2 moderate shift, >0.2 significant."""
    keys = set(expected) | set(actual)
    total = 0.0
    for k in keys:
        e = max(expected.get(k, 0.0), eps)
        a = max(actual.get(k, 0.0), eps)
        total += (a - e) * np.log(a / e)
    return float(total)


def distribution(labels: list[str]) -> dict[str, float]:
    c = Counter(labels)
    n = sum(c.values()) or 1
    return {k: v / n for k, v in c.items()}


def oov_rate(texts: list[str], vocab: set[str]) -> float:
    toks = [t for x in texts for t in tokenize(x)]
    return float(sum(t not in vocab for t in toks) / max(len(toks), 1))


class DriftMonitor:
    def __init__(self, reference: dict, vocab: set[str]):
        self.reference = reference
        self.vocab = vocab

    def check(self, texts: list[str], predictions: list[dict]) -> dict:
        cat_dist = distribution([p["category"] for p in predictions])
        conf = float(np.mean([p["category_confidence"] for p in predictions])) if predictions else 0.0
        oov = oov_rate(texts, self.vocab)
        cat_psi = psi(self.reference["category_dist"], cat_dist)
        alerts = []
        if cat_psi > PSI_ALERT:
            alerts.append(f"Prediction distribution shift: PSI={cat_psi:.2f} > {PSI_ALERT}")
        if oov - self.reference["oov_rate"] > OOV_ALERT_DELTA:
            alerts.append(f"Vocabulary drift: OOV {oov:.1%} vs baseline {self.reference['oov_rate']:.1%}")
        if self.reference["mean_confidence"] - conf > 0.05:
            alerts.append(f"Confidence drop: {conf:.2f} vs baseline {self.reference['mean_confidence']:.2f}")
        return {
            "n": len(texts),
            "category_psi": round(cat_psi, 4),
            "oov_rate": round(oov, 4),
            "baseline_oov_rate": round(self.reference["oov_rate"], 4),
            "mean_confidence": round(conf, 4),
            "baseline_mean_confidence": round(self.reference["mean_confidence"], 4),
            "category_distribution": {k: round(v, 3) for k, v in sorted(cat_dist.items())},
            "alerts": alerts,
            "status": "ALERT" if alerts else "OK",
        }


class RequestLog:
    """Thread-safe in-memory window + append-only JSONL file (ship to a warehouse in prod)."""

    def __init__(self, path: Path, window: int = 5000):
        self.path = path
        self.records: deque = deque(maxlen=window)
        self.lock = threading.Lock()

    def add(self, record: dict) -> None:
        record = {"ts": time.time(), **record}
        with self.lock:
            self.records.append(record)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")

    def summary(self) -> dict:
        with self.lock:
            recs = list(self.records)
        triage = [r for r in recs if r["endpoint"] == "triage"]
        asks = [r for r in recs if r["endpoint"] == "ask"]
        photos = [r for r in recs if r["endpoint"] == "photo"]
        # Photo requests are ~100x heavier than text requests, so their latency is reported separately
        lat = [r["latency_ms"] for r in recs if r["endpoint"] != "photo"]
        photo_lat = [r["latency_ms"] for r in photos]
        return {
            "requests": len(recs),
            "triage_requests": len(triage),
            "ask_requests": len(asks),
            "latency_p50_ms": round(float(np.percentile(lat, 50)), 2) if lat else None,
            "latency_p95_ms": round(float(np.percentile(lat, 95)), 2) if lat else None,
            "human_review_rate": round(float(np.mean([r["route"] == "human_review" for r in triage])), 3)
            if triage else None,
            "severity_counts": dict(Counter(r["severity"] for r in triage)),
            "category_counts": dict(Counter(r["category"] for r in triage)),
            "answer_modes": dict(Counter(r["mode"] for r in asks)),
            "feedback_count": sum(r["endpoint"] == "feedback" for r in recs),
            "photo_requests": len(photos),
            "photo_latency_p50_ms": round(float(np.percentile(photo_lat, 50)), 2) if photo_lat else None,
            "photo_latency_p95_ms": round(float(np.percentile(photo_lat, 95)), 2) if photo_lat else None,
            "photo_crack_rate": round(float(np.mean([r["crack_detected"] for r in photos])), 3) if photos else None,
            "photo_human_review_rate": round(float(np.mean([r["route"] == "human_review" for r in photos])), 3)
            if photos else None,
            # Rising share of unfamiliar photos = visual drift (new site, new camera, new material)
            "photo_ood_rate": round(float(np.mean([r["ood"] for r in photos])), 3) if photos else None,
        }
