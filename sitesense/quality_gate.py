"""CI quality gate: block a model release that regresses on the metrics the business cares about.

    python -m sitesense.quality_gate        (exit code 1 on failure)
"""
from __future__ import annotations

import json
import sys

from .config import ARTIFACT_DIR, VISION_ARTIFACT_DIR

GATES = {
    ("test", "category", "macro_f1"): 0.90,
    ("test", "severity", "critical_tuned_plus_rules", "recall"): 0.95,
    ("test", "routing", "auto_assign_category_accuracy"): 0.93,
    ("retrieval", "hybrid", "recall@3"): 0.90,
    ("rag", "off_topic_abstain_rate"): 1.0,
}
MAX_LATENCY_MS = 25.0

# Photo crack detector (artifacts/vision/vision_metrics.json)
VISION_MIN = {
    ("test", "recall"): 0.98,                           # target is 0.99 on validation
    ("test", "f1"): 0.97,
    ("domain_shift", "auc"): 0.95,                      # a dataset the model never saw
    ("wide_photo_mosaic", "tiled", "recall"): 0.95,     # one crack hidden in a 16-tile photo
}
VISION_MAX = {
    ("onnx_parity_max_abs_diff",): 1e-4,                # exported model must match PyTorch
    ("latency", "single_patch_227px", "p95_ms"): 25.0,
    ("latency", "phone_photo_4032x3024", "p95_ms"): 500.0,
}


def _get(m: dict, path: tuple):
    for key in path:
        m = m[key]
    return m


def check_vision(failures: list) -> None:
    path = VISION_ARTIFACT_DIR / "vision_metrics.json"
    if not path.exists():
        print("SKIP  vision gates (no artifacts/vision/vision_metrics.json)")
        return
    m = json.loads(path.read_text())
    for p, minimum in VISION_MIN.items():
        v = _get(m, p)
        ok = v >= minimum
        print(f"{'PASS' if ok else 'FAIL'}  vision.{'.'.join(p):49s} {v:.4f} (min {minimum})")
        if not ok:
            failures.append(("vision",) + p)
    for p, maximum in VISION_MAX.items():
        v = _get(m, p)
        ok = v <= maximum
        print(f"{'PASS' if ok else 'FAIL'}  vision.{'.'.join(p):49s} {v:.3g} (max {maximum})")
        if not ok:
            failures.append(("vision",) + p)


def main() -> int:
    m = json.loads((ARTIFACT_DIR / "metrics.json").read_text())
    failures = []
    for path, minimum in GATES.items():
        value = m
        for key in path:
            value = value[key]
        status = "PASS" if value >= minimum else "FAIL"
        print(f"{status}  {'.'.join(path):55s} {value:.3f} (min {minimum})")
        if status == "FAIL":
            failures.append(path)
    lat = m["latency_ms_per_report_cpu"]
    print(f"{'PASS' if lat <= MAX_LATENCY_MS else 'FAIL'}  latency_ms_per_report_cpu{'':30s} {lat} (max {MAX_LATENCY_MS})")
    if lat > MAX_LATENCY_MS:
        failures.append(("latency",))
    check_vision(failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
