"""CI quality gate: block a model release that regresses on the metrics the business cares about.

    python -m sitesense.quality_gate        (exit code 1 on failure)
"""
from __future__ import annotations

import json
import sys

from .config import ARTIFACT_DIR

GATES = {
    ("test", "category", "macro_f1"): 0.90,
    ("test", "severity", "critical_tuned_plus_rules", "recall"): 0.95,
    ("test", "routing", "auto_assign_category_accuracy"): 0.93,
    ("retrieval", "hybrid", "recall@3"): 0.90,
    ("rag", "off_topic_abstain_rate"): 1.0,
}
MAX_LATENCY_MS = 25.0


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
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
