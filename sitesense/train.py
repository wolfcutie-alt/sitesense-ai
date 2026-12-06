"""End-to-end training + evaluation pipeline.

    python -m sitesense.train

Produces in artifacts/: triage.joblib, retriever.joblib, drift_reference.json, metrics.json, MODEL_CARD.md
"""
from __future__ import annotations

import csv
import json
import time
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_score, recall_score

from . import __version__
from .config import (ARTIFACT_DIR, DRIFT_CSV, KB_DIR, QA_EVAL, REPORTS_CSV, SEVERITIES)
from .monitoring import DriftMonitor, distribution, oov_rate
from .rag import ABSTAIN_MESSAGE, Answerer
from .retrieval import HybridRetriever, load_chunks, retrieval_metrics
from .text import tokenize
from .triage import (TriageModel, candidate_models, expected_calibration_error, macro_f1, make_pipeline,
                     tune_critical_threshold)

OFF_TOPIC = ["What is the capital of France?", "Write me a poem about cats",
             "Who won the rugby world cup in 2015?", "How do I bake sourdough bread?",
             "What's the best crypto to buy?"]


def load_csv(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def time_split(rows: list[dict], train=0.70, val=0.15):
    """Chronological split: train on the past, test on the future (mirrors production, no leakage)."""
    rows = sorted(rows, key=lambda r: r["created_at"])
    a, b = int(len(rows) * train), int(len(rows) * (train + val))
    return rows[:a], rows[a:b], rows[b:]


def cols(rows, key):
    return [r[key] for r in rows]


def log(msg: str) -> None:
    print(f"[train] {msg}", flush=True)


def main() -> dict:
    t0 = time.time()
    rows = load_csv(REPORTS_CSV)
    train, val, test = time_split(rows)
    log(f"rows={len(rows)} train={len(train)} val={len(val)} test={len(test)}")
    Xtr, Xva, Xte = cols(train, "text"), cols(val, "text"), cols(test, "text")

    # ---------------- 1. Category model selection ----------------
    selection = {}
    fitted = {}
    for name, clf in candidate_models().items():
        pipe = make_pipeline(clf).fit(Xtr, cols(train, "category"))
        selection[name] = round(macro_f1(cols(val, "category"), pipe.predict(Xva)), 4)
        fitted[name] = pipe
        log(f"category {name:24s} val macro-F1={selection[name]}")
    best_name = max((n for n in selection if n != "majority_baseline"), key=selection.get)
    # Prefer the explainable model when it is within 1 pt of the best
    if selection["logistic_regression"] >= selection[best_name] - 0.01:
        best_name = "logistic_regression"
    cat_pipe = fitted[best_name]
    log(f"selected category model: {best_name}")

    # ---------------- 2. Severity model + Critical threshold ----------------
    sev_pipe = make_pipeline(candidate_models()["logistic_regression"]).fit(Xtr, cols(train, "severity"))
    crit_idx = list(sev_pipe.classes_).index("Critical")
    val_crit_p = sev_pipe.predict_proba(Xva)[:, crit_idx]
    threshold = tune_critical_threshold(val_crit_p, np.array(cols(val, "severity")) == "Critical")
    log(f"critical threshold tuned on validation: {threshold}")

    model = TriageModel(cat_pipe, sev_pipe, critical_threshold=threshold, model_name=best_name,
                        version=__version__,
                        meta={"trained_at": datetime.now(timezone.utc).isoformat(), "n_train": len(train)})

    # ---------------- 3. Test-set evaluation ----------------
    y_cat, y_sev = cols(test, "category"), cols(test, "severity")
    preds = model.predict_batch(Xte)
    preds_norules = model.predict_batch(Xte, use_rules=False)
    p_cat = [p["category"] for p in preds]
    p_sev = [p["severity"] for p in preds]
    p_sev_argmax = list(sev_pipe.predict(Xte))
    cat_proba = cat_pipe.predict_proba(Xte)
    cat_classes = list(cat_pipe.classes_)
    y_idx = np.array([cat_classes.index(c) for c in y_cat])

    def crit_stats(pred):
        t = np.array(y_sev) == "Critical"
        p = np.array(pred) == "Critical"
        return {"recall": round(float(recall_score(t, p)), 3), "precision": round(float(precision_score(t, p)), 3)}

    def missed_critical(pred):  # Critical reports that ended up below High = dangerous misses
        return int(sum(y == "Critical" and SEVERITIES.index(p) < 2 for y, p in zip(y_sev, pred)))

    auto = [i for i, p in enumerate(preds) if p["route"] == "auto_assign"]
    auto_acc = float(np.mean([p_cat[i] == y_cat[i] for i in auto])) if auto else 0.0
    test_metrics = {
        "category": {
            "model": best_name,
            "accuracy": round(accuracy_score(y_cat, p_cat), 4),
            "macro_f1": round(macro_f1(y_cat, p_cat), 4),
            "ece": round(expected_calibration_error(cat_proba, y_idx), 4),
            "per_class": {k: {m: round(v, 3) for m, v in d.items() if m != "support"} | {"support": d["support"]}
                          for k, d in classification_report(y_cat, p_cat, output_dict=True, zero_division=0).items()
                          if k in cat_classes},
            "confusion_matrix": {"labels": cat_classes,
                                 "matrix": confusion_matrix(y_cat, p_cat, labels=cat_classes).tolist()},
        },
        "severity": {
            "macro_f1_argmax": round(macro_f1(y_sev, p_sev_argmax), 4),
            "macro_f1_tuned": round(macro_f1(y_sev, p_sev), 4),
            "critical_argmax": crit_stats(p_sev_argmax),
            "critical_tuned_threshold": crit_stats([p["severity"] for p in preds_norules]),
            "critical_tuned_plus_rules": crit_stats(p_sev),
            "critical_missed_below_high_argmax": missed_critical(p_sev_argmax),
            "critical_missed_below_high_final": missed_critical(p_sev),
            "critical_threshold": threshold,
        },
        "routing": {
            "auto_assign_rate": round(len(auto) / len(preds), 3),
            "auto_assign_category_accuracy": round(auto_acc, 4),
            "human_review_rate": round(1 - len(auto) / len(preds), 3),
        },
    }
    log(f"TEST category macro-F1={test_metrics['category']['macro_f1']} ECE={test_metrics['category']['ece']}")
    log(f"TEST severity {test_metrics['severity']}")
    log(f"TEST routing {test_metrics['routing']}")

    # ---------------- 4. Latency ----------------
    t = time.perf_counter()
    for x in Xte[:200]:
        model.predict(x)
    latency_ms = (time.perf_counter() - t) / 200 * 1000
    log(f"single-report latency: {latency_ms:.2f} ms (CPU)")

    # ---------------- 5. Drift reference + drift batch check ----------------
    word_vocab = set(tokenize(" ".join(Xtr)))
    val_preds = model.predict_batch(Xva)
    reference = {
        "category_dist": distribution([p["category"] for p in val_preds]),
        "mean_confidence": float(np.mean([p["category_confidence"] for p in val_preds])),
        "oov_rate": oov_rate(Xva, word_vocab),
    }
    monitor = DriftMonitor(reference, word_vocab)
    drift_rows = load_csv(DRIFT_CSV)
    drift_texts = cols(drift_rows, "text")
    drift_preds = model.predict_batch(drift_texts)
    drift_check = monitor.check(drift_texts, drift_preds)
    test_drift_check = monitor.check(Xte, preds)
    drift_acc = float(np.mean([p["category"] == y for p, y in zip(drift_preds, cols(drift_rows, "category"))]))
    log(f"drift on held-out test (should be OK): {test_drift_check['status']}")
    log(f"drift on new-project batch (should ALERT): {drift_check['status']} {drift_check['alerts']}")

    # ---------------- 6. Retrieval + RAG evaluation ----------------
    chunks = load_chunks(KB_DIR)
    retriever = HybridRetriever(chunks, extra_corpus=Xtr)
    qa = json.loads(QA_EVAL.read_text())
    retrieval = {mode: retrieval_metrics(retriever, qa, mode) for mode in ("bm25", "dense", "hybrid")}
    for mode, m in retrieval.items():
        log(f"retrieval {mode:6s} {m}")

    import sitesense.rag as rag_mod
    rag_mod.LLM_ENABLED = False  # deterministic offline eval
    answerer = Answerer(retriever)
    answerer._llm_available = False
    answered = [answerer.ask(item["question"]) for item in qa]
    off = [answerer.ask(q) for q in OFF_TOPIC]
    rag_eval = {
        "in_scope_answer_rate": round(float(np.mean([a["mode"] != "abstain" for a in answered])), 3),
        "off_topic_abstain_rate": round(float(np.mean([a["answer"] == ABSTAIN_MESSAGE for a in off])), 3),
        "mean_grounding_extractive": round(float(np.mean([a["grounding"] for a in answered if a["grounding"]])), 3),
        "citation_hit_rate": round(float(np.mean([
            any(s["chunk_id"] in item["relevant"] for s in a["sources"][:3]) for a, item in zip(answered, qa)])), 3),
    }
    log(f"rag {rag_eval}")

    # ---------------- 7. Persist ----------------
    joblib.dump(model, ARTIFACT_DIR / "triage.joblib", compress=3)
    joblib.dump(retriever, ARTIFACT_DIR / "retriever.joblib", compress=3)
    (ARTIFACT_DIR / "drift_reference.json").write_text(json.dumps(
        {"reference": reference, "vocab": sorted(word_vocab)}))
    metrics = {
        "version": __version__,
        "trained_at": model.meta["trained_at"],
        "data": {"train": len(train), "val": len(val), "test": len(test), "split": "chronological 70/15/15"},
        "model_selection_val_macro_f1": selection,
        "test": test_metrics,
        "latency_ms_per_report_cpu": round(latency_ms, 2),
        "drift": {"heldout_test": test_drift_check, "new_project_batch": drift_check,
                  "new_project_batch_accuracy": round(drift_acc, 4)},
        "retrieval": retrieval,
        "rag": rag_eval,
        "train_seconds": round(time.time() - t0, 1),
    }
    (ARTIFACT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    write_model_card(metrics)
    log(f"done in {metrics['train_seconds']}s -> {ARTIFACT_DIR}")
    return metrics


def write_model_card(m: dict) -> None:
    t = m["test"]
    sel = "\n".join(f"| {k} | {v:.3f} |" for k, v in m["model_selection_val_macro_f1"].items())
    ret = "\n".join(f"| {k} | {v['recall@1']:.2f} | {v['recall@3']:.2f} | {v['mrr@10']:.2f} |"
                    for k, v in m["retrieval"].items())
    card = f"""# Model Card - SiteSense Triage v{m['version']}

Trained: {m['trained_at']} | Data: {m['data']['train']}/{m['data']['val']}/{m['data']['test']} ({m['data']['split']})

## Intended use
Suggest a category and severity for free-text construction defect / safety reports and route them:
auto-assign when confident, human review when Critical, low-confidence or a safety rule fires.
**Not** intended to replace a competent person's judgement on safety-critical decisions.

## Model selection (validation macro-F1, category)
| Model | Macro-F1 |
|---|---|
{sel}

Selected: `{t['category']['model']}`

## Test results (future time window)
- Category: accuracy {t['category']['accuracy']:.3f}, macro-F1 {t['category']['macro_f1']:.3f}, ECE {t['category']['ece']:.3f}
- Severity macro-F1: argmax {t['severity']['macro_f1_argmax']:.3f} -> tuned {t['severity']['macro_f1_tuned']:.3f}
- Critical recall: argmax {t['severity']['critical_argmax']['recall']:.3f} -> tuned threshold {t['severity']['critical_tuned_threshold']['recall']:.3f} -> + safety rules {t['severity']['critical_tuned_plus_rules']['recall']:.3f}
- Critical reports triaged below High: {t['severity']['critical_missed_below_high_argmax']} (argmax) -> {t['severity']['critical_missed_below_high_final']} (final system)
- Routing: {t['routing']['auto_assign_rate']:.0%} auto-assigned at {t['routing']['auto_assign_category_accuracy']:.1%} category accuracy
- Latency: {m['latency_ms_per_report_cpu']} ms per report on CPU

## Retrieval (35 labelled questions)
| Retriever | Recall@1 | Recall@3 | MRR@10 |
|---|---|---|---|
{ret}

## Limitations & risks
- Trained on synthetic reports that mimic real site logs; must be re-validated on real data before use.
- English only; vocabulary outside training (new project types) degrades accuracy -> drift monitor alerts.
- Label noise (~4%) caps achievable accuracy; reviewer feedback is logged for retraining.
- Severity depends on context the reporter may omit; the system errs towards escalation.
"""
    (ARTIFACT_DIR / "MODEL_CARD.md").write_text(card, encoding="utf-8")


if __name__ == "__main__":
    main()
