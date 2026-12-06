"""Report triage: predict category + severity, explain it, and decide who handles it.

Design choices (see INTERVIEW_GUIDE.md for the reasoning):
  * TF-IDF word n-grams + character n-grams -> robust to typos/abbreviations in site reports.
  * Linear models -> fast (<5 ms on CPU), cheap to retrain, and *explainable* per prediction.
  * Severity uses a tuned decision threshold for Critical (recall matters more than precision).
  * A small deterministic safety-rule layer sits on top of the model (defence in depth).
  * Low-confidence or Critical predictions are routed to a human (human-in-the-loop).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, recall_score
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from .config import CATEGORY_CONFIDENCE_THRESHOLD, CRITICAL_TARGET_RECALL, RANDOM_STATE, SEVERITIES
from .text import normalise

# Phrases that must never be under-triaged, whatever the model says.
SAFETY_RULES: list[tuple[str, str]] = [
    (r"\bfell\b|\bfall(en)? from\b", "Fall from height"),
    (r"\blive (conductor|wire|cable)s?\b|\bexposed live\b", "Exposed live electrical parts"),
    (r"\bgas smell\b|\bsmell(s|ing)? (of )?gas\b", "Possible gas leak"),
    (r"\bcollaps", "Collapse"),
    (r"\binjur", "Injury reported"),
    (r"\bover(heating)?\b.*\bbattery\b|\bbattery\b.*\boverheat", "Battery overheating"),
    (r"\bload over (workers|people)\b", "Suspended load over people"),
]


def build_features() -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=normalise, ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=normalise, analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                 sublinear_tf=True, max_features=40000)),
    ])


def candidate_models() -> dict[str, object]:
    """Baselines first, so every result is compared against something simple."""
    return {
        "majority_baseline": DummyClassifier(strategy="most_frequent"),
        "complement_nb": ComplementNB(alpha=0.3),
        "linear_svm_calibrated": CalibratedClassifierCV(LinearSVC(C=0.5), cv=3, method="sigmoid"),
        "logistic_regression": LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced",
                                                  random_state=RANDOM_STATE),
    }


def make_pipeline(clf) -> Pipeline:
    return Pipeline([("features", build_features()), ("clf", clf)])


def expected_calibration_error(proba: np.ndarray, y_true_idx: np.ndarray, n_bins: int = 10) -> float:
    """ECE: average |confidence - accuracy| across confidence bins, weighted by bin size."""
    conf = proba.max(axis=1)
    correct = (proba.argmax(axis=1) == y_true_idx).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(conf[mask].mean() - correct[mask].mean())
    return float(ece)


def tune_critical_threshold(proba_critical: np.ndarray, is_critical: np.ndarray,
                            target_recall: float = CRITICAL_TARGET_RECALL) -> float:
    """Highest threshold that still achieves the target recall on validation data."""
    best = 0.05
    for t in np.round(np.arange(0.05, 0.95, 0.01), 2):
        if recall_score(is_critical, proba_critical >= t, zero_division=0) >= target_recall:
            best = float(t)
    return best


def check_safety_rules(text: str) -> list[str]:
    t = normalise(text)
    return [name for pattern, name in SAFETY_RULES if re.search(pattern, t)]


@dataclass
class TriageModel:
    category_pipe: Pipeline
    severity_pipe: Pipeline
    critical_threshold: float = 0.5
    model_name: str = "logistic_regression"
    version: str = "1.0.0"
    meta: dict = field(default_factory=dict)

    # ---------- inference ----------
    def _severity_from_proba(self, proba: np.ndarray) -> np.ndarray:
        classes = list(self.severity_pipe.classes_)
        crit = classes.index("Critical")
        out = []
        for row in proba:
            if row[crit] >= self.critical_threshold:
                out.append("Critical")
            else:
                masked = row.copy()
                masked[crit] = -1
                out.append(classes[int(masked.argmax())])
        return np.array(out)

    def predict_batch(self, texts: list[str], use_rules: bool = True) -> list[dict]:
        cat_proba = self.category_pipe.predict_proba(texts)
        sev_proba = self.severity_pipe.predict_proba(texts)
        sev_pred = self._severity_from_proba(sev_proba)
        cat_classes = list(self.category_pipe.classes_)
        sev_classes = list(self.severity_pipe.classes_)
        results = []
        for i, text in enumerate(texts):
            cat_idx = int(cat_proba[i].argmax())
            severity = str(sev_pred[i])
            rules = check_safety_rules(text) if use_rules else []
            if rules and SEVERITIES.index(severity) < SEVERITIES.index("High"):
                severity = "High"
            cat_conf = float(cat_proba[i][cat_idx])
            reasons = []
            if severity == "Critical":
                reasons.append("Predicted Critical - safety escalation required")
            if cat_conf < CATEGORY_CONFIDENCE_THRESHOLD:
                reasons.append(f"Low category confidence ({cat_conf:.0%})")
            if rules:
                reasons.append("Safety rule triggered: " + ", ".join(rules))
            results.append({
                "category": cat_classes[cat_idx],
                "category_confidence": round(cat_conf, 4),
                "category_probabilities": {c: round(float(p), 4) for c, p in zip(cat_classes, cat_proba[i])},
                "severity": severity,
                "severity_probabilities": {c: round(float(p), 4) for c, p in zip(sev_classes, sev_proba[i])},
                "safety_rules": rules,
                "route": "human_review" if reasons else "auto_assign",
                "route_reasons": reasons,
            })
        return results

    def predict(self, text: str) -> dict:
        result = self.predict_batch([text])[0]
        result["explanation"] = self.explain(text, result["category"])
        return result

    # ---------- explainability ----------
    def explain(self, text: str, category: str, top_k: int = 6) -> list[dict]:
        """Per-prediction explanation for linear models: tf-idf value x class weight.

        Only works for the logistic regression path (coef_ available); returns [] otherwise.
        """
        clf = self.category_pipe.named_steps["clf"]
        if not hasattr(clf, "coef_"):
            return []
        union: FeatureUnion = self.category_pipe.named_steps["features"]
        word_vec: TfidfVectorizer = union.transformer_list[0][1]
        x = word_vec.transform([text])
        n_word = len(word_vec.vocabulary_)
        cls_idx = list(clf.classes_).index(category)
        weights = clf.coef_[cls_idx][:n_word]
        contrib = x.multiply(weights).tocsr()
        names = word_vec.get_feature_names_out()
        pairs = sorted(zip(contrib.indices, contrib.data), key=lambda p: -p[1])[:top_k]
        return [{"term": str(names[j]), "weight": round(float(v), 4)} for j, v in pairs if v > 0]


def macro_f1(y_true, y_pred) -> float:
    return float(f1_score(y_true, y_pred, average="macro"))
