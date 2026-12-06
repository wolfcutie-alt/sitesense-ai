import joblib
import numpy as np
import pytest

from sitesense.config import ARTIFACT_DIR
from sitesense.triage import check_safety_rules, expected_calibration_error, tune_critical_threshold


@pytest.fixture(scope="module")
def model():
    if not (ARTIFACT_DIR / "triage.joblib").exists():
        from sitesense import train
        train.main()
    return joblib.load(ARTIFACT_DIR / "triage.joblib")


@pytest.mark.parametrize("text,category", [
    ("exposed live conductors in switchboard at level 3", "Electrical"),
    ("paint scuffed on wall in bedroom at unit 402", "Finishes"),
    ("edge protection missing on slab edge at level 9", "Working at Height"),
    ("shower waterproofing failed flood test in ensuite", "Waterproofing"),
])
def test_obvious_categories(model, text, category):
    assert model.predict(text)["category"] == category


def test_typos_and_shorthand_are_handled(model):
    assert model.predict("EXPOSDE LIVE CONDUCTRS in swtchboard lvl 3!!")["category"] == "Electrical"


def test_critical_is_routed_to_human(model):
    r = model.predict("worker fell from step ladder at unit 804, injury reported")
    assert r["severity"] in {"High", "Critical"}
    assert r["route"] == "human_review"
    assert "Fall from height" in r["safety_rules"]


def test_safety_rule_floor_raises_severity(model):
    # Even if the model says Low, a safety rule forces at least High.
    r = model.predict_batch(["minor tidy up needed, gas smell near meter"])[0]
    assert r["severity"] in {"High", "Critical"}


def test_probabilities_sum_to_one(model):
    r = model.predict("door not closing properly in bathroom")
    assert abs(sum(r["category_probabilities"].values()) - 1) < 1e-3
    assert abs(sum(r["severity_probabilities"].values()) - 1) < 1e-3


def test_explanation_terms_come_from_input(model):
    text = "fire door propped open with a wedge at stairwell C"
    r = model.predict(text)
    assert r["explanation"], "linear model should explain itself"
    for e in r["explanation"]:
        assert all(w in text.lower() for w in e["term"].split())


def test_rules_detection():
    assert check_safety_rules("Worker FELL off scaffold") == ["Fall from height"]
    assert check_safety_rules("paint scuff") == []


def test_threshold_tuning_hits_recall():
    rng = np.random.default_rng(0)
    y = rng.random(1000) < 0.2
    p = np.clip(y * 0.6 + rng.random(1000) * 0.5, 0, 1)
    t = tune_critical_threshold(p, y, 0.95)
    assert ((p >= t) & y).sum() / y.sum() >= 0.95


def test_ece_perfect_calibration_is_zero():
    proba = np.array([[1.0, 0.0], [0.0, 1.0]])
    assert expected_calibration_error(proba, np.array([0, 1])) == 0.0
