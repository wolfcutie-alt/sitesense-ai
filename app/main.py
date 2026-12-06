"""SiteSense API.

    uvicorn app.main:app --reload        then open http://127.0.0.1:8000
"""
from __future__ import annotations

import csv
import json
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from sitesense import __version__
from sitesense.config import ARTIFACT_DIR, DRIFT_CSV, SEVERITIES, VISION_ARTIFACT_DIR
from sitesense.guardrails import check_input
from sitesense.monitoring import DriftMonitor, RequestLog
from sitesense.rag import Answerer

STATIC = Path(__file__).parent / "static"
state: dict = {}


def load_artifacts() -> None:
    if not (ARTIFACT_DIR / "triage.joblib").exists():
        from sitesense import train
        train.main()
    state["model"] = joblib.load(ARTIFACT_DIR / "triage.joblib")
    state["answerer"] = Answerer(joblib.load(ARTIFACT_DIR / "retriever.joblib"))
    ref = json.loads((ARTIFACT_DIR / "drift_reference.json").read_text())
    state["monitor"] = DriftMonitor(ref["reference"], set(ref["vocab"]))
    state["metrics"] = json.loads((ARTIFACT_DIR / "metrics.json").read_text())
    state["log"] = RequestLog(ARTIFACT_DIR / "requests.jsonl")
    state["recent_texts"] = []
    state["vision"], state["vision_metrics"] = None, None
    if (VISION_ARTIFACT_DIR / "crack_detector.onnx").exists():   # optional: text features work without it
        from sitesense.vision import CrackDetector
        state["vision"] = CrackDetector(VISION_ARTIFACT_DIR)
        state["vision_metrics"] = json.loads((VISION_ARTIFACT_DIR / "vision_metrics.json").read_text())


@asynccontextmanager
async def lifespan(_: FastAPI):
    load_artifacts()
    yield


app = FastAPI(title="SiteSense AI", version=__version__, lifespan=lifespan,
              description="Construction defect & safety report triage + grounded site-manual Q&A")
app.mount("/static", StaticFiles(directory=STATIC), name="static")


class TriageIn(BaseModel):
    text: str = Field(..., min_length=3, max_length=5000, examples=["exposed live wires in switchboard lvl 3"])


class BatchIn(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=500)


class AskIn(BaseModel):
    question: str = Field(..., min_length=3, max_length=2000)


class FeedbackIn(BaseModel):
    text: str
    predicted_category: str
    predicted_severity: str
    correct_category: str
    correct_severity: str = Field(..., pattern="^(" + "|".join(SEVERITIES) + ")$")


@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/health")
def health():
    m = state["model"]
    return {"status": "ok", "version": __version__, "model": m.model_name,
            "critical_threshold": m.critical_threshold, "trained_at": m.meta.get("trained_at"),
            "llm_enabled": state["answerer"]._llm_available, "llm_backend": state["answerer"].backend_label,
            "vision_model": state["vision"].cfg.model_name if state["vision"] else None}


@app.post("/triage")
def triage(body: TriageIn):
    t = time.perf_counter()
    checked = check_input(body.text)
    result = state["model"].predict(checked["text"])
    latency = (time.perf_counter() - t) * 1000
    result.update({"input_flags": checked["flags"], "latency_ms": round(latency, 2),
                   "model_version": state["model"].version})
    state["log"].add({"endpoint": "triage", "latency_ms": latency, "category": result["category"],
                      "severity": result["severity"], "confidence": result["category_confidence"],
                      "route": result["route"]})
    state["recent_texts"] = (state["recent_texts"] + [checked["text"]])[-1000:]
    return result


@app.post("/triage/batch")
def triage_batch(body: BatchIn):
    t = time.perf_counter()
    texts = [check_input(x)["text"] for x in body.texts]
    results = state["model"].predict_batch(texts)
    latency = (time.perf_counter() - t) * 1000
    for r in results:
        state["log"].add({"endpoint": "triage", "latency_ms": latency / len(results), "category": r["category"],
                          "severity": r["severity"], "confidence": r["category_confidence"], "route": r["route"]})
    state["recent_texts"] = (state["recent_texts"] + texts)[-1000:]
    return {"results": results, "latency_ms": round(latency, 2)}


async def _score_photo(photo: UploadFile) -> dict:
    """Read an upload with a hard size cap, score it, log it. The photo itself is never stored."""
    from sitesense.vision import MAX_UPLOAD_BYTES, PhotoRejected

    if state["vision"] is None:
        raise HTTPException(503, "Photo model not available - run: python -m sitesense.vision_train")
    t = time.perf_counter()
    data = await photo.read(MAX_UPLOAD_BYTES + 1)
    try:
        result = state["vision"].predict_bytes(data)
    except PhotoRejected as e:
        raise HTTPException(422, str(e)) from e
    latency = (time.perf_counter() - t) * 1000
    result["latency_ms"] = round(latency, 2)
    state["log"].add({"endpoint": "photo", "latency_ms": latency, "crack_detected": result["crack_detected"],
                      "crack_probability": result["crack_probability"], "route": result["route"],
                      "ood": result["ood_distance"] > state["vision"].cfg.ood_threshold})
    return result


@app.post("/inspect/photo")
async def inspect_photo(photo: UploadFile = File(..., description="JPEG, PNG or WEBP, max 10 MB")):
    """Crack detection on one site photo. Large photos are scored tile by tile."""
    return await _score_photo(photo)


@app.post("/triage/with-photo")
async def triage_with_photo(text: str = Form(..., min_length=3, max_length=5000),
                            photo: UploadFile = File(...)):
    """Text triage plus photo evidence. Disagreement between the two sends the report to a person."""
    result = triage(TriageIn(text=text))
    photo_result = await _score_photo(photo)
    reasons = list(result["route_reasons"])
    reasons += [f"Photo: {r}" for r in photo_result["route_reasons"]]
    if photo_result["crack_detected"] and result["category"] != "Structural":
        reasons.append(f"Photo shows a likely crack but the text was triaged as {result['category']}")
    result.update({"photo": photo_result, "route_reasons": reasons,
                   "route": "human_review" if reasons else "auto_assign"})
    return result


@app.post("/ask")
def ask(body: AskIn):
    t = time.perf_counter()
    result = state["answerer"].ask(body.question)
    latency = (time.perf_counter() - t) * 1000
    result["latency_ms"] = round(latency, 2)
    state["log"].add({"endpoint": "ask", "latency_ms": latency, "mode": result["mode"], "backend": result["backend"],
                      "grounding": result["grounding"]})
    return result


@app.post("/feedback")
def feedback(body: FeedbackIn):
    """Reviewer corrections -> labelled data for the next retrain (closes the loop)."""
    if body.correct_category not in state["model"].category_pipe.classes_:
        raise HTTPException(422, f"Unknown category {body.correct_category}")
    clean = check_input(body.text)["text"]
    with open(ARTIFACT_DIR / "feedback.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(body.model_dump() | {"text": clean, "ts": time.time()}) + "\n")
    state["log"].add({"endpoint": "feedback", "latency_ms": 0.0,
                      "agreed": body.correct_category == body.predicted_category})
    return {"status": "recorded"}


@app.get("/metrics")
def metrics():
    offline = state["metrics"]
    return {"live": state["log"].summary(),
            "offline": {"test": offline["test"], "retrieval": offline["retrieval"], "rag": offline["rag"],
                        "latency_ms_per_report_cpu": offline["latency_ms_per_report_cpu"],
                        "model_selection_val_macro_f1": offline["model_selection_val_macro_f1"],
                        "trained_at": offline["trained_at"]},
            "vision": state["vision_metrics"]}


@app.get("/drift")
def drift():
    texts = state["recent_texts"]
    if len(texts) < 20:
        raise HTTPException(400, "Need at least 20 recent triage requests - try /drift/simulate")
    return state["monitor"].check(texts, state["model"].predict_batch(texts))


@app.get("/drift/simulate")
def drift_simulate(batch: str = "new_project"):
    """Score a batch from a new project type (solar / EV / battery) and compare to the reference."""
    if batch == "new_project":
        with open(DRIFT_CSV, encoding="utf-8") as f:
            texts = [r["text"] for r in csv.DictReader(f)]
    else:
        from sitesense.train import load_csv, time_split
        from sitesense.config import REPORTS_CSV
        texts = [r["text"] for r in time_split(load_csv(REPORTS_CSV))[2]]
    return state["monitor"].check(texts, state["model"].predict_batch(texts))
