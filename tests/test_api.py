import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json()["status"] == "ok"


def test_triage_endpoint(client):
    r = client.post("/triage", json={"text": "temporary power lead lying in water at basement B1"})
    assert r.status_code == 200
    body = r.json()
    assert body["category"] == "Electrical"
    assert body["latency_ms"] < 500


def test_triage_validation(client):
    assert client.post("/triage", json={"text": ""}).status_code == 422


def test_batch_and_metrics(client):
    texts = ["paint scuffed on wall in bedroom"] * 5
    assert len(client.post("/triage/batch", json={"texts": texts}).json()["results"]) == 5
    live = client.get("/metrics").json()["live"]
    assert live["triage_requests"] >= 5


def test_ask_endpoint(client):
    body = client.post("/ask", json={"question": "At what wind speed should crane lifts stop?"}).json()
    assert body["mode"] in {"extractive", "llm"}
    assert body["sources"][0]["chunk_id"] == "05_plant_and_equipment#crane-lifts"


def test_drift_simulation(client):
    assert client.get("/drift/simulate?batch=new_project").json()["status"] == "ALERT"
    assert client.get("/drift/simulate?batch=heldout").json()["status"] == "OK"


def test_feedback(client):
    r = client.post("/feedback", json={"text": "tile cracked", "predicted_category": "Finishes",
                                       "predicted_severity": "Low", "correct_category": "Finishes",
                                       "correct_severity": "Low"})
    assert r.json()["status"] == "recorded"
