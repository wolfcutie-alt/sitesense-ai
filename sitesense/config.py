"""Central configuration. Everything tunable lives here so it is versioned with the code."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
KB_DIR = DATA_DIR / "knowledge_base"
ARTIFACT_DIR = Path(os.getenv("SITESENSE_ARTIFACTS", ROOT / "artifacts"))
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

REPORTS_CSV = DATA_DIR / "reports.csv"
DRIFT_CSV = DATA_DIR / "drift_batch.csv"
QA_EVAL = DATA_DIR / "qa_eval.json"

SEVERITIES = ["Low", "Medium", "High", "Critical"]
RANDOM_STATE = 42

# Human-in-the-loop routing
CATEGORY_CONFIDENCE_THRESHOLD = 0.60   # below this, a person confirms the category
CRITICAL_TARGET_RECALL = 0.95          # we tune the Critical threshold to hit this recall

# RAG
RETRIEVAL_TOP_K = 4
ABSTAIN_MIN_SCORE = 0.12               # min dense cosine of best chunk before we answer
LLM_MODEL = os.getenv("SITESENSE_LLM_MODEL", "claude-opus-5-5")
# SITESENSE_LLM: auto (Claude if credentials, else local Ollama if running) | claude | ollama | off
LLM_BACKEND = os.getenv("SITESENSE_LLM", "auto").lower()
LLM_ENABLED = LLM_BACKEND != "off"
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not OLLAMA_HOST.startswith("http"):
    OLLAMA_HOST = "http://" + OLLAMA_HOST
OLLAMA_HOST = OLLAMA_HOST.replace("0.0.0.0", "127.0.0.1")  # a server bind address isn't a client target
OLLAMA_MODEL = os.getenv("SITESENSE_OLLAMA_MODEL", "qwen3:8b")
OLLAMA_TIMEOUT_S = float(os.getenv("SITESENSE_OLLAMA_TIMEOUT", "120"))  # first call loads the model

# Monitoring
PSI_ALERT = 0.2                        # population stability index alert level
OOV_ALERT_DELTA = 0.05                 # alert if out-of-vocabulary rate rises by > 5 pts
