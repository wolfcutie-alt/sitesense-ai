# SiteSense AI: construction defect & safety report intelligence

> An end-to-end ML system that **triages free-text site reports** (category, severity, routing),
> **detects cracks in site photos** (MobileNetV3 served with ONNX Runtime),
> **answers safety questions from the site manual with citations** (hybrid-retrieval RAG), and
> **monitors itself for drift** in production. It is built to show the whole ML engineering lifecycle,
> not only a model in a notebook.

![stack](https://img.shields.io/badge/python-3.12-blue) ![tests](https://img.shields.io/badge/tests-44%20passing-brightgreen) ![latency](https://img.shields.io/badge/latency-~4ms%2Freport-orange)

## The real-world problem

On a mid-size construction project, site staff log **hundreds of defect and safety reports a week**.
They type them on phones, in a hurry, using shorthand. For example: *"pls check - cracking near the column lvl 6, getting wider??"*.
Today a site manager reads each one and decides:

1. **What is it?** (structural, electrical, waterproofing…) → which trade fixes it
2. **How serious is it?** (Low → Critical) → how fast it must be dealt with
3. **What does our procedure say?** → the answer is somewhere in a 100-page site manual

This step is slow. It is also inconsistent: reports wait in a queue, and **a Critical hazard in a pile of paint scuffs can be missed**.
SiteSense automates the routine reports and escalates the dangerous or uncertain ones to a person.

## What it does

| Capability | How | Result on held-out data |
|---|---|---|
| **Category triage** (8 trades) | TF-IDF word + char n-grams → logistic regression (chosen against 3 baselines) | **0.963 macro-F1**, 96.2% accuracy, ECE 0.026 (well calibrated) |
| **Severity triage** (Low/Med/High/Critical) | Same features; **Critical threshold tuned for recall** + deterministic safety-rule floor | **Critical recall 0.90 → 0.96**, 0 Critical reports triaged below High |
| **Human-in-the-loop routing** | Auto-assign only if confident and not Critical; otherwise human review | **81% of reports auto-assigned at 95.9% accuracy** |
| **Explainability** | Per-prediction term contributions (tf-idf × class weight) | Shown in UI for every report |
| **Site-manual Q&A (RAG)** | Structure-aware chunking → BM25 + LSA embeddings → Reciprocal Rank Fusion → Claude, local Ollama model, or extractive fallback, with citations | Recall@3 0.97, **100% abstention on off-topic questions** |
| **Guardrails** | PII redaction, prompt-injection screening, input limits, "answer only from sources" | Injected prompts are never sent to the LLM |
| **Photo crack detection** | ImageNet-pretrained MobileNetV3-Small, frozen backbone + logistic-regression head (chosen over full fine-tuning on corrupted validation), exported to ONNX, tiled inference for full-size photos | **98.8% recall, 99.97% precision** on 8,000 test photos; ~4 ms per patch, 84 ms p95 per 12 MP photo |
| **Drift monitoring** | Label-free: prediction PSI, out-of-vocabulary rate, confidence drop | Catches a new project type where accuracy fell **96% → 65%**, without any labels |
| **MLOps** | Chronological splits, model card, CI quality gate, Docker, feedback loop, request logging | Trains + evaluates in ~7 s on a laptop CPU |

## Architecture

```
                ┌──────────────────────────── FastAPI (app/main.py) ─────────────────────────────┐
 site report ──▶│ guardrails ─▶ TriageModel ─▶ safety rules ─▶ router ──▶ auto-assign / human   │──▶ JSONL request log
                │   (PII,        (category +     (never          (confidence,                     │      │
                │  injection)    severity,        under-triage)   Critical)                      │      ▼
                │                explanation)                                                    │  /metrics  /drift
 question ─────▶│ guardrails ─▶ HybridRetriever (BM25 ⊕ LSA, RRF) ─▶ abstain? ─▶ Claude │ extractive │
                │                                                         grounding score, citations│
 photo ────────▶│ upload checks ─▶ tiles ─▶ CrackDetector (ONNX Runtime) ─▶ unfamiliar? uncertain? ─▶ auto / human │
 reviewer ─────▶│ /feedback ─▶ feedback.jsonl ─▶ next retrain                                      │
                └─────────────────────────────────────────────────────────────────────────────────┘
 offline: data/generate_data.py ─▶ sitesense/train.py (select, tune, evaluate) ─▶ artifacts/ ─▶ quality_gate (CI)
         data/download_vision_data.py ─▶ sitesense/vision_train.py (PyTorch) ─▶ artifacts/vision/*.onnx ─▶ quality_gate (CI)
```

## Quick start (Windows)

```powershell
.\run.ps1
```

Then open http://127.0.0.1:8000 (dashboard) or http://127.0.0.1:8000/docs (OpenAPI).

Manual steps / other OS:

```bash
python -m venv .venv && .venv/Scripts/activate      # (source .venv/bin/activate on mac/linux)
pip install -r requirements.txt
python data/generate_data.py        # 4,000 reports + 400 drift reports
python -m sitesense.train           # select models, tune, evaluate, write artifacts/ + MODEL_CARD.md
python -m sitesense.quality_gate    # CI release gate
python -m pytest -q                 # 44 tests
uvicorn app.main:app --port 8000
```

**Photo model:** the trained ONNX model ships in `artifacts/vision/`, so serving needs only ONNX Runtime. To retrain it
(about 30 min on a 4-core CPU; downloads ~250 MB of public data):

```bash
pip install -r requirements-vision.txt
python data/download_vision_data.py
python -m sitesense.vision_train
```

Docker: `docker build -t sitesense . && docker run -p 8000:8000 sitesense`

**Optional LLM answers:** the Q&A works fully offline (extractive mode). To get Claude-written answers, run `ant auth login` or set
`ANTHROPIC_API_KEY` before starting. The app uses `claude-opus-5-5` at low effort and turns on server-side refusal fallback.
If credentials are missing, the API fails or a request is refused, it falls back to extractive answers automatically.

**Local model (no API key, nothing leaves the machine):** install [Ollama](https://ollama.com), run `ollama pull qwen3:8b`,
and start the app. With no Claude credentials, `auto` mode finds the local server and uses it. If Ollama is down, the app
falls back to extractive answers. The first answer is slow while Ollama loads the model (about 20 s on an Arc A750);
after that, answers take about 3 s.

| Setting | Values | Default |
|---|---|---|
| `SITESENSE_LLM` | `auto` (Claude, then Ollama, then extractive), `claude`, `ollama`, `off` | `auto` |
| `SITESENSE_OLLAMA_MODEL` | any pulled Ollama chat model, e.g. `llama3.2`, `mistral` | `qwen3:8b` |
| `OLLAMA_HOST` | Ollama server URL | `http://127.0.0.1:11434` |
| `SITESENSE_OLLAMA_TIMEOUT` | seconds | `120` |

## Project layout

```
data/generate_data.py      realistic synthetic site reports (typos, shorthand, label noise, imbalance, drift batch)
data/knowledge_base/       7 site-standard documents the assistant answers from
data/qa_eval.json          35 labelled questions → relevant section (retrieval eval set)
sitesense/triage.py        features, candidate models, threshold tuning, safety rules, routing, explanations
sitesense/retrieval.py     chunking, BM25 (from scratch), LSA embedder, RRF fusion, retrieval metrics
sitesense/rag.py           grounded answering: Claude / extractive, abstention, grounding score
sitesense/guardrails.py    PII redaction, prompt-injection detection
sitesense/monitoring.py    PSI, OOV drift, request log + live metrics
sitesense/train.py         end-to-end training & evaluation → artifacts/metrics.json, MODEL_CARD.md
sitesense/vision.py        photo serving: upload checks, tiling, ONNX Runtime inference, OOD check, routing
sitesense/vision_train.py  photo model: candidates, selection, thresholds, ONNX export, robustness + shift evals
sitesense/quality_gate.py  blocks a release that regresses on business metrics
data/download_vision_data.py  fetches the public crack datasets (not committed)
artifacts/vision/          crack_detector.onnx, OOD stats, thresholds, metrics, VISION_MODEL_CARD.md
app/main.py, app/static/   REST API + dashboard
tests/                     unit + API tests (no paid API calls)
INTERVIEW_GUIDE.md         how to present this project + interview Q&A
```

## Key engineering decisions (and why)

1. **Chronological train/val/test split.** Random splits leak future vocabulary into training and overstate accuracy. Training on the past and testing on the future matches how the model is used in production.
2. **Linear model over a transformer, on purpose.** The best linear model is within noise of the others (val macro-F1 0.975). It runs in about 4 ms on CPU, retrains in seconds and explains every prediction. The ~4% label noise caps how accurate any model can be on this data, so a bigger model would mostly learn to fit the noise.
3. **Character n-grams.** Site reports contain typos ("EXPOSDE LIVE CONDUCTRS") and shorthand ("lvl", "subbie"). Char 3–5-grams make the model robust to both, and a test checks this.
4. **Optimise the metric the business cares about.** Missing a Critical hazard costs far more than a false alarm. The Critical threshold is tuned on validation data to reach 95% recall. Test recall rose from 0.90 to 0.96 while precision fell from 0.93 to 0.90.
5. **Defence in depth.** Deterministic safety rules (falls, live conductors, gas) act as a severity *floor* on top of the model. ML is probabilistic, and some errors are unacceptable.
6. **Human-in-the-loop by design.** Critical, low-confidence or rule-triggered reports go to a person. Reviewer corrections are logged through `/feedback` as new training labels.
7. **Hybrid retrieval with RRF.** BM25 handles exact terms (e.g. "RCD", "4:1", "SSM-02"). Embeddings handle paraphrase. RRF fuses the two rankings without score normalisation.
8. **RAG that knows when to stay silent.** If retrieval is weak, it abstains instead of guessing (100% on off-topic questions). Answers must cite sources, and a grounding score is reported for each answer.
9. **Label-free drift detection.** Production labels arrive late. On a solar/EV project batch, PSI = 0.41, OOV rose from 1.1% to 21.4% and confidence fell from 0.95 to 0.63. Accuracy on that batch had dropped to 65%.
10. **CI quality gate.** A model is only released if macro-F1 ≥ 0.90, Critical recall ≥ 0.95, auto-assign accuracy ≥ 0.93, retrieval R@3 ≥ 0.90, off-topic abstention = 100% and latency ≤ 25 ms.

### Photo model decisions

11. **Pretrained backbone, small model, CPU serving.** MobileNetV3-Small (2.5M parameters, 3.7 MB as ONNX) runs in about 4 ms per patch on CPU, so the API needs no GPU.
12. **Select on corrupted validation, not clean validation.** Both candidates scored ~0.999 on clean validation, so it could not separate them. Under blur, low light, JPEG, low resolution, rotation and noise, the frozen backbone held up better (mean F1 0.992 vs 0.979). Full fine-tuning had learned this dataset's look. The frozen backbone also trains in 97 s instead of 22 min.
13. **ONNX Runtime for serving.** The API image doesn't carry PyTorch. A CI check confirms the exported model matches PyTorch (max difference 8e-6).
14. **Tile big photos.** The model was trained on 227 px close-ups. Shrinking a 4,000 px photo makes a crack vanish or creates false alarms: on wide test photos with one crack, naive resizing scored F1 0.78 vs 0.99 for tiling. Tiles that fire are returned, which gives coarse localisation for free.
15. **Unfamiliar photos go to a person.** A Mahalanobis distance on the backbone's features flags screenshots, flat colours and other non-concrete images, judged per tile so full-size photos aren't flagged for their scale.
16. **Evaluate the served artifact.** Every test number is measured on the exported ONNX model through the same code the API runs, including a dataset the model never saw.

## Error analysis: one worked example

The demo question *"Someone fell off a ladder, what do we do?"* retrieved the **Ladders** section instead of **After a fall**.
The cause: "fell" is an irregular past tense, which a suffix stemmer can't map to "fall". I added irregular-verb normalisation,
and Recall@3 rose from 0.943 to 0.971. Top-1 still returns *Ladders*, because "ladder" is the strongest lexical match.
**Next fix:** a cross-encoder re-ranker over the top 10 results, measured on this same harness.
Caveat: the eval set is small (35 questions) and I used it for this error analysis, so the improvement is optimistic.
A fresh held-out question set is needed before claiming it.

## Honest limitations

- **Photo model under domain shift.** On a second crack dataset from a different source, the model still ranks photos almost perfectly (AUC 0.999), but the threshold tuned on the training source is too strict: recall falls from 98.8% to 71.4%, and the unfamiliar-photo check flags only 1.2% of those photos. Re-tuning just the threshold on 50 labelled photos from the new source restores recall to 97.2% on average (worst of 50 draws: 89.2%). Every new site or camera type needs that calibration step. See `artifacts/vision/VISION_MODEL_CARD.md`.
- The photo model is binary (crack / no crack). It doesn't measure width or judge structural significance, and the training images are easy, well-lit close-ups.

- **Synthetic data.** Real defect logs are confidential, so the generator simulates their hard properties: noisy text, overlapping vocabulary, context-dependent severity, class imbalance, label noise and a drifted batch. Expect lower accuracy on real data, and re-validate before any use.
- On this small, keyword-heavy manual, BM25, LSA and hybrid retrieval score the same. Hybrid retrieval is insurance for paraphrased questions. A neural embedder (e.g. a sentence-transformer, behind the same `Embedder` interface) would be the next experiment.
- The local Ollama path (`qwen3:8b`) was tested live. The Claude answer path was not, because there were no API credentials in this build environment. Both fall back to extractive mode on errors, and the tests cover that fallback.
- An 8B local model follows the "cite every claim" rule well in spot checks, but it has not been put through a faithfulness eval. The grounding score is reported for every answer for this reason.
- The site manual content is illustrative. It is not WorkSafe guidance or the NZ Building Code.

## What I'd do next in production

Add a cross-encoder re-ranker and a neural embedder, then A/B test them against the current retriever. Compare them on an LLM-as-judge faithfulness eval using a fresh question set.
Use active learning: send the most uncertain reports to reviewers first.
Use confident-learning to find mislabelled training rows.
Add a model registry (MLflow) and shadow-deploy new models before promoting them.
Move the request log to a warehouse with a scheduled drift job, and alert in Slack.
For photos: a per-site calibration workflow (label 50 photos, re-tune the threshold, gate on recall), labelled real site photos,
and a segmentation model for crack width once there is width-labelled data.
