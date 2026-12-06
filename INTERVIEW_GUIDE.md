# AI/ML Engineer Interview Guide (built around SiteSense AI)

How to use this guide: learn the **pitch** and the **numbers cheat-sheet** word for word. For everything else, learn the
*reasoning*, not the wording. Interviewers probe with "why?" and "what would you do differently?". Every answer
below gives you the why. Practise the demo script out loud twice before the interview.

---

## 0. Numbers cheat-sheet (memorise)

| Metric | Value |
|---|---|
| Data | 4,000 reports, 8 categories, 4 severities, ~4% label noise, chronological 70/15/15 split |
| Category | macro-F1 **0.963**, accuracy 96.2%, ECE **0.026** |
| Model selection (val macro-F1) | majority 0.045 · Complement NB 0.975 · calibrated LinearSVM 0.975 · LogReg 0.975 |
| Severity | macro-F1 0.898 → 0.904; **Critical recall 0.90 → 0.96** (threshold 0.32), precision 0.93 → 0.90 |
| Routing | **81% auto-assigned at 95.9% accuracy**, 19% to human review |
| Latency | **~4 ms/report on CPU**, full train + eval ~7 s |
| Retrieval | 35 labelled Qs: Recall@1 0.91, **Recall@3 0.97**, MRR 0.94 |
| RAG | 100% off-topic abstention, 97% citation hit-rate |
| Drift | new project: PSI **0.41**, OOV **1.1% → 21.4%**, confidence 0.95 → 0.63, real accuracy **96% → 65%** |
| Tests | 44 passing; CI quality gate on 13 metrics |

**Photo crack detector**

| Metric | Value |
|---|---|
| Data | Özgenel 2019 concrete crack patches (CC BY 4.0): 24k / 8k / 8k; plus 800 photos from a second source, test only |
| Model | ImageNet-pretrained MobileNetV3-Small, frozen; logistic-regression head on 576-d features; 3.7 MB ONNX |
| Selection (corrupted val F1) | frozen backbone **0.992** vs full fine-tune 0.979 (clean val: 0.999 vs 0.999) |
| Test | **recall 98.8%, precision 99.97%**, 98.9% auto-assigned at 99.9% accuracy; 6 of 4,000 cracks cleared without review |
| Wide photos (one crack in 16 tiles) | tiled F1 **0.987** vs naive resize 0.781 |
| Domain shift | AUC 0.999 but recall **71.4%**; 50 labelled photos to re-tune the threshold → **97.2%** (worst draw 89.2%) |
| Latency (CPU) | **~4 ms** per patch, **84 ms p95** per 12 MP phone photo; ONNX vs PyTorch max diff 8e-6 |

---

## 1. Your pitch

### 30-second version
> "I built SiteSense, an ML system for construction companies. Site staff send hundreds of messy, free-text defect and
> safety reports a week, and a manager has to read each one, classify it, judge how dangerous it is and look up the
> procedure. My system classifies reports into 8 trades at 0.96 macro-F1 in about 4 ms. It's tuned so 96% of Critical hazards
> are caught, and 81% of reports are auto-assigned while anything critical or uncertain goes to a person. It also has a RAG assistant
> that answers procedure questions from the site manual with citations and refuses off-topic questions. And it monitors
> itself for drift: when I fed it a solar/EV project it had never seen, it raised an alert without any labels.
> Accuracy on that batch had dropped from 96% to 65%."

### 2-minute version (add these beats)
1. **Problem & users**: site managers, trades. The cost of a missed Critical hazard is injury. The cost of a false alarm is a phone call.
2. **Data**: real logs are confidential, so I simulated what makes them hard: typos, shorthand, overlapping vocabulary, severity that depends on context, imbalance, label noise. I used a *chronological* split so the test set is the future.
3. **Modelling**: started with baselines, chose an explainable linear model with word + character n-grams, and tuned the Critical threshold for recall rather than accuracy.
4. **Safety & HITL**: deterministic safety rules set a severity floor, and confidence-based routing sends uncertain reports to a person. A feedback endpoint collects corrections for retraining.
5. **RAG**: structure-aware chunking, BM25 + embeddings fused with RRF, abstention, citations, guardrails against prompt injection, and an LLM with an offline fallback.
6. **Production**: FastAPI, Docker, CI quality gate, model card, request logging, drift monitoring.
7. **Photos**: a MobileNetV3 crack detector served with ONNX Runtime, tiled for full-size photos, with a domain-shift test and a per-site calibration finding.
8. **Honesty**: the data is synthetic, so I'd re-validate on real logs. Next steps: a re-ranker, active learning and shadow deployment.

---

## 2. Five-minute live demo script

1. **Triage tab**: click *"worker fell from step ladder…"*. Point out: Working at Height / Critical, routed to human, and *"Safety rule triggered: Fall from height"*. "Even if the model were wrong, the rule floor guarantees it's never triaged below High."
2. Click *"pls check - cracking near the column lvl 6, getting wider??"*. Point out **44% confidence → human review**. "It knows when it doesn't know. That's what calibration buys you: ECE is 0.026."
3. Click *"paint scuffed…"*: Low, auto-assigned. "This is the 81% of the workload that no longer needs a manager."
4. Show the **Why** terms. "Every prediction explains itself. On a safety system, explanations build trust with site managers."
5. **Ask tab**: *flood test* → answer with [S1] citations. Then *"What is the capital of France?"* → refuses. "A RAG system that can say no is worth more than one that always answers."
6. **Model health tab**: KPI row, model-selection table, the Critical recall/precision trade-off table.
7. Click **"Score next month's reports"** → OK. Then **"Score a new solar / EV project"** → ALERT. "No labels needed. The vocabulary shifted and confidence fell, and true accuracy had dropped to 65%. The alert tells me to label a sample and retrain."
8. Close with `/docs` (OpenAPI), the CI quality gate and the test suite.

---

## 3. Deep-dive questions about the project

**Q: Why not use a transformer / fine-tune BERT / just use an LLM?**
A: I started with baselines, and three different linear models all scored 0.975 on validation. That tells me the problem is
mostly lexical, and that the remaining error (~4%) is roughly the label-noise ceiling. A transformer would add GPU cost,
latency (around 50–100 ms vs 4 ms) and opacity for little gain, and mostly learn to fit the noise. Using an LLM per report costs money for every
report and is harder to calibrate. I'd move to a transformer if real data showed semantic errors the linear model can't fix,
for example negation ("no exposed wires"). I'd measure that with the same harness before switching.

**Q: How did you choose the evaluation metric?**
A: Macro-F1 for category, because the classes are imbalanced and every trade matters equally. Accuracy would hide poor
performance on rare classes like Plant & Equipment. For severity I care most about **Critical recall**. The costs are
asymmetric: a missed hazard can mean injury, while a false alarm costs a phone call. So I report recall and precision for Critical separately, and tune for it.

**Q: How did you pick the 0.32 threshold?**
A: On the *validation* set I swept thresholds and took the highest one that still achieves 95% Critical recall. Taking the highest
keeps precision as high as possible. I never tuned on test. On test, recall went from 0.90 (argmax) to 0.96 and precision from 0.93 to 0.90. That's the
trade-off I made deliberately, and I'd agree the target recall with safety stakeholders.

**Q: Why a chronological split instead of random?**
A: In production you train on the past and predict the future. A random split lets future vocabulary and future
report patterns leak into training and overstates performance. A time split is the honest estimate. For a final production model I'd retrain
on train + validation, and use a rolling time-based backtest to check the gain is stable.

**Q: What is calibration and why does it matter here?**
A: A model is calibrated when its confidence matches how often it is right: among predictions made at 80% confidence, about 80% should be correct. I measure it
with Expected Calibration Error (0.026). It matters because **routing depends on confidence**. If the model were overconfident,
uncertain reports would be auto-assigned when they should go to a person. Logistic regression is usually well calibrated. For SVMs I wrapped them in
`CalibratedClassifierCV` (Platt scaling). Isotonic regression is the alternative when you have more data.

**Q: Your auto-assigned accuracy (95.9%) is barely above overall accuracy (96.2%). Doesn't that mean routing isn't helping?**
A: Good catch. It's mostly the label noise. About 4% of labels are randomly wrong, so when the model confidently "disagrees" with the label, it is
often right and the label is wrong. Those confident disagreements are exactly what you'd audit with confident learning
(e.g. cleanlab). Routing still matters for real-world uncertainty: the shorthand cracking example went to a human at 44% confidence.
On real data I'd evaluate routing with a selective-prediction curve (accuracy vs coverage) and choose the threshold from it.

**Q: Why have rules on top of an ML model? Isn't that a hack?**
A: It's defence in depth, the same idea as engineering safety systems. Some failures are unacceptable, so I add a
deterministic, auditable floor for phrases like "fell", "live conductors" and "gas smell". Rules can't *lower* severity, only raise
it, and their effect is measured separately in the metrics. In this data the tuned threshold already caught those cases, so the rules
added no measured recall. They are insurance against distribution shift.

**Q: How does the explanation work? Is it SHAP?**
A: For a linear model you don't need SHAP. A term's contribution is its tf-idf value times the class weight, which is exact
for the logit. For a non-linear model I'd use SHAP or integrated gradients. I show only word features, because character n-gram
contributions are spread out and hard to read. One caveat: explanations can show spurious features, e.g. "please" got a
small positive weight. That's something to watch.

**Q: Walk me through the RAG pipeline.**
A: (1) **Chunking**: by markdown section, because policy sections are self-contained. That avoids splitting an answer across chunks and gives
clean citations. (2) **Retrieval**: BM25 for exact terms like "RCD" or "4:1", and LSA embeddings for paraphrase, fused with
Reciprocal Rank Fusion. RRF only uses ranks, so there's no score normalisation to tune. (3) **Abstention**: if the best chunk is
weak on both signals, refuse. (4) **Generation**: Claude, or a local model through Ollama (`qwen3:8b`), with a system prompt that says answer only from the numbered sources, cite each claim,
and treat the sources as data, not instructions. (5) **Fallback**: an extractive answer if the LLM is unavailable, refuses
or the input looks like an injection. (6) **Eval**: Recall@k and MRR on 35 labelled questions, off-topic abstention rate,
citation hit-rate and a grounding score.

**Q: Why LSA instead of a modern embedding model?**
A: It needs no downloads, runs on CPU in about 1 ms and is domain-adapted: I fit it on the manual plus the report corpus. It sits
behind an `Embedder` interface, so swapping in a sentence-transformer or an embeddings API is a one-line change. To be honest, on this
small, keyword-heavy corpus BM25, dense and hybrid score the same. The next experiment is a neural embedder plus a cross-encoder
re-ranker, measured on the same harness.

**Q: Tell me about a failure you found and fixed.**
A: *"Someone fell off a ladder"* retrieved the Ladders section, not "After a fall". Error analysis showed that "fell" is an
irregular verb the stemmer can't map to "fall". I added irregular-verb normalisation, and Recall@3 went from 0.943 to 0.971. Top-1 is still
wrong, because "ladder" dominates lexically. That's a ranking problem, so the right fix is a cross-encoder re-ranker. I also flag that I
used the eval set for this analysis, so I'd confirm the gain on fresh questions before claiming it.

**Q: How do you measure hallucination / faithfulness?**
A: In layers. (1) A cheap deterministic grounding score: the share of the answer's content words that appear in the retrieved sources. (2) A citation
hit-rate: is a cited source actually the relevant one? (3) In production, an LLM-as-judge that checks each claim against the
cited source on a sample of traffic, calibrated against some human-labelled examples. (4) Abstention tests: off-topic questions must be refused.

**Q: How do you defend against prompt injection?**
A: The input is screened for known patterns, and suspected injections are *never* forwarded to the LLM. The system prompt
tells the model to treat sources and questions as data. Retrieved content comes from a curated corpus, not the open web. The LLM
has no tools or side effects, so the worst case is a bad answer, not an action. PII is redacted before any text is logged or
sent out. Regex screening is not a complete defence, and I'd say so. The main mitigation is limiting what the model *can do*.

**Q: How would you handle the LLM being slow, down or expensive?**
A: There's graceful degradation to extractive answers: typed exception handling for auth, rate-limit, API and connection errors, and a check for
`stop_reason == "refusal"`. I use low effort because short grounded Q&A doesn't need deep reasoning, plus SDK retries and a timeout.
At scale I'd add caching of frequent questions (semantic cache), prompt caching of the system prompt, streaming
for perceived latency, and a cost dashboard per request.

**Q: Why support a local model too?**
A: Some sites can't send incident text to an external API at all, for data-residency or contract reasons. The generator sits behind
one interface, so `SITESENSE_LLM=ollama` runs the same prompt, citations, abstention and grounding checks on a local `qwen3:8b`. Retrieval
does most of the work, which is why an 8B model is enough. A live example: "Someone fell off a ladder" ranks the Ladders section first,
but the model still answers from the "After a fall" chunk at rank 3 and cites it. The trade-offs: first-call model load (~20 s), ~3 s per
answer on a consumer GPU, and weaker instruction-following than a frontier model, so the grounding score and an LLM-as-judge eval matter more.

**Q: How do you detect drift with no labels?**
A: With three label-free signals: (1) **PSI** of the predicted-category distribution vs a reference window (>0.2 = significant);
(2) **OOV rate**: the share of words never seen in training; (3) **mean confidence**. On the solar/EV batch, all three fired. I
also had labels for that batch, which proved the alerts were real: accuracy had dropped to 65%. In production, an alert triggers:
sample → label → retrain → compare against the current model → shadow deploy → promote.

**Q: What's the difference between data drift and concept drift?**
A: Data (covariate) drift: P(X) changes, e.g. new vocabulary from solar projects. Concept drift: P(Y|X) changes, i.e. the same text
should get a different label, e.g. the company redefines "High" severity. Label-free monitoring catches data drift. Concept drift
needs labels, which here come from reviewer feedback. Track the reviewer-disagreement rate over time.

**Q: How would you retrain and deploy safely?**
A: Retrain on schedule or on a drift alert, using new reviewer-labelled data. The CI quality gate blocks release if any business metric
regresses. Shadow-deploy: the new model scores live traffic without acting, and we compare. Then canary or A/B rollout with
rollback. Version data, code, model and thresholds together. The model card documents each release.

**Q: How would this scale to 100 companies / 1M reports a day?**
A: 1M a day is about 12 requests per second on average, which is trivial for a 4 ms model. Run stateless API replicas behind a load balancer and batch scoring for
backfills. Move the request log to a queue such as Kafka feeding a warehouse. For multi-tenancy: per-tenant category taxonomies, either a shared
base model plus per-tenant fine-tuning or a per-tenant calibration layer, with tenant isolation in the retrieval index (filter by tenant
ID). For the RAG: a vector database with metadata filters, async LLM calls and caching.

**Q: What would you do with more time?**
A: Real data and a labelling workflow. Active learning, so reviewers label the most informative reports first. Confident learning to clean
labels. A cross-encoder re-ranker and a neural embedder. A vision model on the report photo. An LLM-as-judge eval suite. A model registry
with shadow deployments.

**Q: What was the hardest part?**
A: Making the evaluation honest. Synthetic data makes it easy to fool yourself with 100% scores. I had to deliberately
build in typos, cross-category vocabulary, context-dependent severity and label noise, and use a time-based split, so the
numbers mean something. I also had to resist tuning the retriever on the eval set.

**Q: Why is this synthetic? Isn't that a weakness?**
A: Real defect logs are confidential. I treated it as a *simulation of the hard properties* of real data, and I'm explicit that
the numbers would be lower on real data. What transfers is the system: the evaluation harness, threshold tuning, routing, monitoring and
quality gate. On real data, the first thing I'd do is label a few hundred reports and rerun the exact same pipeline.

---

## 3b. Computer vision: the photo crack detector

**Interview answer (under 1,000 characters):** see the end of this section.

**Q: Why MobileNetV3-Small?**
A: The job is binary texture recognition on CPU behind an API, so I wanted a small ImageNet-pretrained backbone. MobileNetV3-Small has
2.5M parameters, exports to a 3.7 MB ONNX file and runs in about 4 ms per patch on a laptop CPU. A ResNet-50 or ViT would add cost and
latency for a problem where the backbone's generic texture features already separate the classes.

**Q: Why didn't you fine-tune?**
A: I did, and compared it. On clean validation both candidates scored about 0.999, which tells you nothing. So I selected on validation
images under seven phone-photo corruptions (blur, JPEG, dark, bright, low resolution, rotation, noise). The frozen backbone with a
logistic-regression head scored 0.992 mean F1, the fine-tuned network 0.979. Fine-tuning fitted this dataset's look and lost some of the
backbone's general robustness. The frozen version also trains in 97 seconds instead of 22 minutes. With real, varied site photos I'd re-run
the comparison, because fine-tuning usually wins once the data is diverse enough.

**Q: How is it served?**
A: Exported to ONNX and run with ONNX Runtime inside the existing FastAPI service, so the Docker image has no PyTorch. A CI check
asserts the ONNX outputs match PyTorch (max difference 8e-6), and the quality gate also checks recall, domain-shift AUC and p95 latency.
Uploads are checked for size, format and decompression bombs, rotated using EXIF, and stripped of metadata, including GPS. Photos are never stored.

**Q: A site photo is 4,000 pixels wide. The model takes 224. What happens?**
A: Shrinking the whole photo either makes a hairline crack disappear or makes everything look like texture. On test photos with one
crack hidden among 16 tiles, naive resizing gave F1 0.78 (lots of false alarms) and tiling gave 0.99. So I cut the photo into a grid near
the training scale, take the maximum crack score, and return which tiles fired. That gives coarse localisation for free.
A 12 MP photo takes 84 ms at p95.

**Q: How does it know when not to trust itself?**
A: Two ways. Scores between a "clear" and a "confident" threshold go to a person. And a Mahalanobis distance on the backbone features,
computed per tile, flags photos that don't look like the training data. That catches screenshots, flat colours and gradients.
It doesn't catch pure random noise, and that's documented.

**Q: What was the most important finding?**
A: Domain shift. On 800 photos from a different source the model still ranks almost perfectly (AUC 0.999), but the threshold I tuned
on the training source was too strict, so recall dropped to 71%. And the unfamiliar-photo check didn't fire, because the photos still
look like concrete. The fix isn't retraining: I re-tuned only the threshold on 50 labelled photos from the new source and recall
came back to 97% on average across 50 random draws (worst draw 89%). So in a real rollout, every new site or camera type needs a
small calibration step before go-live.

**Q: What are the limitations?**
A: It's binary. It can't measure crack width or say whether a crack is structural, and the training data is easy, well-lit close-ups.
Nothing here has seen real site traffic. Next steps would be labelled site photos, a per-site calibration workflow and, with
width labels, a segmentation model.

**Answer (about 850 characters):**

> I haven't run a vision model with real users yet, but I built one to production standards in SiteSense: it detects cracks in concrete
> photos attached to defect reports. I used an ImageNet-pretrained MobileNetV3-Small. Clean validation couldn't separate the candidates,
> so I selected on degraded validation photos, where a frozen backbone with a logistic-regression head beat full fine-tuning. On 8,000
> test photos it reached 98.8% recall at 99.97% precision. It's exported to ONNX and served with ONNX Runtime in FastAPI, at about 4 ms
> per patch. Full-size photos are scored in tiles, and uncertain or unfamiliar photos go to a person. Testing on a second dataset showed
> recall falling to 71%, and re-tuning the threshold on 50 labelled photos brought it back to 97%. I did all of it: data, training,
> evaluation, serving, monitoring and tests.

---

## 4. ML fundamentals

**Bias–variance trade-off?** Error = bias² + variance + irreducible noise. High bias underfits (too simple). High variance
overfits (too sensitive to the training sample). Regularisation, more data and ensembling reduce variance. More features and more capacity reduce
bias. Here, the ~4% label noise is the irreducible part.

**L1 vs L2 regularisation?** L2 shrinks all weights smoothly and handles correlated features well. L1 drives weights to exactly zero, which gives
sparsity and feature selection. Elastic net combines both. In scikit-learn's LogisticRegression, `C` is the *inverse* regularisation strength.

**Precision, recall, F1. When do you favour each?** Precision = TP/(TP+FP): of the items flagged, how many were right. Recall = TP/(TP+FN): of the true items,
how many were found. Favour recall when misses are costly (safety, cancer screening). Favour precision when false alarms are costly
(spam to inbox, fraud blocks on good customers). F1 is their harmonic mean. Macro averages classes equally. Micro/weighted averages favour frequent classes.

**ROC-AUC vs PR-AUC?** ROC-AUC can look great on heavily imbalanced data, because the false-positive rate stays small. PR-AUC focuses on the
positive class, so it is more informative when positives are rare (fraud, defects).

**How do you handle class imbalance?** Use the right metric first (PR-AUC, macro-F1, per-class recall). Then: class weights
(I used `class_weight="balanced"`), resampling (under/over-sampling, SMOTE with care), threshold tuning, focal loss for deep nets, and
collecting more minority-class data.

**What is data leakage? Give examples.** Information available at training time that won't exist at prediction time. Examples:
fitting the scaler or TF-IDF on all data before splitting (I fit inside a Pipeline, so it's fitted on train only), random splits on
temporal data, target-derived features, and duplicates across train and test.

**Cross-validation, and when not to use plain k-fold?** k-fold gives a lower-variance performance estimate. Don't use plain k-fold for
time series (use time-series split or rolling backtests) or grouped data such as multiple reports from the same site (use GroupKFold).

**Logistic regression: how does it work?** It's a linear model of the log-odds, with a sigmoid (binary) or softmax (multi-class) output. It's trained
by minimising cross-entropy (log loss), which is convex, so there's one optimum. Weights are interpretable as log-odds changes.

**Naive Bayes: why does it work for text despite the "naive" assumption?** Classification only needs the argmax to be right,
not well-calibrated probabilities. It's fast and strong on small text datasets. Complement NB handles imbalance better.

**SVM intuition?** It finds the maximum-margin hyperplane, and only the support vectors matter. Kernels give non-linear boundaries. It doesn't output probabilities, so you
calibrate with Platt scaling.

**Trees, random forests, gradient boosting?** A decision tree is interpretable but high-variance. A random forest bags many trees with random features,
which reduces variance. Gradient boosting (XGBoost, LightGBM) adds trees sequentially, each fitting the residual errors, which reduces bias. It's usually the strongest choice
on tabular data.

**Overfitting: how do you detect and fix it?** Detect it from the gap between train and validation scores, and from learning curves. Fix it with more data,
regularisation, simpler models, early stopping, dropout, data augmentation or cross-validation.

**Feature scaling: when does it matter?** For distance- and gradient-based models (kNN, SVM, linear models, neural nets). Not for
tree models.

**Curse of dimensionality?** In high dimensions, distances become less meaningful and data gets sparse. Counter it with dimensionality
reduction (PCA, or SVD for text, which is what LSA does), feature selection and regularisation.

**PCA vs SVD vs LSA?** PCA is an eigen-decomposition of the covariance matrix (data centred). Truncated SVD works directly on sparse matrices without
centring. LSA is truncated SVD applied to a TF-IDF matrix to get "topic" dimensions.

**A/B testing basics?** Randomise users, choose the primary metric and the minimum detectable effect beforehand, and compute the sample size from power
(usually 80%) and α (0.05). Don't peek without sequential-testing corrections. Watch guardrail metrics. Novelty effects fade.

**How do you choose k in kNN or the number of clusters?** Use validation for kNN. For clusters: the elbow method, silhouette score, and business
interpretability.

**Gradient descent variants?** Batch, stochastic and mini-batch. Momentum, RMSProp and Adam adapt the step size per parameter. Learning-rate schedules
(warm-up, cosine decay) matter a lot for transformers.

**Explain backpropagation simply.** Apply the chain rule backwards through the computation graph to get each parameter's gradient of the loss.
Then the optimiser steps the parameters against the gradient.

**Vanishing/exploding gradients?** Repeated multiplication through deep networks shrinks or blows up gradients. Fixes: ReLU-family activations,
residual connections, normalisation (Batch/LayerNorm), careful initialisation and gradient clipping.

---

## 5. NLP, LLMs and RAG

**TF-IDF?** Term frequency × inverse document frequency. It up-weights words that are frequent in a document but rare across the corpus.
`sublinear_tf` uses 1+log(tf) so repeated words don't dominate.

**BM25 vs TF-IDF?** BM25 adds term-frequency *saturation* (k1) and *document-length normalisation* (b). It's still the standard
lexical baseline and is very strong on exact terms, codes and IDs. I implemented it from scratch in `retrieval.py`.

**What are embeddings?** Dense vectors where semantic similarity becomes geometric closeness, usually measured with cosine similarity on normalised
vectors. Sources: LSA, word2vec/GloVe, transformer sentence encoders, embedding APIs.

**Explain the transformer / self-attention.** Each token builds a query, a key and a value. Attention weights are
softmax(QKᵀ/√d), and the output is the weighted sum of values. Multi-head attention attends to different relations at once. Positional encodings
add word order. It's parallelisable (unlike RNNs) and handles long-range dependencies. Cost is quadratic in sequence length.

**Encoder vs decoder vs encoder-decoder?** Encoders (BERT) are bidirectional and good for classification and embeddings. Decoders (GPT, Claude) are
autoregressive and good for generation. Encoder-decoder models (T5) suit translation and summarisation.

**What is RAG and why use it instead of fine-tuning?** Retrieve relevant documents at query time and give them to the LLM as
context. Use it when knowledge changes often, needs citations or access control, or is private. Fine-tuning teaches
*behaviour, format and style*. It's a poor way to inject facts that change. They're often combined.

**Prompting vs RAG vs fine-tuning: how do you decide?** Start with prompting, the cheapest and fastest to iterate. Add RAG if the
model lacks knowledge. Fine-tune if you need consistent format or behaviour, lower cost from a smaller model, or lower latency, and you have
quality labelled data. Always decide with an eval set, not intuition.

**Chunking strategies?** Fixed-size with overlap (simple). Recursive by separators. Structure-aware by headings/sections (what I used,
best for manuals). Semantic chunking by embedding shifts. The trade-off: small chunks are precise but lose context, while large chunks keep context but add noise and cost.

**Hybrid search and reciprocal rank fusion?** Run lexical and dense retrieval, then fuse. RRF: score = Σ 1/(k + rank), with k≈60.
It uses ranks only, so you don't have to normalise scores that live on different scales.

**What is re-ranking?** A second stage: a cross-encoder reads the query and each candidate *together* and scores relevance much
more accurately than a bi-encoder, but it's too slow to run over the whole corpus. Pattern: retrieve the top 50–100 cheaply, then re-rank to the top 5.

**How do you evaluate RAG?** Separate retrieval from generation. Retrieval: Recall@k, MRR, nDCG on labelled query→doc pairs.
Generation: faithfulness/groundedness, answer relevance, citation accuracy, abstention on unanswerable questions. Tools: LLM-as-judge
(calibrated against human labels), RAGAS-style metrics, regression suites in CI.

**What causes hallucinations, and how do you reduce them?** LLMs generate plausible continuations, not verified facts.
Reduce hallucinations with grounding (RAG), instructions to answer only from sources and cite them, the ability to abstain, lower-variance decoding, structured outputs,
verification steps, and evals that measure it.

**Vector databases: when do you need one?** When you have more than about 100k chunks, need metadata filtering, updates and approximate nearest-neighbour search
(HNSW, IVF). For a few thousand chunks, brute-force cosine in numpy is fine (what I used).

**LoRA / PEFT?** Freeze the base model and train small low-rank adapter matrices (ΔW = BA). That means far fewer trainable parameters and cheaper
fine-tuning, and you can swap adapters per task. QLoRA does the same on top of a 4-bit quantised base model.

**Quantisation?** Lower-precision weights (int8, int4) make the model smaller and faster, with a small accuracy loss. Post-training
quantisation vs quantisation-aware training.

**Temperature, top-p?** Temperature scales the logits: low is deterministic, high is diverse. Top-p samples from the smallest set of tokens
whose cumulative probability is at least p. (Some newer APIs fix the sampling parameters, so check the provider docs.)

**Context windows and long documents?** Even with very long contexts, retrieval still helps cost, latency and focus. Use prompt
caching for repeated prefixes, and summarisation or compaction for long conversations.

**What are LLM agents / tool use? When would you avoid them?** The model chooses tool calls in a loop to complete multi-step tasks.
Avoid them when a fixed workflow works. Agents add cost, latency and failure modes. I kept SiteSense as a fixed pipeline because
the steps are known. Use an agent when the steps can't be specified in advance.

**How do you evaluate an LLM feature in production?** Offline: a golden dataset with automatic and LLM-as-judge metrics, run in CI.
Online: thumbs up/down, escalation rate, task completion, A/B tests, and cost and latency per request. Do regular human review of samples.

**Structured outputs?** Constrain the LLM to a JSON schema so downstream code can parse the output reliably. Use this instead of
regex-parsing free text.

---

## 6. MLOps and production

**Train/serve skew: what is it and how did you avoid it?** Training and serving process features differently. I put all
preprocessing (normalisation, TF-IDF) *inside* the scikit-learn Pipeline that is serialised, so serving runs exactly the same code.

**How do you version models?** Version code (git), data (hash or DVC), model artefacts plus thresholds plus metrics together
(registry: MLflow / SageMaker / Vertex). The model card records lineage. The API returns the model version on every prediction.

**What do you monitor in production?** System: latency p50/p95/p99, error rate, throughput, cost. Data: schema, missing values,
input distributions, OOV. Model: prediction distribution, confidence, drift metrics. Business: human-review rate, reviewer
disagreement, time-to-close for Critical reports.

**Batch vs real-time inference?** Real-time when a person is waiting or the decision is urgent (triage). Batch for backfills,
nightly scoring and cost efficiency. Here: real-time `/triage` plus a `/triage/batch` endpoint.

**Shadow deployment, canary, blue-green?** Shadow: the new model runs on live traffic without acting, and you compare its outputs. Canary: route a
small percentage of traffic to the new model and expand if healthy. Blue-green: two full environments with an instant switch-over and rollback.

**Feature store: when would you need one?** When several models share features, or you need point-in-time-correct training data and the same
features online and offline. It's not needed for a single text model.

**How do you test ML code?** Unit tests (metrics, rules, tokenisation). Behavioural tests (invariance to typos,
directional expectations, e.g. "fell" must give severity ≥ High). API tests. Data validation. Quality gates on metrics in CI.
I have all of these in `tests/` and `quality_gate.py`.

**How do you make inference fast?** Simple models first. Batching, caching, quantisation and distillation. ONNX/TensorRT for neural
nets. Async I/O for LLM calls. Measure p95, not just the mean.

**Responsible AI considerations for this project?** Safety-critical decisions keep a human in the loop. The model card documents limits.
PII is redacted from logs. Explanations are shown. Bias check: does performance differ by site, report author or language style? Accountability:
reviewer overrides are recorded.

---

## 7. System design questions (structure your answer like this)

Use this framework: **clarify requirements → define metrics → data → baseline → model → serving → evaluation → monitoring → iteration.**

### "Design a system to triage support tickets / defect reports"
Requirements: volume, latency, number of classes, cost of errors. Data: historical tickets plus resolution labels, with noisy-label
handling. Baseline: TF-IDF + LogReg. Upgrade to a fine-tuned small transformer if needed. Calibrated confidence → routing with
human in the loop. Feedback loop for retraining. Monitoring: drift and reviewer disagreement. Rollout: shadow, then canary.
*(This is SiteSense. Use it as your worked example.)*

### "Design a RAG chatbot over 10 million company documents"
Ingestion: parsers per format, structure-aware chunking, metadata (owner, ACL, date), incremental re-indexing. Retrieval:
hybrid BM25 + a vector database (HNSW) with ACL filters, then a cross-encoder re-ranker. Generation: an LLM with citations, abstention,
prompt caching and streaming. Evaluation: golden Q&A set, retrieval metrics, LLM-as-judge faithfulness. Security: ACL enforced at
retrieval time (never trust the LLM to hide documents), prompt-injection defences, PII handling. Cost: caching and model tiering.

### "Design a recommendation system"
Two stages: candidate generation (collaborative filtering, two-tower embeddings, ANN) then ranking (gradient boosting or a deep model
on user, item and context features). Handle cold start with content features and popularity. Offline metrics: Recall@k, nDCG. Online: CTR,
conversion, A/B tests. Feedback loops and diversity.

### "Design fraud / anomaly detection"
Extreme imbalance → PR-AUC and recall at a fixed false-positive rate. Features: velocity, device, graph features. Real-time scoring under 100 ms.
Rules plus ML (like my safety rules). Label delay → label-free drift monitoring. Adversarial drift, so retrain often. Human review queue.

---

## 8. Coding questions you may get (practise these)

```python
# 1. Precision / recall / F1 from scratch
def prf(y_true, y_pred, positive):
    tp = sum(t == positive and p == positive for t, p in zip(y_true, y_pred))
    fp = sum(t != positive and p == positive for t, p in zip(y_true, y_pred))
    fn = sum(t == positive and p != positive for t, p in zip(y_true, y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1

# 2. Cosine similarity top-k with numpy
import numpy as np
def top_k(query_vec, matrix, k=3):
    m = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    q = query_vec / np.linalg.norm(query_vec)
    scores = m @ q
    idx = np.argpartition(-scores, k)[:k]          # O(n) instead of a full sort
    return idx[np.argsort(-scores[idx])]

# 3. Softmax (numerically stable) and cross-entropy
def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)
def cross_entropy(probs, y):                       # y = integer labels
    return -np.mean(np.log(probs[np.arange(len(y)), y] + 1e-12))

# 4. Logistic regression with gradient descent
def train_logreg(X, y, lr=0.1, epochs=500, l2=0.0):
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(epochs):
        p = 1 / (1 + np.exp(-(X @ w + b)))
        w -= lr * (X.T @ (p - y) / len(y) + l2 * w)
        b -= lr * np.mean(p - y)
    return w, b

# 5. Reciprocal rank fusion
def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            scores[doc] = scores.get(doc, 0) + 1 / (k + rank + 1)
    return sorted(scores, key=scores.get, reverse=True)
```

Also be ready for: k-means from scratch, a train/test split without leakage, sliding-window chunking with overlap, a
simple LRU cache, and SQL (GROUP BY, window functions such as `ROW_NUMBER() OVER (PARTITION BY ...)`).

---

## 9. Behavioural questions (STAR: Situation, Task, Action, Result)

**"Tell me about a project you're proud of."** → SiteSense. S: managers manually triage hundreds of reports. T: automate safely.
A: baselines → explainable model → recall-tuned threshold → HITL routing → RAG → drift monitoring → CI gate. R: 81% automated at
96% accuracy, 96% Critical recall, drift caught without labels.

**"Tell me about a time you made a trade-off."** → Precision vs recall on Critical: accepted 3 points of precision for 6 points of
recall, because missed hazards cost far more than false alarms. I'd validate the target with safety stakeholders.

**"Tell me about a mistake or failure."** → The retrieval "fell/fall" miss: found by demoing the system, diagnosed with error
analysis, fixed generally, measured, and documented that the eval set was used for the analysis, so the gain is optimistic.

**"How do you explain ML to non-technical stakeholders?"** → "The system reads each report like an experienced site manager
would. When it's sure, it files the report. When it isn't sure, or it's dangerous, it asks a person. It shows which words drove its decision."

**"Disagreement with a teammate / stakeholder?"** → Use data: propose an experiment with an agreed metric, run it, and let the
results decide. For example, transformer vs linear model: same harness, same split, compare macro-F1, latency and cost.

**"Why this company / role?"** → Connect the role to shipping ML that solves real operational problems end to end, and say what
you'd want to learn from their team. (Research the company first and name something specific.)

---

## 10. Questions to ask the interviewer

1. "How do you evaluate models before they go to production? Is there an offline eval suite or a quality gate?"
2. "What does the path from notebook to production look like here, and who owns monitoring after launch?"
3. "Where does labelled data come from, and how do you handle label quality?"
4. "Which recent ML project didn't work as expected, and what did the team learn?"
5. "How do you decide between building with LLM APIs vs training your own models?"
6. "What would success look like for me in the first 90 days?"

---

## 11. Do's and don'ts

- **Do** lead with the *problem and impact*, then the technique. Interviewers hire problem-solvers.
- **Do** say "I'd measure that" and name the metric. Never claim an improvement you didn't measure.
- **Do** volunteer limitations (synthetic data, small eval set). It signals seniority.
- **Don't** oversell: say "simulated data", never imply it's real client data.
- **Don't** jump to deep learning or LLMs without explaining why the simpler baseline wasn't enough.
- If you don't know: "I haven't used X directly. Here's how I'd reason about it…", then reason from first principles.
