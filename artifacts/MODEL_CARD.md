# Model Card - SiteSense Triage v1.0.0

Trained: 2026-12-06T05:17:02.863419+00:00 | Data: 2800/600/600 (chronological 70/15/15)

## Intended use
Suggest a category and severity for free-text construction defect / safety reports and route them:
auto-assign when confident, human review when Critical, low-confidence or a safety rule fires.
**Not** intended to replace a competent person's judgement on safety-critical decisions.

## Model selection (validation macro-F1, category)
| Model | Macro-F1 |
|---|---|
| majority_baseline | 0.045 |
| complement_nb | 0.975 |
| linear_svm_calibrated | 0.975 |
| logistic_regression | 0.975 |

Selected: `logistic_regression`

## Test results (future time window)
- Category: accuracy 0.962, macro-F1 0.963, ECE 0.026
- Severity macro-F1: argmax 0.898 -> tuned 0.904
- Critical recall: argmax 0.900 -> tuned threshold 0.960 -> + safety rules 0.960
- Critical reports triaged below High: 0 (argmax) -> 0 (final system)
- Routing: 81% auto-assigned at 95.9% category accuracy
- Latency: 3.65 ms per report on CPU

## Retrieval (35 labelled questions)
| Retriever | Recall@1 | Recall@3 | MRR@10 |
|---|---|---|---|
| bm25 | 0.91 | 0.97 | 0.94 |
| dense | 0.91 | 0.97 | 0.94 |
| hybrid | 0.91 | 0.97 | 0.94 |

## Limitations & risks
- Trained on synthetic reports that mimic real site logs; must be re-validated on real data before use.
- English only; vocabulary outside training (new project types) degrades accuracy -> drift monitor alerts.
- Label noise (~4%) caps achievable accuracy; reviewer feedback is logged for retraining.
- Severity depends on context the reporter may omit; the system errs towards escalation.
