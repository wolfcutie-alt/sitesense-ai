# Model Card - SiteSense Photo Crack Detector v1.0.0

Trained: 2026-12-06T22:57:53.904911+00:00 | Backbone: mobilenet_v3_small (ImageNet-pretrained) | Selected: `linear_probe`
Served as ONNX (3.72 MB) with ONNX Runtime on CPU. Torch vs ONNX max |Δp| = 7.9e-06

## Intended use
Flag likely cracks in photos attached to concrete defect reports, so the report is routed to the right
trade and nothing is cleared without a second look when the model is unsure. It is a triage aid, **not** a
structural assessment: it does not measure crack width or judge structural significance.

## Data
- Train / val / test: Özgenel 2019, Concrete Crack Images for Classification (CC BY 4.0): 24000 / 8000 / 8000 balanced 227x227 patches.
- Domain-shift test: Vizuara/concrete-crack-dataset (800 photos, label = non-empty crack mask). Never used for training or tuning.

## Model selection (validation)
Clean validation is near-saturated, so the selection metric is mean F1 on validation images under the
7 phone-photo corruptions listed below (blur, JPEG, dark, bright, low resolution, 45° rotation, noise).

| Candidate | Train images | Clean AUC | Clean F1 | Corrupted AUC | Corrupted F1 (selection) | Train time (4-core CPU) |
|---|---|---|---|---|---|---|
| linear_probe | 8000 | 1.0000 | 0.9986 | 1.0000 | 0.9924 | 97 s |
| finetune | 24000 | 1.0000 | 0.9988 | 0.9993 | 0.9788 | 1308 s |

## Thresholds (tuned on validation)
- crack_threshold 0.9768: target crack recall 99%
- clear_threshold 0.8173 / confident_threshold 0.9768: between them -> human review
- ood_threshold 51.71: Mahalanobis distance on pooled features, 99.5th pct of validation

## Results (exported ONNX model, through the serving code)
| Set | AUC | Recall | Precision | F1 | Auto-assigned | Auto accuracy | Missed cracks auto-cleared |
|---|---|---|---|---|---|---|---|
| Test (same source) | 1.0000 | 0.988 | 1.000 | 0.994 | 98.9% | 99.9% | 6 of 4000 cracks |
| Domain shift | 0.9992 | 0.714 | 1.000 | 0.833 | 87.6% | 92.3% | 54 of 504 cracks |
| Wide photo, tiled | 1.0000 | 0.973 | 1.000 | 0.987 | 98.3% | 100.0% | 0 of 150 cracks |
| Wide photo, naive downscale | 0.9580 | 0.987 | 0.646 | 0.781 | - | - | - |

**Domain shift is the main risk.** On the new source the model still *ranks* photos almost perfectly (AUC above), but the
threshold tuned on the training source is too strict, so recall falls to 71.4%. Re-tuning only the threshold on
50 labelled photos from the new source (model unchanged; 50 random draws, tested on the other
750) restores recall to 97.2% on average (worst draw 89.2%)
at 99.2% precision. Each new site or camera type needs this calibration step before go-live.

Test ECE 0.0009. Domain-shift OOD flag rate 1.2%; synthetic non-concrete inputs flagged 75%.

## Robustness (2,000 test images under phone-photo corruptions)
| Corruption | AUC | Recall | Precision | OOD flagged | Auto-assigned |
|---|---|---|---|---|---|
| clean | 1.0000 | 0.992 | 1.000 | 0.4% | 99% |
| blur | 1.0000 | 0.987 | 1.000 | 1.5% | 98% |
| jpeg_q15 | 1.0000 | 0.976 | 1.000 | 4.9% | 94% |
| dark_0.5 | 1.0000 | 0.975 | 1.000 | 0.5% | 98% |
| bright_1.6 | 1.0000 | 0.955 | 1.000 | 13.4% | 85% |
| low_res_x0.33 | 1.0000 | 0.981 | 1.000 | 0.9% | 98% |
| rotate_45 | 0.9999 | 0.998 | 0.988 | 48.2% | 52% |
| noise | 1.0000 | 0.982 | 1.000 | 2.2% | 97% |

## Latency (CPU, full serving path excluding upload decode)
- Single 227 px patch: p50 3.96 ms, p95 4.51 ms
- 4032x3024 phone photo (12 tiles): p50 80.19 ms, p95 84.4 ms

## Limitations & risks
- A threshold tuned on one photo source does not transfer to another (recall 71.4% on the shift set), and the
  OOD check flags only 1.2% of those photos, so it will not warn you. Calibrate per site (see above).
- Pure random noise is not flagged as unfamiliar (it resembles grainy concrete to the backbone).
- The training set is close-up, well-lit concrete patches and is known to be easy (near-perfect scores are common).
  The domain-shift and corruption results are the better guide to real-world performance, and real site photos must be
  labelled and evaluated before any use.
- Binary crack / no-crack only: no width, depth, crack type or structural significance. A hairline shrinkage crack and a
  structural crack look alike to this model.
- Tiling assumes the photo is taken from roughly arm's length; very distant shots make cracks sub-pixel.
- The OOD check catches obviously unfamiliar inputs, not every subtle shift. Monitoring OOD and uncertainty rates in
  production is the main defence.
