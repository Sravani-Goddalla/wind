# POC DEMO - REAL ONLY vs REAL + GAN
## NOT PRODUCTION VALIDATED

**POC_DEMO_NOT_PRODUCTION. Neither model is promoted, registered or activated. Production weights and active.json are unchanged.**

## Verdict: **NO_CLEAR_GAN_BENEFIT**

Decision rule (POC_DEMO_DECISION_RULE, NOT_PRODUCTION_THRESHOLD): GAN_BENEFIT_INDICATED only if every condition holds. False positives are materially worse when they rise more than 10% (relative) or by more than 2. Mean confidence is never used.

| Condition | Met |
|---|---|
| precision_up | NO |
| erosion_f1_up | NO |
| erosion_ap50_up | NO |
| map50_up | NO |
| map50_95_up | NO |
| recall_stable_or_up | yes |
| false_positives_not_materially_worse | NO |

## Comparison (same frozen 12 real evaluation frames, 96 tiles)

| Metric | Real Only | Real + GAN | Change |
|---|---|---|---|
| Precision | 0.500 | 0.438 | -0.062 (-12%) |
| Recall | 0.075 | 0.066 | -0.009 (-12%) |
| F1 | 0.131 | 0.115 | -0.016 (-13%) |
| mAP50 | 0.167 | 0.140 | -0.027 (-16%) |
| mAP50-95 | 0.066 | 0.044 | -0.022 (-33%) |
| Mean confidence | 0.333 | 0.345 | +0.012 (+4%) |
| False positives | 8 | 9 | +1 (+12%) |
| False negatives | 98 | 99 | +1 (+1%) |
| FPPI (per tile) | 0.083 | 0.094 | +0.010 (+13%) |
| FPPI (per frame) | 0.67 | 0.75 | +0.08 (+13%) |
| Erosion precision | 0.500 | 0.438 | -0.062 (-12%) |
| Erosion recall | 0.075 | 0.066 | -0.009 (-12%) |
| Erosion F1 | 0.131 | 0.115 | -0.016 (-13%) |
| Erosion AP50 | 0.167 | 0.140 | -0.027 (-16%) |
| Erosion AP50-95 | 0.066 | 0.044 | -0.022 (-33%) |
| Erosion mean confidence | 0.333 | 0.345 | +0.012 (+4%) |
| Erosion false positives | 8 | 9 | +1 (+12%) |
| Erosion false negatives | 98 | 99 | +1 (+1%) |

## What was compared

- Model A (REAL_ONLY): 137 real 1024 px tiles from 26 human-labelled frames (124 erosion boxes; 52 negative tiles).
- Model B (REAL_PLUS_GAN): the same 137 real tiles + 7 human-accepted CycleGAN images (10 erosion boxes) = 144.
- Both start from anomaly-c9337dbfa5f2 (best_data_patch_v8s.pt, SHA-256 c9337dbf...488a47), with identical settings: imgsz 1024, 20 epochs, batch 4, AdamW, lr0 0.0005, seed 0, first 10 layers frozen, online augmentation off.
- Evaluation: 96 tiles from the 12 frozen real frames, 106 human erosion box parts (the 85 frame boxes clipped to tiles; 3 boxes lie in the excluded bottom strip). No synthetic image in evaluation.
- Operating point conf 0.25, NMS IoU 0.7, match IoU 0.5; mAP from conf 0.001 (101-point interpolation). One evaluator for both models.

## Runs

| | Model A | Model B |
|---|---|---|
| Training time | 4.06 h | 2.18 h |
| Checkpoint SHA-256 | `3313e54b2328901f9d149e6d1cb847315fc56ae18da9307b0ea04e3eeff69c14` | `9ea7f7f4f235f063019c5372610f575e5012801e35240e204a503b0191a226fc` |
| Dataset SHA-256 | `34cb40df7a2e7e51...` | `5adf5c90287bf4c4...` |
| Parameter hash | `1c5e8c54869b93b8...` | `1c5e8c54869b93b8...` |
| Final losses (box/cls/dfl) | 1.575 / 1.823 / 1.849 | 1.696 / 1.978 / 1.944 |
| Losses finite | True | True |

Runtime adjustment: POC_RUNTIME_ADJUSTMENT - epochs 30 -> 20 for both arms. Reason: Measured CPU calibration (calibration_A_1epoch) estimated the original 30-epoch plan at approximately 6.9 hours for Model A and 7.1 hours for Model B, above the 5 hour per-model limit. User selected Option 1: 20 epochs for BOTH arms; everything else unchanged.

## Limitations

- POC only (POC_DEMO_NOT_PRODUCTION); neither model is promoted, registered or activated
- One turbine / one 134.5 s video clip: train and evaluation frames are separated in time, not by turbine
- One training seed (0) per arm: run-to-run variance is not measured
- Small evaluation set: 12 real frames (96 tiles)
- Only 7 GAN images (10 erosion boxes) added to Model B
- All 7 GAN labels carried large/unclear-box QC warnings; accepted by a human as they are
- Labels are human PoC labels (POC_HUMAN_LABEL), not production ground truth
- 20 epochs (POC_RUNTIME_ADJUSTMENT from 30) selected for CPU runtime

A negative or inconclusive result is a valid outcome of this POC and is reported as measured.

![chart](AB_POC_comparison_chart.png)
