# EP-02 consolidated engineering checkpoint: GAN synthetic data

Date: 2026-11-16. Scope: US-GAN-01 to US-GAN-09 (Suzlon_Enhancement_User_Stories_v1.1.docx, EP-02).

This report summarises evidence that already exists. While it was written, no CycleGAN, YOLO or synthetic-generation run took place, no model was promoted and no production evaluation was made. The only new artefacts are this report, the CycleGAN visual-QC review package and its tests (section 5.4).

> **Client-facing statement.** The PoC demonstrates technical feasibility using the currently available approved sample data. Production performance and generalisation will be validated using the client's expanded confidential inspection dataset after project authorisation.

Status vocabulary used throughout:

| Status | Meaning here |
|---|---|
| ENGINEERING_COMPLETE | The code for the acceptance criteria exists, is tested, and fails closed when production inputs are missing |
| POC_DEMONSTRATED | The flow has been run end to end on sample or isolated data, labelled POC / DEMO, never production |
| BLOCKED_BY_DATA | A real run needs data that does not exist (ground truth, hold-out, verified domains, low-quality frames) |
| BLOCKED_BY_APPROVAL | A real run needs a named approval, threshold, target, licence decision or reviewer that does not exist |
| PRODUCTION_VALIDATION_PENDING | Nothing has been validated on production data; this is open for every story |

---

## 1. Executive summary

- The EP-02 engineering for US-GAN-01, 03, 04, 05, 06, 07 and 08 is **ENGINEERING_COMPLETE**. US-GAN-02 (generation) and US-GAN-09 (tools and licences) are not: US-GAN-02 has a PoC only and no approved generator, and US-GAN-09 is a documented evaluation that is waiting for legal review.
- One generative experiment exists: a CPU CycleGAN demo (60 epochs, 1,140 iterations, about 85.2 minutes, all training losses finite) produced **20 outputs** (13 healthy→erosion style, 7 erosion→healthy style). They are `DEMO_EXPERIMENT_ONLY`, have no YOLO labels and are not training-, evaluation- or production-eligible.
- The synthetic registry and the inspection guards detect all 20 outputs. Synthetic images cannot reach inspection results, reports or the hold-out.
- **No production validation has been done for any story.** It needs the client's expanded inspection dataset with authoritative labels, a locked real hold-out, configured thresholds and targets, and named approvers. Every production path returns `BLOCKED` with explicit reasons until these exist. No value was invented to unblock it.
- Test suite: **783 passed, 1 skipped** (751 passed, 1 skipped before this checkpoint; 32 new review-package tests).
- A human visual-QC review package for the 20 CycleGAN outputs is ready. **0 human decisions are recorded**, nothing is pre-selected and no image is shortlisted.

## 2. Client-demo objective

Show, on the currently available approved sample data (one turbine, one 134.5 s video, 79 frames, `BN_10592`), that the platform can:

1. Curate a seed dataset and report class balance and data gaps honestly (US-GAN-01).
2. Run a generative model end to end in an isolated, hash-pinned environment and keep its outputs traceable (US-GAN-02 PoC).
3. Govern synthetic data from generation to training: labels, quality gate, lineage, caps, field-condition augmentation (US-GAN-03 to 07).
4. Version, compare, promote and roll back models with an audit trail, and show which model produced each result (US-GAN-08).
5. Keep synthetic and demo data out of customer inspection results, reports and the hold-out (US-GAN-05).

The demo shows **feasibility and controls**. It does not show production accuracy, realism of generated defects or generalisation.

## 3. Current system architecture

| Layer | Component | EP-02 role |
|---|---|---|
| Inspection API | `ml-api-python/main.py` (FastAPI) | Anomaly model and component model loaded through `gan/active_model.py`. Startup is refused if registry verification fails. Results carry `model_versions`; every detection carries `model_version` and `model_weights_sha256`. `GET /model_version`. Synthetic uploads rejected (HTTP 422 `SYNTHETIC_IMAGE_REJECTED`); synthetic history hidden on read |
| Backend / UI | `backend-node`, `frontend-angular` | Unchanged by EP-02 |
| Curation | `gan_curation.py`, `gan_curation_config.json` | Inventory, quality flags, hold-out creation and guards, synthetic path rules, config blocks for quality gate, retraining, augmentation, promotion |
| Synthetic generation | `gan/` (BatchRunner, procedural-v2, `generator_approvals.json`) | Governed batches; approval register approves nothing |
| CycleGAN PoC sandbox | `gan/poc/`, `C:\Users\sravani.goddalla\gan_envs\` | Python 3.11.9 venv (not on PATH), torch 2.4.0+cpu, pinned repo commit `2a7afba2…`, network guard, SBOM |
| Labels | `gan/synthetic_labels.py`, `gan/localizer_approvals.json` | US-GAN-03 |
| Quality gate | `gan/quality_gate.py` | US-GAN-04 |
| Lineage and guards | `gan/synthetic_registry.py`, `gan/inspection_guard.py`, `gan/separation.py` | US-GAN-05 |
| Retraining and evaluation | `gan/yolo_retrain.py`, `gan/yolo_eval.py`, `gan/field_augment.py` | US-GAN-06, 07 |
| Model lifecycle | `gan/model_registry.py`, `gan/model_promotion.py`, `gan/active_model.py`, `gan_data/model_registry/` | US-GAN-08 |
| CLI | `python -m gan.cli …` | quality-*, retrain-plan/run, evaluate, evaluate-compare, model-* |

Data layout (`ml-api-python/gan_data/`): `curation/` (inventory), `crop_review/` (human crop review), `cyclegan_poc/` (all PoC working data, classified `POC_SYNTHETIC_WORKING_DATA`), `synthetic/` (governed and legacy batches), `model_registry/` (`registry.json`, `active.json`, `audit_log.jsonl`). Originals stay in `C:\Users\sravani.goddalla\Downloads\Images\Images\BN_10592` and are never written.

## 4. Status of US-GAN-01 to US-GAN-09

| Story | Title | Status |
|---|---|---|
| US-GAN-01 | Curate the seed dataset and class balance report | ENGINEERING_COMPLETE, BLOCKED_BY_DATA, PRODUCTION_VALIDATION_PENDING |
| US-GAN-02 | Generate synthetic defect images per class | POC_DEMONSTRATED, BLOCKED_BY_DATA, BLOCKED_BY_APPROVAL, PRODUCTION_VALIDATION_PENDING |
| US-GAN-03 | Auto label synthetic images | ENGINEERING_COMPLETE, BLOCKED_BY_APPROVAL, PRODUCTION_VALIDATION_PENDING |
| US-GAN-04 | Quality gate before synthetic images enter training | ENGINEERING_COMPLETE, BLOCKED_BY_DATA, BLOCKED_BY_APPROVAL, PRODUCTION_VALIDATION_PENDING |
| US-GAN-05 | Tag and trace synthetic data | ENGINEERING_COMPLETE, PRODUCTION_VALIDATION_PENDING |
| US-GAN-06 | Retrain YOLO on real plus synthetic data with capped mix | ENGINEERING_COMPLETE, BLOCKED_BY_DATA, BLOCKED_BY_APPROVAL, PRODUCTION_VALIDATION_PENDING |
| US-GAN-07 | Simulate field conditions to improve robustness | ENGINEERING_COMPLETE, BLOCKED_BY_DATA, BLOCKED_BY_APPROVAL, PRODUCTION_VALIDATION_PENDING |
| US-GAN-08 | Compare and promote a model release | ENGINEERING_COMPLETE, POC_DEMONSTRATED, BLOCKED_BY_DATA, BLOCKED_BY_APPROVAL, PRODUCTION_VALIDATION_PENDING |
| US-GAN-09 | Evaluate open source generation tools and licences | BLOCKED_BY_APPROVAL, PRODUCTION_VALIDATION_PENDING (evaluation documented; legal review not done) |

Test counts below are `def test_` functions per file; parametrised tests add more cases to the suite total.

### US-GAN-01: Curate the seed dataset and class balance report

- **Objective:** inventory the real images, report class balance, quality and annotation status, and fix a real hold-out.
- **Engineering status:** ENGINEERING_COMPLETE. The inventory reports `us_gan_01_complete: false` because the hold-out is blocked.
- **Implemented:** inventory of 79 images with annotation status, quality flags (blur, brightness, resolution) and per-class counts; hold-out creation that refuses synthetic, weakly labelled or low-quality images and locks the manifest read-only; human annotation and per-box review tooling; human crop-review workflow (two reviewers, 44 of 45 agreed, kappa 0.955).
- **Test evidence:** `test_gan_curation.py` (39), `test_build_holdout.py` (5), `test_annotation_review.py` (32), `test_per_box_review.py` (52), crop-review tests (`test_crop_review.py` 40 and the `test_review_*` files).
- **PoC/demo readiness:** inventory and data-gap report can be shown.
- **Production blockers:** 0 ground-truth images; class names come from the model checkpoint, not an authoritative source (`CLASS_NAMES_NOT_AUTHORITATIVE`); hold-out blocked (`NO_GROUND_TRUTH_LABELS`, `NO_ELIGIBLE_IMAGES`); 0 of 79 frames flagged low quality; one turbine, one clip.
- **Key files:** `gan_curation.py`, `gan_data/curation/dataset_inventory.json`.
- **Next action:** receive the client dataset with authoritative class definitions and human labels, then create and lock the real hold-out.

### US-GAN-02: Generate synthetic defect images per class

- **Objective:** generate synthetic defect images per class with an approved generator.
- **Engineering status:** not ENGINEERING_COMPLETE for production. Governed generation (BatchRunner, procedural-v2) exists but is `DEVELOPMENT_ONLY`. The CycleGAN sandbox (Stage 0 to 2 and the client demo) is POC_DEMONSTRATED.
- **Implemented:** hash-pinned CycleGAN sandbox outside the inspection service; group-safe demo split; demo training and inference with full metadata (source crop, checkpoint and output SHA-256, repository commit, seed, device); contact sheet; visual-QC review package (section 5.4).
- **Test evidence:** `test_cyclegan_poc.py` (39), `test_cyclegan_stage12.py` (28), `test_cyclegan_demo.py` (6), `test_cyclegan_review.py` (new), `test_gan_generators.py` (23), `test_gan_jobs.py` (29), `test_synthetic_approval.py` (17).
- **PoC/demo readiness:** 20 CycleGAN outputs ready for human visual review. None is shortlisted yet.
- **Production blockers:** no verified healthy/erosion domains (`BLADE_EROSION_REVIEW_V1` is `PROJECT_REVIEW_REQUIRED`); timestamp and viewpoint confound in the pilot crops; adjudication `CRP-52a0e0b31f0b4848` open; licence gate `NOT_APPROVED`; no real hold-out.
- **Key files:** `gan/poc/cyclegan_demo.py`, `gan/poc/cyclegan_review.py`, `gan/evaluations/us_gan_02/US_GAN_02_Checkpoint_Report.md`.
- **Next action:** human review of the 20 outputs for the demo only; for production, follow the US-GAN-09 recommendation (mask-guided diffusion inpainting candidate) after licence review and with client data.

### US-GAN-03: Auto label synthetic images

- **Objective:** every synthetic image gets a YOLO label derived from its generation, validated before use.
- **Engineering status:** ENGINEERING_COMPLETE.
- **Implemented:** label derivation and validation in `gan/synthetic_labels.py`; separate localizer register `gan/localizer_approvals.json` that approves nothing; `class_mapping.json` used for encoding only, production use needs a `production_approval` block (absent); CycleGAN PoC outputs refused as `LABEL_SOURCE_NONE`.
- **Test evidence:** `test_synthetic_labels.py` (44).
- **PoC/demo readiness:** label validation and refusal reasons can be shown on procedural batches.
- **Production blockers:** no approved localizer; class mapping not production-approved.
- **Key files:** `gan/synthetic_labels.py`, `gan/localizer_approvals.json`.
- **Next action:** client approval of the class mapping and of a localizer for the chosen generator.

### US-GAN-04: Quality gate before synthetic images enter training

- **Objective:** FID/KID per class against real images, SME sampling, stored gate results.
- **Engineering status:** ENGINEERING_COMPLETE (frozen at its checkpoint).
- **Implemented:** in-repo FID and KID (numpy); feature-extractor abstraction with no extractor registered; thresholds unset, so `BLOCKED` / `THRESHOLD_NOT_CONFIGURED`; deterministic SME sample, offline review page, per-image rejection; `NO_ELIGIBLE_IMAGES_AFTER_SME_REVIEW` safety rule; write-once gate records; batch rejection-rate policy `NOT_CONFIGURED`.
- **Test evidence:** `test_quality_gate.py` (44).
- **PoC/demo readiness:** gate status and refusal reasons can be shown; no real gate result exists.
- **Production blockers:** no real reference images, no approved feature extractor, no thresholds, no named SME, too few synthetic images per batch.
- **Key files:** `gan/quality_gate.py`, `gan/evaluations/us_gan_04/US_GAN_04_Checkpoint_Report.md`.
- **Next action:** agree extractor, thresholds and SME with the client.

### US-GAN-05: Tag and trace synthetic data

- **Objective:** every synthetic image carries a synthetic flag and lineage; synthetic images never enter the hold-out, inspection results or reports.
- **Engineering status:** ENGINEERING_COMPLETE and active on the real service data.
- **Implemented:** read-only registry by image SHA-256; inspection guard on `/predict`, `/bulk_predict`, `/all_results`, `/get_reports`, `/get_supervisors`, `/report_issue`, `/tag_supervisor`, `/outputs_new`; historical contamination hidden in place (288 of 292 stored results hidden, 4 visible); exact SHA-256 matching only.
- **Test evidence:** `test_synthetic_registry.py` (12), `test_inspection_guard.py` (9), plus hold-out guard tests.
- **PoC/demo readiness:** a synthetic upload returning HTTP 422 can be demonstrated live.
- **Production blockers:** none for the guard itself; AC2 (hold-out) is proven by tests only because no real hold-out exists. Re-encoded or resized copies are not detected (no perceptual matching, by decision).
- **Key files:** `gan/synthetic_registry.py`, `gan/inspection_guard.py`, `gan/evaluations/us_gan_05/US_GAN_05_Checkpoint_Report.md`.
- **Next action:** fix `SECURITY_FOLLOWUP_REQUIRED` on `GET /outputs_new/{path}` (path containment) before any client deployment.

### US-GAN-06: Retrain YOLO on real plus synthetic data with capped mix

- **Objective:** retrain on real plus capped synthetic data, compare against baseline on the real hold-out.
- **Engineering status:** ENGINEERING_COMPLETE. No real training run was made.
- **Implemented:** dataset planning with per-class caps (synthetic / (real + synthetic) instances); missing cap gives `SYNTHETIC_SHARE_NOT_CONFIGURED`; hold-out sources refused; protected weights never overwritten; run records; candidates stay `CANDIDATE_NOT_PROMOTED`; precision-first evaluation with `POC_PSEUDO_LABEL_NOT_GROUND_TRUTH` contract (no pseudo-labels exist).
- **Test evidence:** `test_yolo_retrain.py` (15), `test_yolo_eval.py` (10).
- **PoC/demo readiness:** `retrain-plan` shows the plan and every blocking reason.
- **Production blockers:** `NO_AUTHORITATIVE_REAL_TRAINING_DATA`, `NO_REAL_VALIDATION_DATA`, `HOLDOUT_NOT_AVAILABLE`, `SYNTHETIC_SHARE_NOT_CONFIGURED`, `NO_TRAINING_ELIGIBLE_SYNTHETIC_DATA`, `CLASS_MAPPING_UNRESOLVED`; Ultralytics licence UNKNOWN.
- **Key files:** `gan/yolo_retrain.py`, `gan/yolo_eval.py`.
- **Next action:** client sets synthetic caps per class; real training once labelled data and hold-out exist.

### US-GAN-07: Simulate field conditions to improve robustness

- **Objective:** augment with blur, glare and perspective; measure robustness on low-quality real frames.
- **Engineering status:** ENGINEERING_COMPLETE.
- **Implemented:** `gan/field_augment.py` (motion blur, glare, perspective; training split only); POC config labelled `POC_DEMO_NOT_PRODUCTION`; production augmentation `NOT_CONFIGURED`; Ultralytics online augmentation passed explicitly as all zero (`DISABLED_EXPLICITLY`); robustness metrics FPPI (headline) and false-positive share on the low-quality subset.
- **Test evidence:** `test_field_augment.py` (18), `test_robustness_eval.py` (8).
- **PoC/demo readiness:** augmented examples can be generated in a POC run on request; none is part of this checkpoint.
- **Production blockers:** 0 low-quality frames in the sample (`NO_LOW_QUALITY_HOLDOUT_FRAMES`); no hold-out; production augmentation settings not agreed.
- **Key files:** `gan/field_augment.py`, `gan/yolo_eval.py`.
- **Next action:** client provides field frames with blur, glare and oblique views; agree production augmentation settings.

### US-GAN-08: Compare and promote a model release

- **Objective:** compare candidate and baseline, promote with approval, roll back, trace the model behind each result.
- **Engineering status:** ENGINEERING_COMPLETE; POC_DEMONSTRATED in an isolated temporary registry.
- **Implemented:** registry by reference (weights never copied); production registry bootstrapped with `anomaly-c9337dbfa5f2` and `components-ed837966e801` (`BOOTSTRAP_EXISTING_PRODUCTION`, provenance UNKNOWN); atomic `active.json`; activation by service restart only; gate, approve, activate, rollback with audit log; production refuses synthetic approval values; `main.py` refuses model startup on failed verification; results and PDF footer show model versions.
- **Test evidence:** `test_model_registry.py` (11), `test_model_promotion.py` (11), `test_model_traceability.py` (7).
- **PoC/demo readiness:** `model-status` and `GET /model_version` can be shown; the full POC flow can be replayed in a temporary registry.
- **Production blockers:** gate `GATE_BLOCKED`: `NO_PRODUCTION_CANDIDATE`, `HOLDOUT_NOT_AVAILABLE`, `NO_COMPARISON_REPORT`, `RECALL_TOLERANCE_NOT_CONFIGURED`, `ACCEPTANCE_TARGETS_NOT_CONFIGURED`, `DS_LEAD_APPROVAL_MISSING`.
- **Key files:** `gan/model_registry.py`, `gan/model_promotion.py`, `gan/active_model.py`, `gan_data/model_registry/`.
- **Next action:** client sets recall tolerance and acceptance targets and names a data-science lead.

### US-GAN-09: Evaluate open source generation tools and licences

- **Objective:** compare generation tools and their licences; recommend one.
- **Engineering status:** research and documentation delivered; the report itself states US-GAN-09 is not complete because legal review is outstanding.
- **Implemented:** decision matrix of 7 candidates, licence register draft, model review template, environment recommendation. Recommendation: mask-guided diffusion inpainting as the technical route, subject to model-specific licence review; StyleGAN2-ADA unsuitable for client production; CycleGAN and pix2pix not recommended for production.
- **Test evidence:** `test_us_gan_09_docs.py` (23).
- **PoC/demo readiness:** the comparison can be presented as a document.
- **Production blockers:** legal review; no tool or model approved in `gan/generator_approvals.json`; no GPU environment; no client authorisation to process real frames with a third-party model.
- **Key files:** `gan/evaluations/us_gan_09/US_GAN_09_Evaluation_Report.md`, `decision_matrix.csv`, `license_register_draft.json`.
- **Next action:** legal review of the shortlisted model licence and of the derivative-model question.

## 5. CycleGAN demo experiment

### 5.1 Set-up

| Item | Value |
|---|---|
| Code | junyanz/pytorch-CycleGAN-and-pix2pix at commit `2a7afba2895d52556dd5dfe07e8555ef657ced6f` |
| Environment | Python 3.11.9 venv under `C:\Users\sravani.goddalla\gan_envs\` (not on PATH), torch 2.4.0+cpu, CPU only, network guard |
| Architecture | resnet_6blocks, ngf 16, ndf 16, instance norm, 256 px, batch 1, seed 2026 |
| Training data | 19 healthy-candidate and 16 erosion-candidate crops (group-safe; pilot verdicts, `PILOT_NOT_VERIFIED`) |
| Training | 60 epochs, 1,140 iterations, about 85.2 minutes on CPU, all losses finite |
| Checkpoints | G_A `ec820c1e984abce101db6932227015ee5bdb4d28b8988facbbe4bac272c675af`, G_B `35481a960bd20f24aa9617d3a19f483b332e0bd39d1216756dbc1429a7ab7396` |
| Inference | 20 held-out crops, all of them in manifest order, no best-image selection: 13 G_A (healthy→erosion style), 7 G_B (erosion→healthy style) |
| Outputs | `gan_data/cyclegan_poc/demo_infer_cgdemo_20261115T144909Z/outputs/` (256×256 PNG) |

### 5.2 Classification of the outputs

Every output is `synthetic=true`, `purpose=DEMO_EXPERIMENT_ONLY`, `production_validated=false`, `training_eligible=false`, `evaluation_eligible=false`, `label_source=none`, `yolo_label_created=false`, licence gate `NOT_APPROVED`. The synthetic registry holds all 20 by SHA-256; uploading any of them to `/predict` returns HTTP 422.

### 5.3 Known limitations

- Domain labels are pilot verdicts under an unapproved guideline. 11 of the 20 inference crops have no verdict.
- One turbine, one clip. Healthy inference inputs come from 105–134 s, most erosion crops from 49–96 s, so the model may have learned viewpoint or exposure instead of erosion.
- Two inference crops have coarse similarity to a training crop (`CRP-79aa146738d60d87`, `CRP-cdaba2ae9429a56e`).
- 512×512 crops are resized to 256×256.
- The outputs are **not evidence of real erosion generation**.

### 5.4 Visual-QC review package (new)

Path: `gan_data/cyclegan_poc/demo_review_cgdemo_20261115T144909Z/`

| File | Content |
|---|---|
| `index.html` | Offline page: all 20 Original / CycleGAN output pairs, direction, source crop ID, output ID, output SHA-256, existing similarity warning, automated indicators (collapsed), one decision group per item with no option selected, notes field, reviewer name, JSON export |
| `demo_manifest.json` | One entry per output with the fixed policy fields, source / checkpoint / output / metadata SHA-256, repository commit, indicators, `human_review_status=PENDING` |
| `qc_indicators.json` | Indicator values, attention flags and rules |
| `.poc` | Marker: POC working data, not ground truth, training, evaluation, hold-out or inspection data |

Images are referenced by relative path and **not copied**. The builder re-verifies every hash before and after writing and refuses to overwrite an existing package.

Allowed decisions: `DEMO_SHORTLIST`, `REJECT_ARTIFACT`, `REJECT_COLLAPSE`, `REJECT_CONTENT_LOSS`, `REJECT_UNCLEAR`, `NEEDS_DISCUSSION`. Every rejection needs notes. The export holds `reviewer`, `reviewed_at`, `run_id`, `source_crop_id`, `output_id`, `direction`, `decision`, `notes`. `python -m gan.poc.cyclegan_review validate <export>` checks it; `import` stores it write-once under `human_review/`. A decision only controls whether an output may be **shown** in the demo; records that try to set any eligibility field are refused.

### 5.5 Automated QC indicators (assist only)

These are measurements to direct a reviewer's attention. They are **not realism scores** and they do not select, rank, approve or reject anything. Attention rules are documented heuristics, not acceptance thresholds.

| # | Dir | Source crop | Similarity warning | Output std | Source std | Brightness diff | Contrast ratio | Edge-density diff | Grid peak out / src | HF ratio | Structural diff | Chroma shift | Min dHash to other output | Attention flags |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | G_A | CRP-cdcc15ae4953c66a | no | 19.2 | 17.1 | +8.6 | 1.12 | +0.031 | 6.3 / 1.10 | 6.6 | 0.232 | 45.5 | 16 | CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, COLOUR_SHIFT |
| 2 | G_A | CRP-3a128ea68329caf2 | no | 17.2 | 3.7 | +3.0 | 4.68 | +0.114 | 8.1 / 1.09 | 5.1 | 0.414 | 48.3 | 20 | CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, COLOUR_SHIFT, RUN_OUTLIER |
| 3 | G_A | CRP-ad901263ef1f5827 | no | 18.4 | 30.9 | -5.3 | 0.59 | +0.059 | 8.4 / 1.14 | 18.0 | 0.291 | 19.6 | 20 | LOW_VARIATION_OUTPUT, CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS |
| 4 | G_A | CRP-8f1d5b04e76bba5b | no | 21.1 | 23.2 | +5.0 | 0.91 | +0.016 | 9.0 / 1.22 | 5.2 | 0.255 | 12.8 | 9 | CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS |
| 5 | G_A | CRP-a4f79ffcd0a06f0c | no | 18.7 | 12.5 | -49.9 | 1.49 | +0.044 | 5.2 / 1.27 | 5.7 | 0.321 | 16.7 | 16 | CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, BRIGHTNESS_SHIFT |
| 6 | G_A | CRP-fe9a88d8a2be5b89 | no | 19.5 | 16.9 | +2.6 | 1.15 | -0.009 | 9.5 / 1.02 | 4.2 | 0.208 | 31.4 | 17 | CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, COLOUR_SHIFT |
| 7 | G_A | CRP-a78d71a52a4e28a5 | no | 45.9 | 50.3 | +32.5 | 0.91 | +0.106 | 4.8 / 1.18 | 3.8 | 0.536 | 2.2 | 18 | CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS |
| 8 | G_A | CRP-f37e4af0079c5011 | no | 35.6 | 29.3 | -26.0 | 1.22 | +0.052 | 3.9 / 1.01 | 3.2 | 0.340 | 3.6 | 8 | CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS |
| 9 | G_A | CRP-921be7a63734e41a | no | 36.5 | 31.5 | -40.5 | 1.16 | +0.020 | 4.9 / 1.12 | 2.4 | 0.277 | 8.3 | 11 | CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, BRIGHTNESS_SHIFT |
| 10 | G_A | CRP-365fd66caedd7ee5 | no | 47.1 | 76.6 | -34.8 | 0.62 | +0.043 | 6.4 / 1.27 | 7.3 | 0.434 | 8.9 | 16 | CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS |
| 11 | G_A | CRP-79aa146738d60d87 | yes | 42.9 | 37.4 | -39.9 | 1.15 | +0.094 | 2.9 / 1.00 | 4.7 | 0.348 | 7.7 | 8 | CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS |
| 12 | G_A | CRP-8b7a40eeefa9c671 | no | 39.3 | 26.9 | -46.0 | 1.46 | +0.102 | 7.8 / 1.05 | 2.9 | 0.473 | 14.4 | 11 | CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, BRIGHTNESS_SHIFT |
| 13 | G_A | CRP-b6d2769ee2a12f2f | no | 17.1 | 5.4 | -33.6 | 3.17 | +0.129 | 4.2 / 1.27 | 6.4 | 0.461 | 33.6 | 17 | CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, COLOUR_SHIFT |
| 14 | G_B | CRP-0e223efa7e0631dc | no | 8.0 | 37.8 | +17.0 | 0.21 | -0.052 | 84.9 / 1.35 | 9.5 | 0.186 | 4.5 | 4 | NEAR_UNIFORM_OUTPUT, LOW_EDGE_CONTENT, CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, NEAR_DUPLICATE_OUTPUT, RUN_OUTLIER |
| 15 | G_B | CRP-cdaba2ae9429a56e | yes | 8.3 | 16.8 | +1.3 | 0.49 | -0.011 | 48.2 / 1.00 | 5.1 | 0.101 | 2.3 | 12 | NEAR_UNIFORM_OUTPUT, CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, RUN_OUTLIER |
| 16 | G_B | CRP-fdacbb7087b1ee48 | no | 9.1 | 48.4 | +25.9 | 0.19 | -0.097 | 30.5 / 1.14 | 15.4 | 0.294 | 8.4 | 5 | NEAR_UNIFORM_OUTPUT, LOW_EDGE_CONTENT, CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, RUN_OUTLIER |
| 17 | G_B | CRP-afc6d64529b6fa74 | no | 8.0 | 47.7 | +23.7 | 0.17 | -0.060 | 82.2 / 1.37 | 19.0 | 0.211 | 5.2 | 4 | NEAR_UNIFORM_OUTPUT, LOW_EDGE_CONTENT, CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, NEAR_DUPLICATE_OUTPUT, RUN_OUTLIER |
| 18 | G_B | CRP-a42240972107f970 | no | 4.9 | 25.9 | +55.0 | 0.19 | -0.328 | 8.5 / 1.10 | 20.4 | 0.507 | 41.5 | 17 | NEAR_UNIFORM_OUTPUT, LOW_EDGE_CONTENT, CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, COLOUR_SHIFT, BRIGHTNESS_SHIFT, RUN_OUTLIER |
| 19 | G_B | CRP-44754f1cb0544e1e | no | 3.7 | 8.5 | +46.8 | 0.43 | -0.010 | 5.5 / 1.13 | 15.8 | 0.119 | 66.7 | 18 | NEAR_UNIFORM_OUTPUT, CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, COLOUR_SHIFT, BRIGHTNESS_SHIFT, RUN_OUTLIER |
| 20 | G_B | CRP-ad4671560a30c687 | no | 4.1 | 18.3 | +29.0 | 0.23 | -0.053 | 5.3 / 1.18 | 20.6 | 0.167 | 62.0 | 16 | NEAR_UNIFORM_OUTPUT, LOW_EDGE_CONTENT, CHECKERBOARD_PATTERN, HIGH_FREQUENCY_EXCESS, COLOUR_SHIFT, RUN_OUTLIER |

Definitions (grey = 0.299R + 0.587G + 0.114B, 0–255; the source is resized bicubic to 256×256, the same resize the CycleGAN test transform used):

- **Output std / source std:** grey-level standard deviation. **Contrast ratio** = output std / source std.
- **Brightness diff:** mean grey of output minus source.
- **Edge-density diff:** share of pixels with gradient magnitude above 10, output minus source.
- **Grid peak:** mean spectral power on the 1/4 and 1/2 cycles-per-pixel lines divided by the neighbouring lines (checkerboard indicator; about 1 for natural texture). **HF ratio:** output / source share of spectral energy beyond 0.375 cycles per pixel.
- **Structural diff:** 1 − mean SSIM (7×7 window).
- **Chroma shift:** length of the mean RGB change after removing its brightness component.
- **Min dHash to other output:** 64-bit difference hash distance to the nearest other output (duplicate check). Exact SHA-256 duplicates: **0**.

Objective observations from the indicators:

- **All 20 outputs** show a grid component (output grid peak 2.9–84.9 against 1.00–1.37 for the sources) and excess near-Nyquist energy. This is consistent with the stride-2 transposed-convolution upsampling of the small (ngf 16) generator. Reviewers should look for visible checkerboard texture on every item.
- **All 7 G_B outputs** are `NEAR_UNIFORM_OUTPUT` (output std 3.7–9.1 against source std 8.5–48.4; contrast ratio 0.17–0.49). This points to possible collapse of the erosion→healthy generator across the board, not only on the two outputs noted earlier.
- G_B outputs `CRP-0e223efa7e0631dc` and `CRP-afc6d64529b6fa74` are 4 dHash bits apart (near-duplicate outputs from different inputs), which also fits collapse.
- Four G_B outputs have the strongest grid peaks of the run (30.5–84.9): `CRP-0e223efa7e0631dc`, `CRP-afc6d64529b6fa74`, `CRP-cdaba2ae9429a56e`, `CRP-fdacbb7087b1ee48`.

Earlier visual observations, checked against the same indicators:

| Output | Earlier observation | What the indicators show |
|---|---|---|
| CRP-44754f1cb0544e1e (G_B) | possible collapse, content loss, checkerboard artifact | Supported: lowest output std of the run (3.7), brightness +46.8, chroma shift 66.7 (run outlier), grid peak 5.5 (present; typical for the run) |
| CRP-ad4671560a30c687 (G_B) | possible low-variation / collapse output | Supported: output std 4.1 (contrast 0.23), HF ratio 20.6 (run outlier), chroma shift 62.0 |
| CRP-365fd66caedd7ee5 (G_A) | possible checkerboard / stripe artifact and colour shift | Partly: grid peak 6.4 and HF ratio 7.3 (present, within the run's G_A range); contrast 0.62 and brightness −34.8. Chroma shift 8.9 is below the colour-shift attention rule, so the indicator does **not** confirm a colour shift; a human must judge |

None of these is a decision. Each of the 20 items still needs a human verdict.

## 6. Synthetic-label workflow (US-GAN-03)

1. A generator writes per-image metadata with the generation mask or box and the class.
2. `synthetic_labels` derives the YOLO label, encodes the class through `class_mapping.json` and validates box geometry and class.
3. Validation failures, missing lineage or `label_source=none` (all CycleGAN outputs) make the image training-ineligible with a named reason.
4. Production use additionally needs an approved localizer in `localizer_approvals.json` and a `production_approval` block in the class mapping. Neither exists, so production labelling fails closed.

## 7. Quality-gate workflow (US-GAN-04)

1. `quality-score`: FID and KID per class against the human-decided ground-truth export (none exists). Needs a registered, hash-pinned, licence-approved feature extractor (none).
2. `quality-sample`: deterministic SME sample and offline review page (ACCEPT / REJECT, nothing pre-selected).
3. `quality-import`: named SME decisions, write-once.
4. `quality-status`: `PASSED` only when scores are under configured thresholds and SME review is complete with eligible images left. Today every batch is `BLOCKED` (`THRESHOLD_NOT_CONFIGURED`, `FEATURE_EXTRACTOR_UNAVAILABLE`, `INSUFFICIENT_REAL_REFERENCE`, …).

The CycleGAN visual-QC package in section 5.4 is a separate, demo-only review. It does not feed the quality gate and cannot make an output training-eligible.

## 8. Synthetic lineage and inspection-data protection (US-GAN-05)

- **Lineage:** registry entries carry batch ID, generator name and version, source frame and source-frame SHA-256. procedural-v2 lineage is native; procedural-v1 and CycleGAN lineage is derived and marked as such.
- **Hold-out:** `create_holdout`, `verify_holdout` and `assert_valid_holdout_members` refuse synthetic images by path, name, sidecar or exact content, including renamed copies.
- **Inspection:** synthetic uploads are rejected before anything is saved or inferred; synthetic history is hidden on every read (288 of 292 stored results); synthetic session files are not served.
- **Review package:** every file in the new package is classified `POC_SYNTHETIC_WORKING_DATA` (folder rule and `.poc` marker); it contains no images, so the registry still holds each CycleGAN output once; tests prove its outputs cannot enter the hold-out or customer results.
- **Open item:** `SECURITY_FOLLOWUP_REQUIRED` for path containment on `GET /outputs_new/{path}`.

## 9. YOLO retraining framework (US-GAN-06)

`retrain-plan` builds a dataset plan from the real pool (authoritative labels only) and the training-eligible synthetic pool, applies per-class caps, splits validation from real data only and records a dataset version. `retrain-run` trains through a `Trainer` abstraction (Ultralytics implementation), writes to a run folder, never touches protected weights and leaves the candidate `CANDIDATE_NOT_PROMOTED`. Evaluation is precision-first on the locked real hold-out. Today the production plan is `BLOCKED` for six reasons (see US-GAN-06 above); no training ran.

## 10. Field-condition augmentation (US-GAN-07)

Offline copies with motion blur, glare and perspective, applied to the training split only and recorded in the run. The POC settings (blur p 0.35, kernel 5–13, angle 0–180; glare p 0.35, radius 0.10–0.30, strength 40–110; perspective p 0.35, shift 0.08, min visible 0.5, reflect; 1 copy; seed 42) are labelled `POC_DEMO_NOT_PRODUCTION` and refused in production mode. Production settings are `NOT_CONFIGURED`. Ultralytics online augmentation is passed explicitly as all zero so it cannot add untracked changes. Robustness is reported as FPPI and false-positive share on the low-quality subset; the sample has 0 low-quality frames, so this is `NO_LOW_QUALITY_HOLDOUT_FRAMES`.

## 11. Model comparison, promotion and rollback (US-GAN-08)

| Step | Command | Production today |
|---|---|---|
| Register | `model-register` | By reference with weights SHA-256; never copies weights |
| Compare | `model-compare` | Needs a production evaluation on the real hold-out: none |
| Gate | `model-gate` | `GATE_BLOCKED` (six reasons) |
| Approve | `model-approve` | Needs a named data-science lead; synthetic test values refused |
| Activate | `model-activate` | Atomic `active.json` swap; takes effect on service restart only |
| Roll back | `model-rollback` | To the previous active version, audited |
| Trace | `GET /model_version`, result fields, PDF footer | Live: `anomaly-c9337dbfa5f2`, `components-ed837966e801` |

The full flow was demonstrated in an isolated temporary registry with `TEST_ONLY` approvals; the production `active.json` was unchanged.

## 12. Test evidence

| Item | Result |
|---|---|
| Full suite (this checkpoint) | **783 passed, 1 skipped**: the full run gave 782 passed, 1 skipped, 1 error (the known `WinError 5` on `job.json`, in `test_quality_gate.py::test_threshold_reject`); that test passed when re-run alone |
| Before this checkpoint | 751 passed, 1 skipped |
| New: `tests/test_cyclegan_review.py` | 32 cases: 20 items, 13 G_A / 7 G_B; hashes match; generated images unmodified and not copied; nothing pre-selected; rejection needs notes; exported IDs must be valid; decisions cannot set eligibility; shortlist import keeps eligibility false; package detected as synthetic/derived (folder rule and marker); outputs refused by hold-out and inspection guards, including renamed copies; indicators flag near-uniform, checkerboard and duplicate outputs; indicators produce no decisions; two read-only checks of the real package |
| Known intermittent issue | Windows `PermissionError [WinError 5]` on `job.json` replace in `test_gan_jobs` / `test_gan_separation`; passes on re-run; predates EP-02 checkpoint work |

## 13. Production dependencies

| # | Dependency | Owner | Unblocks |
|---|---|---|---|
| 1 | Expanded confidential inspection dataset (more turbines, clips, conditions) | Client | 01, 02, 04, 06, 07, 08 |
| 2 | Authoritative class definitions and class-mapping production approval | Client / Suzlon design SME | 01, 03, 06 |
| 3 | Human ground-truth labels and a locked real hold-out | Client SMEs / project | 01, 04, 05 (AC2 on real data), 06, 07, 08 |
| 4 | Low-quality field frames (blur, glare, oblique) | Client | 07 |
| 5 | Approved review guideline (`BLADE_EROSION_REVIEW_V1`) and adjudicator | Project | 02 |
| 6 | Generator choice and licence decision (code, weights, outputs, derivative-model question) | Legal / project | 02, 03, 09 |
| 7 | FID/KID feature extractor (licence, hash-pinned weights) and thresholds | Data-science lead | 04 |
| 8 | Named SME reviewer | Client | 04 |
| 9 | Synthetic share caps per class | Data-science lead | 06 |
| 10 | Recall tolerance and acceptance targets | Client / data-science lead | 08 |
| 11 | Named data-science lead approver | Project | 08 |
| 12 | Provenance and licence of the current production weights and Ultralytics | Project / legal | 06, 08 |
| 13 | GPU environment approved for client data | Infrastructure | 02, 06 |
| 14 | Path-containment fix on `/outputs_new/{path}` | Engineering | Deployment |

## 14. Client-demo scope and limitations

In scope:

- Data inventory and honest gap report.
- CycleGAN PoC as a feasibility demonstration, showing only outputs a named human has marked `DEMO_SHORTLIST` (none yet).
- Governance controls: label refusal, quality-gate refusal reasons, synthetic upload rejection, hidden synthetic history, retrain plan with blocking reasons, model registry, `GET /model_version`, rollback in a temporary registry.

Not in scope and not claimed:

- Production accuracy, recall or precision of any model.
- Realistic defect generation or any benefit of synthetic data to detection.
- Generalisation to other turbines, sites, cameras or conditions.
- Any approval, threshold or target: none has been set.

Limitations to state to the client: one turbine and one 134.5 s clip; pilot labels under an unapproved guideline; CycleGAN not recommended for production (US-GAN-09); the indicators show possible collapse of every G_B output and a grid component in every output.

## 15. Recommended demo flow

1. **Context (2 min):** objective, data available, the client-facing statement above.
2. **Data curation (3 min):** inventory, class balance, why the hold-out is blocked.
3. **CycleGAN feasibility (5 min):** sandbox and provenance (commit, checkpoint hashes, CPU runtime); show only human-shortlisted outputs, each with its original; state the limitations in section 5.3.
4. **Synthetic governance (5 min):** label refusal for `label_source=none`; quality-gate `BLOCKED` reasons; upload a CycleGAN output to `/predict` and show HTTP 422 `SYNTHETIC_IMAGE_REJECTED`; show that history hides synthetic sessions.
5. **Retraining and robustness (3 min):** `retrain-plan` output with caps and blocking reasons; field-augmentation examples labelled POC.
6. **Model lifecycle (4 min):** `model-status`, `GET /model_version`, model version in a result and on the PDF footer; register, gate, approve, activate and roll back in a temporary registry.
7. **Path to production (3 min):** section 13 dependencies and section 16 roadmap.

Before the demo: a named reviewer completes the review page, the export is validated and imported, and only `DEMO_SHORTLIST` items are shown.

## 16. Post-contract roadmap

| Phase | Work | Exit criterion |
|---|---|---|
| 0. Authorisation | Data-processing approval, environment, named roles (SME, data-science lead, legal) | Approvals recorded with evidence |
| 1. Data foundation | Ingest the expanded dataset; approve class definitions and mapping; human labelling; lock the real hold-out; collect low-quality frames | US-GAN-01 complete on client data |
| 2. Generator selection | Legal review of the shortlisted model; GPU environment; small mask-guided generation pilot | Generator recorded APPROVED in `generator_approvals.json` |
| 3. Synthetic pipeline on client data | Labels (US-GAN-03), extractor and thresholds, SME gate (US-GAN-04), lineage (US-GAN-05) | First batch `PASSED` and training-eligible |
| 4. Retraining | Caps, field augmentation settings, baseline and candidate training (US-GAN-06, 07) | Precision-first comparison on the real hold-out |
| 5. Promotion | Recall tolerance and targets; data-science lead approval; activation by restart; rollback drill (US-GAN-08) | First production promotion with full audit trail |
| 6. Operation | Periodic re-evaluation, drift checks, perceptual duplicate detection if wanted, `/outputs_new` security fix | Agreed with the client |

---

**EP-02 ENGINEERING CHECKPOINT COMPLETE. PRODUCTION VALIDATION PENDING CLIENT DATA AND APPROVALS.**
**CYCLEGAN REVIEW PACKAGE READY. HUMAN DECISIONS RECORDED: 0. NO IMAGE SHORTLISTED.**
