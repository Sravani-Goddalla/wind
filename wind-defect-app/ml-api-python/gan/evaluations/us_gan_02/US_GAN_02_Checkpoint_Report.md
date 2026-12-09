# US-GAN-02 checkpoint report: CycleGAN healthy → erosion translation

Date: 2026-11-15. Status: **CHECKPOINT. Software PoC complete; meaningful training NOT started.**

Recommendation: **COLLECT_MORE_DATA_FIRST.** Crop-review expansion is stopped at this checkpoint. No further CycleGAN training.

This report only summarises evidence that already exists. It changes no data, label, audit record or eligibility flag.

## 1. Decision summary

| Item | State |
|---|---|
| Model chosen | CycleGAN (junyanz/pytorch-CycleGAN-and-pix2pix, commit `2a7afba2895d52556dd5dfe07e8555ef657ced6f`) |
| Integration | Sandbox CLI outside `BatchRunner`. `gan/generators/cyclegan_adapter.py` is disabled and not registered |
| License gate | `NOT_APPROVED` (code, weights, training data and output licenses not reviewed, US-GAN-09) |
| Review guideline | `BLADE_EROSION_REVIEW_V1`, status `PROJECT_REVIEW_REQUIRED` (sha256 `54f56627…41cad1`). No approval evidence exists |
| Verified healthy / erosion crops | 0 / 0 |
| trainA / trainB eligible | 0 / 0 (`export-domains` returns `EXPORT_NOT_ENABLED`) |
| Production / training / evaluation eligible | No / No / No |

## 2. Software proof of concept (CPU)

| Stage | Run | Result |
|---|---|---|
| Stage 0 | `gan_data/cyclegan_poc/stage0_smoke_001` | Neutral 8-crop technical split (dHash grouping). trainA/trainB are arbitrary partitions, NOT healthy/defect |
| Stage 1 | `C:\Users\sravani.goddalla\gan_envs\` | Python 3.11.9, torch 2.4.0+cpu, hash-locked wheels, wandb/dominate stubs, user-space network guard. SBOM and pip freeze in `gan_data/cyclegan_poc/_environment` |
| Stage 2 train | `train_suzlon_cyclegan_cpu_smoke_20261112T075916Z` | FAILED (options `--gpu_ids`/`--display_id` not at pinned commit). Kept as evidence |
| Stage 2 train | `train_suzlon_cyclegan_cpu_smoke_20261112T083802Z` | COMPLETED: 4 iterations, all 8 losses finite, 12 checkpoints (`latest_net_G_A.pth` sha256 `7fe2b88c…`) |
| Stage 2 infer | `infer_suzlon_cyclegan_cpu_smoke_20261112T084459Z` | 2 outputs (128×128), deterministic on repeat, `yolo_label_created=false`, `label_source=none` |

Every PoC artifact is `POC_SYNTHETIC_WORKING_DATA`, `status=POC_ONLY`, `domain_semantics=UNVERIFIED_NONE`, `holdout_validation_status=HOLDOUT_NOT_AVAILABLE`. The PoC proves the software runs. It proves nothing about healthy-to-erosion translation.

## 3. Human crop review (domain preparation)

Candidate set `cset_6ec0b49164e3`: 115 native 512×512 crops placed with model blade hints only (no classification), 29 visual groups, from 79 frames of one 134.5 s clip (`BN_10592`, one turbine).

| Package | Crops | Reviewers | Result |
|---|---|---|---|
| Pilot `pkg_cset_6ec0b49164e3_4c7aa342` + R2 `…_r2_0a6bef8f` | 20 | Sravani Goddalla, Ram | 19/20 agree, kappa 0.898 |
| Batch 2 `…_b2_4b875884` + R2 `…_r2_0e9be0f3` | 25 | Sravani Goddalla, Ram | 25/25 agree, kappa 1.0 |
| Combined | 45 | | 44/45 agree (97.8%), kappa 0.955: 24 healthy, 20 erosion candidates |
| Adjudication `ADJ-52a0e0b31f0b4848` | 1 | none yet | OPEN: `CRP-52a0e0b31f0b4848` (healthy vs erosion), needs a third-person domain expert |
| Batch 3 `…_b3_d52b62f5` (49–97 s window) | 19 | none | Built, blinded, **no decisions. Halted at this checkpoint** |

All 90 verdicts are `PILOT_NOT_VERIFIED` because the guideline is not approved. Ram's pilot file had the wrong guideline label; corrected by immutable record `ICR-d1fabbff006c`, not by editing the file. No reviewer used other_defect, uncertain_unusable or not_blade.

## 4. Split planning result (read-only)

A split by visual group that passes every leakage check exists:

| Part | Crops | Groups | Clip time (s) |
|---|---|---|---|
| trainA healthy | 19 | 12 | 4.0–102.9 |
| testA healthy | 5 | 3 | 105.5–134.5 |
| trainB erosion | 16 | 11 | 30.1–102.9 |
| testB erosion | 4 | 3 | 49.6–96.1 |

No shared group, frame, crop or cross-partition near-duplicate (dHash ≤ 10). Minimum train/test frame gap 2.59 s. No folders were created.

**Why it is not used:** the labels are confounded.
- 16 of 20 erosion candidates lie in 49.6–96.1 s, where there are 0 healthy candidates. Timestamp alone predicts the label at 77.3% (leave-one-group-out, majority baseline 54.5%).
- Blade-hint box width predicts the label at 79.5% (AUC 0.18). Healthy crops come from views where the blade looks wider.
- Visual group Cramér's V 0.93; source frame 0.95. Only 3 groups contain both classes.
- The test set would be 5 + 4 crops, from one turbine.

## 5. Integrity at checkpoint

- Crop-review audit log: 97 events, hash chain intact (head `b532023b…`), 90 verdicts, 5 packages, 1 correction, 1 adjudication case, 0 approvals.
- 4 reviewer JSON files unchanged (sha256 recorded in the audit log).
- 79 original frames match every earlier recorded sha256; count and bytes match the baseline.
- No trainA/trainB/testA/testB folders except the Stage 0 technical smoke split. No `.pth` newer than 2026-11-12.
- Test suite: 499 passed, 1 skipped.

## 6. Blockers before US-GAN-02 can resume

1. Genuine project approval of `BLADE_EROSION_REVIEW_V1` (named approver, role, date, evidence reference). Then re-review or explicit ratification of pilot verdicts.
2. Adjudication of `CRP-52a0e0b31f0b4848` by a named third-person domain expert.
3. Data that breaks the confound: healthy and eroded areas in the same views, more turbines and clips. Batch 3 can be resumed later if wanted.
4. US-GAN-09 license decision for CycleGAN code, weights and outputs.
5. A real hold-out (`HOLDOUT_NOT_AVAILABLE` today).
