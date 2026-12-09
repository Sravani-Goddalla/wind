# US-GAN-04 checkpoint: quality gate before synthetic images enter training

Date: 2026-11-15. Engineering work is **FROZEN** at this checkpoint.

- **US-GAN-04 ENGINEERING IMPLEMENTATION COMPLETE**
- **REAL QUALITY-GATE EXECUTION BLOCKED_BY_DATA_AND_APPROVALS**

No feature extractor was installed, no weights were downloaded, no production FID/KID threshold was set and no production gate run was made.

## 1. Acceptance criteria (Suzlon_Enhancement_User_Stories_v1.1.docx)

| # | Criterion | Engineering | Real execution |
|---|---|---|---|
| AC1 | FID and KID per class against real images; batches above the configured threshold are rejected | COMPLETE | BLOCKED: no real references, no approved extractor, no thresholds |
| AC2 | Random sample (configurable size) shown to an SME for accept/reject; rejected images excluded | COMPLETE | BLOCKED: no named SME reviewer |
| AC3 | Gate results (scores, reviewer, decision, date) stored per batch | COMPLETE | No real gate result exists (none was faked) |

## 2. What was built

| Part | Behaviour |
|---|---|
| FID | In-repository numpy implementation from feature mean and covariance. Exactly symmetric; stable for singular covariances; rejects NaN, infinity and too-small matrices; records extractor identity |
| KID | Unbiased MMD² with the polynomial kernel (degree 3, gamma 1/d, coef0 1). Deterministic for a seed; fails on too few samples; never shrinks the subset size; records its exact configuration |
| Feature extractor | Abstraction only. Production needs a registered implementation, a locally stored weights file whose SHA-256 matches, licence status APPROVED and evidence. Nothing is downloaded. No implementation is registered, so the result is `FEATURE_EXTRACTOR_UNAVAILABLE` |
| Thresholds | None set. Missing threshold gives `BLOCKED` / `THRESHOLD_NOT_CONFIGURED`, never PASS |
| Real reference | Only the human-decided ground-truth export (approved/corrected images with boxes of the class). Excludes synthetic, CycleGAN PoC, crop-review, predicted-label, changed, hold-out, low-quality and too-small images. Crop-review pilot candidates are never references |
| Synthetic input | Only images that pass US-GAN-03 label validation. CycleGAN PoC (`label_source=none`) is refused (`BATCH_NOT_GOVERNED`, `LABEL_SOURCE_NONE`) |
| SME review | Deterministic sample (batch ID, manifest hash, seed, size). Offline page with image, validated box and defect class; ACCEPT/REJECT only; nothing pre-selected; no confidence shown. Every sampled image needs a decision; named, non-reserved reviewer; write-once review record. No review gives `SME_REVIEW_PENDING` |
| Per-image SME rejection | A rejected image is added to `excluded_image_ids`, becomes training-ineligible and stays stored |
| Safety rule | If SME exclusions leave zero training-eligible images, the gate is `BLOCKED` / `NO_ELIGIBLE_IMAGES_AFTER_SME_REVIEW`, whatever FID/KID said. It is re-checked when the gate status is read |
| Batch rejection-rate policy | `NOT_CONFIGURED`. Not defined by US-GAN-04 and not invented. If every sampled image is rejected but unsampled eligible images remain, the batch is not rejected automatically |
| Gate record | Write-once `<batch>/quality_gate/gate_result_<n>.json` with record hash, batch ID, manifest SHA-256, target class, per-class counts, scores and thresholds, extractor identity and approval status, SME package, sample size, seed, reviewer, decisions-file hash, accepted/rejected IDs, review date, automated/SME/final decisions, excluded and remaining image IDs and creation date. The latest valid record applies; a newer tampered record fails closed; a changed manifest gives `QUALITY_GATE_STALE` |
| Eligibility | `QUALITY_GATE_NOT_PASSED` added to synthetic training eligibility. A PASSED gate does not override any other failure. Test-only results are never accepted. Evaluation eligibility is always false |
| CLI | `quality-score`, `quality-sample`, `quality-import`, `quality-status`; exit code 2 unless PASSED |

## 3. Files

- Created: `gan/quality_gate.py`, `tests/test_quality_gate.py`, this report.
- Modified: `gan/separation.py`, `gan/cli.py`, `gan_curation.py` (fail-closed defaults), `tests/test_gan_separation.py`, and one assertion in `tests/test_cyclegan_poc.py` that lists exact eligibility reasons.

## 4. Verification

- Full suite: **622 passed, 1 skipped** (558 before US-GAN-04; 64 new tests).
- `quality-status` (read-only) on existing batches:

| Batch | Kind | Gate | Reasons |
|---|---|---|---|
| `b_20261111_060335_9c0dfe` | procedural-v2 | BLOCKED | THRESHOLD_NOT_CONFIGURED, FEATURE_EXTRACTOR_UNAVAILABLE, INSUFFICIENT_REAL_REFERENCE (0), INSUFFICIENT_SYNTHETIC_SAMPLES (3) |
| `b_20261111_060441_8399db` | procedural-v2 | BLOCKED | same |
| `20261104_225059_d38beb` | procedural-v1 | BLOCKED | BATCH_NOT_GOVERNED (still QUARANTINED_LEGACY) |
| `20261104_225826_e96ff7` | procedural-v1 | BLOCKED | BATCH_NOT_GOVERNED (still QUARANTINED_LEGACY) |

- Training-eligible synthetic batches: **0**. Evaluation-eligible: **0**.
- Unchanged (hash-checked): 79 original images, ground truth (absent), annotation and crop-review audit logs, 60 CycleGAN PoC files, 367 procedural-v1/v2 files, `class_mapping.json`, `generator_approvals.json`, `localizer_approvals.json`, `gan_curation_config.json`. No `quality_gate` folder exists in real data.

## 5. Blockers for a real gate run

1. Authoritative real annotations per class (no ground-truth export exists; also blocks the US-GAN-01 hold-out).
2. An approved feature extractor: choice, licence decision, hash-pinned local weights, registered implementation.
3. Agreed production FID and KID thresholds per class.
4. A named SME reviewer.
5. Enough synthetic images per batch (3 today; the KID default subset size is 1000).

Separately from the gate, training stays blocked by the generator licence gate, the missing class-mapping production approval and the missing real hold-out.

## 6. Known test-environment issue

A full run once hit `PermissionError [WinError 5]` while a test replaced `job.json` (existing `atomic_write_json`, Windows file lock). It is intermittent, predates US-GAN-04, and the affected tests pass on re-run.
