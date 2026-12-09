# US-GAN-05 checkpoint: tag and trace synthetic data

Date: 2026-11-15.

- **US-GAN-05 ENGINEERING IMPLEMENTATION COMPLETE**
- **HISTORICAL CONTAMINATION REMAINS PHYSICALLY STORED BUT CUSTOMER-HIDDEN** (decision: hide in place)

## 1. Acceptance criteria (Suzlon_Enhancement_User_Stories_v1.1.docx)

| # | Criterion | Status |
|---|---|---|
| AC1 | Every synthetic image carries a 'synthetic' flag and lineage (source frame, generator version, batch ID) | COMPLETE through the read-only registry: 120 images, all flagged synthetic. procedural-v2 native; procedural-v1 and CycleGAN PoC derived and marked; 2 legacy preview images PARTIAL |
| AC2 | Synthetic images can never be added to the real hold-out test set; the pipeline blocks such an action | COMPLETE: name, path and sidecar rules plus exact-content SHA-256 in `create_holdout`, `verify_holdout`, `assert_valid_holdout_members`. No real hold-out exists yet |
| AC3 | Synthetic images are never shown in inspection results or reports for a turbine | COMPLETE for every customer-facing path: uploads rejected before inference, history filtered on read, synthetic session files not served |

## 2. Implementation

- `gan/synthetic_registry.py`: `build_registry()`, `lookup_sha256()`, `is_known_synthetic()`, `lineage_report()`, `is_synthetic_file()`. Indexed by image SHA-256. Rebuilt from the files each call (hashes cached by path, size, mtime). Legacy metadata is never rewritten; every derived field is listed with a note.
- `gan/inspection_guard.py`: upload check (registry SHA-256, `syn_` names, CycleGAN PoC names), history filter, session check, output-path check. Imports no model.
- `main.py`: `/predict` and `/bulk_predict` check the uploaded bytes first and return HTTP 422 `SYNTHETIC_IMAGE_REJECTED` with nothing saved, inferred, drawn, reported or logged (bulk: one synthetic file rejects the whole request). `/all_results`, `/get_reports`, `/get_supervisors` return only customer-visible entries. `/report_issue` and `/tag_supervisor` refuse synthetic sessions. `/outputs_new/...` returns a generic 404 for synthetic session files.
- `gan_curation.py`: hold-out guards also check exact content against the registry.
- Tests: `tests/test_synthetic_registry.py` (12), `tests/test_inspection_guard.py` (12; real `main.app` routes over HTTP with a fake inference module).

## 3. Verification (read-only on real data)

| Item | Result |
|---|---|
| Full suite | 646 passed, 1 skipped (622 before; 24 new) |
| Registry | 120 images, 117 distinct SHA-256 |
| Lineage | procedural-v2 6 COMPLETE; procedural-v1 110 DERIVED (generator name/version split from `procedural-v1`, source-frame SHA-256 computed now); CycleGAN 2 DERIVED (run_id to batch_id, commit + checkpoint to version); 2 legacy `preview.jpg` PARTIAL |
| Renamed exact copies | Detected for procedural-v1, procedural-v2 and CycleGAN; upload rejected and hold-out blocked although name rules saw nothing |
| Genuine real frame | Upload accepted; hold-out member allowed |
| Stored historical results | 292 |
| Hidden synthetic results | 288: 273 by synthetic session name, 15 by exact content (uploads stored under extension-less hash-like names with innocent session ids) |
| Customer-visible results | 4 |
| Report serving | 315 synthetic session folders: 918 of 918 files refused. 192 other folders: 579 of 579 files served |
| Preservation | Unchanged by hash: 79 originals, ground truth (absent), annotation and crop-review audits, CycleGAN PoC (60), synthetic batches (367), outputs_new (1,531), winddefects.db, results_log.json, reports.json, supervisors.json, frontend src, Node backend, approval files, class mapping, config |

## 4. Remaining gaps

1. Exact-content matching only: a re-encoded, resized or cropped synthetic image has another hash and is not detected (no perceptual matching in this scope).
2. Historical contamination stays on disk (results_log.json, 315 outputs_new folders) by decision; it is hidden, not removed.
3. The 80 `winddefects.db` rows are all named `image.jpg` and cannot be traced; the database is not read by the inspection API routes changed here.
4. Legacy procedural-v1 lineage is derived, not recorded; the derivation is labelled on every record.
5. No real hold-out exists, so AC2 is proven by tests only.

## 5. SECURITY_FOLLOWUP_REQUIRED

- **Affected route:** `GET /outputs_new/{path:path}` in `main.py` (`serve_output_files`).
- **Risk:** the requested path is joined to the output folder without checking that the resolved file stays inside it, so a crafted path could read files outside `outputs_new`. The error response also echoes the absolute server path.
- **US-GAN-05 effect:** the synthetic check is made on the resolved path, so it cannot be bypassed to reach a synthetic session; the general containment problem is unchanged.
- **Suggested remediation:** resolve the requested path (`os.path.realpath`) and serve it only if it is inside the resolved output folder (`os.path.commonpath` equals the folder); otherwise return a generic 404. Do not include filesystem paths in error responses. Add tests for the containment rule.
