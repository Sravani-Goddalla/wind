# EP-02 demo evidence images

Created 2026-11-16 from existing project evidence. No CycleGAN or YOLO training or inference ran, no synthetic data was generated, no model was promoted and no protected file was changed (see 16).

Evidence types:

- **REAL EXECUTION EVIDENCE:** output of a real, read-only command or a hash check on the real project data.
- **POC_DEMO EVIDENCE:** a real recorded PoC run, or the isolated POC_DEMO flow. Never production.
- **TEST/ENGINEERING EVIDENCE:** test results, source layout, or real code exercised in an isolated set-up (fake inference module, throw-away folder, generated test image).

| PNG | User story | What it proves | Evidence type | Source |
|---|---|---|---|---|
| 01_Final_Tests.png | EP-02 (all) | The final checkpoint suite result is 783 passed, 1 skipped, with per-area case counts for the EP-02 test modules | TEST/ENGINEERING EVIDENCE | Recorded full run of 2026-11-16 (782 passed, 1 skipped, 1 known intermittent WinError 5 error that passed on re-run alone); per-file counts from `pytest --collect-only` (no tests executed for the image) |
| 02_User_Stories.png | US-GAN-01 to 09 | Engineering status of each story; production validation pending | TEST/ENGINEERING EVIDENCE | `gan/evaluations/EP_02_Consolidated_Checkpoint_Report.md` |
| 03_Project_Structure.png | US-GAN-02 to 08 | Where each capability is implemented | TEST/ENGINEERING EVIDENCE | Source tree of `ml-api-python` |
| 04_CycleGAN_Training.png | US-GAN-02 | The demo training completed: 256x256, resnet_6blocks, ngf/ndf 16, CPU, 60 epochs, 1,140 iterations, 85.2 min, losses finite, checkpoint hashes | POC_DEMO EVIDENCE | `demo_train_manifest.json`, `train_opt.txt`, `poc_infer_manifest.json` of the recorded run |
| 05_CycleGAN_Outputs.png | US-GAN-02 | All 20 outputs (13 G_A, 7 G_B) next to their originals, in inference order, none selected or hidden | POC_DEMO EVIDENCE | Existing images in `demo_infer_cgdemo_20261115T144909Z` and its source crops (read only, resized for display) |
| 06_CycleGAN_Review.png | US-GAN-02 | The human review page, with all six choices and nothing selected; 0 decisions recorded | POC_DEMO EVIDENCE | `demo_review_cgdemo_20261115T144909Z/index.html` rendered unmodified with headless Microsoft Edge; `cyclegan_review status` |
| 07_CycleGAN_Provenance.png | US-GAN-02, US-GAN-05 | One output's full provenance and its fixed non-eligibility | REAL EXECUTION EVIDENCE (of a POC_DEMO run) | `meta/CRP-cdcc15ae4953c66a__cyclegan_demo_fakeB.json`, values copied unchanged |
| 08_Auto_Label.png | US-GAN-03 | Mask to box to YOLO label to validation, on a real procedural-v2 sample; `label_source = generation_mask`; recomputed verification status LABELED with 0 problems (shown as validation = PASSED) | REAL EXECUTION EVIDENCE | `syn_b_20261111_060335_9c0dfe_0000` image, mask, label and metadata; `synthetic_labels.verify_image_label` run read-only. The batch is DEVELOPMENT_ONLY |
| 09_Quality_Gate.png | US-GAN-04 | The gate fails closed: BLOCKED with THRESHOLD_NOT_CONFIGURED, FEATURE_EXTRACTOR_UNAVAILABLE, INSUFFICIENT_REAL_REFERENCE, INSUFFICIENT_SYNTHETIC_SAMPLES; FID/KID null | REAL EXECUTION EVIDENCE | `python -m gan.cli quality-status b_20261111_060335_9c0dfe` (read-only) |
| 10_Synthetic_Protection.png | US-GAN-05 | A CycleGAN output renamed `DJI_0001.png` gets HTTP 422 `SYNTHETIC_IMAGE_REJECTED`, matched by SHA-256; inference not called; nothing written | TEST/ENGINEERING EVIDENCE | Real `main.py` routes and real synthetic registry through FastAPI TestClient, with a fake inference module and a throw-away working folder; real `results_log.json` hash unchanged |
| 11_Retrain_Plan.png | US-GAN-06 | The production retrain plan is BLOCKED (HOLDOUT_NOT_AVAILABLE, NO_AUTHORITATIVE_REAL_TRAINING_DATA, NO_TRAINING_ELIGIBLE_SYNTHETIC_DATA, SYNTHETIC_SHARE_NOT_CONFIGURED); the workflow is ready | REAL EXECUTION EVIDENCE | `python -m gan.cli retrain-plan` (read-only; no training) |
| 12_Augmentation.png | US-GAN-07 | Motion blur, glare and perspective from `gan/field_augment.py`, with the YOLO box carried through; POC_DEMO_CONFIG ranges; production NOT_CONFIGURED | TEST/ENGINEERING EVIDENCE | Image generated in memory (not a real or CycleGAN image); fixed test parameters inside the POC ranges |
| 13_Model_Registry.png | US-GAN-08 | Active production versions, weights SHA-256 verified, registry audit OK, provenance UNKNOWN | REAL EXECUTION EVIDENCE | `python -m gan.cli model-status` (read-only; file-system paths omitted) |
| 14_Model_Version.png | US-GAN-08 | `GET /model_version` returns 200 with the real active anomaly and components versions and no file-system paths | TEST/ENGINEERING EVIDENCE | Real `main.py` route started from the verified production registry, via FastAPI TestClient with a fake inference module |
| 15_Rollback.png | US-GAN-08 | Register, compare, gate (TEST_ONLY), test approval, activate and roll back work end to end; production `active.json` not changed | POC_DEMO EVIDENCE | The existing POC_DEMO script run in a throw-away POC_DEMO registry with fixture weights and TEST_ONLY approvals. Not a production promotion |
| 16_Preservation.png | EP-02 (all) | Originals, CycleGAN outputs and checkpoints, weights, `active.json`, `results_log.json`, audit logs and approvals are unchanged | REAL EXECUTION EVIDENCE | SHA-256, size and mtime comparison of every protected file before and after creating these images |

Notes:

- 06 is a browser rendering of the real file, cropped to the first of 20 items.
- 08, 12 and 15 add display overlays (boxes, arrows) only inside the PNG. No project file was edited.
- No image shows credentials or tokens. Personal paths are reduced to project-relative names.
