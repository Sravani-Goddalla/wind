# A/B POC 20261126T054254Z  (POC_DEMO_NOT_PRODUCTION)

Controlled REAL_ONLY vs REAL_PLUS_GAN comparison. Phase 1 only: nothing is trained.

All files here are POC working data (never ground truth, never production). Labels are POC_HUMAN_LABEL / POC_HUMAN_REVIEWED.

## What you do (in this order)
1. `gan_review/index.html`: decide each of the 13 outputs; export the JSON; `python -m gan.poc.ab_poc import-gan-review <json>`.
2. `python -m gan.poc.ab_poc build-gan-boxes`; draw boxes on the selected outputs in `gan_boxes/index.html`; `import-gan-boxes <json>`.
3. `annotate_eval/index.html` (annotate EVALUATION frames first); `import-real <json>`; `precheck-eval`. If it reports INSUFFICIENT_EROSION_FOR_AB_COMPARISON, STOP.
4. `annotate_train/index.html`; `import-real <json>`; `freeze`.

Proposed frames: eval 12 (+7 reserve), train 24 (+2 reserve). Leakage check: PASS. Pages: {"eval": {"path": "annotate_eval/index.html", "manifest_sha256": "79b689b3bdd5a457caf6853541281348510c888222a455fcf3285c12957290dd", "frames": 19}, "train": {"path": "annotate_train/index.html", "manifest_sha256": "dbb3b2ac54f5cdbf061971990a17ad5932582073028d066df49937c714bdad9e", "frames": 26}}
