Crop review package pkg_cset_6ec0b49164e3_4c7aa342  (20 crops)

Open index.html in a browser (no network is used). For each crop choose exactly ONE verdict; nothing is pre-selected.
  healthy_blade_verified   the whole 512x512 crop shows blade surface with no defect
  erosion_blade_verified   the crop shows blade-surface erosion
  other_defect            another defect or feature is visible (note required: what)
  uncertain_unusable      cannot decide / blurred / occluded (note required: why)
  not_blade               the crop is not blade surface (sky, tower, hub, ...)
Enter your real name and the APPROVED guideline version, then use "Download decisions (JSON)".
Record them with:  python -m gan.review.cli record-verdicts --package pkg_cset_6ec0b49164e3_4c7aa342 --file <downloaded.json>
Model predictions are intentionally not shown. A crop counts as verified only after two independent reviewers agree.
