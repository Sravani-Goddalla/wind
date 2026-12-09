# BLADE_DEFECT_LABEL_GUIDELINE_V2_DRAFT

**status: PROJECT_REVIEW_REQUIRED** - POC_DEMO_NOT_PRODUCTION - not an engineering standard, not domain-expert approved.

Purpose: decide the project's erosion label convention BEFORE more labels or synthetic data are made. The A/B POC showed that the human PoC boxes are region-style (median 78 x 212 px, p90 306 x 946 px in frame pixels) while every model boxes single streaks, and that the production model calls many of the same brown streaks *corrosion*.

## The two box conventions

| | A: one region box | B: tight localised boxes |
|---|---|---|
| What | one box around the whole affected area | one box per visible streak / patch |
| Matches | the existing PoC labels | how the models currently predict |
| Pros | fast to draw; good for 'is this area affected?' | consistent extent; trains localisation; IoU-based metrics are meaningful |
| Cons | box extent is subjective, so IoU 0.5 is hard to reach; boxes split across tiles | slower to draw; many small boxes; needs a minimum size |

## Examples (real training-side images; panels: crop | A | B)

Convention A boxes are the existing human PoC erosion boxes where they exist. Convention B boxes are an automatic pixel-contrast illustration. **No illustration is a label, and no existing label was changed.** Model-class text is shown only to explain the taxonomy question.

### EX01 - LIKELY_EROSION
![EX01](examples/EX01_LIKELY_EROSION.png)

- frame `vlcsnap-2025-09-30-16h40m15s669.png` at [1358, 1096]
- evidence: two reviewers (Ram, Sravani Goddalla) both chose erosion_blade_verified for crop CRP-0e223efa7e0631dc (guideline V1, PROJECT_REVIEW_REQUIRED)
- A: 1 region box(es) (existing human PoC erosion boxes)
- B: 7 tight box(es) (pixel-contrast components inside the region (automatic illustration, NOT a label))
- production model view: corrosion 0.53, corrosion 0.48, corrosion 0.29

### EX02 - LIKELY_EROSION
![EX02](examples/EX02_LIKELY_EROSION.png)

- frame `vlcsnap-2025-09-30-16h40m58s931.png` at [2238, 546]
- evidence: two reviewers (Ram, Sravani Goddalla) both chose erosion_blade_verified for crop CRP-a42240972107f970 (guideline V1, PROJECT_REVIEW_REQUIRED)
- A: 3 region box(es) (existing human PoC erosion boxes)
- B: 13 tight box(es) (pixel-contrast components inside the region (automatic illustration, NOT a label))
- production model view: erosion 0.59

### EX03 - LIKELY_EROSION
![EX03](examples/EX03_LIKELY_EROSION.png)

- frame `vlcsnap-2025-09-30-16h40m14s922.png` at [1346, 1606]
- evidence: two reviewers (Ram, Sravani Goddalla) both chose erosion_blade_verified for crop CRP-fdacbb7087b1ee48 (guideline V1, PROJECT_REVIEW_REQUIRED)
- A: 1 region box(es) (existing human PoC erosion boxes)
- B: 7 tight box(es) (pixel-contrast components inside the region (automatic illustration, NOT a label))
- production model view: corrosion 0.36, corrosion 0.35, corrosion 0.34

### EX04 - LIKELY_EROSION
![EX04](examples/EX04_LIKELY_EROSION.png)

- frame `vlcsnap-2025-09-30-16h41m01s384.png` at [1054, 207]
- evidence: two reviewers (Ram, Sravani Goddalla) both chose erosion_blade_verified for crop CRP-ad4671560a30c687 (guideline V1, PROJECT_REVIEW_REQUIRED)
- A: 2 region box(es) (existing human PoC erosion boxes)
- B: 10 tight box(es) (pixel-contrast components inside the region (automatic illustration, NOT a label))
- production model view: erosion 0.84, erosion 0.62, erosion 0.56, erosion 0.43, erosion 0.36, erosion 0.35

### EX05 - LIKELY_CORROSION_OR_STAINING
![EX05](examples/EX05_LIKELY_CORROSION_OR_STAINING.png)

- frame `vlcsnap-2025-09-30-16h40m47s126.png` at [3019, 968]
- evidence: LOW-CONFIDENCE: production model predicts corrosion (0.40) where the human PoC annotator drew NO erosion box (only 6 such suggestions exist on the training tiles; none >= 0.5)
- A: 1 region box(es) (illustrative region around the production model's corrosion suggestions (NOT a label))
- B: 1 tight box(es) (pixel-contrast components inside the region (automatic illustration, NOT a label))
- production model view: corrosion 0.40

### EX06 - LIKELY_CORROSION_OR_STAINING
![EX06](examples/EX06_LIKELY_CORROSION_OR_STAINING.png)

- frame `vlcsnap-2025-09-30-16h40m34s496.png` at [3157, 0]
- evidence: LOW-CONFIDENCE: production model predicts corrosion (0.39) where the human PoC annotator drew NO erosion box (only 6 such suggestions exist on the training tiles; none >= 0.5)
- A: 1 region box(es) (illustrative region around the production model's corrosion suggestions (NOT a label))
- B: 1 tight box(es) (pixel-contrast components inside the region (automatic illustration, NOT a label))
- production model view: corrosion 0.39, corrosion 0.33

### EX07 - LIKELY_CORROSION_OR_STAINING
![EX07](examples/EX07_LIKELY_CORROSION_OR_STAINING.png)

- frame `vlcsnap-2025-09-30-16h40m34s496.png` at [2073, 1095]
- evidence: LOW-CONFIDENCE: production model predicts corrosion (0.35) where the human PoC annotator drew NO erosion box (only 6 such suggestions exist on the training tiles; none >= 0.5)
- A: 1 region box(es) (illustrative region around the production model's corrosion suggestions (NOT a label))
- B: 3 tight box(es) (pixel-contrast components inside the region (automatic illustration, NOT a label))
- production model view: corrosion 0.35, corrosion 0.34, corrosion 0.34

### EX08 - LIKELY_CORROSION_OR_STAINING
![EX08](examples/EX08_LIKELY_CORROSION_OR_STAINING.png)

- frame `vlcsnap-2025-09-30-16h40m36s929.png` at [3328, 817]
- evidence: LOW-CONFIDENCE: production model predicts corrosion (0.32) where the human PoC annotator drew NO erosion box (only 6 such suggestions exist on the training tiles; none >= 0.5)
- A: 1 region box(es) (illustrative region around the production model's corrosion suggestions (NOT a label))
- B: 1 tight box(es) (pixel-contrast components inside the region (automatic illustration, NOT a label))
- production model view: corrosion 0.32

### EX09 - AMBIGUOUS_EROSION_VS_CORROSION
![EX09](examples/EX09_AMBIGUOUS_EROSION_VS_CORROSION.png)

- frame `vlcsnap-2025-09-30-16h40m14s922.png` at [678, 539]
- evidence: human PoC label says erosion; the production model says corrosion (0.89) on the same pixels
- A: 1 region box(es) (existing human PoC erosion boxes)
- B: 7 tight box(es) (pixel-contrast components inside the region (automatic illustration, NOT a label))
- production model view: corrosion 0.89

### EX10 - AMBIGUOUS_EROSION_VS_CORROSION
![EX10](examples/EX10_AMBIGUOUS_EROSION_VS_CORROSION.png)

- frame `vlcsnap-2025-09-30-16h40m15s669.png` at [693, 470]
- evidence: human PoC label says erosion; the production model says corrosion (0.78) on the same pixels
- A: 1 region box(es) (existing human PoC erosion boxes)
- B: 9 tight box(es) (pixel-contrast components inside the region (automatic illustration, NOT a label))
- production model view: corrosion 0.78, corrosion 0.48

### EX11 - AMBIGUOUS_EROSION_VS_CORROSION
![EX11](examples/EX11_AMBIGUOUS_EROSION_VS_CORROSION.png)

- frame `vlcsnap-2025-09-30-16h40m34s496.png` at [2498, 110]
- evidence: human PoC label says erosion; the production model says corrosion (0.67) on the same pixels
- A: 1 region box(es) (existing human PoC erosion boxes)
- B: 3 tight box(es) (pixel-contrast components inside the region (automatic illustration, NOT a label))
- production model view: corrosion 0.67, corrosion 0.43

### EX12 - AMBIGUOUS_EROSION_VS_CORROSION
![EX12](examples/EX12_AMBIGUOUS_EROSION_VS_CORROSION.png)

- frame `vlcsnap-2025-09-30-16h40m36s929.png` at [2742, 0]
- evidence: human PoC label says erosion; the production model says corrosion (0.66) on the same pixels
- A: 2 region box(es) (existing human PoC erosion boxes)
- B: 5 tight box(es) (pixel-contrast components inside the region (automatic illustration, NOT a label))
- production model view: corrosion 0.66

## Decisions requested (convention_review.html)

- **Box convention for erosion**: A_REGION / B_TIGHT / A_AND_B_SEPARATE / NEEDS_DOMAIN_EXPERT
- **Brown / rust-coloured streaks on the blade surface are**: EROSION / CORROSION / STAINING_NOT_A_DEFECT / NEW_CLASS / NEEDS_DOMAIN_EXPERT
- **A defect crossing a 1024 px tile edge**: KEEP_CLIPPED_PARTS / KEEP_IF_50PCT / NEEDS_DISCUSSION
- **Smallest defect worth a box (frame pixels)**: 12 / 24 / 48 / NEEDS_DISCUSSION
- For every example: EROSION / CORROSION / STAINING_NOT_A_DEFECT / OTHER_DEFECT / NO_DEFECT / CANNOT_TELL

Nothing is pre-selected. A named reviewer and role are required. The export is a proposal; the status stays PROJECT_REVIEW_REQUIRED until the project owner and a Suzlon blade expert approve a version.

Related: `gan/review/guidelines/blade_erosion_review_v1.md` (crop-level verdict guideline, also PROJECT_REVIEW_REQUIRED).
