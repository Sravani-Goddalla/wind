---
guideline_version: BLADE_EROSION_REVIEW_V1
guideline_status: PROJECT_REVIEW_REQUIRED
domain_expert_reviewed: false
applies_to: 512x512 native-resolution blade crops (gan/review candidate sets)
experiment: CycleGAN verified healthy blade -> verified erosion blade
---

# Blade crop review guideline: BLADE_EROSION_REVIEW_V1

**guideline_status = PROJECT_REVIEW_REQUIRED**

## 0. Status and limits (read first)

- This is a **project working guideline**. It is **not** an engineering standard and **not a substitute for a Suzlon domain expert**.
  Wind-blade inspection judgement belongs to qualified Suzlon blade or inspection personnel.
- It has **not** been reviewed or approved by a domain expert. Every visual indicator, threshold and boundary rule below is a
  proposal that the expert must confirm, correct or replace. Items marked **[CONFIRM]** are the most likely to change.
- While the status is `PROJECT_REVIEW_REQUIRED`, verdicts recorded under this version **are stored in the audit log but are not counted as
  verified** and cannot be used to build any CycleGAN domain. The status changes only when the project owner records an approved
  version. Editing this file changes its SHA-256, which is stored with every verdict, so earlier verdicts stay traceable to the exact
  text they were made under. Verdicts made under a not-yet-approved text must be repeated after approval.
- Nothing here lets a model, script or rule decide a verdict. **A named human reviewer decides every crop.**

## 1. What you are looking at

- A 512 x 512 pixel crop cut at native resolution from a real inspection frame, plus a context image of the whole frame with the crop
  location outlined (yellow rectangle).
- The crop was placed using a model-predicted blade box. **That box is only a placement aid. It can be wrong**, so a crop may show tower,
  ground, sky or another part. Judge only what you can see.
- You are **not shown any defect prediction**. Do not look for them, and do not use any model output, earlier label or detector result to
  decide. Decide from the pixels, at 100% size (open the crop at full size), using the context image only to understand what the crop shows.

## 2. The five verdicts

Choose **exactly one** per crop. Nothing is pre-selected. If you are unsure between two verdicts, use the **precedence order in section 4**.

| # | Verdict | Use it when |
| --- | --- | --- |
| 1 | `healthy_blade_verified` | the crop is blade surface and you can positively confirm it has none of the listed defects |
| 2 | `erosion_blade_verified` | the crop is blade surface and erosion is clearly visible and is the defect type present |
| 3 | `other_defect` | a defect is clearly visible but it is not erosion, or erosion is mixed with another defect |
| 4 | `uncertain_unusable` | you cannot judge reliably (resolution, glare, blur, ambiguity, or you cannot tell defect classes apart) |
| 5 | `not_blade` | the crop is predominantly something other than blade surface |

A note is **required** for `other_defect` and `uncertain_unusable` (the system refuses them without one). Notes are encouraged for any
verdict where something unusual influenced your choice.

### 2.1 `healthy_blade_verified` (acceptance rules HEALTHY-1 to HEALTHY-7)

All seven must be true. If you cannot positively confirm one of them, the verdict is **not** `healthy_blade_verified`.

| Rule | Requirement |
| --- | --- |
| HEALTHY-1 | The crop is **predominantly blade surface**: about **75% or more** of the crop area is blade surface **[CONFIRM]**. |
| HEALTHY-2 | **No visible erosion** anywhere in the crop (see section 3.1). |
| HEALTHY-3 | **No visible crack** (see 3.2). |
| HEALTHY-4 | **No visible corrosion** or rust-like degradation or discoloration (see 3.3). |
| HEALTHY-5 | **No obvious coating damage**: no peeling, blistering, flaking, bare patches or missing paint (see 3.1 and 3.4). |
| HEALTHY-6 | **No shoe mark or scuff that should be treated as a defect.** A superficial mark that you judge cosmetic is described in the note but does not by itself block this verdict (see 3.5). If you are unsure whether a mark is cosmetic, use `uncertain_unusable`. |
| HEALTHY-7 | **No severe blur, glare or occlusion** that would prevent you from seeing the defects listed above. |

Absence of evidence is not enough: a blurred or glared crop cannot be "healthy". Natural dirt, shadows, a normal blade-tip or paint
boundary (see 3.6) and manufacturing features do not by themselves block the verdict; mention an unusual one in the note.

### 2.2 `erosion_blade_verified` (acceptance rules EROSION-1 to EROSION-4)

| Rule | Requirement |
| --- | --- |
| EROSION-1 | The crop is **predominantly blade surface**: about **50% or more** of the crop is blade surface **[CONFIRM]**. |
| EROSION-2 | **At least one erosion indicator is clearly visible** (list below), not merely suspected. |
| EROSION-3 | Erosion is **the defect type present**. If a crack, corrosion or discrete damage is also clearly visible, use `other_defect` and name both in the note (this keeps the erosion domain from being mixed). |
| EROSION-4 | The crop is sharp enough to see the surface texture at 100% (no severe blur, glare or occlusion). |

Erosion visual indicators (any clearly visible one qualifies under EROSION-2) **[CONFIRM]**:

- coating or material loss (paint or gelcoat thinned or missing over an area);
- a **roughened or worn** surface texture compared with the smooth surrounding blade;
- **irregular edge wear**, such as an uneven, worn or pitted edge;
- **exposed underlying material or primer** (a different colour or texture showing through the surface coating);
- **progressive surface loss**: a gradual transition from intact to worn areas, not a clean structural boundary.

An erosion area does not have to be large, but it must be unmistakable at 100% size. Faint, early or doubtful signs that you cannot
confidently call erosion **and** cannot confidently rule out are `uncertain_unusable`, never `healthy_blade_verified`.

### 2.3 `other_defect` (rules OTHER-1 to OTHER-3)

| Rule | Requirement |
| --- | --- |
| OTHER-1 | The crop is predominantly blade surface and a **defect or damage is clearly visible** that is a crack, corrosion, general damage, or a mark you judge a defect, and not (only) erosion. |
| OTHER-2 | Or erosion is clearly present **together with** another clearly visible defect type (EROSION-3). |
| OTHER-3 | The note names the defect type(s) you see, for example `crack`, `corrosion`, `chip or impact`, `shoe mark treated as defect`. |

### 2.4 `uncertain_unusable` (rules UNSURE-1 to UNSURE-4)

Use it when **any** of these is true. The note must say which and why.

| Rule | Condition |
| --- | --- |
| UNSURE-1 | **Resolution is insufficient**: the area is too small, too far or too soft to judge the surface at 100%. |
| UNSURE-2 | **Lighting or glare** prevents a reliable reading (blown-out highlights, deep shadow, reflections hiding the surface). |
| UNSURE-3 | The crop is **ambiguous**: you cannot tell whether a feature is a defect, a marking, dirt or a normal feature. |
| UNSURE-4 | **Several possible defect classes cannot be told apart confidently** (for example erosion versus corrosion versus a stain). |

Also use it when the crop is between about 50% and 75% blade and shows no clear defect (too little blade surface to certify it healthy),
and for blur or occlusion you judge severe. When in doubt between `uncertain_unusable` and a confident verdict, choose
`uncertain_unusable`: a wrongly confident "healthy" or "erosion" label damages the experiment far more than an excluded crop.

### 2.5 `not_blade` (rule NOTBLADE-1)

| Rule | Condition |
| --- | --- |
| NOTBLADE-1 | The crop is **predominantly (more than about 50%) tower, nacelle, hub, sky, vegetation, ground or another non-blade region** **[CONFIRM]**. |

The model's placement box is often imprecise, so `not_blade` is expected for some crops. It is not a fault of the reviewer.

## 3. Telling erosion apart from look-alikes

Describe, do not diagnose. These cues are visual aids **[CONFIRM]** and not a substitute for expert judgement.

### 3.1 Erosion (the target class)
Surface and coating wear: loss of coating or material, a roughened, pitted or worn texture, uneven worn edges, exposed primer or
underlying layer, and gradual transition from intact to worn areas.

### 3.2 Crack
A **narrow, linear fracture or split**. It has a thin line-like form that may be straight or branching. It is a break in the surface, not
a general loss of surface. If you see a thin linear split, use `other_defect` (note: crack), even if the surface nearby is worn.

### 3.3 Corrosion
**Corrosion or rust-like degradation or discoloration**, where it materially applies, for example rust-coloured streaks or stains
that look like corroded metal or fittings, or discoloured, blistered patches with oxidation-like colouring. Mere dirt or a water stain
that you cannot link to degradation is not corrosion. If you cannot tell corrosion from erosion or staining, use `uncertain_unusable`.

### 3.4 General damage
A **discrete chip, break, impact damage, gouge or missing structure**: a localised event with a defined shape, not a gradual wearing
away. Use `other_defect` (note: damage).

### 3.5 Shoe mark or scuff mark
A **superficial surface mark without material loss**: it sits on the surface and the surface beneath is intact and smooth. If you can
see material or coating loss in or around the mark, it is no longer "superficial": treat it as erosion or damage as appropriate. A
cosmetic mark that you judge harmless does not block `healthy_blade_verified` (rule HEALTHY-6), but record it in the note. If you are unsure
whether it is cosmetic, use `uncertain_unusable`.

### 3.6 Normal blade-tip or material boundary
A **consistent, manufactured transition or feature**, such as a tip colour or paint boundary, a seam, a bonded joint, a lightning
receptor or a normal edge. It is regular in shape and position, not deterioration. It is **not** a defect. Judge whether it is regular
and consistent (look at the context image and how it repeats), not whether it merely looks different. If you cannot decide whether a
boundary is a normal feature or deterioration, use `uncertain_unusable`. Record "contains normal tip or material boundary" in the note when
one is present.

### 3.7 Quick comparison

| Look-alike | Shape | Material loss? | Verdict if it is the only finding |
| --- | --- | --- | --- |
| Erosion | area-like, rough, gradual edges | yes | `erosion_blade_verified` |
| Crack | thin and linear | a split, not area loss | `other_defect` |
| Corrosion | colour or texture change, rust-like | degradation | `other_defect` |
| General damage | localised chip, gouge or break | yes, discrete | `other_defect` |
| Shoe or scuff mark | superficial surface mark | no | cosmetic: may stay `healthy_blade_verified`; unsure: `uncertain_unusable` |
| Normal tip or material boundary | regular, consistent | no | not a defect |

## 4. Precedence when more than one verdict seems to fit

Apply in this order and stop at the first that applies:

1. Predominantly not blade? -> `not_blade` (NOTBLADE-1).
2. Can you inspect it reliably? If not -> `uncertain_unusable` (UNSURE-1, UNSURE-2, UNSURE-3).
3. Can you tell the defect classes apart? If not -> `uncertain_unusable` (UNSURE-4).
4. Is a defect other than erosion clearly visible, or erosion together with another defect? -> `other_defect` (OTHER-1, OTHER-2).
5. Is erosion clearly visible and the only defect type? -> `erosion_blade_verified` (EROSION-1 to EROSION-4).
6. Are all of HEALTHY-1 to HEALTHY-7 confirmed? -> `healthy_blade_verified`.
7. Otherwise -> `uncertain_unusable`.

## 5. How reviews count

- Every crop needs **two different reviewers** who independently give the **same** domain verdict (`healthy_blade_verified` or
  `erosion_blade_verified`) under an **approved** guideline version before it counts as verified. Disagreements go to an adjudicator named by
  the project; they are never resolved by majority of models or scripts.
- Review blind: do not discuss a crop with the other reviewer before both have decided.
- Enter your real name and the guideline version exactly as `BLADE_EROSION_REVIEW_V1` in the review page.
- Only `healthy_blade_verified` and `erosion_blade_verified` can ever feed a CycleGAN domain. All other verdicts exclude the crop.
- Do not change a verdict to match a model, a previous label or a colleague. A later re-review by you supersedes your earlier verdict, and the
  history is kept.

## 6. Reviewer checklist

1. Open the crop at 100%. Look at the context image to see what the crop shows.
2. Apply section 4 in order.
3. Pick one verdict. Add a note where required (and wherever helpful).
4. If a rule above does not cover what you see, choose `uncertain_unusable` and describe it. This is how the guideline gets improved.

## 7. Open points for the domain expert

- Confirm or change the 75% and 50% blade-coverage thresholds.
- Confirm the erosion indicators and the erosion / corrosion / damage / scuff boundaries, ideally with Suzlon example images.
- Define how mild or early erosion is treated and whether a severity grading is wanted.
- Confirm which features count as normal blade-tip or material boundaries for this blade type.
- Decide the adjudicator and the approval step that moves the status from `PROJECT_REVIEW_REQUIRED` to an approved status.
