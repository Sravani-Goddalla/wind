# SYNTHETIC_GENERATION_V2 - diagnostics and plan

**POC_DEMO_NOT_PRODUCTION. Planning only: nothing downloaded, installed, generated or trained. The frozen A/B experiment was only read.**

Files: `diagnostics/diagnostics.json`, `diagnostics/diagnostics_extra.json`, `diagnostics/predictions_BASE.json`, `diagnostics/overlays/*.png` (12 frames, 4 panels each: human labels, Base, Model A, Model B).

## 1. Base-model benchmark (same evaluator, same 96 frozen evaluation tiles, 106 erosion box parts, conf 0.25, IoU 0.5)

| Metric | Base (unchanged) | Model A | Model B |
|---|---|---|---|
| Erosion precision | 0.030 | 0.500 | 0.438 |
| Erosion recall | 0.009 (1 TP) | 0.075 | 0.066 |
| Erosion AP50 | 0.001 | 0.167 | 0.140 |
| Erosion AP50-95 | 0.000 | 0.066 | 0.044 |
| False positives, all classes | 156 | 8 | 9 |
| of which corrosion / damage / erosion / crack | 111 / 11 / 32 / 2 | 0 / 0 / 8 / 0 | 0 / 0 / 9 / 0 |
| FPPI per frame | 13.0 | 0.67 | 0.75 |
| **Class-agnostic recall** (any class counts) | **0.264** | 0.075 | 0.066 |

For reference, the checkpoint reports P 0.68 / R 0.57 / mAP50 0.63 on its own Colab validation split, which is not on this machine.

## 2. Human evaluation-label audit (12 frozen evaluation frames, 85 boxes)

| Check | Result |
|---|---|
| Duplicate pairs (IoU >= 0.5) | 0 |
| Contained pairs (>= 80% inside another) | 0 |
| Overlapping pairs (any overlap) | 4 (small edge overlaps) |
| Unusually large (>= 2% of frame or a side >= 30%) | 13 of 85 |
| Crossing a 1024 tile boundary | 25 of 85 (they become 2+ tile parts) |
| Entirely in the excluded bottom strip | 3 |
| Size, frame px (p10 / p50 / p90) | width 42 / 78 / 306; height 61 / 212 / 946 |
| Long:short aspect (p50 / p90 / max) | 2.8 / 5.5 / 12.1 |

Training labels follow the same style, and are larger: median sqrt-area 160 px against 128 px, with one box covering 1020 x 2160 px, the whole frame height.

The labels are internally consistent: no duplicates and no nesting. Their **style**, though, is region-level. Typically one tall box encloses a group of brown streaks.

## 3. Why recall is about 7%

Three separate causes, from the numbers and overlays:

1. **Label convention mismatch (localisation).** The humans box regions (height p90 887 px per tile part). The models box individual streaks: Base height p90 265 px, Model A and B max about 300 px. Model A recall at conf 0.01 is 0.85 at IoU 0.1 but 0.55 at IoU 0.5. The models find the erosion but cannot match the box extent. For GT parts with sqrt-area of 250 px or more, recall at conf 0.25 is 0 of 21 for every model.
2. **Class taxonomy conflict (base model).** The base model touches 73 of 106 GT parts, but mostly calls them **corrosion** (358 corrosion predictions at conf >= 0.1, against 83 erosion). Class-agnostic, its recall is 0.264, three times Model A's. What the PoC labels call "erosion" (brown streaks) matches what the production model was trained to call corrosion or damage. Fine-tuning A and B on erosion-only labels erased the other classes entirely: 0 non-erosion predictions.
3. **Under-confidence after short fine-tuning.** Model A recall at IoU 0.5 is 0.55 at conf 0.01, 0.37 at 0.05, 0.24 at 0.1 and 0.075 at 0.25. The 0.25 operating point sits above most correct detections. This comes from 137 tiles, 20 epochs and a frozen backbone.

**Implication for synthetic data.** None of these three causes is "too few erosion examples", so V2 synthetic images alone are unlikely to fix recall. My recommendation is to resolve the label convention first, before generating data:
- region boxes or instance boxes;
- what "erosion" means versus corrosion or staining. This needs a domain or Suzlon inspection decision.

Otherwise generated data would inherit the same conflict. This is a recommendation; nothing has been changed.

## 4. SYNTHETIC_GENERATION_V2 design (proposed, not started)

**Pipeline per candidate**
1. **Source:** a human-approved *healthy* blade region from a training-side frame only. It must be at least 5 s from every evaluation frame, and never a frozen evaluation frame (same leakage rules L1 to L12). The crop is 1024 x 1024 at native scale, so no rescaling is needed for the detector.
2. **Explicit mask:** a binary mask drawn or generated inside a human-approved "blade allowed region". Shapes follow the human erosion statistics, which become S/M/L size classes: small sqrt-area 50 to 90 px, medium 90 to 250 px, large 250 to 530 px, elongated along the blade (aspect 2 to 6). Blade positions vary: leading edge, mid-chord, near the tile edge. The mask is saved as a PNG.
3. **Generation restricted to the mask:** inpainting with a fixed prompt, negative prompt, seed and steps.
4. **Hard composite:** `out = mask_feathered * generated + (1 - mask_feathered) * source`. The VAE alters pixels outside the mask, so the composite restores them. QC then verifies that pixels outside the mask plus a 4 px feather band are **byte-identical** to the source.
5. **Automatic YOLO box from the mask:** one box per connected mask component (>= 12 px each side), validated by the US-GAN-03 validator. The box is derived from the mask, never from a model prediction.
6. **Provenance and marking:** each candidate's JSON records source frame SHA-256, crop xy, mask SHA-256, model id and revision SHA, sampler, steps, guidance, seed, prompt, software versions and output SHA-256. Each candidate also gets the markers SYNTHETIC, POC_DEMO_NOT_PRODUCTION, NOT_GROUND_TRUTH and evaluation_eligible=false. The filename is prefixed `SYN_` and a small "SYNTHETIC" corner tag is shown on the review copy only, never on the training copy.

**Initial experiment:** 50 candidates = 10 healthy sources x (2 small + 2 medium + 1 large) masks, spread over at least 4 blade positions, with 2 to 3 seeds per mask. Each slot keeps its best seed only after human review. Target 30 to 50 accepted, only if quality supports it; fewer is an acceptable result.

**Automated QC.** QC only flags and never accepts:
- the outside-mask identity check (hard fail);
- mask-region change magnitude (too small means nothing generated; too large or saturated colour means an artefact);
- seam gradient at the mask edge;
- colour and texture statistics inside the mask compared with the human-labelled real erosion crops (out-of-range flag);
- near-duplicate check across candidates (dHash);
- similarity to the evaluation frames (leakage guard);
- checkerboard and high-frequency artefact flags, reused from the CycleGAN QC.

**Human review page.** Shows source, mask, result and a zoomed mask region. The choices are ACCEPT / REJECT_ARTIFACT / REJECT_NOT_EROSION / REJECT_SEAM / NEEDS_MASK_CHANGE, nothing is pre-selected, rejections need a note and the reviewer must be named. The page uses a write-once import, the same as for the GAN QC.

**Classical control, no download.** The same masks filled by Poisson seamless cloning of real human-labelled erosion patches from training frames (OpenCV, already installed). It runs on CPU in seconds and gives a baseline that diffusion has to beat in human review.

## 5. Candidate tools (licences checked on Hugging Face, 1 Dec 2026)

| | **SD 1.5 Inpainting** (recommended first) | SDXL Inpainting 0.1 | Kandinsky 2.2 Inpaint | FLUX.1 Fill [dev] |
|---|---|---|---|---|
| Source | huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting (not gated) | huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1 (not gated) | huggingface.co/kandinsky-community/kandinsky-2-2-decoder-inpaint (+ -prior) | black-forest-labs |
| Code licence | diffusers: Apache-2.0 | Apache-2.0 | Apache-2.0 | – |
| **Weight licence** | CreativeML OpenRAIL-M (commercial use allowed, with use-based restrictions) | CreativeML OpenRAIL++-M | Apache-2.0 | **FLUX [dev] Non-Commercial: not suitable for Suzlon work, excluded** |
| Native resolution | 512 (1024 tile is processed as 512 crops around the mask) | 1024 | 768 to 1024 | 1024 |
| Download (fp16 safetensors only) | about 2.2 GB | about 7 GB | about 10 GB fp32 (decoder + prior) | – |
| GPU VRAM (fp16) | 4 to 6 GB | 10 to 12 GB | 8 to 10 GB | – |
| CPU feasible here (i5-10310U, 15.8 GB RAM, no CUDA) | **Yes**, fp32, about 4 GB RAM | Marginal: about 12 to 14 GB RAM fp32, very slow | Marginal | – |
| Expected CPU time (estimate, to calibrate) | about 2 to 5 min per 512 px image at 25 steps, so 50 candidates x 2 seeds is about 4 to 8 h | about 20 to 40 min per image | about 10 to 20 min per image | – |
| Expected GPU time (Azure NC T4 / A10) | about 2 to 5 s per image; 100 images in under 10 min | about 8 to 20 s per image | about 6 to 12 s per image | – |

All CPU and GPU times above are estimates, not measured. A 1-image calibration would come first, as with the CycleGAN.

**Software requirements**
- diffusers 0.43 (Nov 2026) requires Python >= 3.11. Also needed: transformers, accelerate, safetensors.
- Use a separate venv on the existing `gan_envs\python311` (3.11.9), as for the CycleGAN. The system Python 3.14 stays untouched.
- CPU: the torch CPU wheel.
- Azure: torch with CUDA 12.x on an NVIDIA T4 (16 GB) or A10 (24 GB).

**Domain gap (main risk).** General diffusion models have no concept of turbine-blade leading-edge erosion. A generic prompt may give stains or dirt rather than erosion. If human review rejects most SD 1.5 outputs, the next step would be a small LoRA fine-tuned on the real human-labelled erosion crops from *training* frames only. That is a training step and needs separate approval; it is not proposed now.

## 6. Approvals needed before anything is downloaded or run

1. **Taxonomy decision:** what counts as erosion versus corrosion or staining, and region boxes versus instance boxes. This is a domain or inspection decision and is strongly recommended before generating data.
2. **Licence review** of CreativeML OpenRAIL-M (legal or IP), and if a fallback is used, OpenRAIL++-M or Apache-2.0.
3. **IT approval** to download about 2.2 GB from huggingface.co and to pip-install diffusers, transformers, accelerate and safetensors into a new venv.
4. **Data governance** approval, only if Azure GPU is used, for moving inspection frames off this laptop.
5. **Approach choices:** a human to approve the healthy sources and blade-allowed regions; approval of the mask plan, prompts, QC thresholds and the 50-candidate design; a named human reviewer.
6. **Later and separately:** any YOLO retraining with accepted images.

## Not done
No download, install or generation. No YOLO training. The frozen A/B experiment, production weights and active.json are unchanged.
