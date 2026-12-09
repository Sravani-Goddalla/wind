# US-GAN-09 environment recommendation

Status: **proposal only**. No package was installed, no repository was cloned, no model or weight was downloaded and the local
environment was not changed. This is a design for a controlled proof-of-concept environment, not an installation script.
Legal review is not complete and nothing here approves a tool or model. Evidence access date: 2026-11-12.

## 1. Current local machine

| Item | Observed | Source |
| --- | --- | --- |
| Python | 3.14.5 | LOC-02 |
| PyTorch | 2.12.0+cpu, CUDA unavailable | LOC-02 |
| Relevant packages | numpy 2.4.6, opencv-python 4.13.0.92, PyYAML 6.0.3 | LOC-02 |
| Not installed | diffusers, transformers, accelerate, safetensors, CycleGAN / pix2pix / StyleGAN code, any generator weights | LOC-02 |
| PyTorch 2.12 support range | Python >=3.10 and <=3.14; stable CUDA 12.6 and 13.0 | SRC-26 |

Feasibility on this machine:

| Candidate | Local verdict | Why |
| --- | --- | --- |
| C1 procedural-v2 | FEASIBLE | CPU only; 3 images in about 6 seconds; Python 3.14.5 (LOC-04) |
| C2 CycleGAN | NOT FEASIBLE | Training needs an NVIDIA GPU; no weights; tested stack is Python 3.11 / PyTorch 2.4 (SRC-03, SRC-04) |
| C3 pix2pix | NOT FEASIBLE | As C2, and no paired data |
| C4 StyleGAN2-ADA | NOT FEASIBLE | Needs GPUs with at least 12 GB, Python 3.7 / PyTorch 1.7.1 and compiled CUDA code (SRC-10) |
| C5 Diffusers | NOT READY | Not installed; Python 3.14 not stated; setup.py on main needs >=3.11 (SRC-13, SRC-14) |
| C6 / C7 diffusion inpainting | NOT FEASIBLE | CPU expected to be impractical (unmeasured); no approved model |

The local machine should stay as it is. The application environment (Python 3.14, numpy 2.x) must not be mixed with the
generator proof of concept: the CycleGAN environment file pins numpy 1.24.3 (SRC-04), which conflicts with numpy 2.4.6 here.

## 2. Recommended controlled GPU environment (proof of concept)

| Topic | Recommendation | Evidence / caveat |
| --- | --- | --- |
| Isolation | A dedicated Linux host or VM with no outbound internet. Artifacts arrive only through an internal mirror. | Privacy rules, SEC-01, SEC-02 |
| OS / container base | Linux x86_64 container. Use an NVIDIA CUDA runtime base image whose CUDA minor matches the chosen PyTorch build. Reference the base image by digest, not by tag. | PyTorch wheels are manylinux2014 compatible (SRC-26). The exact image is to be chosen during the proof. |
| Python | **3.11** | Diffusers main needs >=3.11.0 (SRC-13); CycleGAN's tested stack is 3.11 (SRC-04); inside PyTorch's range for releases 2.4 to 2.15 (SRC-26). Python 3.14 is outside what the candidate repositories document. |
| PyTorch family | One release from the **2.9 to 2.12** range, pinned exactly after a compatibility proof. | SRC-26 lists Python 3.10 to 3.14 and stable CUDA 12.6 for each. Diffusers docs say tested with PyTorch 2.6+ (SRC-14). |
| CUDA strategy | Use PyTorch binary wheels that bundle their CUDA runtime, choose the CUDA minor listed as stable for the pinned release (12.6 or 13.0 for 2.12), and check the host driver against NVIDIA's compatibility table. | Driver compatibility was **not** verified in this task. Install a separate CUDA toolkit only if a package compiles CUDA code (StyleGAN2-ADA does, SRC-10), which is one more reason to avoid it. |
| GPU memory categories | Class S: up to 12 GB. Class M: 16 to 24 GB. Class L: 40 GB or more. | These are labels, not guarantees. StyleGAN2-ADA documents at least 12 GB (SRC-10). CycleGAN / pix2pix memory needs are not stated in the sources (UNKNOWN). Diffusion needs depend on the model: FLUX.1 Fill dev lists 11,902,391,360 BF16 parameters, about 23.8 GB of weights alone (SRC-22, computed). Measure during the proof. |
| Dependency pinning | Lock every direct and transitive dependency with hashes; use a constraints file; no floating ranges; build from an internal wheelhouse. | Reproducibility |
| Offline / restricted network | Pre-stage everything. Set HF_HUB_OFFLINE=1, HF_HUB_DISABLE_TELEMETRY=1, DO_NOT_TRACK=1 and HF_HUB_DISABLE_IMPLICIT_TOKEN=1; point HF_HOME at a read-only internal cache; run the container with networking disabled after staging. | SRC-16. CycleGAN download scripts use plain HTTP wget (SRC-05) and StyleGAN examples load from a URL (SRC-10), so they must be fetched ahead of time. |
| Telemetry | Do not install or enable wandb (listed in the CycleGAN environment file, SRC-04). | SEC-03 |
| Model artifact storage | An internal artifact registry, one read-only directory per model ID and revision, access controlled, separate from client images. Safetensors only. | SEC-05 |
| SHA-256 verification | Verify at ingest and again at container start, fail closed, and write the hashes into each batch manifest. | SEC-04. The generation manifests already record source and output hashes. |
| Software bill of materials | Produce a CycloneDX or SPDX SBOM for the image and the Python environment and store it with the image digest (a tool such as syft can do this). | Supply-chain control |
| Vulnerability scanning | Scan the image and Python dependencies (for example with pip-audit and grype or trivy) before approval and on a schedule; record the results. | Supply-chain control |
| Reproducibility controls | Per-image seeds (already implemented), pinned versions, recorded GPU model, driver, CUDA and container digest, deterministic-algorithm settings where supported, and a rerun hash comparison as done for procedural-v2. Expect residual GPU non-determinism and measure it. | LOC-04 |
| Data handling | Mount the real frames read-only; write only under gan_data/synthetic; keep the .synthetic marker; no export without approval. | SEC-08 |

### Packages that require compatibility proof

| Package | Why proof is needed |
| --- | --- |
| torch + CUDA wheel + host driver | Driver / CUDA pairing not verified here |
| diffusers | Docs say Python 3.10+, setup.py says >=3.11, Python 3.14 not stated (SRC-13, SRC-14) |
| transformers, accelerate, safetensors, huggingface_hub | Not installed; versions must match the pinned diffusers |
| numpy | CycleGAN environment pins 1.24.3 (SRC-04); the application uses 2.x |
| Pillow, OpenCV | Version pairing with the pinned numpy |
| CycleGAN / pix2pix code | Tested only on Python 3.11 / PyTorch 2.4 (SRC-04) |
| StyleGAN2-ADA code | Documented only for Python 3.7 / PyTorch 1.7.1 with compiled CUDA extensions (SRC-10) |

### Environment acceptance tests (to run during the proof)

1. The container starts with no network and every model file matches its recorded SHA-256.
2. Python 3.11 imports the pinned stack and sees the GPU.
3. The SBOM exists and the vulnerability scan has no unreviewed high-severity finding.
4. A fixed-seed run twice on the same hardware gives identical image and mask hashes, or the difference is measured and documented.
5. Real frames are mounted read-only and are byte-identical afterwards.
6. Nothing is written outside gan_data/synthetic.

## 3. What this document does not do

It does not install anything, pick a model, claim GPU memory guarantees, verify driver compatibility or measure performance.
