# US-GAN-09 sources

All external sources were accessed on **2026-11-12** (machine clock, UTC+05:30). Each entry says what fact it supports. Software, model-weight, training-data, runtime and privacy evidence are kept apart on purpose: a software licence is never treated as a model-weight, training-data or output licence.

Entries marked HTTP_401 could not be read; the facts they would have supplied are recorded as UNKNOWN. Entries marked CITED_NOT_OPENED are links taken from another source; the papers were not opened.

## Software licence and repository evidence

### SRC-02: LICENSE file of the official CycleGAN / pix2pix repository
- Location: https://raw.githubusercontent.com/junyanz/pytorch-CycleGAN-and-pix2pix/master/LICENSE
- Owner: junyanz  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - composite file: BSD-style conditions for CycleGAN (Zhu & Park 2017), pix2pix (Isola & Zhu 2016) and DCGAN (Facebook 2015)
  - redistribution: retain copyright notice, conditions and disclaimer (source); reproduce them in documentation (binary)
  - DCGAN section adds: Facebook's name may not be used to endorse derived products
  - no commercial-use restriction, patent clause or trademark clause is stated in the text read
  - as fetched, the pix2pix block lists the two conditions but not the warranty-disclaimer paragraph

### SRC-03: README of the official CycleGAN / pix2pix repository
- Location: https://raw.githubusercontent.com/junyanz/pytorch-CycleGAN-and-pix2pix/master/README.md
- Owner: junyanz  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - 2025 update: code supports Python 3.11 and PyTorch 2.4; works well with PyTorch 2.4+
  - prerequisites: Linux or macOS; Python 3; CPU or NVIDIA GPU + CUDA/CuDNN
  - optional Weights & Biases logging via --use_wandb
  - pretrained models and datasets are fetched by download scripts
  - points to img2img-turbo (separate repository built on a pre-trained Stable Diffusion-Turbo model)
  - official citations: CycleGAN (ICCV 2017) and pix2pix (CVPR 2017)

### SRC-08: NVIDIA Source Code License for StyleGAN2 with ADA (LICENSE.txt)
- Location: https://raw.githubusercontent.com/NVlabs/stylegan2-ada-pytorch/main/LICENSE.txt
- Owner: NVIDIA Corporation  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - Section 3.3: the Work and derivative works may only be used or intended for use non-commercially
  - 'non-commercially' means for research or evaluation purposes only; NVIDIA and affiliates may use it commercially
  - Section 3.1: redistribute only under this licence with a complete copy and unmodified notices
  - Section 3.4: patent-claim termination; 3.5: no trademark rights; 3.6: termination on violation
  - Copyright (c) 2021, NVIDIA Corporation

### SRC-09: Published licence page referenced by the README
- Location: https://nvlabs.github.io/stylegan2-ada-pytorch/license.html
- Owner: NVIDIA Corporation  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - same non-commercial use limitation as LICENSE.txt (Section 3.3)

### SRC-10: README of the official StyleGAN2-ADA PyTorch repository
- Location: https://raw.githubusercontent.com/NVlabs/stylegan2-ada-pytorch/main/README.md
- Owner: NVlabs  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - business inquiries are directed to the NVIDIA Research Licensing form (https://www.nvidia.com/en-us/research/inquiries/)
  - requirements: 1-8 high-end NVIDIA GPUs with at least 12 GB memory; 64-bit Python 3.7 and PyTorch 1.7.1; CUDA toolkit 11.0 or later
  - custom PyTorch extensions compiled on the fly with NVCC (Visual Studio needed on Windows)
  - paper abstract: good results with 'only a few thousand training images'
  - pretrained networks are .pkl pickles hosted on nvlabs-fi-cdn.nvidia.com; README states no weight licence
  - class-conditional training needs a labelled dataset (--cond=1)
  - described as a research reference implementation and 'one-time code drop'; outside pull requests are not accepted
  - official citation: Karras et al., NeurIPS 2020

### SRC-12: LICENSE of Hugging Face Diffusers
- Location: https://raw.githubusercontent.com/huggingface/diffusers/main/LICENSE
- Owner: Hugging Face  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - Apache License, Version 2.0
  - Section 3: express patent licence with termination on patent litigation
  - Section 4: redistribution needs a copy of the licence, change notices, retained notices and NOTICE text
  - this licence covers the library only; it says nothing about model weights

### SRC-15: README of Diffusers
- Location: https://raw.githubusercontent.com/huggingface/diffusers/main/README.md
- Owner: Hugging Face  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - from_pretrained loads 'any pretrained diffusion model' (30,000+ Hub checkpoints): models are separate artifacts
  - official citation: von Platen et al. 2022, GitHub repository

## Model-weight evidence (Hub metadata, model cards, model licences)

### SRC-05: Pretrained CycleGAN weight download script
- Location: https://raw.githubusercontent.com/junyanz/pytorch-CycleGAN-and-pix2pix/master/scripts/download_cyclegan_model.sh
- Owner: junyanz  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - pretrained weights are fetched over plain HTTP from efrosgans.eecs.berkeley.edu with wget
  - the script states no licence or terms for the weights

### SRC-17: Hub metadata for the SD 1.5 inpainting repository (alias resolves to stable-diffusion-v1-5/stable-diffusion-inpainting)
- Location: https://huggingface.co/api/models/sd-legacy/stable-diffusion-inpainting
- Owner: stable-diffusion-v1-5 (Hub organisation)  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - licence tag creativeml-openrail-m
  - revision sha 8a4288a76071f7280aedbdb3253bdb9e9d5d84bb, lastModified 2024-09-06
  - not gated
  - repository contains .ckpt and .bin pickle files as well as safetensors
  - the model ID returned differs from the ID requested (organisation/ID changed)

### SRC-18: Model card: SD 1.5 inpainting
- Location: https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting/raw/main/README.md
- Owner: stable-diffusion-v1-5 (Hub organisation)  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - card calls itself a mirror of the deprecated runwayml repository and not affiliated with RunwayML
  - 'Direct Use': the model is intended for research purposes only
  - training data: LAION-2B (en) subsets; LAION-5B 'contains adult material and is not fit for product use without additional safety mechanisms'
  - no deduplication of training data; memorisation observed
  - 'does not achieve perfect photorealism'; the autoencoding part is lossy
  - cites the latent-diffusion paper (CVPR 2022)

### SRC-19: Model card served at the old runwayml path
- Location: https://huggingface.co/runwayml/stable-diffusion-inpainting/raw/main/README.md
- Owner: Hub (mirror notice)  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - serves the same mirror card as SRC-18, evidence that Hub model IDs and owners are not stable identifiers

### SRC-20: CreativeML Open RAIL-M licence text (22 August 2022)
- Location: https://huggingface.co/spaces/CompVis/stable-diffusion-license/raw/main/license.txt
- Owner: CompVis / Rombach & Esser  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - 'Derivatives of the Model' includes models trained with synthetic data generated by the Model
  - Distribution includes providing the Model as a hosted service
  - Attachment A use restrictions must be passed on to users of the Model and its derivatives
  - Section 6: licensor claims no rights in Output; user is accountable for Output
  - Section 7: licensor may restrict or update the Model remotely; user must make reasonable efforts to use the latest version
  - 'Data' used to train the Model is not licensed under this licence

### SRC-21: Hub metadata for an SDXL inpainting fine-tune
- Location: https://huggingface.co/api/models/diffusers/stable-diffusion-xl-1.0-inpainting-0.1
- Owner: diffusers (Hub organisation)  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - licence tag openrail++
  - base model stabilityai/stable-diffusion-xl-base-1.0 (fine-tune)
  - revision sha 115134f363124c53c7d878647567d04daf26e41e, lastModified 2023-09-03
  - licence text not read in this run

### SRC-22: Hub metadata for FLUX.1 Fill dev
- Location: https://huggingface.co/api/models/black-forest-labs/FLUX.1-Fill-dev
- Owner: black-forest-labs (Hub organisation)  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - licence 'other', licence_name flux-1-dev-non-commercial-license
  - gated: auto; acceptable use policy referenced
  - 11,902,391,360 BF16 parameters in the safetensors summary
  - revision sha 358293da0354175698b67ec8299acf928313a78a

### SRC-23: Hub metadata for stabilityai/stable-diffusion-2-inpainting
- Location: https://huggingface.co/api/models/stabilityai/stable-diffusion-2-inpainting
- Owner: stabilityai (Hub organisation)  |  Accessed: 2026-11-12  |  Status: HTTP_401_UNAUTHORIZED
- Note: Could not be read without authentication. Licence, revision and gating are UNKNOWN.

### SRC-24: Model card for stabilityai/stable-diffusion-2-inpainting
- Location: https://huggingface.co/stabilityai/stable-diffusion-2-inpainting/raw/main/README.md
- Owner: stabilityai (Hub organisation)  |  Accessed: 2026-11-12  |  Status: HTTP_401_UNAUTHORIZED
- Note: Could not be read without authentication. Not reviewed.

### SRC-25: Licence text of FLUX.1 Fill dev
- Location: https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev/raw/main/LICENSE.md
- Owner: black-forest-labs (Hub organisation)  |  Accessed: 2026-11-12  |  Status: HTTP_401_UNAUTHORIZED
- Note: Gated. Licence text not read; the non-commercial conclusion rests on the licence name in SRC-22 only.

## Training-data evidence

### SRC-06: Dataset documentation of the official CycleGAN / pix2pix repository
- Location: https://raw.githubusercontent.com/junyanz/pytorch-CycleGAN-and-pix2pix/master/docs/datasets.md
- Owner: junyanz  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - example datasets are third-party (ImageNet, Flickr, WikiArt, CMP Facades, Cityscapes, ...)
  - Cityscapes cannot be provided directly 'due to license issue'
  - unpaired data = folders trainA and trainB; paired data = same-size same-name images in A and B
  - method is not expected to work on arbitrary domain pairs (cats<->dogs fails)

## Runtime and compatibility evidence

### SRC-04: environment.yml of the official CycleGAN / pix2pix repository
- Location: https://raw.githubusercontent.com/junyanz/pytorch-CycleGAN-and-pix2pix/master/environment.yml
- Owner: junyanz  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - pins python=3.11, pytorch=2.4.0, torchvision=0.19.0, pytorch-cuda=12.1
  - pip dependencies include wandb>=0.16.0, dominate, Pillow

### SRC-13: setup.py of Diffusers (main, version 0.42.0.dev0)
- Location: https://raw.githubusercontent.com/huggingface/diffusers/main/setup.py
- Owner: Hugging Face  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - python_requires >= 3.11.0 on main
  - classifiers list Python 3.11 up to the running interpreter (no static 3.14 statement)

### SRC-14: Diffusers installation documentation
- Location: https://raw.githubusercontent.com/huggingface/diffusers/main/docs/source/en/installation.md
- Owner: Hugging Face  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - docs state 'Python 3.10+' and 'tested with PyTorch 2.6+' (differs from setup.py on main)
  - runs on any PyTorch-supported accelerator, including cpu
  - model weights are downloaded from the Hub into a cache (HF_HOME / HF_HUB_CACHE)

### SRC-26: PyTorch release compatibility matrix
- Location: https://raw.githubusercontent.com/pytorch/pytorch/main/RELEASE.md
- Owner: PyTorch (Linux Foundation)  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - PyTorch 2.12: Python >=3.10 and <=3.14 (3.14t experimental); stable CUDA 12.6 and 13.0, experimental 13.2
  - PyTorch 2.13/2.14: Python up to 3.15; 2.15: Python >=3.11, stable CUDA 13.2
  - PyTorch 2.4: Python >=3.8 and <=3.12; 2.6-2.8: Python up to 3.13
  - Linux wheels are manylinux2014; Windows x86_64 supported

## Privacy, telemetry and offline evidence

### SRC-16: huggingface_hub environment variables
- Location: https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables
- Owner: Hugging Face  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - HF_HUB_OFFLINE=1: no HTTP calls to the Hub, cached files only
  - HF_HUB_DISABLE_TELEMETRY=1 and DO_NOT_TRACK disable telemetry in HF libraries including diffusers
  - telemetry is on by default for HF libraries
  - HF_HUB_DISABLE_IMPLICIT_TOKEN=1 stops the access token being sent on every request

## Maintenance evidence

### SRC-01: GitHub repository metadata: junyanz/pytorch-CycleGAN-and-pix2pix
- Location: https://api.github.com/repos/junyanz/pytorch-CycleGAN-and-pix2pix
- Owner: junyanz (GitHub user)  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - repository owner is the GitHub user junyanz
  - GitHub licence detection returns spdx_id NOASSERTION (key 'other')
  - pushed_at 2025-08-06T17:58:38Z
  - archived = false
  - default branch master

### SRC-07: GitHub repository metadata: NVlabs/stylegan2-ada-pytorch
- Location: https://api.github.com/repos/NVlabs/stylegan2-ada-pytorch
- Owner: NVlabs (GitHub organisation)  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - repository owner is the NVlabs organisation
  - GitHub licence detection returns NOASSERTION
  - pushed_at 2024-05-10T18:13:37Z
  - archived = false
  - default branch main

### SRC-11: GitHub repository metadata: huggingface/diffusers
- Location: https://api.github.com/repos/huggingface/diffusers
- Owner: huggingface (GitHub organisation)  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - licence detected as Apache-2.0 (spdx Apache-2.0)
  - pushed_at 2026-11-12T03:21:35Z
  - archived = false

## Official citations

### SRC-27: CycleGAN paper (Zhu, Park, Isola, Efros, ICCV 2017)
- Location: https://arxiv.org/pdf/1703.10593.pdf
- Owner: authors / arXiv  |  Accessed: 2026-11-12  |  Status: CITED_NOT_OPENED
- Supports:
  - official citation for CycleGAN, linked from SRC-03
- Note: Link taken from SRC-03; paper not opened in this run.

### SRC-28: pix2pix paper (Isola, Zhu, Zhou, Efros, CVPR 2017)
- Location: https://arxiv.org/pdf/1611.07004.pdf
- Owner: authors / arXiv  |  Accessed: 2026-11-12  |  Status: CITED_NOT_OPENED
- Supports:
  - official citation for pix2pix, linked from SRC-03
- Note: Link taken from SRC-03; paper not opened in this run.

### SRC-29: StyleGAN2-ADA paper (Karras et al., NeurIPS 2020)
- Location: https://arxiv.org/abs/2006.06676
- Owner: authors / arXiv  |  Accessed: 2026-11-12  |  Status: CITED_NOT_OPENED
- Supports:
  - official citation for StyleGAN2-ADA, linked from SRC-10
- Note: Link taken from SRC-10; paper not opened in this run.

### SRC-30: Latent diffusion paper (Rombach et al., CVPR 2022)
- Location: https://arxiv.org/abs/2112.10752
- Owner: authors / arXiv  |  Accessed: 2026-11-12  |  Status: CITED_NOT_OPENED
- Supports:
  - official citation for the Stable Diffusion family, cited by SRC-18
- Note: Link taken from SRC-18; paper not opened in this run.

## Project-local evidence

### LOC-01: Project requirements
- Location: ml-api-python/requirements.txt
- Owner: this project  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - no GAN, diffusion or generation library is listed or installed for generation

### LOC-02: Local Python environment
- Location: session observation: installed package metadata
- Owner: this project  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - Python 3.14.5; torch 2.12.0+cpu, CUDA unavailable; numpy 2.4.6; opencv-python 4.13.0.92; PyYAML 6.0.3
  - installed-package licence metadata: ultralytics AGPL-3.0, torch BSD-3-Clause, opencv Apache 2.0, numpy BSD-family, PyYAML MIT
  - diffusers, transformers, accelerate, safetensors are not installed; no CycleGAN / pix2pix / StyleGAN code or weights present
  - metadata is an observation, not an approval

### LOC-03: Generator approval register
- Location: ml-api-python/gan/generator_approvals.json
- Owner: this project  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - no record is APPROVED
  - procedural-v2 is INTERNAL_CODE_PENDING_PROJECT_APPROVAL
  - translation-v0 and inpainting-v0 are UNKNOWN disabled declarations
  - no LICENSE file exists in the repository

### LOC-04: procedural-v2 smoke batch manifest
- Location: ml-api-python/gan_data/synthetic/b_20261111_060335_9c0dfe/batch_manifest.json
- Owner: this project  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - 3 of 3 images produced in about 6 seconds on CPU
  - deterministic rerun matched all hashes
  - license_gate_status DEVELOPMENT_ONLY; holdout HOLDOUT_NOT_AVAILABLE

### LOC-05: Visual inspection of a procedural-v2 output
- Location: ml-api-python/gan_data/synthetic/b_20261111_060335_9c0dfe/images/syn_b_20261111_060335_9c0dfe_0001.png
- Owner: this project  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - the synthetic erosion looks like a speckled grey oval stamped on a smooth surface; no quantitative realism test was run

### LOC-06: US-GAN-01 data state
- Location: ml-api-python/gan_data/annotation/suggestions and audit_log.jsonl
- Owner: this project  |  Accessed: 2026-11-12  |  Status: OK
- Supports:
  - 79 real images; 79 model-predicted suggestions; no authoritative YOLO labels; no locked real hold-out
  - only one image has a human decision (corrected); everything else is pending review
  - component values are model-predicted hints
