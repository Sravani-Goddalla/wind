# CycleGAN CPU PoC: Stage 1 environment plan (PROPOSAL ONLY, INSTALLATION NOT APPROVED)

**Approval state:** management supports the CycleGAN CPU PoC in principle. Explicit approval to install Python 3.11, fetch the
third-party repository and install the listed packages has **not** been provided, and no approval evidence has been recorded.
**Nothing here has been executed.** No Python, repository, package, model or weight has been downloaded or installed. The
application's Python 3.14 environment and `generator_approvals.json` are untouched. Facts were read from public metadata on
2026-11-12 (PyPI JSON, GitHub API and raw source text at the pinned commit). Machine-readable decisions:
`stage1_decisions.json` (status `PROPOSED_DECISIONS_ONLY`).

## 0. Proposed technical decisions (recorded, NOT approved; Stage 1 stays blocked)
| Topic | Proposed decision | Evidence / status |
| --- | --- | --- |
| wandb | Local **fail-closed stub** inside the isolated sandbox. The real package is not installed. Any actual use raises. | `util/visualizer.py:6` imports wandb unconditionally; it is only used with `--use_wandb`. PROPOSED |
| PyYAML | **Exclude.** Import inspection proved it is not required. | All 28 Python files at the commit were inspected; none imports or mentions yaml. Not in `environment.yml`. **Not required, omitted.** |
| dominate | **Do not install** (LGPL-3.0-or-newer; legal review incomplete). A fail-closed importable stand-in is used instead. | See section 2.2. PROPOSED |
| Training | Use **`--no_html`** (with `--display_id 0`, no `--use_wandb`). | Section 2.2. PROPOSED |
| Inference | Propose a **minimal custom inference driver** that bypasses the official `test.py`, HTML and reporting path. **Not implemented, not approved.** | Section 2.3. PROPOSED_NOT_IMPLEMENTED |
| Python | **Python 3.11.9 x64 Windows installer** (`python-3.11.9-amd64.exe`) is the proposed interpreter. It replaces the earlier "organization-approved distribution only" wording. The `Python-3.11.18.tar.xz` source archive is **not used**. | Section 1. Organization approval evidence for this python.org build has not been supplied. PROPOSED |
| Pillow | Retain **Pillow==11.3.0**. | PROPOSED |
| Firewall | **No admin firewall rule requested yet.** Offline installation plus fail-closed network tests (section 7). | PROPOSED |

## 1. Python 3.11.9 x64 for Windows (proposed interpreter; not downloaded, not installed, not yet organization-approved)
Status: **PROPOSED by the project owner.** No organization approval evidence for this python.org build has been supplied, and
Stage 1 stays blocked. `C:\Python314` and the 3.14 application environment are never modified.

### 1.1 Not used
`Python-3.11.18.tar.xz` (downloaded by you) is a **source archive, not a Windows binary installer**. It is not opened, hashed, extracted
or built. A Windows source build would need a Visual Studio C++ toolchain and would produce an unsigned interpreter that none of the
verification gates below could check, so it is not an acceptable substitute.

### 1.2 The exact artifact required
| Item | Value |
| --- | --- |
| File | `python-3.11.9-amd64.exe` ("Windows installer (64-bit)") |
| Source URL | https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe |
| Exact size | **26,216,840 bytes** (python.org `Content-Length`, HEAD request; shown as 25.0 MB on the release page). Last modified 2024-04-02 13:10:44 GMT |
| Published digest | **MD5 `e8dcd502e34932eebcaf1be056d5cbcd`** (release page https://www.python.org/downloads/release/python-3119/). MD5 is weak, so it is a corruption check, not proof of authenticity |
| SHA-256 | **not published by python.org.** Computed at download and recorded (trust-on-first-use unless the organization supplies a catalog value, which must then match) |
| Authenticode | signed by the Python Software Foundation (checked by gate G4) |
| Sigstore bundle | https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe.sigstore (5,903 bytes). Expected identity `pablogsal@python.org`, issuer `https://accounts.google.com` (python.org verification guide, release manager for 3.11) |
| Legacy PGP signature | https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe.asc (836 bytes) |
| Not these | the 32-bit installer, the ARM64 installer, the embeddable zip (it has no `venv` or `ensurepip`), any source tarball |

### 1.3 Verification gates (every gate must pass; any failure stops the run before the venv exists)
**Before the installer is executed** (the file is only read, never run):

| Gate | Check | Command | Pass criterion |
| --- | --- | --- | --- |
| G1 | name and size | `(Get-Item $f).Length` | file name exactly as above; length `26216840` |
| G2 | MD5 | `Get-FileHash $f -Algorithm MD5` | `E8DCD502E34932EEBCAF1BE056D5CBCD` |
| G3 | SHA-256 | `Get-FileHash $f -Algorithm SHA256` | recorded; must equal the organization value if one is supplied |
| G4 | **digital signature** | `Get-AuthenticodeSignature $f` | `Status -eq 'Valid'`; `SignerCertificate.Subject` starts with `CN=Python Software Foundation, O=Python Software Foundation`; a timestamp counter-signature is present; issuer, thumbprint and validity dates are recorded |
| G5 | **version** (installer metadata) | `(Get-Item $f).VersionInfo.ProductVersion` | begins with `3.11.9` (python.org installers use the form `3.11.9150.0`; exact string to be confirmed on the real file) |
| G6 | optional, strongest | `sigstore verify identity --bundle ...sigstore --cert-identity pablogsal@python.org --cert-oidc-issuer https://accounts.google.com $f` | `OK`. Needs a sigstore client (or `cosign`) that is not installed. It will not be installed into the 3.14 environment. Run only if the organization provides the tool |
| G7 | PE header of the installer | read the `Machine` field of the PE header (bytes, no execution) | recorded for information only. Not a gate: I have not checked what the installer bootstrapper's own header says, and the architecture gate is applied to the interpreter below |

On G4: the installed 3.14.5 `python.exe` is signed by `CN=Python Software Foundation, O=Python Software Foundation, L=Beaverton, S=Oregon, C=US`,
issued by `Microsoft ID Verified CS EOC CA 03` with a 3-day certificate and a Microsoft timestamp. A 2024 build such as 3.11.9 may carry a
different PSF certificate or issuing CA. The issuer is therefore **recorded and shown to you**, not hard-coded; `Valid` status plus the PSF subject are the gates.

**After installation and before the virtual environment is created** (the interpreter itself):

| Gate | Check | How | Pass criterion |
| --- | --- | --- | --- |
| G8 | location and signature | `Get-AuthenticodeSignature $base\python311\python.exe` | file exists at `C:\Users\sravani.goddalla\gan_envs\python311\python.exe`; `Valid`; PSF subject |
| G9 | **version** | `python.exe --version`; `python.exe -c "import sys;print(sys.version_info[:3], sys.version)"` | `Python 3.11.9`; `(3, 11, 9)` |
| G10 | **architecture** | read the PE `Machine` field of `python.exe` (same method used on `C:\Python314\python.exe`, which reads `0x8664`); `python.exe -c "import platform,struct,sysconfig;print(platform.machine(), struct.calcsize('P')*8, sysconfig.get_platform())"` | `Machine == 0x8664`; `AMD64`; `64`; `win-amd64`; `sys.version` contains `AMD64` |
| G11 | isolation | `sys.prefix`, `sys.base_prefix`, `site.ENABLE_USER_SITE` with `PYTHONNOUSERSITE=1` | both prefixes inside `gan_envs\python311`; user site disabled; `import venv, ensurepip` works |
| G12 | wheel compatibility | `python.exe -m pip debug --verbose` | `cp311-cp311-win_amd64` is among the accepted tags |
| G13 | application environment untouched | SHA-256 of `C:\Python314\python.exe`, `pip list --format=json` hash, `py -0p`, `HKLM` 3.14 key | identical to the S1 baselines (`pip list` baseline recorded 2026-11-12: `2DF82615E9A5C0C8D571938DBE14F461C81DFD1ACF45F63A5CFF3311817DD001`, 101 packages) |

### 1.4 Install method (per user, quiet, isolated; not executed)
```powershell
Start-Process -Wait -FilePath "$dl\python-3.11.9-amd64.exe" -ArgumentList '/quiet', "/log `"$dl\python-install.log`"",
  'InstallAllUsers=0', "TargetDir=$base\python311", 'Include_launcher=0', 'InstallLauncherAllUsers=0', 'PrependPath=0',
  'Include_test=0', 'Include_doc=0', 'Include_tcltk=0', 'Include_pip=1', 'Shortcuts=0', 'AssociateFiles=0', 'CompileAll=0'
```
Footprint: files under `gan_envs\python311`, a per-user uninstall entry, and a PEP 514 key `HKCU\SOFTWARE\Python\PythonCore\3.11`. After install `py -0p`
will also list 3.11, but 3.14 stays the default (highest version). No PATH change, no launcher, no file associations. Nothing under `C:\Python314` is touched.

### 1.5 Limits of this verification
Authenticity rests on HTTPS to python.org, the Authenticode signature and the MD5 (plus sigstore if G6 can be run). python.org publishes no SHA-256.
3.11.9 is the last 3.11 release with a Windows installer, so later 3.11.x security fixes are not in it. Both points are for you or the organization to accept.
## 2. Repository
- URL: https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix (official, owner junyanz).
- Pinned commit: `2a7afba2895d52556dd5dfe07e8555ef657ced6f` (2025-08-06, "fix bugs (when use wandb without torchrun)").
  Tree SHA to verify: `072eab94094fbd978fc22171c8cd5c237a419ed1`. Parent: `35ddbacdbe0d401fe93db2652950fc80ff295af3`.
- Method: `git init` + `git fetch --depth 1 origin <sha>` + detached checkout; no history, no submodules. Size about 8 MB
  (7.69 MB of it is `imgs/horse2zebra.gif`).
- Nothing in the repository is executed during Stage 1 except Python **import** checks. None of its shell scripts (some
  download data and weights over HTTP) is run. There is no `setup.py`, so no `pip install -e`.

### 2.1 What the pinned commit requires (28 Python files inspected, text only)
- `environment.yml` is the only dependency file (no `requirements.txt`). It lists python=3.11, pytorch=2.4.0, torchvision=0.19.0,
  pytorch-cuda=12.1 (excluded), numpy=1.24.3, scikit-image (conda), and pip: `dominate>=2.8.0`, `Pillow>=10.0.0`, `wandb>=0.16.0`.
- **wandb: imported unconditionally** at `util/visualizer.py:6`; `train.py` imports `Visualizer` and `test.py` imports
  `save_images` from the same module, so both fail without a `wandb` module. Use is gated by `--use_wandb` (default off).
- **PyYAML: not used.** Zero yaml mentions across all 28 files.
- **scikit-image:** imported only by `data/colorization_dataset.py` and `models/colorization_model.py`, which are loaded on demand
  only for the colorization model. Not needed for CycleGAN.
- **requests, bs4, tarfile, zipfile:** imported only by `util/get_data.py`, a download helper that nothing imports. Not needed, never run.
- **visdom:** not referenced anywhere.
- Everything else imported is torch, torchvision, numpy, PIL, the standard library, or the repository's own modules.

### 2.2 dominate and HTML (decision: do not install; train with --no_html)
- **Import level: no.** `util/html.py` does `import dominate` and `from dominate.tags import ...` unconditionally. It is imported
  at the top of `util/visualizer.py` (so `train.py` needs it) and at the top of `test.py`.
- **Training:** yes at run time. `Visualizer.use_html = opt.isTrain and not opt.no_html`, so with `--no_html` no HTML object is
  ever created; `dominate` only has to be importable. A fail-closed stand-in is enough (section 7.2).
- **Official `test.py`: no.** It always calls `html.HTML(...)` (line 63), `save_images(webpage, ...)` and `webpage.save()` with no flag to
  skip them, so it needs a working `dominate`.
- **Decision:** `dominate` is not installed. Training runs with `--no_html` so the stand-in is never exercised. Inference does not use the
  official `test.py`; see 2.3. If legal later clears LGPL use, the candidate pin is `dominate==2.9.1` (wheel sha256 in the lock file comments).

### 2.3 Proposed minimal custom inference driver (NOT IMPLEMENTED, NOT APPROVED, nothing is run)
Purpose: produce translated images without the official HTML/reporting path (`test.py`, `util/visualizer.py`, `util/html.py`, wandb, dominate).
- Runs only in the isolated sandbox environment, never in the application environment.
- Imports only `models.networks` (`define_G`), `data.base_dataset` (`get_transform`) and `util.util` (`tensor2im`). None of these imports
  dominate or wandb (checked by import inspection of the 28 files; to be re-checked by the import tests before any use).
- Loads one explicitly named generator checkpoint from a local path. It refuses downloads and refuses a checkpoint that has no recorded SHA-256.
- Reads inputs with Pillow, applies the repository's transform, runs the generator on CPU under `torch.no_grad()` with a fixed, recorded seed,
  and writes PNG with Pillow.
- Writes only under `gan_data/cyclegan_poc/<run_id>/`, with a provenance JSON per output: checkpoint SHA-256, repository commit, source image
  SHA-256, seed, options and the environment record reference.
- Outputs are `POC_SYNTHETIC_WORKING_DATA` with `label_source=none`, `training_eligible=false`, `evaluation_eligible=false`,
  `production_use_allowed=false`, `license_gate_status=NOT_APPROVED`.
- Risk: it departs from the official script, so its pre- and post-processing must be checked against the official `test_model` / `cycle_gan_model`
  code path by reading before use.
- Gates: Stage 1 installation approval, Stage 2 approval for training or inference, and a checkpoint from an approved run.

## 3. Packages (PyPI, exact URLs; hash-locked in `requirements-cyclegan.txt`; Windows wheels are CPU builds)
Twelve wheels, installed offline.

| Package | Version | Wheel | Size | License (PyPI metadata) | Why |
| --- | --- | --- | --- | --- | --- |
| torch | 2.4.0 | cp311-win_amd64 | 188.7 MB | BSD-3 | official pin |
| torchvision | 0.19.0 (build `-1`) | cp311-win_amd64 | 1.2 MB | BSD | official pin |
| numpy | 1.24.3 | cp311-win_amd64 | 14.1 MB | BSD-3-Clause | official pin |
| Pillow | **11.3.0** | cp311-win_amd64 | 6.7 MB | MIT-CMU | pin retained |
| filelock | 3.29.7 | py3-none-any | <0.1 MB | MIT | torch dep |
| typing-extensions | 4.15.0 | py3-none-any | <0.1 MB | PSF-2.0 | torch dep |
| sympy | 1.13.1 | py3-none-any | 5.9 MB | BSD | torch dep |
| mpmath | 1.3.0 | py3-none-any | 0.5 MB | BSD | sympy dep |
| networkx | 3.4.2 | py3-none-any | 1.6 MB | BSD | torch dep (3.7 needs Python 3.12+) |
| Jinja2 | 3.1.6 | py3-none-any | 0.1 MB | BSD | torch dep |
| MarkupSafe | 3.0.3 | cp311-win_amd64 | <0.1 MB | BSD-3-Clause | Jinja2 dep |
| fsspec | 2025.12.0 | py3-none-any | 0.2 MB | BSD-3-Clause | torch dep |

Not installed: **dominate** (not installed by decision), **PyYAML** (not required), wandb (stub), visdom, scikit-image, requests, bs4, scipy,
any `nvidia-*` or `triton`.

```
https://files.pythonhosted.org/packages/18/cf/f69dff972a748e08e1bf602ef94ea5c6d4dd2f41cea22c8ad67a607d8b41/torch-2.4.0-cp311-cp311-win_amd64.whl
https://files.pythonhosted.org/packages/6a/38/e8257ad99ea2ec30bbb4e6d9d81f3fe796e39046bb060d80569cbf6d83e5/torchvision-0.19.0-1-cp311-cp311-win_amd64.whl
https://files.pythonhosted.org/packages/f0/e8/1ea9adebdccaadfc208c7517e09f5145ed5a73069779ff436393085d47a2/numpy-1.24.3-cp311-cp311-win_amd64.whl
https://files.pythonhosted.org/packages/f1/cc/29c0f5d64ab8eae20f3232da8f8571660aa0ab4b8f1331da5c2f5f9a938e/pillow-11.3.0-cp311-cp311-win_amd64.whl
https://files.pythonhosted.org/packages/60/02/be4a57b60c7149b55b9e3b3c13f609cd8eb5307c751f22bd8fb8d262e75b/filelock-3.29.7-py3-none-any.whl
https://files.pythonhosted.org/packages/18/67/36e9267722cc04a6b9f15c7f3441c2363321a3ea07da7ae0c0707beb2a9c/typing_extensions-4.15.0-py3-none-any.whl
https://files.pythonhosted.org/packages/b2/fe/81695a1aa331a842b582453b605175f419fe8540355886031328089d840a/sympy-1.13.1-py3-none-any.whl
https://files.pythonhosted.org/packages/43/e3/7d92a15f894aa0c9c4b49b8ee9ac9850d6e63b03c9c32c0367a13ae62209/mpmath-1.3.0-py3-none-any.whl
https://files.pythonhosted.org/packages/b9/54/dd730b32ea14ea797530a4479b2ed46a6fb250f682a9cfb997e968bf0261/networkx-3.4.2-py3-none-any.whl
https://files.pythonhosted.org/packages/62/a1/3d680cbfd5f4b8f15abc1d571870c5fc3e594bb582bc3b64ea099db13e56/jinja2-3.1.6-py3-none-any.whl
https://files.pythonhosted.org/packages/83/8a/4414c03d3f891739326e1783338e48fb49781cc915b2e0ee052aa490d586/markupsafe-3.0.3-cp311-cp311-win_amd64.whl
https://files.pythonhosted.org/packages/51/c7/b64cae5dba3a1b138d7123ec36bb5ccd39d39939f18454407e5468f4763f/fsspec-2025.12.0-py3-none-any.whl
```
Expected download: wheels about 219 MB + repository about 8 MB = **about 227 MB, plus the Python installer 26,216,840 bytes (25.0 MB) = about 252 MB total**.
Disk after install: about 1 to 1.5 GB (estimate, not measured). Free now: 50 GB. Whether the organization wants wheels from PyPI
or from an internal mirror is an open question for you.

## 4. Paths (outside the project; only records are written inside it)
`gan_envs\downloads` (artifacts) | `gan_envs\python311` | `gan_envs\cyclegan-poc` (venv) | `gan_envs\pytorch-CycleGAN-and-pix2pix` (repo) |
`gan_envs\stubs` (fail-closed stand-ins and guard) | `gan_envs\activate_poc.ps1` | records in `gan_data\cyclegan_poc\_environment\`
(classified `POC_SYNTHETIC_WORKING_DATA`), all under `C:\Users\sravani.goddalla\`.

## 5. License summary (not a legal approval)
- Repository: composite BSD-style licence (CycleGAN, pix2pix, DCGAN sections); GitHub reports NOASSERTION; keep the notices (blob
  `d75f0ee8466f00cf04da906a6fca115c7910399f`). Review incomplete (US-GAN-09).
- Packages: BSD-family, MIT, MIT-CMU and PSF-2.0 as in section 3. **dominate (LGPL-3.0-or-newer) is not part of the install**; legal review is incomplete.
- Python 3.11.9: PSF License (python.org); organization approval of this build is still outstanding.
- No pretrained weights, so no weight or dataset licence applies. Suzlon image-rights remain `UNKNOWN` in the register.
- Approval status is unchanged: nothing is APPROVED.

## 6. Commands (not executed; PowerShell, each step stops on failure)
```powershell
$base = 'C:\Users\sravani.goddalla\gan_envs'; $dl = "$base\downloads"; $wh = "$dl\wheels"
$proj = 'C:\Users\sravani.goddalla\Downloads\wind-defect-app\wind-defect-app\ml-api-python'
# S1 preflight (local): python -m pip list --format=json > baseline of the 3.14 env; hash generator_approvals.json
#    (must stay 53C6342F9E34299519BC10E34D50E2E1959BA92DEC0122D92205D4A01EEB760F); abort if $base exists; create $dl, $wh
# S2 download python-3.11.9-amd64.exe (URL in 1.2) to $dl; run gates G1 to G7 (section 1.3); any failure stops the run
# S3 install per 1.4; run gates G8 to G13 BEFORE creating the venv; any failure stops the run
# S4 venv:  & "$base\python311\python.exe" -m venv "$base\cyclegan-poc"
# S5 download the 12 wheels (URLs in section 3) with Invoke-WebRequest; Get-FileHash must equal the lock file, else abort
# S6 offline hash-enforced install:
& "$base\cyclegan-poc\Scripts\python.exe" -m pip install --isolated --no-index --find-links $wh --no-deps `
  --require-hashes --only-binary=:all: --no-cache-dir --disable-pip-version-check -r "$proj\gan\poc\requirements-cyclegan.txt"
# S7 repo: git init; remote add origin <url>; fetch --depth 1 --no-tags origin 2a7afba2...; checkout --detach FETCH_HEAD;
#    gates: HEAD == 2a7afba2...  and  HEAD^{tree} == 072eab94...
# S8 write fail-closed stand-ins, network guard and activate_poc.ps1 (section 7)
# S9 import-only and fail-closed network checks (sections 7.3 and 9)   S10 hash + SBOM record (section 8)   S11 compare baselines
```
Network is used only in S2 (if the approved distribution is not already local), S5 (wheel host) and S7 (github.com). S4, S6 and S8 to S11 are offline.

## 7. Offline installation and fail-closed network controls (no firewall change)
### 7.1 Controls
- Wheels are downloaded first, hash-checked, then installed with `--no-index --no-deps --require-hashes --only-binary=:all:
  --no-cache-dir`. No `setup.py` ever runs.
- `activate_poc.ps1` sets `PYTHONNOUSERSITE=1`, `PYTHONPATH=...\gan_envs\stubs`, `WANDB_MODE=disabled`, `WANDB_DISABLED=true`,
  `DO_NOT_TRACK=1`, `HF_HUB_OFFLINE=1`, `CUDA_VISIBLE_DEVICES=-1`, `POC_BLOCK_NETWORK=1`, and the pip hardening variables.
- **Network guard:** `gan_envs\stubs\sitecustomize.py` (runs at every interpreter start, including child processes) replaces
  `socket.socket.connect`, `connect_ex`, `sendto`, `socket.create_connection` and `socket.getaddrinfo` with functions that raise
  `RuntimeError("network blocked in CycleGAN PoC sandbox")` while `POC_BLOCK_NETWORK=1`.
- **Limit:** this is a user-space guard. It prevents accidental or library-initiated network use but is weaker than a firewall: native
  code or `ctypes` can bypass it. That is the stated trade-off of deferring the admin firewall change.

### 7.2 Fail-closed stand-ins (written by me into `gan_envs\stubs`, never into the repository)
```python
# wandb/__init__.py  -- import succeeds, any use raises
"""Stand-in so `import wandb` in util/visualizer.py succeeds. The real wandb is NOT installed."""
def __getattr__(name):
    raise RuntimeError(f"wandb is disabled in this PoC (attempted wandb.{name}); do not pass --use_wandb")
```
```python
# dominate/__init__.py and dominate/tags.py  -- import and `from dominate.tags import meta, h3, ...` succeed, any call raises
"""Stand-in for dominate (not installed by decision). Importable; every use raises. Training must use --no_html."""
def __getattr__(name):
    def _blocked(*args, **kwargs):
        raise RuntimeError(f"dominate is not installed in this PoC (attempted {name}); use --no_html and avoid test.py")
    return _blocked
```
The repository files stay unmodified, so the pinned commit hash remains valid. SHA-256 of each stand-in is recorded.

### 7.3 Fail-closed network tests (run in S9; all must pass)
1. `socket.create_connection(("example.com", 80))`, `socket.getaddrinfo("example.com", 80)` and `urllib.request.urlopen("https://pypi.org")` each raise the block error.
2. A child process started with the environment script (`subprocess` of the sandbox python) also raises, proving `sitecustomize` is inherited.
3. With `POC_BLOCK_NETWORK` unset, the guard is absent, so the test confirms the guard is the thing blocking (run against `localhost` only, no external traffic).
4. `import wandb` works; `wandb.init`, `wandb.run` and `wandb.Image` raise. `import dominate; from dominate.tags import meta` works; `dominate.document(...)` raises.
5. `Get-NetTCPConnection` shows no established connection owned by the sandbox python during the import checks (read-only observation).

## 8. Hashes and SBOM (written after S10, new files only, to `gan_data\cyclegan_poc\_environment\stage1_environment_record.json`)
- Python 3.11.9 installer: URL, size, MD5, SHA-256, Authenticode status, signer subject, issuer, thumbprint and validity dates, ProductVersion, PE machine, gate results G1 to G13, install log hash, `python -VV`.
- Every wheel: file, URL, size, expected and computed SHA-256 (equal). Repository: commit, tree SHA, `LICENSE` blob SHA, SHA-256 of each tracked file.
- Installed state: `pip list --format=json`, `pip check`, stand-in and guard SHA-256, environment variables, `torch.version.cuda` (None), `torch.cuda.is_available()` (False).
- SBOM: CycloneDX 1.5 style JSON built with the standard library (`importlib.metadata`) with `pkg:pypi/<name>@<version>` purls, hashes and licenses. No SBOM tool is installed.
- Baselines: 3.14 `pip list` hash before and after (identical) and the `generator_approvals.json` hash (unchanged).
- Approval evidence, when you provide it: recorded in a new `gan/poc/stage1_approval.json` (who, when, scope, evidence reference), never in `generator_approvals.json`.

## 9. Import-only verification (no training, no inference, no weights)
```powershell
& "$base\cyclegan-poc\Scripts\python.exe" -c "import sys, torch, torchvision, numpy, PIL; print(sys.version); print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torchvision.__version__, numpy.__version__, PIL.__version__)"
& "$base\cyclegan-poc\Scripts\python.exe" -m pip check
& "$base\cyclegan-poc\Scripts\python.exe" -m pip list      # expect no wandb, dominate, visdom, PyYAML, nvidia-*, triton
# from the repo folder, stand-ins first on PYTHONPATH:
& "$base\cyclegan-poc\Scripts\python.exe" -c "import wandb, dominate, util.visualizer, util.html, models, data, options.train_options"
```
Pass: version is 3.11.9 on win-amd64 (gates G9 and G10); `torch.version.cuda` is None; CUDA unavailable; `pip check` clean; the stand-ins are the modules loaded; no further imports found.

## 10. Rollback (each deletion needs your confirmation)
Delete `gan_envs\cyclegan-poc`; uninstall the Python distribution by its own documented method; delete `gan_envs\pytorch-CycleGAN-and-pix2pix`,
`gan_envs\stubs`, `gan_envs\activate_poc.ps1`, `gan_envs\downloads` (or all of `gan_envs`). Then verify the 3.14 `pip list` hash equals the S1
baseline, `generator_approvals.json` is unchanged and `stage0_smoke_001` is unchanged. Records and `stage1_approval.json` are kept as an audit trail.

## 11. What this plan does not do
It does not train, run inference, download weights, use a GPU, install CUDA packages, run any repository script, use wandb or visdom,
modify the application environment, change any approval or licence record, or change the firewall. It does not claim the environment
exists or that this package set is proven compatible.

## 12. Prerequisites before any meaningful training (unchanged)
Human-verified domain split per defect class and component; a locked real hold-out; more than 79 frames from one folder; legal and
data-rights evidence; approval evidence recorded by the project owner; and a decision on how unlabeled translated images could ever be used.
