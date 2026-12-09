"""Writes the Stage 1 environment records (POC ONLY). Standard library only; run by the sandbox interpreter.

  python cyclegan_env_record.py --out-dir <...\\gan_data\\cyclegan_poc\\_environment> --repo <pinned repo> --lock <requirements-cyclegan.txt>
                                --stubs <gan_envs\\stubs> --logs <gan_envs\\logs> --wheels <wheel dir>

Outputs: pip-freeze.txt, environment.json, dependency_hashes.json, sbom.cdx.json (CycloneDX 1.5 style), plus copies of the
verification logs. Nothing is installed or downloaded. Records are classified POC_SYNTHETIC_WORKING_DATA (the folder is under cyclegan_poc).
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata as md
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List

try:
    from . import cyclegan_runner as runner
except ImportError:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cyclegan_runner as runner  # type: ignore

LOCK_ENTRY = re.compile(r"(?m)^([A-Za-z0-9_.\-]+)==([^\s\\]+)\s*\\\s*\r?\n\s*--hash=sha256:([0-9a-f]{64})")
ENV_NAMES = ("PYTHONNOUSERSITE", "PYTHONPATH", "PYTHONDONTWRITEBYTECODE", "POC_BLOCK_NETWORK", "WANDB_MODE", "WANDB_DISABLED",
             "DO_NOT_TRACK", "HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY", "CUDA_VISIBLE_DEVICES", "PIP_NO_INPUT",
             "PIP_DISABLE_PIP_VERSION_CHECK", "PIP_NO_CACHE_DIR")


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "_", name).lower()


def parse_lock(text: str) -> Dict[str, Dict[str, str]]:
    return {norm(m.group(1)): {"name": m.group(1), "version": m.group(2), "sha256": m.group(3)} for m in LOCK_ENTRY.finditer(text)}


def purl(name: str, version: str) -> str:
    return f"pkg:pypi/{norm(name).replace('_', '-')}@{version}"


def build_sbom(components: List[Dict[str, Any]], python_version: str, created: str) -> Dict[str, Any]:
    return {
        "bomFormat": "CycloneDX", "specVersion": "1.5", "version": 1,
        "metadata": {"timestamp": created, "component": {"type": "application", "name": "cyclegan-poc-sandbox",
                                                         "description": "POC ONLY. Not approved. Isolated CPU environment."},
                     "tools": [{"name": "gan/poc/cyclegan_env_record.py (standard library)"}]},
        "components": [
            {"type": "library", "name": c["name"], "version": c["version"], "purl": purl(c["name"], c["version"]),
             "hashes": [{"alg": "SHA-256", "content": c["wheel_sha256"]}] if c.get("wheel_sha256") else [],
             "licenses": [{"license": {"name": c["license"]}}] if c.get("license") else []}
            for c in components] + [{"type": "platform", "name": "CPython", "version": python_version}],
    }


def installed_components(lock: Dict[str, Dict[str, str]]) -> List[Dict[str, Any]]:
    rows = []
    for d in sorted(md.distributions(), key=lambda x: x.metadata["Name"].lower()):
        name, ver = d.metadata["Name"], d.version
        lic = d.metadata.get("License-Expression") or d.metadata.get("License") or ""
        lic = lic if lic and len(lic) < 80 else next((c.split("::")[-1].strip() for c in (d.metadata.get_all("Classifier") or [])
                                                      if c.startswith("License ::")), "see package metadata")
        entry = lock.get(norm(name))
        rows.append({"name": name, "version": ver, "license": lic, "in_lock_file": bool(entry),
                     "lock_version_matches": bool(entry and entry["version"].split("+")[0] == ver.split("+")[0]),
                     "wheel_sha256": entry["sha256"] if entry else None})
    return rows


def sha256_tracked_files(repo: str) -> Dict[str, str]:
    out = subprocess.run(["git", "-C", repo, "ls-files"], capture_output=True, text=True, check=True).stdout.split()
    return {rel: runner.sha256_file(os.path.join(repo, rel)) for rel in out}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--lock", required=True)
    ap.add_argument("--stubs", required=True)
    ap.add_argument("--logs", required=True)
    ap.add_argument("--wheels", required=True)
    a = ap.parse_args(argv)
    out = runner.assert_poc_run_dir(a.out_dir)
    os.makedirs(out, exist_ok=True)
    created = runner.utc_now()
    lock = parse_lock(open(a.lock, encoding="utf-8").read())
    comps = installed_components(lock)
    freeze = subprocess.run([sys.executable, "-m", "pip", "freeze", "--disable-pip-version-check"], capture_output=True, text=True).stdout
    open(os.path.join(out, "pip-freeze.txt"), "w", encoding="utf-8", newline="\n").write(freeze)
    pl = json.loads(subprocess.run([sys.executable, "-m", "pip", "list", "--format=json", "--disable-pip-version-check"],
                                   capture_output=True, text=True).stdout)
    pc = subprocess.run([sys.executable, "-m", "pip", "check", "--disable-pip-version-check"], capture_output=True, text=True)
    wheel_files = {f: {"size": os.path.getsize(os.path.join(a.wheels, f)), "sha256": runner.sha256_file(os.path.join(a.wheels, f))}
                   for f in sorted(os.listdir(a.wheels))}
    lock_hashes = {v["name"]: v for v in lock.values()}
    wheel_check = {}
    for key, v in lock.items():
        match = next((f for f in wheel_files if norm(f.split("-")[0]) == key), None)
        wheel_check[v["name"]] = {"wheel": match, "lock_sha256": v["sha256"], "computed_sha256": wheel_files[match]["sha256"] if match else None,
                                  "match": bool(match and wheel_files[match]["sha256"] == v["sha256"])}
    stub_files = {}
    for root, _, files in os.walk(a.stubs):
        for n in files:
            if n.endswith(".py"):
                p = os.path.join(root, n)
                stub_files[os.path.relpath(p, a.stubs).replace("\\", "/")] = runner.sha256_file(p)
    repo_info = {
        "url": "https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix", "commit": subprocess.run(["git", "-C", a.repo, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "tree": subprocess.run(["git", "-C", a.repo, "rev-parse", "HEAD^{tree}"], capture_output=True, text=True).stdout.strip(),
        "license_blob": subprocess.run(["git", "-C", a.repo, "rev-parse", "HEAD:LICENSE"], capture_output=True, text=True).stdout.strip(),
        "license_sha256": runner.sha256_file(os.path.join(a.repo, "LICENSE")), "core_autocrlf": subprocess.run(
            ["git", "-C", a.repo, "config", "--local", "--get", "core.autocrlf"], capture_output=True, text=True).stdout.strip(),
        "working_tree_clean": subprocess.run(["git", "-C", a.repo, "status", "--porcelain"], capture_output=True, text=True).stdout.strip() == "",
        "tracked_file_sha256": sha256_tracked_files(a.repo), "pretrained_weights_fetched": False}
    forbidden = [c["name"] for c in comps if re.match(r"(?i)^(wandb|dominate|visdom|pyyaml|nvidia|triton|scikit|scipy|requests)", c["name"])]
    env = {
        "schema": 1, "created_at": created, "status": "POC_ONLY", "license_gate_status": "NOT_APPROVED",
        "python": {"version": platform.python_version(), "machine": platform.machine(), "executable": sys.executable, "prefix": sys.prefix,
                   "base_prefix": sys.base_prefix, "implementation": sys.implementation.name},
        "installed_packages": comps, "pip_check": pc.stdout.strip() or pc.stderr.strip(), "pip_list": pl,
        "forbidden_packages_present": forbidden, "cpu_only": {"torch": md.version("torch"), "note": "+cpu build; CUDA wheels/packages absent"},
        "environment_variables": {k: os.environ.get(k) for k in ENV_NAMES}, "repository": {k: v for k, v in repo_info.items() if k != "tracked_file_sha256"},
        "stand_in_files_sha256": stub_files, "downloads": {"python_installer": "python-3.11.9-amd64.exe", "wheels": len(wheel_files),
                                                              "repository": "pinned commit only (shallow)", "pretrained_weights": False},
    }
    json.dump(env, open(os.path.join(out, "environment.json"), "w", encoding="utf-8", newline="\n"), indent=2)
    json.dump({"schema": 1, "created_at": created, "lock_file": a.lock, "lock_file_sha256": runner.sha256_file(a.lock), "lock_entries": lock_hashes,
               "wheel_files": wheel_files, "wheel_hash_check": wheel_check, "all_wheel_hashes_match": all(v["match"] for v in wheel_check.values()),
               "repository": repo_info, "stand_in_files_sha256": stub_files},
              open(os.path.join(out, "dependency_hashes.json"), "w", encoding="utf-8", newline="\n"), indent=2)
    json.dump(build_sbom(comps, platform.python_version(), created), open(os.path.join(out, "sbom.cdx.json"), "w", encoding="utf-8", newline="\n"), indent=2)
    for n in ("python_installer_verification.json", "wheel_download_verification.json", "import_validation.json", "network_check.txt"):
        src = os.path.join(a.logs, n)
        if os.path.isfile(src):
            shutil.copy2(src, os.path.join(out, n))
    marker = os.path.join(out, runner.MARKER)
    if not os.path.exists(marker):
        json.dump({"poc": True, "data_classification": runner.POLICY["data_classification"], "stage": "STAGE_1_ENVIRONMENT_RECORD",
                   "status": "POC_ONLY"}, open(marker, "w", encoding="utf-8"), indent=2)
    ok = env["pip_check"].startswith("No broken") and not forbidden and all(v["match"] for v in wheel_check.values()) and repo_info["working_tree_clean"]
    print(json.dumps({"out_dir": out, "files": sorted(os.listdir(out)), "packages": len(comps), "pip_check": env["pip_check"],
                      "forbidden_present": forbidden, "all_wheel_hashes_match": all(v["match"] for v in wheel_check.values()), "ok": ok}))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
