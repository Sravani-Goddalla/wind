"""Sandbox runner for the CycleGAN CPU SMOKE test (POC ONLY). Standard library only.

Run by the isolated Python 3.11 sandbox interpreter, with the sandbox environment active:
  python cyclegan_runner.py train --repo <pinned repo> --seed 1234 -- <official train.py arguments>
  python cyclegan_runner.py finalize-train --run-dir <dir> --stdout <log> --stderr <log> [...]

`train` runs the UNMODIFIED official train.py (via runpy) after seeding the RNGs and asserting that the network guard is active.
`finalize-train` reads the captured console output, hashes checkpoints and writes poc_train_manifest.json.
Everything it writes is POC_ONLY: not approved, not training-eligible, not evaluation-eligible, label_source none.
The module imports nothing outside the standard library at import time so tests can run it in the application environment.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

POLICY: Dict[str, Any] = {
    "synthetic": True,
    "generator": "CycleGAN",
    "status": "POC_ONLY",
    "license_gate_status": "NOT_APPROVED",
    "domain_semantics": "UNVERIFIED_NONE",
    "split_status": "UNVERIFIED_SPLIT_SMOKE_ONLY",
    "label_source": "none",
    "training_eligible": False,
    "evaluation_eligible": False,
    "production_use_allowed": False,
    "holdout_validation_status": "HOLDOUT_NOT_AVAILABLE",
    "data_classification": "POC_SYNTHETIC_WORKING_DATA",
}
PINNED_COMMIT = "2a7afba2895d52556dd5dfe07e8555ef657ced6f"
STATUS_COMPLETED = "COMPLETED"
STATUS_PERF = "CPU_PERFORMANCE_INSUFFICIENT"
STATUS_FAILED = "FAILED"
MARKER = ".poc"
TRAIN_MANIFEST = "poc_train_manifest.json"

_HEAD = re.compile(r"\(epoch:\s*(\d+),\s*iters:\s*(\d+),\s*time:\s*([-\d.eE+naif]+),\s*data:\s*([-\d.eE+naif]+)\)")
_LOSS = re.compile(r",\s*([A-Za-z_][A-Za-z0-9_]*):\s*(-?(?:nan|inf|[\d.]+(?:[eE][-+]?\d+)?))", re.IGNORECASE)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_losses(text: str) -> List[Dict[str, Any]]:
    """Parse the official console loss lines: '(epoch: 1, iters: 2, time: 0.5, data: 0.0) , D_A: 0.4, G_A: 0.6, ...'."""
    out = []
    for line in text.splitlines():
        m = _HEAD.search(line)
        if not m:
            continue
        losses = {k: float(v) for k, v in _LOSS.findall(line[m.end():])}
        out.append({"epoch": int(m.group(1)), "iters": int(m.group(2)), "time_per_sample_s": float(m.group(3)),
                    "data_time_s": float(m.group(4)), "losses": losses})
    return out


def losses_finite(records: List[Dict[str, Any]]) -> bool:
    """True only if at least one loss was recorded and every recorded loss is a finite number."""
    vals = [v for r in records for v in r["losses"].values()]
    return bool(vals) and all(math.isfinite(v) for v in vals)


def assert_poc_run_dir(path: str) -> str:
    """Outputs may only go under a cyclegan_poc folder (classified POC_SYNTHETIC_WORKING_DATA)."""
    norm = os.path.normpath(os.path.abspath(path))
    if "cyclegan_poc" not in [p.lower() for p in norm.split(os.sep)]:
        raise ValueError(f"refusing to write outside a cyclegan_poc folder: {norm}")
    return norm


def list_checkpoints(ckpt_dir: str) -> List[Dict[str, Any]]:
    rows = []
    if os.path.isdir(ckpt_dir):
        for root, _, files in os.walk(ckpt_dir):
            for n in sorted(files):
                if n.endswith(".pth"):
                    p = os.path.join(root, n)
                    rows.append({"file": os.path.relpath(p, ckpt_dir).replace("\\", "/"), "size": os.path.getsize(p),
                                 "sha256": sha256_file(p)})
    return rows


def package_versions(names=("torch", "torchvision", "numpy", "Pillow")) -> Dict[str, Optional[str]]:
    out = {}
    for n in names:
        try:
            out[n] = importlib.metadata.version(n)
        except importlib.metadata.PackageNotFoundError:
            out[n] = None
    return out


def build_train_manifest(*, run_id: str, run_dir: str, status: str, command: List[str], seed: int, repo_commit: str,
                         start: str, end: str, elapsed_s: float, cpu_seconds: Optional[float],
                         peak_working_set_bytes: Optional[int], stdout_text: str, stderr_text: str, dataset_root: str,
                         dataset_manifest_sha256: Optional[str], originals_unchanged: Optional[bool],
                         checkpoints: List[Dict[str, Any]], versions: Dict[str, Optional[str]],
                         notes: Optional[List[str]] = None) -> Dict[str, Any]:
    records = parse_losses(stdout_text)
    finite = losses_finite(records)
    started = bool(records)
    ckpt_ok = any(c["file"].endswith("latest_net_G_A.pth") or c["file"].endswith("_net_G_A.pth") for c in checkpoints)
    criteria = {"training_started": started, "forward_backward_ran_and_losses_recorded": started,
                "losses_finite": finite, "checkpoint_produced": ckpt_ok, "original_images_unchanged": originals_unchanged}
    return {
        "schema": 1, "stage": "STAGE_2_TRAIN_SMOKE_CPU", "run_id": run_id, "created_at": utc_now(), "run_dir": run_dir,
        "experiment_name": "suzlon_cyclegan_cpu_smoke",
        "purpose": "SOFTWARE VALIDATION ONLY. The A/B domains are arbitrary software-execution partitions "
                   "(UNVERIFIED_NONE); nothing here shows a healthy-to-defect translation.",
        "execution_status": status, "device": "CPU", "command": command, "seed": seed,
        "repository": {"url": "https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix", "commit": repo_commit,
                       "matches_pinned_commit": repo_commit == PINNED_COMMIT},
        "environment": {"python": platform.python_version(), "machine": platform.machine(), "packages": versions,
                        "network_guard": os.environ.get("POC_BLOCK_NETWORK") == "1"},
        "timing": {"start": start, "end": end, "elapsed_seconds": round(elapsed_s, 3),
                   "cpu_seconds": None if cpu_seconds is None else round(cpu_seconds, 3),
                   "peak_working_set_bytes": peak_working_set_bytes},
        "dataset": {"root": dataset_root, "stage0_manifest_sha256": dataset_manifest_sha256,
                    "note": "arbitrary technical partitions from Stage 0; trainA/trainB are NOT healthy/defect"},
        "loss_records": records, "loss_names": sorted({k for r in records for k in r["losses"]}),
        "losses_finite": finite, "checkpoints": checkpoints, "pass_criteria": criteria,
        "software_poc_success": bool(status == STATUS_COMPLETED and started and finite and ckpt_ok and originals_unchanged is not False),
        "meaningful_healthy_to_defect_training_validated": False,
        "stderr_tail": stderr_text[-2000:], "notes": notes or [], **POLICY,
    }


def peak_working_set_bytes() -> Optional[int]:
    """Peak working set of this process on Windows (GetProcessMemoryInfo via ctypes); None elsewhere or on error."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]

        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
            return None
        return int(pmc.PeakWorkingSetSize)
    except Exception:  # noqa: BLE001
        return None


def parse_runner_end(text: str) -> Dict[str, Any]:
    """Read the RUNNER_END line printed by `train` (wall seconds, CPU seconds, peak working set)."""
    m = re.search(r"RUNNER_END\s+(\S+)\s+wall_seconds=([\d.]+)\s+cpu_seconds=([\d.]+)\s+peak_working_set_bytes=(\d+|None)", text)
    if not m:
        return {}
    return {"end": m.group(1), "wall_seconds": float(m.group(2)), "cpu_seconds": float(m.group(3)),
            "peak_working_set_bytes": None if m.group(4) == "None" else int(m.group(4))}


# ------------------------------------------------------------------ command: train
def cmd_train(args: argparse.Namespace, train_argv: List[str]) -> int:
    import random
    import runpy
    import socket
    if os.environ.get("POC_BLOCK_NETWORK") != "1" or not getattr(socket, "__poc_network_guard__", False):
        print("STOP: the fail-closed network guard is not active; refusing to run", file=sys.stderr)
        return 3
    if getattr(sys.modules.get("wandb"), "__poc_stub__", None) is None:
        import wandb  # the stand-in must be the module that resolves
        if not getattr(wandb, "__poc_stub__", False):
            print("STOP: wandb is not the fail-closed stand-in", file=sys.stderr)
            return 3
    repo = os.path.abspath(args.repo)
    train_py = os.path.join(repo, "train.py")
    if not os.path.isfile(train_py):
        print(f"STOP: {train_py} not found", file=sys.stderr)
        return 3
    for forbidden in ("--use_wandb", "--gpu_ids=0"):
        if forbidden in train_argv:
            print(f"STOP: forbidden option {forbidden}", file=sys.stderr)
            return 3
    if "--no_html" not in train_argv:
        print("STOP: --no_html is mandatory (dominate is a fail-closed stand-in)", file=sys.stderr)
        return 3
    import numpy
    import torch
    random.seed(args.seed)
    numpy.random.seed(args.seed)
    torch.manual_seed(args.seed)
    sys.path.insert(0, repo)
    sys.argv = [train_py] + train_argv
    import time
    t0 = time.perf_counter()
    print(f"RUNNER_START {utc_now()} seed={args.seed} torch={torch.__version__} cuda={torch.cuda.is_available()} "
          f"threads={torch.get_num_threads()}", flush=True)
    try:
        runpy.run_path(train_py, run_name="__main__")
    finally:
        print(f"RUNNER_END {utc_now()} wall_seconds={time.perf_counter() - t0:.3f} cpu_seconds={time.process_time():.3f} "
              f"peak_working_set_bytes={peak_working_set_bytes()}", flush=True)
    return 0


# ------------------------------------------------------------------ command: finalize-train
def _read_json(path: str) -> Any:
    with open(path, encoding="utf-8-sig") as f:  # utf-8-sig tolerates a BOM written by PowerShell
        return json.load(f)


def cmd_finalize(args: argparse.Namespace) -> int:
    run_dir = assert_poc_run_dir(args.run_dir)
    read = lambda p: open(p, encoding="utf-8", errors="replace").read() if p and os.path.isfile(p) else ""  # noqa: E731
    out_text, err_text = read(args.stdout), read(args.stderr)
    ds_manifest = os.path.join(args.dataset_root, os.pardir, "poc_manifest.json")
    ds_sha = sha256_file(ds_manifest) if os.path.isfile(ds_manifest) else None
    manifest = build_train_manifest(
        run_id=os.path.basename(run_dir), run_dir=run_dir, status=args.status, command=_read_json(args.command_file),
        seed=args.seed, repo_commit=args.repo_commit, start=args.start, end=args.end, elapsed_s=args.elapsed,
        cpu_seconds=args.cpu_seconds, peak_working_set_bytes=args.peak_ws, stdout_text=out_text, stderr_text=err_text,
        dataset_root=args.dataset_root, dataset_manifest_sha256=ds_sha,
        originals_unchanged={"true": True, "false": False}.get(str(args.originals_unchanged).lower()),
        checkpoints=list_checkpoints(os.path.join(run_dir, "checkpoints")), versions=package_versions(),
        notes=_read_json(args.notes_file) if args.notes_file else [])
    path = os.path.join(run_dir, TRAIN_MANIFEST)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
    print(json.dumps({"manifest": path, "execution_status": manifest["execution_status"],
                      "losses_finite": manifest["losses_finite"], "checkpoints": len(manifest["checkpoints"]),
                      "software_poc_success": manifest["software_poc_success"]}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cyclegan_runner", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--repo", required=True)
    t.add_argument("--seed", type=int, required=True)
    f = sub.add_parser("finalize-train")
    f.add_argument("--run-dir", required=True)
    f.add_argument("--stdout")
    f.add_argument("--stderr")
    f.add_argument("--status", required=True, choices=[STATUS_COMPLETED, STATUS_PERF, STATUS_FAILED])
    f.add_argument("--command-file", required=True, help="JSON file holding the command list (avoids shell quoting problems)")
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--repo-commit", required=True)
    f.add_argument("--start", required=True)
    f.add_argument("--end", required=True)
    f.add_argument("--elapsed", type=float, required=True)
    f.add_argument("--cpu-seconds", type=float, default=None)
    f.add_argument("--peak-ws", type=int, default=None)
    f.add_argument("--dataset-root", required=True)
    f.add_argument("--originals-unchanged", default="unknown")
    f.add_argument("--notes-file", default=None, help="JSON file holding a list of note strings")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    train_argv: List[str] = []
    if "--" in argv:
        i = argv.index("--")
        argv, train_argv = argv[:i], argv[i + 1:]
    a = build_parser().parse_args(argv)
    return cmd_train(a, train_argv) if a.cmd == "train" else cmd_finalize(a)


if __name__ == "__main__":
    raise SystemExit(main())
