"""Minimal CycleGAN CPU inference driver (POC ONLY). Run by the isolated Python 3.11 sandbox interpreter.

  python cyclegan_infer.py --repo <pinned repo> --train-run-dir <training run> --input-dir <Stage 0 dataset\\testA>
                           --out-parent <...\\gan_data\\cyclegan_poc> --run-id <id> --seed 1234 [--max-images 2]

WHY IT EXISTS: the official test.py always builds and saves an HTML page and imports util.visualizer / util.html, which need
wandb and dominate. Neither is installed (fail-closed stand-ins only). This driver bypasses ONLY the reporting path.

WHAT IT REUSES FROM THE PINNED OFFICIAL SOURCE (nothing is re-implemented where the repo already provides it):
  models.networks.define_G   (generator built from the options saved by the training run, not hard-coded)
  data.base_dataset.get_transform   (Resize(load_size, bicubic) -> RandomCrop(crop_size) -> ToTensor -> Normalize(0.5, 0.5))
  util.util.tensor2im   ((x + 1) / 2 * 255, uint8)
  the checkpoint loading logic of BaseModel.load_networks (weights_only=True, _metadata removal, InstanceNorm key patch)
At test time the official TestOptions sets load_size = crop_size and test.py sets no_flip, so the transform is deterministic.

GUARDS: network guard must be active; the checkpoint must be listed with a SHA-256 in a COMPLETED training manifest and still match it;
inputs must be the Stage 0 testA working copies (hash-checked against the Stage 0 manifest); at most 2 outputs; outputs only under a
cyclegan_poc folder. No YOLO labels are ever written. Every output is POC_ONLY / NOT_APPROVED / not eligible for any use.
The module imports torch only inside generate(), so tests can import it in the application environment.
"""
from __future__ import annotations
import argparse
import json
import os
import platform
import stat
import sys
import time
from typing import Any, Dict, List, Optional

try:
    from . import cyclegan_runner as runner
except ImportError:  # run as a script by path inside the sandbox
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cyclegan_runner as runner  # type: ignore

MAX_OUTPUTS = 2
DEFAULT_CHECKPOINT = "suzlon_cyclegan_cpu_smoke/latest_net_G_A.pth"
REQUIRED_OPTS = ("model", "input_nc", "output_nc", "ngf", "netG", "norm", "no_dropout", "init_type", "init_gain",
                 "direction", "preprocess", "crop_size")
OFFICIAL_COMPARISON = [
    "input: Image.open(path).convert('RGB') -- same as data/unaligned_dataset.py",
    "transform: repo get_transform(opt) with load_size == crop_size and no_flip, as TestOptions/test.py do (deterministic)",
    "generator: repo networks.define_G with the options saved in the training run's train_opt.txt (direction AtoB uses netG_A)",
    "loading: torch.load(weights_only=True), delete _metadata, InstanceNorm key patch, strict load_state_dict -- as BaseModel.load_networks",
    "forward: torch.no_grad(); fake_B = netG_A(real_A) -- as CycleGANModel.forward via BaseModel.test",
    "output: repo util.tensor2im then PIL save -- as util.save_image with aspect_ratio 1.0",
    "NOT reproduced: HTML page, webpage.save(), util.visualizer, wandb, dominate (unavailable by design); model.eval() is called, which is a "
    "no-op for this generator (InstanceNorm without running stats, no dropout) and is verified numerically below",
]


# ------------------------------------------------------------------ pure helpers (unit-tested)
def parse_opt_text(text: str) -> Dict[str, str]:
    """Parse the repository's saved options file ('key: value\\t[default: x]')."""
    opts: Dict[str, str] = {}
    for line in text.splitlines():
        if line.startswith("-") or ":" not in line:
            continue
        key, _, rest = line.partition(":")
        value = rest.split("\t[default:")[0].strip()
        opts[key.strip()] = value
    return opts


def check_arch_opts(opts: Dict[str, str]) -> Dict[str, Any]:
    missing = [k for k in REQUIRED_OPTS if k not in opts]
    if missing:
        raise ValueError(f"training options missing: {missing}")
    if opts["model"] != "cycle_gan":
        raise ValueError(f"model must be cycle_gan, got {opts['model']}")
    if opts["direction"] != "AtoB":
        raise ValueError("only direction AtoB (generator G_A) is supported by this driver")
    return {"input_nc": int(opts["input_nc"]), "output_nc": int(opts["output_nc"]), "ngf": int(opts["ngf"]), "netG": opts["netG"],
            "norm": opts["norm"], "use_dropout": opts["no_dropout"] != "True", "init_type": opts["init_type"],
            "init_gain": float(opts["init_gain"]), "preprocess": opts["preprocess"], "crop_size": int(opts["crop_size"])}


def assert_poc_dir(path: str) -> str:
    return runner.assert_poc_run_dir(path)


def read_head_commit(repo: str) -> str:
    """Commit of the checked-out repository, read from .git/HEAD (no subprocess)."""
    head = open(os.path.join(repo, ".git", "HEAD"), encoding="utf-8").read().strip()
    if head.startswith("ref:"):
        ref = head.split(":", 1)[1].strip()
        return open(os.path.join(repo, ".git", *ref.split("/")), encoding="utf-8").read().strip()
    return head


def load_stage0_testA_sources(input_dir: str, max_images: int) -> List[Dict[str, Any]]:
    """Return at most max_images testA records, each verified against the Stage 0 manifest (name, partition, SHA-256)."""
    input_dir = os.path.abspath(input_dir)
    if os.path.basename(input_dir) != "testA":
        raise ValueError("input directory must be the Stage 0 'testA' folder")
    ds_dir = os.path.dirname(input_dir)
    run_dir = os.path.dirname(ds_dir)
    mpath = os.path.join(run_dir, "poc_manifest.json")
    if os.path.basename(ds_dir) != "dataset" or not os.path.isfile(mpath):
        raise ValueError("no Stage 0 poc_manifest.json next to the dataset; refusing arbitrary inputs")
    with open(mpath, encoding="utf-8") as f:
        m = json.load(f)
    if m.get("domain_semantics") != "UNVERIFIED_NONE" or m.get("training_eligible") is not False:
        raise ValueError("Stage 0 manifest is not the neutral POC manifest; refusing")
    by_name = {i["name"]: i for i in m["images"] if i.get("partition") == "testA"}
    picked = []
    for name in sorted(os.listdir(input_dir)):
        if len(picked) >= min(max_images, MAX_OUTPUTS):
            break
        if name not in by_name:
            raise ValueError(f"{name} is not a testA working copy listed in the Stage 0 manifest")
        path = os.path.join(input_dir, name)
        sha = runner.sha256_file(path)
        if sha != by_name[name]["working_sha256"]:
            raise ValueError(f"{name} does not match the Stage 0 manifest hash; refusing")
        picked.append({"name": name, "path": path, "sha256": sha, "stage0_run_id": m["run_id"],
                       "stage0_manifest_sha256": runner.sha256_file(mpath), "partition": "testA",
                       "source_frame_sha256": by_name[name]["source_sha256"]})
    if not picked:
        raise ValueError("no testA images found")
    return picked


def verify_checkpoint(train_run_dir: str, relative: str) -> Dict[str, Any]:
    """The checkpoint must be listed with a SHA-256 in a COMPLETED, successful training manifest and still match it."""
    mp = os.path.join(train_run_dir, runner.TRAIN_MANIFEST)
    if not os.path.isfile(mp):
        raise ValueError("training manifest missing; refusing a checkpoint with no recorded SHA-256")
    with open(mp, encoding="utf-8") as f:
        tm = json.load(f)
    if tm.get("execution_status") != runner.STATUS_COMPLETED or not tm.get("software_poc_success"):
        raise ValueError("training run is not a successful COMPLETED run; refusing")
    rec = next((c for c in tm.get("checkpoints", []) if c["file"] == relative.replace("\\", "/")), None)
    if rec is None or not rec.get("sha256"):
        raise ValueError(f"{relative} has no recorded SHA-256 in the training manifest; refusing")
    path = os.path.join(train_run_dir, "checkpoints", *relative.replace("\\", "/").split("/"))
    now = runner.sha256_file(path)
    if now != rec["sha256"]:
        raise ValueError("checkpoint changed since training; refusing")
    return {"path": path, "relative": relative, "sha256": now, "size": os.path.getsize(path),
            "training_run_id": tm["run_id"], "training_manifest_sha256": runner.sha256_file(mp),
            "training_manifest": tm}


def build_output_meta(*, run_id: str, source: Dict[str, Any], output_file: str, output_sha256: str, checkpoint: Dict[str, Any],
                      versions: Dict[str, Optional[str]], seed: int, runtime_s: float, repo_commit: str, created_at: str) -> Dict[str, Any]:
    return {
        "run_id": run_id, "created_at": created_at, "output_file": output_file, "output_sha256": output_sha256,
        "source_image": {"name": source["name"], "path": source["path"], "sha256": source["sha256"], "partition": source["partition"],
                         "stage0_run_id": source["stage0_run_id"], "stage0_manifest_sha256": source["stage0_manifest_sha256"],
                         "original_source_frame_sha256": source["source_frame_sha256"]},
        "checkpoint": {"file": checkpoint["relative"], "sha256": checkpoint["sha256"], "size": checkpoint["size"]},
        "training_run_id": checkpoint["training_run_id"], "repository_commit": repo_commit,
        "translation": "G_A applied to testA (arbitrary software domains A->B; NOT healthy-to-defect)",
        "device": "CPU", "seed": seed, "runtime_seconds": round(runtime_s, 4),
        "python": platform.python_version(), "packages": versions, "yolo_label_created": False,
        "claim": "software execution evidence only; does not represent a genuine Suzlon defect", **runner.POLICY,
    }


def _lock(path: str) -> None:
    os.chmod(path, stat.S_IREAD)


def _write_json(path: str, obj: Any, lock: bool = True) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2)
    if lock:
        _lock(path)


# ------------------------------------------------------------------ generation (sandbox interpreter only)
def _patch_instance_norm_state_dict(state_dict, module, keys, i=0):
    """Same logic as the private BaseModel.__patch_instance_norm_state_dict of the pinned repo."""
    key = keys[i]
    if i + 1 == len(keys):
        if module.__class__.__name__.startswith("InstanceNorm") and key in ("running_mean", "running_var"):
            if getattr(module, key) is None:
                state_dict.pop(".".join(keys))
        if module.__class__.__name__.startswith("InstanceNorm") and key == "num_batches_tracked":
            state_dict.pop(".".join(keys))
    else:
        _patch_instance_norm_state_dict(state_dict, getattr(module, key), keys, i + 1)


def generate(args: argparse.Namespace) -> int:
    import socket
    if os.environ.get("POC_BLOCK_NETWORK") != "1" or not getattr(socket, "__poc_network_guard__", False):
        print("STOP: network guard is not active", file=sys.stderr)
        return 3
    repo = os.path.abspath(args.repo)
    commit = read_head_commit(repo)
    if commit != runner.PINNED_COMMIT:
        print(f"STOP: repository HEAD {commit} is not the pinned commit", file=sys.stderr)
        return 3
    out_root = assert_poc_dir(os.path.join(args.out_parent, args.run_id))
    if os.path.exists(out_root):
        print(f"STOP: {out_root} already exists", file=sys.stderr)
        return 3
    train_dir = assert_poc_dir(args.train_run_dir)
    ckpt = verify_checkpoint(train_dir, args.checkpoint)
    opts_path = os.path.join(train_dir, "checkpoints", "suzlon_cyclegan_cpu_smoke", "train_opt.txt")
    arch = check_arch_opts(parse_opt_text(open(opts_path, encoding="utf-8").read()))
    sources = load_stage0_testA_sources(args.input_dir, args.max_images)

    import numpy as np
    import torch
    from PIL import Image
    sys.path.insert(0, repo)
    from data.base_dataset import get_transform
    from models import networks
    from util.util import tensor2im
    from types import SimpleNamespace
    if torch.cuda.is_available():
        print("STOP: CUDA is available; this PoC is CPU-only", file=sys.stderr)
        return 3
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    t_total = time.perf_counter()
    net = networks.define_G(arch["input_nc"], arch["output_nc"], arch["ngf"], arch["netG"], arch["norm"], arch["use_dropout"],
                            arch["init_type"], arch["init_gain"])
    state_dict = torch.load(ckpt["path"], map_location="cpu", weights_only=True)
    if hasattr(state_dict, "_metadata"):
        del state_dict._metadata
    for key in list(state_dict.keys()):
        _patch_instance_norm_state_dict(state_dict, net, key.split("."))
    net.load_state_dict(state_dict)
    transform = get_transform(SimpleNamespace(preprocess=arch["preprocess"], load_size=arch["crop_size"], crop_size=arch["crop_size"],
                                              no_flip=True))
    os.makedirs(os.path.join(out_root, "outputs"), exist_ok=True)
    marker = {"poc": True, "data_classification": runner.POLICY["data_classification"], "stage": "STAGE_2_INFERENCE_SMOKE_CPU",
              "status": "POC_ONLY", "not_ground_truth": True, "not_training_data": True, "not_evaluation_data": True}
    _write_json(os.path.join(out_root, runner.MARKER), marker)
    versions = runner.package_versions()
    checks: Dict[str, Any] = {}
    outputs = []
    for src in sources:
        t0 = time.perf_counter()
        x = transform(Image.open(src["path"]).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            net.eval()
            y = net(x)
            y_again = net(x)
            net.train()
            y_train = net(x)
            net.eval()
        checks[src["name"]] = {"repeat_identical": bool(torch.equal(y, y_again)),
                               "eval_vs_train_max_abs_diff": float((y - y_train).abs().max()),
                               "output_finite": bool(torch.isfinite(y).all()), "output_shape": list(y.shape),
                               "output_min": float(y.min()), "output_max": float(y.max())}
        arr = tensor2im(y)
        stem = os.path.splitext(src["name"])[0]
        rel = f"outputs/{stem}__cyclegan_fakeB.png"
        out_path = os.path.join(out_root, *rel.split("/"))
        Image.fromarray(arr).save(out_path, format="PNG")
        _lock(out_path)
        runtime = time.perf_counter() - t0
        meta = build_output_meta(run_id=args.run_id, source=src, output_file=rel, output_sha256=runner.sha256_file(out_path),
                                 checkpoint=ckpt, versions=versions, seed=args.seed, runtime_s=runtime, repo_commit=commit,
                                 created_at=runner.utc_now())
        meta["self_checks"] = checks[src["name"]]
        _write_json(os.path.join(out_root, "meta", stem + "__cyclegan_fakeB.json"), meta)
        outputs.append(meta)
        print(f"OUTPUT {rel} sha256={meta['output_sha256']} runtime={runtime:.3f}s", flush=True)
    total = time.perf_counter() - t_total
    manifest = {
        "schema": 1, "stage": "STAGE_2_INFERENCE_SMOKE_CPU", "run_id": args.run_id, "created_at": runner.utc_now(),
        "training_run_id": ckpt["training_run_id"], "training_manifest_sha256": ckpt["training_manifest_sha256"],
        "checkpoint": {"file": ckpt["relative"], "sha256": ckpt["sha256"], "size": ckpt["size"]},
        "repository": {"commit": commit, "matches_pinned_commit": commit == runner.PINNED_COMMIT},
        "architecture_options_from_training": arch, "device": "CPU", "seed": args.seed,
        "runtime_seconds_total": round(total, 4), "output_count": len(outputs), "max_outputs_allowed": MAX_OUTPUTS,
        "outputs": [{"file": o["output_file"], "sha256": o["output_sha256"], "source_sha256": o["source_image"]["sha256"],
                     "runtime_seconds": o["runtime_seconds"]} for o in outputs],
        "self_checks": checks, "comparison_with_official_source": OFFICIAL_COMPARISON,
        "environment": {"python": platform.python_version(), "machine": platform.machine(), "packages": versions,
                        "network_guard": True, "official_test_py_used": False},
        "yolo_label_created": False,
        "meaningful_healthy_to_defect_translation_validated": False, **runner.POLICY,
    }
    _write_json(os.path.join(out_root, "poc_infer_manifest.json"), manifest)
    print(json.dumps({"manifest": os.path.join(out_root, "poc_infer_manifest.json"), "outputs": len(outputs),
                      "all_finite": all(c["output_finite"] for c in checks.values()),
                      "repeat_identical": all(c["repeat_identical"] for c in checks.values())}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cyclegan_infer", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--train-run-dir", required=True)
    ap.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT, help="path relative to <train-run-dir>/checkpoints")
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out-parent", required=True)
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-images", type=int, default=MAX_OUTPUTS)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return generate(a)
    except ValueError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
