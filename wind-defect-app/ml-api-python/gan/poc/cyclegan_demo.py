"""CycleGAN CLIENT DEMO (DEMO_EXPERIMENT_ONLY). A separate execution path; the generic Stage 0 / smoke commands stay locked.

  prepare        (application Python)  build the isolated demo dataset from the group-safe pilot split
  finalize-train (either interpreter)  write demo_train_manifest.json for a calibration or demo training run
  infer          (sandbox Python 3.11) G_A on held-out A-side crops, G_B on held-out B-side crops (max 30 outputs), contact sheet

Training itself uses the existing cyclegan_runner.py `train` command (unmodified official train.py, seeded, network guard).

POLICY: everything here is synthetic PoC working data under gan_data/cyclegan_poc. The A/B domains are PILOT_NOT_VERIFIED healthy /
erosion CANDIDATES (guideline PROJECT_REVIEW_REQUIRED), never production training domains. Outputs are never training or evaluation
eligible, are never production validated, carry label_source none and get NO YOLO label. They are not evidence that CycleGAN can
generate real erosion.
"""
from __future__ import annotations
import argparse
import json
import os
import platform
import shutil
import stat
import sys
import time
from typing import Any, Dict, List, Optional

try:
    from . import cyclegan_runner as runner
    from . import cyclegan_infer as infer
except ImportError:  # run as a script by path inside the sandbox
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import cyclegan_runner as runner  # type: ignore
    import cyclegan_infer as infer  # type: ignore

PURPOSE = "DEMO_EXPERIMENT_ONLY"
STAGE = "CYCLEGAN_CLIENT_DEMO"
DEMO_MAX_OUTPUTS = 30  # demo only; cyclegan_infer.MAX_OUTPUTS (smoke) stays 2
EXPERIMENT_NAME = "suzlon_cyclegan_demo"
DEMO_MANIFEST = "demo_manifest.json"
DEMO_TRAIN_MANIFEST = "demo_train_manifest.json"
DEMO_INFER_MANIFEST = "poc_infer_manifest.json"  # same name the registry and label checks read
DEMO_POLICY: Dict[str, Any] = {
    **runner.POLICY,
    "status": "POC_ONLY", "purpose": PURPOSE, "production_validated": False,
    "domain_semantics": "PILOT_NOT_VERIFIED_HEALTHY_VS_EROSION_CANDIDATES",
    "split_status": "GROUP_SAFE_PILOT_SPLIT_NOT_PRODUCTION",
    "label_source": "none", "training_eligible": False, "evaluation_eligible": False, "production_use_allowed": False,
}
LIMITATIONS = [
    "Domain labels are PILOT_NOT_VERIFIED: two reviewers agreed, but under a guideline that is PROJECT_REVIEW_REQUIRED.",
    "Guideline BLADE_EROSION_REVIEW_V1 is PROJECT_REVIEW_REQUIRED (no project approval).",
    "One turbine and one video clip only (BN_10592, 134.5 s).",
    "Timestamp / viewpoint confound: held-out healthy inputs come from 105-134 s, most erosion crops from 49-96 s; the model may learn "
    "viewpoint or exposure instead of erosion.",
    "Only 35 training crops (19 healthy candidates, 16 erosion candidates).",
    "512 x 512 crops are resized to 256 x 256.",
    "11 of the 20 inference crops have no review verdict at all.",
    "Two inference crops have coarse similarity (crop dHash <= 10 bits) to a training crop; they are flagged.",
    "This is NOT evidence of real erosion generation and NOT a production training domain.",
]
# group-safe split from the read-only split plan (visual groups; no group or frame shared between training and inference)
TRAIN_A_GROUPS = ("G0eb32bb5b3d2", "G61f6ebe154e6", "G0fce9b82048b", "G212f65366a6d", "G3b1566abd176", "G7d4b4486e401",
                  "G06dadd1b8ed6", "Gcda8321e286a", "Ga746e12ec140", "G0911735d6f12", "G238d2f7f34b9", "Ga8f470ea2fe3")
TRAIN_B_GROUPS = ("G3b1566abd176", "Gcda8321e286a", "G5e7d99b333e9", "G0729d3c43f97", "Gca7969861362", "G2ab3689f5683",
                  "G74a687ba61e8", "Gb673ed348ea7", "G0e3c95ed5711", "Gb0b504150470", "Ga8f470ea2fe3")
INFER_A_GROUPS = ("G448713f336a1", "G07999bd68f52", "G586f75a50cf9")
INFER_B_GROUPS = ("G5183b95aec6d", "G0f82af9220b3", "G5e11d917f8c8")
EXCLUDED_CROPS = ("CRP-52a0e0b31f0b4848",)  # unresolved reviewer disagreement
EXPECTED = {"trainA": 19, "trainB": 16, "inputs_A": 13, "inputs_B": 7}
HEALTHY, EROSION = "healthy_blade_verified", "erosion_blade_verified"
SAME_VIEW_IOU = 0.30
SIMILAR_BITS = 10


def _write_json(path: str, obj: Any) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as f:  # write-once
        json.dump(obj, f, indent=2)
    os.chmod(path, stat.S_IREAD)


def _copy_locked(src: str, dst: str) -> str:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(src, dst)
    os.chmod(dst, stat.S_IREAD)
    return runner.sha256_file(dst)


def _iou(a, b) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


# ------------------------------------------------------------------ selection (pure; unit-tested)
def agreed_verdicts(events: List[Dict[str, Any]]) -> Dict[str, str]:
    """crop_id -> verdict where the latest reviewer_1 and reviewer_2 verdicts agree."""
    last: Dict[tuple, str] = {}
    for e in events:
        if e.get("type") == "crop_review":
            last[(e["crop_id"], e["reviewer_slot"])] = e["verdict"]
    out = {}
    for (cid, slot), v in last.items():
        if slot == "reviewer_1" and last.get((cid, "reviewer_2")) == v:
            out[cid] = v
    return out


def select_demo(crops: List[Dict[str, Any]], agreed: Dict[str, str], reviewed: set,
                hashes: Optional[Dict[str, Any]] = None, hamming=None) -> Dict[str, Any]:
    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for c in crops:
        by_group.setdefault(c["visual_group_id"], []).append(c)
    train_a = [c for g in TRAIN_A_GROUPS for c in by_group.get(g, []) if agreed.get(c["crop_id"]) == HEALTHY]
    train_b = [c for g in TRAIN_B_GROUPS for c in by_group.get(g, []) if agreed.get(c["crop_id"]) == EROSION]
    inputs = {"A": [], "B": []}
    for side, groups in (("A", INFER_A_GROUPS), ("B", INFER_B_GROUPS)):
        for g in groups:
            chosen: List[Dict[str, Any]] = []
            for c in sorted(by_group.get(g, []), key=lambda c: (c["group_order"], c["crop_id"])):
                if c["crop_id"] in EXCLUDED_CROPS:
                    continue
                if any(_iou(c["crop_xyxy"], o["crop_xyxy"]) > SAME_VIEW_IOU for o in chosen):
                    continue  # same view in a near-duplicate frame
                chosen.append(c)
            inputs[side] += chosen
    train = train_a + train_b
    train_groups = {c["visual_group_id"] for c in train}
    train_frames = {c["source_sha256"] for c in train}
    rows = []
    for side in ("A", "B"):
        for c in inputs[side]:
            min_bits = min(hamming(hashes[c["crop_id"]], hashes[t["crop_id"]]) for t in train) if hashes else None
            rows.append({"side": side, "crop": c, "review_status": (
                ("agreed_" + ("healthy" if agreed[c["crop_id"]] == HEALTHY else "erosion")) if c["crop_id"] in agreed
                else ("reviewed_not_agreed" if c["crop_id"] in reviewed else "unreviewed")),
                "min_dhash_bits_to_training_crop": min_bits,
                "coarse_similarity_to_training_crop": bool(min_bits is not None and min_bits <= SIMILAR_BITS)})
    checks = {
        "group_overlap_train_vs_inference": sorted(train_groups & {r["crop"]["visual_group_id"] for r in rows}),
        "frame_overlap_train_vs_inference": sorted(train_frames & {r["crop"]["source_sha256"] for r in rows}),
        "excluded_crops_used": sorted(({c["crop_id"] for c in train} | {r["crop"]["crop_id"] for r in rows}) & set(EXCLUDED_CROPS)),
        "counts": {"trainA": len(train_a), "trainB": len(train_b), "inputs_A": len(inputs["A"]), "inputs_B": len(inputs["B"])},
    }
    checks["counts_match_plan"] = checks["counts"] == EXPECTED
    return {"trainA": train_a, "trainB": train_b, "inputs": rows, "checks": checks}


# ------------------------------------------------------------------ prepare (application interpreter)
def cmd_prepare(args: argparse.Namespace) -> int:
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    sys.path.insert(0, here)
    from gan.poc.cyclegan_poc import dhash, hamming, load_bgr
    cset = os.path.join(here, "gan_data", "crop_review", "candidates", args.set_id)
    man_p = os.path.join(cset, "candidate_manifest.json")
    log_p = os.path.join(here, "gan_data", "crop_review", "audit", "crop_review_log.jsonl")
    with open(man_p, encoding="utf-8") as f:
        man = json.load(f)
    with open(log_p, encoding="utf-8") as f:
        events = [json.loads(l) for l in f if l.strip()]
    agreed = agreed_verdicts(events)
    reviewed = {e["crop_id"] for e in events if e.get("type") == "crop_review"}
    hashes = {c["crop_id"]: dhash(load_bgr(os.path.join(cset, *c["crop_file"].split("/")))) for c in man["crops"]}
    sel = select_demo(man["crops"], agreed, reviewed, hashes, hamming)
    ck = sel["checks"]
    if not ck["counts_match_plan"] or ck["group_overlap_train_vs_inference"] or ck["frame_overlap_train_vs_inference"] \
            or ck["excluded_crops_used"]:
        print("STOP: selection does not match the group-safe plan: " + json.dumps(ck), file=sys.stderr)
        return 3
    demo = runner.assert_poc_run_dir(os.path.join(args.out_parent, f"demo_{args.run_id}"))
    if os.path.exists(demo):
        print(f"STOP: {demo} already exists", file=sys.stderr)
        return 3
    items = []

    def add(c, folder, role, extra=None):
        rel = f"{folder}/{c['crop_id']}.png"
        src = os.path.join(cset, *c["crop_file"].split("/"))
        if runner.sha256_file(src) != c["crop_sha256"]:
            raise ValueError(f"candidate crop {c['crop_id']} changed; refusing")
        sha = _copy_locked(src, os.path.join(demo, *rel.split("/")))
        items.append({"file": rel, "sha256": sha, "role": role, "crop_id": c["crop_id"], "visual_group_id": c["visual_group_id"],
                      "source_frame": c["source_image_path"], "source_frame_sha256": c["source_sha256"],
                      "crop_xyxy": c["crop_xyxy"], "crop_size": c["crop_size"], **(extra or {})})
    for c in sel["trainA"]:
        add(c, "dataset/trainA", "trainA_healthy_candidate", {"review_status": "agreed_healthy"})
    for c in sel["trainB"]:
        add(c, "dataset/trainB", "trainB_erosion_candidate", {"review_status": "agreed_erosion"})
    for r in sel["inputs"]:
        add(r["crop"], f"inputs/{r['side']}", f"inference_{r['side']}", {
            "direction": "G_A healthy->erosion style" if r["side"] == "A" else "G_B erosion->healthy style",
            "review_status": r["review_status"], "min_dhash_bits_to_training_crop": r["min_dhash_bits_to_training_crop"],
            "coarse_similarity_to_training_crop": r["coarse_similarity_to_training_crop"]})
    dataset_hash = runner.hashlib.sha256(json.dumps(sorted((i["file"], i["sha256"]) for i in items)).encode()).hexdigest()
    manifest = {
        "schema": 1, "stage": STAGE, "run_id": args.run_id, "created_at": runner.utc_now(), "demo_dir": demo,
        "candidate_set_id": args.set_id, "candidate_manifest_sha256": runner.sha256_file(man_p),
        "crop_review_log_sha256": runner.sha256_file(log_p),
        "guideline": {"version": "BLADE_EROSION_REVIEW_V1", "status": "PROJECT_REVIEW_REQUIRED"},
        "domain_labels": "PILOT_NOT_VERIFIED", "split": {"trainA_groups": list(TRAIN_A_GROUPS), "trainB_groups": list(TRAIN_B_GROUPS),
                                                         "inference_A_groups": list(INFER_A_GROUPS), "inference_B_groups": list(INFER_B_GROUPS),
                                                         "excluded_crops": list(EXCLUDED_CROPS)},
        "checks": ck, "counts": ck["counts"], "dataset_sha256": dataset_hash, "items": items,
        "flagged_similar_inputs": [i["crop_id"] for i in items if i.get("coarse_similarity_to_training_crop")],
        "limitations": LIMITATIONS, **DEMO_POLICY,
    }
    _write_json(os.path.join(demo, DEMO_MANIFEST), manifest)
    _write_json(os.path.join(demo, runner.MARKER), {"poc": True, "purpose": PURPOSE, "stage": STAGE,
                                                    "data_classification": runner.POLICY["data_classification"],
                                                    "not_ground_truth": True, "not_training_data_for_production": True,
                                                    "not_evaluation_data": True})
    print(json.dumps({"demo_dir": demo, "counts": ck["counts"], "dataset_sha256": dataset_hash,
                      "flagged_similar_inputs": manifest["flagged_similar_inputs"]}))
    return 0


# ------------------------------------------------------------------ finalize-train (either interpreter)
def build_train_manifest(*, demo_dir: str, train_dir: str, kind: str, command: List[str], seed: int, repo_commit: str,
                         start: str, end: str, elapsed_s: float, stdout_text: str, stderr_text: str) -> Dict[str, Any]:
    with open(os.path.join(demo_dir, DEMO_MANIFEST), encoding="utf-8") as f:
        dm = json.load(f)
    records = runner.parse_losses(stdout_text)
    rend = runner.parse_runner_end(stdout_text)
    ckpts = runner.list_checkpoints(os.path.join(train_dir, "checkpoints"))
    finite = runner.losses_finite(records)
    iters = len(records)
    has_g = {n: any(c["file"].endswith(f"latest_net_{n}.pth") for c in ckpts) for n in ("G_A", "G_B")}
    ok = finite and iters > 0 and all(has_g.values())
    cpu = rend.get("cpu_seconds")
    return {
        "schema": 1, "stage": STAGE, "kind": kind, "run_id": os.path.basename(train_dir), "demo_run_id": dm["run_id"],
        "created_at": runner.utc_now(), "train_dir": train_dir, "execution_status": runner.STATUS_COMPLETED if ok else runner.STATUS_FAILED,
        "command": command, "seed": seed, "repository": {"commit": repo_commit, "matches_pinned_commit": repo_commit == runner.PINNED_COMMIT},
        "environment": {"python": platform.python_version(), "packages": runner.package_versions(), "device": "CPU"},
        "timing": {"start": start, "end": end, "elapsed_seconds": round(elapsed_s, 3), "runner_wall_seconds": rend.get("wall_seconds"),
                   "cpu_seconds": cpu, "cpu_utilisation_of_one_core": round(cpu / rend["wall_seconds"], 3) if cpu and rend.get("wall_seconds") else None,
                   "peak_working_set_bytes": rend.get("peak_working_set_bytes"),
                   "seconds_per_iteration": round(rend["wall_seconds"] / iters, 3) if rend.get("wall_seconds") and iters else None},
        "dataset": {"demo_manifest_sha256": runner.sha256_file(os.path.join(demo_dir, DEMO_MANIFEST)), "dataset_sha256": dm["dataset_sha256"],
                    "trainA": [i for i in dm["items"] if i["role"].startswith("trainA")],
                    "trainB": [i for i in dm["items"] if i["role"].startswith("trainB")]},
        "iterations_logged": iters, "loss_records": records, "losses_finite": finite, "checkpoints": ckpts,
        "has_latest_generators": has_g, "stderr_tail": stderr_text[-2000:], "limitations": dm["limitations"], **DEMO_POLICY,
    }


def cmd_finalize(args: argparse.Namespace) -> int:
    demo, tdir = runner.assert_poc_run_dir(args.demo_dir), runner.assert_poc_run_dir(args.train_dir)
    read = lambda p: open(p, encoding="utf-8", errors="replace").read() if p and os.path.isfile(p) else ""  # noqa: E731
    m = build_train_manifest(demo_dir=demo, train_dir=tdir, kind=args.kind, command=runner._read_json(args.command_file),
                             seed=args.seed, repo_commit=args.repo_commit, start=args.start, end=args.end,
                             elapsed_s=args.elapsed, stdout_text=read(args.stdout), stderr_text=read(args.stderr))
    _write_json(os.path.join(tdir, DEMO_TRAIN_MANIFEST), m)
    print(json.dumps({k: m[k] for k in ("execution_status", "iterations_logged", "losses_finite")} | {"timing": m["timing"],
                                                                                                    "checkpoints": len(m["checkpoints"])}))
    return 0


# ------------------------------------------------------------------ infer (sandbox interpreter)
def verify_demo_checkpoint(train_dir: str, generator: str) -> Dict[str, Any]:
    mp = os.path.join(train_dir, DEMO_TRAIN_MANIFEST)
    with open(mp, encoding="utf-8") as f:
        tm = json.load(f)
    if tm.get("execution_status") != runner.STATUS_COMPLETED or not tm.get("losses_finite") or tm.get("kind") != "DEMO_TRAIN":
        raise ValueError("demo training run is not a COMPLETED DEMO_TRAIN run with finite losses; refusing")
    rel = f"{EXPERIMENT_NAME}/latest_net_{generator}.pth"
    rec = next((c for c in tm["checkpoints"] if c["file"] == rel), None)
    path = os.path.join(train_dir, "checkpoints", EXPERIMENT_NAME, f"latest_net_{generator}.pth")
    if rec is None or runner.sha256_file(path) != rec["sha256"]:
        raise ValueError(f"{rel} missing or changed since training; refusing")
    return {"path": path, "relative": rel, "sha256": rec["sha256"], "size": rec["size"], "training_run_id": tm["run_id"],
            "training_manifest_sha256": runner.sha256_file(mp)}


def build_demo_meta(*, run_id: str, item: Dict[str, Any], direction: str, output_file: str, output_sha256: str,
                    checkpoint: Dict[str, Any], repo_commit: str, generated_at: str, seed: int, demo_dir: str) -> Dict[str, Any]:
    return {
        "run_id": run_id, "direction": direction, "generated_at": generated_at, "created_at": generated_at,
        "output_file": output_file, "output_sha256": output_sha256,
        "source_crop_id": item["crop_id"], "source_frame": item["source_frame"], "source_sha256": item["sha256"],
        "source_visual_group_id": item["visual_group_id"], "source_review_status": item["review_status"],
        "coarse_similarity_to_training_crop": item["coarse_similarity_to_training_crop"],
        "min_dhash_bits_to_training_crop": item["min_dhash_bits_to_training_crop"],
        "source_image": {"crop_id": item["crop_id"], "path": os.path.join(demo_dir, *item["file"].split("/")), "sha256": item["sha256"],
                         "original_source_frame": item["source_frame"], "original_source_frame_sha256": item["source_frame_sha256"]},
        "checkpoint": {"file": checkpoint["relative"], "sha256": checkpoint["sha256"], "size": checkpoint["size"]},
        "checkpoint_sha256": checkpoint["sha256"], "training_run_id": checkpoint["training_run_id"],
        "repository_commit": repo_commit, "cyclegan_repository_commit": repo_commit, "device": "CPU", "seed": seed,
        "yolo_label_created": False, "label_file": None,
        "claim": "DEMO_EXPERIMENT_ONLY style translation of a pilot candidate crop; not a validated defect and not production data",
        **DEMO_POLICY,
    }


CONTACT_SHEET = "contact_sheet.html"


def contact_sheet_html(rows: List[Dict[str, Any]], run_id: str) -> str:
    import html as h
    cards = []
    for r in rows:
        flag = " <b style='color:#b00'>[coarse similarity to a training crop]</b>" if r["coarse_similarity_to_training_crop"] else ""
        cards.append(f"<tr><td><img src='{h.escape(r['original_rel'])}' width='256'></td><td><img src='{h.escape(r['output_file'])}' width='256'></td>"
                     f"<td>{h.escape(r['direction'])}<br>{h.escape(r['source_crop_id'])}<br>input: {h.escape(r['source_review_status'])}{flag}</td></tr>")
    return ("<!doctype html><html><head><meta charset='utf-8'><title>CYCLEGAN POC - DEMO EXPERIMENT ONLY</title><style>body{font-family:sans-serif}"
            "h1{color:#b00}.wm{position:fixed;top:40%;left:5%;font-size:64px;color:rgba(200,0,0,.12);transform:rotate(-20deg);"
            "pointer-events:none}td{padding:4px;vertical-align:top}</style></head><body><div class='wm'>DEMO EXPERIMENT ONLY - NOT PRODUCTION VALIDATED</div>"
            f"<h1>CYCLEGAN POC - DEMO EXPERIMENT ONLY<br>NOT PRODUCTION VALIDATED</h1><p>Run {h.escape(run_id)}. All {len(rows)} outputs are shown in "
            "input order; none were selected or hidden. Synthetic, not training or evaluation eligible, no labels. Inputs are pilot candidate "
            "crops (PILOT_NOT_VERIFIED) from one turbine and one video. Not evidence of real erosion generation.</p>"
            "<table><tr><th>Original</th><th>CycleGAN output</th><th></th></tr>" + "".join(cards) + "</table></body></html>")


def cmd_infer(args: argparse.Namespace) -> int:
    import socket
    if os.environ.get("POC_BLOCK_NETWORK") != "1" or not getattr(socket, "__poc_network_guard__", False):
        print("STOP: network guard is not active", file=sys.stderr)
        return 3
    repo = os.path.abspath(args.repo)
    commit = infer.read_head_commit(repo)
    if commit != runner.PINNED_COMMIT:
        print(f"STOP: repository HEAD {commit} is not the pinned commit", file=sys.stderr)
        return 3
    demo, tdir = runner.assert_poc_run_dir(args.demo_dir), runner.assert_poc_run_dir(args.train_dir)
    out_root = runner.assert_poc_run_dir(os.path.join(args.out_parent, args.run_id))
    if os.path.exists(out_root):
        print(f"STOP: {out_root} already exists", file=sys.stderr)
        return 3
    with open(os.path.join(demo, DEMO_MANIFEST), encoding="utf-8") as f:
        dm = json.load(f)
    inputs = [i for i in dm["items"] if i["role"].startswith("inference_")]
    if not 0 < len(inputs) <= DEMO_MAX_OUTPUTS:
        print(f"STOP: {len(inputs)} inputs; the demo allows 1..{DEMO_MAX_OUTPUTS}", file=sys.stderr)
        return 3
    for i in inputs:
        if runner.sha256_file(os.path.join(demo, *i["file"].split("/"))) != i["sha256"]:
            print(f"STOP: {i['file']} does not match the demo manifest", file=sys.stderr)
            return 3
    ckpts = {g: verify_demo_checkpoint(tdir, g) for g in ("G_A", "G_B")}
    arch = infer.check_arch_opts(infer.parse_opt_text(open(os.path.join(tdir, "checkpoints", EXPERIMENT_NAME, "train_opt.txt"),
                                                           encoding="utf-8").read()))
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
    nets = {}
    for g, ck in ckpts.items():
        net = networks.define_G(arch["input_nc"], arch["output_nc"], arch["ngf"], arch["netG"], arch["norm"], arch["use_dropout"],
                                arch["init_type"], arch["init_gain"])
        sd = torch.load(ck["path"], map_location="cpu", weights_only=True)
        if hasattr(sd, "_metadata"):
            del sd._metadata
        for key in list(sd.keys()):
            infer._patch_instance_norm_state_dict(sd, net, key.split("."))
        net.load_state_dict(sd)
        net.eval()
        nets[g] = net
    transform = get_transform(SimpleNamespace(preprocess=arch["preprocess"], load_size=arch["crop_size"], crop_size=arch["crop_size"],
                                              no_flip=True))
    os.makedirs(os.path.join(out_root, "outputs"), exist_ok=True)
    _write_json(os.path.join(out_root, runner.MARKER), {"poc": True, "purpose": PURPOSE, "stage": STAGE,
                                                        "data_classification": runner.POLICY["data_classification"], "not_ground_truth": True,
                                                        "not_training_data": True, "not_evaluation_data": True})
    rows, t_all = [], time.perf_counter()
    for i in inputs:
        side = i["role"].split("_")[-1]
        g, suffix = ("G_A", "fakeB") if side == "A" else ("G_B", "fakeA")
        x = transform(Image.open(os.path.join(demo, *i["file"].split("/"))).convert("RGB")).unsqueeze(0)
        with torch.no_grad():
            y = nets[g](x)
        if not bool(torch.isfinite(y).all()):
            print(f"STOP: non-finite output for {i['crop_id']}", file=sys.stderr)
            return 3
        rel = f"outputs/{i['crop_id']}__cyclegan_demo_{suffix}.png"
        p = os.path.join(out_root, *rel.split("/"))
        Image.fromarray(tensor2im(y)).save(p, format="PNG")
        os.chmod(p, stat.S_IREAD)
        meta = build_demo_meta(run_id=args.run_id, item=i, direction=("G_A healthy->erosion style" if g == "G_A" else "G_B erosion->healthy style"),
                               output_file=rel, output_sha256=runner.sha256_file(p), checkpoint=ckpts[g], repo_commit=commit,
                               generated_at=runner.utc_now(), seed=args.seed, demo_dir=demo)
        meta["output_shape"] = list(y.shape)
        _write_json(os.path.join(out_root, "meta", os.path.splitext(os.path.basename(rel))[0] + ".json"), meta)
        rows.append(dict(meta, original_rel=os.path.relpath(os.path.join(demo, *i["file"].split("/")), out_root).replace("\\", "/")))
        print(f"OUTPUT {rel} {g} sha256={meta['output_sha256']}", flush=True)
    manifest = {
        "schema": 1, "stage": STAGE, "run_id": args.run_id, "created_at": runner.utc_now(), "demo_run_id": dm["run_id"],
        "training_run_id": ckpts["G_A"]["training_run_id"],
        "checkpoints": {g: {"file": c["relative"], "sha256": c["sha256"]} for g, c in ckpts.items()},
        "repository": {"commit": commit, "matches_pinned_commit": True}, "architecture_options_from_training": arch,
        "device": "CPU", "seed": args.seed, "runtime_seconds_total": round(time.perf_counter() - t_all, 3),
        "output_count": len(rows), "max_outputs_allowed": DEMO_MAX_OUTPUTS,
        "counts_by_direction": {"G_A": sum(1 for r in rows if r["direction"].startswith("G_A")),
                                "G_B": sum(1 for r in rows if r["direction"].startswith("G_B"))},
        "outputs": [{"file": r["output_file"], "sha256": r["output_sha256"], "source_sha256": r["source_sha256"],
                     "direction": r["direction"], "source_crop_id": r["source_crop_id"]} for r in rows],
        "flagged_similar_inputs": [r["source_crop_id"] for r in rows if r["coarse_similarity_to_training_crop"]],
        "selection": "all planned held-out inputs, in manifest order; no best-image selection",
        "environment": {"python": platform.python_version(), "packages": runner.package_versions(), "network_guard": True},
        "yolo_label_created": False, "limitations": dm["limitations"], "contact_sheet": CONTACT_SHEET, **DEMO_POLICY,
    }
    _write_json(os.path.join(out_root, DEMO_INFER_MANIFEST), manifest)
    with open(os.path.join(out_root, CONTACT_SHEET), "x", encoding="utf-8") as f:
        f.write(contact_sheet_html(rows, args.run_id))
    os.chmod(os.path.join(out_root, CONTACT_SHEET), stat.S_IREAD)
    print(json.dumps({"manifest": os.path.join(out_root, DEMO_INFER_MANIFEST), "outputs": len(rows),
                      "by_direction": manifest["counts_by_direction"], "contact_sheet": os.path.join(out_root, CONTACT_SHEET)}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="cyclegan_demo", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-parent", required=True)
    p.add_argument("--set-id", default="cset_6ec0b49164e3")
    f = sub.add_parser("finalize-train")
    for o in ("--demo-dir", "--train-dir", "--command-file", "--repo-commit", "--start", "--end"):
        f.add_argument(o, required=True)
    f.add_argument("--kind", required=True, choices=["CALIBRATION", "DEMO_TRAIN"])
    f.add_argument("--stdout")
    f.add_argument("--stderr")
    f.add_argument("--seed", type=int, required=True)
    f.add_argument("--elapsed", type=float, required=True)
    i = sub.add_parser("infer")
    for o in ("--repo", "--demo-dir", "--train-dir", "--out-parent", "--run-id"):
        i.add_argument(o, required=True)
    i.add_argument("--seed", type=int, required=True)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return {"prepare": cmd_prepare, "finalize-train": cmd_finalize, "infer": cmd_infer}[a.cmd](a)
    except ValueError as e:
        print(f"STOP: {e}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
