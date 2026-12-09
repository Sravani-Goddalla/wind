"""A/B POC Phase 2 (POC_DEMO_NOT_PRODUCTION): tiles + datasets from the FROZEN definitions, controlled YOLO training of
Model A (REAL_ONLY) and Model B (REAL_PLUS_GAN), and one evaluator for both on the frozen REAL evaluation tiles.

Guarantees (each is checked, not assumed):
- inputs are only the frozen definitions (split_frozen.json, ab_datasets_frozen.json, params_proposed.json; hashes re-verified);
- originals and CycleGAN outputs are only READ (SHA-256 verified before use);
- the production checkpoint is copied into the experiment root (SHA-256 verified) and only the copy is given to the trainer;
- every output lives under the A/B root and is marked POC_DEMO_NOT_PRODUCTION / CANDIDATE_NOT_PROMOTED;
- no registry, active.json, ground truth, audit log or results log is touched;
- Model A and Model B receive the identical parameter dict; the only difference is the training list (B = A + 7 GAN copies);
- evaluation tiles are never given to the trainer, and no synthetic image is in evaluation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from . import ab_poc as ab
from . import ab_poc_qc as qc

ORIGINALS_DIR = os.environ.get("AB_POC_ORIGINALS", r"C:\Users\sravani.goddalla\Downloads\Images\Images\BN_10592")
BASE_SHA = "c9337dbfa5f229f51f2a81689681428113a78de930bd084a7968db43cf488a47"
BASE_VERSION = "anomaly-c9337dbfa5f2"
MIN_PART_PX = ab.MIN_BOX_PX_REAL        # a clipped part of a human box is kept in a tile when both sides are >= 12 px
NEG_PER_FRAME, NEG_MIN_STD = 2, 15.0
MARKERS = ["POC_DEMO_NOT_PRODUCTION", "CANDIDATE_NOT_PROMOTED"]
CONF_OP, CONF_MAP, NMS_IOU, MATCH_IOU = 0.25, 0.001, 0.7, 0.5
DECISION_RULE = {"label": ["POC_DEMO_DECISION_RULE", "NOT_PRODUCTION_THRESHOLD"],
                 "GAN_BENEFIT_INDICATED_if_all": ["overall precision B > A", "erosion F1 B > A", "erosion AP50 B > A",
                                                  "mAP50 B > A", "mAP50-95 B > A", "recall B >= recall A - 1/N_gt (stable = at most one fewer TP)",
                                                  "false positives NOT materially worse"],
                 "false_positives_materially_worse_if_any": ["relative increase > 10% (an increase from 0 counts as > 10%)",
                                                              "more than 2 additional false positives"],
                 "mean_confidence": "reported, never used for the verdict", "otherwise": "NO_CLEAR_GAN_BENEFIT"}


# ----------------------------------------------------------------- helpers
def _sha_text(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _frozen(root: str) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    sp, dp, pp = (os.path.join(root, f) for f in ("split_frozen.json", "ab_datasets_frozen.json", "params_proposed.json"))
    for p in (sp, dp):
        if not os.path.isfile(p):
            raise ab.AbPocError([f"{os.path.basename(p)} missing: the experiment is not frozen"], "NOT_FROZEN")
    split, ds, params = ab._rj(sp), ab._rj(dp), ab._rj(pp)
    prob = []
    if ds["split_frozen_sha256"] != ab.sha256_file(sp):
        prob.append("split_frozen.json changed after the dataset freeze")
    if ds["params_proposed_sha256"] != ab.sha256_file(pp):
        prob += _check_adjustment(root, ds["params_proposed_sha256"], ab.sha256_file(pp), params)
    if not all(ds["checks"].values()):
        prob.append("frozen dataset checks are not all true")
    if params["base_model"]["weights_sha256"] != BASE_SHA:
        prob.append("params do not start from the expected production weights")
    if prob:
        raise ab.AbPocError(prob, "FROZEN_DEFINITION_MISMATCH")
    return split, ds, params


ADJ_FILE = "params_runtime_adjustment.json"
ALLOWED_ADJUSTMENT = ("training_common", "epochs")


def _diff(a: Any, b: Any, path: Tuple[str, ...] = ()) -> List[Tuple[str, ...]]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            out += _diff(a.get(k), b.get(k), path + (k,))
        return out
    return [] if a == b else [path]


def record_runtime_adjustment(root: str, epochs: int, reason: str) -> Dict[str, Any]:
    """POC_RUNTIME_ADJUSTMENT: change ONLY training_common.epochs (for both arms), write-once, with the old file kept."""
    pp, adj = os.path.join(root, "params_proposed.json"), os.path.join(root, ADJ_FILE)
    if os.path.exists(adj):
        raise ab.AbPocError(["a runtime adjustment is already recorded"])
    if any(os.path.exists(os.path.join(root, f"model_{a}")) for a in "AB"):
        raise ab.AbPocError(["a model run already exists: parameters can no longer change"])
    old_sha = ab.sha256_file(pp)
    p = ab._rj(pp)
    before = p["training_common"]["epochs"]
    bk = os.path.join(root, "params_proposed.before_runtime_adjustment.json")
    shutil.copy2(pp, bk)
    p["training_common"]["epochs"] = int(epochs)
    p["runtime_adjustment"] = {"label": "POC_RUNTIME_ADJUSTMENT", "file": ADJ_FILE}
    with open(pp, "w", encoding="utf-8", newline="\n") as f:
        f.write(ab._json(p))
    rec = {"schema": 1, "label": "POC_RUNTIME_ADJUSTMENT", "recorded_at": ab._now(), "applies_to": ["model_A", "model_B"],
           "changed": {"training_common.epochs": {"from": before, "to": int(epochs)}}, "reason": reason,
           "params_sha256_before": old_sha, "params_sha256_after": ab.sha256_file(pp), "backup": os.path.basename(bk),
           "everything_else_unchanged": True, **ab.FIXED_POLICY}
    ab._write_new(adj, ab._json(rec))
    ab._lock(adj)
    return rec


def _check_adjustment(root: str, frozen_sha: str, now_sha: str, params: Dict[str, Any]) -> List[str]:
    adj = os.path.join(root, ADJ_FILE)
    if not os.path.isfile(adj):
        return ["params_proposed.json changed after the dataset freeze (no recorded POC_RUNTIME_ADJUSTMENT)"]
    a = ab._rj(adj)
    bk = os.path.join(root, a["backup"])
    if a["params_sha256_before"] != frozen_sha or a["params_sha256_after"] != now_sha or ab.sha256_file(bk) != frozen_sha:
        return ["params do not match the recorded POC_RUNTIME_ADJUSTMENT"]
    d = [x for x in _diff(ab._rj(bk), params) if x[0] != "runtime_adjustment"]
    if d != [ALLOWED_ADJUSTMENT]:
        return [f"the runtime adjustment changed more than training_common.epochs: {d}"]
    return []


def train_kwargs(params: Dict[str, Any]) -> Dict[str, Any]:
    """The ONE parameter dict used for both arms (only data/project/name/epochs-for-calibration differ)."""
    c, aug = params["training_common"], params["online_augmentation"]["params"]
    kw = {"imgsz": c["imgsz"], "epochs": c["epochs"], "batch": c["batch"], "device": c["device"], "workers": c["workers"],
          "optimizer": c["optimizer"], "lr0": c["lr0"], "lrf": c["lrf"], "momentum": c["momentum"], "weight_decay": c["weight_decay"],
          "warmup_epochs": c["warmup_epochs"], "cos_lr": c["cos_lr"], "freeze": c["freeze_backbone_layers"], "patience": c["patience"],
          "amp": c["amp"], "val": c["val"], "seed": c["seed"], "deterministic": c["deterministic"],
          "close_mosaic": 0, "rect": False, "cache": False, "single_cls": False, "plots": False, "save_period": -1,
          "pretrained": True, "fraction": 1.0, "exist_ok": False, "verbose": True}
    kw.update({k: float(v) for k, v in aug.items()})
    kw.update({"bgr": 0.0, "cutmix": 0.0})
    return kw


def file_hashes(paths: Sequence[str]) -> List[Tuple[str, str, str]]:
    out = []
    for p in paths:
        lp = label_path(p)
        out.append((os.path.basename(p), ab.sha256_file(p), ab.sha256_file(lp)))
    return sorted(out)


def label_path(img: str) -> str:
    d, f = os.path.split(img)
    return os.path.join(os.path.dirname(d), "labels", os.path.splitext(f)[0] + ".txt")


def dataset_hash(paths: Sequence[str]) -> str:
    return _sha_text("\n".join(f"{n}:{a}:{b}" for n, a, b in file_hashes(paths)))


# ----------------------------------------------------------------- tiling
def tile_parts(boxes: Sequence[Dict[str, Any]], class_ids: Dict[str, int], t: Dict[str, Any], size: int = ab.TILE) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Clip every human box to the tile's real content; keep the part when both sides are >= MIN_PART_PX."""
    lines, dropped = [], []
    for i, b in enumerate(boxes):
        ix1, iy1 = max(b["x1"], t["x0"]), max(b["y1"], t["y0"])
        ix2, iy2 = min(b["x2"], t["x0"] + t["content_w"]), min(b["y2"], t["y0"] + t["content_h"])
        iw, ih = ix2 - ix1, iy2 - iy1
        if iw <= 0 or ih <= 0:
            continue
        if iw < MIN_PART_PX or ih < MIN_PART_PX:
            dropped.append({"box_index": i, "tile": t["key"], "part_px": [round(iw, 1), round(ih, 1)], "reason": "CLIPPED_PART_BELOW_12_PX"})
            continue
        cx, cy = ((ix1 + ix2) / 2 - t["x0"]) / size, ((iy1 + iy2) / 2 - t["y0"]) / size
        lines.append(f"{class_ids[b['class']]} {cx:.6f} {cy:.6f} {iw / size:.6f} {ih / size:.6f}")
    return lines, dropped


def crop_tile(img: np.ndarray, t: Dict[str, Any], size: int = ab.TILE) -> np.ndarray:
    """Application slicing: top-left aligned crop, zero (black) padding for partial tiles (advanced_combined_inference.py)."""
    out = np.zeros((size, size, 3), dtype=np.uint8)
    out[:t["content_h"], :t["content_w"]] = img[t["y0"]:t["y0"] + t["content_h"], t["x0"]:t["x0"] + t["content_w"]]
    return out


def build(root: str, originals_dir: str = ORIGINALS_DIR) -> Dict[str, Any]:
    split, ds, params = _frozen(root)
    tdir = os.path.join(root, "tiles")
    if os.path.exists(tdir):
        raise ab.AbPocError(["tiles/ already exists (write-once)"])
    names = list(ab.load_manifest(root)["class_names"])
    cid = ab.class_ids(names)
    grid = [t for t in ab.tile_grid() if t["eligible"]]
    rep: Dict[str, Any] = {"train": [], "eval": [], "dropped_parts": [], "boxes_outside_eligible_tiles": []}
    lists: Dict[str, List[str]] = {"train": [], "eval": []}
    for part, key in (("train", "training"), ("eval", "evaluation")):
        for f in split[key]:
            src = os.path.join(originals_dir, f["frame"])
            if ab.sha256_file(src) != f["sha256"]:
                raise ab.AbPocError([f"{f['frame']}: original frame missing or changed"], "ORIGINAL_CHANGED")
            stem = os.path.splitext(f["frame"])[0]
            meta = ab._rj(os.path.join(root, "real_labels", "frames", part, stem + ".json"))
            boxes = meta["boxes_px"]
            with Image.open(src) as im:
                arr = np.asarray(im.convert("RGB"))
            if arr.shape[:2] != (ab.FRAME_H, ab.FRAME_W):
                raise ab.AbPocError([f"{f['frame']}: unexpected size {arr.shape}"])
            per_tile = {}
            covered = set()
            for t in grid:
                lines, dropped = tile_parts(boxes, cid, t)
                rep["dropped_parts"] += [dict(d, frame=f["frame"]) for d in dropped]
                gray = arr[t["y0"]:t["y0"] + t["content_h"], t["x0"]:t["x0"] + t["content_w"]].mean(axis=2)
                per_tile[t["key"]] = (t, lines, float(gray.std()))
                for i, b in enumerate(boxes):
                    if min(b["x2"], t["x0"] + t["content_w"]) - max(b["x1"], t["x0"]) >= MIN_PART_PX and \
                       min(b["y2"], t["y0"] + t["content_h"]) - max(b["y1"], t["y0"]) >= MIN_PART_PX:
                        covered.add(i)
            rep["boxes_outside_eligible_tiles"] += [{"frame": f["frame"], "box_index": i} for i in range(len(boxes)) if i not in covered]
            if part == "train":
                pos = [k for k, (_, l, _) in per_tile.items() if l]
                negs = sorted((k for k, (_, l, s) in per_tile.items() if not l and s >= NEG_MIN_STD),
                              key=lambda k: _sha_text(f"{f['sha256']}|{k}"))[:NEG_PER_FRAME]
                chosen = sorted(pos + negs)
            else:
                chosen = sorted(per_tile)
            for k in chosen:
                t, lines, s = per_tile[k]
                ip = os.path.join(tdir, "real", part, "images", f"{stem}__{k}.png")
                lp = label_path(ip)
                os.makedirs(os.path.dirname(ip), exist_ok=True)
                os.makedirs(os.path.dirname(lp), exist_ok=True)
                Image.fromarray(crop_tile(arr, t)).save(ip)
                ab._write_new(lp, "".join(l + "\n" for l in lines))
                lists[part].append(ip)
                rep[part].append({"tile": os.path.basename(ip), "frame": f["frame"], "key": k, "boxes": len(lines), "negative": not lines,
                                  "grey_std": round(s, 2)})
    gan_paths = []
    for g in ds["dataset_B"]["gan_training"]:
        src = os.path.join(root, g["image"])
        if ab.sha256_file(src) != g["image_sha256"]:
            raise ab.AbPocError([f"{g['id']}: CycleGAN output missing or changed"], "GAN_OUTPUT_CHANGED")
        fm = ab._rj(os.path.join(root, qc.FINAL_DIR, g["id"] + ".json"))
        if ab.sha256_file(os.path.join(root, fm["label"])) != g["label_sha256"]:
            raise ab.AbPocError([f"{g['id']}: accepted label changed"], "GAN_LABEL_CHANGED")
        ip = os.path.join(tdir, "gan", "images", g["id"] + ".png")
        os.makedirs(os.path.dirname(ip), exist_ok=True)
        os.makedirs(os.path.dirname(label_path(ip)), exist_ok=True)
        ab.render_gan_copy(src, ip)
        place = ab.gan_copy_placement(fm["boxes_px_256"], cid[ab.EROSION])
        ab._write_new(label_path(ip), place["label_text"])
        gan_paths.append(ip)
    # datasets
    A, B = sorted(lists["train"]), sorted(lists["train"]) + sorted(gan_paths)
    ev = sorted(lists["eval"])
    out = {}
    for name, items in (("dataset_A_REAL_ONLY", A), ("dataset_B_REAL_PLUS_GAN", B)):
        d = os.path.join(root, name)
        os.makedirs(d, exist_ok=False)
        ab._write_new(os.path.join(d, "train.txt"), "".join(p + "\n" for p in items))
        ab._write_new(os.path.join(d, "data.yaml"), json.dumps({"train": os.path.join(d, "train.txt"), "val": os.path.join(d, "train.txt"),
                                                               "nc": len(names), "names": names}, indent=1) + "\n")
        out[name] = {"images": len(items), "dataset_sha256": dataset_hash(items), "files": file_hashes(items)}
    edir = os.path.join(root, "eval")
    os.makedirs(edir, exist_ok=False)
    ab._write_new(os.path.join(edir, "eval.txt"), "".join(p + "\n" for p in ev))
    ab._write_new(os.path.join(edir, "data_eval.yaml"), json.dumps({"train": os.path.join(edir, "eval.txt"), "val": os.path.join(edir, "eval.txt"),
                                                                     "nc": len(names), "names": names}, indent=1) + "\n")
    real_set = set(A)
    checks = {"A_equals_real_training_tiles": A == sorted(lists["train"]),
              "B_real_part_identical_to_A": B[:len(A)] == A,
              "B_minus_A_is_exactly_the_accepted_GAN_images": sorted(set(B) - real_set) == sorted(gan_paths) and len(gan_paths) == len(ds["dataset_B"]["gan_training"]),
              "no_evaluation_tile_in_training": not (set(ev) & set(B)),
              "no_GAN_image_in_evaluation": not any(os.sep + "gan" + os.sep in p for p in ev),
              "no_evaluation_frame_in_training": not ({r["frame"] for r in rep["eval"]} & {r["frame"] for r in rep["train"]})}
    gt_eval = sum(r["boxes"] for r in rep["eval"])
    man = {"schema": 1, "created_at": ab._now(), **ab.FIXED_POLICY, "markers": MARKERS[:1], "tile_rules": {
        "slicing": "application slicing: 1024 px tiles from the top-left, zero padding (advanced_combined_inference.py)",
        "eligible": "tiles with >= 50% real content (bottom 112 px row excluded): 8 per frame",
        "box_parts": f"every human box is clipped to each tile; a clipped part is kept when both sides are >= {MIN_PART_PX} px "
                     "(resolves the frozen text 'split boxes appear in both tiles'; identical for A, B and evaluation)",
        "training": f"all tiles with a box part + {NEG_PER_FRAME} negative tiles per frame (grey std >= {NEG_MIN_STD}, SHA-256 order)",
        "evaluation": "all 8 eligible tiles of every frozen evaluation frame",
        "gan": "256 px -> bicubic x2 -> centred on a 1024 grey canvas; boxes x' = 2x + 256"},
        "counts": {"real_training_tiles": len(A), "real_training_negative_tiles": sum(1 for r in rep["train"] if r["negative"]),
                   "real_training_box_parts": sum(r["boxes"] for r in rep["train"]), "gan_images": len(gan_paths),
                   "gan_boxes": sum(len(ab._rj(os.path.join(root, qc.FINAL_DIR, g['id'] + '.json'))["boxes_px_256"]) for g in ds["dataset_B"]["gan_training"]),
                   "evaluation_tiles": len(ev), "evaluation_box_parts": gt_eval,
                   "evaluation_frame_boxes": ds["totals"]["evaluation_erosion_boxes"]},
        "datasets": out, "evaluation": {"tiles": len(ev), "dataset_sha256": dataset_hash(ev)}, "checks": checks, "tiles": rep}
    if not all(checks.values()):
        raise ab.AbPocError([k for k, v in checks.items() if not v], "DATASET_BUILD_CHECK_FAILED")
    ab._write_new(os.path.join(root, "phase2_datasets.json"), ab._json(man))
    return {k: man[k] for k in ("counts", "checks")} | {"A_sha": out["dataset_A_REAL_ONLY"]["dataset_sha256"],
                                                         "B_sha": out["dataset_B_REAL_PLUS_GAN"]["dataset_sha256"]}


# ----------------------------------------------------------------- training
def base_copy(root: str, prod_weights: str) -> str:
    d = os.path.join(root, "base_weights")
    dst = os.path.join(d, "best_data_patch_v8s__COPY.pt")
    if ab.sha256_file(prod_weights) != BASE_SHA:
        raise ab.AbPocError(["production weights do not match the expected SHA-256"], "BASE_WEIGHTS_MISMATCH")
    if not os.path.exists(dst):
        os.makedirs(d, exist_ok=True)
        shutil.copy2(prod_weights, dst)
    if ab.sha256_file(dst) != BASE_SHA:
        raise ab.AbPocError(["experiment copy of the base weights has the wrong SHA-256"], "BASE_COPY_MISMATCH")
    return dst


class _Sampler(threading.Thread):
    def __init__(self, every: float = 5.0):
        super().__init__(daemon=True)
        self.every, self.stop, self.rss, self.cpu = every, threading.Event(), [], []

    def run(self):
        try:
            import psutil
            p = psutil.Process()
            p.cpu_percent(None)
            while not self.stop.wait(self.every):
                self.rss.append(p.memory_info().rss / 2 ** 30)
                self.cpu.append(p.cpu_percent(None) / (psutil.cpu_count() or 1))
        except Exception:      # monitoring is best-effort
            pass


def train(root: str, arm: str, prod_weights: str, epochs: Optional[int] = None, tag: Optional[str] = None) -> Dict[str, Any]:
    split, ds, params = _frozen(root)
    p2 = ab._rj(os.path.join(root, "phase2_datasets.json"))
    dname = {"A": "dataset_A_REAL_ONLY", "B": "dataset_B_REAL_PLUS_GAN"}[arm]
    items = [l.strip() for l in open(os.path.join(root, dname, "train.txt"), encoding="utf-8") if l.strip()]
    dsha = dataset_hash(items)
    if dsha != p2["datasets"][dname]["dataset_sha256"]:
        raise ab.AbPocError([f"{dname} changed since it was built"], "DATASET_CHANGED")
    out = os.path.join(root, tag or f"model_{arm}")
    if os.path.exists(out):
        raise ab.AbPocError([f"{os.path.relpath(out, root)} already exists (write-once)"])
    start = base_copy(root, prod_weights)
    kw = train_kwargs(params)
    if epochs is not None:
        kw["epochs"] = int(epochs)
    if arm == "B" and tag is None:      # B must use EXACTLY A's parameters and the same starting weights
        ra = os.path.join(root, "model_A", "run_record.json")
        if not os.path.isfile(ra):
            raise ab.AbPocError(["train Model A first"], "MODEL_A_MISSING")
        rec_a = ab._rj(ra)
        if rec_a["train_kwargs_sha256"] != _sha_text(json.dumps(kw, sort_keys=True)) or rec_a["started_from"]["sha256"] != BASE_SHA:
            raise ab.AbPocError(["Model B parameters or starting weights differ from Model A"], "ARMS_NOT_IDENTICAL")
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    os.makedirs(out)
    ab._write_new(os.path.join(out, "POC_DEMO_NOT_PRODUCTION__CANDIDATE_NOT_PROMOTED.txt"),
                  "Experiment-only candidate. Never registered, activated or promoted. Not production validated.\n")
    model = YOLO(start)
    threads = {}
    model.add_callback("on_train_start", lambda tr: threads.update(torch=torch.get_num_threads()))
    samp = _Sampler()
    samp.start()
    t0 = time.time()
    err = None
    try:
        model.train(data=os.path.join(root, dname, "data.yaml"), project=out, name="train", **kw)
    except Exception as e:      # recorded, then re-raised
        err = repr(e)
    wall = time.time() - t0
    samp.stop.set()
    rdir = os.path.join(out, "train")
    rows = list(csv.DictReader(open(os.path.join(rdir, "results.csv"), encoding="utf-8"))) if os.path.isfile(os.path.join(rdir, "results.csv")) else []
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    losses = [{k: float(r[k]) for k in r if "loss" in k} | {"epoch": int(float(r["epoch"])), "time": float(r.get("time") or 0)} for r in rows]
    finite = bool(losses) and all(math.isfinite(v) for r in losses for k, v in r.items() if "loss" in k)
    last = os.path.join(rdir, "weights", "last.pt")
    rec = {"schema": 1, "arm": arm, "dataset": dname, "tag": tag, "markers": MARKERS, **ab.FIXED_POLICY, "registered": False, "activated": False,
           "started_from": {"version_id": BASE_VERSION, "file": os.path.relpath(start, root), "sha256": ab.sha256_file(start),
                            "production_file_sha256_after": ab.sha256_file(prod_weights)},
           "dataset_sha256": dsha, "training_images": len(items), "params_proposed_sha256": ab.sha256_file(os.path.join(root, "params_proposed.json")),
           "train_kwargs": kw, "train_kwargs_sha256": _sha_text(json.dumps(kw, sort_keys=True)), "seed": kw["seed"],
           "torch_threads": threads.get("torch"), "wall_clock_s": round(wall, 1), "epochs_run": len(losses),
           "seconds_per_epoch_from_results": [round(t1 - t0_, 1) for t0_, t1 in zip([0.0] + [r["time"] for r in losses[:-1]], [r["time"] for r in losses])],
           "losses": losses, "losses_finite": finite, "final_losses": losses[-1] if losses else None,
           "best_losses": {k: min(r[k] for r in losses) for k in losses[0] if "loss" in k} if losses else None,
           "cpu_pct_mean": round(float(np.mean(samp.cpu)), 1) if samp.cpu else None, "rss_gb_peak": round(max(samp.rss), 2) if samp.rss else None,
           "checkpoint": os.path.relpath(last, root) if os.path.isfile(last) else None,
           "checkpoint_sha256": ab.sha256_file(last) if os.path.isfile(last) else None, "error": err, "finished_at": ab._now()}
    ab._write_new(os.path.join(out, "run_record.json"), ab._json(rec))
    if err:
        raise ab.AbPocError([err], "TRAINING_FAILED")
    return rec


# ----------------------------------------------------------------- evaluation (one implementation for both arms)
def _iou(a, b) -> float:
    ix, iy = max(0.0, min(a[2], b[2]) - max(a[0], b[0])), max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def read_gt(img: str, size: int = ab.TILE) -> List[Tuple[int, List[float]]]:
    out = []
    for line in open(label_path(img), encoding="utf-8"):
        if line.strip():
            c, cx, cy, w, h = line.split()
            cx, cy, w, h = (float(v) * size for v in (cx, cy, w, h))
            out.append((int(c), [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]))
    return out


def match(preds: Sequence[Dict[str, Any]], gts: Dict[str, List[Tuple[int, List[float]]]], iou_thr: float, cls: Optional[int] = None):
    """Greedy by confidence, class-aware: each prediction takes the unmatched same-class GT with the highest IoU >= iou_thr."""
    used = {k: [False] * len(v) for k, v in gts.items()}
    flags = []
    for p in sorted((p for p in preds if cls is None or p["cls"] == cls), key=lambda p: -p["conf"]):
        best, bj = iou_thr, -1
        for j, (gc_, gb) in enumerate(gts.get(p["tile"], [])):
            if gc_ != p["cls"] or used[p["tile"]][j]:
                continue
            v = _iou(p["box"], gb)
            if v >= best:
                best, bj = v, j
        if bj >= 0:
            used[p["tile"]][bj] = True
        flags.append((p["conf"], bj >= 0))
    return flags


def ap_101(flags: Sequence[Tuple[float, bool]], n_gt: int) -> float:
    if n_gt == 0:
        return float("nan")
    if not flags:
        return 0.0
    tp = np.cumsum([f for _, f in flags])
    fp = np.cumsum([not f for _, f in flags])
    rec, prec = tp / n_gt, tp / np.maximum(tp + fp, 1e-9)
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    return float(np.mean([prec[rec >= r].max() if (rec >= r).any() else 0.0 for r in np.linspace(0, 1, 101)]))


def metrics(preds: Sequence[Dict[str, Any]], gts: Dict[str, List[Tuple[int, List[float]]]], names: Sequence[str], n_tiles: int, n_frames: int) -> Dict[str, Any]:
    ero = names.index(ab.EROSION)
    n_gt = sum(len(v) for v in gts.values())
    gt_cls = sorted({c for v in gts.values() for c, _ in v})
    op = [p for p in preds if p["conf"] >= CONF_OP]

    def at_op(cls=None):
        f = match(op, gts, MATCH_IOU, cls)
        tp = sum(1 for _, x in f if x)
        fp = len(f) - tp
        ng = n_gt if cls is None else sum(1 for v in gts.values() for c, _ in v if c == cls)
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / ng if ng else 0.0
        sel = [p["conf"] for p in op if cls is None or p["cls"] == cls]
        return {"tp": tp, "fp": fp, "fn": ng - tp, "n_gt": ng, "precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0,
                "mean_confidence": float(np.mean(sel)) if sel else None, "detections": len(sel)}

    def ap(cls, thr):
        ng = sum(1 for v in gts.values() for c, _ in v if c == cls)
        return ap_101(match(preds, gts, thr, cls), ng)
    thrs = [round(0.5 + 0.05 * i, 2) for i in range(10)]
    per_cls = {names[c]: {"ap50": ap(c, 0.5), "ap50_95": float(np.mean([ap(c, t) for t in thrs]))} for c in gt_cls}
    o = at_op()
    e = at_op(ero)
    fp_by_cls = {}
    for c in range(len(names)):
        f = match(op, gts, MATCH_IOU, c)
        fp_by_cls[names[c]] = sum(1 for _, x in f if not x)
    return {"overall": {**o, "map50": float(np.mean([v["ap50"] for v in per_cls.values()])),
                        "map50_95": float(np.mean([v["ap50_95"] for v in per_cls.values()])),
                        "fppi_per_tile": o["fp"] / n_tiles, "fppi_per_frame": o["fp"] / n_frames, "false_positives_by_class": fp_by_cls,
                        "map_classes": list(per_cls)},
            "erosion": {**e, "ap50": per_cls.get(ab.EROSION, {}).get("ap50"), "ap50_95": per_cls.get(ab.EROSION, {}).get("ap50_95")},
            "settings": {"conf_operating_point": CONF_OP, "conf_for_map": CONF_MAP, "nms_iou": NMS_IOU, "match_iou": MATCH_IOU,
                         "ap": "101-point interpolated, greedy class-aware matching", "tiles": n_tiles, "frames": n_frames, "gt_box_parts": n_gt}}


def predict(weights: str, imgs: Sequence[str]) -> List[Dict[str, Any]]:
    import torch
    from ultralytics import YOLO
    torch.set_num_threads(4)
    m = YOLO(weights)
    out = []
    for p in imgs:
        r = m.predict(p, conf=CONF_MAP, iou=NMS_IOU, imgsz=ab.TILE, max_det=300, device="cpu", augment=False, verbose=False)[0]
        for b, c, k in zip(r.boxes.xyxy.cpu().numpy().tolist(), r.boxes.conf.cpu().numpy().tolist(), r.boxes.cls.cpu().numpy().tolist()):
            out.append({"tile": os.path.basename(p), "cls": int(k), "conf": float(c), "box": [float(v) for v in b]})
    return out


def evaluate(root: str) -> Dict[str, Any]:
    split, ds, params = _frozen(root)
    names = list(ab.load_manifest(root)["class_names"])
    imgs = [l.strip() for l in open(os.path.join(root, "eval", "eval.txt"), encoding="utf-8") if l.strip()]
    p2 = ab._rj(os.path.join(root, "phase2_datasets.json"))
    if dataset_hash(imgs) != p2["evaluation"]["dataset_sha256"]:
        raise ab.AbPocError(["evaluation tiles changed"], "EVAL_CHANGED")
    gts = {os.path.basename(p): read_gt(p) for p in imgs}
    res = {}
    for arm in ("A", "B"):
        rr = ab._rj(os.path.join(root, f"model_{arm}", "run_record.json"))
        w = os.path.join(root, rr["checkpoint"])
        if ab.sha256_file(w) != rr["checkpoint_sha256"]:
            raise ab.AbPocError([f"model {arm} checkpoint changed"], "CHECKPOINT_CHANGED")
        pp = os.path.join(root, "eval", f"predictions_{arm}.json")
        if os.path.exists(pp):
            preds = ab._rj(pp)["predictions"]
        else:
            preds = predict(w, imgs)
            ab._write_new(pp, ab._json({"arm": arm, "checkpoint_sha256": rr["checkpoint_sha256"], "conf": CONF_MAP, "iou": NMS_IOU,
                                        "predictions": preds, "markers": ["POC_DEMO_METRICS_NOT_PRODUCTION"]}))
        res[arm] = metrics(preds, gts, names, len(imgs), len(split["evaluation"]))
        res[arm]["checkpoint_sha256"] = rr["checkpoint_sha256"]
    res["verdict"] = verdict(res["A"], res["B"])
    res["decision_rule"] = DECISION_RULE
    res["markers"] = ["POC_DEMO_METRICS_NOT_PRODUCTION", "POC_DEMO_NOT_PRODUCTION"]
    res["evaluation_dataset_sha256"] = p2["evaluation"]["dataset_sha256"]
    ab._write_new(os.path.join(root, "eval", "ab_comparison.json"), ab._json(res))
    return res


def verdict(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    oa, ob, ea, eb = a["overall"], b["overall"], a["erosion"], b["erosion"]
    d_fp = ob["fp"] - oa["fp"]
    rel = (d_fp / oa["fp"]) if oa["fp"] else (math.inf if d_fp > 0 else 0.0)
    fp_worse = rel > 0.10 or d_fp > 2
    conds = {"precision_up": ob["precision"] > oa["precision"],
             "erosion_f1_up": eb["f1"] > ea["f1"], "erosion_ap50_up": (eb["ap50"] or 0) > (ea["ap50"] or 0),
             "map50_up": ob["map50"] > oa["map50"], "map50_95_up": ob["map50_95"] > oa["map50_95"],
             "recall_stable_or_up": ob["recall"] >= oa["recall"] - 1.0 / max(oa["n_gt"], 1),
             "false_positives_not_materially_worse": not fp_worse}
    return {"result": "GAN_BENEFIT_INDICATED" if all(conds.values()) else "NO_CLEAR_GAN_BENEFIT", "conditions": conds,
            "fp_change": d_fp, "fp_relative_change": None if rel == math.inf else rel, "fp_materially_worse": fp_worse,
            "rule": DECISION_RULE["label"], "mean_confidence_used": False}


def main(argv: Optional[List[str]] = None) -> int:
    ap_ = argparse.ArgumentParser(prog="python -m gan.poc.ab_train")
    ap_.add_argument("--root", default=None)
    ap_.add_argument("--weights", default=os.path.join(ab.HERE, "best_data_patch_v8s.pt"))
    sub = ap_.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build")
    c = sub.add_parser("calibrate")
    c.add_argument("--arm", default="A")
    t = sub.add_parser("train")
    t.add_argument("--arm", required=True, choices=["A", "B"])
    sub.add_parser("evaluate")
    j = sub.add_parser("adjust-epochs")
    j.add_argument("epochs", type=int)
    j.add_argument("--reason", required=True)
    a = ap_.parse_args(argv)
    root = os.path.abspath(a.root or ab.latest_root())
    try:
        if a.cmd == "build":
            r = build(root)
        elif a.cmd == "calibrate":
            r = train(root, a.arm, a.weights, epochs=1, tag=f"calibration_{a.arm}_1epoch")
        elif a.cmd == "train":
            r = train(root, a.arm, a.weights)
        elif a.cmd == "adjust-epochs":
            r = record_runtime_adjustment(root, a.epochs, a.reason)
        else:
            r = evaluate(root)
        print(json.dumps(r, indent=1, default=str)[:20000])
        return 0
    except ab.AbPocError as e:
        print(json.dumps({"error": e.code, "problems": e.problems}, indent=1), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
