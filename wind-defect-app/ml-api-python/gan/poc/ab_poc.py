"""Controlled GAN-impact POC (REAL_ONLY vs REAL_PLUS_GAN): PHASE 1 preparation. POC_DEMO_NOT_PRODUCTION.

Everything lives under gan_data/yolo_ab_poc_<id>/ (classified AB_POC_EXPERIMENT_DATA: never real data, ground truth,
hold-out or production training data). Nothing here trains or runs a model.

Human-only labels
  * GAN images: a named human accepts or rejects each of the 13 Healthy->Erosion outputs (COPIES), then draws the boxes.
  * Real frames: a named human draws every box. Model suggestions and the 79 model-generated YOLO files are never read.
  Every box becomes a YOLO line that must PASS the US-GAN-03 validator (gan.synthetic_labels.validate_yolo_text).
  Labels are marked POC_HUMAN_LABEL / POC_HUMAN_REVIEWED + POC_DEMO_NOT_PRODUCTION / POC_DEMO_NOT_GROUND_TRUTH and never become
  authoritative or production-usable. The original CycleGAN outputs, their eligibility and provenance are not touched.

Commands (python -m gan.poc.ab_poc ...)
  init                    build the whole Phase-1 package (read-only on every source file)
  import-gan-review F     store the human review of the 13 outputs (write-once)
  build-gan-boxes         box-drawing page for the USE_FOR_AB_POC outputs only
  import-gan-boxes F      validate boxes -> YOLO labels (write-once)
  import-real F           store real-frame annotations (write-once records)
  precheck-eval           erosion sufficiency of the evaluation partition alone (STOP early if INSUFFICIENT)
  freeze                  sufficiency + leakage re-check, then lock split_frozen.json
  status                  read-only progress report
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html as _html
import json
import math
import os
import re
import shutil
import stat
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import gan_curation as gc

from .. import synthetic_labels as sl
from .. import yolo_retrain as yr

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPERIMENT = "AB_POC_REAL_ONLY_VS_REAL_PLUS_GAN"
PURPOSE = "POC_DEMO_NOT_PRODUCTION"
FIXED_POLICY = {"experiment": EXPERIMENT, "purpose": PURPOSE, "production_validated": False, "production_use_allowed": False,
                "authoritative": False, "ground_truth": False, "synthetic_in_evaluation": False}
EROSION = "erosion"
GAN_DECISIONS = ("USE_FOR_AB_POC", "REJECT_ARTIFACT", "REJECT_COLLAPSE", "REJECT_CONTENT_LOSS", "REJECT_UNCLEAR")
GAN_REJECTIONS = GAN_DECISIONS[1:]
INSUFFICIENT_EROSION = "INSUFFICIENT_EROSION_FOR_AB_COMPARISON"
FRAME_W, FRAME_H, TILE = 3840, 2160, 1024
MIN_CONTENT_FRAC = 0.5          # a 1024 tile is used only when >= 50% of it is real image (bottom row is 11%)
GAP_S = 5.0                     # required time separation train<->eval, eval<->GAN source, eval<->CycleGAN erosion frames
GROUP_GAP_S = 3.0               # selected frames closer than this share a temporal group
PREVIEW_W = 2560                # annotation preview width (boxes are stored in FULL-resolution pixels)
REAL_STATUSES = ("HAS_LABELS", "NO_DEFECT_VISIBLE", "UNUSABLE")
GAN_BOX_STATUSES = ("HAS_LABELS", "NO_USABLE_BOX")
MIN_BOX_PX_REAL, MIN_BOX_PX_GAN = 12, 4
GAN_UPSCALE, GAN_CANVAS, GAN_PAD = 2, 1024, (114, 114, 114)
DEFAULT_SUFFICIENCY = {"train_frames_with_erosion": 6, "train_erosion_boxes": 10, "eval_frames_with_erosion": 3,
                       "eval_erosion_boxes": 5}
TARGETS = {"eval": 12, "eval_min": 10, "eval_reserve": 8, "train": 28, "train_min": 24, "train_max": 30, "train_reserve": 6}
ROLES_EROSION = ("trainB_erosion_candidate", "inference_B")
QC_GAN = {"large_area_frac": 0.20, "large_side_frac": 0.60, "unclear_note_pattern": "unclear|not clear|blur|cannot tell"}   # QC HEURISTICS: they flag, never accept or reject
QC_REAL = {"large_area_frac": 0.02, "large_side_frac": 0.30}
QC_REVIEW_REQUIRED, QC_CLEAR = "QC_REVIEW_REQUIRED", "QC_CLEAR"
FORBIDDEN = ("training_eligible", "evaluation_eligible", "production_validated", "production_use_allowed", "authoritative",
             "ground_truth", "label_source")


class AbPocError(ValueError):
    def __init__(self, problems: Sequence[str], code: Optional[str] = None):
        self.problems, self.code = list(problems), code
        super().__init__((code + ": " if code else "") + "; ".join(self.problems[:10]))


# ----------------------------------------------------------------- small helpers
def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _rj(path: str) -> Any:
    with open(path, encoding="utf-8-sig") as f:
        return json.load(f)


def _json(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def _write_new(path: str, text: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _lock(path: str) -> None:
    os.chmod(path, stat.S_IREAD)


def frame_time_s(name: str) -> float:
    m = re.search(r"(\d+)h(\d+)m(\d+)s(\d+)", name)
    if not m:
        raise AbPocError([f"frame name {name!r} has no time stamp"])
    h, mi, s, ms = (int(x) for x in m.groups())
    return h * 3600 + mi * 60 + s + ms / 1000.0


def _named(name: Any) -> bool:
    n = str(name or "").strip()
    return len(n) >= 2 and any(c.isalpha() for c in n) and n.lower() not in sl.RESERVED_REVIEWERS


def _iso(ts: Any) -> bool:
    try:
        datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def _min_gap(t: float, ts: Sequence[float]) -> float:
    return min((abs(t - x) for x in ts), default=math.inf)


# ----------------------------------------------------------------- frame table, selection, leakage (pure)
def build_frame_table(frames: Sequence[Dict[str, Any]], crops: Dict[str, Dict[str, Any]], cg_roles: Dict[str, Sequence[str]],
                      gan_source_frames: Sequence[str]) -> List[Dict[str, Any]]:
    """One row per real frame. blade_prior = a candidate crop exists in the frame (a visibility prior ONLY, derived from the
    crop-review candidate set; it is never a label). pilot_erosion = crops a human pair marked erosion under the UNAPPROVED
    pilot guideline (used only to decide which frames to show first, never as a label)."""
    rows = []
    for f in sorted(frames, key=lambda x: x["t"]):
        c = crops.get(f["name"]) or {}
        roles = sorted(cg_roles.get(f["name"]) or [])
        rows.append({
            "name": f["name"], "t": round(float(f["t"]), 3), "sha256": f.get("sha256"), "width": f.get("width", FRAME_W),
            "height": f.get("height", FRAME_H), "crops": int(c.get("n", 0)), "verdicts": dict(c.get("verdicts") or {}),
            "blade_prior": int(c.get("n", 0)) > 0,
            "pilot_erosion": int((c.get("verdicts") or {}).get("erosion_blade_verified", 0)),
            "cg_roles": roles, "cg_exposed": bool(roles),
            "cg_erosion_exposed": any(r in ROLES_EROSION for r in roles),
            "gan_source": f["name"] in set(gan_source_frames)})
    return rows


def eval_exclusions(table: Sequence[Dict[str, Any]], gap_s: float = GAP_S) -> Dict[str, List[str]]:
    """Why a frame may NOT be an evaluation frame (empty list = eligible)."""
    gan_t = [r["t"] for r in table if r["gan_source"]]
    cg_t = [r["t"] for r in table if r["cg_erosion_exposed"]]
    out = {}
    for r in table:
        why = []
        if r["gan_source"]:
            why.append("GAN_SOURCE_FRAME")
        elif _min_gap(r["t"], gan_t) < gap_s:
            why.append("WITHIN_GAP_OF_GAN_SOURCE_FRAME")
        if r["cg_exposed"]:
            why.append("CYCLEGAN_TRAIN_OR_INFERENCE_CROP_FRAME")
        elif _min_gap(r["t"], cg_t) < gap_s:
            why.append("WITHIN_GAP_OF_CYCLEGAN_EROSION_FRAME")
        out[r["name"]] = why
    return out


def _rank(pool: Sequence[Dict[str, Any]], first) -> List[Dict[str, Any]]:
    """Priority frames first (by time), then farthest-point spreading so the rest are not adjacent frames."""
    order = sorted([r for r in pool if first(r)], key=lambda r: r["t"])
    rest = [r for r in pool if not first(r)]
    chosen = [r["t"] for r in order]
    while rest:
        best = max(rest, key=lambda r: (_min_gap(r["t"], chosen), -r["t"]))
        order.append(best)
        chosen.append(best["t"])
        rest.remove(best)
    return order


def propose_selection(table: Sequence[Dict[str, Any]], gap_s: float = GAP_S, targets: Optional[Dict[str, int]] = None
                      ) -> Dict[str, Any]:
    """Deterministic proposal (no randomness). Evaluation first (strict exposure rules), then training outside a gap_s buffer
    of every evaluation and reserve-evaluation frame (falling back to evaluation frames only, and saying so)."""
    tg = dict(TARGETS, **(targets or {}))
    excl = eval_exclusions(table, gap_s)
    pool = [r for r in table if not excl[r["name"]]]
    order = _rank(pool, lambda r: r["blade_prior"])
    ev = order[:tg["eval"]]
    ev_res = order[tg["eval"]: tg["eval"] + tg["eval_reserve"]]
    ev_t, ev_all_t = [r["t"] for r in ev], [r["t"] for r in ev + ev_res]
    notes = []

    def candidates(buffer_t):
        return [r for r in table if r["blade_prior"] and not r["gan_source"] and r["name"] not in {x["name"] for x in ev + ev_res}
                and _min_gap(r["t"], buffer_t) >= gap_s]
    cand = candidates(ev_all_t)
    if len(cand) < tg["train_min"]:
        cand = candidates(ev_t)
        notes.append("TRAIN_BUFFER_RELAXED_TO_EVAL_FRAMES_ONLY (reserve frames are not buffered; a promoted reserve must pass the "
                     "leakage check at freeze)")
    prio = sorted(cand, key=lambda r: (-(r["pilot_erosion"] > 0), r["t"]))
    chosen, used = [], None
    for spacing in (2.5, 2.0, 1.5, 1.0, 0.0):
        pick = []
        for r in prio:
            if len(pick) >= tg["train_max"]:
                break
            if _min_gap(r["t"], [x["t"] for x in pick]) >= spacing:
                pick.append(r)
        chosen, used = pick, spacing
        if len(pick) >= tg["train_min"]:
            break
    chosen = chosen[:tg["train"]] if len(chosen) > tg["train"] else chosen
    tr_names = {r["name"] for r in chosen}
    left = [r for r in prio if r["name"] not in tr_names]
    tr_res = _rank(left, lambda r: r["pilot_erosion"] > 0)[:tg["train_reserve"]]
    sel = {"eval": sorted(ev, key=lambda r: r["t"]), "eval_reserve": sorted(ev_res, key=lambda r: r["t"]),
           "train": sorted(chosen, key=lambda r: r["t"]), "train_reserve": sorted(tr_res, key=lambda r: r["t"])}
    groups = group_frames([r for k in sel for r in sel[k]], GROUP_GAP_S)
    return {"gap_s": gap_s, "targets": tg, "train_min_spacing_s_used": used, "notes": notes,
            "eval_exclusions": excl, "eval_pool_size": len(pool),
            "partitions": {k: [r["name"] for r in v] for k, v in sel.items()}, "groups": groups,
            "counts": {k: len(v) for k, v in sel.items()},
            "shortfalls": [f"{k}: {len(sel[k])} < {m}" for k, m in (("eval", tg["eval_min"]), ("train", tg["train_min"]))
                           if len(sel[k]) < m]}


def group_frames(rows: Sequence[Dict[str, Any]], gap: float = GROUP_GAP_S) -> Dict[str, str]:
    """Temporal groups of SELECTED frames: neighbours closer than `gap` seconds share a group."""
    out, gid, last = {}, 0, None
    for r in sorted(rows, key=lambda x: x["t"]):
        if last is None or r["t"] - last > gap:
            gid += 1
        out[r["name"]] = f"TG{gid:02d}"
        last = r["t"]
    return out


def leakage_report(table: Sequence[Dict[str, Any]], train: Sequence[str], ev: Sequence[str], gap_s: float = GAP_S,
                   synthetic_hashes: Sequence[str] = (), dhash_bits: Optional[Dict[Tuple[str, str], int]] = None,
                   near_dup_bits: int = 8) -> Dict[str, Any]:
    by = {r["name"]: r for r in table}
    tr, evs = [by[n] for n in train], [by[n] for n in ev]
    gan_t = [r["t"] for r in table if r["gan_source"]]
    cg_er_t = [r["t"] for r in table if r["cg_erosion_exposed"]]
    checks = []

    def add(cid, name, ok, detail, kind="HARD"):
        checks.append({"id": cid, "name": name, "status": "PASS" if ok else ("FAIL" if kind == "HARD" else "WARN"),
                       "kind": kind, "detail": detail})
    both = sorted(set(train) & set(ev))
    add("L1", "no frame in both train and evaluation", not both, {"overlap": both})
    shas = {}
    for r in tr + evs:
        if r.get("sha256"):
            shas.setdefault(r["sha256"], []).append(r["name"])
    dup = [v for v in shas.values() if len(v) > 1]
    add("L2", "no byte-identical frame across the two sets", not dup, {"duplicates": dup})
    mg = min((abs(a["t"] - b["t"]) for a in tr for b in evs), default=math.inf)
    add("L3", f"train<->evaluation time gap >= {gap_s} s", mg >= gap_s, {"min_gap_s": None if mg == math.inf else round(mg, 3)})
    add("L4", "no evaluation frame is a GAN source frame", not [r["name"] for r in evs if r["gan_source"]],
        {"offenders": [r["name"] for r in evs if r["gan_source"]]})
    g = min((_min_gap(r["t"], gan_t) for r in evs), default=math.inf)
    add("L5", f"evaluation frames >= {gap_s} s from every GAN source frame", g >= gap_s, {"min_gap_s": None if g == math.inf else round(g, 3)})
    cgx = [r["name"] for r in evs if r["cg_exposed"]]
    add("L6", "no evaluation frame supplied a CycleGAN training or inference crop", not cgx, {"offenders": cgx})
    c = min((_min_gap(r["t"], cg_er_t) for r in evs), default=math.inf)
    add("L7", f"evaluation frames >= {gap_s} s from every CycleGAN erosion-crop frame (the generator learned erosion from those)",
        c >= gap_s, {"min_gap_s": None if c == math.inf else round(c, 3)})
    add("L8", "no GAN source frame in the real training set (keeps the real portion independent of the GAN inputs)",
        not [r["name"] for r in tr if r["gan_source"]], {"offenders": [r["name"] for r in tr if r["gan_source"]]})
    syn = set(synthetic_hashes)
    sh = [r["name"] for r in tr + evs if r.get("sha256") in syn]
    add("L9", "no selected real frame is a known synthetic image (exact SHA-256)", not sh, {"offenders": sh})
    add("L10", "no GAN / synthetic image can be in the evaluation set (the evaluation set is built from original frames only)",
        True, {"evaluation_source": "original full-resolution frames"})
    if dhash_bits is not None:
        worst = min(dhash_bits.values(), default=None)
        pair = [k for k, v in dhash_bits.items() if v == worst][:1]
        add("L11", f"no near-duplicate pair across train/evaluation (dHash distance > {near_dup_bits} bits)",
            worst is None or worst > near_dup_bits, {"min_bits": worst, "closest_pair": pair}, kind="SOFT")
    add("L12", "model suggestions / the 79 model-generated YOLO files are not used", True,
        {"suggestions_read": False, "suggestion_label_files_read": False,
         "blade_prior": "derived from the existence of a crop-review candidate (placement used model blade hints); a visibility "
                        "prior for frame choice ONLY, never a label"})
    hard = [x for x in checks if x["kind"] == "HARD" and x["status"] == "FAIL"]
    return {"overall": "FAIL" if hard else "PASS", "gap_s": gap_s, "n_train": len(tr), "n_eval": len(evs), "checks": checks,
            "caveats": [
                "All frames come from ONE turbine and ONE 134.5 s clip: independence is temporal, not across turbines.",
                "The CycleGAN was trained on crops from frames between 4.0 s and 102.9 s: the generator has seen (unlabelled) "
                "content from the training half of the clip. Evaluation frames avoid every frame that supplied a crop.",
                "Neighbouring video frames are about 1.4 s apart and nearly identical; the 5 s rule is a proxy for independence."]}


# ----------------------------------------------------------------- QC of human boxes (flags only; nothing is blocked or accepted here)
def gan_box_qc(boxes: Sequence[Dict[str, Any]], notes: str = "", size: int = 256) -> Dict[str, Any]:
    """Flag unusually large boxes and notes that call the image unclear. A flagged label is imported but stays
    QC_REVIEW_REQUIRED: the retrain contract refuses it until a named human records ACCEPTED_BY_HUMAN."""
    large, flags = [], []
    for i, b in enumerate(boxes):
        w, h = b["x2"] - b["x1"], b["y2"] - b["y1"]
        if w * h / float(size * size) >= QC_GAN["large_area_frac"] or max(w, h) / float(size) >= QC_GAN["large_side_frac"]:
            large.append({"box_index": i, "area_fraction": round(w * h / float(size * size), 3), "width_fraction": round(w / size, 3),
                          "height_fraction": round(h / size, 3)})
    if large:
        flags.append("LARGE_BOX")
    if re.search(QC_GAN["unclear_note_pattern"], notes or "", re.I):
        flags.append("NOTE_SAYS_UNCLEAR")
    return {"status": QC_REVIEW_REQUIRED if flags else QC_CLEAR, "flags": flags, "large_boxes": large, "thresholds": dict(QC_GAN),
            "decision": None, "decided_by": None, "note": "heuristic flags only; a named human must record ACCEPTED_BY_HUMAN before training use"}


def real_frame_qc(boxes: Sequence[Dict[str, Any]], w: int, h: int) -> Dict[str, Any]:
    large = [i for i, b in enumerate(boxes) if (b["x2"] - b["x1"]) * (b["y2"] - b["y1"]) / float(w * h) >= QC_REAL["large_area_frac"]
             or (b["y2"] - b["y1"]) / float(h) >= QC_REAL["large_side_frac"] or (b["x2"] - b["x1"]) / float(w) >= QC_REAL["large_side_frac"]]
    return {"large_box_indices": large, "flags": ["LARGE_BOX"] if large else [], "n_boxes": len(boxes), "thresholds": dict(QC_REAL)}


# ----------------------------------------------------------------- tiles and box conversion (pure)
def tile_grid(w: int = FRAME_W, h: int = FRAME_H, size: int = TILE) -> List[Dict[str, Any]]:
    """The application slicing: size x size tiles from the top-left, last row/column padded. Tiles with less than
    MIN_CONTENT_FRAC real content are not used (documented deviation: the bottom 112 px strip is 11% content)."""
    cols, rows = -(-w // size), -(-h // size)
    out = []
    for r in range(rows):
        for c in range(cols):
            x0, y0 = c * size, r * size
            cw, ch = min(size, w - x0), min(size, h - y0)
            frac = cw * ch / float(size * size)
            out.append({"row": r, "col": c, "x0": x0, "y0": y0, "content_w": cw, "content_h": ch,
                        "content_frac": round(frac, 4), "eligible": frac >= MIN_CONTENT_FRAC, "key": f"r{r}c{c}"})
    return out


def boxes_to_tiles(boxes_px: Sequence[Dict[str, Any]], class_ids: Dict[str, int], w: int = FRAME_W, h: int = FRAME_H,
                   min_visible: float = 0.5, size: int = TILE) -> Dict[str, Any]:
    """Full-frame pixel boxes -> per-tile YOLO lines (normalised to the 1024 tile). A box is clipped to the tile's real content;
    it is kept in a tile only if >= min_visible of its area lies inside. Boxes in an ineligible tile are reported, not hidden."""
    tiles = {t["key"]: t for t in tile_grid(w, h, size)}
    lines: Dict[str, List[str]] = {k: [] for k, t in tiles.items() if t["eligible"]}
    dropped = []
    for i, b in enumerate(boxes_px):
        area = (b["x2"] - b["x1"]) * (b["y2"] - b["y1"])
        for key, t in tiles.items():
            ix1, iy1 = max(b["x1"], t["x0"]), max(b["y1"], t["y0"])
            ix2, iy2 = min(b["x2"], t["x0"] + t["content_w"]), min(b["y2"], t["y0"] + t["content_h"])
            iw, ih = ix2 - ix1, iy2 - iy1
            if iw <= 0 or ih <= 0:
                continue
            vis = iw * ih / area
            if not t["eligible"]:
                dropped.append({"box_index": i, "tile": key, "visible_fraction": round(vis, 4), "reason": "TILE_BELOW_MIN_CONTENT"})
                continue
            if vis < min_visible:
                dropped.append({"box_index": i, "tile": key, "visible_fraction": round(vis, 4), "reason": "BELOW_MIN_VISIBLE_FRACTION"})
                continue
            cx, cy = ((ix1 + ix2) / 2 - t["x0"]) / size, ((iy1 + iy2) / 2 - t["y0"]) / size
            lines[key].append(f"{class_ids[b['class']]} {cx:.6f} {cy:.6f} {iw / size:.6f} {ih / size:.6f}")
    return {"tiles": {k: v for k, v in lines.items() if v}, "dropped": dropped, "eligible_tiles": len(lines)}


def pixel_box_to_yolo(b: Dict[str, Any], w: int, h: int, class_id: int) -> str:
    cx, cy, bw, bh = (b["x1"] + b["x2"]) / 2 / w, (b["y1"] + b["y2"]) / 2 / h, (b["x2"] - b["x1"]) / w, (b["y2"] - b["y1"]) / h
    return f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n"


def gan_copy_placement(boxes256: Sequence[Dict[str, Any]], class_id: int) -> Dict[str, Any]:
    """Operation record + transformed label for the experiment-only training copy of a 256 px CycleGAN output.
    256 px -> x2 bicubic = 512 px (restores the NATIVE pixel scale of the 512 px source crop; it adds NO detail) -> centred on a
    1024 px uniform-grey canvas (no invented context). Boxes: x*2 + 256."""
    new = 256 * GAN_UPSCALE
    off = (GAN_CANVAS - new) // 2
    lines = []
    for b in boxes256:
        x1, y1, x2, y2 = (v * GAN_UPSCALE + off for v in (b["x1"], b["y1"], b["x2"], b["y2"]))
        lines.append(f"{class_id} {(x1 + x2) / 2 / GAN_CANVAS:.6f} {(y1 + y2) / 2 / GAN_CANVAS:.6f} "
                     f"{(x2 - x1) / GAN_CANVAS:.6f} {(y2 - y1) / GAN_CANVAS:.6f}")
    return {"label_text": "\n".join(lines) + "\n" if lines else "", "operations": [
        {"op": "RESIZE", "from": [256, 256], "to": [new, new], "method": "BICUBIC", "scale": GAN_UPSCALE,
         "note": "Upscaling does NOT create new image detail. It only restores the native pixel scale of the original 512 px "
                 "source crop so erosion box sizes match the real 1024 px tiles."},
        {"op": "PLACE", "canvas": [GAN_CANVAS, GAN_CANVAS], "offset_xy": [off, off], "pad_rgb": list(GAN_PAD),
         "note": "centred on a uniform grey canvas; no synthetic or borrowed context is added"},
        {"op": "BOX_TRANSFORM", "formula": "x' = 2*x + offset, y' = 2*y + offset, then normalised by 1024"}]}


def render_gan_copy(src_png: str, dst_png: str) -> Dict[str, Any]:
    """Experiment-only training copy (Phase 2). The 256 px original is only read."""
    with Image.open(src_png) as im:
        im = im.convert("RGB")
        if im.size != (256, 256):
            raise AbPocError([f"{src_png}: expected 256x256, got {im.size}"])
        big = im.resize((256 * GAN_UPSCALE,) * 2, Image.BICUBIC)
    canvas = Image.new("RGB", (GAN_CANVAS, GAN_CANVAS), GAN_PAD)
    off = (GAN_CANVAS - big.width) // 2
    canvas.paste(big, (off, off))
    os.makedirs(os.path.dirname(dst_png), exist_ok=True)
    canvas.save(dst_png)
    return {"dst": dst_png, "sha256": sha256_file(dst_png)}


# ----------------------------------------------------------------- HTML pages
CORE_JS = r"""/*CORE_START*/
function clamp(v,a,b){return Math.max(a,Math.min(b,v));}
function r2(v){return Math.round(v*100)/100;}
function normBox(x1,y1,x2,y2,W,H){var a=clamp(Math.min(x1,x2),0,W),b=clamp(Math.min(y1,y2),0,H),c=clamp(Math.max(x1,x2),0,W),d=clamp(Math.max(y1,y2),0,H);return {x1:r2(a),y1:r2(b),x2:r2(c),y2:r2(d)};}
function boxOk(b,minPx){return (b.x2-b.x1)>=minPx&&(b.y2-b.y1)>=minPx;}
function isReviewed(a){return !!a&&a.status!==null&&a.status!==undefined;}
function syncStatus(a){if(a.boxes.length>0){a.status='HAS_LABELS';}else if(a.status==='HAS_LABELS'){a.status=null;}}
function exportProblems(cfg,ann,reviewer){var p=[];var rv=(reviewer||'').trim();
 if(rv.length<2||!/[A-Za-z]/.test(rv)||cfg.reserved.indexOf(rv.toLowerCase())>=0){p.push('Enter your full name as reviewer.');}
 cfg.items.forEach(function(it){var a=ann[it.id];
  if(cfg.require_all&&!isReviewed(a)){p.push('Not reviewed: '+it.id);}
  if(a&&a.status==='HAS_LABELS'&&a.boxes.length===0){p.push('No boxes: '+it.id);}
  if(a&&a.status!=='HAS_LABELS'&&a.boxes.length>0){p.push('Boxes on an item not marked HAS_LABELS: '+it.id);}});
 return p;}
function buildExport(cfg,ann,reviewer,nowIso){
 var complete=cfg.items.every(function(it){return isReviewed(ann[it.id]);});
 return {schema:1,kind:cfg.kind,experiment_id:cfg.experiment_id,partition:cfg.partition,manifest_sha256:cfg.manifest_sha256,
  reviewer:(reviewer||'').trim(),exported_at:nowIso,complete:complete,
  items:cfg.items.filter(function(it){return isReviewed(ann[it.id]);}).map(function(it){var a=ann[it.id];
   return {id:it.id,status:a.status,boxes:a.boxes.map(function(b){return {class:b.cls,x1:b.x1,y1:b.y1,x2:b.x2,y2:b.y2};}),notes:(a.notes||'')};})};}
/*CORE_END*/"""

UI_JS = r"""
(function(){
var cv=document.getElementById('cv'),ctx=cv.getContext('2d'),img=new Image();
var ann={},cur=0,sel=-1,k=1,ox=0,oy=0,drag=null,pan=null,space=false,grid=false;
var KEY='abpoc:'+CFG.manifest_sha256+':'+CFG.kind+':'+CFG.partition;
CFG.items.forEach(function(it){ann[it.id]={status:null,boxes:[],notes:''};});
try{var s=JSON.parse(localStorage.getItem(KEY)||'null');if(s&&s.ann){CFG.items.forEach(function(it){if(s.ann[it.id]){ann[it.id]=s.ann[it.id];}});document.getElementById('reviewer').value=s.reviewer||'';}}catch(e){}
function save(){try{localStorage.setItem(KEY,JSON.stringify({ann:ann,reviewer:document.getElementById('reviewer').value}));}catch(e){}}
function fit(){var it=CFG.items[cur];k=Math.min(cv.width/it.w,cv.height/it.h);ox=(cv.width-it.w*k)/2;oy=(cv.height-it.h*k)/2;}
function load(i){cur=i;sel=-1;img=new Image();img.onload=function(){fit();draw();};img.src=CFG.items[cur].src;
 document.getElementById('notes').value=ann[CFG.items[cur].id].notes||'';info();list();draw();}
function info(){var it=CFG.items[cur],a=ann[it.id];document.getElementById('info').textContent=(cur+1)+' / '+CFG.items.length+'   '+it.label+(it.flag?'   ['+it.flag+']':'')+'   status: '+(a.status||'NOT REVIEWED')+'   boxes: '+a.boxes.length;}
function list(){var h='';CFG.items.forEach(function(it,i){var a=ann[it.id];var c=a.status==='HAS_LABELS'?'#2e7d32':(a.status?'#1565c0':'#9e9e9e');
 h+='<div class="li'+(i===cur?' cur':'')+'" data-i="'+i+'"><span style="color:'+c+'">&#9679;</span> '+it.label+(it.flag?' <i>('+it.flag+')</i>':'')+' <small>'+(a.status||'')+(a.boxes.length?' x'+a.boxes.length:'')+'</small></div>';});
 document.getElementById('list').innerHTML=h;}
function draw(){ctx.fillStyle='#222';ctx.fillRect(0,0,cv.width,cv.height);var it=CFG.items[cur];
 if(img.complete&&img.naturalWidth){ctx.imageSmoothingEnabled=!CFG.pixelated;ctx.drawImage(img,ox,oy,it.w*k,it.h*k);}
 if(grid&&CFG.tile){ctx.strokeStyle='rgba(255,255,255,.45)';ctx.lineWidth=1;for(var x=0;x<=it.w;x+=CFG.tile){ctx.beginPath();ctx.moveTo(ox+x*k,oy);ctx.lineTo(ox+x*k,oy+it.h*k);ctx.stroke();}
  for(var y=0;y<=it.h;y+=CFG.tile){ctx.beginPath();ctx.moveTo(ox,oy+y*k);ctx.lineTo(ox+it.w*k,oy+y*k);ctx.stroke();}}
 ann[it.id].boxes.forEach(function(b,i){ctx.strokeStyle=i===sel?'#ffea00':'#00e5ff';ctx.lineWidth=2;ctx.strokeRect(ox+b.x1*k,oy+b.y1*k,(b.x2-b.x1)*k,(b.y2-b.y1)*k);
  ctx.fillStyle=ctx.strokeStyle;ctx.font='13px sans-serif';ctx.fillText(b.cls+' #'+(i+1),ox+b.x1*k+2,oy+b.y1*k-3);});
 if(drag){ctx.strokeStyle='#ff4081';ctx.setLineDash([5,3]);ctx.strokeRect(drag.sx,drag.sy,drag.cx-drag.sx,drag.cy-drag.sy);ctx.setLineDash([]);}
 ctx.fillStyle='rgba(255,255,255,.8)';ctx.font='12px sans-serif';ctx.fillText('zoom '+(k*100).toFixed(0)+'%  |  wheel=zoom  Space+drag or right-drag=pan  drag=draw box  click box=select  Del=delete',8,cv.height-8);}
function pos(e){var r=cv.getBoundingClientRect();return {x:(e.clientX-r.left)*cv.width/r.width,y:(e.clientY-r.top)*cv.height/r.height};}
cv.addEventListener('contextmenu',function(e){e.preventDefault();});
cv.addEventListener('mousedown',function(e){var p=pos(e);if(e.button===2||e.button===1||space){pan={x:p.x,y:p.y,ox:ox,oy:oy};return;}
 if(e.button===0){drag={sx:p.x,sy:p.y,cx:p.x,cy:p.y};}});
cv.addEventListener('mousemove',function(e){var p=pos(e);if(pan){ox=pan.ox+p.x-pan.x;oy=pan.oy+p.y-pan.y;draw();return;}if(drag){drag.cx=p.x;drag.cy=p.y;draw();}});
window.addEventListener('mouseup',function(e){if(pan){pan=null;return;}if(!drag){return;}var it=CFG.items[cur],a=ann[it.id];
 var moved=Math.abs(drag.cx-drag.sx)+Math.abs(drag.cy-drag.sy);
 if(moved<5){var fx=(drag.sx-ox)/k,fy=(drag.sy-oy)/k;sel=-1;a.boxes.forEach(function(b,i){if(fx>=b.x1&&fx<=b.x2&&fy>=b.y1&&fy<=b.y2){sel=i;}});}
 else{var b=normBox((drag.sx-ox)/k,(drag.sy-oy)/k,(drag.cx-ox)/k,(drag.cy-oy)/k,it.w,it.h);
  if(boxOk(b,CFG.min_box_px)){b.cls=document.getElementById('cls').value;a.boxes.push(b);sel=a.boxes.length-1;syncStatus(a);}
  else{alert('Box too small (minimum '+CFG.min_box_px+' px in the original image). Zoom in and draw again.');}}
 drag=null;save();info();list();draw();});
cv.addEventListener('wheel',function(e){e.preventDefault();var p=pos(e);var nk=clamp(k*Math.pow(1.15,-e.deltaY/100),0.05,40);ox=p.x-(p.x-ox)*(nk/k);oy=p.y-(p.y-oy)*(nk/k);k=nk;draw();},{passive:false});
window.addEventListener('keydown',function(e){if(e.target&&(e.target.tagName==='TEXTAREA'||e.target.tagName==='INPUT')){return;}
 if(e.code==='Space'){space=true;e.preventDefault();}
 if((e.key==='Delete'||e.key==='Backspace')&&sel>=0){var a=ann[CFG.items[cur].id];a.boxes.splice(sel,1);sel=-1;syncStatus(a);save();info();list();draw();e.preventDefault();}
 if(e.key==='n'&&cur<CFG.items.length-1){load(cur+1);} if(e.key==='p'&&cur>0){load(cur-1);}});
window.addEventListener('keyup',function(e){if(e.code==='Space'){space=false;}});
document.getElementById('list').addEventListener('click',function(e){var d=e.target.closest('.li');if(d){load(parseInt(d.getAttribute('data-i'),10));}});
document.getElementById('prev').onclick=function(){if(cur>0){load(cur-1);}};
document.getElementById('next').onclick=function(){if(cur<CFG.items.length-1){load(cur+1);}};
document.getElementById('nextu').onclick=function(){for(var i=1;i<=CFG.items.length;i++){var j=(cur+i)%CFG.items.length;if(!isReviewed(ann[CFG.items[j].id])){load(j);return;}}alert('Every item has been reviewed.');};
document.getElementById('fit').onclick=function(){fit();draw();};
var gb=document.getElementById('grid');if(gb){gb.onclick=function(){grid=!grid;draw();};}
document.getElementById('clear').onclick=function(){var a=ann[CFG.items[cur].id];if(a.boxes.length&&!confirm('Delete all boxes of this item?')){return;}a.boxes=[];sel=-1;syncStatus(a);save();info();list();draw();};
function mark(st){var a=ann[CFG.items[cur].id];if(a.boxes.length){alert('Delete the boxes first: this item has '+a.boxes.length+' box(es).');return;}a.status=st;save();info();list();}
document.getElementById('nodef').onclick=function(){mark(CFG.none_status);};
var un=document.getElementById('unusable');if(un){un.onclick=function(){mark('UNUSABLE');};}
document.getElementById('notes').addEventListener('input',function(){ann[CFG.items[cur].id].notes=this.value;save();});
document.getElementById('reviewer').addEventListener('input',save);
document.getElementById('export').onclick=function(){var rv=document.getElementById('reviewer').value;var p=exportProblems(CFG,ann,rv);
 var box=document.getElementById('problems');if(p.length){box.textContent=p.join('\n');return;}box.textContent='';
 var now=new Date().toISOString();var out=buildExport(CFG,ann,rv,now);
 if(!out.complete&&!confirm('Not every item is reviewed. Export a PARTIAL file (complete=false)?')){return;}
 var blob=new Blob([JSON.stringify(out,null,2)],{type:'application/json'});var a=document.createElement('a');a.href=URL.createObjectURL(blob);
 a.download=CFG.export_prefix+'_'+now.replace(/[:.]/g,'-')+'.json';a.click();};
load(0);
})();
"""


def annotator_html(cfg: Dict[str, Any]) -> str:
    e = _html.escape
    classes = "".join(f"<option value='{e(c)}'{' selected' if c == cfg['default_class'] else ''}>{e(c)}</option>" for c in cfg["classes"])
    ban = "<br>".join(e(x) for x in cfg["banner"])
    cfg_json = json.dumps(cfg, ensure_ascii=False).replace("</", "<\\/")
    un = "<button id='unusable' title='No usable blade view, blurred or otherwise unfit: this frame will be replaced by a reserve frame'>Unusable frame</button>" \
        if cfg.get("allow_unusable") else ""
    gridb = "<button id='grid'>Tile grid (1024 px)</button>" if cfg.get("tile") else ""
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>" + e(cfg["title"]) + "</title><style>"
            "body{font-family:sans-serif;margin:8px}h1{color:#b00;font-size:20px;margin:4px 0}.wm{position:fixed;top:45%;left:20%;font-size:54px;"
            "color:rgba(200,0,0,.07);transform:rotate(-15deg);pointer-events:none}#main{display:flex;gap:8px}#list{width:300px;height:720px;overflow:auto;"
            "border:1px solid #bbb;font-size:13px}.li{padding:3px 6px;cursor:pointer;border-bottom:1px solid #eee}.li.cur{background:#e3f2fd}"
            "#cv{border:2px solid #0b2a4a;background:#222;width:1280px;height:720px}#info{font-weight:bold;margin:4px 0}"
            "button{margin:2px}#problems{color:#b00;white-space:pre-line}textarea{width:600px}</style></head><body>"
            f"<div class='wm'>{e(PURPOSE)}</div><h1>{ban}</h1><p>{e(cfg['help'])}</p>"
            "<div id='info'></div><div id='main'><div id='list'></div><canvas id='cv' width='1280' height='720'></canvas></div>"
            "<div><label>Class <select id='cls'>" + classes + "</select></label> <button id='prev'>&lt; Prev</button><button id='next'>Next &gt;</button>"
            "<button id='nextu'>Next unreviewed</button><button id='fit'>Fit</button>" + gridb + "<button id='clear'>Delete all boxes</button>"
            f"<button id='nodef'>{e(cfg['none_label'])}</button>" + un + "</div>"
            "<div><label>Notes for this item<br><textarea id='notes' rows='2'></textarea></label></div>"
            "<div><label>Reviewer (full name) <input id='reviewer' size='30'></label> <button id='export'>Export JSON</button></div>"
            "<div id='problems'></div><script>const CFG=" + cfg_json + ";\n" + CORE_JS + "\n" + UI_JS + "</script></body></html>")


def gan_review_html(manifest: Dict[str, Any]) -> str:
    e = _html.escape
    rows = []
    for n, it in enumerate(manifest["items"], 1):
        opts = "".join(f"<label><input type='radio' name='d_{e(it['output_id'])}' value='{d}'> {d}</label><br>" for d in GAN_DECISIONS)
        flags = ", ".join(it["attention_flags"]) or "none"
        sim = "<b style='color:#b00'>SIMILARITY WARNING (coarse similarity to a CycleGAN training crop)</b><br>" if it["similarity_warning"] else ""
        rows.append(
            f"<div class='item' data-id='{e(it['output_id'])}' data-crop='{e(it['source_crop_id'])}'><h3>#{n}  {e(it['source_crop_id'])}</h3>"
            f"<table><tr><th>Original (input crop)</th><th>CycleGAN output (256 px, shown 2x)</th></tr><tr>"
            f"<td><img src='{e(it['source_rel'])}' width='384' style='image-rendering:pixelated'></td>"
            f"<td><img src='{e(it['output_rel'])}' width='384' style='image-rendering:pixelated'></td></tr></table>"
            f"{sim}<small>Automated QC attention flags (assist only, not a realism score): {e(flags)}<br>output sha256 {e(it['output_sha256'])}</small>"
            f"<fieldset><legend>Decision (required)</legend>{opts}<label>Notes (required for every REJECT_*)<br>"
            f"<textarea rows='2' cols='70'></textarea></label></fieldset></div>")
    meta = {"experiment_id": manifest["experiment_id"], "manifest_sha256": manifest["manifest_sha256"],
            "rejections": list(GAN_REJECTIONS), "reserved": sorted(sl.RESERVED_REVIEWERS)}
    js = """const META=%s;
function exportReview(){var rv=document.getElementById('reviewer').value.trim(),p=[];
if(rv.length<2||!/[A-Za-z]/.test(rv)||META.reserved.indexOf(rv.toLowerCase())>=0){p.push('Enter your full name as reviewer.');}
var now=new Date().toISOString(),ds=[];
document.querySelectorAll('.item').forEach(function(el){var id=el.dataset.id,s=el.querySelector('input[type=radio]:checked'),n=el.querySelector('textarea').value.trim();
 if(!s){p.push('No decision for '+id);return;} if(META.rejections.indexOf(s.value)>=0&&!n){p.push('Notes required for '+s.value+' on '+id);}
 ds.push({reviewer:rv,reviewed_at:now,experiment_id:META.experiment_id,output_id:id,source_crop_id:el.dataset.crop,decision:s.value,notes:n});});
var box=document.getElementById('problems');if(p.length){box.textContent=p.join('\\n');return;}box.textContent='';
var out={schema:1,kind:'AB_POC_GAN_REVIEW',experiment_id:META.experiment_id,manifest_sha256:META.manifest_sha256,decisions:ds};
var a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'}));
a.download='ab_poc_gan_review_'+now.replace(/[:.]/g,'-')+'.json';a.click();}""" % json.dumps(meta)
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>A/B POC - review of 13 CycleGAN outputs</title><style>"
            "body{font-family:sans-serif;margin:16px}h1{color:#b00}.item{border:1px solid #bbb;padding:8px;margin:12px 0}"
            ".wm{position:fixed;top:40%;left:5%;font-size:56px;color:rgba(200,0,0,.08);transform:rotate(-20deg);pointer-events:none}"
            ".bar{position:sticky;top:0;background:#fff;padding:6px;border-bottom:2px solid #b00}#problems{color:#b00;white-space:pre-line}</style></head><body>"
            f"<div class='wm'>{PURPOSE}</div><h1>CYCLEGAN POC - DEMO EXPERIMENT ONLY<br>{PURPOSE} - NOT PRODUCTION VALIDATED</h1>"
            "<p>Review of the 13 <b>Healthy -&gt; Erosion-style</b> outputs (G_A). These are <b>copies</b>; the originals and their eligibility are "
            "unchanged. Only <b>USE_FOR_AB_POC</b> outputs move to human box drawing. Nothing is pre-selected. Rejected outputs need notes. "
            "Automated QC flags do not decide anything.</p><div class='bar'><label>Reviewer (full name) <input id='reviewer' size='30'></label> "
            "<button onclick='exportReview()'>Export review JSON</button><div id='problems'></div></div>" + "".join(rows)
            + f"<script>{js}</script></body></html>")


# ----------------------------------------------------------------- experiment layout helpers
def new_experiment_id(now: Optional[datetime] = None) -> str:
    return (now or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%SZ")


def experiment_root(exp_id: str, parent: Optional[str] = None) -> str:
    return os.path.join(parent or os.path.join(HERE, "gan_data"), gc.AB_POC_DIR_PREFIX + exp_id)


def latest_root(parent: Optional[str] = None) -> str:
    base = parent or os.path.join(HERE, "gan_data")
    c = sorted(d for d in os.listdir(base) if d.startswith(gc.AB_POC_DIR_PREFIX)) if os.path.isdir(base) else []
    if not c:
        raise AbPocError(["no A/B POC experiment folder exists; run init"])
    return os.path.join(base, c[-1])


def load_manifest(root: str) -> Dict[str, Any]:
    return _rj(os.path.join(root, "ab_poc_manifest.json"))


def class_ids(names: Sequence[str]) -> Dict[str, int]:
    return {n: i for i, n in enumerate(names)}


# ----------------------------------------------------------------- load project inputs (READ-ONLY)
def load_project_inputs(root: str = HERE, inspect_checkpoint: bool = False) -> Dict[str, Any]:
    from . import cyclegan_demo as demo
    from ..synthetic_registry import build_registry
    poc = os.path.join(root, "gan_data", "cyclegan_poc")
    infer = os.path.join(poc, "demo_infer_cgdemo_20261115T144909Z")
    review = os.path.join(poc, "demo_review_cgdemo_20261115T144909Z")
    demo_dir = os.path.join(poc, "demo_cgdemo_20261115T144909Z")
    cm = _rj(os.path.join(root, "gan_data", "crop_review", "candidates", "cset_6ec0b49164e3", "candidate_manifest.json"))
    frames_dir = os.path.dirname(cm["crops"][0]["source_image_path"])
    events = [json.loads(line) for line in open(os.path.join(root, "gan_data", "crop_review", "audit", "crop_review_log.jsonl"), encoding="utf-8") if line.strip()]
    agreed = demo.agreed_verdicts(events)
    crops: Dict[str, Dict[str, Any]] = {}
    for c in cm["crops"]:
        d = crops.setdefault(c["frame_name"], {"n": 0, "verdicts": {}})
        d["n"] += 1
        v = agreed.get(c["crop_id"])
        if v:
            d["verdicts"][v] = d["verdicts"].get(v, 0) + 1
    dm = _rj(os.path.join(demo_dir, "demo_manifest.json"))
    cg_roles: Dict[str, List[str]] = {}
    for it in dm["items"]:
        cg_roles.setdefault(os.path.basename(it["source_frame"]), []).append(it["role"])
    man = _rj(os.path.join(infer, "poc_infer_manifest.json"))
    rman = _rj(os.path.join(review, "demo_manifest.json"))
    qc = {i["output_id"]: i for i in rman["items"]}
    gan = []
    for o in man["outputs"]:
        if not o["direction"].startswith("G_A"):
            continue
        oid = os.path.splitext(os.path.basename(o["file"]))[0]
        meta = _rj(os.path.join(infer, "meta", oid + ".json"))
        gan.append({"output_id": oid, "source_crop_id": o["source_crop_id"], "output_path": os.path.join(infer, *o["file"].split("/")),
                    "output_sha256": o["sha256"], "source_path": meta["source_image"]["path"], "source_sha256": o["source_sha256"],
                    "source_frame": os.path.basename(meta["source_frame"]), "similarity_warning": bool(meta.get("coarse_similarity_to_training_crop")),
                    "attention_flags": list((qc.get(oid) or {}).get("automated_qc_attention_flags") or []),
                    "run_id": man["run_id"], "checkpoint_sha256": meta.get("checkpoint_sha256")})
    names = sorted(f for f in os.listdir(frames_dir) if f.lower().endswith(".png"))
    t0 = min(frame_time_s(n) for n in names)
    frames = []
    for n in names:
        p = os.path.join(frames_dir, n)
        with Image.open(p) as im:
            w, h = im.size
        frames.append({"name": n, "path": p, "t": frame_time_s(n) - t0, "sha256": sha256_file(p), "width": w, "height": h})
    crec = sl.class_mapping_record(os.path.join(root, "gan_data", "annotation", "class_mapping.json"))
    reg = _rj(os.path.join(root, "gan_data", "model_registry", "registry.json"))
    act = _rj(os.path.join(root, "gan_data", "model_registry", "active.json"))
    base = dict(reg["versions"][act["active"]["anomaly"]])
    syn = {r["image_sha256"] for r in build_registry().records}
    out = {"project_root": root, "frames_dir": frames_dir, "frames": frames, "crops": crops, "cg_roles": cg_roles, "gan_items": gan,
           "class_names": list(crec["names"]), "class_mapping_hash": crec["mapping_hash"], "base_model": base,
           "synthetic_hashes": sorted(syn), "cyclegan": {"infer_run": man["run_id"], "limits": man.get("limitations", [])}}
    if inspect_checkpoint:
        out["base_train_args"] = read_checkpoint_train_args(base["weights_path"], base["weights_sha256"])
    return out


def read_checkpoint_train_args(path: str, expected_sha: str) -> Dict[str, Any]:
    """READ-ONLY: the training arguments stored inside the base checkpoint (no inference, nothing written)."""
    try:
        if sha256_file(path) != expected_sha:
            return {"error": "weights sha256 differs from the registry"}
        from ultralytics import YOLO
        m = YOLO(path)
        args = (getattr(m, "ckpt", None) or {}).get("train_args") or {}
        keep = ("imgsz", "epochs", "batch", "optimizer", "lr0", "lrf", "momentum", "weight_decay", "warmup_epochs", "seed", "mosaic",
                "close_mosaic", "fliplr", "hsv_h", "hsv_s", "hsv_v", "scale", "translate", "degrees", "freeze", "cos_lr", "amp")
        return {k: args.get(k) for k in keep if k in args} | {"task": getattr(m, "task", None), "names": getattr(m, "names", None)}
    except Exception as ex:  # a failed read is reported, never hidden
        return {"error": f"{type(ex).__name__}: {ex}"}


# ----------------------------------------------------------------- Phase 1 build
def make_preview(src: str, dst: str, width: int = PREVIEW_W) -> Dict[str, Any]:
    with Image.open(src) as im:
        im = im.convert("RGB")
        h = round(im.height * width / im.width)
        im.resize((width, h), Image.LANCZOS).save(dst, quality=90)
    return {"file": os.path.basename(dst), "width": width, "height": h, "sha256": sha256_file(dst)}


def dhash(path: str) -> int:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    return int("".join("1" if b else "0" for b in (a[:, 1:] > a[:, :-1]).flatten()), 2)


def _timeline_png(table, sel, path, gap_s):
    W, H, L, R = 1700, 520, 90, 40
    tmax = max(r["t"] for r in table)
    X = lambda t: L + (W - L - R) * t / tmax
    im = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(r"C:\Windows\Fonts\segoeui.ttf", 17) if os.name == "nt" else ImageFont.load_default()
    fb = ImageFont.truetype(r"C:\Windows\Fonts\segoeuib.ttf", 22) if os.name == "nt" else f
    d.text((20, 10), f"A/B POC frame selection ({PURPOSE})  -  time in the 134.5 s clip, gap rule {gap_s} s", font=fb, fill=(11, 42, 74))
    for r in table:
        if r["gan_source"]:
            d.rectangle([X(max(0, r["t"] - gap_s)), 60, X(min(tmax, r["t"] + gap_s)), 440], fill=(253, 232, 232))
    rows = [("all frames", 90), ("CycleGAN crop frames", 140), ("GAN source (13 outputs)", 190), ("EVAL (proposed)", 250),
            ("EVAL reserve", 300), ("TRAIN (proposed)", 350), ("TRAIN reserve", 400)]
    for name, y in rows:
        d.text((8, y - 10), name, font=f, fill=(60, 60, 60))
        d.line([L, y, W - R, y], fill=(225, 225, 225))
    names = {k: set(v) for k, v in sel["partitions"].items()}
    for r in table:
        x = X(r["t"])
        d.line([x, 80, x, 100], fill=(150, 150, 150), width=1)
        if r["cg_exposed"]:
            d.line([x, 130, x, 150], fill=(230, 120, 0) if r["cg_erosion_exposed"] else (60, 120, 200), width=3)
        if r["gan_source"]:
            d.line([x, 180, x, 200], fill=(200, 0, 0), width=4)
        for key, y, col in (("eval", 250, (16, 140, 60)), ("eval_reserve", 300, (140, 200, 150)), ("train", 350, (11, 42, 74)),
                            ("train_reserve", 400, (130, 150, 190))):
            if r["name"] in names[key]:
                d.ellipse([x - 6, y - 6, x + 6, y + 6], fill=col)
    for t in range(0, int(tmax) + 1, 10):
        d.text((X(t) - 8, 450), f"{t}s", font=f, fill=(80, 80, 80))
    d.text((L, 480), "orange = CycleGAN erosion crop frame, blue = other CycleGAN crop frame, red band = +/-5 s around a GAN source frame", font=f, fill=(90, 90, 90))
    im.save(path)


def _frame_csv(table, sel, path):
    part = {}
    for k, names in sel["partitions"].items():
        for n in names:
            part[n] = k.upper()
    with open(path, "x", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["frame", "t_s", "partition", "temporal_group", "blade_prior", "pilot_erosion_crops", "cyclegan_roles", "gan_source",
                    "eval_exclusion_reasons"])
        for r in table:
            w.writerow([r["name"], f"{r['t']:.2f}", part.get(r["name"], "-"), sel["groups"].get(r["name"], ""), r["blade_prior"],
                        r["pilot_erosion"], "|".join(r["cg_roles"]), r["gan_source"], "|".join(sel["eval_exclusions"][r["name"]])])


def build_params(inputs: Dict[str, Any], exp_id: str, tiles_eval: int, tiles_train_est: Tuple[int, int]) -> Dict[str, Any]:
    base = inputs["base_model"]
    return {
        "status": "PROPOSED_NEEDS_USER_APPROVAL", "purpose": PURPOSE, "experiment_id": exp_id,
        "note": "ONE fixed seed per arm (user decision 4). Everything below is IDENTICAL for Model A and Model B; the only difference is "
                "the GAN training images (A: 0, B: the human-reviewed and human-boxed copies).",
        "base_model": {"version_id": base["version_id"], "weights_file": os.path.basename(base["weights_path"]),
                       "weights_sha256": base["weights_sha256"], "provenance": base.get("provenance_status"),
                       "both_arms_start_from_this_exact_file": True, "never_overwritten": True,
                       "checkpoint_train_args": inputs.get("base_train_args", "NOT_READ")},
        "class_mapping": {"names": inputs["class_names"], "mapping_hash": inputs["class_mapping_hash"], "approved_production": False},
        "training_common": {"seed": 0, "deterministic": True, "imgsz": TILE, "epochs": 30, "batch": 4, "device": "cpu", "workers": 0,
                            "optimizer": "AdamW", "lr0": 0.0005, "lrf": 0.1, "momentum": 0.937, "weight_decay": 0.0005,
                            "warmup_epochs": 1.0, "cos_lr": False, "freeze_backbone_layers": 10, "patience": 0, "amp": False,
                            "val": False, "use_last_checkpoint": True,
                            "rationale": "optimizer is set explicitly because Ultralytics 'auto' ignores lr0; backbone frozen to limit "
                                         "over-fitting on ~100 tiles and to cut CPU time; last.pt is used (no checkpoint selection on any "
                                         "image set, so no selection bias); training-time validation points at the training tiles and is "
                                         "never used; the evaluation tiles are never given to the trainer"},
        "online_augmentation": {"policy": "DISABLED_EXPLICITLY (existing US-GAN-06 engineering default)", "params": yr_online_off()},
        "offline_field_augmentation": {"enabled": False, "label": "NOT_CONFIGURED",
                                      "note": "identical (none) for A and B so the GAN effect is not mixed with augmentation"},
        "tiling": {"tile": TILE, "grid": f"{-(-FRAME_W // TILE)} x {-(-FRAME_H // TILE)} (application slicing)", "min_content_fraction": MIN_CONTENT_FRAC,
                   "eligible_tiles_per_frame": sum(1 for t in tile_grid() if t["eligible"]),
                   "deviation_from_application": "the bottom row (112 px, 11% content) is not used in training or evaluation",
                   "box_rule": "a box is kept in a tile when >= 50% of its area lies in that tile's real content; split boxes appear in both tiles",
                   "training_tiles": "every tile containing a human box, plus 2 deterministic negative tiles per frame chosen by SHA-256 order "
                                     "among eligible tiles with grey std >= 15 (same rule for A and B)",
                   "evaluation_tiles": "all eligible tiles of every evaluation frame (FPPI is per 1024 px tile)",
                   "frame_size": [FRAME_W, FRAME_H]},
        "gan_training_copies": {"source": "256x256 CycleGAN outputs that you select (copies; originals unchanged)",
                                "operations": gan_copy_placement([{"x1": 0, "y1": 0, "x2": 256, "y2": 256}], 0)["operations"],
                                "upscaling_creates_detail": False, "background": "uniform grey (114,114,114)",
                                "max_images": 13, "added_to": "training set of Model B only"},
        "evaluation": {"conf_operating_point": 0.25, "conf_for_map": 0.001, "nms_iou_predict": 0.7, "match_iou": 0.5,
                       "map_thresholds": "0.50:0.05:0.95", "same_images_for_A_and_B": True, "gan_images_in_evaluation": 0,
                       "metrics": ["precision", "false_positives_by_class", "recall", "f1", "map50", "map50_95", "mean_confidence", "fppi"],
                       "report": "overall AND erosion-specific", "label": "POC_DEMO_METRICS_NOT_PRODUCTION",
                       "verdict_rule": {"GAN_BENEFIT_INDICATED": "overall precision up AND erosion metrics up AND mAP up AND false positives "
                                                                  "not materially worse AND recall stable or up",
                                        "otherwise": "NO_CLEAR_GAN_BENEFIT", "mean_confidence_alone": "never sufficient",
                                        "materially_worse": "NOT DEFINED YET: needs your number before Phase 2 (proposal: more than "
                                                            "10% relative increase or more than 2 extra false positives)"}},
        "erosion_sufficiency_proposed": dict(DEFAULT_SUFFICIENCY, status="PROPOSED_NEEDS_USER_APPROVAL",
                                             on_failure=INSUFFICIENT_EROSION),
        "estimates_not_measured": {
            "tiles_per_epoch_A": f"{tiles_train_est[0]}-{tiles_train_est[1]} (depends on how many tiles contain your boxes)",
            "tiles_per_epoch_B": f"A + up to 13", "evaluation_tiles": tiles_eval,
            "cpu_seconds_per_1024_tile_step": "3-6 (4 cores, no CUDA GPU, YOLOv8s-size)",
            "per_model_hours": "about 2-5", "both_models_hours": "about 4-10", "gpu": "none available (Intel UHD only)",
            "calibrate": "a 1-epoch timing run before the real run, as done for the CycleGAN"},
        "files_created_in_phase_2": ["tiles/", "dataset_A_REAL_ONLY/", "dataset_B_REAL_PLUS_GAN/", "model_A/", "model_B/", "eval/"],
    }


def yr_online_off() -> Dict[str, float]:
    return dict(yr.ONLINE_AUGMENTATION_DISABLED)


def init_experiment(inputs: Dict[str, Any], out_parent: Optional[str] = None, exp_id: Optional[str] = None, now: Optional[datetime] = None
                    ) -> Dict[str, Any]:
    """Build the complete Phase-1 package from `inputs`. Sources are only read; their hashes are re-verified at the end."""
    exp_id = exp_id or new_experiment_id(now)
    root = experiment_root(exp_id, out_parent)
    if os.path.exists(root):
        raise AbPocError([f"{root} already exists (experiments are write-once)"])
    names = inputs["class_names"]
    if EROSION not in names:
        raise AbPocError([f"class mapping has no {EROSION!r}"])
    before = {f["name"]: f["sha256"] for f in inputs["frames"]}
    gan_before = {g["output_id"]: (g["output_sha256"], g["source_sha256"]) for g in inputs["gan_items"]}
    os.makedirs(root)
    created = _now()
    # ---- GAN review: COPIES (byte-identical, verified)
    gdir = os.path.join(root, "gan_review")
    items = []
    for g in inputs["gan_items"]:
        o_dst = os.path.join(gdir, "images", "output", g["output_id"] + ".png")
        s_dst = os.path.join(gdir, "images", "source", g["source_crop_id"] + ".png")
        for src, dst, sha in ((g["output_path"], o_dst, g["output_sha256"]), (g["source_path"], s_dst, g["source_sha256"])):
            if sha256_file(src) != sha:
                raise AbPocError([f"{src} differs from its recorded sha256"])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            if sha256_file(dst) != sha:
                raise AbPocError([f"copy of {src} is not byte-identical"])
        items.append({"output_id": g["output_id"], "source_crop_id": g["source_crop_id"], "direction": "G_A healthy->erosion style",
                      "output_rel": f"images/output/{g['output_id']}.png", "output_sha256": g["output_sha256"],
                      "source_rel": f"images/source/{g['source_crop_id']}.png", "source_sha256": g["source_sha256"],
                      "source_frame": g["source_frame"], "similarity_warning": g["similarity_warning"],
                      "attention_flags": g["attention_flags"], "checkpoint_sha256": g["checkpoint_sha256"], "run_id": g["run_id"]})
    gman = {"schema": 1, "experiment_id": exp_id, "created_at": created, **FIXED_POLICY, "count": len(items), "items": items,
            "copies_of": inputs["cyclegan"]["infer_run"],
            "originals": "unchanged; their training_eligible=false / evaluation_eligible=false / DEMO_EXPERIMENT_ONLY metadata is untouched",
            "allowed_decisions": list(GAN_DECISIONS)}
    gman["manifest_sha256"] = hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
    _write_new(os.path.join(gdir, "review_manifest.json"), _json(gman))
    _write_new(os.path.join(gdir, "index.html"), gan_review_html(gman))
    # ---- real frames: table, selection, leakage
    gan_src = sorted({g["source_frame"] for g in inputs["gan_items"]})
    table = build_frame_table(inputs["frames"], inputs["crops"], inputs["cg_roles"], gan_src)
    sel = propose_selection(table)
    by = {r["name"]: r for r in table}
    pdir = os.path.join(root, "real_previews")
    os.makedirs(pdir)
    prev = {}
    for k, nm in sel["partitions"].items():
        for n in nm:
            if n not in prev:
                f = next(x for x in inputs["frames"] if x["name"] == n)
                prev[n] = make_preview(f["path"], os.path.join(pdir, os.path.splitext(n)[0] + ".jpg"))
    hashes = {n: dhash(os.path.join(pdir, p["file"])) for n, p in prev.items()}
    pairs = {(a, b): bin(hashes[a] ^ hashes[b]).count("1") for a in sel["partitions"]["train"] for b in sel["partitions"]["eval"]}
    leak = leakage_report(table, sel["partitions"]["train"], sel["partitions"]["eval"], GAP_S, inputs.get("synthetic_hashes", ()), pairs)
    leak["checks"] = [dict(c, detail=json.loads(json.dumps(c["detail"], default=str))) for c in leak["checks"]]
    rdir = os.path.join(root, "real_selection")
    _write_new(os.path.join(rdir, "selection_proposal.json"), _json({
        "status": "PROPOSED", "purpose": PURPOSE, "experiment_id": exp_id, "created_at": created, "selection": sel, "frame_table": table,
        "method": ["deterministic, no random choice", "evaluation chosen first: not a GAN source frame, >= 5 s from every GAN source frame, "
                   "not a frame that supplied any CycleGAN training/inference crop, >= 5 s from every CycleGAN erosion-crop frame",
                   "evaluation order: frames with a blade candidate first (visibility prior only), then farthest-point spreading",
                   "training: blade-candidate frames >= 5 s from every evaluation and reserve-evaluation frame, never a GAN source frame; "
                   "frames a human pair marked erosion under the unapproved pilot guideline come first; spacing >= "
                   f"{sel['train_min_spacing_s_used']} s between chosen frames",
                   "no model suggestion and none of the 79 model-generated YOLO files is read"]}))
    _frame_csv(table, sel, os.path.join(rdir, "frame_table.csv"))
    _timeline_png(table, sel, os.path.join(rdir, "selection_timeline.png"), GAP_S)
    _write_new(os.path.join(rdir, "leakage_report.json"), _json(leak))
    _write_new(os.path.join(rdir, "split_proposal.json"), _json({
        "status": "PROPOSED_NOT_FROZEN", "purpose": PURPOSE, "experiment_id": exp_id, "gap_s": GAP_S,
        "evaluation": sel["partitions"]["eval"], "evaluation_reserve": sel["partitions"]["eval_reserve"],
        "training": sel["partitions"]["train"], "training_reserve": sel["partitions"]["train_reserve"], "groups": sel["groups"],
        "frozen_by": "python -m gan.poc.ab_poc freeze (after both annotation pages are imported and erosion is sufficient)"}))
    # ---- annotation pages (real)
    mk = lambda part, names_: [{"id": n, "label": f"{by[n]['t']:6.1f}s  {n[8:-4]}", "src": f"../real_previews/{prev[n]['file']}",
                                "w": by[n]["width"], "h": by[n]["height"],
                                "flag": ("RESERVE" if part and n in sel["partitions"][part + "_reserve"] else None)} for n in names_]
    pages = {}
    for part, title in (("eval", "EVALUATION frames - annotate these FIRST"), ("train", "TRAINING frames")):
        names_ = sel["partitions"][part] + sel["partitions"][part + "_reserve"]
        man = {"experiment_id": exp_id, "partition": part, "frames": [{"name": n, "sha256": by[n]["sha256"], "width": by[n]["width"],
                                                                       "height": by[n]["height"], "t": by[n]["t"],
                                                                       "reserve": n in sel["partitions"][part + "_reserve"],
                                                                       "preview": prev[n]} for n in names_]}
        msha = hashlib.sha256(json.dumps(man["frames"], sort_keys=True).encode()).hexdigest()
        man["manifest_sha256"] = msha
        adir = os.path.join(root, f"annotate_{part}")
        _write_new(os.path.join(adir, "page_manifest.json"), _json(man))
        cfg = {"title": f"A/B POC - {title}", "kind": "AB_POC_REAL_ANNOTATION", "partition": part, "experiment_id": exp_id,
               "manifest_sha256": msha, "classes": list(names), "default_class": EROSION, "items": mk(part, names_), "tile": TILE,
               "min_box_px": MIN_BOX_PX_REAL, "pixelated": False, "require_all": False, "allow_unusable": True,
               "none_status": "NO_DEFECT_VISIBLE", "none_label": "No defect visible in this frame", "reserved": sorted(sl.RESERVED_REVIEWERS),
               "export_prefix": f"ab_poc_real_{part}", "banner": [f"{PURPOSE} - POC HUMAN LABELS, NOT GROUND TRUTH", title],
               "help": "Draw a box around EVERY clearly visible defect (class from the list, default erosion). Boxes are stored in full-resolution "
                       "pixels. Defects you leave unboxed count as false positives if the model finds them. 'No defect visible' = you "
                       "looked at the whole frame (use Tile grid and zoom). 'Unusable' frames are replaced by RESERVE frames. "
                       "No model prediction or suggestion is shown or used."}
        _write_new(os.path.join(adir, "index.html"), annotator_html(cfg))
        pages[part] = {"path": f"annotate_{part}/index.html", "manifest_sha256": msha, "frames": len(names_)}
    # ---- parameters + docs + experiment manifest
    el = sum(1 for t in tile_grid() if t["eligible"])
    params = build_params(inputs, exp_id, el * len(sel["partitions"]["eval"]), (len(sel["partitions"]["train"]) * 3, len(sel["partitions"]["train"]) * 4))
    _write_new(os.path.join(root, "params_proposed.json"), _json(params))
    after = {f["name"]: sha256_file(f["path"]) for f in inputs["frames"] if f["name"] in prev}
    unchanged = all(after[n] == before[n] for n in after) and all(
        (sha256_file(g["output_path"]), sha256_file(g["source_path"])) == gan_before[g["output_id"]] for g in inputs["gan_items"])
    if not unchanged:
        raise AbPocError(["a source file changed while the package was built"])
    exp = {"schema": 1, "experiment_id": exp_id, "created_at": created, **FIXED_POLICY, "phase": "PHASE_1_PREPARED_NO_TRAINING",
           "class_names": names, "class_mapping_hash": inputs["class_mapping_hash"], "base_model": params["base_model"],
           "gan_review": {"page": "gan_review/index.html", "count": len(items), "manifest_sha256": gman["manifest_sha256"]},
           "annotation_pages": pages, "counts": sel["counts"], "leakage_overall": leak["overall"],
           "sources_unchanged_verified": True, "labels": {"real": ["POC_HUMAN_LABEL", PURPOSE],
                                                          "gan": ["POC_HUMAN_REVIEWED", "POC_DEMO_NOT_GROUND_TRUTH"]},
           "model_suggestions_used": False, "yolo_training_started": False}
    _write_new(os.path.join(root, "ab_poc_manifest.json"), _json(exp))
    _write_new(os.path.join(root, "AB_POC_README.md"), readme_text(exp_id, sel, leak, pages))
    return {"root": root, "experiment_id": exp_id, "selection": sel, "leakage": leak, "table": table, "params": params, "pages": pages}


def readme_text(exp_id, sel, leak, pages):
    c = sel["counts"]
    return (f"# A/B POC {exp_id}  ({PURPOSE})\n\nControlled REAL_ONLY vs REAL_PLUS_GAN comparison. Phase 1 only: nothing is trained.\n\n"
            "All files here are POC working data (never ground truth, never production). Labels are POC_HUMAN_LABEL / POC_HUMAN_REVIEWED.\n\n"
            "## What you do (in this order)\n"
            "1. `gan_review/index.html`: decide each of the 13 outputs; export the JSON; `python -m gan.poc.ab_poc import-gan-review <json>`.\n"
            "2. `python -m gan.poc.ab_poc build-gan-boxes`; draw boxes on the selected outputs in `gan_boxes/index.html`; "
            "`import-gan-boxes <json>`.\n"
            "3. `annotate_eval/index.html` (annotate EVALUATION frames first); `import-real <json>`; `precheck-eval`. "
            f"If it reports {INSUFFICIENT_EROSION}, STOP.\n"
            "4. `annotate_train/index.html`; `import-real <json>`; `freeze`.\n\n"
            f"Proposed frames: eval {c['eval']} (+{c['eval_reserve']} reserve), train {c['train']} (+{c['train_reserve']} reserve). "
            f"Leakage check: {leak['overall']}. Pages: {json.dumps(pages)}\n")


# ----------------------------------------------------------------- imports (human exports -> validated, write-once records)
def _load_export(path: str, kind: str) -> Dict[str, Any]:
    ex = _rj(path)
    if not isinstance(ex, dict) or ex.get("kind") != kind:
        raise AbPocError([f"export kind must be {kind}"])
    bad = [k for k in FORBIDDEN if k in ex]
    if bad:
        raise AbPocError([f"export may not set {bad}"])
    return ex


def _next_record(d: str, stem: str) -> Tuple[int, str]:
    os.makedirs(d, exist_ok=True)
    n = len([f for f in os.listdir(d) if f.startswith(stem + "_") and f.endswith(".json")]) + 1
    return n, os.path.join(d, f"{stem}_{n:03d}.json")


def latest_record(d: str, stem: str) -> Optional[Dict[str, Any]]:
    if not os.path.isdir(d):
        return None
    fs = sorted(f for f in os.listdir(d) if f.startswith(stem + "_") and f.endswith(".json"))
    return _rj(os.path.join(d, fs[-1])) if fs else None


def import_gan_review(root: str, export_path: str) -> Dict[str, Any]:
    man = _rj(os.path.join(root, "gan_review", "review_manifest.json"))
    ex = _load_export(export_path, "AB_POC_GAN_REVIEW")
    problems = []
    if ex.get("experiment_id") != man["experiment_id"] or ex.get("manifest_sha256") != man["manifest_sha256"]:
        problems.append("export does not belong to this experiment's review manifest")
    ids = {i["output_id"]: i for i in man["items"]}
    seen, out = set(), []
    for d in ex.get("decisions") or []:
        oid = d.get("output_id")
        it = ids.get(oid)
        if it is None:
            problems.append(f"unknown output_id {oid!r}")
            continue
        if oid in seen:
            problems.append(f"duplicate decision for {oid}")
        seen.add(oid)
        if d.get("decision") not in GAN_DECISIONS:
            problems.append(f"{oid}: invalid decision {d.get('decision')!r}")
        if d.get("decision") in GAN_REJECTIONS and not str(d.get("notes") or "").strip():
            problems.append(f"{oid}: notes are required for {d.get('decision')}")
        if d.get("source_crop_id") != it["source_crop_id"]:
            problems.append(f"{oid}: source_crop_id mismatch")
        if not _named(d.get("reviewer")):
            problems.append(f"{oid}: reviewer must be a named person")
        if not _iso(d.get("reviewed_at")):
            problems.append(f"{oid}: reviewed_at is not an ISO date-time")
        bad = [k for k in FORBIDDEN if k in d]
        if bad:
            problems.append(f"{oid}: a review decision cannot set {bad}")
        out.append({k: d.get(k) for k in ("reviewer", "reviewed_at", "experiment_id", "output_id", "source_crop_id", "decision", "notes")})
    missing = sorted(set(ids) - seen)
    if missing:
        problems.append(f"no decision for {len(missing)} output(s): {missing[:4]}")
    if len({d["reviewer"] for d in out}) > 1:
        problems.append("one export must come from one reviewer")
    if os.path.isdir(os.path.join(root, "gan_labels")) and os.listdir(os.path.join(root, "gan_labels")):
        problems.append("boxes were already imported; the review can no longer change")
    if problems:
        raise AbPocError(problems)
    n, p = _next_record(os.path.join(root, "gan_review", "human_review"), "review")
    rec = {"schema": 1, "record": n, "experiment_id": man["experiment_id"], "imported_at": _now(), "export_sha256": sha256_file(export_path),
           "decisions": out, "selected": sorted(d["output_id"] for d in out if d["decision"] == "USE_FOR_AB_POC"),
           "rejected": sorted(d["output_id"] for d in out if d["decision"] != "USE_FOR_AB_POC"), **FIXED_POLICY}
    _write_new(p, _json(rec))
    return rec


def build_gan_boxes(root: str) -> Dict[str, Any]:
    man = _rj(os.path.join(root, "gan_review", "review_manifest.json"))
    rec = latest_record(os.path.join(root, "gan_review", "human_review"), "review")
    if rec is None:
        raise AbPocError(["the 13 outputs have not been reviewed yet"], "GAN_REVIEW_MISSING")
    if not rec["selected"]:
        raise AbPocError(["no output was marked USE_FOR_AB_POC"], "NO_GAN_IMAGE_SELECTED")
    by = {i["output_id"]: i for i in man["items"]}
    items = [{"id": o, "label": by[o]["source_crop_id"], "src": f"../gan_review/{by[o]['output_rel']}", "w": 256, "h": 256, "flag": None}
             for o in rec["selected"]]
    cfg = {"title": "A/B POC - draw erosion boxes on the selected CycleGAN outputs", "kind": "AB_POC_GAN_BOXES", "partition": "gan",
           "experiment_id": man["experiment_id"], "manifest_sha256": man["manifest_sha256"] + ":" + str(rec["record"]),
           "classes": [EROSION], "default_class": EROSION, "items": items, "tile": None, "min_box_px": MIN_BOX_PX_GAN, "pixelated": True,
           "require_all": True, "allow_unusable": False, "none_status": "NO_USABLE_BOX", "none_label": "No usable erosion region",
           "reserved": sorted(sl.RESERVED_REVIEWERS), "export_prefix": "ab_poc_gan_boxes",
           "banner": [f"{PURPOSE} - POC_HUMAN_REVIEWED, NOT GROUND TRUTH", "CYCLEGAN POC - DEMO EXPERIMENT ONLY"],
           "help": "Draw a box around the visible erosion region (class erosion). Coordinates are in the 256 px image. Only outputs you "
                   "selected appear here. No box is predicted or suggested. If no region can be boxed honestly, press 'No usable erosion region'."}
    _write_new(os.path.join(root, "gan_boxes", "index.html"), annotator_html(cfg))
    return {"page": "gan_boxes/index.html", "images": len(items)}


def import_gan_boxes(root: str, export_path: str, names: Sequence[str]) -> Dict[str, Any]:
    man = _rj(os.path.join(root, "gan_review", "review_manifest.json"))
    rec = latest_record(os.path.join(root, "gan_review", "human_review"), "review")
    if rec is None or not rec["selected"]:
        raise AbPocError(["no selected outputs"], "NO_GAN_IMAGE_SELECTED")
    ex = _load_export(export_path, "AB_POC_GAN_BOXES")
    problems = []
    if ex.get("experiment_id") != man["experiment_id"] or ex.get("manifest_sha256") != man["manifest_sha256"] + ":" + str(rec["record"]):
        problems.append("export does not belong to the current review record")
    if not _named(ex.get("reviewer")):
        problems.append("reviewer must be a named person")
    if not _iso(ex.get("exported_at")):
        problems.append("exported_at is not an ISO date-time")
    ids = {i["output_id"]: i for i in man["items"]}
    cid = class_ids(names)[EROSION]
    labels, seen = {}, set()
    for it in ex.get("items") or []:
        oid = it.get("id")
        if oid not in rec["selected"]:
            problems.append(f"{oid!r} was not selected for the A/B POC")
            continue
        if oid in seen:
            problems.append(f"duplicate item {oid}")
        seen.add(oid)
        st, boxes = it.get("status"), it.get("boxes") or []
        if st not in GAN_BOX_STATUSES:
            problems.append(f"{oid}: invalid status {st!r}")
            continue
        if st == "NO_USABLE_BOX":
            if boxes:
                problems.append(f"{oid}: NO_USABLE_BOX with boxes")
            labels[oid] = None
            continue
        if not boxes:
            problems.append(f"{oid}: HAS_LABELS without boxes")
            continue
        parsed, lines = [], []
        for j, b in enumerate(boxes):
            if b.get("class") != EROSION:
                problems.append(f"{oid} box {j}: class must be {EROSION}")
                continue
            try:
                x1, y1, x2, y2 = (float(b[k]) for k in ("x1", "y1", "x2", "y2"))
            except (KeyError, TypeError, ValueError):
                problems.append(f"{oid} box {j}: bad coordinates")
                continue
            if not (0 <= x1 < x2 <= 256 and 0 <= y1 < y2 <= 256) or (x2 - x1) < MIN_BOX_PX_GAN or (y2 - y1) < MIN_BOX_PX_GAN:
                problems.append(f"{oid} box {j}: outside the 256 px image or smaller than {MIN_BOX_PX_GAN} px")
                continue
            parsed.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2})
            lines.append(pixel_box_to_yolo(parsed[-1], 256, 256, cid))
        text = "".join(lines)
        try:
            sl.validate_yolo_text(text, n_classes=len(names), expected_class_id=cid)
        except sl.LabelInvalid as e:
            problems += [f"{oid}: US-GAN-03 validator: {p}" for p in e.problems]
            continue
        labels[oid] = (parsed, text, it.get("notes") or "", gan_box_qc(parsed, it.get("notes") or ""))
    miss = sorted(set(rec["selected"]) - seen)
    if miss:
        problems.append(f"no result for selected output(s): {miss}")
    ldir = os.path.join(root, "gan_labels")
    if os.path.isdir(ldir) and os.listdir(ldir):
        problems.append("boxes were already imported (write-once)")
    if problems:
        raise AbPocError(problems)
    written, no_box = [], sorted(o for o, v in labels.items() if v is None)
    for oid, v in labels.items():
        if v is None:
            continue
        parsed, text, notes, qc = v
        lp = os.path.join(ldir, oid + ".txt")
        _write_new(lp, text)
        meta = {"id": oid, "kind": "gan_poc", "image": f"gan_review/{ids[oid]['output_rel']}", "image_size": [256, 256],
                "image_sha256": ids[oid]["output_sha256"], "label": f"gan_labels/{oid}.txt", "label_sha256": sha256_file(lp),
                "label_status": yr.POC_HUMAN_REVIEWED, "markers": [yr.POC_HUMAN_REVIEWED, yr.POC_NOT_GROUND_TRUTH], "class": EROSION,
                "class_id": cid, "boxes_px_256": parsed, "notes": notes, "qc": qc,
                "training_use": "BLOCKED_UNTIL_HUMAN_QC_DECISION" if qc["status"] == QC_REVIEW_REQUIRED else "ALLOWED_IN_MODEL_B_ONLY",
                "provenance": {"source": "human box drawn on a COPY of a CycleGAN PoC output (Healthy->Erosion, G_A)", "created_by": ex["reviewer"],
                               "created_at": ex["exported_at"], "reason": "controlled REAL_ONLY vs REAL_PLUS_GAN POC_DEMO comparison"},
                "label_validation": {"validator": yr.POC_LABEL_VALIDATOR, "status": "PASSED", "validated_at": _now()},
                "source_output_sha256": ids[oid]["output_sha256"], "synthetic": True, "evaluation_eligible": False,
                "scope": "AB_POC_MODEL_B_TRAINING_ONLY", **{k: FIXED_POLICY[k] for k in ("production_use_allowed", "authoritative")}}
        _write_new(os.path.join(ldir, oid + ".json"), _json(meta))
        written.append(oid)
    flagged = sorted(o for o in written if json.load(open(os.path.join(ldir, o + ".json"), encoding="utf-8"))["qc"]["status"] == QC_REVIEW_REQUIRED)
    return {"labelled": written, "no_usable_box": no_box, "labels_dir": ldir, "qc_review_required": flagged,
            "boxes": sum(len(json.load(open(os.path.join(ldir, o + ".json"), encoding="utf-8"))["boxes_px_256"]) for o in written)}


def validate_real_items(items: Sequence[Dict[str, Any]], frames: Dict[str, Dict[str, Any]], names: Sequence[str]) -> Tuple[List[str], Dict[str, Any]]:
    problems, ok = [], {}
    cid = class_ids(names)
    for it in items:
        n = it.get("id")
        fr = frames.get(n)
        if fr is None:
            problems.append(f"unknown frame {n!r}")
            continue
        st, boxes = it.get("status"), it.get("boxes") or []
        if st not in REAL_STATUSES:
            problems.append(f"{n}: invalid status {st!r}")
            continue
        if st != "HAS_LABELS":
            if boxes:
                problems.append(f"{n}: {st} must have no boxes")
            ok[n] = {"status": st, "boxes": [], "yolo": "", "notes": it.get("notes") or ""}
            continue
        if not boxes:
            problems.append(f"{n}: HAS_LABELS without boxes")
            continue
        parsed, lines = [], []
        W, H = fr["width"], fr["height"]
        for j, b in enumerate(boxes):
            if b.get("class") not in cid:
                problems.append(f"{n} box {j}: class {b.get('class')!r} is not in the class mapping")
                continue
            try:
                x1, y1, x2, y2 = (float(b[k]) for k in ("x1", "y1", "x2", "y2"))
            except (KeyError, TypeError, ValueError):
                problems.append(f"{n} box {j}: bad coordinates")
                continue
            if not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H) or (x2 - x1) < MIN_BOX_PX_REAL or (y2 - y1) < MIN_BOX_PX_REAL:
                problems.append(f"{n} box {j}: outside the {W}x{H} frame or smaller than {MIN_BOX_PX_REAL} px")
                continue
            parsed.append({"class": b["class"], "x1": x1, "y1": y1, "x2": x2, "y2": y2})
            lines.append(pixel_box_to_yolo(parsed[-1], W, H, cid[b["class"]]))
        text = "".join(lines)
        try:
            sl.validate_yolo_text(text, n_classes=len(names))
        except sl.LabelInvalid as e:
            problems += [f"{n}: US-GAN-03 validator: {p}" for p in e.problems]
            continue
        ok[n] = {"status": st, "boxes": parsed, "yolo": text, "notes": it.get("notes") or ""}
    return problems, ok


def import_real(root: str, export_path: str, names: Sequence[str]) -> Dict[str, Any]:
    ex = _load_export(export_path, "AB_POC_REAL_ANNOTATION")
    part = ex.get("partition")
    if part not in ("eval", "train"):
        raise AbPocError(["partition must be eval or train"])
    pm = _rj(os.path.join(root, f"annotate_{part}", "page_manifest.json"))
    problems = []
    if ex.get("experiment_id") != pm["experiment_id"] or ex.get("manifest_sha256") != pm["manifest_sha256"]:
        problems.append("export does not belong to this page manifest")
    if not _named(ex.get("reviewer")):
        problems.append("reviewer must be a named person")
    if not _iso(ex.get("exported_at")):
        problems.append("exported_at is not an ISO date-time")
    frames = {f["name"]: f for f in pm["frames"]}
    pr, ok = validate_real_items(ex.get("items") or [], frames, names)
    problems += pr
    if problems:
        raise AbPocError(problems)
    n, p = _next_record(os.path.join(root, "real_labels", part), "record")
    rec = {"schema": 1, "record": n, "partition": part, "experiment_id": pm["experiment_id"], "imported_at": _now(),
           "export_sha256": sha256_file(export_path), "reviewer": ex["reviewer"], "reviewed_at": ex["exported_at"], "complete": bool(ex.get("complete")),
           "label_status": yr.POC_HUMAN_LABEL, "markers": [yr.POC_HUMAN_LABEL, yr.POC_NOT_PRODUCTION],
           "label_validation": {"validator": yr.POC_LABEL_VALIDATOR, "status": "PASSED"},
           "frames": {k: {**v, "sha256": frames[k]["sha256"], "qc": real_frame_qc(v["boxes"], frames[k]["width"], frames[k]["height"])} for k, v in ok.items()},
           **{k: FIXED_POLICY[k] for k in ("production_use_allowed", "authoritative", "ground_truth")}}
    _write_new(p, _json(rec))
    return {"record": n, "frames": len(ok), "complete": rec["complete"]}


def merged_annotations(root: str, part: str) -> Dict[str, Dict[str, Any]]:
    """Latest record wins per frame."""
    d = os.path.join(root, "real_labels", part)
    out: Dict[str, Dict[str, Any]] = {}
    if os.path.isdir(d):
        for f in sorted(x for x in os.listdir(d) if x.startswith("record_") and x.endswith(".json")):
            r = _rj(os.path.join(d, f))
            for k, v in r["frames"].items():
                out[k] = dict(v, reviewer=r["reviewer"], record=r["record"])
    return out


def erosion_counts(ann: Dict[str, Dict[str, Any]], frames: Sequence[str]) -> Dict[str, int]:
    fr = bx = 0
    for n in frames:
        b = [x for x in (ann.get(n) or {}).get("boxes", []) if x["class"] == EROSION]
        fr += 1 if b else 0
        bx += len(b)
    return {"frames_with_erosion": fr, "erosion_boxes": bx}


def sufficiency(eval_counts: Optional[Dict[str, int]], train_counts: Optional[Dict[str, int]], thr: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    t = dict(DEFAULT_SUFFICIENCY, **(thr or {}))
    fails = []
    if eval_counts is not None:
        if eval_counts["frames_with_erosion"] < t["eval_frames_with_erosion"]:
            fails.append(f"evaluation frames with erosion {eval_counts['frames_with_erosion']} < {t['eval_frames_with_erosion']}")
        if eval_counts["erosion_boxes"] < t["eval_erosion_boxes"]:
            fails.append(f"evaluation erosion boxes {eval_counts['erosion_boxes']} < {t['eval_erosion_boxes']}")
    if train_counts is not None:
        if train_counts["frames_with_erosion"] < t["train_frames_with_erosion"]:
            fails.append(f"training frames with erosion {train_counts['frames_with_erosion']} < {t['train_frames_with_erosion']}")
        if train_counts["erosion_boxes"] < t["train_erosion_boxes"]:
            fails.append(f"training erosion boxes {train_counts['erosion_boxes']} < {t['train_erosion_boxes']}")
    return {"status": INSUFFICIENT_EROSION if fails else "SUFFICIENT", "thresholds": t, "eval": eval_counts, "train": train_counts, "failures": fails}


def _final_frames(root: str, part: str, target: int, ann: Dict[str, Dict[str, Any]]) -> List[str]:
    """Proposed frames first, then reserves, keeping only frames a human labelled or confirmed defect-free (not UNUSABLE)."""
    pm = _rj(os.path.join(root, f"annotate_{part}", "page_manifest.json"))
    order = [f["name"] for f in pm["frames"] if not f["reserve"]] + [f["name"] for f in pm["frames"] if f["reserve"]]
    good = [n for n in order if (ann.get(n) or {}).get("status") in ("HAS_LABELS", "NO_DEFECT_VISIBLE")]
    return good[:target]


def precheck_eval(root: str, thr: Optional[Dict[str, int]] = None) -> Dict[str, Any]:
    ann = merged_annotations(root, "eval")
    final = _final_frames(root, "eval", TARGETS["eval"], ann)
    res = sufficiency(erosion_counts(ann, final), None, thr)
    res.update(frames_considered=len(final), unreviewed=[f["name"] for f in _rj(os.path.join(root, "annotate_eval", "page_manifest.json"))["frames"]
                                                          if f["name"] not in ann])
    return res


def freeze(root: str, inputs_table: Sequence[Dict[str, Any]], names: Sequence[str], thr: Optional[Dict[str, int]] = None,
           synthetic_hashes: Sequence[str] = ()) -> Dict[str, Any]:
    out_p = os.path.join(root, "split_frozen.json")
    if os.path.exists(out_p):
        raise AbPocError(["split is already frozen"])
    ann_e, ann_t = merged_annotations(root, "eval"), merged_annotations(root, "train")
    ev = _final_frames(root, "eval", TARGETS["eval"], ann_e)
    tr = _final_frames(root, "train", TARGETS["train"], ann_t)
    blockers = []
    if len(ev) < TARGETS["eval_min"]:
        blockers.append(f"INSUFFICIENT_LABELLED_EVAL_FRAMES: {len(ev)} < {TARGETS['eval_min']}")
    if len(tr) < TARGETS["train_min"]:
        blockers.append(f"INSUFFICIENT_LABELLED_TRAIN_FRAMES: {len(tr)} < {TARGETS['train_min']}")
    suff = sufficiency(erosion_counts(ann_e, ev), erosion_counts(ann_t, tr), thr)
    if suff["status"] != "SUFFICIENT":
        blockers.insert(0, INSUFFICIENT_EROSION)
    leak = leakage_report(inputs_table, tr, ev, GAP_S, synthetic_hashes)
    if leak["overall"] != "PASS":
        blockers.append("LEAKAGE_CHECK_FAILED: " + ", ".join(c["id"] for c in leak["checks"] if c["status"] == "FAIL"))
    if blockers:
        raise AbPocError(blockers + suff["failures"], blockers[0].split(":")[0])
    tab = {r["name"]: r for r in inputs_table}
    ldir = os.path.join(root, "real_labels", "frames")
    for part, fr, ann in (("eval", ev, ann_e), ("train", tr, ann_t)):
        for n in fr:
            a, stem = ann[n], os.path.splitext(n)[0]
            if a["yolo"]:
                _write_new(os.path.join(ldir, part, stem + ".txt"), a["yolo"])
            _write_new(os.path.join(ldir, part, stem + ".json"), _json({
                "frame": n, "partition": part, "status": a["status"], "boxes_px": a["boxes"], "frame_sha256": a["sha256"],
                "label_sha256": hashlib.sha256(a["yolo"].encode()).hexdigest() if a["yolo"] else None,
                "label_status": yr.POC_HUMAN_LABEL, "markers": [yr.POC_HUMAN_LABEL, yr.POC_NOT_PRODUCTION], "reviewer": a["reviewer"],
                "label_validation": {"validator": yr.POC_LABEL_VALIDATOR, "status": "PASSED"}, "authoritative": False,
                "production_use_allowed": False, "empty_label_means": "a human confirmed no defect (NOT verified-clean ground truth)"}))
    frozen = {"schema": 1, "status": "FROZEN", "purpose": PURPOSE, "frozen_at": _now(), "evaluation": [{"frame": n, "sha256": tab[n]["sha256"], "t": tab[n]["t"]} for n in ev],
              "training": [{"frame": n, "sha256": tab[n]["sha256"], "t": tab[n]["t"]} for n in tr], "sufficiency": suff, "leakage": leak,
              "params_proposed_sha256": sha256_file(os.path.join(root, "params_proposed.json")), "class_names": list(names),
              "gan_images_in_evaluation": 0}
    _write_new(out_p, _json(frozen))
    _lock(out_p)
    return frozen


def status(root: str) -> Dict[str, Any]:
    man = load_manifest(root)
    rec = latest_record(os.path.join(root, "gan_review", "human_review"), "review")
    ldir = os.path.join(root, "gan_labels")
    out = {"experiment_id": man["experiment_id"], "phase": man["phase"], "yolo_training_started": man["yolo_training_started"],
           "gan_review": {"reviewed": rec is not None, "selected": rec["selected"] if rec else [], "rejected": rec["rejected"] if rec else []},
           "gan_boxes_page": os.path.isfile(os.path.join(root, "gan_boxes", "index.html")),
           "gan_labels": sorted(f[:-4] for f in os.listdir(ldir) if f.endswith(".txt")) if os.path.isdir(ldir) else [],
           "gan_qc_page": os.path.isfile(os.path.join(root, "gan_qc", "index.html")),
           "frozen": os.path.isfile(os.path.join(root, "split_frozen.json"))}
    qrec = latest_record(os.path.join(root, "gan_qc", "records"), "qc")
    out["gan_qc"] = {"imported": qrec is not None, "accepted": qrec["accepted"] if qrec else [], "corrected": qrec["corrected"] if qrec else [],
                     "rejected": qrec["rejected"] if qrec else [], "final_usable": qrec["final_usable"] if qrec else [],
                     "final_erosion_boxes": qrec["final_erosion_boxes"] if qrec else 0}
    for part in ("eval", "train"):
        a = merged_annotations(root, part)
        out[part] = {"annotated": len(a), "pages_frames": man["annotation_pages"][part]["frames"],
                     "with_labels": sum(1 for v in a.values() if v["status"] == "HAS_LABELS"), "unusable": sum(1 for v in a.values() if v["status"] == "UNUSABLE")}
    return out


# ----------------------------------------------------------------- CLI
def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m gan.poc.ab_poc", description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init")
    for n in ("import-gan-review", "import-gan-boxes", "import-real", "import-gan-qc"):
        sub.add_parser(n).add_argument("export")
    for n in ("build-gan-boxes", "build-gan-qc", "precheck-eval", "freeze", "freeze-datasets", "status"):
        sub.add_parser(n)
    a = ap.parse_args(argv)
    try:
        if a.cmd == "init":
            inp = load_project_inputs(HERE, inspect_checkpoint=True)
            r = init_experiment(inp)
            print(json.dumps({"root": r["root"], "counts": r["selection"]["counts"], "leakage": r["leakage"]["overall"], "pages": r["pages"]}, indent=2))
            return 0
        root = a.root or latest_root()
        names = list(load_manifest(root)["class_names"])
        if a.cmd == "import-gan-review":
            r = import_gan_review(root, a.export)
        elif a.cmd == "build-gan-boxes":
            r = build_gan_boxes(root)
        elif a.cmd == "import-gan-boxes":
            r = import_gan_boxes(root, a.export, names)
        elif a.cmd == "build-gan-qc":
            from . import ab_poc_qc
            r = ab_poc_qc.build_gan_qc(root)
        elif a.cmd == "freeze-datasets":
            from . import ab_poc_qc
            r = ab_poc_qc.freeze_datasets(root)
        elif a.cmd == "import-gan-qc":
            from . import ab_poc_qc
            r = ab_poc_qc.import_gan_qc(root, a.export, names)
        elif a.cmd == "import-real":
            r = import_real(root, a.export, names)
        elif a.cmd == "precheck-eval":
            r = precheck_eval(root)
            print(json.dumps(r, indent=2))
            return 0 if r["status"] == "SUFFICIENT" else 2
        elif a.cmd == "freeze":
            inp = load_project_inputs(HERE)
            tab = _rj(os.path.join(root, "real_selection", "selection_proposal.json"))["frame_table"]
            r = freeze(root, tab, names, synthetic_hashes=inp["synthetic_hashes"])
        else:
            r = status(root)
        print(json.dumps(r, indent=2, default=str))
        return 0
    except AbPocError as ex:
        print(json.dumps({"error": ex.code or "AB_POC_INVALID", "problems": ex.problems}, indent=2), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
