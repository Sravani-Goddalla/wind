"""SYNGEN V2 Phase 1 (POC_DEMO_NOT_PRODUCTION). No download, no diffusion, no training.

1A  BLADE_DEFECT_LABEL_GUIDELINE_V2_DRAFT (status PROJECT_REVIEW_REQUIRED): visual examples from REAL training-side frames,
    each shown as A = one region box and B = tight localised boxes, plus a convention review page (nothing pre-selected).
1B  Mask-controlled synthetic candidates: a real human-labelled erosion patch (training frames) is transferred into a
    human-consensus healthy blade crop (training frames) by OpenCV Poisson seamless cloning restricted to an explicit saved mask,
    then hard-composited so every pixel outside the mask is byte-identical to the source. YOLO boxes are derived from the mask.

Never reads/writes labels as ground truth, never touches the frozen A/B experiment (read-only), never uses evaluation frames.
"""
from __future__ import annotations

import hashlib
import html as _html
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import synthetic_labels as sl
from . import ab_poc as ab
from . import ab_train as at

AB_ROOT = os.path.join(ab.HERE, "gan_data", "yolo_ab_poc_20261126T054254Z")
CROP_REVIEW = os.path.join(ab.HERE, "gan_data", "crop_review")
CSET = os.path.join(CROP_REVIEW, "candidates", "cset_6ec0b49164e3")
GUIDE_ID, GUIDE_STATUS = "BLADE_DEFECT_LABEL_GUIDELINE_V2_DRAFT", "PROJECT_REVIEW_REQUIRED"
MARKERS = ["SYNTHETIC", "POC_DEMO_NOT_PRODUCTION", "NOT_GROUND_TRUTH"]
CROP = 512
MIN_BOX = 12
EROSION_ID = 2
SIZE_CLASSES = {"small": (0, 90), "medium": (90, 250), "large": (250, 10 ** 9)}


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_arr(a: np.ndarray) -> str:
    return sha_bytes(np.ascontiguousarray(a).tobytes())


def _font(n):
    try:
        return ImageFont.truetype("arial.ttf", n)
    except Exception:
        return ImageFont.load_default()


# ----------------------------------------------------------------- shared inputs (all read-only, all training-side)
def training_frames() -> Dict[str, Dict[str, Any]]:
    split = ab._rj(os.path.join(AB_ROOT, "split_frozen.json"))
    ev = {f["frame"] for f in split["evaluation"]}
    out = {}
    for f in split["training"]:
        assert f["frame"] not in ev
        m = ab._rj(os.path.join(AB_ROOT, "real_labels", "frames", "train", os.path.splitext(f["frame"])[0] + ".json"))
        out[f["frame"]] = {"sha256": f["sha256"], "t": f["t"], "boxes": m["boxes_px"], "label_status": m["label_status"]}
    return out


def eval_frames() -> List[str]:
    return [f["frame"] for f in ab._rj(os.path.join(AB_ROOT, "split_frozen.json"))["evaluation"]]


def load_frame(name: str, sha: str) -> np.ndarray:
    p = os.path.join(at.ORIGINALS_DIR, name)
    b = open(p, "rb").read()
    if sha_bytes(b) != sha:
        raise ab.AbPocError([f"{name}: original changed or missing"], "ORIGINAL_CHANGED")
    return cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)        # BGR


def consensus_crops() -> Dict[str, List[Dict[str, Any]]]:
    """Crops where BOTH reviewers' latest verdicts agree (recorded under BLADE_EROSION_REVIEW_V1, itself PROJECT_REVIEW_REQUIRED)."""
    cm = ab._rj(os.path.join(CSET, "candidate_manifest.json"))
    cmap = {c["crop_id"]: c for c in cm["crops"]}
    last: Dict[str, Dict[str, str]] = {}
    for line in open(os.path.join(CROP_REVIEW, "audit", "crop_review_log.jsonl"), encoding="utf-8"):
        if line.strip():
            e = json.loads(line)
            if "verdict" in e:
                last.setdefault(e["crop_id"], {})[e["reviewer"]] = e["verdict"]
    out: Dict[str, List[Dict[str, Any]]] = {"healthy_blade_verified": [], "erosion_blade_verified": [], "disagreement": []}
    for cid, d in sorted(last.items()):
        c = dict(cmap[cid], reviewers=d)
        vs = set(d.values())
        if len(d) >= 2 and len(vs) == 1 and next(iter(vs)) in out:
            out[next(iter(vs))].append(c)
        elif len(vs) > 1:
            out["disagreement"].append(c)
    return out


# ----------------------------------------------------------------- pixel helpers
def defect_mask(bgr: np.ndarray, k: int = 41, dl: float = 14.0, db: float = 8.0) -> np.ndarray:
    """Pixels clearly darker or more brown/orange than the local blade background (Lab). Used for (1) the illustrative tight boxes
    of convention B and (2) the donor erosion mask. A pixel-contrast heuristic - it labels nothing."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.int16)
    L, B = lab[..., 0], lab[..., 2]
    kk = k if k % 2 else k + 1
    bgL = cv2.medianBlur(lab[..., 0].astype(np.uint8), kk).astype(np.int16)
    bgB = cv2.medianBlur(lab[..., 2].astype(np.uint8), kk).astype(np.int16)
    m = (((bgL - L) > dl) | ((B - bgB) > db)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m, 8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if st[i, cv2.CC_STAT_AREA] >= 40:
            keep[lab_ == i] = 1
    return keep


def blade_region(bgr: np.ndarray, erode: int = 10) -> np.ndarray:
    """Bright, low-chroma pixels (white/grey blade coating), eroded so masks stay well inside the blade."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.int16)
    chroma = np.abs(lab[..., 1] - 128) + np.abs(lab[..., 2] - 128)
    m = ((lab[..., 0] > 140) & (chroma < 22)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    return cv2.erode(m, np.ones((erode * 2 + 1, erode * 2 + 1), np.uint8))


def boxes_from_mask(mask: np.ndarray, min_px: int = MIN_BOX) -> Dict[str, Any]:
    """Convention B (tight): one box per connected component with both sides >= min_px. Convention A (region): one union box."""
    n, lab_, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    tight, dropped = [], []
    for i in range(1, n):
        x, y, w, h = (int(st[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
        (tight if w >= min_px and h >= min_px else dropped).append([x, y, x + w, y + h])
    ys, xs = np.nonzero(mask)
    region = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None
    return {"tight": tight, "region": region, "dropped_small_components": dropped}


def yolo_text(boxes: Sequence[Sequence[float]], w: int, h: int, cls: int = EROSION_ID) -> str:
    return "".join(f"{cls} {(b[0] + b[2]) / 2 / w:.6f} {(b[1] + b[3]) / 2 / h:.6f} {(b[2] - b[0]) / w:.6f} {(b[3] - b[1]) / h:.6f}\n" for b in boxes)


def size_class(mask: np.ndarray) -> str:
    r = boxes_from_mask(mask)["region"]
    s = ((r[2] - r[0]) * (r[3] - r[1])) ** 0.5 if r else 0
    return next(k for k, (lo, hi) in SIZE_CLASSES.items() if lo <= s < hi)


def composite(source: np.ndarray, blended: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Hard composite: only mask pixels come from the blend; everything else is the source, byte for byte."""
    out = source.copy()
    m = mask > 0
    out[m] = blended[m]
    return out


def outside_identical(source: np.ndarray, out: np.ndarray, mask: np.ndarray) -> bool:
    m = mask == 0
    return bool(np.array_equal(source[m], out[m]))


# ----------------------------------------------------------------- 1A guideline package
def _draw_panel(img_bgr, boxes, color, title, dashed=False, width=2):
    im = Image.fromarray(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(im)
    for b in boxes:
        d.rectangle(b, outline=color, width=width)
    d.rectangle([0, 0, im.width, 22], fill=(0, 0, 0))
    d.text((4, 3), title, fill=(255, 255, 255), font=_font(14))
    return im


def _clip_boxes(boxes, x0, y0, size=CROP):
    out = []
    for b in boxes:
        x1, y1, x2, y2 = max(b["x1"], x0) - x0, max(b["y1"], y0) - y0, min(b["x2"], x0 + size) - x0, min(b["y2"], y0 + size) - y0
        if x2 - x1 >= MIN_BOX and y2 - y1 >= MIN_BOX:
            out.append([x1, y1, x2, y2])
    return out


def blade_surface(bgr: np.ndarray) -> np.ndarray:
    """Filled blade surface (holes such as streaks included), shrunk away from the blade outline so silhouette edges are excluded."""
    b = blade_region(bgr, erode=0)
    b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, np.ones((41, 41), np.uint8))
    n, lab_, st, _ = cv2.connectedComponentsWithStats((1 - b).astype(np.uint8), 4)
    h, w = b.shape
    for i in range(1, n):                                # fill holes that do not touch the crop border
        x, y, ww, hh = st[i, 0], st[i, 1], st[i, 2], st[i, 3]
        if x > 0 and y > 0 and x + ww < w and y + hh < h:
            b[lab_ == i] = 1
    return cv2.erode(b, np.ones((15, 15), np.uint8))


def _tight_in(crop, regions):
    m = defect_mask(crop) & blade_surface(crop)
    n, lab_, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for i in range(1, n):                                # long thin full-height lines are blade/tower outlines, not defects
        if st[i, cv2.CC_STAT_HEIGHT] > 0.85 * crop.shape[0] and st[i, cv2.CC_STAT_WIDTH] < 25:
            m[lab_ == i] = 0
    keep = np.zeros_like(m)
    for r in regions:
        x1, y1, x2, y2 = (int(round(v)) for v in r)
        keep[y1:y2, x1:x2] = m[y1:y2, x1:x2]
    return boxes_from_mask(keep)["tight"]


def base_predictions_on_training_tiles(out_dir: str) -> List[Dict[str, Any]]:
    p = os.path.join(out_dir, "predictions_BASE_training_tiles.json")
    if os.path.exists(p):
        return ab._rj(p)["predictions"]
    imgs = [l.strip() for l in open(os.path.join(AB_ROOT, "dataset_A_REAL_ONLY", "train.txt"), encoding="utf-8") if l.strip()]
    w = os.path.join(ab.HERE, "best_data_patch_v8s.pt")
    assert ab.sha256_file(w) == at.BASE_SHA
    preds = [q for q in at.predict(w, imgs) if q["conf"] >= 0.25]
    ab._write_new(p, ab._json({"model": at.BASE_VERSION, "weights_sha256": at.BASE_SHA, "conf_min": 0.25, "tiles": len(imgs),
                               "purpose": "taxonomy illustration only - model suggestions are NOT labels", "predictions": preds}))
    return preds


def build_guideline(root: str) -> Dict[str, Any]:
    gd = os.path.join(root, "guideline_v2")
    if os.path.exists(gd):
        raise ab.AbPocError(["guideline_v2 already exists (write-once)"])
    os.makedirs(os.path.join(gd, "examples"))
    tf = training_frames()
    cons = consensus_crops()
    names = list(ab.load_manifest(AB_ROOT)["class_names"])
    preds = base_predictions_on_training_tiles(gd)
    # model predictions in frame coordinates (training tiles only)
    mp = []
    for q in preds:
        stem, key = os.path.splitext(q["tile"])[0].rsplit("__", 1)
        x0, y0 = at_xy(key)
        mp.append({"frame": stem + ".png", "cls": names[q["cls"]], "conf": round(q["conf"], 3),
                   "box": [q["box"][0] + x0, q["box"][1] + y0, q["box"][2] + x0, q["box"][3] + y0]})
    frames_cache: Dict[str, np.ndarray] = {}

    def frame(n):
        if n not in frames_cache:
            frames_cache[n] = load_frame(n, tf[n]["sha256"])
        return frames_cache[n]

    def overlaps_human(fr, b):
        return any(_inter(b, [h["x1"], h["y1"], h["x2"], h["y2"]]) > 0 for h in tf[fr]["boxes"])

    examples = []
    # (1) likely erosion: two-reviewer erosion consensus crops (training frames), with the existing human PoC boxes as convention A
    ero = sorted((c for c in cons["erosion_blade_verified"] if c["frame_name"] in tf), key=lambda c: c["crop_id"])
    scored = []
    for c in ero:
        x0, y0 = c["crop_xyxy"][:2]
        hb = _clip_boxes(tf[c["frame_name"]]["boxes"], x0, y0)
        scored.append((-sum((b[2] - b[0]) * (b[3] - b[1]) for b in hb), c["crop_id"], c, hb))
    for _, _, c, hb in sorted(scored)[:4]:
        x0, y0 = c["crop_xyxy"][:2]
        examples.append({"category": "LIKELY_EROSION", "frame": c["frame_name"], "xy": [x0, y0], "region_boxes": hb, "region_source": "existing human PoC erosion boxes",
                         "evidence": f"two reviewers ({', '.join(sorted(c['reviewers']))}) both chose erosion_blade_verified for crop {c['crop_id']} "
                                     "(guideline V1, PROJECT_REVIEW_REQUIRED)",
                         "model_view": [f"{q['cls']} {q['conf']:.2f}" for q in mp if q["frame"] == c["frame_name"] and _inter(q["box"], [x0, y0, x0 + CROP, y0 + CROP]) > 0][:6]})
    # (2) likely corrosion/staining: production-model 'corrosion' (conf >= 0.5) where NO human drew erosion
    # conf >= 0.25: on the training tiles 111 of 118 corrosion suggestions lie INSIDE human erosion boxes and none outside reaches 0.5
    corr = sorted((q for q in mp if q["cls"] == "corrosion" and q["conf"] >= 0.25 and not overlaps_human(q["frame"], q["box"])), key=lambda q: -q["conf"])
    used = []
    for q in corr:
        cx, cy = (q["box"][0] + q["box"][2]) / 2, (q["box"][1] + q["box"][3]) / 2
        if any(u[0] == q["frame"] and abs(u[1] - cx) < CROP and abs(u[2] - cy) < CROP for u in used):
            continue
        x0 = int(min(max(cx - CROP / 2, 0), ab.FRAME_W - CROP))
        y0 = int(min(max(cy - CROP / 2, 0), 2048 - CROP))
        grp = [r for r in mp if r["frame"] == q["frame"] and r["cls"] == "corrosion" and r["conf"] >= 0.25 and _inter(r["box"], [x0, y0, x0 + CROP, y0 + CROP]) > 0]
        reg = [min(r["box"][0] for r in grp) - x0, min(r["box"][1] for r in grp) - y0, max(r["box"][2] for r in grp) - x0, max(r["box"][3] for r in grp) - y0]
        reg = [max(0, reg[0] - 8), max(0, reg[1] - 8), min(CROP, reg[2] + 8), min(CROP, reg[3] + 8)]
        examples.append({"category": "LIKELY_CORROSION_OR_STAINING", "frame": q["frame"], "xy": [x0, y0], "region_boxes": [reg],
                         "region_source": "illustrative region around the production model's corrosion suggestions (NOT a label)",
                         "evidence": f"LOW-CONFIDENCE: production model predicts corrosion ({q['conf']:.2f}) where the human PoC annotator drew NO erosion box "
                                     "(only 6 such suggestions exist on the training tiles; none >= 0.5)",
                         "model_view": [f"{r['cls']} {r['conf']:.2f}" for r in grp][:6]})
        used.append((q["frame"], cx, cy))
        if len(used) == 4:
            break
    # (3) ambiguous: same pixels, human PoC label = erosion, production model = corrosion
    amb = []
    for fr in sorted(tf):
        for h in tf[fr]["boxes"]:
            hb = [h["x1"], h["y1"], h["x2"], h["y2"]]
            cs = [q for q in mp if q["frame"] == fr and q["cls"] == "corrosion" and q["conf"] >= 0.4 and _inter(q["box"], hb) / max(at_area(q["box"]), 1) > 0.5]
            if cs and (hb[3] - hb[1]) < 1800:
                amb.append((-max(q["conf"] for q in cs), fr, hb, cs))
    seen = set()
    for _, fr, hb, cs in sorted(amb, key=lambda r: (r[0], r[1])):
        if fr in seen:
            continue
        cx, cy = (hb[0] + hb[2]) / 2, (hb[1] + hb[3]) / 2
        x0 = int(min(max(cx - CROP / 2, 0), ab.FRAME_W - CROP))
        y0 = int(min(max(cy - CROP / 2, 0), 2048 - CROP))
        examples.append({"category": "AMBIGUOUS_EROSION_VS_CORROSION", "frame": fr, "xy": [x0, y0], "region_boxes": _clip_boxes(tf[fr]["boxes"], x0, y0),
                         "region_source": "existing human PoC erosion boxes",
                         "evidence": f"human PoC label says erosion; the production model says corrosion ({max(q['conf'] for q in cs):.2f}) on the same pixels",
                         "model_view": [f"{q['cls']} {q['conf']:.2f}" for q in cs][:6]})
        seen.add(fr)
        if len(seen) == 4:
            break
    # render: crop | A region | B tight
    for i, ex in enumerate(examples, 1):
        x0, y0 = ex["xy"]
        crop = frame(ex["frame"])[y0:y0 + CROP, x0:x0 + CROP].copy()
        tight = _tight_in(crop, ex["region_boxes"])
        ex["tight_boxes"] = tight
        ex["tight_source"] = "pixel-contrast components on the blade surface inside the region (automatic illustration, NOT a label)"
        p0 = _draw_panel(crop, [], None, "real crop (training frame)")
        pa = _draw_panel(crop, ex["region_boxes"], (0, 220, 0), f"A: one region box ({len(ex['region_boxes'])})", width=3)
        pb = _draw_panel(crop, tight, (255, 60, 200), f"B: tight boxes ({len(tight)})")
        sheet = Image.new("RGB", (CROP * 3 + 12, CROP + 70), (255, 255, 255))
        for k, p in enumerate((p0, pa, pb)):
            sheet.paste(p, (k * (CROP + 6), 0))
        d = ImageDraw.Draw(sheet)
        d.text((6, CROP + 6), f"#{i} {ex['category']} - {ex['frame']} @ {x0},{y0}", fill=(176, 0, 32), font=_font(16))
        d.text((6, CROP + 28), ex["evidence"][:170], fill=(40, 40, 40), font=_font(13))
        d.text((6, CROP + 48), f"{GUIDE_ID} - {GUIDE_STATUS} - illustrations only; no existing label is changed", fill=(120, 120, 120), font=_font(12))
        ex["id"] = f"EX{i:02d}"
        ex["image"] = f"examples/{ex['id']}_{ex['category']}.png"
        sheet.save(os.path.join(gd, ex["image"]))
    man = {"schema": 1, "guideline": GUIDE_ID, "status": GUIDE_STATUS, "created_at": _now(), "purpose": "POC_DEMO_NOT_PRODUCTION",
           "sources": "training-side frames of the frozen A/B experiment only; no evaluation frame is shown", "existing_labels_changed": False,
           "examples": examples, "counts": {c: sum(1 for e in examples if e["category"] == c) for c in
                                             ("LIKELY_EROSION", "LIKELY_CORROSION_OR_STAINING", "AMBIGUOUS_EROSION_VS_CORROSION")}}
    ab._write_new(os.path.join(gd, "guideline_manifest.json"), ab._json(man))
    ab._write_new(os.path.join(gd, f"{GUIDE_ID}.md"), guideline_md(man))
    ab._write_new(os.path.join(gd, "convention_review.html"), convention_page(man))
    return {"dir": gd, "examples": len(examples), "counts": man["counts"]}


def at_xy(key):
    r, c = int(key[1:key.index("c")]), int(key[key.index("c") + 1:])
    return c * ab.TILE, r * ab.TILE


def at_area(b):
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


QUESTIONS = [
    ("box_style", "Box convention for erosion", [("A_REGION", "A: one box around the whole affected region"),
                                                 ("B_TIGHT", "B: one tight box per visible defect / streak"),
                                                 ("A_AND_B_SEPARATE", "Both: tight defect boxes AND a separate region class"),
                                                 ("NEEDS_DOMAIN_EXPERT", "Cannot decide without a Suzlon blade expert")]),
    ("brown_streaks", "Brown / rust-coloured streaks on the blade surface are", [("EROSION", "erosion"), ("CORROSION", "corrosion"),
                                                                                 ("STAINING_NOT_A_DEFECT", "staining / dirt, not a defect"),
                                                                                 ("NEW_CLASS", "a separate class (name it in the notes)"),
                                                                                 ("NEEDS_DOMAIN_EXPERT", "needs a Suzlon blade expert")]),
    ("tile_rule", "A defect crossing a 1024 px tile edge", [("KEEP_CLIPPED_PARTS", "keep each clipped part >= 12 px (current A/B rule)"),
                                                            ("KEEP_IF_50PCT", "keep only the part with >= 50% of the box"),
                                                            ("NEEDS_DISCUSSION", "needs discussion")]),
    ("min_size", "Smallest defect worth a box (frame pixels)", [("12", ">= 12 px"), ("24", ">= 24 px"), ("48", ">= 48 px"), ("NEEDS_DISCUSSION", "needs discussion")]),
]
EX_CHOICES = ["EROSION", "CORROSION", "STAINING_NOT_A_DEFECT", "OTHER_DEFECT", "NO_DEFECT", "CANNOT_TELL"]


def guideline_md(man) -> str:
    lines = [f"# {GUIDE_ID}", "", f"**status: {GUIDE_STATUS}** - POC_DEMO_NOT_PRODUCTION - not an engineering standard, not domain-expert approved.", "",
             "Purpose: decide the project's erosion label convention BEFORE more labels or synthetic data are made. The A/B POC showed that "
             "the human PoC boxes are region-style (median 78 x 212 px, p90 306 x 946 px in frame pixels) while every model boxes single "
             "streaks, and that the production model calls many of the same brown streaks *corrosion*.", "",
             "## The two box conventions", "",
             "| | A: one region box | B: tight localised boxes |", "|---|---|---|",
             "| What | one box around the whole affected area | one box per visible streak / patch |",
             "| Matches | the existing PoC labels | how the models currently predict |",
             "| Pros | fast to draw; good for 'is this area affected?' | consistent extent; trains localisation; IoU-based metrics are meaningful |",
             "| Cons | box extent is subjective, so IoU 0.5 is hard to reach; boxes split across tiles | slower to draw; many small boxes; needs a minimum size |",
             "", "## Examples (real training-side images; panels: crop | A | B)", "",
             "Convention A boxes are the existing human PoC erosion boxes where they exist. Convention B boxes are an automatic pixel-contrast "
             "illustration. **No illustration is a label, and no existing label was changed.** Model-class text is shown only to explain the "
             "taxonomy question.", ""]
    for e in man["examples"]:
        lines += [f"### {e['id']} - {e['category']}", f"![{e['id']}]({e['image']})", "", f"- frame `{e['frame']}` at {e['xy']}",
                  f"- evidence: {e['evidence']}", f"- A: {len(e['region_boxes'])} region box(es) ({e['region_source']})",
                  f"- B: {len(e['tight_boxes'])} tight box(es) ({e['tight_source']})",
                  f"- production model view: {', '.join(e['model_view']) or 'nothing at conf >= 0.25'}", ""]
    lines += ["## Decisions requested (convention_review.html)", ""] + [f"- **{q[1]}**: " + " / ".join(c[0] for c in q[2]) for q in QUESTIONS] + [
        "- For every example: EROSION / CORROSION / STAINING_NOT_A_DEFECT / OTHER_DEFECT / NO_DEFECT / CANNOT_TELL", "",
        "Nothing is pre-selected. A named reviewer and role are required. The export is a proposal; the status stays "
        f"{GUIDE_STATUS} until the project owner and a Suzlon blade expert approve a version.", "",
        "Related: `gan/review/guidelines/blade_erosion_review_v1.md` (crop-level verdict guideline, also PROJECT_REVIEW_REQUIRED)."]
    return "\n".join(lines) + "\n"


def convention_page(man) -> str:
    e = _html.escape
    qs = "".join(f"<fieldset><legend>{e(t)}</legend>" + "".join(f"<label><input type='radio' name='q_{k}' value='{e(v)}'> {e(d)}</label><br>" for v, d in ch)
                 + "</fieldset>" for k, t, ch in QUESTIONS)
    exs = "".join(f"<div class='ex' data-id='{e(x['id'])}'><h3>{e(x['id'])} - {e(x['category'])}</h3><img src='{e(x['image'])}' style='max-width:100%'>"
                  f"<p><small>{e(x['evidence'])}<br>model view: {e(', '.join(x['model_view']) or 'none')}</small></p><fieldset><legend>What is this?</legend>"
                  + "".join(f"<label><input type='radio' name='x_{e(x['id'])}' value='{c}'> {c}</label> " for c in EX_CHOICES)
                  + "<br><label>Which convention fits this example better? <select><option value=''>-</option><option>A_REGION</option><option>B_TIGHT</option>"
                    "<option>EITHER</option></select></label><br><textarea rows='2' cols='90' placeholder='notes'></textarea></fieldset></div>" for x in man["examples"])
    meta = {"guideline": GUIDE_ID, "status": GUIDE_STATUS, "questions": [q[0] for q in QUESTIONS], "examples": [x["id"] for x in man["examples"]],
            "reserved": sorted(sl.RESERVED_REVIEWERS)}
    js = """const META=%s;
function exportIt(){var rv=document.getElementById('rv').value.trim(),role=document.getElementById('role').value.trim(),p=[];
if(rv.length<2||!/[A-Za-z]/.test(rv)||META.reserved.indexOf(rv.toLowerCase())>=0){p.push('Enter your full name.');}
if(!role){p.push('Enter your role (e.g. blade inspection engineer, ML engineer).');}
var ans={};META.questions.forEach(function(q){var s=document.querySelector('input[name=q_'+q+']:checked');if(!s){p.push('Answer: '+q);}else{ans[q]=s.value;}});
var exs=[];document.querySelectorAll('.ex').forEach(function(el){var id=el.dataset.id,s=el.querySelector('input[type=radio]:checked');
 exs.push({id:id,classification:s?s.value:null,convention:el.querySelector('select').value||null,notes:el.querySelector('textarea').value.trim()});});
var box=document.getElementById('problems');if(p.length){box.textContent=p.join('\\n');return;}box.textContent='';
var now=new Date().toISOString();var out={schema:1,kind:'LABEL_CONVENTION_REVIEW',guideline:META.guideline,guideline_status:META.status,reviewer:rv,role:role,
 exported_at:now,answers:ans,examples:exs,general_notes:document.getElementById('gn').value.trim(),is_proposal_only:true};
var a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'}));
a.download='label_convention_review_'+now.replace(/[:.]/g,'-')+'.json';a.click();}""" % json.dumps(meta)
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>" + GUIDE_ID + "</title><style>body{font-family:sans-serif;margin:16px;max-width:1650px}"
            "h1{color:#b00}.ex{border:1px solid #bbb;padding:8px;margin:12px 0}fieldset{margin:6px 0}#problems{color:#b00;white-space:pre-line}"
            ".bar{position:sticky;top:0;background:#fff;padding:6px;border-bottom:2px solid #b00;z-index:2}</style></head><body>"
            f"<h1>{GUIDE_ID}<br>status: {GUIDE_STATUS}</h1><p><b>POC_DEMO_NOT_PRODUCTION.</b> Choose the intended project convention. Nothing is "
            "pre-selected. Panels per example: real crop | A: one region box | B: tight boxes. A boxes are existing human PoC boxes where they "
            "exist; B boxes and corrosion regions are automatic illustrations, <b>not labels</b>. No existing label is changed by this page.</p>"
            "<div class='bar'><label>Reviewer (full name) <input id='rv' size='26'></label> <label>Role <input id='role' size='30'></label> "
            "<button onclick='exportIt()'>Export review JSON</button><div id='problems'></div></div><h2>Project convention</h2>" + qs
            + "<label>General notes<br><textarea id='gn' rows='3' cols='110'></textarea></label><h2>Examples</h2>" + exs
            + f"<script>{js}</script></body></html>")


# ----------------------------------------------------------------- 1B mask-controlled candidates
def donor_patches(tf, max_side: int = 440) -> List[Dict[str, Any]]:
    """Real human-labelled erosion boxes from training frames -> donor patch + donor defect mask (pixel contrast inside the box)."""
    out = []
    for fr in sorted(tf):
        img = None
        for i, b in enumerate(tf[fr]["boxes"]):
            if b["class"] != ab.EROSION:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in (b["x1"], b["y1"], b["x2"], b["y2"]))
            w, h = x2 - x1, y2 - y1
            if w < 24 or h < 24:
                continue
            if w > max_side or h > max_side:             # central window of a very large region box
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                x1, x2 = cx - min(w, max_side) // 2, cx - min(w, max_side) // 2 + min(w, max_side)
                y1, y2 = cy - min(h, max_side) // 2, cy - min(h, max_side) // 2 + min(h, max_side)
            img = img if img is not None else load_frame(fr, tf[fr]["sha256"])
            ctx = 40                                       # background estimate needs context around the box
            X1, Y1, X2, Y2 = max(0, x1 - ctx), max(0, y1 - ctx), min(ab.FRAME_W, x2 + ctx), min(ab.FRAME_H, y2 + ctx)
            m = defect_mask(img[Y1:Y2, X1:X2])[y1 - Y1:y2 - Y1, x1 - X1:x2 - X1]
            frac = float(m.mean())
            if frac < 0.01 or frac > 0.6:
                continue
            m = cv2.dilate(m, np.ones((5, 5), np.uint8))   # small blend margin around each streak
            ys, xs = np.nonzero(m)
            px1, py1, px2, py2 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
            patch = img[y1 + py1:y1 + py2, x1 + px1:x1 + px2].copy()
            mm = m[py1:py2, px1:px2].copy()
            if min(mm.shape) < MIN_BOX or max(mm.shape) > CROP - 40:
                continue
            out.append({"frame": fr, "frame_sha256": tf[fr]["sha256"], "box_index": i, "patch_xyxy": [int(x1 + px1), int(y1 + py1), int(x1 + px2), int(y1 + py2)],
                        "patch": patch, "mask": mm, "size_class": size_class(mm), "defect_fraction": round(frac, 3)})
    return out


def place(blade: np.ndarray, mask: np.ndarray, rng: np.random.Generator, zone: Tuple[int, int], tries: int = 400) -> Optional[Tuple[int, int]]:
    """Top-left offset so that the WHOLE mask lies on the eroded blade region and >= 8 px from the crop border; zone = (col, row) of a 3x3 grid."""
    h, w = mask.shape
    H, W = blade.shape
    zx, zy = zone
    xs = (max(8, int(W * zx / 3) - w // 2), min(W - w - 8, int(W * (zx + 1) / 3) - w // 2))
    ys = (max(8, int(H * zy / 3) - h // 2), min(H - h - 8, int(H * (zy + 1) / 3) - h // 2))
    if xs[0] > xs[1] or ys[0] > ys[1]:
        return None
    on = mask > 0
    for _ in range(tries):
        x, y = int(rng.integers(xs[0], xs[1] + 1)), int(rng.integers(ys[0], ys[1] + 1))
        if blade[y:y + h, x:x + w][on].all():
            return x, y
    return None


ZONES = {(0, 0): "upper-left", (1, 0): "upper-centre", (2, 0): "upper-right", (0, 1): "mid-left", (1, 1): "centre", (2, 1): "mid-right",
         (0, 2): "lower-left", (1, 2): "lower-centre", (2, 2): "lower-right"}


def qc(source, out, full_mask, donor_mask_on_dst, blade) -> Dict[str, Any]:
    m = full_mask > 0
    lab_s = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab_o = cv2.cvtColor(out, cv2.COLOR_BGR2LAB).astype(np.float32)
    change = float(np.abs(lab_o[..., 0] - lab_s[..., 0])[m].mean())
    ring = (cv2.dilate(full_mask, np.ones((5, 5), np.uint8)) > 0) & ~(cv2.erode(full_mask, np.ones((5, 5), np.uint8)) > 0)
    g = lambda im: np.hypot(cv2.Sobel(im, cv2.CV_32F, 1, 0), cv2.Sobel(im, cv2.CV_32F, 0, 1))
    seam = float(g(lab_o[..., 0])[ring].mean() / max(g(lab_s[..., 0])[ring].mean(), 1e-3))
    sat = float((np.abs(lab_o[..., 1] - 128) + np.abs(lab_o[..., 2] - 128))[m].mean())
    on_blade = float((blade[m] > 0).mean())
    flags = []
    if not outside_identical(source, out, full_mask):
        flags.append("OUTSIDE_MASK_CHANGED")
    if change < 4:
        flags.append("LOW_VISIBLE_CHANGE")
    if seam > 2.5:
        flags.append("SEAM_GRADIENT_HIGH")
    if on_blade < 0.98:
        flags.append("MASK_OFF_BLADE")
    if sat > 40:
        flags.append("COLOUR_SATURATION_HIGH")
    return {"outside_mask_identical": outside_identical(source, out, full_mask), "mean_abs_L_change_in_mask": round(change, 2),
            "seam_gradient_ratio": round(seam, 3), "mean_chroma_in_mask": round(sat, 2), "mask_on_blade_fraction": round(on_blade, 4),
            "flags": flags, "note": "automatic QC flags only; a named human decides"}


def build_candidates(root: str, n_target: int = 15, seed: int = 20261201) -> Dict[str, Any]:
    cd = os.path.join(root, "phase1b_mask_blend")
    if os.path.exists(cd):
        raise ab.AbPocError(["phase1b_mask_blend already exists (write-once)"])
    tf = training_frames()
    evs = set(eval_frames())
    cons = consensus_crops()
    sources = []
    for c in cons["healthy_blade_verified"]:
        if c["frame_name"] not in tf:
            continue
        x0, y0, x1, y1 = c["crop_xyxy"]
        if any(_inter([x0, y0, x1, y1], [b["x1"], b["y1"], b["x2"], b["y2"]]) > 0 for b in tf[c["frame_name"]]["boxes"]):
            continue                                       # never use a crop that touches a human erosion box
        sources.append(c)
    sources.sort(key=lambda c: c["crop_id"])
    donors = donor_patches(tf)
    by_size = {k: [d for d in donors if d["size_class"] == k] for k in SIZE_CLASSES}
    rng = np.random.default_rng(seed)
    plan_sizes = (["small", "medium", "large"] * 10)[:n_target]
    zones = list(ZONES)
    os.makedirs(cd)
    cands, skipped, src_cache = [], [], {}
    for k, sc in enumerate(plan_sizes):
        pool = by_size[sc]
        if not pool:
            skipped.append({"slot": k, "size": sc, "reason": "no donor of this size"})
            continue
        src = sources[k % len(sources)]
        donor = pool[(k // 3) % len(pool)]
        if src["frame_name"] not in src_cache:
            src_cache[src["frame_name"]] = load_frame(src["frame_name"], src["source_sha256"])
        x0, y0, x1, y1 = src["crop_xyxy"]
        source = src_cache[src["frame_name"]][y0:y1, x0:x1].copy()
        blade = blade_region(source)
        zone = zones[(k * 4) % len(zones)]
        pos = None
        for dz in range(len(zones)):
            z = zones[(zones.index(zone) + dz) % len(zones)]
            pos = place(blade, donor["mask"], rng, z)
            if pos:
                zone = z
                break
        if pos is None:
            skipped.append({"slot": k, "size": sc, "source": src["crop_id"], "reason": "mask does not fit on the blade region"})
            continue
        px, py = pos
        h, w = donor["mask"].shape
        full_mask = np.zeros(source.shape[:2], np.uint8)
        full_mask[py:py + h, px:px + w] = donor["mask"] * 255
        flag = cv2.MIXED_CLONE if k % 2 else cv2.NORMAL_CLONE
        center = (px + w // 2, py + h // 2)
        blended = cv2.seamlessClone(donor["patch"], source, donor["mask"] * 255, center, flag)
        out = composite(source, blended, full_mask)
        q = qc(source, out, full_mask, donor["mask"], blade)
        bx = boxes_from_mask(full_mask)
        tight_txt, region_txt = yolo_text(bx["tight"], CROP, CROP), yolo_text([bx["region"]], CROP, CROP)
        val = {}
        for name, txt in (("tight", tight_txt), ("region", region_txt)):
            try:
                sl.validate_yolo_text(txt, n_classes=5, expected_class_id=EROSION_ID)
                val[name] = "PASSED"
            except sl.LabelInvalid as e:
                val[name] = "FAILED: " + "; ".join(e.problems)
        cid = f"SYN_V2P1_{k + 1:03d}"
        d = os.path.join(cd, "candidates", cid)
        os.makedirs(d)
        files = {}
        for fname, arr in (("source.png", source), ("synthetic.png", out), ("mask.png", full_mask), ("donor_patch.png", donor["patch"]),
                           ("donor_mask.png", donor["mask"] * 255)):
            ok, buf = cv2.imencode(".png", arr)
            open(os.path.join(d, fname), "xb").write(buf.tobytes())
            files[fname] = sha_bytes(buf.tobytes())
        ab._write_new(os.path.join(d, "labels_tight.txt"), tight_txt)
        ab._write_new(os.path.join(d, "labels_region.txt"), region_txt)
        meta = {"schema": 1, "id": cid, "markers": MARKERS, "synthetic": True, "label_source": "generation_mask",
                "purpose": "POC_DEMO_NOT_PRODUCTION", "training_eligible": False, "evaluation_eligible": False, "ground_truth": False,
                "review_status": "PENDING_HUMAN_REVIEW", "accepted": False, "method": "OpenCV Poisson seamless cloning restricted to an explicit mask + hard composite",
                "source": {"crop_id": src["crop_id"], "frame": src["frame_name"], "frame_sha256": src["source_sha256"], "crop_xyxy": src["crop_xyxy"],
                           "source_crop_sha256_png": files["source.png"], "source_crop_pixels_sha256": sha_arr(source),
                           "healthy_evidence": f"two-reviewer consensus healthy_blade_verified ({', '.join(sorted(src['reviewers']))}) under "
                                               "BLADE_EROSION_REVIEW_V1 (PROJECT_REVIEW_REQUIRED, so not formally verified)",
                           "training_side": True, "is_evaluation_frame": src["frame_name"] in evs},
                "erosion_patch": {"frame": donor["frame"], "frame_sha256": donor["frame_sha256"], "human_box_index": donor["box_index"],
                                  "patch_xyxy_in_frame": donor["patch_xyxy"], "patch_sha256_png": files["donor_patch.png"],
                                  "donor_mask_sha256_png": files["donor_mask.png"], "label_basis": "human POC_HUMAN_LABEL erosion box (training frame)",
                                  "donor_mask_rule": "pixel-contrast (Lab) inside the human box, dilated 5 px", "is_evaluation_frame": donor["frame"] in evs},
                "mask": {"file": "mask.png", "sha256_png": files["mask.png"], "pixels": int((full_mask > 0).sum()), "offset_xy_in_crop": [px, py],
                         "size_class": sc, "blade_position": ZONES[zone], "region_box": bx["region"], "dropped_small_components": bx["dropped_small_components"]},
                "blend": {"function": "cv2.seamlessClone", "flag": "MIXED_CLONE" if flag == cv2.MIXED_CLONE else "NORMAL_CLONE", "center_xy": list(center),
                          "composite": "out = source outside mask, blend inside mask (byte-identical outside)", "opencv": cv2.__version__},
                "seed": {"value": seed, "use": "numpy default_rng: placement offset inside the chosen blade zone", "slot": k},
                "output": {"file": "synthetic.png", "sha256_png": files["synthetic.png"], "size": [CROP, CROP]},
                "yolo": {"class": "erosion", "class_id": EROSION_ID, "tight": {"file": "labels_tight.txt", "boxes_px": bx["tight"], "validation": val["tight"]},
                         "region": {"file": "labels_region.txt", "boxes_px": [bx["region"]], "validation": val["region"]},
                         "validator": "gan.synthetic_labels.validate_yolo_text (US-GAN-03)",
                         "convention_note": f"both conventions are written because {GUIDE_ID} is {GUIDE_STATUS}"},
                "qc": q, "created_at": _now()}
        ab._write_new(os.path.join(d, "meta.json"), ab._json(meta))
        cands.append(meta)
        if len(cands) >= n_target:
            break
    sheets = review_sheets(cd, cands)
    ab._write_new(os.path.join(cd, "review.html"), review_page(cands))
    man = {"schema": 1, "created_at": _now(), "purpose": "POC_DEMO_NOT_PRODUCTION", "markers": MARKERS, "seed": seed, "candidates": [c["id"] for c in cands],
           "skipped": skipped, "accepted": [], "added_to_training": False, "sources_used": sorted({c["source"]["crop_id"] for c in cands}),
           "donors_used": sorted({f"{c['erosion_patch']['frame']}#{c['erosion_patch']['human_box_index']}" for c in cands}),
           "size_classes": {s: sum(1 for c in cands if c["mask"]["size_class"] == s) for s in SIZE_CLASSES},
           "blade_positions": sorted({c["mask"]["blade_position"] for c in cands}),
           "validation": {"tight_passed": sum(1 for c in cands if c["yolo"]["tight"]["validation"] == "PASSED"),
                          "region_passed": sum(1 for c in cands if c["yolo"]["region"]["validation"] == "PASSED")},
           "outside_mask_identical": sum(1 for c in cands if c["qc"]["outside_mask_identical"]),
           "qc_flags": {c["id"]: c["qc"]["flags"] for c in cands}, "review_sheets": sheets,
           "donor_pool": {s: len(v) for s, v in by_size.items()}, "healthy_sources_available": len(sources)}
    ab._write_new(os.path.join(cd, "phase1b_manifest.json"), ab._json(man))
    return man


def review_sheets(cd: str, cands: Sequence[Dict[str, Any]], per_sheet: int = 5, cell: int = 300) -> List[str]:
    out = []
    for s in range(0, len(cands), per_sheet):
        rows = cands[s:s + per_sheet]
        sheet = Image.new("RGB", (cell * 4 + 30, 50 + len(rows) * (cell + 40)), (255, 255, 255))
        d = ImageDraw.Draw(sheet)
        d.text((8, 6), "SYNTHETIC - POC_DEMO_NOT_PRODUCTION - Original | Mask | Synthetic | YOLO box (mask-derived: cyan = tight, yellow = region)",
               fill=(176, 0, 32), font=_font(15))
        for i, c in enumerate(rows):
            base = os.path.join(cd, "candidates", c["id"])
            src = Image.open(os.path.join(base, "source.png")).convert("RGB")
            syn = Image.open(os.path.join(base, "synthetic.png")).convert("RGB")
            msk = Image.open(os.path.join(base, "mask.png")).convert("RGB")
            box = syn.copy()
            bd = ImageDraw.Draw(box)
            bd.rectangle(c["yolo"]["region"]["boxes_px"][0], outline=(255, 220, 0), width=3)
            for b in c["yolo"]["tight"]["boxes_px"]:
                bd.rectangle(b, outline=(0, 230, 255), width=2)
            tag = syn.copy()
            ImageDraw.Draw(tag).text((6, CROP - 26), "SYNTHETIC", fill=(255, 0, 0), font=_font(20))
            y = 40 + i * (cell + 40)
            for j, im in enumerate((src, msk, tag, box)):
                sheet.paste(im.resize((cell, cell), Image.BILINEAR), (8 + j * (cell + 4), y))
            d.text((8, y + cell + 4), f"{c['id']}  {c['mask']['size_class']}  {c['mask']['blade_position']}  {c['blend']['flag']}  "
                                      f"source {c['source']['crop_id']}  patch {os.path.splitext(c['erosion_patch']['frame'])[0][-12:]}#{c['erosion_patch']['human_box_index']}  "
                                      f"QC: {', '.join(c['qc']['flags']) or 'no flags'}", fill=(30, 30, 30), font=_font(13))
        p = os.path.join(cd, f"review_sheet_{s // per_sheet + 1:02d}.png")
        sheet.save(p)
        out.append(os.path.basename(p))
    return out


REVIEW_DECISIONS = ("ACCEPT_FOR_POC", "REJECT_ARTIFACT", "REJECT_NOT_EROSION_LIKE", "REJECT_SEAM", "NEEDS_MASK_CHANGE")


def review_page(cands) -> str:
    e = _html.escape
    rows = []
    for c in cands:
        b = f"candidates/{c['id']}/"
        opts = "".join(f"<label><input type='radio' name='d_{c['id']}' value='{d}'> {d}</label><br>" for d in REVIEW_DECISIONS)
        rows.append(f"<div class='it' data-id='{c['id']}'><h3>{c['id']} - {e(c['mask']['size_class'])}, {e(c['mask']['blade_position'])}, {c['blend']['flag']}</h3>"
                    "<table><tr><th>Original (healthy source)</th><th>Mask</th><th>Synthetic</th><th>Real erosion patch used</th></tr><tr>"
                    f"<td><img src='{b}source.png' width='300'></td><td><img src='{b}mask.png' width='300'></td><td><img src='{b}synthetic.png' width='300'></td>"
                    f"<td><img src='{b}donor_patch.png' style='max-width:300px;max-height:300px'></td></tr></table>"
                    f"<small>QC flags (assist only): {e(', '.join(c['qc']['flags']) or 'none')} | outside mask identical: {c['qc']['outside_mask_identical']} | "
                    f"tight boxes {len(c['yolo']['tight']['boxes_px'])}, region box {c['yolo']['region']['boxes_px'][0]} | US-GAN-03: tight {e(c['yolo']['tight']['validation'])}, "
                    f"region {e(c['yolo']['region']['validation'])}</small><fieldset><legend>Decision (required, nothing pre-selected)</legend>{opts}"
                    "<label>Notes (required for every REJECT_* and NEEDS_MASK_CHANGE)<br><textarea rows='2' cols='80'></textarea></label></fieldset></div>")
    meta = {"reserved": sorted(sl.RESERVED_REVIEWERS), "need_note": [d for d in REVIEW_DECISIONS if d != "ACCEPT_FOR_POC"]}
    js = """const META=%s;
function exportIt(){var rv=document.getElementById('rv').value.trim(),p=[];
if(rv.length<2||!/[A-Za-z]/.test(rv)||META.reserved.indexOf(rv.toLowerCase())>=0){p.push('Enter your full name.');}
var ds=[],now=new Date().toISOString();document.querySelectorAll('.it').forEach(function(el){var id=el.dataset.id,s=el.querySelector('input:checked'),n=el.querySelector('textarea').value.trim();
 if(!s){p.push('No decision for '+id);return;}if(META.need_note.indexOf(s.value)>=0&&!n){p.push('Note required for '+id);}ds.push({id:id,decision:s.value,notes:n});});
var box=document.getElementById('problems');if(p.length){box.textContent=p.join('\\n');return;}box.textContent='';
var out={schema:1,kind:'SYNGEN_V2_PHASE1_REVIEW',reviewer:rv,exported_at:now,decisions:ds};
var a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(out,null,2)],{type:'application/json'}));
a.download='syngen_v2_phase1_review_'+now.replace(/[:.]/g,'-')+'.json';a.click();}""" % json.dumps(meta)
    return ("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>SYNGEN V2 Phase 1 review</title><style>body{font-family:sans-serif;margin:16px}"
            "h1{color:#b00}.it{border:1px solid #bbb;padding:8px;margin:12px 0}img{image-rendering:auto}#problems{color:#b00;white-space:pre-line}"
            ".bar{position:sticky;top:0;background:#fff;padding:6px;border-bottom:2px solid #b00;z-index:2}</style></head><body>"
            "<h1>SYNTHETIC - POC_DEMO_NOT_PRODUCTION<br>SYNGEN V2 Phase 1 - mask-controlled Poisson blending candidates</h1>"
            "<p>A real human-labelled erosion patch (training frame) was blended into a healthy blade crop (training frame) <b>only inside the "
            "saved mask</b>; every pixel outside the mask is identical to the original. YOLO boxes come from the mask. Nothing is accepted "
            "automatically and nothing is added to training. QC flags only assist.</p><div class='bar'><label>Reviewer (full name) <input id='rv' size='28'></label> "
            "<button onclick='exportIt()'>Export review JSON</button><div id='problems'></div></div>" + "".join(rows) + f"<script>{js}</script></body></html>")


if __name__ == "__main__":
    root = os.path.abspath(sys.argv[2])
    if sys.argv[1] == "guideline":
        print(json.dumps(build_guideline(root), indent=1))
    elif sys.argv[1] == "candidates":
        m = build_candidates(root)
        print(json.dumps({k: m[k] for k in ("candidates", "skipped", "size_classes", "blade_positions", "validation", "outside_mask_identical",
                                            "qc_flags", "donor_pool", "healthy_sources_available", "sources_used", "donors_used")}, indent=1))
