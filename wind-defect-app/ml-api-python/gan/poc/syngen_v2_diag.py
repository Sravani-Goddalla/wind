"""SYNTHETIC_GENERATION_V2 planning - step 1 diagnostics (POC_DEMO_NOT_PRODUCTION).

Reads the FROZEN A/B experiment (never writes to it) and writes only to gan_data/syngen_v2_<id>/diagnostics/:
  - base-model benchmark on the frozen evaluation tiles (same evaluator as Model A / Model B)
  - human evaluation-label audit (overlaps, duplicates, large boxes, tile-boundary splits, size distribution)
  - prediction overlays: GT vs Base / Model A / Model B
  - recall diagnosis (IoU / confidence sweeps, best-IoU per GT, size mismatch, coverage)
No model is trained. Production weights are only read (SHA-256 verified).
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import ab_poc as ab
from . import ab_train as at

AB_ROOT = os.path.join(ab.HERE, "gan_data", "yolo_ab_poc_20261126T054254Z")
ORIG = at.ORIGINALS_DIR
SCALE = 0.25


def _xy(key: str):
    r, c = int(key[1:key.index("c")]), int(key[key.index("c") + 1:])
    return c * ab.TILE, r * ab.TILE


def _tile_key(tile_name: str) -> str:
    return os.path.splitext(tile_name)[0].split("__")[-1]


def _frame_of(tile_name: str) -> str:
    return os.path.splitext(tile_name)[0].rsplit("__", 1)[0] + ".png"


def _iou(a, b):
    return at._iou(a, b)


def _inter(a, b):
    return max(0.0, min(a[2], b[2]) - max(a[0], b[0])) * max(0.0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def sweep(preds, gts, names):
    out = {}
    n_gt = sum(len(v) for v in gts.values())
    for conf in (0.01, 0.05, 0.1, 0.25):
        p = [x for x in preds if x["conf"] >= conf]
        for iou in (0.1, 0.3, 0.5):
            f = at.match(p, gts, iou, names.index(ab.EROSION))
            tp = sum(1 for _, x in f if x)
            out[f"conf{conf}_iou{iou}"] = {"recall": round(tp / n_gt, 3), "precision": round(tp / len(f), 3) if f else None, "tp": tp, "dets": len(f)}
    return out


def per_gt(preds, gts, conf=0.25):
    """For each GT part: best IoU, best intersection-over-GT, number of overlapping predictions (any conf >= conf)."""
    rows = []
    by = {}
    for p in preds:
        if p["conf"] >= conf:
            by.setdefault(p["tile"], []).append(p)
    for t, gl in gts.items():
        for c, g in gl:
            ps = by.get(t, [])
            ious = [_iou(p["box"], g) for p in ps]
            iog = [_inter(p["box"], g) / _area(g) for p in ps]
            iop = [_inter(p["box"], g) / max(_area(p["box"]), 1e-9) for p in ps]
            rows.append({"tile": t, "w": g[2] - g[0], "h": g[3] - g[1], "best_iou": max(ious, default=0.0), "best_iog": max(iog, default=0.0),
                         "overlapping_preds": sum(1 for v in iop if v > 0), "preds_inside_gt": sum(1 for v in iop if v >= 0.5)})
    return rows


def size_stats(ws, hs):
    if not ws:
        return None
    a = np.array(ws) * np.array(hs)
    asp = np.maximum(np.array(ws), np.array(hs)) / np.maximum(np.minimum(np.array(ws), np.array(hs)), 1e-9)
    q = lambda v: {k: round(float(np.percentile(v, p)), 1) for k, p in (("p10", 10), ("p50", 50), ("p90", 90))} | {"max": round(float(np.max(v)), 1)}
    return {"n": len(ws), "width_px": q(ws), "height_px": q(hs), "area_px": q(a), "sqrt_area_px": q(np.sqrt(a)), "aspect_long_short": q(asp)}


def label_audit(split, rootab):
    """Frame-level audit of the 12 frozen evaluation frames (and training frames, for comparison)."""
    res = {}
    for part, key in (("evaluation", "evaluation"), ("training", "training")):
        frames = []
        allw, allh = [], []
        for f in split[key]:
            stem = os.path.splitext(f["frame"])[0]
            m = ab._rj(os.path.join(rootab, "real_labels", "frames", "eval" if part == "evaluation" else "train", stem + ".json"))
            bx = [[b["x1"], b["y1"], b["x2"], b["y2"]] for b in m["boxes_px"]]
            pairs_overlap, dup, contain = [], [], []
            for i in range(len(bx)):
                for j in range(i + 1, len(bx)):
                    it = _inter(bx[i], bx[j])
                    if it <= 0:
                        continue
                    iou = _iou(bx[i], bx[j])
                    io_min = it / min(_area(bx[i]), _area(bx[j]))
                    pairs_overlap.append([i, j, round(iou, 3), round(io_min, 3)])
                    if iou >= 0.5:
                        dup.append([i, j, round(iou, 3)])
                    if io_min >= 0.8:
                        contain.append([i, j, round(io_min, 3)])
            large = [i for i, b in enumerate(bx) if _area(b) / (ab.FRAME_W * ab.FRAME_H) >= 0.02 or (b[3] - b[1]) / ab.FRAME_H >= 0.30
                     or (b[2] - b[0]) / ab.FRAME_W >= 0.30]
            cross = []
            for i, b in enumerate(bx):
                xs = [x for x in range(ab.TILE, ab.FRAME_W, ab.TILE) if b[0] < x < b[2]]
                ys = [y for y in range(ab.TILE, ab.FRAME_H, ab.TILE) if b[1] < y < b[3]]
                if xs or ys:
                    cross.append({"box": i, "vertical_lines": len(xs), "horizontal_lines": len(ys)})
            in_bottom = [i for i, b in enumerate(bx) if b[1] >= 2048]
            allw += [b[2] - b[0] for b in bx]
            allh += [b[3] - b[1] for b in bx]
            frames.append({"frame": f["frame"], "boxes": len(bx), "overlapping_pairs": len(pairs_overlap), "duplicate_pairs_iou_ge_0.5": dup,
                           "contained_pairs_ge_0.8": contain, "large_boxes": large, "tile_boundary_crossing": len(cross),
                           "fully_in_excluded_bottom_strip": in_bottom, "overlap_detail": pairs_overlap[:20]})
        res[part] = {"frames": frames, "totals": {"frames": len(frames), "boxes": sum(x["boxes"] for x in frames),
                                                   "overlapping_pairs": sum(x["overlapping_pairs"] for x in frames),
                                                   "duplicate_pairs": sum(len(x["duplicate_pairs_iou_ge_0.5"]) for x in frames),
                                                   "contained_pairs": sum(len(x["contained_pairs_ge_0.8"]) for x in frames),
                                                   "large_boxes": sum(len(x["large_boxes"]) for x in frames),
                                                   "tile_boundary_crossing": sum(x["tile_boundary_crossing"] for x in frames),
                                                   "in_bottom_strip": sum(len(x["fully_in_excluded_bottom_strip"]) for x in frames)},
                     "frame_box_sizes": size_stats(allw, allh)}
    return res


def overlays(split, gts_frame, preds_by_model, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    try:
        font = ImageFont.truetype("arial.ttf", 22)
        small = ImageFont.truetype("arial.ttf", 13)
    except Exception:
        font = small = ImageFont.load_default()
    W, H = int(ab.FRAME_W * SCALE), int(ab.FRAME_H * SCALE)
    files = []
    for f in split["evaluation"]:
        with Image.open(os.path.join(ORIG, f["frame"])) as im:
            base = im.convert("RGB").resize((W, H), Image.BILINEAR)
        panels = []
        for title, preds in [("HUMAN LABELS (green)", None)] + [(f"{k}: predictions conf>=0.25 (red)", v) for k, v in preds_by_model.items()]:
            p = base.copy()
            d = ImageDraw.Draw(p)
            for x in range(ab.TILE, ab.FRAME_W, ab.TILE):
                d.line([(x * SCALE, 0), (x * SCALE, H)], fill=(255, 255, 255), width=1)
            for y in range(ab.TILE, ab.FRAME_H, ab.TILE):
                d.line([(0, y * SCALE), (W, y * SCALE)], fill=(255, 255, 255), width=1)
            d.rectangle([0, 2048 * SCALE, W, H], outline=(255, 255, 0), width=1)
            for b in gts_frame[f["frame"]]:
                d.rectangle([v * SCALE for v in b], outline=(0, 230, 0), width=3 if preds is None else 1)
            n = 0
            if preds is not None:
                for q in preds:
                    if _frame_of(q["tile"]) != f["frame"] or q["conf"] < 0.25:
                        continue
                    x0, y0 = _xy(_tile_key(q["tile"]))
                    bb = [(q["box"][0] + x0) * SCALE, (q["box"][1] + y0) * SCALE, (q["box"][2] + x0) * SCALE, (q["box"][3] + y0) * SCALE]
                    d.rectangle(bb, outline=(255, 40, 40), width=3)
                    d.text((bb[0] + 2, bb[1] + 1), f"{q['conf']:.2f}", fill=(255, 60, 60), font=small)
                    n += 1
            d.rectangle([0, 0, W, 30], fill=(0, 0, 0))
            d.text((6, 3), title + ("" if preds is None else f"  n={n}"), fill=(255, 255, 255), font=font)
            panels.append(p)
        sheet = Image.new("RGB", (W * 2 + 6, H * 2 + 6 + 40), (255, 255, 255))
        dd = ImageDraw.Draw(sheet)
        dd.text((8, 8), f"POC_DEMO_NOT_PRODUCTION - {f['frame']} - green: human erosion boxes, red: model predictions (conf>=0.25), white: 1024 tiles, yellow: excluded strip",
                fill=(176, 0, 32), font=small)
        for k, p in enumerate(panels):
            sheet.paste(p, ((k % 2) * (W + 6), 40 + (k // 2) * (H + 6)))
        fp = os.path.join(out_dir, os.path.splitext(f["frame"])[0] + "__overlay.png")
        sheet.save(fp)
        files.append(fp)
    return files


def run(out_root: str) -> Dict[str, Any]:
    split = ab._rj(os.path.join(AB_ROOT, "split_frozen.json"))
    names = list(ab.load_manifest(AB_ROOT)["class_names"])
    imgs = [l.strip() for l in open(os.path.join(AB_ROOT, "eval", "eval.txt"), encoding="utf-8") if l.strip()]
    p2 = ab._rj(os.path.join(AB_ROOT, "phase2_datasets.json"))
    assert at.dataset_hash(imgs) == p2["evaluation"]["dataset_sha256"], "evaluation tiles changed"
    gts = {os.path.basename(p): at.read_gt(p) for p in imgs}
    diag = os.path.join(out_root, "diagnostics")
    os.makedirs(diag, exist_ok=True)
    base_w = os.path.join(ab.HERE, "best_data_patch_v8s.pt")
    assert ab.sha256_file(base_w) == at.BASE_SHA
    bp = os.path.join(diag, "predictions_BASE.json")
    if os.path.exists(bp):
        base_preds = ab._rj(bp)["predictions"]
    else:
        base_preds = at.predict(base_w, imgs)
        ab._write_new(bp, ab._json({"model": at.BASE_VERSION, "weights_sha256": at.BASE_SHA, "conf": at.CONF_MAP, "iou": at.NMS_IOU,
                                    "predictions": base_preds, "markers": ["POC_DEMO_METRICS_NOT_PRODUCTION"]}))
    preds = {"BASE (anomaly-c9337dbfa5f2, unchanged)": base_preds,
             "MODEL A REAL_ONLY": ab._rj(os.path.join(AB_ROOT, "eval", "predictions_A.json"))["predictions"],
             "MODEL B REAL_PLUS_GAN": ab._rj(os.path.join(AB_ROOT, "eval", "predictions_B.json"))["predictions"]}
    short = dict(zip(preds, ("BASE", "A", "B")))
    bench, sweeps, gt_rows, pred_sizes, cls_counts = {}, {}, {}, {}, {}
    for k, pr in preds.items():
        s = short[k]
        bench[s] = at.metrics(pr, gts, names, len(imgs), len(split["evaluation"]))
        sweeps[s] = sweep(pr, gts, names)
        rows = per_gt(pr, gts)
        gt_rows[s] = {"gt_parts": len(rows), "touched_by_any_pred": sum(1 for r in rows if r["overlapping_preds"]),
                      "best_iou_ge_0.5": sum(1 for r in rows if r["best_iou"] >= 0.5),
                      "best_iou_0.1_to_0.5": sum(1 for r in rows if 0.1 <= r["best_iou"] < 0.5),
                      "gt_with_preds_mostly_inside": sum(1 for r in rows if r["preds_inside_gt"]),
                      "multi_pred_inside_one_gt": sum(1 for r in rows if r["preds_inside_gt"] >= 2),
                      "best_iog_median": round(float(np.median([r["best_iog"] for r in rows])), 3)}
        hi = [p for p in pr if p["conf"] >= 0.25]
        pred_sizes[s] = size_stats([p["box"][2] - p["box"][0] for p in hi], [p["box"][3] - p["box"][1] for p in hi])
        cls_counts[s] = {names[c]: sum(1 for p in pr if p["cls"] == c and p["conf"] >= 0.1) for c in range(len(names))}
    gt_sizes = size_stats([g[2] - g[0] for v in gts.values() for _, g in v], [g[3] - g[1] for v in gts.values() for _, g in v])
    # GT recall by size tercile, BASE model, iou 0.5 at 0.25
    audit = label_audit(split, AB_ROOT)
    gts_frame = {}
    for f in split["evaluation"]:
        m = ab._rj(os.path.join(AB_ROOT, "real_labels", "frames", "eval", os.path.splitext(f["frame"])[0] + ".json"))
        gts_frame[f["frame"]] = [[b["x1"], b["y1"], b["x2"], b["y2"]] for b in m["boxes_px"]]
    ov = overlays(split, gts_frame, preds, os.path.join(diag, "overlays"))
    out = {"schema": 1, "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "purpose": "POC_DEMO_NOT_PRODUCTION",
           "ab_root_read_only": AB_ROOT, "evaluation_dataset_sha256": p2["evaluation"]["dataset_sha256"],
           "benchmark": bench, "recall_sweeps": sweeps, "per_gt_summary": gt_rows, "gt_tile_part_sizes": gt_sizes,
           "prediction_sizes_conf_0.25": pred_sizes, "predictions_by_class_conf_0.1": cls_counts, "label_audit": audit,
           "overlays": [os.path.relpath(p, out_root) for p in ov],
           "base_model_reported_val_metrics_colab": {"precision": 0.679, "recall": 0.570, "map50": 0.626, "map50_95": 0.313,
                                                     "note": "from the checkpoint's train_metrics, on its own (unavailable) Colab validation split"}}
    ab._write_new(os.path.join(diag, "diagnostics.json"), ab._json(out))
    return out


if __name__ == "__main__":
    root = os.path.abspath(sys.argv[1])
    os.makedirs(root, exist_ok=True)
    o = run(root)
    print(json.dumps({k: o[k] for k in ("benchmark", "recall_sweeps", "per_gt_summary", "gt_tile_part_sizes", "prediction_sizes_conf_0.25",
                                        "predictions_by_class_conf_0.1")}, indent=1, default=str))
    print(json.dumps({p: o["label_audit"][p]["totals"] | {"sizes": o["label_audit"][p]["frame_box_sizes"]} for p in o["label_audit"]}, indent=1))
