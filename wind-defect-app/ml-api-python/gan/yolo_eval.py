"""US-GAN-06 evaluation: per-class precision (headline), false positives by class, recall, F1, mAP and mean confidence.

Modes
  PRODUCTION  only on the verified, locked REAL hold-out with authoritative labels. Anything else is BLOCKED (e.g.
              HOLDOUT_NOT_AVAILABLE). Synthetic or demo data is never substituted.
  POC_DEMO    any clearly marked PoC data; results are labelled POC_DEMO_METRICS_NOT_PRODUCTION and live under
              poc_demo_metrics only. production_metrics stays null.

Matching (in this module, numpy only): predictions are matched greedily by confidence to unmatched ground-truth boxes of the
SAME class with IoU >= the threshold. Unmatched predictions are false positives (attributed to the predicted class, with a
type: wrong_class / duplicate / background); unmatched ground truth boxes are false negatives. Boxes are normalised xyxy
(IoU is unchanged by scaling each axis). mAP@0.5 and mAP@0.5:0.95 use all-point interpolated AP per class.
"""
from __future__ import annotations

import math
import os
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

PRODUCTION, POC_DEMO = "PRODUCTION", "POC_DEMO"
POC_LABEL = "POC_DEMO_METRICS_NOT_PRODUCTION"
BLOCKED = "BLOCKED"
HOLDOUT_NOT_AVAILABLE = "HOLDOUT_NOT_AVAILABLE"
HOLDOUT_INVALID = "HOLDOUT_INVALID"
HOLDOUT_NOT_LOCKED = "HOLDOUT_NOT_LOCKED"
HOLDOUT_CLASS_MISMATCH = "HOLDOUT_CLASS_MISMATCH"
HOLDOUT_LABELS_NOT_AUTHORITATIVE = "HOLDOUT_LABELS_NOT_AUTHORITATIVE"
SYNTHETIC_IN_EVALUATION = "SYNTHETIC_IN_EVALUATION"
PREDICTOR_UNAVAILABLE = "PREDICTOR_UNAVAILABLE"
POC_PSEUDO_LABEL = "POC_PSEUDO_LABEL_NOT_GROUND_TRUTH"
REPORT_ORDER = ("precision", "false_positives_by_class", "recall", "f1", "map", "mean_confidence")
DEFAULT_IOU = 0.5
MAP_THRESHOLDS = tuple(round(0.5 + 0.05 * i, 2) for i in range(10))


class EvaluationError(ValueError):
    pass


# ----------------------------------------------------------------- geometry and matching
def iou_xyxy(a: Sequence[float], b: Sequence[float]) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def yolo_to_xyxy(cx: float, cy: float, w: float, h: float) -> List[float]:
    return [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]


def _check_box(box: Sequence[float], what: str) -> List[float]:
    b = [float(v) for v in box]
    if len(b) != 4 or not all(math.isfinite(v) for v in b) or b[2] <= b[0] or b[3] <= b[1]:
        raise EvaluationError(f"{what}: invalid box {list(box)}")
    return b


def match_image(gts: Sequence[Dict[str, Any]], preds: Sequence[Dict[str, Any]], iou_thr: float = DEFAULT_IOU
                ) -> Dict[str, Any]:
    """gts: [{class_id, box}], preds: [{class_id, box, confidence}]. Returns per-prediction outcome and FN list."""
    g = [(int(x["class_id"]), _check_box(x["box"], "ground truth")) for x in gts]
    p = []
    for x in preds:
        c = float(x["confidence"])
        if not (math.isfinite(c) and 0.0 <= c <= 1.0):
            raise EvaluationError(f"confidence must be within 0..1, got {x['confidence']}")
        p.append((int(x["class_id"]), _check_box(x["box"], "prediction"), c))
    order = sorted(range(len(p)), key=lambda i: (-p[i][2], i))
    taken = [False] * len(g)
    outcomes = [None] * len(p)
    for i in order:
        cls, box, conf = p[i]
        best, best_iou = None, iou_thr
        for j, (gc_, gbox) in enumerate(g):
            if gc_ != cls or taken[j]:
                continue
            v = iou_xyxy(box, gbox)
            if v >= best_iou:
                best, best_iou = j, v
        if best is not None:
            taken[best] = True
            outcomes[i] = {"class_id": cls, "confidence": conf, "tp": True, "iou": best_iou}
            continue
        same_cls = any(gc_ == cls and iou_xyxy(box, gbox) >= iou_thr for gc_, gbox in g)
        other_cls = any(gc_ != cls and iou_xyxy(box, gbox) >= iou_thr for gc_, gbox in g)
        fp_type = "duplicate" if same_cls else ("wrong_class" if other_cls else "background")
        outcomes[i] = {"class_id": cls, "confidence": conf, "tp": False, "fp_type": fp_type}
    fns = [g[j][0] for j in range(len(g)) if not taken[j]]
    return {"predictions": outcomes, "false_negative_class_ids": fns, "gt_class_ids": [c for c, _ in g]}


def average_precision(tp_flags: Sequence[bool], confidences: Sequence[float], n_gt: int) -> Optional[float]:
    """All-point interpolated AP. None when the class has no ground truth."""
    if n_gt <= 0:
        return None
    if not tp_flags:
        return 0.0
    order = np.argsort(-np.asarray(confidences, float), kind="stable")
    tp = np.asarray(tp_flags, float)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec = ctp / n_gt
    prec = ctp / np.maximum(ctp + cfp, 1e-12)
    mrec = np.concatenate([[0.0], rec, [1.0]])
    mpre = np.concatenate([[0.0], prec, [0.0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _ratio(a: int, b: int) -> Optional[float]:
    return a / b if b else None


def compute_metrics(images: Iterable[Dict[str, Any]], class_names: Sequence[str], iou_thr: float = DEFAULT_IOU,
                    external_map: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """images: [{image_id, gts, preds}]. Per-class TP/FP/FN, precision, recall, F1, mean confidence, AP; overall micro values."""
    imgs = list(images)
    names = list(class_names)
    n = len(names)
    tp = [0] * n
    fp = [0] * n
    fn = [0] * n
    fp_types = [{"background": 0, "wrong_class": 0, "duplicate": 0} for _ in range(n)]
    confs: List[List[float]] = [[] for _ in range(n)]
    per_thr: Dict[float, List[Tuple[List[bool], List[float]]]] = {t: [([], []) for _ in range(n)] for t in MAP_THRESHOLDS}
    gt_count = [0] * n
    for im in imgs:
        for c in [int(x["class_id"]) for x in im.get("gts", [])] + [int(x["class_id"]) for x in im.get("preds", [])]:
            if not 0 <= c < n:
                raise EvaluationError(f"class id {c} outside 0..{n - 1}")
        r = match_image(im.get("gts", []), im.get("preds", []), iou_thr)
        for o in r["predictions"]:
            c = o["class_id"]
            confs[c].append(o["confidence"])
            if o["tp"]:
                tp[c] += 1
            else:
                fp[c] += 1
                fp_types[c][o["fp_type"]] += 1
        for c in r["false_negative_class_ids"]:
            fn[c] += 1
        for c in r["gt_class_ids"]:
            gt_count[c] += 1
        for t in MAP_THRESHOLDS:
            rt = r if t == iou_thr else match_image(im.get("gts", []), im.get("preds", []), t)
            for o in rt["predictions"]:
                per_thr[t][o["class_id"]][0].append(o["tp"])
                per_thr[t][o["class_id"]][1].append(o["confidence"])
    per_class = {}
    for c, name in enumerate(names):
        p, rc = _ratio(tp[c], tp[c] + fp[c]), _ratio(tp[c], tp[c] + fn[c])
        f1 = (2 * p * rc / (p + rc)) if p is not None and rc is not None and (p + rc) > 0 else (0.0 if p == 0 or rc == 0 else None)
        aps = [average_precision(*per_thr[t][c], gt_count[c]) for t in MAP_THRESHOLDS]
        per_class[name] = {"class_id": c, "tp": tp[c], "fp": fp[c], "fn": fn[c], "ground_truth_boxes": gt_count[c],
                           "predictions": tp[c] + fp[c], "precision": p, "recall": rc, "f1": f1,
                           "mean_confidence": float(np.mean(confs[c])) if confs[c] else None,
                           "false_positive_types": fp_types[c], "ap50": aps[0],
                           "fppi": (fp[c] / len(imgs)) if imgs else None,
                           "false_positive_share": _ratio(fp[c], tp[c] + fp[c]),
                           "ap50_95": (float(np.mean(aps)) if aps[0] is not None else None)}
    T, F, N = sum(tp), sum(fp), sum(fn)
    present = [v for v in per_class.values() if v["ap50"] is not None]
    op, orc = _ratio(T, T + F), _ratio(T, T + N)
    return {
        "iou_threshold": iou_thr, "images": len(imgs), "class_names": names, "per_class": per_class,
        "overall": {"tp": T, "fp": F, "fn": N, "precision": op, "recall": orc,
                    "f1": (2 * op * orc / (op + orc)) if op is not None and orc is not None and (op + orc) > 0 else None,
                    "map50": float(np.mean([v["ap50"] for v in present])) if present else None,
                    "map50_95": float(np.mean([v["ap50_95"] for v in present])) if present else None,
                    "mean_confidence": float(np.mean([x for cl in confs for x in cl])) if any(confs) else None,
                    "fppi": (F / len(imgs)) if imgs else None, "false_positive_share": _ratio(F, T + F)},
        "map_source": "in-repository all-point AP", "external_map": external_map,
    }


def precision_first_report(metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Sections in the agreed order: PRECISION FIRST, then false positives by class, recall, F1, mAP, mean confidence."""
    pc = metrics["per_class"]
    sec = {
        "precision": {"overall": metrics["overall"]["precision"], "per_class": {k: v["precision"] for k, v in pc.items()}},
        "false_positives_by_class": {k: {"fp": v["fp"], **v["false_positive_types"]} for k, v in pc.items()},
        "recall": {"overall": metrics["overall"]["recall"], "per_class": {k: v["recall"] for k, v in pc.items()}},
        "f1": {"overall": metrics["overall"]["f1"], "per_class": {k: v["f1"] for k, v in pc.items()}},
        "map": {"map50": metrics["overall"]["map50"], "map50_95": metrics["overall"]["map50_95"],
                "per_class_ap50": {k: v["ap50"] for k, v in pc.items()}, "source": metrics["map_source"],
                "external": metrics.get("external_map")},
        "mean_confidence": {"overall": metrics["overall"]["mean_confidence"],
                            "per_class": {k: v["mean_confidence"] for k, v in pc.items()}},
    }
    return [{"section": s, **sec[s]} for s in REPORT_ORDER]


# ----------------------------------------------------------------- hold-out (PRODUCTION) inputs
def production_holdout(cfg: Dict[str, Any], class_names: Sequence[str], registry=None) -> Dict[str, Any]:
    """Verified, locked REAL hold-out with authoritative labels, or BLOCKED reasons. READ-ONLY."""
    import gan_curation as gc
    out = gc.resolve_output_dir(cfg)
    man = gc.load_holdout(out)
    if not man:
        return {"status": BLOCKED, "reasons": [HOLDOUT_NOT_AVAILABLE], "images": []}
    reasons = []
    if man.get("locked") is not True or man.get("synthetic_allowed") is not False:
        reasons.append(HOLDOUT_NOT_LOCKED)
    if list(man.get("classes") or []) != list(class_names):
        reasons.append(HOLDOUT_CLASS_MISMATCH)
    probs = gc.verify_holdout(man, cfg=cfg, registry=registry)
    if any(p.startswith("synthetic") for p in probs):
        reasons.append(SYNTHETIC_IN_EVALUATION)
    if [p for p in probs if not p.startswith("synthetic")]:
        reasons.append(HOLDOUT_INVALID)
    images = []
    for it in man.get("images", []):
        if it.get("annotation_status") not in ("ground_truth", "clean_verified"):
            reasons.append(HOLDOUT_LABELS_NOT_AUTHORITATIVE)
            break
        images.append({"image_id": it["file"], "path": os.path.join(man["root"], it["file"]), "sha256": it["sha256"],
                       "annotation_status": it["annotation_status"]})
    return {"status": BLOCKED if reasons else "READY", "reasons": sorted(set(reasons)), "images": images,
            "manifest_path": os.path.join(out, gc.HOLDOUT_MANIFEST)}


def _holdout_ground_truth(cfg: Dict[str, Any], img: Dict[str, Any]) -> List[Dict[str, Any]]:
    import gan_curation as gc
    lp = gc.label_path_for(img["path"], cfg.get("images_dir"), cfg.get("labels_dir"))
    boxes, invalid = gc.read_yolo_labels(lp)
    if invalid:
        raise EvaluationError(f"invalid hold-out label file {lp}")
    return [{"class_id": int(b[0]), "box": yolo_to_xyxy(*b[1:5])} for b in boxes or []]


# ----------------------------------------------------------------- US-GAN-07 robustness on low-quality frames
NO_LOW_QUALITY_HOLDOUT_FRAMES = "NO_LOW_QUALITY_HOLDOUT_FRAMES"
NO_LOW_QUALITY_POC_FRAMES = "NO_LOW_QUALITY_POC_FRAMES"
ROBUSTNESS_ORDER = ("fppi", "false_positive_share", "false_positives_by_class")
LOW_QUALITY_DEFINITION = "US-GAN-01 quality flags (gan_curation.compute_quality + quality_flags with cfg.quality)"


def quality_flags_for(cfg: Dict[str, Any], path: str) -> List[str]:
    """US-GAN-01 flags for one image. READ-ONLY (the image is only decoded)."""
    import cv2
    import gan_curation as gc
    with open(path, "rb") as f:
        img = cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)
    q = cfg.get("quality") or {}
    return gc.quality_flags(gc.compute_quality(img, q.get("analysis_width", 1920)), q)


def low_quality_subset(images: Sequence[Dict[str, Any]], cfg: Dict[str, Any], class_names: Sequence[str],
                       iou_thr: float, poc: bool) -> Dict[str, Any]:
    """FPPI (headline) and false-positive share on the low-quality frames only. images carry 'quality_flags'."""
    import hashlib
    lq = [im for im in images if im.get("quality_flags")]
    ids = sorted(str(im["image_id"]) for im in lq)
    base = {"definition": LOW_QUALITY_DEFINITION, "thresholds": dict(cfg.get("quality") or {}), "images_evaluated": len(images),
            "low_quality_image_ids": ids, "low_quality_ids_sha256": hashlib.sha256(json_dumps(ids).encode()).hexdigest(),
            "headline_metric": "fppi"}
    if not lq:
        return {**base, "status": BLOCKED, "reasons": [NO_LOW_QUALITY_POC_FRAMES if poc else NO_LOW_QUALITY_HOLDOUT_FRAMES],
                "metrics": None, "robustness_report": None}
    m = compute_metrics(lq, class_names, iou_thr)
    return {**base, "status": "READY", "reasons": [], "metrics": m, "robustness_report": robustness_report(m)}


def json_dumps(obj: Any) -> str:
    import json
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def robustness_report(metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
    """FPPI first (overall and per class), then false-positive share, then false positives by class."""
    pc = metrics["per_class"]
    sec = {
        "fppi": {"overall": metrics["overall"]["fppi"], "per_class": {k: v["fppi"] for k, v in pc.items()},
                 "images": metrics["images"]},
        "false_positive_share": {"overall": metrics["overall"]["false_positive_share"],
                                 "per_class": {k: v["false_positive_share"] for k, v in pc.items()}},
        "false_positives_by_class": {k: {"fp": v["fp"], **v["false_positive_types"]} for k, v in pc.items()},
    }
    return [{"section": s, **sec[s]} for s in ROBUSTNESS_ORDER]


def _holdout_manifest_sha(path: str) -> Optional[str]:
    from .provenance import sha256_file
    return sha256_file(path) if path and os.path.isfile(path) else None


def evaluate(mode: str, cfg: Dict[str, Any], class_names: Sequence[str],
             predictor: Optional[Callable[[str], List[Dict[str, Any]]]] = None,
             poc_images: Optional[List[Dict[str, Any]]] = None, iou_thr: float = DEFAULT_IOU, registry=None,
             model_version: Optional[str] = None, model_weights_sha256: Optional[str] = None) -> Dict[str, Any]:
    """PRODUCTION: metrics on the verified real hold-out only (predictor called per hold-out image).
    POC_DEMO: metrics on explicitly supplied PoC images, labelled POC_DEMO_METRICS_NOT_PRODUCTION.
    US-GAN-08: the result names the evaluated model (version id + weights SHA-256) so a comparison can bind it to the registry."""
    base = {"mode": mode, "model_version": model_version, "production_metrics": None, "poc_demo_metrics": None,
            "precision_first_report": None, "headline_metric": "precision",
            "model": {"version_id": model_version, "weights_sha256": model_weights_sha256}}
    if mode == PRODUCTION:
        if poc_images is not None:
            raise EvaluationError("PRODUCTION evaluation never accepts supplied PoC images")
        hold = production_holdout(cfg, class_names, registry)
        if hold["status"] != "READY":
            return {**base, "status": BLOCKED, "reasons": hold["reasons"]}
        if predictor is None:
            return {**base, "status": BLOCKED, "reasons": [PREDICTOR_UNAVAILABLE]}
        imgs = [{"image_id": i["image_id"], "gts": _holdout_ground_truth(cfg, i), "preds": predictor(i["path"]),
                 "quality_flags": quality_flags_for(cfg, i["path"])} for i in hold["images"]]  # hold-out is read, never augmented
        m = compute_metrics(imgs, class_names, iou_thr)
        return {**base, "status": "COMPLETED", "reasons": [], "evaluated_on": "REAL_HOLDOUT",
                "holdout_manifest": hold["manifest_path"], "holdout_manifest_sha256": _holdout_manifest_sha(hold["manifest_path"]),
                "production_metrics": m, "precision_first_report": precision_first_report(m),
                "low_quality_subset": low_quality_subset(imgs, cfg, class_names, iou_thr, poc=False)}
    if mode == POC_DEMO:
        if not poc_images:
            return {**base, "status": BLOCKED, "reasons": ["NO_POC_DEMO_DATA"]}
        m = compute_metrics(poc_images, class_names, iou_thr)
        rep = precision_first_report(m)
        ds = json_dumps([{"id": str(i.get("image_id")), "gts": i.get("gts", []), "q": i.get("quality_flags", [])} for i in poc_images])
        base["poc_dataset_sha256"] = __import__("hashlib").sha256(ds.encode()).hexdigest()
        return {**base, "status": "POC_DEMO_ONLY", "reasons": [], "metrics_label": POC_LABEL, "evaluated_on": "POC_DEMO_DATA",
                "poc_demo_metrics": {"label": POC_LABEL, "metrics": m, "precision_first_report": rep,
                                     "low_quality_subset": low_quality_subset(poc_images, cfg, class_names, iou_thr, poc=True)}}
    raise EvaluationError(f"unknown evaluation mode {mode!r}")


BASELINE_OR_CANDIDATE_MISSING = "BASELINE_OR_CANDIDATE_MISSING"
NOT_A_PRODUCTION_RESULT = "NOT_A_PRODUCTION_RESULT"
NOT_A_POC_DEMO_RESULT = "NOT_A_POC_DEMO_RESULT"
HOLDOUT_MISMATCH = "HOLDOUT_MISMATCH"
LOW_QUALITY_SUBSET_MISMATCH = "LOW_QUALITY_SUBSET_MISMATCH"


def _delta(a: Optional[float], b: Optional[float]) -> Optional[float]:
    return None if a is None or b is None else b - a


def _side(m: Dict[str, Any]) -> Dict[str, Any]:
    return {"fppi": m["overall"]["fppi"], "false_positive_share": m["overall"]["false_positive_share"],
            "precision": m["overall"]["precision"], "recall": m["overall"]["recall"],
            "per_class_fppi": {k: v["fppi"] for k, v in m["per_class"].items()},
            "per_class_false_positive_share": {k: v["false_positive_share"] for k, v in m["per_class"].items()}}


def compare_before_after(mode: str, baseline: Optional[Dict[str, Any]], candidate: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """US-GAN-07: false-positive rate on LOW-QUALITY frames, before (baseline model) vs after (candidate model).

    PRODUCTION: both must be COMPLETED production evaluations on the same verified real hold-out (manifest hash) with the same
    non-empty low-quality frame set; otherwise BLOCKED. POC_DEMO: both POC_DEMO_ONLY results; labelled
    POC_DEMO_METRICS_NOT_PRODUCTION and never placed in production fields."""
    out = {"mode": mode, "headline_metric": "fppi_on_low_quality_frames", "production_comparison": None,
           "poc_demo_comparison": None}
    if baseline is None or candidate is None:
        reasons = [BASELINE_OR_CANDIDATE_MISSING]
        if mode == PRODUCTION:
            reasons.insert(0, HOLDOUT_NOT_AVAILABLE)
        return {**out, "status": BLOCKED, "reasons": reasons}
    reasons: List[str] = []
    if mode == PRODUCTION:
        for r in (baseline, candidate):
            if r.get("mode") != PRODUCTION or r.get("status") != "COMPLETED" or r.get("evaluated_on") != "REAL_HOLDOUT" \
                    or r.get("production_metrics") is None or r.get("poc_demo_metrics") is not None:
                for x in (r.get("reasons") or []):
                    if x not in reasons:
                        reasons.append(x)
                if NOT_A_PRODUCTION_RESULT not in reasons:
                    reasons.append(NOT_A_PRODUCTION_RESULT)
        if reasons:
            return {**out, "status": BLOCKED, "reasons": reasons}
        if baseline.get("holdout_manifest_sha256") != candidate.get("holdout_manifest_sha256") or not baseline.get("holdout_manifest_sha256"):
            reasons.append(HOLDOUT_MISMATCH)
        sa, sb = baseline.get("low_quality_subset") or {}, candidate.get("low_quality_subset") or {}
    elif mode == POC_DEMO:
        for r in (baseline, candidate):
            if r.get("mode") != POC_DEMO or r.get("status") != "POC_DEMO_ONLY" or r.get("production_metrics") is not None:
                if NOT_A_POC_DEMO_RESULT not in reasons:
                    reasons.append(NOT_A_POC_DEMO_RESULT)
        if reasons:
            return {**out, "status": BLOCKED, "reasons": reasons}
        sa = baseline["poc_demo_metrics"].get("low_quality_subset") or {}
        sb = candidate["poc_demo_metrics"].get("low_quality_subset") or {}
    else:
        raise EvaluationError(f"unknown comparison mode {mode!r}")
    for s in (sa, sb):
        if s.get("status") != "READY":
            for x in s.get("reasons") or [NO_LOW_QUALITY_HOLDOUT_FRAMES]:
                if x not in reasons:
                    reasons.append(x)
    if not reasons and sa.get("low_quality_ids_sha256") != sb.get("low_quality_ids_sha256"):
        reasons.append(LOW_QUALITY_SUBSET_MISMATCH)
    if reasons:
        return {**out, "status": BLOCKED, "reasons": reasons}
    before, after = _side(sa["metrics"]), _side(sb["metrics"])
    cmp = {"low_quality_frames": len(sa["low_quality_image_ids"]), "low_quality_ids_sha256": sa["low_quality_ids_sha256"],
           "definition": sa["definition"], "before": before, "after": after,
           "delta_after_minus_before": {"fppi": _delta(before["fppi"], after["fppi"]),
                                        "false_positive_share": _delta(before["false_positive_share"], after["false_positive_share"]),
                                        "precision": _delta(before["precision"], after["precision"]),
                                        "per_class_fppi": {k: _delta(before["per_class_fppi"][k], after["per_class_fppi"].get(k))
                                                           for k in before["per_class_fppi"]}},
           "baseline_model_version": baseline.get("model_version"), "candidate_model_version": candidate.get("model_version")}
    if mode == PRODUCTION:
        return {**out, "status": "COMPLETED", "reasons": [], "holdout_manifest_sha256": baseline["holdout_manifest_sha256"],
                "production_comparison": cmp}
    return {**out, "status": "POC_DEMO_ONLY", "reasons": [], "metrics_label": POC_LABEL,
            "poc_demo_comparison": {"label": POC_LABEL, **cmp}}


def assert_production_result(result: Dict[str, Any]) -> Dict[str, Any]:
    """Guard for any consumer (e.g. a later promotion step): only a COMPLETED PRODUCTION result on the real hold-out counts."""
    if result.get("mode") != PRODUCTION or result.get("status") != "COMPLETED" or result.get("evaluated_on") != "REAL_HOLDOUT" \
            or result.get("production_metrics") is None or result.get("poc_demo_metrics") is not None:
        raise EvaluationError("not a production evaluation on the real hold-out")
    return result["production_metrics"]
