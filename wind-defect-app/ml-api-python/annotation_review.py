"""
US-GAN-01 helper: human-reviewed ground-truth annotation preparation.

Model output is only ever a SUGGESTION (annotation_status = model_predicted).
Nothing becomes ground truth until a named human reviewer decides:

    approved        suggested boxes accepted as-is
    corrected       reviewer supplies the final YOLO boxes / class ids
    rejected        suggestions unusable; image stays unlabeled
    verified_clean  reviewer confirms no defects -> intentional EMPTY label file

Separation of data (enforced by path guards):
    gan_data/annotation/suggestions/<id>.json       write-once model suggestions
    gan_data/annotation/suggestion_labels/<id>.txt  predicted YOLO (has .predicted marker)
    gan_data/annotation/audit/audit_log.jsonl       append-only, hash-chained audit trail
    gan_data/annotation/review_package/            index.html / index.json for the reviewer
    gan_data/ground_truth/{images,labels,data.yaml}  authoritative, exported from audit events

Export reads the final label from audit events, never from suggestion files.

Commands:
  python annotation_review.py suggest --images <dir>
  python annotation_review.py package
  python annotation_review.py status
  python annotation_review.py show <image_id>
  python annotation_review.py approve-classes --reviewer <name> [--names a b c]
  python annotation_review.py review <image_id> --decision approved --reviewer <name>
  python annotation_review.py review <image_id> --decision corrected --reviewer <name> --box "2 0.5 0.5 0.1 0.1"
  python annotation_review.py review <image_id> --decision rejected|verified_clean --reviewer <name>
  python annotation_review.py export [--copy-images]
  python annotation_review.py verify-audit
"""
import argparse
import hashlib
import html
import json
import os
import re
import shutil
import stat
from datetime import datetime, timezone

import yaml

import gan_curation as gc

HERE = os.path.dirname(os.path.abspath(__file__))
DECISIONS = ("approved", "corrected", "rejected", "verified_clean")
EXPORTABLE = ("approved", "corrected", "verified_clean")
RESERVED_REVIEWERS = {"model", "auto", "system", "ai", "bot", "script", "yolo", "automatic"}
PREDICTED_STATUS = "model_predicted"


class ReviewError(ValueError):
    """Invalid review input or workflow state."""


class SeparationError(RuntimeError):
    """A write would mix predicted data with authoritative ground truth."""


# ----------------------------------------------------------------- paths / guards
def workflow_paths(cfg):
    wf = cfg["annotation_workflow"]
    ws = gc._abs(wf["workspace_dir"])
    gt = gc._abs(wf["ground_truth_dir"])
    return {
        "ws": ws,
        "suggestions": os.path.join(ws, "suggestions"),
        "suggestion_labels": os.path.join(ws, "suggestion_labels"),
        "package": os.path.join(ws, "review_package"),
        "audit_log": os.path.join(ws, "audit", "audit_log.jsonl"),
        "class_mapping": os.path.join(ws, "class_mapping.json"),
        "gt": gt,
        "gt_labels": os.path.join(gt, "labels"),
        "gt_images": os.path.join(gt, "images"),
        "data_yaml": os.path.join(gt, "data.yaml"),
        "manifest": os.path.join(gt, "export_manifest.json"),
    }


def assert_separated(paths):
    """Predictions and ground truth must live in disjoint trees."""
    if gc._inside(paths["gt"], paths["ws"]) or gc._inside(paths["ws"], paths["gt"]):
        raise SeparationError("ground_truth_dir and workspace_dir must not contain each other")


def _guard_prediction_write(path, paths):
    if gc._inside(path, paths["gt"]):
        raise SeparationError(f"refusing to write model predictions into ground truth: {path}")


def _guard_ground_truth_write(path, paths):
    if gc._inside(path, paths["ws"]):
        raise SeparationError(f"refusing to write ground truth into the suggestion workspace: {path}")


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _lock(path):
    os.chmod(path, stat.S_IREAD)


def _write_text(path, text, lock=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    if lock:
        _lock(path)


def _canon(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# ----------------------------------------------------------------- audit trail
class AuditLog:
    """Append-only JSONL log. Every event embeds the hash of the previous one."""

    def __init__(self, path):
        self.path = path

    def events(self):
        if not os.path.exists(self.path):
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def head(self):
        ev = self.events()
        return ev[-1]["hash"] if ev else "0" * 64

    def append(self, event):
        events = self.events()
        event = dict(event)
        event["seq"] = len(events) + 1
        event["prev_hash"] = events[-1]["hash"] if events else "0" * 64
        event["hash"] = _sha(_canon(event))
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with open(self.path, "a", encoding="utf-8", newline="\n") as f:  # append only
            f.write(_canon(event) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return event

    def verify(self):
        """Return a list of problems; empty means the chain is intact."""
        problems, prev = [], "0" * 64
        for i, ev in enumerate(self.events(), 1):
            body = {k: v for k, v in ev.items() if k != "hash"}
            if ev.get("seq") != i:
                problems.append(f"event {i}: bad sequence number")
            if ev.get("prev_hash") != prev:
                problems.append(f"event {i}: broken chain link")
            if _sha(_canon(body)) != ev.get("hash"):
                problems.append(f"event {i}: content hash mismatch (tampered)")
            prev = ev.get("hash")
        return problems


def audit_for(cfg):
    return AuditLog(workflow_paths(cfg)["audit_log"])


# ----------------------------------------------------------------- image ids
def make_image_ids(image_paths):
    """Stable id per image = sanitised file stem (matches YOLO label naming); hash suffix on collision."""
    ids, seen = {}, {}
    for p in sorted(image_paths):
        stem = re.sub(r"[^A-Za-z0-9._-]", "_", os.path.splitext(os.path.basename(p))[0])
        if stem in seen:
            stem = f"{stem}_{hashlib.sha1(p.encode()).hexdigest()[:6]}"
        seen[stem] = p
        ids[p] = stem
    return ids


# ----------------------------------------------------------------- YOLO helpers
def xyxy_to_yolo(box, w, h):
    x1, y1, x2, y2 = [float(v) for v in box]
    x1, x2 = max(0.0, min(x1, w)), max(0.0, min(x2, w))
    y1, y2 = max(0.0, min(y1, h)), max(0.0, min(y2, h))
    return [round((x1 + x2) / 2 / w, 6), round((y1 + y2) / 2 / h, 6),
            round((x2 - x1) / w, 6), round((y2 - y1) / h, 6)]


def parse_yolo_line(line, n_classes):
    """Validate 'cls cx cy w h' -> dict. Raises ReviewError on any problem."""
    tok = line.split()
    if len(tok) != 5:
        raise ReviewError(f"expected 5 values 'class cx cy w h', got: {line!r}")
    try:
        cid = int(tok[0])
        cx, cy, w, h = (float(t) for t in tok[1:])
    except ValueError:
        raise ReviewError(f"non-numeric value in: {line!r}")
    if not 0 <= cid < n_classes:
        raise ReviewError(f"class id {cid} outside 0..{n_classes - 1}")
    if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)) or w <= 0 or h <= 0:
        raise ReviewError(f"box values must be normalised 0..1 with w,h > 0: {line!r}")
    return {"class_id": cid, "cx": cx, "cy": cy, "w": w, "h": h}


def yolo_text(boxes):
    return "".join(f"{b['class_id']} {b['cx']:.6f} {b['cy']:.6f} {b['w']:.6f} {b['h']:.6f}\n" for b in boxes)


# ----------------------------------------------------------------- suggestions (model_predicted)
def load_suggestion(cfg, image_id):
    p = os.path.join(workflow_paths(cfg)["suggestions"], image_id + ".json")
    if not os.path.isfile(p):
        raise ReviewError(f"no suggestion for image id {image_id!r}")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def list_suggestions(cfg):
    d = workflow_paths(cfg)["suggestions"]
    if not os.path.isdir(d):
        return []
    out = []
    for n in sorted(os.listdir(d)):
        if n.endswith(".json"):
            with open(os.path.join(d, n), encoding="utf-8") as f:
                out.append(json.load(f))
    return out


def make_engine(cfg):
    """Existing detection pipeline, used read-only."""
    from advanced_combined_inference import AdvancedCombinedWindTurbineInference
    wf = cfg["annotation_workflow"]
    return AdvancedCombinedWindTurbineInference(
        components_model_path=gc._abs(wf["components_model"]),
        anomaly_model_path=gc._abs(wf["anomaly_model"]),
        slice_size=wf["slice_size"])


def build_suggestion(image_id, image_path, rel, width, height, result, class_names, class_source,
                     image_sha, models, thresholds):
    comps = [{"class": c["class"], "confidence": c["confidence"], "bbox_xyxy": c["bbox"]}
             for c in result.get("components", [])]
    assoc = result.get("associations", [])
    defects = []
    for i, a in enumerate(result.get("anomalies", [])):
        comp = None
        if i < len(assoc) and assoc[i].get("component"):
            c = assoc[i]["component"]
            comp = {"class": c["class"], "confidence": c["confidence"], "method": assoc[i].get("method")}
        name = a["class"]
        defects.append({
            "index": i,
            "class": name,
            "class_id": class_names.index(name) if name in class_names else None,
            "confidence": a["confidence"],
            "bbox_xyxy": [float(v) for v in a["bbox"]],
            "yolo": xyxy_to_yolo(a["bbox"], width, height),
            "component": comp,
        })
    top = max(comps, key=lambda c: c["confidence"], default=None)
    return {
        "schema": 1,
        "image_id": image_id,
        "image_path": os.path.abspath(image_path),
        "image_rel": rel,
        "image_sha256": image_sha,
        "width": width,
        "height": height,
        "annotation_status": PREDICTED_STATUS,
        "model_predicted": True,
        "ground_truth": False,
        "generated": _now(),
        "models": models,
        "thresholds": thresholds,
        "class_names": class_names,
        "class_source": class_source,
        "defects": defects,
        "components": comps,
        "suggested_component": ({"class": top["class"], "confidence": top["confidence"]} if top else None),
    }


def generate_suggestions(cfg, images_dir, engine=None, limit=None, progress=None, checkpoint_loader=None):
    """Run the existing models once per image. Existing suggestions are never overwritten."""
    import cv2
    paths = workflow_paths(cfg)
    assert_separated(paths)
    names, source = gc.resolve_class_names(dict(cfg, images_dir=images_dir), checkpoint_loader)
    images = gc.list_real_images([images_dir], cfg["image_extensions"])
    if limit:
        images = images[:limit]
    if not images:
        raise ReviewError(f"no real images under {images_dir}")
    ids = make_image_ids(images)
    wf = cfg["annotation_workflow"]
    models = {}
    for key, rel in (("anomaly", wf["anomaly_model"]), ("components", wf["components_model"])):
        mp = gc._abs(rel)
        models[key] = {"path": mp, "sha256": gc.sha256_file(mp) if os.path.isfile(mp) else None}
    thresholds = {"anomaly_conf": wf["anomaly_conf"], "components_conf": wf["components_conf"]}
    created, skipped = [], []
    engine_ready = engine
    for n, path in enumerate(images, 1):
        iid = ids[path]
        out = os.path.join(paths["suggestions"], iid + ".json")
        _guard_prediction_write(out, paths)
        if os.path.exists(out):
            skipped.append(iid)
            continue
        if engine_ready is None:
            engine_ready = make_engine(cfg)
        img = cv2.imread(path)
        if img is None:
            raise ReviewError(f"unreadable image: {path}")
        h, w = img.shape[:2]
        result = engine_ready.process_single_image(
            path, components_conf=wf["components_conf"], anomaly_conf=wf["anomaly_conf"],
            save_slices=False)
        sug = build_suggestion(iid, path, os.path.relpath(path, images_dir), w, h, result, names, source,
                               gc.sha256_file(path), models, thresholds)
        _write_text(out, json.dumps(sug, indent=2), lock=True)
        lbl = os.path.join(paths["suggestion_labels"], iid + ".txt")
        _guard_prediction_write(lbl, paths)
        _write_text(lbl, "".join(
            f"{d['class_id']} {d['yolo'][0]:.6f} {d['yolo'][1]:.6f} {d['yolo'][2]:.6f} {d['yolo'][3]:.6f}\n"
            for d in sug["defects"] if d["class_id"] is not None), lock=True)
        created.append(iid)
        if progress:
            progress(n, len(images), iid)
    marker = os.path.join(paths["suggestion_labels"], ".predicted")
    _write_text(marker, "model-made suggestions; never ground truth\n")
    return {"created": created, "skipped_existing": skipped, "class_source": source}


# ----------------------------------------------------------------- class mapping approval
def mapping_hash(names):
    return _sha(_canon(list(names)))


def load_class_mapping(cfg):
    p = workflow_paths(cfg)["class_mapping"]
    if not os.path.isfile(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def approve_class_mapping(cfg, reviewer, names=None, checkpoint_loader=None, now=None):
    reviewer = _check_reviewer(reviewer)
    paths = workflow_paths(cfg)
    if names:
        names, source = [str(n) for n in names], {"type": "reviewer_supplied", "path": None, "authoritative": True}
    else:
        names, source = gc.resolve_class_names(cfg, checkpoint_loader)
    if not names or len(set(names)) != len(names):
        raise ReviewError("class names must be non-empty and unique")
    mapping = {"names": names, "mapping_hash": mapping_hash(names), "approved_by": reviewer,
               "approved_at": now or _now(), "resolved_from": source}
    _write_text(paths["class_mapping"], json.dumps(mapping, indent=2), lock=True)
    audit_for(cfg).append({"type": "class_mapping_approved", "timestamp": mapping["approved_at"],
                           "reviewer": reviewer, "names": names, "mapping_hash": mapping["mapping_hash"],
                           "resolved_from": source})
    return mapping


# ----------------------------------------------------------------- review decisions
def _check_reviewer(reviewer):
    r = (reviewer or "").strip()
    if not r or r.lower() in RESERVED_REVIEWERS:
        raise ReviewError("a real reviewer name is required (not empty / model / auto / system)")
    return r


def latest_reviews(events):
    """image_id -> latest review event (history is kept in the log)."""
    out = {}
    for ev in live_events(events):  # undone events are ignored (the log itself is never edited)
        if ev.get("type") == "review":
            out[ev["image_id"]] = ev
    return out


def record_review(cfg, image_id, decision, reviewer, boxes=None, notes="", now=None):
    """Append one human decision to the audit log and return the event."""
    if decision not in DECISIONS:
        raise ReviewError(f"decision must be one of {DECISIONS}")
    reviewer = _check_reviewer(reviewer)
    sug = load_suggestion(cfg, image_id)
    log = audit_for(cfg)
    mapping = load_class_mapping(cfg)
    if decision == "verified_clean":
        assert_clean_allowed(sug, log.events())
    final = {"boxes": [], "yolo_lines": [], "mapping_hash": mapping["mapping_hash"] if mapping else None}

    if decision != "rejected":
        if not mapping:
            raise ReviewError("approve the class mapping first: annotation_review.py approve-classes")
        names = mapping["names"]
        if decision == "approved":
            if not sug["defects"]:
                raise ReviewError("nothing to approve (no suggested boxes); use verified_clean or corrected")
            if boxes:
                raise ReviewError("'approved' accepts the suggestion as-is; use 'corrected' to change boxes")
            final_boxes = []
            for d in sug["defects"]:
                if d["class"] not in names:
                    raise ReviewError(f"suggested class {d['class']!r} is not in the approved class mapping")
                cx, cy, w, h = d["yolo"]
                final_boxes.append({"class_id": names.index(d["class"]), "cx": cx, "cy": cy, "w": w, "h": h})
        elif decision == "corrected":
            if not boxes:
                raise ReviewError("'corrected' needs at least one --box / --labels-file line "
                                  "(for no defects use verified_clean)")
            final_boxes = [parse_yolo_line(b, len(names)) if isinstance(b, str) else b for b in boxes]
        else:  # verified_clean
            if boxes:
                raise ReviewError("verified_clean must not have boxes")
            final_boxes = []
        final["boxes"] = [dict(b, **{"class": names[b["class_id"]]}) for b in final_boxes]
        final["yolo_lines"] = [l for l in yolo_text(final_boxes).splitlines()]

    previous = latest_reviews(log.events()).get(image_id)
    return log.append({
        "type": "review",
        "timestamp": now or _now(),
        "reviewer": reviewer,
        "image_id": image_id,
        "decision": decision,
        "notes": notes or "",
        "original_prediction": sug,  # full immutable snapshot incl. confidences & components
        "original_prediction_sha256": _sha(_canon(sug)),
        "final_label": final,
        "previous_decision": previous["decision"] if previous else None,
    })


def review_status_map(cfg):
    """image_id -> status: pending / approved / corrected / rejected / verified_clean."""
    reviews = latest_reviews(audit_for(cfg).events())
    return {s["image_id"]: (reviews[s["image_id"]]["decision"] if s["image_id"] in reviews else "pending")
            for s in list_suggestions(cfg)}


def status_summary(cfg):
    m = review_status_map(cfg)
    counts = {k: 0 for k in ("pending",) + DECISIONS}
    for v in m.values():
        counts[v] += 1
    return {"total_images": len(m), "awaiting_review": counts["pending"], "counts": counts}


# ----------------------------------------------------------------- per-box review
KEPT = ("accepted", "corrected", "added")  # statuses that become part of the final label
UNDOABLE_TYPES = ("box_action", "review")


def box_id_for(image_id, index):
    """Stable id derived from the write-once suggestion (suggestion files are never changed)."""
    return f"{image_id}:{int(index):03d}"


def parse_box_id(box_id, image_id=None):
    if ":" in box_id:
        img, key = box_id.rsplit(":", 1)
    elif image_id:
        img, key = image_id, box_id
    else:
        raise ReviewError(f"box id {box_id!r} needs the form <image_id>:<NNN> (or pass --image)")
    m = re.fullmatch(r"(m?)(\d+)", key)
    if not m:
        raise ReviewError(f"bad box id {box_id!r}: expected <image_id>:<NNN> or <image_id>:m<NNN>")
    if image_id and img != image_id:
        raise ReviewError(f"box id {box_id!r} does not belong to image {image_id!r}")
    return img, f"{m.group(1)}{int(m.group(2)):03d}"


def resolve_box_ids(box_ids, image_id=None):
    imgs, out = set(), []
    for b in box_ids:
        img, key = parse_box_id(b, image_id)
        imgs.add(img)
        cid = f"{img}:{key}"
        if cid not in out:
            out.append(cid)
    if len(imgs) != 1:
        raise ReviewError("all box ids in one command must belong to the same image")
    return imgs.pop(), out


def undone_seqs(events):
    return {e["target_seq"] for e in events if e.get("type") == "undo"}


def live_events(events):
    """Events that have not been undone. Undo is itself an appended event; nothing is edited."""
    gone = undone_seqs(events)
    return [e for e in events if e.get("seq") not in gone]


def _norm_xyxy(yolo):
    cx, cy, w, h = yolo
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def iou_norm(a, b):
    ax1, ay1, ax2, ay2 = _norm_xyxy(a)
    bx1, by1, bx2, by2 = _norm_xyxy(b)
    iw, ih = max(0.0, min(ax2, bx2) - max(ax1, bx1)), max(0.0, min(ay2, by2) - max(ay1, by1))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def find_duplicate_candidates(boxes, threshold):
    """boxes: dicts with box_id, class, confidence (optional) and yolo=[cx,cy,w,h]."""
    pairs = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            v = iou_norm(a["yolo"], b["yolo"])
            if v >= threshold:
                ca, cb = a.get("confidence") or 0, b.get("confidence") or 0
                pairs.append({"a": a["box_id"], "b": b["box_id"], "iou": round(v, 3),
                              "same_class": a["class"] == b["class"],
                              "higher_confidence": a["box_id"] if ca >= cb else b["box_id"]})
    return pairs


def suggestion_duplicates(cfg, sug):
    thr = cfg["annotation_workflow"].get("duplicate_iou_threshold", 0.30)
    return find_duplicate_candidates(
        [{"box_id": box_id_for(sug["image_id"], d["index"]), "class": d["class"],
          "confidence": d["confidence"], "yolo": d["yolo"]} for d in sug["defects"]], thr)


def validate_geometry(cx, cy, w, h):
    vals = (cx, cy, w, h)
    if not all(isinstance(v, (int, float)) and v == v for v in vals):
        raise ReviewError("cx cy width height must be numbers")
    if not all(0.0 <= v <= 1.0 for v in vals) or w <= 0 or h <= 0:
        raise ReviewError("cx cy width height must be normalised 0..1 with width,height > 0")
    eps = 1e-6
    if cx - w / 2 < -eps or cx + w / 2 > 1 + eps or cy - h / 2 < -eps or cy + h / 2 > 1 + eps:
        raise ReviewError("box extends outside the image (cx +/- width/2 and cy +/- height/2 must stay in 0..1)")
    return [float(cx), float(cy), float(w), float(h)]


def _initial_state(sug):
    state = {}
    for d in sug["defects"]:
        bid = box_id_for(sug["image_id"], d["index"])
        cx, cy, w, h = d["yolo"]
        state[bid] = {"box_id": bid, "origin": "suggested", "index": d["index"], "status": "pending",
                      "class": d["class"], "class_id": None, "cx": cx, "cy": cy, "w": w, "h": h}
    return state


def _state_from_event(ev):
    key = ev["box_id"].rsplit(":", 1)[1]
    return dict(ev["final_box"], box_id=ev["box_id"], origin="manual" if key.startswith("m") else "suggested",
                index=int(key.lstrip("m")))


def replay_box_state(sug, events):
    """Rebuild every box's current state from the live (not undone) audit events."""
    state = _initial_state(sug)
    for ev in live_events(events):
        if ev.get("type") == "box_action" and ev.get("image_id") == sug["image_id"]:
            state[ev["box_id"]] = _state_from_event(ev)
    return state


def _geom(st):
    return [round(float(st[k]), 6) for k in ("cx", "cy", "w", "h")]


def _kept_status(st, sug):
    if st["origin"] == "manual":
        return "added"
    orig = sug["defects"][st["index"]]
    modified = st["class"] != orig["class"] or _geom(st) != [round(v, 6) for v in orig["yolo"]]
    return "corrected" if modified else "accepted"


def _final(st, status, class_name=None, class_id=None, geometry=None):
    g = geometry or [st["cx"], st["cy"], st["w"], st["h"]]
    return {"status": status, "class": class_name if class_name is not None else st["class"],
            "class_id": class_id if class_id is not None else st.get("class_id"),
            "cx": g[0], "cy": g[1], "w": g[2], "h": g[3]}


def _need_mapping(cfg):
    mapping = load_class_mapping(cfg)
    if not mapping:
        raise ReviewError("approve the class mapping first: annotation_review.py approve-classes")
    return mapping


def _get(state, bid):
    if bid not in state:
        raise ReviewError(f"unknown box id {bid!r} (not a suggested box and not a live manual box)")
    return state[bid]


def _plan_accept(sug, state, ids, mapping):
    plans = []
    for bid in ids:
        st = _get(state, bid)
        if st["origin"] == "manual":
            raise ReviewError(f"{bid} is a manually added box and is already part of the final label")
        if st["class"] not in mapping["names"]:
            raise ReviewError(f"suggested class {st['class']!r} of {bid} is not in the approved class mapping")
        cid = mapping["names"].index(st["class"])
        fb = _final(st, _kept_status(st, sug), class_id=cid)
        plans.append({"box_id": bid, "action": "accept", "final_box": fb, "prior": dict(st)})
    return plans


def _plan_reject(state, ids):
    return [{"box_id": bid, "action": "reject", "final_box": _final(_get(state, bid), "rejected"),
             "prior": dict(_get(state, bid))} for bid in ids]


def _plan_edit(sug, state, bid, mapping, action, class_id=None, geometry=None):
    st = _get(state, bid)
    names = mapping["names"]
    name, cid = st["class"], st.get("class_id")
    if class_id is not None:
        if not isinstance(class_id, int) or not 0 <= class_id < len(names):
            raise ReviewError(f"class id {class_id!r} outside 0..{len(names) - 1}")
        name, cid = names[class_id], class_id
    elif cid is None:
        if name not in names:
            raise ReviewError(f"class {name!r} of {bid} is not in the approved class mapping")
        cid = names.index(name)
    geom = validate_geometry(*geometry) if geometry else [st["cx"], st["cy"], st["w"], st["h"]]
    cand = dict(st, **{"class": name, "cx": geom[0], "cy": geom[1], "w": geom[2], "h": geom[3]})
    return {"box_id": bid, "action": action,
            "final_box": _final(st, _kept_status(cand, sug), name, cid, geom), "prior": dict(st)}


def _next_manual_key(events, image_id):
    n = sum(1 for e in events if e.get("type") == "box_action" and e.get("image_id") == image_id
            and e.get("action") == "add_box")  # counts undone adds too, so ids are never reused
    return f"m{n + 1:03d}"


def _commit(log, sug, plans, reviewer, notes, now):
    """Append one audit event per box. Called only after every plan has been validated."""
    sha = _sha(_canon(sug))
    out = []
    for p in plans:
        key = p["box_id"].rsplit(":", 1)[1]
        orig = None
        if not key.startswith("m"):
            d = sug["defects"][int(key)]
            orig = {k: d[k] for k in ("index", "class", "class_id", "confidence", "bbox_xyxy", "yolo", "component")}
        fb = p["final_box"]
        out.append(log.append({
            "type": "box_action", "timestamp": now or _now(), "reviewer": reviewer,
            "image_id": sug["image_id"], "box_id": p["box_id"], "action": p["action"],
            "original_box": orig, "original_class": orig["class"] if orig else None,
            "final_box": fb, "final_class": None if fb["status"] == "rejected" else fb["class"],
            "previous_box": {k: p["prior"].get(k) for k in ("status", "class", "class_id", "cx", "cy", "w", "h")}
            if p["prior"] else None,
            "notes": notes or "", "original_prediction_sha256": sha}))
    return out


def _context(cfg, image_id, need_mapping=True):
    sug = load_suggestion(cfg, image_id)
    log = audit_for(cfg)
    events = log.events()
    mapping = _need_mapping(cfg) if need_mapping else load_class_mapping(cfg)
    return sug, log, events, mapping, replay_box_state(sug, events)


def accept_boxes(cfg, box_ids, reviewer, notes="", image_id=None, now=None):
    reviewer = _check_reviewer(reviewer)
    image_id, ids = resolve_box_ids(box_ids, image_id)
    sug, log, _, mapping, state = _context(cfg, image_id)
    return _commit(log, sug, _plan_accept(sug, state, ids, mapping), reviewer, notes, now)


def reject_boxes(cfg, box_ids, reviewer, notes="", image_id=None, now=None):
    reviewer = _check_reviewer(reviewer)
    image_id, ids = resolve_box_ids(box_ids, image_id)
    sug, log, _, _, state = _context(cfg, image_id, need_mapping=False)
    return _commit(log, sug, _plan_reject(state, ids), reviewer, notes, now)


def change_class(cfg, box_id, class_id, reviewer, notes="", image_id=None, now=None):
    reviewer = _check_reviewer(reviewer)
    image_id, ids = resolve_box_ids([box_id], image_id)
    sug, log, _, mapping, state = _context(cfg, image_id)
    plan = _plan_edit(sug, state, ids[0], mapping, "change_class", class_id=class_id)
    return _commit(log, sug, [plan], reviewer, notes, now)[0]


def update_box(cfg, box_id, cx, cy, w, h, reviewer, notes="", image_id=None, now=None):
    reviewer = _check_reviewer(reviewer)
    image_id, ids = resolve_box_ids([box_id], image_id)
    sug, log, _, mapping, state = _context(cfg, image_id)
    plan = _plan_edit(sug, state, ids[0], mapping, "update_box", geometry=(cx, cy, w, h))
    return _commit(log, sug, [plan], reviewer, notes, now)[0]


def add_box(cfg, image_id, class_id, cx, cy, w, h, reviewer, notes="", now=None):
    reviewer = _check_reviewer(reviewer)
    sug, log, events, mapping, state = _context(cfg, image_id)
    if not isinstance(class_id, int) or not 0 <= class_id < len(mapping["names"]):
        raise ReviewError(f"class id {class_id!r} outside 0..{len(mapping['names']) - 1}")
    geom = validate_geometry(cx, cy, w, h)
    bid = f"{image_id}:{_next_manual_key(events, image_id)}"
    fb = {"status": "added", "class": mapping["names"][class_id], "class_id": class_id,
          "cx": geom[0], "cy": geom[1], "w": geom[2], "h": geom[3]}
    return _commit(log, sug, [{"box_id": bid, "action": "add_box", "final_box": fb, "prior": None}],
                   reviewer, notes, now)[0]


def assert_clean_allowed(sug, events):
    """verified_clean is only valid when the final box list is empty."""
    kept = [b for b in replay_box_state(sug, events).values() if b["status"] in KEPT]
    if kept:
        raise ReviewError(f"{len(kept)} accepted/corrected/added boxes exist; verified_clean needs an empty "
                          "final box list (reject those boxes or undo them first)")
    prev = latest_reviews(events).get(sug["image_id"])
    if prev and prev["final_label"]["yolo_lines"]:
        raise ReviewError("the latest finalized label still has boxes; undo it before marking verified_clean")


def undo_last(cfg, image_id, reviewer, seq=None, notes="", now=None):
    """Append an undo event for the latest live action (or --seq) of this image."""
    reviewer = _check_reviewer(reviewer)
    sug = load_suggestion(cfg, image_id)
    log = audit_for(cfg)
    events = log.events()
    cands = [e for e in live_events(events) if e.get("image_id") == image_id and e.get("type") in UNDOABLE_TYPES]
    if seq is not None:
        target = next((e for e in cands if e["seq"] == seq), None)
        if target is None:
            raise ReviewError(f"event #{seq} is not an undoable, un-undone action of image {image_id!r}")
    elif cands:
        target = cands[-1]
    else:
        raise ReviewError(f"nothing to undo for image {image_id!r}")
    ev = {"type": "undo", "timestamp": now or _now(), "reviewer": reviewer, "image_id": image_id,
          "action": "undo", "target_seq": target["seq"], "target_type": target["type"],
          "undone_action": target.get("action") or target.get("decision"), "notes": notes or ""}
    if target["type"] == "box_action":  # per-box change: record the box as it is after the undo
        after = replay_box_state(sug, events + [{"type": "undo", "target_seq": target["seq"], "seq": 10 ** 9}])
        st = after.get(target["box_id"])
        fb = {k: st[k] for k in ("status", "class", "class_id", "cx", "cy", "w", "h")} if st else None
        ev.update(box_id=target["box_id"], original_box=target["original_box"],
                  original_class=target["original_class"], final_box=fb,
                  final_class=fb["class"] if fb and fb["status"] != "rejected" else None)
    return log.append(ev)


def finalize_image(cfg, image_id, reviewer, confirm_remaining=None, empty_as=None, allow_overlaps=False,
                   notes="", now=None):
    """Turn per-box decisions into the image's final label (an ordinary 'review' event).

    Writes only to the audit log. ground_truth/ is untouched until `export`."""
    reviewer = _check_reviewer(reviewer)
    if confirm_remaining not in (None, "accept", "reject"):
        raise ReviewError("--confirm-remaining must be 'accept' or 'reject'")
    if empty_as not in (None, "verified_clean", "rejected"):
        raise ReviewError("--empty-as must be 'verified_clean' or 'rejected'")
    sug, log, events, mapping, state = _context(cfg, image_id)
    pending = [b for b, s in state.items() if s["origin"] == "suggested" and s["status"] == "pending"]
    plans = []
    if pending:
        if not confirm_remaining:
            raise ReviewError(f"{len(pending)} suggested boxes have no decision: {', '.join(pending)}. Decide each "
                              "box, or pass --confirm-remaining accept|reject to explicitly confirm the rest")
        plans = (_plan_accept(sug, state, pending, mapping) if confirm_remaining == "accept"
                 else _plan_reject(state, pending))
        for p in plans:  # simulate before anything is written
            state[p["box_id"]] = dict(state[p["box_id"]], **p["final_box"])
    kept = [s for s in state.values() if s["status"] in KEPT]
    thr = cfg["annotation_workflow"].get("duplicate_iou_threshold", 0.30)
    overlaps = find_duplicate_candidates(
        [{"box_id": s["box_id"], "class": s["class"], "confidence": 0, "yolo": [s["cx"], s["cy"], s["w"], s["h"]]}
         for s in kept], thr)
    if overlaps and not allow_overlaps:
        desc = "; ".join(f"{p['a']} / {p['b']} (IoU {p['iou']})" for p in overlaps)
        raise ReviewError(f"kept boxes overlap at IoU >= {thr}: {desc}. Reject one of each pair, or pass "
                          "--allow-overlaps if they are genuinely separate defects")
    if kept:
        if empty_as:
            raise ReviewError("--empty-as only applies when the final box list is empty")
        suggested = [s for s in state.values() if s["origin"] == "suggested"]
        decision = ("approved" if all(s["status"] == "accepted" for s in suggested)
                    and not any(s["origin"] == "manual" for s in state.values()) else "corrected")
    else:
        if not empty_as:
            raise ReviewError("the final box list is empty; choose --empty-as verified_clean (no defects in the "
                              "image) or --empty-as rejected (predictions unusable, image stays unlabeled)")
        decision = empty_as
    bulk = _commit(log, sug, plans, reviewer, "confirmed remaining boxes at finalize (--confirm-remaining "
                   f"{confirm_remaining})", now) if plans else []
    order = sorted(kept, key=lambda s: (s["origin"] == "manual", s["index"]))
    boxes = [{"class_id": s["class_id"], "cx": s["cx"], "cy": s["cy"], "w": s["w"], "h": s["h"],
              "class": s["class"], "box_id": s["box_id"]} for s in order]
    final = {"boxes": boxes, "yolo_lines": yolo_text(boxes).splitlines(), "mapping_hash": mapping["mapping_hash"]}
    live = live_events(log.events())
    basis = max((e["seq"] for e in live if e.get("type") == "box_action" and e.get("image_id") == image_id),
                default=None)
    previous = latest_reviews(log.events()).get(image_id)
    return log.append({
        "type": "review", "source": "per_box", "timestamp": now or _now(), "reviewer": reviewer,
        "image_id": image_id, "decision": decision, "notes": notes or "",
        "original_prediction": sug, "original_prediction_sha256": _sha(_canon(sug)),
        "final_label": final, "previous_decision": previous["decision"] if previous else None,
        "basis_seq": basis, "confirmed_remaining": confirm_remaining,
        "auto_decided_boxes": [e["box_id"] for e in bulk], "overlap_override": bool(overlaps),
        "box_summary": [{"box_id": s["box_id"], "status": s["status"], "class": s["class"]}
                        for s in state.values()]})


def box_progress(sug, events):
    state = replay_box_state(sug, events)
    suggested = [s for s in state.values() if s["origin"] == "suggested"]
    live = live_events(events)
    last_box = max((e["seq"] for e in live if e.get("type") == "box_action" and e.get("image_id") == sug["image_id"]),
                   default=0)
    rev = latest_reviews(events).get(sug["image_id"])
    return {"state": state, "total": len(suggested),
            "decided": sum(1 for s in suggested if s["status"] != "pending"),
            "pending_boxes": [s["box_id"] for s in suggested if s["status"] == "pending"],
            "finalized_via": (rev.get("source") or "image_level") if rev else None,
            "edits_after_finalize": bool(rev and last_box > rev["seq"])}


# ----------------------------------------------------------------- review package
STATUS_COLORS = {"pending": (0, 0, 255), "accepted": (0, 170, 0), "corrected": (255, 120, 0),
                 "rejected": (150, 150, 150), "added": (255, 0, 255)}  # BGR


def render_preview(image, sug, max_w, states=None):
    import cv2
    vis = image.copy()
    h, w = vis.shape[:2]
    thick = max(2, w // 700)
    font = max(0.6, w / 2400)

    def draw(x1, y1, x2, y2, status, label):
        col = STATUS_COLORS[status]
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), col, 1 if status == "rejected" else thick)
        cv2.putText(vis, label, (int(x1), max(int(y1) - 6, 24)), cv2.FONT_HERSHEY_SIMPLEX, font,
                    (0, 255, 255) if status == "pending" else col, thick, cv2.LINE_AA)

    for d in sug["defects"]:
        st = (states or {}).get(box_id_for(sug["image_id"], d["index"]))
        status = st["status"] if st else "pending"
        if st and status != "pending":
            x1, y1, x2, y2 = [v * s for v, s in zip(_norm_xyxy([st["cx"], st["cy"], st["w"], st["h"]]), (w, h, w, h))]
        else:
            x1, y1, x2, y2 = d["bbox_xyxy"]
        tag = f" [{status}]" if status != "pending" else ""
        draw(x1, y1, x2, y2, status, f"{d['index']}:{d['class']} {d['confidence']:.2f}{tag}")
    for st in (states or {}).values():
        if st["origin"] == "manual":
            x1, y1, x2, y2 = [v * s for v, s in zip(_norm_xyxy([st["cx"], st["cy"], st["w"], st["h"]]), (w, h, w, h))]
            draw(x1, y1, x2, y2, "added", f"{st['box_id'].rsplit(':', 1)[1]}:{st['class']} [added]")
    cv2.putText(vis, "MODEL SUGGESTION - NOT GROUND TRUTH", (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.8, w / 2000), (0, 0, 255), thick, cv2.LINE_AA)
    return vis


def _resize(image, max_w):
    import cv2
    h, w = image.shape[:2]
    if w <= max_w:
        return image
    return cv2.resize(image, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)


def confidence_bucket(conf, bounds):
    lo, hi = bounds
    return "low" if conf < lo else ("mid" if conf < hi else "high")


def build_review_package(cfg):
    """Regenerates previews / index.json / index.html from existing suggestions + audit log.
    No model is loaded and no inference is run."""
    import cv2
    paths = workflow_paths(cfg)
    pkg = paths["package"]
    prev_dir = os.path.join(pkg, "previews")
    os.makedirs(prev_dir, exist_ok=True)
    status = review_status_map(cfg)
    events = audit_for(cfg).events()
    wf = cfg["annotation_workflow"]
    max_w = wf["preview_width"]
    bounds = wf.get("confidence_filter_bounds", [0.40, 0.70])
    entries, classes, comps_seen = [], set(), set()
    for sug in list_suggestions(cfg):
        iid = sug["image_id"]
        prog = box_progress(sug, events)
        dups = suggestion_duplicates(cfg, sug)
        dup_ids = {}
        for p in dups:
            dup_ids.setdefault(p["a"], []).append(p["b"])
            dup_ids.setdefault(p["b"], []).append(p["a"])
        img = cv2.imread(sug["image_path"])
        if img is not None:
            cv2.imwrite(os.path.join(prev_dir, iid + "_original.jpg"), _resize(img, max_w),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            cv2.imwrite(os.path.join(prev_dir, iid + "_suggested.jpg"),
                        _resize(render_preview(img, sug, max_w, prog["state"]), max_w),
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
        defects = []
        for d in sug["defects"]:
            bid = box_id_for(iid, d["index"])
            comp = d["component"]["class"] if d["component"] else "none"
            classes.add(d["class"])
            comps_seen.add(comp)
            defects.append({"box_id": bid, "index": d["index"], "class": d["class"], "class_id": d["class_id"],
                            "confidence": d["confidence"], "confidence_bucket": confidence_bucket(d["confidence"], bounds),
                            "bbox_xyxy": d["bbox_xyxy"], "yolo": d["yolo"], "component": d["component"],
                            "box_status": prog["state"][bid]["status"], "duplicate_candidates": dup_ids.get(bid, [])})
        manual = [{"box_id": s["box_id"], "class": s["class"], "class_id": s["class_id"],
                   "yolo": [s["cx"], s["cy"], s["w"], s["h"]]} for s in prog["state"].values()
                  if s["origin"] == "manual" and s["status"] in KEPT]
        entries.append({
            "image_id": iid,
            "original_image": sug["image_path"],
            "original_preview": f"previews/{iid}_original.jpg",
            "suggested_preview": f"previews/{iid}_suggested.jpg",
            "annotation_status": PREDICTED_STATUS,
            "review_status": status[iid],
            "progress": {"total_boxes": prog["total"], "decided": prog["decided"],
                         "pending_boxes": prog["pending_boxes"], "finalized_via": prog["finalized_via"],
                         "edits_after_finalize": prog["edits_after_finalize"]},
            "suggested_defects": defects,
            "manual_boxes": manual,
            "duplicate_candidates": dups,
            "has_duplicates": bool(dups),
            "suggested_component": sug["suggested_component"],
            "components": sug["components"],
        })
    index = {"generated": _now(), "note": "All content is model_predicted until a human reviews it.",
             "summary": status_summary(cfg),
             "filters": {"confidence_bounds": bounds, "duplicate_iou_threshold": wf.get("duplicate_iou_threshold", 0.30),
                         "classes": sorted(classes), "components": sorted(comps_seen)},
             "images": entries}
    _write_text(os.path.join(pkg, "index.json"), json.dumps(index, indent=2))
    _write_text(os.path.join(pkg, "index.html"), _render_html(index))
    return index


_HTML = """<!doctype html><html><head><meta charset="utf-8"><title>Annotation review</title><style>
body{font-family:system-ui,Arial;margin:0;background:#f4f5f7;color:#1c2330}
header{position:sticky;top:0;background:#1c2330;color:#fff;padding:10px 16px;z-index:5}
header select{margin-left:4px}header label{margin-left:12px;font-size:13px}
.card{background:#fff;margin:12px 16px;padding:12px;border-radius:8px;border:1px solid #dde1e8}
.imgs{display:flex;gap:8px;flex-wrap:wrap}.imgs img{max-width:48vw;height:auto;border:1px solid #ccc}
.badge{font-size:12px;padding:2px 8px;border-radius:10px;background:#ddd}
.badge.pred{background:#fde2e2;color:#a00}.badge.dup{background:#ffd9a8;color:#7a3b00}
.approved,.corrected,.verified_clean,.accepted,.added{background:#d5f0dd}
.rejected{background:#f6d6d6}.pending{background:#ffeab5}
.dups{background:#fff4e0;border:1px solid #f0c27a;padding:6px 10px;margin:6px 0;font-size:13px}
table{border-collapse:collapse;font-size:13px}td,th{border:1px solid #ccd;padding:3px 8px}
tr.hit{outline:2px solid #3a7bd5}
pre{background:#f0f2f5;padding:8px;overflow:auto;font-size:12px}.path{font-size:12px;color:#556}
</style></head><body><header><b>Annotation review</b> &nbsp; __SUMMARY__
<br><label>images <select id="st"><option value="all">all</option><option value="pending">pending</option>
<option value="reviewed">reviewed</option></select></label>
<label>duplicates <select id="du"><option value="all">all</option><option value="dup">duplicate candidates only</option></select></label>
<label>class <select id="cl"><option value="all">all</option>__CLASS_OPTIONS__</select></label>
<label>component <select id="cp"><option value="all">all</option>__COMP_OPTIONS__</select></label>
<label>confidence <select id="cf"><option value="all">all</option>
<option value="low">below __LO__</option><option value="mid">__LO__ to __MIDTOP__</option>
<option value="high">__HI__ and above</option></select></label>
<span id="count" style="margin-left:12px"></span></header>__CARDS__
<script>
const f=id=>document.getElementById(id);
function apply(){const st=f('st').value,du=f('du').value,cl=f('cl').value,cp=f('cp').value,cf=f('cf').value;
const boxFilter=cl!=='all'||cp!=='all'||cf!=='all'||du==='dup';let shown=0;
for(const card of document.querySelectorAll('.card')){let ok=true;
if(st!=='all'&&card.dataset.status!==st)ok=false;
if(du==='dup'&&card.dataset.dup!=='yes')ok=false;let rows=0;
for(const r of card.querySelectorAll('tr.box')){let m=true;
if(cl!=='all'&&r.dataset.class!==cl)m=false;if(cp!=='all'&&r.dataset.comp!==cp)m=false;
if(cf!=='all'&&r.dataset.conf!==cf)m=false;if(du==='dup'&&r.dataset.dup!=='yes')m=false;
r.style.display=m?'':'none';r.classList.toggle('hit',m&&boxFilter);if(m)rows++;}
if(boxFilter&&rows===0)ok=false;card.style.display=ok?'':'none';if(ok)shown++;}
f('count').textContent=shown+' images shown';}
for(const id of ['st','du','cl','cp','cf'])f(id).onchange=apply;apply();
</script></body></html>"""


def _render_html(index):
    e = html.escape
    lo, hi = index["filters"]["confidence_bounds"]
    cards = []
    for it in index["images"]:
        rows = []
        for d in it["suggested_defects"]:
            comp = d["component"]
            cname = comp["class"] if comp else "none"
            dup = d["duplicate_candidates"]
            dupcell = ("<span class='badge dup'>DUP? " + ", ".join(e(x.rsplit(':', 1)[1]) for x in dup) + "</span>"
                       if dup else "")
            rows.append(
                f"<tr class='box' data-class='{e(d['class'])}' data-comp='{e(cname)}' data-conf='{d['confidence_bucket']}' "
                f"data-dup='{'yes' if dup else 'no'}'><td>{e(d['box_id'])}</td><td>{e(d['class'])}</td><td>{d['class_id']}</td>"
                f"<td>{d['confidence']:.2f}</td>"
                f"<td>{e(cname) + ' (' + format(comp['confidence'], '.2f') + ')' if comp else '-'}</td>"
                f"<td>{' '.join(format(v, '.4f') for v in d['yolo'])}</td>"
                f"<td><span class='badge {d['box_status']}'>{d['box_status']}</span></td><td>{dupcell}</td></tr>")
        for m in it["manual_boxes"]:
            rows.append(f"<tr><td>{e(m['box_id'])}</td><td>{e(m['class'])}</td><td>{m['class_id']}</td><td>-</td><td>-</td>"
                        f"<td>{' '.join(format(v, '.4f') for v in m['yolo'])}</td>"
                        f"<td><span class='badge added'>added</span></td><td></td></tr>")
        body = "".join(rows) or "<tr><td colspan=8>no suggested defects</td></tr>"
        pairs = "".join(
            f"<div>possible duplicate: <b>{e(p['a'].rsplit(':', 1)[1])}</b> &harr; <b>{e(p['b'].rsplit(':', 1)[1])}</b>"
            f" &middot; IoU {p['iou']} &middot; {'same class' if p['same_class'] else 'different class'}"
            f" &middot; higher confidence: {e(p['higher_confidence'].rsplit(':', 1)[1])}</div>"
            for p in it["duplicate_candidates"])
        dupbox = f"<div class='dups'>{pairs}</div>" if pairs else ""
        sc = it["suggested_component"]
        comp = f"{e(sc['class'])} ({sc['confidence']:.2f})" if sc else "none detected"
        iid = e(it["image_id"])
        pr = it["progress"]
        fin = (f" &middot; finalized ({e(pr['finalized_via'])})" if pr["finalized_via"] else "")
        stale = " &middot; <b>edits after finalize - re-run finalize</b>" if pr["edits_after_finalize"] else ""
        status = "pending" if it["review_status"] == "pending" else "reviewed"
        first = it["suggested_defects"][0]["box_id"] if it["suggested_defects"] else f"{iid}:000"
        cards.append(f"""<section class="card" data-status="{status}" data-dup="{'yes' if it['has_duplicates'] else 'no'}">
<h3>{iid} <span class="badge {e(it['review_status'])}">{e(it['review_status'])}</span>
<span class="badge pred">model_predicted</span>{" <span class='badge dup'>duplicate candidates</span>" if it['has_duplicates'] else ""}</h3>
<p class="path">{e(it['original_image'])}<br>boxes decided {pr['decided']}/{pr['total_boxes']}{fin}{stale}</p>
<div class="imgs"><figure><img loading="lazy" src="{e(it['original_preview'])}"><figcaption>original</figcaption></figure>
<figure><img loading="lazy" src="{e(it['suggested_preview'])}"><figcaption>boxes (red pending, green accepted, orange corrected, grey rejected, magenta added)</figcaption></figure></div>
<p>Suggested component: <b>{comp}</b></p>{dupbox}
<table><tr><th>box_id</th><th>class</th><th>id</th><th>conf</th><th>component</th><th>YOLO cx cy w h</th><th>status</th><th>duplicate?</th></tr>{body}</table>
<pre># box by box
python annotation_review.py accept-box {e(first)} --reviewer YOUR_NAME      # several ids allowed
python annotation_review.py reject-box {e(first)} --reviewer YOUR_NAME
python annotation_review.py change-class {e(first)} CLASS_ID --reviewer YOUR_NAME
python annotation_review.py update-box {e(first)} CX CY W H --reviewer YOUR_NAME
python annotation_review.py add-box --image {iid} CLASS_ID CX CY W H --reviewer YOUR_NAME
python annotation_review.py finalize {iid} --reviewer YOUR_NAME [--confirm-remaining accept|reject] [--empty-as verified_clean|rejected]
python annotation_review.py undo {iid} --reviewer YOUR_NAME
# whole image at once
python annotation_review.py review {iid} --decision approved --reviewer YOUR_NAME
python annotation_review.py review {iid} --decision corrected --reviewer YOUR_NAME --box "CLASS_ID CX CY W H"
python annotation_review.py review {iid} --decision rejected --reviewer YOUR_NAME
python annotation_review.py review {iid} --decision verified_clean --reviewer YOUR_NAME</pre></section>""")
    s = index["summary"]
    summary = (f"{s['total_images']} images &middot; awaiting review {s['awaiting_review']} &middot; approved "
               f"{s['counts']['approved']} &middot; corrected {s['counts']['corrected']} &middot; rejected "
               f"{s['counts']['rejected']} &middot; verified_clean {s['counts']['verified_clean']}")
    opt = lambda vals: "".join(f"<option value='{e(v)}'>{e(v)}</option>" for v in vals)  # noqa: E731
    return (_HTML.replace("__SUMMARY__", summary).replace("__CARDS__", "".join(cards))
            .replace("__CLASS_OPTIONS__", opt(index["filters"]["classes"]))
            .replace("__COMP_OPTIONS__", opt(index["filters"]["components"]))
            .replace("__LO__", f"{lo:.2f}").replace("__HI__", f"{hi:.2f}")
            .replace("__MIDTOP__", f"{hi - 0.01:.2f}"))


# ----------------------------------------------------------------- export (authoritative ground truth)
def write_data_yaml(path, gt_dir, names):
    body = yaml.safe_dump({"path": gt_dir, "train": "images", "val": "images",
                           "names": {i: n for i, n in enumerate(names)}}, sort_keys=False)
    # NB: header must not contain words that gan_curation treats as a marker of non-real data.
    _write_text(path, "# Authoritative ground truth: human-reviewed labels only "
                      "(approved / corrected / verified_clean).\n" + body)


def synthetic_refusal_reason(image_id, sug):
    """Why an image may never be exported as REAL ground truth, or None. Checks the recorded path, the image id and the
    suggestion's own flags (US-GAN-03: synthetic labels never become real ground truth)."""
    src = sug.get("image_path") or ""
    for p in (src, sug.get("image_rel") or ""):
        reason = gc.classify_data_path(p) if p else None
        if reason:
            return reason
    if sug.get("synthetic") is True or sug.get("label_source") in ("generation_mask", "human_review",
                                                                    "approved_localizer", "none"):
        return "SYNTHETIC"
    if str(image_id).lower().startswith("syn_"):
        return "SYNTHETIC"
    return None


def export_ground_truth(cfg, copy_images=False, now=None):
    paths = workflow_paths(cfg)
    assert_separated(paths)
    mapping = load_class_mapping(cfg)
    if not mapping:
        raise ReviewError("class mapping not approved; run approve-classes first")
    log = audit_for(cfg)
    problems = log.verify()
    if problems:
        raise ReviewError("audit log failed verification: " + "; ".join(problems[:3]))

    reviews = latest_reviews(log.events())
    old = {}
    if os.path.isfile(paths["manifest"]):
        with open(paths["manifest"], encoding="utf-8") as f:
            old = json.load(f).get("files", {})

    files, stale, skipped = {}, [], []
    os.makedirs(paths["gt_labels"], exist_ok=True)
    os.makedirs(paths["gt_images"], exist_ok=True)
    for iid, ev in sorted(reviews.items()):
        if ev["decision"] not in EXPORTABLE:
            continue
        if ev["final_label"]["mapping_hash"] != mapping["mapping_hash"]:
            stale.append(iid)  # reviewed under a different class mapping
            continue
        sug = ev["original_prediction"]
        src = sug["image_path"]
        refused = synthetic_refusal_reason(iid, sug)
        if refused:  # synthetic, PoC working data and review crops can never become REAL ground truth
            skipped.append({"image_id": iid, "reason": refused})
            continue
        if not os.path.isfile(src) or gc.sha256_file(src) != sug["image_sha256"]:
            skipped.append({"image_id": iid, "reason": "source image missing or changed"})
            continue
        ext = os.path.splitext(src)[1]
        lbl = os.path.join(paths["gt_labels"], iid + ".txt")
        img = os.path.join(paths["gt_images"], iid + ext)
        _guard_ground_truth_write(lbl, paths)
        text = "".join(l + "\n" for l in ev["final_label"]["yolo_lines"])  # from the audit event only
        _write_text(lbl, text)
        if os.path.lexists(img):
            os.remove(img)
        if copy_images:
            shutil.copy2(src, img)
        else:
            try:
                os.link(src, img)
            except OSError:
                shutil.copy2(src, img)
        files[iid] = {"decision": ev["decision"], "reviewer": ev["reviewer"], "event_hash": ev["hash"],
                      "label": os.path.basename(lbl), "image": os.path.basename(img),
                      "label_sha256": gc.sha256_file(lbl), "image_sha256": sug["image_sha256"],
                      "boxes": len(ev["final_label"]["yolo_lines"])}

    removed = []
    for iid, meta in old.items():  # previously exported but no longer approved -> remove
        if iid not in files:
            for key, folder in (("label", paths["gt_labels"]), ("image", paths["gt_images"])):
                fp = os.path.join(folder, meta[key])
                if os.path.lexists(fp):
                    os.remove(fp)
            removed.append(iid)
            log.append({"type": "export_removed", "timestamp": now or _now(), "image_id": iid,
                        "reason": "latest decision is no longer approved/corrected/verified_clean"})

    write_data_yaml(paths["data_yaml"], paths["gt"], mapping["names"])
    manifest = {"exported_at": now or _now(), "class_names": mapping["names"],
                "mapping_hash": mapping["mapping_hash"], "audit_head": log.head(), "files": files}
    _write_text(paths["manifest"], json.dumps(manifest, indent=2))
    summary = {"exported": len(files),
               "ground_truth_with_boxes": sum(1 for m in files.values() if m["decision"] != "verified_clean"),
               "verified_clean": sum(1 for m in files.values() if m["decision"] == "verified_clean"),
               "removed": removed, "stale_mapping": stale, "skipped": skipped,
               "labels_dir": paths["gt_labels"], "data_yaml": paths["data_yaml"]}
    log.append({"type": "export", "timestamp": now or _now(), "mapping_hash": mapping["mapping_hash"],
                "exported_images": sorted(files), "verified_clean_images": sorted(
                    i for i, m in files.items() if m["decision"] == "verified_clean"),
                "summary": {k: v for k, v in summary.items() if k in ("exported", "ground_truth_with_boxes", "verified_clean")}})
    return summary


# ----------------------------------------------------------------- CLI
def _read_boxes(args):
    lines = list(args.box or [])
    if args.labels_file:
        with open(args.labels_file, encoding="utf-8") as f:
            lines += [l.strip() for l in f if l.strip()]
    return lines


def _print_boxes(cfg, image_id):
    sug = load_suggestion(cfg, image_id)
    events = audit_for(cfg).events()
    prog = box_progress(sug, events)
    dups = {}
    for p in suggestion_duplicates(cfg, sug):
        dups.setdefault(p["a"], []).append(p["b"].rsplit(":", 1)[1])
        dups.setdefault(p["b"], []).append(p["a"].rsplit(":", 1)[1])
    print(f"{image_id}: {prog['decided']}/{prog['total']} boxes decided; finalized_via={prog['finalized_via']}")
    print(f"{'box_id':<58}{'class':<11}{'conf':<6}{'status':<10}{'dup?'}")
    for s in prog["state"].values():
        conf = ""
        if s["origin"] == "suggested":
            conf = f"{sug['defects'][s['index']]['confidence']:.2f}"
        print(f"{s['box_id']:<58}{s['class']:<11}{conf:<6}{s['status']:<10}{','.join(dups.get(s['box_id'], []))}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Human-reviewed annotation workflow")
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def reviewer_args(p, notes=True):
        p.add_argument("--reviewer", required=True)
        if notes:
            p.add_argument("--notes", default="")

    s = sub.add_parser("suggest")
    s.add_argument("--images", required=True)
    s.add_argument("--limit", type=int, default=None)
    sub.add_parser("package")
    sub.add_parser("status")
    sh = sub.add_parser("show")
    sh.add_argument("image_id")
    bx = sub.add_parser("boxes", help="list box ids, status and duplicate candidates of one image")
    bx.add_argument("image_id")
    ac = sub.add_parser("approve-classes")
    ac.add_argument("--reviewer", required=True)
    ac.add_argument("--names", nargs="+", default=None)
    r = sub.add_parser("review", help="whole-image decision")
    r.add_argument("image_id")
    r.add_argument("--decision", required=True, choices=DECISIONS)
    r.add_argument("--box", action="append", help='final YOLO line "class cx cy w h" (repeatable)')
    r.add_argument("--labels-file", default=None)
    reviewer_args(r)
    for name in ("accept-box", "reject-box"):
        p = sub.add_parser(name)
        p.add_argument("box_ids", nargs="+")
        p.add_argument("--image", default=None, help="image id when box ids are bare numbers")
        reviewer_args(p)
    p = sub.add_parser("change-class")
    p.add_argument("box_id")
    p.add_argument("class_id", type=int)
    p.add_argument("--image", default=None)
    reviewer_args(p)
    p = sub.add_parser("update-box")
    p.add_argument("box_id")
    for k in ("cx", "cy", "width", "height"):
        p.add_argument(k, type=float)
    p.add_argument("--image", default=None)
    reviewer_args(p)
    p = sub.add_parser("add-box")
    p.add_argument("class_id", type=int)
    for k in ("cx", "cy", "width", "height"):
        p.add_argument(k, type=float)
    p.add_argument("--image", required=True)
    reviewer_args(p)
    p = sub.add_parser("undo", help="append an undo event for the latest action of an image")
    p.add_argument("image_id")
    p.add_argument("--seq", type=int, default=None)
    reviewer_args(p)
    p = sub.add_parser("finalize", help="build the image's final label from the per-box decisions")
    p.add_argument("image_id")
    p.add_argument("--confirm-remaining", choices=("accept", "reject"), default=None)
    p.add_argument("--empty-as", choices=("verified_clean", "rejected"), default=None)
    p.add_argument("--allow-overlaps", action="store_true")
    reviewer_args(p)
    e = sub.add_parser("export")
    e.add_argument("--copy-images", action="store_true")
    sub.add_parser("verify-audit")
    a = ap.parse_args(argv)
    cfg = gc.load_config(a.config)
    try:
        if a.cmd == "suggest":
            res = generate_suggestions(cfg, a.images, limit=a.limit,
                                       progress=lambda i, n, x: print(f"[{i}/{n}] {x}", flush=True))
            print(json.dumps({"created": len(res["created"]), "skipped_existing": len(res["skipped_existing"]),
                              "class_source": res["class_source"]}))
        elif a.cmd == "package":
            idx = build_review_package(cfg)
            print("package:", os.path.join(workflow_paths(cfg)["package"], "index.html"))
            print(json.dumps(idx["summary"]))
        elif a.cmd == "status":
            print(json.dumps(status_summary(cfg), indent=2))
        elif a.cmd == "show":
            sug = load_suggestion(cfg, a.image_id)
            out = {k: sug[k] for k in ("image_id", "image_path", "annotation_status", "suggested_component",
                                       "class_names")}
            out["defects"] = [dict(d, box_id=box_id_for(a.image_id, d["index"])) for d in sug["defects"]]
            print(json.dumps(out, indent=2))
        elif a.cmd == "boxes":
            _print_boxes(cfg, a.image_id)
        elif a.cmd == "approve-classes":
            m = approve_class_mapping(cfg, a.reviewer, a.names)
            print("approved class mapping:", json.dumps(m["names"]))
        elif a.cmd == "review":
            ev = record_review(cfg, a.image_id, a.decision, a.reviewer, _read_boxes(a), a.notes)
            print(f"recorded #{ev['seq']} {ev['decision']} for {ev['image_id']} by {ev['reviewer']}; "
                  f"final boxes: {len(ev['final_label']['yolo_lines'])}")
        elif a.cmd in ("accept-box", "reject-box"):
            fn = accept_boxes if a.cmd == "accept-box" else reject_boxes
            evs = fn(cfg, a.box_ids, a.reviewer, a.notes, a.image)
            print(f"recorded {len(evs)} {a.cmd} event(s): " + ", ".join(f"#{x['seq']} {x['box_id']}" for x in evs))
        elif a.cmd == "change-class":
            x = change_class(cfg, a.box_id, a.class_id, a.reviewer, a.notes, a.image)
            print(f"recorded #{x['seq']} change-class {x['box_id']}: {x['original_class']} -> {x['final_class']}")
        elif a.cmd == "update-box":
            x = update_box(cfg, a.box_id, a.cx, a.cy, a.width, a.height, a.reviewer, a.notes, a.image)
            print(f"recorded #{x['seq']} update-box {x['box_id']} status={x['final_box']['status']}")
        elif a.cmd == "add-box":
            x = add_box(cfg, a.image, a.class_id, a.cx, a.cy, a.width, a.height, a.reviewer, a.notes)
            print(f"recorded #{x['seq']} add-box {x['box_id']} class={x['final_class']}")
        elif a.cmd == "undo":
            x = undo_last(cfg, a.image_id, a.reviewer, a.seq, a.notes)
            print(f"recorded #{x['seq']} undo of #{x['target_seq']} ({x['undone_action']}) for {a.image_id}")
        elif a.cmd == "finalize":
            x = finalize_image(cfg, a.image_id, a.reviewer, a.confirm_remaining, a.empty_as,
                               a.allow_overlaps, a.notes)
            print(f"recorded #{x['seq']} finalize {x['decision']} for {x['image_id']}; final boxes: "
                  f"{len(x['final_label']['yolo_lines'])}; nothing written to ground_truth until export")
        elif a.cmd == "export":
            print(json.dumps(export_ground_truth(cfg, a.copy_images), indent=2))
        elif a.cmd == "verify-audit":
            problems = audit_for(cfg).verify()
            print("audit intact" if not problems else "\n".join(problems))
            raise SystemExit(1 if problems else 0)
    except (ReviewError, SeparationError, gc.ClassSourceError) as e:
        raise SystemExit(f"ERROR: {e}")


if __name__ == "__main__":
    main()
