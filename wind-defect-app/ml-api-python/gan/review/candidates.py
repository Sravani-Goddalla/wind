"""Deterministic 512x512 native-resolution blade CANDIDATE crops for HUMAN review (nothing is classified here).

Pipeline
  1. real frames only (PoC working data, review crops and synthetic data are excluded by the shared path classifier)
  2. near-duplicate grouping FIRST (64-bit dHash, single-link, same rule as Stage 0) -> visual_group_id
  3. blade hints (model-predicted, component_source = model_predicted_hint) are used ONLY to decide where a 512x512 window may sit:
     the window must lie fully inside the hint box and inside the image. The hint says nothing about health or defects.
  4. per visual group, about 5 windows (never fewer than 4 unless the group has fewer available, never more than 6) are chosen by a
     content-blind rule: spread across different frames and vertical bands first, ties broken by a SHA-256 rank. No pixel statistics,
     no defect information and no prediction other than the blade box are ever consulted, so the pool is not biased toward
     textured (erosion-like) or smooth (healthy-like) regions.

The suggestion files also contain model defect predictions. This module reads ONLY the image hash, the image path and the blade
components from them. Source images are only read (hash + decode); preservation is verified before the run ends.
"""
from __future__ import annotations
import glob
import hashlib
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import gan_curation as gc
from .. import settings
from ..models import InvalidRequest, SeparationViolation
from ..poc.cyclegan_poc import assert_poc_separated, dhash, evaluate_blade_hint, group_by_similarity, load_bgr
from ..provenance import atomic_write_json, sha256_bytes, sha256_file, write_bytes

GENERATOR_VERSION = "crop-candidates-v1"
SCHEMA_VERSION = 1
WINDOW = 512
PER_GROUP_DEFAULT, PER_GROUP_MIN, PER_GROUP_MAX = 5, 4, 6
SIMILARITY_THRESHOLD = 10
SELECTION_SEED = "crop-review-v1"
COMPONENT_SOURCE = "model_predicted_hint"
HINT_USED_FOR = "crop_placement_only"
REVIEW_STATUS_PENDING = "PENDING_HUMAN_REVIEW"
DEFAULT_ROOT_REL = os.path.join("gan_data", "crop_review")
MARKER = gc.REVIEW_CROP_MARKER
CROP_ID_PREFIX = "CRP-"


# ----------------------------------------------------------------- hints (blade components ONLY)
def load_blade_hints(suggestions_dir: str) -> Dict[str, Dict[str, Any]]:
    """sha256 -> {components:[blade only], hint_file, hint_file_sha256}. Reads nothing else from a suggestion file."""
    out: Dict[str, Dict[str, Any]] = {}
    for f in sorted(glob.glob(os.path.join(suggestions_dir, "*.json"))):
        try:
            with open(f, encoding="utf-8") as fh:
                d = json.load(fh)
            sha, comps = d["image_sha256"], d["components"]
        except (OSError, ValueError, KeyError):
            continue
        if sha in out:
            continue
        out[sha] = {"components": [{"class": c["class"], "confidence": float(c["confidence"]),
                                    "bbox_xyxy": [float(v) for v in c["bbox_xyxy"]]}
                                   for c in comps if c.get("class") == "blade"],
                    "source": "annotation_suggestions", "hint_file": os.path.abspath(f), "hint_file_sha256": sha256_file(f)}
    return out


# ----------------------------------------------------------------- geometry + content-blind selection
def grid_windows(box: Sequence[int], size: int = WINDOW) -> List[Tuple[int, int, int, int]]:
    """Non-overlapping size x size windows fully inside box, grid centred in the slack. Row-major order."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    nx, ny = w // size, h // size
    if nx < 1 or ny < 1:
        return []
    ox, oy = (w - nx * size) // 2, (h - ny * size) // 2
    return [(x1 + ox + i * size, y1 + oy + j * size, x1 + ox + (i + 1) * size, y1 + oy + (j + 1) * size)
            for j in range(ny) for i in range(nx)]


def window_rank(seed: str, group_id: str, source_sha: str, box: Sequence[int]) -> int:
    payload = f"{seed}|{group_id}|{source_sha}|{box[0]},{box[1]},{box[2]},{box[3]}"
    return int(hashlib.sha256(payload.encode()).hexdigest()[:16], 16)


def select_for_group(items: List[Dict[str, Any]], k: int, window: int = WINDOW) -> List[Dict[str, Any]]:
    """Greedy, content-blind: prefer unused frames, then unused vertical bands, then the lowest SHA-256 rank."""
    chosen: List[Dict[str, Any]] = []
    frame_n: Dict[str, int] = defaultdict(int)
    band_n: Dict[int, int] = defaultdict(int)
    pool = list(items)
    while pool and len(chosen) < k:
        best = min(pool, key=lambda it: (frame_n[it["source_sha256"]], band_n[it["box"][1] // window], it["rank"], it["box"]))
        pool.remove(best)
        frame_n[best["source_sha256"]] += 1
        band_n[best["box"][1] // window] += 1
        chosen.append(best)
    return chosen


def crop_id_for(source_sha: str, box: Sequence[int]) -> str:
    payload = f"{GENERATOR_VERSION}|{source_sha}|{box[0]},{box[1]},{box[2]},{box[3]}"
    return CROP_ID_PREFIX + hashlib.sha256(payload.encode()).hexdigest()[:16]


def _snapshot(paths: Sequence[str]) -> Dict[str, Tuple[str, int, int]]:
    snap = {}
    for p in paths:
        st = os.stat(p)
        snap[p] = (sha256_file(p), st.st_size, st.st_mtime_ns)
    return snap


def workspace_root(cfg: Dict[str, Any], out_root: Optional[str] = None) -> str:
    if out_root:
        return os.path.abspath(out_root)
    custom = (cfg.get("crop_review") or {}).get("workspace_dir")
    return gc._abs(custom or DEFAULT_ROOT_REL)


def candidate_dir(root: str, set_id: str) -> str:
    return os.path.join(root, "candidates", set_id)


def manifest_path(root: str, set_id: str) -> str:
    return os.path.join(candidate_dir(root, set_id), "candidate_manifest.json")


# ----------------------------------------------------------------- generation
def generate_candidates(cfg: Dict[str, Any], source_dirs: Optional[List[str]] = None, out_root: Optional[str] = None,
                        per_group: int = PER_GROUP_DEFAULT, window: int = WINDOW, threshold: int = SIMILARITY_THRESHOLD,
                        now: Optional[datetime] = None) -> Dict[str, Any]:
    if not PER_GROUP_MIN <= per_group <= PER_GROUP_MAX:
        raise InvalidRequest(f"per_group must be between {PER_GROUP_MIN} and {PER_GROUP_MAX}")
    dirs = settings.resolve_source_dirs(cfg, source_dirs)
    root = workspace_root(cfg, out_root)
    assert_poc_separated(cfg, root, dirs)  # not inside/over sources, ground truth, annotation workspace, synthetic root, curation
    if gc.is_poc_working_data(root):
        raise SeparationViolation("the crop-review workspace must not live inside PoC working data")
    paths = gc.list_real_images(dirs, cfg["image_extensions"])  # excludes PoC data, review crops and synthetic data
    if not paths:
        raise InvalidRequest(f"no real images found in {dirs}")
    if any(gc.is_derived_working_data(p) for p in paths):  # belt and braces
        raise SeparationViolation("derived working data reached the source list")
    min_conf = float(settings.sg(cfg).get("component_hint_min_confidence", 0.5))
    hints = load_blade_hints(settings.suggestions_dir(cfg))

    before = _snapshot(paths)
    frames: List[Dict[str, Any]] = []
    excluded: List[Dict[str, Any]] = []
    seen_sha: Dict[str, str] = {}
    for p in paths:  # pass 1: hash, size, perceptual hash, hint (the image is decoded once, then released)
        sha = before[p][0]
        if sha in seen_sha:
            excluded.append({"source_path": p, "source_sha256": sha, "reason": "duplicate_bytes_of_" + os.path.basename(seen_sha[sha])})
            continue
        seen_sha[sha] = p
        img = load_bgr(p)
        if img is None:
            excluded.append({"source_path": p, "source_sha256": sha, "reason": "unreadable"})
            continue
        h, w = img.shape[:2]
        ph = dhash(img)
        del img
        hint, status = evaluate_blade_hint(hints.get(sha), min_conf, w, h)
        frames.append({"path": p, "sha256": sha, "width": w, "height": h, "phash": ph, "hint": hint, "hint_status": status})
    groups = group_by_similarity({f["sha256"]: f["phash"] for f in frames}, threshold)
    for f in frames:
        f["group_id"] = groups[f["sha256"]]

    by_group: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for f in frames:
        if f["hint"] is None:
            excluded.append({"source_path": f["path"], "source_sha256": f["sha256"], "reason": "no_usable_blade_hint:" + f["hint_status"]})
            continue
        windows = grid_windows(f["hint"]["clipped_bbox_xyxy"], window)
        if not windows:
            excluded.append({"source_path": f["path"], "source_sha256": f["sha256"], "reason": f"blade_hint_box_smaller_than_{window}px"})
            continue
        f["windows"] = windows
        for box in windows:
            by_group[f["group_id"]].append({"source_sha256": f["sha256"], "box": box, "frame": f,
                                            "rank": window_rank(SELECTION_SEED, f["group_id"], f["sha256"], box)})

    params = {"window": window, "per_group": per_group, "similarity_threshold": threshold, "selection_seed": SELECTION_SEED,
              "min_hint_confidence": min_conf, "generator_version": GENERATOR_VERSION}
    set_id = "cset_" + hashlib.sha256(json.dumps([params, sorted(seen_sha)], sort_keys=True).encode()).hexdigest()[:12]
    cdir = candidate_dir(root, set_id)
    if os.path.exists(cdir):
        raise InvalidRequest(f"candidate set already exists: {cdir}")
    created = (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat(timespec="seconds")

    chosen_by_group: Dict[str, List[Dict[str, Any]]] = {}
    for gid, items in sorted(by_group.items()):
        chosen_by_group[gid] = select_for_group(items, min(per_group, len(items)), window)

    records: List[Dict[str, Any]] = []
    need_frames: Dict[str, List[Tuple[Dict[str, Any], Dict[str, Any], int]]] = defaultdict(list)
    for gid, chosen in chosen_by_group.items():
        for order, it in enumerate(chosen):
            need_frames[it["source_sha256"]].append((it, {"group_id": gid}, order))
    for sha, todo in sorted(need_frames.items()):  # pass 2: decode each needed frame once and cut its windows
        f = todo[0][0]["frame"]
        img = load_bgr(f["path"])
        for it, gmeta, order in todo:
            x1, y1, x2, y2 = it["box"]
            crop = np.ascontiguousarray(img[y1:y2, x1:x2])
            ok, buf = cv2.imencode(".png", crop, [cv2.IMWRITE_PNG_COMPRESSION, 6])
            if not ok or crop.shape[:2] != (window, window):
                raise InvalidRequest("crop encoding or size error")
            cid = crop_id_for(sha, it["box"])
            rel = f"crops/{cid}.png"
            data = buf.tobytes()
            write_bytes(os.path.join(cdir, *rel.split("/")), data, lock=True)
            hint = f["hint"]
            records.append({
                "crop_id": cid, "set_id": set_id, "source_image_path": f["path"], "source_sha256": sha,
                "source_width": f["width"], "source_height": f["height"], "crop_xyxy": [x1, y1, x2, y2], "crop_size": window,
                "crop_file": rel, "crop_sha256": sha256_bytes(data), "pixels_sha256": hashlib.sha256(crop.tobytes()).hexdigest(),
                "visual_group_id": gmeta["group_id"], "group_order": order, "frame_name": os.path.basename(f["path"]),
                "blade_hint": {"class": "blade", "confidence": hint["confidence"], "bbox_xyxy": hint["bbox_xyxy"],
                               "clipped_bbox_xyxy": hint["clipped_bbox_xyxy"], "hint_file": hint["hint_file"],
                               "hint_file_sha256": hint["hint_file_sha256"]},
                "component_source": COMPONENT_SOURCE, "hint_used_for": HINT_USED_FOR,
                "selection": {"rule": "content-blind: unused frame, then unused vertical band, then SHA-256 rank",
                              "rank": it["rank"], "band_index": it["box"][1] // window},
                "created_at": created, "review_status": REVIEW_STATUS_PENDING,
            })
        del img
    records.sort(key=lambda r: (r["visual_group_id"], r["group_order"], r["crop_id"]))

    after = _snapshot(paths)
    changed = sorted(p for p in before if before[p] != after.get(p))
    t_of = lambda f: _frame_time_seconds(os.path.basename(f["path"]))  # noqa: E731
    group_rows = []
    for gid in sorted({f["group_id"] for f in frames}):
        members = sorted((f for f in frames if f["group_id"] == gid), key=lambda f: f["path"])
        times = sorted(t for t in (t_of(f) for f in members) if t is not None)
        sel = [r["crop_id"] for r in records if r["visual_group_id"] == gid]
        group_rows.append({"group_id": gid, "frames": [os.path.basename(f["path"]) for f in members], "n_frames": len(members),
                           "median_time_s": (times[len(times) // 2] if times else None),
                           "windows_available": len(by_group.get(gid, [])), "selected_crop_ids": sel, "n_selected": len(sel),
                           "below_minimum": 0 < len(sel) < PER_GROUP_MIN})
    manifest = {
        "schema": SCHEMA_VERSION, "generator_version": GENERATOR_VERSION, "set_id": set_id, "created_at": created,
        "purpose": "HUMAN-REVIEW CANDIDATES ONLY. Nothing here is classified: no healthy, no erosion, no domain, no verdict.",
        "parameters": params, "source_roots": dirs,
        "counts": {"real_frames_listed": len(paths), "frames_used_for_grouping": len(frames), "frames_with_usable_windows":
                   len({it["source_sha256"] for items in by_group.values() for it in items}), "visual_groups": len(group_rows),
                   "visual_groups_with_candidates": len(chosen_by_group), "candidate_crops": len(records),
                   "windows_available_total": sum(len(v) for v in by_group.values())},
        "groups": group_rows, "excluded_frames": excluded, "crops": records,
        "component_source": COMPONENT_SOURCE, "hint_used_for": HINT_USED_FOR,
        "predictions_used": "blade component boxes only (crop placement). Defect predictions are never read.",
        "classification": "none", "domain_labels_assigned": 0, "verdicts_included": False, "automatically_classified_crops": 0,
        "excluded_data_classes": ["POC_SYNTHETIC_WORKING_DATA", "REVIEW_CANDIDATE_CROP_DATA", "SYNTHETIC"],
        "data_classification": gc.REVIEW_CANDIDATE_CROP_DATA,
        "original_preservation": {"checked": len(before), "unchanged": not changed, "changed_files": changed,
                                  "compared": ["sha256", "size", "mtime_ns"]},
    }
    write_bytes(os.path.join(root, MARKER), json.dumps({"review_candidate_crops": True, "not_real_images": True,
                                                         "not_ground_truth": True, "not_holdout": True}).encode())
    atomic_write_json(manifest_path(root, set_id), manifest, lock=True)
    if changed:
        raise InvalidRequest(f"source images changed during candidate generation: {changed}")
    return manifest


def _frame_time_seconds(name: str) -> Optional[float]:
    import re
    m = re.search(r"(\d+)h(\d+)m(\d+)s(\d+)", name)
    if not m:
        return None
    h, mi, s, ms = map(int, m.groups())
    return h * 3600 + mi * 60 + s + ms / 1000.0


# ----------------------------------------------------------------- loading + verification
def load_manifest(root: str, set_id: str) -> Dict[str, Any]:
    with open(manifest_path(root, set_id), encoding="utf-8") as f:
        return json.load(f)


def latest_set_id(root: str) -> Optional[str]:
    base = os.path.join(root, "candidates")
    if not os.path.isdir(base):
        return None
    sets = sorted(d for d in os.listdir(base) if os.path.isfile(os.path.join(base, d, "candidate_manifest.json")))
    return sets[-1] if sets else None


def verify_candidate_set(root: str, set_id: str, check_sources: bool = True) -> Dict[str, Any]:
    """Re-hash every crop file against the manifest and (optionally) every source image. Returns {ok, problems}."""
    m = load_manifest(root, set_id)
    problems: List[str] = []
    cdir = candidate_dir(root, set_id)
    for r in m["crops"]:
        p = os.path.join(cdir, *r["crop_file"].split("/"))
        if not os.path.isfile(p):
            problems.append(f"missing crop {r['crop_id']}")
        elif sha256_file(p) != r["crop_sha256"]:
            problems.append(f"crop changed {r['crop_id']}")
    if check_sources:
        checked: Dict[str, bool] = {}
        for r in m["crops"]:
            s = r["source_sha256"]
            if s not in checked:
                checked[s] = os.path.isfile(r["source_image_path"]) and sha256_file(r["source_image_path"]) == s
            if not checked[s]:
                problems.append(f"source image missing or changed for {r['crop_id']}")
    return {"ok": not problems, "problems": problems, "crops": len(m["crops"])}
