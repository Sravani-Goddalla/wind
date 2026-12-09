"""CycleGAN PoC sandbox CLI, STAGE 0 ONLY (readiness + neutral smoke-dataset preparation).

  python -m gan.poc.cyclegan_poc inspect-readiness
  python -m gan.poc.cyclegan_poc prepare-smoke [--run-id ID] [--images DIR] [--out-root DIR]
  python -m gan.poc.cyclegan_poc verify-smoke [RUN_ID]
  python -m gan.poc.cyclegan_poc train-smoke      -> STAGE_NOT_APPROVED
  python -m gan.poc.cyclegan_poc translate        -> STAGE_NOT_APPROVED

Run from the ml-api-python folder. This module is outside BatchRunner and the license gate.

Stage 0 guarantees
  * No package install, no download, no network, no subprocess, no training, no inference.
  * Original frames are only READ (hash + decode). They are verified unchanged afterwards.
  * The A/B split is an arbitrary technical partition (domain_semantics = UNVERIFIED_NONE). It is
    never healthy/defect, never derived from model predictions, and never suitable for evaluation.
  * Stored component hints (model predictions) are used ONLY to place a 128x128 crop on a blade.
    A hint can exclude a frame (no usable blade) but never decides which partition a frame gets.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
import platform
import re
import shutil
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import gan_curation as gc
from .. import separation, settings
from ..generators.cyclegan_adapter import CycleGANPocGenerator
from ..hints import ComponentHintProvider, SuggestionFileHints
from ..licensing import ApprovalRegistry
from ..models import GanError, HOLDOUT_NOT_AVAILABLE, HOLDOUT_PASS, InvalidRequest, SeparationViolation
from ..provenance import atomic_write_json, sha256_file, sha256_bytes, utc_now_iso, write_bytes

SCHEMA_VERSION = 1
STAGE = "STAGE_0_SMOKE_PREP"
STAGE_NOT_APPROVED = "STAGE_NOT_APPROVED"
MANIFEST = "poc_manifest.json"
MARKER = gc.POC_MARKER
DATA_CLASSIFICATION = gc.POC_SYNTHETIC_WORKING_DATA  # everything under gan_data/cyclegan_poc
DEFAULT_ROOT_REL = os.path.join("gan_data", "cyclegan_poc")

# Arbitrary technical partitions by selection rank. NOT healthy/defect.
PARTITION_PLAN: Tuple[str, ...] = ("trainA", "trainA", "trainB", "trainB", "testA", "testA", "testB", "testB")
PARTITIONS = ("trainA", "trainB", "testA", "testB")
EXPECTED_COUNTS = {"trainA": 2, "trainB": 2, "testA": 2, "testB": 2}
OUTPUT_SIZE = 128
RESIZE_METHOD = "cv2.INTER_AREA"
MIN_BLADE_SIDE = OUTPUT_SIZE  # crops smaller than the output are rejected (no up-sampling)
PHASH_ALGORITHM = "dhash_9x8_gray_INTER_AREA_64bit"
DEFAULT_SIMILARITY_THRESHOLD = 10  # max Hamming distance (of 64 bits) that links two frames
SIMILARITY_RULE = ("union-find over ALL frame pairs with hamming <= threshold (includes consecutive frames); "
                   "one group per connected component, so chains of near-duplicates stay together")
SPLIT_RULE = ("eligible frames sorted by source sha256 ascending; one representative per similarity group "
              "(first eligible in that order); the first 8 representatives take partitions "
              "[trainA,trainA,trainB,trainB,testA,testA,testB,testB] by rank. Hints and predictions are not inputs.")
CROP_RULE = ("square crop, side = min(blade_w, blade_h) of the clipped blade hint box; offset along the long axis = "
             "round(int(sha256[:8],16)/0xFFFFFFFF * (long - side))")
COMPONENT_SOURCE = "model_predicted_hint"
HINT_USED_FOR = "crop_placement_only"

POLICY: Dict[str, Any] = {
    "domain_semantics": "UNVERIFIED_NONE",
    "split_status": "UNVERIFIED_SPLIT_SMOKE_ONLY",
    "training_eligible": False,
    "evaluation_eligible": False,
    "production_use_allowed": False,
    "license_gate_status": "NOT_APPROVED",
    "label_source": "none",
}
REQUIRED_MANIFEST_FIELDS = (
    "schema", "stage", "run_id", "created_at", "source_root", "source_roots", "split_rule", "selection_rule",
    "similarity", "resize_method", "output_size", "crop_rule", "component_source", "hint_used_for",
    "partition_counts", "images", "candidates", "exclusions", "holdout_validation_status", "original_preservation",
    "downloads", "domain_semantics", "split_status", "training_eligible", "evaluation_eligible",
    "production_use_allowed", "license_gate_status", "label_source", "purpose", "environment",
)
REQUIRED_IMAGE_FIELDS = (
    "name", "source_path", "source_sha256", "source_width", "source_height", "working_file", "working_sha256",
    "perceptual_hash", "phash_algorithm", "similarity_group", "partition", "selection_rank", "crop_xyxy",
    "crop_rule", "resize_method", "output_size", "component_hint", "component_source", "hint_used_for",
    "split_rule", "domain_semantics", "split_status", "training_eligible", "evaluation_eligible",
    "production_use_allowed", "license_gate_status", "holdout_validation_status", "label_source", "run_id",
    "created_at",
)
RUN_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class StageNotApproved(GanError):
    code = STAGE_NOT_APPROVED


class NotEnoughSources(GanError):
    code = "NOT_ENOUGH_ELIGIBLE_SOURCES"


class OriginalsChanged(GanError):
    code = "ORIGINALS_CHANGED"


# ----------------------------------------------------------------- image + hash helpers
def load_bgr(path: str) -> Optional[np.ndarray]:
    """Read-only decode (Unicode-safe on Windows). Returns None if the file is not a decodable image."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def dhash(img_bgr: np.ndarray) -> int:
    """64-bit difference hash: 9x8 gray (INTER_AREA), bit = left pixel brighter than its right neighbour."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA).astype(np.int16)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    value = 0
    for b in bits:
        value = (value << 1) | int(b)
    return value


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def group_by_similarity(phashes: Dict[str, int], threshold: int) -> Dict[str, str]:
    """sha -> group id. Union-find over all pairs; id = 'G' + smallest member sha[:12] (order independent)."""
    shas = sorted(phashes)
    parent = {s: s for s in shas}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, a in enumerate(shas):
        for b in shas[i + 1:]:
            if hamming(phashes[a], phashes[b]) <= threshold:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
    return {s: "G" + find(s)[:12] for s in shas}


# ----------------------------------------------------------------- blade hint -> crop (placement only)
def evaluate_blade_hint(hints: Optional[Dict[str, Any]], min_conf: float, width: int, height: int
                        ) -> Tuple[Optional[Dict[str, Any]], str]:
    """Return (usable blade hint, 'usable') or (None, reason). Reasons are recorded, never silent."""
    if not hints:
        return None, "no_hint_record"
    blades = [c for c in hints.get("components", []) if c.get("class") == "blade"]
    if not blades:
        return None, "no_blade_component"
    above = [c for c in blades if float(c.get("confidence", 0.0)) >= min_conf]
    if not above:
        return None, "blade_below_confidence"
    usable = []
    for c in above:
        try:
            x1, y1, x2, y2 = [float(v) for v in c["bbox_xyxy"]]
        except (KeyError, TypeError, ValueError):
            continue
        cx1, cy1 = max(0, int(math.floor(x1))), max(0, int(math.floor(y1)))
        cx2, cy2 = min(width, int(math.floor(x2))), min(height, int(math.floor(y2)))
        if cx2 - cx1 < MIN_BLADE_SIDE or cy2 - cy1 < MIN_BLADE_SIDE:
            continue
        usable.append((-float(c["confidence"]), (cx1, cy1, cx2, cy2), c))
    if not usable:
        return None, "blade_region_unusable"
    usable.sort(key=lambda t: (t[0], t[1]))
    _, clipped, c = usable[0]
    return {"class": "blade", "confidence": float(c["confidence"]),
            "bbox_xyxy": [float(v) for v in c["bbox_xyxy"]], "clipped_bbox_xyxy": list(clipped),
            "hint_source": hints.get("source"), "hint_file": hints.get("hint_file"),
            "hint_file_sha256": hints.get("hint_file_sha256")}, "usable"


def square_crop(clipped_bbox: Sequence[int], sha256: str) -> List[int]:
    x1, y1, x2, y2 = clipped_bbox
    bw, bh = x2 - x1, y2 - y1
    side = min(bw, bh)
    frac = int(sha256[:8], 16) / 0xFFFFFFFF
    if bw >= bh:
        cx, cy = x1 + int(round(frac * (bw - side))), y1
    else:
        cx, cy = x1, y1 + int(round(frac * (bh - side)))
    return [cx, cy, cx + side, cy + side]


def render_working_copy(img: np.ndarray, crop: Sequence[int]) -> bytes:
    x1, y1, x2, y2 = crop
    patch = img[y1:y2, x1:x2]
    small = cv2.resize(patch, (OUTPUT_SIZE, OUTPUT_SIZE), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", small)
    if not ok:
        raise InvalidRequest("could not encode working copy")
    return buf.tobytes()


def partition_for_rank(rank: int) -> str:
    """Arbitrary technical partition. Depends on the selection rank only (sha order), never on hints."""
    return PARTITION_PLAN[rank]


# ----------------------------------------------------------------- paths + guards
def poc_root(cfg: Dict[str, Any], out_root: Optional[str] = None) -> str:
    if out_root:
        return os.path.abspath(out_root)
    custom = (cfg.get("cyclegan_poc") or {}).get("output_root")
    return gc._abs(custom or DEFAULT_ROOT_REL)


def assert_poc_separated(cfg: Dict[str, Any], root: str, source_dirs: List[str]) -> None:
    forbidden = {"real source folder": list(source_dirs),
                 "ground truth folder": [settings.ground_truth_dir(cfg)],
                 "annotation workspace": [gc._abs(cfg["annotation_workflow"]["workspace_dir"])],
                 "synthetic root": [settings.synthetic_root(cfg)],
                 "curation output": [gc.resolve_output_dir(cfg)]}
    for what, dirs in forbidden.items():
        for d in dirs:
            if gc._inside(root, d) or gc._inside(d, root):
                raise SeparationViolation(f"PoC root {root} overlaps the {what} {d}")


def _snapshot(paths: Sequence[str]) -> Dict[str, Dict[str, Any]]:
    snap = {}
    for p in paths:
        st = os.stat(p)
        snap[p] = {"sha256": sha256_file(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return snap


def _env_info() -> Dict[str, Any]:
    return {"python": platform.python_version(), "platform": platform.system(), "numpy": np.__version__,
            "opencv": cv2.__version__, "torch_imported": False, "network_used": False, "subprocess_used": False}


# ----------------------------------------------------------------- scan + select
def scan_candidates(paths: Sequence[str], hint_provider: ComponentHintProvider, min_conf: float,
                    lineage: separation.HoldoutLineage, threshold: int) -> List[Dict[str, Any]]:
    recs: List[Dict[str, Any]] = []
    phashes: Dict[str, int] = {}
    for p in paths:
        rec: Dict[str, Any] = {"source_path": os.path.abspath(p), "source_sha256": None, "source_width": None,
                               "source_height": None, "perceptual_hash": None, "similarity_group": None,
                               "blade_hint_status": None, "blade_hint": None, "readable": True}
        try:
            rec["source_sha256"] = sha256_file(p)
        except OSError:
            rec["readable"] = False
            rec["blade_hint_status"] = "not_evaluated"
            recs.append(rec)
            continue
        img = load_bgr(p)
        if img is None:
            rec["readable"] = False
            rec["blade_hint_status"] = "not_evaluated"
            recs.append(rec)
            continue
        h, w = img.shape[:2]
        rec["source_width"], rec["source_height"] = w, h
        ph = dhash(img)
        rec["perceptual_hash"] = f"{ph:016x}"
        rec["_ph"] = ph
        phashes.setdefault(rec["source_sha256"], ph)  # identical bytes -> identical hash
        hint, status = evaluate_blade_hint(hint_provider.hints_for(rec["source_sha256"], p), min_conf, w, h)
        rec["blade_hint_status"] = status
        rec["blade_hint"] = hint
        rec["holdout_member"] = bool(lineage.contains(rec["source_sha256"], p))
        recs.append(rec)
    groups = group_by_similarity(phashes, threshold)
    for r in recs:
        if r["source_sha256"] in groups:
            r["similarity_group"] = groups[r["source_sha256"]]
    return recs


def select_sources(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Annotate every candidate with selection_status and return the selected ones in rank order."""
    selected: List[Dict[str, Any]] = []
    represented: Dict[str, str] = {}
    # duplicates of identical bytes at different paths: first path wins, the rest are recorded
    seen_sha: Dict[str, str] = {}
    for r in sorted(recs, key=lambda r: (r["source_sha256"] or "~", r["source_path"])):
        if not r["readable"]:
            r["selection_status"] = "excluded_unreadable"
        elif r.get("holdout_member"):
            r["selection_status"] = "excluded_holdout_member"
        elif r["blade_hint_status"] != "usable":
            r["selection_status"] = "excluded_no_usable_blade_hint"
        elif r["source_sha256"] in seen_sha:
            r["selection_status"] = "excluded_duplicate_bytes"
        elif r["similarity_group"] in represented:
            r["selection_status"] = "excluded_similarity_group_already_represented"
        else:
            represented[r["similarity_group"]] = r["source_sha256"]
            seen_sha[r["source_sha256"]] = r["source_path"]
            if len(selected) < len(PARTITION_PLAN):
                r["selection_status"] = "selected"
                r["selection_rank"] = len(selected)
                r["partition"] = partition_for_rank(len(selected))
                selected.append(r)
            else:
                r["selection_status"] = "eligible_not_selected_quota_full"
    return selected


def _group_summary(recs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_group: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        if r["similarity_group"]:
            by_group.setdefault(r["similarity_group"], []).append(r)
    out = []
    for gid in sorted(by_group):
        members = sorted(by_group[gid], key=lambda r: os.path.basename(r["source_path"]))
        hs = [r["_ph"] for r in members]
        consec = [hamming(hs[i], hs[i + 1]) for i in range(len(hs) - 1)]
        pair_max = max([hamming(a, b) for i, a in enumerate(hs) for b in hs[i + 1:]] or [0])
        sel = [r["source_sha256"] for r in members if r.get("selection_status") == "selected"]
        out.append({"group_id": gid, "size": len(members),
                    "members": [os.path.basename(r["source_path"]) for r in members],
                    "member_sha256": [r["source_sha256"] for r in members],
                    "consecutive_hamming_by_filename": consec, "max_pairwise_hamming": pair_max,
                    "selected_sha256": sel[0] if sel else None})
    return out


def _public(rec: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in rec.items() if not k.startswith("_")}


# ----------------------------------------------------------------- prepare-smoke
def prepare_smoke(cfg: Dict[str, Any], run_id: Optional[str] = None, source_dirs: Optional[List[str]] = None,
                  out_root: Optional[str] = None, threshold: int = DEFAULT_SIMILARITY_THRESHOLD,
                  hint_provider: Optional[ComponentHintProvider] = None, now: Optional[datetime] = None
                  ) -> Dict[str, Any]:
    dirs = settings.resolve_source_dirs(cfg, source_dirs)
    root = poc_root(cfg, out_root)
    assert_poc_separated(cfg, root, dirs)
    if run_id is not None and not RUN_ID_RE.match(run_id):
        raise InvalidRequest("run_id may contain only letters, digits, '_' and '-' (max 64)")
    paths = gc.list_real_images(dirs, cfg["image_extensions"])
    if not paths:
        raise InvalidRequest(f"no real images found in {dirs}")
    min_conf = float(settings.sg(cfg).get("component_hint_min_confidence", 0.5))
    provider = hint_provider or SuggestionFileHints(settings.suggestions_dir(cfg), min_confidence=0.0)
    lineage = separation.load_holdout_lineage(cfg)

    before = _snapshot(paths)  # originals are only read from here on
    recs = scan_candidates(paths, provider, min_conf, lineage, threshold)
    selected = select_sources(recs)
    if len(selected) < len(PARTITION_PLAN):
        raise NotEnoughSources(f"need {len(PARTITION_PLAN)} eligible frames from distinct similarity groups with a "
                               f"usable blade hint, found {len(selected)}; nothing was written")

    created = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    sel_tag = hashlib.sha256("|".join(r["source_sha256"] for r in selected).encode()).hexdigest()[:8]
    run_id = run_id or f"smoke_{created.strftime('%Y%m%dT%H%M%SZ')}_{sel_tag}"
    run_dir = os.path.join(root, run_id)
    if os.path.exists(run_dir):
        raise InvalidRequest(f"run directory already exists: {run_dir}")
    created_at = created.isoformat(timespec="seconds")
    holdout_status = HOLDOUT_PASS if lineage.available else HOLDOUT_NOT_AVAILABLE

    entries: List[Dict[str, Any]] = []
    counters = {p: 0 for p in PARTITIONS}
    for r in selected:
        counters[r["partition"]] += 1
        img = load_bgr(r["source_path"])
        crop = square_crop(r["blade_hint"]["clipped_bbox_xyxy"], r["source_sha256"])
        data = render_working_copy(img, crop)
        name = f"{r['partition']}_{r['source_sha256'][:16]}.png"
        rel = f"dataset/{r['partition']}/{name}"
        write_bytes(os.path.join(run_dir, *rel.split("/")), data, lock=True)
        entry = {"name": name, "source_path": r["source_path"], "source_sha256": r["source_sha256"],
                 "source_width": r["source_width"], "source_height": r["source_height"], "working_file": rel,
                 "working_sha256": sha256_bytes(data), "perceptual_hash": r["perceptual_hash"],
                 "phash_algorithm": PHASH_ALGORITHM, "similarity_group": r["similarity_group"],
                 "partition": r["partition"], "selection_rank": r["selection_rank"], "crop_xyxy": crop,
                 "crop_rule": CROP_RULE, "resize_method": RESIZE_METHOD, "output_size": OUTPUT_SIZE,
                 "component_hint": r["blade_hint"], "component_source": COMPONENT_SOURCE,
                 "hint_used_for": HINT_USED_FOR, "split_rule": SPLIT_RULE,
                 "holdout_validation_status": holdout_status, "run_id": run_id, "created_at": created_at,
                 "data_classification": DATA_CLASSIFICATION, **POLICY}
        entries.append(entry)
        atomic_write_json(os.path.join(run_dir, "meta", name[:-4] + ".json"), entry, lock=True)

    after = _snapshot(paths)
    changed = sorted(p for p in before if before[p] != after.get(p))
    preservation = {"checked": len(before), "unchanged": not changed, "changed_files": changed,
                    "compared": ["sha256", "size", "mtime_ns"], "method": "hashed before any read-decode and after all writes"}
    manifest = {
        "schema": SCHEMA_VERSION, "stage": STAGE, "run_id": run_id, "created_at": created_at,
        "purpose": "INTEGRATION_ONLY: checks that a CycleGAN-style dataset folder can be built. The A/B "
                   "partitions are arbitrary; this data must not be used for meaningful training or evaluation.",
        "source_root": dirs[0], "source_roots": dirs, "split_rule": SPLIT_RULE, "selection_rule": SPLIT_RULE,
        "similarity": {"algorithm": PHASH_ALGORITHM, "threshold_hamming_bits": threshold, "grouping": SIMILARITY_RULE,
                       "group_count": len({r["similarity_group"] for r in recs if r["similarity_group"]}),
                       "groups": _group_summary(recs)},
        "resize_method": RESIZE_METHOD, "output_size": OUTPUT_SIZE, "crop_rule": CROP_RULE,
        "component_source": COMPONENT_SOURCE, "hint_used_for": HINT_USED_FOR,
        "hint_min_confidence": min_conf, "hint_provider": provider.name,
        "partition_counts": counters, "images": entries,
        "candidates": [_public(r) for r in sorted(recs, key=lambda r: (r["source_sha256"] or "~", r["source_path"]))],
        "exclusions": [{"source_path": r["source_path"], "source_sha256": r["source_sha256"],
                        "reason": r["selection_status"], "blade_hint_status": r["blade_hint_status"]}
                       for r in sorted(recs, key=lambda r: (r["source_sha256"] or "~", r["source_path"]))
                       if r["selection_status"].startswith("excluded")],
        "holdout_validation_status": holdout_status,
        "holdout_lineage_available": lineage.available,
        "original_preservation": preservation,
        "downloads": {"python": False, "repository": False, "packages": False, "weights": False},
        "environment": _env_info(), "data_classification": DATA_CLASSIFICATION, **POLICY,
    }
    write_bytes(os.path.join(run_dir, MARKER),
                json.dumps({"poc": True, "data_classification": DATA_CLASSIFICATION, "stage": STAGE,
                            "run_id": run_id, "derived_from_real_frames": True,
                            "not_ground_truth": True, "not_training_data": True, "not_evaluation_data": True},
                           indent=2).encode(), lock=True)
    atomic_write_json(os.path.join(run_dir, MANIFEST), manifest, lock=True)
    if changed:
        raise OriginalsChanged(f"original images changed during preparation: {changed}")
    return manifest


# ----------------------------------------------------------------- verify-smoke
def load_manifest(run_dir: str) -> Dict[str, Any]:
    with open(os.path.join(run_dir, MANIFEST), encoding="utf-8") as f:
        return json.load(f)


def latest_run(root: str) -> Optional[str]:
    if not os.path.isdir(root):
        return None
    runs = sorted(d for d in os.listdir(root) if os.path.isfile(os.path.join(root, d, MANIFEST)))
    return runs[-1] if runs else None


def verify_smoke(run_dir: str) -> Dict[str, Any]:
    checks: List[Dict[str, Any]] = []

    def chk(name: str, ok: bool, detail: Any = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})

    if not os.path.isfile(os.path.join(run_dir, MANIFEST)):
        chk("manifest_present", False, run_dir)
        return {"ok": False, "run_dir": run_dir, "checks": checks}
    m = load_manifest(run_dir)
    chk("poc_marker_present", os.path.isfile(os.path.join(run_dir, MARKER)))
    # the path rule also covers runs created before the field existed (legacy Stage 0 files are never rewritten)
    chk("path_classified_poc_working_data", gc.classify_data_path(run_dir) == DATA_CLASSIFICATION,
        gc.classify_data_path(run_dir))
    chk("not_a_real_image_folder", gc.list_real_images([run_dir], [".png", ".jpg", ".jpeg", ".bmp"]) == [])
    if "data_classification" in m:
        chk("manifest_data_classification", m["data_classification"] == DATA_CLASSIFICATION,
            m["data_classification"])
    miss = [f for f in REQUIRED_MANIFEST_FIELDS if f not in m]
    chk("manifest_fields_complete", not miss, miss)
    imgs = m.get("images", [])
    chk("exactly_8_images", len(imgs) == 8, len(imgs))
    counts = {p: sum(1 for i in imgs if i.get("partition") == p) for p in PARTITIONS}
    chk("partition_counts", counts == EXPECTED_COUNTS, counts)
    ds = os.path.join(run_dir, "dataset")
    on_disk = {p: sorted(os.listdir(os.path.join(ds, p))) if os.path.isdir(os.path.join(ds, p)) else None
               for p in PARTITIONS}
    chk("dataset_has_only_expected_dirs", sorted(os.listdir(ds)) == sorted(PARTITIONS) if os.path.isdir(ds) else False)
    chk("dataset_files_match_manifest",
        all(on_disk[p] == sorted(i["name"] for i in imgs if i["partition"] == p) for p in PARTITIONS))
    bad_meta, bad_hash, bad_size = [], [], []
    for i in imgs:
        miss_i = [f for f in REQUIRED_IMAGE_FIELDS if f not in i or i[f] in (None, "")]
        mp = os.path.join(run_dir, "meta", i["name"][:-4] + ".json")
        if miss_i or not os.path.isfile(mp):
            bad_meta.append({"name": i["name"], "missing": miss_i})
        wp = os.path.join(run_dir, *i["working_file"].split("/"))
        if not os.path.isfile(wp) or sha256_file(wp) != i["working_sha256"]:
            bad_hash.append(i["name"])
            continue
        im = load_bgr(wp)
        if im is None or im.shape[:2] != (OUTPUT_SIZE, OUTPUT_SIZE):
            bad_size.append(i["name"])
    chk("image_metadata_complete", not bad_meta, bad_meta)
    chk("working_copy_hashes_match", not bad_hash, bad_hash)
    chk("working_copies_are_128x128", not bad_size, bad_size)
    for key, want in POLICY.items():
        chk(f"manifest_{key}", m.get(key) == want, m.get(key))
        chk(f"images_{key}", all(i.get(key) == want for i in imgs))
    chk("component_hints_crop_only", m.get("hint_used_for") == HINT_USED_FOR and m.get("component_source") == COMPONENT_SOURCE
        and all(i.get("hint_used_for") == HINT_USED_FOR and i.get("component_source") == COMPONENT_SOURCE for i in imgs))
    groups = [i["similarity_group"] for i in imgs]
    chk("no_similarity_group_shared_across_images", len(groups) == len(set(groups)), groups)
    hs = [int(i["perceptual_hash"], 16) for i in imgs]
    thr = m.get("similarity", {}).get("threshold_hamming_bits", DEFAULT_SIMILARITY_THRESHOLD)
    near = [(imgs[a]["name"], imgs[b]["name"]) for a in range(len(imgs)) for b in range(a + 1, len(imgs))
            if hamming(hs[a], hs[b]) <= thr]
    chk("no_near_duplicate_pair_selected", not near, near)
    chk("holdout_status_honest", (m.get("holdout_validation_status") == HOLDOUT_NOT_AVAILABLE)
        == (not m.get("holdout_lineage_available")), m.get("holdout_validation_status"))
    chk("no_downloads_recorded", m.get("downloads") == {"python": False, "repository": False, "packages": False,
                                                          "weights": False})
    chk("preservation_recorded_unchanged", m.get("original_preservation", {}).get("unchanged") is True)
    moved, missing = [], []
    for i in imgs:
        p = i["source_path"]
        if not os.path.isfile(p):
            missing.append(p)
        elif sha256_file(p) != i["source_sha256"]:
            moved.append(p)
    chk("original_hashes_still_match", not moved and not missing, {"changed": moved, "missing": missing})
    return {"ok": all(c["ok"] for c in checks), "run_dir": run_dir, "checks": checks}


# ----------------------------------------------------------------- inspect-readiness
def _pkg_state(name: str) -> Dict[str, Any]:
    present = importlib.util.find_spec(name) is not None  # no import, nothing executed
    ver = None
    if present:
        try:
            ver = importlib.metadata.version({"cv2": "opencv-python", "PIL": "pillow"}.get(name, name))
        except importlib.metadata.PackageNotFoundError:
            ver = None
    return {"installed": present, "version": ver}


def inspect_readiness(cfg: Dict[str, Any], out_root: Optional[str] = None) -> Dict[str, Any]:
    dirs: List[str] = []
    try:
        dirs = settings.resolve_source_dirs(cfg)
    except InvalidRequest:
        pass
    paths = gc.list_real_images(dirs, cfg["image_extensions"]) if dirs else []
    sdir = settings.suggestions_dir(cfg)
    n_sugg = len([f for f in os.listdir(sdir) if f.endswith(".json")]) if os.path.isdir(sdir) else 0
    approvals = ApprovalRegistry.load(settings.approvals_path(cfg))
    lineage = separation.load_holdout_lineage(cfg)
    root = poc_root(cfg, out_root)
    free_gb = round(shutil.disk_usage(os.path.dirname(root) if os.path.isdir(os.path.dirname(root)) else gc.HERE).free / 2**30, 1)
    adapter = CycleGANPocGenerator()
    return {
        "stage": STAGE,
        "machine": {"python": platform.python_version(), "platform": platform.platform(), "cpu_count": os.cpu_count(),
                    "free_disk_gb": free_gb, "gpu": "none detected (torch not imported by this tool)"},
        "executables_on_path": {n: bool(shutil.which(n)) for n in ("python3.11", "git", "uv")},
        "python_3_11_available": bool(shutil.which("python3.11")),
        "packages_in_current_interpreter": {n: _pkg_state(n) for n in
                                            ("torch", "torchvision", "dominate", "visdom", "wandb", "imagehash")},
        "app_environment_reuse": "NOT RECOMMENDED: CycleGAN pins numpy 1.24.3 / Python 3.11; app uses numpy 2.x / Python 3.14",
        "data": {"real_images": len(paths), "source_roots": dirs, "annotation_suggestion_files": n_sugg,
                 "holdout_validation_status": HOLDOUT_PASS if lineage.available else HOLDOUT_NOT_AVAILABLE,
                 "authoritative_domain_split": False},
        "approvals": {"translation-v0": approvals.status("translation-v0").value,
                      "cyclegan-poc-v0": approvals.status("cyclegan-poc-v0").value,
                      "tool_cyclegan": approvals.tool_status("cyclegan").value,
                      "real_source_images": approvals.tool_status("real_source_images").value,
                      "approvals_file_sha256": approvals.sha256},
        "adapter": {"key": adapter.key(), "available": adapter.available, "registered": False},
        "poc_root": root,
        "stages": {"stage0_prepare_smoke": "READY", "stage1_environment_setup": STAGE_NOT_APPROVED,
                   "stage2_train_smoke": STAGE_NOT_APPROVED, "stage2_translate": STAGE_NOT_APPROVED},
        "blockers_for_meaningful_training": [
            "no authoritative healthy/defect domain split", "no locked real hold-out",
            "only 79 frames, apparently one source folder", "no approval evidence / Suzlon data-rights unknown",
            "no Python 3.11 CycleGAN environment, no CPU time budget measured"],
        "downloads_performed": {"python": False, "repository": False, "packages": False, "weights": False},
    }


# ----------------------------------------------------------------- CLI
def _print(obj: Any) -> None:
    print(json.dumps(obj, indent=2, default=str))


def _report(m: Dict[str, Any]) -> None:
    print(f"run_id: {m['run_id']}   created_at: {m['created_at']}")
    print(f"source_root: {m['source_root']}")
    print(f"domain_semantics={m['domain_semantics']} split_status={m['split_status']} "
          f"holdout={m['holdout_validation_status']} label_source={m['label_source']}")
    print(f"training_eligible={m['training_eligible']} evaluation_eligible={m['evaluation_eligible']} "
          f"production_use_allowed={m['production_use_allowed']} license_gate_status={m['license_gate_status']}")
    print("\nSELECTED SOURCES")
    for i in m["images"]:
        print(f"  [{i['selection_rank']}] {i['partition']:<7} {os.path.basename(i['source_path'])}  "
              f"sha={i['source_sha256'][:16]}  group={i['similarity_group']}  phash={i['perceptual_hash']}")
        h = i["component_hint"]
        print(f"        crop_xyxy={i['crop_xyxy']} blade_hint_bbox={[round(v, 1) for v in h['bbox_xyxy']]} "
              f"conf={h['confidence']:.3f} {i['component_source']} ({i['hint_used_for']})")
    s = m["similarity"]
    print(f"\nSIMILARITY GROUPS: {s['group_count']} groups from {len(m['candidates'])} frames "
          f"({s['algorithm']}, threshold {s['threshold_hamming_bits']} bits)")
    for g in s["groups"]:
        if g["size"] > 1:
            print(f"  {g['group_id']} size={g['size']} max_hamming={g['max_pairwise_hamming']} "
                  f"selected={(g['selected_sha256'] or '-')[:16]} members={g['members']}")
    singles = sum(1 for g in s["groups"] if g["size"] == 1)
    print(f"  ({singles} singleton groups not listed)")
    print("\nEXCLUSIONS BY REASON")
    reasons: Dict[str, int] = {}
    for e in m["exclusions"]:
        reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    for k in sorted(reasons):
        print(f"  {k}: {reasons[k]}")
    hints: Dict[str, int] = {}
    for c in m["candidates"]:
        hints[c["blade_hint_status"]] = hints.get(c["blade_hint_status"], 0) + 1
    print("  blade hint status across all frames:", dict(sorted(hints.items())))
    p = m["original_preservation"]
    print(f"\nORIGINALS: checked={p['checked']} unchanged={p['unchanged']}")
    print(f"downloads: {m['downloads']}")


def _not_approved(what: str) -> StageNotApproved:
    return StageNotApproved(f"'{what}' is not approved. Stage 0 only prepares data; Stage 1 (environment) and "
                            "Stage 2 (training / inference) need explicit approval.")


def train_smoke(*_args, **_kwargs):
    """Declared only. Never trains."""
    raise _not_approved("train-smoke")


def translate(*_args, **_kwargs):
    """Declared only. Never runs inference."""
    raise _not_approved("translate")


def _blocked(a) -> int:
    try:
        {"train-smoke": train_smoke, "translate": translate}[a.cmd]()
    except StageNotApproved as e:
        print(str(e))  # starts with STAGE_NOT_APPROVED
        return 4
    return 4


def cmd_inspect(a) -> int:
    _print(inspect_readiness(gc.load_config(a.config), a.out_root))
    return 0


def cmd_prepare(a) -> int:
    cfg = gc.load_config(a.config)
    m = prepare_smoke(cfg, run_id=a.run_id, source_dirs=[a.images] if a.images else None, out_root=a.out_root,
                      threshold=a.threshold)
    _report(m)
    print("dir:", os.path.join(poc_root(cfg, a.out_root), m["run_id"]))
    return 0


def cmd_verify(a) -> int:
    cfg = gc.load_config(a.config)
    root = poc_root(cfg, a.out_root)
    rid = a.run_id or latest_run(root)
    if not rid:
        print(f"ERROR: no smoke run found under {root}", file=sys.stderr)
        return 1
    res = verify_smoke(os.path.join(root, rid))
    for c in res["checks"]:
        print(f"  {'PASS' if c['ok'] else 'FAIL'}  {c['check']}" + ("" if c["ok"] else f"  -> {c['detail']}"))
    print(f"\nverify-smoke {rid}: {'OK' if res['ok'] else 'FAILED'}")
    return 0 if res["ok"] else 3


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m gan.poc.cyclegan_poc", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out-root", default=None, help="override gan_data/cyclegan_poc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("inspect-readiness").set_defaults(fn=cmd_inspect)
    p = sub.add_parser("prepare-smoke")
    p.add_argument("--run-id", default=None)
    p.add_argument("--images", default=None, help="folder of REAL frames (read-only)")
    p.add_argument("--threshold", type=int, default=DEFAULT_SIMILARITY_THRESHOLD)
    p.set_defaults(fn=cmd_prepare)
    v = sub.add_parser("verify-smoke")
    v.add_argument("run_id", nargs="?", default=None)
    v.set_defaults(fn=cmd_verify)
    for name in ("train-smoke", "translate"):
        sub.add_parser(name).set_defaults(fn=_blocked)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except GanError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
