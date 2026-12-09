"""Physical and logical separation of synthetic data from real data and the real hold-out.

Policy
  * The locked REAL hold-out takes precedence over any synthetic data.
  * A real frame in the hold-out (by sha256 or path) is never a synthetic source.
  * Every synthetic image is traceable to its source frame sha256.
  * Before a hold-out exists the status is HOLDOUT_NOT_AVAILABLE, never PASS.
  * When a hold-out is created later, conflicting batches are quarantined (v2) or reported (legacy).
  * Synthetic data is never evaluation eligible. Legacy procedural-v1 data is QUARANTINED_LEGACY.
"""
from __future__ import annotations

import glob
import json
import os
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set

import gan_curation as gc

from . import settings
from .hints import ComponentHintProvider
from .models import (HOLDOUT_NOT_AVAILABLE, HOLDOUT_PASS, QUARANTINED_LEGACY, SOURCE_HOLDOUT_CONFLICT,
                     SeparationViolation)
from .provenance import atomic_write_json, sha256_file_cached, utc_now_iso

MANIFEST = "batch_manifest.json"
QUARANTINE = "QUARANTINE.json"


def _norm(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


# ----------------------------------------------------------------- hold-out lineage
@dataclass
class HoldoutLineage:
    available: bool = False
    manifest_path: Optional[str] = None
    shas: Set[str] = field(default_factory=set)
    paths: Set[str] = field(default_factory=set)
    image_count: int = 0

    def contains(self, sha256: Optional[str], path: Optional[str]) -> Optional[str]:
        if sha256 and sha256 in self.shas:
            return "sha256"
        if path and _norm(path) in self.paths:
            return "path"
        return None


def lineage_from_manifest(manifest: Optional[Dict[str, Any]], manifest_path: Optional[str] = None) -> HoldoutLineage:
    if not manifest:
        return HoldoutLineage()
    root = manifest.get("root", "")
    return HoldoutLineage(
        available=True, manifest_path=manifest_path,
        shas={i["sha256"] for i in manifest.get("images", []) if i.get("sha256")},
        paths={_norm(os.path.join(root, i["file"])) for i in manifest.get("images", []) if i.get("file")},
        image_count=len(manifest.get("images", [])))


def load_holdout_lineage(cfg) -> HoldoutLineage:
    out_dir = gc.resolve_output_dir(cfg)
    m = gc.load_holdout(out_dir)
    return lineage_from_manifest(m, os.path.join(out_dir, gc.HOLDOUT_MANIFEST) if m else None)


def holdout_validation(used_shas: List[str], used_paths: List[str], lineage: HoldoutLineage) -> Dict[str, Any]:
    if not lineage.available:
        return {"status": HOLDOUT_NOT_AVAILABLE, "conflicts": []}
    conflicts = []
    for sha, p in zip(used_shas, used_paths):
        how = lineage.contains(sha, p)
        if how:
            conflicts.append({"source_frame": p, "source_frame_sha256": sha, "matched_by": how})
    return {"status": SOURCE_HOLDOUT_CONFLICT if conflicts else HOLDOUT_PASS, "conflicts": conflicts}


# ----------------------------------------------------------------- write-location guards
def assert_output_separated(cfg, source_dirs: List[str]) -> None:
    root = settings.synthetic_root(cfg)
    forbidden = {"real source folder": list(source_dirs),
                 "ground truth folder": [settings.ground_truth_dir(cfg)],
                 "annotation workspace": [gc._abs(cfg["annotation_workflow"]["workspace_dir"])]}
    for what, dirs in forbidden.items():
        for d in dirs:
            if gc._inside(root, d) or gc._inside(d, root):
                raise SeparationViolation(f"synthetic root {root} overlaps the {what} {d}")


def assert_inside_synthetic_root(cfg, path: str) -> None:
    if not gc._inside(path, settings.synthetic_root(cfg)):
        raise SeparationViolation(f"synthetic outputs may only be written under {settings.synthetic_root(cfg)}")


# ----------------------------------------------------------------- eligible sources
@dataclass
class SourceCandidate:
    path: str
    sha256: str
    hints: Dict[str, Any]


def list_eligible_sources(source_dirs: List[str], component: str, hint_provider: ComponentHintProvider,
                          lineage: HoldoutLineage, extensions: List[str]):
    """Real frames only; hold-out frames and frames without a hint for the component are excluded."""
    stats = Counter()
    eligible: List[SourceCandidate] = []
    for p in gc.list_real_images(source_dirs, extensions):
        stats["considered"] += 1
        try:
            sha = sha256_file_cached(p)
        except OSError:
            stats["excluded_unreadable"] += 1
            continue
        if lineage.contains(sha, p):
            stats["excluded_holdout"] += 1
            continue
        h = hint_provider.hints_for(sha, p)
        if not h or not any(c["class"] == component for c in h.get("components", [])):
            stats["excluded_no_component_hint"] += 1
            continue
        eligible.append(SourceCandidate(p, sha, h))
    eligible.sort(key=lambda c: c.sha256)
    stats["eligible"] = len(eligible)
    return eligible, {k: int(stats.get(k, 0)) for k in
                      ("considered", "excluded_holdout", "excluded_no_component_hint",
                       "excluded_unreadable", "eligible")}


# ----------------------------------------------------------------- batch inspection
POC_KIND = "poc_working_data"


def classify_batch(batch_dir: str) -> str:
    if gc.is_poc_working_data(batch_dir):  # checked first: a forged batch manifest in a PoC tree is still PoC data
        return POC_KIND
    if os.path.isfile(os.path.join(batch_dir, MANIFEST)):
        return "v2"
    for f in glob.glob(os.path.join(batch_dir, "meta", "*.json"))[:1]:
        try:
            with open(f, encoding="utf-8") as fh:
                if json.load(fh).get("generator") == "procedural-v1":
                    return "legacy"
        except (OSError, ValueError):
            pass
    return "unknown"


def list_batch_dirs(synthetic_root: str) -> List[str]:
    if not os.path.isdir(synthetic_root):
        return []
    return sorted(os.path.join(synthetic_root, d) for d in os.listdir(synthetic_root)
                  if os.path.isdir(os.path.join(synthetic_root, d)))


def batch_sources(batch_dir: str) -> List[Dict[str, Optional[str]]]:
    kind = classify_batch(batch_dir)
    out: Dict[str, Optional[str]] = {}
    if kind == "v2":
        with open(os.path.join(batch_dir, MANIFEST), encoding="utf-8") as f:
            for s in json.load(f).get("source_frames", []):
                out[s["path"]] = s["sha256"]
    elif kind == "legacy":
        for f in glob.glob(os.path.join(batch_dir, "meta", "*.json")):
            with open(f, encoding="utf-8") as fh:
                p = json.load(fh).get("source_frame")
            if p and p not in out:
                out[p] = sha256_file_cached(p) if os.path.isfile(p) else None
    return [{"path": p, "sha256": s} for p, s in out.items()]


def find_conflicts(batch_dir: str, lineage: HoldoutLineage) -> List[Dict[str, Any]]:
    if not lineage.available:
        return []
    res = []
    for s in batch_sources(batch_dir):
        how = lineage.contains(s["sha256"], s["path"])
        if how:
            res.append({"source_frame": s["path"], "source_frame_sha256": s["sha256"], "matched_by": how})
    return res


def quarantine_batch(batch_dir: str, conflicts: List[Dict[str, Any]]) -> str:
    """Mark a v2 batch SOURCE_HOLDOUT_CONFLICT. Adds one file; manifest / images are not modified."""
    if classify_batch(batch_dir) != "v2":
        raise SeparationViolation("only governed (v2) batches are quarantined by writing; legacy batches "
                                  "are read-only and already QUARANTINED_LEGACY")
    path = os.path.join(batch_dir, QUARANTINE)
    atomic_write_json(path, {"status": SOURCE_HOLDOUT_CONFLICT, "training_eligible": False,
                             "evaluation_eligible": False, "quarantined_at": utc_now_iso(),
                             "reason": "a source frame of this batch is in the locked real hold-out",
                             "conflicts": conflicts}, lock=True)
    return path


def eligibility_reasons(gate_status: Optional[str], class_authoritative: bool, holdout_status: str,
                        batch_status: str, quarantined: bool = False, label_reasons: Optional[List[str]] = None,
                        class_mapping_production_approved: Optional[bool] = None,
                        quality_gate_reasons: Optional[List[str]] = None) -> List[str]:
    """Single source of truth for why synthetic data is NOT training eligible.

    US-GAN-03 additions (fail closed): label reasons from the per-image label check, and the class mapping must carry a
    separate production approval (None = unknown = not approved)."""
    from .synthetic_labels import CLASS_MAPPING_NOT_PRODUCTION_APPROVED, LICENSE_GATE_NOT_APPROVED
    reasons: List[str] = []
    if quarantined:
        reasons.append(SOURCE_HOLDOUT_CONFLICT)
    if gate_status != "APPROVED":
        reasons.append(f"LICENSE_GATE_{gate_status}")
        if LICENSE_GATE_NOT_APPROVED not in reasons:
            reasons.append(LICENSE_GATE_NOT_APPROVED)
    if batch_status != "COMPLETED":
        reasons.append(f"BATCH_{batch_status}")
    if not class_authoritative:
        reasons.append("CLASS_SOURCE_NOT_AUTHORITATIVE")
    if class_mapping_production_approved is not True:
        reasons.append(CLASS_MAPPING_NOT_PRODUCTION_APPROVED)
    if holdout_status != HOLDOUT_PASS and holdout_status not in reasons:
        reasons.append(holdout_status)
    for r in label_reasons or []:
        if r not in reasons:
            reasons.append(r)
    # US-GAN-04: None = no gate result known = not passed (fail closed); [] = a current PASSED gate result
    for r in (["QUALITY_GATE_NOT_PASSED"] if quality_gate_reasons is None else quality_gate_reasons):
        if r not in reasons:
            reasons.append(r)
    return reasons


def label_reasons_from_metas(metas: List[Dict[str, Any]]) -> List[str]:
    """Label reasons recorded in freshly written metadata (generation time). Re-checked from disk by evaluate_eligibility."""
    from . import synthetic_labels as sl
    out: List[str] = []

    def add(x):
        if x not in out:
            out.append(x)
    for m in metas:
        src, st = m.get("label_source"), m.get("label_status")
        if src == sl.LabelSource.NONE.value:
            add(sl.LABEL_SOURCE_NONE)
        if st == sl.LabelStatus.UNLABELED.value:
            add(sl.LABEL_STATUS_UNLABELED)
        if st == sl.LabelStatus.INVALID.value or st not in {s.value for s in sl.LabelStatus}:
            add(sl.LABEL_STATUS_INVALID)
        if st == sl.LabelStatus.REVIEW_REQUIRED.value:
            add(sl.LABEL_STATUS_REVIEW_REQUIRED)
        if src == sl.LabelSource.APPROVED_LOCALIZER.value:
            add(sl.LOCALIZER_NOT_APPROVED)  # nothing is approved; recomputed against the register later
        if src == sl.LabelSource.HUMAN_REVIEW.value:
            add(sl.HUMAN_REVIEW_NOT_AVAILABLE)
    if metas and not any(m.get("label_status") == sl.LabelStatus.LABELED.value for m in metas):
        add(sl.NO_LABELED_IMAGES)
    return out


def class_mapping_production_approved_now(manifest: Dict[str, Any]) -> bool:
    """Re-read the class mapping the batch was encoded with. Approved only with a valid production approval for the SAME
    class names the batch used."""
    from . import synthetic_labels as sl
    path = (manifest.get("class_source") or {}).get("path")
    if not path:
        return False
    rec = sl.class_mapping_record(path)
    return bool(rec["production_approved"] and rec["names"] == list(manifest.get("class_names") or []))


def evaluate_eligibility(batch_dir: str, lineage: HoldoutLineage, class_source_ok: Optional[bool] = None
                         ) -> Dict[str, Any]:
    """Recompute eligibility NOW. Never trusts a stored value. Evaluation is never eligible."""
    kind = classify_batch(batch_dir)
    reasons: List[str] = []
    res = {"batch_dir": batch_dir, "kind": kind, "evaluation_eligible": False, "excluded_image_ids": []}
    if kind == POC_KIND:
        reasons.append(gc.POC_SYNTHETIC_WORKING_DATA)
        res["label_reasons"] = _poc_label_reasons(batch_dir)  # reported separately; POC data is never eligible anyway
    elif kind == "legacy":
        reasons.append(QUARANTINED_LEGACY)
    elif kind != "v2":
        reasons.append("UNKNOWN_BATCH_FORMAT")
    else:
        with open(os.path.join(batch_dir, MANIFEST), encoding="utf-8") as f:
            m = json.load(f)
        # holdout status is recomputed from the CURRENT hold-out, never read from the manifest
        if not lineage.available:
            hstatus = HOLDOUT_NOT_AVAILABLE
        else:
            hstatus = SOURCE_HOLDOUT_CONFLICT if find_conflicts(batch_dir, lineage) else HOLDOUT_PASS
        from .synthetic_labels import batch_label_report
        from .quality_gate import gate_status
        labels = batch_label_report(batch_dir)  # recomputed from the files NOW
        gate = gate_status(batch_dir)  # US-GAN-04, recomputed against the CURRENT manifest
        res["label_status_counts"] = labels["status_counts"]
        reasons = eligibility_reasons(m.get("license_gate_status"),
                                      bool((m.get("class_source") or {}).get("authoritative", False)),
                                      hstatus, m.get("status", "UNKNOWN"),
                                      os.path.isfile(os.path.join(batch_dir, QUARANTINE)),
                                      label_reasons=labels["reasons"],
                                      class_mapping_production_approved=class_mapping_production_approved_now(m),
                                      quality_gate_reasons=gate["reasons"])
        res["quality_gate"] = {k: gate[k] for k in ("has_result", "final_decision", "stale", "test_only", "result_path")}
        res["excluded_image_ids"] = gate["excluded_image_ids"]
    res["training_eligible"] = not reasons
    res["reasons"] = reasons
    res["evaluation_eligible"] = False  # synthetic data, always
    return res


def _poc_label_reasons(batch_dir: str) -> List[str]:
    from . import synthetic_labels as sl
    out: List[str] = []
    for name in ("poc_infer_manifest.json", "poc_train_manifest.json", "poc_manifest.json"):
        p = os.path.join(batch_dir, name)
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8") as f:
                    if json.load(f).get("label_source", "none") == "none":
                        out = [sl.LABEL_SOURCE_NONE, sl.LABEL_STATUS_UNLABELED]
            except (OSError, ValueError):
                out = [sl.LABEL_STATUS_INVALID]
            break
    return out or [sl.LABEL_SOURCE_NONE, sl.LABEL_STATUS_UNLABELED]


# ----------------------------------------------------------------- legacy inventory (read-only)
def legacy_inventory(cfg, lineage: Optional[HoldoutLineage] = None) -> List[Dict[str, Any]]:
    lineage = lineage or load_holdout_lineage(cfg)
    out = []
    for bd in list_batch_dirs(settings.synthetic_root(cfg)):
        if classify_batch(bd) != "legacy":
            continue
        metas = []
        for f in sorted(glob.glob(os.path.join(bd, "meta", "*.json"))):
            with open(f, encoding="utf-8") as fh:
                metas.append(json.load(fh))
        sources = batch_sources(bd)
        out.append({
            "batch_id": os.path.basename(bd), "path": bd, "generator": "procedural-v1",
            "status": QUARANTINED_LEGACY, "training_eligible": False, "evaluation_eligible": False,
            "images": len(metas),
            "classes": dict(Counter(m.get("defect_class") for m in metas)),
            "components_recorded": False, "masks_saved": os.path.isdir(os.path.join(bd, "masks")),
            "source_frames": len(sources),
            "source_frames_missing_on_disk": sum(1 for s in sources if s["sha256"] is None),
            "allowed_uses": ["development", "regression_tests", "smoke_tests", "ui_demo_marked_synthetic"],
            "forbidden_uses": ["yolo_training", "model_evaluation", "real_holdout",
                               "customer_turbine_inspection_evidence"],
            "holdout_validation_status": (HOLDOUT_NOT_AVAILABLE if not lineage.available else
                                          (SOURCE_HOLDOUT_CONFLICT if find_conflicts(bd, lineage) else HOLDOUT_PASS)),
            "created_range": [min((m.get("created") for m in metas), default=None),
                              max((m.get("created") for m in metas), default=None)],
            "val_points_at_synthetic_images": _data_yaml_val_hazard(bd)})
    return out


def _data_yaml_val_hazard(batch_dir: str) -> bool:
    p = os.path.join(batch_dir, "data.yaml")
    if not os.path.isfile(p):
        return False
    with open(p, encoding="utf-8") as f:
        return any(line.strip().startswith("val:") for line in f)


# ----------------------------------------------------------------- hook used when a hold-out is created
def scan_after_holdout(cfg, holdout_manifest: Dict[str, Any], quarantine: bool = True) -> Dict[str, Any]:
    lineage = lineage_from_manifest(holdout_manifest)
    result = {"batches_scanned": 0, "conflicts": [], "quarantined": [], "legacy_conflicts": []}
    for bd in list_batch_dirs(settings.synthetic_root(cfg)):
        kind = classify_batch(bd)
        if kind in ("unknown", POC_KIND):
            continue
        result["batches_scanned"] += 1
        conflicts = find_conflicts(bd, lineage)
        if not conflicts:
            continue
        entry = {"batch_id": os.path.basename(bd), "kind": kind, "conflicts": conflicts}
        result["conflicts"].append(entry)
        if kind == "legacy":
            result["legacy_conflicts"].append(os.path.basename(bd))  # reported only; read-only
        elif quarantine:
            quarantine_batch(bd, conflicts)
            result["quarantined"].append(os.path.basename(bd))
    return result
