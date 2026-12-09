"""US-GAN-06: retrain YOLO on real plus synthetic data with a capped synthetic share per class (engineering workflow).

Sources (PRODUCTION)
  real       only the human-decided ground-truth export (approved / corrected / verified_clean), never a hold-out image,
             never synthetic content (US-GAN-05 registry), never model predictions or PoC pseudo labels.
  synthetic  only images of batches that are training eligible NOW (US-GAN-03 labels, US-GAN-04 gate, US-GAN-05 lineage,
             licence, class mapping and hold-out checks via separation.evaluate_eligibility), minus SME-excluded images.
             CycleGAN / DEMO_EXPERIMENT_ONLY outputs never enter (no labels, PoC tree, demo purpose).

Synthetic share per class c:  share_c = synthetic instances_c / (real instances_c + synthetic instances_c), capped by
retrain.synthetic_share_caps[c]. No production cap is set: mixing without a cap is SYNTHETIC_SHARE_NOT_CONFIGURED. When caps
exist, synthetic images are taken in a seeded order and an image is kept only if every class stays within its cap.

Run record: write-once gan_data/yolo_runs/<run_id>/run.json, candidate status CANDIDATE_NOT_PROMOTED. Production weights are
never written; their hash is checked before and after training. Promotion belongs to US-GAN-08.

POC_DEMO: the same workflow on clearly marked PoC data. A PoC real item must carry label_status
POC_PSEUDO_LABEL_NOT_GROUND_TRUTH plus provenance; such labels are never ground truth, never hold-out, never production metrics and
never promotable. No pseudo labels are created by this module.
"""
from __future__ import annotations

import abc
import hashlib
import json
import os
import platform
import shutil
import stat
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import gan_curation as gc

from . import field_augment as fa
from . import separation, settings
from . import synthetic_labels as sl
from .provenance import canonical, sha256_bytes, sha256_file

# US-GAN-07: ultralytics' own online augmentation is set EXPLICITLY (never left at silent defaults) and recorded.
# Engineering default: switched off, so the only augmentation is the recorded offline field augmentation.
ONLINE_AUGMENTATION_KEYS = ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective", "flipud",
                            "fliplr", "mosaic", "mixup", "copy_paste")
ONLINE_AUGMENTATION_DISABLED = {k: 0.0 for k in ONLINE_AUGMENTATION_KEYS}
POC_AUGMENTATION_IN_PRODUCTION = "POC_AUGMENTATION_IN_PRODUCTION"
ONLINE_AUGMENTATION_INVALID = "ONLINE_AUGMENTATION_INVALID"
HOLDOUT_SOURCE_REJECTED = "HOLDOUT_SOURCE_REJECTED"
AUG_LOG, AUG_SUMMARY = "augmentation_log.jsonl", "augmentation_summary.json"


def augmentation_settings(cfg: Dict[str, Any], mode: str) -> Dict[str, Any]:
    """Offline field augmentation for this run. PRODUCTION uses retrain.field_augmentation (NOT_CONFIGURED by default);
    POC_DEMO uses retrain.field_augmentation_poc or field_augment.POC_DEMO_CONFIG (POC_DEMO_NOT_PRODUCTION)."""
    rc = retrain_cfg(cfg)
    reasons: List[str] = []
    if mode == PRODUCTION:
        block = dict(rc.get("field_augmentation") or fa.PRODUCTION_DEFAULT)
        if block.get("label") == fa.POC_LABEL:
            reasons.append(POC_AUGMENTATION_IN_PRODUCTION)
    else:
        block = dict(rc.get("field_augmentation_poc") or fa.POC_DEMO_CONFIG)
    try:
        conf = fa.validate_config(block)
    except fa.AugmentationError as e:
        return {"enabled": False, "label": block.get("label"), "config": block, "config_sha256": None, "reasons": reasons + e.reasons[:1],
                "problems": e.reasons[1:]}
    return {"enabled": bool(conf.get("enabled")), "label": conf.get("label"), "config": conf,
            "config_sha256": fa.config_hash(conf), "reasons": reasons, "problems": []}


def online_augmentation_settings(cfg: Dict[str, Any]) -> Dict[str, Any]:
    block = dict(retrain_cfg(cfg).get("online_augmentation") or {})
    params = dict(block.get("params") or ONLINE_AUGMENTATION_DISABLED)
    bad = [k for k, v in params.items() if k not in ONLINE_AUGMENTATION_KEYS or not fa._num(v) or v < 0]
    missing = [k for k in ONLINE_AUGMENTATION_KEYS if k not in params]
    hp_overlap = sorted(set(ONLINE_AUGMENTATION_KEYS) & set((retrain_cfg(cfg).get("hyperparameters") or {})))
    reasons = [ONLINE_AUGMENTATION_INVALID] if (bad or missing or hp_overlap) else []
    return {"policy": block.get("policy") or ("DISABLED_EXPLICITLY" if params == ONLINE_AUGMENTATION_DISABLED else "EXPLICIT"),
            "params": params, "reasons": reasons, "problems": {"invalid": bad, "missing": missing, "set_in_hyperparameters": hp_overlap}}

PRODUCTION, POC_DEMO = "PRODUCTION", "POC_DEMO"
READY, BLOCKED = "READY", "BLOCKED"
CANDIDATE_NOT_PROMOTED = "CANDIDATE_NOT_PROMOTED"
POC_PSEUDO_LABEL = "POC_PSEUDO_LABEL_NOT_GROUND_TRUTH"
# A/B POC (REAL_ONLY vs REAL_PLUS_GAN): HUMAN-drawn boxes, still never ground truth and never production. Each status needs its markers.
POC_HUMAN_LABEL = "POC_HUMAN_LABEL"          # real frame tiles boxed by a named human
POC_HUMAN_REVIEWED = "POC_HUMAN_REVIEWED"    # CycleGAN PoC copies reviewed and boxed by a named human
POC_NOT_PRODUCTION = "POC_DEMO_NOT_PRODUCTION"
POC_NOT_GROUND_TRUTH = "POC_DEMO_NOT_GROUND_TRUTH"
POC_HUMAN_MARKERS = {POC_HUMAN_LABEL: (POC_HUMAN_LABEL, POC_NOT_PRODUCTION),
                     POC_HUMAN_REVIEWED: (POC_HUMAN_REVIEWED, POC_NOT_GROUND_TRUTH)}
POC_HUMAN_KINDS = {POC_HUMAN_LABEL: ("real_tile",), POC_HUMAN_REVIEWED: ("gan_poc",)}
POC_LABEL_VALIDATOR = "gan.synthetic_labels.validate_yolo_text"  # the US-GAN-03 validator; every human box passes it
POC_ACCEPTED_STATUSES = (POC_PSEUDO_LABEL,) + tuple(POC_HUMAN_MARKERS)
NO_AUTHORITATIVE_REAL_TRAINING_DATA = "NO_AUTHORITATIVE_REAL_TRAINING_DATA"
NO_REAL_VALIDATION_DATA = "NO_REAL_VALIDATION_DATA"
HOLDOUT_NOT_AVAILABLE = "HOLDOUT_NOT_AVAILABLE"
SYNTHETIC_SHARE_NOT_CONFIGURED = "SYNTHETIC_SHARE_NOT_CONFIGURED"
NO_TRAINING_ELIGIBLE_SYNTHETIC_DATA = "NO_TRAINING_ELIGIBLE_SYNTHETIC_DATA"
CLASS_MAPPING_UNRESOLVED = "CLASS_MAPPING_UNRESOLVED"
NO_POC_DEMO_DATA = "NO_POC_DEMO_DATA"
POC_PROVENANCE_REQUIRED = ("source", "created_by", "created_at", "reason")
RUN_RECORD_FIELDS = ("run_id", "run_mode", "dataset_version", "class_mapping_hash", "synthetic_caps", "actual_synthetic_shares",
                     "hyperparameters", "base_weights_sha256", "base_model_version", "environment", "started_at",
                     "completed_at", "resulting_model_sha256", "candidate_model_version", "status", "augmentation")


class RetrainError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def retrain_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return dict(cfg.get("retrain") or {})


def runs_dir(cfg: Dict[str, Any]) -> str:
    return gc._abs(retrain_cfg(cfg).get("runs_dir") or os.path.join("gan_data", "yolo_runs"))


def protected_weights(cfg: Dict[str, Any]) -> List[str]:
    """Current production weights; never written by this module."""
    wf = cfg.get("annotation_workflow") or {}
    names = {wf.get("anomaly_model"), wf.get("components_model"), "best_data_patch_v8s.pt", "parts_model.pt"}
    return sorted({os.path.normcase(os.path.abspath(gc._abs(n))) for n in names if n})


def _instances(label_path: str, n_classes: int) -> Dict[int, int]:
    boxes, invalid = gc.read_yolo_labels(label_path)
    if invalid or boxes is None:
        raise RetrainError(f"invalid or missing label file {label_path}")
    out: Dict[int, int] = {}
    for b in boxes:
        c = int(b[0])
        if not 0 <= c < n_classes:
            raise RetrainError(f"class id {c} outside the class mapping in {label_path}")
        out[c] = out.get(c, 0) + 1
    return out


# ----------------------------------------------------------------- real pool
def real_pool(cfg: Dict[str, Any], class_names: Sequence[str], registry=None) -> Dict[str, Any]:
    """Authoritative real training images: the ground-truth export minus hold-out, synthetic content and changed files."""
    gt = settings.ground_truth_dir(cfg)
    man_p = os.path.join(gt, "export_manifest.json")
    out = {"items": [], "excluded": {}, "ground_truth_dir": gt}

    def excl(r):
        out["excluded"][r] = out["excluded"].get(r, 0) + 1
    if not os.path.isfile(man_p):
        return out
    with open(man_p, encoding="utf-8") as f:
        man = json.load(f)
    if list(man.get("class_names") or []) != list(class_names):
        out["class_mismatch"] = True
        return out
    lineage = separation.load_holdout_lineage(cfg)
    reg = registry or gc._synthetic_registry(cfg)
    for iid, m in sorted((man.get("files") or {}).items()):
        if m.get("decision") not in ("approved", "corrected", "verified_clean"):
            excl("not_human_decided")
            continue
        ip, lp = os.path.join(gt, "images", m["image"]), os.path.join(gt, "labels", m["label"])
        if not os.path.isfile(ip) or sha256_file(ip) != m.get("image_sha256") or not os.path.isfile(lp) \
                or sha256_file(lp) != m.get("label_sha256"):
            excl("missing_or_changed")
            continue
        if lineage.contains(m["image_sha256"], ip):
            excl("locked_holdout_image")
            continue
        if gc.is_synthetic(ip) or reg.is_known_synthetic(m["image_sha256"]):
            excl("synthetic_content")
            continue
        out["items"].append({"id": iid, "kind": "real", "image": ip, "image_sha256": m["image_sha256"], "label": lp,
                             "label_sha256": m["label_sha256"], "instances": _instances(lp, len(class_names)),
                             "label_status": "AUTHORITATIVE_GROUND_TRUTH"})
    return out


# ----------------------------------------------------------------- synthetic pool
def synthetic_pool(cfg: Dict[str, Any], class_names: Sequence[str]) -> Dict[str, Any]:
    """Training-eligible synthetic images only (recomputed now). PoC / CycleGAN / demo data never qualifies."""
    from .quality_gate import training_image_ids
    lineage = separation.load_holdout_lineage(cfg)
    out = {"items": [], "batches": [], "rejected_batches": []}
    for bdir in separation.list_batch_dirs(settings.synthetic_root(cfg)):
        kind = separation.classify_batch(bdir)
        if kind != "v2" or gc.is_poc_working_data(bdir):
            out["rejected_batches"].append({"batch": os.path.basename(bdir), "reason": f"kind {kind}"})
            continue
        e = separation.evaluate_eligibility(bdir, lineage)
        if not e["training_eligible"]:
            out["rejected_batches"].append({"batch": os.path.basename(bdir), "reason": e["reasons"]})
            continue
        with open(os.path.join(bdir, separation.MANIFEST), encoding="utf-8") as f:
            man = json.load(f)
        if list(man.get("class_names") or []) != list(class_names):
            out["rejected_batches"].append({"batch": os.path.basename(bdir), "reason": [CLASS_MAPPING_UNRESOLVED]})
            continue
        out["batches"].append(os.path.basename(bdir))
        for sid in training_image_ids(bdir):
            with open(os.path.join(bdir, "meta", sid + ".json"), encoding="utf-8") as f:
                meta = json.load(f)
            if meta.get("purpose") == "DEMO_EXPERIMENT_ONLY" or meta.get("label_source") == sl.LabelSource.NONE.value:
                continue
            ip, lp = os.path.join(bdir, meta["image_file"]), os.path.join(bdir, meta["label_file"])
            out["items"].append({"id": sid, "kind": "synthetic", "batch_id": man["batch_id"], "image": ip,
                                 "image_sha256": sha256_file(ip), "label": lp, "label_sha256": sha256_file(lp),
                                 "instances": _instances(lp, len(class_names)), "label_status": meta.get("label_status")
                                 or sl.LabelStatus.LABELED.value, "label_source": meta.get("label_source")})
    return out


def _named_human(name) -> bool:
    n = str(name or "").strip()
    return len(n) >= 2 and any(c.isalpha() for c in n) and n.lower() not in sl.RESERVED_REVIEWERS


def validate_poc_items(items: Sequence[Dict[str, Any]]) -> List[str]:
    """Contract for PoC real items (POC_DEMO only). No pseudo labels are created here."""
    p = []
    for it in items:
        st = it.get("label_status")
        if st not in POC_ACCEPTED_STATUSES:
            p.append(f"{it.get('id')}: PoC real items must be labelled {POC_PSEUDO_LABEL} (or, in the A/B POC, "
                     f"{POC_HUMAN_LABEL} / {POC_HUMAN_REVIEWED} with their markers)")
        prov = it.get("provenance") or {}
        missing = [f for f in POC_PROVENANCE_REQUIRED if not prov.get(f)]
        if missing:
            p.append(f"{it.get('id')}: provenance missing {missing}")
        human = st in POC_HUMAN_MARKERS
        if human:
            miss_m = [m for m in POC_HUMAN_MARKERS[st] if m not in (it.get("markers") or [])]
            if miss_m:
                p.append(f"{it.get('id')}: markers missing {miss_m}")
            who = str(prov.get("created_by") or "").strip()
            if len(who) < 2 or not any(c.isalpha() for c in who) or who.lower() in sl.RESERVED_REVIEWERS:
                p.append(f"{it.get('id')}: a named human must have drawn the box (created_by)")
            val = it.get("label_validation") or {}
            if val.get("validator") != POC_LABEL_VALIDATOR or val.get("status") != "PASSED":
                p.append(f"{it.get('id')}: the label must have PASSED {POC_LABEL_VALIDATOR}")
            if it.get("kind") not in POC_HUMAN_KINDS[st]:
                p.append(f"{it.get('id')}: kind must be one of {POC_HUMAN_KINDS[st]} for {st}")
            if not gc.is_ab_poc_data(it.get("image", "")):
                p.append(f"{it.get('id')}: human PoC items must live inside an A/B POC experiment root")
            qc = it.get("qc") or {}
            if qc.get("status") == "QC_REVIEW_REQUIRED" and not (qc.get("decision") == "ACCEPTED_BY_HUMAN" and _named_human(qc.get("decided_by"))):
                p.append(f"{it.get('id')}: QC_REVIEW_REQUIRED (large/unclear box): a named human must record ACCEPTED_BY_HUMAN first")
            if it.get("production_use_allowed") is not False or it.get("authoritative") is True:
                p.append(f"{it.get('id')}: a PoC human label is never authoritative or production-usable")
        elif gc.is_synthetic(it.get("image", "")):
            p.append(f"{it.get('id')}: synthetic image cannot be a PoC real item")
    return p


# ----------------------------------------------------------------- caps
def configured_caps(cfg: Dict[str, Any]) -> Dict[str, Any]:
    caps = dict(retrain_cfg(cfg).get("synthetic_share_caps") or {})
    test_only = bool(caps.pop("TEST_ONLY", False))
    clean = {}
    for k, v in caps.items():
        if isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= float(v) <= 1.0:
            clean[k] = float(v)
    return {"caps": clean, "test_only": test_only}


def _rank(seed: Any, item_id: str) -> str:
    return hashlib.sha256(f"{seed}|{item_id}".encode()).hexdigest()


def apply_caps(real_items: Sequence[Dict[str, Any]], synthetic_items: Sequence[Dict[str, Any]], class_names: Sequence[str],
               caps: Dict[str, float], seed: Any = 0) -> Dict[str, Any]:
    """Deterministic: synthetic images in seeded order, each kept only if every class stays within its cap."""
    n = len(class_names)
    real = [sum(it["instances"].get(c, 0) for it in real_items) for c in range(n)]
    syn = [0] * n
    included, excluded = [], []
    missing = sorted({class_names[c] for it in synthetic_items for c in it["instances"] if class_names[c] not in caps})
    if missing:
        return {"status": BLOCKED, "reasons": [SYNTHETIC_SHARE_NOT_CONFIGURED], "classes_without_cap": missing,
                "included": [], "excluded": [{"id": it["id"], "reason": SYNTHETIC_SHARE_NOT_CONFIGURED} for it in synthetic_items],
                "per_class": _per_class(class_names, real, [0] * n, caps)}
    for it in sorted(synthetic_items, key=lambda it: (_rank(seed, it["id"]), it["id"])):
        trial = list(syn)
        for c, k in it["instances"].items():
            trial[c] += k
        ok = all(trial[c] == 0 or trial[c] / (real[c] + trial[c]) <= caps[class_names[c]] + 1e-12 for c in range(n))
        if ok:
            syn = trial
            included.append(it["id"])
        else:
            excluded.append({"id": it["id"], "reason": "SYNTHETIC_SHARE_CAP"})
    return {"status": READY, "reasons": [], "included": included, "excluded": excluded,
            "per_class": _per_class(class_names, real, syn, caps)}


def _per_class(class_names, real, syn, caps) -> Dict[str, Any]:
    return {name: {"configured_cap": caps.get(name), "real_instances": real[c], "synthetic_instances": syn[c],
                   "actual_share": (syn[c] / (real[c] + syn[c])) if (real[c] + syn[c]) else 0.0}
            for c, name in enumerate(class_names)}


def _split_val(items: Sequence[Dict[str, Any]], fraction: float, seed: Any) -> Dict[str, List[Dict[str, Any]]]:
    order = sorted(items, key=lambda it: (_rank(f"val|{seed}", it["image_sha256"]), it["id"]))
    k = int(round(len(order) * fraction))
    return {"val": order[:k], "train": order[k:]}


def dataset_version(plan_items: Sequence[Dict[str, Any]], mapping_hash: Optional[str], caps: Dict[str, float],
                    augmentation_sha256: Optional[str] = None, online_augmentation: Optional[Dict[str, Any]] = None) -> str:
    body = {"items": sorted((it["role"], it["kind"], it["image_sha256"], it["label_sha256"]) for it in plan_items),
            "class_mapping_hash": mapping_hash, "caps": caps, "field_augmentation_sha256": augmentation_sha256,
            "online_augmentation": online_augmentation}
    return "ds-" + sha256_bytes(canonical(body).encode())[:16]


# ----------------------------------------------------------------- plan
def plan_dataset(cfg: Dict[str, Any], mode: str = PRODUCTION, include_synthetic: bool = True,
                 poc_items: Optional[Sequence[Dict[str, Any]]] = None, registry=None) -> Dict[str, Any]:
    """READ-ONLY. Every blocker is a reason (never a warning). READY only when the dataset can be built honestly."""
    if mode not in (PRODUCTION, POC_DEMO):
        raise RetrainError(f"unknown run mode {mode!r}")
    rc = retrain_cfg(cfg)
    crec = sl.class_mapping_record(settings.class_mapping_path(cfg))
    names = crec["names"] or []
    reasons: List[str] = []
    if not crec["exists"] or not names:
        reasons.append(CLASS_MAPPING_UNRESOLVED)
    lineage = separation.load_holdout_lineage(cfg)
    if mode == PRODUCTION and not lineage.available:
        reasons.append(HOLDOUT_NOT_AVAILABLE)  # training must exclude a LOCKED hold-out; without one, leakage cannot be ruled out
    if mode == PRODUCTION:
        if poc_items:
            raise RetrainError("PRODUCTION never accepts PoC pseudo-labelled items")
        rp = real_pool(cfg, names, registry) if names else {"items": [], "excluded": {}}
        real_items = rp["items"]
    else:
        probs = validate_poc_items(poc_items or [])
        if probs:
            raise RetrainError("; ".join(probs))
        rp = {"items": list(poc_items or []), "excluded": {}}
        real_items = rp["items"]
        if not real_items:
            reasons.append(NO_POC_DEMO_DATA)
    if mode == PRODUCTION and not real_items:
        reasons.append(NO_AUTHORITATIVE_REAL_TRAINING_DATA)
    split = _split_val(real_items, float(rc.get("val_fraction", 0.2)), rc.get("seed", 0))
    if real_items and (not split["val"] or not split["train"]):
        reasons.append(NO_REAL_VALIDATION_DATA)
    sp = synthetic_pool(cfg, names) if (include_synthetic and names and mode == PRODUCTION) else {"items": [], "batches": [], "rejected_batches": []}
    capinfo = configured_caps(cfg)
    if include_synthetic and mode == PRODUCTION and not sp["items"]:
        reasons.append(NO_TRAINING_ELIGIBLE_SYNTHETIC_DATA)
    if include_synthetic and not capinfo["caps"] and mode == PRODUCTION:
        reasons.append(SYNTHETIC_SHARE_NOT_CONFIGURED)
    caps_res = apply_caps(split["train"], sp["items"], names, capinfo["caps"], rc.get("seed", 0)) if names else \
        {"status": BLOCKED, "reasons": [], "included": [], "excluded": [], "per_class": {}}
    for r in caps_res["reasons"]:
        if r not in reasons:
            reasons.append(r)
    inc = set(caps_res["included"])
    plan_items = ([dict(it, role="train") for it in split["train"]] + [dict(it, role="val") for it in split["val"]]
                  + [dict(it, role="train") for it in sp["items"] if it["id"] in inc])
    aug = augmentation_settings(cfg, mode)
    online = online_augmentation_settings(cfg)
    for r in aug["reasons"] + online["reasons"]:
        if r not in reasons:
            reasons.append(r)
    return {
        "status": BLOCKED if reasons else READY, "reasons": reasons, "run_mode": mode, "created_at": _now(),
        "class_names": names, "class_mapping_hash": crec["mapping_hash"], "class_mapping_production_approved": crec["production_approved"],
        "holdout_available": lineage.available, "caps": capinfo["caps"], "caps_test_only": capinfo["test_only"],
        "real": {"train": len(split["train"]), "val": len(split["val"]), "excluded": rp["excluded"],
                 "label_status": "AUTHORITATIVE_GROUND_TRUTH" if mode == PRODUCTION else POC_PSEUDO_LABEL},
        "synthetic": {"eligible": len(sp["items"]), "included_ids": caps_res["included"], "excluded": caps_res["excluded"],
                      "eligible_batches": sp["batches"], "rejected_batches": sp["rejected_batches"]},
        "per_class": caps_res["per_class"], "items": plan_items,
        "augmentation": {k: aug[k] for k in ("enabled", "label", "config", "config_sha256", "problems")},
        "online_augmentation": {k: online[k] for k in ("policy", "params", "problems")},
        "dataset_version": dataset_version(plan_items, crec["mapping_hash"], capinfo["caps"],
                                           aug["config_sha256"] if aug["enabled"] else None, online["params"]),
        "seed": rc.get("seed", 0), "val_fraction": rc.get("val_fraction", 0.2),
    }


# ----------------------------------------------------------------- dataset build and run record
def _assert_not_protected(cfg: Dict[str, Any], path: str) -> None:
    p = os.path.normcase(os.path.abspath(path))
    if p in protected_weights(cfg):
        raise RetrainError(f"refusing to write production weights: {path}")


def build_dataset(cfg: Dict[str, Any], plan: Dict[str, Any], run_dir: str) -> str:
    """Materialise a READY plan under <run_dir>/dataset; returns data.yaml. The hold-out is never part of it."""
    if plan["status"] != READY:
        raise RetrainError("plan is BLOCKED: " + ", ".join(plan["reasons"]))
    ds = os.path.join(run_dir, "dataset")
    for it in plan["items"]:
        for kind, src, sha in (("images", it["image"], it["image_sha256"]), ("labels", it["label"], it["label_sha256"])):
            if sha256_file(src) != sha:
                raise RetrainError(f"{src} changed since planning")
            ext = os.path.splitext(src)[1]
            dst = os.path.join(ds, kind, it["role"], f"{it['kind']}_{it['id']}{ext}")
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
    summary = _augment_training_copies(cfg, plan, ds)
    with open(os.path.join(ds, AUG_SUMMARY), "x", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
    y = os.path.join(ds, "data.yaml")
    with open(y, "x", encoding="utf-8", newline="\n") as f:
        f.write(f"# US-GAN-06 {plan['run_mode']} dataset {plan['dataset_version']} (validation = REAL split, never the hold-out)\n")
        f.write(f"path: {ds}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, n in enumerate(plan["class_names"]):
            f.write(f"  {i}: {n}\n")
    return y


def _augment_training_copies(cfg: Dict[str, Any], plan: Dict[str, Any], ds: str) -> Dict[str, Any]:
    """US-GAN-07 offline field augmentation of TRAINING copies only. Every hold-out source is rejected before anything is
    augmented; validation copies and all sources stay untouched. One exact log line per copy."""
    aug = plan.get("augmentation") or {"enabled": False}
    online = plan.get("online_augmentation") or {}
    base = {"enabled": bool(aug.get("enabled")), "label": aug.get("label"), "config": aug.get("config"),
            "config_sha256": aug.get("config_sha256"), "online": online, "log_file": None, "log_sha256": None,
            "copies_written": 0, "copies_skipped": 0, "counts_by_transform": {}, "dropped_boxes": 0, "roles_augmented": [],
            "sources_unchanged": True}
    if not base["enabled"]:
        return base
    conf = aug["config"]
    train = [it for it in plan["items"] if it["role"] == "train"]
    lineage = separation.load_holdout_lineage(cfg)
    held = [it["id"] for it in plan["items"] if lineage.contains(it["image_sha256"], it["image"])]
    if held:
        raise RetrainError(f"{HOLDOUT_SOURCE_REJECTED}: hold-out images can never be augmented or trained on: {held[:5]}")
    before = {it["id"]: sha256_file(it["image"]) for it in plan["items"]}
    log_p = os.path.join(ds, AUG_LOG)
    counts: Dict[str, int] = {}
    with open(log_p, "x", encoding="utf-8", newline="\n") as log:
        for it in train:
            for k in range(int(conf["copies_per_image"])):
                stem = f"aug{k}_{it['kind']}_{it['id']}"
                rec = fa.augment_copy(it["image"], it["label"], os.path.join(ds, "images", "train", stem + ".png"),
                                      os.path.join(ds, "labels", "train", stem + ".txt"), conf, source_id=it["id"],
                                      source_kind=it["kind"], source_sha256=it["image_sha256"], label_sha256=it["label_sha256"],
                                      role="train", copy_index=k, n_classes=len(plan["class_names"]))
                log.write(canonical(rec) + "\n")
                if rec["status"] == "WRITTEN":
                    base["copies_written"] += 1
                    for s in rec["transforms"]:
                        counts[s["transform"]] = counts.get(s["transform"], 0) + 1
                else:
                    base["copies_skipped"] += 1
                base["dropped_boxes"] += len(rec.get("dropped_boxes") or [])
    base["sources_unchanged"] = all(sha256_file(it["image"]) == s for it in plan["items"] for i, s in [(it["id"], before[it["id"]])])
    if not base["sources_unchanged"]:
        raise RetrainError("a source image changed during augmentation")
    base.update(log_file=AUG_LOG, log_sha256=sha256_file(log_p), counts_by_transform=counts, roles_augmented=["train"])
    return base


class Trainer(abc.ABC):
    name = "trainer"

    @abc.abstractmethod
    def train(self, data_yaml: str, base_weights: str, out_dir: str, hyperparameters: Dict[str, Any]) -> Dict[str, Any]:
        """Train and return {"weights_path": <new weights under out_dir>, ...}. Must not modify base_weights."""


class UltralyticsTrainer(Trainer):
    """Production adapter. ultralytics is imported only when train() is called; no downloads (local base weights only,
    plots off). NOT executed in this step."""
    name = "ultralytics"

    def train(self, data_yaml, base_weights, out_dir, hyperparameters):
        if not os.path.isfile(base_weights):
            raise RetrainError("base weights must be a local file (nothing is downloaded)")
        from ultralytics import YOLO  # lazy
        hp = dict(hyperparameters)
        model = YOLO(base_weights)
        res = model.train(data=data_yaml, project=out_dir, name="train", exist_ok=False, plots=False, **hp)
        w = os.path.join(out_dir, "train", "weights", "best.pt")
        return {"weights_path": w, "trainer_result": str(res)}


def run_training(cfg: Dict[str, Any], plan: Dict[str, Any], trainer: Trainer, run_id: Optional[str] = None,
                 now: Optional[str] = None) -> Dict[str, Any]:
    """Build the dataset, train into the run folder, write the immutable run.json (CANDIDATE_NOT_PROMOTED)."""
    if plan["status"] != READY:
        raise RetrainError("plan is BLOCKED: " + ", ".join(plan["reasons"]))
    rc = retrain_cfg(cfg)
    base = gc._abs(rc.get("base_weights") or "best_data_patch_v8s.pt")
    if not os.path.isfile(base):
        raise RetrainError("base weights not found locally")
    run_id = run_id or f"yr_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{plan['dataset_version'][3:11]}"
    rdir = os.path.join(runs_dir(cfg), run_id)
    if os.path.exists(rdir):
        raise RetrainError(f"run folder exists: {rdir}")
    protected = {p: sha256_file(p) for p in protected_weights(cfg) if os.path.isfile(p)}
    base_sha = sha256_file(base)
    started = now or _now()
    y = build_dataset(cfg, plan, rdir)
    with open(os.path.join(rdir, "dataset", AUG_SUMMARY), encoding="utf-8") as f:
        aug_summary = json.load(f)
    hp = dict(rc.get("hyperparameters") or {})
    online = dict((plan.get("online_augmentation") or {}).get("params") or ONLINE_AUGMENTATION_DISABLED)
    out = trainer.train(y, base, os.path.join(rdir, "trainer"), {**hp, **online})  # online augmentation passed explicitly
    w = out["weights_path"]
    _assert_not_protected(cfg, w)
    if not os.path.isfile(w) or not os.path.normcase(os.path.abspath(w)).startswith(os.path.normcase(os.path.abspath(rdir))):
        raise RetrainError("trainer did not produce weights inside the run folder")
    changed = [p for p, s in protected.items() if sha256_file(p) != s]
    if changed or sha256_file(base) != base_sha:
        raise RetrainError(f"production / base weights changed during training: {changed or [base]}")
    wsha = sha256_file(w)
    rec = {
        "schema": 1, "run_id": run_id, "run_mode": plan["run_mode"], "dataset_version": plan["dataset_version"],
        "class_mapping_hash": plan["class_mapping_hash"], "synthetic_caps": plan["caps"], "caps_test_only": plan["caps_test_only"],
        "actual_synthetic_shares": {k: v["actual_share"] for k, v in plan["per_class"].items()},
        "per_class_counts": plan["per_class"], "synthetic_included_ids": plan["synthetic"]["included_ids"],
        "synthetic_excluded": plan["synthetic"]["excluded"], "real_counts": {k: plan["real"][k] for k in ("train", "val")},
        "real_label_status": plan["real"]["label_status"], "hyperparameters": hp, "trainer": trainer.name,
        "augmentation": {"offline_field_augmentation": aug_summary,
                         "online_augmentation": {"policy": (plan.get("online_augmentation") or {}).get("policy"), "params": online},
                         "applied_to_roles": aug_summary["roles_augmented"], "validation_augmented": False,
                         "holdout_augmented": False},
        "base_weights": base, "base_weights_sha256": base_sha, "base_model_version": f"{os.path.basename(base)}@{base_sha[:12]}",
        "environment": {"python": platform.python_version(), "platform": platform.system()},
        "started_at": started, "completed_at": _now(), "resulting_model": os.path.relpath(w, rdir).replace("\\", "/"),
        "resulting_model_sha256": wsha, "candidate_model_version": f"candidate-{run_id}-{wsha[:12]}",
        "status": CANDIDATE_NOT_PROMOTED, "promotion": "NOT_PROMOTED (US-GAN-08 decides; production weights untouched)",
        "evaluation": "not run; production metrics require the verified real hold-out (gan/yolo_eval.py)",
        "poc_demo": plan["run_mode"] == POC_DEMO,
    }
    rec["record_hash"] = sha256_bytes(canonical(rec).encode())
    p = os.path.join(rdir, "run.json")
    with open(p, "x", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, indent=2)
    os.chmod(p, stat.S_IREAD)
    return dict(rec, path=p)
