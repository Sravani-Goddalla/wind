"""US-GAN-04: quality gate before synthetic images enter training.

Acceptance criteria
  1. FID and KID per class against REAL images; a batch above the configured threshold is rejected.
  2. A random sample (configurable size) is shown to a named SME for ACCEPT / REJECT; rejected images are excluded.
  3. Gate results (scores, reviewer, decision, date) are stored per batch.

Fail-closed rules
  * FID / KID mathematics live here (numpy only). Image features come from a FeatureExtractor. Production needs an
    explicitly configured, locally stored, hash-pinned extractor with licence / approval evidence and a registered
    implementation. Nothing is downloaded. Otherwise: FEATURE_EXTRACTOR_UNAVAILABLE.
  * A missing per-class threshold is BLOCKED / THRESHOLD_NOT_CONFIGURED, never PASS.
  * BLOCKED is never treated as PASS. Only a final PASSED gate result for the CURRENT batch manifest counts.
  * Results computed with a TEST_ONLY extractor or TEST_ONLY thresholds are marked test_only and are never accepted
    by the eligibility check (ACCEPT_TEST_ONLY_GATE_RESULTS stays False outside unit tests). Values from a fake
    extractor are NOT image-quality scores.
  * The real reference set uses only exported, human-decided ground truth (annotation_review export). Crop-review
    pilot candidates, model predictions, synthetic, PoC and crop-review data are never references.
  * Images are never deleted; SME-rejected images are listed in excluded_image_ids.

Layout (inside the governed batch folder; the locked batch manifest is never modified)
  <batch>/quality_gate/gate_result_<n>.json            write-once gate results; the latest valid one applies
  <batch>/quality_gate/sme_<package_id>/index.html     offline SME review page
  <batch>/quality_gate/sme_<package_id>/sample.json    the deterministic sample
  <batch>/quality_gate/sme_<package_id>/previews/      image + validated YOLO box (derived previews, not data)
  <batch>/quality_gate/sme_<package_id>/review.json    the imported, write-once SME decision record
"""
from __future__ import annotations

import abc
import glob
import hashlib
import html
import json
import math
import os
import random
import re
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

import gan_curation as gc

from . import separation, settings
from . import synthetic_labels as sl
from .models import GanError
from .provenance import canonical, sha256_bytes, sha256_file, write_bytes

GATE_DIR = "quality_gate"
SCHEMA = "US-GAN-04-v1"
# automated decision
PASS, REJECT, BLOCKED = "PASS", "REJECT", "BLOCKED"
# final decision
PASSED, REJECTED = "PASSED", "REJECTED"
FINAL_DECISIONS = (PASSED, REJECTED, BLOCKED)
# SME
ACCEPT, SME_REJECT = "ACCEPT", "REJECT"
SME_CHOICES = (ACCEPT, SME_REJECT)
SME_REVIEW_PENDING = "SME_REVIEW_PENDING"
SME_REVIEW_COMPLETE = "SME_REVIEW_COMPLETE"
# reasons
THRESHOLD_NOT_CONFIGURED = "THRESHOLD_NOT_CONFIGURED"
FEATURE_EXTRACTOR_UNAVAILABLE = "FEATURE_EXTRACTOR_UNAVAILABLE"
INSUFFICIENT_REAL_REFERENCE = "INSUFFICIENT_REAL_REFERENCE"
INSUFFICIENT_SYNTHETIC_SAMPLES = "INSUFFICIENT_SYNTHETIC_SAMPLES"
INVALID_LABELS = "INVALID_LABELS"
CLASS_MAPPING_UNRESOLVED = "CLASS_MAPPING_UNRESOLVED"
BATCH_NOT_GOVERNED = "BATCH_NOT_GOVERNED"
INPUT_UNAVAILABLE = "INPUT_UNAVAILABLE"
FID_ABOVE_THRESHOLD = "FID_ABOVE_THRESHOLD"
KID_ABOVE_THRESHOLD = "KID_ABOVE_THRESHOLD"
QUALITY_GATE_NOT_PASSED = "QUALITY_GATE_NOT_PASSED"
QUALITY_GATE_STALE = "QUALITY_GATE_STALE"
QUALITY_GATE_RECORD_INVALID = "QUALITY_GATE_RECORD_INVALID"
QUALITY_GATE_TEST_ONLY_RESULT = "QUALITY_GATE_TEST_ONLY_RESULT"
NO_ELIGIBLE_IMAGES_AFTER_SME_REVIEW = "NO_ELIGIBLE_IMAGES_AFTER_SME_REVIEW"
# US-GAN-04 defines no batch-level SME rejection rate; SME rejection is per image only. Recorded, never applied.
BATCH_REJECTION_RATE_POLICY = "NOT_CONFIGURED"
ACCEPT_TEST_ONLY_GATE_RESULTS = False  # unit tests may switch this on for one test via monkeypatch; never in production
REQUIRED_EXTRACTOR_FIELDS = ("implementation", "name", "version", "weights_path", "weights_sha256", "licence_status",
                             "approval_evidence")
# production feature-extractor implementations: key -> factory(weights_path, config) -> FeatureExtractor.
# EMPTY on purpose: no scoring model is installed, downloaded or approved.
EXTRACTOR_IMPLEMENTATIONS: Dict[str, Callable[[str, Dict[str, Any]], "FeatureExtractor"]] = {}
REQUIRED_RECORD_FIELDS = ("schema", "batch_id", "batch_manifest_sha256", "target_class", "per_class", "extractor", "sme",
                          "automated_decision", "sme_decision", "final_decision", "reasons", "excluded_image_ids",
                          "test_only", "created_at", "record_hash")


class QualityGateError(GanError):
    code = "QUALITY_GATE_ERROR"


class FeatureExtractorUnavailable(GanError):
    code = FEATURE_EXTRACTOR_UNAVAILABLE


class InsufficientSamples(GanError):
    code = "INSUFFICIENT_SAMPLES"


def _now(now: Optional[datetime] = None) -> str:
    return (now or datetime.now(timezone.utc)).isoformat(timespec="seconds")


# ================================================================= FID
def _check_features(f: Any, what: str, min_rows: int = 2) -> np.ndarray:
    a = np.asarray(f, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] < 1:
        raise QualityGateError(f"{what}: features must be a 2-D matrix (samples x dims)", "INVALID_FEATURES")
    if a.shape[0] < min_rows:
        raise InsufficientSamples(f"{what}: {a.shape[0]} samples; at least {min_rows} are required")
    if not np.all(np.isfinite(a)):
        raise QualityGateError(f"{what}: features contain NaN or infinity", "INVALID_FEATURES")
    return a


def feature_stats(features: Any, what: str = "features") -> Tuple[np.ndarray, np.ndarray]:
    a = _check_features(features, what)
    mu = a.mean(axis=0)
    sigma = np.atleast_2d(np.cov(a, rowvar=False))
    return mu, (sigma + sigma.T) / 2


def _psd_sqrt(m: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eigh((m + m.T) / 2)
    return (v * np.sqrt(np.clip(w, 0.0, None))) @ v.T


def _trace_sqrt_product(s1: np.ndarray, s2: np.ndarray) -> float:
    """tr(sqrt(s1 s2)) computed as tr(sqrt(A s2 A)) with A = sqrt(s1): the inner matrix is symmetric PSD, so this is
    stable for singular covariances (no complex values, no failing sqrtm)."""
    a = _psd_sqrt(s1)
    w = np.linalg.eigvalsh((a @ s2 @ a + (a @ s2 @ a).T) / 2)
    return float(np.sum(np.sqrt(np.clip(w, 0.0, None))))


def frechet_distance_from_stats(mu1, sigma1, mu2, sigma2) -> float:
    mu1, mu2 = np.atleast_1d(np.asarray(mu1, np.float64)), np.atleast_1d(np.asarray(mu2, np.float64))
    s1, s2 = np.atleast_2d(np.asarray(sigma1, np.float64)), np.atleast_2d(np.asarray(sigma2, np.float64))
    if mu1.shape != mu2.shape or s1.shape != s2.shape or s1.shape != (mu1.size, mu1.size):
        raise QualityGateError("mean / covariance shapes do not match", "INVALID_FEATURES")
    for x in (mu1, mu2, s1, s2):
        if not np.all(np.isfinite(x)):
            raise QualityGateError("statistics contain NaN or infinity", "INVALID_FEATURES")
    s1, s2 = (s1 + s1.T) / 2, (s2 + s2.T) / 2
    tr_cov = (_trace_sqrt_product(s1, s2) + _trace_sqrt_product(s2, s1)) / 2  # averaged: exactly symmetric
    diff = mu1 - mu2
    fid = float(diff @ diff + np.trace(s1) + np.trace(s2) - 2.0 * tr_cov)
    if not math.isfinite(fid):
        raise QualityGateError("FID is not finite", "INVALID_FEATURES")
    scale = max(1.0, float(np.trace(s1) + np.trace(s2)))
    if fid < 0:
        if fid < -1e-6 * scale:
            raise QualityGateError(f"FID numerically invalid ({fid})", "INVALID_FEATURES")
        fid = 0.0
    return fid


def frechet_distance(features_a: Any, features_b: Any) -> float:
    a, b = _check_features(features_a, "set A"), _check_features(features_b, "set B")
    if a.shape[1] != b.shape[1]:
        raise QualityGateError("feature dimensions differ", "INVALID_FEATURES")
    return frechet_distance_from_stats(*feature_stats(a, "set A"), *feature_stats(b, "set B"))


# ================================================================= KID
def kid_config(subsets: Any, subset_size: Any, seed: Any) -> Dict[str, int]:
    for name, v, lo in (("subsets", subsets, 1), ("subset_size", subset_size, 2)):
        if not isinstance(v, int) or isinstance(v, bool) or v < lo:
            raise QualityGateError(f"KID {name} must be an integer >= {lo}", "INVALID_KID_CONFIG")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise QualityGateError("KID seed must be a non-negative integer", "INVALID_KID_CONFIG")
    return {"subsets": subsets, "subset_size": subset_size, "seed": seed, "kernel": "polynomial", "degree": 3,
            "gamma": "1/dims", "coef0": 1, "estimator": "unbiased MMD^2"}


def _poly(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return (x @ y.T / x.shape[1] + 1.0) ** 3


def kernel_inception_distance(features_real: Any, features_syn: Any, *, subsets: int, subset_size: int, seed: int
                              ) -> Dict[str, Any]:
    """Unbiased MMD^2 with k(x, y) = (x.y / d + 1)^3 over `subsets` random subsets of exactly `subset_size` samples
    (drawn without replacement, numpy Generator seeded by `seed`). The subset size is never shrunk."""
    conf = kid_config(subsets, subset_size, seed)
    r, s = _check_features(features_real, "real"), _check_features(features_syn, "synthetic")
    if r.shape[1] != s.shape[1]:
        raise QualityGateError("feature dimensions differ", "INVALID_FEATURES")
    if r.shape[0] < subset_size or s.shape[0] < subset_size:
        raise InsufficientSamples(f"KID subset_size {subset_size} needs at least that many samples in each set "
                                  f"(real {r.shape[0]}, synthetic {s.shape[0]})")
    rng = np.random.default_rng(seed)
    m = subset_size
    vals = []
    for _ in range(subsets):
        x = r[rng.choice(r.shape[0], m, replace=False)]
        y = s[rng.choice(s.shape[0], m, replace=False)]
        kxx, kyy, kxy = _poly(x, x), _poly(y, y), _poly(x, y)
        mmd = ((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1))
               - 2.0 * kxy.mean())
        vals.append(float(mmd))
    if not all(math.isfinite(v) for v in vals):
        raise QualityGateError("KID is not finite", "INVALID_FEATURES")
    return {"kid": float(np.mean(vals)), "kid_std": float(np.std(vals)), "config": conf,
            "real_count": int(r.shape[0]), "synthetic_count": int(s.shape[0])}


# ================================================================= feature extractor
class FeatureExtractor(abc.ABC):
    name: str
    version: str
    weights_sha256: Optional[str]
    licence_status: str
    approval_evidence: Optional[str]
    test_only: bool = False

    def identity(self) -> Dict[str, Any]:
        return {"name": self.name, "version": self.version, "weights_sha256": self.weights_sha256,
                "licence_status": self.licence_status, "approval_evidence": self.approval_evidence,
                "test_only": bool(self.test_only), "available": True, "problems": []}

    @abc.abstractmethod
    def extract(self, images: Sequence[np.ndarray]) -> np.ndarray:
        """Return an (n_images x dims) float matrix. Must not modify the images."""


def extractor_config_problems(fx: Dict[str, Any]) -> List[str]:
    p = [f"feature_extractor.{f} is not configured" for f in REQUIRED_EXTRACTOR_FIELDS if fx.get(f) in (None, "")]
    if p:
        return p
    if fx["implementation"] not in EXTRACTOR_IMPLEMENTATIONS:
        p.append(f"no registered extractor implementation {fx['implementation']!r} (none is installed or approved)")
    path = gc._abs(str(fx["weights_path"]))
    if not os.path.isfile(path):
        p.append("weights file not found locally (nothing is downloaded)")
    elif sha256_file(path) != str(fx["weights_sha256"]).lower():
        p.append("weights sha256 does not match the configured value")
    if str(fx["licence_status"]) != "APPROVED":
        p.append("licence / approval status is not APPROVED")
    if str(fx["approval_evidence"]).strip() in ("", sl.SYNTHETIC_TEST_EVIDENCE):
        p.append("approval evidence missing or synthetic")
    return p


def resolve_feature_extractor(cfg: Dict[str, Any], extractor: Optional[FeatureExtractor] = None
                              ) -> Tuple[Optional[FeatureExtractor], Dict[str, Any]]:
    """An explicitly passed extractor (tests) or the configured production extractor. Never downloads."""
    if extractor is not None:
        return extractor, extractor.identity()
    fx = dict(gate_cfg(cfg).get("feature_extractor") or {})
    ident = {k: fx.get(k) for k in ("name", "version", "weights_sha256")}
    ident.update(licence_status=fx.get("licence_status"), approval_evidence=fx.get("approval_evidence"), test_only=False)
    problems = extractor_config_problems(fx)
    if problems:
        return None, dict(ident, available=False, problems=problems)
    try:
        ex = EXTRACTOR_IMPLEMENTATIONS[fx["implementation"]](gc._abs(str(fx["weights_path"])), fx)
    except Exception as e:  # noqa: BLE001 - recorded, fail closed
        return None, dict(ident, available=False, problems=[f"extractor failed to load: {type(e).__name__}: {e}"])
    return ex, dict(ex.identity(), test_only=False)


# ================================================================= configuration
def gate_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return dict(settings.sg(cfg).get("quality_gate") or {})


def class_thresholds(cfg: Dict[str, Any], class_name: str) -> Tuple[Optional[float], Optional[float], bool]:
    th = gate_cfg(cfg).get("thresholds") or {}
    test_only = bool(th.get("TEST_ONLY"))
    c = th.get(class_name) or {}

    def num(v):
        return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v >= 0 else None
    return num(c.get("fid_max")), num(c.get("kid_max")), test_only


def _min_count(cfg: Dict[str, Any], key: str, kid: Dict[str, int]) -> int:
    v = gate_cfg(cfg).get(key)
    configured = int(v) if isinstance(v, int) and not isinstance(v, bool) and v > 0 else 0
    return max(2, kid["subset_size"], configured)


def _kid_settings(cfg: Dict[str, Any]) -> Dict[str, Any]:
    k = gate_cfg(cfg).get("kid") or {}
    return {"subsets": k.get("subsets"), "subset_size": k.get("subset_size"), "seed": k.get("seed")}


# ================================================================= real reference
def _decode(path: str) -> Optional[np.ndarray]:
    with open(path, "rb") as f:
        return cv2.imdecode(np.frombuffer(f.read(), np.uint8), cv2.IMREAD_COLOR)


def _crop_around(img: np.ndarray, cx: float, cy: float, size: int) -> Optional[np.ndarray]:
    h, w = img.shape[:2]
    if h < size or w < size:
        return None
    x0 = int(np.clip(round(cx - size / 2), 0, w - size))
    y0 = int(np.clip(round(cy - size / 2), 0, h - size))
    return img[y0:y0 + size, x0:x0 + size].copy()


def build_real_reference(cfg: Dict[str, Any], class_name: str, crop_size: int, class_names: Sequence[str],
                         load_pixels: bool = True) -> Dict[str, Any]:
    """Authoritative real reference crops for one defect class. READ-ONLY.

    Source: the human-decided ground-truth export (gan_data/ground_truth/export_manifest.json + labels/ + images/).
    Only 'approved' / 'corrected' images with boxes of the class; label and image hashes must match the export; the
    image must be real; hold-out images, predicted labels and (when configured) low-quality frames are excluded."""
    gt = settings.ground_truth_dir(cfg)
    out: Dict[str, Any] = {"class": class_name, "ground_truth_dir": gt, "items": [], "crops": [], "excluded": {},
                           "status": "OK", "reasons": [], "reference_set_sha256": None}

    def excl(reason):
        out["excluded"][reason] = out["excluded"].get(reason, 0) + 1
    man_p = os.path.join(gt, "export_manifest.json")
    if not os.path.isfile(man_p):
        out.update(status=INSUFFICIENT_REAL_REFERENCE, reasons=[INSUFFICIENT_REAL_REFERENCE],
                   note="no ground-truth export exists (no authoritative real annotations)")
        return out
    with open(man_p, encoding="utf-8") as f:
        man = json.load(f)
    names = list(man.get("class_names") or [])
    if names != list(class_names) or class_name not in names:
        out.update(status=CLASS_MAPPING_UNRESOLVED, reasons=[CLASS_MAPPING_UNRESOLVED],
                   note="ground-truth export class names differ from the batch class mapping")
        return out
    cid = names.index(class_name)
    lineage = separation.load_holdout_lineage(cfg)
    qcfg = cfg.get("quality") or {}
    exclude_lq = bool(gate_cfg(cfg).get("exclude_low_quality_references", True))
    for iid, meta in sorted((man.get("files") or {}).items()):
        if meta.get("decision") not in ("approved", "corrected") or not meta.get("boxes"):
            excl("not_human_decided_with_boxes")
            continue
        lp, ip = os.path.join(gt, "labels", meta["label"]), os.path.join(gt, "images", meta["image"])
        if gc.is_predicted_label_path(lp):
            excl("predicted_label")
            continue
        if gc.classify_data_path(ip) or gc.classify_data_path(lp):
            excl("not_real_data")
            continue
        if not os.path.isfile(lp) or sha256_file(lp) != meta.get("label_sha256"):
            excl("label_missing_or_changed")
            continue
        if not os.path.isfile(ip) or sha256_file(ip) != meta.get("image_sha256"):
            excl("image_missing_or_changed")
            continue
        if lineage.contains(meta.get("image_sha256"), ip):
            excl("locked_holdout_image")
            continue
        boxes, invalid = gc.read_yolo_labels(lp)
        if invalid:
            excl("invalid_label_file")
            continue
        mine = [b for b in boxes if int(b[0]) == cid]
        if not mine:
            excl("no_box_of_class")
            continue
        img = _decode(ip)
        if img is None:
            excl("unreadable_image")
            continue
        if exclude_lq and gc.quality_flags(gc.compute_quality(img, qcfg.get("analysis_width", 1920)), qcfg):
            excl("low_quality")
            continue
        h, w = img.shape[:2]
        for b in mine:
            _, cx, cy, bw, bh = b[:5]
            crop = _crop_around(img, cx * w, cy * h, crop_size)
            if crop is None:
                excl("image_smaller_than_crop")
                continue
            out["items"].append({"image_id": iid, "image_sha256": meta["image_sha256"],
                                 "box": [round(float(v), 6) for v in (cx, cy, bw, bh)]})
            if load_pixels:
                out["crops"].append(crop)
    out["reference_set_sha256"] = sha256_bytes(canonical(out["items"]).encode()) if out["items"] else None
    out["holdout_status"] = "HOLDOUT_AVAILABLE" if lineage.available else "HOLDOUT_NOT_AVAILABLE"
    return out


# ================================================================= synthetic input
def synthetic_inputs(batch_dir: str) -> Dict[str, Any]:
    """Synthetic images that pass US-GAN-03 label validation (LABELED with a localized label). READ-ONLY."""
    rep = sl.batch_label_report(batch_dir)
    valid = [i for i in rep["images"] if i["status"] == sl.LabelStatus.LABELED.value
             and i["label_source"] != sl.LabelSource.NONE.value]
    reasons = []
    if any(i["status"] == sl.LabelStatus.INVALID.value for i in rep["images"]) or rep["manifest_file_problems"] \
            or rep["stray_label_files"]:
        reasons.append(INVALID_LABELS)
    if any(i["label_source"] == sl.LabelSource.NONE.value for i in rep["images"]):
        reasons.append(sl.LABEL_SOURCE_NONE)
    return {"valid_ids": [i["synthetic_id"] for i in valid], "report": rep, "reasons": reasons}


def _meta(batch_dir: str, sid: str) -> Dict[str, Any]:
    with open(os.path.join(batch_dir, "meta", sid + ".json"), encoding="utf-8") as f:
        return json.load(f)


# ================================================================= automated part
def _manifest(batch_dir: str) -> Tuple[Dict[str, Any], str]:
    p = os.path.join(batch_dir, separation.MANIFEST)
    with open(p, encoding="utf-8") as f:
        return json.load(f), sha256_file(p)


def evaluate_automated(cfg: Dict[str, Any], batch_dir: str, extractor: Optional[FeatureExtractor] = None
                       ) -> Dict[str, Any]:
    """FID + KID for the batch's class against real references. READ-ONLY. Collects EVERY blocking reason; features
    are only computed when every input is present."""
    reasons: List[str] = []
    kind = separation.classify_batch(batch_dir)
    out: Dict[str, Any] = {"batch_kind": kind, "per_class": {}, "extractor": None, "kid_config": None,
                           "reference": None, "synthetic_ids": [], "decision": BLOCKED, "reasons": reasons,
                           "test_only": False}
    if kind != "v2":
        reasons.append(BATCH_NOT_GOVERNED)
        if kind == separation.POC_KIND:
            reasons += [sl.LABEL_SOURCE_NONE]
        return out
    man, msha = _manifest(batch_dir)
    out.update(batch_id=man.get("batch_id"), batch_manifest_sha256=msha, target_class=man.get("target_class"))
    target, names = man.get("target_class"), list(man.get("class_names") or [])
    crec = sl.class_mapping_record(settings.class_mapping_path(cfg))
    if not target or not crec["exists"] or target not in (crec["names"] or []) or crec["names"] != names:
        reasons.append(CLASS_MAPPING_UNRESOLVED)
    syn = synthetic_inputs(batch_dir)
    reasons += [r for r in syn["reasons"] if r not in reasons]
    out["synthetic_ids"] = syn["valid_ids"]
    fid_t, kid_t, th_test = class_thresholds(cfg, target or "")
    if fid_t is None or kid_t is None:
        reasons.append(THRESHOLD_NOT_CONFIGURED)
    ex, ident = resolve_feature_extractor(cfg, extractor)
    out["extractor"] = ident
    if ex is None:
        reasons.append(FEATURE_EXTRACTOR_UNAVAILABLE)
    kset = _kid_settings(cfg)
    try:
        kconf = kid_config(kset["subsets"], kset["subset_size"], kset["seed"])
        out["kid_config"] = kconf
    except QualityGateError:
        kconf = None
        reasons.append(INPUT_UNAVAILABLE)
    crop = int((man.get("parameters") or {}).get("crop_size") or 0)
    min_real = _min_count(cfg, "min_real_references", kconf) if kconf else 2
    min_syn = _min_count(cfg, "min_synthetic_samples", kconf) if kconf else 2
    ref = build_real_reference(cfg, target or "", crop, names, load_pixels=False) if crop and target else None
    if ref is None:
        reasons.append(INPUT_UNAVAILABLE)
    else:
        out["reference"] = {k: ref[k] for k in ("status", "excluded", "reference_set_sha256", "ground_truth_dir")}
        if ref["status"] == CLASS_MAPPING_UNRESOLVED and CLASS_MAPPING_UNRESOLVED not in reasons:
            reasons.append(CLASS_MAPPING_UNRESOLVED)
        if len(ref["items"]) < min_real and INSUFFICIENT_REAL_REFERENCE not in reasons:
            reasons.append(INSUFFICIENT_REAL_REFERENCE)
    if len(syn["valid_ids"]) < min_syn:
        reasons.append(INSUFFICIENT_SYNTHETIC_SAMPLES)
    out["test_only"] = bool(th_test or (ex is not None and ex.test_only))
    out["per_class"][target or "?"] = {
        "real_reference_count": len(ref["items"]) if ref else 0, "synthetic_count": len(syn["valid_ids"]),
        "min_real_references": min_real, "min_synthetic_samples": min_syn,
        "fid": None, "kid": None, "kid_std": None, "fid_threshold": fid_t, "kid_threshold": kid_t,
        "thresholds_test_only": th_test, "decision": BLOCKED}
    if reasons:
        return out
    ref = build_real_reference(cfg, target, crop, names, load_pixels=True)
    syn_imgs = []
    for sid in syn["valid_ids"]:
        m = _meta(batch_dir, sid)
        img = _decode(os.path.join(batch_dir, m["image_file"]))
        if img is None or sha256_file(os.path.join(batch_dir, m["image_file"])) != m["image_sha256"]:
            reasons.append(INVALID_LABELS)
            return out
        syn_imgs.append(img)
    try:
        fr, fs = ex.extract(ref["crops"]), ex.extract(syn_imgs)
        fid = frechet_distance(fr, fs)
        kid = kernel_inception_distance(fr, fs, **{k: kconf[k] for k in ("subsets", "subset_size", "seed")})
    except InsufficientSamples:
        reasons.append(INSUFFICIENT_SYNTHETIC_SAMPLES if len(syn_imgs) < len(ref["crops"]) else INSUFFICIENT_REAL_REFERENCE)
        return out
    except QualityGateError:
        reasons.append(INPUT_UNAVAILABLE)
        return out
    pc = out["per_class"][target]
    pc.update(fid=fid, kid=kid["kid"], kid_std=kid["kid_std"])
    rej = []
    if fid > fid_t:
        rej.append(FID_ABOVE_THRESHOLD)
    if kid["kid"] > kid_t:
        rej.append(KID_ABOVE_THRESHOLD)
    pc["decision"] = REJECT if rej else PASS
    out["decision"] = pc["decision"]
    out["reasons"] = rej
    return out


# ================================================================= SME sample
def _sme_dirs(batch_dir: str) -> List[str]:
    return sorted(glob.glob(os.path.join(batch_dir, GATE_DIR, "sme_*")))


def deterministic_sample(ids: Sequence[str], size: int, seed: int, anchor: str) -> List[str]:
    if not isinstance(size, int) or isinstance(size, bool) or size < 1:
        raise QualityGateError("sample size must be an integer >= 1", "INVALID_SAMPLE")
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise QualityGateError("seed must be a non-negative integer", "INVALID_SAMPLE")
    pool = sorted(set(ids))
    if size > len(pool):
        raise InsufficientSamples(f"sample size {size} exceeds the {len(pool)} validated synthetic images")
    rng = random.Random(int(hashlib.sha256(f"{anchor}|{seed}".encode()).hexdigest()[:16], 16))
    return rng.sample(pool, size)


def _require_governed(batch_dir: str) -> Tuple[Dict[str, Any], str]:
    if separation.classify_batch(batch_dir) != "v2":
        raise QualityGateError("the quality gate only runs on governed (v2) synthetic batches; PoC and legacy data are "
                               "never written to", BATCH_NOT_GOVERNED)
    return _manifest(batch_dir)


def _preview(img: np.ndarray, label_text: str) -> np.ndarray:
    out = img.copy()
    h, w = out.shape[:2]
    for line in label_text.splitlines():
        _, cx, cy, bw, bh = line.split()
        cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
        cv2.rectangle(out, (int(round(cx - bw / 2)), int(round(cy - bh / 2))), (int(round(cx + bw / 2)), int(round(cy + bh / 2))),
                      (0, 255, 255), max(1, w // 400))
    return out


def build_sme_package(cfg: Dict[str, Any], batch_dir: str, sample_size: int, seed: int,
                      now: Optional[datetime] = None) -> Dict[str, Any]:
    """Deterministic random sample of VALIDATED synthetic images, rendered as an offline ACCEPT / REJECT page."""
    man, msha = _require_governed(batch_dir)
    syn = synthetic_inputs(batch_dir)
    if INVALID_LABELS in syn["reasons"]:
        raise QualityGateError("batch has invalid labels; no SME sample is built", INVALID_LABELS)
    sample = deterministic_sample(syn["valid_ids"], sample_size, seed, f"{man['batch_id']}|{msha}")
    pid = hashlib.sha256(canonical({"batch": man["batch_id"], "manifest": msha, "seed": seed, "size": sample_size,
                                    "sample": sample}).encode()).hexdigest()[:12]
    pdir = os.path.join(batch_dir, GATE_DIR, f"sme_{pid}")
    if os.path.exists(pdir):
        raise QualityGateError(f"SME package already exists: {pdir}", "SME_PACKAGE_EXISTS")
    separation.assert_inside_synthetic_root(cfg, pdir)
    names = list(man.get("class_names") or [])
    cards = []
    for sid in sample:
        m = _meta(batch_dir, sid)
        text = open(os.path.join(batch_dir, m["label_file"]), encoding="utf-8").read()
        sl.validate_yolo_text(text, n_classes=len(names), expected_class_id=m["class_id"])
        prev = _preview(_decode(os.path.join(batch_dir, m["image_file"])), text)
        ok, buf = cv2.imencode(".png", prev)
        write_bytes(os.path.join(pdir, "previews", sid + ".png"), buf.tobytes(), lock=True)
        e = html.escape(sid)
        cards.append(
            f"<div class='card'><img src='previews/{e}.png' alt='{e}'><p>{e}<br>defect class: <b>{html.escape(m['target_class'])}</b>"
            f" (box = validated generation-mask label)</p>"
            + "".join(f"<label><input type='radio' name='d_{e}' value='{c}'> {c}</label> " for c in SME_CHOICES)
            + f"<br><textarea id='n_{e}' placeholder='note (optional)'></textarea></div>")
    ids_js = json.dumps(sample)
    page = (
        "<!doctype html><html><head><meta charset='utf-8'><title>Synthetic quality gate SME review</title><style>"
        "body{font-family:sans-serif;margin:16px}.card{display:inline-block;width:46%;vertical-align:top;border:1px solid #ccc;"
        "margin:4px;padding:6px}img{max-width:100%}</style></head><body>"
        f"<h2>SYNTHETIC images: quality gate SME review (package {pid})</h2>"
        "<p>These images are SYNTHETIC. For each one choose ACCEPT (realistic enough to train on) or REJECT. Nothing is "
        "pre-selected and every image needs a decision. Rejected images are excluded from training.</p>"
        "<p>Your full name: <input id='reviewer' size='40'></p>" + "".join(cards) +
        "<p><button onclick='dl()'>Download decisions (JSON)</button> <span id='msg'></span></p><script>"
        f"const IDS={ids_js};const PKG='{pid}';const BATCH={json.dumps(man['batch_id'])};"
        "function dl(){const r=document.getElementById('reviewer').value.trim();const d=[];for(const i of IDS){"
        "const c=document.querySelector(`input[name='d_${i}']:checked`);if(!c){document.getElementById('msg').textContent="
        "'Every image needs a decision.';return;}d.push({synthetic_id:i,decision:c.value,notes:document.getElementById('n_'+i).value});}"
        "if(!r){document.getElementById('msg').textContent='Enter your name.';return;}"
        "const o={package_id:PKG,batch_id:BATCH,reviewer:r,decided_at:new Date().toISOString(),decisions:d};"
        "const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,2)],{type:'application/json'}));"
        "a.download='sme_decisions_'+PKG+'.json';a.click();}</script></body></html>")
    write_bytes(os.path.join(pdir, "index.html"), page.encode("utf-8"), lock=True)
    rec = {"schema": SCHEMA, "package_id": pid, "batch_id": man["batch_id"], "batch_manifest_sha256": msha,
           "sample_size": sample_size, "seed": seed, "sampled_image_ids": sample, "allowed_decisions": list(SME_CHOICES),
           "preselected_decisions": 0, "created_at": _now(now)}
    write_bytes(os.path.join(pdir, "sample.json"), json.dumps(rec, indent=2).encode("utf-8"), lock=True)
    return dict(rec, package_dir=pdir)


def _check_sme_reviewer(name: Any) -> str:
    r = str(name or "").strip()
    if len(r) < 2 or not re.search(r"[A-Za-z]", r) or r.lower() in sl.RESERVED_REVIEWERS:
        raise QualityGateError("a named, real SME reviewer is required (not empty / model / auto / system ...)",
                               "INVALID_REVIEWER")
    return r


def import_sme_decisions(cfg: Dict[str, Any], batch_dir: str, decisions_path: str, extractor: Optional[FeatureExtractor] = None,
                         now: Optional[datetime] = None) -> Dict[str, Any]:
    """Validate a downloaded decisions file, write the write-once review record, then write a new gate result."""
    man, msha = _require_governed(batch_dir)
    with open(decisions_path, "rb") as f:
        raw = f.read()
    try:
        d = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise QualityGateError("decisions file is not valid JSON", "INVALID_DECISIONS")
    if not isinstance(d, dict):
        raise QualityGateError("decisions file must be a JSON object", "INVALID_DECISIONS")
    pdir = os.path.join(batch_dir, GATE_DIR, f"sme_{d.get('package_id')}")
    if not re.fullmatch(r"[0-9a-f]{12}", str(d.get("package_id"))) or not os.path.isfile(os.path.join(pdir, "sample.json")):
        raise QualityGateError("unknown SME package for this batch", "INVALID_DECISIONS")
    with open(os.path.join(pdir, "sample.json"), encoding="utf-8") as f:
        pkg = json.load(f)
    if d.get("batch_id") != man["batch_id"] or pkg["batch_id"] != man["batch_id"]:
        raise QualityGateError("decisions are for another batch", "INVALID_DECISIONS")
    if pkg["batch_manifest_sha256"] != msha:
        raise QualityGateError("the batch manifest changed after the SME sample was drawn", QUALITY_GATE_STALE)
    reviewer = _check_sme_reviewer(d.get("reviewer"))
    rows = d.get("decisions")
    if not isinstance(rows, list):
        raise QualityGateError("decisions must be a list", "INVALID_DECISIONS")
    seen: Dict[str, str] = {}
    notes: Dict[str, str] = {}
    for r in rows:
        sid, dec = (r or {}).get("synthetic_id"), (r or {}).get("decision")
        if sid in seen:
            raise QualityGateError(f"duplicate decision for {sid}", "INVALID_DECISIONS")
        if dec not in SME_CHOICES:
            raise QualityGateError(f"decision must be ACCEPT or REJECT, got {dec!r}", "INVALID_DECISIONS")
        seen[sid] = dec
        notes[sid] = str((r or {}).get("notes") or "")
    sampled = set(pkg["sampled_image_ids"])
    if set(seen) - sampled:
        raise QualityGateError("decisions contain images that are not in the sample", "INVALID_DECISIONS")
    if sampled - set(seen):
        raise QualityGateError(f"incomplete review: {len(sampled - set(seen))} sampled images have no decision",
                               "INCOMPLETE_REVIEW")
    review_p = os.path.join(pdir, "review.json")
    if os.path.exists(review_p):
        raise QualityGateError("this SME package was already reviewed (write-once)", "SME_REVIEW_EXISTS")
    rec = {"schema": SCHEMA, "package_id": pkg["package_id"], "batch_id": man["batch_id"], "batch_manifest_sha256": msha,
           "sample_size": pkg["sample_size"], "seed": pkg["seed"], "reviewer": reviewer,
           "decisions_file_sha256": sha256_bytes(raw), "decided_at": d.get("decided_at"),
           "accepted_image_ids": sorted(s for s, v in seen.items() if v == ACCEPT),
           "rejected_image_ids": sorted(s for s, v in seen.items() if v == SME_REJECT),
           "notes": notes, "reviewed_at": _now(now)}
    rec["record_hash"] = sha256_bytes(canonical(rec).encode())
    _write_once(review_p, rec)
    return run_gate(cfg, batch_dir, extractor=extractor, now=now)


def _write_once(path: str, obj: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "x", encoding="utf-8", newline="\n") as f:  # 'x' = fails if the file already exists
        json.dump(obj, f, indent=2)
    os.chmod(path, 0o444)


def _valid_hashed(obj: Any) -> bool:
    if not isinstance(obj, dict) or not isinstance(obj.get("record_hash"), str):
        return False
    body = {k: v for k, v in obj.items() if k != "record_hash"}
    return sha256_bytes(canonical(body).encode()) == obj["record_hash"]


def sme_reviews(batch_dir: str) -> List[Dict[str, Any]]:
    out = []
    for pdir in _sme_dirs(batch_dir):
        p = os.path.join(pdir, "review.json")
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                r = json.load(f)
            r["_valid"] = _valid_hashed(r)
            out.append(r)
    return out


# ================================================================= gate result
def _result_paths(batch_dir: str) -> List[Tuple[int, str]]:
    out = []
    for p in glob.glob(os.path.join(batch_dir, GATE_DIR, "gate_result_*.json")):
        m = re.fullmatch(r"gate_result_(\d+)\.json", os.path.basename(p))
        if m:
            out.append((int(m.group(1)), p))
    return sorted(out)


def run_gate(cfg: Dict[str, Any], batch_dir: str, extractor: Optional[FeatureExtractor] = None,
             now: Optional[datetime] = None) -> Dict[str, Any]:
    """Compute the automated part, combine it with the latest valid SME review for the CURRENT manifest, and write a new
    write-once gate_result_<n>.json. BLOCKED is a recorded result, never a PASS."""
    man, msha = _require_governed(batch_dir)
    auto = evaluate_automated(cfg, batch_dir, extractor)
    reviews = [r for r in sme_reviews(batch_dir) if r["_valid"] and r["batch_manifest_sha256"] == msha]
    sme = max(reviews, key=lambda r: (r["reviewed_at"], r["package_id"])) if reviews else None
    excluded = sorted({s for r in sme_reviews(batch_dir) if r["_valid"] for s in r["rejected_image_ids"]})
    reasons = list(auto["reasons"])
    if auto["decision"] == BLOCKED:
        final = BLOCKED
    elif auto["decision"] == REJECT:
        final = REJECTED
    elif sme is None:
        final, reasons = BLOCKED, reasons + [SME_REVIEW_PENDING]
    elif not [s for s in auto["synthetic_ids"] if s not in excluded]:
        # safety rule: an automated PASS cannot make a batch usable when SME exclusions leave no image to train on
        final, reasons = BLOCKED, reasons + [NO_ELIGIBLE_IMAGES_AFTER_SME_REVIEW]
    else:
        final = PASSED
    remaining = [s for s in auto["synthetic_ids"] if s not in excluded]
    target = man.get("target_class")
    rec = {
        "schema": SCHEMA, "batch_id": man["batch_id"], "batch_manifest_sha256": msha, "target_class": target,
        "per_class": {c: {k: v[k] for k in ("real_reference_count", "synthetic_count", "fid", "kid", "kid_std",
                                            "fid_threshold", "kid_threshold", "thresholds_test_only",
                                            "min_real_references", "min_synthetic_samples", "decision")}
                      for c, v in auto["per_class"].items()},
        "kid_config": auto["kid_config"], "reference": auto["reference"],
        "extractor": {k: (auto["extractor"] or {}).get(k) for k in ("name", "version", "weights_sha256", "licence_status",
                                                                    "approval_evidence", "test_only", "available", "problems")},
        "sme": ({k: sme[k] for k in ("package_id", "sample_size", "seed", "reviewer", "decisions_file_sha256",
                                     "accepted_image_ids", "rejected_image_ids", "reviewed_at", "record_hash")}
                if sme else {"package_id": None, "sample_size": None, "seed": None, "reviewer": None,
                             "decisions_file_sha256": None, "accepted_image_ids": [], "rejected_image_ids": [],
                             "reviewed_at": None, "record_hash": None}),
        "automated_decision": auto["decision"], "sme_decision": SME_REVIEW_COMPLETE if sme else SME_REVIEW_PENDING,
        "final_decision": final, "reasons": reasons, "excluded_image_ids": excluded,
        "remaining_eligible_image_ids": remaining,
        "batch_rejection_rate_policy": BATCH_REJECTION_RATE_POLICY,
        "scored_synthetic_ids": auto["synthetic_ids"], "test_only": bool(auto["test_only"]),
        "note": ("TEST_ONLY: computed with a test extractor and/or test thresholds; NOT an image-quality score"
                 if auto["test_only"] else None),
        "created_at": _now(now),
    }
    rec["record_hash"] = sha256_bytes(canonical(rec).encode())
    n = (_result_paths(batch_dir)[-1][0] if _result_paths(batch_dir) else 0) + 1
    path = os.path.join(batch_dir, GATE_DIR, f"gate_result_{n}.json")
    separation.assert_inside_synthetic_root(cfg, path)
    _write_once(path, rec)
    return dict(rec, path=path)


def validate_gate_record(rec: Any, batch_id: Optional[str] = None) -> List[str]:
    p = []
    if not isinstance(rec, dict):
        return ["record is not an object"]
    p += [f"missing {f}" for f in REQUIRED_RECORD_FIELDS if f not in rec]
    if p:
        return p
    if not _valid_hashed(rec):
        p.append("record hash mismatch (tampered)")
    if rec["final_decision"] not in FINAL_DECISIONS:
        p.append("invalid final_decision")
    if batch_id is not None and rec["batch_id"] != batch_id:
        p.append("record is for another batch")
    if rec["final_decision"] == PASSED and (rec["automated_decision"] != PASS or rec["sme_decision"] != SME_REVIEW_COMPLETE):
        p.append("PASSED requires an automated PASS and a complete SME review")
    if rec["final_decision"] == PASSED and not rec.get("remaining_eligible_image_ids"):
        p.append("PASSED requires at least one image remaining after SME exclusions")
    return p


def gate_status(batch_dir: str) -> Dict[str, Any]:
    """READ-ONLY. The latest valid gate result applies; a newer invalid record fails closed. Returns the eligibility
    reasons (empty only for a current, non-test PASSED result) and excluded_image_ids."""
    out = {"has_result": False, "result_path": None, "final_decision": None, "stale": False, "test_only": False,
           "invalid_records": [], "reasons": [], "excluded_image_ids": [], "passed": False}
    kind = separation.classify_batch(batch_dir)
    if kind != "v2":
        out["reasons"] = [QUALITY_GATE_NOT_PASSED]
        return out
    man, msha = _manifest(batch_dir)
    out["excluded_image_ids"] = sorted({s for r in sme_reviews(batch_dir) if r["_valid"] for s in r["rejected_image_ids"]})
    chosen = None
    for n, p in reversed(_result_paths(batch_dir)):
        try:
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            rec = None
        probs = validate_gate_record(rec, man["batch_id"])
        if probs:
            out["invalid_records"].append({"path": p, "problems": probs})
            continue
        chosen = (p, rec)
        break
    if out["invalid_records"]:
        out["reasons"] = [QUALITY_GATE_RECORD_INVALID, QUALITY_GATE_NOT_PASSED]
        return out
    if chosen is None:
        out["reasons"] = [QUALITY_GATE_NOT_PASSED]
        return out
    p, rec = chosen
    out.update(has_result=True, result_path=p, final_decision=rec["final_decision"], test_only=bool(rec["test_only"]))
    out["excluded_image_ids"] = sorted(set(out["excluded_image_ids"]) | set(rec["excluded_image_ids"]))
    reasons = []
    if rec["batch_manifest_sha256"] != msha:
        out["stale"] = True
        reasons.append(QUALITY_GATE_STALE)
    if rec["test_only"] and not ACCEPT_TEST_ONLY_GATE_RESULTS:
        reasons.append(QUALITY_GATE_TEST_ONLY_RESULT)
    if rec["final_decision"] == PASSED and not [s for s in synthetic_inputs(batch_dir)["valid_ids"]
                                                if s not in set(out["excluded_image_ids"])]:
        # re-checked NOW: exclusions recorded after the gate can also leave nothing to train on
        reasons.append(NO_ELIGIBLE_IMAGES_AFTER_SME_REVIEW)
    if rec["final_decision"] != PASSED or reasons:
        reasons.append(QUALITY_GATE_NOT_PASSED)
    out["reasons"] = reasons
    out["passed"] = not reasons
    return out


def training_image_ids(batch_dir: str) -> List[str]:
    """Validated synthetic images of a batch minus SME-rejected ones (for a later training selection). Images are
    never deleted; eligibility of the batch is decided separately by separation.evaluate_eligibility."""
    excluded = set(gate_status(batch_dir)["excluded_image_ids"])
    return [s for s in synthetic_inputs(batch_dir)["valid_ids"] if s not in excluded]


def status_report(cfg: Dict[str, Any], batch_dir: str) -> Dict[str, Any]:
    """READ-ONLY summary for `quality-status`: a dry-run of the automated part plus the stored gate status."""
    auto = evaluate_automated(cfg, batch_dir)
    st = gate_status(batch_dir)
    if st["passed"]:
        current = PASSED
    elif st["has_result"] and not st["stale"] and st["final_decision"] == REJECTED:
        current = REJECTED
    else:
        current = BLOCKED  # no result, stale, test-only, invalid or BLOCKED: never PASS
    return {"batch_dir": batch_dir, "batch_kind": auto["batch_kind"], "gate_status": current, "stored": st,
        "dry_run": {k: auto.get(k) for k in ("decision", "reasons", "per_class", "extractor", "kid_config", "reference",
                                              "test_only")}}
