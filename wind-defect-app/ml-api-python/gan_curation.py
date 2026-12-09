"""
US-GAN-01: curate the seed dataset and produce a class balance report.

Reads the existing real YOLO dataset (class names are never hardcoded), then:
  * counts images per defect class and per component (blade / tower / nacelle)
  * tags every image with an annotation_status:
        ground_truth   real YOLO label file with boxes
        clean_verified intentionally empty label file (policy) or explicit verified list
        unlabeled      no label file (NEVER treated as clean)
        model_predicted labels that came from a model (never ground truth)
  * scores every image for blur / brightness / resolution (configurable limits)
  * builds a fixed, locked real hold-out ONLY from ground_truth / clean_verified images
  * writes a machine-readable inventory: <output_dir>/dataset_inventory.json

Class-name resolution order (see resolve_class_names):
  1. explicit YAML (CLI --data-yaml or config data_yaml)       authoritative
  2. discovered project dataset YAML (synthetic ones skipped)  authoritative
  3. project configuration (config class_names / config files) authoritative
  4. YOLO checkpoint model.names (optional, no inference)      NOT authoritative
  5. otherwise fail with an actionable error

The checkpoint fallback only discovers the id->name mapping. It never turns model
output into annotations. Real images and labels are only read, never written.

Usage:
  python gan_curation.py --data-yaml path\\to\\data.yaml
  python gan_curation.py --images <dir> [--labels <dir>] [--create-holdout]
  python gan_curation.py --verify-holdout
"""
import argparse
import copy
import hashlib
import json
import math
import os
import re
import stat
from collections import Counter
from datetime import datetime

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CONFIG_PATH = os.path.join(HERE, "gan_curation_config.json")
HOLDOUT_MANIFEST = "holdout_manifest.json"
INVENTORY_FILE = "dataset_inventory.json"
UNKNOWN = "unknown"

GROUND_TRUTH = "ground_truth"
CLEAN_VERIFIED = "clean_verified"
UNLABELED = "unlabeled"
MODEL_PREDICTED = "model_predicted"
HOLDOUT_ELIGIBLE_STATUSES = (GROUND_TRUTH, CLEAN_VERIFIED)

DEFAULT_CONFIG = {
    "data_yaml": None,
    "images_dir": None,
    "labels_dir": None,
    # --- class-name resolution (no hardcoded defect classes)
    "class_names": None,  # optional inline project-config mapping (list or {id: name})
    "class_resolution": {
        "dataset_search_roots": [".", ".."],  # relative to this file
        "project_config_files": [],  # json/yaml files holding names / class_names
        "allow_checkpoint_fallback": True,
        "checkpoint": "best_data_patch_v8s.pt",
    },
    # --- components
    "components_data_yaml": None,
    "components_labels_dir": None,
    "component_names": ["blade", "tower", "nacelle"],
    "component_model": None,  # opt-in predictor; its output is NOT ground truth
    "component_metadata_file": None,  # json {relative/path or basename: [components]}
    "component_directory_map": {},  # {"dir_name": "component"}
    "component_filename_rules": [],  # [{"pattern": "regex", "component": "blade"}]
    # --- annotations
    "annotation": {
        "empty_label_means_clean": True,  # intentional empty YOLO file == verified clean
        "verified_clean_list": None,  # txt/json list of images verified defect free
        "predicted_labels_dir": None,  # model-made labels; never ground truth
    },
    # --- human-reviewed annotation workflow (annotation_review.py)
    "annotation_workflow": {
        "workspace_dir": "gan_data/annotation",  # model suggestions + audit trail (NOT ground truth)
        "ground_truth_dir": "gan_data/ground_truth",  # authoritative, human-approved labels only
        "anomaly_model": "best_data_patch_v8s.pt",
        "components_model": "parts_model.pt",
        "slice_size": 1024,
        "anomaly_conf": 0.25,
        "components_conf": 0.5,
        "preview_width": 1600,
        "duplicate_iou_threshold": 0.30,  # suggested boxes overlapping >= this are duplicate candidates
        "confidence_filter_bounds": [0.40, 0.70],  # HTML buckets: <lo, lo..hi, >=hi
    },
    # --- US-GAN-02 synthetic generation foundation (gan/ package)
    "synthetic_generation": {
        "synthetic_root": "gan_data/synthetic",  # the ONLY place synthetic data may be written
        "source_images_dir": None,  # real frames; default = folders of the annotation suggestions
        "component_hint_min_confidence": 0.5,  # model-predicted placement hints (never ground truth)
        "approvals_file": "gan/generator_approvals.json",
        "max_quantity": 500,
        "max_attempts_per_sample": 8,
        "crop_size": 1024,
        "patch_size": 400,
        "surface_window": 200,
        "surface_tries": 150,
        "other_component_overlap_max": 0.20,
        "avoid_predicted_defects": True,
        "label_alpha_threshold": 0.10,
        "min_mask_pixels": 20,
        "field_conditions": False,
        "lineage_check_on_holdout": True,
        # --- US-GAN-04 quality gate (gan/quality_gate.py). Fail closed: nothing here can produce a PASS by default.
        "quality_gate": {
            # a locally stored, hash-pinned, approved extractor; unset => FEATURE_EXTRACTOR_UNAVAILABLE (never downloaded)
            "feature_extractor": {"implementation": None, "name": None, "version": None, "weights_path": None,
                                  "weights_sha256": None, "licence_status": None, "approval_evidence": None},
            # per class {"fid_max": number, "kid_max": number}; NO production values are set => THRESHOLD_NOT_CONFIGURED
            "thresholds": {},
            "kid": {"subsets": 100, "subset_size": 1000, "seed": 0},  # subset_size is never shrunk
            "min_real_references": None,  # effective minimum = max(2, kid.subset_size, this)
            "min_synthetic_samples": None,
            "exclude_low_quality_references": True,  # uses the US-GAN-01 quality flags
        },
    },
    # --- US-GAN-06 retraining (gan/yolo_retrain.py). No production cap is set: mixing => SYNTHETIC_SHARE_NOT_CONFIGURED.
    "retrain": {
        "runs_dir": "gan_data/yolo_runs",
        "base_weights": "best_data_patch_v8s.pt",  # read-only starting point; never written
        "synthetic_share_caps": {},  # per class 0..1 = synthetic / (real + synthetic) instances
        "val_fraction": 0.2,  # REAL validation split (never the hold-out)
        "seed": 0,
        # engineering defaults, recorded in every run (not acceptance targets)
        "hyperparameters": {"epochs": 50, "imgsz": 640, "batch": 4, "device": "cpu", "workers": 0, "seed": 0},
        # --- US-GAN-07 offline field augmentation of TRAINING copies (gan/field_augment.py). Production: NOT_CONFIGURED.
        # POC_DEMO runs use field_augment.POC_DEMO_CONFIG (label POC_DEMO_NOT_PRODUCTION) unless field_augmentation_poc is set.
        "field_augmentation": {
            "label": "NOT_CONFIGURED", "enabled": False, "seed": None, "copies_per_image": None, "apply_to_roles": ["train"],
            "motion_blur": {"probability": None, "kernel_size_px": [None, None], "angle_deg": [None, None]},
            "glare": {"probability": None, "radius_frac": [None, None], "strength": [None, None]},
            "perspective": {"probability": None, "max_corner_shift_frac": None, "min_box_visibility": None,
                            "border_mode": "reflect"},
        },
        "field_augmentation_poc": None,
        # ultralytics online augmentation, passed EXPLICITLY and recorded (never silent defaults); engineering default: off
        "online_augmentation": {"policy": "DISABLED_EXPLICITLY", "params": {
            "hsv_h": 0.0, "hsv_s": 0.0, "hsv_v": 0.0, "degrees": 0.0, "translate": 0.0, "scale": 0.0, "shear": 0.0,
            "perspective": 0.0, "flipud": 0.0, "fliplr": 0.0, "mosaic": 0.0, "mixup": 0.0, "copy_paste": 0.0}},
    },
    # --- US-GAN-08 model promotion (gan/model_registry.py, gan/model_promotion.py). Unset values BLOCK promotion.
    "promotion": {
        "registry_dir": "gan_data/model_registry",
        "recall_tolerance": None,  # maximum allowed overall recall drop (absolute, 0..1); not agreed => BLOCKED
        "acceptance_targets": {},  # {"overall": {"precision_min": ..}, "per_class": {...}}; not agreed => BLOCKED
        "approver_role": "DATA_SCIENCE_LEAD",
    },
    "output_dir": "gan_data/curation",
    "image_extensions": [".png", ".jpg", ".jpeg", ".bmp"],
    "quality": {
        "analysis_width": 1920,
        "min_blur_score": 60.0,
        "min_brightness": 25.0,
        "max_brightness": 235.0,
        "min_width": 640,
        "min_height": 480,
    },
    "holdout": {
        "fraction": 0.15,
        "min_per_class": 2,
        "seed": 42,
        "allow_low_quality": False,
        "require_authoritative_classes": True,
        "min_ground_truth_images": 1,
    },
}


class HoldoutExistsError(RuntimeError):
    """A hold-out set already exists; it is fixed and must not be regenerated."""


class HoldoutViolation(RuntimeError):
    """Synthetic (or otherwise disallowed) data was routed into the hold-out set."""


class HoldoutBlockedError(RuntimeError):
    """Hold-out creation refused because the data cannot support a trustworthy set."""

    def __init__(self, reasons):
        self.reasons = reasons
        super().__init__("; ".join(f"{r['code']}: {r['detail']}" for r in reasons))


class ClassSourceError(RuntimeError):
    """No usable class-name source could be resolved."""


# ----------------------------------------------------------------- config
def _merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path=None, overrides=None):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    path = path or (DEFAULT_CONFIG_PATH if os.path.exists(DEFAULT_CONFIG_PATH) else None)
    if path:
        with open(path, encoding="utf-8") as f:
            cfg = _merge(cfg, json.load(f))
        cfg["_config_path"] = os.path.abspath(path)
    return _merge(cfg, {k: v for k, v in (overrides or {}).items() if v is not None})


def resolve_output_dir(cfg):
    out = cfg["output_dir"]
    return out if os.path.isabs(out) else os.path.join(HERE, out)


def _abs(p, base=HERE):
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(base, p))


# ----------------------------------------------------------------- dataset / yaml
def load_yaml(path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def class_names_from_yaml(data):
    """Return class names ordered by id. Supports dict {0: a} and list forms."""
    names = data.get("names")
    if names is None:
        raise ValueError("data yaml has no 'names' entry")
    if isinstance(names, dict):
        return [str(names[k]) for k in sorted(names, key=lambda x: int(x))]
    return [str(n) for n in names]


_SKIP_DIRS = {"synthetic", "cyclegan_poc", "crop_review", "yolo_runs", "node_modules", ".git", "__pycache__", ".angular", ".pytest_cache",
              "uploads", "uploads_new", "outputs", "outputs_new", "audit", "crops", "context"}


def _is_synthetic_yaml(path):
    try:
        with open(path, encoding="utf-8") as f:
            return "synthetic" in f.read(400).lower()
    except OSError:
        return True


def find_data_yaml(search_root, require_names=True):
    """Locate a real dataset yaml (data.yaml / dataset.yaml); skips synthetic batches."""
    for dirpath, dirnames, files in os.walk(search_root):
        dirnames[:] = sorted(d for d in dirnames if d.lower() not in _SKIP_DIRS)
        for name in ("data.yaml", "dataset.yaml"):
            if name not in files:
                continue
            p = os.path.join(dirpath, name)
            if _is_synthetic_yaml(p):
                continue
            if require_names:
                try:
                    class_names_from_yaml(load_yaml(p))
                except (ValueError, yaml.YAMLError, TypeError):
                    continue
            return p
    return None


def _as_list(v):
    if v is None:
        return []
    return list(v) if isinstance(v, (list, tuple)) else [v]


def image_dirs_from_yaml(data, yaml_path):
    root = data.get("path") or os.path.dirname(os.path.abspath(yaml_path))
    if not os.path.isabs(root):
        root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(yaml_path)), root))
    dirs = []
    for key in ("train", "val", "test"):
        for entry in _as_list(data.get(key)):
            p = entry if os.path.isabs(entry) else os.path.join(root, entry)
            p = os.path.normpath(p)
            if p not in dirs:
                dirs.append(p)
    return root, dirs


# ----------------------------------------------------------------- class-name resolution
def load_checkpoint_class_names(path, loader=None):
    """Read id->name mapping from a YOLO checkpoint. Does NOT run inference.

    `loader(path)` may be injected (tests). The default builds the model from the
    weights with ultralytics and reads `.names`; predict()/__call__ is never used.
    """
    if loader is not None:
        names = loader(path)
    else:
        from ultralytics import YOLO
        names = YOLO(path).names
    return class_names_from_yaml({"names": names})


def _source(type_, path, authoritative):
    return {"type": type_, "path": os.path.abspath(path) if path else None,
            "authoritative": authoritative}


def resolve_class_names(cfg, checkpoint_loader=None):
    """Return (names, class_source) following the documented priority order."""
    tried = []
    # 1. explicit yaml (CLI or configuration). A broken explicit path is an error.
    if cfg.get("data_yaml"):
        p = _abs(cfg["data_yaml"], os.getcwd())
        if not os.path.isfile(p):
            raise ClassSourceError(f"Explicit data_yaml not found: {p}")
        try:
            return class_names_from_yaml(load_yaml(p)), _source("yaml", p, True)
        except ValueError as e:
            raise ClassSourceError(f"Explicit data_yaml {p} unusable: {e}")
    tried.append("explicit data_yaml (not provided)")

    res = cfg.get("class_resolution", {})
    # 2. existing project dataset yaml (configured roots + the images folder and its parent)
    roots = [_abs(r) for r in res.get("dataset_search_roots", [])]
    if cfg.get("images_dir"):
        img = os.path.abspath(cfg["images_dir"])
        roots += [img, os.path.dirname(img)]
    seen = set()
    for r in roots:
        if r in seen or not os.path.isdir(r):
            continue
        seen.add(r)
        found = find_data_yaml(r)
        if found:
            return class_names_from_yaml(load_yaml(found)), _source("yaml", found, True)
    tried.append("project dataset yaml (none found in: " + ", ".join(sorted(seen)) + ")")

    # 3. project / application configuration
    if cfg.get("class_names"):
        names = class_names_from_yaml({"names": cfg["class_names"]})
        return names, _source("project_config", cfg.get("_config_path"), True)
    for cf in res.get("project_config_files", []):
        p = _abs(cf)
        if not os.path.isfile(p):
            continue
        data = load_yaml(p)  # yaml parses json too
        key = "names" if data.get("names") else "class_names"
        if data.get(key):
            return class_names_from_yaml({"names": data[key]}), _source("project_config", p, True)
    tried.append("project configuration (no class_names / names found)")

    # 4. checkpoint names (optional, discovery only, non authoritative)
    if res.get("allow_checkpoint_fallback", True) and res.get("checkpoint"):
        ck = _abs(res["checkpoint"])
        if os.path.isfile(ck) or checkpoint_loader is not None:
            try:
                names = load_checkpoint_class_names(ck, checkpoint_loader)
                return names, _source("model_checkpoint", ck, False)
            except Exception as e:  # noqa: BLE001 - report and continue to the error below
                tried.append(f"checkpoint {ck} failed: {e}")
        else:
            tried.append(f"checkpoint not found: {ck}")
    else:
        tried.append("checkpoint fallback disabled")

    raise ClassSourceError(
        "No class-name source available. Tried: " + " | ".join(tried) +
        ". Fix: pass --data-yaml <path to the real dataset data.yaml>, or set 'class_names' in "
        "gan_curation_config.json, or enable class_resolution.allow_checkpoint_fallback.")


# ----------------------------------------------------------------- synthetic detection
POC_SYNTHETIC_WORKING_DATA = "POC_SYNTHETIC_WORKING_DATA"
POC_ROOT_DIRNAME = "cyclegan_poc"
POC_MARKER = ".poc"


def is_poc_working_data(path):
    """True for anything under a PoC working-data tree (POC_SYNTHETIC_WORKING_DATA).

    A path is PoC working data when ANY ancestor directory is named 'cyclegan_poc' (the default root is
    gan_data/cyclegan_poc) OR contains a '.poc' marker file (covers a custom output root). Such data is
    derived from real frames but is never real data, ground truth, a hold-out candidate or training data.
    """
    norm = os.path.normpath(os.path.abspath(path))
    if POC_ROOT_DIRNAME in [p.lower() for p in norm.split(os.sep)]:
        return True
    d = norm if os.path.isdir(norm) else os.path.dirname(norm)
    while True:
        if os.path.isfile(os.path.join(d, POC_MARKER)):
            return True
        parent = os.path.dirname(d)
        if parent == d:
            return False
        d = parent


REVIEW_CANDIDATE_CROP_DATA = "REVIEW_CANDIDATE_CROP_DATA"
REVIEW_CROP_DIRNAME = "crop_review"
REVIEW_CROP_MARKER = ".crop_review"


def is_review_crop_data(path):
    """True for anything under the human-review crop workspace (gan_data/crop_review).

    Review crops are 512x512 views CUT FROM real frames for human labelling. They are not independent real images, not
    ground truth, not hold-out candidates and not synthetic training data, so they are excluded from every real-image scan.
    Matched by an ancestor folder named 'crop_review' or a '.crop_review' marker file in any ancestor.
    """
    norm = os.path.normpath(os.path.abspath(path))
    if REVIEW_CROP_DIRNAME in [p.lower() for p in norm.split(os.sep)]:
        return True
    d = norm if os.path.isdir(norm) else os.path.dirname(norm)
    while True:
        if os.path.isfile(os.path.join(d, REVIEW_CROP_MARKER)):
            return True
        parent = os.path.dirname(d)
        if parent == d:
            return False
        d = parent


YOLO_RUNS_DIRNAME = "yolo_runs"  # US-GAN-06 training datasets / candidate models: copies, never real data in their own right


def is_yolo_run_data(path):
    return YOLO_RUNS_DIRNAME in [p.lower() for p in os.path.normpath(os.path.abspath(path)).split(os.sep)]


AB_POC_DIR_PREFIX = "yolo_ab_poc_"  # controlled REAL_ONLY vs REAL_PLUS_GAN POC experiment roots (gan_data/yolo_ab_poc_<id>)
AB_POC_EXPERIMENT_DATA = "AB_POC_EXPERIMENT_DATA"


def is_ab_poc_data(path):
    """True for anything under an A/B POC experiment root. Copies, previews, tiles and POC labels live there: derived
    working data, never real data, ground truth, a hold-out candidate or production training data."""
    return any(p.startswith(AB_POC_DIR_PREFIX) for p in (x.lower() for x in os.path.normpath(os.path.abspath(path)).split(os.sep)))


def is_derived_working_data(path):
    """PoC working data, review crops, US-GAN-06 run copies or A/B POC experiment data: derived data, never real data
    in their own right."""
    return is_poc_working_data(path) or is_review_crop_data(path) or is_yolo_run_data(path) or is_ab_poc_data(path)


def classify_data_path(path):
    """POC_SYNTHETIC_WORKING_DATA, REVIEW_CANDIDATE_CROP_DATA, 'SYNTHETIC', or None when the path is not recognised."""
    if is_poc_working_data(path):
        return POC_SYNTHETIC_WORKING_DATA
    if is_review_crop_data(path):
        return REVIEW_CANDIDATE_CROP_DATA
    if is_ab_poc_data(path):
        return AB_POC_EXPERIMENT_DATA
    return "SYNTHETIC" if is_synthetic(path) else None


def is_synthetic(path):
    """True if the path looks like / is recorded as synthetic data (including PoC working data and review crops)."""
    if is_derived_working_data(path):
        return True
    norm = os.path.normpath(path)
    parts = [p.lower() for p in norm.split(os.sep)]
    if "synthetic" in parts:
        return True
    stem = os.path.splitext(os.path.basename(norm))[0].lower()
    if stem.startswith("syn_"):
        return True
    meta = os.path.join(os.path.dirname(os.path.dirname(norm)), "meta", stem + ".json")
    if os.path.isfile(meta):
        try:
            with open(meta, encoding="utf-8") as f:
                return bool(json.load(f).get("synthetic"))
        except (OSError, ValueError):
            return False
    return False


def list_real_images(dirs, extensions):
    exts = {e.lower() for e in extensions}
    found = []
    for d in dirs:
        for dirpath, _, files in os.walk(d):
            for n in files:
                if os.path.splitext(n)[1].lower() in exts:
                    p = os.path.join(dirpath, n)
                    if not is_synthetic(p):
                        found.append(p)
    return sorted(set(found))


# ----------------------------------------------------------------- labels / annotation status
def label_path_for(image_path, images_dir=None, labels_dir=None):
    """YOLO convention: .../images/x.jpg -> .../labels/x.txt (or explicit labels_dir)."""
    stem = os.path.splitext(image_path)[0] + ".txt"
    if labels_dir:
        base = images_dir or os.path.dirname(image_path)
        try:
            rel = os.path.relpath(stem, base)
        except ValueError:
            rel = os.path.basename(stem)
        cand = os.path.join(labels_dir, rel)
        return cand if os.path.exists(cand) else os.path.join(labels_dir, os.path.basename(stem))
    parts = stem.split(os.sep)
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            return os.sep.join(parts)
    return stem


def read_yolo_labels(path):
    """Return (boxes, invalid_lines). boxes is None when the label file is missing."""
    if not os.path.isfile(path):
        return None, 0
    boxes, invalid = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            tok = line.split()
            if not tok:
                continue
            try:
                if len(tok) < 5:
                    raise ValueError
                boxes.append((int(float(tok[0])), *[float(t) for t in tok[1:5]]))
            except ValueError:
                invalid += 1
    return boxes, invalid


def _inside(path, folder):
    a = os.path.normcase(os.path.abspath(path))
    b = os.path.normcase(os.path.abspath(folder))
    return a == b or a.startswith(b + os.sep)


def is_predicted_label_path(label_path, predicted_dir=None):
    """A label file is model-made if it lives in predicted_labels_dir or a '.predicted' dir."""
    if predicted_dir and _inside(label_path, predicted_dir):
        return True
    return os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(label_path)), ".predicted"))


def assert_predicted_dir_is_separate(labels_dir, predicted_dir):
    """Predicted labels must never share / live inside the ground-truth label dir."""
    if labels_dir and predicted_dir and (_inside(predicted_dir, labels_dir) or _inside(labels_dir, predicted_dir)):
        raise ValueError("predicted_labels_dir must be separate from the ground-truth labels_dir")


def _norm_key(rel):
    return rel.replace("\\", "/").lower()


def load_verified_clean(path):
    """Set of normalised relative paths / basenames explicitly verified defect free."""
    if not path:
        return set()
    with open(path, encoding="utf-8") as f:
        text = f.read()
    try:
        items = json.loads(text)
    except ValueError:
        items = [ln.strip() for ln in text.splitlines() if ln.strip() and not ln.startswith("#")]
    return {_norm_key(i) for i in items}


def classify_annotation(gt_boxes, gt_invalid, predicted_boxes, in_verified_list, annotation_cfg):
    """Decide annotation_status. A missing label file is never clean."""
    if gt_boxes is None:
        if in_verified_list:
            return {"status": CLEAN_VERIFIED, "source": "verified_list"}
        if predicted_boxes is not None:
            return {"status": MODEL_PREDICTED, "source": "predicted_labels"}
        return {"status": UNLABELED, "source": "no_label_file"}
    if gt_boxes:
        return {"status": GROUND_TRUTH, "source": "label_file"}
    if gt_invalid:
        return {"status": UNLABELED, "source": "invalid_label_file"}
    if annotation_cfg.get("empty_label_means_clean", True) or in_verified_list:
        return {"status": CLEAN_VERIFIED, "source": "empty_label_file" if not in_verified_list else "verified_list"}
    return {"status": UNLABELED, "source": "empty_label_file_not_trusted"}


# ----------------------------------------------------------------- quality
def compute_quality(image, analysis_width=1920):
    """Blur (variance of Laplacian at fixed width), brightness and resolution."""
    import cv2
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    if analysis_width and w != analysis_width:
        scale = analysis_width / float(w)
        gray = cv2.resize(gray, (analysis_width, max(1, int(round(h * scale)))))
    return {
        "width": int(w),
        "height": int(h),
        "blur_score": round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2),
        "brightness": round(float(gray.mean()), 2),
    }


def quality_flags(metrics, q):
    flags = []
    if metrics["blur_score"] < q["min_blur_score"]:
        flags.append("blurry")
    if metrics["brightness"] < q["min_brightness"]:
        flags.append("too_dark")
    if metrics["brightness"] > q["max_brightness"]:
        flags.append("too_bright")
    if metrics["width"] < q["min_width"] or metrics["height"] < q["min_height"]:
        flags.append("low_resolution")
    return flags


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ----------------------------------------------------------------- components
def resolve_components(image_path, rel, cfg, ctx):
    """Return (components, source). Never guesses: falls back to ['unknown'].

    Order: class_mapping (component label files) -> metadata -> directory_name
    -> filename_rule (only if configured) -> component_predictor (opt-in) -> unknown.
    """
    wanted = set(cfg["component_names"])
    key = _norm_key(rel)
    if ctx.get("comp_names") and cfg.get("components_labels_dir"):
        boxes, _ = read_yolo_labels(label_path_for(image_path, cfg.get("images_dir"), cfg["components_labels_dir"]))
        if boxes is not None:
            names = ctx["comp_names"]
            return sorted({names[c] for c, *_ in boxes if 0 <= c < len(names)} & wanted), "class_mapping"
    meta = ctx.get("metadata") or {}
    for k in (key, os.path.basename(key)):
        if k in meta:
            return sorted(set(meta[k]) & wanted), "metadata"
    dmap = {k.lower(): v for k, v in (cfg.get("component_directory_map") or {}).items()}
    for part in key.split("/")[:-1]:
        if part in dmap and dmap[part] in wanted:
            return [dmap[part]], "directory_name"
    for rule in cfg.get("component_filename_rules") or []:
        if rule.get("component") in wanted and re.search(rule["pattern"], os.path.basename(rel), re.I):
            return [rule["component"]], "filename_rule"
    predictor = ctx.get("predictor")
    if predictor is not None:
        found = set(predictor(ctx["image"])) & wanted
        if found:
            return sorted(found), "component_predictor"
    return [UNKNOWN], UNKNOWN


def make_model_predictor(model_path, conf=0.5):
    from ultralytics import YOLO
    model = YOLO(model_path)

    def predict(image):
        res = model(image, conf=conf, verbose=False)[0]
        return {model.names[int(k)] for k in res.boxes.cls.cpu().numpy()}
    return predict


# ----------------------------------------------------------------- inventory
def build_record(image_path, root, defect_names, annotation, components, component_source, metrics, flags):
    """Pure record builder (no I/O) so it is unit-testable.

    annotation: dict from classify_annotation plus 'boxes' (ground-truth only),
    'predicted_boxes' and 'invalid'.
    """
    status = annotation["status"]
    gt_counts, pred_counts = Counter(), Counter()

    def name(cid):
        return defect_names[cid] if 0 <= cid < len(defect_names) else f"unknown_{cid}"

    if status == GROUND_TRUTH:
        for cid, *_ in annotation["boxes"]:
            gt_counts[name(cid)] += 1
    if status == MODEL_PREDICTED:
        for cid, *_ in annotation.get("predicted_boxes") or []:
            pred_counts[name(cid)] += 1
    legacy = {GROUND_TRUTH: "defective", CLEAN_VERIFIED: "clean"}.get(status, status)
    return {
        "file": os.path.relpath(image_path, root) if root else image_path,
        "annotation_status": status,
        "annotation_source": annotation["source"],
        "status": legacy,
        "clean": status == CLEAN_VERIFIED,
        "defect_classes": sorted(gt_counts),
        "defect_box_counts": dict(gt_counts),
        "predicted_defect_classes": sorted(pred_counts),  # informational, never ground truth
        "components": list(components),
        "component_source": component_source,
        "invalid_label_lines": annotation.get("invalid", 0),
        **metrics,
        "quality_flags": flags,
        "low_quality": bool(flags),
        "synthetic": False,
    }


def summarize(records, defect_names, component_names):
    img_per_class = {n: 0 for n in defect_names}
    box_per_class = {n: 0 for n in defect_names}
    img_per_comp = {n: 0 for n in component_names}
    img_per_comp[UNKNOWN] = 0
    comp_sources = Counter()
    flag_counts = Counter()
    status_counts = Counter(r["annotation_status"] for r in records)
    for r in records:
        for c in r["defect_classes"]:
            img_per_class[c] = img_per_class.get(c, 0) + 1
        for c, n in r["defect_box_counts"].items():
            box_per_class[c] = box_per_class.get(c, 0) + n
        for c in r["components"]:
            if c in img_per_comp:
                img_per_comp[c] += 1
        comp_sources[r["component_source"]] += 1
        flag_counts.update(r["quality_flags"])
    sources = set(comp_sources)
    component_source = (UNKNOWN if sources <= {UNKNOWN} else
                        next(iter(sources)) if len(sources) == 1 else "mixed")
    gt, cv = status_counts[GROUND_TRUTH], status_counts[CLEAN_VERIFIED]
    return {
        "total_images": len(records),
        "annotation_status_counts": {s: status_counts.get(s, 0)
                                     for s in (GROUND_TRUTH, CLEAN_VERIFIED, UNLABELED, MODEL_PREDICTED)},
        "ground_truth_images": gt,
        "clean_verified_images": cv,
        "labelled_images": gt + cv,
        "unlabeled_images": status_counts[UNLABELED],
        "model_predicted_images": status_counts[MODEL_PREDICTED],
        "clean_images": cv,  # legacy alias: verified clean only
        "defective_images": gt,  # legacy alias: ground truth with boxes
        "low_quality_images": sum(r["low_quality"] for r in records),
        "quality_flag_counts": dict(flag_counts),
        "images_per_defect_class": img_per_class,
        "boxes_per_defect_class": box_per_class,
        "images_per_component": img_per_comp,
        "component_sources": dict(comp_sources),
        "component_source": component_source,
    }


def build_limitations(summary, class_source, holdout_state, unreadable):
    out = []

    def add(code, detail):
        out.append({"code": code, "detail": detail})

    if not class_source["authoritative"]:
        add("CLASS_NAMES_NOT_AUTHORITATIVE",
            f"Class names come from {class_source['type']}; they only describe the model, "
            "not a verified dataset label map.")
    if summary["ground_truth_images"] == 0:
        add("NO_GROUND_TRUTH_LABELS",
            "No real YOLO label files with boxes were found; per-class counts are all zero and "
            "no hold-out can be built.")
    if summary["unlabeled_images"]:
        add("UNLABELED_IMAGES", f"{summary['unlabeled_images']} images have no usable label file; "
            "they are not treated as clean.")
    if summary["model_predicted_images"]:
        add("MODEL_PREDICTED_LABELS_EXCLUDED",
            f"{summary['model_predicted_images']} images only have model-made labels; excluded from "
            "counts and from the hold-out.")
    unknown = summary["images_per_component"].get(UNKNOWN, 0)
    if unknown:
        add("COMPONENT_UNKNOWN", f"{unknown} images have no reliable component source.")
    if summary["component_source"] == "component_predictor" or "component_predictor" in summary["component_sources"]:
        add("COMPONENT_FROM_PREDICTOR", "Some component values are model predictions, not ground truth.")
    if summary["low_quality_images"]:
        add("LOW_QUALITY_IMAGES", f"{summary['low_quality_images']} images are below a quality threshold.")
    if unreadable:
        add("UNREADABLE_IMAGES", f"{len(unreadable)} images could not be decoded and were skipped.")
    if holdout_state["status"] == "blocked":
        add("HOLDOUT_BLOCKED", "; ".join(r["code"] for r in holdout_state["blocked_reasons"]))
    return out


# ----------------------------------------------------------------- hold-out
def _order_key(seed, rel):
    return hashlib.sha1(f"{seed}:{rel}".encode()).hexdigest()


def holdout_eligible(records, hcfg):
    return [r for r in records
            if r["annotation_status"] in HOLDOUT_ELIGIBLE_STATUSES and not r["synthetic"]
            and (hcfg.get("allow_low_quality") or not r["low_quality"])]


def holdout_blockers(records, cfg, class_source=None):
    """Reasons the final hold-out cannot be built yet (empty list = allowed)."""
    hc = cfg["holdout"]
    reasons = []
    if class_source is not None and hc.get("require_authoritative_classes", True) \
            and not class_source["authoritative"]:
        reasons.append({"code": "CLASS_NAMES_NOT_AUTHORITATIVE",
                        "detail": f"class source is {class_source['type']}; label ids cannot be trusted"})
    gt = sum(r["annotation_status"] == GROUND_TRUTH for r in records)
    if gt < hc.get("min_ground_truth_images", 1):
        reasons.append({"code": "NO_GROUND_TRUTH_LABELS",
                        "detail": f"{gt} ground-truth images (need >= {hc.get('min_ground_truth_images', 1)}); "
                                  "unlabeled and model_predicted images are never used"})
    if not holdout_eligible(records, hc):
        reasons.append({"code": "NO_ELIGIBLE_IMAGES",
                        "detail": "no ground_truth / clean_verified image passes the quality filter"})
    return reasons


def select_holdout(records, defect_names, hcfg):
    """Deterministic, class-covering selection of ground-truth / verified-clean real images."""
    ordered = sorted(holdout_eligible(records, hcfg), key=lambda r: _order_key(hcfg["seed"], r["file"]))
    target = min(len(ordered), math.ceil(hcfg["fraction"] * len(ordered)))
    chosen, chosen_set = [], set()

    def add(r):
        if r["file"] not in chosen_set:
            chosen_set.add(r["file"])
            chosen.append(r)

    freq = Counter(c for r in ordered for c in r["defect_classes"])
    for cls in sorted(freq, key=lambda c: (freq[c], c)):  # rarest class first
        have = sum(cls in r["defect_classes"] for r in chosen)
        for r in ordered:
            if have >= hcfg["min_per_class"]:
                break
            if cls in r["defect_classes"] and r["file"] not in chosen_set:
                add(r)
                have += 1
    for r in ordered:
        if len(chosen) >= target:
            break
        add(r)
    return sorted(chosen, key=lambda r: r["file"])


def create_holdout(records, root, defect_names, cfg, out_dir, class_source=None, registry=None):
    """Create the fixed hold-out manifest once. Refuses to overwrite or to use weak data."""
    manifest_path = os.path.join(out_dir, HOLDOUT_MANIFEST)
    if os.path.exists(manifest_path):
        raise HoldoutExistsError(f"Hold-out already exists and is fixed: {manifest_path}")
    for r in records:
        if r["synthetic"] or is_synthetic(os.path.join(root, r["file"])):
            raise HoldoutViolation(f"Synthetic image in hold-out candidates: {r['file']}")
    reg = _synthetic_registry(cfg, registry)  # US-GAN-05: exact synthetic content is refused whatever its name
    for r in records:
        why = synthetic_content_reason(os.path.join(root, r["file"]), registry=reg)
        if why:
            raise HoldoutViolation(f"Synthetic image in hold-out candidates: {r['file']} ({why})")
    reasons = holdout_blockers(records, cfg, class_source)
    if reasons:
        raise HoldoutBlockedError(reasons)
    chosen = select_holdout(records, defect_names, cfg["holdout"])
    items = [{"file": r["file"], "sha256": sha256_file(os.path.join(root, r["file"])),
              "status": r["status"], "annotation_status": r["annotation_status"],
              "defect_classes": r["defect_classes"]} for r in chosen]
    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "locked": True,
        "synthetic_allowed": False,
        "root": os.path.abspath(root),
        "seed": cfg["holdout"]["seed"],
        "fraction": cfg["holdout"]["fraction"],
        "classes": list(defect_names),
        "class_source": class_source,
        "image_count": len(items),
        "images_per_defect_class": dict(Counter(c for i in items for c in i["defect_classes"])),
        "clean_images": sum(i["annotation_status"] == CLEAN_VERIFIED for i in items),
        "images": items,
    }
    os.makedirs(out_dir, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    os.chmod(manifest_path, stat.S_IREAD)  # lock
    return manifest


def load_holdout(out_dir):
    path = os.path.join(out_dir, HOLDOUT_MANIFEST)
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def verify_holdout(manifest, cfg=None, registry=None):
    """Return a list of problems (missing/modified/synthetic files). Empty list means intact."""
    problems = []
    reg = None
    for it in manifest["images"]:
        p = os.path.join(manifest["root"], it["file"])
        if not os.path.exists(p):
            problems.append(f"missing: {it['file']}")
        elif sha256_file(p) != it["sha256"]:
            problems.append(f"modified: {it['file']}")
        elif is_synthetic(p):
            problems.append(f"synthetic: {it['file']}")
        else:
            reg = reg or _synthetic_registry(cfg, registry)
            if reg.is_known_synthetic(it["sha256"]):
                problems.append(f"synthetic: {it['file']} (synthetic content)")
    return problems


def guard_against_holdout(paths, manifest):
    """Split candidate training paths into (allowed, rejected[(path, reason)])."""
    held_hashes = {i["sha256"] for i in manifest["images"]}
    held_paths = {os.path.normcase(os.path.normpath(os.path.join(manifest["root"], i["file"])))
                  for i in manifest["images"]}
    allowed, rejected = [], []
    for p in paths:
        if os.path.normcase(os.path.normpath(os.path.abspath(p))) in held_paths:
            rejected.append((p, "in hold-out set"))
        elif os.path.isfile(p) and sha256_file(p) in held_hashes:
            rejected.append((p, "duplicate of hold-out image"))
        else:
            allowed.append(p)
    return allowed, rejected


def _synthetic_registry(cfg=None, registry=None):
    """US-GAN-05: the read-only registry of known synthetic image hashes (lazy import: gan/ imports this module)."""
    if registry is not None:
        return registry
    from gan.synthetic_registry import build_registry
    return build_registry(cfg)


def synthetic_content_reason(path, cfg=None, registry=None):
    """Why a file is synthetic by its exact CONTENT (renamed copy, no syn_ prefix, no sidecar), else None."""
    if not os.path.isfile(path):
        return None
    rec = _synthetic_registry(cfg, registry).lookup_sha256(sha256_file(path))
    return f"synthetic content ({rec['kind']} {rec['synthetic_id']})" if rec else None


def assert_valid_holdout_members(paths, cfg=None, registry=None):
    """Raise if any path destined for the hold-out set is synthetic (path / name / sidecar rules or exact content)."""
    bad = [p for p in paths if is_synthetic(p)]
    if not bad:
        reg = _synthetic_registry(cfg, registry)
        bad = [p for p in paths if synthetic_content_reason(p, registry=reg)]
    if bad:
        raise HoldoutViolation(f"Synthetic images cannot enter the hold-out set: {bad[:5]}")


# ----------------------------------------------------------------- orchestration
def resolve_image_dirs(cfg, class_source):
    if cfg.get("images_dir"):
        return cfg["images_dir"], [cfg["images_dir"]]
    if class_source["type"] == "yaml":
        return image_dirs_from_yaml(load_yaml(class_source["path"]), class_source["path"])
    raise SystemExit("No image folder known. Class names came from "
                     f"{class_source['type']}; pass --images <folder of real images>.")


def run(cfg, component_predictor=None, create_holdout_flag=False, progress=None, checkpoint_loader=None):
    import cv2
    if cfg.get("missing_label_is_clean"):
        print("WARNING: 'missing_label_is_clean' is no longer supported and is ignored; "
              "missing label files stay 'unlabeled'.")
    try:
        defect_names, class_source = resolve_class_names(cfg, checkpoint_loader)
    except ClassSourceError as e:
        raise SystemExit(f"ERROR: {e}")
    acfg = cfg["annotation"]
    pred_dir = _abs(acfg["predicted_labels_dir"], os.getcwd()) if acfg.get("predicted_labels_dir") else None
    assert_predicted_dir_is_separate(cfg.get("labels_dir"), pred_dir)

    root, dirs = resolve_image_dirs(cfg, class_source)
    images = list_real_images(dirs, cfg["image_extensions"])
    if not images:
        raise SystemExit(f"No real images found under: {dirs}")

    comp_names = []
    if cfg.get("components_data_yaml"):
        comp_names = class_names_from_yaml(load_yaml(cfg["components_data_yaml"]))
    if component_predictor is None and cfg.get("component_model"):
        model_path = cfg["component_model"]
        component_predictor = make_model_predictor(_abs(model_path))
    metadata = {}
    if cfg.get("component_metadata_file"):
        with open(cfg["component_metadata_file"], encoding="utf-8") as f:
            metadata = {_norm_key(k): v for k, v in json.load(f).items()}
    verified = load_verified_clean(acfg.get("verified_clean_list"))

    records, unreadable = [], []
    for i, path in enumerate(images, 1):
        img = cv2.imread(path)
        if img is None:
            unreadable.append(os.path.relpath(path, root))
            continue
        rel = os.path.relpath(path, root)
        metrics = compute_quality(img, cfg["quality"]["analysis_width"])

        lp = label_path_for(path, cfg.get("images_dir"), cfg.get("labels_dir"))
        gt_boxes, invalid = read_yolo_labels(lp)
        pred_boxes = None
        if gt_boxes is not None and is_predicted_label_path(lp, pred_dir):
            gt_boxes, pred_boxes, invalid = None, gt_boxes, 0  # model-made: never ground truth
        if gt_boxes is None and pred_boxes is None and pred_dir:
            pred_boxes, _ = read_yolo_labels(label_path_for(path, cfg.get("images_dir"), pred_dir))
        in_verified = _norm_key(rel) in verified or os.path.basename(_norm_key(rel)) in verified
        ann = classify_annotation(gt_boxes, invalid, pred_boxes, in_verified, acfg)
        ann.update(boxes=gt_boxes, predicted_boxes=pred_boxes, invalid=invalid)

        comps, comp_src = resolve_components(
            path, rel, cfg, {"comp_names": comp_names, "metadata": metadata,
                             "predictor": component_predictor, "image": img})
        records.append(build_record(path, root, defect_names, ann, comps, comp_src, metrics,
                                    quality_flags(metrics, cfg["quality"])))
        if progress:
            progress(i, len(images), path)

    out_dir = resolve_output_dir(cfg)
    os.makedirs(out_dir, exist_ok=True)
    holdout = load_holdout(out_dir)
    state = {"status": "not_requested", "blocked_reasons": holdout_blockers(records, cfg, class_source)}
    if holdout is not None:
        state = {"status": "exists", "blocked_reasons": []}
    elif create_holdout_flag:
        try:
            holdout = create_holdout(records, root, defect_names, cfg, out_dir, class_source)
            state = {"status": "created", "blocked_reasons": []}
        except HoldoutBlockedError as e:
            state = {"status": "blocked", "blocked_reasons": e.reasons}
    if holdout:
        state.update(manifest=os.path.join(out_dir, HOLDOUT_MANIFEST), locked=True,
                     image_count=holdout["image_count"],
                     images_per_defect_class=holdout["images_per_defect_class"],
                     clean_images=holdout["clean_images"])
    held = {i["file"] for i in holdout["images"]} if holdout else set()
    for r in records:
        r["in_holdout"] = r["file"] in held

    # US-GAN-02: the real hold-out takes precedence over synthetic data. Detect synthetic batches whose
    # source frames are in the hold-out (and quarantine governed batches). Never blocks curation.
    synthetic_lineage = None
    if holdout and cfg.get("synthetic_generation", {}).get("lineage_check_on_holdout", True):
        try:
            from gan import separation as _sep
            synthetic_lineage = _sep.scan_after_holdout(cfg, holdout, quarantine=True)
        except ImportError:
            synthetic_lineage = None
        except Exception as e:  # noqa: BLE001 - report, do not fail curation
            synthetic_lineage = {"error": f"{type(e).__name__}: {e}"}

    summary = summarize(records, defect_names, cfg["component_names"])
    limitations = build_limitations(summary, class_source, state, unreadable)
    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "story": "US-GAN-01",
        "class_source": class_source,
        "defect_classes": defect_names,
        "dataset_root": os.path.abspath(root),
        "component_names": cfg["component_names"],
        "component_source": summary["component_source"],
        "thresholds": cfg["quality"],
        "summary": summary,
        "unreadable_images": unreadable,
        "holdout": state,
        "data_limitations": limitations,
        "synthetic_lineage": synthetic_lineage,
        "us_gan_01_complete": bool(summary["ground_truth_images"] and class_source["authoritative"]
                                   and state["status"] in ("created", "exists")),
        "images": records,
    }
    out_path = os.path.join(out_dir, INVENTORY_FILE)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report, out_path


def main(argv=None):
    ap = argparse.ArgumentParser(description="US-GAN-01 dataset curation")
    ap.add_argument("--config", default=None)
    ap.add_argument("--data-yaml", default=None)
    ap.add_argument("--images", default=None, help="folder of real images")
    ap.add_argument("--labels", default=None, help="folder of ground-truth YOLO labels")
    ap.add_argument("--min-blur", type=float, default=None)
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--component-model", default=None, help="opt-in predictor (not ground truth)")
    ap.add_argument("--verified-clean-list", default=None)
    ap.add_argument("--no-checkpoint-fallback", action="store_true")
    ap.add_argument("--create-holdout", action="store_true")
    ap.add_argument("--verify-holdout", action="store_true")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, {"data_yaml": a.data_yaml, "images_dir": a.images, "labels_dir": a.labels,
                                 "output_dir": a.output_dir, "component_model": a.component_model})
    if a.min_blur is not None:
        cfg["quality"]["min_blur_score"] = a.min_blur
    if a.verified_clean_list:
        cfg["annotation"]["verified_clean_list"] = a.verified_clean_list
    if a.no_checkpoint_fallback:
        cfg["class_resolution"]["allow_checkpoint_fallback"] = False
    if a.verify_holdout:
        m = load_holdout(resolve_output_dir(cfg))
        if not m:
            raise SystemExit("No hold-out set exists yet.")
        problems = verify_holdout(m)
        print("hold-out intact" if not problems else "\n".join(problems))
        raise SystemExit(1 if problems else 0)
    report, path = run(cfg, create_holdout_flag=a.create_holdout,
                       progress=lambda i, n, p: print(f"[{i}/{n}] {os.path.basename(p)}", flush=True))
    print("CLASS_SOURCE", json.dumps(report["class_source"]))
    print("SUMMARY", json.dumps(report["summary"]))
    print("HOLDOUT", json.dumps(report["holdout"]))
    print("Report:", path)


if __name__ == "__main__":
    main()
