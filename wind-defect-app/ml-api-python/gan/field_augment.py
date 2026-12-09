"""US-GAN-07: deterministic field-condition augmentation (motion blur, sunlight glare, viewing-angle perspective).

Applied ONLY to training copies built by gan/yolo_retrain.py. Validation images, the real hold-out and every source image are
never augmented or modified. Every augmented copy is logged with its exact parameters, so apply_params() reproduces it byte for
byte. Perspective moves the YOLO boxes: each box is warped corner by corner, replaced by the enclosing box clipped to the image,
and dropped (and logged) when too little of it stays visible. Every augmented label is checked with the US-GAN-03 validator.

Configuration
  PRODUCTION: no values are set (NOT_CONFIGURED). Enabling augmentation with unset values is AUGMENTATION_NOT_CONFIGURED.
  POC_DEMO:   POC_DEMO_CONFIG, derived from the existing procedural-v2 field-condition behaviour and labelled
              POC_DEMO_NOT_PRODUCTION. These are NOT production recommendations.
"""
from __future__ import annotations

import hashlib
import math
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from . import synthetic_labels as sl
from .provenance import canonical, sha256_bytes

NOT_CONFIGURED = "NOT_CONFIGURED"
POC_LABEL = "POC_DEMO_NOT_PRODUCTION"
AUGMENTATION_NOT_CONFIGURED = "AUGMENTATION_NOT_CONFIGURED"
TRANSFORM_ORDER = ("perspective", "motion_blur", "glare")  # geometry first, then optics
BORDER_MODES = {"reflect": cv2.BORDER_REFLECT_101, "constant": cv2.BORDER_CONSTANT, "replicate": cv2.BORDER_REPLICATE}
POC_DEMO_CONFIG: Dict[str, Any] = {
    "label": POC_LABEL, "enabled": True, "seed": 42, "copies_per_image": 1, "apply_to_roles": ["train"],
    "motion_blur": {"probability": 0.35, "kernel_size_px": [5, 13], "angle_deg": [0, 180]},
    "glare": {"probability": 0.35, "radius_frac": [0.10, 0.30], "strength": [40, 110]},
    "perspective": {"probability": 0.35, "max_corner_shift_frac": 0.08, "min_box_visibility": 0.50, "border_mode": "reflect"},
    "derived_from": "procedural-v2 field_conditions (blur kernel 5-14 px, glare radius 250-600 px at 1024 px, strength 40-110)",
}
PRODUCTION_DEFAULT: Dict[str, Any] = {
    "label": NOT_CONFIGURED, "enabled": False, "seed": None, "copies_per_image": None, "apply_to_roles": ["train"],
    "motion_blur": {"probability": None, "kernel_size_px": [None, None], "angle_deg": [None, None]},
    "glare": {"probability": None, "radius_frac": [None, None], "strength": [None, None]},
    "perspective": {"probability": None, "max_corner_shift_frac": None, "min_box_visibility": None, "border_mode": "reflect"},
}


class AugmentationError(ValueError):
    def __init__(self, reasons: Sequence[str]):
        self.reasons = list(reasons)
        super().__init__("; ".join(self.reasons))


# ----------------------------------------------------------------- configuration
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _range(v, lo_ok, name, p, integer=False):
    if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(_num(x) for x in v)):
        p.append(f"{name} must be [min, max]")
        return
    if integer and not all(float(x).is_integer() for x in v):
        p.append(f"{name} must be integers")
    if v[0] > v[1] or not lo_ok(v[0]):
        p.append(f"{name} has an invalid range {list(v)}")


def validate_config(conf: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a normalised config or raise AugmentationError. Disabled configs are returned as-is (nothing is applied)."""
    c = dict(conf or {})
    if not c.get("enabled"):
        return {"enabled": False, "label": c.get("label", NOT_CONFIGURED)}
    p: List[str] = []
    if list(c.get("apply_to_roles") or []) != ["train"]:
        p.append("apply_to_roles must be exactly ['train'] (validation and hold-out are never augmented)")
    if not (isinstance(c.get("seed"), int) and not isinstance(c.get("seed"), bool) and c["seed"] >= 0):
        p.append("seed must be a non-negative integer")
    if not (isinstance(c.get("copies_per_image"), int) and not isinstance(c.get("copies_per_image"), bool) and c["copies_per_image"] >= 1):
        p.append("copies_per_image must be an integer >= 1")
    for t in TRANSFORM_ORDER:
        tc = c.get(t) or {}
        if not (_num(tc.get("probability")) and 0 <= tc["probability"] <= 1):
            p.append(f"{t}.probability must be within 0..1")
    mb, gl, pe = c.get("motion_blur") or {}, c.get("glare") or {}, c.get("perspective") or {}
    _range(mb.get("kernel_size_px"), lambda x: x >= 3, "motion_blur.kernel_size_px", p, integer=True)
    _range(mb.get("angle_deg"), lambda x: True, "motion_blur.angle_deg", p)
    _range(gl.get("radius_frac"), lambda x: x > 0, "glare.radius_frac", p)
    _range(gl.get("strength"), lambda x: x >= 0, "glare.strength", p)
    if not (_num(pe.get("max_corner_shift_frac")) and 0 < pe["max_corner_shift_frac"] < 0.5):
        p.append("perspective.max_corner_shift_frac must be within (0, 0.5)")
    if not (_num(pe.get("min_box_visibility")) and 0 < pe["min_box_visibility"] <= 1):
        p.append("perspective.min_box_visibility must be within (0, 1]")
    if pe.get("border_mode") not in BORDER_MODES:
        p.append(f"perspective.border_mode must be one of {sorted(BORDER_MODES)}")
    if p:
        raise AugmentationError([AUGMENTATION_NOT_CONFIGURED] + p)
    return {k: c[k] for k in ("label", "enabled", "seed", "copies_per_image", "apply_to_roles", *TRANSFORM_ORDER) if k in c} | \
        {"label": c.get("label") or "CONFIGURED"}


def config_hash(conf: Dict[str, Any]) -> str:
    return sha256_bytes(canonical(conf).encode())


def copy_seed(run_seed: int, source_sha256: str, copy_index: int) -> int:
    """Seed per augmented copy from stable inputs only (independent of processing order)."""
    h = hashlib.sha256(canonical({"seed": int(run_seed), "source": source_sha256, "copy": int(copy_index),
                                  "purpose": "US-GAN-07 field augmentation"}).encode()).digest()
    return int.from_bytes(h[:8], "big") & 0x7FFFFFFFFFFFFFFF


# ----------------------------------------------------------------- parameters
def sample_params(conf: Dict[str, Any], seed: int, width: int, height: int) -> List[Dict[str, Any]]:
    """Explicit parameters for every transform that fires (in TRANSFORM_ORDER). Pure function of (conf, seed, size)."""
    rng = np.random.default_rng(seed)
    steps: List[Dict[str, Any]] = []
    for t in TRANSFORM_ORDER:
        tc = conf[t]
        fire = bool(rng.random() < tc["probability"])
        if t == "perspective":
            s = float(tc["max_corner_shift_frac"])
            shifts = [[round(float(rng.uniform(-s, s)), 6), round(float(rng.uniform(-s, s)), 6)] for _ in range(4)]
            params = {"corner_shifts_frac": shifts, "min_box_visibility": float(tc["min_box_visibility"]),
                      "border_mode": tc["border_mode"]}
        elif t == "motion_blur":
            k = int(rng.integers(int(tc["kernel_size_px"][0]), int(tc["kernel_size_px"][1]) + 1))
            params = {"kernel_size_px": k, "angle_deg": round(float(rng.uniform(*tc["angle_deg"])), 6)}
        else:
            r = round(float(rng.uniform(*tc["radius_frac"])), 6)
            params = {"center_xy_frac": [round(float(rng.uniform(0, 1)), 6), round(float(rng.uniform(0, 1)), 6)],
                      "radius_frac": r, "radius_px": round(r * max(width, height), 3),
                      "strength": round(float(rng.uniform(*tc["strength"])), 6)}
        if fire:
            steps.append({"transform": t, **params})
    return steps


# ----------------------------------------------------------------- transforms (pure)
def motion_blur(img: np.ndarray, kernel_size_px: int, angle_deg: float) -> np.ndarray:
    k = int(kernel_size_px)
    kernel = np.zeros((k, k), np.float32)
    kernel[k // 2, :] = 1.0 / k
    m = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(angle_deg), 1)
    kernel = cv2.warpAffine(kernel, m, (k, k))
    kernel /= max(float(kernel.sum()), 1e-6)
    return np.clip(cv2.filter2D(img.astype(np.float32), -1, kernel), 0, 255).astype(np.uint8)


def glare(img: np.ndarray, center_xy_frac: Sequence[float], radius_px: float, strength: float, **_ignored) -> np.ndarray:
    h, w = img.shape[:2]
    cx, cy = float(center_xy_frac[0]) * w, float(center_xy_frac[1]) * h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
    add = np.exp(-(d / float(radius_px)) ** 2) * float(strength)
    return np.clip(img.astype(np.float32) + add[..., None], 0, 255).astype(np.uint8)


def perspective_matrix(width: int, height: int, corner_shifts_frac: Sequence[Sequence[float]]) -> np.ndarray:
    src = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    dst = np.float32([[x + dx * width, y + dy * height] for (x, y), (dx, dy) in zip(src.tolist(), corner_shifts_frac)])
    return cv2.getPerspectiveTransform(src, dst)


def transform_boxes(boxes: Sequence[Tuple[int, float, float, float, float]], m: np.ndarray, width: int, height: int,
                    min_visibility: float) -> Tuple[List[Tuple[int, float, float, float, float]], List[Dict[str, Any]]]:
    """YOLO boxes (normalised) through a perspective matrix. Returns (kept boxes, dropped records)."""
    kept, dropped = [], []
    for i, (c, cx, cy, bw, bh) in enumerate(boxes):
        x1, y1, x2, y2 = (cx - bw / 2) * width, (cy - bh / 2) * height, (cx + bw / 2) * width, (cy + bh / 2) * height
        pts = cv2.perspectiveTransform(np.float32([[[x1, y1], [x2, y1], [x2, y2], [x1, y2]]]), m)[0]
        tx1, ty1, tx2, ty2 = float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())
        full = max(tx2 - tx1, 0) * max(ty2 - ty1, 0)
        kx1, ky1, kx2, ky2 = max(0.0, tx1), max(0.0, ty1), min(float(width), tx2), min(float(height), ty2)
        vis_area = max(kx2 - kx1, 0) * max(ky2 - ky1, 0)
        visibility = vis_area / full if full > 0 else 0.0
        if visibility < min_visibility or kx2 - kx1 < 2 or ky2 - ky1 < 2:
            dropped.append({"box_index": i, "class_id": int(c), "visibility": round(visibility, 6),
                            "reason": "below_min_box_visibility" if visibility < min_visibility else "too_small_after_clip"})
            continue
        kept.append((int(c), (kx1 + kx2) / 2 / width, (ky1 + ky2) / 2 / height, (kx2 - kx1) / width, (ky2 - ky1) / height))
    return kept, dropped


def apply_params(img: np.ndarray, boxes: Sequence[Tuple[int, float, float, float, float]], steps: Sequence[Dict[str, Any]]
                 ) -> Tuple[np.ndarray, List[Tuple[int, float, float, float, float]], List[Dict[str, Any]]]:
    """Pure: the same image, boxes and recorded steps always give the same output."""
    out, bx, dropped = img.copy(), list(boxes), []
    h, w = out.shape[:2]
    for s in steps:
        if s["transform"] == "perspective":
            m = perspective_matrix(w, h, s["corner_shifts_frac"])
            out = cv2.warpPerspective(out, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=BORDER_MODES[s["border_mode"]])
            bx, d = transform_boxes(bx, m, w, h, s["min_box_visibility"])
            dropped += d
        elif s["transform"] == "motion_blur":
            out = motion_blur(out, s["kernel_size_px"], s["angle_deg"])
        elif s["transform"] == "glare":
            out = glare(out, **{k: s[k] for k in ("center_xy_frac", "radius_px", "strength")})
        else:
            raise AugmentationError([f"unknown transform {s['transform']!r}"])
    return out, bx, dropped


def yolo_text(boxes: Sequence[Tuple[int, float, float, float, float]]) -> str:
    return "".join(f"{c} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n" for c, cx, cy, bw, bh in boxes)


def read_boxes(text: str) -> List[Tuple[int, float, float, float, float]]:
    out = []
    for line in text.splitlines():
        if line.strip():
            t = line.split()
            out.append((int(t[0]), float(t[1]), float(t[2]), float(t[3]), float(t[4])))
    return out


# ----------------------------------------------------------------- one training copy
def augment_copy(image_path: str, label_path: str, out_image: str, out_label: str, conf: Dict[str, Any], *,
                 source_id: str, source_kind: str, source_sha256: str, label_sha256: str, role: str, copy_index: int,
                 n_classes: int) -> Dict[str, Any]:
    """Write one augmented training copy and return its exact log record. Sources are only read (hash-checked)."""
    if role != "train":
        raise AugmentationError([f"only training copies are augmented, not {role!r}"])
    with open(image_path, "rb") as f:
        raw = f.read()
    with open(label_path, "rb") as f:
        lab = f.read()
    if sha256_bytes(raw) != source_sha256 or sha256_bytes(lab) != label_sha256:
        raise AugmentationError([f"{source_id}: source changed since planning"])
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    seed = copy_seed(conf["seed"], source_sha256, copy_index)
    steps = sample_params(conf, seed, w, h)
    rec = {"source_id": source_id, "source_kind": source_kind, "source_image_sha256": source_sha256,
           "source_label_sha256": label_sha256, "role": role, "copy_index": copy_index, "seed": seed,
           "config_label": conf.get("label"), "transforms": steps, "transform_order": list(TRANSFORM_ORDER)}
    boxes = read_boxes(lab.decode("utf-8"))
    if not boxes:
        return dict(rec, status="SKIPPED_SOURCE_HAS_NO_BOXES", output_image=None, output_label=None, dropped_boxes=[])
    out, kept, dropped = apply_params(img, boxes, steps)
    rec["dropped_boxes"] = dropped
    if not kept:
        return dict(rec, status="SKIPPED_ALL_BOXES_DROPPED", output_image=None, output_label=None)
    text = yolo_text(kept)
    sl.validate_yolo_text(text, n_classes=n_classes)  # US-GAN-03 strict validation; raises LabelInvalid
    ok, buf = cv2.imencode(".png", out)
    os.makedirs(os.path.dirname(out_image), exist_ok=True)
    os.makedirs(os.path.dirname(out_label), exist_ok=True)
    with open(out_image, "xb") as f:
        f.write(buf.tobytes())
    with open(out_label, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    with open(image_path, "rb") as f:
        if sha256_bytes(f.read()) != source_sha256:
            raise AugmentationError([f"{source_id}: SOURCE MODIFIED during augmentation"])
    return dict(rec, status="WRITTEN", output_image=os.path.basename(out_image), output_label=os.path.basename(out_label),
                output_image_sha256=sha256_bytes(buf.tobytes()), output_label_sha256=sha256_bytes(text.encode()),
                boxes_in=len(boxes), boxes_out=len(kept))
