"""procedural-v2: mask-guided PROCEDURAL RENDERING of synthetic defects.

This is NOT a GAN and NOT diffusion. Hand-written noise / blob / polyline recipes are alpha-blended
into a patch of a real frame. Recipes are frozen copies of the gan_synth.py (v1) functions, extended to
return the random draws they used. gan_synth.py itself is untouched.

Compared with v1:
  * every random draw comes from ONE numpy Generator seeded by the immutable per-image seed
  * the generation mask is returned (and saved by the job layer), labels come from that mask
  * no blade cache file; component placement comes from hints on the request
  * placement refuses surfaces overlapping other components or predicted defects
  * the real frame is never modified (the request image is a read-only view)

Supported component: blade only. The surface heuristics (red-orange / neutral white paint, smooth
texture) are tuned to this fleet's blades. Tower, nacelle and hub are NOT supported.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from ..models import (GenerationMode, GenerationResult, LicenseStatus, SampleFailure, SampleRequest)
from ..provenance import mask_to_box, to_py
from .base import SyntheticGenerator


# ----------------------------------------------------------------- helpers (frozen from v1)
def smooth_noise(h: int, w: int, cells: int, rng: np.random.Generator) -> np.ndarray:
    small = rng.random((max(2, h // cells + 2), max(2, w // cells + 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def blob(h: int, w: int, rx: float, ry: float, rng: np.random.Generator, rough: float = 0.6) -> np.ndarray:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / rx) ** 2 + ((yy - h / 2) / ry) ** 2)
    n = smooth_noise(h, w, max(6, int(min(rx, ry) / 3)), rng)
    field = 1.0 - d + rough * (n - 0.5)
    return np.clip(field * 4, 0, 1)


Recipe = Callable[[int, int, np.random.Generator, np.ndarray], Tuple[np.ndarray, np.ndarray, float, Dict[str, Any]]]


def recipe_crack(h, w, rng, base):
    mask = np.zeros((h, w), np.uint8)
    length = int(rng.integers(120, 320))
    angle0 = float(rng.uniform(0, np.pi))
    angle = angle0
    pts = [(w / 2, h / 2)]
    x, y = pts[0]
    for _ in range(int(length // 8)):
        angle += rng.normal(0, 0.35)
        x += np.cos(angle) * 8
        y += np.sin(angle) * 8
        pts.append((x, y))
    thickness = int(rng.integers(1, 4))
    cv2.polylines(mask, [np.array(pts, np.int32).reshape(-1, 1, 2)], False, 255, thickness, cv2.LINE_AA)
    n_branches = int(rng.integers(0, 3))
    for _ in range(n_branches):
        i = int(rng.integers(2, max(3, len(pts) - 1)))
        bx, by = pts[i]
        a = angle + rng.normal(0, 1.0)
        branch = [(bx, by)]
        for _ in range(int(rng.integers(3, 8))):
            a += rng.normal(0, 0.4)
            bx += np.cos(a) * 6
            by += np.sin(a) * 6
            branch.append((bx, by))
        cv2.polylines(mask, [np.array(branch, np.int32).reshape(-1, 1, 2)], False, 255, 1, cv2.LINE_AA)
    m = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 0.8)
    color = np.ones((h, w, 3), np.float32) * (base * 0.22)
    return m, color, 0.9, {"length": length, "start_angle": angle0, "thickness": thickness, "branches": n_branches}


def recipe_erosion(h, w, rng, base):
    rx = int(rng.integers(60, 120))
    ry = int(rng.integers(25, 60))
    m = blob(h, w, rx, ry, rng, rough=0.5)
    speck = smooth_noise(h, w, 3, rng)
    m = m * np.clip((speck - 0.35) * 3, 0, 1)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)
    fade = cv2.GaussianBlur(blob(h, w, rx, ry, rng, rough=0.0).astype(np.float32), (0, 0), 6)
    m = m * fade
    worn = np.clip(base * 0.55 + 70, 0, 255)
    color = np.ones((h, w, 3), np.float32) * worn
    pits = smooth_noise(h, w, 2, rng) > 0.75
    color[pits] = base * 0.4
    return m.astype(np.float32), color, 0.8, {"rx": rx, "ry": ry}


def recipe_corrosion(h, w, rng, base):
    size = int(rng.integers(60, 140))
    ratio = float(rng.uniform(0.5, 1.0))
    m = blob(h, w, size, size * ratio, rng, rough=0.8)
    m = m * (0.55 + 0.45 * smooth_noise(h, w, 5, rng))
    rust = np.array([35, 80, 150], np.float32)
    var = smooth_noise(h, w, 8, rng)[..., None]
    color = rust * (0.6 + 0.8 * var)
    return m.astype(np.float32), color.astype(np.float32), 0.8, {"size": size, "aspect": ratio}


def recipe_damage(h, w, rng, base):
    size = int(rng.integers(50, 110))
    ratio = float(rng.uniform(0.5, 0.9))
    m = blob(h, w, size, size * ratio, rng, rough=0.7)
    core = (m > 0.5).astype(np.float32)
    m = cv2.GaussianBlur((m > 0.2).astype(np.float32), (0, 0), 2.5)
    n = smooth_noise(h, w, 4, rng)[..., None]
    rim = np.clip(base * 1.15 + 20, 0, 255)
    inner = base * 0.35 * (0.7 + 0.6 * n)
    core3 = cv2.GaussianBlur(core, (0, 0), 3)[..., None]
    color = rim * (1 - core3) + inner * core3
    return m, color.astype(np.float32), 0.9, {"size": size, "aspect": ratio}


def recipe_shoe_mark(h, w, rng, base):
    ry = int(rng.integers(30, 60))
    rx = int(rng.integers(90, 170))
    m = blob(h, w, rx, ry, rng, rough=0.4)
    streak = smooth_noise(h, w, 2, rng)
    m = m * (0.5 + 0.5 * streak) * 0.7
    color = np.ones((h, w, 3), np.float32) * (base * 0.45 + 20)
    return m.astype(np.float32), color, 0.6, {"rx": rx, "ry": ry}


# visual recipes this backend can draw; the APPROVED class mapping decides names/ids at job level
RECIPES: Dict[str, Recipe] = {
    "crack": recipe_crack,
    "damage": recipe_damage,
    "erosion": recipe_erosion,
    "corrosion": recipe_corrosion,
    "shoe mark": recipe_shoe_mark,
}


def field_conditions(img: np.ndarray, rng: np.random.Generator) -> Tuple[np.ndarray, List[str]]:
    out = img.astype(np.float32)
    log: List[str] = []
    if rng.random() < 0.35:
        k = int(rng.integers(5, 15))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(0, 180)), 1)
        kernel = cv2.warpAffine(kernel, M, (k, k))
        kernel /= max(float(kernel.sum()), 1e-6)
        out = cv2.filter2D(out, -1, kernel)
        log.append(f"motion_blur_k{k}")
    if rng.random() < 0.35:
        h, w = out.shape[:2]
        cx, cy = float(rng.uniform(0, w)), float(rng.uniform(0, h))
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        glare = np.exp(-(d / float(rng.uniform(250, 600))) ** 2) * float(rng.uniform(40, 110))
        out += glare[..., None]
        log.append("glare")
    if rng.random() < 0.5:
        out *= float(rng.uniform(0.8, 1.2))
        log.append("brightness")
    return np.clip(out, 0, 255).astype(np.uint8), log


def _overlap_fraction(win: Tuple[float, float, float, float], box: List[float]) -> float:
    ix = max(0.0, min(win[2], box[2]) - max(win[0], box[0]))
    iy = max(0.0, min(win[3], box[3]) - max(win[1], box[1]))
    area = (win[2] - win[0]) * (win[3] - win[1])
    return (ix * iy) / area if area > 0 else 0.0


def pick_surface_point(img: np.ndarray, box: List[float], other_boxes: List[List[float]],
                       defect_boxes: List[List[float]], rng: np.random.Generator, tries: int, win: int,
                       other_overlap_max: float) -> Optional[Tuple[int, int, Dict[str, Any]]]:
    """Find a smooth painted blade-surface window inside `box` that overlaps no other component
    and no predicted defect. Heuristics are tuned to red-orange / neutral-white blade paint."""
    s = 4
    small = cv2.resize(img, (img.shape[1] // s, img.shape[0] // s), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    hw = max(2, win // s // 2)
    x1, y1, x2, y2 = [v / s for v in box]
    if x2 - x1 < 2 * hw or y2 - y1 < 2 * hw:
        return None
    best, best_score, used = None, 1e9, 0
    for used in range(1, tries + 1):
        cx = float(rng.uniform(x1 + hw, x2 - hw))
        cy = float(rng.uniform(y1 + hw, y2 - hw))
        xi, yi = int(cx), int(cy)
        if yi - hw < 0 or xi - hw < 0:
            continue
        w = lab[yi - hw:yi + hw, xi - hw:xi + hw]
        if w.size == 0:
            continue
        full = (float((xi - hw) * s), float((yi - hw) * s), float((xi + hw) * s), float((yi + hw) * s))
        if any(_overlap_fraction(full, b) > other_overlap_max for b in other_boxes):
            continue
        if any(_overlap_fraction(full, b) > 0.0 for b in defect_boxes):
            continue
        mL, ma, mb = w.reshape(-1, 3).mean(axis=0)
        is_red = ma >= 146
        is_white = mL >= 150 and abs(ma - 128) <= 5 and 124.5 <= mb <= 134
        if not (is_red or is_white):
            continue
        sd = w.reshape(-1, 3).std(axis=0)
        tex = float(lap[yi - hw:yi + hw, xi - hw:xi + hw].mean())
        score = float(sd[0] + 2 * (sd[1] + sd[2]) + 3 * tex)
        if score < best_score:
            best, best_score = (xi * s, yi * s), score
        if sd[0] < 12 and sd[1] < 7 and sd[2] < 7 and tex < 4:
            return xi * s, yi * s, {"score": score, "tries_used": used, "early_accept": True}
    if best is not None and best_score < 40:
        return best[0], best[1], {"score": best_score, "tries_used": used, "early_accept": False}
    return None


class ProceduralV2Generator(SyntheticGenerator):
    name = "procedural"
    version = "v2"
    technique = "PROCEDURAL_RENDERING"
    generation_modes = (GenerationMode.MASK_GUIDED_SYNTHESIS,)
    requires_gpu = False
    requires_weights = False
    available = True
    license_status = LicenseStatus.INTERNAL_CODE_PENDING_PROJECT_APPROVAL

    @property
    def supported_classes(self):
        return tuple(RECIPES)

    @property
    def supported_components(self):
        return ("blade",)

    def generate(self, request: SampleRequest) -> GenerationResult:
        p = request.parameters
        crop = int(p["crop_size"])
        P = int(p["patch_size"])
        img = request.image
        H, W = img.shape[:2]
        if H < crop or W < crop:
            raise SampleFailure(f"frame {W}x{H} is smaller than the {crop}px crop", "FRAME_TOO_SMALL")
        hints = [b for b in request.component_boxes if b["class"] == request.component]
        if not hints:
            raise SampleFailure(f"no {request.component} hint for this frame", "NO_COMPONENT_HINT")
        hint = max(hints, key=lambda b: (b["confidence"], tuple(b["bbox_xyxy"])))
        others = [b["bbox_xyxy"] for b in request.component_boxes if b["class"] != request.component]
        defects = request.predicted_defect_boxes if p.get("avoid_predicted_defects", True) else []

        rng = np.random.default_rng(request.seed)
        pt = pick_surface_point(img, hint["bbox_xyxy"], others, defects, rng, int(p["surface_tries"]),
                                int(p["surface_window"]), float(p["other_component_overlap_max"]))
        if pt is None:
            raise SampleFailure("no smooth painted surface free of other components / predicted defects",
                                "NO_SUITABLE_SURFACE")
        cx, cy, surf = pt
        ox = int(np.clip(cx - crop / 2, 0, W - crop))
        oy = int(np.clip(cy - crop / 2, 0, H - crop))
        out = img[oy:oy + crop, ox:ox + crop].copy()  # copy: the source view stays untouched

        px = int(np.clip(cx - ox, P // 2, crop - P // 2))
        py = int(np.clip(cy - oy, P // 2, crop - P // 2))
        x0, y0 = px - P // 2, py - P // 2
        region = out[y0:y0 + P, x0:x0 + P]
        base = region.reshape(-1, 3).mean(axis=0).astype(np.float32)

        mask, color, amax, rparams = RECIPES[request.target_class](P, P, rng, base)
        alpha = (mask * amax)[..., None].astype(np.float32)
        texture = 0.92 + 0.16 * smooth_noise(P, P, 3, rng)[..., None]
        blended = region.astype(np.float32) * (1 - alpha) + color * texture * alpha
        out[y0:y0 + P, x0:x0 + P] = np.clip(blended, 0, 255).astype(np.uint8)

        full = np.zeros((crop, crop), np.float32)
        full[y0:y0 + P, x0:x0 + P] = alpha[..., 0]
        mask8 = np.clip(np.rint(full * 255), 0, 255).astype(np.uint8)
        thr = float(p["label_alpha_threshold"])
        box = mask_to_box(mask8, thr, int(p["min_mask_pixels"]))
        if box is None:
            raise SampleFailure("generated mask is too small", "MASK_TOO_SMALL")

        applied: List[str] = []
        if p.get("field_conditions"):
            out, applied = field_conditions(out, rng)  # post-process only; mask is unchanged

        params = to_py({
            "recipe": {"name": request.target_class, "alpha_max": amax, **rparams},
            "placement": {"surface_point_xy": [cx, cy], "crop_origin_xy": [ox, oy], "crop_size": crop,
                          "patch_size": P, "patch_origin_in_crop_xy": [x0, y0],
                          "base_color_bgr": base.tolist(), "surface_search": surf,
                          "component_hint_bbox_xyxy": hint["bbox_xyxy"],
                          "avoided_other_component_boxes": len(others),
                          "avoided_predicted_defect_boxes": len(defects)},
            "limits": {"surface_window": int(p["surface_window"]), "surface_tries": int(p["surface_tries"]),
                       "other_component_overlap_max": float(p["other_component_overlap_max"]),
                       "avoid_predicted_defects": bool(p.get("avoid_predicted_defects", True))},
            "field_conditions": applied,
            "label": {"source": "generation_mask", "alpha_threshold": thr, "box_xyxy_in_crop": box,
                      "min_mask_pixels": int(p["min_mask_pixels"])},
        })
        return GenerationResult(image=out, mask=mask8, target_class=request.target_class,
                                component=request.component, parameters=params, source=request.source,
                                seed=request.seed, mode=GenerationMode.MASK_GUIDED_SYNTHESIS,
                                label_box_xyxy=box)
