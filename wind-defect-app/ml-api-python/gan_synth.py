"""
US-GAN-02 / 03 / 05 / 07 (local, CPU): synthetic defect generator.

Procedurally paints defects (crack, damage, erosion, corrosion, shoe mark) onto
the blade region of real frames, writes a 1024px crop plus an auto-generated
YOLO label derived from the defect mask, and records lineage for every image.

This is NOT a trained GAN. It is the CPU-friendly stage of the pipeline. A
CycleGAN / diffusion generator can later replace `render_defect` and reuse the
same labelling, tagging and folder layout.

Output (kept separate from real data):
  gan_data/synthetic/<batch_id>/images/*.jpg
  gan_data/synthetic/<batch_id>/labels/*.txt     (YOLO: cls cx cy w h, normalised)
  gan_data/synthetic/<batch_id>/meta/*.json      (synthetic flag + lineage)
  gan_data/synthetic/<batch_id>/data.yaml
  gan_data/synthetic/<batch_id>/preview.jpg      (boxes drawn, for visual check)

Usage:
  python gan_synth.py "<real image folder>" --count 40 --seed 7
  python gan_synth.py "<real image folder>" --classes crack erosion --count 20 --field
"""
import argparse
import glob
import json
import os
import gan_curation as gc
import random
import uuid
from datetime import datetime

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_ROOT = os.path.join(HERE, "gan_data", "synthetic")
CACHE = os.path.join(HERE, "gan_data", "blade_boxes.json")
CLASSES = ["crack", "damage", "erosion", "corrosion", "shoe mark"]  # model order
CROP = 1024
GENERATOR = "procedural-v1"


# ---------------------------------------------------------------- helpers
def smooth_noise(h, w, cells, rng):
    small = rng.random((max(2, h // cells + 2), max(2, w // cells + 2))).astype(np.float32)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)


def blob(h, w, rx, ry, rng, rough=0.6):
    """Irregular blob mask in [0,1] centred in an h x w patch."""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((xx - w / 2) / rx) ** 2 + ((yy - h / 2) / ry) ** 2)
    n = smooth_noise(h, w, max(6, int(min(rx, ry) / 3)), rng)
    field = 1.0 - d + rough * (n - 0.5)
    return np.clip(field * 4, 0, 1)


# ---------------------------------------------------------------- defect renderers
# Each returns (mask float32 HxW in [0,1], color float32 HxWx3 BGR, max_alpha).
def render_crack(h, w, rng, base):
    mask = np.zeros((h, w), np.uint8)
    length = rng.integers(120, 320)
    angle = rng.uniform(0, np.pi)
    pts = [(w / 2, h / 2)]
    x, y = pts[0]
    for _ in range(int(length // 8)):
        angle += rng.normal(0, 0.35)
        x += np.cos(angle) * 8
        y += np.sin(angle) * 8
        pts.append((x, y))
    pts_arr = np.array(pts, np.int32).reshape(-1, 1, 2)
    cv2.polylines(mask, [pts_arr], False, 255, int(rng.integers(1, 4)), cv2.LINE_AA)
    for _ in range(rng.integers(0, 3)):  # small branches
        i = rng.integers(2, max(3, len(pts) - 1))
        bx, by = pts[i]
        a = angle + rng.normal(0, 1.0)
        branch = [(bx, by)]
        for _ in range(rng.integers(3, 8)):
            a += rng.normal(0, 0.4)
            bx += np.cos(a) * 6
            by += np.sin(a) * 6
            branch.append((bx, by))
        cv2.polylines(mask, [np.array(branch, np.int32).reshape(-1, 1, 2)], False, 255, 1, cv2.LINE_AA)
    m = cv2.GaussianBlur(mask.astype(np.float32) / 255, (0, 0), 0.8)
    color = np.ones((h, w, 3), np.float32) * (base * 0.22)
    return m, color, 0.9


def render_erosion(h, w, rng, base):
    # worn paint: elongated patch, fine speckle, fades out at the edges
    rx = rng.integers(60, 120)
    ry = rng.integers(25, 60)
    m = blob(h, w, rx, ry, rng, rough=0.5)
    speck = smooth_noise(h, w, 3, rng)
    m = m * np.clip((speck - 0.35) * 3, 0, 1)
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.0)
    fade = cv2.GaussianBlur(blob(h, w, rx, ry, rng, rough=0.0).astype(np.float32), (0, 0), 6)
    m = m * fade
    worn = np.clip(base * 0.55 + 70, 0, 255)  # exposed primer/gelcoat: paler, greyer
    color = np.ones((h, w, 3), np.float32) * worn
    pits = smooth_noise(h, w, 2, rng) > 0.75
    color[pits] = base * 0.4
    return m, color, 0.8


def render_corrosion(h, w, rng, base):
    size = rng.integers(60, 140)
    m = blob(h, w, size, size * rng.uniform(0.5, 1.0), rng, rough=0.8)
    m = m * (0.55 + 0.45 * smooth_noise(h, w, 5, rng))
    rust = np.array([35, 80, 150], np.float32)  # BGR rust brown
    var = smooth_noise(h, w, 8, rng)[..., None]
    color = rust * (0.6 + 0.8 * var)
    return m.astype(np.float32), color.astype(np.float32), 0.8


def render_damage(h, w, rng, base):
    # chipped/gouged surface: darker core, lighter chipped rim, soft edges
    size = rng.integers(50, 110)
    m = blob(h, w, size, size * rng.uniform(0.5, 0.9), rng, rough=0.7)
    core = (m > 0.5).astype(np.float32)
    m = cv2.GaussianBlur((m > 0.2).astype(np.float32), (0, 0), 2.5)
    n = smooth_noise(h, w, 4, rng)[..., None]
    rim = np.clip(base * 1.15 + 20, 0, 255)
    inner = base * 0.35 * (0.7 + 0.6 * n)
    core3 = cv2.GaussianBlur(core, (0, 0), 3)[..., None]
    color = rim * (1 - core3) + inner * core3
    return m, color.astype(np.float32), 0.9


def render_shoe_mark(h, w, rng, base):
    ry = rng.integers(30, 60)
    rx = rng.integers(90, 170)
    m = blob(h, w, rx, ry, rng, rough=0.4)
    streak = smooth_noise(h, w, 2, rng)
    m = m * (0.5 + 0.5 * streak) * 0.7
    color = np.ones((h, w, 3), np.float32) * (base * 0.45 + 20)
    return m.astype(np.float32), color, 0.6


RENDERERS = {
    "crack": render_crack,
    "damage": render_damage,
    "erosion": render_erosion,
    "corrosion": render_corrosion,
    "shoe mark": render_shoe_mark,
}


# ---------------------------------------------------------------- field-condition augmentation
def field_conditions(img, rng, log):
    out = img.astype(np.float32)
    if rng.random() < 0.35:
        k = int(rng.integers(5, 15))
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0 / k
        M = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), rng.uniform(0, 180), 1)
        kernel = cv2.warpAffine(kernel, M, (k, k))
        kernel /= max(kernel.sum(), 1e-6)
        out = cv2.filter2D(out, -1, kernel)
        log.append(f"motion_blur_k{k}")
    if rng.random() < 0.35:
        h, w = out.shape[:2]
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
        glare = np.exp(-(d / rng.uniform(250, 600)) ** 2) * rng.uniform(40, 110)
        out += glare[..., None]
        log.append("glare")
    if rng.random() < 0.5:
        out *= rng.uniform(0.8, 1.2)
        log.append("brightness")
    return np.clip(out, 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- blade localisation
def find_blade_boxes(files, n_frames, seed):
    """Detect the blade box per frame with the existing component model (cached)."""
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE) as f:
            cache = json.load(f)
    todo = [f for f in files if f not in cache]
    random.Random(seed).shuffle(todo)
    have = [f for f in files if f in cache and cache[f]]
    if len(have) < n_frames and todo:
        from ultralytics import YOLO
        model = YOLO(os.path.join(HERE, "parts_model.pt"))
        for path in todo:
            if len(have) >= n_frames:
                break
            img = cv2.imread(path)
            res = model(img, conf=0.5, verbose=False)[0]
            best = None
            for b, c, k in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(),
                               res.boxes.cls.cpu().numpy()):
                if model.names[int(k)] == "blade" and (best is None or c > best[1]):
                    best = ([float(v) for v in b], float(c))
            cache[path] = best[0] if best else None
            if best:
                have.append(path)
            print(f"blade check {os.path.basename(path)} -> {'ok' if best else 'none'}", flush=True)
        os.makedirs(os.path.dirname(CACHE), exist_ok=True)
        with open(CACHE, "w") as f:
            json.dump(cache, f)
    return {f: cache[f] for f in files if cache.get(f)}


def pick_blade_point(img, box, rng, tries=150, win=200):
    """Find a point on actual blade surface inside the blade box.

    The blade box is a rectangle around a diagonal blade, so most of it can be
    background. Blade paint is smooth and uniform; fields and palms are not.
    We test candidate windows on a 1/4 scale Lab image for low colour variance
    and low texture, and return full-res (x, y) or None.
    """
    s = 4
    small = cv2.resize(img, (img.shape[1] // s, img.shape[0] // s), interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F))
    hw = win // s // 2
    x1, y1, x2, y2 = [v / s for v in box]
    best, best_score = None, 1e9
    for _ in range(tries):
        cx = rng.uniform(x1 + hw, x2 - hw)
        cy = rng.uniform(y1 + hw, y2 - hw)
        if x2 - x1 < 2 * hw or y2 - y1 < 2 * hw:
            return None
        xi, yi = int(cx), int(cy)
        w = lab[yi - hw:yi + hw, xi - hw:xi + hw]
        if w.size == 0:
            continue
        mL, ma, mb = w.reshape(-1, 3).mean(axis=0)
        is_red = ma >= 146                                   # red-orange blade paint
        is_white = mL >= 150 and abs(ma - 128) <= 5 and 124.5 <= mb <= 134  # neutral white, not bluish sky
        if not (is_red or is_white):
            continue
        sd = w.reshape(-1, 3).std(axis=0)
        tex = float(lap[yi - hw:yi + hw, xi - hw:xi + hw].mean())
        score = sd[0] + 2 * (sd[1] + sd[2]) + 3 * tex
        if score < best_score:
            best, best_score = (xi * s, yi * s), score
        if sd[0] < 12 and sd[1] < 7 and sd[2] < 7 and tex < 4:
            return xi * s, yi * s
    # fall back to best candidate only if it is reasonably uniform
    return best if best_score < 40 else None


# ---------------------------------------------------------------- main generation
def generate(folder, count, classes, seed, field, n_frames):
    files = sorted(glob.glob(os.path.join(folder, "**", "*.png"), recursive=True)
                   + glob.glob(os.path.join(folder, "**", "*.jpg"), recursive=True))
    files = [f for f in files if not gc.is_poc_working_data(f)]  # PoC working data is never a real frame
    if not files:
        raise SystemExit(f"No images in {folder}")
    blades = find_blade_boxes(files, n_frames, seed)
    if not blades:
        raise SystemExit("No blade detected in the sampled frames")
    paths = list(blades)

    batch_id = datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:6]
    root = os.path.join(OUT_ROOT, batch_id)
    for sub in ("images", "labels", "meta"):
        os.makedirs(os.path.join(root, sub))
    rng = np.random.default_rng(seed)
    previews = []

    for i in range(count):
        cls = classes[i % len(classes)]
        pt = None
        for _attempt in range(8):  # try different source frames until blade surface is found
            src = paths[int(rng.integers(len(paths)))]
            img = cv2.imread(src)
            H, W = img.shape[:2]
            pt = pick_blade_point(img, blades[src], rng)
            if pt:
                break
        if not pt:
            print(f"skip {i}: no smooth blade surface found")
            continue
        cx, cy = pt
        ox = int(np.clip(cx - CROP / 2, 0, W - CROP))
        oy = int(np.clip(cy - CROP / 2, 0, H - CROP))
        crop = img[oy:oy + CROP, ox:ox + CROP].copy()

        px, py = int(cx - ox), int(cy - oy)
        P = 400  # local patch size
        px = int(np.clip(px, P // 2, CROP - P // 2))
        py = int(np.clip(py, P // 2, CROP - P // 2))
        region = crop[py - P // 2:py + P // 2, px - P // 2:px + P // 2]
        base = region.reshape(-1, 3).mean(axis=0).astype(np.float32)

        mask, color, amax = RENDERERS[cls](P, P, rng, base)
        alpha = (mask * amax)[..., None]
        texture = 0.92 + 0.16 * smooth_noise(P, P, 3, rng)[..., None]
        blended = region.astype(np.float32) * (1 - alpha) + color * texture * alpha
        crop[py - P // 2:py + P // 2, px - P // 2:px + P // 2] = np.clip(blended, 0, 255).astype(np.uint8)

        ys, xs = np.where(mask > 0.15)
        if len(xs) < 20:
            continue
        bx1, bx2 = xs.min() + px - P // 2, xs.max() + px - P // 2
        by1, by2 = ys.min() + py - P // 2, ys.max() + py - P // 2
        bw, bh = max(bx2 - bx1, 6), max(by2 - by1, 6)
        bcx, bcy = (bx1 + bx2) / 2, (by1 + by2) / 2

        applied = []
        if field:
            crop = field_conditions(crop, rng, applied)

        name = f"syn_{batch_id}_{i:04d}"
        cv2.imwrite(os.path.join(root, "images", name + ".jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        with open(os.path.join(root, "labels", name + ".txt"), "w") as f:
            f.write(f"{CLASSES.index(cls)} {bcx / CROP:.6f} {bcy / CROP:.6f} {bw / CROP:.6f} {bh / CROP:.6f}\n")
        with open(os.path.join(root, "meta", name + ".json"), "w") as f:
            json.dump({
                "synthetic": True,
                "image_id": name,
                "batch_id": batch_id,
                "generator": GENERATOR,
                "seed": seed,
                "defect_class": cls,
                "source_frame": src,
                "crop_origin_xy": [ox, oy],
                "bbox_xyxy_in_crop": [int(bx1), int(by1), int(bx2), int(by2)],
                "field_conditions": applied,
                "created": datetime.now().isoformat(timespec="seconds"),
            }, f, indent=2)

        vis = crop.copy()
        cv2.rectangle(vis, (int(bx1), int(by1)), (int(bx2), int(by2)), (0, 255, 0), 3)
        cv2.putText(vis, cls, (int(bx1), max(int(by1) - 8, 20)), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
        previews.append(cv2.resize(vis, (384, 384)))

    with open(os.path.join(root, "data.yaml"), "w") as f:
        f.write("# SYNTHETIC data. Never use for evaluation or hold-out.\n")
        f.write(f"path: {root}\ntrain: images\nval: images\nnames:\n")
        for k, n in enumerate(CLASSES):
            f.write(f"  {k}: {n}\n")
    if previews:
        cols = 5
        rows = [previews[r:r + cols] for r in range(0, len(previews), cols)]
        rows = [np.hstack(r + [np.zeros_like(previews[0])] * (cols - len(r))) for r in rows]
        cv2.imwrite(os.path.join(root, "preview.jpg"), np.vstack(rows))
    print(f"DONE batch={batch_id} images={len(previews)} dir={root}")
    return root


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--classes", nargs="+", default=CLASSES, choices=CLASSES)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--field", action="store_true", help="add blur/glare/brightness")
    ap.add_argument("--frames", type=int, default=10, help="source frames to use")
    a = ap.parse_args()
    generate(a.folder, a.count, a.classes, a.seed, a.field, a.frames)
