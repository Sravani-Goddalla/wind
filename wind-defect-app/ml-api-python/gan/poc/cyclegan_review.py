"""Human visual-QC review package for the existing CycleGAN demo outputs (DEMO_EXPERIMENT_ONLY).

READ-ONLY on the inference run: no model is loaded, no image is generated, copied, re-encoded or changed. The package
holds an offline review page, a demo manifest and automated QC indicators; the page shows the existing files by
relative path.

Automated QC indicators only help a human reviewer look closer. They are NOT realism scores, they never choose,
rank, approve or reject an image, and they never change any eligibility. Every item starts with no decision.

A human decision (DEMO_SHORTLIST, REJECT_*, NEEDS_DISCUSSION) only says whether an output may be SHOWN in the client
demo. It never makes an output training-, evaluation- or production-eligible: those stay false whatever is decided.

Commands (python -m gan.poc.cyclegan_review ...):
  build     create the package once (refuses to overwrite)
  validate  check an exported decisions JSON against the package (read-only)
  import    store a validated export write-once under <package>/human_review/
  status    read-only review status
"""
from __future__ import annotations

import argparse
import hashlib
import html as _html
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

PURPOSE = "DEMO_EXPERIMENT_ONLY"
BANNER_1 = "CYCLEGAN POC - DEMO EXPERIMENT ONLY"
BANNER_2 = "NOT PRODUCTION VALIDATED"
INFER_MANIFEST = "poc_infer_manifest.json"
DEMO_MANIFEST = "demo_manifest.json"
INDEX = "index.html"
QC_FILE = "qc_indicators.json"
REVIEW_DIR = "human_review"
POC_MARKER = ".poc"
PENDING = "PENDING"
DECISIONS = ("DEMO_SHORTLIST", "REJECT_ARTIFACT", "REJECT_COLLAPSE", "REJECT_CONTENT_LOSS", "REJECT_UNCLEAR",
             "NEEDS_DISCUSSION")
REJECTIONS = tuple(d for d in DECISIONS if d.startswith("REJECT_"))
EXPORT_FIELDS = ("reviewer", "reviewed_at", "run_id", "source_crop_id", "output_id", "direction", "decision", "notes")
# fields a review record may never carry: a demo review cannot change eligibility or validation status
FORBIDDEN_FIELDS = ("training_eligible", "evaluation_eligible", "production_validated", "production_use_allowed",
                    "label_source", "label_file", "holdout", "ground_truth", "approved", "approval")
RESERVED_REVIEWERS = {"model", "auto", "system", "ai", "bot", "script", "yolo", "automatic", "qc", "indicator"}
FIXED_POLICY = {"synthetic": True, "purpose": PURPOSE, "production_validated": False, "generator": "CycleGAN",
                "training_eligible": False, "evaluation_eligible": False, "production_use_allowed": False,
                "label_source": "none", "data_classification": "POC_SYNTHETIC_WORKING_DATA"}
INDICATOR_NOTICE = ("Automated QC indicators assist human review only. They are not realism scores, they do not "
                    "select, rank, approve or reject any image and they do not change eligibility.")

# ---- indicator computation parameters (measurement settings, not acceptance thresholds) ----
EDGE_GRADIENT = 10.0        # grey-level gradient magnitude (0-255 scale) counted as an edge pixel
SSIM_WINDOW = 7             # box window for the structural-similarity map
HF_BAND = 0.375             # cycles/pixel: spectrum beyond this on either axis is "near-Nyquist" energy
GRID_FREQS = (0.25, 0.5)    # periods 4 px and 2 px: the grid of stride-2 transposed convolutions
# ---- REVIEW-ATTENTION heuristics: they only draw a reviewer's eye; they never decide anything ----
ATTENTION_RULES = {
    "NEAR_UNIFORM_OUTPUT": "output grey std < 0.35 x source grey std, or output grey std < 12 (0-255)",
    "LOW_VARIATION_OUTPUT": "output grey std < 0.60 x source grey std",
    "LOW_EDGE_CONTENT": "source edge density >= 0.02 and output edge density < 0.40 x source edge density",
    "HIGH_STRUCTURAL_DIFFERENCE": "structural difference (1 - mean SSIM) > 0.75",
    "CHECKERBOARD_PATTERN": "output grid-peak ratio > 2.0 and > 1.5 x the source grid-peak ratio",
    "HIGH_FREQUENCY_EXCESS": "output near-Nyquist energy share > 2.0 x the source share",
    "COLOUR_SHIFT": "chroma shift of the mean colour > 20 (0-255)",
    "BRIGHTNESS_SHIFT": "|mean grey difference| > 40 (0-255)",
    "EXACT_DUPLICATE_OUTPUT": "output SHA-256 equals another output's",
    "NEAR_DUPLICATE_OUTPUT": "output dHash within 4 bits of another output",
    "RUN_OUTLIER": "an indicator lies more than 3.5 robust z-scores (median/MAD) from the run median",
}
# observations written down when the contact sheet was first viewed; they are carried as context for the reviewer,
# they are not decisions and they do not pre-select anything
PRIOR_OBSERVATIONS = {
    "CRP-44754f1cb0544e1e": "possible collapse / content loss / checkerboard artifact",
    "CRP-ad4671560a30c687": "possible low-variation / collapse output",
    "CRP-365fd66caedd7ee5": "possible checkerboard / stripe artifact and colour shift",
}


class ReviewError(ValueError):
    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems[:10]))


# ----------------------------------------------------------------- helpers
def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def _read_json(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _write_new(path: str, text: str) -> None:
    """Write a file that must not exist yet (write-once)."""
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        f.write(text)


def _json(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False, sort_keys=False) + "\n"


def output_id(output_file: str) -> str:
    return os.path.splitext(os.path.basename(output_file))[0]


def short_direction(direction: str) -> str:
    d = str(direction or "").strip()
    if d.startswith("G_A"):
        return "G_A"
    if d.startswith("G_B"):
        return "G_B"
    raise ReviewError([f"unknown direction {direction!r}"])


# ----------------------------------------------------------------- load and verify the inference run (read-only)
def load_run(infer_dir: str) -> Dict[str, Any]:
    """Inference manifest + per-output metadata, with every hash re-checked on disk. Raises ReviewError on any
    missing or changed file. READ-ONLY."""
    infer_dir = os.path.abspath(infer_dir)
    man_p = os.path.join(infer_dir, INFER_MANIFEST)
    man = _read_json(man_p)
    problems, items = [], []
    for o in man.get("outputs", []):
        oid = output_id(o["file"])
        out_p = os.path.join(infer_dir, *o["file"].split("/"))
        meta_p = os.path.join(infer_dir, "meta", oid + ".json")
        if not os.path.isfile(out_p):
            problems.append(f"missing output {o['file']}")
            continue
        if not os.path.isfile(meta_p):
            problems.append(f"missing metadata for {oid}")
            continue
        meta = _read_json(meta_p)
        src = meta.get("source_image") or {}
        src_p = src.get("path")
        out_sha = sha256_file(out_p)
        if out_sha != o["sha256"] or out_sha != meta.get("output_sha256"):
            problems.append(f"output hash mismatch {oid}")
        if not src_p or not os.path.isfile(src_p):
            problems.append(f"missing source crop for {oid}")
            continue
        src_sha = sha256_file(src_p)
        if src_sha != o["source_sha256"] or src_sha != meta.get("source_sha256") or src_sha != src.get("sha256"):
            problems.append(f"source hash mismatch {oid}")
        if meta.get("source_crop_id") != o.get("source_crop_id") or meta.get("run_id") != man.get("run_id"):
            problems.append(f"metadata does not match the manifest for {oid}")
        for k, v in FIXED_POLICY.items():
            if meta.get(k) != v:
                problems.append(f"{oid}: metadata {k}={meta.get(k)!r}, expected {v!r}")
        items.append({"output_id": oid, "output_file": o["file"], "output_path": out_p, "output_sha256": out_sha,
                      "source_crop_id": o["source_crop_id"], "source_path": os.path.abspath(src_p), "source_sha256": src_sha,
                      "direction": short_direction(o["direction"]), "direction_label": o["direction"],
                      "checkpoint_sha256": meta.get("checkpoint_sha256"), "checkpoint_file": (meta.get("checkpoint") or {}).get("file"),
                      "repository_commit": meta.get("repository_commit"), "meta_file": f"meta/{oid}.json",
                      "meta_sha256": sha256_file(meta_p),
                      "similarity_warning": bool(meta.get("coarse_similarity_to_training_crop")),
                      "min_dhash_bits_to_training_crop": meta.get("min_dhash_bits_to_training_crop"),
                      "source_review_status": meta.get("source_review_status"),
                      "source_visual_group_id": meta.get("source_visual_group_id"),
                      "original_source_frame": src.get("original_source_frame"),
                      "original_source_frame_sha256": src.get("original_source_frame_sha256")})
    ck = man.get("checkpoints") or {}
    for it in items:
        if it["checkpoint_sha256"] != (ck.get(it["direction"]) or {}).get("sha256"):
            problems.append(f"{it['output_id']}: checkpoint hash differs from the run manifest")
    if len({i["output_id"] for i in items}) != len(items):
        problems.append("duplicate output ids")
    if problems:
        raise ReviewError(problems)
    return {"infer_dir": infer_dir, "manifest": man, "manifest_sha256": sha256_file(man_p), "items": items}


# ----------------------------------------------------------------- automated QC indicators (assist only)
def _grey(a: np.ndarray) -> np.ndarray:
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def _load_rgb(path: str, size: Optional[tuple] = None) -> np.ndarray:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if size and im.size != size:
            im = im.resize(size, Image.BICUBIC)  # same resize the CycleGAN test transform used (load_size == crop_size)
        return np.asarray(im, dtype=np.float64)


def _edge_density(g: np.ndarray) -> float:
    gx = np.zeros_like(g)
    gy = np.zeros_like(g)
    gx[:, 1:-1] = (g[:, 2:] - g[:, :-2]) / 2.0
    gy[1:-1, :] = (g[2:, :] - g[:-2, :]) / 2.0
    return float(np.mean(np.hypot(gx, gy) > EDGE_GRADIENT))


def _box(x: np.ndarray, k: int) -> np.ndarray:
    c = np.cumsum(np.cumsum(np.pad(x, ((1, 0), (1, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def mean_ssim(a: np.ndarray, b: np.ndarray, k: int = SSIM_WINDOW) -> float:
    """Mean SSIM of two grey images (0-255) with a k x k box window (Wang et al. 2004 constants)."""
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ma, mb = _box(a, k), _box(b, k)
    va = _box(a * a, k) - ma * ma
    vb = _box(b * b, k) - mb * mb
    cov = _box(a * b, k) - ma * mb
    s = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
    return float(np.mean(s))


def _spectrum(g: np.ndarray) -> tuple:
    p = np.abs(np.fft.fft2(g - g.mean())) ** 2
    fy = np.abs(np.fft.fftfreq(g.shape[0]))[:, None]
    fx = np.abs(np.fft.fftfreq(g.shape[1]))[None, :]
    return p, fy, fx


def high_frequency_share(g: np.ndarray) -> float:
    p, fy, fx = _spectrum(g)
    total = p.sum()
    return float(p[(fy >= HF_BAND) | (fx >= HF_BAND)].sum() / total) if total > 0 else 0.0


def grid_peak_ratio(g: np.ndarray) -> float:
    """Checkerboard indicator: mean power on the spectrum lines at 1/4 and 1/2 cycles/pixel divided by the mean power
    of the neighbouring lines (+-2 bins). About 1 for natural texture; larger when a regular 2/4-pixel grid is present."""
    p, _, _ = _spectrum(g)
    h, w = p.shape
    ratios = []
    for f in GRID_FREQS:
        for axis, n in ((0, h), (1, w)):
            i = int(round(f * n)) % n
            line = p[i, :] if axis == 0 else p[:, i]
            nb = [(i + d) % n for d in (-2, -1, 1, 2) if (i + d) % n not in (0, i)]
            ref = np.mean([np.mean(p[j, :] if axis == 0 else p[:, j]) for j in nb])
            ratios.append(float(np.mean(line) / ref) if ref > 0 else 0.0)
    return float(max(ratios))


def dhash_bits(path: str) -> int:
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (a[:, 1:] > a[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def _r(x: float, n: int = 4) -> float:
    return float(round(float(x), n))


def compute_indicators(source_path: str, output_path: str) -> Dict[str, Any]:
    out = _load_rgb(output_path)
    src = _load_rgb(source_path, size=(out.shape[1], out.shape[0]))
    go, gs = _grey(out), _grey(src)
    so, ss = float(go.std()), float(gs.std())
    eo, es = _edge_density(go), _edge_density(gs)
    hfo, hfs = high_frequency_share(go), high_frequency_share(gs)
    gpo, gps = grid_peak_ratio(go), grid_peak_ratio(gs)
    rgb_delta = out.reshape(-1, 3).mean(0) - src.reshape(-1, 3).mean(0)
    chroma = rgb_delta - rgb_delta.mean()  # brightness-independent part of the mean colour change
    return {
        "output_pixel_std": _r(so, 3), "source_pixel_std": _r(ss, 3),
        "brightness_difference": _r(go.mean() - gs.mean(), 3),
        "contrast_ratio": _r(so / ss, 4) if ss > 0 else None,
        "output_edge_density": _r(eo), "source_edge_density": _r(es), "edge_density_difference": _r(eo - es),
        "output_high_frequency_share": _r(hfo, 5), "source_high_frequency_share": _r(hfs, 5),
        "high_frequency_ratio": _r(hfo / hfs, 4) if hfs > 0 else None,
        "output_grid_peak_ratio": _r(gpo, 4), "source_grid_peak_ratio": _r(gps, 4),
        "structural_difference": _r(1.0 - mean_ssim(go, gs), 4),
        "mean_rgb_delta": [_r(v, 3) for v in rgb_delta], "chroma_shift": _r(float(np.linalg.norm(chroma)), 3),
        "output_shape": [int(out.shape[0]), int(out.shape[1]), 3],
        "source_resized_for_comparison": f"bicubic to {out.shape[1]}x{out.shape[0]}",
    }


def attention_flags(ind: Dict[str, Any]) -> List[str]:
    f = []
    so, ss = ind["output_pixel_std"], ind["source_pixel_std"]
    if so < 12 or (ss > 0 and so < 0.35 * ss):
        f.append("NEAR_UNIFORM_OUTPUT")
    elif ss > 0 and so < 0.60 * ss:
        f.append("LOW_VARIATION_OUTPUT")
    if ind["source_edge_density"] >= 0.02 and ind["output_edge_density"] < 0.40 * ind["source_edge_density"]:
        f.append("LOW_EDGE_CONTENT")
    if ind["structural_difference"] > 0.75:
        f.append("HIGH_STRUCTURAL_DIFFERENCE")
    if ind["output_grid_peak_ratio"] > 2.0 and ind["output_grid_peak_ratio"] > 1.5 * ind["source_grid_peak_ratio"]:
        f.append("CHECKERBOARD_PATTERN")
    if ind["high_frequency_ratio"] is not None and ind["high_frequency_ratio"] > 2.0:
        f.append("HIGH_FREQUENCY_EXCESS")
    if ind["chroma_shift"] > 20:
        f.append("COLOUR_SHIFT")
    if abs(ind["brightness_difference"]) > 40:
        f.append("BRIGHTNESS_SHIFT")
    return f


OUTLIER_KEYS = ("output_pixel_std", "brightness_difference", "contrast_ratio", "edge_density_difference",
                "output_grid_peak_ratio", "high_frequency_ratio", "structural_difference", "chroma_shift")


def run_outliers(indicators: Dict[str, Dict[str, Any]]) -> Dict[str, List[str]]:
    """Per output: indicators more than 3.5 robust z-scores from the run median (median / 1.4826*MAD)."""
    out: Dict[str, List[str]] = {k: [] for k in indicators}
    for key in OUTLIER_KEYS:
        vals = {k: v[key] for k, v in indicators.items() if v.get(key) is not None}
        if len(vals) < 5:
            continue
        arr = np.array(list(vals.values()), dtype=float)
        med = float(np.median(arr))
        mad = float(np.median(np.abs(arr - med))) * 1.4826
        if mad <= 0:
            continue
        for k, v in vals.items():
            if abs(v - med) / mad > 3.5:
                out[k].append(key)
    return out


def duplicate_checks(items: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_sha: Dict[str, List[str]] = {}
    for it in items:
        by_sha.setdefault(it["output_sha256"], []).append(it["output_id"])
    hashes = {it["output_id"]: dhash_bits(it["output_path"]) for it in items}
    res = {}
    for it in items:
        oid = it["output_id"]
        others = [(bin(hashes[oid] ^ h).count("1"), o) for o, h in hashes.items() if o != oid]
        dist, nearest = min(others) if others else (None, None)
        res[oid] = {"exact_duplicate_of": sorted(o for o in by_sha[it["output_sha256"]] if o != oid),
                    "min_dhash_bits_to_other_output": dist, "nearest_output_by_dhash": nearest}
    return res


def qc_for_run(items: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    ind = {it["output_id"]: compute_indicators(it["source_path"], it["output_path"]) for it in items}
    dup = duplicate_checks(items)
    outl = run_outliers(ind)
    res = {}
    for it in items:
        oid = it["output_id"]
        flags = attention_flags(ind[oid])
        d = dup[oid]
        if d["exact_duplicate_of"]:
            flags.append("EXACT_DUPLICATE_OUTPUT")
        if d["min_dhash_bits_to_other_output"] is not None and d["min_dhash_bits_to_other_output"] <= 4:
            flags.append("NEAR_DUPLICATE_OUTPUT")
        if outl[oid]:
            flags.append("RUN_OUTLIER")
        res[oid] = {"indicators": {**ind[oid], **d}, "run_outlier_indicators": outl[oid],
                    "attention_flags": flags, "near_uniform_output": "NEAR_UNIFORM_OUTPUT" in flags,
                    "duplicate_output": bool(d["exact_duplicate_of"]),
                    "prior_visual_observation": PRIOR_OBSERVATIONS.get(it["source_crop_id"]),
                    "is_realism_score": False, "decision": None}
    return res


# ----------------------------------------------------------------- manifest and page
def _rel(path: str, start: str) -> str:
    return os.path.relpath(path, start).replace("\\", "/")


def build_manifest(run: Dict[str, Any], qc: Dict[str, Dict[str, Any]], review_dir: str, created_at: str) -> Dict[str, Any]:
    man = run["manifest"]
    items = []
    for it in run["items"]:
        q = qc[it["output_id"]]
        items.append({
            **FIXED_POLICY, "run_id": man["run_id"], "output_id": it["output_id"], "direction": it["direction"],
            "direction_label": it["direction_label"], "source_crop_id": it["source_crop_id"],
            "source_sha256": it["source_sha256"], "source_file": _rel(it["source_path"], review_dir),
            "original_source_frame": it["original_source_frame"],
            "original_source_frame_sha256": it["original_source_frame_sha256"],
            "checkpoint_file": it["checkpoint_file"], "checkpoint_sha256": it["checkpoint_sha256"],
            "output_file": _rel(it["output_path"], review_dir), "output_sha256": it["output_sha256"],
            "inference_metadata_file": _rel(os.path.join(run["infer_dir"], *it["meta_file"].split("/")), review_dir),
            "inference_metadata_sha256": it["meta_sha256"], "repository_commit": it["repository_commit"],
            "similarity_warning": it["similarity_warning"],
            "min_dhash_bits_to_training_crop": it["min_dhash_bits_to_training_crop"],
            "source_review_status": it["source_review_status"],
            "automated_qc_indicators": q["indicators"], "automated_qc_attention_flags": q["attention_flags"],
            "automated_qc_run_outlier_indicators": q["run_outlier_indicators"],
            "prior_visual_observation": q["prior_visual_observation"],
            "human_review_status": PENDING, "human_decision": None,
        })
    counts = {d: sum(1 for i in items if i["direction"] == d) for d in ("G_A", "G_B")}
    return {
        "schema": 1, "package": os.path.basename(review_dir), "created_at": created_at, "purpose": PURPOSE,
        "synthetic": True, "production_validated": False, "training_eligible": False, "evaluation_eligible": False,
        "production_use_allowed": False, "label_source": "none", "generator": "CycleGAN",
        "data_classification": "POC_SYNTHETIC_WORKING_DATA", "derived_from_run": man["run_id"],
        "run_id": man["run_id"], "demo_run_id": man.get("demo_run_id"),
        "inference_manifest_file": _rel(os.path.join(run["infer_dir"], INFER_MANIFEST), review_dir),
        "inference_manifest_sha256": run["manifest_sha256"],
        "checkpoints": man.get("checkpoints"), "repository_commit": (man.get("repository") or {}).get("commit"),
        "output_count": len(items), "counts_by_direction": counts, "images_copied": False,
        "human_review_status": PENDING, "human_decisions_recorded": 0, "allowed_decisions": list(DECISIONS),
        "rejection_requires_notes": True, "export_fields": list(EXPORT_FIELDS),
        "decision_effect": "A human decision only controls whether an output may be SHOWN in the client demo. It never "
                           "changes training, evaluation or production eligibility.",
        "automated_qc": {"notice": INDICATOR_NOTICE, "is_realism_score": False, "produces_decisions": False,
                         "parameters": {"edge_gradient": EDGE_GRADIENT, "ssim_window": SSIM_WINDOW,
                                        "high_frequency_band_cycles_per_pixel": HF_BAND,
                                        "grid_frequencies_cycles_per_pixel": list(GRID_FREQS)},
                         "attention_rules": ATTENTION_RULES},
        "limitations": list(man.get("limitations") or []),
        "items": items,
    }


_DECISION_HELP = {
    "DEMO_SHORTLIST": "may be shown in the client demo as a CycleGAN PoC example",
    "REJECT_ARTIFACT": "visible checkerboard, stripes, noise or other generator artifact",
    "REJECT_COLLAPSE": "output collapsed (flat, grey, near-uniform or texture-only)",
    "REJECT_CONTENT_LOSS": "blade structure or scene content lost or distorted",
    "REJECT_UNCLEAR": "cannot judge what the output shows",
    "NEEDS_DISCUSSION": "needs a second opinion before any decision",
}


def review_page_html(manifest: Dict[str, Any]) -> str:
    e = _html.escape
    rows = []
    for n, it in enumerate(manifest["items"], 1):
        ind = it["automated_qc_indicators"]
        flags = it["automated_qc_attention_flags"]
        sim = ("<span class='warn'>SIMILARITY WARNING: coarse similarity to a training crop "
               f"(dHash {e(str(it['min_dhash_bits_to_training_crop']))} bits)</span>") if it["similarity_warning"] else \
              "similarity warning: none"
        prior = (f"<div class='prior'>Earlier visual note (not a decision): {e(it['prior_visual_observation'])}</div>"
                 if it["prior_visual_observation"] else "")
        opts = "".join(
            f"<label title='{e(_DECISION_HELP[d])}'><input type='radio' name='d_{e(it['output_id'])}' value='{d}'> {d}</label><br>"
            for d in DECISIONS)
        qc_rows = "".join(f"<tr><td>{e(k)}</td><td>{e(json.dumps(ind[k]))}</td></tr>" for k in (
            "output_pixel_std", "source_pixel_std", "brightness_difference", "contrast_ratio", "edge_density_difference",
            "output_grid_peak_ratio", "source_grid_peak_ratio", "high_frequency_ratio", "structural_difference",
            "chroma_shift", "min_dhash_bits_to_other_output", "exact_duplicate_of"))
        rows.append(
            f"<div class='item' data-output-id='{e(it['output_id'])}' data-crop-id='{e(it['source_crop_id'])}' "
            f"data-direction='{e(it['direction'])}'>"
            f"<h3>{n}. {e(it['direction'])} ({e(it['direction_label'])})</h3>"
            f"<table class='pair'><tr><th>Original</th><th>CycleGAN output</th></tr><tr>"
            f"<td><img src='{e(it['source_file'])}' width='320' alt='original {e(it['source_crop_id'])}'></td>"
            f"<td><img src='{e(it['output_file'])}' width='320' alt='output {e(it['output_id'])}'></td></tr></table>"
            f"<div>source crop ID: <code>{e(it['source_crop_id'])}</code><br>output ID: <code>{e(it['output_id'])}</code><br>"
            f"output sha256: <code>{e(it['output_sha256'])}</code><br>source review status: {e(str(it['source_review_status']))}"
            f"<br>{sim}</div>{prior}"
            f"<details><summary>Automated QC indicators (assist only, not a realism score)"
            f"{' - attention: ' + e(', '.join(flags)) if flags else ' - no attention flags'}</summary>"
            f"<table class='qc'>{qc_rows}</table></details>"
            f"<fieldset><legend>Human review decision (required)</legend>{opts}"
            f"<label>Notes (required for every REJECT_*):<br><textarea rows='2' cols='70' "
            f"name='n_{e(it['output_id'])}'></textarea></label></fieldset></div>")
    meta = {"package": manifest["package"], "run_id": manifest["run_id"],
            "inference_manifest_sha256": manifest["inference_manifest_sha256"],
            "decisions": list(DECISIONS), "rejections": list(REJECTIONS), "fields": list(EXPORT_FIELDS),
            "reserved_reviewers": sorted(RESERVED_REVIEWERS)}
    script = """
const META = %s;
function exportDecisions() {
  const reviewer = document.getElementById('reviewer').value.trim();
  const problems = [];
  if (reviewer.length < 2 || !/[A-Za-z]/.test(reviewer) || META.reserved_reviewers.includes(reviewer.toLowerCase()))
    problems.push('Enter your full name as reviewer.');
  const reviewedAt = new Date().toISOString();
  const decisions = [];
  document.querySelectorAll('.item').forEach(function (el) {
    const id = el.dataset.outputId;
    const sel = el.querySelector('input[type=radio]:checked');
    const notes = el.querySelector('textarea').value.trim();
    if (!sel) { problems.push('No decision for ' + id); return; }
    if (META.rejections.includes(sel.value) && !notes) problems.push('Notes are required for ' + sel.value + ' on ' + id);
    decisions.push({reviewer: reviewer, reviewed_at: reviewedAt, run_id: META.run_id, source_crop_id: el.dataset.cropId,
                    output_id: id, direction: el.dataset.direction, decision: sel.value, notes: notes});
  });
  const box = document.getElementById('problems');
  if (problems.length) { box.textContent = problems.join('\\n'); return; }
  box.textContent = '';
  const out = {schema: 1, kind: 'CYCLEGAN_DEMO_HUMAN_REVIEW', package: META.package, run_id: META.run_id,
               inference_manifest_sha256: META.inference_manifest_sha256, purpose: 'DEMO_EXPERIMENT_ONLY',
               decisions: decisions};
  const blob = new Blob([JSON.stringify(out, null, 2)], {type: 'application/json'});
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  a.download = 'cyclegan_demo_review_' + META.run_id + '_' + reviewedAt.replace(/[:.]/g, '-') + '.json';
  a.click();
}
""" % json.dumps(meta)
    return (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        f"<title>{BANNER_1} - human visual QC</title><style>"
        "body{font-family:sans-serif;margin:16px}h1{color:#b00}.wm{position:fixed;top:40%;left:5%;font-size:60px;"
        "color:rgba(200,0,0,.10);transform:rotate(-20deg);pointer-events:none;z-index:9}.item{border:1px solid #bbb;"
        "padding:8px;margin:12px 0}.warn{color:#b00;font-weight:bold}.prior{color:#844;margin:4px 0}"
        "table.qc td{font-size:12px;padding:1px 6px}#problems{color:#b00;white-space:pre-line}"
        ".bar{position:sticky;top:0;background:#fff;padding:6px;border-bottom:2px solid #b00;z-index:10}</style>"
        "</head><body><div class='wm'>DEMO EXPERIMENT ONLY - NOT PRODUCTION VALIDATED</div>"
        f"<h1>{BANNER_1}<br>{BANNER_2}</h1>"
        f"<p>Run <code>{e(manifest['run_id'])}</code>. All {manifest['output_count']} outputs are shown in inference order "
        f"({manifest['counts_by_direction']['G_A']} G_A healthy-&gt;erosion style, {manifest['counts_by_direction']['G_B']} "
        "G_B erosion-&gt;healthy style). None is pre-selected, ranked or hidden. Every output is synthetic, has no labels "
        "and is not training, evaluation or production eligible. Your decision only says whether an output may be "
        "<b>shown</b> in the client demo; it cannot change eligibility.</p>"
        f"<p><b>{e(INDICATOR_NOTICE)}</b></p>"
        "<p>Inputs are pilot candidate crops (PILOT_NOT_VERIFIED) from one turbine and one video. Not evidence of real "
        "erosion generation.</p>"
        "<div class='bar'><label>Reviewer (full name): <input id='reviewer' size='30'></label> "
        "<button onclick='exportDecisions()'>Export decisions JSON</button><div id='problems'></div></div>"
        + "".join(rows) + f"<script>{script}</script></body></html>")


# ----------------------------------------------------------------- build (write-once)
def build_package(infer_dir: str, review_dir: str, created_at: Optional[str] = None) -> Dict[str, Any]:
    review_dir = os.path.abspath(review_dir)
    infer_dir = os.path.abspath(infer_dir)
    if os.path.commonpath([review_dir, infer_dir]) == infer_dir:
        raise ReviewError(["the review package must be outside the inference run folder"])
    if os.path.exists(os.path.join(review_dir, DEMO_MANIFEST)):
        raise ReviewError([f"review package already exists and is fixed: {review_dir}"])
    run = load_run(infer_dir)
    qc = qc_for_run(run["items"])
    created_at = created_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
    manifest = build_manifest(run, qc, review_dir, created_at)
    os.makedirs(review_dir, exist_ok=True)
    _write_new(os.path.join(review_dir, POC_MARKER), _json({
        "poc": True, "purpose": PURPOSE, "stage": "CYCLEGAN_CLIENT_DEMO_HUMAN_REVIEW",
        "data_classification": "POC_SYNTHETIC_WORKING_DATA", "derived_from_run": manifest["run_id"],
        "not_ground_truth": True, "not_training_data": True, "not_evaluation_data": True, "not_holdout": True,
        "not_inspection_result": True}))
    _write_new(os.path.join(review_dir, QC_FILE), _json({
        "run_id": manifest["run_id"], "notice": INDICATOR_NOTICE, "is_realism_score": False, "produces_decisions": False,
        "attention_rules": ATTENTION_RULES, "items": {k: v for k, v in qc.items()}}))
    _write_new(os.path.join(review_dir, DEMO_MANIFEST), _json(manifest))
    _write_new(os.path.join(review_dir, INDEX), review_page_html(manifest))
    load_run(infer_dir)  # the inference run is re-verified after writing: still byte-identical
    return manifest


def load_package(review_dir: str) -> Dict[str, Any]:
    return _read_json(os.path.join(review_dir, DEMO_MANIFEST))


def verify_package(review_dir: str) -> List[str]:
    """Problems with the package or with the files it references (empty list = intact). READ-ONLY."""
    review_dir = os.path.abspath(review_dir)
    man = load_package(review_dir)
    problems = []
    ip = os.path.normpath(os.path.join(review_dir, man["inference_manifest_file"]))
    if not os.path.isfile(ip) or sha256_file(ip) != man["inference_manifest_sha256"]:
        problems.append("inference manifest missing or changed")
    for it in man["items"]:
        for kind in ("output", "source", "inference_metadata"):
            p = os.path.normpath(os.path.join(review_dir, it[f"{kind}_file"]))
            if not os.path.isfile(p):
                problems.append(f"{it['output_id']}: {kind} file missing")
            elif sha256_file(p) != it[f"{kind}_sha256"]:
                problems.append(f"{it['output_id']}: {kind} file changed")
        for k, v in FIXED_POLICY.items():
            if it.get(k) != v:
                problems.append(f"{it['output_id']}: {k} is {it.get(k)!r}")
    return problems


# ----------------------------------------------------------------- decisions (export validation / write-once import)
def _reviewer_ok(name: Any) -> bool:
    n = str(name or "").strip()
    return len(n) >= 2 and any(c.isalpha() for c in n) and n.lower() not in RESERVED_REVIEWERS


def _iso(ts: Any) -> bool:
    try:
        datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        return True
    except ValueError:
        return False


def validate_export(export: Dict[str, Any], manifest: Dict[str, Any], require_all: bool = True) -> List[Dict[str, Any]]:
    """Validated decision records (only the EXPORT_FIELDS), or ReviewError with every problem. READ-ONLY."""
    problems = []
    if not isinstance(export, dict) or not isinstance(export.get("decisions"), list):
        raise ReviewError(["export must be an object with a 'decisions' list"])
    if export.get("run_id") != manifest["run_id"]:
        problems.append("export run_id does not match the package")
    if export.get("inference_manifest_sha256") not in (None, manifest["inference_manifest_sha256"]):
        problems.append("export refers to another inference manifest")
    for k in FORBIDDEN_FIELDS:
        if k in export:
            problems.append(f"export may not set {k}")
    by_id = {it["output_id"]: it for it in manifest["items"]}
    seen, out = set(), []
    for n, d in enumerate(export["decisions"]):
        if not isinstance(d, dict):
            problems.append(f"decision {n} is not an object")
            continue
        oid = d.get("output_id")
        for k in FORBIDDEN_FIELDS:
            if k in d:
                problems.append(f"{oid}: a review decision cannot set {k}")
        extra = set(d) - set(EXPORT_FIELDS) - set(FORBIDDEN_FIELDS)
        if extra:
            problems.append(f"{oid}: unexpected fields {sorted(extra)}")
        missing = [k for k in EXPORT_FIELDS if k not in d]
        if missing:
            problems.append(f"{oid}: missing fields {missing}")
            continue
        it = by_id.get(oid)
        if it is None:
            problems.append(f"unknown output_id {oid!r}")
            continue
        if oid in seen:
            problems.append(f"duplicate decision for {oid}")
        seen.add(oid)
        if d["run_id"] != manifest["run_id"]:
            problems.append(f"{oid}: run_id mismatch")
        if d["source_crop_id"] != it["source_crop_id"]:
            problems.append(f"{oid}: source_crop_id mismatch")
        if d["direction"] != it["direction"]:
            problems.append(f"{oid}: direction mismatch")
        if d["decision"] not in DECISIONS:
            problems.append(f"{oid}: invalid decision {d['decision']!r}")
        if d["decision"] in REJECTIONS and not str(d.get("notes") or "").strip():
            problems.append(f"{oid}: notes are required for {d['decision']}")
        if not _reviewer_ok(d["reviewer"]):
            problems.append(f"{oid}: reviewer must be a named person")
        if not _iso(d["reviewed_at"]):
            problems.append(f"{oid}: reviewed_at is not an ISO date-time")
        out.append({k: d[k] for k in EXPORT_FIELDS})
    if require_all:
        absent = sorted(set(by_id) - seen)
        if absent:
            problems.append(f"no decision for {len(absent)} output(s): {absent[:5]}")
    if len({str(d.get('reviewer')).strip() for d in out}) > 1:
        problems.append("one export must come from one reviewer")
    if problems:
        raise ReviewError(problems)
    return out


def review_records(review_dir: str) -> List[Dict[str, Any]]:
    d = os.path.join(review_dir, REVIEW_DIR)
    if not os.path.isdir(d):
        return []
    return [_read_json(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.startswith("review_") and f.endswith(".json")]


def import_export(review_dir: str, export_path: str, imported_at: Optional[str] = None) -> Dict[str, Any]:
    """Store one validated export write-once. The demo manifest is never rewritten. Eligibility stays false."""
    review_dir = os.path.abspath(review_dir)
    problems = verify_package(review_dir)
    if problems:
        raise ReviewError(problems)
    manifest = load_package(review_dir)
    export = _read_json(export_path)
    decisions = validate_export(export, manifest)
    d = os.path.join(review_dir, REVIEW_DIR)
    os.makedirs(d, exist_ok=True)
    n = len(review_records(review_dir)) + 1
    rec = {"schema": 1, "record": n, "run_id": manifest["run_id"], "package": manifest["package"],
           "imported_at": imported_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "export_file_sha256": sha256_file(export_path), "reviewer": decisions[0]["reviewer"] if decisions else None,
           "decisions": decisions, **{k: v for k, v in FIXED_POLICY.items()},
           "decision_effect": manifest["decision_effect"]}
    _write_new(os.path.join(d, f"review_{n:03d}.json"), _json(rec))
    return rec


def review_status(review_dir: str) -> Dict[str, Any]:
    """Read-only status. The latest imported record applies; with none, every item is PENDING. Eligibility is fixed."""
    manifest = load_package(review_dir)
    recs = review_records(review_dir)
    latest = {d["output_id"]: d for d in (recs[-1]["decisions"] if recs else [])}
    items = []
    for it in manifest["items"]:
        d = latest.get(it["output_id"])
        items.append({"output_id": it["output_id"], "direction": it["direction"], "source_crop_id": it["source_crop_id"],
                      "human_review_status": "REVIEWED" if d else PENDING, "decision": d["decision"] if d else None,
                      **FIXED_POLICY})
    counts = {k: sum(1 for i in items if i["decision"] == k) for k in DECISIONS}
    return {"run_id": manifest["run_id"], "items": items, "review_records": len(recs),
            "human_decisions_recorded": sum(1 for i in items if i["decision"]), "decision_counts": counts,
            "pending": sum(1 for i in items if i["decision"] is None), "package_problems": verify_package(review_dir),
            **FIXED_POLICY}


# ----------------------------------------------------------------- CLI
def _default_dirs() -> Dict[str, str]:
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    poc = os.path.join(here, "gan_data", "cyclegan_poc")
    return {"infer": os.path.join(poc, "demo_infer_cgdemo_20261115T144909Z"),
            "review": os.path.join(poc, "demo_review_cgdemo_20261115T144909Z")}


def main(argv: Optional[List[str]] = None) -> int:
    dd = _default_dirs()
    ap = argparse.ArgumentParser(prog="python -m gan.poc.cyclegan_review", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--infer-dir", default=dd["infer"])
    b.add_argument("--review-dir", default=dd["review"])
    for name in ("validate", "import"):
        p = sub.add_parser(name)
        p.add_argument("export")
        p.add_argument("--review-dir", default=dd["review"])
    s = sub.add_parser("status")
    s.add_argument("--review-dir", default=dd["review"])
    a = ap.parse_args(argv)
    try:
        if a.cmd == "build":
            m = build_package(a.infer_dir, a.review_dir)
            flagged = {i["output_id"]: i["automated_qc_attention_flags"] for i in m["items"] if i["automated_qc_attention_flags"]}
            print(json.dumps({"review_dir": os.path.abspath(a.review_dir), "items": m["output_count"],
                              "counts_by_direction": m["counts_by_direction"], "attention_flagged": flagged,
                              "human_decisions_recorded": 0}, indent=2))
        elif a.cmd == "validate":
            ds = validate_export(_read_json(a.export), load_package(a.review_dir))
            print(json.dumps({"valid": True, "decisions": len(ds)}, indent=2))
        elif a.cmd == "import":
            r = import_export(a.review_dir, a.export)
            print(json.dumps({"imported_record": r["record"], "decisions": len(r["decisions"])}, indent=2))
        else:
            st = review_status(a.review_dir)
            print(json.dumps({k: v for k, v in st.items() if k != "items"}, indent=2))
            return 0 if not st["package_problems"] else 2
    except ReviewError as ex:
        print(json.dumps({"error": "REVIEW_INVALID", "problems": ex.problems}, indent=2), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
