"""SYNGEN V2 - review imports (write-once) and the clean V2 pilot package (POC_DEMO_NOT_PRODUCTION). No training.

import-review      SYNGEN_V2_PHASE1_REVIEW export      -> phase1b_mask_blend/review_records/review_001.json (locked)
import-convention  LABEL_CONVENTION_REVIEW export      -> guideline_v2/proposal/BLADE_DEFECT_LABEL_GUIDELINE_V2_PROPOSAL.json (+ .md, locked)
build-pilot        accepted candidates only            -> v2_pilot/ (re-verified images, masks, mask-derived tight YOLO labels, manifest)
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from typing import Any, Dict, List

import cv2
import numpy as np

from .. import synthetic_labels as sl
from ..yolo_retrain import _named_human
from . import ab_poc as ab
from . import syngen_v2_phase1 as p1

PROPOSAL_ID = "BLADE_DEFECT_LABEL_GUIDELINE_V2_PROPOSAL"
ANSWER_VALUES = {q[0]: [c[0] for c in q[2]] for q in p1.QUESTIONS}


def _sha(p):
    return ab.sha256_file(p)


def _write_locked(path, obj):
    ab._write_new(path, ab._json(obj))
    ab._lock(path)


# ----------------------------------------------------------------- imports
def import_review(root: str, export_path: str) -> Dict[str, Any]:
    cd = os.path.join(root, "phase1b_mask_blend")
    man = ab._rj(os.path.join(cd, "phase1b_manifest.json"))
    ex = ab._rj(export_path)
    prob = []
    if ex.get("kind") != "SYNGEN_V2_PHASE1_REVIEW":
        prob.append("export kind must be SYNGEN_V2_PHASE1_REVIEW")
    if not _named_human(ex.get("reviewer")):
        prob.append("reviewer must be a named person")
    if not ab._iso(ex.get("exported_at")):
        prob.append("exported_at is not an ISO date-time")
    ids = set(man["candidates"])
    seen = []
    for d in ex.get("decisions") or []:
        if d.get("id") not in ids:
            prob.append(f"unknown candidate {d.get('id')!r}")
        if d.get("decision") not in p1.REVIEW_DECISIONS:
            prob.append(f"{d.get('id')}: invalid decision {d.get('decision')!r}")
        if d.get("decision") != "ACCEPT_FOR_POC" and not str(d.get("notes") or "").strip():
            prob.append(f"{d.get('id')}: a note is required for {d.get('decision')}")
        seen.append(d.get("id"))
    if len(seen) != len(set(seen)):
        prob.append("duplicate decisions")
    if set(seen) != ids:
        prob.append(f"missing decisions: {sorted(ids - set(seen))}")
    rd = os.path.join(cd, "review_records")
    if os.path.isdir(rd) and os.listdir(rd):
        prob.append("a review record already exists (write-once)")
    if prob:
        raise ab.AbPocError(prob)
    dec = sorted(({"id": d["id"], "decision": d["decision"], "notes": d.get("notes") or ""} for d in ex["decisions"]), key=lambda d: d["id"])
    rec = {"schema": 1, "record": 1, "kind": "SYNGEN_V2_PHASE1_REVIEW_RECORD", "imported_at": p1._now(), "export_file": os.path.basename(export_path),
           "export_sha256": _sha(export_path), "reviewer": ex["reviewer"].strip(), "exported_at": ex["exported_at"], "decisions": dec,
           "accepted": [d["id"] for d in dec if d["decision"] == "ACCEPT_FOR_POC"], "rejected": [d["id"] for d in dec if d["decision"] != "ACCEPT_FOR_POC"],
           "markers": p1.MARKERS, "training_use": "NONE_YET (POC workflow only; YOLO training not started)", "single_reviewer": True}
    os.makedirs(rd, exist_ok=True)
    _write_locked(os.path.join(rd, "review_001.json"), rec)
    return rec


def import_convention(root: str, export_path: str) -> Dict[str, Any]:
    gd = os.path.join(root, "guideline_v2")
    gm = ab._rj(os.path.join(gd, "guideline_manifest.json"))
    ex = ab._rj(export_path)
    prob = []
    if ex.get("kind") != "LABEL_CONVENTION_REVIEW" or ex.get("guideline") != p1.GUIDE_ID:
        prob.append("export is not a review of " + p1.GUIDE_ID)
    if not _named_human(ex.get("reviewer")):
        prob.append("reviewer must be a named person")
    for k, allowed in ANSWER_VALUES.items():
        if (ex.get("answers") or {}).get(k) not in allowed:
            prob.append(f"answer {k} missing or invalid")
    eids = {e["id"] for e in gm["examples"]}
    if {e.get("id") for e in ex.get("examples") or []} != eids:
        prob.append("examples do not match the guideline package")
    pd = os.path.join(gd, "proposal")
    if os.path.exists(os.path.join(pd, PROPOSAL_ID + ".json")):
        prob.append("the proposal is already recorded (write-once)")
    if prob:
        raise ab.AbPocError(prob)
    exs = {e["id"]: e for e in ex["examples"]}
    cat = {e["id"]: e["category"] for e in gm["examples"]}
    conv = {}
    for e in ex["examples"]:
        conv[e["convention"] or "NONE"] = conv.get(e["convention"] or "NONE", 0) + 1
    region_cases = sorted(i for i, e in exs.items() if e["convention"] == "A_REGION")
    prop = {"schema": 1, "id": PROPOSAL_ID, "status": "PROPOSAL_NOT_PRODUCTION_APPROVED", "supersedes_draft": p1.GUIDE_ID,
            "draft_status_unchanged": p1.GUIDE_STATUS, "recorded_at": p1._now(), "purpose": "POC_DEMO_NOT_PRODUCTION",
            "based_on_review": {"file": os.path.basename(export_path), "sha256": _sha(export_path), "reviewer": ex["reviewer"], "role": ex.get("role"),
                                "exported_at": ex["exported_at"], "single_reviewer": True, "domain_expert_reviewed": False},
            "reviewer_answers": ex["answers"],
            "convention": {
                "brown_streaks": "EROSION",
                "tile_rule": "KEEP_CLIPPED_PARTS",
                "min_box_px": 12,
                "box_styles": "REGION and TIGHT remain DISTINCT styles (reviewer answer A_AND_B_SEPARATE); they are never mixed under one label set",
                "preferred_style_for_clearly_localised_erosion": "B_TIGHT",
                "preferred_style_basis": f"per-example preferences: {conv} - most reviewed erosion examples preferred tight boxes"},
            "flags": {"EX02": "EXPERT_REVIEW_NEEDED (reviewer: CANNOT_TELL; illustration boxes hit trees, not the defect)",
                      "EX04": f"CORROSION per reviewer, although the crop was a two-reviewer erosion consensus crop ({cat.get('EX04')})",
                      "region_style_cases": {"ids": region_cases, "rule": "REVIEW_BEFORE_CONVERSION"},
                      "category_disagreement": sorted(i for i in exs if cat[i] == "LIKELY_CORROSION_OR_STAINING" and exs[i]["classification"] == "EROSION")},
            "existing_labels": {"frozen_ab_labels_converted": False, "rule": "no automatic conversion of the frozen A/B labels (region-style); any "
                                "re-labelling is a separate, human, write-once step"},
            "per_example": [{**exs[i], "category": cat[i]} for i in sorted(exs)],
            "open_points": ["a Suzlon blade/domain expert has not reviewed this proposal",
                            "a second independent reviewer is needed before the proposal can be approved",
                            "EX02 and the corrosion vs erosion boundary (EX04) need an expert",
                            "brown streaks = EROSION contradicts the production model, which calls most of them corrosion"]}
    os.makedirs(pd, exist_ok=True)
    _write_locked(os.path.join(pd, PROPOSAL_ID + ".json"), prop)
    md = [f"# {PROPOSAL_ID}", "", "**status: PROPOSAL_NOT_PRODUCTION_APPROVED** - POC_DEMO_NOT_PRODUCTION - one reviewer (ML engineer), no domain expert yet.", "",
          "| Item | Proposal |", "|---|---|", "| Brown streaks | EROSION |", "| Tile rule | KEEP_CLIPPED_PARTS (each clipped part >= 12 px) |",
          "| Minimum box | 12 px |", "| Box styles | REGION and TIGHT stay distinct label styles |",
          "| Preferred for clearly localised erosion | B_TIGHT |", "", f"Per-example preferences: {conv}.", "",
          "Flags: EX02 expert review needed; EX04 corrosion; region-style cases " + ", ".join(region_cases) + " review before any conversion.", "",
          "The frozen A/B labels are NOT converted."]
    ab._write_new(os.path.join(pd, PROPOSAL_ID + ".md"), "\n".join(md) + "\n")
    return prop


# ----------------------------------------------------------------- clean pilot package
def build_pilot(root: str) -> Dict[str, Any]:
    cd = os.path.join(root, "phase1b_mask_blend")
    rec = ab._rj(os.path.join(cd, "review_records", "review_001.json"))
    pd = os.path.join(root, "v2_pilot")
    if os.path.exists(pd):
        raise ab.AbPocError(["v2_pilot already exists (write-once)"])
    ev = p1.eval_frames()
    ev_t = [ab.frame_time_s(n) for n in ev]
    tf = p1.training_frames()
    items, prob = [], []
    for cid in rec["accepted"]:
        d = os.path.join(cd, "candidates", cid)
        m = ab._rj(os.path.join(d, "meta.json"))
        chk = {}
        for f, key in (("synthetic.png", m["output"]["sha256_png"]), ("source.png", m["source"]["source_crop_sha256_png"]),
                       ("mask.png", m["mask"]["sha256_png"]), ("donor_patch.png", m["erosion_patch"]["patch_sha256_png"])):
            chk[f] = _sha(os.path.join(d, f)) == key
        syn = cv2.imread(os.path.join(d, "synthetic.png"), cv2.IMREAD_COLOR)
        src = cv2.imread(os.path.join(d, "source.png"), cv2.IMREAD_COLOR)
        mask = cv2.imread(os.path.join(d, "mask.png"), cv2.IMREAD_GRAYSCALE)
        vals = sorted(np.unique(mask).tolist())
        chk["mask_binary"] = vals in ([0, 255],)
        chk["mask_pixels_match_meta"] = int((mask > 0).sum()) == m["mask"]["pixels"]
        chk["outside_mask_identical"] = p1.outside_identical(src, syn, mask)
        chk["inside_mask_changed"] = not np.array_equal(src[mask > 0], syn[mask > 0])
        bx = p1.boxes_from_mask(mask)
        chk["boxes_rederived_equal_meta"] = sorted(bx["tight"]) == sorted(m["yolo"]["tight"]["boxes_px"])
        txt = p1.yolo_text(bx["tight"], p1.CROP, p1.CROP)
        try:
            sl.validate_yolo_text(txt, n_classes=5, expected_class_id=p1.EROSION_ID)
            chk["us_gan_03_tight"] = True
        except sl.LabelInvalid as e:
            chk["us_gan_03_tight"] = False
            prob.append(f"{cid}: {e.problems}")
        sf, df = m["source"]["frame"], m["erosion_patch"]["frame"]
        gap_s = min(abs(ab.frame_time_s(sf) - t) for t in ev_t)
        gap_d = min(abs(ab.frame_time_s(df) - t) for t in ev_t)
        chk["source_not_evaluation_frame"] = sf not in ev
        chk["patch_not_evaluation_frame"] = df not in ev
        chk["source_frame_in_frozen_training"] = sf in tf
        chk["patch_frame_in_frozen_training"] = df in tf
        chk["source_gap_to_eval_ge_5s"] = gap_s >= 5.0
        chk["patch_gap_to_eval_ge_5s"] = gap_d >= 5.0
        chk["source_frame_sha_matches_original"] = _sha(os.path.join(p1.at.ORIGINALS_DIR, sf)) == m["source"]["frame_sha256"]
        chk["patch_frame_sha_matches_original"] = _sha(os.path.join(p1.at.ORIGINALS_DIR, df)) == m["erosion_patch"]["frame_sha256"]
        bad = [k for k, v in chk.items() if not v]
        if bad:
            prob.append(f"{cid}: failed {bad}")
        items.append({"id": cid, "checks": chk, "meta": m, "tight_text": txt, "tight_boxes": bx["tight"], "dropped": bx["dropped_small_components"],
                      "gap_s": round(min(gap_s, gap_d), 2)})
    if prob:
        raise ab.AbPocError(prob, "V2_PILOT_CHECK_FAILED")
    os.makedirs(os.path.join(pd, "images"))
    os.makedirs(os.path.join(pd, "labels"))
    os.makedirs(os.path.join(pd, "masks"))
    rows = []
    for it in items:
        cid, m = it["id"], it["meta"]
        d = os.path.join(cd, "candidates", cid)
        ip, lp, mp = (os.path.join(pd, sub, cid + ext) for sub, ext in (("images", ".png"), ("labels", ".txt"), ("masks", ".png")))
        shutil.copyfile(os.path.join(d, "synthetic.png"), ip)
        shutil.copyfile(os.path.join(d, "mask.png"), mp)
        ab._write_new(lp, it["tight_text"])
        assert _sha(ip) == m["output"]["sha256_png"] and _sha(mp) == m["mask"]["sha256_png"]
        rows.append({"id": cid, "image": f"images/{cid}.png", "image_sha256": _sha(ip), "mask": f"masks/{cid}.png", "mask_sha256": _sha(mp),
                     "label": f"labels/{cid}.txt", "label_sha256": _sha(lp), "label_style": "B_TIGHT (one box per mask component >= 12 px)",
                     "label_source": "generation_mask", "boxes": len(it["tight_boxes"]), "boxes_px": it["tight_boxes"],
                     "dropped_small_mask_components": len(it["dropped"]), "size_class": m["mask"]["size_class"], "blade_position": m["mask"]["blade_position"],
                     "blend": m["blend"]["flag"], "qc_flags": m["qc"]["flags"], "source": {k: m["source"][k] for k in ("crop_id", "frame", "frame_sha256", "crop_xyxy")},
                     "erosion_patch": {k: m["erosion_patch"][k] for k in ("frame", "frame_sha256", "human_box_index", "patch_xyxy_in_frame")},
                     "min_gap_to_evaluation_s": it["gap_s"], "checks": it["checks"], "markers": p1.MARKERS, "synthetic": True,
                     "ground_truth": False, "evaluation_eligible": False, "human_review": "ACCEPT_FOR_POC (review_001, single reviewer)"})
    man = {"schema": 1, "kind": "SYNGEN_V2_PILOT_ACCEPTED_MANIFEST", "created_at": p1._now(), "markers": p1.MARKERS, "purpose": "POC_DEMO_NOT_PRODUCTION",
           "review_record": "phase1b_mask_blend/review_records/review_001.json", "review_record_sha256": _sha(os.path.join(cd, "review_records", "review_001.json")),
           "label_convention": f"{PROPOSAL_ID}: B_TIGHT for clearly localised erosion", "accepted_images": len(rows),
           "boxes_total": sum(r["boxes"] for r in rows), "boxes_by_image": {r["id"]: r["boxes"] for r in rows},
           "size_classes": {s: sum(1 for r in rows if r["size_class"] == s) for s in p1.SIZE_CLASSES},
           "blade_positions": sorted({r["blade_position"] for r in rows}), "distinct_sources": len({r["source"]["crop_id"] for r in rows}),
           "distinct_patch_frames": len({r["erosion_patch"]["frame"] for r in rows}),
           "evaluation_frames_used": 0, "min_gap_to_evaluation_s": min(r["min_gap_to_evaluation_s"] for r in rows),
           "rejected_excluded": rec["rejected"], "training_started": False, "items": rows}
    _write_locked(os.path.join(pd, "v2_pilot_manifest.json"), man)
    return man


if __name__ == "__main__":
    cmd, root = sys.argv[1], os.path.abspath(sys.argv[2])
    if cmd == "import-review":
        r = import_review(root, sys.argv[3])
        print(json.dumps({k: r[k] for k in ("accepted", "rejected", "reviewer", "export_sha256")}, indent=1))
    elif cmd == "import-convention":
        r = import_convention(root, sys.argv[3])
        print(json.dumps({k: r[k] for k in ("status", "convention", "flags", "existing_labels")}, indent=1))
    elif cmd == "build-pilot":
        r = build_pilot(root)
        print(json.dumps({k: v for k, v in r.items() if k != "items"}, indent=1))
