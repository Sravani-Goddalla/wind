"""Human review of candidate crops: blind review package, hash-chained verdict log, verification status.

Rules enforced here
  * Only a HUMAN reviewer can set a verdict. There is no default verdict, no bulk "accept", and no code path that derives a verdict from
    a model prediction. Reserved reviewer names (model, auto, system, yolo, ...) are refused.
  * Exactly five verdicts exist: healthy_blade_verified, erosion_blade_verified, other_defect, uncertain_unusable, not_blade.
  * The review package never contains defect predictions or the blade-hint confidence (the reviewer judges the pixels blind).
  * Verdicts are appended to a hash-chained JSONL log using the project's existing AuditLog class (annotation_review.AuditLog), in its own
    file under the crop-review workspace, so the existing annotation audit history stays byte-identical.
  * A crop counts as VERIFIED for a domain only when at least `required_reviewers` (default 2) different reviewers gave the same
    domain verdict under a non-draft guideline version. Everything else is pending / awaiting / conflict.
  * Nothing here creates trainA/trainB. `verified_domain_selection` returns crop ids in memory; materialising a dataset is a later step.
"""
from __future__ import annotations
import glob
import hashlib
import html
import json
import os
import random
import re
import shutil
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from annotation_review import RESERVED_REVIEWERS, AuditLog
from ..models import GanError
from ..poc.cyclegan_poc import dhash, hamming, load_bgr
from ..provenance import atomic_write_json, sha256_file, write_bytes
from . import candidates as cand

VERDICTS = ("healthy_blade_verified", "erosion_blade_verified", "other_defect", "uncertain_unusable", "not_blade")
DOMAIN_VERDICTS = {"healthy_blade_verified": "healthy_blade", "erosion_blade_verified": "erosion_blade"}
NOTES_REQUIRED = ("other_defect", "uncertain_unusable")
REQUIRED_REVIEWERS_DEFAULT = 2
AUDIT_REL = os.path.join("audit", "crop_review_log.jsonl")
EVENT_REVIEW, EVENT_PACKAGE = "crop_review", "package_created"
PACKAGE_SIZE_DEFAULT = 20
CONTEXT_WIDTH = 960
GUIDELINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "guidelines")
GUIDELINE_UNREGISTERED = "UNREGISTERED"
# FAIL CLOSED: a verdict counts toward verification only when it was recorded under a guideline whose status is on this allowlist.
# Anything else (project review pending, draft, unregistered, unknown, approval record missing or not matching the text) never counts.
APPROVED_STATUS = "APPROVED_BY_PROJECT"
PENDING_STATUS = "PROJECT_REVIEW_REQUIRED"
APPROVAL_UNVERIFIED = "APPROVAL_UNVERIFIED"
VERIFYING_GUIDELINE_STATUSES = (APPROVED_STATUS,)
# SYNTHETIC / TEST-ONLY approvals exist only so the approval code path can be exercised in throw-away test folders. They have their own
# status, which is deliberately NOT on the allowlist above: a test-only approval never makes a verdict count, never verifies a crop, never
# makes anything training eligible and never enables export. They are refused in the real guideline folder and the real audit log.
TEST_ONLY_STATUS = "TEST_ONLY"
APPROVAL_STATUSES = (APPROVED_STATUS, TEST_ONLY_STATUS)
SYNTHETIC_APPROVER_NAME = "SAMPLE APPROVER"
SYNTHETIC_APPROVER_ROLE = "TEST DATA ONLY"
SYNTHETIC_EVIDENCE_REF = "SYNTHETIC_TEST_APPROVAL_DO_NOT_USE"
SYNTHETIC_WARNING = "SYNTHETIC TEST APPROVAL - NOT A REAL APPROVAL - NEVER USE FOR VERIFICATION, EXPORT OR CYCLEGAN TRAINING"
REAL_GUIDELINE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "guidelines")  # the real folder; never redirected
REAL_REVIEW_ROOT = os.path.abspath(cand.gc._abs(cand.DEFAULT_ROOT_REL))  # the real crop-review workspace
ADJUDICATION_ROUND = 3
ADJUDICATION_MIN_NOTE = 10


class CropReviewError(GanError):
    code = "CROP_REVIEW_ERROR"


class NotVerified(GanError):
    code = "NOT_VERIFIED"


def audit_path(root: str) -> str:
    return os.path.join(root, AUDIT_REL)


def audit_log(root: str) -> AuditLog:
    return AuditLog(audit_path(root))


def package_dir(root: str, package_id: str) -> str:
    return os.path.join(root, "package", package_id)


def utc_iso(now: Optional[datetime] = None) -> str:
    return (now or datetime.now(timezone.utc)).astimezone(timezone.utc).isoformat(timespec="seconds")


def is_draft_guideline(version: str) -> bool:
    return version.strip().lower().startswith("draft")


def parse_front_matter(text: str) -> Dict[str, str]:
    """Read the simple `key: value` block between the first two `---` lines of a guideline file."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}
    out: Dict[str, str] = {}
    for line in lines[1:]:
        if line.strip() == "---":
            break
        if ":" in line:
            k, _, v = line.partition(":")
            out[k.strip()] = v.strip()
    return out


def guideline_info(version: str, directory: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Registered guideline for this version (status and SHA-256 of its exact text), or None if no file declares it.

    A file may only DECLARE `APPROVED_BY_PROJECT` (or the synthetic `TEST_ONLY`). It is honoured only when a separate, intact approval record
    of the same kind exists for this version whose guideline_sha256 equals the SHA-256 of the file as it is now; otherwise the status is
    APPROVAL_UNVERIFIED. A TEST_ONLY status is never honoured in the real guideline folder."""
    d = directory or GUIDELINE_DIR
    for p in sorted(glob.glob(os.path.join(d, "*.md"))):
        with open(p, encoding="utf-8") as f:
            fm = parse_front_matter(f.read())
        if fm.get("guideline_version") == version:
            info: Dict[str, Any] = {"version": version, "status": fm.get("guideline_status", "UNKNOWN"), "path": p, "sha256": sha256_file(p)}
            if info["status"] in APPROVAL_STATUSES:
                declared = info["status"]
                rec = load_approval_record(version, d)
                ok = (rec is not None and rec["guideline_sha256"] == info["sha256"]
                      and rec.get("approval_status", rec.get("approved_status")) == declared
                      and (declared == TEST_ONLY_STATUS) == is_synthetic_approval_record(rec)  # genuine and synthetic can never mix
                      and not (declared == TEST_ONLY_STATUS and is_real_guideline_dir(d)))  # never honoured in the real folder
                if not ok:
                    info["declared_status"], info["status"] = declared, APPROVAL_UNVERIFIED
                else:
                    info["approval"] = rec
                    if declared == TEST_ONLY_STATUS:
                        info["test_only"], info["warning"] = True, SYNTHETIC_WARNING
            return info
    return None


def counts_toward_verification(ev: Dict[str, Any]) -> bool:
    """FAIL CLOSED. A verdict counts only if it is not a draft AND its recorded guideline status is on the approved allowlist AND the
    guideline text hash was recorded. Events with no status, an unregistered or unknown version, or any pending status never count."""
    return (not ev.get("guideline_is_draft") and ev.get("guideline_status") in VERIFYING_GUIDELINE_STATUSES
            and bool(ev.get("guideline_sha256")))


def _same_dir(a: str, b: str) -> bool:
    return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))


def is_real_guideline_dir(directory: str) -> bool:
    return _same_dir(directory, REAL_GUIDELINE_DIR)


def is_real_review_root(root: str) -> bool:
    return _same_dir(root, REAL_REVIEW_ROOT)


def is_synthetic_approval_value(*values: Optional[str]) -> bool:
    """True if any value is (or contains) one of the reserved synthetic markers. Used to keep genuine and synthetic approvals apart."""
    for v in values:
        s = (v or "").strip().upper()
        if s in (SYNTHETIC_APPROVER_NAME, SYNTHETIC_APPROVER_ROLE, SYNTHETIC_EVIDENCE_REF) or any(
                m in s for m in ("SYNTHETIC", "DO_NOT_USE", "TEST DATA ONLY", "SAMPLE APPROVER")):
            return True
    return False


def is_synthetic_approval_record(rec: Dict[str, Any]) -> bool:
    return bool(rec.get("test_only") or rec.get("synthetic") or rec.get("approval_status") == TEST_ONLY_STATUS
                or is_synthetic_approval_value(rec.get("approver_name"), rec.get("approver_role"), rec.get("evidence_reference")))


def _norm_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (name or "").lower())


def same_person(a: str, b: str) -> bool:
    """Conservative identity check for reviewer names: equal after normalisation, or one is a prefix of the other (min 5 characters),
    so 'sravani' and 'Sravani Goddalla' are treated as the same person. A reviewer must never act as their own second reviewer."""
    na, nb = _norm_name(a), _norm_name(b)
    if not na or not nb:
        return False
    return na == nb or (min(len(na), len(nb)) >= 5 and (na.startswith(nb) or nb.startswith(na)))


def check_reviewer(reviewer: str) -> str:
    r = (reviewer or "").strip()
    if not r or r.lower() in RESERVED_REVIEWERS or "yolo" in r.lower():
        raise CropReviewError("a real human reviewer name is required (not empty / model / auto / system / yolo)")
    return r


# ----------------------------------------------------------------- package
def _evenly_spaced(n: int, size: int) -> List[int]:
    if size >= n:
        return list(range(n))
    if size == 1:
        return [0]
    return [int((i * (n - 1) / (size - 1)) + 0.5) for i in range(size)]


def select_package_crops(manifest: Dict[str, Any], size: int) -> List[str]:
    """Content-blind: groups ordered by time, evenly spaced; one crop per group (their first content-blind pick) before any second."""
    groups = [g for g in manifest["groups"] if g["selected_crop_ids"]]
    groups.sort(key=lambda g: (g["median_time_s"] if g["median_time_s"] is not None else 0.0, g["group_id"]))
    if not groups or size < 1:
        return []
    chosen: List[str] = []
    if size <= len(groups):
        chosen = [groups[i]["selected_crop_ids"][0] for i in _evenly_spaced(len(groups), size)]
    else:
        depth = 0
        while len(chosen) < size and depth < cand.PER_GROUP_MAX:
            for g in groups:
                if depth < len(g["selected_crop_ids"]) and len(chosen) < size:
                    chosen.append(g["selected_crop_ids"][depth])
            depth += 1
    return chosen


def _context_image(src_path: str, box: List[int]) -> Optional[bytes]:
    img = load_bgr(src_path)
    if img is None:
        return None
    h, w = img.shape[:2]
    s = CONTEXT_WIDTH / float(w)
    small = cv2.resize(img, (CONTEXT_WIDTH, int(round(h * s))), interpolation=cv2.INTER_AREA)
    x1, y1, x2, y2 = [int(round(v * s)) for v in box]
    cv2.rectangle(small, (x1, y1), (x2, y2), (0, 255, 255), 3)  # only the crop location; no overlays of any kind
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else None


def build_package(root: str, set_id: str, size: int = PACKAGE_SIZE_DEFAULT, now: Optional[datetime] = None) -> Dict[str, Any]:
    ver = cand.verify_candidate_set(root, set_id)
    if not ver["ok"]:
        raise CropReviewError("candidate set failed verification: " + "; ".join(ver["problems"][:3]))
    m = cand.load_manifest(root, set_id)
    ids = select_package_crops(m, size)
    if not ids:
        raise CropReviewError("no candidate crops to package")
    by_id = {r["crop_id"]: r for r in m["crops"]}
    mhash = sha256_file(cand.manifest_path(root, set_id))
    package_id = "pkg_" + set_id + "_" + hashlib.sha256((mhash + "|" + ",".join(ids)).encode()).hexdigest()[:8]
    pdir = package_dir(root, package_id)
    if os.path.exists(pdir):
        raise CropReviewError(f"package already exists: {pdir}")
    created = utc_iso(now)
    items = []
    for cid in ids:
        r = by_id[cid]
        src = os.path.join(cand.candidate_dir(root, set_id), *r["crop_file"].split("/"))
        dst_rel = f"crops/{cid}.png"
        os.makedirs(os.path.join(pdir, "crops"), exist_ok=True)
        shutil.copyfile(src, os.path.join(pdir, "crops", cid + ".png"))
        os.chmod(os.path.join(pdir, "crops", cid + ".png"), 0o444)
        ctx = _context_image(r["source_image_path"], r["crop_xyxy"])
        ctx_rel = f"context/{cid}.jpg"
        if ctx:
            write_bytes(os.path.join(pdir, "context", cid + ".jpg"), ctx, lock=True)
        items.append({"crop_id": cid, "crop_image": dst_rel, "context_image": ctx_rel if ctx else None,
                      "visual_group_id": r["visual_group_id"], "frame_name": r["frame_name"], "crop_xyxy": r["crop_xyxy"],
                      "source_sha256": r["source_sha256"], "crop_sha256": r["crop_sha256"], "crop_size": r["crop_size"]})
    package = {
        "schema": 1, "package_id": package_id, "set_id": set_id, "created_at": created, "candidate_manifest_sha256": mhash,
        "crop_count": len(items), "visual_groups_covered": len({i["visual_group_id"] for i in items}),
        "visual_groups_in_set": m["counts"]["visual_groups_with_candidates"], "allowed_verdicts": list(VERDICTS),
        "notes_required_for": list(NOTES_REQUIRED), "required_reviewers_for_verification": REQUIRED_REVIEWERS_DEFAULT,
        "defect_predictions_in_package": False, "blade_hint_confidence_in_package": False,
        "default_verdict": None, "preselected_verdicts": 0, "automatically_classified_crops": 0,
        "items": items,
    }
    # the reviewer-facing file carries NO prediction-derived field at all
    atomic_write_json(os.path.join(pdir, "review_items.json"), {"package_id": package_id, "allowed_verdicts": list(VERDICTS), "items": items}, lock=True)
    atomic_write_json(os.path.join(pdir, "package_manifest.json"), package, lock=True)
    write_bytes(os.path.join(pdir, "index.html"), render_html(package).encode("utf-8"), lock=True)
    write_bytes(os.path.join(pdir, "README.txt"), README.format(package_id=package_id, n=len(items)).encode("utf-8"), lock=True)
    # anchor the package in the hash chain BEFORE any review (a system event, not a verdict)
    audit_log(root).append({"type": EVENT_PACKAGE, "timestamp": created, "actor": "system", "package_id": package_id, "set_id": set_id,
                            "candidate_manifest_sha256": mhash, "crop_ids": ids, "crop_count": len(ids),
                            "note": "package created; no verdicts, no classification"})
    return package


README = """Crop review package {package_id}  ({n} crops)

Open index.html in a browser (no network is used). For each crop choose exactly ONE verdict; nothing is pre-selected.
  healthy_blade_verified   the whole 512x512 crop shows blade surface with no defect
  erosion_blade_verified   the crop shows blade-surface erosion
  other_defect            another defect or feature is visible (note required: what)
  uncertain_unusable      cannot decide / blurred / occluded (note required: why)
  not_blade               the crop is not blade surface (sky, tower, hub, ...)
Enter your real name and the APPROVED guideline version, then use "Download decisions (JSON)".
Record them with:  python -m gan.review.cli record-verdicts --package {package_id} --file <downloaded.json>
Model predictions are intentionally not shown. A crop counts as verified only after two independent reviewers agree.
"""

_CSS = """body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1c2330}
header{position:sticky;top:0;background:#1c2330;color:#fff;padding:10px 16px;z-index:5}
header label{margin-right:14px;font-size:14px}header input{padding:3px 6px}
.card{background:#fff;margin:12px 16px;padding:12px;border-radius:8px;border:1px solid #dde1e8}
.imgs{display:flex;gap:12px;flex-wrap:wrap;align-items:flex-start}.imgs img{border:1px solid #ccc;max-width:100%}
fieldset{border:1px solid #ccd;margin:8px 0}legend{font-weight:600}fieldset label{display:block;margin:3px 0}
textarea{width:100%;max-width:640px;height:3.2em}.meta{font-size:12px;color:#556}.err{color:#a00;font-weight:600}
button{padding:6px 14px;font-size:14px}"""

_JS = """const ITEMS=__IDS__,PKG=__PKG__,NOTES=__NOTES__,MINNOTE=__MINNOTE__,KEY='crop_review_'+PKG;
const $=id=>document.getElementById(id);
function state(){try{return JSON.parse(localStorage.getItem(KEY)||'{}')}catch(e){return {}}}
function save(s){try{localStorage.setItem(KEY,JSON.stringify(s))}catch(e){}}
function collect(){const s=state(),out=[];for(const id of ITEMS){const r=document.querySelector('input[name="v_'+id+'"]:checked');
 if(r){out.push({crop_id:id,verdict:r.value,notes:($('n_'+id).value||'').trim(),decided_at:(s[id]||{}).t||new Date().toISOString()})}}return out}
function update(){const d=collect();$('count').textContent=d.length+' of '+ITEMS.length+' decided'}
for(const id of ITEMS){for(const r of document.querySelectorAll('input[name="v_'+id+'"]')){r.addEventListener('change',()=>{const s=state();s[id]={t:new Date().toISOString(),v:r.value};save(s);update()})}
 $('n_'+id).addEventListener('input',update)}
$('dl').addEventListener('click',()=>{const msg=$('msg');msg.textContent='';
 const reviewer=$('reviewer').value.trim(),gv=$('guideline').value.trim(),d=collect();
 if(!reviewer){msg.textContent='Enter your name.';return}
 if(!gv){msg.textContent='Enter the guideline version.';return}
 if(!d.length){msg.textContent='Nothing decided yet.';return}
 for(const x of d){if(NOTES.includes(x.verdict)&&x.notes.length<MINNOTE){msg.textContent='A note is required for '+x.crop_id+' ('+x.verdict+').';return}}
 const blob=new Blob([JSON.stringify({package_id:PKG,reviewer:reviewer,guideline_version:gv,exported_at:new Date().toISOString(),decisions:d},null,2)],{type:'application/json'});
 const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='crop_decisions_'+reviewer.replace(/[^A-Za-z0-9_-]+/g,'_')+'.json';a.click()});
update();"""


def render_html(package: Dict[str, Any]) -> str:
    e = html.escape
    cards = []
    for n, it in enumerate(package["items"], 1):
        cid = e(it["crop_id"])
        bits = []
        if it.get("visual_group_id"):
            bits.append(f"visual group {e(it['visual_group_id'])}")
        if it.get("frame_name"):
            bits.append(f"frame {e(it['frame_name'])}")
        if it.get("crop_xyxy"):
            bits.append(f"crop at {it['crop_xyxy']}")
        meta_line = f'<p class="meta">{" &middot; ".join(bits)}</p>' if bits else ""
        radios = "".join(
            f"<label><input type='radio' name='v_{cid}' value='{v}'> {e(v)}</label>" for v in package["allowed_verdicts"])
        ctx = (f"<figure><img src='{e(it['context_image'])}' width='{CONTEXT_WIDTH // 2}' alt='whole frame with the crop location outlined'>"
               f"<figcaption>context (yellow = this crop)</figcaption></figure>") if it["context_image"] else ""
        cards.append(f"""<section class="card" id="c_{cid}"><h3>{n}. {cid}</h3>
<div class="imgs"><figure><a href="{e(it['crop_image'])}" target="_blank"><img src="{e(it['crop_image'])}" width="{it['crop_size']}" height="{it['crop_size']}" alt="512 by 512 native-resolution blade crop {n}"></a>
<figcaption>native {it['crop_size']}x{it['crop_size']} px (click for full size)</figcaption></figure>{ctx}</div>
{meta_line}
<fieldset><legend>Your verdict (nothing is pre-selected)</legend>{radios}</fieldset>
<label for="n_{cid}">Notes (required for other_defect and uncertain_unusable)</label><br><textarea id="n_{cid}"></textarea></section>""")
    js = _JS.replace("__IDS__", json.dumps([i["crop_id"] for i in package["items"]])).replace("__PKG__", json.dumps(package["package_id"]))
    js = js.replace("__NOTES__", json.dumps(package.get("notes_required_for", list(NOTES_REQUIRED)))).replace("__MINNOTE__", str(package.get("min_note_length", 3)))
    js = js.replace("</", "<\\/")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Crop review {e(package['package_id'])}</title>"
            "<meta http-equiv=\"Content-Security-Policy\" content=\"default-src 'none'; img-src 'self' file: data:; style-src 'unsafe-inline'; "
            "script-src 'unsafe-inline'; connect-src 'none'; form-action 'none'\">"
            f"<style>{_CSS}</style></head><body><header><b>Blade crop review</b> &nbsp; {package['crop_count']} crops"
            f"{' from ' + str(package['visual_groups_covered']) + ' visual groups' if 'visual_groups_covered' in package else ''}"
            " &nbsp;<span id='count' aria-live='polite'></span><br>"
            "<label>Reviewer name <input id='reviewer' autocomplete='off'></label>"
            "<label>Guideline version <input id='guideline' autocomplete='off'></label>"
            "<button id='dl' type='button'>Download decisions (JSON)</button> <span id='msg' class='err' role='alert'></span></header>"
            + "".join(cards) + f"<script>{js}</script></body></html>")


# ----------------------------------------------------------------- further FIRST-review batches (new crops only, blinded)
BATCH_NEAR_DUP_BITS = 10  # crop-level dHash distance at or below which two crops count as near-duplicates (same rule as frame grouping)
BATCH_IOU_LIMIT = 0.30    # same visual group + overlapping window position (IoU above this) = the same view in a near-duplicate frame
README_BATCH = """Crop review package {package_id}  ({n} crops)   -- FIRST REVIEW, BATCH {batch}

These are NEW crops that have not been reviewed before. Open index.html in a browser (no network is used). Nothing is pre-selected.
For each crop choose exactly ONE verdict:
  healthy_blade_verified   the whole 512x512 crop shows blade surface with no defect
  erosion_blade_verified   the crop shows blade-surface erosion
  other_defect             another defect or feature is visible (note required: what)
  uncertain_unusable       cannot decide / blurred / occluded (note required: why)
  not_blade                the crop is not blade surface (sky, tower, hub, ground, ...)
Follow the review guideline you were given. Enter your real full name and the guideline version, then "Download decisions (JSON)".
The crops are in a random order. Model predictions, earlier review results and counts are intentionally not shown.
Every decision is recorded as PILOT evidence only while the guideline still needs project review.
"""


def _iou(a: List[int], b: List[int]) -> float:
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def crops_already_used(root: str, set_id: str) -> List[str]:
    """Crop ids that are in ANY existing package of this set (on disk or anchored in the log) or have ANY recorded verdict."""
    used = set()
    for ev in audit_log(root).events():
        if ev.get("type") == EVENT_PACKAGE and ev.get("set_id") in (None, set_id):
            used |= set(ev.get("crop_ids") or [])
        if ev.get("type") == EVENT_REVIEW:
            used.add(ev["crop_id"])
    base = os.path.join(root, "package")
    for p in (sorted(os.listdir(base)) if os.path.isdir(base) else []):
        mp = os.path.join(base, p, "package_manifest.json")
        if os.path.isfile(mp):
            with open(mp, encoding="utf-8") as f:
                pk = json.load(f)
            if pk.get("set_id") == set_id:
                used |= {i["crop_id"] for i in pk["items"]}
    return sorted(used)


def clip_start_seconds(manifest: Dict[str, Any]) -> Optional[float]:
    """Time of the earliest frame the candidate set knows about (grouped or excluded), from the frame-name timestamp."""
    names = [f for g in manifest.get("groups", []) for f in g.get("frames", [])]
    names += [os.path.basename(e.get("source_path", "")) for e in manifest.get("excluded_frames", [])]
    ts = [t for t in (cand._frame_time_seconds(n) for n in names) if t is not None]
    return min(ts) if ts else None


def crop_clip_time(manifest: Dict[str, Any], crop: Dict[str, Any]) -> Optional[float]:
    t0, t = clip_start_seconds(manifest), cand._frame_time_seconds(crop.get("frame_name") or os.path.basename(crop["source_image_path"]))
    return None if t0 is None or t is None else round(t - t0, 3)


def plan_new_batch(root: str, set_id: str, size: Optional[int], near_dup_bits: int = BATCH_NEAR_DUP_BITS,
                   iou_limit: float = BATCH_IOU_LIMIT, time_window_s: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    """READ-ONLY selection of `size` NEW candidate crops for a further first-review batch.

    Rules, in priority order
      1. never a crop that is in an earlier package or has any verdict;
      2. never a SAME-VIEW near-duplicate (HARD rule): a crop in the same visual group whose window overlaps an earlier or already-chosen
         crop (IoU > iou_limit). The same visual group means near-duplicate frames, so an overlapping window shows the same blade area;
      3. maximise visual-group coverage: round-robin, one crop per group per round, groups no earlier batch covered come first;
      4. prefer crops that do not LOOK similar (64-bit crop dHash <= near_dup_bits) to an earlier or chosen crop (SOFT rule). On uniform
         blade surface this hash also matches different blade areas and even different groups, so it is a preference, not a ban; every
         remaining similarity is recorded per crop.
    Within a group the order is the candidate set's content-blind order. Pixels are used ONLY for the similarity hash, never to prefer
    textured or smooth regions. A hard near-duplicate is taken only if nothing else is left, and that is recorded.

    time_window_s=(lo, hi) limits the pool to crops whose source frame lies lo..hi seconds (inclusive) after the first frame of the clip.
    size=None means "every eligible crop": all new crops in the pool except same-view near-duplicates and exact pixel duplicates,
    which are then never taken (no last-resort fill)."""
    m = cand.load_manifest(root, set_id)
    by_id = {r["crop_id"]: r for r in m["crops"]}
    prior = [c for c in crops_already_used(root, set_id) if c in by_id]
    cdir = cand.candidate_dir(root, set_id)
    hashes = {cid: dhash(load_bgr(os.path.join(cdir, *r["crop_file"].split("/")))) for cid, r in by_id.items()}
    prior_groups = {by_id[c]["visual_group_id"] for c in prior}
    fill_all = size is None
    window_excluded = 0
    if time_window_s is not None:
        lo, hi = float(time_window_s[0]), float(time_window_s[1])
        if not lo <= hi:
            raise CropReviewError("time window start must not be after its end")
        if clip_start_seconds(m) is None:
            raise CropReviewError("frame timestamps are not available; a time window cannot be applied")
    def in_window(r: Dict[str, Any]) -> bool:
        if time_window_s is None:
            return True
        t = crop_clip_time(m, r)
        return t is not None and lo <= t <= hi
    new = [r for r in m["crops"] if r["crop_id"] not in set(prior)]
    window_excluded = sum(1 for r in new if not in_window(r))
    pool = sorted((r for r in new if in_window(r)), key=lambda r: (r["visual_group_id"], r["group_order"], r["crop_id"]))
    if fill_all:
        size = len(pool)
    remaining: Dict[str, List[Dict[str, Any]]] = {}
    for r in pool:
        remaining.setdefault(r["visual_group_id"], []).append(r)
    gtime = {g["group_id"]: (g["median_time_s"] if g["median_time_s"] is not None else 0.0) for g in m["groups"]}
    order = sorted(remaining, key=lambda g: (g in prior_groups, gtime.get(g, 0.0), g))  # uncovered groups first, then by clip time

    def reasons_for(r: Dict[str, Any], against: List[str]) -> Dict[str, List[Dict[str, Any]]]:
        hard, soft = [], []
        for c in against:
            o = by_id[c]
            if o.get("pixels_sha256") and o.get("pixels_sha256") == r.get("pixels_sha256"):
                hard.append({"other_crop_id": c, "reason": "identical_pixels"})
            if o["visual_group_id"] == r["visual_group_id"]:
                iou = _iou(o["crop_xyxy"], r["crop_xyxy"])
                if iou > iou_limit:
                    hard.append({"other_crop_id": c, "reason": "same_view_near_duplicate", "iou": round(iou, 3)})
            hd = hamming(hashes[r["crop_id"]], hashes[c])
            if hd <= near_dup_bits:
                soft.append({"other_crop_id": c, "reason": "similar_appearance", "hamming_bits": hd,
                             "same_visual_group": o["visual_group_id"] == r["visual_group_id"]})
        return {"hard": hard, "soft": soft}

    chosen: List[str] = []
    soft_taken: Dict[str, List[Dict[str, Any]]] = {}
    forced: Dict[str, List[Dict[str, Any]]] = {}
    picks = {g: 0 for g in remaining}
    blocked: set = set()
    while len(chosen) < size:
        open_groups = [g for g in order if remaining[g] and g not in blocked]
        if not open_groups:
            break
        level = min(picks[g] for g in open_groups)
        for g in order:
            if len(chosen) >= size:
                break
            if g in blocked or picks[g] != level or not remaining[g]:
                continue
            best = None  # (crop, soft reasons): no reason at all wins; otherwise the least similar crop
            for r in remaining[g]:
                rs = reasons_for(r, prior + chosen)
                if rs["hard"]:
                    continue
                if not rs["soft"]:
                    best = (r, [])
                    break
                if best is None or min(x["hamming_bits"] for x in rs["soft"]) > min(x["hamming_bits"] for x in best[1]):
                    best = (r, rs["soft"])
            if best is None:
                blocked.add(g)  # only same-view near-duplicates left in this group
                continue
            r, soft = best
            remaining[g].remove(r)
            chosen.append(r["crop_id"])
            picks[g] += 1
            if soft:
                soft_taken[r["crop_id"]] = soft
    skipped_hard = {}
    if fill_all:  # "every eligible crop": hard near-duplicates are left out and recorded, never forced in
        for g in order:
            for r in remaining[g]:
                skipped_hard[r["crop_id"]] = reasons_for(r, prior + chosen)["hard"]
        size = len(chosen)
    while len(chosen) < size and any(remaining.values()):  # last resort only: same-view near-duplicates, recorded
        for g in order:
            if len(chosen) >= size or not remaining[g]:
                continue
            r = remaining[g].pop(0)
            forced[r["crop_id"]] = reasons_for(r, prior + chosen)["hard"]
            chosen.append(r["crop_id"])
            picks[g] += 1
    if len(chosen) < size:
        raise CropReviewError(f"only {len(chosen)} new crops are available; {size} were requested")

    checks = []
    for cid in chosen:
        r = by_id[cid]
        others = prior + [c for c in chosen if c != cid]
        rs = reasons_for(r, others)
        nearest_prior = min(prior, key=lambda c: hamming(hashes[cid], hashes[c])) if prior else None
        nearest_new = min((c for c in chosen if c != cid), key=lambda c: hamming(hashes[cid], hashes[c]), default=None)
        same_group_prior = [c for c in prior if by_id[c]["visual_group_id"] == r["visual_group_id"]]
        checks.append({"crop_id": cid, "visual_group_id": r["visual_group_id"], "group_in_earlier_batch": r["visual_group_id"] in prior_groups,
                       "nearest_earlier_crop_hamming_bits": hamming(hashes[cid], hashes[nearest_prior]) if nearest_prior else None,
                       "nearest_new_crop_hamming_bits": hamming(hashes[cid], hashes[nearest_new]) if nearest_new else None,
                       "max_window_iou_with_earlier_crop_same_group": round(max((_iou(by_id[c]["crop_xyxy"], r["crop_xyxy"]) for c in same_group_prior), default=0.0), 3),
                       "same_frame_as_an_earlier_crop": any(by_id[c]["source_sha256"] == r["source_sha256"] for c in prior),
                       "same_view_near_duplicates": rs["hard"], "similar_appearance": rs["soft"],
                       "taken_despite_same_view_near_duplicate": cid in forced,
                       "clip_time_s": crop_clip_time(m, r)})
    new_groups = {by_id[c]["visual_group_id"] for c in chosen}
    return {"set_id": set_id, "size": size, "chosen": chosen, "earlier_crops": len(prior), "earlier_groups": len(prior_groups),
            "pool_size": len(pool), "groups_with_remaining_candidates": len(remaining),
            "visual_groups_covered": len(new_groups), "groups_not_in_any_earlier_batch": len(new_groups - prior_groups),
            "groups_also_in_an_earlier_batch": len(new_groups & prior_groups), "max_crops_per_group": max(picks.values()) if picks else 0,
            "overlap_with_earlier_crops": len(set(chosen) & set(prior)),
            "same_view_near_duplicates_taken": len(forced), "crops_with_similar_appearance_flag": sum(1 for c in checks if c["similar_appearance"]),
            "near_duplicate_rule": {"hard_same_view": f"same visual group and window IoU > {iou_limit}",
                                    "hard_identical": "identical pixel hash",
                                    "soft_similar_appearance": f"crop dHash distance <= {near_dup_bits} bits (preference only, recorded)"},
            "time_window_s": list(time_window_s) if time_window_s is not None else None,
            "clip_start_frame_time_s": clip_start_seconds(m) if time_window_s is not None else None,
            "new_crops_outside_time_window": window_excluded, "fill_all_eligible": fill_all,
            "left_out_as_near_duplicates": [{"crop_id": c, "visual_group_id": by_id[c]["visual_group_id"], "reasons": rs}
                                            for c, rs in sorted(skipped_hard.items())],
            "checks": checks}


def build_batch_package(root: str, set_id: str, size: Optional[int], batch_label: str, now: Optional[datetime] = None,
                        time_window_s: Optional[Tuple[float, float]] = None) -> Dict[str, Any]:
    """A blinded FIRST-review package of NEW crops (see plan_new_batch). Same five verdicts as the pilot; random display order; no model
    output, no confidence, no earlier verdicts or counts, and no frame names, group ids or coordinates on the page. Nothing is decided,
    nothing becomes eligible, and no domain folder is created. The package is anchored in the audit chain by a system event."""
    label = re.sub(r"[^A-Za-z0-9]", "", batch_label or "")
    if not label or len(label) > 12:
        raise CropReviewError("batch label must be 1-12 letters or digits")
    ver = cand.verify_candidate_set(root, set_id)
    if not ver["ok"]:
        raise CropReviewError("candidate set failed verification: " + "; ".join(ver["problems"][:3]))
    plan = plan_new_batch(root, set_id, size, time_window_s=time_window_s)
    if not plan["chosen"]:
        raise CropReviewError("no eligible new crops for this batch")
    m = cand.load_manifest(root, set_id)
    by_id = {r["crop_id"]: r for r in m["crops"]}
    mhash = sha256_file(cand.manifest_path(root, set_id))
    bo = blinded_order(plan["chosen"], mhash, label=f"batch-{label}-blind-v1")
    package_id = f"pkg_{set_id}_b{label}_" + hashlib.sha256((mhash + "|" + ",".join(sorted(plan["chosen"])) + "|" + label).encode()).hexdigest()[:8]
    pdir = package_dir(root, package_id)
    if os.path.exists(pdir):
        raise CropReviewError(f"package already exists: {pdir}")
    created = utc_iso(now)
    items = []
    for cid in bo["order"]:
        r = by_id[cid]
        src_png = os.path.join(cand.candidate_dir(root, set_id), *r["crop_file"].split("/"))
        os.makedirs(os.path.join(pdir, "crops"), exist_ok=True)
        shutil.copyfile(src_png, os.path.join(pdir, "crops", cid + ".png"))
        os.chmod(os.path.join(pdir, "crops", cid + ".png"), 0o444)
        ctx = _context_image(r["source_image_path"], r["crop_xyxy"])
        if ctx:
            write_bytes(os.path.join(pdir, "context", cid + ".jpg"), ctx, lock=True)
        items.append({"crop_id": cid, "crop_image": f"crops/{cid}.png", "context_image": f"context/{cid}.jpg" if ctx else None,
                      "crop_size": r["crop_size"]})
    package = {
        "schema": 1, "package_id": package_id, "set_id": set_id, "created_at": created, "review_round": 1, "batch": label,
        "candidate_manifest_sha256": mhash, "crop_count": len(items), "allowed_verdicts": list(VERDICTS),
        "notes_required_for": list(NOTES_REQUIRED), "required_reviewers_for_verification": REQUIRED_REVIEWERS_DEFAULT,
        "evidence_level_while_guideline_pending": "PILOT_NOT_VERIFIED", "training_eligible": False,
        "blinded": True, "other_reviewers_decisions_in_package": False, "defect_predictions_in_package": False,
        "blade_hint_confidence_in_package": False, "group_frame_coordinates_in_package": False, "counts_in_package": False,
        "default_verdict": None, "preselected_verdicts": 0, "automatically_classified_crops": 0,
        "display_order": {k: v for k, v in bo.items() if k != "order"}, "items": items,
    }
    atomic_write_json(os.path.join(pdir, "review_items.json"), {"package_id": package_id, "allowed_verdicts": list(VERDICTS), "items": items}, lock=True)
    atomic_write_json(os.path.join(pdir, "package_manifest.json"), package, lock=True)
    write_bytes(os.path.join(pdir, "index.html"), render_html(package).encode("utf-8"), lock=True)
    write_bytes(os.path.join(pdir, "README.txt"), README_BATCH.format(package_id=package_id, n=len(items), batch=label).encode("utf-8"), lock=True)
    selection = {k: v for k, v in plan.items() if k not in ("chosen", "checks")}
    selection["checks"] = plan["checks"]
    atomic_write_json(os.path.join(root, "batches", package_id + "__selection.json"),  # coordinator-only record (outside the package folder)
                      {"package_id": package_id, "created_at": created, "selection_order": plan["chosen"], **selection}, lock=True)
    audit_log(root).append({"type": EVENT_PACKAGE, "timestamp": created, "actor": "system", "package_id": package_id, "set_id": set_id,
                            "review_round": 1, "batch": label, "candidate_manifest_sha256": mhash, "crop_ids": bo["order"],
                            "crop_count": len(items), "display_order": package["display_order"],
                            "selection_record_sha256": sha256_file(os.path.join(root, "batches", package_id + "__selection.json")),
                            "earlier_crops_excluded": plan["earlier_crops"], "visual_groups_covered": plan["visual_groups_covered"],
                            "same_view_near_duplicates_taken": plan["same_view_near_duplicates_taken"],
                            "time_window_s": plan["time_window_s"],
                            "note": "new first-review batch created; no verdicts, no classification, no comparison"})
    return {"package": package, "plan": plan, "package_dir": pdir}


# ----------------------------------------------------------------- round 2: blinded package for an independent second reviewer
ROUND2_SEED_LABEL = "round2-blind-v1"
README_ROUND2 = """Crop review package {package_id}  ({n} crops)   -- INDEPENDENT SECOND REVIEW

You are an independent reviewer. Review blind: do not ask the first reviewer about any crop, and do not open any audit log or
other review file. Open index.html in a browser (no network is used). Nothing is pre-selected. For each crop choose exactly ONE verdict:
  healthy_blade_verified   the whole 512x512 crop shows blade surface with no defect
  erosion_blade_verified   the crop shows blade-surface erosion
  other_defect             another defect or feature is visible (note required: what)
  uncertain_unusable       cannot decide / blurred / occluded (note required: why)
  not_blade                the crop is not blade surface (sky, tower, hub, ground, ...)
Follow the review guideline you were given. Enter your real full name and the guideline version, then "Download decisions (JSON)".
Model predictions are intentionally not shown, and the crops are in a random order.
"""


def _spearman(order: List[str], reference: List[str]) -> float:
    pos = {c: i for i, c in enumerate(reference)}
    n = len(order)
    if n < 3:
        return 0.0
    d2 = sum((i - pos[c]) ** 2 for i, c in enumerate(order))
    return 1.0 - 6.0 * d2 / (n * (n * n - 1))


def blinded_order(ids: List[str], anchor_sha: str, label: str = ROUND2_SEED_LABEL) -> Dict[str, Any]:
    """Deterministic shuffle of the round-1 order. The first seed whose order is weakly correlated with the round-1 order
    (|Spearman| < 0.3, at most 2 round-1 neighbours still adjacent) is used, so clip-time order cannot be read off the page."""
    for counter in range(10000):
        rng = random.Random(int(hashlib.sha256(f"{label}|{anchor_sha}|{counter}".encode()).hexdigest()[:16], 16))
        perm = list(ids)
        rng.shuffle(perm)
        rho = _spearman(perm, ids)
        adj = {frozenset((ids[i], ids[i + 1])) for i in range(len(ids) - 1)}
        kept = sum(1 for i in range(len(perm) - 1) if frozenset((perm[i], perm[i + 1])) in adj)
        small = len(ids) < 5  # a weak rank correlation is mathematically impossible for very short lists
        if (small and (perm != ids or len(ids) < 2)) or (abs(rho) < 0.3 and kept <= 2 and perm != ids):
            return {"order": perm, "seed_label": label, "counter": counter, "spearman_vs_round1_order": round(rho, 4),
                    "round1_neighbours_still_adjacent": kept}
    raise CropReviewError("could not find a sufficiently shuffled order")


def build_round2_package(root: str, source_package_id: str, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Same crops as an existing package, random display order, NO decisions, NO predictions, NO counts, and no group / frame /
    coordinates metadata. The first reviewer's verdicts live only in the audit log and are never read here."""
    src = load_package(root, source_package_id)
    set_id = src["set_id"]
    ver = cand.verify_candidate_set(root, set_id)
    if not ver["ok"]:
        raise CropReviewError("candidate set failed verification: " + "; ".join(ver["problems"][:3]))
    m = cand.load_manifest(root, set_id)
    by_id = {r["crop_id"]: r for r in m["crops"]}
    ids = [i["crop_id"] for i in src["items"]]
    mhash = sha256_file(cand.manifest_path(root, set_id))
    if mhash != src["candidate_manifest_sha256"]:
        raise CropReviewError("candidate manifest changed since the source package was built")
    bo = blinded_order(ids, mhash)
    package_id = "pkg_" + set_id + "_r2_" + hashlib.sha256((mhash + "|" + ",".join(sorted(ids)) + "|" + ROUND2_SEED_LABEL).encode()).hexdigest()[:8]
    pdir = package_dir(root, package_id)
    if os.path.exists(pdir):
        raise CropReviewError(f"package already exists: {pdir}")
    created = utc_iso(now)
    items = []
    for cid in bo["order"]:
        r = by_id[cid]
        src_png = os.path.join(cand.candidate_dir(root, set_id), *r["crop_file"].split("/"))
        os.makedirs(os.path.join(pdir, "crops"), exist_ok=True)
        shutil.copyfile(src_png, os.path.join(pdir, "crops", cid + ".png"))
        os.chmod(os.path.join(pdir, "crops", cid + ".png"), 0o444)
        ctx = _context_image(r["source_image_path"], r["crop_xyxy"])
        if ctx:
            write_bytes(os.path.join(pdir, "context", cid + ".jpg"), ctx, lock=True)
        items.append({"crop_id": cid, "crop_image": f"crops/{cid}.png", "context_image": f"context/{cid}.jpg" if ctx else None,
                      "crop_size": r["crop_size"]})
    package = {
        "schema": 1, "package_id": package_id, "set_id": set_id, "created_at": created, "review_round": 2,
        "source_package_id": source_package_id, "candidate_manifest_sha256": mhash, "crop_count": len(items),
        "allowed_verdicts": list(VERDICTS), "notes_required_for": list(NOTES_REQUIRED),
        "required_reviewers_for_verification": REQUIRED_REVIEWERS_DEFAULT,
        "blinded": True, "other_reviewers_decisions_in_package": False, "defect_predictions_in_package": False,
        "blade_hint_confidence_in_package": False, "group_frame_coordinates_in_package": False, "default_verdict": None,
        "preselected_verdicts": 0, "automatically_classified_crops": 0,
        "display_order": {k: v for k, v in bo.items() if k != "order"}, "items": items,
    }
    atomic_write_json(os.path.join(pdir, "review_items.json"), {"package_id": package_id, "allowed_verdicts": list(VERDICTS), "items": items}, lock=True)
    atomic_write_json(os.path.join(pdir, "package_manifest.json"), package, lock=True)
    write_bytes(os.path.join(pdir, "index.html"), render_html(package).encode("utf-8"), lock=True)
    write_bytes(os.path.join(pdir, "README.txt"), README_ROUND2.format(package_id=package_id, n=len(items)).encode("utf-8"), lock=True)
    audit_log(root).append({"type": EVENT_PACKAGE, "timestamp": created, "actor": "system", "package_id": package_id, "set_id": set_id,
                            "review_round": 2, "source_package_id": source_package_id, "candidate_manifest_sha256": mhash,
                            "crop_ids": bo["order"], "crop_count": len(items), "display_order": package["display_order"],
                            "note": "blinded round-2 package created; no verdicts, no classification, no comparison"})
    return package


# ----------------------------------------------------------------- recording verdicts (human only)
def load_package(root: str, package_id: str) -> Dict[str, Any]:
    with open(os.path.join(package_dir(root, package_id), "package_manifest.json"), encoding="utf-8") as f:
        return json.load(f)


def validate_decisions(decisions: List[Dict[str, Any]]) -> None:
    seen = set()
    for d in decisions:
        v = d.get("verdict")
        if v not in VERDICTS:
            raise CropReviewError(f"verdict must be one of {VERDICTS}, got {v!r}")
        if d.get("crop_id") in seen:
            raise CropReviewError(f"duplicate decision for {d.get('crop_id')}")
        seen.add(d.get("crop_id"))
        if v in NOTES_REQUIRED and len((d.get("notes") or "").strip()) < 3:
            raise CropReviewError(f"a note is required for {v} ({d.get('crop_id')})")


RESERVED_EVENT_KEYS = ("type", "timestamp", "reviewer", "crop_id", "verdict", "seq", "hash", "prev_hash")


def record_verdicts(root: str, package_id: str, reviewer: str, guideline_version: str, decisions: List[Dict[str, Any]],
                    now: Optional[datetime] = None, extra: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Append one hash-chained `crop_review` event per decision. All-or-nothing: everything is validated before the first append."""
    reviewer = check_reviewer(reviewer)
    gv = (guideline_version or "").strip()
    if not gv or len(gv) > 64:
        raise CropReviewError("a guideline version (1-64 characters) is required")
    if guideline_info(gv) is None and not is_draft_guideline(gv):
        raise CropReviewError(f"{gv!r} is not a registered guideline version. Verdicts are not recorded under unregistered versions "
                              "(fail closed); fix the version or create an import correction record")
    if not decisions:
        raise CropReviewError("no decisions supplied")
    validate_decisions(decisions)
    pkg = load_package(root, package_id)
    if pkg.get("adjudication"):  # an adjudicator must justify every verdict
        short = [d["crop_id"] for d in decisions if len((d.get("notes") or "").strip()) < ADJUDICATION_MIN_NOTE]
        if short:
            raise CropReviewError(f"an adjudication verdict needs a written rationale of at least {ADJUDICATION_MIN_NOTE} characters ({short[0]})")
    m = cand.load_manifest(root, pkg["set_id"])
    mhash = sha256_file(cand.manifest_path(root, pkg["set_id"]))
    if mhash != pkg["candidate_manifest_sha256"]:
        raise CropReviewError("candidate manifest changed since the package was built")
    by_id = {r["crop_id"]: r for r in m["crops"]}
    in_pkg = {i["crop_id"] for i in pkg["items"]}
    src_ok: Dict[str, bool] = {}
    for d in decisions:
        cid = d["crop_id"]
        if cid not in in_pkg or cid not in by_id:
            raise CropReviewError(f"{cid} is not part of package {package_id}")
        r = by_id[cid]
        cp = os.path.join(cand.candidate_dir(root, pkg["set_id"]), *r["crop_file"].split("/"))
        if not os.path.isfile(cp) or sha256_file(cp) != r["crop_sha256"]:
            raise CropReviewError(f"crop file changed or missing: {cid}")
        pp = os.path.join(package_dir(root, package_id), "crops", cid + ".png")
        if not os.path.isfile(pp) or sha256_file(pp) != r["crop_sha256"]:
            raise CropReviewError(f"package copy of crop changed or missing: {cid}")
        s = r["source_sha256"]
        if s not in src_ok:
            src_ok[s] = os.path.isfile(r["source_image_path"]) and sha256_file(r["source_image_path"]) == s
        if not src_ok[s]:
            raise CropReviewError(f"source image missing or changed for {cid}")
    log = audit_log(root)
    all_events = log.events()
    clash = sorted({ev["reviewer"] for ev in all_events if ev.get("type") == EVENT_REVIEW and ev["crop_id"] in in_pkg
                    and ev.get("package_id") != package_id and same_person(ev["reviewer"], reviewer)})
    if pkg.get("adjudication"):  # also covers a reviewer who has not yet recorded anything in another package of this crop
        clash += sorted({ev["reviewer"] for ev in all_events if ev.get("type") == EVENT_REVIEW and ev["crop_id"] in in_pkg
                         and same_person(ev["reviewer"], reviewer)})
    if clash:  # the same person already reviewed these crops in another package: not an independent reviewer
        raise CropReviewError("this reviewer already reviewed these crops in another package; an independent second reviewer "
                              "must be a different person")
    bad_extra = [k for k in (extra or {}) if k in RESERVED_EVENT_KEYS]
    if bad_extra:
        raise CropReviewError(f"extra provenance may not override event keys: {bad_extra}")
    previous = _latest_by_reviewer(all_events)
    out = []
    ts = utc_iso(now)
    ginfo = guideline_info(gv)
    if ginfo and ginfo["status"] == TEST_ONLY_STATUS and is_real_review_root(root):
        raise CropReviewError("verdicts under a SYNTHETIC test-only guideline are never recorded in the real crop-review audit log")
    for d in decisions:
        r = by_id[d["crop_id"]]
        prev = previous.get((d["crop_id"], reviewer))
        out.append(log.append({
            "type": EVENT_REVIEW, "timestamp": ts, "reviewer": reviewer, "crop_id": d["crop_id"],
            "source_image_path": r["source_image_path"], "source_sha256": r["source_sha256"], "crop_xyxy": r["crop_xyxy"],
            "crop_sha256": r["crop_sha256"], "visual_group_id": r["visual_group_id"], "verdict": d["verdict"],
            "guideline_version": gv, "guideline_is_draft": is_draft_guideline(gv),
            "guideline_status": ginfo["status"] if ginfo else GUIDELINE_UNREGISTERED,
            "guideline_sha256": ginfo["sha256"] if ginfo else None, "notes": (d.get("notes") or "").strip(),
            "package_id": package_id, "set_id": pkg["set_id"], "candidate_manifest_sha256": mhash,
            "client_decided_at": d.get("decided_at"), "previous_verdict_by_this_reviewer": prev["verdict"] if prev else None,
            "review_round": pkg.get("review_round", 1), **(extra or {})}))
    return out


# ----------------------------------------------------------------- immutable import correction records
CORRECTIONS_REL = "corrections"
EVENT_CORRECTION = "import_correction_recorded"
CORRECTION_TYPE = "guideline_version_correction"


def corrections_dir(root: str) -> str:
    return os.path.join(root, CORRECTIONS_REL)


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def correction_path(root: str, correction_id: str) -> str:
    return os.path.join(corrections_dir(root), correction_id + ".json")


def _record_digest(rec: Dict[str, Any]) -> str:
    return hashlib.sha256(_canon({k: v for k, v in rec.items() if k != "record_sha256"}).encode("utf-8")).hexdigest()


def create_guideline_correction(root: str, package_id: str, file_path: str, corrected_guideline: str, reason: str, reviewer: str,
                                operator: str, now: Optional[datetime] = None) -> Dict[str, Any]:
    """Write a read-only record that says "this exported file carried the wrong guideline_version label, and this is the right one",
    and anchor it in the hash chain. The exported file is only READ. Nothing but the label used at recording time is affected: no
    decision value is changed.

    Only one mistake is supported: the file's value equals the STATUS of the corrected guideline (a status was exported instead of the
    version) and is not itself a registered guideline version."""
    file_sha = sha256_file(file_path)
    with open(file_path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("package_id") != package_id:
        raise CropReviewError("the file belongs to a different package")
    original = data.get("guideline_version", "")
    info = guideline_info(corrected_guideline)
    if not info:
        raise CropReviewError(f"{corrected_guideline!r} is not a registered guideline version")
    if guideline_info(original) is not None or original == corrected_guideline:
        raise CropReviewError("the value in the file is already a registered guideline version; nothing to correct")
    if original != info["status"]:
        raise CropReviewError("only a status exported instead of the version is supported: the value in the file "
                              f"({original!r}) is not the status of {corrected_guideline!r} ({info['status']!r})")
    if (data.get("reviewer") or "").strip() != (reviewer or "").strip() or not (reviewer or "").strip():
        raise CropReviewError("the reviewer in the correction must be exactly the reviewer named in the file")
    if not (reason or "").strip():
        raise CropReviewError("a reason is required")
    operator = check_reviewer(operator)
    ts = utc_iso(now)
    cid = "ICR-" + file_sha[:12]
    path = correction_path(root, cid)
    if os.path.exists(path):
        raise CropReviewError(f"a correction record already exists for this file: {cid}")
    rec = {"schema": 1, "type": CORRECTION_TYPE, "correction_id": cid, "created_at": ts, "package_id": package_id,
           "original_file_name": os.path.basename(file_path), "original_file_sha256": file_sha,
           "original_guideline_version": original, "corrected_guideline_version": corrected_guideline,
           "corrected_guideline_status": info["status"], "corrected_guideline_sha256": info["sha256"],
           "reason": reason.strip(), "reviewer": reviewer.strip(), "operator": operator, "decisions_in_file": len(data.get("decisions", [])),
           "original_file_modified": False, "effect": "only the guideline_version label used when recording changes; "
                                                       "no decision value is altered; evidence level stays PILOT_NOT_VERIFIED"}
    rec["record_sha256"] = _record_digest(rec)
    atomic_write_json(path, rec, lock=True)
    audit_log(root).append({"type": EVENT_CORRECTION, "timestamp": ts, "actor": "operator", "operator": operator, "correction_id": cid,
                            "correction_record_file_sha256": sha256_file(path), "original_file_sha256": file_sha, "package_id": package_id,
                            "reviewer": reviewer.strip(), "original_guideline_version": original, "corrected_guideline_version": corrected_guideline,
                            "note": "label correction anchored; no verdict recorded by this event"})
    return rec


def load_verified_correction(root: str, correction_id: str) -> Dict[str, Any]:
    """Load a correction record and prove it is intact: internal digest, file hash anchored in the audit chain."""
    path = correction_path(root, correction_id)
    if not os.path.isfile(path):
        raise CropReviewError(f"correction record not found: {correction_id}")
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    if rec.get("record_sha256") != _record_digest(rec):
        raise CropReviewError("correction record content does not match its own digest (tampered)")
    anchored = [e for e in audit_log(root).events() if e.get("type") == EVENT_CORRECTION and e.get("correction_id") == correction_id]
    if len(anchored) != 1 or anchored[0]["correction_record_file_sha256"] != sha256_file(path):
        raise CropReviewError("correction record is not anchored in the audit chain, or its file changed since")
    return rec


SHORT_VERDICT_NAMES = {"healthy": "healthy_blade_verified", "erosion": "erosion_blade_verified", "other": "other_defect",
                       "uncertain": "uncertain_unusable", "not_blade": "not_blade"}


def parse_expected_counts(text: str) -> Dict[str, int]:
    """'healthy=12,erosion=8,other=0,uncertain=0,not_blade=0' -> verdict -> count."""
    out: Dict[str, int] = {}
    for part in [p for p in (text or "").split(",") if p.strip()]:
        k, _, v = part.partition("=")
        key = SHORT_VERDICT_NAMES.get(k.strip(), k.strip())
        if key not in VERDICTS or not v.strip().isdigit():
            raise CropReviewError(f"bad --expect entry {part!r}")
        out[key] = int(v)
    return out


def ingest_file(root: str, package_id: str, path: str, now: Optional[datetime] = None, reviewer_override: Optional[str] = None,
                expect_guideline: Optional[str] = None, expect_counts: Optional[Dict[str, int]] = None,
                require_complete: bool = False, reviewer_slot: Optional[str] = None, correction_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Validate an exported decisions file and record it. The file is only READ (its SHA-256 is stored with every event).

    reviewer_override: record under this identity instead of the free-text name typed in the page; the original name is kept in
    `reviewer_name_in_file`. The same file (by SHA-256) cannot be imported twice."""
    file_sha = sha256_file(path)
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if data.get("package_id") != package_id:
        raise CropReviewError("the decisions file belongs to a different package")
    decisions = data.get("decisions", [])
    gv = data.get("guideline_version", "")
    correction = None
    if correction_id:
        correction = load_verified_correction(root, correction_id)
        if (correction["original_file_sha256"] != file_sha or correction["package_id"] != package_id
                or correction["original_guideline_version"] != gv or correction["reviewer"] != (data.get("reviewer") or "").strip()):
            raise CropReviewError("the correction record does not describe this file")
        if reviewer_override and reviewer_override.strip() != correction["reviewer"]:
            raise CropReviewError("the identity override conflicts with the reviewer named in the correction record")
        gv = correction["corrected_guideline_version"]
    if expect_guideline is not None and gv != expect_guideline:
        raise CropReviewError(f"guideline version is {gv!r}, expected {expect_guideline!r}")
    if guideline_info(gv) is None and not is_draft_guideline(gv):
        raise CropReviewError(f"{gv!r} is not a registered guideline version (fail closed). Fix the version, or create an import "
                              "correction record")
    if any(ev.get("import_source_sha256") == file_sha for ev in audit_log(root).events() if ev.get("type") == EVENT_REVIEW):
        raise CropReviewError("this decisions file was already imported (same SHA-256)")
    validate_decisions(decisions)
    pkg = load_package(root, package_id)
    ids = {i["crop_id"] for i in pkg["items"]}
    got = {d["crop_id"] for d in decisions}
    if require_complete and got != ids:
        raise CropReviewError(f"the file must cover exactly the {len(ids)} crops of the package "
                              f"(missing {len(ids - got)}, unknown {len(got - ids)})")
    if expect_counts is not None:
        actual = {v: sum(1 for d in decisions if d["verdict"] == v) for v in VERDICTS}
        want = {v: expect_counts.get(v, 0) for v in VERDICTS}
        if actual != want:
            raise CropReviewError(f"verdict distribution differs from the expected one: file {actual}, expected {want}")
    reviewer = (reviewer_override or data.get("reviewer", "")).strip()
    extra = {"import_source_file": os.path.basename(path), "import_source_sha256": file_sha,
             "reviewer_name_in_file": data.get("reviewer", ""), "file_exported_at": data.get("exported_at"),
             "reviewer_slot": reviewer_slot, "evidence_level": "PILOT_NOT_VERIFIED",
             "training_eligible": False, "evaluation_eligible": False}
    if correction:
        extra.update({"guideline_version_in_file": correction["original_guideline_version"], "guideline_version_corrected": True,
                      "import_correction_id": correction["correction_id"], "import_correction_sha256": sha256_file(correction_path(root, correction_id)),
                      "correction_operator": correction["operator"]})
    return record_verdicts(root, package_id, reviewer, gv, decisions, now, extra=extra)


# ----------------------------------------------------------------- explicit reviewer comparison (read-only, never automatic)
def cohen_kappa(a: List[str], b: List[str], categories: Sequence[str] = VERDICTS) -> Optional[float]:
    """Cohen's kappa over paired labels. None when undefined (no pairs, or chance agreement is 1)."""
    n = len(a)
    if n == 0 or n != len(b):
        return None
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    pe = sum((sum(1 for x in a if x == c) / n) * (sum(1 for y in b if y == c) / n) for c in categories)
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def compare_reviewers(root: str, set_id: str, reviewer_a: str, reviewer_b: str, crop_ids: Optional[Sequence[str]] = None) -> Dict[str, Any]:
    """READ-ONLY comparison of two named reviewers' latest verdicts on the crops both reviewed. It creates nothing, records nothing,
    resolves nothing, and its output is PILOT evidence: it does not verify a crop or make anything training eligible."""
    m = cand.load_manifest(root, set_id)
    groups = {r["crop_id"]: r["visual_group_id"] for r in m["crops"]}
    events = audit_log(root).events()
    latest = _latest_by_reviewer(events)
    scope = set(crop_ids) if crop_ids is not None else set(groups)  # optional: compare only these crops (e.g. one batch)
    amap = {c: ev for (c, rv), ev in latest.items() if rv == reviewer_a and c in groups and c in scope}
    bmap = {c: ev for (c, rv), ev in latest.items() if rv == reviewer_b and c in groups and c in scope}
    common = sorted(set(amap) & set(bmap))
    pairs = [(c, amap[c]["verdict"], bmap[c]["verdict"]) for c in common]
    agree = [(c, v) for c, x, y in pairs if x == y for v in (x,)]
    disagree = [{"crop_id": c, "visual_group_id": groups[c], reviewer_a: x, reviewer_b: y} for c, x, y in pairs if x != y]
    h, e_ = "healthy_blade_verified", "erosion_blade_verified"
    agree_h = [c for c, v in agree if v == h]
    agree_e = [c for c, v in agree if v == e_]
    n = len(pairs)
    kappa = cohen_kappa([x for _, x, _ in pairs], [y for _, _, y in pairs])
    matrix = {x: {y: sum(1 for _, p, q in pairs if p == x and q == y) for y in VERDICTS} for x in VERDICTS}
    statuses = sorted({amap[c].get("guideline_status", GUIDELINE_UNREGISTERED) for c in common} | {bmap[c].get("guideline_status", GUIDELINE_UNREGISTERED) for c in common})
    counting = sum(1 for c in common if counts_toward_verification(amap[c]) and counts_toward_verification(bmap[c]))
    return {
        "set_id": set_id, "reviewer_a": reviewer_a, "reviewer_b": reviewer_b, "crops_compared": n,
        "crops_reviewed_by_a_only": len(set(amap) - set(bmap)), "crops_reviewed_by_b_only": len(set(bmap) - set(amap)),
        "verdicts_a": {v: sum(1 for _, x, _ in pairs if x == v) for v in VERDICTS},
        "verdicts_b": {v: sum(1 for _, _, y in pairs if y == v) for v in VERDICTS},
        "agreements": len(agree), "agreements_healthy_healthy": len(agree_h), "agreements_erosion_erosion": len(agree_e),
        "agreements_other_categories": len(agree) - len(agree_h) - len(agree_e),
        "disagreements": len(disagree), "disagreement_list": disagree,
        "percent_agreement": (100.0 * len(agree) / n) if n else None, "cohens_kappa": kappa, "confusion_a_rows_b_columns": matrix,
        "candidate_healthy_after_agreement": len(agree_h), "candidate_erosion_after_agreement": len(agree_e),
        "visual_groups_of_agreed_healthy": len({groups[c] for c in agree_h}), "visual_groups_of_agreed_erosion": len({groups[c] for c in agree_e}),
        "visual_groups_of_all_agreed_domain_crops": len({groups[c] for c in agree_h + agree_e}),
        "visual_groups_with_both_agreed_healthy_and_erosion": len({groups[c] for c in agree_h} & {groups[c] for c in agree_e}),
        "crops_requiring_adjudication": [d["crop_id"] for d in disagree],
        "guideline_statuses_involved": statuses, "pairs_counting_toward_verification": counting,
        "evidence_level": "PILOT_NOT_VERIFIED", "verified_domain_crops_created": 0, "training_eligible_crops": 0,
        "note": "Agreement between two reviewers under a guideline that still needs project review is pilot evidence only. "
                "Disagreements need an adjudicator; nothing here resolves them or creates trainA/trainB.",
    }


# ----------------------------------------------------------------- status (counts only; creates nothing)
def _latest_by_reviewer(events: List[Dict[str, Any]]) -> Dict[tuple, Dict[str, Any]]:
    out: Dict[tuple, Dict[str, Any]] = {}
    for ev in events:
        if ev.get("type") == EVENT_REVIEW:
            out[(ev["crop_id"], ev["reviewer"])] = ev
    return out


def crop_states(events: List[Dict[str, Any]], crop_ids: List[str], required_reviewers: int = REQUIRED_REVIEWERS_DEFAULT
                ) -> Dict[str, Dict[str, Any]]:
    latest = _latest_by_reviewer(events)
    states = {}
    for cid in crop_ids:
        mine = [ev for (c, _), ev in latest.items() if c == cid]
        valid = [ev for ev in mine if counts_toward_verification(ev)]
        verdicts = sorted({ev["verdict"] for ev in valid})
        adj = sorted((ev for ev in valid if ev.get("review_round") == ADJUDICATION_ROUND), key=lambda e: e["seq"])
        if not mine:
            st, agreed = "pending", None
        elif adj and len({ev["reviewer"] for ev in valid}) >= required_reviewers + 1:
            st, agreed = "adjudicated", adj[-1]["verdict"]  # the adjudicator's verdict settles the crop (adjudicator is a third person)
        elif len({ev["reviewer"] for ev in valid}) < required_reviewers:
            st, agreed = "awaiting_more_reviewers", None
        elif len(verdicts) == 1:
            st, agreed = "agreed", verdicts[0]
        else:
            st, agreed = "conflict", None
        states[cid] = {"status": st, "agreed_verdict": agreed, "reviewers": sorted({ev["reviewer"] for ev in valid}),
                       "draft_guideline_reviews": sum(1 for ev in mine if ev["guideline_is_draft"]),
                       "unapproved_guideline_reviews": sum(1 for ev in mine if not counts_toward_verification(ev))}
    return states


def _reviewers_of(events: List[Dict[str, Any]], crop_id: str) -> List[str]:
    """Distinct people (name-normalised) with at least one verdict on this crop, whatever the guideline status."""
    people: List[str] = []
    for ev in events:
        if ev.get("type") == EVENT_REVIEW and ev["crop_id"] == crop_id and not any(same_person(ev["reviewer"], p) for p in people):
            people.append(ev["reviewer"])
    return people


def domain_status(root: str, set_id: str, required_reviewers: int = REQUIRED_REVIEWERS_DEFAULT) -> Dict[str, Any]:
    m = cand.load_manifest(root, set_id)
    ids = [r["crop_id"] for r in m["crops"]]
    events = audit_log(root).events()
    states = crop_states(events, ids, required_reviewers)
    groups = {r["crop_id"]: r["visual_group_id"] for r in m["crops"]}
    counts: Dict[str, int] = {"pending": 0, "awaiting_more_reviewers": 0, "conflict": 0, "agreed": 0, "adjudicated": 0}
    by_verdict = {v: 0 for v in VERDICTS}
    dom_groups: Dict[str, set] = {"healthy_blade": set(), "erosion_blade": set()}
    for cid, s in states.items():
        counts[s["status"]] += 1
        if s["agreed_verdict"]:
            by_verdict[s["agreed_verdict"]] += 1
            if s["agreed_verdict"] in DOMAIN_VERDICTS:
                dom_groups[DOMAIN_VERDICTS[s["agreed_verdict"]]].add(groups[cid])
    return {"set_id": set_id, "crops_in_set": len(ids), "required_reviewers": required_reviewers, "counts": counts,
            "agreed_by_verdict": by_verdict, "verified_healthy_blade": by_verdict["healthy_blade_verified"],
            "verified_erosion_blade": by_verdict["erosion_blade_verified"],
            "visual_groups_with_verified_healthy": len(dom_groups["healthy_blade"]),
            "visual_groups_with_verified_erosion": len(dom_groups["erosion_blade"]),
            "any_domain_verified": bool(by_verdict["healthy_blade_verified"] or by_verdict["erosion_blade_verified"]),
            "crops_awaiting_second_review": sum(1 for cid in ids if len(_reviewers_of(events, cid)) == 1),
            "crops_with_two_or_more_reviewers": sum(1 for cid in ids if len(_reviewers_of(events, cid)) >= 2),
            "crops_with_no_reviewer": sum(1 for cid in ids if not _reviewers_of(events, cid)),
            "eligible_trainA_healthy": by_verdict["healthy_blade_verified"],
            "eligible_trainB_erosion": by_verdict["erosion_blade_verified"],
            "verdict_events_total": sum(1 for e in events if e.get("type") == EVENT_REVIEW),
            "verdict_events_under_unapproved_guideline": sum(1 for e in events if e.get("type") == EVENT_REVIEW
                                                             and not counts_toward_verification(e)),
            "verdict_events_under_test_only_guideline": sum(1 for e in events if e.get("type") == EVENT_REVIEW
                                                            and e.get("guideline_status") == TEST_ONLY_STATUS),
            "automatically_classified_crops": 0}


def pilot_summary(root: str, package_id: str, reviewer: Optional[str] = None) -> Dict[str, Any]:
    """READ-ONLY tally of the recorded human verdicts for one package, per reviewer (latest verdict per crop).

    This is PILOT EVIDENCE: it counts what reviewers recorded, whatever the guideline status, and says separately how many of those
    verdicts would count toward verification. It creates nothing and never assigns a verdict."""
    pkg = load_package(root, package_id)
    ids = [i["crop_id"] for i in pkg["items"]]
    id_set = set(ids)
    groups = {r["crop_id"]: r["visual_group_id"] for r in cand.load_manifest(root, pkg["set_id"])["crops"]}  # blinded packages omit groups
    events = audit_log(root).events()
    latest = _latest_by_reviewer(events)
    out: Dict[str, Any] = {}
    for (cid, rv), ev in sorted(latest.items()):
        if cid not in id_set or (reviewer and rv != reviewer):  # only crops of THIS package (a reviewer may appear in many)
            continue
        r = out.setdefault(rv, {"reviewed": 0, "verdicts": {v: 0 for v in VERDICTS}, "visual_groups_by_verdict": {v: set() for v in VERDICTS},
                                "guideline_versions": set(), "guideline_statuses": set(), "verdicts_counting_toward_verification": 0})
        r["reviewed"] += 1
        r["verdicts"][ev["verdict"]] += 1
        r["visual_groups_by_verdict"][ev["verdict"]].add(groups[cid])
        r["guideline_versions"].add(ev["guideline_version"])
        r["guideline_statuses"].add(ev.get("guideline_status", GUIDELINE_UNREGISTERED))
        r["verdicts_counting_toward_verification"] += 1 if counts_toward_verification(ev) else 0
    for rv, r in out.items():
        r["pending"] = len(ids) - r["reviewed"]
        r["visual_groups_by_verdict"] = {v: len(g) for v, g in r["visual_groups_by_verdict"].items()}
        r["guideline_versions"] = sorted(r["guideline_versions"])
        r["guideline_statuses"] = sorted(r["guideline_statuses"])
    return {"package_id": package_id, "crops_in_package": len(ids), "evidence_level": "PILOT_NOT_VERIFIED",
            "verified_domain_crops_created": 0, "by_reviewer": out,
            "note": "A crop is verified only after two different reviewers agree under an approved guideline. Nothing here creates trainA/trainB."}


# ----------------------------------------------------------------- guideline approval (separate, hash-bound provenance)
APPROVALS_SUBDIR = "approvals"
HISTORY_SUBDIR = "history"
EVENT_APPROVAL = "guideline_approved"
REQUIRED_APPROVAL_FIELDS = ("guideline_version", "guideline_sha256", "approver_name", "approver_role", "approved_at",
                            "evidence_reference", "operator", "recorded_at")
_STATUS_MARKERS = ("guideline_status", "domain_expert_reviewed")


def approval_record_path(version: str, directory: Optional[str] = None) -> str:
    return os.path.join(directory or GUIDELINE_DIR, APPROVALS_SUBDIR, f"{version}.approval.json")


def load_approval_record(version: str, directory: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The approval record, or None if it is missing, unreadable, incomplete, for another version, or fails its own digest."""
    p = approval_record_path(version, directory)
    if not os.path.isfile(p):
        return None
    try:
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    if rec.get("record_sha256") != _record_digest(rec) or rec.get("guideline_version") != version:
        return None
    if any(not str(rec.get(k) or "").strip() for k in REQUIRED_APPROVAL_FIELDS):
        return None
    return rec


def substantive_lines(text: str) -> List[str]:
    """The guideline text without the status markers: what a reviewer actually follows."""
    return [l.rstrip() for l in text.splitlines() if not any(m in l for m in _STATUS_MARKERS)]


def _replace_with_retry(src: str, dst: str, attempts: int = 8, delay_s: float = 0.05) -> None:
    """os.replace, retried briefly on PermissionError. On Windows another process (antivirus, search indexer) can hold a file that was
    just written for a few milliseconds, which makes os.replace fail with WinError 5 or 32. Any other error is raised at once."""
    import time
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay_s * (i + 1))


def approve_guideline(version: str, approver_name: str, approver_role: str, approved_at: str, evidence_reference: str, operator: str,
                      domain_expert_reviewed: bool = False, pilot_ratification_permitted: bool = False, root: Optional[str] = None,
                      now: Optional[datetime] = None, directory: Optional[str] = None, test_only: bool = False) -> Dict[str, Any]:
    """Move a guideline from PROJECT_REVIEW_REQUIRED to APPROVED_BY_PROJECT and record WHO approved it, in a separate read-only record
    bound to the SHA-256 of the exact approved text.

    test_only=True writes a SYNTHETIC approval for automated tests: status TEST_ONLY (never counts), exactly the reserved synthetic values,
    a visible warning, and it is refused in the real guideline folder and the real audit log. A genuine approval (test_only=False) refuses
    the reserved synthetic values. The CLI exposes only the genuine path.

    Everything is supplied by the caller from the approval evidence; nothing is defaulted or invented. Only the two status markers in the
    file change (checked); the pre-approval text is kept as a read-only history copy. Verdict events already in the audit log are never
    touched, and they keep the status and hash they were recorded under."""
    d = directory or GUIDELINE_DIR
    info = guideline_info(version, d)
    if info is None:
        raise CropReviewError(f"no guideline file declares version {version!r}")
    if info["status"] != PENDING_STATUS:
        raise CropReviewError(f"{version} has status {info['status']}; only {PENDING_STATUS} can be approved")
    fields = {"approver name": approver_name, "approver role": approver_role, "approval evidence reference": evidence_reference}
    for label, v in fields.items():
        if not (v or "").strip():
            raise CropReviewError(f"the {label} is required exactly as given in the approval evidence")
    try:
        when = datetime.fromisoformat((approved_at or "").strip().replace("Z", "+00:00"))
    except ValueError:
        raise CropReviewError("approved_at must be an ISO-8601 date-time that includes a time zone, e.g. 2026-11-15T10:30:00+05:30")
    if when.tzinfo is None:
        raise CropReviewError("approved_at must include a time zone")
    clock = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    if when.astimezone(timezone.utc) > clock.replace(microsecond=0) + timedelta(minutes=5):
        raise CropReviewError("approved_at is in the future")
    if test_only:
        if (approver_name, approver_role, evidence_reference) != (SYNTHETIC_APPROVER_NAME, SYNTHETIC_APPROVER_ROLE, SYNTHETIC_EVIDENCE_REF):
            raise CropReviewError(f"a test-only approval must use exactly approver_name={SYNTHETIC_APPROVER_NAME!r}, "
                                  f"approver_role={SYNTHETIC_APPROVER_ROLE!r} and evidence_reference={SYNTHETIC_EVIDENCE_REF!r}")
        if is_real_guideline_dir(d):
            raise CropReviewError("a SYNTHETIC test-only approval may only be written to a throw-away folder, never to the real guideline folder")
        if root and is_real_review_root(root):
            raise CropReviewError("a SYNTHETIC test-only approval never enters the real crop-review audit log")
    elif is_synthetic_approval_value(approver_name, approver_role, evidence_reference):
        raise CropReviewError("these values are reserved for SYNTHETIC test fixtures and cannot be used for a genuine approval")
    target = TEST_ONLY_STATUS if test_only else APPROVED_STATUS
    operator = check_reviewer(operator)
    raw = open(info["path"], "rb").read()
    text = raw.decode("utf-8")
    old1, old2 = f"guideline_status: {PENDING_STATUS}", f"**guideline_status = {PENDING_STATUS}**"
    if text.count(old1) != 1 or text.count(old2) != 1:
        raise CropReviewError("unexpected status markers in the guideline file; it was not changed")
    new_text = text.replace(old1, f"guideline_status: {target}").replace(old2, f"**guideline_status = {target}**")
    if domain_expert_reviewed:
        if text.count("domain_expert_reviewed: false") != 1:
            raise CropReviewError("unexpected domain_expert_reviewed marker; the guideline file was not changed")
        new_text = new_text.replace("domain_expert_reviewed: false", "domain_expert_reviewed: true")
    before_lines, after_lines = substantive_lines(text), substantive_lines(new_text)
    if before_lines != after_lines:  # report exactly what differs so an unexpected failure can be diagnosed
        where = next(((i, x, y) for i, (x, y) in enumerate(zip(before_lines, after_lines)) if x != y),
                     (min(len(before_lines), len(after_lines)), None, None))
        raise CropReviewError(f"internal check failed: more than the status markers would change (first difference at substantive "
                              f"line {where[0]}: {where[1]!r} -> {where[2]!r}; {len(before_lines)} vs {len(after_lines)} lines; "
                              f"file {os.path.basename(info['path'])}, {len(raw)} bytes)")
    new_bytes = new_text.encode("utf-8")
    new_sha = hashlib.sha256(new_bytes).hexdigest()
    hist_dir = os.path.join(d, HISTORY_SUBDIR)
    hist = os.path.join(hist_dir, f"{version}__{info['sha256'][:12]}.md")
    os.makedirs(hist_dir, exist_ok=True)
    if os.path.exists(hist):
        if sha256_file(hist) != info["sha256"]:
            raise CropReviewError("a different history copy already exists; refusing to overwrite")
    else:
        write_bytes(hist, raw, lock=True)
    rec_path = approval_record_path(version, d)
    if os.path.exists(rec_path):
        raise CropReviewError("an approval record already exists for this version; refusing to overwrite it")
    rec = {"schema": 1, "type": "guideline_approval", "guideline_version": version, "guideline_file": os.path.basename(info["path"]),
           "guideline_sha256": new_sha, "previous_guideline_sha256": info["sha256"], "previous_status": PENDING_STATUS,
           "approved_status": target, "approval_status": target, "synthetic": bool(test_only), "test_only": bool(test_only),
           **({"warning": SYNTHETIC_WARNING} if test_only else {}),
           "approver_name": approver_name.strip(), "approver_role": approver_role.strip(),
           "approved_at": when.isoformat(), "evidence_reference": evidence_reference.strip(), "operator": operator,
           "recorded_at": utc_iso(now), "domain_expert_reviewed": bool(domain_expert_reviewed),
           "pilot_ratification_permitted": bool(pilot_ratification_permitted), "text_change": "status markers only (checked)",
           "history_copy": os.path.join(HISTORY_SUBDIR, os.path.basename(hist)), "historical_verdict_events_modified": False}
    rec["record_sha256"] = _record_digest(rec)
    atomic_write_json(rec_path, rec, lock=True)
    tmp = info["path"] + ".tmp"
    try:
        with open(tmp, "wb") as f:
            f.write(new_bytes)
        _replace_with_retry(tmp, info["path"])
    except OSError as e:  # leave nothing half-approved
        os.chmod(rec_path, 0o666)
        os.remove(rec_path)
        raise CropReviewError(f"could not update the guideline file; the approval record was removed: {e}")
    if root:
        audit_log(root).append({"type": EVENT_APPROVAL, "timestamp": rec["recorded_at"], "actor": "operator", "operator": operator,
                                "guideline_version": version, "guideline_sha256": new_sha, "previous_guideline_sha256": info["sha256"],
                                "approval_record_file_sha256": sha256_file(rec_path), "approver_name": rec["approver_name"],
                                "approver_role": rec["approver_role"], "approved_at": rec["approved_at"],
                                "evidence_reference": rec["evidence_reference"], "approval_status": target, "test_only": bool(test_only),
                                **({"warning": SYNTHETIC_WARNING} if test_only else {}),
                                "note": "guideline approval anchored; no verdict recorded or changed by this event"})
    return rec


def ratification_assessment(root: str, set_id: str, version: str, directory: Optional[str] = None) -> Dict[str, Any]:
    """READ-ONLY. Can verdicts recorded earlier under this guideline be explicitly ratified? It never ratifies anything, writes nothing,
    and changes no event. Approval of the guideline does NOT by itself make earlier pilot verdicts count."""
    d = directory or GUIDELINE_DIR
    info = guideline_info(version, d)
    events = [e for e in audit_log(root).events() if e.get("type") == EVENT_REVIEW and e.get("guideline_version") == version
              and not counts_toward_verification(e)]
    ids = {r["crop_id"] for r in cand.load_manifest(root, set_id)["crops"]}
    events = [e for e in events if e["crop_id"] in ids]
    approved = bool(info and info["status"] in VERIFYING_GUIDELINE_STATUSES)
    rec = info.get("approval") if info else None
    blockers: List[str] = []
    if not approved:
        if info and info["status"] == TEST_ONLY_STATUS:
            blockers.append("the guideline is not approved: it carries only a SYNTHETIC test-only approval, which never permits ratification")
        else:
            blockers.append(f"the guideline is not approved (status: {info['status'] if info else 'not registered'})")
    elif not rec.get("pilot_ratification_permitted"):
        blockers.append("the approval evidence does not state that pilot reviews may be ratified (pilot_ratification_permitted is false)")
    text_checks = []
    for sha in sorted({e.get("guideline_sha256") for e in events}):
        hist = os.path.join(d, HISTORY_SUBDIR, f"{version}__{(sha or '')[:12]}.md")
        if info and sha == info["sha256"]:
            same, how = True, "the events were recorded under the current text itself"
        elif os.path.isfile(hist) and approved:
            same = substantive_lines(open(hist, encoding="utf-8").read()) == substantive_lines(open(info["path"], encoding="utf-8").read())
            how = "history copy compared with the approved text, status markers ignored"
        else:
            same, how = None, "pre-approval text not available for comparison" if approved else "not approved yet"
        text_checks.append({"recorded_under_sha256": sha, "substantive_text_unchanged": same, "how": how, "events": sum(1 for e in events if e.get("guideline_sha256") == sha)})
        if approved and same is False:
            blockers.append(f"the approved text differs in substance from the text the reviewers used ({(sha or '')[:12]})")
        if approved and same is None:
            blockers.append(f"the text the reviewers used ({(sha or '')[:12]}) cannot be compared with the approved text")
    reviewers = sorted({e["reviewer"] for e in events})
    return {
        "guideline_version": version, "guideline_status": info["status"] if info else None, "approval_record_present": bool(rec),
        "pilot_events_considered": len(events), "reviewers_who_would_need_to_act": reviewers,
        "events_per_reviewer": {r: sum(1 for e in events if e["reviewer"] == r) for r in reviewers}, "text_checks": text_checks,
        "can_be_ratified": not blockers, "blockers": blockers, "ratified_automatically": False, "ratification_performed": False,
        "an_explicit_ratification_would_require": [
            "the approval evidence explicitly permits ratifying pilot reviews",
            "the approved text is substantively identical to the text the reviewers used",
            "EACH reviewer personally re-affirms their own verdicts, naming the events (seq and hash) they ratify",
            "ratification is recorded as new hash-chained events; the original events stay unchanged"],
        "alternative": "repeat the reviews under the approved text (new events that count immediately)",
        "note": "Nothing here counts toward verification. Verdicts recorded before approval keep their original guideline status.",
    }


# ----------------------------------------------------------------- adjudication of a disagreement (blind package + coordinator case file)
ADJUDICATION_DIR = "adjudication"
EVENT_ADJ_CASE = "adjudication_case_opened"
README_ADJUDICATION = """Adjudication package {package_id}  (1 crop)

You are the adjudicator for ONE crop on which two reviewers disagreed. You are not told what they decided. Open index.html in a browser
(no network is used), inspect the crop at full size, and choose exactly ONE verdict. Nothing is pre-selected.
A written rationale of at least {minnote} characters is REQUIRED for every verdict.
You must be a different person from both reviewers. Enter your real full name and the approved guideline version, then
"Download decisions (JSON)". Model predictions are intentionally not shown.
"""


def adjudication_case_path(root: str, case_id: str) -> str:
    return os.path.join(root, ADJUDICATION_DIR, case_id + ".json")


def open_adjudication_case(root: str, set_id: str, crop_id: str, reviewer_a: str, reviewer_b: str, operator: str,
                           now: Optional[datetime] = None) -> Dict[str, Any]:
    """Prepare one disputed crop for a named domain-expert adjudicator. Builds a BLIND single-crop package (no reviewer verdicts) and a
    read-only coordinator case file that records the disagreement. Nothing is decided and no verdict is recorded."""
    m = cand.load_manifest(root, set_id)
    rec = next((r for r in m["crops"] if r["crop_id"] == crop_id), None)
    if rec is None:
        raise CropReviewError(f"{crop_id} is not in candidate set {set_id}")
    latest = _latest_by_reviewer(audit_log(root).events())
    ea, eb = latest.get((crop_id, reviewer_a)), latest.get((crop_id, reviewer_b))
    if ea is None or eb is None:
        raise CropReviewError("both named reviewers must have a recorded verdict on this crop")
    if ea["verdict"] == eb["verdict"]:
        raise CropReviewError("the two reviewers agree on this crop; there is nothing to adjudicate")
    operator = check_reviewer(operator)
    ver = cand.verify_candidate_set(root, set_id)
    if not ver["ok"]:
        raise CropReviewError("candidate set failed verification: " + "; ".join(ver["problems"][:3]))
    created = utc_iso(now)
    case_id = "ADJ-" + crop_id[4:]
    package_id = "pkg_" + set_id + "_adj_" + crop_id[4:12]
    cpath, pdir = adjudication_case_path(root, case_id), package_dir(root, package_id)
    if os.path.exists(cpath) or os.path.exists(pdir):
        raise CropReviewError(f"an adjudication case already exists for {crop_id}")
    mhash = sha256_file(cand.manifest_path(root, set_id))
    src_png = os.path.join(cand.candidate_dir(root, set_id), *rec["crop_file"].split("/"))
    os.makedirs(os.path.join(pdir, "crops"), exist_ok=True)
    shutil.copyfile(src_png, os.path.join(pdir, "crops", crop_id + ".png"))
    os.chmod(os.path.join(pdir, "crops", crop_id + ".png"), 0o444)
    ctx = _context_image(rec["source_image_path"], rec["crop_xyxy"])
    if ctx:
        write_bytes(os.path.join(pdir, "context", crop_id + ".jpg"), ctx, lock=True)
    item = {"crop_id": crop_id, "crop_image": f"crops/{crop_id}.png", "context_image": f"context/{crop_id}.jpg" if ctx else None,
            "crop_size": rec["crop_size"]}
    package = {"schema": 1, "package_id": package_id, "set_id": set_id, "created_at": created, "review_round": ADJUDICATION_ROUND,
               "adjudication": True, "candidate_manifest_sha256": mhash, "crop_count": 1, "allowed_verdicts": list(VERDICTS),
               "notes_required_for": list(VERDICTS), "min_note_length": ADJUDICATION_MIN_NOTE, "blinded": True,
               "other_reviewers_decisions_in_package": False, "defect_predictions_in_package": False,
               "blade_hint_confidence_in_package": False, "group_frame_coordinates_in_package": False, "default_verdict": None,
               "preselected_verdicts": 0, "automatically_classified_crops": 0, "items": [item]}
    atomic_write_json(os.path.join(pdir, "review_items.json"), {"package_id": package_id, "allowed_verdicts": list(VERDICTS), "items": [item]}, lock=True)
    atomic_write_json(os.path.join(pdir, "package_manifest.json"), package, lock=True)
    write_bytes(os.path.join(pdir, "index.html"), render_html(package).encode("utf-8"), lock=True)
    write_bytes(os.path.join(pdir, "README.txt"), README_ADJUDICATION.format(package_id=package_id, minnote=ADJUDICATION_MIN_NOTE).encode("utf-8"), lock=True)

    def side(ev: Dict[str, Any]) -> Dict[str, Any]:
        return {"reviewer": ev["reviewer"], "verdict": ev["verdict"], "event_seq": ev["seq"], "event_hash": ev["hash"],
                "guideline_version": ev["guideline_version"], "guideline_status_when_recorded": ev.get("guideline_status"),
                "review_round": ev.get("review_round")}

    case = {"schema": 1, "type": "adjudication_case", "case_id": case_id, "status": "OPEN", "created_at": created, "operator": operator,
            "set_id": set_id, "crop_id": crop_id, "visual_group_id": rec["visual_group_id"], "frame_name": rec["frame_name"],
            "crop_xyxy": rec["crop_xyxy"], "crop_sha256": rec["crop_sha256"], "source_sha256": rec["source_sha256"],
            "disagreement": [side(ea), side(eb)], "adjudication_package_id": package_id, "adjudicator": None,
            "adjudicator_requirements": ["named domain expert", f"a different person from {reviewer_a} and {reviewer_b}",
                                         "reviews blind (the package does not show the two verdicts)",
                                         f"gives a written rationale (>= {ADJUDICATION_MIN_NOTE} characters)",
                                         "uses the APPROVED guideline version, otherwise the verdict is pilot evidence only"],
            "coordinator_only": "This file shows both reviewers' verdicts. Do NOT give it to the adjudicator; give only the package folder.",
            "resolved": False, "outcome": None}
    case["case_sha256"] = _record_digest({**case, "record_sha256": None})
    atomic_write_json(cpath, case, lock=True)
    audit_log(root).append({"type": EVENT_ADJ_CASE, "timestamp": created, "actor": "operator", "operator": operator, "case_id": case_id,
                            "crop_id": crop_id, "package_id": package_id, "case_file_sha256": sha256_file(cpath),
                            "reviewer_events": [{"reviewer": x["reviewer"], "seq": x["event_seq"], "hash": x["event_hash"]} for x in case["disagreement"]],
                            "note": "adjudication case opened; no verdict recorded, nothing resolved"})
    return {"case": case, "package": package, "case_file": cpath}


def verified_domain_selection(root: str, set_id: str, required_reviewers: int = REQUIRED_REVIEWERS_DEFAULT) -> Dict[str, List[str]]:
    """Crop ids per domain, ONLY those with agreed human verdicts. In-memory; creates no files and no folders.
    Raises NotVerified if either domain has no verified crop."""
    m = cand.load_manifest(root, set_id)
    states = crop_states(audit_log(root).events(), [r["crop_id"] for r in m["crops"]], required_reviewers)
    sel = {"healthy_blade": [], "erosion_blade": []}
    for cid, s in states.items():
        if s["agreed_verdict"] in DOMAIN_VERDICTS:
            sel[DOMAIN_VERDICTS[s["agreed_verdict"]]].append(cid)
    if not sel["healthy_blade"] or not sel["erosion_blade"]:
        raise NotVerified("both domains need human-verified crops (agreed by the required number of reviewers under a non-draft "
                          f"guideline) before any trainA/trainB can be considered; healthy={len(sel['healthy_blade'])} "
                          f"erosion={len(sel['erosion_blade'])}")
    return sel


def verify_audit(root: str, set_id: Optional[str] = None) -> Dict[str, Any]:
    log = audit_log(root)
    problems = log.verify()
    events = log.events()
    if set_id:
        ids = {r["crop_id"] for r in cand.load_manifest(root, set_id)["crops"]}
        for ev in events:
            if ev.get("type") == EVENT_REVIEW and ev["crop_id"] not in ids:
                problems.append(f"event {ev['seq']}: unknown crop {ev['crop_id']}")
            if ev.get("type") == EVENT_REVIEW and ev["verdict"] not in VERDICTS:
                problems.append(f"event {ev['seq']}: illegal verdict {ev['verdict']!r}")
            if ev.get("type") == EVENT_REVIEW and (ev["reviewer"].lower() in RESERVED_REVIEWERS):
                problems.append(f"event {ev['seq']}: reserved reviewer name")
    for ev in events:
        if ev.get("type") == EVENT_CORRECTION:
            p = correction_path(root, ev["correction_id"])
            if not os.path.isfile(p) or sha256_file(p) != ev["correction_record_file_sha256"]:
                problems.append(f"event {ev['seq']}: correction record {ev['correction_id']} missing or changed")
    for ev in events:
        if ev.get("type") == EVENT_APPROVAL and is_real_review_root(root) and (
                ev.get("test_only") or is_synthetic_approval_value(ev.get("approver_name"), ev.get("approver_role"), ev.get("evidence_reference"))):
            problems.append(f"event {ev['seq']}: SYNTHETIC test-only approval found in the real crop-review audit log")
        if ev.get("type") == EVENT_REVIEW and is_real_review_root(root) and ev.get("guideline_status") == TEST_ONLY_STATUS:
            problems.append(f"event {ev['seq']}: verdict under a SYNTHETIC test-only guideline found in the real crop-review audit log")
        if ev.get("type") == EVENT_APPROVAL:
            p = approval_record_path(ev["guideline_version"])
            if not os.path.isfile(p) or sha256_file(p) != ev["approval_record_file_sha256"]:
                problems.append(f"event {ev['seq']}: approval record for {ev['guideline_version']} missing or changed")
        if ev.get("type") == EVENT_ADJ_CASE:
            p = adjudication_case_path(root, ev["case_id"])
            if not os.path.isfile(p) or sha256_file(p) != ev["case_file_sha256"]:
                problems.append(f"event {ev['seq']}: adjudication case {ev['case_id']} missing or changed")
    return {"ok": not problems, "problems": problems, "events": len(events), "approval_events": sum(1 for e in events if e.get("type") == EVENT_APPROVAL),
            "adjudication_cases": sum(1 for e in events if e.get("type") == EVENT_ADJ_CASE), "correction_events": sum(1 for e in events if e.get("type") == EVENT_CORRECTION),
            "package_events": sum(1 for e in events if e.get("type") == EVENT_PACKAGE),
            "verdict_events": sum(1 for e in events if e.get("type") == EVENT_REVIEW),
            "chain_head": log.head()}
