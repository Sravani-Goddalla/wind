"""US-GAN-03: YOLO labels for SYNTHETIC images, created only from a trustworthy label source.

Label sources
  generation_mask     the generator's own mask (mask-guided synthesis, e.g. procedural-v2). The box is derived from the
                      saved mask, never from a model and never from the image.
  human_review        boxes a named human drew on the synthetic image, anchored in a hash-chained audit log under the
                      synthetic root. The contract is implemented; the synthetic box-review workflow is NOT, so creating
                      such a label fails with HUMAN_REVIEW_NOT_AVAILABLE.
  approved_localizer  boxes from a localizer with a complete APPROVED record in gan/localizer_approvals.json. The register
                      approves nothing, so this fails with LOCALIZER_NOT_APPROVED. Model predictions are suggestions only.
  none                no reliable localization (CycleGAN / whole-image translation). NO label file is written: not an
                      empty .txt, not a whole-image box, not a difference-map box, not a predicted box.

An empty label file means "verified clean" to the real-data tooling (empty_label_means_clean). A synthetic label file is
therefore never allowed to be empty.

Synthetic data is never evaluation eligible, whatever its label source.
"""
from __future__ import annotations

import enum
import json
import math
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .models import GanError, GenerationMode
from .provenance import canonical, is_aware_iso, mask_to_box, sha256_bytes, sha256_file, write_bytes, yolo_line

HERE = os.path.dirname(os.path.abspath(__file__))
LOCALIZER_APPROVALS_PATH = os.path.join(HERE, "localizer_approvals.json")
LABEL_SCHEMA = "US-GAN-03-v1"
IMAGE_META_SCHEMA_VERSION = 2  # schema 1 = pre-US-GAN-03 procedural-v2 metadata (generation_mask only)
SYNTHETIC_REVIEW_DIRNAME = "_synthetic_label_review"  # under the synthetic root; NEVER the real annotation audit log
SYNTHETIC_REVIEW_EVENT = "synthetic_box_review"
HUMAN_REVIEW_WORKFLOW_AVAILABLE = False  # flip only when the synthetic box-review workflow exists and is approved
EDGE_TOLERANCE = 1e-5  # normalised; 6-decimal YOLO rounding moves an edge by < 1e-6
_HEX64 = re.compile(r"[0-9a-f]{64}")
# same names as annotation_review.RESERVED_REVIEWERS (a test keeps them equal)
RESERVED_REVIEWERS = {"model", "auto", "system", "ai", "bot", "script", "yolo", "automatic"}
SYNTHETIC_TEST_EVIDENCE = "SYNTHETIC_TEST_APPROVAL_DO_NOT_USE"


class LabelSource(str, enum.Enum):
    GENERATION_MASK = "generation_mask"
    HUMAN_REVIEW = "human_review"
    APPROVED_LOCALIZER = "approved_localizer"
    NONE = "none"


class LabelStatus(str, enum.Enum):
    LABELED = "LABELED"
    UNLABELED = "UNLABELED"
    REVIEW_REQUIRED = "REVIEW_REQUIRED"
    INVALID = "INVALID"


# eligibility reasons (training); evaluation is never eligible for synthetic data
LABEL_SOURCE_NONE = "LABEL_SOURCE_NONE"
LABEL_STATUS_UNLABELED = "LABEL_STATUS_UNLABELED"
LABEL_STATUS_INVALID = "LABEL_STATUS_INVALID"
LABEL_STATUS_REVIEW_REQUIRED = "LABEL_STATUS_REVIEW_REQUIRED"
LOCALIZER_NOT_APPROVED = "LOCALIZER_NOT_APPROVED"
HUMAN_REVIEW_NOT_AVAILABLE = "HUMAN_REVIEW_NOT_AVAILABLE"
CLASS_MAPPING_NOT_PRODUCTION_APPROVED = "CLASS_MAPPING_NOT_PRODUCTION_APPROVED"
LICENSE_GATE_NOT_APPROVED = "LICENSE_GATE_NOT_APPROVED"
NO_LABELED_IMAGES = "NO_LABELED_IMAGES"


class LabelInvalid(GanError):
    code = "LABEL_INVALID"

    def __init__(self, problems: Sequence[str]):
        self.problems = list(problems)
        super().__init__("; ".join(self.problems[:5]))


class HumanReviewNotAvailable(GanError):
    code = HUMAN_REVIEW_NOT_AVAILABLE


class LocalizerNotApproved(GanError):
    code = LOCALIZER_NOT_APPROVED


def _hex64(v: Any) -> bool:
    return isinstance(v, str) and bool(_HEX64.fullmatch(v))


# ----------------------------------------------------------------- class mapping (PoC label encoding)
def mapping_hash(names: Sequence[str]) -> str:
    """Same hash as annotation_review.mapping_hash (sha256 of the canonical JSON list)."""
    return sha256_bytes(canonical(list(names)).encode("utf-8"))


def class_mapping_record(path: str) -> Dict[str, Any]:
    """Provenance of the class mapping used to ENCODE labels. Records what exists; adds no approval.

    production_approved is True only with a separate, complete production_approval block (a project-governance
    dependency). The current repository mapping has none."""
    if not os.path.isfile(path):
        return {"path": os.path.abspath(path), "exists": False, "names": None, "mapping_hash": None,
                "stored_mapping_hash": None, "hash_verified": False, "file_sha256": None, "approved_by": None,
                "approved_at": None, "resolved_from": None, "production_approved": False,
                "production_approval_problems": ["class mapping file not found"]}
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    names = [str(n) for n in m.get("names") or []]
    recomputed = mapping_hash(names)
    ok, problems = production_approval_check(m, recomputed)
    return {"path": os.path.abspath(path), "exists": True, "names": names, "mapping_hash": recomputed,
            "stored_mapping_hash": m.get("mapping_hash"), "hash_verified": m.get("mapping_hash") == recomputed,
            "file_sha256": sha256_file(path), "approved_by": m.get("approved_by"), "approved_at": m.get("approved_at"),
            "resolved_from": m.get("resolved_from"), "production_approved": ok, "production_approval_problems": problems}


def production_approval_check(mapping: Dict[str, Any], recomputed_hash: str) -> Tuple[bool, List[str]]:
    pa = mapping.get("production_approval")
    if not isinstance(pa, dict):
        return False, ["no production_approval record (project-governance dependency)"]
    problems = []
    if pa.get("status") != "APPROVED":
        problems.append("production_approval.status is not APPROVED")
    who = str(pa.get("approved_by") or "").strip()
    if not who or who.lower() in RESERVED_REVIEWERS:
        problems.append("production_approval.approved_by must be a real person")
    if not is_aware_iso(pa.get("approved_at")):
        problems.append("production_approval.approved_at must be timezone-aware")
    ev = str(pa.get("evidence_reference") or "").strip()
    if not ev or ev == SYNTHETIC_TEST_EVIDENCE:
        problems.append("production_approval.evidence_reference is missing or synthetic")
    if pa.get("mapping_hash") != recomputed_hash or mapping.get("mapping_hash") != recomputed_hash:
        problems.append("production_approval.mapping_hash does not match the class names")
    return not problems, problems


# ----------------------------------------------------------------- strict YOLO validation
def validate_yolo_text(text: Any, *, n_classes: int, expected_class_id: Optional[int] = None,
                       tolerance: float = EDGE_TOLERANCE) -> List[Dict[str, float]]:
    """Strictly validate a SYNTHETIC YOLO label. Returns the parsed boxes or raises LabelInvalid.

    Rules: not empty; LF line endings with a final newline; exactly 5 tokens per line; integer class id in range and equal
    to expected_class_id; finite cx, cy, w, h; 0<=cx,cy<=1; 0<w,h<=1; every edge inside the image within `tolerance`;
    no duplicate lines (textually or numerically)."""
    problems: List[str] = []
    if not isinstance(text, str):
        raise LabelInvalid(["label is not text"])
    if text.strip() == "":
        raise LabelInvalid(["label is empty (an empty synthetic label must never mean verified clean)"])
    if "\r" in text:
        problems.append("label must use LF line endings")
    if not text.endswith("\n"):
        problems.append("label must end with a newline")
    lines = text[:-1].split("\n") if text.endswith("\n") else text.split("\n")
    boxes: List[Dict[str, float]] = []
    seen_text, seen_vals = set(), set()
    for i, raw in enumerate(lines, 1):
        line = raw.strip("\r")
        if line.strip() == "":
            problems.append(f"line {i}: blank line")
            continue
        tok = line.split()
        if len(tok) != 5:
            problems.append(f"line {i}: expected 5 tokens 'class cx cy w h', got {len(tok)}")
            continue
        if not re.fullmatch(r"\d+", tok[0]):
            problems.append(f"line {i}: class id {tok[0]!r} is not a non-negative integer")
            continue
        cid = int(tok[0])
        try:
            cx, cy, w, h = (float(t) for t in tok[1:])
        except ValueError:
            problems.append(f"line {i}: non-numeric coordinate")
            continue
        if not all(math.isfinite(v) for v in (cx, cy, w, h)):
            problems.append(f"line {i}: coordinates must be finite")
            continue
        if not 0 <= cid < n_classes:
            problems.append(f"line {i}: class id {cid} outside 0..{n_classes - 1}")
        if expected_class_id is not None and cid != expected_class_id:
            problems.append(f"line {i}: class id {cid} does not match the target class id {expected_class_id}")
        if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0):
            problems.append(f"line {i}: centre must be within 0..1")
        if not (0.0 < w <= 1.0 and 0.0 < h <= 1.0):
            problems.append(f"line {i}: width and height must be > 0 and <= 1")
        if (cx - w / 2 < -tolerance or cx + w / 2 > 1 + tolerance or cy - h / 2 < -tolerance
                or cy + h / 2 > 1 + tolerance):
            problems.append(f"line {i}: box edges fall outside the image")
        key = (cid, round(cx, 6), round(cy, 6), round(w, 6), round(h, 6))
        if line in seen_text or key in seen_vals:
            problems.append(f"line {i}: duplicate label line")
        seen_text.add(line)
        seen_vals.add(key)
        boxes.append({"class_id": cid, "cx": cx, "cy": cy, "w": w, "h": h})
    if problems:
        raise LabelInvalid(problems)
    return boxes


def check_names(synthetic_id: str, files: Dict[str, Optional[str]]) -> None:
    """Every file of one synthetic image is named <synthetic_id>.<ext>."""
    bad = [f"{k} {p!r}" for k, p in files.items() if p is not None
           and os.path.splitext(os.path.basename(p))[0] != synthetic_id]
    if bad:
        raise LabelInvalid([f"file name does not match synthetic_id {synthetic_id!r}: " + ", ".join(bad)])


def check_box_in_image(box: Sequence[int], width: int, height: int) -> None:
    x1, y1, x2, y2 = box
    problems = []
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        problems.append(f"box {list(box)} is not inside the {width}x{height} image with width and height > 0")
    if problems:
        raise LabelInvalid(problems)


# ----------------------------------------------------------------- generation_mask
def generation_mask_label(mask8: np.ndarray, *, alpha_threshold: float, min_mask_pixels: int, class_names: Sequence[str],
                          target_class: str, image_shape: Tuple[int, int], generator_box: Optional[Sequence[int]] = None
                          ) -> Dict[str, Any]:
    """mask -> box -> YOLO line -> strict validation. Nothing is written here.

    The box is re-derived from the mask; a box the generator reports must equal it (no other box is ever accepted)."""
    if mask8 is None:
        raise LabelInvalid(["generation_mask label requires a mask"])
    h, w = image_shape
    if mask8.shape[:2] != (h, w):
        raise LabelInvalid([f"mask shape {mask8.shape[:2]} differs from the image shape {(h, w)}"])
    if target_class not in class_names:
        raise LabelInvalid([f"target class {target_class!r} is not in the class mapping"])
    box = mask_to_box(mask8, alpha_threshold, min_mask_pixels)
    if box is None:
        raise LabelInvalid(["mask has too few pixels above the threshold"])
    if generator_box is not None and list(generator_box) != list(box):
        raise LabelInvalid([f"generator box {list(generator_box)} differs from the box derived from its mask {box}"])
    check_box_in_image(box, w, h)
    cid = list(class_names).index(target_class)
    text = yolo_line(cid, box, w, h)
    validate_yolo_text(text, n_classes=len(class_names), expected_class_id=cid)
    return {"box_xyxy": box, "class_id": cid, "text": text}


def write_label_and_verify(path: str, text: str, *, n_classes: int, expected_class_id: int) -> str:
    """Write a locked label file, read it back from disk and validate it again. Returns its sha256."""
    validate_yolo_text(text, n_classes=n_classes, expected_class_id=expected_class_id)
    data = text.encode("utf-8")
    write_bytes(path, data, lock=True)
    with open(path, "rb") as f:
        back = f.read()
    if back != data:
        raise LabelInvalid(["label read back from disk differs from what was written"])
    validate_yolo_text(back.decode("utf-8", errors="strict"), n_classes=n_classes, expected_class_id=expected_class_id)
    return sha256_bytes(back)


def generation_mask_fields(*, label_file: str, label_sha256: str, mask_sha256: str, threshold: float,
                           min_mask_pixels: int, box: Sequence[int], class_record: Dict[str, Any]) -> Dict[str, Any]:
    return {"label_source": LabelSource.GENERATION_MASK.value, "label_status": LabelStatus.LABELED.value,
            "label_file": label_file, "label_sha256": label_sha256, "class_mapping_hash": class_record["mapping_hash"],
            "label_evidence": {"mask_sha256": mask_sha256, "threshold": float(threshold),
                               "min_mask_pixels": int(min_mask_pixels), "generated_box": [int(v) for v in box]}}


# ----------------------------------------------------------------- none
def none_fields(reason: str, class_record: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    if not reason or not str(reason).strip():
        raise LabelInvalid(["label_source none needs a reason"])
    return {"label_source": LabelSource.NONE.value, "label_status": LabelStatus.UNLABELED.value,
            "label_file": None, "label_sha256": None,
            "class_mapping_hash": (class_record or {}).get("mapping_hash"),
            "label_evidence": {"reason": str(reason)}}


def assert_no_label_file(labels_dir: str, synthetic_id: str) -> None:
    for ext in (".txt", ".TXT"):
        p = os.path.join(labels_dir, synthetic_id + ext)
        if os.path.lexists(p):
            raise LabelInvalid([f"an unlabeled image must have no label file: {p}"])


# ----------------------------------------------------------------- human_review (contract only)
def create_human_review_label(*_args, **_kwargs):
    raise HumanReviewNotAvailable("the synthetic box-review workflow does not exist yet; human_review labels cannot be "
                                  "created and no review record is faked")


def synthetic_review_log_path(synthetic_root: str) -> str:
    return os.path.join(synthetic_root, SYNTHETIC_REVIEW_DIRNAME, "audit_log.jsonl")


def _verify_chain(events: List[Dict[str, Any]]) -> List[str]:
    problems, prev = [], "0" * 64
    for i, ev in enumerate(events, 1):
        body = {k: v for k, v in ev.items() if k != "hash"}
        if ev.get("seq") != i:
            problems.append(f"event {i}: bad sequence number")
        if ev.get("prev_hash") != prev:
            problems.append(f"event {i}: broken chain link")
        if sha256_bytes(canonical(body).encode("utf-8")) != ev.get("hash"):
            problems.append(f"event {i}: content hash mismatch")
        prev = ev.get("hash")
    return problems


def validate_human_review_evidence(meta: Dict[str, Any], label_text: Optional[str], *, synthetic_root: str,
                                   image_path: str, class_record: Dict[str, Any]) -> List[str]:
    """Problems with a human_review label (empty list = the evidence is consistent). Even consistent evidence is not
    accepted for training while HUMAN_REVIEW_WORKFLOW_AVAILABLE is False."""
    problems: List[str] = []
    ev_meta = meta.get("label_evidence") or {}
    reviewer = str(ev_meta.get("reviewer") or "").strip()
    if not reviewer or reviewer.lower() in RESERVED_REVIEWERS:
        problems.append("reviewer must be a real, non-reserved person")
    guideline = ev_meta.get("review_guideline")
    if not isinstance(guideline, dict) or not guideline.get("version") or not guideline.get("status"):
        problems.append("review guideline version and approval status must be recorded")
    log = synthetic_review_log_path(synthetic_root)
    if not os.path.isfile(log):
        problems.append("synthetic review audit log does not exist")
        return problems
    with open(log, encoding="utf-8") as f:
        events = [json.loads(l) for l in f if l.strip()]
    problems += _verify_chain(events)
    event = next((e for e in events if e.get("hash") == ev_meta.get("review_event_hash")), None)
    if event is None or event.get("type") != SYNTHETIC_REVIEW_EVENT:
        problems.append("review event not found in the synthetic review audit log")
        return problems
    if event.get("reviewer") != reviewer:
        problems.append("reviewer differs from the audit event")
    if event.get("synthetic_id") != meta.get("synthetic_id"):
        problems.append("audit event is for another synthetic image")
    actual = sha256_file(image_path) if os.path.isfile(image_path) else None
    if not (event.get("image_sha256") == meta.get("image_sha256") == actual):
        problems.append("image sha256 does not match the audit event and the file on disk")
    if not (event.get("mapping_hash") == meta.get("class_mapping_hash") == class_record.get("mapping_hash")):
        problems.append("class mapping hash does not match")
    expected = "".join(l + "\n" for l in event.get("yolo_lines") or [])
    if label_text != expected:
        problems.append("label file differs from the boxes in the audit event")
    try:
        names = class_record.get("names") or []
        validate_yolo_text(label_text, n_classes=len(names), expected_class_id=meta.get("class_id"))
    except LabelInvalid as e:
        problems += e.problems
    return problems


# ----------------------------------------------------------------- approved_localizer
REQUIRED_LOCALIZER_FIELDS = ("name", "version", "weights_sha256", "software_license_decision", "weights_license_evidence",
                             "holdout_evaluation_reference", "approved_at", "approved_by", "evidence")


class LocalizerRegistry:
    def __init__(self, data: Dict[str, Any], sha256: Optional[str] = None, path: Optional[str] = None):
        self.data, self.sha256, self.path = data, sha256, path

    @classmethod
    def load(cls, path: str = LOCALIZER_APPROVALS_PATH) -> "LocalizerRegistry":
        with open(path, "rb") as f:
            raw = f.read()
        return cls(json.loads(raw.decode("utf-8")), sha256_bytes(raw), os.path.abspath(path))

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "LocalizerRegistry":
        return cls(d)

    def records(self) -> Dict[str, Dict[str, Any]]:
        return dict(self.data.get("localizers") or {})

    def problems(self, key: str, weights_sha256: Optional[str] = None) -> List[str]:
        rec = self.records().get(key)
        if rec is None:
            return [f"localizer {key!r} has no record"]
        p = []
        if rec.get("status") != "APPROVED":
            p.append(f"status is {rec.get('status')!r}, not APPROVED")
        missing = [f for f in REQUIRED_LOCALIZER_FIELDS if rec.get(f) in (None, "", [], {})]
        if missing:
            p.append("missing: " + ", ".join(missing))
        if rec.get("weights_sha256") is not None and not _hex64(rec.get("weights_sha256")):
            p.append("weights_sha256 must be a lowercase sha256 hex digest")
        if weights_sha256 is not None and rec.get("weights_sha256") != weights_sha256:
            p.append("weights sha256 differs from the approved weights")
        if rec.get("approved_at") and not is_aware_iso(rec.get("approved_at")):
            p.append("approved_at must be timezone-aware")
        who = str(rec.get("approved_by") or "").strip().lower()
        if who in RESERVED_REVIEWERS:
            p.append("approved_by must be a real person")
        if rec.get("evidence") == SYNTHETIC_TEST_EVIDENCE:
            p.append("synthetic test evidence is not approval evidence")
        return p

    def require_approved(self, key: str, weights_sha256: Optional[str] = None) -> Dict[str, Any]:
        p = self.problems(key, weights_sha256)
        if p:
            raise LocalizerNotApproved(f"{key}: " + "; ".join(p))
        return self.records()[key]

    def approved_keys(self) -> List[str]:
        return sorted(k for k in self.records() if not self.problems(k))

    @staticmethod
    def record_hash(rec: Dict[str, Any]) -> str:
        return sha256_bytes(canonical(rec).encode("utf-8"))


def approved_localizer_fields(registry: LocalizerRegistry, key: str, weights_sha256: str, *, label_text: str,
                              label_file: str, n_classes: int, class_id: int, class_record: Dict[str, Any]
                              ) -> Dict[str, Any]:
    """Only for an APPROVED localizer; raises LOCALIZER_NOT_APPROVED otherwise (the register approves nothing today)."""
    rec = registry.require_approved(key, weights_sha256)
    validate_yolo_text(label_text, n_classes=n_classes, expected_class_id=class_id)
    return {"label_source": LabelSource.APPROVED_LOCALIZER.value, "label_status": LabelStatus.LABELED.value,
            "label_file": label_file, "label_sha256": sha256_bytes(label_text.encode("utf-8")),
            "class_mapping_hash": class_record["mapping_hash"],
            "label_evidence": {"localizer_name": rec["name"], "localizer_version": rec["version"],
                               "weights_sha256": rec["weights_sha256"], "approval_record_hash": registry.record_hash(rec)}}


# ----------------------------------------------------------------- metadata contract
LABEL_META_FIELDS = ("label_source", "label_status", "label_file", "label_sha256", "class_mapping_hash", "label_evidence")


def validate_label_metadata(meta: Dict[str, Any]) -> List[str]:
    """Per-source rules for schema-2 synthetic image metadata. Returns problems (empty = valid)."""
    p: List[str] = []
    for f in LABEL_META_FIELDS:
        if f not in meta:
            p.append(f"missing {f}")
    if p:
        return p
    if meta.get("evaluation_eligible") is not False:
        p.append("synthetic data is never evaluation eligible")
    try:
        src = LabelSource(meta["label_source"])
    except ValueError:
        return p + [f"unknown label_source {meta['label_source']!r}"]
    try:
        st = LabelStatus(meta["label_status"])
    except ValueError:
        return p + [f"unknown label_status {meta['label_status']!r}"]
    ev = meta.get("label_evidence") or {}
    if st is LabelStatus.INVALID:
        p.append("metadata must never be written for an INVALID label")
    if src is LabelSource.NONE:
        if st is not LabelStatus.UNLABELED:
            p.append("label_source none requires label_status UNLABELED")
        if meta["label_file"] is not None or meta["label_sha256"] is not None:
            p.append("label_source none requires label_file and label_sha256 to be null")
        if not str(ev.get("reason") or "").strip():
            p.append("label_source none requires a reason")
        if meta.get("training_eligible") is not False:
            p.append("an unlabeled synthetic image is never training eligible")
        return p
    if not _hex64(meta.get("class_mapping_hash")):
        p.append("class_mapping_hash must be a sha256 hex digest")
    labeled = st is LabelStatus.LABELED
    if labeled and (not isinstance(meta["label_file"], str) or not _hex64(meta["label_sha256"])):
        p.append("a LABELED image needs label_file and label_sha256")
    if src is LabelSource.GENERATION_MASK:
        if st is not LabelStatus.LABELED:
            p.append("generation_mask labels are LABELED")
        if meta.get("generation_mode") != GenerationMode.MASK_GUIDED_SYNTHESIS.value:
            p.append("generation_mask labels need MASK_GUIDED_SYNTHESIS")
        if not _hex64(meta.get("mask_sha256")) or ev.get("mask_sha256") != meta.get("mask_sha256"):
            p.append("generation_mask needs mask_sha256 (also in label_evidence)")
        if not isinstance(ev.get("threshold"), (int, float)):
            p.append("generation_mask needs the threshold")
        gb = ev.get("generated_box")
        if not (isinstance(gb, list) and len(gb) == 4 and all(isinstance(v, int) for v in gb)):
            p.append("generation_mask needs the generated box")
    elif src is LabelSource.HUMAN_REVIEW:
        if st not in (LabelStatus.LABELED, LabelStatus.REVIEW_REQUIRED):
            p.append("human_review labels are LABELED or REVIEW_REQUIRED")
        if not _hex64(ev.get("review_event_hash")):
            p.append("human_review needs review_event_hash")
        if not str(ev.get("reviewer") or "").strip() or str(ev.get("reviewer")).strip().lower() in RESERVED_REVIEWERS:
            p.append("human_review needs a real, non-reserved reviewer")
        if not ev.get("review_guideline"):
            p.append("human_review needs the review guideline and its approval state")
    elif src is LabelSource.APPROVED_LOCALIZER:
        for f in ("localizer_name", "localizer_version"):
            if not ev.get(f):
                p.append(f"approved_localizer needs {f}")
        for f in ("weights_sha256", "approval_record_hash"):
            if not _hex64(ev.get(f)):
                p.append(f"approved_localizer needs {f}")
    return p


# ----------------------------------------------------------------- on-disk verification (read-only)
def _read(path: str) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def verify_image_label(batch_dir: str, meta: Dict[str, Any], class_names: Sequence[str],
                       registry: Optional[LocalizerRegistry] = None) -> Dict[str, Any]:
    """Recompute one image's label status from the files NOW. Read-only. Handles schema 1 (pre-US-GAN-03) metadata."""
    import cv2
    sid = meta.get("synthetic_id", "?")
    out = {"synthetic_id": sid, "schema_version": meta.get("schema_version"), "label_source": meta.get("label_source"),
           "status": LabelStatus.INVALID.value, "problems": [], "reasons": []}
    p = out["problems"]
    src = meta.get("label_source")
    labels_dir = os.path.join(batch_dir, "labels")
    try:
        check_names(sid, {"image": meta.get("image_file"), "mask": meta.get("mask_file"), "label": meta.get("label_file")})
    except LabelInvalid as e:
        p += e.problems
    if meta.get("evaluation_eligible") is not False:
        p.append("evaluation_eligible must be false")
    if (meta.get("schema_version") or 1) >= IMAGE_META_SCHEMA_VERSION:
        p += validate_label_metadata(meta)
    if src == LabelSource.NONE.value:
        try:
            assert_no_label_file(labels_dir, sid)
        except LabelInvalid as e:
            p += e.problems
        out["status"] = LabelStatus.INVALID.value if p else LabelStatus.UNLABELED.value
        out["reasons"] = [LABEL_STATUS_INVALID] if p else [LABEL_SOURCE_NONE, LABEL_STATUS_UNLABELED]
        return out
    img_path = os.path.join(batch_dir, meta.get("image_file") or "")
    if not os.path.isfile(img_path) or sha256_file(img_path) != meta.get("image_sha256"):
        p.append("image missing or its sha256 differs from the metadata")
        out["reasons"] = [LABEL_STATUS_INVALID]
        return out
    img = cv2.imdecode(np.frombuffer(_read(img_path), np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    label_path = os.path.join(batch_dir, meta.get("label_file") or "")
    if not meta.get("label_file") or not os.path.isfile(label_path):
        p.append("label file missing")
        out["reasons"] = [LABEL_STATUS_INVALID]
        return out
    raw = _read(label_path)
    if meta.get("label_sha256") is not None and sha256_bytes(raw) != meta["label_sha256"]:
        p.append("label sha256 differs from the metadata")
    cid = meta.get("class_id")
    if not isinstance(cid, int) or not 0 <= cid < len(class_names) or class_names[cid] != meta.get("target_class"):
        p.append("class id does not match target_class in the class mapping")
    try:
        validate_yolo_text(raw.decode("utf-8", errors="strict"), n_classes=len(class_names), expected_class_id=cid)
    except (LabelInvalid, UnicodeDecodeError) as e:
        p += getattr(e, "problems", [str(e)])
    if src == LabelSource.GENERATION_MASK.value:
        mask_path = os.path.join(batch_dir, meta.get("mask_file") or "")
        if not meta.get("mask_file") or not os.path.isfile(mask_path) or sha256_file(mask_path) != meta.get("mask_sha256"):
            p.append("mask missing or its sha256 differs from the metadata")
        else:
            mask = cv2.imdecode(np.frombuffer(_read(mask_path), np.uint8), cv2.IMREAD_UNCHANGED)
            lab = (meta.get("generation_parameters") or {}).get("label") or {}
            ev = meta.get("label_evidence") or {}
            thr = ev.get("threshold", lab.get("alpha_threshold"))
            mpx = ev.get("min_mask_pixels", lab.get("min_mask_pixels"))
            if thr is None or mpx is None:
                p.append("mask threshold / minimum pixels not recorded")
            else:
                try:
                    derived = generation_mask_label(mask, alpha_threshold=float(thr), min_mask_pixels=int(mpx),
                                                    class_names=class_names, target_class=meta.get("target_class"),
                                                    image_shape=(h, w), generator_box=meta.get("label_box_xyxy"))
                    if derived["text"] != raw.decode("utf-8", errors="replace"):
                        p.append("label file differs from the label derived from the mask")
                except LabelInvalid as e:
                    p += e.problems
        out["status"] = LabelStatus.INVALID.value if p else LabelStatus.LABELED.value
        out["reasons"] = [LABEL_STATUS_INVALID] if p else []
        return out
    if src == LabelSource.HUMAN_REVIEW.value:
        p += validate_human_review_evidence(meta, raw.decode("utf-8", errors="replace"),
                                            synthetic_root=os.path.dirname(batch_dir), image_path=img_path,
                                            class_record={"names": list(class_names), "mapping_hash": mapping_hash(class_names)})
        out["status"] = LabelStatus.INVALID.value if p else LabelStatus.REVIEW_REQUIRED.value
        out["reasons"] = ([LABEL_STATUS_INVALID] if p else []) + [HUMAN_REVIEW_NOT_AVAILABLE, LABEL_STATUS_REVIEW_REQUIRED]
        return out
    if src == LabelSource.APPROVED_LOCALIZER.value:
        reg = registry or LocalizerRegistry.load()
        ev = meta.get("label_evidence") or {}
        key = next((k for k, r in reg.records().items() if r.get("name") == ev.get("localizer_name")
                    and r.get("version") == ev.get("localizer_version")), None)
        lp = reg.problems(key, ev.get("weights_sha256")) if key else ["localizer has no record"]
        if not lp and reg.record_hash(reg.records()[key]) != ev.get("approval_record_hash"):
            lp.append("approval record changed since labeling")
        out["reasons"] = ([LABEL_STATUS_INVALID] if p else []) + ([LOCALIZER_NOT_APPROVED] if lp else [])
        p += lp
        out["status"] = LabelStatus.INVALID.value if p else LabelStatus.LABELED.value
        return out
    p.append(f"unknown label_source {src!r}")
    out["reasons"] = [LABEL_STATUS_INVALID]
    return out


def batch_label_report(batch_dir: str, registry: Optional[LocalizerRegistry] = None) -> Dict[str, Any]:
    """READ-ONLY label check of a governed (v2) batch: every image, its files, hashes and the manifest."""
    with open(os.path.join(batch_dir, "batch_manifest.json"), encoding="utf-8") as f:
        m = json.load(f)
    names = list(m.get("class_names") or [])
    images, reasons = [], []
    mdir = os.path.join(batch_dir, "meta")
    for name in sorted(os.listdir(mdir)) if os.path.isdir(mdir) else []:
        with open(os.path.join(mdir, name), encoding="utf-8") as fh:
            meta = json.load(fh)
        r = verify_image_label(batch_dir, meta, names, registry)
        if os.path.splitext(name)[0] != meta.get("synthetic_id"):
            r["problems"].append("meta file name does not match synthetic_id")
            r["status"], r["reasons"] = LabelStatus.INVALID.value, [LABEL_STATUS_INVALID]
        images.append(r)
        reasons += [x for x in r["reasons"] if x not in reasons]
    listed = {f["path"]: f["sha256"] for f in m.get("files", [])}
    manifest_problems = [p for p, s in listed.items()
                         if not os.path.isfile(os.path.join(batch_dir, p)) or sha256_file(os.path.join(batch_dir, p)) != s]
    stray_labels = sorted(set(os.listdir(os.path.join(batch_dir, "labels"))) - {
        os.path.basename(i["synthetic_id"]) + ".txt" for i in images if i["status"] == LabelStatus.LABELED.value}
    ) if os.path.isdir(os.path.join(batch_dir, "labels")) else []
    if manifest_problems or stray_labels:
        reasons += [x for x in [LABEL_STATUS_INVALID] if x not in reasons]
    if not any(i["status"] == LabelStatus.LABELED.value for i in images):
        reasons += [NO_LABELED_IMAGES] if NO_LABELED_IMAGES not in reasons else []
    counts: Dict[str, int] = {}
    for i in images:
        counts[i["status"]] = counts.get(i["status"], 0) + 1
    return {"batch_dir": batch_dir, "images": images, "status_counts": counts, "reasons": reasons,
            "manifest_file_problems": manifest_problems, "stray_label_files": stray_labels,
            "class_names": names, "class_mapping_hash_from_names": mapping_hash(names) if names else None}


# ----------------------------------------------------------------- CycleGAN PoC outputs (read-only)
def cyclegan_poc_label_report(poc_root: str) -> Dict[str, Any]:
    """Every CycleGAN PoC inference output must stay unlabeled: label_source none, no YOLO label file, not eligible."""
    runs = []
    for d in sorted(os.listdir(poc_root)) if os.path.isdir(poc_root) else []:
        run = os.path.join(poc_root, d)
        man = os.path.join(run, "poc_infer_manifest.json")
        if not os.path.isfile(man):
            continue
        with open(man, encoding="utf-8") as f:
            m = json.load(f)
        problems = []
        for k, want in (("label_source", "none"), ("yolo_label_created", False), ("training_eligible", False),
                        ("evaluation_eligible", False), ("production_use_allowed", False)):
            if m.get(k) != want:
                problems.append(f"manifest {k}={m.get(k)!r}")
        outputs = []
        for o in m.get("outputs", []):
            stem = os.path.splitext(os.path.basename(o["file"]))[0]
            meta_p = os.path.join(run, "meta", stem + ".json")
            meta = json.load(open(meta_p, encoding="utf-8")) if os.path.isfile(meta_p) else {}
            label_files = [os.path.join(a, f) for a, _, fs in os.walk(run) for f in fs
                           if os.path.splitext(f)[0] == stem and f.lower().endswith(".txt")]
            op = []
            if meta.get("label_source") != "none":
                op.append(f"meta label_source={meta.get('label_source')!r}")
            if meta.get("training_eligible") is not False or meta.get("evaluation_eligible") is not False:
                op.append("meta eligibility is not false")
            if label_files:
                op.append(f"YOLO label file exists: {label_files}")
            out_path = os.path.join(run, o["file"])
            if not os.path.isfile(out_path) or sha256_file(out_path) != o.get("sha256"):
                op.append("output missing or changed")
            outputs.append({"output": o["file"], "label_source": meta.get("label_source"),
                            "label_status": LabelStatus.UNLABELED.value if not op else LabelStatus.INVALID.value,
                            "label_file": None, "problems": op})
            problems += op
        labels_dirs = [a for a, ds, _ in os.walk(run) for x in ds if x.lower() == "labels"]
        if labels_dirs:
            problems.append(f"labels folder present: {labels_dirs}")
        runs.append({"run_id": d, "outputs": outputs, "problems": problems,
                     "reasons": [LABEL_SOURCE_NONE, LABEL_STATUS_UNLABELED]})
    return {"runs": runs, "outputs": sum(len(r["outputs"]) for r in runs),
            "all_unlabeled": all(not r["problems"] for r in runs)}
