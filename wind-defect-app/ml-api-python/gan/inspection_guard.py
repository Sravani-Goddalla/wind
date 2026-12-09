"""US-GAN-05: keep synthetic images out of turbine inspection results and reports.

* Uploads: rejected BEFORE anything is saved, inferred, drawn, reported or logged when the bytes are a known
  synthetic image (registry SHA-256) or the name follows a synthetic / CycleGAN PoC convention.
* Historical results: synthetic entries are HIDDEN IN PLACE. results_log.json, outputs_new/ and the database are never
  modified; the filter is applied every time results are read for a customer.
* Output files: files of a synthetic inspection session are not served.

No model is imported here, so main.py's guard behaviour can be tested without loading YOLO.
"""
from __future__ import annotations

import hashlib
import os
import re
from typing import Any, Dict, Iterable, List, Optional

from .provenance import sha256_file_cached
from .synthetic_registry import SyntheticRegistry, build_registry

ERROR_CODE = "SYNTHETIC_IMAGE_REJECTED"
ERROR_MESSAGE = "Synthetic images cannot be used for turbine inspection"
HTTP_STATUS = 422
REASON_REGISTRY = "REGISTRY_SHA256"
REASON_FILENAME = "SYNTHETIC_FILENAME"
REASON_CYCLEGAN = "CYCLEGAN_POC_FILENAME"
REASON_SESSION_CONTENT = "SESSION_CONTAINS_SYNTHETIC_IMAGE"
_SYN_NAME = re.compile(r"(?:^|[_\-.\s])syn_")
_CYCLEGAN_NAME = re.compile(r"cyclegan|_fake_?[ab]$")
_DERIVED_SUFFIXES = ("_annotated.jpg", "_report.pdf")
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp")


def rejection_body() -> Dict[str, str]:
    return {"error": ERROR_MESSAGE, "error_code": ERROR_CODE}


def filename_reason(name: Optional[str]) -> Optional[str]:
    base = os.path.basename(str(name or "")).lower()
    stem = os.path.splitext(base)[0]
    if _SYN_NAME.search(base):
        return REASON_FILENAME
    if _CYCLEGAN_NAME.search(stem) and ("fake" in stem or "cyclegan" in stem):
        return REASON_CYCLEGAN
    return None


def check_upload(data: bytes, filename: Optional[str], registry: Optional[SyntheticRegistry] = None
                 ) -> Optional[Dict[str, Any]]:
    """None for an acceptable upload, else the rejection (body + reason). Uses only the bytes and the name."""
    sha = hashlib.sha256(data or b"").hexdigest()
    rec = (registry or build_registry()).lookup_sha256(sha)
    reason = REASON_REGISTRY if rec else filename_reason(filename)
    if not reason:
        return None
    return {**rejection_body(), "reason": reason, "image_sha256": sha,
            "synthetic_id": rec["synthetic_id"] if rec else None, "status_code": HTTP_STATUS}


def _session_files(outputs_dir: str, session_id: str) -> List[str]:
    d = os.path.join(outputs_dir, session_id)
    if not os.path.isdir(d):
        return []
    # every saved upload counts, with or without an image extension (some uploads were stored under hash-like names);
    # only the outputs the API itself derived (annotated image, PDF) are skipped
    return [os.path.join(d, f) for f in sorted(os.listdir(d))
            if os.path.isfile(os.path.join(d, f)) and not f.lower().endswith(_DERIVED_SUFFIXES)]


def session_reason(outputs_dir: str, session_id: Optional[str], registry: SyntheticRegistry) -> Optional[str]:
    """Why an inspection session is synthetic: its id / saved upload name follows a synthetic convention, or the saved
    upload is byte-identical to a known synthetic image. READ-ONLY."""
    sid = str(session_id or "")
    if not sid or os.path.basename(sid) != sid or sid in (".", ".."):
        return None
    r = filename_reason(sid)
    if r:
        return r
    for f in _session_files(outputs_dir, sid):
        r = filename_reason(f)
        if r:
            return r
        if registry.is_known_synthetic(sha256_file_cached(f)):
            return REASON_SESSION_CONTENT
    return None


def entry_reason(entry: Dict[str, Any], outputs_dir: str, registry: SyntheticRegistry) -> Optional[str]:
    if not isinstance(entry, dict):
        return None
    r = session_reason(outputs_dir, entry.get("session_id"), registry)
    if r:
        return r
    for p in (entry.get("output_paths") or {}).values():
        r = filename_reason(os.path.dirname(str(p))) or filename_reason(str(p))
        if r:
            return r
    return None


def filter_results(entries: Iterable[Dict[str, Any]], outputs_dir: str, registry: Optional[SyntheticRegistry] = None
                   ) -> Dict[str, Any]:
    """Split stored results into customer-visible (original order kept) and hidden synthetic ones. READ-ONLY."""
    reg = registry or build_registry()
    visible, hidden = [], []
    for e in entries or []:
        r = entry_reason(e, outputs_dir, reg)
        (hidden if r else visible).append((e, r))
    return {"stored": len(visible) + len(hidden), "visible": [e for e, _ in visible], "hidden": len(hidden),
            "hidden_session_ids": [e.get("session_id") for e, _ in hidden],
            "hidden_reasons": {r: sum(1 for _, x in hidden if x == r) for r in {x for _, x in hidden}}}


def customer_visible_results(entries: Iterable[Dict[str, Any]], outputs_dir: str,
                             registry: Optional[SyntheticRegistry] = None) -> List[Dict[str, Any]]:
    return filter_results(entries, outputs_dir, registry)["visible"]


def is_synthetic_session(outputs_dir: str, session_id: Optional[str], registry: Optional[SyntheticRegistry] = None) -> bool:
    return session_reason(outputs_dir, session_id, registry or build_registry()) is not None


def output_path_is_synthetic(outputs_dir: str, requested: str, registry: Optional[SyntheticRegistry] = None) -> bool:
    """True when the requested output file belongs to a synthetic session (judged on the RESOLVED path, so '..'
    segments cannot hop into a synthetic session) or is itself a synthetic file. Containment of paths outside
    outputs_dir is a separate SECURITY_FOLLOWUP_REQUIRED item and is not decided here."""
    reg = registry or build_registry()
    root = os.path.realpath(outputs_dir)
    target = os.path.realpath(os.path.join(outputs_dir, requested))
    if filename_reason(target):
        return True
    if os.path.isfile(target) and reg.is_known_synthetic(sha256_file_cached(target)):
        return True
    try:
        rel = os.path.relpath(target, root)
    except ValueError:  # another drive on Windows
        return False
    if rel.startswith(".."):
        return False
    session = rel.replace("\\", "/").split("/")[0]
    return session_reason(outputs_dir, session, reg) is not None
