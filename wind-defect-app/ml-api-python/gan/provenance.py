"""Seeds, hashes, label derivation and the metadata / manifest schema."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import stat
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np

from .models import ProvenanceError

SCHEMA_VERSION = 1

REQUIRED_IMAGE_FIELDS = (
    "synthetic", "synthetic_id", "batch_id", "source_frame", "source_frame_sha256", "target_class",
    "component", "generator_name", "generator_version", "generation_mode", "generation_parameters",
    "batch_seed", "image_seed", "created_at", "image_sha256", "mask_sha256", "label_source",
    "license_gate_status",
)

REQUIRED_MANIFEST_FIELDS = (
    "batch_id", "requested_quantity", "produced_quantity", "failed_quantity", "generator", "target_class",
    "component", "batch_seed", "created_at", "status", "source_frames", "files", "license_gate_status",
    "holdout_validation_status", "training_eligible", "evaluation_eligible",
)


# ----------------------------------------------------------------- time
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_aware_iso(value: Any) -> bool:
    try:
        dt = datetime.fromisoformat(str(value))
    except ValueError:
        return False
    return dt.tzinfo is not None and dt.utcoffset() is not None


# ----------------------------------------------------------------- hashing
def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(arr: np.ndarray) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(f"{a.dtype}|{a.shape}|".encode())
    h.update(a.tobytes())
    return h.hexdigest()


_SHA_CACHE: Dict[Tuple[str, int, int], str] = {}


def sha256_file_cached(path: str) -> str:
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_size, st.st_mtime_ns)
    if key not in _SHA_CACHE:
        _SHA_CACHE[key] = sha256_file(path)
    return _SHA_CACHE[key]


def canonical(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=_json_default)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    raise TypeError(f"not JSON serialisable: {type(o)}")


def to_py(obj: Any) -> Any:
    """Convert numpy scalars / arrays inside nested structures to plain Python."""
    return json.loads(canonical(obj))


# ----------------------------------------------------------------- deterministic seeds
def derive_seed(batch_seed: int, sample_index: int, target_class: str, component: str,
                source_frame_sha256: str, generator_key: str) -> int:
    """Immutable per-image seed. Depends only on stable inputs, never on batch_id or time."""
    payload = canonical({"batch_seed": int(batch_seed), "sample_index": int(sample_index),
                         "target_class": target_class, "component": component,
                         "source_frame_sha256": source_frame_sha256, "generator": generator_key,
                         "purpose": "image_seed"})
    return int.from_bytes(hashlib.sha256(payload.encode()).digest()[:8], "big") & 0x7FFFFFFFFFFFFFFF


SEED_DERIVATION = ("sha256(canonical_json{batch_seed, sample_index, target_class, component, "
                   "source_frame_sha256, generator, purpose='image_seed'})[:8] & 0x7FFFFFFFFFFFFFFF")


def rank_sources(source_shas: Iterable[str], batch_seed: int, sample_index: int, target_class: str,
                 component: str, generator_key: str) -> List[str]:
    """Rendezvous (highest-random-weight) ranking: stable when other sources are added or removed."""
    def score(sha: str) -> bytes:
        payload = canonical({"batch_seed": int(batch_seed), "sample_index": int(sample_index),
                             "target_class": target_class, "component": component, "generator": generator_key,
                             "source_frame_sha256": sha, "purpose": "source_rank"})
        return hashlib.sha256(payload.encode()).digest()
    return sorted(set(source_shas), key=lambda s: (score(s), s))


# ----------------------------------------------------------------- labels
def mask_to_box(mask8: np.ndarray, alpha_threshold: float, min_pixels: int) -> Optional[List[int]]:
    thr = max(1, int(round(alpha_threshold * 255)))
    ys, xs = np.where(mask8 >= thr)
    if xs.size < min_pixels:
        return None
    x1, y1, x2, y2 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
    if x2 - x1 < 6:
        x2 = min(mask8.shape[1], x1 + 6)
    if y2 - y1 < 6:
        y2 = min(mask8.shape[0], y1 + 6)
    return [x1, y1, x2, y2]


def yolo_line(class_id: int, box_xyxy: List[int], width: int, height: int) -> str:
    x1, y1, x2, y2 = box_xyxy
    return (f"{class_id} {(x1 + x2) / 2 / width:.6f} {(y1 + y2) / 2 / height:.6f} "
            f"{(x2 - x1) / width:.6f} {(y2 - y1) / height:.6f}\n")


# ----------------------------------------------------------------- environment
def environment_info() -> Dict[str, str]:
    import cv2
    return {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv2.__version__,
            "platform": platform.system()}


# ----------------------------------------------------------------- file helpers
def write_bytes(path: str, data: bytes, lock: bool = False) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    with open(path, "wb") as f:
        f.write(data)
    if lock:
        os.chmod(path, stat.S_IREAD)


def atomic_write_json(path: str, obj: Any, lock: bool = False) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2, sort_keys=False, default=_json_default)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(path):
        os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    os.replace(tmp, path)
    if lock:
        os.chmod(path, stat.S_IREAD)


# ----------------------------------------------------------------- validation
NULLABLE_V2_FIELDS = ("mask_sha256",)  # schema 2: an UNLABELED image (label_source none) may have no mask


def validate_image_metadata(meta: Dict[str, Any]) -> None:
    """Schema 1 (pre-US-GAN-03): generation_mask only, unchanged. Schema 2: the US-GAN-03 label contract per source."""
    if (meta.get("schema_version") or 1) >= 2:
        _validate_image_metadata_v2(meta)
        return
    missing = [f for f in REQUIRED_IMAGE_FIELDS if f not in meta or meta[f] in (None, "")]
    if missing:
        raise ProvenanceError(f"image metadata missing fields: {', '.join(missing)}")
    if meta["synthetic"] is not True:
        raise ProvenanceError("synthetic must be literally true")
    if not is_aware_iso(meta["created_at"]):
        raise ProvenanceError("created_at must be a timezone-aware ISO-8601 timestamp")
    for f in ("source_frame_sha256", "image_sha256", "mask_sha256"):
        if len(str(meta[f])) != 64:
            raise ProvenanceError(f"{f} must be a sha256 hex digest")
    if meta["label_source"] != "generation_mask":
        raise ProvenanceError("label_source must be generation_mask for procedural masks")


def _validate_image_metadata_v2(meta: Dict[str, Any]) -> None:
    from .synthetic_labels import validate_label_metadata  # local import: synthetic_labels imports this module
    missing = [f for f in REQUIRED_IMAGE_FIELDS if f not in meta
               or (f not in NULLABLE_V2_FIELDS and meta[f] in (None, ""))]
    if missing:
        raise ProvenanceError(f"image metadata missing fields: {', '.join(missing)}")
    if meta["synthetic"] is not True:
        raise ProvenanceError("synthetic must be literally true")
    if not is_aware_iso(meta["created_at"]):
        raise ProvenanceError("created_at must be a timezone-aware ISO-8601 timestamp")
    for f in ("source_frame_sha256", "image_sha256"):
        if len(str(meta[f])) != 64:
            raise ProvenanceError(f"{f} must be a sha256 hex digest")
    if meta["mask_sha256"] is not None and len(str(meta["mask_sha256"])) != 64:
        raise ProvenanceError("mask_sha256 must be a sha256 hex digest or null")
    problems = validate_label_metadata(meta)
    if problems:
        raise ProvenanceError("label metadata invalid: " + "; ".join(problems))


def validate_batch_manifest(m: Dict[str, Any]) -> None:
    missing = [f for f in REQUIRED_MANIFEST_FIELDS if f not in m]
    if missing:
        raise ProvenanceError(f"batch manifest missing fields: {', '.join(missing)}")
    if not is_aware_iso(m["created_at"]):
        raise ProvenanceError("manifest created_at must be timezone-aware")
    if m["produced_quantity"] + m["failed_quantity"] > m["requested_quantity"]:
        raise ProvenanceError("produced + failed exceeds requested")
    if m["evaluation_eligible"] is not False:
        raise ProvenanceError("synthetic data is never evaluation eligible")
