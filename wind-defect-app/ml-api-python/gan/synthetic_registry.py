"""US-GAN-05: read-only registry of every known synthetic image, indexed by image SHA-256.

Sources
  procedural-v2  governed batches under the synthetic root: native lineage from the per-image metadata.
  procedural-v1  legacy batches: lineage DERIVED read-only where possible (generator name/version split from
                 'procedural-v1'; source-frame sha256 computed from the file on disk now). Every derived field is
                 listed in derived_fields. Legacy metadata is never rewritten.
  CycleGAN PoC   inference outputs under gan_data/cyclegan_poc: run_id -> batch_id, generator CycleGAN, repository
                 commit + checkpoint sha256 -> generator_version (all marked derived).
  any other image under the synthetic root is still registered (kind unregistered_synthetic_root, PARTIAL lineage):
  everything there is synthetic by policy.

A renamed exact copy of a synthetic image is found by its SHA-256 (lookup_sha256 / is_known_synthetic).
Exact content only: a re-encoded or resized copy has another hash (no perceptual matching in US-GAN-05).
"""
from __future__ import annotations

import glob
import json
import os
from typing import Any, Dict, List, Optional

import gan_curation as gc

from . import separation, settings
from .provenance import sha256_file_cached

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".bmp")
LINEAGE_FIELDS = ("batch_id", "generator_name", "generator_version", "source_frame", "source_frame_sha256")
COMPLETE, DERIVED, PARTIAL = "COMPLETE", "DERIVED", "PARTIAL"
KIND_V2, KIND_V1, KIND_CYCLEGAN, KIND_UNREGISTERED = ("procedural-v2", "procedural-v1", "cyclegan-poc",
                                                       "unregistered_synthetic_root")


def default_roots(cfg: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    cfg = cfg or gc.load_config()
    return {"synthetic_root": settings.synthetic_root(cfg), "poc_root": gc._abs(os.path.join("gan_data", gc.POC_ROOT_DIRNAME))}


def _read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _status(rec: Dict[str, Any]) -> str:
    if any(rec.get(f) in (None, "") for f in LINEAGE_FIELDS):
        return PARTIAL
    return DERIVED if rec["derived_fields"] else COMPLETE


def _record(kind: str, synthetic_id: str, image_path: str, image_sha256: str, native: Dict[str, Any],
            derived: Dict[str, Any], notes: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    rec = {"synthetic": True, "synthetic_id": synthetic_id, "kind": kind, "image_sha256": image_sha256,
           "image_path": os.path.abspath(image_path)}
    for f in LINEAGE_FIELDS:
        rec[f] = native.get(f) if native.get(f) not in (None, "") else derived.get(f)
    rec["derived_fields"] = sorted(f for f in LINEAGE_FIELDS if native.get(f) in (None, "") and derived.get(f) not in (None, ""))
    rec["derivation_notes"] = {f: (notes or {}).get(f, "") for f in rec["derived_fields"]}
    rec["missing_fields"] = sorted(f for f in LINEAGE_FIELDS if rec.get(f) in (None, ""))
    rec["lineage_status"] = _status(rec)
    return rec


def _current_sha(path: Optional[str]) -> Optional[str]:
    return sha256_file_cached(path) if path and os.path.isfile(path) else None


def _scan_synthetic_root(root: str, out: List[Dict[str, Any]]) -> None:
    seen = set()
    for bdir in separation.list_batch_dirs(root):
        kind = separation.classify_batch(bdir)
        for meta_p in sorted(glob.glob(os.path.join(bdir, "meta", "*.json"))):
            m = _read_json(meta_p) or {}
            sid = m.get("synthetic_id") or m.get("image_id") or os.path.splitext(os.path.basename(meta_p))[0]
            img = os.path.join(bdir, m["image_file"]) if m.get("image_file") else None
            if not img or not os.path.isfile(img):
                hits = [p for p in glob.glob(os.path.join(bdir, "images", sid + ".*")) if p.lower().endswith(IMAGE_EXTS)]
                img = hits[0] if hits else None
            if not img:
                continue
            seen.add(os.path.normcase(os.path.abspath(img)))
            sha = sha256_file_cached(img)
            if kind == "v2":
                out.append(_record(KIND_V2, sid, img, sha, {
                    "batch_id": m.get("batch_id"), "generator_name": m.get("generator_name"),
                    "generator_version": m.get("generator_version"), "source_frame": m.get("source_frame"),
                    "source_frame_sha256": m.get("source_frame_sha256")}, {}))
            else:
                gen = str(m.get("generator") or "")
                name, _, ver = gen.rpartition("-") if "-" in gen else (gen, "", "")
                out.append(_record(KIND_V1 if gen == "procedural-v1" else KIND_UNREGISTERED, sid, img, sha, {
                    "batch_id": m.get("batch_id"), "source_frame": m.get("source_frame"),
                    "generator_name": m.get("generator_name"), "generator_version": m.get("generator_version"),
                    "source_frame_sha256": m.get("source_frame_sha256")},
                    {"generator_name": name or None, "generator_version": ver or None,
                     "source_frame_sha256": _current_sha(m.get("source_frame")),
                     "batch_id": os.path.basename(bdir)},
                    {"generator_name": f"split from legacy generator string {gen!r}",
                     "generator_version": f"split from legacy generator string {gen!r}",
                     "source_frame_sha256": "computed now from the source file on disk; not recorded at generation",
                     "batch_id": "batch folder name"}))
        for img in sorted(glob.glob(os.path.join(bdir, "**", "*"), recursive=True)):
            if not img.lower().endswith(IMAGE_EXTS) or os.path.normcase(os.path.abspath(img)) in seen:
                continue
            rel = os.path.relpath(img, bdir).replace("\\", "/")
            if rel.startswith("masks/"):
                continue  # generation masks are not images of a turbine; previews and SME previews ARE registered
            out.append(_record(KIND_UNREGISTERED, os.path.splitext(os.path.basename(img))[0], img,
                               sha256_file_cached(img), {}, {"batch_id": os.path.basename(bdir)},
                               {"batch_id": "batch folder name"}))


def _scan_poc(poc_root: str, out: List[Dict[str, Any]]) -> None:
    for run in sorted(glob.glob(os.path.join(poc_root, "*"))):
        man = _read_json(os.path.join(run, "poc_infer_manifest.json"))
        if not man:
            continue
        for o in man.get("outputs", []):
            img = os.path.join(run, o["file"])
            if not os.path.isfile(img):
                continue
            stem = os.path.splitext(os.path.basename(img))[0]
            m = _read_json(os.path.join(run, "meta", stem + ".json")) or {}
            src = m.get("source_image") or {}
            ck = m.get("checkpoint") or man.get("checkpoint") or {}
            commit = m.get("repository_commit") or (man.get("repository") or {}).get("commit")
            version = f"repo-commit:{commit}+checkpoint-sha256:{ck.get('sha256')}" if commit and ck.get("sha256") else None
            out.append(_record(KIND_CYCLEGAN, stem, img, sha256_file_cached(img), {
                "source_frame_sha256": src.get("original_source_frame_sha256")},
                {"batch_id": m.get("run_id") or man.get("run_id"), "generator_name": "CycleGAN",
                 "generator_version": version, "source_frame": src.get("path")},
                {"batch_id": "PoC run_id", "generator_name": "PoC metadata 'generator'",
                 "generator_version": "repository commit + generator checkpoint sha256",
                 "source_frame": "Stage 0 crop the translation was applied to (itself cut from the original frame)"}))


class SyntheticRegistry:
    def __init__(self, records: List[Dict[str, Any]], roots: Dict[str, str]):
        self.records = records
        self.roots = roots
        self.by_sha: Dict[str, List[Dict[str, Any]]] = {}
        for r in records:
            self.by_sha.setdefault(r["image_sha256"], []).append(r)

    def lookup_sha256(self, sha256: str) -> Optional[Dict[str, Any]]:
        hits = self.by_sha.get(str(sha256 or "").lower())
        return hits[0] if hits else None

    def is_known_synthetic(self, sha256: str) -> bool:
        return self.lookup_sha256(sha256) is not None

    def lineage_report(self) -> Dict[str, Any]:
        by_kind: Dict[str, Dict[str, Any]] = {}
        for r in self.records:
            k = by_kind.setdefault(r["kind"], {"images": 0, COMPLETE: 0, DERIVED: 0, PARTIAL: 0, "missing_fields": {},
                                               "derived_fields": {}})
            k["images"] += 1
            k[r["lineage_status"]] += 1
            for f in r["missing_fields"]:
                k["missing_fields"][f] = k["missing_fields"].get(f, 0) + 1
            for f in r["derived_fields"]:
                k["derived_fields"][f] = k["derived_fields"].get(f, 0) + 1
        return {"images": len(self.records), "distinct_sha256": len(self.by_sha), "by_kind": by_kind,
                "all_flagged_synthetic": all(r["synthetic"] is True for r in self.records), "roots": self.roots}


def build_registry(cfg: Optional[Dict[str, Any]] = None, synthetic_root: Optional[str] = None,
                   poc_root: Optional[str] = None) -> SyntheticRegistry:
    """Rebuilt from the files every call (hashes are cached by path, size and mtime), so a new batch appears
    automatically. READ-ONLY."""
    roots = default_roots(cfg) if synthetic_root is None or poc_root is None else {}
    roots = {"synthetic_root": synthetic_root or roots["synthetic_root"], "poc_root": poc_root or roots["poc_root"]}
    out: List[Dict[str, Any]] = []
    if os.path.isdir(roots["synthetic_root"]):
        _scan_synthetic_root(roots["synthetic_root"], out)
    if os.path.isdir(roots["poc_root"]):
        _scan_poc(roots["poc_root"], out)
    return SyntheticRegistry(out, roots)


def lookup_sha256(sha256: str, registry: Optional[SyntheticRegistry] = None) -> Optional[Dict[str, Any]]:
    return (registry or build_registry()).lookup_sha256(sha256)


def is_known_synthetic(sha256: str, registry: Optional[SyntheticRegistry] = None) -> bool:
    return (registry or build_registry()).is_known_synthetic(sha256)


def lineage_report(registry: Optional[SyntheticRegistry] = None) -> Dict[str, Any]:
    return (registry or build_registry()).lineage_report()


def is_synthetic_file(path: str, registry: Optional[SyntheticRegistry] = None) -> Optional[str]:
    """Reason a file is synthetic (path/name/sidecar rules or exact content), else None. READ-ONLY."""
    if gc.is_synthetic(path):
        return gc.classify_data_path(path) or "SYNTHETIC"
    if os.path.isfile(path):
        rec = (registry or build_registry()).lookup_sha256(sha256_file_cached(path))
        if rec:
            return f"SYNTHETIC_CONTENT:{rec['synthetic_id']}"
    return None
