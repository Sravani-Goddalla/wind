"""Persistent batch jobs: QUEUED -> RUNNING -> COMPLETED | FAILED | CANCELLED.

job.json is rewritten atomically after every sample, so status and progress always come from persisted
data. A shortfall (produced < requested) is explicit in job.json and in the batch manifest. Every
failed sample is recorded with its attempts; nothing is skipped silently.

Output (only ever under the synthetic root):
  <batch_id>/{images,masks,labels,meta}/  batch_manifest.json  job.json  .synthetic
No data.yaml is written, so no training/validation config can point at synthetic images.
"""
from __future__ import annotations

import json
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

import gan_curation as gc

from . import settings, separation
from . import synthetic_labels as sl
from .generators.registry import GeneratorRegistry, default_registry
from .hints import ComponentHintProvider, SuggestionFileHints
from .licensing import ApprovalRegistry
from .models import (BatchRequest, GATE_APPROVED, GATE_DEVELOPMENT_ONLY, GanError, GenerationMode, InvalidRequest,
                     InvalidTransition, JobStatus, LABEL_SOURCE_MASK, COMPONENT_SOURCE_HINT, SampleFailure,
                     SampleRequest, SourceFrame, UnsupportedClass)
from .provenance import (SCHEMA_VERSION, SEED_DERIVATION, atomic_write_json, canonical, derive_seed,
                         environment_info, rank_sources, sha256_array, sha256_bytes, sha256_file, to_py,
                         utc_now_iso, validate_batch_manifest, validate_image_metadata, write_bytes, yolo_line)

ALLOWED = {
    JobStatus.QUEUED: {JobStatus.RUNNING, JobStatus.CANCELLED},
    JobStatus.RUNNING: {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED},
    JobStatus.COMPLETED: set(), JobStatus.FAILED: set(), JobStatus.CANCELLED: set(),
}
JOB_FILE, CANCEL_FILE, MARKER, DEV_MARKER = "job.json", "cancel.requested", ".synthetic", "DEVELOPMENT_ONLY"
GAN_DIFFUSION_STATUS = "GATED_BY_US_GAN_09"


def progress_percent(job: Dict[str, Any]) -> float:
    req = job.get("requested_quantity") or 0
    if req <= 0:
        return 0.0
    return round(min(100.0, (job.get("produced_quantity", 0) + job.get("failed_quantity", 0)) * 100.0 / req), 1)


class JobStore:
    def __init__(self, batch_dir: str):
        self.batch_dir = batch_dir
        self.path = os.path.join(batch_dir, JOB_FILE)

    def exists(self) -> bool:
        return os.path.isfile(self.path)

    def read(self) -> Dict[str, Any]:
        with open(self.path, encoding="utf-8") as f:
            return json.load(f)

    def write(self, job: Dict[str, Any]) -> None:
        job["updated_at"] = utc_now_iso()
        # COMPLETED means every requested sample was processed (produced or recorded as failed)
        job["progress_percent"] = 100.0 if job.get("status") == JobStatus.COMPLETED.value else progress_percent(job)
        atomic_write_json(self.path, job)

    def transition(self, new: JobStatus, **updates) -> Dict[str, Any]:
        job = self.read()
        cur = JobStatus(job["status"])
        if new not in ALLOWED[cur]:
            raise InvalidTransition(f"{cur.value} -> {new.value} is not allowed")
        job.update(updates)
        job["status"] = new.value
        self.write(job)
        return job

    def update_counts(self, produced: int, failed: int, failures: List[Dict[str, Any]]) -> Dict[str, Any]:
        job = self.read()
        if job["status"] != JobStatus.RUNNING.value:
            raise InvalidTransition(f"cannot update counts while {job['status']}")
        job.update(produced_quantity=produced, failed_quantity=failed, failures=failures)
        self.write(job)
        return job


def new_batch_id() -> str:
    return f"b_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"


def _encode_png(arr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", arr)
    if not ok:
        raise GanError("PNG encoding failed", "ENCODE_FAILED")
    return buf.tobytes()


def _relposix(path: str, root: str) -> str:
    return os.path.relpath(path, root).replace("\\", "/")


class BatchRunner:
    def __init__(self, cfg: Dict[str, Any], registry: Optional[GeneratorRegistry] = None,
                 approvals: Optional[ApprovalRegistry] = None,
                 hint_provider: Optional[ComponentHintProvider] = None, checkpoint_loader=None):
        self.cfg = cfg
        self.registry = registry or default_registry()
        self.approvals = approvals or ApprovalRegistry.load(settings.approvals_path(cfg))
        self._hint_provider = hint_provider
        self.checkpoint_loader = checkpoint_loader
        self.root = settings.synthetic_root(cfg)

    # ------------------------------------------------------------- helpers
    def batch_dir(self, batch_id: str) -> str:
        if not batch_id or os.path.basename(batch_id) != batch_id or batch_id in (".", ".."):
            raise InvalidRequest(f"invalid batch id {batch_id!r}")
        path = os.path.join(self.root, batch_id)
        separation.assert_inside_synthetic_root(self.cfg, path)
        return path

    def class_record(self) -> Dict[str, Any]:
        """Provenance of the class mapping file used for label encoding (no approval is added)."""
        return sl.class_mapping_record(settings.class_mapping_path(self.cfg))

    def hint_provider(self) -> ComponentHintProvider:
        if self._hint_provider is None:
            self._hint_provider = SuggestionFileHints(
                settings.suggestions_dir(self.cfg), float(settings.sg(self.cfg)["component_hint_min_confidence"]))
        return self._hint_provider

    def _params(self, req: BatchRequest) -> Dict[str, Any]:
        s = settings.sg(self.cfg)
        keys = ("crop_size", "patch_size", "surface_window", "surface_tries", "other_component_overlap_max",
                "avoid_predicted_defects", "label_alpha_threshold", "min_mask_pixels")
        p = {k: s[k] for k in keys}
        p["field_conditions"] = bool(req.field_conditions or s.get("field_conditions"))
        p["max_attempts"] = int(req.max_attempts or s["max_attempts_per_sample"])
        return p

    def _validate_request(self, req: BatchRequest) -> None:
        s = settings.sg(self.cfg)
        if not isinstance(req.quantity, int) or isinstance(req.quantity, bool) or req.quantity < 1:
            raise InvalidRequest("quantity must be a positive integer")
        if req.quantity > int(s["max_quantity"]):
            raise InvalidRequest(f"quantity {req.quantity} exceeds max_quantity {s['max_quantity']}")
        if not isinstance(req.batch_seed, int) or isinstance(req.batch_seed, bool) or req.batch_seed < 0:
            raise InvalidRequest("seed must be a non-negative integer")
        if not req.target_class or not req.component:
            raise InvalidRequest("target class and component are required")
        p = self._params(req)
        if p["patch_size"] > p["crop_size"] or p["max_attempts"] < 1:
            raise InvalidRequest("patch_size must not exceed crop_size and max_attempts must be >= 1")

    # ------------------------------------------------------------- submit (QUEUED)
    def submit(self, req: BatchRequest) -> str:
        self._validate_request(req)
        names, class_source = settings.resolve_classes(self.cfg, self.checkpoint_loader)
        if req.target_class not in names:
            raise UnsupportedClass(f"class {req.target_class!r} is not in the class mapping ({', '.join(names)}) "
                                   f"from {class_source['type']}")
        generator, gate = self.registry.resolve(req.generator, self.approvals, req.development_only)
        generator.validate_target(req.target_class, req.component)
        source_dirs = settings.resolve_source_dirs(self.cfg, req.source_dirs)
        separation.assert_output_separated(self.cfg, source_dirs)

        batch_id = new_batch_id()
        bdir = self.batch_dir(batch_id)
        os.makedirs(bdir, exist_ok=False)
        write_bytes(os.path.join(bdir, MARKER), json.dumps({
            "synthetic": True, "batch_id": batch_id,
            "never_use_for": ["model_evaluation", "real_holdout", "customer_turbine_inspection_evidence"],
            "note": "SYNTHETIC data. Kept physically and logically separate from real data."}, indent=2).encode())
        if gate == GATE_DEVELOPMENT_ONLY:
            write_bytes(os.path.join(bdir, DEV_MARKER), b"DEVELOPMENT_ONLY: not production-approved "
                        b"(US-GAN-09 pending). production_use_allowed=false\n")
        now = utc_now_iso()
        JobStore(bdir).write({
            "batch_id": batch_id, "status": JobStatus.QUEUED.value, "requested_quantity": req.quantity,
            "produced_quantity": 0, "failed_quantity": 0, "progress_percent": 0.0, "started_at": None,
            "completed_at": None, "error": None, "outcome": None, "created_at": now,
            "generator": generator.key(), "license_gate_status": gate,
            "target_class": req.target_class, "class_id": names.index(req.target_class),
            "component": req.component, "batch_seed": req.batch_seed,
            "class_source": class_source, "class_names": names, "source_dirs": source_dirs,
            "params": self._params(req), "request": req.to_dict(), "failures": []})
        return batch_id

    # ------------------------------------------------------------- cancel
    def cancel(self, batch_id: str) -> str:
        store = JobStore(self.batch_dir(batch_id))
        job = store.read()
        st = JobStatus(job["status"])
        if st is JobStatus.QUEUED:
            store.transition(JobStatus.CANCELLED, completed_at=utc_now_iso())
            return "CANCELLED"
        if st is JobStatus.RUNNING:
            write_bytes(os.path.join(store.batch_dir, CANCEL_FILE), b"cancel requested\n")
            return "CANCEL_REQUESTED"
        raise InvalidTransition(f"{st.value} job cannot be cancelled")

    def status(self, batch_id: str) -> Dict[str, Any]:
        return JobStore(self.batch_dir(batch_id)).read()

    # ------------------------------------------------------------- run
    def execute(self, req: BatchRequest, hooks: Optional[Callable[[Dict[str, Any]], None]] = None
                ) -> Dict[str, Any]:
        return self.run(self.submit(req), hooks)

    def run(self, batch_id: str, hooks: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
        bdir = self.batch_dir(batch_id)
        store = JobStore(bdir)
        job = store.read()
        if job["status"] != JobStatus.QUEUED.value:
            raise InvalidTransition(f"batch {batch_id} is {job['status']}; only QUEUED batches can run")
        req = BatchRequest.from_dict(job["request"])
        generator, gate = self.registry.resolve(req.generator, self.approvals, req.development_only)  # re-gate
        store.transition(JobStatus.RUNNING, started_at=utc_now_iso())
        try:
            return self._execute(bdir, store, job, req, generator, gate, hooks)
        except Exception as e:  # noqa: BLE001 - recorded, never silent
            return self._finalize(bdir, store, job, req, generator, gate, JobStatus.FAILED, [], [], [],
                                  {}, f"{getattr(e, 'code', type(e).__name__)}: {e}", None)

    def _execute(self, bdir, store, job, req, generator, gate, hooks):
        s = settings.sg(self.cfg)
        params = job["params"]
        batch_id = job["batch_id"]
        lineage = separation.load_holdout_lineage(self.cfg)
        eligible, stats = separation.list_eligible_sources(
            job["source_dirs"], req.component, self.hint_provider(), lineage, self.cfg["image_extensions"])
        if not eligible:
            msg = (f"NO_ELIGIBLE_SOURCES: no eligible real source frames for component {req.component!r} "
                   f"(considered {stats['considered']}, hold-out excluded {stats['excluded_holdout']}, "
                   f"no component hint {stats['excluded_no_component_hint']})")
            return self._finalize(bdir, store, job, req, generator, gate, JobStatus.FAILED, [], [], [],
                                  stats, msg, [])
        by_sha = {c.sha256: c for c in eligible}
        gen_key = generator.key()
        records: List[Dict[str, Any]] = []
        used: Dict[str, Dict[str, Any]] = {}
        failures: List[Dict[str, Any]] = []
        produced = failed = 0
        cancelled = False
        error = None
        try:
            for i in range(req.quantity):
                if os.path.exists(os.path.join(bdir, CANCEL_FILE)):
                    cancelled = True
                    break
                ranked = rank_sources(by_sha, req.batch_seed, i, req.target_class, req.component, gen_key)
                attempts: List[Dict[str, Any]] = []
                ok = False
                for sha in ranked[:params["max_attempts"]]:
                    cand = by_sha[sha]
                    seed = derive_seed(req.batch_seed, i, req.target_class, req.component, sha, gen_key)
                    try:
                        with open(cand.path, "rb") as fh:
                            data = fh.read()
                        if sha256_bytes(data) != sha:
                            raise SampleFailure("source frame changed on disk during the job", "SOURCE_CHANGED")
                        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                        if img is None:
                            raise SampleFailure("source frame could not be decoded", "SOURCE_UNREADABLE")
                        img.setflags(write=False)  # generators cannot modify the real frame
                        frame = SourceFrame(os.path.abspath(cand.path), sha, int(img.shape[1]), int(img.shape[0]))
                        res = generator.generate(SampleRequest(
                            sample_index=i, target_class=req.target_class, class_id=job["class_id"],
                            component=req.component, seed=seed, source=frame, image=img,
                            component_boxes=cand.hints["components"],
                            predicted_defect_boxes=cand.hints.get("predicted_defects", []),
                            parameters=dict(params), component_hint_meta=cand.hints))
                        rec = self._persist(bdir, job, req, generator, gate, res, frame, i, seed, cand.hints,
                                            lineage, len(attempts) + 1)
                        records.append(rec)
                        used.setdefault(sha, {"path": frame.path, "sha256": sha, "used_by": []})[
                            "used_by"].append(rec["synthetic_id"])
                        produced += 1
                        ok = True
                        break
                    except SampleFailure as e:
                        attempts.append({"source_frame_sha256": sha, "reason": e.code, "message": e.message})
                    except Exception as e:  # noqa: BLE001
                        attempts.append({"source_frame_sha256": sha, "reason": "UNEXPECTED_ERROR",
                                         "message": f"{type(e).__name__}: {e}"})
                        break
                if not ok:
                    failed += 1
                    failures.append({"sample_index": i, "attempts": attempts})
                job = store.update_counts(produced, failed, failures)
                if hooks:
                    hooks({"batch_id": batch_id, "sample_index": i, "outcome": "produced" if ok else "failed",
                           "job": job})
        except Exception as e:  # noqa: BLE001 - infrastructure error: keep what was produced, mark FAILED
            error = f"{getattr(e, 'code', type(e).__name__)}: {e}"
        if error:
            status = JobStatus.FAILED
        elif cancelled:
            status = JobStatus.CANCELLED
        elif produced:
            status = JobStatus.COMPLETED
        else:
            status = JobStatus.FAILED
            error = "NO_SAMPLES_PRODUCED: every requested sample failed (see failures)"
        # sources must be byte-identical after the job
        for sha, u in used.items():
            if sha256_file(u["path"]) != sha:
                status, error = JobStatus.FAILED, f"SOURCE_MODIFIED: {u['path']} changed during generation"
        return self._finalize(bdir, store, job, req, generator, gate, status, records, list(used.values()),
                              failures, stats, error, eligible)

    # ------------------------------------------------------------- per-image artifacts
    def _persist(self, bdir, job, req, generator, gate, res, frame, i, seed, hints, lineage, attempt_no):
        batch_id = job["batch_id"]
        sid = f"syn_{batch_id}_{i:04d}"
        names = list(job["class_names"])
        crec = self.class_record()
        translation = res.mode == GenerationMode.HEALTHY_TO_DEFECT_TRANSLATION
        h, w = res.image.shape[:2]
        if translation:
            # whole-image translation has no reliable localization: never a box (no mask, no prediction, no diff map)
            if res.mask is not None or res.label_box_xyxy is not None:
                raise GanError("a translation generator may not supply a mask or box; it is unlabeled", "LABEL_INVALID")
            labeled = None
        else:
            if res.mask is None or res.label_box_xyxy is None:
                raise GanError("generator returned no mask / label box", "NO_MASK")
            thr, mpx = float(job["params"]["label_alpha_threshold"]), int(job["params"]["min_mask_pixels"])
            labeled = sl.generation_mask_label(res.mask, alpha_threshold=thr, min_mask_pixels=mpx, class_names=names,
                                               target_class=req.target_class, image_shape=(h, w),
                                               generator_box=res.label_box_xyxy)
            if labeled["class_id"] != job["class_id"]:
                raise sl.LabelInvalid(["class id differs from the job's class mapping"])
        img_bytes = _encode_png(res.image)
        mask_bytes = _encode_png(res.mask) if res.mask is not None else None
        kinds = [("image", "images", "png"), ("meta", "meta", "json")]
        if labeled is not None:
            kinds += [("mask", "masks", "png"), ("label", "labels", "txt")]
        paths = {k: os.path.join(bdir, d, f"{sid}.{ext}") for k, d, ext in kinds}
        for p in paths.values():
            separation.assert_inside_synthetic_root(self.cfg, p)
        sl.check_names(sid, paths)
        write_bytes(paths["image"], img_bytes, lock=True)
        if labeled is not None:
            write_bytes(paths["mask"], mask_bytes, lock=True)
            if sha256_file(paths["mask"]) != sha256_bytes(mask_bytes):
                raise sl.LabelInvalid(["mask read back from disk differs from what was written"])
            label_sha = sl.write_label_and_verify(paths["label"], labeled["text"], n_classes=len(names),
                                                  expected_class_id=job["class_id"])
            label_fields = sl.generation_mask_fields(
                label_file=_relposix(paths["label"], bdir), label_sha256=label_sha,
                mask_sha256=sha256_bytes(mask_bytes), threshold=thr, min_mask_pixels=mpx,
                box=labeled["box_xyxy"], class_record={"mapping_hash": sl.mapping_hash(names)})
        else:
            sl.assert_no_label_file(os.path.join(bdir, "labels"), sid)
            label_fields = sl.none_fields("whole-image translation output has no reliable localization", {"mapping_hash": sl.mapping_hash(names)})
        comp = next((c for c in hints["components"] if c["class"] == req.component), None)
        meta = {
            "schema_version": sl.IMAGE_META_SCHEMA_VERSION, "label_schema": sl.LABEL_SCHEMA,
            "synthetic": True, "synthetic_id": sid, "batch_id": batch_id,
            "sample_index": i, "source_frame": frame.path, "source_frame_sha256": frame.sha256,
            "source_frame_size": [frame.width, frame.height], "target_class": res.target_class,
            "class_id": job["class_id"], "component": res.component, "component_source": COMPONENT_SOURCE_HINT,
            "component_hint": {"source": hints.get("source"), "class": comp and comp["class"],
                               "confidence": comp and comp["confidence"],
                               "bbox_xyxy": comp and comp["bbox_xyxy"], "hint_file": hints.get("hint_file"),
                               "hint_file_sha256": hints.get("hint_file_sha256"),
                               "note": "model-predicted placement hint; not ground truth"},
            "generator_name": generator.name, "generator_version": generator.version,
            "generation_mode": res.mode.value, "generation_technique": generator.technique,
            "generation_parameters": to_py(res.parameters),
            "batch_seed": req.batch_seed, "image_seed": seed, "seed_derivation": SEED_DERIVATION,
            "source_attempt_number": attempt_no, "created_at": utc_now_iso(),
            "image_file": _relposix(paths["image"], bdir),
            "mask_file": _relposix(paths["mask"], bdir) if "mask" in paths else None,
            "image_sha256": sha256_bytes(img_bytes),
            "mask_sha256": sha256_bytes(mask_bytes) if mask_bytes is not None else None,
            "image_pixel_sha256": sha256_array(res.image),
            "mask_pixel_sha256": sha256_array(res.mask) if res.mask is not None else None,
            **label_fields,
            "label_box_xyxy": labeled["box_xyxy"] if labeled is not None else None,
            "class_mapping_provenance": {k: crec.get(k) for k in (
                "path", "file_sha256", "mapping_hash", "stored_mapping_hash", "hash_verified", "approved_by",
                "approved_at", "production_approved")},
            "license_gate_status": gate, "development_only": gate == GATE_DEVELOPMENT_ONLY,
            "holdout_validation_status": separation.holdout_validation(
                [frame.sha256], [frame.path], lineage)["status"],
            "class_source": {k: job["class_source"].get(k) for k in ("type", "path", "authoritative")},
            "training_eligible": False, "evaluation_eligible": False,
            "purpose": req.purpose,
        }
        validate_image_metadata(meta)
        write_bytes(paths["meta"], json.dumps(meta, indent=2).encode(), lock=True)
        return {"synthetic_id": sid, "files": [
            {"kind": k, "path": _relposix(p, bdir), "sha256": sha256_file(p), "bytes": os.path.getsize(p)}
            for k, p in paths.items()], "meta": meta}

    # ------------------------------------------------------------- finalize
    def _finalize(self, bdir, store, job, req, generator, gate, status, records, sources, failures, stats,
                  error, eligible):
        batch_id = job["batch_id"]
        produced = len(records)
        failed = len(failures)
        lineage = separation.load_holdout_lineage(self.cfg)  # fresh: a hold-out may have appeared mid-run
        used_shas = [s["sha256"] for s in sources]
        used_paths = [s["path"] for s in sources]
        hv = separation.holdout_validation(used_shas, used_paths, lineage)
        approvals_rec = self.approvals.generator_record(generator.key())
        crec = self.class_record()
        label_reasons = separation.label_reasons_from_metas([r["meta"] for r in records])
        mapping_ok = bool(crec["production_approved"] and crec["names"] == list(job["class_names"]))
        reasons = separation.eligibility_reasons(
            gate, bool(job["class_source"].get("authoritative")), hv["status"], status.value,
            label_reasons=label_reasons, class_mapping_production_approved=mapping_ok)
        files = [f for r in records for f in r["files"]]
        label_summary: Dict[str, Dict[str, int]] = {"label_source": {}, "label_status": {}}
        for r in records:
            for k in ("label_source", "label_status"):
                label_summary[k][r["meta"][k]] = label_summary[k].get(r["meta"][k], 0) + 1
        manifest = {
            "schema_version": SCHEMA_VERSION, "batch_id": batch_id, "status": status.value,
            "purpose": req.purpose, "replicates_batch_id": req.replicates_batch_id,
            "requested_quantity": req.quantity, "produced_quantity": produced, "failed_quantity": failed,
            "complete": produced == req.quantity and failed == 0 and status is JobStatus.COMPLETED,
            "shortfall": req.quantity - produced,
            "generator": {"key": generator.key(), "name": generator.name, "version": generator.version,
                          "technique": generator.technique,
                          "generation_modes": [m.value for m in generator.generation_modes],
                          "requires_gpu": generator.requires_gpu, "requires_weights": generator.requires_weights,
                          "registry_license_status": self.approvals.status(generator.key()).value,
                          "is_gan_or_diffusion": False},
            "gan_diffusion_status": GAN_DIFFUSION_STATUS,
            "target_class": req.target_class, "class_id": job["class_id"], "component": req.component,
            "component_source": COMPONENT_SOURCE_HINT, "batch_seed": req.batch_seed,
            "class_source": job["class_source"], "class_names": job["class_names"],
            "label_schema": sl.LABEL_SCHEMA, "label_summary": label_summary,
            "class_mapping_hash": sl.mapping_hash(job["class_names"]),
            "class_mapping_provenance": {k: crec.get(k) for k in (
                "path", "exists", "file_sha256", "mapping_hash", "stored_mapping_hash", "hash_verified", "approved_by",
                "approved_at", "resolved_from", "production_approved", "production_approval_problems")},
            "created_at": job["created_at"], "started_at": job.get("started_at"), "completed_at": utc_now_iso(),
            "license_gate_status": gate, "license_registry_sha256": self.approvals.sha256,
            "license_registry_record": {k: approvals_rec.get(k) for k in
                                        ("license_status", "development_only_allowed", "approved_by")},
            "production_use_allowed": gate == GATE_APPROVED,
            "source_eligibility": stats,
            "source_set_sha256": sha256_bytes(canonical(sorted(c.sha256 for c in eligible)).encode())
            if eligible else None,
            "source_frames": sources,
            "source_frames_verified_unchanged": not (error or "").startswith("SOURCE_MODIFIED"),
            "files": files, "failures": failures, "error": error,
            "parameters": job["params"], "environment": environment_info(),
            "holdout_validation_status": hv["status"], "holdout_conflicts": hv["conflicts"],
            "holdout_manifest": lineage.manifest_path,
            "training_eligible": False, "evaluation_eligible": False, "eligibility_reasons": reasons,
            "equivalent_request_fingerprint": sha256_bytes(canonical({
                "generator": generator.key(), "target_class": req.target_class, "component": req.component,
                "quantity": req.quantity, "batch_seed": req.batch_seed, "parameters": job["params"],
                "source_set": sorted(c.sha256 for c in eligible) if eligible else []}).encode()),
        }
        validate_batch_manifest(manifest)
        atomic_write_json(os.path.join(bdir, separation.MANIFEST), manifest, lock=True)
        if hv["status"] == "SOURCE_HOLDOUT_CONFLICT":
            separation.quarantine_batch(bdir, hv["conflicts"])
        outcome = ("FULL" if manifest["complete"] else ("PARTIAL" if produced else "NONE"))
        store.transition(status, completed_at=utc_now_iso(), error=error, outcome=outcome,
                         produced_quantity=produced, failed_quantity=failed, failures=failures)
        return manifest

    # ------------------------------------------------------------- determinism check
    def verify_determinism(self, batch_id: str, hooks=None) -> Dict[str, Any]:
        """Re-run the equivalent request as a new, separate batch and compare content hashes."""
        orig_dir = self.batch_dir(batch_id)
        job = JobStore(orig_dir).read()
        req = BatchRequest.from_dict(job["request"])
        req.purpose, req.replicates_batch_id = "DETERMINISM_CHECK", batch_id
        manifest = self.execute(req, hooks)
        new_dir = self.batch_dir(manifest["batch_id"])
        rows, all_ok = [], True
        for f in sorted(os.listdir(os.path.join(orig_dir, "meta"))):
            idx = f.rsplit("_", 1)[-1]
            a = json.load(open(os.path.join(orig_dir, "meta", f), encoding="utf-8"))
            bpath = os.path.join(new_dir, "meta", f"syn_{manifest['batch_id']}_{idx}")
            if not os.path.exists(bpath):
                rows.append({"sample_index": a["sample_index"], "match": False, "reason": "missing in rerun"})
                all_ok = False
                continue
            b = json.load(open(bpath, encoding="utf-8"))
            keys = ("image_seed", "source_frame_sha256", "image_pixel_sha256", "mask_pixel_sha256",
                    "image_sha256", "mask_sha256")
            ok = all(a[k] == b[k] for k in keys)
            all_ok &= ok
            rows.append({"sample_index": a["sample_index"], "match": ok,
                         **{k: {"first": a[k], "rerun": b[k]} for k in keys}})
        result = {"original_batch_id": batch_id, "rerun_batch_id": manifest["batch_id"],
                  "original_batch_differs_from_rerun": batch_id != manifest["batch_id"],
                  "samples_compared": len(rows), "all_match": bool(all_ok and rows), "rows": rows}
        atomic_write_json(os.path.join(new_dir, "determinism_check.json"), result, lock=True)
        return result
