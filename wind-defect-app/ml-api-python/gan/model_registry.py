"""US-GAN-08 model registry: versions bound to weights SHA-256, an atomic active.json, a hash-chained audit log, activation
and rollback.

* Weights are registered BY REFERENCE: files are never copied, moved, renamed or written. Every use re-checks the SHA-256.
* active.json is replaced atomically (temporary file + os.replace). Activation takes effect only after a SERVICE RESTART
  (main.py resolves active.json at startup; there is no runtime reload).
* The previous active version stays registered and available (RETIRED_AVAILABLE) so rollback is always possible while its
  weights still match their hash.
* PRODUCTION and POC_DEMO registries are completely separate folders; each registry.json records its mode and a registry
  refuses to open in the other mode. POC_DEMO output is labelled POC_DEMO_NOT_PRODUCTION.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import gan_curation as gc

from .provenance import canonical, sha256_bytes, sha256_file

PRODUCTION, POC_DEMO = "PRODUCTION", "POC_DEMO"
POC_LABEL = "POC_DEMO_NOT_PRODUCTION"
ROLES = ("anomaly", "components")
REGISTERED, COMPARED = "REGISTERED", "COMPARED"
GATE_PASSED, GATE_FAILED, GATE_BLOCKED = "GATE_PASSED", "GATE_FAILED", "GATE_BLOCKED"
APPROVED, REJECTED = "APPROVED", "REJECTED"
ACTIVE, RETIRED_AVAILABLE, ROLLED_BACK = "ACTIVE", "RETIRED_AVAILABLE", "ROLLED_BACK"
ALLOWED = {
    REGISTERED: {COMPARED},
    COMPARED: {COMPARED, GATE_PASSED, GATE_FAILED, GATE_BLOCKED},
    GATE_BLOCKED: {COMPARED},
    GATE_FAILED: {COMPARED},
    GATE_PASSED: {APPROVED, REJECTED, COMPARED},
    APPROVED: {ACTIVE},
    REJECTED: set(),
    ACTIVE: {RETIRED_AVAILABLE, ROLLED_BACK},
    RETIRED_AVAILABLE: {ACTIVE},
    ROLLED_BACK: {ACTIVE},
}
SOURCE_BOOTSTRAP = "BOOTSTRAP_EXISTING_PRODUCTION"
SOURCE_RUN = "US-GAN-06_RUN"
ACTIVATION_POLICY = "SERVICE_RESTART_ONLY"


class RegistryError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_registry_dir(cfg: Optional[Dict[str, Any]] = None) -> str:
    cfg = cfg or gc.load_config()
    return gc._abs((cfg.get("promotion") or {}).get("registry_dir") or os.path.join("gan_data", "model_registry"))


def version_id(role: str, sha256: str) -> str:
    return f"{role}-{sha256[:12]}"


def _replace(src: str, dst: str) -> None:
    for i in range(6):  # Windows can briefly lock a file (indexer / antivirus); retry the atomic replace
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if i == 5:
                raise
            time.sleep(0.2 * (i + 1))


def _atomic_write(path: str, obj: Any) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def write_once(path: str, obj: Dict[str, Any]) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    body = dict(obj)
    body["record_hash"] = sha256_bytes(canonical({k: v for k, v in body.items() if k != "record_hash"}).encode())
    with open(path, "x", encoding="utf-8", newline="\n") as f:
        json.dump(body, f, indent=2)
    os.chmod(path, 0o444)
    return body["record_hash"]


def read_verified(path: str) -> Dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        rec = json.load(f)
    body = {k: v for k, v in rec.items() if k != "record_hash"}
    if sha256_bytes(canonical(body).encode()) != rec.get("record_hash"):
        raise RegistryError(f"record hash mismatch (tampered): {path}")
    return rec


class ModelRegistry:
    """One registry folder: registry.json, active.json, audit_log.jsonl, reports/."""

    def __init__(self, root: str, mode: str = PRODUCTION):
        if mode not in (PRODUCTION, POC_DEMO):
            raise RegistryError(f"unknown registry mode {mode!r}")
        self.root, self.mode = os.path.abspath(root), mode
        self.registry_path = os.path.join(self.root, "registry.json")
        self.active_path = os.path.join(self.root, "active.json")
        self.audit_path = os.path.join(self.root, "audit_log.jsonl")
        self.reports_dir = os.path.join(self.root, "reports")
        if os.path.isfile(self.registry_path):
            m = self._load()["mode"]
            if m != mode:
                raise RegistryError(f"registry at {self.root} is {m}, not {mode}")

    # ------------------------------------------------------------- storage
    @classmethod
    def production(cls, cfg: Optional[Dict[str, Any]] = None) -> "ModelRegistry":
        return cls(default_registry_dir(cfg), PRODUCTION)

    @classmethod
    def poc_demo(cls, root: str, cfg: Optional[Dict[str, Any]] = None) -> "ModelRegistry":
        if os.path.normcase(os.path.abspath(root)) == os.path.normcase(default_registry_dir(cfg)):
            raise RegistryError("a POC_DEMO registry can never use the production registry folder")
        return cls(root, POC_DEMO)

    def _load(self) -> Dict[str, Any]:
        if not os.path.isfile(self.registry_path):
            return {"schema": "US-GAN-08-v1", "mode": self.mode, "label": POC_LABEL if self.mode == POC_DEMO else None,
                    "versions": {}}
        with open(self.registry_path, encoding="utf-8") as f:
            return json.load(f)

    def _save(self, reg: Dict[str, Any]) -> None:
        os.makedirs(self.root, exist_ok=True)
        _atomic_write(self.registry_path, reg)

    def active(self) -> Dict[str, Any]:
        if not os.path.isfile(self.active_path):
            return {"mode": self.mode, "active": {}, "previous_active": {}, "history": {r: [] for r in ROLES},
                    "activation_policy": ACTIVATION_POLICY}
        with open(self.active_path, encoding="utf-8") as f:
            return json.load(f)

    def versions(self) -> Dict[str, Dict[str, Any]]:
        return self._load()["versions"]

    def get(self, vid: str) -> Dict[str, Any]:
        v = self.versions().get(vid)
        if v is None:
            raise RegistryError(f"unknown model version {vid!r}")
        return v

    # ------------------------------------------------------------- audit
    def _events(self) -> List[Dict[str, Any]]:
        if not os.path.isfile(self.audit_path):
            return []
        with open(self.audit_path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]

    def log(self, event: Dict[str, Any]) -> Dict[str, Any]:
        events = self._events()
        ev = dict(event, seq=len(events) + 1, prev_hash=events[-1]["hash"] if events else "0" * 64, timestamp=_now(),
                  mode=self.mode)
        ev["hash"] = sha256_bytes(canonical(ev).encode())
        os.makedirs(self.root, exist_ok=True)
        with open(self.audit_path, "a", encoding="utf-8", newline="\n") as f:
            f.write(canonical(ev) + "\n")
            f.flush()
            os.fsync(f.fileno())
        return ev

    def verify_audit(self) -> List[str]:
        problems, prev = [], "0" * 64
        for i, ev in enumerate(self._events(), 1):
            body = {k: v for k, v in ev.items() if k != "hash"}
            if ev.get("seq") != i:
                problems.append(f"event {i}: bad sequence")
            if ev.get("prev_hash") != prev:
                problems.append(f"event {i}: broken chain")
            if sha256_bytes(canonical(body).encode()) != ev.get("hash"):
                problems.append(f"event {i}: hash mismatch")
            prev = ev.get("hash")
        return problems

    # ------------------------------------------------------------- versions
    def _set_status(self, vid: str, new: str, **evidence) -> Dict[str, Any]:
        reg = self._load()
        v = reg["versions"].get(vid)
        if v is None:
            raise RegistryError(f"unknown model version {vid!r}")
        if new not in ALLOWED[v["status"]]:
            raise RegistryError(f"{vid}: {v['status']} -> {new} is not allowed")
        old = v["status"]
        v["status"] = new
        v.setdefault("status_history", []).append({"from": old, "to": new, "at": _now(), **evidence})
        self._save(reg)
        self.log({"type": "status_changed", "version_id": vid, "from": old, "to": new, **evidence})
        return v

    def verify_weights(self, vid: str) -> Dict[str, Any]:
        v = self.get(vid)
        if not os.path.isfile(v["weights_path"]):
            raise RegistryError(f"{vid}: weights file missing: {v['weights_path']}")
        if sha256_file(v["weights_path"]) != v["weights_sha256"]:
            raise RegistryError(f"{vid}: weights SHA-256 differs from the registered value")
        return v

    def bootstrap_existing(self, role: str, path: str, expected_sha256: str, operator: str) -> Dict[str, Any]:
        """Register the current production model BY REFERENCE and make it active (only if no active model exists yet)."""
        if role not in ROLES:
            raise RegistryError(f"unknown role {role!r}")
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            raise RegistryError(f"weights not found: {path}")
        sha = sha256_file(path)
        if sha != expected_sha256.lower():
            raise RegistryError(f"{path}: SHA-256 {sha} differs from the expected {expected_sha256}")
        vid = version_id(role, sha)
        reg = self._load()
        if vid in reg["versions"]:
            return reg["versions"][vid]
        act = self.active()
        if act["active"].get(role):
            raise RegistryError(f"an active {role} model already exists; bootstrap only initialises an empty registry")
        reg["versions"][vid] = {
            "version_id": vid, "role": role, "weights_path": path, "weights_sha256": sha, "size": os.path.getsize(path),
            "source": SOURCE_BOOTSTRAP, "provenance_status": "UNKNOWN (no training provenance, data rights or licence recorded)",
            "registered_at": _now(), "registered_by": operator, "status": ACTIVE, "mode": self.mode,
            "status_history": [{"from": None, "to": ACTIVE, "at": _now(), "reason": "bootstrap of the existing production model"}]}
        self._save(reg)
        act["active"][role] = vid
        act["previous_active"].setdefault(role, None)
        act["history"].setdefault(role, []).append({"version_id": vid, "activated_at": _now(), "by": operator,
                                                    "reason": "bootstrap"})
        act["updated_at"] = _now()
        _atomic_write(self.active_path, act)
        self.log({"type": "bootstrap_registered", "version_id": vid, "role": role, "weights_path": path,
                  "weights_sha256": sha, "operator": operator})
        return reg["versions"][vid]

    def register_candidate(self, run_json_path: str, operator: str) -> Dict[str, Any]:
        """Register a US-GAN-06 candidate from its write-once run.json (record hash and weights hash verified)."""
        with open(run_json_path, encoding="utf-8") as f:
            run = json.load(f)
        body = {k: v for k, v in run.items() if k != "record_hash"}
        if sha256_bytes(canonical(body).encode()) != run.get("record_hash"):
            raise RegistryError("run.json record hash mismatch (tampered)")
        if run.get("status") != "CANDIDATE_NOT_PROMOTED":
            raise RegistryError(f"run status is {run.get('status')!r}, not CANDIDATE_NOT_PROMOTED")
        if self.mode == PRODUCTION and (run.get("run_mode") != "PRODUCTION" or run.get("poc_demo")):
            raise RegistryError("a PoC / demo run can never be registered in the production registry")
        rdir = os.path.dirname(os.path.abspath(run_json_path))
        w = os.path.join(rdir, run["resulting_model"])
        if not os.path.isfile(w) or sha256_file(w) != run["resulting_model_sha256"]:
            raise RegistryError("candidate weights missing or changed since training")
        vid = version_id("anomaly", run["resulting_model_sha256"])
        reg = self._load()
        if any(v["weights_sha256"] == run["resulting_model_sha256"] for v in reg["versions"].values()):
            raise RegistryError(f"weights already registered as {vid}")
        reg["versions"][vid] = {
            "version_id": vid, "role": "anomaly", "weights_path": w, "weights_sha256": run["resulting_model_sha256"],
            "size": os.path.getsize(w), "source": SOURCE_RUN, "run_json": os.path.abspath(run_json_path),
            "run_json_sha256": sha256_file(run_json_path), "run_id": run["run_id"],
            "candidate_model_version": run["candidate_model_version"], "dataset_version": run["dataset_version"],
            "base_model_version": run["base_model_version"], "registered_at": _now(), "registered_by": operator,
            "status": REGISTERED, "mode": self.mode, "status_history": []}
        self._save(reg)
        self.log({"type": "candidate_registered", "version_id": vid, "run_id": run["run_id"],
                  "weights_sha256": run["resulting_model_sha256"], "operator": operator})
        return reg["versions"][vid]

    # ------------------------------------------------------------- activation and rollback
    def activate(self, vid: str, operator: str, approval_path: str) -> Dict[str, Any]:
        """APPROVED version -> ACTIVE. The previous active version becomes RETIRED_AVAILABLE. Takes effect after restart."""
        v = self.verify_weights(vid)
        if v["status"] != APPROVED:
            raise RegistryError(f"{vid} is {v['status']}; only an APPROVED version can be activated")
        appr = read_verified(approval_path)
        if appr.get("candidate_version_id") != vid or appr.get("decision") != "APPROVE" or appr.get("mode") != self.mode:
            raise RegistryError("approval record does not approve this version in this registry")
        role = v["role"]
        act = self.active()
        prev = act["active"].get(role)
        if prev:
            self.verify_weights(prev)  # the previous model must stay available for rollback
        new = json.loads(json.dumps(act))
        new["active"][role] = vid
        new["previous_active"][role] = prev
        new["history"].setdefault(role, []).append({"version_id": vid, "activated_at": _now(), "by": operator,
                                                    "approval_record_hash": appr["record_hash"], "replaced": prev})
        new["updated_at"] = _now()
        _atomic_write(self.active_path, new)  # single atomic switch; on failure the old active.json stays
        if prev:
            self._set_status(prev, RETIRED_AVAILABLE, reason=f"replaced by {vid}", by=operator)
        self._set_status(vid, ACTIVE, by=operator, approval_record_hash=appr["record_hash"])
        self.log({"type": "activated", "role": role, "version_id": vid, "previous": prev, "operator": operator,
                  "takes_effect": "after service restart"})
        return {"role": role, "active": vid, "previous_active": prev, "takes_effect": "after service restart",
                **({"label": POC_LABEL} if self.mode == POC_DEMO else {})}

    def rollback(self, role: str, operator: str, reason: str) -> Dict[str, Any]:
        act = self.active()
        cur, prev = act["active"].get(role), act["previous_active"].get(role)
        if not cur or not prev:
            raise RegistryError(f"no previous {role} version to roll back to")
        if not reason or not str(reason).strip():
            raise RegistryError("a rollback reason is required")
        self.verify_weights(prev)
        # the version before 'prev' in the activation history becomes the next rollback target
        hist = [h["version_id"] for h in act["history"].get(role, [])]
        older = None
        if prev in hist:
            idx = len(hist) - 1 - hist[::-1].index(prev)
            older = next((h for h in reversed(hist[:idx]) if h != prev), None)
        new = json.loads(json.dumps(act))
        new["active"][role] = prev
        new["previous_active"][role] = older
        new["history"][role].append({"version_id": prev, "activated_at": _now(), "by": operator, "rollback_from": cur,
                                     "reason": reason})
        new["updated_at"] = _now()
        _atomic_write(self.active_path, new)
        self._set_status(cur, ROLLED_BACK, reason=reason, by=operator)
        self._set_status(prev, ACTIVE, reason=f"rollback from {cur}", by=operator)
        self.log({"type": "rolled_back", "role": role, "from": cur, "to": prev, "reason": reason, "operator": operator,
                  "takes_effect": "after service restart"})
        return {"role": role, "active": prev, "rolled_back": cur, "takes_effect": "after service restart",
                **({"label": POC_LABEL} if self.mode == POC_DEMO else {})}

    # ------------------------------------------------------------- status
    def status(self) -> Dict[str, Any]:
        reg, act = self._load(), self.active()
        checks = {}
        for role, vid in act["active"].items():
            try:
                self.verify_weights(vid)
                checks[role] = "WEIGHTS_VERIFIED"
            except RegistryError as e:
                checks[role] = f"WEIGHTS_INVALID: {e}"
        return {"mode": self.mode, "registry_dir": self.root, "label": POC_LABEL if self.mode == POC_DEMO else None,
                "versions": {k: {f: v.get(f) for f in ("role", "status", "source", "weights_sha256", "weights_path",
                                                        "provenance_status", "candidate_model_version")}
                             for k, v in reg["versions"].items()},
                "active": act["active"], "previous_active": act["previous_active"], "weights_check": checks,
                "audit_problems": self.verify_audit(), "audit_events": len(self._events()),
                "activation_policy": ACTIVATION_POLICY}
