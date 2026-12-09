"""US-GAN-08: resolve the ACTIVE production models for the inspection service at startup (no model is imported here).

active.json -> anomaly / components version ids -> registry records -> weights file exists -> SHA-256 matches -> load.
Any failure raises ActiveModelError and the service must refuse to start. Activation takes effect only after a service restart
(there is no runtime reload). The POC_DEMO registry is never used by the inspection service.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from . import model_registry as mr
from .provenance import sha256_file

ENV_REGISTRY_DIR = "MODEL_REGISTRY_DIR"  # optional override (tests); defaults to promotion.registry_dir
UNRECORDED_LEGACY = "UNRECORDED_LEGACY"


class ActiveModelError(RuntimeError):
    pass


def resolve_active(registry_dir: Optional[str] = None) -> Dict[str, Dict[str, Any]]:
    root = registry_dir or os.environ.get(ENV_REGISTRY_DIR) or mr.default_registry_dir()
    try:
        reg = mr.ModelRegistry(root, mr.PRODUCTION)
    except mr.RegistryError as e:
        raise ActiveModelError(f"REFUSING MODEL STARTUP: {e}")
    if not os.path.isfile(reg.active_path) or not os.path.isfile(reg.registry_path):
        raise ActiveModelError(f"REFUSING MODEL STARTUP: no production model registry / active.json at {root}")
    act = reg.active()
    out: Dict[str, Dict[str, Any]] = {}
    for role in mr.ROLES:
        vid = act["active"].get(role)
        if not vid:
            raise ActiveModelError(f"REFUSING MODEL STARTUP: no active {role} model")
        v = reg.versions().get(vid)
        if v is None:
            raise ActiveModelError(f"REFUSING MODEL STARTUP: active {role} version {vid} is not registered")
        if v["status"] != mr.ACTIVE:
            raise ActiveModelError(f"REFUSING MODEL STARTUP: {vid} has status {v['status']}, not ACTIVE")
        if not os.path.isfile(v["weights_path"]):
            raise ActiveModelError(f"REFUSING MODEL STARTUP: weights for {vid} not found")
        if sha256_file(v["weights_path"]) != v["weights_sha256"]:
            raise ActiveModelError(f"REFUSING MODEL STARTUP: weights SHA-256 for {vid} does not match the registry")
        out[role] = {"version_id": vid, "weights_sha256": v["weights_sha256"], "weights_path": v["weights_path"],
                     "weights_file": os.path.basename(v["weights_path"]), "source": v["source"]}
    out["_registry"] = {"registry_dir": reg.root, "activation_policy": mr.ACTIVATION_POLICY}
    return out


def public_versions(active: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """What is stamped on every new inspection record (no file-system paths)."""
    return {r: {k: active[r][k] for k in ("version_id", "weights_sha256", "weights_file")} for r in mr.ROLES}


def stamp(items: List[Dict[str, Any]], version: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [dict(i, model_version=version["version_id"], model_weights_sha256=version["weights_sha256"]) for i in items]


def footer_text(versions: Dict[str, Dict[str, Any]]) -> str:
    return (f"Model versions: anomaly {versions['anomaly']['version_id']} | components {versions['components']['version_id']}")


def with_legacy_marker(entries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Response-time only: historical entries without a recorded model version are labelled, never rewritten."""
    out = []
    for e in entries:
        if isinstance(e, dict) and not e.get("model_versions"):
            out.append(dict(e, model_versions=UNRECORDED_LEGACY, model_version_status=UNRECORDED_LEGACY))
        else:
            out.append(dict(e, model_version_status="RECORDED") if isinstance(e, dict) else e)
    return out
