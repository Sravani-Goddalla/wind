"""Generator approval registry and license gate (US-GAN-09 prerequisite).

Rules
  * Production mode runs a generator only when its record is explicitly APPROVED.
  * APPROVED needs approved_by, approved_at and evidence; otherwise the register is invalid.
  * --development-only is narrow: it permits ONLY internal code pending project approval.
    It never unlocks third-party tools, research-only or unknown generators.
  * A development-only run is recorded as DEVELOPMENT_ONLY, never as APPROVED.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any, Dict, Optional

from .models import (ApprovalRecordInvalid, GATE_APPROVED, GATE_DEVELOPMENT_ONLY, GeneratorNotApproved,
                     LicenseStatus)

DEFAULT_APPROVALS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "generator_approvals.json")


def _validate_record(kind: str, key: str, rec: Dict[str, Any]) -> LicenseStatus:
    try:
        status = LicenseStatus(rec.get("license_status"))
    except ValueError:
        raise ApprovalRecordInvalid(f"{kind} {key!r}: unknown license_status {rec.get('license_status')!r}")
    if status is LicenseStatus.APPROVED:
        missing = [f for f in ("approved_by", "approved_at", "evidence") if not rec.get(f)]
        if missing:
            raise ApprovalRecordInvalid(f"{kind} {key!r} is APPROVED but lacks {', '.join(missing)}; "
                                        "approval needs explicit evidence")
    return status


class ApprovalRegistry:
    def __init__(self, data: Dict[str, Any], path: Optional[str] = None, sha256: Optional[str] = None):
        self.data = data
        self.path = path
        self.sha256 = sha256
        for kind in ("generators", "tools"):
            for key, rec in (data.get(kind) or {}).items():
                _validate_record(kind[:-1], key, rec)

    # ---- construction
    @classmethod
    def load(cls, path: Optional[str] = None) -> "ApprovalRegistry":
        path = path or DEFAULT_APPROVALS_FILE
        with open(path, "rb") as f:
            raw = f.read()
        return cls(json.loads(raw.decode("utf-8")), path, hashlib.sha256(raw).hexdigest())

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ApprovalRegistry":
        raw = json.dumps(data, sort_keys=True).encode()
        return cls(data, None, hashlib.sha256(raw).hexdigest())

    # ---- lookups
    def generator_record(self, key: str) -> Dict[str, Any]:
        return (self.data.get("generators") or {}).get(key) or {"license_status": "UNKNOWN",
                                                                 "development_only_allowed": False}

    def status(self, key: str) -> LicenseStatus:
        return LicenseStatus(self.generator_record(key)["license_status"])

    def tool_status(self, name: str) -> LicenseStatus:
        rec = (self.data.get("tools") or {}).get(name) or {"license_status": "UNKNOWN"}
        return LicenseStatus(rec["license_status"])

    # ---- the gate
    def gate(self, key: str, development_only: bool = False) -> str:
        """Return the license_gate_status to record, or raise GENERATOR_NOT_APPROVED."""
        rec = self.generator_record(key)
        status = self.status(key)
        if status is LicenseStatus.APPROVED:
            return GATE_APPROVED
        if not development_only:
            raise GeneratorNotApproved(
                f"{key} has license_status {status.value}; US-GAN-09 approval with evidence is required "
                "for production-mode generation")
        if status is LicenseStatus.INTERNAL_CODE_PENDING_PROJECT_APPROVAL and rec.get("development_only_allowed"):
            return GATE_DEVELOPMENT_ONLY
        raise GeneratorNotApproved(
            f"{key} has license_status {status.value}; --development-only only permits internal code pending "
            "project approval and never bypasses US-GAN-09 for third-party tools, models or weights")
