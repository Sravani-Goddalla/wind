"""US-GAN-08 promotion: baseline vs candidate comparison report, precision-first promotion gate, data-science-lead approval.

PRODUCTION
  * Both evaluations must be COMPLETED production evaluations on the SAME verified real hold-out (manifest SHA-256) and must
    name the exact weights SHA-256 of the registered baseline (the current ACTIVE model) and candidate.
  * Gate: overall precision strictly higher than the baseline (headline); recall drop within promotion.recall_tolerance;
    every promotion.acceptance_targets entry met. A missing tolerance or missing targets is BLOCKED, never PASS.
  * Approval: a named data science lead with real evidence for the exact report and gate result. Nothing here invents one.
POC_DEMO
  * The same workflow in a separate POC registry with TEST_ONLY fixtures. Every artefact says POC_DEMO_NOT_PRODUCTION and a
    POC report can never satisfy a production gate.
"""
from __future__ import annotations

import math
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from . import model_registry as mr
from . import yolo_eval as ye
from .provenance import canonical, is_aware_iso, sha256_bytes

COMPLETED, BLOCKED = "COMPLETED", "BLOCKED"
RESERVED = {"model", "auto", "system", "ai", "bot", "script", "yolo", "automatic"}
SYNTHETIC_APPROVAL_VALUES = {"SAMPLE APPROVER", "TEST DATA ONLY", "SYNTHETIC_TEST_APPROVAL_DO_NOT_USE", "TEST_ONLY"}
TARGET_METRICS = {"precision_min": "precision", "recall_min": "recall", "map50_min": "map50", "map50_95_min": "map50_95"}
# reasons
RECALL_TOLERANCE_NOT_CONFIGURED = "RECALL_TOLERANCE_NOT_CONFIGURED"
ACCEPTANCE_TARGETS_NOT_CONFIGURED = "ACCEPTANCE_TARGETS_NOT_CONFIGURED"
ACCEPTANCE_TARGETS_INVALID = "ACCEPTANCE_TARGETS_INVALID"
DS_LEAD_APPROVAL_MISSING = "DS_LEAD_APPROVAL_MISSING"
NO_PRODUCTION_CANDIDATE = "NO_PRODUCTION_CANDIDATE"
NO_COMPARISON_REPORT = "NO_COMPARISON_REPORT"
PRECISION_NOT_IMPROVED = "PRECISION_NOT_IMPROVED"
RECALL_DROP_EXCEEDS_TOLERANCE = "RECALL_DROP_EXCEEDS_TOLERANCE"
ACCEPTANCE_TARGET_NOT_MET = "ACCEPTANCE_TARGET_NOT_MET"
REPORT_NOT_COMPLETED = "REPORT_NOT_COMPLETED"
POC_REPORT_IN_PRODUCTION = "POC_REPORT_IN_PRODUCTION"
TEST_ONLY_SETTINGS_IN_PRODUCTION = "TEST_ONLY_SETTINGS_IN_PRODUCTION"
HOLDOUT_MISMATCH = "HOLDOUT_MISMATCH"
MODEL_HASH_MISMATCH = "MODEL_HASH_MISMATCH"
BASELINE_NOT_ACTIVE = "BASELINE_NOT_ACTIVE"
CANDIDATE_NOT_ELIGIBLE = "CANDIDATE_NOT_ELIGIBLE"


class PromotionError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def promotion_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return dict(cfg.get("promotion") or {})


def _metrics_of(result: Dict[str, Any], mode: str) -> Optional[Dict[str, Any]]:
    if mode == mr.PRODUCTION:
        return result.get("production_metrics")
    return (result.get("poc_demo_metrics") or {}).get("metrics")


def _triple(a, b):
    return {"baseline": a, "candidate": b, "delta": None if a is None or b is None else b - a}


# ----------------------------------------------------------------- comparison report
def build_comparison_report(registry: mr.ModelRegistry, baseline_vid: str, candidate_vid: str,
                            baseline_eval: Dict[str, Any], candidate_eval: Dict[str, Any], operator: str) -> Dict[str, Any]:
    mode = registry.mode
    base, cand = registry.get(baseline_vid), registry.get(candidate_vid)
    reasons: List[str] = []
    if registry.active()["active"].get(base["role"]) != baseline_vid:
        reasons.append(BASELINE_NOT_ACTIVE)
    if cand["status"] not in (mr.REGISTERED, mr.COMPARED, mr.GATE_BLOCKED, mr.GATE_FAILED) or cand["role"] != base["role"]:
        reasons.append(CANDIDATE_NOT_ELIGIBLE)
    for ev, v in ((baseline_eval, base), (candidate_eval, cand)):
        if mode == mr.PRODUCTION:
            try:
                ye.assert_production_result(ev)
            except ye.EvaluationError:
                for r in (ev.get("reasons") or []) + [ye.NOT_A_PRODUCTION_RESULT]:
                    if r not in reasons:
                        reasons.append(r)
        elif ev.get("mode") != ye.POC_DEMO or ev.get("status") != "POC_DEMO_ONLY" or ev.get("production_metrics") is not None:
            if ye.NOT_A_POC_DEMO_RESULT not in reasons:
                reasons.append(ye.NOT_A_POC_DEMO_RESULT)
        if (ev.get("model") or {}).get("weights_sha256") != v["weights_sha256"]:
            if MODEL_HASH_MISMATCH not in reasons:
                reasons.append(MODEL_HASH_MISMATCH)
    if mode == mr.PRODUCTION and not reasons:
        if not baseline_eval.get("holdout_manifest_sha256") or \
                baseline_eval.get("holdout_manifest_sha256") != candidate_eval.get("holdout_manifest_sha256"):
            reasons.append(HOLDOUT_MISMATCH)
    if mode == mr.POC_DEMO and not reasons:
        if baseline_eval.get("poc_dataset_sha256") != candidate_eval.get("poc_dataset_sha256"):
            reasons.append(HOLDOUT_MISMATCH)
    report: Dict[str, Any] = {
        "schema": "US-GAN-08-v1", "report_id": f"cmp_{uuid.uuid4().hex[:12]}", "mode": mode,
        "label": mr.POC_LABEL if mode == mr.POC_DEMO else None, "created_at": _now(), "created_by": operator,
        "baseline": {"version_id": baseline_vid, "weights_sha256": base["weights_sha256"],
                     "evaluation_sha256": sha256_bytes(canonical(baseline_eval).encode())},
        "candidate": {"version_id": candidate_vid, "weights_sha256": cand["weights_sha256"],
                      "evaluation_sha256": sha256_bytes(canonical(candidate_eval).encode()),
                      "run_json_sha256": cand.get("run_json_sha256")},
        "headline": "overall_precision", "section_order": ["precision", "false_positives_by_class", "recall", "map",
                                                           "mean_confidence"],
    }
    if mode == mr.PRODUCTION:
        report["holdout"] = {"manifest_sha256": baseline_eval.get("holdout_manifest_sha256"), "evaluated_on": "REAL_HOLDOUT"}
    else:
        report["holdout"] = {"poc_dataset_sha256": baseline_eval.get("poc_dataset_sha256"), "evaluated_on": "POC_DEMO_DATA"}
    if reasons:
        report.update(status=BLOCKED, reasons=reasons, overall=None, per_class=None)
    else:
        ma, mb = _metrics_of(baseline_eval, mode), _metrics_of(candidate_eval, mode)
        oa, ob = ma["overall"], mb["overall"]
        report["overall"] = {"precision": _triple(oa["precision"], ob["precision"]), "recall": _triple(oa["recall"], ob["recall"]),
                             "map50": _triple(oa["map50"], ob["map50"]), "map50_95": _triple(oa["map50_95"], ob["map50_95"]),
                             "mean_confidence": _triple(oa["mean_confidence"], ob["mean_confidence"]),
                             "fp": _triple(oa["fp"], ob["fp"])}
        report["per_class"] = {c: {"precision": _triple(ma["per_class"][c]["precision"], mb["per_class"][c]["precision"]),
                                   "recall": _triple(ma["per_class"][c]["recall"], mb["per_class"][c]["recall"]),
                                   "ap50": _triple(ma["per_class"][c]["ap50"], mb["per_class"][c]["ap50"]),
                                   "mean_confidence": _triple(ma["per_class"][c]["mean_confidence"], mb["per_class"][c]["mean_confidence"]),
                                   "fp": _triple(ma["per_class"][c]["fp"], mb["per_class"][c]["fp"])}
                               for c in ma["per_class"]}
        report["false_positives_by_class"] = {c: v["fp"] for c, v in report["per_class"].items()}
        report["robustness_low_quality"] = ye.compare_before_after(mode, baseline_eval, candidate_eval)
        report.update(status=COMPLETED, reasons=[])
    path = os.path.join(registry.reports_dir, report["report_id"] + ".json")
    report["record_hash"] = mr.write_once(path, report)
    if report["status"] == COMPLETED:
        registry._set_status(candidate_vid, mr.COMPARED, report_id=report["report_id"], report_record_hash=report["record_hash"])
    registry.log({"type": "comparison_report", "report_id": report["report_id"], "status": report["status"],
                  "reasons": report["reasons"], "candidate": candidate_vid, "baseline": baseline_vid})
    return dict(report, path=path)


# ----------------------------------------------------------------- gate
def _targets_problems(targets: Any, report: Dict[str, Any]) -> (List[str], List[Dict[str, Any]]):
    """Validate the configured targets and return (config problems, unmet targets)."""
    problems, unmet = [], []
    if not isinstance(targets, dict):
        return ["acceptance_targets must be an object"], []
    for scope, spec in targets.items():
        if scope == "TEST_ONLY":
            continue
        if scope == "overall":
            items = [("overall", spec)]
        elif scope == "per_class" and isinstance(spec, dict):
            items = [(f"class:{c}", s) for c, s in spec.items()]
        else:
            problems.append(f"unknown target scope {scope!r}")
            continue
        for where, s in items:
            if not isinstance(s, dict) or not s:
                problems.append(f"{where}: targets must be a non-empty object")
                continue
            for k, v in s.items():
                if k not in TARGET_METRICS or not isinstance(v, (int, float)) or isinstance(v, bool) or not 0 <= v <= 1:
                    problems.append(f"{where}.{k}: unknown metric or value outside 0..1")
                    continue
                if where == "overall":
                    got = (report["overall"].get(TARGET_METRICS[k]) or {}).get("candidate")
                else:
                    cls = where.split(":", 1)[1]
                    pc = (report.get("per_class") or {}).get(cls)
                    metric = "ap50" if TARGET_METRICS[k] == "map50" else TARGET_METRICS[k]
                    got = (pc or {}).get(metric, {}).get("candidate") if pc else None
                    if pc is None:
                        problems.append(f"{where}: class not in the report")
                        continue
                if got is None or got < v:
                    unmet.append({"target": f"{where}.{k}", "required": v, "candidate": got})
    return problems, unmet


def evaluate_gate(registry: mr.ModelRegistry, report_path: str, cfg: Dict[str, Any], operator: str) -> Dict[str, Any]:
    """Precision-first promotion gate. Writes a write-once gate result and moves the candidate to GATE_* status."""
    rep = mr.read_verified(report_path)
    pc = promotion_cfg(cfg)
    tol, targets = pc.get("recall_tolerance"), pc.get("acceptance_targets") or {}
    blocked: List[str] = []
    failed: List[str] = []
    details: Dict[str, Any] = {}
    if registry.mode == mr.PRODUCTION:
        if rep.get("mode") != mr.PRODUCTION or rep.get("label") == mr.POC_LABEL:
            blocked.append(POC_REPORT_IN_PRODUCTION)
        if pc.get("TEST_ONLY") or (isinstance(targets, dict) and targets.get("TEST_ONLY")):
            blocked.append(TEST_ONLY_SETTINGS_IN_PRODUCTION)
    elif rep.get("mode") != mr.POC_DEMO:
        blocked.append("PRODUCTION_REPORT_IN_POC_REGISTRY")
    if rep.get("status") != COMPLETED:
        blocked.append(REPORT_NOT_COMPLETED)
        blocked += [r for r in rep.get("reasons") or [] if r not in blocked]
    if tol is None:
        blocked.append(RECALL_TOLERANCE_NOT_CONFIGURED)
    elif not (isinstance(tol, (int, float)) and not isinstance(tol, bool) and math.isfinite(tol) and 0 <= tol <= 1):
        blocked.append("RECALL_TOLERANCE_INVALID")
    if not {k: v for k, v in targets.items() if k != "TEST_ONLY"}:
        blocked.append(ACCEPTANCE_TARGETS_NOT_CONFIGURED)
    if rep.get("status") == COMPLETED:
        p, r = rep["overall"]["precision"], rep["overall"]["recall"]
        details["precision"] = p
        details["recall"] = r
        if p["baseline"] is None or p["candidate"] is None or not p["candidate"] > p["baseline"]:
            failed.append(PRECISION_NOT_IMPROVED)
        if tol is not None and RECALL_TOLERANCE_NOT_CONFIGURED not in blocked and "RECALL_TOLERANCE_INVALID" not in blocked:
            drop = None if r["baseline"] is None or r["candidate"] is None else r["baseline"] - r["candidate"]
            details["recall_drop"] = drop
            details["recall_tolerance"] = tol
            if drop is None or drop > tol + 1e-12:
                failed.append(RECALL_DROP_EXCEEDS_TOLERANCE)
        if ACCEPTANCE_TARGETS_NOT_CONFIGURED not in blocked:
            probs, unmet = _targets_problems(targets, rep)
            details["unmet_targets"] = unmet
            if probs:
                blocked.append(ACCEPTANCE_TARGETS_INVALID)
                details["target_problems"] = probs
            elif unmet:
                failed.append(ACCEPTANCE_TARGET_NOT_MET)
    decision = mr.GATE_BLOCKED if blocked else (mr.GATE_FAILED if failed else mr.GATE_PASSED)
    gate = {"schema": "US-GAN-08-v1", "gate_id": f"gate_{uuid.uuid4().hex[:12]}", "mode": registry.mode,
            "label": mr.POC_LABEL if registry.mode == mr.POC_DEMO else None, "report_id": rep["report_id"],
            "report_record_hash": rep["record_hash"], "candidate_version_id": rep["candidate"]["version_id"],
            "baseline_version_id": rep["baseline"]["version_id"], "headline": "overall_precision",
            "decision": decision, "blocked_reasons": blocked, "failed_reasons": failed, "details": details,
            "recall_tolerance": tol, "acceptance_targets": targets, "created_at": _now(), "created_by": operator,
            "approval_required": "DATA_SCIENCE_LEAD" if decision == mr.GATE_PASSED else None}
    path = os.path.join(registry.reports_dir, gate["gate_id"] + ".json")
    gate["record_hash"] = mr.write_once(path, gate)
    cand = registry.get(gate["candidate_version_id"])
    if cand["status"] == mr.COMPARED:
        registry._set_status(cand["version_id"], decision, gate_id=gate["gate_id"], gate_record_hash=gate["record_hash"])
    registry.log({"type": "gate_evaluated", "gate_id": gate["gate_id"], "decision": decision, "blocked": blocked,
                  "failed": failed, "candidate": gate["candidate_version_id"]})
    return dict(gate, path=path)


def production_readiness(registry: mr.ModelRegistry, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """READ-ONLY production gate check when no comparison report exists. Writes nothing."""
    import gan_curation as gc
    pc = promotion_cfg(cfg)
    reasons: List[str] = []
    cands = [v for v in registry.versions().values() if v["source"] == mr.SOURCE_RUN]
    if not cands:
        reasons.append(NO_PRODUCTION_CANDIDATE)
    if not gc.load_holdout(gc.resolve_output_dir(cfg)):
        reasons.append(ye.HOLDOUT_NOT_AVAILABLE)
    reports = [f for f in os.listdir(registry.reports_dir) if f.startswith("cmp_")] if os.path.isdir(registry.reports_dir) else []
    if not reports:
        reasons.append(NO_COMPARISON_REPORT)
    if pc.get("recall_tolerance") is None:
        reasons.append(RECALL_TOLERANCE_NOT_CONFIGURED)
    if not {k: v for k, v in (pc.get("acceptance_targets") or {}).items() if k != "TEST_ONLY"}:
        reasons.append(ACCEPTANCE_TARGETS_NOT_CONFIGURED)
    approvals = [f for f in os.listdir(registry.reports_dir) if f.startswith("approval_")] if os.path.isdir(registry.reports_dir) else []
    if not approvals:
        reasons.append(DS_LEAD_APPROVAL_MISSING)
    return {"mode": registry.mode, "decision": mr.GATE_BLOCKED if reasons else "READY_FOR_GATE", "reasons": reasons,
            "active": registry.active()["active"], "writes": "none (read-only check)"}


# ----------------------------------------------------------------- data-science-lead approval
def record_approval(registry: mr.ModelRegistry, gate_path: str, cfg: Dict[str, Any], *, approver_name: str, approver_role: str,
                    approved_at: str, evidence_reference: str, decision: str, notes: str = "", operator: str) -> Dict[str, Any]:
    """Write-once approval or rejection by the data science lead for one GATE_PASSED result. Never fabricated here."""
    gate = mr.read_verified(gate_path)
    if gate.get("decision") != mr.GATE_PASSED:
        raise PromotionError(f"gate decision is {gate.get('decision')}; only a GATE_PASSED result can be approved")
    if gate.get("mode") != registry.mode:
        raise PromotionError("gate result belongs to another registry mode")
    name = str(approver_name or "").strip()
    if len(name) < 2 or name.lower() in RESERVED or not any(ch.isalpha() for ch in name):
        raise PromotionError("approver must be a named, real person")
    want = promotion_cfg(cfg).get("approver_role") or "DATA_SCIENCE_LEAD"
    if approver_role != want:
        raise PromotionError(f"approver role must be {want}")
    if not is_aware_iso(approved_at):
        raise PromotionError("approved_at must be a timezone-aware ISO-8601 timestamp")
    ev = str(evidence_reference or "").strip()
    if not ev:
        raise PromotionError("an evidence reference is required")
    synthetic = {name.upper(), ev.upper(), str(approver_role).upper()} & SYNTHETIC_APPROVAL_VALUES
    if registry.mode == mr.PRODUCTION and synthetic:
        raise PromotionError("synthetic / TEST_ONLY approval values are never production approval evidence")
    if registry.mode == mr.POC_DEMO and not synthetic:
        raise PromotionError("POC_DEMO approvals must use the reserved synthetic TEST_ONLY values (no real approval is simulated)")
    if decision not in ("APPROVE", "REJECT"):
        raise PromotionError("decision must be APPROVE or REJECT")
    if name.lower() == str(operator).strip().lower():
        raise PromotionError("the approver cannot be the operator who records the approval")
    rec = {"schema": "US-GAN-08-v1", "approval_id": f"approval_{uuid.uuid4().hex[:12]}", "mode": registry.mode,
           "label": mr.POC_LABEL if registry.mode == mr.POC_DEMO else None, "candidate_version_id": gate["candidate_version_id"],
           "baseline_version_id": gate["baseline_version_id"], "gate_id": gate["gate_id"], "gate_record_hash": gate["record_hash"],
           "report_id": gate["report_id"], "report_record_hash": gate["report_record_hash"], "approver_name": name,
           "approver_role": approver_role, "approved_at": approved_at, "evidence_reference": ev, "decision": decision,
           "notes": notes, "recorded_at": _now(), "recorded_by": operator,
           "test_only": registry.mode == mr.POC_DEMO}
    path = os.path.join(registry.reports_dir, rec["approval_id"] + ".json")
    rec["record_hash"] = mr.write_once(path, rec)
    registry._set_status(gate["candidate_version_id"], mr.APPROVED if decision == "APPROVE" else mr.REJECTED,
                         approval_id=rec["approval_id"], approval_record_hash=rec["record_hash"])
    registry.log({"type": "approval_recorded", "approval_id": rec["approval_id"], "decision": decision,
                  "candidate": gate["candidate_version_id"], "approver_role": approver_role})
    return dict(rec, path=path)
