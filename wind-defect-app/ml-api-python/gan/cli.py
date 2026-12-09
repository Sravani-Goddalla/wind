"""Command line for the synthetic generation foundation (no REST API yet).

  python -m gan.cli generators
  python -m gan.cli generate --generator procedural-v2 --class erosion --component blade --quantity 5 --seed 42 --development-only
  python -m gan.cli status <batch_id>
  python -m gan.cli inspect <batch_id>
  python -m gan.cli cancel <batch_id>
  python -m gan.cli verify-determinism <batch_id>
  python -m gan.cli legacy-inventory
  python -m gan.cli holdout-check [--quarantine]
  python -m gan.cli quality-score <batch_id>                       US-GAN-04: FID/KID gate, writes gate_result_<n>.json
  python -m gan.cli quality-sample <batch_id> --size N --seed N    offline SME ACCEPT/REJECT package
  python -m gan.cli quality-import <batch_id> --file <json>        record SME decisions, write a new gate result
  python -m gan.cli quality-status <batch_id>                      read-only; exit 0 only for a current PASSED gate
  python -m gan.cli retrain-plan [--mode PRODUCTION|POC_DEMO] [--real-only]   US-GAN-06 read-only plan; exit 2 when BLOCKED
  python -m gan.cli retrain-run  [--mode ...] [--real-only]                    trains only from a READY plan
  python -m gan.cli evaluate [--mode PRODUCTION|POC_DEMO] [--poc-file f]       production needs the verified real hold-out
  python -m gan.cli evaluate-compare [--mode ...] --baseline b.json --candidate c.json   US-GAN-07 low-quality FPPI before/after

Run from the ml-api-python folder. procedural-v2 is a PROCEDURAL renderer. GAN / diffusion execution
remains gated by US-GAN-09 approval.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

import gan_curation as gc

from . import separation, settings
from .generators.registry import default_registry
from .jobs import GAN_DIFFUSION_STATUS, BatchRunner
from .licensing import ApprovalRegistry
from .models import BatchRequest, GanError


def _runner(a) -> BatchRunner:
    cfg = gc.load_config(a.config)
    return BatchRunner(cfg)


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def cmd_generators(a) -> int:
    cfg = gc.load_config(a.config)
    approvals = ApprovalRegistry.load(settings.approvals_path(cfg))
    rows = default_registry().describe(approvals)
    print(f"{'generator':<16}{'technique':<26}{'modes':<40}{'license_status':<44}{'prod':<6}{'dev'}")
    for r in rows:
        print(f"{r['key']:<16}{r['technique']:<26}{','.join(r['generation_modes']):<40}"
              f"{r['license_status']:<44}{str(r['runnable_production']):<6}{r['runnable_development_only']}")
    print()
    for r in rows:
        print(f"- {r['key']}: classes={r['supported_classes'] or 'none'} components={r['supported_components'] or 'none'} "
              f"gpu={r['requires_gpu']} weights={r['requires_weights']} available={r['available']}"
              + (f" blocked(prod)={r.get('blocked_by_production')}" if not r["runnable_production"] else "")
              + (f" blocked(dev)={r.get('blocked_by_development_only')}" if not r["runnable_development_only"] else ""))
    print(f"\nGAN / diffusion execution: {GAN_DIFFUSION_STATUS}. Nothing in the register is APPROVED.")
    return 0


def cmd_generate(a) -> int:
    runner = _runner(a)
    req = BatchRequest(generator=a.generator, target_class=a.target_class, component=a.component,
                       quantity=a.quantity, batch_seed=a.seed, development_only=a.development_only,
                       source_dirs=[a.images] if a.images else [], field_conditions=a.field_conditions,
                       max_attempts=a.max_attempts)
    batch_id = runner.submit(req)
    print(f"submitted {batch_id} (QUEUED)", flush=True)
    m = runner.run(batch_id, hooks=lambda e: print(
        f"  sample {e['sample_index'] + 1}/{req.quantity}: {e['outcome']}  progress {e['job']['progress_percent']}%",
        flush=True))
    print(f"batch {m['batch_id']}: {m['status']}  requested={m['requested_quantity']} "
          f"produced={m['produced_quantity']} failed={m['failed_quantity']} complete={m['complete']}")
    print(f"license_gate_status={m['license_gate_status']}  holdout_validation_status={m['holdout_validation_status']}"
          f"  training_eligible={m['training_eligible']} reasons={m['eligibility_reasons']}")
    print("dir:", os.path.join(runner.root, m["batch_id"]))
    return 0 if m["status"] == "COMPLETED" else 2


def cmd_status(a) -> int:
    _print(_runner(a).status(a.batch_id))
    return 0


def cmd_inspect(a) -> int:
    runner = _runner(a)
    bdir = runner.batch_dir(a.batch_id)
    with open(os.path.join(bdir, separation.MANIFEST), encoding="utf-8") as f:
        m = json.load(f)
    elig = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(runner.cfg))
    images = []
    for f in sorted(os.listdir(os.path.join(bdir, "meta"))):
        with open(os.path.join(bdir, "meta", f), encoding="utf-8") as fh:
            images.append(json.load(fh))
    _print({"manifest": {k: m[k] for k in (
        "batch_id", "status", "requested_quantity", "produced_quantity", "failed_quantity", "complete",
        "generator", "target_class", "component", "batch_seed", "created_at", "license_gate_status",
        "holdout_validation_status", "gan_diffusion_status", "production_use_allowed", "source_eligibility",
        "failures", "error")},
        "current_eligibility": elig, "images": images})
    return 0


def cmd_cancel(a) -> int:
    print(_runner(a).cancel(a.batch_id))
    return 0


def cmd_verify(a) -> int:
    res = _runner(a).verify_determinism(a.batch_id)
    _print(res)
    return 0 if res["all_match"] else 3


def cmd_legacy(a) -> int:
    cfg = gc.load_config(a.config)
    _print(separation.legacy_inventory(cfg))
    return 0


def cmd_holdout(a) -> int:
    cfg = gc.load_config(a.config)
    lineage = separation.load_holdout_lineage(cfg)
    if not lineage.available:
        print("HOLDOUT_NOT_AVAILABLE: no locked real hold-out exists yet; nothing to validate against.")
        return 0
    m = gc.load_holdout(gc.resolve_output_dir(cfg))
    _print(separation.scan_after_holdout(cfg, m, quarantine=a.quarantine))
    return 0


# ----------------------------------------------------------------- US-GAN-04 quality gate (fail closed: exit 2 unless PASSED)
def _gate_ctx(a):
    from . import quality_gate as qg
    runner = _runner(a)
    return qg, runner.cfg, runner.batch_dir(a.batch_id)


def cmd_quality_score(a) -> int:
    qg, cfg, bdir = _gate_ctx(a)
    rec = qg.run_gate(cfg, bdir)
    _print({k: rec[k] for k in ("path", "final_decision", "automated_decision", "sme_decision", "reasons", "per_class",
                                "extractor", "excluded_image_ids", "created_at")})
    return 0 if rec["final_decision"] == qg.PASSED else 2


def cmd_quality_sample(a) -> int:
    qg, cfg, bdir = _gate_ctx(a)
    rec = qg.build_sme_package(cfg, bdir, a.size, a.seed)
    _print(rec)
    print("open:", os.path.join(rec["package_dir"], "index.html"))
    return 0


def cmd_quality_import(a) -> int:
    qg, cfg, bdir = _gate_ctx(a)
    rec = qg.import_sme_decisions(cfg, bdir, a.file)
    _print({k: rec[k] for k in ("path", "final_decision", "sme_decision", "reasons", "sme", "excluded_image_ids")})
    return 0 if rec["final_decision"] == qg.PASSED else 2


def cmd_quality_status(a) -> int:
    qg, cfg, bdir = _gate_ctx(a)
    rep = qg.status_report(cfg, bdir)  # read-only
    _print(rep)
    return 0 if rep["gate_status"] == qg.PASSED else 2


# ----------------------------------------------------------------- US-GAN-06 retraining / evaluation (fail closed: exit 2 when BLOCKED)
def cmd_retrain_plan(a) -> int:
    from . import yolo_retrain as yr
    plan = yr.plan_dataset(gc.load_config(a.config), a.mode, include_synthetic=not a.real_only)
    _print({k: v for k, v in plan.items() if k != "items"} | {"items": len(plan["items"])})
    return 0 if plan["status"] == yr.READY else 2


def cmd_retrain_run(a) -> int:
    from . import yolo_retrain as yr
    cfg = gc.load_config(a.config)
    plan = yr.plan_dataset(cfg, a.mode, include_synthetic=not a.real_only)
    if plan["status"] != yr.READY:
        _print({"status": plan["status"], "reasons": plan["reasons"], "run": None})
        return 2
    _print(yr.run_training(cfg, plan, yr.UltralyticsTrainer()))
    return 0


def cmd_evaluate(a) -> int:
    from . import yolo_eval as ye
    from .synthetic_labels import class_mapping_record
    cfg = gc.load_config(a.config)
    names = class_mapping_record(settings.class_mapping_path(cfg))["names"] or []
    poc = None
    if a.mode == ye.POC_DEMO and a.poc_file:
        with open(a.poc_file, encoding="utf-8") as f:
            poc = json.load(f)
    res = ye.evaluate(a.mode, cfg, names, predictor=None, poc_images=poc)  # no model is run from the CLI in this step
    _print(res)
    return 0 if res["status"] in ("COMPLETED", "POC_DEMO_ONLY") else 2


def cmd_evaluate_compare(a) -> int:
    """US-GAN-07 before/after false-positive comparison on low-quality frames (reads two saved evaluation results)."""
    from . import yolo_eval as ye

    def load(p):
        if not p or not os.path.isfile(p):
            return None
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    res = ye.compare_before_after(a.mode, load(a.baseline), load(a.candidate))
    _print(res)
    return 0 if res["status"] in ("COMPLETED", "POC_DEMO_ONLY") else 2


# ----------------------------------------------------------------- US-GAN-08 model registry / promotion (production registry)
BOOTSTRAP = {"anomaly": ("best_data_patch_v8s.pt", "c9337dbfa5f229f51f2a81689681428113a78de930bd084a7968db43cf488a47"),
             "components": ("parts_model.pt", "ed837966e80196e2826dbfbf8c95a351e2ed828dec7bc236883696cdb7ea6673")}


def _registry(a):
    from . import model_registry as mr
    cfg = gc.load_config(a.config)
    return cfg, mr.ModelRegistry.production(cfg)


def cmd_model_bootstrap(a) -> int:
    cfg, reg = _registry(a)
    out = {role: reg.bootstrap_existing(role, gc._abs(f), sha, a.operator)["version_id"] for role, (f, sha) in BOOTSTRAP.items()}
    _print({"bootstrapped": out, "active": reg.active()["active"]})
    return 0


def cmd_model_status(a) -> int:
    cfg, reg = _registry(a)
    st = reg.status()
    _print(st)
    return 0 if not st["audit_problems"] and all(v == "WEIGHTS_VERIFIED" for v in st["weights_check"].values()) else 2


def cmd_model_register(a) -> int:
    cfg, reg = _registry(a)
    _print(reg.register_candidate(a.run_json, a.operator))
    return 0


def cmd_model_compare(a) -> int:
    from . import model_promotion as mp
    cfg, reg = _registry(a)
    load = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731
    r = mp.build_comparison_report(reg, a.baseline, a.candidate, load(a.baseline_eval), load(a.candidate_eval), a.operator)
    _print(r)
    return 0 if r["status"] == mp.COMPLETED else 2


def cmd_model_gate(a) -> int:
    from . import model_promotion as mp
    cfg, reg = _registry(a)
    r = mp.evaluate_gate(reg, a.report, cfg, a.operator) if a.report else mp.production_readiness(reg, cfg)
    _print(r)
    return 0 if r["decision"] == "GATE_PASSED" else 2


def cmd_model_approve(a) -> int:
    from . import model_promotion as mp
    cfg, reg = _registry(a)
    _print(mp.record_approval(reg, a.gate, cfg, approver_name=a.approver_name, approver_role=a.approver_role,
                              approved_at=a.approved_at, evidence_reference=a.evidence_reference, decision=a.decision,
                              notes=a.notes, operator=a.operator))
    return 0


def cmd_model_activate(a) -> int:
    cfg, reg = _registry(a)
    _print(reg.activate(a.version, a.operator, a.approval))
    return 0


def cmd_model_rollback(a) -> int:
    cfg, reg = _registry(a)
    _print(reg.rollback(a.role, a.operator, a.reason))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m gan.cli", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("generators").set_defaults(fn=cmd_generators)
    g = sub.add_parser("generate")
    g.add_argument("--generator", required=True)
    g.add_argument("--class", dest="target_class", required=True)
    g.add_argument("--component", required=True)
    g.add_argument("--quantity", type=int, required=True)
    g.add_argument("--seed", type=int, required=True)
    g.add_argument("--development-only", action="store_true",
                   help="permit internal code pending approval; recorded as DEVELOPMENT_ONLY")
    g.add_argument("--images", default=None, help="folder of REAL source frames")
    g.add_argument("--field-conditions", action="store_true")
    g.add_argument("--max-attempts", type=int, default=None)
    g.set_defaults(fn=cmd_generate)
    for name, fn in (("status", cmd_status), ("inspect", cmd_inspect), ("cancel", cmd_cancel),
                     ("verify-determinism", cmd_verify)):
        p = sub.add_parser(name)
        p.add_argument("batch_id")
        p.set_defaults(fn=fn)
    for name, fn in (("quality-score", cmd_quality_score), ("quality-status", cmd_quality_status)):
        p = sub.add_parser(name)
        p.add_argument("batch_id")
        p.set_defaults(fn=fn)
    qs = sub.add_parser("quality-sample")
    qs.add_argument("batch_id")
    qs.add_argument("--size", type=int, required=True)
    qs.add_argument("--seed", type=int, required=True)
    qs.set_defaults(fn=cmd_quality_sample)
    qi = sub.add_parser("quality-import")
    qi.add_argument("batch_id")
    qi.add_argument("--file", required=True)
    qi.set_defaults(fn=cmd_quality_import)
    for name, fn in (("retrain-plan", cmd_retrain_plan), ("retrain-run", cmd_retrain_run)):
        r = sub.add_parser(name)
        r.add_argument("--mode", choices=["PRODUCTION", "POC_DEMO"], default="PRODUCTION")
        r.add_argument("--real-only", action="store_true", help="plan without synthetic images")
        r.set_defaults(fn=fn)
    ev = sub.add_parser("evaluate")
    ev.add_argument("--mode", choices=["PRODUCTION", "POC_DEMO"], default="PRODUCTION")
    ev.add_argument("--poc-file", default=None, help="POC_DEMO only: JSON list of {image_id, gts, preds}")
    ev.set_defaults(fn=cmd_evaluate)
    ec = sub.add_parser("evaluate-compare")
    ec.add_argument("--mode", choices=["PRODUCTION", "POC_DEMO"], default="PRODUCTION")
    ec.add_argument("--baseline", default=None, help="saved evaluate result JSON for the baseline (before) model")
    ec.add_argument("--candidate", default=None, help="saved evaluate result JSON for the candidate (after) model")
    ec.set_defaults(fn=cmd_evaluate_compare)
    mb = sub.add_parser("model-bootstrap")
    mb.add_argument("--operator", required=True)
    mb.set_defaults(fn=cmd_model_bootstrap)
    sub.add_parser("model-status").set_defaults(fn=cmd_model_status)
    mreg = sub.add_parser("model-register")
    mreg.add_argument("--run-json", required=True)
    mreg.add_argument("--operator", required=True)
    mreg.set_defaults(fn=cmd_model_register)
    mc = sub.add_parser("model-compare")
    for o in ("--baseline", "--candidate", "--baseline-eval", "--candidate-eval", "--operator"):
        mc.add_argument(o, required=True)
    mc.set_defaults(fn=cmd_model_compare)
    mg = sub.add_parser("model-gate")
    mg.add_argument("--report", default=None, help="comparison report; without it a READ-ONLY readiness check runs")
    mg.add_argument("--operator", default="read-only-check")
    mg.set_defaults(fn=cmd_model_gate)
    ma = sub.add_parser("model-approve")
    for o in ("--gate", "--approver-name", "--approver-role", "--approved-at", "--evidence-reference", "--operator"):
        ma.add_argument(o, required=True)
    ma.add_argument("--decision", required=True, choices=["APPROVE", "REJECT"])
    ma.add_argument("--notes", default="")
    ma.set_defaults(fn=cmd_model_approve)
    mact = sub.add_parser("model-activate")
    for o in ("--version", "--approval", "--operator"):
        mact.add_argument(o, required=True)
    mact.set_defaults(fn=cmd_model_activate)
    mrb = sub.add_parser("model-rollback")
    for o in ("--role", "--reason", "--operator"):
        mrb.add_argument(o, required=True)
    mrb.set_defaults(fn=cmd_model_rollback)
    sub.add_parser("legacy-inventory").set_defaults(fn=cmd_legacy)
    h = sub.add_parser("holdout-check")
    h.add_argument("--quarantine", action="store_true")
    h.set_defaults(fn=cmd_holdout)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except GanError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(1)
    except gc.ClassSourceError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        raise SystemExit(1)
    except ValueError as e:  # registry / promotion refusals (fail closed)
        from .model_promotion import PromotionError
        from .model_registry import RegistryError
        if isinstance(e, (RegistryError, PromotionError)):
            print(f"ERROR: {e}", file=sys.stderr)
            raise SystemExit(1)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
