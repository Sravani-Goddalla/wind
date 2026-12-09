"""US-GAN-08 comparison report, precision-first gate, DS-lead approval and the full POC_DEMO workflow.
FAKE predictions and TEST_ONLY fixtures only; no model is trained or run; the real production registry is only read."""
import json
import os

import pytest

import gan_curation as gc
from conftest import NAMES, sha_file
from gan import model_promotion as mp
from gan import model_registry as mr
from gan import synthetic_registry as sr
from gan import yolo_eval as ye
from model_fixtures import bootstrapped_registry, fake_run
from test_yolo_eval import _holdout, gt, pr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = [0.1, 0.1, 0.3, 0.3]


def poc_images(n_fp, n_tp=2):
    imgs = []
    for i in range(3):
        preds = [pr(2, 0.9)] if i < n_tp else []
        preds += [pr(0, 0.4 + 0.01 * k, [0.6 + 0.01 * k, 0.6, 0.7 + 0.01 * k, 0.7]) for k in range(n_fp if i == 0 else 0)]
        imgs.append({"image_id": f"i{i}", "gts": [gt(2)], "preds": preds, "quality_flags": ["blurry"] if i == 0 else []})
    return imgs


def poc_eval(env, vid, sha, n_fp, n_tp=2):
    return ye.evaluate(ye.POC_DEMO, env.cfg, NAMES, poc_images=poc_images(n_fp, n_tp), model_version=vid, model_weights_sha256=sha)


@pytest.fixture
def poc(gan_env, tmp_path):
    reg, a, c = bootstrapped_registry(tmp_path / "poc", mode=mr.POC_DEMO)
    p, sha = fake_run(tmp_path / "runs" / "yr_poc", run_mode="POC_DEMO")
    vid = reg.register_candidate(p, "Test Operator")["version_id"]
    base = reg.active()["active"]["anomaly"]
    gan_env.cfg["promotion"] = {"TEST_ONLY": True, "recall_tolerance": 0.05,
                                "acceptance_targets": {"TEST_ONLY": True, "overall": {"precision_min": 0.5}},
                                "approver_role": "DATA_SCIENCE_LEAD"}
    return gan_env, reg, base, vid, sha


def report(env, reg, base, vid, sha, base_fp=3, cand_fp=1, cand_tp=2):
    return mp.build_comparison_report(reg, base, vid, poc_eval(env, base, reg.get(base)["weights_sha256"], base_fp),
                                      poc_eval(env, vid, sha, cand_fp, cand_tp), "Test Operator")


SYN = dict(approver_name="SAMPLE APPROVER", approver_role="DATA_SCIENCE_LEAD", approved_at="2026-01-01T00:00:00+00:00",
           evidence_reference="SYNTHETIC_TEST_APPROVAL_DO_NOT_USE", decision="APPROVE", operator="Test Operator")


# ------------------------------------------------------------------ comparison report
def test_comparison_report_is_precision_first_and_write_once(poc):
    env, reg, base, vid, sha = poc
    r = report(env, reg, base, vid, sha)
    assert r["status"] == "COMPLETED" and r["label"] == "POC_DEMO_NOT_PRODUCTION" and r["headline"] == "overall_precision"
    assert r["section_order"][0] == "precision" and r["overall"]["precision"]["delta"] > 0
    for k in ("precision", "recall", "ap50", "mean_confidence"):
        assert set(r["per_class"]["erosion"][k]) == {"baseline", "candidate", "delta"}
    assert r["baseline"]["weights_sha256"] == reg.get(base)["weights_sha256"] and r["candidate"]["weights_sha256"] == sha
    assert reg.get(vid)["status"] == "COMPARED" and not os.access(r["path"], os.W_OK)
    with pytest.raises(FileExistsError):
        mr.write_once(r["path"], {"x": 1})


def test_comparison_blocks_on_hash_mismatch_or_other_dataset(poc):
    env, reg, base, vid, sha = poc
    bad = mp.build_comparison_report(reg, base, vid, poc_eval(env, base, "0" * 64, 2), poc_eval(env, vid, sha, 1), "op")
    assert bad["status"] == "BLOCKED" and "MODEL_HASH_MISMATCH" in bad["reasons"]
    other = poc_eval(env, vid, sha, 1)
    other["poc_dataset_sha256"] = "f" * 64
    bad = mp.build_comparison_report(reg, base, vid, poc_eval(env, base, reg.get(base)["weights_sha256"], 2), other, "op")
    assert bad["reasons"] == ["HOLDOUT_MISMATCH"] and reg.get(vid)["status"] == "REGISTERED"


def _prod_report(gan_env, tmp_path):
    os.makedirs(tmp_path, exist_ok=True)
    reg, a, c = bootstrapped_registry(tmp_path / "prod")
    p, sha = fake_run(tmp_path / "runs" / "yr_prod")
    vid = reg.register_candidate(p, "op")["version_id"]
    base = reg.active()["active"]["anomaly"]
    bsha = reg.get(base)["weights_sha256"]
    # no hold-out: both evaluations are BLOCKED -> the report is BLOCKED
    e1 = ye.evaluate(ye.PRODUCTION, gan_env.cfg, NAMES, predictor=lambda q: [], model_version=base, model_weights_sha256=bsha)
    r = mp.build_comparison_report(reg, base, vid, e1, e1, "op")
    assert r["status"] == "BLOCKED" and "HOLDOUT_NOT_AVAILABLE" in r["reasons"]
    # POC results can never be a production comparison
    pe = ye.evaluate(ye.POC_DEMO, gan_env.cfg, NAMES, poc_images=poc_images(1), model_version=vid, model_weights_sha256=sha)
    assert "NOT_A_PRODUCTION_RESULT" in mp.build_comparison_report(reg, base, vid, pe, pe, "op")["reasons"]
    # a verified hold-out (TEST FIXTURE) with fake predictors: COMPLETED, and a different hold-out hash blocks
    _holdout(gan_env, tmp_path)
    rg = sr.build_registry(synthetic_root=gan_env.root, poc_root=str(tmp_path / "nopoc"))
    eb = ye.evaluate(ye.PRODUCTION, gan_env.cfg, NAMES, registry=rg, predictor=lambda q: [pr(2, 0.9, B), pr(0, 0.5, [0.6, 0.6, 0.7, 0.7])],
                     model_version=base, model_weights_sha256=bsha)
    ec = ye.evaluate(ye.PRODUCTION, gan_env.cfg, NAMES, registry=rg, predictor=lambda q: [pr(2, 0.9, B)],
                     model_version=vid, model_weights_sha256=sha)
    ok = mp.build_comparison_report(reg, base, vid, eb, ec, "op")
    assert ok["status"] == "COMPLETED" and ok["holdout"]["evaluated_on"] == "REAL_HOLDOUT" and ok["label"] is None
    assert ok["overall"]["precision"]["baseline"] == pytest.approx(0.5) and ok["overall"]["precision"]["candidate"] == 1.0
    mism = mp.build_comparison_report(reg, base, vid, eb, dict(ec, holdout_manifest_sha256="0" * 64), "op")
    assert "HOLDOUT_MISMATCH" in mism["reasons"]
    return reg, ok


def test_production_comparison_requires_the_same_verified_real_holdout(gan_env, tmp_path):
    reg, ok = _prod_report(gan_env, tmp_path)
    assert ok["status"] == "COMPLETED"


# ------------------------------------------------------------------ gate
def test_production_gate_blocks_without_tolerance_targets_and_rejects_poc_reports(gan_env, tmp_path, poc):
    env, preg, base, vid, sha = poc
    poc_rep = report(env, preg, base, vid, sha)
    reg, ok = _prod_report(gan_env, tmp_path / "p2")
    env.cfg["promotion"] = {"recall_tolerance": None, "acceptance_targets": {}, "approver_role": "DATA_SCIENCE_LEAD"}
    g = mp.evaluate_gate(reg, ok["path"], env.cfg, "op")
    assert g["decision"] == "GATE_BLOCKED"
    assert {"RECALL_TOLERANCE_NOT_CONFIGURED", "ACCEPTANCE_TARGETS_NOT_CONFIGURED"} <= set(g["blocked_reasons"])
    g = mp.evaluate_gate(reg, poc_rep["path"], env.cfg, "op")
    assert "POC_REPORT_IN_PRODUCTION" in g["blocked_reasons"] and g["decision"] == "GATE_BLOCKED"
    env.cfg["promotion"] = {"TEST_ONLY": True, "recall_tolerance": 0.1, "acceptance_targets": {"overall": {"precision_min": 0.5}}}
    assert "TEST_ONLY_SETTINGS_IN_PRODUCTION" in mp.evaluate_gate(reg, ok["path"], env.cfg, "op")["blocked_reasons"]


@pytest.mark.parametrize("base_fp,cand_fp,cand_tp,tol,targets,decision,reason", [
    (3, 1, 2, 0.05, {"overall": {"precision_min": 0.5}}, "GATE_PASSED", None),
    (1, 1, 2, 0.05, {"overall": {"precision_min": 0.1}}, "GATE_FAILED", "PRECISION_NOT_IMPROVED"),
    (3, 0, 1, 0.30, {"overall": {"precision_min": 0.1}}, "GATE_FAILED", "RECALL_DROP_EXCEEDS_TOLERANCE"),
    (3, 0, 1, 1 / 3, {"overall": {"precision_min": 0.1}}, "GATE_PASSED", None),
    (3, 1, 2, 0.05, {"overall": {"precision_min": 0.95}}, "GATE_FAILED", "ACCEPTANCE_TARGET_NOT_MET"),
    (3, 1, 2, 0.05, {"per_class": {"erosion": {"recall_min": 0.9}}}, "GATE_FAILED", "ACCEPTANCE_TARGET_NOT_MET"),
    (3, 1, 2, 0.05, {"overall": {"f1_min": 0.5}}, "GATE_BLOCKED", "ACCEPTANCE_TARGETS_INVALID"),
])
def test_gate_rules(poc, base_fp, cand_fp, cand_tp, tol, targets, decision, reason):
    env, reg, base, vid, sha = poc
    env.cfg["promotion"].update(recall_tolerance=tol, acceptance_targets=dict(targets, TEST_ONLY=True))
    g = mp.evaluate_gate(reg, report(env, reg, base, vid, sha, base_fp, cand_fp, cand_tp)["path"], env.cfg, "op")
    assert g["decision"] == decision and g["label"] == "POC_DEMO_NOT_PRODUCTION"
    if reason:
        assert reason in g["blocked_reasons"] + g["failed_reasons"]
    assert reg.get(vid)["status"] == decision


def test_gate_result_is_tamper_evident(poc):
    env, reg, base, vid, sha = poc
    g = mp.evaluate_gate(reg, report(env, reg, base, vid, sha)["path"], env.cfg, "op")
    os.chmod(g["path"], 0o666)
    doc = json.load(open(g["path"]))
    doc["decision"] = "GATE_PASSED" if doc["decision"] != "GATE_PASSED" else "GATE_FAILED"
    json.dump(doc, open(g["path"], "w"))
    with pytest.raises(mr.RegistryError, match="tampered"):
        mp.record_approval(reg, g["path"], env.cfg, **SYN)


# ------------------------------------------------------------------ approval
def _passed_gate(poc):
    env, reg, base, vid, sha = poc
    g = mp.evaluate_gate(reg, report(env, reg, base, vid, sha)["path"], env.cfg, "op")
    assert g["decision"] == "GATE_PASSED"
    return g


@pytest.mark.parametrize("over,match", [
    ({"approver_name": "model"}, "named"), ({"approver_name": ""}, "named"), ({"approver_role": "ML_ENGINEER"}, "role"),
    ({"approved_at": "2026-01-01T00:00:00"}, "timezone"), ({"evidence_reference": ""}, "evidence"),
    ({"decision": "MAYBE"}, "APPROVE or REJECT"), ({"operator": "SAMPLE APPROVER"}, "operator"),
    ({"approver_name": "Jane Lead", "evidence_reference": "TICKET-1"}, "synthetic TEST_ONLY values"),
])
def test_poc_approval_contract(poc, over, match):
    g = _passed_gate(poc)
    with pytest.raises(mp.PromotionError, match=match):
        mp.record_approval(poc[1], g["path"], poc[0].cfg, **dict(SYN, **over))


def test_production_never_accepts_synthetic_approval_or_ungated_candidates(gan_env, tmp_path):
    reg, ok = _prod_report(gan_env, tmp_path / "p3")
    gan_env.cfg["promotion"] = {"recall_tolerance": 0.05, "acceptance_targets": {"overall": {"precision_min": 0.5}},
                                "approver_role": "DATA_SCIENCE_LEAD"}  # THROW-AWAY values in a tmp config only
    g = mp.evaluate_gate(reg, ok["path"], gan_env.cfg, "op")
    assert g["decision"] == "GATE_PASSED" and g["label"] is None
    with pytest.raises(mp.PromotionError, match="never production approval evidence"):
        mp.record_approval(reg, g["path"], gan_env.cfg, **SYN)
    gan_env.cfg["promotion"]["acceptance_targets"] = {}
    blocked = mp.evaluate_gate(reg, ok["path"], gan_env.cfg, "op")
    with pytest.raises(mp.PromotionError, match="only a GATE_PASSED"):
        mp.record_approval(reg, blocked["path"], gan_env.cfg, **dict(SYN, approver_name="Jane Lead", evidence_reference="T-1"))


def test_reject_decision_closes_the_candidate(poc):
    g = _passed_gate(poc)
    rec = mp.record_approval(poc[1], g["path"], poc[0].cfg, **dict(SYN, decision="REJECT"))
    assert rec["decision"] == "REJECT" and poc[1].get(poc[3])["status"] == "REJECTED"
    with pytest.raises(mr.RegistryError, match="only an APPROVED"):
        poc[1].activate(poc[3], "op", rec["path"])


# ------------------------------------------------------------------ full POC workflow
def test_full_poc_workflow_never_touches_production(poc):
    env, reg, base, vid, sha = poc
    prod_active = os.path.join(mr.default_registry_dir(), "active.json")
    before = sha_file(prod_active) if os.path.isfile(prod_active) else None
    r = report(env, reg, base, vid, sha)
    g = mp.evaluate_gate(reg, r["path"], env.cfg, "Test Operator")
    appr = mp.record_approval(reg, g["path"], env.cfg, **SYN)
    act = reg.activate(vid, "Test Operator", appr["path"])
    assert act["label"] == "POC_DEMO_NOT_PRODUCTION" and reg.active()["active"]["anomaly"] == vid
    rb = reg.rollback("anomaly", "Test Operator", "POC demo rollback")
    assert rb["active"] == base and rb["label"] == "POC_DEMO_NOT_PRODUCTION" and reg.verify_audit() == []
    assert [x["label"] for x in (r, g, appr)] == ["POC_DEMO_NOT_PRODUCTION"] * 3 and appr["test_only"] is True
    assert (sha_file(prod_active) if os.path.isfile(prod_active) else None) == before


def test_real_production_gate_is_blocked_read_only():
    cfg = gc.load_config(os.path.join(HERE, "gan_curation_config.json"))
    root = mr.default_registry_dir(cfg)
    if not os.path.isdir(root):
        pytest.skip("production registry not bootstrapped in this checkout")
    before = {f: sha_file(os.path.join(root, f)) for f in os.listdir(root) if os.path.isfile(os.path.join(root, f))}
    r = mp.production_readiness(mr.ModelRegistry.production(cfg), cfg)
    assert r["decision"] == "GATE_BLOCKED"
    assert {"NO_PRODUCTION_CANDIDATE", "HOLDOUT_NOT_AVAILABLE", "NO_COMPARISON_REPORT", "RECALL_TOLERANCE_NOT_CONFIGURED",
            "ACCEPTANCE_TARGETS_NOT_CONFIGURED", "DS_LEAD_APPROVAL_MISSING"} == set(r["reasons"])
    assert before == {f: sha_file(os.path.join(root, f)) for f in os.listdir(root) if os.path.isfile(os.path.join(root, f))}
    assert cfg["promotion"]["recall_tolerance"] is None and cfg["promotion"]["acceptance_targets"] == {}
