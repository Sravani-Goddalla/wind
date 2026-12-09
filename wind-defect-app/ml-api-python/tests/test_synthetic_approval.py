"""Guard rails for SYNTHETIC, TEST-ONLY approval data. Hermetic: throw-away folders only; no model, no CycleGAN, no real approval.

Rules under test
  * synthetic approvals use exactly the reserved values and are visibly marked (status TEST_ONLY, synthetic/test_only flags, warning)
  * they exist only in test / temp folders: refused in the real guideline folder and the real crop-review audit log
  * they never make a verdict count, never verify a crop, never make anything training eligible, never enable domain export,
    never create trainA/trainB and never unlock CycleGAN training
  * genuine and synthetic approvals can never be mixed
"""
import json
import os
import shutil
import stat

import pytest

from conftest import sha_file
from gan.review import cli as review_cli
from gan.review import workflow as wf
from test_crop_review import build, env, frame_template, template  # noqa: F401  (shared fixtures/helpers)

VERSION = "BLADE_EROSION_REVIEW_V1"
REAL_GUIDE = os.path.join(wf.REAL_GUIDELINE_DIR, "blade_erosion_review_v1.md")
REAL_GUIDE_SHA = sha_file(REAL_GUIDE)
H, E = "healthy_blade_verified", "erosion_blade_verified"
SYN = dict(approver_name="SAMPLE APPROVER", approver_role="TEST DATA ONLY", approved_at="2026-01-01T00:00:00+00:00",
           evidence_reference="SYNTHETIC_TEST_APPROVAL_DO_NOT_USE", operator="Test Operator")
DOMAIN_DIRS = {"traina", "trainb", "testa", "testb"}


def temp_copy(tmp_path):
    d = tmp_path / "guidelines_TEST_ONLY"
    d.mkdir()
    shutil.copyfile(REAL_GUIDE, str(d / "blade_erosion_review_v1.md"))
    return str(d)


def decs(pkg, verdicts):
    return [{"crop_id": i["crop_id"], "verdict": v} for i, v in zip(pkg["items"], verdicts)]


def domain_dirs(root):
    return [d for d, _, _ in os.walk(root) if os.path.basename(d).lower() in DOMAIN_DIRS]


# ----------------------------------------------------------------- the reserved values
def test_reserved_synthetic_values_are_exactly_the_specified_ones():
    assert (wf.SYNTHETIC_APPROVER_NAME, wf.SYNTHETIC_APPROVER_ROLE, wf.SYNTHETIC_EVIDENCE_REF, wf.TEST_ONLY_STATUS) == (
        "SAMPLE APPROVER", "TEST DATA ONLY", "SYNTHETIC_TEST_APPROVAL_DO_NOT_USE", "TEST_ONLY")
    assert wf.TEST_ONLY_STATUS not in wf.VERIFYING_GUIDELINE_STATUSES and wf.VERIFYING_GUIDELINE_STATUSES == ("APPROVED_BY_PROJECT",)


def test_a_synthetic_approval_is_visibly_marked_everywhere(tmp_path):
    d = temp_copy(tmp_path)
    rec = wf.approve_guideline(VERSION, directory=d, test_only=True, **SYN)
    assert rec["approval_status"] == rec["approved_status"] == "TEST_ONLY" and rec["synthetic"] is True and rec["test_only"] is True
    assert rec["warning"] == wf.SYNTHETIC_WARNING and "NOT A REAL APPROVAL" in rec["warning"]
    text = open(os.path.join(d, "blade_erosion_review_v1.md"), encoding="utf-8").read()
    assert "guideline_status: TEST_ONLY" in text and "**guideline_status = TEST_ONLY**" in text and "APPROVED_BY_PROJECT" not in text.split("---")[1]
    info = wf.guideline_info(VERSION, d)
    assert info["status"] == "TEST_ONLY" and info["test_only"] is True and info["warning"] == wf.SYNTHETIC_WARNING
    assert sha_file(REAL_GUIDE) == REAL_GUIDE_SHA


@pytest.mark.parametrize("field,value", [("approver_name", "Jane Doe"), ("approver_role", "Engineer"), ("evidence_reference", "REF-1")])
def test_test_only_mode_requires_exactly_the_synthetic_values(tmp_path, field, value):
    d = temp_copy(tmp_path)
    with pytest.raises(wf.CropReviewError, match="must use exactly"):
        wf.approve_guideline(VERSION, directory=d, test_only=True, **dict(SYN, **{field: value}))
    assert wf.guideline_info(VERSION, d)["status"] == "PROJECT_REVIEW_REQUIRED"


@pytest.mark.parametrize("field,value", [("approver_name", "SAMPLE APPROVER"), ("approver_role", "TEST DATA ONLY"),
                                         ("evidence_reference", "SYNTHETIC_TEST_APPROVAL_DO_NOT_USE"), ("evidence_reference", "ref-synthetic-1"),
                                         ("approver_role", "test data only"), ("evidence_reference", "X_DO_NOT_USE")])
def test_a_genuine_approval_refuses_every_synthetic_marker(tmp_path, field, value):
    d = temp_copy(tmp_path)
    genuine = dict(approver_name="Jane Doe", approver_role="Engineer", approved_at="2026-01-01T00:00:00+00:00", evidence_reference="REF-1",
                   operator="Test Operator")
    genuine[field] = value
    with pytest.raises(wf.CropReviewError, match="reserved for SYNTHETIC"):
        wf.approve_guideline(VERSION, directory=d, **genuine)
    assert wf.guideline_info(VERSION, d)["status"] == "PROJECT_REVIEW_REQUIRED" and not os.path.exists(wf.approval_record_path(VERSION, d))


# ----------------------------------------------------------------- exists only in test / temp folders
def test_a_synthetic_approval_is_refused_in_the_real_guideline_folder():
    had = {s: os.path.isdir(os.path.join(wf.REAL_GUIDELINE_DIR, s)) for s in ("approvals", "history")}
    with pytest.raises(wf.CropReviewError, match="never to the real guideline folder"):
        wf.approve_guideline(VERSION, directory=wf.REAL_GUIDELINE_DIR, test_only=True, **SYN)
    assert sha_file(REAL_GUIDE) == REAL_GUIDE_SHA
    assert {s: os.path.isdir(os.path.join(wf.REAL_GUIDELINE_DIR, s)) for s in ("approvals", "history")} == had  # nothing created


def test_a_synthetic_approval_never_enters_the_real_audit_log(tmp_path):
    d = temp_copy(tmp_path)
    real_log = wf.audit_path(wf.REAL_REVIEW_ROOT)
    before = sha_file(real_log) if os.path.isfile(real_log) else None
    with pytest.raises(wf.CropReviewError, match="never enters the real crop-review audit log"):
        wf.approve_guideline(VERSION, directory=d, root=wf.REAL_REVIEW_ROOT, test_only=True, **SYN)
    assert (sha_file(real_log) if os.path.isfile(real_log) else None) == before
    assert wf.guideline_info(VERSION, d)["status"] == "PROJECT_REVIEW_REQUIRED"  # refused before anything was written


def test_a_test_only_status_is_never_honoured_in_the_real_folder(tmp_path, monkeypatch):
    d = temp_copy(tmp_path)
    wf.approve_guideline(VERSION, directory=d, test_only=True, **SYN)
    assert wf.guideline_info(VERSION, d)["status"] == "TEST_ONLY"
    monkeypatch.setattr(wf, "REAL_GUIDELINE_DIR", d)  # pretend this folder were the real one
    assert wf.guideline_info(VERSION, d)["status"] == "APPROVAL_UNVERIFIED"


def test_genuine_and_synthetic_approvals_can_never_be_mixed(tmp_path):
    d = temp_copy(tmp_path)
    wf.approve_guideline(VERSION, directory=d, test_only=True, **SYN)
    gp, rp = os.path.join(d, "blade_erosion_review_v1.md"), wf.approval_record_path(VERSION, d)
    for p in (gp, rp):
        os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
    text = open(gp, encoding="utf-8").read().replace("TEST_ONLY", "APPROVED_BY_PROJECT")  # pretend the file were genuinely approved
    open(gp, "w", encoding="utf-8", newline="\n").write(text)
    rec = json.load(open(rp, encoding="utf-8"))
    rec.update({"approval_status": "APPROVED_BY_PROJECT", "approved_status": "APPROVED_BY_PROJECT", "test_only": False, "synthetic": False,
                "guideline_sha256": sha_file(gp)})
    rec.pop("warning", None)
    rec["record_sha256"] = wf._record_digest(rec)  # a well-formed record whose approver values are still the synthetic ones
    json.dump(rec, open(rp, "w", encoding="utf-8"))
    assert wf.load_approval_record(VERSION, d) is not None
    assert wf.guideline_info(VERSION, d)["status"] == "APPROVAL_UNVERIFIED"  # synthetic values can never yield APPROVED_BY_PROJECT


# ----------------------------------------------------------------- never verifies, never eligible, never exports
def test_a_synthetic_approval_never_verifies_a_crop_or_makes_it_eligible(env):
    assert wf.guideline_info("G-1.0")["status"] == "TEST_ONLY"  # the shared fixture's synthetic guideline
    m, pkg = build(env, size=4)
    for who in ("Alice Reviewer", "Bob Reviewer"):
        wf.record_verdicts(env.root, pkg["package_id"], who, "G-1.0", decs(pkg, [H, E, H, E]))
    st = wf.domain_status(env.root, m["set_id"])
    assert st["verified_healthy_blade"] == 0 and st["verified_erosion_blade"] == 0 and not st["any_domain_verified"]
    assert st["eligible_trainA_healthy"] == 0 and st["eligible_trainB_erosion"] == 0 and st["counts"]["agreed"] == 0
    assert st["verdict_events_under_test_only_guideline"] == 8 and st["verdict_events_under_unapproved_guideline"] == 8
    with pytest.raises(wf.NotVerified):
        wf.verified_domain_selection(env.root, m["set_id"])
    assert review_cli.main(["--out-root", env.root, "export-domains"]) == 4  # export stays blocked
    assert domain_dirs(env.root) == []


def test_a_synthetic_approval_cannot_settle_an_adjudication(env):
    m, pkg = build(env, size=2)
    wf.record_verdicts(env.root, pkg["package_id"], "Alice Reviewer", "G-1.0", decs(pkg, [H, H]))
    wf.record_verdicts(env.root, pkg["package_id"], "Bob Reviewer", "G-1.0", decs(pkg, [E, H]))
    cid = pkg["items"][0]["crop_id"]
    res = wf.open_adjudication_case(env.root, m["set_id"], cid, "Alice Reviewer", "Bob Reviewer", "Test Operator")
    wf.record_verdicts(env.root, res["package"]["package_id"], "Dr Carol Expert", "G-1.0",
                       [{"crop_id": cid, "verdict": E, "notes": "visible coating loss on the surface"}])
    st = wf.domain_status(env.root, m["set_id"])
    assert st["counts"]["adjudicated"] == 0 and not st["any_domain_verified"] and st["eligible_trainB_erosion"] == 0


def test_the_explicit_test_switch_is_off_by_default():
    assert wf.counts_toward_verification({"guideline_is_draft": False, "guideline_status": "TEST_ONLY", "guideline_sha256": "a" * 64}) is False


def test_the_explicit_test_switch_is_undone_after_each_test(count_test_only_approvals):
    assert wf.counts_toward_verification({"guideline_is_draft": False, "guideline_status": "TEST_ONLY", "guideline_sha256": "a" * 64}) is True


def test_and_it_really_is_undone():
    assert wf.VERIFYING_GUIDELINE_STATUSES == ("APPROVED_BY_PROJECT",)


# ----------------------------------------------------------------- the real workspace refuses synthetic data even if it got there
def test_verdicts_under_a_test_only_guideline_are_refused_in_the_real_workspace(env, monkeypatch):
    m, pkg = build(env, size=1)
    monkeypatch.setattr(wf, "REAL_REVIEW_ROOT", env.root)  # pretend this throw-away workspace were the real one
    n = len(wf.audit_log(env.root).events())
    with pytest.raises(wf.CropReviewError, match="never recorded in the real crop-review audit log"):
        wf.record_verdicts(env.root, pkg["package_id"], "Alice Reviewer", "G-1.0", decs(pkg, [H]))
    assert len(wf.audit_log(env.root).events()) == n


def test_the_audit_check_flags_synthetic_data_found_in_the_real_log(env, monkeypatch):
    m, pkg = build(env, size=1)
    log = wf.audit_log(env.root)
    log.append({"type": "guideline_approved", "timestamp": "2026-01-01T00:00:00+00:00", "actor": "operator", "operator": "Test Operator",
                "guideline_version": "G-1.0", "approver_name": "SAMPLE APPROVER", "approver_role": "TEST DATA ONLY",
                "evidence_reference": "SYNTHETIC_TEST_APPROVAL_DO_NOT_USE", "test_only": True,
                "approval_record_file_sha256": sha_file(wf.approval_record_path("G-1.0"))})
    log.append({"type": "crop_review", "timestamp": "2026-01-01T00:00:00+00:00", "reviewer": "Alice Reviewer", "crop_id": pkg["items"][0]["crop_id"],
                "verdict": H, "guideline_version": "G-1.0", "guideline_status": "TEST_ONLY", "guideline_sha256": "a" * 64})
    assert wf.verify_audit(env.root)["ok"]  # in a throw-away workspace this is legitimate test data
    monkeypatch.setattr(wf, "REAL_REVIEW_ROOT", env.root)
    problems = " | ".join(wf.verify_audit(env.root)["problems"])
    assert "SYNTHETIC test-only approval found in the real" in problems and "verdict under a SYNTHETIC test-only guideline" in problems


# ----------------------------------------------------------------- CycleGAN stays locked
def test_cyclegan_training_is_not_unlocked_by_any_review_state():
    from gan.poc import cyclegan_poc as poc
    assert poc.main(["train-smoke"]) == 4 and poc.main(["translate"]) == 4  # still STAGE_NOT_APPROVED
    poc_dir = os.path.dirname(poc.__file__)
    for name in os.listdir(poc_dir):
        if name.endswith(".py"):
            src = open(os.path.join(poc_dir, name), encoding="utf-8").read()
            assert "gan.review" not in src and "from ..review" not in src and "verified_domain_selection" not in src, name


# ----------------------------------------------------------------- the real workspace and real guideline contain no synthetic data
def test_the_real_workspace_contains_no_synthetic_approval_data():
    assert sha_file(REAL_GUIDE) == REAL_GUIDE_SHA
    info = wf.guideline_info(VERSION, wf.REAL_GUIDELINE_DIR)
    assert info["status"] in ("PROJECT_REVIEW_REQUIRED", "APPROVED_BY_PROJECT") and info["status"] != "TEST_ONLY"
    if info["status"] == "APPROVED_BY_PROJECT":  # only ever through a genuine, non-synthetic record
        assert not wf.is_synthetic_approval_record(info["approval"])
    real_approvals = os.path.join(wf.REAL_GUIDELINE_DIR, "approvals")
    for name in (os.listdir(real_approvals) if os.path.isdir(real_approvals) else []):
        assert not wf.is_synthetic_approval_record(json.load(open(os.path.join(real_approvals, name), encoding="utf-8"))), name
    if not os.path.isfile(wf.audit_path(wf.REAL_REVIEW_ROOT)):
        pytest.skip("no real crop-review audit log present")
    for ev in wf.audit_log(wf.REAL_REVIEW_ROOT).events():
        assert not ev.get("test_only") and ev.get("guideline_status") != "TEST_ONLY", ev["seq"]
        assert not wf.is_synthetic_approval_value(ev.get("approver_name"), ev.get("approver_role"), ev.get("evidence_reference")), ev["seq"]
    assert wf.verify_audit(wf.REAL_REVIEW_ROOT)["ok"]
