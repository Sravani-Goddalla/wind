"""Guideline approval provenance, fail-closed verification, ratification assessment and adjudication. Hermetic; no model, no CycleGAN.

Every test works on a COPY of the guideline in a throw-away folder (conftest redirects GUIDELINE_DIR). The real guideline file and its
approval state are never modified here; test_the_real_guideline_file_is_untouched asserts that."""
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
GUIDE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gan", "review", "guidelines", "blade_erosion_review_v1.md")
REAL_SHA_AT_IMPORT = sha_file(GUIDE)
H, E, O, U, N = ("healthy_blade_verified", "erosion_blade_verified", "other_defect", "uncertain_unusable", "not_blade")
# SYNTHETIC, TEST-ONLY approval values (the reserved fixture values). They exist only in throw-away test folders.
APPROVAL = dict(approver_name="SAMPLE APPROVER", approver_role="TEST DATA ONLY", approved_at="2026-11-01T10:30:00+05:30",
                evidence_reference="SYNTHETIC_TEST_APPROVAL_DO_NOT_USE", operator="Test Operator")


def decs(pkg, verdicts, note=""):
    return [{"crop_id": i["crop_id"], "verdict": v, "notes": note or ("n o t e" if v in (O, U) else "")} for i, v in zip(pkg["items"], verdicts)]


def approve(**kw):
    args = dict(APPROVAL)
    args.update(kw)
    return wf.approve_guideline(VERSION, test_only=True, **args)  # always a SYNTHETIC test-only approval


def guide_path():
    return wf.guideline_info(VERSION)["path"]


def test_the_real_guideline_file_is_untouched():
    assert sha_file(GUIDE) == REAL_SHA_AT_IMPORT
    assert wf.GUIDELINE_DIR != os.path.dirname(GUIDE)  # the autouse fixture redirected the working folder to a copy
    real_approvals = os.path.join(os.path.dirname(GUIDE), "approvals")
    for name in (os.listdir(real_approvals) if os.path.isdir(real_approvals) else []):  # a genuine approval may exist one day; a synthetic one never
        assert not wf.is_synthetic_approval_record(json.load(open(os.path.join(real_approvals, name), encoding="utf-8"))), name


# ----------------------------------------------------------------- approval provenance
def test_approval_changes_only_the_status_and_records_who_approved(env):
    before_text = open(guide_path(), encoding="utf-8").read()
    old_sha = sha_file(guide_path())
    rec = approve(pilot_ratification_permitted=False)
    after_text = open(guide_path(), encoding="utf-8").read()
    assert wf.substantive_lines(before_text) == wf.substantive_lines(after_text)  # only status markers differ
    changed = [l for l in after_text.splitlines() if l not in before_text.splitlines()]
    assert sorted(changed) == sorted(["guideline_status: TEST_ONLY", "**guideline_status = TEST_ONLY**"])  # visibly synthetic
    assert rec["guideline_sha256"] == sha_file(guide_path()) != old_sha and rec["previous_guideline_sha256"] == old_sha
    for k, v in (("approver_name", "SAMPLE APPROVER"), ("approver_role", "TEST DATA ONLY"), ("approved_at", "2026-11-01T10:30:00+05:30"),
                 ("evidence_reference", "SYNTHETIC_TEST_APPROVAL_DO_NOT_USE"), ("operator", "Test Operator"), ("guideline_version", VERSION),
                 ("previous_status", "PROJECT_REVIEW_REQUIRED"), ("approved_status", "TEST_ONLY"), ("approval_status", "TEST_ONLY"),
                 ("synthetic", True), ("test_only", True), ("warning", wf.SYNTHETIC_WARNING), ("historical_verdict_events_modified", False),
                 ("pilot_ratification_permitted", False), ("domain_expert_reviewed", False)):
        assert rec[k] == v, k
    assert rec["recorded_at"] and rec["record_sha256"]
    path = wf.approval_record_path(VERSION)
    assert not os.access(path, os.W_OK) and json.load(open(path))["record_sha256"] == rec["record_sha256"]
    hist = os.path.join(wf.GUIDELINE_DIR, rec["history_copy"])
    assert sha_file(hist) == old_sha and not os.access(hist, os.W_OK)  # the exact pre-approval text is kept
    info = wf.guideline_info(VERSION)
    assert info["status"] == "TEST_ONLY" and info["test_only"] is True and info["approval"]["approver_name"] == "SAMPLE APPROVER"
    assert sha_file(GUIDE) == REAL_SHA_AT_IMPORT


def test_domain_expert_flag_is_only_set_when_the_evidence_says_so(env):
    approve(domain_expert_reviewed=True)
    assert "domain_expert_reviewed: true" in open(guide_path(), encoding="utf-8").read()
    assert wf.guideline_info(VERSION)["approval"]["domain_expert_reviewed"] is True


@pytest.mark.parametrize("kw,msg", [
    ({"approver_name": "  "}, "approver name"), ({"approver_role": ""}, "approver role"), ({"evidence_reference": " "}, "evidence reference"),
    ({"approved_at": "2026-11-15 10:30"}, "time zone"), ({"approved_at": "not a date"}, "ISO-8601"),
    ({"approved_at": "2999-01-01T00:00:00+00:00"}, "future"), ({"operator": "model"}, "human reviewer name")])
def test_approval_refuses_missing_or_invalid_provenance_and_changes_nothing(env, kw, msg):
    before = sha_file(guide_path())
    with pytest.raises(wf.CropReviewError, match=msg):
        approve(**kw)
    assert sha_file(guide_path()) == before and not os.path.exists(wf.approval_record_path(VERSION))
    assert wf.guideline_info(VERSION)["status"] == "PROJECT_REVIEW_REQUIRED"


def test_a_guideline_cannot_be_approved_twice_or_unregistered_ones_approved(env):
    approve()
    with pytest.raises(wf.CropReviewError, match="only PROJECT_REVIEW_REQUIRED"):
        approve()
    with pytest.raises(wf.CropReviewError, match="no guideline file"):
        wf.approve_guideline("NO_SUCH", **APPROVAL)


def test_a_hand_edited_status_without_an_approval_record_is_not_approved(env):
    p = guide_path()
    os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
    text = open(p, encoding="utf-8").read()  # read first: opening for write truncates the file
    open(p, "w", encoding="utf-8", newline="\n").write(text.replace("guideline_status: PROJECT_REVIEW_REQUIRED", "guideline_status: APPROVED_BY_PROJECT"))
    info = wf.guideline_info(VERSION)
    assert info is not None, "the edited file must still declare the version"
    assert info["status"] == "APPROVAL_UNVERIFIED" and info["declared_status"] == "APPROVED_BY_PROJECT"
    m, pkg = build(env, size=2)
    evs = wf.record_verdicts(env.root, pkg["package_id"], "Alice", VERSION, decs(pkg, [H, E]))
    evs += wf.record_verdicts(env.root, pkg["package_id"], "Bob", VERSION, decs(pkg, [H, E]))
    assert {e["guideline_status"] for e in evs} == {"APPROVAL_UNVERIFIED"} and not any(wf.counts_toward_verification(e) for e in evs)
    assert not wf.domain_status(env.root, m["set_id"])["any_domain_verified"]


def test_editing_the_guideline_after_approval_or_tampering_with_the_record_withdraws_approval(env):
    approve()
    p = guide_path()
    os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
    original = open(p, encoding="utf-8").read()
    open(p, "w", encoding="utf-8", newline="\n").write(original + "\nan extra rule added after approval\n")
    assert wf.guideline_info(VERSION)["status"] == "APPROVAL_UNVERIFIED"
    open(p, "w", encoding="utf-8", newline="\n").write(original)
    assert wf.guideline_info(VERSION)["status"] == "TEST_ONLY"  # restoring the exact approved text restores the (test-only) approval
    rp = wf.approval_record_path(VERSION)
    os.chmod(rp, stat.S_IWRITE | stat.S_IREAD)
    body = json.load(open(rp))
    body["approver_name"] = "Someone Else"
    json.dump(body, open(rp, "w"))
    assert wf.guideline_info(VERSION)["status"] == "APPROVAL_UNVERIFIED" and wf.load_approval_record(VERSION) is None


def test_approval_is_anchored_in_the_audit_chain_and_leaves_historical_events_untouched(env):
    m, pkg = build(env, size=2)
    wf.record_verdicts(env.root, pkg["package_id"], "Alice", VERSION, decs(pkg, [H, E]))
    wf.record_verdicts(env.root, pkg["package_id"], "Bob", VERSION, decs(pkg, [H, E]))
    before = [e for e in wf.audit_log(env.root).events() if e["type"] == "crop_review"]
    rec = approve(root=env.root)
    after = wf.audit_log(env.root).events()
    assert after[:len(before) + 1][1:] == before or [e for e in after if e["type"] == "crop_review"] == before  # verdict events byte-identical
    ev = [e for e in after if e["type"] == "guideline_approved"]
    assert len(ev) == 1 and ev[0]["guideline_sha256"] == rec["guideline_sha256"] and ev[0]["approver_name"] == "SAMPLE APPROVER"
    assert ev[0]["approval_record_file_sha256"] == sha_file(wf.approval_record_path(VERSION)) and ev[0]["operator"] == "Test Operator"
    assert ev[0]["test_only"] is True and ev[0]["approval_status"] == "TEST_ONLY" and ev[0]["warning"] == wf.SYNTHETIC_WARNING
    assert wf.verify_audit(env.root)["ok"] and wf.verify_audit(env.root)["approval_events"] == 1
    # the pilot events keep the status they were recorded under and still do not count
    assert {e["guideline_status"] for e in before} == {"PROJECT_REVIEW_REQUIRED"}
    st = wf.domain_status(env.root, m["set_id"])
    assert not st["any_domain_verified"] and st["verdict_events_under_unapproved_guideline"] == 4
    # a SYNTHETIC test-only approval makes NOTHING count: new verdicts are recorded as TEST_ONLY and verify nothing
    wf.record_verdicts(env.root, pkg["package_id"], "Carol", VERSION, decs(pkg, [H, E]))
    wf.record_verdicts(env.root, pkg["package_id"], "Dave", VERSION, decs(pkg, [H, E]))
    st = wf.domain_status(env.root, m["set_id"])
    assert not st["any_domain_verified"] and st["eligible_trainA_healthy"] == 0 and st["eligible_trainB_erosion"] == 0
    assert st["verdict_events_under_test_only_guideline"] == 4 and st["verdict_events_under_unapproved_guideline"] == 8
    with pytest.raises(wf.NotVerified):
        wf.verified_domain_selection(env.root, m["set_id"])
    rp = wf.approval_record_path(VERSION)
    os.chmod(rp, stat.S_IWRITE | stat.S_IREAD)
    open(rp, "a").write(" ")
    assert not wf.verify_audit(env.root)["ok"]


def test_approval_arithmetic_new_verdicts_count_only_with_the_explicit_test_switch(env, count_test_only_approvals):
    """Exercises the counting LOGIC that a genuine approval would trigger, using the opt-in test switch (see conftest)."""
    m, pkg = build(env, size=2)
    for who in ("Alice", "Bob"):
        wf.record_verdicts(env.root, pkg["package_id"], who, VERSION, decs(pkg, [H, E]))
    approve(root=env.root)
    for who in ("Carol", "Dave"):
        wf.record_verdicts(env.root, pkg["package_id"], who, VERSION, decs(pkg, [H, E]))
    st = wf.domain_status(env.root, m["set_id"])
    assert st["verified_healthy_blade"] == 1 and st["verified_erosion_blade"] == 1  # Carol + Dave agree
    assert st["verdict_events_under_unapproved_guideline"] == 4  # the earlier pilot events still do not count


def test_cli_refuses_synthetic_approval_values_and_has_no_test_only_switch(env, capsys):
    before = sha_file(guide_path())
    for name, role, ref in (("SAMPLE APPROVER", "Engineer", "REF-1"), ("Jane Doe", "TEST DATA ONLY", "REF-1"),
                            ("Jane Doe", "Engineer", "SYNTHETIC_TEST_APPROVAL_DO_NOT_USE")):
        rc = review_cli.main(["--out-root", env.root, "approve-guideline", "--version", VERSION, "--approver-name", name, "--approver-role", role,
                              "--approved-at", "2026-11-01T10:30:00+05:30", "--evidence-ref", ref, "--operator", "Test Operator"])
        assert rc == 1
    assert "reserved for SYNTHETIC test fixtures" in capsys.readouterr().err
    assert review_cli.main(["--out-root", env.root, "approve-guideline", "--version", VERSION, "--approver-name", "", "--approver-role", "r",
                            "--approved-at", "2026-11-01T10:30:00+05:30", "--evidence-ref", "x", "--operator", "Test Operator"]) == 1
    with pytest.raises(SystemExit):  # the CLI exposes only the genuine path
        review_cli.main(["--out-root", env.root, "approve-guideline", "--version", VERSION, "--test-only"])
    assert sha_file(guide_path()) == before and wf.verify_audit(env.root)["approval_events"] == 0 and sha_file(GUIDE) == REAL_SHA_AT_IMPORT


# ----------------------------------------------------------------- fail closed
def test_unregistered_versions_are_refused_by_the_library_but_drafts_are_only_recorded(env):
    m, pkg = build(env, size=2)
    n = len(wf.audit_log(env.root).events())
    for bad in ("PROJECT_REVIEW_REQUIRED", "BLADE_EROSION_REVIEW_V9", "approved", "G-2.0"):
        with pytest.raises(wf.CropReviewError, match="not a registered guideline version"):
            wf.record_verdicts(env.root, pkg["package_id"], "Alice", bad, decs(pkg, [H, E]))
    assert len(wf.audit_log(env.root).events()) == n
    ev = wf.record_verdicts(env.root, pkg["package_id"], "Alice", "DRAFT-1", decs(pkg, [H, E]))
    assert all(not wf.counts_toward_verification(e) for e in ev)


def test_nothing_is_verified_or_exportable_without_an_approved_guideline(env):
    m, pkg = build(env, size=2)
    for who in ("Alice", "Bob"):
        wf.record_verdicts(env.root, pkg["package_id"], who, VERSION, decs(pkg, [H, E]))
    st = wf.domain_status(env.root, m["set_id"])
    assert st["eligible_trainA_healthy"] == 0 and st["eligible_trainB_erosion"] == 0
    with pytest.raises(wf.NotVerified):
        wf.verified_domain_selection(env.root, m["set_id"])
    assert review_cli.main(["--out-root", env.root, "export-domains"]) == 4


# ----------------------------------------------------------------- ratification assessment (read-only)
def pilot(env):
    m, pkg = build(env, size=2)
    for who in ("Alice", "Bob"):
        wf.record_verdicts(env.root, pkg["package_id"], who, VERSION, decs(pkg, [H, E]))
    return m, pkg


def snapshot(env):
    return (sha_file(wf.audit_path(env.root)), sum(len(f) for _, _, f in os.walk(env.root)))


def test_ratification_is_not_possible_before_approval(env):
    m, pkg = pilot(env)
    snap = snapshot(env)
    a = wf.ratification_assessment(env.root, m["set_id"], VERSION)
    assert a["can_be_ratified"] is False and a["ratification_performed"] is False and a["ratified_automatically"] is False
    assert any("not approved" in b for b in a["blockers"]) and a["pilot_events_considered"] == 4
    assert a["reviewers_who_would_need_to_act"] == ["Alice", "Bob"] and snapshot(env) == snap


def test_a_synthetic_approval_never_permits_ratification(env):
    m, pkg = pilot(env)
    approve(root=env.root, pilot_ratification_permitted=True)  # even with the permission flag set
    a = wf.ratification_assessment(env.root, m["set_id"], VERSION)
    assert a["can_be_ratified"] is False and any("SYNTHETIC test-only approval" in b for b in a["blockers"])
    assert a["ratification_performed"] is False and not wf.domain_status(env.root, m["set_id"])["any_domain_verified"]


def test_approval_alone_does_not_ratify_and_needs_explicit_permission_in_the_evidence(env, count_test_only_approvals):
    m, pkg = pilot(env)
    approve(root=env.root)
    a = wf.ratification_assessment(env.root, m["set_id"], VERSION)
    assert a["can_be_ratified"] is False and any("pilot_ratification_permitted" in b for b in a["blockers"])
    st = wf.domain_status(env.root, m["set_id"])
    assert not st["any_domain_verified"] and st["verdict_events_under_unapproved_guideline"] == 4


def test_ratification_is_possible_only_with_permission_and_unchanged_substance_and_still_does_nothing(env, count_test_only_approvals):
    m, pkg = pilot(env)
    approve(root=env.root, pilot_ratification_permitted=True)
    snap = snapshot(env)
    a = wf.ratification_assessment(env.root, m["set_id"], VERSION)
    assert a["can_be_ratified"] is True and a["blockers"] == [] and a["ratification_performed"] is False
    assert a["text_checks"][0]["substantive_text_unchanged"] is True and a["pilot_events_considered"] == 4
    assert "EACH reviewer personally re-affirms" in " ".join(a["an_explicit_ratification_would_require"])
    assert snapshot(env) == snap and not wf.domain_status(env.root, m["set_id"])["any_domain_verified"]


def test_ratification_is_blocked_when_the_approved_text_differs_in_substance(env, count_test_only_approvals):
    m, pkg = pilot(env)
    old_sha = wf.guideline_info(VERSION)["sha256"]
    approve(root=env.root, pilot_ratification_permitted=True)
    hist = os.path.join(wf.GUIDELINE_DIR, "history", f"{VERSION}__{old_sha[:12]}.md")
    os.chmod(hist, stat.S_IWRITE | stat.S_IREAD)
    open(hist, "a", encoding="utf-8").write("\nan additional rule the reviewers worked under\n")  # simulate a text that differs in substance
    a = wf.ratification_assessment(env.root, m["set_id"], VERSION)
    assert a["can_be_ratified"] is False and any("differs in substance" in b for b in a["blockers"])


def test_cli_ratification_assessment_prints_json(env, capsys):
    m, pkg = pilot(env)
    capsys.readouterr()
    assert review_cli.main(["--out-root", env.root, "ratification-assessment", "--version", VERSION]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["ratification_performed"] is False and out["can_be_ratified"] is False


# ----------------------------------------------------------------- adjudication
def disputed(env, guideline="G-1.0"):
    m, pkg = build(env, size=2)
    wf.record_verdicts(env.root, pkg["package_id"], "Alice Reviewer", guideline, decs(pkg, [H, H]))
    wf.record_verdicts(env.root, pkg["package_id"], "Bob Reviewer", guideline, decs(pkg, [E, H]))
    return m, pkg, pkg["items"][0]["crop_id"]


def test_adjudication_case_is_blind_for_the_adjudicator_and_complete_for_the_coordinator(env):
    m, pkg, cid = disputed(env)
    n_verdicts = wf.verify_audit(env.root)["verdict_events"]
    res = wf.open_adjudication_case(env.root, m["set_id"], cid, "Alice Reviewer", "Bob Reviewer", "Sravani Goddalla")
    case, package = res["case"], res["package"]
    pdir = wf.package_dir(env.root, package["package_id"])
    assert package["adjudication"] is True and package["review_round"] == 3 and package["crop_count"] == 1 and package["blinded"] is True
    facing = "".join(open(os.path.join(pdir, f), encoding="utf-8").read().lower() for f in ("index.html", "review_items.json"))
    everything = facing + "".join(open(os.path.join(pdir, f), encoding="utf-8").read().lower() for f in ("package_manifest.json", "README.txt"))
    for hidden in ("confidence", "predict", "yolo"):
        assert hidden not in facing, hidden  # the page and items carry no prediction wording
    assert "alice" not in everything and "bob" not in everything  # neither reviewer is named anywhere in the package folder
    assert "healthy_blade_verified</label>" in facing and "checked>" not in facing.replace("input:checked", "")  # five options, none pre-selected
    items = json.load(open(os.path.join(pdir, "review_items.json")))["items"]
    assert items[0]["crop_id"] == cid and set(items[0]) == {"crop_id", "crop_image", "context_image", "crop_size"}
    assert "MINNOTE=10" in open(os.path.join(pdir, "index.html"), encoding="utf-8").read()
    assert sha_file(os.path.join(pdir, "crops", cid + ".png")) == next(r["crop_sha256"] for r in wf.cand.load_manifest(env.root, m["set_id"])["crops"] if r["crop_id"] == cid)
    sides = {d["reviewer"]: d for d in case["disagreement"]}
    assert sides["Alice Reviewer"]["verdict"] == H and sides["Bob Reviewer"]["verdict"] == E
    assert all(d["event_hash"] and d["event_seq"] for d in case["disagreement"])
    assert case["status"] == "OPEN" and case["resolved"] is False and case["outcome"] is None and case["adjudicator"] is None
    assert not os.access(res["case_file"], os.W_OK)
    ev = [e for e in wf.audit_log(env.root).events() if e["type"] == "adjudication_case_opened"]
    assert len(ev) == 1 and ev[0]["case_file_sha256"] == sha_file(res["case_file"]) and "verdict" not in ev[0]
    chain = wf.verify_audit(env.root)
    assert chain["ok"] and chain["adjudication_cases"] == 1 and chain["verdict_events"] == n_verdicts  # nothing decided


def test_adjudication_refusals(env):
    m, pkg, cid = disputed(env)
    agreed = pkg["items"][1]["crop_id"]
    with pytest.raises(wf.CropReviewError, match="agree"):
        wf.open_adjudication_case(env.root, m["set_id"], agreed, "Alice Reviewer", "Bob Reviewer", "Sravani Goddalla")
    with pytest.raises(wf.CropReviewError, match="both named reviewers"):
        wf.open_adjudication_case(env.root, m["set_id"], cid, "Alice Reviewer", "Nobody", "Sravani Goddalla")
    with pytest.raises(wf.CropReviewError, match="not in candidate set"):
        wf.open_adjudication_case(env.root, m["set_id"], "CRP-0000000000000000", "Alice Reviewer", "Bob Reviewer", "Sravani Goddalla")
    with pytest.raises(wf.CropReviewError, match="human reviewer name"):
        wf.open_adjudication_case(env.root, m["set_id"], cid, "Alice Reviewer", "Bob Reviewer", "model")
    wf.open_adjudication_case(env.root, m["set_id"], cid, "Alice Reviewer", "Bob Reviewer", "Sravani Goddalla")
    with pytest.raises(wf.CropReviewError, match="already exists"):
        wf.open_adjudication_case(env.root, m["set_id"], cid, "Alice Reviewer", "Bob Reviewer", "Sravani Goddalla")


def test_the_adjudicator_must_be_a_third_person_with_a_written_rationale(env):
    m, pkg, cid = disputed(env)
    res = wf.open_adjudication_case(env.root, m["set_id"], cid, "Alice Reviewer", "Bob Reviewer", "Sravani Goddalla")
    apkg = res["package"]["package_id"]
    one = [{"crop_id": cid, "verdict": H, "notes": "clear intact coating over the full crop"}]
    n = len(wf.audit_log(env.root).events())
    # same person = equal after normalisation, or a prefix of >= 5 characters (short names like "BOB" are deliberately not matched,
    # so that e.g. "Al" never collides with "Alan")
    assert not wf.same_person("BOB", "Bob Reviewer")
    for same in ("Alice Reviewer", "alice", "ALICE REVIEWER", "Bob Reviewer", "bob reviewer", "BobReviewer"):
        with pytest.raises(wf.CropReviewError, match="different person"):
            wf.record_verdicts(env.root, apkg, same, "G-1.0", one)
    for short in ("", "ok", "too short"):
        with pytest.raises(wf.CropReviewError, match="rationale"):
            wf.record_verdicts(env.root, apkg, "Dr Carol Expert", "G-1.0", [{"crop_id": cid, "verdict": H, "notes": short}])
    assert len(wf.audit_log(env.root).events()) == n
    ev = wf.record_verdicts(env.root, apkg, "Dr Carol Expert", "G-1.0", one)
    assert ev[0]["review_round"] == 3 and ev[0]["notes"].startswith("clear intact")


def test_an_adjudicator_verdict_settles_the_crop_only_under_an_approved_guideline_for_all_three(env, count_test_only_approvals):
    m, pkg, cid = disputed(env)  # reviewers used the approved stand-in G-1.0
    assert wf.domain_status(env.root, m["set_id"])["counts"]["conflict"] == 1
    res = wf.open_adjudication_case(env.root, m["set_id"], cid, "Alice Reviewer", "Bob Reviewer", "Sravani Goddalla")
    wf.record_verdicts(env.root, res["package"]["package_id"], "Dr Carol Expert", "G-1.0", [{"crop_id": cid, "verdict": E, "notes": "visible coating loss and roughened surface"}])
    st = wf.domain_status(env.root, m["set_id"])
    assert st["counts"]["adjudicated"] == 1 and st["counts"]["conflict"] == 0 and st["counts"]["agreed"] == 1  # the other crop was agreed
    assert st["verified_erosion_blade"] == 1 and st["verified_healthy_blade"] == 1
    sel = wf.verified_domain_selection(env.root, m["set_id"])
    assert cid in sel["erosion_blade"] and pkg["items"][1]["crop_id"] in sel["healthy_blade"]


def test_an_adjudication_under_a_pending_guideline_settles_nothing(env):
    m, pkg, cid = disputed(env, guideline=VERSION)  # reviewers under the still-pending real guideline
    res = wf.open_adjudication_case(env.root, m["set_id"], cid, "Alice Reviewer", "Bob Reviewer", "Sravani Goddalla")
    wf.record_verdicts(env.root, res["package"]["package_id"], "Dr Carol Expert", "G-1.0", [{"crop_id": cid, "verdict": H, "notes": "clear intact coating over the crop"}])
    st = wf.domain_status(env.root, m["set_id"])  # R1 and R2 do not count, so one valid reviewer is not enough
    assert st["counts"]["adjudicated"] == 0 and not st["any_domain_verified"]


def test_cli_opens_an_adjudication_case(env, capsys):
    m, pkg, cid = disputed(env)
    capsys.readouterr()
    rc = review_cli.main(["--out-root", env.root, "open-adjudication", "--crop", cid, "--reviewer-a", "Alice Reviewer", "--reviewer-b", "Bob Reviewer",
                          "--operator", "Sravani Goddalla"])
    out = capsys.readouterr().out
    assert rc == 0 and "nothing decided" in out and "do NOT give to the adjudicator" in out and "index.html" in out
    assert not [d for d, _, _ in os.walk(env.root) if os.path.basename(d).lower() in ("traina", "trainb", "testa", "testb")]
