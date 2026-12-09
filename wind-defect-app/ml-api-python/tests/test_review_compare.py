"""Guideline-label correction records, Reviewer 2 import and the explicit two-reviewer comparison. Hermetic; no model, no CycleGAN."""
import json
import os
import stat

import pytest

from conftest import sha_file
from gan.review import cli as review_cli
from gan.review import workflow as wf
from test_crop_review import build, env, frame_template, template  # noqa: F401  (shared fixtures/helpers)

VERSION = "BLADE_EROSION_REVIEW_V1"
STATUS = "PROJECT_REVIEW_REQUIRED"
H, E, O, U, N = ("healthy_blade_verified", "erosion_blade_verified", "other_defect", "uncertain_unusable", "not_blade")
R1, R2, OP = "Sravani Goddalla", "Ram", "Sravani Goddalla"


def export(tmp_path, pkg, verdicts, reviewer, gv, name):
    decs = [{"crop_id": i["crop_id"], "verdict": v, "notes": "n o t e" if v in (O, U) else "", "decided_at": "2026-11-14T09:31:26.653Z"}
            for i, v in zip(pkg["items"], verdicts)]
    p = tmp_path / name
    p.write_text(json.dumps({"package_id": pkg["package_id"], "reviewer": reviewer, "guideline_version": gv,
                             "exported_at": "2026-11-14T09:33:00Z", "decisions": decs}), encoding="utf-8")
    return str(p)


V1 = [H, H, H, E, E, O]
V2 = [H, H, E, E, E, O]  # one disagreement (crop 3: H vs E)


def scenario(env, tmp_path):
    """Reviewer 1 imported, blinded round-2 package built, Reviewer 2's file carries the STATUS in guideline_version."""
    m, pkg = build(env, size=6)
    f1 = export(tmp_path, pkg, V1, "sravani", VERSION, "crop_decisions_sravani.json")
    wf.ingest_file(env.root, pkg["package_id"], f1, reviewer_override=R1, expect_guideline=VERSION, require_complete=True, reviewer_slot="reviewer_1")
    p2 = wf.build_round2_package(env.root, pkg["package_id"])
    order = [i["crop_id"] for i in p2["items"]]
    by_crop1 = dict(zip([i["crop_id"] for i in pkg["items"]], V2))
    v2_in_p2_order = [by_crop1[c] for c in order]
    f2 = export(tmp_path, p2, v2_in_p2_order, R2, STATUS, "crop_decisions_Ram.json")
    return m, pkg, p2, f1, f2


# ----------------------------------------------------------------- Cohen's kappa
def test_kappa_matches_hand_computed_values():
    assert wf.cohen_kappa([H, H, E, E], [H, E, E, E]) == pytest.approx(0.5)  # po .75, pe .5
    assert wf.cohen_kappa([H, E, H, E], [H, E, H, E]) == pytest.approx(1.0)
    assert wf.cohen_kappa([H, H, E, E], [E, E, H, H]) == pytest.approx(-1.0)
    po, pe = 11 / 20, (10 / 20) * (9 / 20) + (10 / 20) * (11 / 20)  # a: 10H/10E, b: 9H/11E, 11 agreements
    assert wf.cohen_kappa([H] * 10 + [E] * 10, [H] * 9 + [E] + [E] * 10) == pytest.approx((19 / 20 - pe) / (1 - pe))
    assert wf.cohen_kappa([], []) is None and wf.cohen_kappa([H, H], [H, H]) is None  # undefined, never invented


# ----------------------------------------------------------------- correction record
def test_correction_record_is_complete_immutable_and_anchored(env, tmp_path):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    before = (sha_file(f2), os.stat(f2).st_mtime_ns)
    rec = wf.create_guideline_correction(env.root, p2["package_id"], f2, VERSION, "exported status value instead of guideline version", R2, OP)
    assert (sha_file(f2), os.stat(f2).st_mtime_ns) == before  # the original is only read
    assert rec["original_file_sha256"] == sha_file(f2) and rec["correction_id"] == "ICR-" + sha_file(f2)[:12]
    assert rec["original_guideline_version"] == STATUS and rec["corrected_guideline_version"] == VERSION
    assert rec["reason"] == "exported status value instead of guideline version" and rec["reviewer"] == R2 and rec["operator"] == OP
    assert rec["created_at"] and rec["original_file_modified"] is False and rec["decisions_in_file"] == 6
    path = wf.correction_path(env.root, rec["correction_id"])
    assert not os.access(path, os.W_OK) and json.load(open(path))["record_sha256"] == rec["record_sha256"]
    ev = [e for e in wf.audit_log(env.root).events() if e["type"] == "import_correction_recorded"]
    assert len(ev) == 1 and ev[0]["correction_record_file_sha256"] == sha_file(path) and ev[0]["operator"] == OP and "verdict" not in ev[0]
    assert wf.verify_audit(env.root)["ok"] and wf.verify_audit(env.root)["correction_events"] == 1


@pytest.mark.parametrize("kw,msg", [
    ({"reviewer": "Someone Else"}, "exactly the reviewer"),
    ({"corrected_guideline": "NO_SUCH_VERSION"}, "not a registered"),
    ({"reason": "  "}, "reason"),
    ({"operator": "model"}, "human reviewer name"),
])
def test_correction_refusals(env, tmp_path, kw, msg):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    args = dict(package_id=p2["package_id"], file_path=f2, corrected_guideline=VERSION, reason="r", reviewer=R2, operator=OP)
    args.update(kw)
    n = len(wf.audit_log(env.root).events())
    with pytest.raises(wf.CropReviewError, match=msg):
        wf.create_guideline_correction(env.root, **args)
    assert len(wf.audit_log(env.root).events()) == n and not os.path.isdir(wf.corrections_dir(env.root))


def test_only_the_status_instead_of_version_mistake_can_be_corrected(env, tmp_path):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    other_value = export(tmp_path, p2, [N] * 6, R2, "G-9", "other_value.json")  # not the status of the guideline
    with pytest.raises(wf.CropReviewError, match="status exported instead of the version"):
        wf.create_guideline_correction(env.root, p2["package_id"], other_value, VERSION, "r", R2, OP)
    already_ok = export(tmp_path, p2, [N] * 6, R2, VERSION, "already_ok.json")  # already a registered version
    with pytest.raises(wf.CropReviewError, match="nothing to correct"):
        wf.create_guideline_correction(env.root, p2["package_id"], already_ok, VERSION, "r", R2, OP)
    wrong_pkg = export(tmp_path, p2, [N] * 6, R2, STATUS, "wrong_pkg.json")
    with pytest.raises(wf.CropReviewError, match="different package"):
        wf.create_guideline_correction(env.root, pkg["package_id"], wrong_pkg, VERSION, "r", R2, OP)


def test_a_correction_cannot_be_created_twice_for_the_same_file(env, tmp_path):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    wf.create_guideline_correction(env.root, p2["package_id"], f2, VERSION, "r", R2, OP)
    with pytest.raises(wf.CropReviewError, match="already exists"):
        wf.create_guideline_correction(env.root, p2["package_id"], f2, VERSION, "r", R2, OP)


# ----------------------------------------------------------------- import of Reviewer 2 through the correction
def import_r2(env, p2, f2, rec, **kw):
    return wf.ingest_file(env.root, p2["package_id"], f2, expect_guideline=VERSION, require_complete=True, reviewer_slot="reviewer_2",
                          correction_id=rec["correction_id"], **kw)


def test_reviewer2_import_uses_the_corrected_version_and_stays_pilot_only(env, tmp_path):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    rec = wf.create_guideline_correction(env.root, p2["package_id"], f2, VERSION, "exported status value instead of guideline version", R2, OP)
    before = (sha_file(f2), os.stat(f2).st_mtime_ns)
    evs = import_r2(env, p2, f2, rec)
    assert (sha_file(f2), os.stat(f2).st_mtime_ns) == before and json.load(open(f2))["guideline_version"] == STATUS
    assert len(evs) == 6 and {e["reviewer"] for e in evs} == {R2} and {e["review_round"] for e in evs} == {2}
    for e in evs:
        assert e["guideline_version"] == VERSION and e["guideline_version_in_file"] == STATUS and e["guideline_version_corrected"] is True
        assert e["guideline_status"] == STATUS and e["import_correction_id"] == rec["correction_id"] and e["correction_operator"] == OP
        assert e["import_correction_sha256"] == sha_file(wf.correction_path(env.root, rec["correction_id"])) and e["reviewer_slot"] == "reviewer_2"
        assert e["evidence_level"] == "PILOT_NOT_VERIFIED" and e["training_eligible"] is False and e["evaluation_eligible"] is False
        assert wf.counts_toward_verification(e) is False
    st = wf.domain_status(env.root, m["set_id"])
    assert st["crops_with_two_or_more_reviewers"] == 6 and st["crops_awaiting_second_review"] == 0
    assert st["verdict_events_under_unapproved_guideline"] == 12 and not st["any_domain_verified"]
    assert st["eligible_trainA_healthy"] == 0 and st["eligible_trainB_erosion"] == 0 and st["counts"]["agreed"] == 0
    assert wf.verify_audit(env.root, m["set_id"])["ok"]
    assert not [d for d, _, _ in os.walk(env.root) if os.path.basename(d).lower() in ("traina", "trainb", "testa", "testb")]


def test_without_a_correction_the_mislabelled_file_is_refused_in_the_library_and_the_cli(env, tmp_path):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    n = len(wf.audit_log(env.root).events())
    with pytest.raises(wf.CropReviewError, match="not a registered guideline version"):
        wf.ingest_file(env.root, p2["package_id"], f2)
    with pytest.raises(wf.CropReviewError, match="not a registered guideline version"):  # also when recording directly
        wf.record_verdicts(env.root, p2["package_id"], R2, STATUS, [{"crop_id": p2["items"][0]["crop_id"], "verdict": N}])
    assert wf.counts_toward_verification({"guideline_is_draft": False, "guideline_status": "UNREGISTERED", "guideline_sha256": "a" * 64}) is False
    assert review_cli.main(["--out-root", env.root, "record-verdicts", "--package", p2["package_id"], "--file", f2]) == 1
    assert len(wf.audit_log(env.root).events()) == n and wf.verify_audit(env.root)["verdict_events"] == 6  # still only Reviewer 1's six
    with pytest.raises(SystemExit):  # the unsafe override flag no longer exists
        review_cli.main(["--out-root", env.root, "record-verdicts", "--package", p2["package_id"], "--file", f2, "--allow-unregistered-guideline"])


def test_import_refuses_a_correction_that_does_not_describe_the_file(env, tmp_path):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    rec = wf.create_guideline_correction(env.root, p2["package_id"], f2, VERSION, "r", R2, OP)
    other = export(tmp_path, p2, [N] * 6, R2, STATUS, "other_file.json")  # same reviewer and status, different content/hash
    n = len(wf.audit_log(env.root).events())
    with pytest.raises(wf.CropReviewError, match="does not describe this file"):
        wf.ingest_file(env.root, p2["package_id"], other, correction_id=rec["correction_id"])
    with pytest.raises(wf.CropReviewError, match="conflicts"):
        wf.ingest_file(env.root, p2["package_id"], f2, correction_id=rec["correction_id"], reviewer_override="Someone Else")
    assert len(wf.audit_log(env.root).events()) == n


def test_a_tampered_correction_record_is_refused(env, tmp_path):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    rec = wf.create_guideline_correction(env.root, p2["package_id"], f2, VERSION, "r", R2, OP)
    path = wf.correction_path(env.root, rec["correction_id"])
    os.chmod(path, stat.S_IWRITE | stat.S_IREAD)
    body = json.load(open(path))
    body["reason"] = "edited afterwards"
    json.dump(body, open(path, "w"))
    n = len(wf.audit_log(env.root).events())
    with pytest.raises(wf.CropReviewError, match="tampered|changed"):
        import_r2(env, p2, f2, rec)
    assert len(wf.audit_log(env.root).events()) == n
    assert not wf.verify_audit(env.root)["ok"]  # the audit check reports the changed record too


def test_cli_creates_the_correction_and_imports_through_it(env, tmp_path, capsys):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    assert review_cli.main(["--out-root", env.root, "create-guideline-correction", "--package", p2["package_id"], "--file", f2,
                            "--corrected-guideline", VERSION, "--reason", "exported status value instead of guideline version",
                            "--reviewer", R2, "--operator", OP]) == 0
    cid = "ICR-" + sha_file(f2)[:12]
    out = capsys.readouterr().out
    assert cid in out and f"{STATUS!r} -> {VERSION!r}" in out
    assert review_cli.main(["--out-root", env.root, "record-verdicts", "--package", p2["package_id"], "--file", f2, "--correction", cid,
                            "--expect-guideline", VERSION, "--require-complete", "--slot", "reviewer_2"]) == 0
    assert "recorded 6 verdict events as 'Ram'" in capsys.readouterr().out


# ----------------------------------------------------------------- comparison
def compare(env, tmp_path):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    rec = wf.create_guideline_correction(env.root, p2["package_id"], f2, VERSION, "r", R2, OP)
    import_r2(env, p2, f2, rec)
    return m, pkg, wf.compare_reviewers(env.root, m["set_id"], R1, R2)


def test_comparison_numbers(env, tmp_path):
    m, pkg, c = compare(env, tmp_path)
    assert c["crops_compared"] == 6 and c["agreements"] == 5 and c["disagreements"] == 1
    assert c["agreements_healthy_healthy"] == 2 and c["agreements_erosion_erosion"] == 2 and c["agreements_other_categories"] == 1
    assert c["percent_agreement"] == pytest.approx(100 * 5 / 6)
    assert c["cohens_kappa"] == pytest.approx(wf.cohen_kappa(V1, V2))
    assert c["verdicts_a"] == {H: 3, E: 2, O: 1, U: 0, N: 0} and c["verdicts_b"] == {H: 2, E: 3, O: 1, U: 0, N: 0}
    d = c["disagreement_list"][0]
    assert d["crop_id"] == pkg["items"][2]["crop_id"] and d[R1] == H and d[R2] == E and c["crops_requiring_adjudication"] == [d["crop_id"]]
    assert c["candidate_healthy_after_agreement"] == 2 and c["candidate_erosion_after_agreement"] == 2
    assert c["visual_groups_of_agreed_healthy"] == 2 and c["visual_groups_of_agreed_erosion"] == 2 and c["visual_groups_of_all_agreed_domain_crops"] == 4
    assert c["confusion_a_rows_b_columns"][H][E] == 1 and c["confusion_a_rows_b_columns"][O][O] == 1


def test_comparison_is_pilot_only_read_only_and_resolves_nothing(env, tmp_path):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    rec = wf.create_guideline_correction(env.root, p2["package_id"], f2, VERSION, "r", R2, OP)
    import_r2(env, p2, f2, rec)
    log_before = sha_file(wf.audit_path(env.root))
    n_files = sum(len(f) for _, _, f in os.walk(env.root))
    c = wf.compare_reviewers(env.root, m["set_id"], R1, R2)
    assert sha_file(wf.audit_path(env.root)) == log_before and sum(len(f) for _, _, f in os.walk(env.root)) == n_files
    assert c["evidence_level"] == "PILOT_NOT_VERIFIED" and c["verified_domain_crops_created"] == 0 and c["training_eligible_crops"] == 0
    assert c["pairs_counting_toward_verification"] == 0 and c["guideline_statuses_involved"] == [STATUS]
    with pytest.raises(wf.NotVerified):
        wf.verified_domain_selection(env.root, m["set_id"])


def test_comparison_only_covers_crops_both_reviewers_did(env, tmp_path):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    c = wf.compare_reviewers(env.root, m["set_id"], R1, R2)  # Reviewer 2 has not been imported
    assert c["crops_compared"] == 0 and c["crops_reviewed_by_a_only"] == 6 and c["percent_agreement"] is None and c["cohens_kappa"] is None


def test_cli_compare_prints_json(env, tmp_path, capsys):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    rec = wf.create_guideline_correction(env.root, p2["package_id"], f2, VERSION, "r", R2, OP)
    import_r2(env, p2, f2, rec)
    capsys.readouterr()
    assert review_cli.main(["--out-root", env.root, "compare-reviewers", "--reviewer-a", R1, "--reviewer-b", R2]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["agreements"] == 5 and out["evidence_level"] == "PILOT_NOT_VERIFIED"


def test_comparison_can_be_restricted_to_a_set_of_crops(env, tmp_path):
    m, pkg, p2, f1, f2 = scenario(env, tmp_path)
    rec = wf.create_guideline_correction(env.root, p2["package_id"], f2, VERSION, "r", R2, OP)
    import_r2(env, p2, f2, rec)
    ids = [i["crop_id"] for i in pkg["items"]]
    full = wf.compare_reviewers(env.root, m["set_id"], R1, R2)
    first3 = wf.compare_reviewers(env.root, m["set_id"], R1, R2, crop_ids=ids[:3])
    rest = wf.compare_reviewers(env.root, m["set_id"], R1, R2, crop_ids=ids[3:])
    assert first3["crops_compared"] == 3 and rest["crops_compared"] == 3
    assert first3["agreements"] + rest["agreements"] == full["agreements"] == 5
    assert first3["disagreements"] == 1 and rest["disagreements"] == 0  # the single disagreement is crop 3
    assert wf.compare_reviewers(env.root, m["set_id"], R1, R2, crop_ids=[])["crops_compared"] == 0


def test_file_replace_is_retried_on_a_transient_windows_lock(tmp_path, monkeypatch):
    src, dst = tmp_path / "a.tmp", tmp_path / "a"
    src.write_text("new")
    dst.write_text("old")
    real, calls = os.replace, {"n": 0}

    def flaky(a, b):
        calls["n"] += 1
        if calls["n"] < 3:
            raise PermissionError(5, "Access is denied")
        return real(a, b)

    monkeypatch.setattr(os, "replace", flaky)
    wf._replace_with_retry(str(src), str(dst), delay_s=0.001)
    assert calls["n"] == 3 and dst.read_text() == "new"
    monkeypatch.setattr(os, "replace", lambda a, b: (_ for _ in ()).throw(PermissionError(5, "Access is denied")))
    with pytest.raises(PermissionError):  # a lock that never clears is still reported
        wf._replace_with_retry(str(src), str(dst), attempts=3, delay_s=0.001)
