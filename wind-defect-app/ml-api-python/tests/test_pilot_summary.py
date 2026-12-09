"""Pilot summary tests: a read-only tally of recorded HUMAN verdicts, labelled as pilot evidence. No model, no CycleGAN."""
import json
import os

import pytest

from conftest import sha_file
from gan.review import cli as review_cli
from gan.review import workflow as wf
from test_crop_review import build, decisions, env, frame_template, template  # noqa: F401  (shared fixtures/helpers)

VERSION = "BLADE_EROSION_REVIEW_V1"
H, E, O, U, N = ("healthy_blade_verified", "erosion_blade_verified", "other_defect", "uncertain_unusable", "not_blade")


def test_empty_log_gives_an_empty_unverified_summary(env):
    m, pkg = build(env)
    s = wf.pilot_summary(env.root, pkg["package_id"])
    assert s["by_reviewer"] == {} and s["crops_in_package"] == pkg["crop_count"]
    assert s["evidence_level"] == "PILOT_NOT_VERIFIED" and s["verified_domain_crops_created"] == 0


def test_summary_counts_each_verdict_and_pending_crops(env):
    m, pkg = build(env)
    wf.record_verdicts(env.root, pkg["package_id"], "Alice", VERSION, decisions(pkg, [H, H, E, O, U, N][:5]))
    r = wf.pilot_summary(env.root, pkg["package_id"])["by_reviewer"]["Alice"]
    assert r["reviewed"] == 5 and r["pending"] == pkg["crop_count"] - 5
    assert r["verdicts"] == {H: 2, E: 1, O: 1, U: 1, N: 0}
    assert r["visual_groups_by_verdict"][H] == 2 and r["visual_groups_by_verdict"][E] == 1
    assert r["guideline_versions"] == [VERSION] and r["guideline_statuses"] == ["PROJECT_REVIEW_REQUIRED"]
    assert r["verdicts_counting_toward_verification"] == 0  # pilot evidence only while the guideline needs project review


def test_latest_verdict_per_crop_wins_and_reviewers_are_kept_apart(env):
    m, pkg = build(env)
    cid = pkg["items"][0]["crop_id"]
    wf.record_verdicts(env.root, pkg["package_id"], "Alice", VERSION, [{"crop_id": cid, "verdict": N}])
    wf.record_verdicts(env.root, pkg["package_id"], "Alice", VERSION, [{"crop_id": cid, "verdict": H}])
    wf.record_verdicts(env.root, pkg["package_id"], "Bob", VERSION, [{"crop_id": cid, "verdict": E}])
    s = wf.pilot_summary(env.root, pkg["package_id"])["by_reviewer"]
    assert s["Alice"]["verdicts"][H] == 1 and s["Alice"]["verdicts"][N] == 0 and s["Alice"]["reviewed"] == 1
    assert s["Bob"]["verdicts"][E] == 1
    assert list(wf.pilot_summary(env.root, pkg["package_id"], reviewer="Bob")["by_reviewer"]) == ["Bob"]


def test_summary_is_read_only(env):
    m, pkg = build(env)
    wf.record_verdicts(env.root, pkg["package_id"], "Alice", VERSION, decisions(pkg, [H, E]))
    before = sha_file(wf.audit_path(env.root))
    n_files = sum(len(f) for _, _, f in os.walk(env.root))
    wf.pilot_summary(env.root, pkg["package_id"])
    assert sha_file(wf.audit_path(env.root)) == before and sum(len(f) for _, _, f in os.walk(env.root)) == n_files
    assert wf.audit_log(env.root).verify() == []
    assert wf.domain_status(env.root, m["set_id"])["any_domain_verified"] is False  # a pilot tally never verifies anything


def test_cli_prints_the_pilot_table(env, capsys):
    m, pkg = build(env)
    wf.record_verdicts(env.root, pkg["package_id"], "Alice", VERSION, decisions(pkg, [H, E, O, U, N, N]))
    assert review_cli.main(["--out-root", env.root, "pilot-summary", "--package", pkg["package_id"]]) == 0
    out = capsys.readouterr().out
    assert "PILOT SUMMARY (not verified data)" in out and "reviewer: Alice  reviewed 6/6" in out
    for label, n in (("Healthy", 1), ("Erosion", 1), ("Other defect", 1), ("Uncertain", 1), ("Not blade", 2)):
        assert any(line.strip().startswith(label) and f": {n:>3}" in line for line in out.splitlines()), label
    assert "Nothing here creates trainA/trainB" in out and "verified_domain_crops_created" not in out


def test_summary_source_has_no_classification_logic():
    src = open(os.path.join(os.path.dirname(wf.__file__), "workflow.py"), encoding="utf-8").read()
    start = src.index("def pilot_summary")
    body = src[start:src.index("\ndef ", start + 1)]  # exactly the pilot_summary function, nothing after it
    assert "predict" not in body.lower() and "model" not in body.lower().replace("models", "")
    assert "audit_log(root).append" not in body and ".append({" not in body


def test_summary_counts_only_the_crops_of_the_requested_package(env):
    """Regression: a reviewer who reviewed several packages must not have the other packages' verdicts counted."""
    from test_review_batch import pilot
    m, pkg, first = pilot(env)
    wf.record_verdicts(env.root, pkg["package_id"], "Alice", VERSION, decisions(pkg, [H] * len(first)))
    b2 = wf.build_batch_package(env.root, m["set_id"], 4, "2")["package"]
    wf.record_verdicts(env.root, b2["package_id"], "Alice", VERSION, [{"crop_id": i["crop_id"], "verdict": E} for i in b2["items"]])
    s1 = wf.pilot_summary(env.root, pkg["package_id"])["by_reviewer"]["Alice"]
    s2 = wf.pilot_summary(env.root, b2["package_id"])["by_reviewer"]["Alice"]
    assert s1["reviewed"] == len(first) and s1["pending"] == 0 and s1["verdicts"][H] == len(first) and s1["verdicts"][E] == 0
    assert s2["reviewed"] == 4 and s2["pending"] == 0 and s2["verdicts"][E] == 4 and s2["verdicts"][H] == 0
