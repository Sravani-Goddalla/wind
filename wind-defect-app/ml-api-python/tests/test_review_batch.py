"""Further FIRST-review batches of NEW crops (blinded). Hermetic: throw-away workspace; no model, no CycleGAN, no verdicts recorded."""
import glob
import json
import os
import re

import pytest

from conftest import sha_file
from gan.review import candidates as cand
from gan.review import cli as review_cli
from gan.review import workflow as wf
from test_crop_review import build, env, frame_template, template  # noqa: F401  (shared fixtures/helpers)

DOMAIN_DIRS = {"traina", "trainb", "testa", "testb"}


def pilot(env, size=6):
    """A first batch: one crop from each of `size` visual groups (the fixture set has 9 groups with candidates)."""
    m, pkg = build(env, size=size)
    return m, pkg, [i["crop_id"] for i in pkg["items"]]


def manifest(env, m):
    return {r["crop_id"]: r for r in cand.load_manifest(env.root, m["set_id"])["crops"]}


def log_lines(env):
    return [l for l in open(wf.audit_path(env.root), "rb").read().split(b"\n") if l.strip()]


# ----------------------------------------------------------------- selection
def test_new_batch_never_reuses_an_earlier_crop(env):
    m, pkg, first = pilot(env)
    p = wf.plan_new_batch(env.root, m["set_id"], 9)
    assert not set(p["chosen"]) & set(first) and p["overlap_with_earlier_crops"] == 0 and p["earlier_crops"] == 6
    assert len(p["chosen"]) == len(set(p["chosen"])) == 9


def test_coverage_is_maximised_uncovered_groups_first_then_one_per_group(env):
    m, pkg, first = pilot(env)
    by = manifest(env, m)
    first_groups = {by[c]["visual_group_id"] for c in first}
    p = wf.plan_new_batch(env.root, m["set_id"], 9)
    groups = [by[c]["visual_group_id"] for c in p["chosen"]]
    assert len(set(groups)) == 9 == p["visual_groups_covered"] and p["max_crops_per_group"] == 1  # every group once before any repeats
    n_new = p["groups_not_in_any_earlier_batch"]
    assert n_new == 3 and all(g not in first_groups for g in groups[:n_new])  # groups no earlier batch covered come first
    big = wf.plan_new_batch(env.root, m["set_id"], 18)
    counts = {g: sum(1 for c in big["chosen"] if by[c]["visual_group_id"] == g) for g in {by[c]["visual_group_id"] for c in big["chosen"]}}
    assert max(counts.values()) - min(counts.values()) <= 1  # round-robin: groups stay balanced


def test_no_same_view_near_duplicate_of_an_earlier_crop_when_avoidable(env):
    m, pkg, first = pilot(env)
    by = manifest(env, m)
    p = wf.plan_new_batch(env.root, m["set_id"], 9)
    for c in p["checks"]:
        same_group_earlier = [x for x in first if by[x]["visual_group_id"] == c["visual_group_id"]]
        for x in same_group_earlier:
            assert wf._iou(by[x]["crop_xyxy"], by[c["crop_id"]]["crop_xyxy"]) <= wf.BATCH_IOU_LIMIT
        assert c["same_view_near_duplicates"] == [] and c["taken_despite_same_view_near_duplicate"] is False
    assert p["same_view_near_duplicates_taken"] == 0


def test_the_fixture_really_contains_same_view_near_duplicates(env):
    """Guard against a vacuous test above: near-duplicate frames repeat the same window positions."""
    m, pkg, first = pilot(env)
    by = manifest(env, m)
    hits = [(a, b) for a in first for b in by if b not in first and by[b]["visual_group_id"] == by[a]["visual_group_id"]
            and by[b]["source_sha256"] != by[a]["source_sha256"] and wf._iou(by[a]["crop_xyxy"], by[b]["crop_xyxy"]) > wf.BATCH_IOU_LIMIT]
    assert hits  # such crops exist in the pool, and the selector avoided them


def test_same_view_near_duplicates_are_taken_only_as_a_last_resort_and_recorded(env):
    m, pkg, first = pilot(env)
    by = manifest(env, m)
    pool = len(by) - len(first)
    p = wf.plan_new_batch(env.root, m["set_id"], pool)  # ask for everything that is left
    assert len(p["chosen"]) == pool and p["same_view_near_duplicates_taken"] > 0
    for c in p["checks"]:
        if c["taken_despite_same_view_near_duplicate"]:
            assert c["same_view_near_duplicates"] and all(x["reason"] == "same_view_near_duplicate" for x in c["same_view_near_duplicates"])
    with pytest.raises(wf.CropReviewError, match="only"):
        wf.plan_new_batch(env.root, m["set_id"], pool + 1)


def test_selection_is_deterministic_and_read_only(env):
    m, pkg, first = pilot(env)
    before = (sha_file(wf.audit_path(env.root)), sum(len(f) for _, _, f in os.walk(env.root)))
    a = wf.plan_new_batch(env.root, m["set_id"], 9)
    b = wf.plan_new_batch(env.root, m["set_id"], 9)
    assert a["chosen"] == b["chosen"] and a["checks"] == b["checks"]
    assert (sha_file(wf.audit_path(env.root)), sum(len(f) for _, _, f in os.walk(env.root))) == before


def test_selection_ignores_defect_predictions_and_reviews(env):
    m, pkg, first = pilot(env)
    a = wf.plan_new_batch(env.root, m["set_id"], 9)["chosen"]
    env.write_all(defects=[(10, 10, 100, 100), (300, 300, 900, 900)])  # very different model "predictions" (not read)
    wf.record_verdicts(env.root, pkg["package_id"], "Alice Reviewer", "G-1.0", [{"crop_id": c, "verdict": "healthy_blade_verified"} for c in first])
    assert wf.plan_new_batch(env.root, m["set_id"], 9)["chosen"] == a  # verdicts on earlier crops do not steer which new crops are chosen


# ----------------------------------------------------------------- the blinded package
def make(env, size=9, label="2"):
    m, pkg, first = pilot(env)
    lines_before = log_lines(env)
    res = wf.build_batch_package(env.root, m["set_id"], size, label)
    return m, pkg, first, res, lines_before


def test_batch_package_is_blinded_and_offers_the_five_pilot_verdicts(env):
    m, pkg, first, res, _ = make(env)
    p, pdir = res["package"], res["package_dir"]
    page = open(os.path.join(pdir, "index.html"), encoding="utf-8").read()
    items = json.load(open(os.path.join(pdir, "review_items.json"), encoding="utf-8"))["items"]
    facing = (page + json.dumps(items)).lower()
    for hidden in ("confidence", "predict", "yolo", "alice", "bob", "verified_healthy", "agreed", "kappa"):
        assert hidden not in facing, hidden
    assert all(set(i) == {"crop_id", "crop_image", "context_image", "crop_size"} for i in items)  # no frame, group, coordinates, hashes
    radios = re.findall(r"<input type='radio' name='v_(CRP-[0-9a-f]+)' value='([a-z_]+)'", page)
    assert len(radios) == 5 * p["crop_count"] and {v for _, v in radios} == set(wf.VERDICTS)
    assert not re.search(r"<input[^>]*\bchecked\b", page)
    assert not re.search(r"\b\d+\s+(healthy|erosion|defects?)\b", facing)  # no defect or verdict counts
    for flag in ("other_reviewers_decisions_in_package", "defect_predictions_in_package", "blade_hint_confidence_in_package",
                 "group_frame_coordinates_in_package", "counts_in_package", "training_eligible"):
        assert p[flag] is False, flag
    assert p["review_round"] == 1 and p["batch"] == "2" and p["evidence_level_while_guideline_pending"] == "PILOT_NOT_VERIFIED"
    assert all(i["crop_size"] == 512 for i in items)


def test_batch_crops_are_native_512_and_byte_identical_to_the_candidates(env):
    m, pkg, first, res, _ = make(env)
    by = manifest(env, m)
    import cv2
    for i in res["package"]["items"]:
        path = os.path.join(res["package_dir"], *i["crop_image"].split("/"))
        assert sha_file(path) == by[i["crop_id"]]["crop_sha256"] and cv2.imread(path).shape == (512, 512, 3)


def test_display_order_is_shuffled_and_differs_from_the_selection_order(env):
    m, pkg, first, res, _ = make(env)
    shown = [i["crop_id"] for i in res["package"]["items"]]
    assert sorted(shown) == sorted(res["plan"]["chosen"]) and shown != res["plan"]["chosen"]
    assert abs(res["package"]["display_order"]["spearman_vs_round1_order"]) < 0.3


def test_creating_the_batch_records_no_verdict_and_preserves_every_existing_event(env):
    m, pkg, first, res, before = make(env)
    after = log_lines(env)
    assert after[:len(before)] == before and len(after) == len(before) + 1  # append-only: one new system event
    ev = json.loads(after[-1])
    assert ev["type"] == "package_created" and ev["actor"] == "system" and ev["batch"] == "2" and "verdict" not in ev
    assert sorted(ev["crop_ids"]) == sorted(res["plan"]["chosen"]) and ev["same_view_near_duplicates_taken"] == 0
    chain = wf.verify_audit(env.root, m["set_id"])
    assert chain["ok"] and chain["verdict_events"] == 0
    st = wf.domain_status(env.root, m["set_id"])
    assert not st["any_domain_verified"] and st["eligible_trainA_healthy"] == 0 and st["eligible_trainB_erosion"] == 0
    assert not [d for d, _, _ in os.walk(env.root) if os.path.basename(d).lower() in DOMAIN_DIRS]


def test_the_selection_record_is_kept_outside_the_reviewer_package(env):
    m, pkg, first, res, _ = make(env)
    rec_path = os.path.join(env.root, "batches", res["package"]["package_id"] + "__selection.json")
    rec = json.load(open(rec_path, encoding="utf-8"))
    assert not os.access(rec_path, os.W_OK) and rec["selection_order"] == res["plan"]["chosen"] and len(rec["checks"]) == 9
    assert not os.path.commonpath([rec_path, res["package_dir"]]) == res["package_dir"]
    ev = json.loads(log_lines(env)[-1])
    assert ev["selection_record_sha256"] == sha_file(rec_path)


def test_a_later_batch_also_excludes_this_batch(env):
    m, pkg, first, res, _ = make(env, size=9, label="2")
    third = wf.plan_new_batch(env.root, m["set_id"], 9)
    assert not set(third["chosen"]) & (set(first) | set(res["plan"]["chosen"])) and third["earlier_crops"] == 15


def test_batch_reviews_can_be_recorded_later_and_stay_pilot_only(env):
    m, pkg, first, res, _ = make(env)
    ids = [i["crop_id"] for i in res["package"]["items"]]
    wf.record_verdicts(env.root, res["package"]["package_id"], "Alice Reviewer", "BLADE_EROSION_REVIEW_V1",
                       [{"crop_id": c, "verdict": "healthy_blade_verified"} for c in ids])
    ev = [e for e in wf.audit_log(env.root).events() if e["type"] == "crop_review"]
    assert {e["review_round"] for e in ev} == {1} and {e["guideline_status"] for e in ev} == {"PROJECT_REVIEW_REQUIRED"}
    assert not any(wf.counts_toward_verification(e) for e in ev)
    r2 = wf.build_round2_package(env.root, res["package"]["package_id"])  # a blinded second review of this batch works the same way
    assert sorted(i["crop_id"] for i in r2["items"]) == sorted(ids)


def test_bad_labels_and_duplicate_packages_are_refused(env):
    m, pkg, first = pilot(env)
    for bad in ("", "x" * 13, "!!!"):
        with pytest.raises(wf.CropReviewError, match="label"):
            wf.build_batch_package(env.root, m["set_id"], 3, bad)
    second = wf.build_batch_package(env.root, m["set_id"], 3, "2")
    third = wf.build_batch_package(env.root, m["set_id"], 3, "3")
    assert second["package"]["package_id"] != third["package"]["package_id"]
    assert not {i["crop_id"] for i in second["package"]["items"]} & {i["crop_id"] for i in third["package"]["items"]}  # batches never overlap
    shown = [i["crop_id"] for i in second["package"]["items"]]
    assert shown != second["plan"]["chosen"]  # even a 3-crop batch is shown in a different order


def test_cli_builds_a_batch(env, capsys):
    m, pkg, first = pilot(env)
    capsys.readouterr()
    assert review_cli.main(["--out-root", env.root, "build-batch-package", "--size", "9", "--label", "2"]) == 0
    out = capsys.readouterr().out
    assert "blinded: True" in out and "visual groups covered: 9" in out and "overlap with earlier crops: 0" in out and "index.html" in out


# ----------------------------------------------------------------- the real batch-2 package (skipped if not created yet)
def test_real_batch2_package_is_consistent():
    root = wf.REAL_REVIEW_ROOT
    base = os.path.join(root, "package")
    pkgs = [p for p in (os.listdir(base) if os.path.isdir(base) else []) if "_b2_" in p]
    if not pkgs:
        pytest.skip("no real batch-2 package yet")
    sid = cand.latest_set_id(root)
    p = wf.load_package(root, pkgs[0])
    pilot_ids = {i["crop_id"] for i in wf.load_package(root, "pkg_cset_6ec0b49164e3_4c7aa342")["items"]}
    ids = [i["crop_id"] for i in p["items"]]
    assert len(ids) == len(set(ids)) == 25 and not set(ids) & pilot_ids
    assert p["blinded"] and p["training_eligible"] is False and p["review_round"] == 1
    assert wf.verify_audit(root, sid)["ok"]
