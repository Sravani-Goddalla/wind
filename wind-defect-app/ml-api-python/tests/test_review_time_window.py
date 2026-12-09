"""Time-window batches ("every eligible new crop between START and END seconds of the clip"). Hermetic: throw-away workspace.

The fixture frames carry no vlcsnap timestamps, so clip time is assigned per visual group by monkeypatching crop_clip_time."""
import json
import os
import re
import pytest
from gan.review import candidates as cand
from gan.review import cli as review_cli
from gan.review import workflow as wf
from test_crop_review import build, env, frame_template, template  # noqa: F401  (shared fixtures/helpers)
from test_review_batch import DOMAIN_DIRS, manifest, pilot


@pytest.fixture
def timed(env, monkeypatch):
    """Group k (in sorted group-id order) is at k*10 seconds; returns (env, m, first, by, group_time)."""
    m, pkg, first = pilot(env)
    by = manifest(env, m)
    groups = sorted({r["visual_group_id"] for r in by.values()})
    gt = {g: 10.0 * k for k, g in enumerate(groups)}
    monkeypatch.setattr(wf, "clip_start_seconds", lambda manifest: 0.0)
    monkeypatch.setattr(wf, "crop_clip_time", lambda manifest, crop: gt[crop["visual_group_id"]])
    return env, m, first, by, gt


def test_time_window_limits_the_pool_and_counts_what_it_left_out(timed):
    env, m, first, by, gt = timed
    p = wf.plan_new_batch(env.root, m["set_id"], None, time_window_s=(20, 50))
    assert p["chosen"] and all(20 <= gt[by[c]["visual_group_id"]] <= 50 for c in p["chosen"])
    new = [c for c in by if c not in first]
    inside = [c for c in new if 20 <= gt[by[c]["visual_group_id"]] <= 50]
    assert p["pool_size"] == len(inside) and p["new_crops_outside_time_window"] == len(new) - len(inside)
    assert p["time_window_s"] == [20, 50] and all(c["clip_time_s"] is not None for c in p["checks"])
    assert not set(p["chosen"]) & set(first)


def test_all_eligible_never_forces_in_a_same_view_near_duplicate(timed):
    env, m, first, by, gt = timed
    p = wf.plan_new_batch(env.root, m["set_id"], None, time_window_s=(0, 1000))
    left = {x["crop_id"] for x in p["left_out_as_near_duplicates"]}
    assert p["fill_all_eligible"] is True and p["same_view_near_duplicates_taken"] == 0 and left
    assert set(p["chosen"]) | left == {c for c in by if c not in first} and not set(p["chosen"]) & left
    assert all(x["reasons"] for x in p["left_out_as_near_duplicates"])
    for c in p["checks"]:
        assert c["same_view_near_duplicates"] == [] and c["taken_despite_same_view_near_duplicate"] is False


def test_an_empty_window_builds_nothing(timed):
    env, m, first, by, gt = timed
    before = sorted(os.listdir(os.path.join(env.root, "package")))
    with pytest.raises(wf.CropReviewError, match="no eligible"):
        wf.build_batch_package(env.root, m["set_id"], None, "3", time_window_s=(5000, 6000))
    assert sorted(os.listdir(os.path.join(env.root, "package"))) == before
    with pytest.raises(wf.CropReviewError, match="start"):
        wf.plan_new_batch(env.root, m["set_id"], None, time_window_s=(50, 20))


def test_frames_without_timestamps_cannot_be_windowed(env):
    m, pkg, first = pilot(env)
    with pytest.raises(wf.CropReviewError, match="timestamps"):
        wf.plan_new_batch(env.root, m["set_id"], None, time_window_s=(0, 10))


def test_time_window_package_is_blinded_and_hides_time_frames_and_groups(timed):
    env, m, first, by, gt = timed
    res = wf.build_batch_package(env.root, m["set_id"], None, "3", time_window_s=(20, 50))
    p, pdir = res["package"], res["package_dir"]
    page = open(os.path.join(pdir, "index.html"), encoding="utf-8").read()
    items = json.load(open(os.path.join(pdir, "review_items.json"), encoding="utf-8"))["items"]
    facing = (page + json.dumps(items)).lower()
    everything = facing + open(os.path.join(pdir, "README.txt"), encoding="utf-8").read().lower()
    for c in p["items"]:
        r = by[c["crop_id"]]
        assert r["frame_name"].lower() not in everything and r["visual_group_id"].lower() not in everything
    for hidden in ("clip_time", "time_window", "seconds", "timestamp"):
        assert hidden not in everything, hidden
    for hidden in ("confidence", "predict", "yolo"):  # the README only says predictions are NOT shown
        assert hidden not in facing, hidden
    assert all(set(i) == {"crop_id", "crop_image", "context_image", "crop_size"} and i["crop_size"] == 512 for i in items)
    radios = re.findall(r"<input type='radio' name='v_(CRP-[0-9a-f]+)' value='([a-z_]+)'", page)
    assert {v for _, v in radios} == set(wf.VERDICTS) and len(radios) == 5 * p["crop_count"]
    assert p["training_eligible"] is False and p["evidence_level_while_guideline_pending"] == "PILOT_NOT_VERIFIED"
    ev = [e for e in wf.audit_log(env.root).events() if e.get("package_id") == p["package_id"]]
    assert len(ev) == 1 and ev[0]["time_window_s"] == [20, 50] and not any(e.get("type") == wf.EVENT_REVIEW for e in ev)
    assert not any(d.lower() in DOMAIN_DIRS for _, ds, _ in os.walk(env.root) for d in ds)


def test_cli_all_eligible_with_time_window(timed, capsys):
    env, m, first, by, gt = timed
    assert review_cli.main(["--out-root", env.root, "build-batch-package", "--all-eligible", "--time-window", "20", "50",
                            "--label", "3"]) == 0
    out = capsys.readouterr().out
    assert "time window [20.0, 50.0]" in out and "index.html" in out
    with pytest.raises(SystemExit):
        review_cli.main(["--out-root", env.root, "build-batch-package", "--size", "3", "--all-eligible", "--label", "4"])
