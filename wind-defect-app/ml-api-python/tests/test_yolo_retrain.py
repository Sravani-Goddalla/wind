"""US-GAN-06 dataset planning, synthetic share caps and run records. FAKE trainer only; no YOLO training is run.
TEST_ONLY caps are used in throw-away folders; no production cap exists."""
import json
import os
import shutil
import stat

import pytest

import gan_curation as gc
from conftest import NAMES, sha_file, write_holdout_manifest
from gan import cli, separation
from gan import yolo_retrain as yr
from test_gan_jobs import flaky_req, flaky_runner
from test_quality_gate import write_gt

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeTrainer(yr.Trainer):
    name = "fake"

    def __init__(self, target=None):
        self.target, self.calls = target, []

    def train(self, data_yaml, base_weights, out_dir, hyperparameters):
        self.calls.append((data_yaml, base_weights, hyperparameters))
        w = self.target or os.path.join(out_dir, "train", "weights", "best.pt")
        os.makedirs(os.path.dirname(w), exist_ok=True)
        with open(w, "ab") as f:
            f.write(b"fake candidate weights")
        return {"weights_path": w}


@pytest.fixture
def world(gan_env, tmp_path, monkeypatch):
    """4 authoritative real erosion images (1 box each), a locked hold-out, an eligible 4-image synthetic batch."""
    write_gt(gan_env, [{"id": f"real{i}"} for i in range(4)])
    write_holdout_manifest(gan_env.cfg, gan_env.imgs, [("zzz.png", "e" * 64)])
    m = flaky_runner(gan_env).execute(flaky_req(quantity=4))
    bdir = os.path.join(gan_env.root, m["batch_id"])
    real_eval = separation.evaluate_eligibility
    monkeypatch.setattr(separation, "evaluate_eligibility",
                        lambda d, lin, *a, **k: dict(real_eval(d, lin), training_eligible=True, reasons=[]) if d == bdir else real_eval(d, lin))
    w = tmp_path / "base.pt"
    w.write_bytes(b"base weights (TEST FIXTURE)")
    gan_env.cfg["retrain"] = dict(gan_env.cfg["retrain"], runs_dir=str(tmp_path / "yolo_runs"), base_weights=str(w),
                                  synthetic_share_caps={"TEST_ONLY": True, "erosion": 0.5})
    gan_env.cfg["annotation_workflow"]["anomaly_model"] = str(w)
    return gan_env, m, bdir, str(w)


def caps(env, c):
    env.cfg["retrain"]["synthetic_share_caps"] = c


# ------------------------------------------------------------------ caps
def test_configurable_per_class_cap(world):
    env, m, bdir, w = world
    p = yr.plan_dataset(env.cfg)
    assert p["status"] == "READY" and p["caps"] == {"erosion": 0.5} and p["caps_test_only"] is True
    e = p["per_class"]["erosion"]
    assert (p["real"]["train"], p["real"]["val"]) == (3, 1)  # 20% REAL validation split
    assert (e["real_instances"], e["synthetic_instances"], e["actual_share"], e["configured_cap"]) == (3, 3, 0.5, 0.5)
    assert len(p["synthetic"]["included_ids"]) == 3 and [x["reason"] for x in p["synthetic"]["excluded"]] == ["SYNTHETIC_SHARE_CAP"]
    caps(env, {"erosion": 0.25})
    p2 = yr.plan_dataset(env.cfg)
    assert p2["per_class"]["erosion"]["synthetic_instances"] == 1 and p2["per_class"]["erosion"]["actual_share"] == 0.25


def test_cap_enforcement_is_deterministic(world):
    env, m, bdir, w = world
    a, b = yr.plan_dataset(env.cfg), yr.plan_dataset(env.cfg)
    assert a["synthetic"]["included_ids"] == b["synthetic"]["included_ids"] and a["dataset_version"] == b["dataset_version"]
    env.cfg["retrain"]["seed"] = 7
    others = {tuple(yr.plan_dataset(env.cfg)["synthetic"]["included_ids"]) for env.cfg["retrain"]["seed"] in range(8)}
    assert len(others) > 1  # the seed changes which images are kept, not how many
    assert all(len(x) == 3 for x in others)


def test_missing_caps_block_mixed_dataset(world):
    env, m, bdir, w = world
    caps(env, {})
    p = yr.plan_dataset(env.cfg)
    assert p["status"] == "BLOCKED" and "SYNTHETIC_SHARE_NOT_CONFIGURED" in p["reasons"] and p["synthetic"]["included_ids"] == []
    caps(env, {"crack": 0.3})  # a cap for another class does not cover erosion
    p = yr.plan_dataset(env.cfg)
    assert p["status"] == "BLOCKED" and p["reasons"] == ["SYNTHETIC_SHARE_NOT_CONFIGURED"]


def test_no_production_cap_is_invented():
    assert gc.load_config(None, {})["retrain"]["synthetic_share_caps"] == {}
    assert gc.load_config(os.path.join(HERE, "gan_curation_config.json"))["retrain"]["synthetic_share_caps"] == {}


def test_real_only_dataset_can_be_planned(world):
    env, m, bdir, w = world
    caps(env, {})
    p = yr.plan_dataset(env.cfg, include_synthetic=False)
    assert p["status"] == "READY" and p["synthetic"]["included_ids"] == [] and p["per_class"]["erosion"]["actual_share"] == 0.0


# ------------------------------------------------------------------ eligibility and exclusions
def test_synthetic_eligibility_is_enforced(gan_env):
    write_gt(gan_env, [{"id": f"real{i}"} for i in range(4)])
    write_holdout_manifest(gan_env.cfg, gan_env.imgs, [("zzz.png", "e" * 64)])
    flaky_runner(gan_env).execute(flaky_req(quantity=2))
    gan_env.cfg["retrain"] = dict(gan_env.cfg["retrain"], synthetic_share_caps={"TEST_ONLY": True, "erosion": 0.5})
    p = yr.plan_dataset(gan_env.cfg)  # real eligibility: the batch is not training eligible
    assert "NO_TRAINING_ELIGIBLE_SYNTHETIC_DATA" in p["reasons"] and p["synthetic"]["eligible"] == 0
    assert any("QUALITY_GATE_NOT_PASSED" in r["reason"] for r in p["synthetic"]["rejected_batches"])


def test_demo_cyclegan_and_poc_data_are_excluded(world):
    env, m, bdir, w = world
    d = os.path.join(env.root, "cgdemo_forged")
    os.makedirs(os.path.join(d, "meta"))
    open(os.path.join(d, ".poc"), "w").write(json.dumps({"purpose": "DEMO_EXPERIMENT_ONLY"}))
    shutil.copyfile(os.path.join(bdir, "batch_manifest.json"), os.path.join(d, "batch_manifest.json"))
    p = yr.plan_dataset(env.cfg)
    assert {"batch": "cgdemo_forged", "reason": "kind poc_working_data"} in p["synthetic"]["rejected_batches"]
    assert all(it["kind"] in ("real", "synthetic") and os.sep + "cgdemo_forged" + os.sep not in it["image"] for it in p["items"])
    assert all(it.get("batch_id") in (None, m["batch_id"]) for it in p["items"])


def test_holdout_and_synthetic_content_excluded_from_real_pool(world):
    env, m, bdir, w = world
    gt = env.cfg["annotation_workflow"]["ground_truth_dir"]
    man = json.load(open(os.path.join(gt, "export_manifest.json")))
    syn = os.path.join(bdir, "images", sorted(os.listdir(os.path.join(bdir, "images")))[0])
    shutil.copyfile(syn, os.path.join(gt, "images", "copied.png"))
    open(os.path.join(gt, "labels", "copied.txt"), "w").write("2 0.5 0.5 0.2 0.2\n")
    man["files"]["copied"] = {"decision": "approved", "label": "copied.txt", "image": "copied.png", "boxes": 1,
                              "label_sha256": sha_file(os.path.join(gt, "labels", "copied.txt")),
                              "image_sha256": sha_file(os.path.join(gt, "images", "copied.png"))}
    json.dump(man, open(os.path.join(gt, "export_manifest.json"), "w"))
    write_holdout_manifest(env.cfg, gt, [("images/real0.png", man["files"]["real0"]["image_sha256"])])
    rp = yr.real_pool(env.cfg, NAMES)
    assert {i["id"] for i in rp["items"]} == {"real1", "real2", "real3"}
    assert rp["excluded"] == {"locked_holdout_image": 1, "synthetic_content": 1}


def test_dataset_version_changes_with_content_and_caps(world):
    env, m, bdir, w = world
    v1 = yr.plan_dataset(env.cfg)["dataset_version"]
    caps(env, {"TEST_ONLY": True, "erosion": 0.25})
    assert yr.plan_dataset(env.cfg)["dataset_version"] != v1
    assert yr.plan_dataset(env.cfg)["dataset_version"].startswith("ds-")


# ------------------------------------------------------------------ POC pseudo-label contract
def test_poc_pseudo_label_contract(world, tmp_path):
    env, m, bdir, w = world
    good = {"id": "p1", "kind": "real", "image": str(tmp_path / "p1.png"), "image_sha256": "a" * 64, "label": "x",
            "label_sha256": "b" * 64, "instances": {2: 1}, "label_status": "POC_PSEUDO_LABEL_NOT_GROUND_TRUTH",
            "provenance": {"source": "s", "created_by": "c", "created_at": "t", "reason": "r"}}
    assert yr.validate_poc_items([good]) == []
    assert yr.validate_poc_items([dict(good, label_status="AUTHORITATIVE_GROUND_TRUTH")])
    assert yr.validate_poc_items([dict(good, provenance={})])
    with pytest.raises(yr.RetrainError, match="PRODUCTION never accepts"):
        yr.plan_dataset(env.cfg, yr.PRODUCTION, poc_items=[good])
    p = yr.plan_dataset(env.cfg, yr.POC_DEMO, poc_items=[good, dict(good, id="p2", image_sha256="c" * 64)])
    assert p["real"]["label_status"] == "POC_PSEUDO_LABEL_NOT_GROUND_TRUTH" and p["synthetic"]["included_ids"] == []
    assert yr.plan_dataset(env.cfg, yr.POC_DEMO)["reasons"] == ["NO_POC_DEMO_DATA"]
    src = open(yr.__file__, encoding="utf-8").read()
    assert "POC_PSEUDO_LABEL_NOT_GROUND_TRUTH" in src and "write_bytes" not in src  # this module writes no pseudo labels


# ------------------------------------------------------------------ run record and weights
def test_run_record_is_immutable_and_candidate_not_promoted(world):
    env, m, bdir, w = world
    plan = yr.plan_dataset(env.cfg)
    t = FakeTrainer()
    rec = yr.run_training(env.cfg, plan, t, run_id="yr_test_1")
    on_disk = json.load(open(rec["path"]))
    for f in yr.RUN_RECORD_FIELDS:
        assert f in on_disk, f
    assert on_disk["status"] == "CANDIDATE_NOT_PROMOTED" and on_disk["candidate_model_version"].startswith("candidate-yr_test_1-")
    assert on_disk["dataset_version"] == plan["dataset_version"] and on_disk["synthetic_caps"] == {"erosion": 0.5}
    assert on_disk["actual_synthetic_shares"]["erosion"] == 0.5 and on_disk["base_weights_sha256"] == sha_file(w)
    assert on_disk["hyperparameters"]["device"] == "cpu" and on_disk["run_mode"] == "PRODUCTION"
    assert not os.access(rec["path"], os.W_OK)
    y = t.calls[0][0]
    text = open(y).read()
    assert "val: images/val" in text and "hold-out" in text
    with pytest.raises(yr.RetrainError, match="exists"):
        yr.run_training(env.cfg, plan, FakeTrainer(), run_id="yr_test_1")


def test_production_weights_are_never_modified(world):
    env, m, bdir, w = world
    plan = yr.plan_dataset(env.cfg)
    before = sha_file(w)
    with pytest.raises(yr.RetrainError, match="production weights"):
        yr.run_training(env.cfg, plan, FakeTrainer(target=w), run_id="yr_bad")  # trainer tries to write the base file
    with open(w, "wb") as f:
        f.write(b"base weights (TEST FIXTURE)")  # restore the throw-away fixture
    assert sha_file(w) == before
    assert os.path.normcase(os.path.abspath(os.path.join(HERE, "best_data_patch_v8s.pt"))) in yr.protected_weights(env.cfg)


def test_blocked_plan_cannot_train(world):
    env, m, bdir, w = world
    caps(env, {})
    with pytest.raises(yr.RetrainError, match="BLOCKED"):
        yr.run_training(env.cfg, yr.plan_dataset(env.cfg), FakeTrainer())


def test_yolo_run_copies_are_never_real_data(world, tmp_path):
    p = str(tmp_path / "gan_data" / "yolo_runs" / "r" / "dataset" / "images" / "train" / "real_x.png")
    assert gc.is_derived_working_data(p) and gc.is_synthetic(p)


# ------------------------------------------------------------------ real repository (READ-ONLY)
def test_real_retrain_plan_reports_blockers_read_only(capsys):
    before = {p: sha_file(os.path.join(HERE, p)) for p in ("best_data_patch_v8s.pt", "parts_model.pt", "gan_curation_config.json")}
    cfg = gc.load_config(os.path.join(HERE, "gan_curation_config.json"))
    p = yr.plan_dataset(cfg)
    assert p["status"] == "BLOCKED"
    assert {"NO_AUTHORITATIVE_REAL_TRAINING_DATA", "HOLDOUT_NOT_AVAILABLE", "SYNTHETIC_SHARE_NOT_CONFIGURED",
            "NO_TRAINING_ELIGIBLE_SYNTHETIC_DATA"} <= set(p["reasons"])
    assert cli.main(["--config", os.path.join(HERE, "gan_curation_config.json"), "retrain-plan"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["status"] == "BLOCKED" and "HOLDOUT_NOT_AVAILABLE" in out["reasons"]
    assert cli.main(["--config", os.path.join(HERE, "gan_curation_config.json"), "evaluate"]) == 2
    assert json.loads(capsys.readouterr().out)["reasons"] == ["HOLDOUT_NOT_AVAILABLE"]
    assert not os.path.exists(os.path.join(HERE, "gan_data", "yolo_runs"))
    assert before == {p: sha_file(os.path.join(HERE, p)) for p in before}
