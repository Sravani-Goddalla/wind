"""US-GAN-05 synthetic registry and hold-out hardening. Hermetic except the READ-ONLY real-repository checks."""
import json
import os
import shutil

import numpy as np
import pytest

import gan_curation as gc
from conftest import sha_file, write_png
from gan import synthetic_registry as sr
from test_gan_jobs import flaky_req, flaky_runner
from test_gan_separation import make_legacy_batch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_SYN = os.path.join(HERE, "gan_data", "synthetic")
REAL_POC = os.path.join(HERE, "gan_data", "cyclegan_poc")


def tree(root):
    return {os.path.relpath(os.path.join(a, f), root): sha_file(os.path.join(a, f))
            for a, _, fs in os.walk(root) for f in fs} if os.path.isdir(root) else {}


def make_poc_run(tmp, frame_sha="a" * 64, name="infer_test_run"):
    """A CycleGAN-PoC-shaped inference run (test fixture; no model is run)."""
    run = tmp / "cyclegan_poc" / name
    (run / "outputs").mkdir(parents=True)
    (run / "meta").mkdir()
    stem = "testA_0123456789abcdef__cyclegan_fakeB"
    write_png(str(run / "outputs" / (stem + ".png")), np.random.default_rng(3).integers(0, 255, (32, 32, 3), dtype=np.uint8))
    sha = sha_file(str(run / "outputs" / (stem + ".png")))
    json.dump({"run_id": name, "synthetic": True, "generator": "CycleGAN", "repository_commit": "c0ffee",
               "checkpoint": {"sha256": "b" * 64}, "label_source": "none",
               "source_image": {"path": str(tmp / "stage0" / "testA_0123.png"), "original_source_frame_sha256": frame_sha}},
              open(run / "meta" / (stem + ".json"), "w"))
    json.dump({"run_id": name, "outputs": [{"file": f"outputs/{stem}.png", "sha256": sha}], "label_source": "none"},
              open(run / "poc_infer_manifest.json", "w"))
    return str(tmp / "cyclegan_poc"), str(run / "outputs" / (stem + ".png"))


@pytest.fixture
def world(gan_env, tmp_path):
    m = flaky_runner(gan_env).execute(flaky_req(quantity=2))
    legacy = make_legacy_batch(gan_env, source=gan_env.frames[0], n=2)
    poc_root, poc_img = make_poc_run(tmp_path)
    reg = sr.build_registry(synthetic_root=gan_env.root, poc_root=poc_root)
    return gan_env, m, legacy, poc_root, poc_img, reg


# ------------------------------------------------------------------ lineage
def test_procedural_v2_has_complete_native_lineage(world):
    env, m, legacy, poc_root, poc_img, reg = world
    v2 = [r for r in reg.records if r["kind"] == "procedural-v2"]
    assert len(v2) == 2
    for r in v2:
        meta = json.load(open(os.path.join(env.root, m["batch_id"], "meta", r["synthetic_id"] + ".json")))
        assert r["synthetic"] is True and r["lineage_status"] == "COMPLETE" and r["derived_fields"] == []
        assert (r["batch_id"], r["generator_name"], r["generator_version"]) == (m["batch_id"], "flaky", "v1")
        assert r["source_frame"] == meta["source_frame"] and r["source_frame_sha256"] == meta["source_frame_sha256"]
        assert r["image_sha256"] == meta["image_sha256"] == sha_file(r["image_path"])


def test_procedural_v1_lineage_is_derived_and_marked(world):
    env, m, legacy, poc_root, poc_img, reg = world
    v1 = [r for r in reg.records if r["kind"] == "procedural-v1"]
    assert len(v1) == 2
    for r in v1:
        assert r["generator_name"] == "procedural" and r["generator_version"] == "v1" and r["batch_id"] == os.path.basename(legacy)
        assert r["source_frame_sha256"] == env.shas[0] and r["lineage_status"] == "DERIVED"
        assert set(r["derived_fields"]) == {"generator_name", "generator_version", "source_frame_sha256"}
        assert "not recorded at generation" in r["derivation_notes"]["source_frame_sha256"]
        assert "batch_id" not in r["derived_fields"] and "source_frame" not in r["derived_fields"]  # recorded natively


def test_cyclegan_lineage_is_normalized(world):
    env, m, legacy, poc_root, poc_img, reg = world
    (r,) = [r for r in reg.records if r["kind"] == "cyclegan-poc"]
    assert r["batch_id"] == "infer_test_run" and r["generator_name"] == "CycleGAN"
    assert r["generator_version"] == "repo-commit:c0ffee+checkpoint-sha256:" + "b" * 64
    assert r["source_frame_sha256"] == "a" * 64 and "source_frame_sha256" not in r["derived_fields"]
    assert {"batch_id", "generator_name", "generator_version", "source_frame"} == set(r["derived_fields"])
    assert r["lineage_status"] == "DERIVED" and r["image_sha256"] == sha_file(poc_img)


def test_unregistered_image_under_synthetic_root_is_still_synthetic(world, tmp_path):
    env, m, legacy, poc_root, poc_img, reg = world
    d = os.path.join(env.root, "loose_dir", "images")
    os.makedirs(d)
    write_png(os.path.join(d, "frame.png"), np.full((8, 8, 3), 7, np.uint8))
    reg2 = sr.build_registry(synthetic_root=env.root, poc_root=poc_root)
    r = reg2.lookup_sha256(sha_file(os.path.join(d, "frame.png")))
    assert r["kind"] == "unregistered_synthetic_root" and r["lineage_status"] == "PARTIAL" and r["synthetic"] is True
    assert "generator_version" in r["missing_fields"]


# ------------------------------------------------------------------ lookup
def test_renamed_copy_is_found_by_sha256(world, tmp_path):
    env, m, legacy, poc_root, poc_img, reg = world
    src = next(r for r in reg.records if r["kind"] == "procedural-v2")
    copy = tmp_path / "elsewhere" / "DJI_0042.png"
    copy.parent.mkdir()
    shutil.copyfile(src["image_path"], copy)
    assert gc.is_synthetic(str(copy)) is False  # name / folder / sidecar rules cannot see it ...
    assert reg.is_known_synthetic(sha_file(str(copy))) and reg.lookup_sha256(sha_file(str(copy)))["synthetic_id"] == src["synthetic_id"]
    assert sr.is_synthetic_file(str(copy), reg).startswith("SYNTHETIC_CONTENT:")  # ... the content hash can
    assert reg.lookup_sha256("0" * 64) is None and sr.is_known_synthetic("0" * 64, reg) is False


def test_registry_construction_is_read_only(world):
    env, m, legacy, poc_root, poc_img, reg = world
    before = (tree(env.root), tree(poc_root))
    for _ in range(2):
        sr.build_registry(synthetic_root=env.root, poc_root=poc_root).lineage_report()
    assert (tree(env.root), tree(poc_root)) == before


def test_new_synthetic_batch_automatically_appears(world):
    env, m, legacy, poc_root, poc_img, reg = world
    n = len(reg.records)
    m2 = flaky_runner(env).execute(flaky_req(quantity=1, batch_seed=99))
    reg2 = sr.build_registry(synthetic_root=env.root, poc_root=poc_root)
    assert len(reg2.records) == n + 1 and any(r["batch_id"] == m2["batch_id"] for r in reg2.records)


def test_lineage_report_counts(world):
    env, m, legacy, poc_root, poc_img, reg = world
    rep = reg.lineage_report()
    assert rep["all_flagged_synthetic"] is True and rep["images"] == len(reg.records)
    assert rep["by_kind"]["procedural-v2"]["COMPLETE"] == 2 and rep["by_kind"]["procedural-v1"]["DERIVED"] == 2
    assert rep["by_kind"]["cyclegan-poc"]["DERIVED"] == 1


def test_real_registry_read_only():
    before = (tree(REAL_SYN), tree(REAL_POC))
    reg = sr.build_registry()
    rep = reg.lineage_report()
    k = rep["by_kind"]
    assert k["procedural-v2"]["images"] == k["procedural-v2"]["COMPLETE"] == 6
    assert k["procedural-v1"]["images"] == 110 and k["cyclegan-poc"]["images"] >= 2  # smoke + any demo outputs
    assert k["cyclegan-poc"]["images"] == k["cyclegan-poc"]["DERIVED"]
    assert rep["all_flagged_synthetic"] is True
    for r in reg.records:
        assert r["synthetic"] is True and len(r["image_sha256"]) == 64
    assert (tree(REAL_SYN), tree(REAL_POC)) == before


# ------------------------------------------------------------------ hold-out hardening
def _copies(world, tmp_path):
    env, m, legacy, poc_root, poc_img, reg = world
    real_dir = tmp_path / "real_pool"
    real_dir.mkdir()
    v2 = next(r for r in reg.records if r["kind"] == "procedural-v2")
    renamed = real_dir / "frame_0007.png"  # renamed exact copy
    shutil.copyfile(v2["image_path"], renamed)
    stripped = real_dir / os.path.basename(v2["image_path"])[len("syn_"):]  # syn_ prefix removed
    shutil.copyfile(v2["image_path"], stripped)
    nosidecar = real_dir / "legacy_copy.png"  # synthetic image without any sidecar metadata
    leg = next(r for r in reg.records if r["kind"] == "procedural-v1")
    shutil.copyfile(leg["image_path"], nosidecar)
    real = real_dir / "real_frame.png"
    shutil.copyfile(env.frames[1], real)
    return reg, str(real_dir), [str(renamed), str(stripped), str(nosidecar)], str(real)


def test_holdout_members_reject_synthetic_content(world, tmp_path):
    reg, real_dir, bad, real = _copies(world, tmp_path)
    for p in bad:
        assert gc.is_synthetic(p) is False
        with pytest.raises(gc.HoldoutViolation, match="Synthetic"):
            gc.assert_valid_holdout_members([real, p], registry=reg)
    gc.assert_valid_holdout_members([real], registry=reg)  # genuine real image accepted


def test_create_holdout_rejects_synthetic_content(world, tmp_path):
    reg, real_dir, bad, real = _copies(world, tmp_path)
    cfg = gc.load_config(None, {})
    for p in bad:
        recs = [{"file": os.path.basename(p), "synthetic": False, "status": "defective", "annotation_status": "ground_truth",
                 "defect_classes": ["erosion"]}]
        with pytest.raises(gc.HoldoutViolation, match="synthetic content"):
            gc.create_holdout(recs, real_dir, ["erosion"], cfg, str(tmp_path / "out"), registry=reg)
    assert not os.path.exists(tmp_path / "out" / gc.HOLDOUT_MANIFEST)


def test_verify_holdout_flags_synthetic_content(world, tmp_path):
    reg, real_dir, bad, real = _copies(world, tmp_path)
    items = [{"file": os.path.basename(p), "sha256": sha_file(p)} for p in bad + [real]]
    probs = gc.verify_holdout({"root": real_dir, "images": items}, registry=reg)
    assert len(probs) == 3 and all("synthetic content" in p for p in probs)
    assert gc.verify_holdout({"root": real_dir, "images": items[-1:]}, registry=reg) == []
