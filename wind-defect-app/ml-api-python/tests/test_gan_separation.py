import json
import os

import numpy as np
import pytest

import gan_curation as gc
from conftest import NAMES, make_frame, sha_file, write_holdout_manifest, write_png, write_suggestion  # noqa: E402
from gan import cli, separation, settings
from gan.hints import StaticHints
from gan.jobs import BatchRunner
from gan.models import BatchRequest, SeparationViolation
from test_gan_jobs import OK, flaky_req, flaky_runner

DEV = dict(generator="procedural-v2", target_class="erosion", component="blade", development_only=True,
           quantity=3, batch_seed=42)


def req(**over):
    return BatchRequest(**dict(DEV, **over))


def tree(root):
    return {os.path.relpath(os.path.join(a, f), root): sha_file(os.path.join(a, f))
            for a, _, fs in os.walk(root) for f in fs}


def make_legacy_batch(env, name="20261104_000000_aaaaaa", source=None, n=3):
    """A procedural-v1 style batch (what gan_synth.py wrote): images/labels/meta + data.yaml, no manifest."""
    d = os.path.join(env.root, name)
    for sub in ("images", "labels", "meta"):
        os.makedirs(os.path.join(d, sub))
    for i in range(n):
        sid = f"syn_{name}_{i:04d}"
        write_png(os.path.join(d, "images", sid + ".png"), np.full((32, 32, 3), 9 + i, np.uint8))
        open(os.path.join(d, "labels", sid + ".txt"), "w").write("2 0.5 0.5 0.1 0.1\n")
        json.dump({"synthetic": True, "image_id": sid, "batch_id": name, "generator": "procedural-v1", "seed": 7,
                   "defect_class": "erosion", "source_frame": source or env.frames[0], "created": "2026-11-04T22:51:08",
                   "field_conditions": []}, open(os.path.join(d, "meta", sid + ".json"), "w"))
    open(os.path.join(d, "data.yaml"), "w").write("# SYNTHETIC\npath: x\ntrain: images\nval: images\nnames:\n  0: crack\n")
    return d


# ------------------------------------------------------------------ legacy quarantine
def test_legacy_inventory_is_read_only_and_quarantined(gan_env):
    d = make_legacy_batch(gan_env)
    before = tree(d)
    inv = separation.legacy_inventory(gan_env.cfg)
    assert tree(d) == before and sorted(os.listdir(d)) == ["data.yaml", "images", "labels", "meta"]
    assert len(inv) == 1
    b = inv[0]
    assert b["generator"] == "procedural-v1" and b["status"] == "QUARANTINED_LEGACY"
    assert b["training_eligible"] is False and b["evaluation_eligible"] is False
    assert b["images"] == 3 and b["classes"] == {"erosion": 3} and b["masks_saved"] is False
    assert b["components_recorded"] is False and b["val_points_at_synthetic_images"] is True
    assert "yolo_training" in b["forbidden_uses"] and "real_holdout" in b["forbidden_uses"]
    assert "customer_turbine_inspection_evidence" in b["forbidden_uses"]
    assert "smoke_tests" in b["allowed_uses"] and "regression_tests" in b["allowed_uses"]
    assert b["holdout_validation_status"] == "HOLDOUT_NOT_AVAILABLE"


def test_legacy_batches_are_never_eligible_even_with_a_holdout(gan_env):
    d = make_legacy_batch(gan_env)
    write_holdout_manifest(gan_env.cfg, gan_env.imgs, [("frame2.png", gan_env.shas[2])])
    e = separation.evaluate_eligibility(d, separation.load_holdout_lineage(gan_env.cfg))
    assert e["kind"] == "legacy" and e["training_eligible"] is False and e["evaluation_eligible"] is False
    assert e["reasons"] == ["QUARANTINED_LEGACY"]


def test_legacy_inventory_ignores_v2_batches_and_cli_prints_it(gan_env, capsys):
    make_legacy_batch(gan_env)
    BatchRunner(gan_env.cfg).execute(req(quantity=1))
    cfgp = gan_env.tmp / "c.json"
    cfgp.write_text(json.dumps({k: v for k, v in gan_env.cfg.items() if not k.startswith("_")}))
    assert cli.main(["--config", str(cfgp), "legacy-inventory"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert len(out) == 1 and out[0]["status"] == "QUARANTINED_LEGACY"


def test_legacy_batches_cannot_be_quarantined_by_writing(gan_env):
    d = make_legacy_batch(gan_env)
    with pytest.raises(SeparationViolation, match="read-only"):
        separation.quarantine_batch(d, [])


# ------------------------------------------------------------------ hold-out: not available
def test_holdout_not_available_is_never_reported_as_pass(gan_env):
    m = BatchRunner(gan_env.cfg).execute(req())
    assert m["holdout_validation_status"] == "HOLDOUT_NOT_AVAILABLE"
    assert m["holdout_conflicts"] == [] and m["holdout_manifest"] is None
    e = separation.evaluate_eligibility(os.path.join(gan_env.root, m["batch_id"]),
                                        separation.load_holdout_lineage(gan_env.cfg))
    assert e["training_eligible"] is False and "HOLDOUT_NOT_AVAILABLE" in e["reasons"]


# ------------------------------------------------------------------ hold-out: generation-time exclusion
def test_holdout_frames_are_never_used_as_sources(gan_env):
    write_holdout_manifest(gan_env.cfg, gan_env.imgs, [("frame0.png", gan_env.shas[0])])
    m = BatchRunner(gan_env.cfg).execute(req(quantity=6))
    assert m["holdout_validation_status"] == "PASS" and m["status"] == "COMPLETED"
    assert m["source_eligibility"]["excluded_holdout"] == 1 and m["source_eligibility"]["eligible"] == 2
    assert gan_env.shas[0] not in [s["sha256"] for s in m["source_frames"]]
    assert gan_env.frames[0] not in [s["path"] for s in m["source_frames"]]
    assert m["holdout_manifest"].endswith("holdout_manifest.json")


def test_holdout_frame_is_excluded_by_path_even_if_the_hash_differs(gan_env):
    write_holdout_manifest(gan_env.cfg, gan_env.imgs, [("frame1.png", "f" * 64)])  # stale hash, right path
    m = BatchRunner(gan_env.cfg).execute(req(quantity=6))
    assert gan_env.frames[1] not in [s["path"] for s in m["source_frames"]]
    assert m["source_eligibility"]["excluded_holdout"] == 1


def test_all_frames_in_holdout_leaves_no_sources(gan_env):
    write_holdout_manifest(gan_env.cfg, gan_env.imgs, [(f"frame{i}.png", s) for i, s in enumerate(gan_env.shas)])
    m = BatchRunner(gan_env.cfg).execute(req())
    assert m["status"] == "FAILED" and m["error"].startswith("NO_ELIGIBLE_SOURCES") and m["produced_quantity"] == 0
    assert m["source_eligibility"]["excluded_holdout"] == 3


# ------------------------------------------------------------------ hold-out created later
def test_holdout_created_later_quarantines_conflicting_batches(gan_env):
    runner = BatchRunner(gan_env.cfg)
    m = runner.execute(req(quantity=3))
    bdir = os.path.join(gan_env.root, m["batch_id"])
    assert m["holdout_validation_status"] == "HOLDOUT_NOT_AVAILABLE"
    victim = m["source_frames"][0]
    before = tree(bdir)

    hold = write_holdout_manifest(gan_env.cfg, gan_env.imgs, [(os.path.basename(victim["path"]), victim["sha256"])])
    res = separation.scan_after_holdout(gan_env.cfg, hold, quarantine=True)
    assert res["quarantined"] == [m["batch_id"]] and res["conflicts"][0]["conflicts"][0]["matched_by"] == "sha256"
    q = json.load(open(os.path.join(bdir, "QUARANTINE.json")))
    assert q["status"] == "SOURCE_HOLDOUT_CONFLICT" and q["training_eligible"] is False
    after = tree(bdir)
    assert {k: v for k, v in after.items() if k != "QUARANTINE.json"} == before  # manifest/images untouched
    e = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(gan_env.cfg))
    assert e["training_eligible"] is False and "SOURCE_HOLDOUT_CONFLICT" in e["reasons"]
    again = separation.scan_after_holdout(gan_env.cfg, hold, quarantine=True)  # idempotent
    assert again["quarantined"] == [m["batch_id"]]


def test_scan_without_quarantine_only_reports(gan_env):
    m = BatchRunner(gan_env.cfg).execute(req(quantity=2))
    victim = m["source_frames"][0]
    hold = write_holdout_manifest(gan_env.cfg, gan_env.imgs, [(os.path.basename(victim["path"]), victim["sha256"])])
    res = separation.scan_after_holdout(gan_env.cfg, hold, quarantine=False)
    assert res["conflicts"] and res["quarantined"] == []
    assert not os.path.exists(os.path.join(gan_env.root, m["batch_id"], "QUARANTINE.json"))


def test_scan_reports_but_never_writes_into_legacy_batches(gan_env):
    d = make_legacy_batch(gan_env, source=gan_env.frames[2])
    before = tree(d)
    hold = write_holdout_manifest(gan_env.cfg, gan_env.imgs, [("frame2.png", gan_env.shas[2])])
    res = separation.scan_after_holdout(gan_env.cfg, hold, quarantine=True)
    assert res["legacy_conflicts"] == [os.path.basename(d)] and res["quarantined"] == []
    assert tree(d) == before and not os.path.exists(os.path.join(d, "QUARANTINE.json"))


def test_batch_with_no_conflict_stays_clean_and_passes_the_dynamic_check(gan_env):
    runner = BatchRunner(gan_env.cfg)
    m = runner.execute(req(quantity=2))
    used = {s["sha256"] for s in m["source_frames"]}
    other = [(f"frame{i}.png", s) for i, s in enumerate(gan_env.shas) if s not in used]
    hold = write_holdout_manifest(gan_env.cfg, gan_env.imgs, other or [("zzz.png", "e" * 64)])
    assert separation.scan_after_holdout(gan_env.cfg, hold)["conflicts"] == []
    e = separation.evaluate_eligibility(os.path.join(gan_env.root, m["batch_id"]),
                                        separation.load_holdout_lineage(gan_env.cfg))
    assert "SOURCE_HOLDOUT_CONFLICT" not in e["reasons"] and "HOLDOUT_NOT_AVAILABLE" not in e["reasons"]
    assert "LICENSE_GATE_DEVELOPMENT_ONLY" in e["reasons"] and e["training_eligible"] is False


def test_eligibility_logic_is_not_constant_false(gan_env, monkeypatch):
    """An APPROVED generator, authoritative classes and a validated hold-out => eligible (never for evaluation)."""
    runner = flaky_runner(gan_env)
    m = runner.execute(flaky_req(quantity=2))
    write_holdout_manifest(gan_env.cfg, gan_env.imgs, [("zzz.png", "e" * 64)])
    bdir = os.path.join(gan_env.root, m["batch_id"])
    assert m["license_gate_status"] == "APPROVED" and m["production_use_allowed"] is True
    e = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(gan_env.cfg))
    assert e["training_eligible"] is False
    assert e["reasons"] == ["CLASS_MAPPING_NOT_PRODUCTION_APPROVED", "QUALITY_GATE_NOT_PASSED"]
    # US-GAN-03: the class mapping also needs a separate production approval. THROW-AWAY TEST FIXTURE in tmp only.
    from gan.synthetic_labels import mapping_hash
    h = mapping_hash(NAMES)
    with open(os.path.join(gan_env.ws, "class_mapping.json"), "w", encoding="utf-8") as f:
        json.dump({"names": NAMES, "mapping_hash": h, "approved_by": "tester", "production_approval": {
            "status": "APPROVED", "approved_by": "Test Fixture Owner", "approved_at": "2026-01-01T00:00:00+00:00",
            "evidence_reference": "TEST-FIXTURE-ONLY", "mapping_hash": h}}, f)
    e = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(gan_env.cfg))
    # US-GAN-04: without a PASSED quality gate the batch is still not eligible
    assert e["training_eligible"] is False and e["reasons"] == ["QUALITY_GATE_NOT_PASSED"]
    # the full gate flow (fake extractor, TEST_ONLY thresholds, SME review) is exercised in test_quality_gate.py; here a
    # current PASSED gate status is substituted to show that the remaining logic is not constant false
    import gan.quality_gate as qg
    passed = dict(qg.gate_status(bdir), reasons=[], passed=True, has_result=True, final_decision="PASSED")
    monkeypatch.setattr(qg, "gate_status", lambda d: passed)
    e = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(gan_env.cfg))
    assert e["training_eligible"] is True and e["reasons"] == [] and e["evaluation_eligible"] is False


def test_nonauthoritative_class_source_blocks_training_eligibility(gan_env):
    os.remove(os.path.join(gan_env.ws, "class_mapping.json"))
    runner = flaky_runner(gan_env)
    runner.checkpoint_loader = lambda p: dict(enumerate(NAMES))
    cfg = gan_env.cfg
    cfg["class_resolution"]["checkpoint"] = gan_env.imgs  # path must exist for the loader to be used
    m = runner.execute(flaky_req(quantity=1))
    assert m["class_source"]["type"] == "model_checkpoint" and m["class_source"]["authoritative"] is False
    assert "CLASS_SOURCE_NOT_AUTHORITATIVE" in m["eligibility_reasons"] and m["training_eligible"] is False


# ------------------------------------------------------------------ synthetic never enters the hold-out
def test_synthetic_images_are_rejected_from_the_holdout(gan_env):
    m = BatchRunner(gan_env.cfg).execute(req(quantity=2))
    d = os.path.join(gan_env.root, m["batch_id"])
    imgs = [os.path.join(d, "images", f) for f in os.listdir(os.path.join(d, "images"))]
    assert all(gc.is_synthetic(p) for p in imgs)
    with pytest.raises(gc.HoldoutViolation):
        gc.assert_valid_holdout_members(imgs)
    assert gc.list_real_images([gan_env.root], [".png"]) == []  # the real-image scan ignores synthetic data
    rec = {"file": os.path.relpath(imgs[0], gan_env.root), "synthetic": False, "low_quality": False,
           "status": "defective", "annotation_status": "ground_truth", "defect_classes": ["erosion"]}
    with pytest.raises(gc.HoldoutViolation):
        gc.create_holdout([rec], gan_env.root, NAMES, gan_env.cfg, str(gan_env.tmp / "o"))


def test_synthetic_files_are_not_picked_up_by_hash_guard_but_by_lineage(gan_env):
    """The hash guard cannot see derived crops; the lineage scan is what protects the hold-out."""
    m = BatchRunner(gan_env.cfg).execute(req(quantity=1))
    victim = m["source_frames"][0]
    hold = write_holdout_manifest(gan_env.cfg, gan_env.imgs, [(os.path.basename(victim["path"]), victim["sha256"])])
    d = os.path.join(gan_env.root, m["batch_id"])
    img = os.path.join(d, "images", os.listdir(os.path.join(d, "images"))[0])
    allowed, rejected = gc.guard_against_holdout([img], hold)
    assert allowed == [img] and rejected == []  # hash-based guard alone is blind to derivatives
    assert separation.find_conflicts(d, separation.lineage_from_manifest(hold))  # lineage is not


def test_curation_run_checks_lineage_when_a_holdout_exists(gan_env):
    m = BatchRunner(gan_env.cfg).execute(req(quantity=2))
    victim = m["source_frames"][0]
    write_holdout_manifest(gan_env.cfg, gan_env.imgs, [(os.path.basename(victim["path"]), victim["sha256"])])
    cfg = gan_env.cfg
    cfg["images_dir"], cfg["class_names"] = gan_env.imgs, NAMES
    report, _ = gc.run(cfg)
    assert report["synthetic_lineage"]["quarantined"] == [m["batch_id"]]
    assert os.path.exists(os.path.join(gan_env.root, m["batch_id"], "QUARANTINE.json"))


def test_curation_run_without_holdout_has_no_lineage_section(gan_env):
    cfg = gan_env.cfg
    cfg["images_dir"], cfg["class_names"] = gan_env.imgs, NAMES
    report, _ = gc.run(cfg)
    assert report["synthetic_lineage"] is None


# ------------------------------------------------------------------ write-location guards
def test_synthetic_root_cannot_overlap_real_ground_truth_or_annotation_dirs(gan_env):
    cfg = gan_env.cfg
    cfg["synthetic_generation"]["synthetic_root"] = os.path.join(gan_env.imgs, "synthetic")
    with pytest.raises(SeparationViolation, match="real source folder"):
        BatchRunner(cfg).submit(req())
    cfg["synthetic_generation"]["synthetic_root"] = str(gan_env.tmp)
    with pytest.raises(SeparationViolation):
        BatchRunner(cfg).submit(req())  # root contains the real folder
    cfg["synthetic_generation"]["synthetic_root"] = os.path.join(cfg["annotation_workflow"]["ground_truth_dir"], "s")
    with pytest.raises(SeparationViolation, match="ground truth"):
        BatchRunner(cfg).submit(req())
    cfg["synthetic_generation"]["synthetic_root"] = os.path.join(gan_env.ws, "s")
    with pytest.raises(SeparationViolation, match="annotation workspace"):
        BatchRunner(cfg).submit(req())


def test_outputs_must_stay_inside_the_synthetic_root(gan_env):
    with pytest.raises(SeparationViolation):
        separation.assert_inside_synthetic_root(gan_env.cfg, os.path.join(gan_env.imgs, "x.png"))
    separation.assert_inside_synthetic_root(gan_env.cfg, os.path.join(gan_env.root, "b", "images", "x.png"))


def test_static_hints_and_unreadable_sources_are_handled(gan_env, tmp_path):
    bad = os.path.join(gan_env.imgs, "broken.png")
    open(bad, "wb").write(b"not a png")
    hints = StaticHints({s: {"components": [{"class": "blade", "confidence": 0.9, "bbox_xyxy": [150, 100, 750, 620]}]}
                         for s in gan_env.shas})
    runner = BatchRunner(gan_env.cfg, hint_provider=hints)
    m = runner.execute(req(quantity=2))
    assert m["status"] == "COMPLETED"
    assert m["source_eligibility"]["considered"] == 4 and m["source_eligibility"]["excluded_no_component_hint"] == 1
    meta = json.load(open(os.path.join(gan_env.root, m["batch_id"], "meta", os.listdir(
        os.path.join(gan_env.root, m["batch_id"], "meta"))[0])))
    assert meta["component_hint"]["source"] == "static" and meta["component_source"] == "model_predicted_hint"
