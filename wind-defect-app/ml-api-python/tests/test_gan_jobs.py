import hashlib
import json
import os
import sys

import numpy as np
import pytest

import gan_curation as gc
from conftest import NAMES, sha_file  # noqa: E402
from gan import cli, separation
from gan.generators.base import SyntheticGenerator
from gan.generators.registry import GeneratorRegistry
from gan.jobs import ALLOWED, BatchRunner, JobStore, progress_percent
from gan.licensing import ApprovalRegistry
from gan.models import (BatchRequest, GenerationMode, GenerationResult, InvalidRequest, InvalidTransition,
                        JobStatus, ProvenanceError, SampleFailure)
from gan.provenance import (derive_seed, is_aware_iso, mask_to_box, rank_sources, sha256_array,
                            validate_batch_manifest, validate_image_metadata)

DEV = dict(generator="procedural-v2", target_class="erosion", component="blade", development_only=True)
OK = {"approved_by": "owner", "approved_at": "2026-01-01T00:00:00+00:00", "evidence": "test-only"}


def req(**over):
    d = dict(DEV, quantity=3, batch_seed=42)
    d.update(over)
    return BatchRequest(**d)


def make_flaky(fail=(), boom=()):
    class Flaky(SyntheticGenerator):
        name, version, technique = "flaky", "v1", "TEST_DOUBLE"
        generation_modes = (GenerationMode.MASK_GUIDED_SYNTHESIS,)
        fail_on, boom_on = set(fail), set(boom)

        @property
        def supported_classes(self):
            return tuple(NAMES)

        @property
        def supported_components(self):
            return ("blade",)

        def generate(self, r):
            if r.sample_index in self.fail_on:
                raise SampleFailure("injected failure", "INJECTED")
            if r.sample_index in self.boom_on:
                raise RuntimeError("boom")
            mask = np.zeros((64, 64), np.uint8)
            mask[10:40, 10:40] = 200
            return GenerationResult(np.array(r.image[:64, :64]), mask, r.target_class, r.component,
                                    {"test": True}, r.source, r.seed, GenerationMode.MASK_GUIDED_SYNTHESIS,
                                    [10, 10, 40, 40])
    return Flaky


def flaky_runner(env, fail=(), boom=(), approved=True):
    reg = GeneratorRegistry()
    reg.register(make_flaky(fail, boom))
    rec = {"license_status": "APPROVED", **OK} if approved else {"license_status": "UNKNOWN"}
    return BatchRunner(env.cfg, registry=reg, approvals=ApprovalRegistry.from_dict({"generators": {"flaky-v1": rec}}))


def flaky_req(**over):
    return BatchRequest(**dict(dict(generator="flaky-v1", target_class="erosion", component="blade", quantity=4,
                                    batch_seed=7), **over))


def read_job(env, batch_id):
    return json.load(open(os.path.join(env.root, batch_id, "job.json")))


# ------------------------------------------------------------------ state model
def test_transition_table_is_strict():
    assert ALLOWED[JobStatus.QUEUED] == {JobStatus.RUNNING, JobStatus.CANCELLED}
    assert ALLOWED[JobStatus.RUNNING] == {JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED}
    for terminal in (JobStatus.COMPLETED, JobStatus.FAILED, JobStatus.CANCELLED):
        assert ALLOWED[terminal] == set()


def test_job_store_transitions_and_rejections(tmp_path):
    store = JobStore(str(tmp_path))
    store.write({"batch_id": "b", "status": "QUEUED", "requested_quantity": 4, "produced_quantity": 0,
                 "failed_quantity": 0})
    with pytest.raises(InvalidTransition):
        store.transition(JobStatus.COMPLETED)  # QUEUED -> COMPLETED not allowed
    with pytest.raises(InvalidTransition):
        store.update_counts(1, 0, [])  # only while RUNNING
    store.transition(JobStatus.RUNNING)
    job = store.update_counts(2, 1, [{"sample_index": 1}])
    assert job["progress_percent"] == 75.0
    store.transition(JobStatus.COMPLETED)
    assert store.read()["progress_percent"] == 100.0
    for new in JobStatus:
        with pytest.raises(InvalidTransition):
            store.transition(new)


def test_progress_percent_is_derived_from_counts():
    assert progress_percent({"requested_quantity": 8, "produced_quantity": 3, "failed_quantity": 1}) == 50.0
    assert progress_percent({"requested_quantity": 0}) == 0.0


def test_submit_persists_queued_job_before_any_work(gan_env):
    runner = BatchRunner(gan_env.cfg)
    bid = runner.submit(req())
    job = read_job(gan_env, bid)
    assert job["status"] == "QUEUED" and job["requested_quantity"] == 3 and job["produced_quantity"] == 0
    assert job["failed_quantity"] == 0 and job["progress_percent"] == 0.0
    assert job["started_at"] is None and job["completed_at"] is None and job["error"] is None
    assert job["license_gate_status"] == "DEVELOPMENT_ONLY"
    assert not os.path.exists(os.path.join(gan_env.root, bid, "images"))
    with pytest.raises(FileNotFoundError):
        open(os.path.join(gan_env.root, bid, "batch_manifest.json"))


def test_requested_quantity_is_produced_and_job_completes(gan_env):
    runner = BatchRunner(gan_env.cfg)
    m = runner.execute(req(quantity=3))
    job = read_job(gan_env, m["batch_id"])
    assert job["status"] == "COMPLETED" and job["produced_quantity"] == 3 and job["failed_quantity"] == 0
    assert job["progress_percent"] == 100.0 and job["outcome"] == "FULL" and job["error"] is None
    assert job["started_at"] and job["completed_at"] and is_aware_iso(job["completed_at"])
    assert m["requested_quantity"] == m["produced_quantity"] == 3 and m["complete"] is True and m["shortfall"] == 0
    d = os.path.join(gan_env.root, m["batch_id"])
    for sub in ("images", "masks", "labels", "meta"):
        assert len(os.listdir(os.path.join(d, sub))) == 3


def test_progress_comes_from_persisted_job_data(gan_env):
    runner = BatchRunner(gan_env.cfg)
    seen = []

    def hook(e):
        j = read_job(gan_env, e["batch_id"])  # read the FILE, not the in-memory event
        seen.append((j["status"], j["produced_quantity"] + j["failed_quantity"], j["progress_percent"]))

    runner.execute(req(quantity=4), hook)
    assert [s[0] for s in seen] == ["RUNNING"] * 4
    assert [s[1] for s in seen] == [1, 2, 3, 4] and [s[2] for s in seen] == [25.0, 50.0, 75.0, 100.0]


# ------------------------------------------------------------------ failures / cancel
def test_failed_sample_is_recorded_not_silent_and_shortfall_is_explicit(gan_env):
    runner = flaky_runner(gan_env, fail={1})
    m = runner.execute(flaky_req(quantity=4))
    job = read_job(gan_env, m["batch_id"])
    assert m["requested_quantity"] == 4 and m["produced_quantity"] == 3 and m["failed_quantity"] == 1
    assert m["complete"] is False and m["shortfall"] == 1 and job["outcome"] == "PARTIAL"
    assert job["status"] == "COMPLETED"
    f = m["failures"][0]
    assert f["sample_index"] == 1 and f["attempts"][0]["reason"] == "INJECTED"
    assert len(f["attempts"]) == 3  # all three eligible frames were tried
    assert job["failures"] == m["failures"]
    ids = sorted(os.listdir(os.path.join(gan_env.root, m["batch_id"], "meta")))
    assert [i.rsplit("_", 1)[-1] for i in ids] == ["0000.json", "0002.json", "0003.json"]  # index gap kept


def test_unexpected_exception_is_recorded(gan_env):
    m = flaky_runner(gan_env, boom={0}).execute(flaky_req(quantity=2))
    assert m["failed_quantity"] == 1 and m["produced_quantity"] == 1
    a = m["failures"][0]["attempts"][0]
    assert a["reason"] == "UNEXPECTED_ERROR" and "RuntimeError: boom" in a["message"]


def test_all_samples_failing_marks_the_job_failed(gan_env):
    m = flaky_runner(gan_env, fail={0, 1}).execute(flaky_req(quantity=2))
    job = read_job(gan_env, m["batch_id"])
    assert m["status"] == "FAILED" and job["status"] == "FAILED" and job["outcome"] == "NONE"
    assert job["error"].startswith("NO_SAMPLES_PRODUCED") and m["produced_quantity"] == 0
    assert m["complete"] is False and m["training_eligible"] is False


def test_no_eligible_sources_fails_clearly(gan_env, tmp_path):
    for f in os.listdir(os.path.join(gan_env.ws, "suggestions")):
        os.remove(os.path.join(gan_env.ws, "suggestions", f))
    # keep one suggestion so the source folder can be derived, but with no blade hint
    sug = {"image_path": gan_env.frames[0], "image_sha256": gan_env.shas[0], "components": [], "defects": []}
    json.dump(sug, open(os.path.join(gan_env.ws, "suggestions", "x.json"), "w"))
    m = BatchRunner(gan_env.cfg).execute(req(quantity=2))
    assert m["status"] == "FAILED" and m["error"].startswith("NO_ELIGIBLE_SOURCES")
    assert read_job(gan_env, m["batch_id"])["status"] == "FAILED"


def test_cancel_queued_job(gan_env):
    runner = BatchRunner(gan_env.cfg)
    bid = runner.submit(req())
    assert runner.cancel(bid) == "CANCELLED"
    assert read_job(gan_env, bid)["status"] == "CANCELLED"
    with pytest.raises(InvalidTransition):
        runner.run(bid)
    with pytest.raises(InvalidTransition):
        runner.cancel(bid)


def test_cancel_running_job_stops_between_samples(gan_env):
    runner = BatchRunner(gan_env.cfg)

    def hook(e):
        if e["sample_index"] == 1:
            runner.cancel(e["batch_id"])

    m = runner.execute(req(quantity=5), hook)
    job = read_job(gan_env, m["batch_id"])
    assert m["status"] == "CANCELLED" and job["status"] == "CANCELLED"
    assert m["produced_quantity"] == 2 and m["complete"] is False and m["shortfall"] == 3
    assert len(os.listdir(os.path.join(gan_env.root, m["batch_id"], "images"))) == 2


def test_a_job_runs_only_once(gan_env):
    runner = BatchRunner(gan_env.cfg)
    m = runner.execute(req(quantity=1))
    with pytest.raises(InvalidTransition, match="only QUEUED"):
        runner.run(m["batch_id"])


def test_request_validation(gan_env):
    runner = BatchRunner(gan_env.cfg)
    for bad in (dict(quantity=0), dict(quantity=-1), dict(quantity=10_000), dict(batch_seed=-3),
                dict(target_class=""), dict(component="")):
        with pytest.raises(InvalidRequest):
            runner.submit(req(**bad))
    with pytest.raises(InvalidRequest):
        runner.batch_dir("..")
    with pytest.raises(InvalidRequest):
        runner.batch_dir("a" + os.sep + "b")


# ------------------------------------------------------------------ provenance
def test_every_image_has_full_provenance(gan_env):
    m = BatchRunner(gan_env.cfg).execute(req(quantity=2))
    d = os.path.join(gan_env.root, m["batch_id"])
    for name in sorted(os.listdir(os.path.join(d, "meta"))):
        meta = json.load(open(os.path.join(d, "meta", name)))
        validate_image_metadata(meta)
        for k in ("synthetic", "synthetic_id", "batch_id", "source_frame", "source_frame_sha256", "target_class",
                  "component", "generator_name", "generator_version", "generation_mode", "generation_parameters",
                  "batch_seed", "image_seed", "created_at", "image_sha256", "mask_sha256", "label_source",
                  "license_gate_status"):
            assert k in meta, k
        assert meta["synthetic"] is True and meta["synthetic_id"].startswith("syn_" + m["batch_id"])
        assert meta["generator_name"] == "procedural" and meta["generator_version"] == "v2"
        assert meta["generation_mode"] == "MASK_GUIDED_SYNTHESIS" and meta["batch_seed"] == 42
        assert meta["label_source"] == "generation_mask" and meta["license_gate_status"] == "DEVELOPMENT_ONLY"
        assert meta["component_source"] == "model_predicted_hint" and meta["evaluation_eligible"] is False
        assert meta["holdout_validation_status"] == "HOLDOUT_NOT_AVAILABLE" and meta["training_eligible"] is False
        assert meta["generation_technique"] == "PROCEDURAL_RENDERING"
        assert is_aware_iso(meta["created_at"]) and meta["created_at"].endswith("+00:00")
        assert meta["source_frame_sha256"] in gan_env.shas and meta["source_frame"] in gan_env.frames
        assert meta["image_sha256"] == sha_file(os.path.join(d, meta["image_file"]))
        assert meta["mask_sha256"] == sha_file(os.path.join(d, meta["mask_file"]))
        import cv2
        assert meta["image_pixel_sha256"] == sha256_array(cv2.imread(os.path.join(d, meta["image_file"])))
        assert meta["mask_pixel_sha256"] == sha256_array(
            cv2.imread(os.path.join(d, meta["mask_file"]), cv2.IMREAD_UNCHANGED))
        assert meta["image_seed"] == derive_seed(42, meta["sample_index"], "erosion", "blade",
                                                 meta["source_frame_sha256"], "procedural-v2")


def test_metadata_validation_rejects_incomplete_or_naive_records():
    good = {"synthetic": True, "synthetic_id": "s", "batch_id": "b", "source_frame": "p",
            "source_frame_sha256": "a" * 64, "target_class": "c", "component": "blade", "generator_name": "g",
            "generator_version": "v", "generation_mode": "m", "generation_parameters": {"x": 1}, "batch_seed": 1,
            "image_seed": 2, "created_at": "2026-01-01T00:00:00+00:00", "image_sha256": "b" * 64,
            "mask_sha256": "c" * 64, "label_source": "generation_mask", "license_gate_status": "DEVELOPMENT_ONLY"}
    validate_image_metadata(good)
    for field in list(good):
        bad = dict(good)
        bad.pop(field)
        with pytest.raises(ProvenanceError):
            validate_image_metadata(bad)
    with pytest.raises(ProvenanceError, match="timezone"):
        validate_image_metadata(dict(good, created_at="2026-01-01T00:00:00"))
    with pytest.raises(ProvenanceError):
        validate_image_metadata(dict(good, synthetic=False))
    with pytest.raises(ProvenanceError):
        validate_image_metadata(dict(good, label_source="model_prediction"))
    assert not is_aware_iso("2026-01-01T00:00:00") and is_aware_iso("2026-01-01T00:00:00Z")


def test_batch_manifest_contents(gan_env):
    m = BatchRunner(gan_env.cfg).execute(req(quantity=3))
    validate_batch_manifest(m)
    on_disk = json.load(open(os.path.join(gan_env.root, m["batch_id"], "batch_manifest.json")))
    assert on_disk == json.loads(json.dumps(m))
    assert m["generator"]["key"] == "procedural-v2" and m["generator"]["is_gan_or_diffusion"] is False
    assert m["generator"]["technique"] == "PROCEDURAL_RENDERING"
    assert m["gan_diffusion_status"] == "GATED_BY_US_GAN_09" and m["production_use_allowed"] is False
    assert m["target_class"] == "erosion" and m["component"] == "blade" and m["batch_seed"] == 42
    assert m["class_source"]["type"] == "approved_class_mapping"
    assert is_aware_iso(m["created_at"]) and is_aware_iso(m["completed_at"])
    assert sorted(s["sha256"] for s in m["source_frames"]) == sorted(set(
        json.load(open(os.path.join(gan_env.root, m["batch_id"], "meta", f)))["source_frame_sha256"]
        for f in os.listdir(os.path.join(gan_env.root, m["batch_id"], "meta"))))
    assert m["source_frames_verified_unchanged"] is True
    assert len(m["files"]) == 12 and all(len(f["sha256"]) == 64 for f in m["files"])
    assert m["license_registry_sha256"] and m["environment"]["numpy"]
    assert m["training_eligible"] is False and m["evaluation_eligible"] is False
    assert "LICENSE_GATE_DEVELOPMENT_ONLY" in m["eligibility_reasons"]
    assert "HOLDOUT_NOT_AVAILABLE" in m["eligibility_reasons"]
    assert m["holdout_validation_status"] == "HOLDOUT_NOT_AVAILABLE" and m["holdout_validation_status"] != "PASS"
    assert m["source_eligibility"]["considered"] == 3 and m["source_eligibility"]["eligible"] == 3


def test_labels_derive_from_the_saved_mask(gan_env):
    import cv2
    m = BatchRunner(gan_env.cfg).execute(req(quantity=2))
    d = os.path.join(gan_env.root, m["batch_id"])
    for name in sorted(os.listdir(os.path.join(d, "meta"))):
        meta = json.load(open(os.path.join(d, "meta", name)))
        mask = cv2.imread(os.path.join(d, meta["mask_file"]), cv2.IMREAD_UNCHANGED)
        box = mask_to_box(mask, 0.10, 20)
        assert box == meta["label_box_xyxy"]
        cid, cx, cy, w, h = open(os.path.join(d, meta["label_file"])).read().split()
        assert int(cid) == NAMES.index("erosion")
        assert abs(float(cx) - (box[0] + box[2]) / 2 / 512) < 1e-5 and abs(float(w) - (box[2] - box[0]) / 512) < 1e-5
        assert meta["label_source"] == "generation_mask"


# ------------------------------------------------------------------ determinism
def test_seed_derivation_is_batch_id_independent_and_sensitive():
    base = (42, 0, "erosion", "blade", "a" * 64, "procedural-v2")
    s = derive_seed(*base)
    assert s == derive_seed(*base) and 0 <= s < 2 ** 63
    variants = [(43,), (None, 1), (None, None, "crack"), (None, None, None, "tower"), (None, None, None, None, "b" * 64),
                (None, None, None, None, None, "procedural-v3")]
    for v in variants:
        args = [b if x is None else x for b, x in zip(base, list(v) + [None] * (6 - len(v)))]
        assert derive_seed(*args) != s


def test_source_ranking_is_stable_when_sources_are_added():
    shas = [hashlib.sha256(str(i).encode()).hexdigest() for i in range(10)]
    a = rank_sources(shas[:9], 1, 0, "erosion", "blade", "procedural-v2")
    b = rank_sources(shas, 1, 0, "erosion", "blade", "procedural-v2")
    assert [x for x in b if x != shas[9]] == a  # relative order is unchanged
    assert rank_sources(list(reversed(shas)), 1, 0, "erosion", "blade", "procedural-v2") == b  # order-independent


def test_equivalent_request_reproduces_identical_content(gan_env):
    runner = BatchRunner(gan_env.cfg)
    m1, m2 = runner.execute(req(quantity=3)), runner.execute(req(quantity=3))
    assert m1["batch_id"] != m2["batch_id"]
    assert m1["equivalent_request_fingerprint"] == m2["equivalent_request_fingerprint"]
    for i in range(3):
        a = json.load(open(os.path.join(gan_env.root, m1["batch_id"], "meta", f"syn_{m1['batch_id']}_{i:04d}.json")))
        b = json.load(open(os.path.join(gan_env.root, m2["batch_id"], "meta", f"syn_{m2['batch_id']}_{i:04d}.json")))
        for k in ("image_seed", "source_frame_sha256", "image_pixel_sha256", "mask_pixel_sha256", "image_sha256",
                  "mask_sha256", "label_box_xyxy", "generation_parameters"):
            assert a[k] == b[k], k
        assert a["batch_id"] != b["batch_id"] and a["synthetic_id"] != b["synthetic_id"]
    other = runner.execute(req(quantity=3, batch_seed=43))
    assert other["equivalent_request_fingerprint"] != m1["equivalent_request_fingerprint"]


def test_verify_determinism_runs_a_separate_batch_and_matches(gan_env):
    runner = BatchRunner(gan_env.cfg)
    m = runner.execute(req(quantity=2))
    res = runner.verify_determinism(m["batch_id"])
    assert res["all_match"] is True and res["samples_compared"] == 2
    assert res["rerun_batch_id"] != m["batch_id"]
    rerun = json.load(open(os.path.join(gan_env.root, res["rerun_batch_id"], "batch_manifest.json")))
    assert rerun["purpose"] == "DETERMINISM_CHECK" and rerun["replicates_batch_id"] == m["batch_id"]
    assert os.path.exists(os.path.join(gan_env.root, res["rerun_batch_id"], "determinism_check.json"))


# ------------------------------------------------------------------ separation of artifacts
def test_batches_are_isolated_and_marked_synthetic(gan_env):
    runner = BatchRunner(gan_env.cfg)
    m1 = runner.execute(req(quantity=2))
    d1 = os.path.join(gan_env.root, m1["batch_id"])

    def snap(d):
        return {os.path.relpath(os.path.join(a, f), d): sha_file(os.path.join(a, f))
                for a, _, fs in os.walk(d) for f in fs}

    before = snap(d1)
    m2 = runner.execute(req(quantity=2, batch_seed=5))
    d2 = os.path.join(gan_env.root, m2["batch_id"])
    assert snap(d1) == before  # generating batch 2 never touches batch 1
    assert d1 != d2 and sorted(os.listdir(gan_env.root)) == sorted([m1["batch_id"], m2["batch_id"]])
    for d in (d1, d2):
        marker = json.load(open(os.path.join(d, ".synthetic")))
        assert marker["synthetic"] is True and "real_holdout" in marker["never_use_for"]
        assert os.path.exists(os.path.join(d, "DEVELOPMENT_ONLY")) and os.path.exists(os.path.join(d, "job.json"))
        assert set(os.listdir(d)) == {"images", "masks", "labels", "meta", "batch_manifest.json", "job.json",
                                      ".synthetic", "DEVELOPMENT_ONLY"}


def test_nothing_is_written_outside_the_synthetic_root_and_real_frames_are_untouched(gan_env):
    def tree(root):
        return {os.path.join(a, f): sha_file(os.path.join(a, f)) for a, _, fs in os.walk(root) for f in fs}

    real_before, ws_before = tree(gan_env.imgs), tree(gan_env.ws)
    top_before = set(os.listdir(gan_env.tmp))
    m = BatchRunner(gan_env.cfg).execute(req(quantity=3))
    assert tree(gan_env.imgs) == real_before and tree(gan_env.ws) == ws_before
    assert set(os.listdir(gan_env.tmp)) - top_before == {"synthetic"}
    assert not os.path.exists(gan_env.cfg["annotation_workflow"]["ground_truth_dir"])
    assert m["source_frames_verified_unchanged"] is True
    assert [sha_file(p) for p in gan_env.frames] == gan_env.shas


def test_no_validation_dataset_is_created(gan_env):
    m = BatchRunner(gan_env.cfg).execute(req(quantity=2))
    d = os.path.join(gan_env.root, m["batch_id"])
    for a, _, fs in os.walk(d):
        for f in fs:
            assert not f.lower().endswith((".yaml", ".yml")), f
            if f.endswith((".json", ".txt")) or f.startswith("."):
                text = open(os.path.join(a, f), encoding="utf-8", errors="ignore").read()
                assert "val: images" not in text and "\nval:" not in text


def test_detector_is_never_imported(gan_env, monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", None)  # any `import ultralytics` now raises ImportError
    m = BatchRunner(gan_env.cfg).execute(req(quantity=2))
    assert m["status"] == "COMPLETED"
    import gan.hints, gan.jobs, gan.generators.procedural  # noqa: F401
    assert not any(n.startswith("ultralytics") and sys.modules[n] for n in sys.modules)


# ------------------------------------------------------------------ CLI
def write_cfg(env):
    p = env.tmp / "cfg.json"
    p.write_text(json.dumps({k: v for k, v in env.cfg.items() if not k.startswith("_")}))
    return str(p)


def test_cli_generators_lists_gate_and_us_gan_09(gan_env, capsys):
    assert cli.main(["--config", write_cfg(gan_env), "generators"]) == 0
    out = capsys.readouterr().out
    assert "procedural-v2" in out and "translation-v0" in out and "inpainting-v0" in out
    assert "INTERNAL_CODE_PENDING_PROJECT_APPROVAL" in out and "GATED_BY_US_GAN_09" in out
    assert "HEALTHY_TO_DEFECT_TRANSLATION" in out and "PROCEDURAL_RENDERING" in out


def test_cli_generate_requires_development_flag(gan_env, capsys):
    cfgp = write_cfg(gan_env)
    base = ["--config", cfgp, "generate", "--generator", "procedural-v2", "--class", "erosion", "--component",
            "blade", "--quantity", "2", "--seed", "42"]
    with pytest.raises(SystemExit) as e:
        cli.main(base)
    assert e.value.code == 1
    assert "GENERATOR_NOT_APPROVED" in capsys.readouterr().err
    assert not os.path.exists(gan_env.root)
    assert cli.main(base + ["--development-only"]) == 0
    out = capsys.readouterr().out
    assert "COMPLETED" in out and "license_gate_status=DEVELOPMENT_ONLY" in out and "HOLDOUT_NOT_AVAILABLE" in out
    bid = os.listdir(gan_env.root)[0]
    assert cli.main(["--config", cfgp, "status", bid]) == 0
    assert '"status": "COMPLETED"' in capsys.readouterr().out
    assert cli.main(["--config", cfgp, "inspect", bid]) == 0
    assert "image_sha256" in capsys.readouterr().out
    assert cli.main(["--config", cfgp, "verify-determinism", bid]) == 0
    assert '"all_match": true' in capsys.readouterr().out


def test_cli_rejects_disabled_backend_and_unsupported_component(gan_env, capsys):
    cfgp = write_cfg(gan_env)
    for gen, comp, code in (("translation-v0", "blade", "GENERATOR_NOT_APPROVED"),
                            ("inpainting-v0", "blade", "GENERATOR_NOT_APPROVED"),
                            ("procedural-v2", "tower", "UNSUPPORTED_COMPONENT")):
        with pytest.raises(SystemExit):
            cli.main(["--config", cfgp, "generate", "--generator", gen, "--class", "erosion", "--component", comp,
                      "--quantity", "1", "--seed", "1", "--development-only"])
        assert code in capsys.readouterr().err
