"""US-GAN-04 quality gate. Hermetic: FAKE deterministic features and TEST_ONLY thresholds in throw-away folders.

Values computed with FakeExtractor are NOT image-quality scores; they only exercise the arithmetic and the gate logic.
The real-repository checks at the end are READ-ONLY (they only read and hash files)."""
import json
import os
import stat

import numpy as np
import pytest

import gan_curation as gc
from conftest import NAMES, sha_file, write_holdout_manifest, write_png
from gan import cli, separation
from gan import quality_gate as qg
from gan import synthetic_labels as sl
from test_gan_jobs import flaky_req, flaky_runner
from test_gan_separation import make_legacy_batch
from test_synthetic_labels import tr_req, translator_runner

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_SYN = os.path.join(HERE, "gan_data", "synthetic")
REAL_POC = os.path.join(HERE, "gan_data", "cyclegan_poc")
REAL_V2 = ("b_20261111_060335_9c0dfe", "b_20261111_060441_8399db")
REAL_V1 = ("20261104_225059_d38beb", "20261104_225826_e96ff7")
ERO = NAMES.index("erosion")
TEST_THRESHOLDS = {"TEST_ONLY": True, "erosion": {"fid_max": 1e9, "kid_max": 1e9}}


class FakeExtractor(qg.FeatureExtractor):
    """TEST ONLY: per-channel mean/std and a coarse grey histogram. NOT an image-quality model."""
    name, version, weights_sha256 = "FAKE_TEST_EXTRACTOR", "test-1", None
    licence_status, approval_evidence, test_only = "TEST_ONLY", None, True

    def extract(self, images):
        rows = []
        for im in images:
            a = np.asarray(im, np.float64)
            g = a.mean(axis=2)
            hist = np.histogram(g, bins=4, range=(0, 255))[0] / g.size
            rows.append(np.concatenate([a.reshape(-1, 3).mean(0) / 255, a.reshape(-1, 3).std(0) / 255, hist]))
        return np.array(rows)


def tree(root):
    return {os.path.relpath(os.path.join(a, f), root): sha_file(os.path.join(a, f))
            for a, _, fs in os.walk(root) for f in fs} if os.path.isdir(root) else None


def unlock(p):
    os.chmod(p, stat.S_IWRITE | stat.S_IREAD)


def set_gate(env, **over):
    g = env.cfg["synthetic_generation"]["quality_gate"]
    g.update({"kid": {"subsets": 5, "subset_size": 3, "seed": 1}, "thresholds": dict(TEST_THRESHOLDS)})
    g.update(over)
    return g


def write_gt(env, entries):
    """THROW-AWAY authoritative ground-truth export (annotation_review export layout) in the test folder."""
    gt = settings_gt(env)
    os.makedirs(os.path.join(gt, "labels"), exist_ok=True)
    os.makedirs(os.path.join(gt, "images"), exist_ok=True)
    files = {}
    for e in entries:
        iid = e["id"]
        ip, lp = os.path.join(gt, "images", iid + ".png"), os.path.join(gt, "labels", iid + ".txt")
        img = e.get("img")
        if img is None:
            img = np.random.default_rng(sum(map(ord, iid))).integers(40, 220, (700, 700, 3), dtype=np.uint8)
        write_png(ip, img)
        open(lp, "w", newline="\n").write(e.get("label", f"{ERO} 0.5 0.5 0.2 0.2\n"))
        files[iid] = {"decision": e.get("decision", "approved"), "reviewer": "Alice", "label": iid + ".txt",
                      "image": iid + ".png", "label_sha256": sha_file(lp), "image_sha256": sha_file(ip),
                      "boxes": e.get("boxes", 1)}
    json.dump({"class_names": e.get("names", NAMES) if entries else NAMES, "files": files},
              open(os.path.join(gt, "export_manifest.json"), "w"))
    return gt


def settings_gt(env):
    return env.cfg["annotation_workflow"]["ground_truth_dir"]


@pytest.fixture
def batch(gan_env):
    m = flaky_runner(gan_env).execute(flaky_req(quantity=4))
    return gan_env, m, os.path.join(gan_env.root, m["batch_id"])


@pytest.fixture
def ready(batch):
    env, m, bdir = batch
    set_gate(env)
    write_gt(env, [{"id": f"real{i}"} for i in range(4)])
    return env, m, bdir


def decisions_file(tmp, pkg, reviewer="Test Fixture SME", choose=None, drop=0, extra=None):
    ids = pkg["sampled_image_ids"]
    rows = [{"synthetic_id": s, "decision": (choose or {}).get(s, "ACCEPT"), "notes": ""} for s in ids[drop:]]
    rows += extra or []
    p = os.path.join(str(tmp), f"dec_{len(os.listdir(str(tmp)))}.json")
    json.dump({"package_id": pkg["package_id"], "batch_id": pkg["batch_id"], "reviewer": reviewer,
               "decided_at": "2026-01-01T00:00:00Z", "decisions": rows}, open(p, "w"))
    return p


# ================================================================= FID
def test_fid_identical_distributions_is_zero():
    x = np.random.default_rng(0).normal(size=(200, 6))
    assert qg.frechet_distance(x, x) == pytest.approx(0.0, abs=1e-9)


def test_fid_known_gaussian_shift():
    d = np.array([3.0, -1.0, 0.5])
    assert qg.frechet_distance_from_stats(np.zeros(3), np.eye(3), d, np.eye(3)) == pytest.approx(float(d @ d), rel=1e-9)
    a, b = np.diag([1.0, 4.0]), np.diag([9.0, 1.0])  # closed form: sum (sqrt a - sqrt b)^2 = 4 + 1
    assert qg.frechet_distance_from_stats(np.zeros(2), a, np.zeros(2), b) == pytest.approx(5.0, rel=1e-9)
    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(20000, 3)), rng.normal(size=(20000, 3)) + d
    assert qg.frechet_distance(x, y) == pytest.approx(float(d @ d), rel=0.03)


def test_fid_is_symmetric():
    rng = np.random.default_rng(2)
    x, y = rng.normal(size=(50, 5)), rng.normal(2, 3, size=(60, 5))
    assert abs(qg.frechet_distance(x, y) - qg.frechet_distance(y, x)) < 1e-9


def test_fid_singular_covariance_is_finite():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(5, 40))  # rank-deficient covariance
    y = np.zeros((6, 40))
    y[:, 0] = rng.normal(size=6)  # rank 1
    v = qg.frechet_distance(x, y)
    assert np.isfinite(v) and v >= 0


@pytest.mark.parametrize("bad", [np.array([1.0, 2.0]), np.ones((1, 3)), np.array([[np.nan, 1.0], [1.0, 2.0]]),
                                 np.array([[np.inf, 1.0], [1.0, 2.0]]), np.zeros((3, 0))])
def test_fid_rejects_invalid_input(bad):
    with pytest.raises((qg.QualityGateError, qg.InsufficientSamples)):
        qg.frechet_distance(bad, np.ones((3, 2)))
    with pytest.raises(qg.QualityGateError, match="dimensions"):
        qg.frechet_distance(np.ones((3, 2)), np.ones((3, 4)))


# ================================================================= KID
def test_kid_is_deterministic_with_the_same_seed():
    rng = np.random.default_rng(4)
    x, y = rng.normal(size=(40, 4)), rng.normal(0.5, 1, size=(40, 4))
    a = qg.kernel_inception_distance(x, y, subsets=10, subset_size=20, seed=7)
    assert a == qg.kernel_inception_distance(x, y, subsets=10, subset_size=20, seed=7)
    assert a["kid"] != qg.kernel_inception_distance(x, y, subsets=10, subset_size=20, seed=8)["kid"]
    assert a["config"] == {"subsets": 10, "subset_size": 20, "seed": 7, "kernel": "polynomial", "degree": 3,
                           "gamma": "1/dims", "coef0": 1, "estimator": "unbiased MMD^2"}


def test_kid_same_distribution_is_near_zero_and_shift_is_larger():
    rng = np.random.default_rng(5)
    x, y = rng.normal(size=(300, 4)), rng.normal(size=(300, 4))
    same = qg.kernel_inception_distance(x, y, subsets=20, subset_size=100, seed=0)["kid"]
    shifted = qg.kernel_inception_distance(x, y + 1.5, subsets=20, subset_size=100, seed=0)["kid"]
    assert abs(same) < 0.05 and shifted > 10 * abs(same) and shifted > 0.1


def test_kid_insufficient_sample_count_is_not_shrunk():
    x = np.ones((5, 3)) + np.arange(15).reshape(5, 3)
    with pytest.raises(qg.InsufficientSamples, match="subset_size 6"):
        qg.kernel_inception_distance(x, x, subsets=2, subset_size=6, seed=0)


@pytest.mark.parametrize("subsets,size,seed", [(0, 3, 0), (2, 1, 0), (2, 2.5, 0), (2, True, 0), (2, 3, -1), ("2", 3, 0)])
def test_kid_invalid_configuration(subsets, size, seed):
    with pytest.raises(qg.QualityGateError):
        qg.kernel_inception_distance(np.ones((9, 3)), np.ones((9, 3)), subsets=subsets, subset_size=size, seed=seed)


# ================================================================= gate decisions
def test_threshold_pass(ready):
    env, m, bdir = ready
    a = qg.evaluate_automated(env.cfg, bdir, FakeExtractor())
    pc = a["per_class"]["erosion"]
    assert a["decision"] == "PASS" and a["reasons"] == [] and a["test_only"] is True
    assert pc["real_reference_count"] == 4 and pc["synthetic_count"] == 4
    assert np.isfinite(pc["fid"]) and np.isfinite(pc["kid"]) and pc["fid_threshold"] == 1e9
    assert a["extractor"]["name"] == "FAKE_TEST_EXTRACTOR" and a["extractor"]["test_only"] is True


def test_threshold_reject(ready):
    env, m, bdir = ready
    set_gate(env, thresholds={"TEST_ONLY": True, "erosion": {"fid_max": 0.0, "kid_max": 1e9}})
    a = qg.evaluate_automated(env.cfg, bdir, FakeExtractor())
    assert a["decision"] == "REJECT" and a["reasons"] == ["FID_ABOVE_THRESHOLD"]
    rec = qg.run_gate(env.cfg, bdir, FakeExtractor())
    assert rec["final_decision"] == "REJECTED"


@pytest.mark.parametrize("th", [{}, {"erosion": {"fid_max": None, "kid_max": 1.0}}, {"erosion": {"fid_max": 1.0}},
                                {"erosion": {"fid_max": "1", "kid_max": 1.0}}, {"crack": {"fid_max": 1, "kid_max": 1}}])
def test_missing_threshold_is_blocked_never_pass(ready, th):
    env, m, bdir = ready
    set_gate(env, thresholds=th)
    a = qg.evaluate_automated(env.cfg, bdir, FakeExtractor())
    assert a["decision"] == "BLOCKED" and "THRESHOLD_NOT_CONFIGURED" in a["reasons"]
    assert a["per_class"]["erosion"]["fid"] is None
    rec = qg.run_gate(env.cfg, bdir, FakeExtractor())
    assert rec["final_decision"] == "BLOCKED"


def test_production_thresholds_are_unset_by_default():
    cfg = gc.load_config(None, {})
    g = cfg["synthetic_generation"]["quality_gate"]
    assert g["thresholds"] == {} and all(v is None for v in g["feature_extractor"].values())
    real = gc.load_config(os.path.join(HERE, "gan_curation_config.json"))["synthetic_generation"]["quality_gate"]
    assert real["thresholds"] == {} and real["feature_extractor"]["implementation"] is None


def test_extractor_unavailable_is_blocked(ready, tmp_path, monkeypatch):
    env, m, bdir = ready
    a = qg.evaluate_automated(env.cfg, bdir)  # nothing configured, nothing downloaded
    assert a["decision"] == "BLOCKED" and "FEATURE_EXTRACTOR_UNAVAILABLE" in a["reasons"]
    assert a["extractor"]["available"] is False and a["extractor"]["problems"]
    w = tmp_path / "weights.bin"
    w.write_bytes(b"local weights (TEST FIXTURE)")
    good = {"implementation": "fake-impl", "name": "fx", "version": "1", "weights_path": str(w),
            "weights_sha256": sha_file(str(w)), "licence_status": "APPROVED", "approval_evidence": "TEST-FIXTURE-REF"}
    for over, needle in (({"weights_sha256": None}, "weights_sha256"), ({"weights_path": str(tmp_path / "nope")}, "not found"),
                         ({"weights_sha256": "0" * 64}, "does not match"), ({"licence_status": "UNKNOWN"}, "licence"),
                         ({"approval_evidence": sl.SYNTHETIC_TEST_EVIDENCE}, "evidence"),
                         ({}, "no registered extractor implementation")):
        probs = qg.extractor_config_problems(dict(good, **over))
        assert any(needle in p for p in probs), (over, probs)
    monkeypatch.setitem(qg.EXTRACTOR_IMPLEMENTATIONS, "fake-impl", lambda path, conf: FakeExtractor())
    assert qg.extractor_config_problems(good) == []  # control: a complete local configuration is accepted
    set_gate(env, feature_extractor=good)
    ex, ident = qg.resolve_feature_extractor(env.cfg)
    assert ex is not None and ident["available"] is True and ident["test_only"] is False


def test_no_extractor_implementation_is_registered():
    assert qg.EXTRACTOR_IMPLEMENTATIONS == {}


def test_insufficient_real_reference_is_blocked(batch):
    env, m, bdir = batch
    set_gate(env)
    a = qg.evaluate_automated(env.cfg, bdir, FakeExtractor())  # no ground-truth export at all
    assert a["decision"] == "BLOCKED" and "INSUFFICIENT_REAL_REFERENCE" in a["reasons"]
    write_gt(env, [{"id": "real0"}, {"id": "real1"}])  # below kid.subset_size 3
    a = qg.evaluate_automated(env.cfg, bdir, FakeExtractor())
    assert "INSUFFICIENT_REAL_REFERENCE" in a["reasons"] and a["per_class"]["erosion"]["real_reference_count"] == 2


def test_insufficient_synthetic_samples_is_blocked(gan_env):
    m = flaky_runner(gan_env).execute(flaky_req(quantity=2))
    bdir = os.path.join(gan_env.root, m["batch_id"])
    set_gate(gan_env)
    write_gt(gan_env, [{"id": f"real{i}"} for i in range(4)])
    a = qg.evaluate_automated(gan_env.cfg, bdir, FakeExtractor())
    assert a["decision"] == "BLOCKED" and a["reasons"] == ["INSUFFICIENT_SYNTHETIC_SAMPLES"]


def test_invalid_labels_and_unresolved_class_mapping_block(ready):
    env, m, bdir = ready
    os.remove(os.path.join(env.ws, "class_mapping.json"))
    a = qg.evaluate_automated(env.cfg, bdir, FakeExtractor())
    assert "CLASS_MAPPING_UNRESOLVED" in a["reasons"] and a["decision"] == "BLOCKED"
    meta = json.load(open(os.path.join(bdir, "meta", sorted(os.listdir(os.path.join(bdir, "meta")))[0])))
    lp = os.path.join(bdir, meta["label_file"])
    unlock(lp)
    open(lp, "w").write("2 0.5 0.5 0.3 0.3\n")
    a = qg.evaluate_automated(env.cfg, bdir, FakeExtractor())
    assert "INVALID_LABELS" in a["reasons"] and a["decision"] == "BLOCKED"


def test_unlabeled_translation_output_is_not_scored(gan_env):
    m = translator_runner(gan_env).execute(tr_req(quantity=3))
    bdir = os.path.join(gan_env.root, m["batch_id"])
    set_gate(gan_env)
    write_gt(gan_env, [{"id": f"real{i}"} for i in range(4)])
    a = qg.evaluate_automated(gan_env.cfg, bdir, FakeExtractor())
    assert a["decision"] == "BLOCKED" and a["synthetic_ids"] == []
    assert {"LABEL_SOURCE_NONE", "INSUFFICIENT_SYNTHETIC_SAMPLES"} <= set(a["reasons"])


# ================================================================= real reference builder
def test_real_reference_uses_only_authoritative_matching_real_annotations(batch):
    env, m, bdir = batch
    set_gate(env)
    flat = np.full((700, 700, 3), 128, np.uint8)  # blurry / featureless
    gt = write_gt(env, [
        {"id": "ok0"}, {"id": "ok1"},
        {"id": "clean", "decision": "verified_clean", "boxes": 0, "label": ""},
        {"id": "rejected", "decision": "rejected"},
        {"id": "otherclass", "label": "0 0.5 0.5 0.2 0.2\n"},
        {"id": "syn_fake_0000"},
        {"id": "blurry", "img": flat},
        {"id": "small", "img": np.random.default_rng(9).integers(40, 220, (500, 700, 3), dtype=np.uint8)},
        {"id": "inholdout"},
        {"id": "changed"},
    ])
    with open(os.path.join(gt, "labels", "changed.txt"), "a") as f:
        f.write(f"{ERO} 0.3 0.3 0.1 0.1\n")
    hold_sha = sha_file(os.path.join(gt, "images", "inholdout.png"))
    write_holdout_manifest(env.cfg, env.imgs, [("zzz.png", hold_sha)])
    ref = qg.build_real_reference(env.cfg, "erosion", 512, NAMES)
    assert [i["image_id"] for i in ref["items"]] == ["ok0", "ok1"] and len(ref["crops"]) == 2
    assert all(c.shape == (512, 512, 3) for c in ref["crops"])
    ex = ref["excluded"]
    assert ex["not_human_decided_with_boxes"] == 2 and ex["no_box_of_class"] == 1 and ex["not_real_data"] == 1
    assert ex["low_quality"] == 1 and ex["locked_holdout_image"] == 1 and ex["label_missing_or_changed"] == 1
    assert ex["image_smaller_than_crop"] == 1
    assert ref["reference_set_sha256"] and ref["holdout_status"] == "HOLDOUT_AVAILABLE"


def test_real_reference_class_names_must_match(batch):
    env, m, bdir = batch
    write_gt(env, [{"id": "a", "names": ["x", "y", "erosion"]}])
    assert qg.build_real_reference(env.cfg, "erosion", 512, NAMES)["status"] == "CLASS_MAPPING_UNRESOLVED"


def test_real_repository_has_no_authoritative_reference_read_only():
    cfg = gc.load_config(os.path.join(HERE, "gan_curation_config.json"))
    gt = cfg["annotation_workflow"]["ground_truth_dir"]
    before = tree(gc._abs(gt))
    for c in NAMES:
        ref = qg.build_real_reference(cfg, c, 1024, NAMES, load_pixels=False)
        assert ref["status"] == "INSUFFICIENT_REAL_REFERENCE" and ref["items"] == []
    assert tree(gc._abs(gt)) == before


def test_crop_review_pilot_candidates_are_never_references(batch, tmp_path):
    env, m, bdir = batch
    d = tmp_path / "gan_data" / "crop_review" / "candidates" / "c" / "crops"
    d.mkdir(parents=True)
    write_png(str(d / "CRP-x.png"), np.random.default_rng(1).integers(0, 255, (512, 512, 3), dtype=np.uint8))
    ref = qg.build_real_reference(env.cfg, "erosion", 512, NAMES)
    assert ref["items"] == [] and ref["status"] == "INSUFFICIENT_REAL_REFERENCE"


# ================================================================= SME
def test_sme_sample_is_deterministic_and_configurable(ready):
    env, m, bdir = ready
    ids = qg.synthetic_inputs(bdir)["valid_ids"]
    a = qg.deterministic_sample(ids, 2, 5, "anchor")
    assert a == qg.deterministic_sample(ids, 2, 5, "anchor") and len(a) == 2 and set(a) <= set(ids)
    assert len(qg.deterministic_sample(ids, 3, 5, "anchor")) == 3
    assert {tuple(qg.deterministic_sample(ids, 2, s, "anchor")) for s in range(10)} != {tuple(a)}
    with pytest.raises(qg.InsufficientSamples):
        qg.deterministic_sample(ids, 5, 1, "anchor")
    for bad in (0, -1, 1.5, True):
        with pytest.raises(qg.QualityGateError):
            qg.deterministic_sample(ids, bad, 1, "anchor")
    pkg = qg.build_sme_package(env.cfg, bdir, 3, 11)
    assert pkg["sample_size"] == 3 and pkg["seed"] == 11 and len(pkg["sampled_image_ids"]) == 3
    with pytest.raises(qg.QualityGateError, match="already exists"):
        qg.build_sme_package(env.cfg, bdir, 3, 11)


def test_sme_page_offers_accept_reject_only_and_no_preselection(ready):
    env, m, bdir = ready
    pkg = qg.build_sme_package(env.cfg, bdir, 3, 1)
    page = open(os.path.join(pkg["package_dir"], "index.html"), encoding="utf-8").read()
    import re
    radios = re.findall(r"<input type='radio' name='d_([^']+)' value='([A-Z]+)'", page)
    assert len(radios) == 6 and {v for _, v in radios} == {"ACCEPT", "REJECT"}
    assert "checked" not in page.replace(":checked", "") and "confidence" not in page.lower()
    assert "defect class: <b>erosion</b>" in page and "SYNTHETIC" in page
    for sid in pkg["sampled_image_ids"]:
        assert os.path.isfile(os.path.join(pkg["package_dir"], "previews", sid + ".png"))
    s = json.load(open(os.path.join(pkg["package_dir"], "sample.json")))
    assert s["allowed_decisions"] == ["ACCEPT", "REJECT"] and s["preselected_decisions"] == 0


def test_incomplete_or_invalid_review_rejected(ready, tmp_path):
    env, m, bdir = ready
    pkg = qg.build_sme_package(env.cfg, bdir, 3, 1)
    with pytest.raises(qg.QualityGateError, match="incomplete review"):
        qg.import_sme_decisions(env.cfg, bdir, decisions_file(tmp_path, pkg, drop=1), FakeExtractor())
    with pytest.raises(qg.QualityGateError, match="ACCEPT or REJECT"):
        qg.import_sme_decisions(env.cfg, bdir, decisions_file(tmp_path, pkg, choose={pkg["sampled_image_ids"][0]: "MAYBE"}))
    with pytest.raises(qg.QualityGateError, match="not in the sample"):
        qg.import_sme_decisions(env.cfg, bdir, decisions_file(tmp_path, pkg, extra=[{"synthetic_id": "syn_other", "decision": "ACCEPT"}]))
    with pytest.raises(qg.QualityGateError, match="duplicate"):
        qg.import_sme_decisions(env.cfg, bdir, decisions_file(tmp_path, pkg, extra=[{"synthetic_id": pkg["sampled_image_ids"][0], "decision": "ACCEPT"}]))
    assert not os.path.exists(os.path.join(pkg["package_dir"], "review.json"))


@pytest.mark.parametrize("name", ["", " ", "model", "YOLO", "auto", "system", "x", "123"])
def test_reserved_or_unnamed_reviewer_rejected(ready, tmp_path, name):
    env, m, bdir = ready
    pkg = qg.build_sme_package(env.cfg, bdir, 2, 3)
    with pytest.raises(qg.QualityGateError, match="named, real SME"):
        qg.import_sme_decisions(env.cfg, bdir, decisions_file(tmp_path, pkg, reviewer=name))


def test_sme_rejected_ids_are_excluded_and_kept_on_disk(ready, tmp_path):
    env, m, bdir = ready
    pkg = qg.build_sme_package(env.cfg, bdir, 3, 2)
    rej = pkg["sampled_image_ids"][0]
    rec = qg.import_sme_decisions(env.cfg, bdir, decisions_file(tmp_path, pkg, choose={rej: "REJECT"}), FakeExtractor())
    assert rec["final_decision"] == "PASSED" and rec["excluded_image_ids"] == [rej]
    assert rec["sme"]["rejected_image_ids"] == [rej] and rec["sme"]["reviewer"] == "Test Fixture SME"
    assert os.path.isfile(os.path.join(bdir, "images", rej + ".png"))  # never deleted
    e = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(env.cfg))
    assert e["excluded_image_ids"] == [rej]
    assert rej not in qg.training_image_ids(bdir) and len(qg.training_image_ids(bdir)) == 3
    with pytest.raises(qg.QualityGateError, match="already reviewed"):
        qg.import_sme_decisions(env.cfg, bdir, decisions_file(tmp_path, pkg))


def test_no_sme_review_is_pending_and_blocked(ready):
    env, m, bdir = ready
    rec = qg.run_gate(env.cfg, bdir, FakeExtractor())
    assert rec["automated_decision"] == "PASS" and rec["sme_decision"] == "SME_REVIEW_PENDING"
    assert rec["final_decision"] == "BLOCKED" and "SME_REVIEW_PENDING" in rec["reasons"]


# ================================================================= zero eligible images after SME review
def test_all_images_excluded_is_blocked(ready, tmp_path):
    env, m, bdir = ready
    pkg = qg.build_sme_package(env.cfg, bdir, 4, 6)  # the whole batch is sampled
    rec = qg.import_sme_decisions(env.cfg, bdir, decisions_file(tmp_path, pkg, choose={s: "REJECT" for s in pkg["sampled_image_ids"]}),
                                  FakeExtractor())
    assert rec["final_decision"] == "BLOCKED" and "NO_ELIGIBLE_IMAGES_AFTER_SME_REVIEW" in rec["reasons"]
    assert rec["excluded_image_ids"] == sorted(pkg["sampled_image_ids"]) and rec["remaining_eligible_image_ids"] == []
    assert all(os.path.isfile(os.path.join(bdir, "images", s + ".png")) for s in pkg["sampled_image_ids"])
    assert qg.training_image_ids(bdir) == []


def test_fid_kid_pass_cannot_override_zero_eligible_images(ready, tmp_path, monkeypatch):
    env, m, bdir = ready
    monkeypatch.setattr(qg, "ACCEPT_TEST_ONLY_GATE_RESULTS", True)
    pkg = qg.build_sme_package(env.cfg, bdir, 4, 7)
    rec = qg.import_sme_decisions(env.cfg, bdir, decisions_file(tmp_path, pkg, choose={s: "REJECT" for s in pkg["sampled_image_ids"]}),
                                  FakeExtractor())
    assert rec["automated_decision"] == "PASS" and rec["sme_decision"] == "SME_REVIEW_COMPLETE"
    assert rec["final_decision"] == "BLOCKED"
    st = qg.gate_status(bdir)
    assert st["passed"] is False and "QUALITY_GATE_NOT_PASSED" in st["reasons"]
    assert qg.status_report(env.cfg, bdir)["gate_status"] == "BLOCKED"
    e = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(env.cfg))
    assert "QUALITY_GATE_NOT_PASSED" in e["reasons"] and e["training_eligible"] is False
    forged = dict(json.load(open(rec["path"])), final_decision="PASSED")  # a PASSED record with nothing left is invalid
    assert any("remaining" in p for p in qg.validate_gate_record(forged, m["batch_id"]))


def test_some_images_excluded_remaining_preserved_without_batch_rejection(ready, tmp_path):
    env, m, bdir = ready
    pkg = qg.build_sme_package(env.cfg, bdir, 2, 8)  # every SAMPLED image is rejected, unsampled ones remain
    rejected = sorted(pkg["sampled_image_ids"])
    rec = qg.import_sme_decisions(env.cfg, bdir, decisions_file(tmp_path, pkg, choose={s: "REJECT" for s in rejected}),
                                  FakeExtractor())
    allv = qg.synthetic_inputs(bdir)["valid_ids"]
    assert rec["final_decision"] == "PASSED" and rec["excluded_image_ids"] == rejected
    assert rec["remaining_eligible_image_ids"] == [s for s in allv if s not in rejected] and len(allv) == 4
    assert qg.training_image_ids(bdir) == rec["remaining_eligible_image_ids"]
    assert rec["batch_rejection_rate_policy"] == "NOT_CONFIGURED"


def test_no_rejection_rate_threshold_is_invented():
    assert qg.BATCH_REJECTION_RATE_POLICY == "NOT_CONFIGURED"
    g = gc.load_config(None, {})["synthetic_generation"]["quality_gate"]
    assert set(g) == {"feature_extractor", "thresholds", "kid", "min_real_references", "min_synthetic_samples",
                      "exclude_low_quality_references"}
    src = open(qg.__file__, encoding="utf-8").read()
    assert "rejection_rate\"" not in src and "max_reject" not in src and "reject_fraction" not in src


# ================================================================= record
def _passed(env, bdir, tmp_path, reject=()):
    pkg = qg.build_sme_package(env.cfg, bdir, 3, 4)
    return qg.import_sme_decisions(env.cfg, bdir, decisions_file(tmp_path, pkg, choose={s: "REJECT" for s in reject}),
                                   FakeExtractor())


def test_gate_record_contains_scores_reviewer_decision_and_date(ready, tmp_path):
    env, m, bdir = ready
    rec = _passed(env, bdir, tmp_path)
    on_disk = json.load(open(rec["path"]))
    for f in qg.REQUIRED_RECORD_FIELDS:
        assert f in on_disk, f
    assert on_disk["batch_id"] == m["batch_id"] and on_disk["target_class"] == "erosion"
    assert on_disk["batch_manifest_sha256"] == sha_file(os.path.join(bdir, "batch_manifest.json"))
    pc = on_disk["per_class"]["erosion"]
    for k in ("real_reference_count", "synthetic_count", "fid", "kid", "fid_threshold", "kid_threshold"):
        assert pc[k] is not None, k
    for k in ("name", "version", "weights_sha256", "licence_status"):
        assert k in on_disk["extractor"]
    for k in ("package_id", "sample_size", "seed", "reviewer", "decisions_file_sha256", "accepted_image_ids",
              "rejected_image_ids", "reviewed_at"):
        assert on_disk["sme"][k] is not None, k
    assert on_disk["final_decision"] == "PASSED" and on_disk["created_at"].endswith("+00:00")
    assert on_disk["test_only"] is True and "NOT an image-quality score" in on_disk["note"]
    assert os.path.basename(rec["path"]) == "gate_result_1.json"  # the import wrote the first gate result


def test_gate_record_is_write_once_and_latest_valid_applies(ready, tmp_path):
    env, m, bdir = ready
    r1 = qg.run_gate(env.cfg, bdir, FakeExtractor())
    r2 = qg.run_gate(env.cfg, bdir, FakeExtractor())
    assert os.path.basename(r1["path"]) == "gate_result_1.json" and os.path.basename(r2["path"]) == "gate_result_2.json"
    assert not os.access(r1["path"], os.W_OK)
    with pytest.raises(FileExistsError):
        qg._write_once(r1["path"], {"x": 1})
    assert qg.gate_status(bdir)["result_path"] == r2["path"]
    unlock(r2["path"])
    doc = json.load(open(r2["path"]))
    doc["final_decision"] = "PASSED"
    json.dump(doc, open(r2["path"], "w"))
    st = qg.gate_status(bdir)  # a newer tampered record fails closed (no fallback to an older one)
    assert st["reasons"] == ["QUALITY_GATE_RECORD_INVALID", "QUALITY_GATE_NOT_PASSED"] and st["passed"] is False


def test_manifest_hash_binding_and_stale_manifest(ready, tmp_path, monkeypatch):
    env, m, bdir = ready
    _passed(env, bdir, tmp_path)
    monkeypatch.setattr(qg, "ACCEPT_TEST_ONLY_GATE_RESULTS", True)
    assert qg.gate_status(bdir)["passed"] is True
    mp = os.path.join(bdir, "batch_manifest.json")
    unlock(mp)
    doc = json.load(open(mp))
    doc["note_added_after_gate"] = True
    json.dump(doc, open(mp, "w"))
    st = qg.gate_status(bdir)
    assert st["stale"] is True and st["reasons"] == ["QUALITY_GATE_STALE", "QUALITY_GATE_NOT_PASSED"]
    pkg_dirs = qg._sme_dirs(bdir)
    with pytest.raises(qg.QualityGateError, match="manifest changed"):
        qg.import_sme_decisions(env.cfg, bdir, decisions_file(tmp_path, json.load(open(os.path.join(pkg_dirs[0], "sample.json")))))


def test_test_only_results_are_never_accepted_by_default(ready, tmp_path):
    env, m, bdir = ready
    _passed(env, bdir, tmp_path)
    st = qg.gate_status(bdir)
    assert st["final_decision"] == "PASSED" and st["passed"] is False
    assert st["reasons"] == ["QUALITY_GATE_TEST_ONLY_RESULT", "QUALITY_GATE_NOT_PASSED"]
    assert qg.ACCEPT_TEST_ONLY_GATE_RESULTS is False


# ================================================================= eligibility
def test_no_quality_result_means_not_passed(batch):
    env, m, bdir = batch
    assert "QUALITY_GATE_NOT_PASSED" in m["eligibility_reasons"]
    e = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(env.cfg))
    assert "QUALITY_GATE_NOT_PASSED" in e["reasons"] and e["training_eligible"] is False and e["excluded_image_ids"] == []


def test_blocked_and_rejected_are_ineligible(ready, monkeypatch):
    env, m, bdir = ready
    monkeypatch.setattr(qg, "ACCEPT_TEST_ONLY_GATE_RESULTS", True)
    qg.run_gate(env.cfg, bdir, FakeExtractor())  # BLOCKED (SME pending)
    e = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(env.cfg))
    assert e["quality_gate"]["final_decision"] == "BLOCKED" and "QUALITY_GATE_NOT_PASSED" in e["reasons"]
    set_gate(env, thresholds={"TEST_ONLY": True, "erosion": {"fid_max": 0.0, "kid_max": 0.0}})
    qg.run_gate(env.cfg, bdir, FakeExtractor())
    e = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(env.cfg))
    assert e["quality_gate"]["final_decision"] == "REJECTED" and "QUALITY_GATE_NOT_PASSED" in e["reasons"]
    assert e["training_eligible"] is False and e["evaluation_eligible"] is False


def test_passed_gate_alone_does_not_override_other_failures(ready, tmp_path, monkeypatch):
    env, m, bdir = ready
    monkeypatch.setattr(qg, "ACCEPT_TEST_ONLY_GATE_RESULTS", True)
    _passed(env, bdir, tmp_path)
    e = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(env.cfg))
    assert "QUALITY_GATE_NOT_PASSED" not in e["reasons"] and e["training_eligible"] is False
    assert {"CLASS_MAPPING_NOT_PRODUCTION_APPROVED", "HOLDOUT_NOT_AVAILABLE"} <= set(e["reasons"])
    # control (TEST FIXTURES in tmp only): with every other control satisfied the batch becomes eligible
    h = sl.mapping_hash(NAMES)
    json.dump({"names": NAMES, "mapping_hash": h, "approved_by": "tester", "production_approval": {
        "status": "APPROVED", "approved_by": "Test Fixture Owner", "approved_at": "2026-01-01T00:00:00+00:00",
        "evidence_reference": "TEST-FIXTURE-ONLY", "mapping_hash": h}}, open(os.path.join(env.ws, "class_mapping.json"), "w"))
    write_holdout_manifest(env.cfg, env.imgs, [("zzz.png", "e" * 64)])
    e = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(env.cfg))
    assert e["training_eligible"] is True and e["reasons"] == [] and e["evaluation_eligible"] is False


def test_synthetic_evaluation_eligibility_is_always_false(ready, tmp_path, monkeypatch):
    env, m, bdir = ready
    monkeypatch.setattr(qg, "ACCEPT_TEST_ONLY_GATE_RESULTS", True)
    _passed(env, bdir, tmp_path)
    for d in (bdir, make_legacy_batch(env), os.path.join(REAL_POC, "infer_suzlon_cyclegan_cpu_smoke_20261112T084459Z")):
        assert separation.evaluate_eligibility(d, separation.HoldoutLineage())["evaluation_eligible"] is False


# ================================================================= regression (real data READ-ONLY)
def test_cyclegan_poc_cannot_enter_the_gate_read_only(gan_env):
    before = tree(REAL_POC)
    run = os.path.join(REAL_POC, "infer_suzlon_cyclegan_cpu_smoke_20261112T084459Z")
    a = qg.evaluate_automated(gan_env.cfg, run)
    assert a["decision"] == "BLOCKED" and {"BATCH_NOT_GOVERNED", "LABEL_SOURCE_NONE"} <= set(a["reasons"])
    for fn in (lambda: qg.run_gate(gan_env.cfg, run), lambda: qg.build_sme_package(gan_env.cfg, run, 1, 1)):
        with pytest.raises(qg.QualityGateError, match="governed"):
            fn()
    assert sl.cyclegan_poc_label_report(REAL_POC)["all_unlabeled"] is True
    assert tree(REAL_POC) == before and not os.path.exists(os.path.join(run, "quality_gate"))


def test_real_batches_are_blocked_read_only():
    cfg = gc.load_config(os.path.join(HERE, "gan_curation_config.json"))
    for b in REAL_V2:
        d = os.path.join(REAL_SYN, b)
        before = tree(d)
        rep = qg.status_report(cfg, d)
        assert rep["gate_status"] == "BLOCKED" and rep["stored"]["has_result"] is False
        assert {"THRESHOLD_NOT_CONFIGURED", "FEATURE_EXTRACTOR_UNAVAILABLE", "INSUFFICIENT_REAL_REFERENCE",
                "INSUFFICIENT_SYNTHETIC_SAMPLES"} <= set(rep["dry_run"]["reasons"])
        assert sl.batch_label_report(d)["status_counts"] == {"LABELED": 3}
        assert tree(d) == before and not os.path.exists(os.path.join(d, "quality_gate"))
    for b in REAL_V1:
        d = os.path.join(REAL_SYN, b)
        before = tree(d)
        assert qg.status_report(cfg, d)["gate_status"] == "BLOCKED"
        e = separation.evaluate_eligibility(d, separation.HoldoutLineage())
        assert e["reasons"] == ["QUARANTINED_LEGACY"] and e["training_eligible"] is False
        assert tree(d) == before


# ================================================================= CLI (fail closed)
def test_cli_quality_commands_fail_closed(ready, tmp_path, capsys):
    env, m, bdir = ready
    cfgp = tmp_path / "c.json"
    cfgp.write_text(json.dumps({k: v for k, v in env.cfg.items() if not k.startswith("_")}))
    base = ["--config", str(cfgp)]
    assert cli.main(base + ["quality-status", m["batch_id"]]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["gate_status"] == "BLOCKED" and "FEATURE_EXTRACTOR_UNAVAILABLE" in out["dry_run"]["reasons"]
    assert cli.main(base + ["quality-score", m["batch_id"]]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["final_decision"] == "BLOCKED"
    assert cli.main(base + ["quality-sample", m["batch_id"], "--size", "2", "--seed", "9"]) == 0
    printed = capsys.readouterr().out
    pkg = json.loads(printed.split("\nopen:")[0])
    (tmp_path / "d").mkdir()
    assert cli.main(base + ["quality-import", m["batch_id"], "--file", decisions_file(tmp_path / "d", pkg)]) == 2
    assert json.loads(capsys.readouterr().out)["final_decision"] == "BLOCKED"  # no approved extractor in the CLI path
    with pytest.raises(SystemExit):
        cli.main(base + ["quality-sample", m["batch_id"], "--size", "99", "--seed", "1"])
