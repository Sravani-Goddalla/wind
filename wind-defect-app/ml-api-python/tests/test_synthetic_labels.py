"""US-GAN-03: synthetic YOLO labels only from a trustworthy label source. Hermetic except the clearly marked READ-ONLY
checks of the real repository batches (which only read and hash files)."""
import json
import os
import stat

import numpy as np
import pytest

import annotation_review as ar
import gan_curation as gc
from conftest import NAMES, sha_file
from gan import separation
from gan import synthetic_labels as sl
from gan.generators.base import SyntheticGenerator
from gan.generators.registry import GeneratorRegistry
from gan.jobs import BatchRunner
from gan.licensing import ApprovalRegistry
from gan.models import BatchRequest, GenerationMode, GenerationResult, ProvenanceError
from gan.provenance import mask_to_box, validate_image_metadata
from test_cyclegan_poc import AR_LOADER, FakeEngine, _annotation_setup  # noqa: F401
from test_gan_jobs import OK, flaky_req, flaky_runner
from test_gan_separation import make_legacy_batch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_SYN = os.path.join(HERE, "gan_data", "synthetic")
REAL_POC = os.path.join(HERE, "gan_data", "cyclegan_poc")
REAL_MAPPING = os.path.join(HERE, "gan_data", "annotation", "class_mapping.json")
REAL_V2 = ("b_20261111_060335_9c0dfe", "b_20261111_060441_8399db")
REAL_V1 = ("20261104_225059_d38beb", "20261104_225826_e96ff7")
ERO = NAMES.index("erosion")


def tree(root):
    return {os.path.relpath(os.path.join(a, f), root): sha_file(os.path.join(a, f))
            for a, _, fs in os.walk(root) for f in fs}


def unlock(p):
    os.chmod(p, stat.S_IWRITE | stat.S_IREAD)


def make_translator(box=False):
    class Translator(SyntheticGenerator):
        """Test double for a whole-image translation backend (CycleGAN class): no mask, no box."""
        name, version, technique = "translator", "v1", "TEST_DOUBLE"
        generation_modes = (GenerationMode.HEALTHY_TO_DEFECT_TRANSLATION,)

        @property
        def supported_classes(self):
            return tuple(NAMES)

        @property
        def supported_components(self):
            return ("blade",)

        def generate(self, r):
            img = 255 - np.array(r.image[:64, :64])
            return GenerationResult(img, np.zeros((64, 64), np.uint8) if box else None, r.target_class, r.component, {},
                                    r.source, r.seed, GenerationMode.HEALTHY_TO_DEFECT_TRANSLATION,
                                    [0, 0, 64, 64] if box else None)
    return Translator


def translator_runner(env, box=False):
    reg = GeneratorRegistry()
    reg.register(make_translator(box))
    return BatchRunner(env.cfg, registry=reg,
                       approvals=ApprovalRegistry.from_dict({"generators": {"translator-v1": {"license_status": "APPROVED", **OK}}}))


def tr_req(**over):
    return BatchRequest(**dict(dict(generator="translator-v1", target_class="erosion", component="blade", quantity=2,
                                    batch_seed=3), **over))


def metas(bdir):
    return [json.load(open(os.path.join(bdir, "meta", f), encoding="utf-8")) for f in sorted(os.listdir(os.path.join(bdir, "meta")))]


@pytest.fixture
def mask_batch(gan_env):
    m = flaky_runner(gan_env).execute(flaky_req(quantity=2))
    return gan_env, m, os.path.join(gan_env.root, m["batch_id"])


# ------------------------------------------------------------------ enums and register
def test_label_enums_are_exactly_the_agreed_values():
    assert [s.value for s in sl.LabelSource] == ["generation_mask", "human_review", "approved_localizer", "none"]
    assert [s.value for s in sl.LabelStatus] == ["LABELED", "UNLABELED", "REVIEW_REQUIRED", "INVALID"]
    assert sl.RESERVED_REVIEWERS == ar.RESERVED_REVIEWERS


def test_localizer_register_initially_approves_nothing_and_is_separate():
    reg = sl.LocalizerRegistry.load()
    assert reg.approved_keys() == [] and reg.records()
    assert all(r["status"] != "APPROVED" for r in reg.records().values())
    gen = json.load(open(os.path.join(HERE, "gan", "generator_approvals.json"), encoding="utf-8"))
    assert "localizers" not in gen
    yolo = reg.records()["yolo-anomaly-best_data_patch_v8s"]
    assert yolo["status"] == "UNKNOWN" and yolo["weights_sha256"] == sha_file(os.path.join(HERE, "best_data_patch_v8s.pt"))


# ------------------------------------------------------------------ generation_mask
def test_valid_generation_mask_label_and_metadata(mask_batch):
    env, m, bdir = mask_batch
    for meta in metas(bdir):
        validate_image_metadata(meta)
        assert meta["schema_version"] == 2 and meta["label_source"] == "generation_mask" and meta["label_status"] == "LABELED"
        lp = os.path.join(bdir, meta["label_file"])
        assert meta["label_sha256"] == sha_file(lp) and meta["class_mapping_hash"] == sl.mapping_hash(NAMES)
        ev = meta["label_evidence"]
        assert ev["mask_sha256"] == meta["mask_sha256"] == sha_file(os.path.join(bdir, meta["mask_file"]))
        assert ev["threshold"] == 0.10 and ev["generated_box"] == meta["label_box_xyxy"] == [10, 10, 40, 40]
        stems = {os.path.splitext(os.path.basename(meta[k]))[0] for k in ("image_file", "mask_file", "label_file")}
        assert stems == {meta["synthetic_id"]}
        assert open(lp, encoding="utf-8").read() == f"{ERO} 0.390625 0.390625 0.468750 0.468750\n"
    rep = sl.batch_label_report(bdir)
    assert rep["status_counts"] == {"LABELED": 2} and rep["reasons"] == [] and rep["manifest_file_problems"] == []


def test_mask_to_box_to_yolo_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(25):
        h, w = int(rng.integers(64, 400)), int(rng.integers(64, 400))
        x1, y1 = int(rng.integers(0, w - 10)), int(rng.integers(0, h - 10))
        x2, y2 = int(rng.integers(x1 + 6, w + 1)), int(rng.integers(y1 + 6, h + 1))
        mask = np.zeros((h, w), np.uint8)
        mask[y1:y2, x1:x2] = 255
        lab = sl.generation_mask_label(mask, alpha_threshold=0.1, min_mask_pixels=20, class_names=NAMES,
                                       target_class="crack", image_shape=(h, w))
        assert lab["box_xyxy"] == [x1, y1, x2, y2]
        b = sl.validate_yolo_text(lab["text"], n_classes=5, expected_class_id=0)[0]
        back = [(b["cx"] - b["w"] / 2) * w, (b["cy"] - b["h"] / 2) * h, (b["cx"] + b["w"] / 2) * w, (b["cy"] + b["h"] / 2) * h]
        assert all(abs(a - e) <= 1.0 for a, e in zip(back, [x1, y1, x2, y2]))


def test_generator_box_must_equal_the_box_derived_from_its_mask():
    mask = np.zeros((64, 64), np.uint8)
    mask[10:40, 10:40] = 200
    with pytest.raises(sl.LabelInvalid, match="differs from the box derived"):
        sl.generation_mask_label(mask, alpha_threshold=0.1, min_mask_pixels=20, class_names=NAMES, target_class="erosion",
                                 image_shape=(64, 64), generator_box=[0, 0, 64, 64])
    with pytest.raises(sl.LabelInvalid, match="too few"):
        sl.generation_mask_label(np.zeros((64, 64), np.uint8), alpha_threshold=0.1, min_mask_pixels=20, class_names=NAMES,
                                 target_class="erosion", image_shape=(64, 64))
    with pytest.raises(sl.LabelInvalid, match="mask shape"):
        sl.generation_mask_label(mask, alpha_threshold=0.1, min_mask_pixels=20, class_names=NAMES, target_class="erosion",
                                 image_shape=(32, 32))


# ------------------------------------------------------------------ strict YOLO validation
@pytest.mark.parametrize("text,needle", [
    ("7 0.5 0.5 0.1 0.1\n", "outside 0..4"),
    ("x 0.5 0.5 0.1 0.1\n", "not a non-negative integer"),
    ("2.0 0.5 0.5 0.1 0.1\n", "not a non-negative integer"),
    ("-1 0.5 0.5 0.1 0.1\n", "not a non-negative integer"),
])
def test_invalid_class(text, needle):
    with pytest.raises(sl.LabelInvalid, match=needle):
        sl.validate_yolo_text(text, n_classes=5)


@pytest.mark.parametrize("text,needle", [
    ("2 nan 0.5 0.1 0.1\n", "finite"), ("2 0.5 inf 0.1 0.1\n", "finite"), ("2 abc 0.5 0.1 0.1\n", "non-numeric"),
    ("2 -0.1 0.5 0.1 0.1\n", "centre"), ("2 0.5 1.5 0.1 0.1\n", "centre"), ("2 0.5 0.5 1.2 0.1\n", "width and height"),
    ("2 0.5 0.5 0.1\n", "5 tokens"), ("2 0.5 0.5 0.1 0.1 0.3\n", "5 tokens"),
])
def test_invalid_coordinates(text, needle):
    with pytest.raises(sl.LabelInvalid, match=needle):
        sl.validate_yolo_text(text, n_classes=5)


@pytest.mark.parametrize("text", ["2 0.98 0.5 0.1 0.1\n", "2 0.5 0.02 0.1 0.1\n", "2 0.5 0.5 1.0 0.1\n".replace("0.5 0.5 1.0", "0.6 0.5 1.0")])
def test_bbox_outside_image(text):
    with pytest.raises(sl.LabelInvalid, match="outside the image"):
        sl.validate_yolo_text(text, n_classes=5)
    sl.validate_yolo_text("2 0.950000 0.5 0.1 0.1\n", n_classes=5)  # touching the edge is inside


def test_zero_sized_bbox():
    for t in ("2 0.5 0.5 0 0.1\n", "2 0.5 0.5 0.1 0.0\n"):
        with pytest.raises(sl.LabelInvalid, match="width and height"):
            sl.validate_yolo_text(t, n_classes=5)
    with pytest.raises(sl.LabelInvalid):
        sl.check_box_in_image([10, 10, 10, 20], 64, 64)
    with pytest.raises(sl.LabelInvalid):
        sl.check_box_in_image([10, 10, 70, 20], 64, 64)


def test_duplicate_label_lines():
    with pytest.raises(sl.LabelInvalid, match="duplicate"):
        sl.validate_yolo_text("2 0.5 0.5 0.1 0.1\n2 0.5 0.5 0.1 0.1\n", n_classes=5)
    with pytest.raises(sl.LabelInvalid, match="duplicate"):
        sl.validate_yolo_text("2 0.5 0.5 0.1 0.1\n2 0.500000 0.5 0.100 0.1\n", n_classes=5)


def test_missing_newline_crlf_blank_and_empty():
    with pytest.raises(sl.LabelInvalid, match="newline"):
        sl.validate_yolo_text("2 0.5 0.5 0.1 0.1", n_classes=5)
    with pytest.raises(sl.LabelInvalid, match="LF"):
        sl.validate_yolo_text("2 0.5 0.5 0.1 0.1\r\n", n_classes=5)
    with pytest.raises(sl.LabelInvalid, match="blank"):
        sl.validate_yolo_text("2 0.5 0.5 0.1 0.1\n\n", n_classes=5)
    for empty in ("", "\n", "   \n"):
        with pytest.raises(sl.LabelInvalid, match="never mean verified clean"):
            sl.validate_yolo_text(empty, n_classes=5)


def test_filename_stem_mismatch():
    sl.check_names("syn_b_0001", {"image": "images/syn_b_0001.png", "label": "labels/syn_b_0001.txt", "mask": None})
    with pytest.raises(sl.LabelInvalid, match="does not match synthetic_id"):
        sl.check_names("syn_b_0001", {"image": "images/syn_b_0001.png", "label": "labels/syn_b_0002.txt"})


def test_target_class_mismatch():
    with pytest.raises(sl.LabelInvalid, match="does not match the target class"):
        sl.validate_yolo_text("0 0.5 0.5 0.1 0.1\n", n_classes=5, expected_class_id=ERO)
    with pytest.raises(sl.LabelInvalid, match="not in the class mapping"):
        sl.generation_mask_label(np.full((32, 32), 255, np.uint8), alpha_threshold=0.1, min_mask_pixels=20,
                                 class_names=NAMES, target_class="rust", image_shape=(32, 32))


def test_target_class_mismatch_in_metadata_is_invalid_on_disk(mask_batch):
    env, m, bdir = mask_batch
    meta = dict(metas(bdir)[0], target_class="crack")
    r = sl.verify_image_label(bdir, meta, NAMES)
    assert r["status"] == "INVALID" and any("target_class" in p for p in r["problems"])


# ------------------------------------------------------------------ read-back and tamper detection
def test_label_read_back_validation(tmp_path, monkeypatch):
    p = str(tmp_path / "labels" / "syn_x_0000.txt")
    sha = sl.write_label_and_verify(p, "2 0.5 0.5 0.1 0.1\n", n_classes=5, expected_class_id=2)
    assert sha == sha_file(p) and not os.access(p, os.W_OK)
    import gan.synthetic_labels as mod
    real_write = mod.write_bytes
    monkeypatch.setattr(mod, "write_bytes", lambda path, data, lock=False: real_write(path, b"2 0.5 0.5 0.1\n", lock))
    with pytest.raises(sl.LabelInvalid, match="read back"):
        sl.write_label_and_verify(str(tmp_path / "labels" / "syn_x_0001.txt"), "2 0.5 0.5 0.1 0.1\n", n_classes=5,
                                  expected_class_id=2)


def test_tampered_label_on_disk_is_invalid_and_blocks_training(mask_batch):
    env, m, bdir = mask_batch
    meta = metas(bdir)[0]
    lp = os.path.join(bdir, meta["label_file"])
    unlock(lp)
    open(lp, "w", newline="\n").write("2 0.5 0.5 0.2 0.2\n")
    r = sl.verify_image_label(bdir, meta, NAMES)
    assert r["status"] == "INVALID" and any("sha256" in p for p in r["problems"])
    e = separation.evaluate_eligibility(bdir, separation.load_holdout_lineage(env.cfg))
    assert "LABEL_STATUS_INVALID" in e["reasons"] and e["training_eligible"] is False and e["evaluation_eligible"] is False


def test_mask_hash_mismatch_is_invalid(mask_batch):
    env, m, bdir = mask_batch
    meta = metas(bdir)[0]
    mp = os.path.join(bdir, meta["mask_file"])
    unlock(mp)
    import cv2
    ok, buf = cv2.imencode(".png", np.full((64, 64), 255, np.uint8))
    open(mp, "wb").write(buf.tobytes())
    r = sl.verify_image_label(bdir, meta, NAMES)
    assert r["status"] == "INVALID" and any("mask" in p for p in r["problems"])
    bad = dict(meta, mask_sha256="0" * 64)
    with pytest.raises(ProvenanceError, match="mask_sha256"):
        validate_image_metadata(bad)


def test_stray_label_file_in_batch_is_invalid(mask_batch):
    env, m, bdir = mask_batch
    open(os.path.join(bdir, "labels", "syn_stray_0000.txt"), "w").write("2 0.5 0.5 0.1 0.1\n")
    rep = sl.batch_label_report(bdir)
    assert rep["stray_label_files"] == ["syn_stray_0000.txt"] and "LABEL_STATUS_INVALID" in rep["reasons"]


# ------------------------------------------------------------------ none
def test_none_writes_no_label_and_never_an_empty_file(gan_env):
    m = translator_runner(gan_env).execute(tr_req())
    bdir = os.path.join(gan_env.root, m["batch_id"])
    assert m["status"] == "COMPLETED" and m["produced_quantity"] == 2
    assert not os.path.exists(os.path.join(bdir, "labels")) and not os.path.exists(os.path.join(bdir, "masks"))
    assert [f for _, _, fs in os.walk(bdir) for f in fs if f.endswith(".txt")] == []
    for meta in metas(bdir):
        validate_image_metadata(meta)
        assert meta["label_source"] == "none" and meta["label_status"] == "UNLABELED"
        assert meta["label_file"] is None and meta["label_sha256"] is None and meta["label_box_xyxy"] is None
        assert meta["mask_sha256"] is None and meta["label_evidence"]["reason"]
        assert meta["training_eligible"] is False and meta["evaluation_eligible"] is False
    assert len(m["files"]) == 4 and {f["kind"] for f in m["files"]} == {"image", "meta"}
    assert m["label_summary"] == {"label_source": {"none": 2}, "label_status": {"UNLABELED": 2}}


def test_none_metadata_cannot_carry_a_label_or_an_empty_file(gan_env, tmp_path):
    m = translator_runner(gan_env).execute(tr_req(quantity=1))
    bdir = os.path.join(gan_env.root, m["batch_id"])
    meta = metas(bdir)[0]
    for bad in (dict(meta, label_file="labels/x.txt"), dict(meta, label_sha256="a" * 64),
                dict(meta, label_status="LABELED"), dict(meta, label_evidence={}), dict(meta, training_eligible=True)):
        with pytest.raises(ProvenanceError):
            validate_image_metadata(bad)
    with pytest.raises(sl.LabelInvalid):
        sl.none_fields("")
    os.makedirs(os.path.join(bdir, "labels"))
    open(os.path.join(bdir, "labels", meta["synthetic_id"] + ".txt"), "w").close()  # an EMPTY label file
    r = sl.verify_image_label(bdir, meta, NAMES)
    assert r["status"] == "INVALID" and any("no label file" in p for p in r["problems"])


def test_none_is_training_ineligible(gan_env):
    m = translator_runner(gan_env).execute(tr_req())
    for reasons in (m["eligibility_reasons"],
                    separation.evaluate_eligibility(os.path.join(gan_env.root, m["batch_id"]),
                                                    separation.load_holdout_lineage(gan_env.cfg))["reasons"]):
        assert {"LABEL_SOURCE_NONE", "LABEL_STATUS_UNLABELED", "NO_LABELED_IMAGES"} <= set(reasons)
    assert m["training_eligible"] is False and m["evaluation_eligible"] is False


def test_translation_generator_may_not_supply_a_box(gan_env):
    m = translator_runner(gan_env, box=True).execute(tr_req(quantity=1))
    assert m["produced_quantity"] == 0 and m["status"] == "FAILED"
    att = m["failures"][0]["attempts"][0]
    assert "LABEL_INVALID" in att["message"] and "may not supply a mask or box" in att["message"]


def test_cyclegan_poc_outputs_remain_unlabeled_read_only():
    """READ-ONLY check of the real CycleGAN PoC outputs."""
    before = tree(REAL_POC)
    rep = sl.cyclegan_poc_label_report(REAL_POC)
    assert rep["outputs"] >= 2 and rep["all_unlabeled"] is True  # smoke outputs plus any DEMO_EXPERIMENT_ONLY outputs
    for run in rep["runs"]:
        assert all(o["label_source"] == "none" and o["label_file"] is None and o["label_status"] == "UNLABELED"
                   for o in run["outputs"])
        e = separation.evaluate_eligibility(os.path.join(REAL_POC, run["run_id"]), separation.HoldoutLineage())
        assert e["training_eligible"] is False and e["evaluation_eligible"] is False
        assert e["label_reasons"] == ["LABEL_SOURCE_NONE", "LABEL_STATUS_UNLABELED"]
    assert tree(REAL_POC) == before


def test_cyclegan_report_flags_a_label_file(tmp_path):
    run = tmp_path / "cyclegan_poc" / "infer_x"
    (run / "outputs").mkdir(parents=True)
    (run / "meta").mkdir()
    (run / "outputs" / "o.png").write_bytes(b"png")
    json.dump({"label_source": "none", "training_eligible": False, "evaluation_eligible": False},
              open(run / "meta" / "o.json", "w"))
    json.dump({"label_source": "none", "yolo_label_created": False, "training_eligible": False, "evaluation_eligible": False,
               "production_use_allowed": False, "outputs": [{"file": "outputs/o.png", "sha256": sha_file(str(run / "outputs" / "o.png"))}]},
              open(run / "poc_infer_manifest.json", "w"))
    assert sl.cyclegan_poc_label_report(str(tmp_path / "cyclegan_poc"))["all_unlabeled"] is True
    (run / "labels").mkdir()
    (run / "labels" / "o.txt").write_text("")
    rep = sl.cyclegan_poc_label_report(str(tmp_path / "cyclegan_poc"))
    assert rep["all_unlabeled"] is False and any("label" in p for p in rep["runs"][0]["problems"])


# ------------------------------------------------------------------ human_review
def test_human_review_unavailable_fails_closed(mask_batch):
    with pytest.raises(sl.HumanReviewNotAvailable) as ex:
        sl.create_human_review_label("anything")
    assert str(ex.value).startswith("HUMAN_REVIEW_NOT_AVAILABLE")
    assert sl.HUMAN_REVIEW_WORKFLOW_AVAILABLE is False
    env, m, bdir = mask_batch
    meta = dict(metas(bdir)[0], label_source="human_review", label_status="LABELED",
                label_evidence={"review_event_hash": "e" * 64, "reviewer": "Jane Reviewer",
                                "review_guideline": {"version": "X", "status": "PROJECT_REVIEW_REQUIRED"}})
    r = sl.verify_image_label(bdir, meta, NAMES)
    assert r["status"] == "INVALID" and "HUMAN_REVIEW_NOT_AVAILABLE" in r["reasons"]
    assert any("audit log does not exist" in p for p in r["problems"])


def test_human_review_contract_checks_every_condition(tmp_path):
    """The contract is checkable now; consistent evidence is still REVIEW_REQUIRED (no workflow, not trainable)."""
    root = tmp_path / "synthetic"
    img = root / "b" / "images" / "syn_b_0000.png"
    img.parent.mkdir(parents=True)
    img.write_bytes(b"pixels")
    mh = sl.mapping_hash(NAMES)
    lines = [f"{ERO} 0.500000 0.500000 0.100000 0.100000"]
    log = sl.synthetic_review_log_path(str(root))
    os.makedirs(os.path.dirname(log))
    ev = {"type": sl.SYNTHETIC_REVIEW_EVENT, "reviewer": "Jane Reviewer", "synthetic_id": "syn_b_0000",
          "image_sha256": sha_file(str(img)), "mapping_hash": mh, "yolo_lines": lines, "seq": 1, "prev_hash": "0" * 64}
    from gan.provenance import canonical, sha256_bytes
    ev["hash"] = sha256_bytes(canonical(ev).encode())
    open(log, "w").write(canonical(ev) + "\n")
    meta = {"synthetic_id": "syn_b_0000", "image_sha256": ev["image_sha256"], "class_mapping_hash": mh, "class_id": ERO,
            "label_evidence": {"review_event_hash": ev["hash"], "reviewer": "Jane Reviewer",
                               "review_guideline": {"version": "X", "status": "PROJECT_REVIEW_REQUIRED"}}}
    crec = {"names": NAMES, "mapping_hash": mh}
    text = lines[0] + "\n"
    assert sl.validate_human_review_evidence(meta, text, synthetic_root=str(root), image_path=str(img), class_record=crec) == []
    def probs(**kw):
        m2 = json.loads(json.dumps(meta))
        for k, v in kw.items():
            if k.startswith("ev_"):
                m2["label_evidence"][k[3:]] = v
            else:
                m2[k] = v
        return sl.validate_human_review_evidence(m2, kw.pop("text", text) if False else text, synthetic_root=str(root),
                                                 image_path=str(img), class_record=crec)
    assert any("non-reserved" in p for p in probs(ev_reviewer="model"))
    assert any("guideline" in p for p in probs(ev_review_guideline=None))
    assert any("not found" in p for p in probs(ev_review_event_hash="f" * 64))
    assert any("image sha256" in p for p in probs(image_sha256="0" * 64))
    assert any("class mapping" in p for p in probs(class_mapping_hash="1" * 64))
    assert any("differs from the boxes" in p for p in sl.validate_human_review_evidence(
        meta, f"{ERO} 0.4 0.4 0.1 0.1\n", synthetic_root=str(root), image_path=str(img), class_record=crec))
    open(log, "w").write(canonical(dict(ev, reviewer="Someone Else")) + "\n")  # tampered event
    assert any("hash mismatch" in p for p in sl.validate_human_review_evidence(
        meta, text, synthetic_root=str(root), image_path=str(img), class_record=crec))


def test_reserved_human_reviewer_rejected_in_metadata():
    base = {"label_source": "human_review", "label_status": "LABELED", "label_file": "labels/s.txt",
            "label_sha256": "a" * 64, "class_mapping_hash": "b" * 64, "evaluation_eligible": False,
            "label_evidence": {"review_event_hash": "c" * 64, "reviewer": "yolo", "review_guideline": {"version": "v"}}}
    for name in ("yolo", "Model", " auto ", ""):
        base["label_evidence"]["reviewer"] = name
        assert any("reviewer" in p for p in sl.validate_label_metadata(base))
    base["label_evidence"]["reviewer"] = "Jane Reviewer"
    assert sl.validate_label_metadata(base) == []


# ------------------------------------------------------------------ approved_localizer
FULL = {"status": "APPROVED", "name": "loc", "version": "1", "weights_sha256": "d" * 64,
        "software_license_decision": "approved by legal (TEST FIXTURE)", "weights_license_evidence": "ref-1",
        "holdout_evaluation_reference": "eval-1", "approved_at": "2026-01-01T00:00:00+00:00",
        "approved_by": "Test Fixture Owner", "evidence": "ref-2"}


def test_unapproved_localizer_rejected():
    reg = sl.LocalizerRegistry.load()
    for key in reg.records():
        with pytest.raises(sl.LocalizerNotApproved) as ex:
            reg.require_approved(key)
        assert str(ex.value).startswith("LOCALIZER_NOT_APPROVED")
    with pytest.raises(sl.LocalizerNotApproved):
        sl.approved_localizer_fields(reg, "yolo-anomaly-best_data_patch_v8s", reg.records()["yolo-anomaly-best_data_patch_v8s"]["weights_sha256"],
                                     label_text="2 0.5 0.5 0.1 0.1\n", label_file="labels/s.txt", n_classes=5, class_id=2,
                                     class_record={"mapping_hash": "a" * 64})
    with pytest.raises(sl.LocalizerNotApproved, match="no record"):
        reg.require_approved("unknown-localizer")


def test_localizer_missing_weight_hash_rejected():
    for bad in (None, "", "abc", "D" * 64):
        rec = dict(FULL, weights_sha256=bad)
        with pytest.raises(sl.LocalizerNotApproved, match="weights_sha256"):
            sl.LocalizerRegistry.from_dict({"localizers": {"loc": rec}}).require_approved("loc")
    with pytest.raises(sl.LocalizerNotApproved, match="differs"):
        sl.LocalizerRegistry.from_dict({"localizers": {"loc": FULL}}).require_approved("loc", "e" * 64)


def test_localizer_approval_evidence_required():
    for f in sl.REQUIRED_LOCALIZER_FIELDS:
        with pytest.raises(sl.LocalizerNotApproved, match=f):
            sl.LocalizerRegistry.from_dict({"localizers": {"loc": dict(FULL, **{f: None})}}).require_approved("loc")
    for over in ({"status": "UNKNOWN"}, {"approved_at": "2026-01-01T00:00:00"}, {"approved_by": "model"},
                 {"evidence": sl.SYNTHETIC_TEST_EVIDENCE}):
        with pytest.raises(sl.LocalizerNotApproved):
            sl.LocalizerRegistry.from_dict({"localizers": {"loc": dict(FULL, **over)}}).require_approved("loc")
    reg = sl.LocalizerRegistry.from_dict({"localizers": {"loc": FULL}})  # control: the gate is not constant false
    f = sl.approved_localizer_fields(reg, "loc", "d" * 64, label_text="2 0.5 0.5 0.1 0.1\n", label_file="labels/s.txt",
                                     n_classes=5, class_id=2, class_record={"mapping_hash": "a" * 64})
    assert f["label_source"] == "approved_localizer" and f["label_evidence"]["approval_record_hash"] == reg.record_hash(FULL)


def test_model_prediction_is_not_a_label_source():
    meta = {"label_source": "model_prediction", "label_status": "LABELED", "label_file": "x", "label_sha256": "a" * 64,
            "class_mapping_hash": "b" * 64, "label_evidence": {}, "evaluation_eligible": False}
    assert any("unknown label_source" in p for p in sl.validate_label_metadata(meta))


def test_localizer_labels_in_a_batch_block_training(mask_batch):
    env, m, bdir = mask_batch
    reg = sl.LocalizerRegistry.load()
    rec = reg.records()["yolo-anomaly-best_data_patch_v8s"]
    meta = dict(metas(bdir)[0], label_source="approved_localizer",
                label_evidence={"localizer_name": rec["name"], "localizer_version": "x", "weights_sha256": rec["weights_sha256"],
                                "approval_record_hash": reg.record_hash(rec)})
    r = sl.verify_image_label(bdir, meta, NAMES, reg)
    assert r["status"] == "INVALID" and "LOCALIZER_NOT_APPROVED" in r["reasons"]


# ------------------------------------------------------------------ schema
def test_schema2_metadata_requires_the_label_fields(mask_batch):
    env, m, bdir = mask_batch
    meta = metas(bdir)[0]
    for f in sl.LABEL_META_FIELDS:
        bad = dict(meta)
        bad.pop(f)
        with pytest.raises(ProvenanceError, match=f):
            validate_image_metadata(bad)
    for over in ({"label_status": "INVALID"}, {"label_status": "UNLABELED"}, {"evaluation_eligible": True},
                 {"generation_mode": "HEALTHY_TO_DEFECT_TRANSLATION"}, {"label_sha256": None}):
        with pytest.raises(ProvenanceError):
            validate_image_metadata(dict(meta, **over))


# ------------------------------------------------------------------ class mapping provenance
def test_class_mapping_hash_recorded(mask_batch):
    env, m, bdir = mask_batch
    assert m["class_mapping_hash"] == sl.mapping_hash(NAMES)
    prov = m["class_mapping_provenance"]
    assert prov["file_sha256"] == sha_file(os.path.join(env.ws, "class_mapping.json"))
    assert prov["stored_mapping_hash"] == "h" * 64 and prov["hash_verified"] is False and prov["production_approved"] is False
    assert "CLASS_MAPPING_NOT_PRODUCTION_APPROVED" in m["eligibility_reasons"]
    assert all(x["class_mapping_hash"] == sl.mapping_hash(NAMES) for x in metas(bdir))


def test_real_class_mapping_provenance_read_only():
    before = sha_file(REAL_MAPPING)
    rec = sl.class_mapping_record(REAL_MAPPING)
    assert rec["mapping_hash"] == rec["stored_mapping_hash"] == ar.mapping_hash(rec["names"]) and rec["hash_verified"] is True
    assert rec["names"] == NAMES and rec["approved_by"] == "Sravani Goddalla"
    assert rec["production_approved"] is False and rec["production_approval_problems"]
    assert sha_file(REAL_MAPPING) == before == rec["file_sha256"]


def test_production_approval_rules(tmp_path):
    h = sl.mapping_hash(NAMES)
    good = {"names": NAMES, "mapping_hash": h, "production_approval": {
        "status": "APPROVED", "approved_by": "Test Fixture Owner", "approved_at": "2026-01-01T00:00:00+00:00",
        "evidence_reference": "TEST-FIXTURE-ONLY", "mapping_hash": h}}
    assert sl.production_approval_check(good, h)[0] is True
    for over in ({"status": "TEST_ONLY"}, {"approved_by": "auto"}, {"approved_at": "2026"},
                 {"evidence_reference": sl.SYNTHETIC_TEST_EVIDENCE}, {"mapping_hash": "0" * 64}):
        bad = json.loads(json.dumps(good))
        bad["production_approval"].update(over)
        assert sl.production_approval_check(bad, h)[0] is False


# ------------------------------------------------------------------ real ground truth protection
@pytest.mark.parametrize("variant", ["synthetic_dir", "crop_review_dir", "poc_dir", "flag"])
def test_synthetic_ground_truth_export_refused(tmp_path, variant):
    import shutil
    cfg, paths = _annotation_setup(tmp_path, False)
    sug_p = os.path.join(paths["suggestions"], "b.json")
    sug = json.load(open(sug_p, encoding="utf-8"))
    if variant == "flag":
        sug["synthetic"] = True
    else:
        folder = {"synthetic_dir": "synthetic", "crop_review_dir": "crop_review", "poc_dir": "cyclegan_poc"}[variant]
        dst = tmp_path / "data" / folder / "batch" / "images" / "b.png"
        dst.parent.mkdir(parents=True)
        shutil.copyfile(sug["image_path"], dst)
        sug["image_path"] = str(dst)
    unlock(sug_p)
    json.dump(sug, open(sug_p, "w", encoding="utf-8"))
    ar.record_review(cfg, "b", "verified_clean", "Alice")  # the latest review snapshots the synthetic suggestion
    res = ar.export_ground_truth(cfg)
    assert res["exported"] == 0 and os.listdir(paths["gt_labels"]) == [] and os.listdir(paths["gt_images"]) == []
    assert res["skipped"] and res["skipped"][0]["image_id"] == "b"
    assert res["skipped"][0]["reason"] in ("SYNTHETIC", "REVIEW_CANDIDATE_CROP_DATA", "POC_SYNTHETIC_WORKING_DATA")


def test_synthetic_refusal_reason_cases(tmp_path):
    assert ar.synthetic_refusal_reason("frame1", {"image_path": str(tmp_path / "real" / "frame1.png")}) is None
    assert ar.synthetic_refusal_reason("syn_b_0000", {"image_path": str(tmp_path / "real" / "x.png")}) == "SYNTHETIC"
    assert ar.synthetic_refusal_reason("x", {"image_path": str(tmp_path / "real" / "x.png"), "label_source": "none"}) == "SYNTHETIC"
    assert ar.synthetic_refusal_reason("x", {"image_path": str(tmp_path / "synthetic" / "b" / "x.png")}) == "SYNTHETIC"


def test_real_ground_truth_is_untouched_by_label_code():
    gt = os.path.join(HERE, "gan_data", "ground_truth")
    before = tree(gt) if os.path.isdir(gt) else None
    for b in REAL_V2:
        sl.batch_label_report(os.path.join(REAL_SYN, b))
    assert (tree(gt) if os.path.isdir(gt) else None) == before


# ------------------------------------------------------------------ legacy and regression
def test_procedural_v1_remains_quarantined(gan_env):
    d = make_legacy_batch(gan_env)
    y = sha_file(os.path.join(d, "data.yaml"))
    e = separation.evaluate_eligibility(d, separation.load_holdout_lineage(gan_env.cfg))
    assert e["reasons"] == ["QUARANTINED_LEGACY"] and e["training_eligible"] is False and e["evaluation_eligible"] is False
    assert sha_file(os.path.join(d, "data.yaml")) == y


def test_real_procedural_v1_batches_remain_quarantined_read_only():
    for b in REAL_V1:
        d = os.path.join(REAL_SYN, b)
        before = tree(d)
        e = separation.evaluate_eligibility(d, separation.HoldoutLineage())
        assert e["kind"] == "legacy" and e["reasons"] == ["QUARANTINED_LEGACY"]
        assert e["training_eligible"] is False and e["evaluation_eligible"] is False
        assert os.path.isfile(os.path.join(d, "data.yaml")) and tree(d) == before


def test_real_procedural_v2_batches_validate_read_only():
    for b in REAL_V2:
        d = os.path.join(REAL_SYN, b)
        before = tree(d)
        rep = sl.batch_label_report(d)
        assert rep["status_counts"] == {"LABELED": 3} and rep["reasons"] == [] and rep["manifest_file_problems"] == []
        assert rep["stray_label_files"] == [] and all(i["schema_version"] == 1 for i in rep["images"])
        e = separation.evaluate_eligibility(d, separation.HoldoutLineage())
        assert e["training_eligible"] is False and e["evaluation_eligible"] is False
        assert {"LICENSE_GATE_NOT_APPROVED", "CLASS_MAPPING_NOT_PRODUCTION_APPROVED", "HOLDOUT_NOT_AVAILABLE"} <= set(e["reasons"])
        assert tree(d) == before


def test_procedural_v2_regression(gan_env):
    m = BatchRunner(gan_env.cfg).execute(BatchRequest(generator="procedural-v2", target_class="erosion", component="blade",
                                                      development_only=True, quantity=2, batch_seed=42))
    bdir = os.path.join(gan_env.root, m["batch_id"])
    assert m["status"] == "COMPLETED" and len(m["files"]) == 8
    for meta in metas(bdir):
        validate_image_metadata(meta)
        assert meta["label_source"] == "generation_mask" and meta["label_status"] == "LABELED"
        mask = __import__("cv2").imread(os.path.join(bdir, meta["mask_file"]), __import__("cv2").IMREAD_UNCHANGED)
        assert mask_to_box(mask, 0.10, 20) == meta["label_box_xyxy"] == meta["label_evidence"]["generated_box"]
    assert sl.batch_label_report(bdir)["status_counts"] == {"LABELED": 2}


def test_evaluation_eligibility_is_always_false(gan_env, tmp_path):
    lineage = separation.load_holdout_lineage(gan_env.cfg)
    dirs = [os.path.join(gan_env.root, flaky_runner(gan_env).execute(flaky_req(quantity=1))["batch_id"]),
            os.path.join(gan_env.root, translator_runner(gan_env).execute(tr_req(quantity=1))["batch_id"]),
            make_legacy_batch(gan_env)]
    poc = tmp_path / "x" / "cyclegan_poc" / "r"
    poc.mkdir(parents=True)
    dirs.append(str(poc))
    for d in dirs:
        assert separation.evaluate_eligibility(d, lineage)["evaluation_eligible"] is False
    with pytest.raises(ProvenanceError):
        validate_image_metadata(dict(metas(dirs[0])[0], evaluation_eligible=True))
