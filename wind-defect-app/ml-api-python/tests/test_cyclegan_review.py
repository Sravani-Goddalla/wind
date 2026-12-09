"""CycleGAN demo human visual-QC package (DEMO_EXPERIMENT_ONLY). No model is run; the inference run is read-only."""
import hashlib
import json
import os
import shutil

import numpy as np
import pytest
from PIL import Image

import gan_curation as gc
from gan import inspection_guard as ig
from gan.poc import cyclegan_review as cr
from gan.synthetic_registry import build_registry

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_INFER = os.path.join(HERE, "gan_data", "cyclegan_poc", "demo_infer_cgdemo_20261115T144909Z")
REAL_REVIEW = os.path.join(HERE, "gan_data", "cyclegan_poc", "demo_review_cgdemo_20261115T144909Z")
CK = {"G_A": "a" * 64, "G_B": "b" * 64}
real_package = pytest.mark.skipif(not os.path.isfile(os.path.join(REAL_REVIEW, cr.DEMO_MANIFEST)),
                                  reason="real review package not built")


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _tree(root):
    out = {}
    for a, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(a, f)
            out[os.path.relpath(p, root)] = (_sha(p), os.stat(p).st_mtime_ns)
    return out


def _png(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(path)


def make_run(tmp_path, n_a=13, n_b=7, poc_name="cyclegan_poc"):
    """A fake inference run with the real layout: manifest, per-output metadata, outputs and source crops."""
    poc = tmp_path / poc_name
    infer = poc / "demo_infer_x"
    rng = np.random.default_rng(7)
    outputs = []
    for k in range(n_a + n_b):
        d = "G_A" if k < n_a else "G_B"
        crop = f"CRP-{k:016x}"
        src = poc / "demo_x" / "inputs" / ("A" if d == "G_A" else "B") / f"{crop}.png"
        _png(str(src), rng.integers(0, 255, (64, 64, 3)))
        oid = f"{crop}__cyclegan_demo_fake{'B' if d == 'G_A' else 'A'}"
        out = infer / "outputs" / f"{oid}.png"
        _png(str(out), rng.integers(0, 255, (32, 32, 3)))
        label = "G_A healthy->erosion style" if d == "G_A" else "G_B erosion->healthy style"
        meta = {**cr.FIXED_POLICY, "run_id": "demo_infer_x", "direction": label, "output_file": f"outputs/{oid}.png",
                "output_sha256": _sha(out), "source_crop_id": crop, "source_sha256": _sha(src),
                "source_image": {"crop_id": crop, "path": str(src), "sha256": _sha(src),
                                 "original_source_frame": "frame.png", "original_source_frame_sha256": "f" * 64},
                "checkpoint": {"file": f"e/latest_net_{d}.pth", "sha256": CK[d]}, "checkpoint_sha256": CK[d],
                "repository_commit": "2a7a", "coarse_similarity_to_training_crop": k == 3,
                "min_dhash_bits_to_training_crop": 6 if k == 3 else 20, "source_review_status": "unreviewed",
                "status": "POC_ONLY", "yolo_label_created": False, "label_file": None}
        (infer / "meta").mkdir(parents=True, exist_ok=True)
        (infer / "meta" / f"{oid}.json").write_text(json.dumps(meta), encoding="utf-8")
        outputs.append({"file": f"outputs/{oid}.png", "sha256": _sha(out), "source_sha256": _sha(src), "direction": label,
                        "source_crop_id": crop})
    man = {"run_id": "demo_infer_x", "demo_run_id": "x", "checkpoints": {d: {"file": "f", "sha256": s} for d, s in CK.items()},
           "repository": {"commit": "2a7a"}, "outputs": outputs, "limitations": ["fixture"], **cr.FIXED_POLICY}
    (infer / cr.INFER_MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    return poc, infer


@pytest.fixture
def pkg(tmp_path):
    poc, infer = make_run(tmp_path)
    review = poc / "demo_review_x"
    man = cr.build_package(str(infer), str(review), created_at="2026-01-01T00:00:00+00:00")
    return {"poc": poc, "infer": infer, "review": review, "manifest": man}


def full_export(man, reviewer="TEST_ONLY Reviewer", decision="NEEDS_DISCUSSION", notes=""):
    return {"run_id": man["run_id"], "inference_manifest_sha256": man["inference_manifest_sha256"],
            "decisions": [{"reviewer": reviewer, "reviewed_at": "2026-01-02T10:00:00Z", "run_id": man["run_id"],
                           "source_crop_id": it["source_crop_id"], "output_id": it["output_id"], "direction": it["direction"],
                           "decision": decision, "notes": notes} for it in man["items"]]}


# ----------------------------------------------------------------- package contents
def test_package_has_twenty_items_13_g_a_7_g_b(pkg):
    m = pkg["manifest"]
    assert m["output_count"] == 20 and len(m["items"]) == 20
    assert m["counts_by_direction"] == {"G_A": 13, "G_B": 7}
    assert [i["direction"] for i in m["items"]].count("G_A") == 13
    page = (pkg["review"] / cr.INDEX).read_text(encoding="utf-8")
    assert page.count("class='item'") == 20
    assert cr.BANNER_1 in page and cr.BANNER_2 in page


def test_manifest_records_every_required_field_and_fixed_policy(pkg):
    for it in pkg["manifest"]["items"]:
        for k, v in {"synthetic": True, "purpose": "DEMO_EXPERIMENT_ONLY", "production_validated": False,
                     "generator": "CycleGAN", "training_eligible": False, "evaluation_eligible": False,
                     "label_source": "none", "human_review_status": "PENDING", "run_id": "demo_infer_x"}.items():
            assert it[k] == v, k
        for k in ("direction", "source_crop_id", "source_sha256", "checkpoint_sha256", "output_sha256",
                  "repository_commit", "automated_qc_indicators"):
            assert it[k] not in (None, ""), k
    assert pkg["manifest"]["images_copied"] is False and pkg["manifest"]["human_decisions_recorded"] == 0


def test_source_and_output_hashes_match_files(pkg):
    for it in pkg["manifest"]["items"]:
        assert _sha(os.path.join(pkg["review"], it["output_file"])) == it["output_sha256"]
        assert _sha(os.path.join(pkg["review"], it["source_file"])) == it["source_sha256"]
    assert cr.verify_package(str(pkg["review"])) == []


def test_build_does_not_modify_the_inference_run_or_sources(tmp_path):
    poc, infer = make_run(tmp_path)
    before = _tree(str(poc))
    cr.build_package(str(infer), str(poc / "demo_review_x"), created_at="2026-01-01T00:00:00+00:00")
    after = _tree(str(poc))
    assert {k: v for k, v in after.items() if not k.startswith("demo_review_x")} == before
    assert not [f for f in after if f.startswith("demo_review_x") and f.lower().endswith(".png")]  # nothing copied


def test_changed_output_is_detected(pkg):
    out = os.path.join(pkg["review"], pkg["manifest"]["items"][0]["output_file"])
    with open(out, "ab") as f:
        f.write(b"x")
    assert any("output file changed" in p for p in cr.verify_package(str(pkg["review"])))
    with pytest.raises(cr.ReviewError, match="output hash mismatch"):
        cr.load_run(str(pkg["infer"]))


def test_package_is_write_once_and_outside_the_run(pkg):
    with pytest.raises(cr.ReviewError, match="already exists"):
        cr.build_package(str(pkg["infer"]), str(pkg["review"]))
    with pytest.raises(cr.ReviewError, match="outside the inference run"):
        cr.build_package(str(pkg["infer"]), str(pkg["infer"] / "review"))


def test_nothing_is_pre_selected(pkg):
    page = (pkg["review"] / cr.INDEX).read_text(encoding="utf-8")
    # the only 'checked' text is the export script's ':checked' selector; no input carries a checked attribute
    assert "checked" not in page.replace("input[type=radio]:checked", "")
    assert " selected" not in page and "<select" not in page
    assert page.count("type='radio'") == 20 * len(cr.DECISIONS)
    assert all(i["human_decision"] is None and i["human_review_status"] == "PENDING" for i in pkg["manifest"]["items"])
    st = cr.review_status(str(pkg["review"]))
    assert st["human_decisions_recorded"] == 0 and st["pending"] == 20 and st["review_records"] == 0


def test_page_shows_similarity_warning_and_ids(pkg):
    page = (pkg["review"] / cr.INDEX).read_text(encoding="utf-8")
    assert page.count("SIMILARITY WARNING") == 1
    for it in pkg["manifest"]["items"]:
        assert it["output_id"] in page and it["source_crop_id"] in page
    for d in cr.DECISIONS:
        assert d in page


# ----------------------------------------------------------------- export validation
def test_valid_export_is_accepted(pkg):
    ds = cr.validate_export(full_export(pkg["manifest"]), pkg["manifest"])
    assert len(ds) == 20 and all(set(d) == set(cr.EXPORT_FIELDS) for d in ds)


@pytest.mark.parametrize("decision", cr.REJECTIONS)
def test_every_rejection_requires_notes(pkg, decision):
    with pytest.raises(cr.ReviewError, match="notes are required"):
        cr.validate_export(full_export(pkg["manifest"], decision=decision, notes="  "), pkg["manifest"])
    assert cr.validate_export(full_export(pkg["manifest"], decision=decision, notes="visible grid"), pkg["manifest"])


def test_export_must_reference_valid_output_ids(pkg):
    ex = full_export(pkg["manifest"])
    ex["decisions"][0]["output_id"] = "CRP-unknown__cyclegan_demo_fakeB"
    with pytest.raises(cr.ReviewError, match="unknown output_id"):
        cr.validate_export(ex, pkg["manifest"])
    ex = full_export(pkg["manifest"])
    ex["decisions"][1]["source_crop_id"] = ex["decisions"][2]["source_crop_id"]
    ex["decisions"][3]["direction"] = "G_B" if ex["decisions"][3]["direction"] == "G_A" else "G_A"
    with pytest.raises(cr.ReviewError) as e:
        cr.validate_export(ex, pkg["manifest"])
    assert any("source_crop_id mismatch" in p for p in e.value.problems)
    assert any("direction mismatch" in p for p in e.value.problems)


def test_export_problems_are_all_reported(pkg):
    ex = full_export(pkg["manifest"], reviewer="bot")
    ex["decisions"] = ex["decisions"][:5] + [ex["decisions"][0]]
    ex["decisions"][1]["decision"] = "APPROVED"
    with pytest.raises(cr.ReviewError) as e:
        cr.validate_export(ex, pkg["manifest"])
    txt = " ".join(e.value.problems)
    for s in ("reviewer must be a named person", "duplicate decision", "invalid decision", "no decision for 15"):
        assert s in txt


@pytest.mark.parametrize("field", ["training_eligible", "evaluation_eligible", "production_validated", "label_source"])
def test_review_decisions_cannot_change_eligibility(pkg, field):
    ex = full_export(pkg["manifest"], decision="DEMO_SHORTLIST")
    ex["decisions"][0][field] = True
    with pytest.raises(cr.ReviewError, match=f"cannot set {field}"):
        cr.validate_export(ex, pkg["manifest"])
    ex = full_export(pkg["manifest"], decision="DEMO_SHORTLIST")
    ex[field] = True
    with pytest.raises(cr.ReviewError, match=f"may not set {field}"):
        cr.validate_export(ex, pkg["manifest"])


def test_imported_shortlist_keeps_every_eligibility_false(pkg, tmp_path):
    man_before = _sha(pkg["review"] / cr.DEMO_MANIFEST)
    p = tmp_path / "export.json"
    p.write_text(json.dumps(full_export(pkg["manifest"], decision="DEMO_SHORTLIST")), encoding="utf-8")
    rec = cr.import_export(str(pkg["review"]), str(p), imported_at="2026-01-03T00:00:00+00:00")
    assert rec["record"] == 1 and rec["training_eligible"] is False and rec["evaluation_eligible"] is False
    st = cr.review_status(str(pkg["review"]))
    assert st["decision_counts"]["DEMO_SHORTLIST"] == 20 and st["pending"] == 0
    assert all(i["training_eligible"] is False and i["evaluation_eligible"] is False and i["production_validated"] is False
               for i in st["items"])
    assert _sha(pkg["review"] / cr.DEMO_MANIFEST) == man_before  # the manifest is never rewritten
    assert cr.verify_package(str(pkg["review"])) == []


def test_import_refuses_invalid_export_and_writes_nothing(pkg, tmp_path):
    p = tmp_path / "export.json"
    p.write_text(json.dumps(full_export(pkg["manifest"], decision="REJECT_COLLAPSE", notes="")), encoding="utf-8")
    with pytest.raises(cr.ReviewError):
        cr.import_export(str(pkg["review"]), str(p))
    assert not (pkg["review"] / cr.REVIEW_DIR).exists()


# ----------------------------------------------------------------- synthetic / derived classification
def test_review_package_is_detected_as_synthetic_derived(pkg):
    for f in (cr.INDEX, cr.DEMO_MANIFEST, cr.QC_FILE):
        p = str(pkg["review"] / f)
        assert gc.is_synthetic(p) and gc.classify_data_path(p) == gc.POC_SYNTHETIC_WORKING_DATA
    marker = json.loads((pkg["review"] / cr.POC_MARKER).read_text(encoding="utf-8"))
    assert marker["not_holdout"] and marker["not_training_data"] and marker["not_inspection_result"]


def test_marker_detects_the_package_even_outside_a_cyclegan_poc_folder(tmp_path):
    poc, infer = make_run(tmp_path, poc_name="cyclegan_poc")
    moved = tmp_path / "elsewhere" / "review"
    cr.build_package(str(infer), str(moved), created_at="2026-01-01T00:00:00+00:00")
    assert gc.is_poc_working_data(str(moved / cr.INDEX))


def test_review_package_cannot_enter_holdout_or_inspection_results(pkg, tmp_path):
    empty = tmp_path / "no_synthetic"
    empty.mkdir()
    reg = build_registry(synthetic_root=str(empty), poc_root=str(pkg["poc"]))
    items = pkg["manifest"]["items"]
    assert len(reg.records) == 20  # outputs are registered once; the package adds no images
    outs = [os.path.normpath(os.path.join(pkg["review"], i["output_file"])) for i in items]
    assert all(reg.is_known_synthetic(_sha(p)) for p in outs)
    with pytest.raises(gc.HoldoutViolation):
        gc.assert_valid_holdout_members([str(pkg["review"] / cr.DEMO_MANIFEST)], registry=reg)
    copy_dir = tmp_path / "real_looking"
    copy_dir.mkdir()
    renamed = copy_dir / "turbine_frame_001.png"
    shutil.copyfile(outs[0], renamed)
    with pytest.raises(gc.HoldoutViolation):
        gc.assert_valid_holdout_members([str(renamed)], registry=reg)
    for p in outs:
        rej = ig.check_upload(open(p, "rb").read(), "turbine.png", registry=reg)
        assert rej and rej["error_code"] == "SYNTHETIC_IMAGE_REJECTED"
    outputs_dir = tmp_path / "outputs_new"
    (outputs_dir / "sess1").mkdir(parents=True)
    shutil.copyfile(outs[1], outputs_dir / "sess1" / "upload.png")
    res = ig.filter_results([{"session_id": "sess1"}], str(outputs_dir), registry=reg)
    assert res["visible"] == [] and res["hidden"] == 1


# ----------------------------------------------------------------- automated indicators
def test_indicators_flag_a_near_uniform_output(tmp_path):
    src = tmp_path / "s.png"
    out = tmp_path / "o.png"
    _png(str(src), np.random.default_rng(1).integers(0, 255, (64, 64, 3)))
    _png(str(out), np.full((32, 32, 3), 128))
    ind = cr.compute_indicators(str(src), str(out))
    assert ind["output_pixel_std"] == 0 and "NEAR_UNIFORM_OUTPUT" in cr.attention_flags(ind)


def test_indicators_detect_a_checkerboard_grid(tmp_path):
    rng = np.random.default_rng(2)
    base = np.repeat(np.linspace(40, 200, 64)[None, :], 64, 0)[..., None].repeat(3, 2) + rng.normal(0, 3, (64, 64, 3))
    grid = base + 25 * ((np.indices((64, 64)).sum(0) % 2)[..., None] * 2 - 1)
    _png(str(tmp_path / "s.png"), base)
    _png(str(tmp_path / "o.png"), grid)
    ind = cr.compute_indicators(str(tmp_path / "s.png"), str(tmp_path / "o.png"))
    assert ind["output_grid_peak_ratio"] > 10 * ind["source_grid_peak_ratio"]
    assert "CHECKERBOARD_PATTERN" in cr.attention_flags(ind)


def test_identical_images_have_no_difference(tmp_path):
    a = np.random.default_rng(3).integers(0, 255, (32, 32, 3))
    _png(str(tmp_path / "s.png"), a)
    _png(str(tmp_path / "o.png"), a)
    ind = cr.compute_indicators(str(tmp_path / "s.png"), str(tmp_path / "o.png"))
    assert ind["brightness_difference"] == 0 and ind["contrast_ratio"] == 1 and ind["structural_difference"] == 0
    assert ind["chroma_shift"] == 0 and ind["edge_density_difference"] == 0


def test_duplicate_outputs_are_flagged(tmp_path):
    poc, infer = make_run(tmp_path, n_a=3, n_b=2)
    man = json.loads((infer / cr.INFER_MANIFEST).read_text(encoding="utf-8"))
    a, b = man["outputs"][0], man["outputs"][1]
    shutil.copyfile(infer / a["file"], infer / b["file"])  # fixture only: make output 2 a byte copy of output 1
    b["sha256"] = a["sha256"]
    (infer / cr.INFER_MANIFEST).write_text(json.dumps(man), encoding="utf-8")
    mp = infer / "meta" / (cr.output_id(b["file"]) + ".json")
    meta = json.loads(mp.read_text(encoding="utf-8"))
    meta["output_sha256"] = a["sha256"]
    mp.write_text(json.dumps(meta), encoding="utf-8")
    qc = cr.qc_for_run(cr.load_run(str(infer))["items"])
    flagged = [k for k, v in qc.items() if "EXACT_DUPLICATE_OUTPUT" in v["attention_flags"]]
    assert sorted(flagged) == sorted([cr.output_id(a["file"]), cr.output_id(b["file"])])


def test_automated_indicators_never_produce_decisions(pkg):
    qc = json.loads((pkg["review"] / cr.QC_FILE).read_text(encoding="utf-8"))
    assert qc["is_realism_score"] is False and qc["produces_decisions"] is False
    for v in qc["items"].values():
        assert v["decision"] is None and v["is_realism_score"] is False
        assert not set(v["attention_flags"]) & set(cr.DECISIONS)
        assert set(v["attention_flags"]) <= set(cr.ATTENTION_RULES)
    for it in pkg["manifest"]["items"]:
        assert it["human_decision"] is None and not set(it["automated_qc_attention_flags"]) & set(cr.DECISIONS)
    assert pkg["manifest"]["automated_qc"]["produces_decisions"] is False


def test_prior_observations_are_context_not_decisions():
    assert set(cr.PRIOR_OBSERVATIONS) == {"CRP-44754f1cb0544e1e", "CRP-ad4671560a30c687", "CRP-365fd66caedd7ee5"}
    assert not any(d in v for v in cr.PRIOR_OBSERVATIONS.values() for d in cr.DECISIONS)


# ----------------------------------------------------------------- real package (read-only)
@real_package
def test_real_package_matches_the_inference_run_read_only():
    m = cr.load_package(REAL_REVIEW)
    run = json.load(open(os.path.join(REAL_INFER, cr.INFER_MANIFEST), encoding="utf-8"))
    assert m["output_count"] == 20 and m["counts_by_direction"] == {"G_A": 13, "G_B": 7}
    assert _sha(os.path.join(REAL_INFER, cr.INFER_MANIFEST)) == m["inference_manifest_sha256"]
    by_file = {o["file"].split("/")[-1]: o for o in run["outputs"]}
    for it in m["items"]:
        o = by_file[os.path.basename(it["output_file"])]
        assert it["output_sha256"] == o["sha256"] and it["source_sha256"] == o["source_sha256"]
        assert it["checkpoint_sha256"] == run["checkpoints"][it["direction"]]["sha256"]
        assert it["training_eligible"] is False and it["evaluation_eligible"] is False and it["label_source"] == "none"
    assert cr.verify_package(REAL_REVIEW) == []
    assert sum(i["similarity_warning"] for i in m["items"]) == len(run["flagged_similar_inputs"]) == 2


@real_package
def test_real_package_has_no_decisions_and_no_pre_selection():
    st = cr.review_status(REAL_REVIEW)
    assert st["human_decisions_recorded"] == 0 and st["pending"] == 20 and st["review_records"] == 0
    page = open(os.path.join(REAL_REVIEW, cr.INDEX), encoding="utf-8").read()
    assert "checked" not in page.replace("input[type=radio]:checked", "") and " selected" not in page
    assert gc.classify_data_path(os.path.join(REAL_REVIEW, cr.INDEX)) == gc.POC_SYNTHETIC_WORKING_DATA
    assert not [f for f in os.listdir(REAL_REVIEW) if f.lower().endswith((".png", ".jpg"))]
    flagged = {i["source_crop_id"] for i in cr.load_package(REAL_REVIEW)["items"] if i["prior_visual_observation"]}
    assert flagged == set(cr.PRIOR_OBSERVATIONS)
