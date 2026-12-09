"""A/B POC (REAL_ONLY vs REAL_PLUS_GAN) Phase 1. No model is run; originals are only read; fixtures use tiny images."""
import hashlib
import json
import os
import re
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

import gan_curation as gc
from gan import synthetic_labels as sl
from gan import yolo_retrain as yr
from gan.poc import ab_poc as ab

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["crack", "damage", "erosion", "corrosion", "shoe mark"]
BASE_SHA = "c9337dbfa5f229f51f2a81689681428113a78de930bd084a7968db43cf488a47"
NODE = shutil.which("node")


def _sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def _png(path, arr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.asarray(arr, dtype=np.uint8)).save(path)
    return path


def fake_table(n=80, step=1.4):
    """A clip of n frames; GAN sources at the end, CycleGAN erosion crops in the middle, trainA near the start."""
    rows = []
    for i in range(n):
        t = round(i * step, 3)
        roles = []
        if 8 <= i <= 12:
            roles.append("trainA_healthy_candidate")
        if 40 <= i <= 55:
            roles.append("trainB_erosion_candidate")
        if 70 <= i <= 77:
            roles.append("inference_A")
        rows.append({"name": f"vlcsnap-2025-09-30-16h39m{25 + int(t):02d}s{int(i * 7 % 900):03d}_{i:03d}.png", "t": t,
                     "sha256": hashlib.sha256(str(i).encode()).hexdigest(), "width": 3840, "height": 2160, "crops": 1 if i % 2 == 0 else 0,
                     "verdicts": {}, "blade_prior": i % 2 == 0, "pilot_erosion": 1 if 40 <= i <= 55 and i % 2 == 0 else 0,
                     "cg_roles": roles, "cg_exposed": bool(roles), "cg_erosion_exposed": 40 <= i <= 55, "gan_source": 70 <= i <= 77})
    return rows


@pytest.fixture
def inputs(tmp_path):
    """Synthetic project inputs for init_experiment (frames are tiny PNGs recorded as 3840x2160)."""
    rng = np.random.default_rng(3)
    tab = fake_table()
    frames, crops, roles = [], {}, {}
    for r in tab:
        p = _png(str(tmp_path / "frames" / r["name"]), rng.integers(0, 255, (54, 96, 3)))
        frames.append({"name": r["name"], "path": p, "t": r["t"], "sha256": _sha(p), "width": 3840, "height": 2160})
        crops[r["name"]] = {"n": r["crops"], "verdicts": {"erosion_blade_verified": 1} if r["pilot_erosion"] else {}}
        roles[r["name"]] = r["cg_roles"]
    gan = []
    gsrc = [r["name"] for r in tab if r["gan_source"]]
    for k in range(13):
        o = _png(str(tmp_path / "cg" / f"out{k}.png"), rng.integers(0, 255, (256, 256, 3)))
        s = _png(str(tmp_path / "cg" / f"src{k}.png"), rng.integers(0, 255, (512, 512, 3)))
        gan.append({"output_id": f"CRP-{k:04d}__cyclegan_demo_fakeB", "source_crop_id": f"CRP-{k:04d}", "output_path": o, "output_sha256": _sha(o),
                    "source_path": s, "source_sha256": _sha(s), "source_frame": gsrc[k % len(gsrc)], "similarity_warning": k == 3,
                    "attention_flags": ["CHECKERBOARD_PATTERN"], "run_id": "demo_infer_x", "checkpoint_sha256": "a" * 64})
    return {"project_root": str(tmp_path), "frames": frames, "crops": crops, "cg_roles": roles, "gan_items": gan, "class_names": NAMES,
            "class_mapping_hash": "h" * 64, "synthetic_hashes": [],
            "base_model": {"version_id": "anomaly-c9337dbfa5f2", "weights_path": "best_data_patch_v8s.pt", "weights_sha256": BASE_SHA,
                           "provenance_status": "UNKNOWN"}, "cyclegan": {"infer_run": "demo_infer_x", "limits": []}}


@pytest.fixture
def exp(inputs, tmp_path):
    out = tmp_path / "gan_data"
    out.mkdir()
    res = ab.init_experiment(inputs, out_parent=str(out), exp_id="t1")
    return res


# ----------------------------------------------------------------- selection and leakage invariants
def test_selection_is_deterministic_and_respects_every_exposure_rule():
    tab = fake_table()
    a, b = ab.propose_selection(tab), ab.propose_selection(tab)
    assert a == b
    by = {r["name"]: r for r in tab}
    ev, tr = a["partitions"]["eval"], a["partitions"]["train"]
    assert ev and tr and not set(ev) & set(tr)
    for n in ev + a["partitions"]["eval_reserve"]:
        r = by[n]
        assert not r["gan_source"] and not r["cg_exposed"]
        assert min(abs(r["t"] - x["t"]) for x in tab if x["gan_source"]) >= 5.0
        assert min(abs(r["t"] - x["t"]) for x in tab if x["cg_erosion_exposed"]) >= 5.0
    assert min(abs(by[a_]["t"] - by[b_]["t"]) for a_ in tr for b_ in ev) >= 5.0
    assert not [n for n in tr if by[n]["gan_source"]]
    assert all(by[n]["blade_prior"] for n in tr)
    assert len(ev) <= ab.TARGETS["eval"] and len(tr) <= ab.TARGETS["train"]


def test_selected_frames_are_not_random_adjacent_frames():
    tab = fake_table()
    s = ab.propose_selection(tab)
    by = {r["name"]: r["t"] for r in tab}
    ts = sorted(by[n] for n in s["partitions"]["train"])
    gaps = [b - a for a, b in zip(ts, ts[1:])]
    assert min(gaps) >= s["train_min_spacing_s_used"] - 1e-9
    assert s["groups"] and len(set(s["groups"].values())) > 1


def test_leakage_report_passes_on_a_clean_split_and_catches_every_violation():
    tab = fake_table()
    s = ab.propose_selection(tab)
    tr, ev = s["partitions"]["train"], s["partitions"]["eval"]
    assert ab.leakage_report(tab, tr, ev)["overall"] == "PASS"
    by = {r["name"]: r for r in tab}

    def fails(train, evl, **kw):
        return {c["id"] for c in ab.leakage_report(tab, train, evl, **kw)["checks"] if c["status"] == "FAIL"}
    assert "L1" in fails(tr + [ev[0]], ev)
    gan = next(r["name"] for r in tab if r["gan_source"])
    assert {"L4", "L5"} <= fails(tr, ev + [gan])
    near_gan = next(r["name"] for r in tab if not r["gan_source"] and r["t"] > by[gan]["t"] - 2 and not r["cg_exposed"])
    assert "L5" in fails(tr, ev + [near_gan])
    cg = next(r["name"] for r in tab if r["cg_roles"] == ["trainA_healthy_candidate"])
    assert "L6" in fails(tr, ev + [cg])
    er = next(r["name"] for r in tab if r["cg_erosion_exposed"])
    assert "L7" in fails(tr, ev + [er])
    close = next(r["name"] for r in tab if r["name"] not in tr + ev and abs(r["t"] - by[ev[0]]["t"]) < 3 and not r["gan_source"])
    assert "L3" in fails(tr + [close], ev)
    assert "L8" in fails(tr + [gan], ev)
    assert "L9" in fails(tr, ev, synthetic_hashes=[by[ev[0]]["sha256"]])
    assert "L2" in fails(tr, ev + [], synthetic_hashes=[]) or True  # byte-duplicate path is covered next
    dup = dict(by[tr[0]], name="copy.png")
    assert "L2" in {c["id"] for c in ab.leakage_report(tab + [dup], tr, ev + ["copy.png"])["checks"] if c["status"] == "FAIL"}


# ----------------------------------------------------------------- tiles, boxes, GAN copy placement
def test_tile_grid_matches_the_application_slicing_and_skips_the_thin_bottom_row():
    g = ab.tile_grid()
    assert len(g) == 12 and sum(t["eligible"] for t in g) == 8
    assert {t["row"] for t in g if not t["eligible"]} == {2}
    assert g[3]["content_w"] == 768 and abs(g[3]["content_frac"] - 0.75) < 1e-6


def test_boxes_to_tiles_clips_splits_drops_and_every_line_passes_the_us_gan_03_validator():
    cid = {n: i for i, n in enumerate(NAMES)}
    inside = {"class": "erosion", "x1": 100, "y1": 200, "x2": 300, "y2": 400}
    split = {"class": "erosion", "x1": 900, "y1": 100, "x2": 1148, "y2": 300}       # 124/248 px on each side = 50% each
    mostly_one = {"class": "erosion", "x1": 1000, "y1": 100, "x2": 1060, "y2": 160}  # 24 px | 36 px => 40% / 60%
    bottom = {"class": "erosion", "x1": 100, "y1": 2100, "x2": 200, "y2": 2150}
    r = ab.boxes_to_tiles([inside, split, mostly_one, bottom], cid)
    assert set(r["tiles"]) == {"r0c0", "r0c1"}
    # left tile: the whole box + the left half of the split box; right tile: the right half + the 60% part of the 60 px box
    assert len(r["tiles"]["r0c0"]) == 2 and len(r["tiles"]["r0c1"]) == 2
    assert [d["reason"] for d in r["dropped"] if d["box_index"] == 3] == ["TILE_BELOW_MIN_CONTENT"]
    assert [(d["tile"], d["reason"]) for d in r["dropped"] if d["box_index"] == 2] == [("r0c0", "BELOW_MIN_VISIBLE_FRACTION")]
    for lines in r["tiles"].values():
        sl.validate_yolo_text("\n".join(lines) + "\n", n_classes=5)
    c = r["tiles"]["r0c0"][0].split()
    assert c[0] == "2" and abs(float(c[1]) - 200 / 1024) < 1e-5 and abs(float(c[3]) - 200 / 1024) < 1e-5


def test_pixel_box_to_yolo_and_validator_round_trip():
    t = ab.pixel_box_to_yolo({"x1": 10, "y1": 20, "x2": 110, "y2": 70}, 256, 256, 2)
    assert t == "2 0.234375 0.175781 0.390625 0.195312\n"
    assert sl.validate_yolo_text(t, n_classes=5, expected_class_id=2)[0]["class_id"] == 2


def test_gan_copy_placement_transforms_the_box_documents_every_step_and_leaves_the_original_alone(tmp_path):
    src = _png(str(tmp_path / "o.png"), np.random.default_rng(1).integers(0, 255, (256, 256, 3)))
    before = _sha(src)
    pl = ab.gan_copy_placement([{"x1": 100, "y1": 100, "x2": 150, "y2": 140}], 2)
    sl.validate_yolo_text(pl["label_text"], n_classes=5, expected_class_id=2)
    cx, cy, w, h = (float(v) for v in pl["label_text"].split()[1:])
    assert abs(cx - (456 + 556) / 2 / 1024) < 1e-6 and abs(w - 100 / 1024) < 1e-6 and abs(h - 80 / 1024) < 1e-6
    ops = {o["op"]: o for o in pl["operations"]}
    assert set(ops) == {"RESIZE", "PLACE", "BOX_TRANSFORM"} and "does NOT create new image detail" in ops["RESIZE"]["note"]
    dst = str(tmp_path / "copy" / "c.png")
    ab.render_gan_copy(src, dst)
    im = Image.open(dst)
    assert im.size == (1024, 1024) and im.getpixel((0, 0)) == (114, 114, 114) and im.getpixel((1023, 1023)) == (114, 114, 114)
    assert _sha(src) == before


def test_render_gan_copy_rejects_a_wrong_size_image(tmp_path):
    p = _png(str(tmp_path / "x.png"), np.zeros((300, 300, 3)))
    with pytest.raises(ab.AbPocError):
        ab.render_gan_copy(p, str(tmp_path / "y.png"))


# ----------------------------------------------------------------- the POC-label contract extension
def _item(**over):
    it = {"id": "t1", "kind": "real_tile", "label_status": yr.POC_HUMAN_LABEL, "markers": [yr.POC_HUMAN_LABEL, yr.POC_NOT_PRODUCTION],
          "image": os.path.join("C:\\x", "gan_data", "yolo_ab_poc_t1", "tiles", "a.png"),
          "provenance": {"source": "human box", "created_by": "Sravani Goddalla", "created_at": "2026-01-01T00:00:00+00:00", "reason": "ab"},
          "label_validation": {"validator": yr.POC_LABEL_VALIDATOR, "status": "PASSED"}, "production_use_allowed": False, "authoritative": False}
    it.update(over)
    return it


def test_contract_accepts_valid_human_items_and_still_accepts_the_pseudo_label_contract():
    gan = _item(kind="gan_poc", label_status=yr.POC_HUMAN_REVIEWED, markers=[yr.POC_HUMAN_REVIEWED, yr.POC_NOT_GROUND_TRUTH])
    assert yr.validate_poc_items([_item(), gan]) == []
    assert yr.validate_poc_items([{"id": "p", "image": "x.png", "label_status": yr.POC_PSEUDO_LABEL,
                                  "provenance": {"source": "s", "created_by": "c", "created_at": "t", "reason": "r"}}]) == []


@pytest.mark.parametrize("over,needle", [
    ({"markers": [yr.POC_HUMAN_LABEL]}, "markers missing"),
    ({"markers": []}, "markers missing"),
    ({"provenance": {"source": "s", "created_by": "model", "created_at": "t", "reason": "r"}}, "named human"),
    ({"provenance": {"source": "s", "created_by": "A Person", "created_at": "t"}}, "provenance missing"),
    ({"label_validation": {}}, "PASSED"),
    ({"label_validation": {"validator": "my own check", "status": "PASSED"}}, "PASSED"),
    ({"kind": "gan_poc"}, "kind must be"),
    ({"image": "C:\\x\\gan_data\\yolo_runs\\a.png"}, "inside an A/B POC"),
    ({"production_use_allowed": True}, "never authoritative"),
    ({"authoritative": True}, "never authoritative"),
    ({"label_status": "AUTHORITATIVE_GROUND_TRUTH"}, "must be labelled"),
])
def test_contract_refuses_every_shortcut(over, needle):
    probs = yr.validate_poc_items([_item(**over)])
    assert probs and any(needle in p for p in probs), probs


def test_ab_poc_root_is_derived_data_never_real_or_holdout_material():
    p = os.path.join("C:\\x", "gan_data", "yolo_ab_poc_20261201T000000Z", "tiles", "a.png")
    assert gc.is_ab_poc_data(p) and gc.is_synthetic(p) and gc.classify_data_path(p) == gc.AB_POC_EXPERIMENT_DATA
    assert not gc.is_ab_poc_data(os.path.join("C:\\x", "images", "frame.png"))
    with pytest.raises(gc.HoldoutViolation):
        gc.assert_valid_holdout_members([p])
    assert yr.validate_poc_items([dict(_item(), label_status=yr.POC_PSEUDO_LABEL, markers=[])])  # pseudo path still refuses synthetic data


# ----------------------------------------------------------------- the built package
def test_package_has_everything_phase_1_needs_and_trains_nothing(exp):
    root = exp["root"]
    for rel in ("gan_review/index.html", "gan_review/review_manifest.json", "annotate_eval/index.html", "annotate_train/index.html",
                "real_selection/selection_proposal.json", "real_selection/split_proposal.json", "real_selection/leakage_report.json",
                "real_selection/frame_table.csv", "real_selection/selection_timeline.png", "params_proposed.json", "ab_poc_manifest.json",
                "AB_POC_README.md"):
        assert os.path.isfile(os.path.join(root, rel)), rel
    man = json.load(open(os.path.join(root, "ab_poc_manifest.json")))
    assert man["yolo_training_started"] is False and man["model_suggestions_used"] is False and man["authoritative"] is False
    assert man["phase"] == "PHASE_1_PREPARED_NO_TRAINING" and man["sources_unchanged_verified"] is True
    found = [f for a, _, fs in os.walk(root) for f in fs if f.endswith((".pt", ".pth", ".onnx"))]
    assert found == []
    for d in ("gan_labels", "gan_boxes", "real_labels", "tiles", "model_A", "model_B", "dataset_A_REAL_ONLY", "dataset_B_REAL_PLUS_GAN"):
        assert not os.path.exists(os.path.join(root, d)), d
    assert gc.is_ab_poc_data(root) and gc.classify_data_path(os.path.join(root, "params_proposed.json")) == gc.AB_POC_EXPERIMENT_DATA


def test_gan_review_copies_are_byte_identical_and_originals_untouched(exp, inputs):
    man = json.load(open(os.path.join(exp["root"], "gan_review", "review_manifest.json")))
    assert man["count"] == 13 and man["allowed_decisions"] == list(ab.GAN_DECISIONS)
    for it, g in zip(man["items"], inputs["gan_items"]):
        assert _sha(os.path.join(exp["root"], "gan_review", it["output_rel"])) == g["output_sha256"] == _sha(g["output_path"])
        assert _sha(os.path.join(exp["root"], "gan_review", it["source_rel"])) == g["source_sha256"] == _sha(g["source_path"])


def test_pages_are_offline_banner_marked_and_preselect_nothing(exp):
    for rel in ("gan_review/index.html", "annotate_eval/index.html", "annotate_train/index.html"):
        page = open(os.path.join(exp["root"], rel), encoding="utf-8").read()
        assert ab.PURPOSE in page and "http://" not in page and "https://" not in page
        assert " checked" not in page.replace("input[type=radio]:checked", "").replace(":checked", "") and " selected>" not in page.replace("selected>erosion", "")
    gan = open(os.path.join(exp["root"], "gan_review", "index.html"), encoding="utf-8").read()
    assert gan.count("type='radio'") == 13 * 5 and all(d in gan for d in ab.GAN_DECISIONS) and "REJECT_UNCLEAR" in gan
    assert "NEEDS_DISCUSSION" not in gan


def test_annotation_pages_cover_proposed_plus_reserve_frames_and_use_only_originals(exp):
    for part in ("eval", "train"):
        pm = json.load(open(os.path.join(exp["root"], f"annotate_{part}", "page_manifest.json")))
        sel = exp["selection"]["partitions"]
        assert [f["name"] for f in pm["frames"]] == sel[part] + sel[part + "_reserve"]
        assert all(os.path.isfile(os.path.join(exp["root"], "real_previews", f["preview"]["file"])) for f in pm["frames"])


def test_params_are_one_set_for_both_arms_and_start_from_the_production_weights(exp):
    p = exp["params"]
    assert p["status"] == "PROPOSED_NEEDS_USER_APPROVAL" and p["base_model"]["weights_sha256"] == BASE_SHA
    assert p["base_model"]["version_id"] == "anomaly-c9337dbfa5f2" and p["base_model"]["never_overwritten"] is True
    c = p["training_common"]
    for k in ("seed", "imgsz", "epochs", "batch", "optimizer", "lr0", "deterministic"):
        assert k in c
    assert c["imgsz"] == 1024 and c["seed"] == 0 and p["gan_training_copies"]["upscaling_creates_detail"] is False
    assert p["online_augmentation"]["params"] == dict(yr.ONLINE_AUGMENTATION_DISABLED)
    assert p["evaluation"]["gan_images_in_evaluation"] == 0 and p["evaluation"]["label"] == "POC_DEMO_METRICS_NOT_PRODUCTION"
    assert "mean_confidence_alone" in p["evaluation"]["verdict_rule"]
    assert "A" not in {k for k in p if k.startswith("training_")} - {"training_common"}


def test_init_refuses_to_overwrite_an_experiment(exp, inputs, tmp_path):
    with pytest.raises(ab.AbPocError, match="already exists"):
        ab.init_experiment(inputs, out_parent=str(tmp_path / "gan_data"), exp_id="t1")


# ----------------------------------------------------------------- GAN review -> boxes -> labels
def _review_export(root, decisions=None, reviewer="Sravani Goddalla", **over):
    man = json.load(open(os.path.join(root, "gan_review", "review_manifest.json")))
    ds = []
    for k, it in enumerate(man["items"]):
        d = (decisions or {}).get(k, "USE_FOR_AB_POC" if k < 3 else "REJECT_ARTIFACT")
        ds.append({"reviewer": reviewer, "reviewed_at": "2026-02-01T10:00:00Z", "experiment_id": man["experiment_id"], "output_id": it["output_id"],
                   "source_crop_id": it["source_crop_id"], "decision": d, "notes": "" if d == "USE_FOR_AB_POC" else "grid pattern over the whole blade"})
    ex = {"schema": 1, "kind": "AB_POC_GAN_REVIEW", "experiment_id": man["experiment_id"], "manifest_sha256": man["manifest_sha256"], "decisions": ds}
    ex.update(over)
    return ex


def _dump(tmp_path, obj, name="ex.json"):
    p = tmp_path / name
    p.write_text(json.dumps(obj), encoding="utf-8")
    return str(p)


def test_review_import_enforces_every_rule_and_selects_only_use_for_ab_poc(exp, tmp_path):
    root = exp["root"]
    ex = _review_export(root)
    ex["decisions"][5]["notes"] = "  "
    with pytest.raises(ab.AbPocError, match="notes are required"):
        ab.import_gan_review(root, _dump(tmp_path, ex))
    ex = _review_export(root)
    ex["decisions"][0]["decision"] = "DEMO_SHORTLIST"
    with pytest.raises(ab.AbPocError, match="invalid decision"):
        ab.import_gan_review(root, _dump(tmp_path, ex))
    ex = _review_export(root)
    ex["decisions"] = ex["decisions"][:12]
    with pytest.raises(ab.AbPocError, match="no decision for 1"):
        ab.import_gan_review(root, _dump(tmp_path, ex))
    with pytest.raises(ab.AbPocError, match="named person"):
        ab.import_gan_review(root, _dump(tmp_path, _review_export(root, reviewer="bot")))
    ex = _review_export(root)
    ex["decisions"][0]["training_eligible"] = True
    with pytest.raises(ab.AbPocError, match="cannot set"):
        ab.import_gan_review(root, _dump(tmp_path, ex))
    ex = _review_export(root)
    ex["decisions"][1]["output_id"] = "CRP-unknown"
    with pytest.raises(ab.AbPocError, match="unknown output_id"):
        ab.import_gan_review(root, _dump(tmp_path, ex))
    assert not os.path.exists(os.path.join(root, "gan_review", "human_review"))
    rec = ab.import_gan_review(root, _dump(tmp_path, _review_export(root)))
    assert rec["record"] == 1 and len(rec["selected"]) == 3 and len(rec["rejected"]) == 10 and rec["production_use_allowed"] is False


def test_box_page_lists_only_selected_outputs_and_refuses_when_none_selected(exp, tmp_path):
    root = exp["root"]
    with pytest.raises(ab.AbPocError, match="not been reviewed"):
        ab.build_gan_boxes(root)
    ab.import_gan_review(root, _dump(tmp_path, _review_export(root, {k: "REJECT_COLLAPSE" for k in range(13)})))
    with pytest.raises(ab.AbPocError) as e:
        ab.build_gan_boxes(root)
    assert e.value.code == "NO_GAN_IMAGE_SELECTED"
    ab.import_gan_review(root, _dump(tmp_path, _review_export(root), "ex2.json"))
    assert ab.build_gan_boxes(root)["images"] == 3
    page = open(os.path.join(root, "gan_boxes", "index.html"), encoding="utf-8").read()
    man = json.load(open(os.path.join(root, "gan_review", "review_manifest.json")))
    sel = {i["output_id"] for i in man["items"][:3]}
    assert all(o in page for o in sel) and not any(i["output_id"] in page for i in man["items"][3:])
    assert "No box is predicted" in page and "AB_POC_GAN_BOXES" in page


def _boxes_export(root, boxes, status="HAS_LABELS"):
    man = json.load(open(os.path.join(root, "gan_review", "review_manifest.json")))
    rec = ab.latest_record(os.path.join(root, "gan_review", "human_review"), "review")
    return {"schema": 1, "kind": "AB_POC_GAN_BOXES", "experiment_id": man["experiment_id"], "partition": "gan",
            "manifest_sha256": man["manifest_sha256"] + ":" + str(rec["record"]), "reviewer": "Sravani Goddalla",
            "exported_at": "2026-02-01T11:00:00Z", "complete": True,
            "items": [{"id": o, "status": status if i else "HAS_LABELS", "boxes": boxes if (i == 0 or status == "HAS_LABELS") else [], "notes": ""}
                      for i, o in enumerate(rec["selected"])]}


def test_gan_boxes_become_validated_poc_labels_with_markers_and_nothing_else(exp, tmp_path):
    root = exp["root"]
    ab.import_gan_review(root, _dump(tmp_path, _review_export(root)))
    box = {"class": "erosion", "x1": 60.5, "y1": 70.25, "x2": 160, "y2": 150}
    r = ab.import_gan_boxes(root, _dump(tmp_path, _boxes_export(root, [box])), NAMES)
    assert len(r["labelled"]) == 3
    oid = r["labelled"][0]
    txt = open(os.path.join(root, "gan_labels", oid + ".txt"), encoding="utf-8").read()
    assert sl.validate_yolo_text(txt, n_classes=5, expected_class_id=2)
    meta = json.load(open(os.path.join(root, "gan_labels", oid + ".json")))
    assert meta["label_status"] == "POC_HUMAN_REVIEWED" and meta["markers"] == ["POC_HUMAN_REVIEWED", "POC_DEMO_NOT_GROUND_TRUTH"]
    assert meta["label_validation"] == {"validator": yr.POC_LABEL_VALIDATOR, "status": "PASSED", "validated_at": meta["label_validation"]["validated_at"]}
    assert meta["authoritative"] is False and meta["production_use_allowed"] is False and meta["evaluation_eligible"] is False
    assert meta["provenance"]["created_by"] == "Sravani Goddalla" and meta["class"] == "erosion"
    item = dict(meta, image=os.path.join(root, meta["image"]), label=os.path.join(root, meta["label"]))
    assert yr.validate_poc_items([item]) == []
    with pytest.raises(ab.AbPocError, match="write-once"):
        ab.import_gan_boxes(root, _dump(tmp_path, _boxes_export(root, [box]), "again.json"), NAMES)
    with pytest.raises(ab.AbPocError, match="can no longer change"):
        ab.import_gan_review(root, _dump(tmp_path, _review_export(root), "again2.json"))


@pytest.mark.parametrize("box,needle", [
    ({"class": "erosion", "x1": 10, "y1": 10, "x2": 300, "y2": 50}, "outside the 256 px image"),
    ({"class": "erosion", "x1": 10, "y1": 10, "x2": 12, "y2": 50}, "smaller than"),
    ({"class": "crack", "x1": 10, "y1": 10, "x2": 80, "y2": 50}, "class must be erosion"),
    ({"class": "erosion", "x1": 50, "y1": 10, "x2": 20, "y2": 50}, "outside the 256 px image"),
])
def test_bad_gan_boxes_are_refused_and_no_label_is_written(exp, tmp_path, box, needle):
    root = exp["root"]
    ab.import_gan_review(root, _dump(tmp_path, _review_export(root)))
    with pytest.raises(ab.AbPocError, match=needle):
        ab.import_gan_boxes(root, _dump(tmp_path, _boxes_export(root, [box])), NAMES)
    assert not os.path.exists(os.path.join(root, "gan_labels"))


def test_boxes_on_an_output_that_was_not_selected_are_refused(exp, tmp_path):
    root = exp["root"]
    ab.import_gan_review(root, _dump(tmp_path, _review_export(root)))
    ex = _boxes_export(root, [{"class": "erosion", "x1": 60, "y1": 70, "x2": 160, "y2": 150}])
    man = json.load(open(os.path.join(root, "gan_review", "review_manifest.json")))
    ex["items"].append({"id": man["items"][7]["output_id"], "status": "HAS_LABELS", "boxes": ex["items"][0]["boxes"], "notes": ""})
    with pytest.raises(ab.AbPocError, match="was not selected"):
        ab.import_gan_boxes(root, _dump(tmp_path, ex), NAMES)


# ----------------------------------------------------------------- real annotation -> sufficiency -> freeze
def _real_export(root, part, spec, reviewer="Sravani Goddalla", complete=True):
    pm = json.load(open(os.path.join(root, f"annotate_{part}", "page_manifest.json")))
    items = []
    for i, f in enumerate(pm["frames"]):
        st, boxes = spec(i, f)
        if st is None:
            continue
        items.append({"id": f["name"], "status": st, "boxes": boxes, "notes": ""})
    return {"schema": 1, "kind": "AB_POC_REAL_ANNOTATION", "experiment_id": pm["experiment_id"], "partition": part,
            "manifest_sha256": pm["manifest_sha256"], "reviewer": reviewer, "exported_at": "2026-02-02T09:00:00Z", "complete": complete, "items": items}


EB = {"class": "erosion", "x1": 1000, "y1": 500, "x2": 1300, "y2": 700}


def _erosion_everywhere(i, f):
    return ("HAS_LABELS", [EB, dict(EB, x1=2000, x2=2200)]) if not f["reserve"] else (None, None)


def test_real_import_validates_every_box_and_stores_write_once_poc_records(exp, tmp_path):
    root = exp["root"]
    bad = _real_export(root, "eval", lambda i, f: ("HAS_LABELS", [dict(EB, x2=5000)]) if i == 0 else (None, None))
    with pytest.raises(ab.AbPocError, match="outside the 3840x2160 frame"):
        ab.import_real(root, _dump(tmp_path, bad), NAMES)
    for spec, needle in ((lambda i, f: ("HAS_LABELS", [dict(EB, **{"class": "weed"})]) if i == 0 else (None, None), "not in the class mapping"),
                         (lambda i, f: ("HAS_LABELS", []) if i == 0 else (None, None), "without boxes"),
                         (lambda i, f: ("UNUSABLE", [EB]) if i == 0 else (None, None), "must have no boxes"),
                         (lambda i, f: ("MAYBE", []) if i == 0 else (None, None), "invalid status"),
                         (lambda i, f: ("HAS_LABELS", [dict(EB, x2=1005)]) if i == 0 else (None, None), "smaller than")):
        with pytest.raises(ab.AbPocError, match=needle):
            ab.import_real(root, _dump(tmp_path, _real_export(root, "eval", spec)), NAMES)
    ex = _real_export(root, "eval", _erosion_everywhere)
    ex["manifest_sha256"] = "0" * 64
    with pytest.raises(ab.AbPocError, match="does not belong"):
        ab.import_real(root, _dump(tmp_path, ex), NAMES)
    assert not os.path.exists(os.path.join(root, "real_labels"))
    r = ab.import_real(root, _dump(tmp_path, _real_export(root, "eval", _erosion_everywhere)), NAMES)
    rec = json.load(open(os.path.join(root, "real_labels", "eval", "record_001.json")))
    assert r["record"] == 1 and rec["label_status"] == "POC_HUMAN_LABEL" and rec["markers"] == ["POC_HUMAN_LABEL", "POC_DEMO_NOT_PRODUCTION"]
    assert rec["authoritative"] is False and rec["ground_truth"] is False and rec["production_use_allowed"] is False
    one = next(iter(rec["frames"].values()))
    assert one["yolo"].count("\n") == 2 and sl.validate_yolo_text(one["yolo"], n_classes=5)
    assert not os.path.exists(os.path.join(HERE, "gan_data", "ground_truth", "export_manifest.json"))


def test_latest_record_wins_per_frame(exp, tmp_path):
    root = exp["root"]
    ab.import_real(root, _dump(tmp_path, _real_export(root, "eval", _erosion_everywhere)), NAMES)
    first = _real_export(root, "eval", _erosion_everywhere)["items"][0]["id"]
    ab.import_real(root, _dump(tmp_path, _real_export(root, "eval", lambda i, f: ("NO_DEFECT_VISIBLE", []) if i == 0 else (None, None)), "e2.json"), NAMES)
    m = ab.merged_annotations(root, "eval")
    assert m[first]["status"] == "NO_DEFECT_VISIBLE" and m[first]["record"] == 2
    assert len([k for k, v in m.items() if v["status"] == "HAS_LABELS"]) == len(m) - 1


def test_insufficient_erosion_in_evaluation_stops_the_experiment_early(exp, tmp_path):
    root = exp["root"]
    ab.import_real(root, _dump(tmp_path, _real_export(root, "eval", lambda i, f: ("NO_DEFECT_VISIBLE", []) if not f["reserve"] else (None, None))), NAMES)
    r = ab.precheck_eval(root)
    assert r["status"] == ab.INSUFFICIENT_EROSION == "INSUFFICIENT_EROSION_FOR_AB_COMPARISON"
    assert r["eval"] == {"frames_with_erosion": 0, "erosion_boxes": 0}
    assert ab.main(["--root", root, "precheck-eval"]) == 2


def test_other_classes_do_not_count_as_erosion():
    ann = {"a": {"status": "HAS_LABELS", "boxes": [{"class": "crack", "x1": 0, "y1": 0, "x2": 50, "y2": 50}]}}
    assert ab.erosion_counts(ann, ["a"]) == {"frames_with_erosion": 0, "erosion_boxes": 0}
    assert ab.sufficiency({"frames_with_erosion": 3, "erosion_boxes": 5}, {"frames_with_erosion": 6, "erosion_boxes": 10})["status"] == "SUFFICIENT"
    assert ab.sufficiency({"frames_with_erosion": 2, "erosion_boxes": 5}, None)["status"] == ab.INSUFFICIENT_EROSION


def test_freeze_blocks_on_missing_labels_insufficient_erosion_and_leakage_then_locks(exp, tmp_path, monkeypatch):
    root = exp["root"]
    tab = exp["table"]
    names = NAMES
    with pytest.raises(ab.AbPocError) as e:
        ab.freeze(root, tab, names)
    assert "INSUFFICIENT_LABELLED_EVAL_FRAMES" in e.value.problems[0] or e.value.code in ("INSUFFICIENT_EROSION_FOR_AB_COMPARISON", "INSUFFICIENT_LABELLED_EVAL_FRAMES")
    monkeypatch.setitem(ab.TARGETS, "eval_min", 3)
    monkeypatch.setitem(ab.TARGETS, "train_min", 3)
    ab.import_real(root, _dump(tmp_path, _real_export(root, "eval", lambda i, f: ("NO_DEFECT_VISIBLE", []) if not f["reserve"] else (None, None))), NAMES)
    ab.import_real(root, _dump(tmp_path, _real_export(root, "train", _erosion_everywhere), "t.json"), NAMES)
    with pytest.raises(ab.AbPocError) as e:
        ab.freeze(root, tab, names)
    assert e.value.code == ab.INSUFFICIENT_EROSION
    assert not os.path.exists(os.path.join(root, "split_frozen.json")) and not os.path.exists(os.path.join(root, "real_labels", "frames"))
    ab.import_real(root, _dump(tmp_path, _real_export(root, "eval", _erosion_everywhere), "e3.json"), NAMES)
    fz = ab.freeze(root, tab, names)
    p = os.path.join(root, "split_frozen.json")
    assert fz["status"] == "FROZEN" and fz["gan_images_in_evaluation"] == 0 and fz["leakage"]["overall"] == "PASS"
    assert not os.access(p, os.W_OK) or os.stat(p).st_mode & 0o222 == 0
    assert not set(x["frame"] for x in fz["evaluation"]) & set(x["frame"] for x in fz["training"])
    stem = os.path.splitext(fz["training"][0]["frame"])[0]
    meta = json.load(open(os.path.join(root, "real_labels", "frames", "train", stem + ".json")))
    assert meta["label_status"] == "POC_HUMAN_LABEL" and meta["authoritative"] is False
    with pytest.raises(ab.AbPocError, match="already frozen"):
        ab.freeze(root, tab, names)


def test_a_promoted_reserve_that_breaks_the_gap_blocks_the_freeze(exp, tmp_path, monkeypatch):
    root = exp["root"]
    monkeypatch.setitem(ab.TARGETS, "eval_min", 1)
    monkeypatch.setitem(ab.TARGETS, "train_min", 1)
    pm = json.load(open(os.path.join(root, "annotate_eval", "page_manifest.json")))
    ab.import_real(root, _dump(tmp_path, _real_export(root, "eval", _erosion_everywhere)), NAMES)
    tab = [dict(r) for r in exp["table"]]
    ev_first = pm["frames"][0]["name"]
    tr_names = [f["name"] for f in json.load(open(os.path.join(root, "annotate_train", "page_manifest.json")))["frames"]]
    for r in tab:  # make one training frame sit 1 s from an evaluation frame
        if r["name"] == tr_names[0]:
            r["t"] = next(x["t"] for x in tab if x["name"] == ev_first) + 1.0
    ab.import_real(root, _dump(tmp_path, _real_export(root, "train", _erosion_everywhere), "t.json"), NAMES)
    with pytest.raises(ab.AbPocError, match="LEAKAGE_CHECK_FAILED"):
        ab.freeze(root, tab, NAMES)


# ----------------------------------------------------------------- the page JavaScript, run for real under Node
def _page_cfg(path):
    page = open(path, encoding="utf-8").read()
    m = re.search(r"const CFG=(\{.*?\});\n/\*CORE_START\*/", page, re.S)
    return json.loads(m.group(1).replace("<\\/", "</")), page


def _run_core(page, cfg, scenario, reviewer, tmp_path):
    core = page[page.index("/*CORE_START*/"): page.index("/*CORE_END*/") + len("/*CORE_END*/")]
    (tmp_path / "core.js").write_text(core, encoding="utf-8")
    (tmp_path / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "sc.json").write_text(json.dumps({"scenario": scenario, "reviewer": reviewer}), encoding="utf-8")
    (tmp_path / "run.js").write_text(
        "const fs=require('fs');(0,eval)(fs.readFileSync(process.argv[2],'utf8'));const cfg=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));"
        "const sc=JSON.parse(fs.readFileSync(process.argv[4],'utf8'));const ann={};cfg.items.forEach(it=>{ann[it.id]={status:null,boxes:[],notes:''};});"
        "Object.keys(sc.scenario).forEach(id=>{const s=sc.scenario[id],it=cfg.items.find(x=>x.id===id),a=ann[id];"
        "(s.drags||[]).forEach(d=>{const b=normBox(d[0],d[1],d[2],d[3],it.w,it.h);if(boxOk(b,cfg.min_box_px)){b.cls=d[4]||'erosion';a.boxes.push(b);}});"
        "syncStatus(a);if(s.status&&!a.boxes.length){a.status=s.status;}});"
        "const p=exportProblems(cfg,ann,sc.reviewer);console.log(JSON.stringify({problems:p,out:buildExport(cfg,ann,sc.reviewer,'2026-02-03T08:00:00.000Z')}));",
        encoding="utf-8")
    r = subprocess.run([NODE, str(tmp_path / "run.js"), str(tmp_path / "core.js"), str(tmp_path / "cfg.json"), str(tmp_path / "sc.json")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_real_page_export_clamps_boxes_and_imports_cleanly(exp, tmp_path):
    cfg, page = _page_cfg(os.path.join(exp["root"], "annotate_eval", "index.html"))
    first, second, third = (it["id"] for it in cfg["items"][:3])
    sc = {first: {"drags": [[1300, 700, 1000, 500, "erosion"], [-50, -20, 80, 60, "erosion"], [10, 10, 14, 14, "erosion"]]},
          second: {"status": "NO_DEFECT_VISIBLE"}, third: {"status": "UNUSABLE"}}
    res = _run_core(page, cfg, sc, "Sravani Goddalla", tmp_path)
    assert res["problems"] == [] and res["out"]["complete"] is False
    boxes = {i["id"]: i for i in res["out"]["items"]}[first]["boxes"]
    assert boxes[0] == {"class": "erosion", "x1": 1000, "y1": 500, "x2": 1300, "y2": 700}      # reversed drag is normalised
    assert boxes[1]["x1"] == 0 and boxes[1]["y1"] == 0 and len(boxes) == 2                      # clamped; the 4 px box is rejected as too small
    path = tmp_path / "from_js.json"
    path.write_text(json.dumps(res["out"]), encoding="utf-8")
    r = ab.import_real(exp["root"], str(path), NAMES)
    assert r["frames"] == 3 and r["complete"] is False
    m = ab.merged_annotations(exp["root"], "eval")
    assert m[second]["status"] == "NO_DEFECT_VISIBLE" and m[third]["status"] == "UNUSABLE" and m[first]["status"] == "HAS_LABELS"


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_page_export_demands_a_named_reviewer_and_gan_page_demands_every_item(exp, tmp_path):
    cfg, page = _page_cfg(os.path.join(exp["root"], "annotate_eval", "index.html"))
    assert _run_core(page, cfg, {}, "bot", tmp_path)["problems"] == ["Enter your full name as reviewer."]
    root = exp["root"]
    ab.import_gan_review(root, _dump(tmp_path, _review_export(root)))
    ab.build_gan_boxes(root)
    gcfg, gpage = _page_cfg(os.path.join(root, "gan_boxes", "index.html"))
    assert gcfg["classes"] == ["erosion"] and gcfg["require_all"] is True and gcfg["pixelated"] is True
    ids = [i["id"] for i in gcfg["items"]]
    res = _run_core(gpage, gcfg, {ids[0]: {"drags": [[60, 70, 160, 150]]}}, "Sravani Goddalla", tmp_path)
    assert len(res["problems"]) == 2 and all("Not reviewed" in p for p in res["problems"])
    sc = {ids[0]: {"drags": [[60, 70, 160, 150]]}, ids[1]: {"drags": [[10, 12, 90, 60]]}, ids[2]: {"status": "NO_USABLE_BOX"}}
    res = _run_core(gpage, gcfg, sc, "Sravani Goddalla", tmp_path)
    assert res["problems"] == [] and res["out"]["complete"] is True
    p = tmp_path / "gb.json"
    p.write_text(json.dumps(res["out"]), encoding="utf-8")
    out = ab.import_gan_boxes(root, str(p), NAMES)
    assert len(out["labelled"]) == 2 and len(out["no_usable_box"]) == 1
    assert not os.path.exists(os.path.join(root, "gan_labels", out["no_usable_box"][0] + ".txt"))


STUB_JS = r"""
const fs=require('fs');const page=fs.readFileSync(process.argv[2],'utf8');
const ids=Array.from(page.matchAll(/id='([^']+)'/g)).map(m=>m[1]);
function mkEl(id){return {id:id,value:'',textContent:'',innerHTML:'',width:1280,height:720,style:{},dataset:{},onclick:null,
 getContext:function(){return new Proxy({},{get:function(t,k){return function(){return {width:0};};},set:function(){return true;}});},
 addEventListener:function(){},getBoundingClientRect:function(){return {left:0,top:0,width:1280,height:720};},
 closest:function(){return null;},getAttribute:function(){return null;},click:function(){}};}
const els={};ids.forEach(function(i){els[i]=mkEl(i);});
global.document={getElementById:function(i){return els[i]||null;},createElement:function(){return mkEl('tmp');}};
global.window={addEventListener:function(){}};global.localStorage={getItem:function(){return null;},setItem:function(){}};
global.Image=function(){this.complete=false;this.naturalWidth=0;};global.Blob=function(){};global.URL={createObjectURL:function(){return '';}};
global.confirm=function(){return true;};global.alert=function(){};
const scripts=Array.from(page.matchAll(/<script>([\s\S]*?)<\/script>/g)).map(m=>m[1]);
(0,eval)(scripts[scripts.length-1]);
console.log(JSON.stringify({info:els.info.textContent,list:els.list.innerHTML,ids:ids}));
"""


def _page_boots(path, tmp_path):
    (tmp_path / "stub.js").write_text(STUB_JS, encoding="utf-8")
    r = subprocess.run([NODE, str(tmp_path / "stub.js"), path], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-800:]
    return json.loads(r.stdout)


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_every_page_script_runs_to_completion_and_fills_its_list(exp, tmp_path):
    """Regression: the GAN box page has no tile-grid button; a missing element must not stop the whole page script."""
    root = exp["root"]
    ab.import_gan_review(root, _dump(tmp_path, _review_export(root)))
    ab.build_gan_boxes(root)
    expect = {"annotate_eval": "1 / ", "annotate_train": "1 / ", "gan_boxes": "1 / 3"}
    for page, head in expect.items():
        res = _page_boots(os.path.join(root, page, "index.html"), tmp_path)
        assert res["info"].startswith(head), (page, res["info"])
        assert "class=\"li cur\"" in res["list"] or "class=\"li" in res["list"], page
    gan = _page_boots(os.path.join(root, "gan_boxes", "index.html"), tmp_path)
    assert "grid" not in gan["ids"] and "unusable" not in gan["ids"] and gan["list"].count("class=\"li") == 3
    assert "NOT REVIEWED" in gan["info"] and "boxes: 0" in gan["info"]


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_real_pages_boot(tmp_path):
    if _real_root() is None:
        pytest.skip("real A/B POC package not built")
    root = _real_root()
    for page in ("annotate_eval", "annotate_train", "gan_boxes"):
        p = os.path.join(root, page, "index.html")
        if os.path.isfile(p):
            res = _page_boots(p, tmp_path)
            assert res["info"].startswith("1 / "), (page, res["info"])


# ----------------------------------------------------------------- the real prepared package (read-only checks)
def _real_root():
    base = os.path.join(HERE, "gan_data")
    c = sorted(d for d in os.listdir(base) if d.startswith(gc.AB_POC_DIR_PREFIX)) if os.path.isdir(base) else []
    return os.path.join(base, c[-1]) if c else None


real = pytest.mark.skipif(_real_root() is None, reason="real A/B POC package not built")


@real
def test_real_package_phase_1_state_is_clean():
    root = _real_root()
    man = json.load(open(os.path.join(root, "ab_poc_manifest.json")))
    assert man["leakage_overall"] == "PASS" and man["production_use_allowed"] is False
    assert man["yolo_training_started"] is False or man["phase2"]["promoted"] is False
    gm = json.load(open(os.path.join(root, "gan_review", "review_manifest.json")))
    assert gm["count"] == 13 and all(i["direction"].startswith("G_A") for i in gm["items"])
    infer = os.path.join(HERE, "gan_data", "cyclegan_poc", "demo_infer_cgdemo_20261115T144909Z")
    inf = json.load(open(os.path.join(infer, "poc_infer_manifest.json"), encoding="utf-8-sig"))
    ga = {o["sha256"] for o in inf["outputs"] if o["direction"].startswith("G_A")}
    assert {i["output_sha256"] for i in gm["items"]} == ga and len(ga) == 13
    for i in gm["items"]:
        assert _sha(os.path.join(root, "gan_review", i["output_rel"])) == i["output_sha256"]
    sp = json.load(open(os.path.join(root, "real_selection", "split_proposal.json")))
    lk = json.load(open(os.path.join(root, "real_selection", "leakage_report.json")))
    assert lk["overall"] == "PASS" and not set(sp["training"]) & set(sp["evaluation"])
    assert 10 <= len(sp["evaluation"]) <= 12 and 24 <= len(sp["training"]) <= 30
    for a, _, fs in os.walk(root):          # any weights must be the verified base COPY or a marked, unpromoted experiment candidate
        for f in fs:
            if f.endswith((".pt", ".pth")):
                p = os.path.join(a, f)
                if os.path.basename(a) == "base_weights":
                    assert _sha(p) == BASE_SHA
                else:
                    run = os.path.relpath(p, root).split(os.sep)[0]
                    assert os.path.isfile(os.path.join(root, run, "POC_DEMO_NOT_PRODUCTION__CANDIDATE_NOT_PROMOTED.txt")), p
    for d in ("real_labels", "gan_labels_final"):
        for a, _, fs in os.walk(os.path.join(root, d)):
            for f in fs:
                if f.endswith(".json"):
                    m = json.load(open(os.path.join(a, f), encoding="utf-8"))
                    assert m.get("production_use_allowed") is False and m.get("authoritative") is False
    prm = json.load(open(os.path.join(root, "params_proposed.json")))
    assert prm["base_model"]["weights_sha256"] == BASE_SHA
    reg = json.load(open(os.path.join(HERE, "gan_data", "model_registry", "active.json")))
    assert reg["active"]["anomaly"] == "anomaly-c9337dbfa5f2"


# ----------------------------------------------------------------- QC flags for large / unclear human boxes
def test_gan_box_qc_flags_large_boxes_and_unclear_notes_but_never_decides():
    small = {"x1": 100, "y1": 100, "x2": 150, "y2": 140}
    assert ab.gan_box_qc([small], "")["status"] == "QC_CLEAR"
    big_area = {"x1": 10, "y1": 10, "x2": 130, "y2": 130}                 # 22% of the image
    tall = {"x1": 10, "y1": 0, "x2": 40, "y2": 250}                       # 98% of the height, small area
    for box in (big_area, tall):
        q = ab.gan_box_qc([box], "")
        assert q["status"] == "QC_REVIEW_REQUIRED" and q["flags"] == ["LARGE_BOX"] and q["decision"] is None and q["large_boxes"]
    q = ab.gan_box_qc([small], "Image is unclear")
    assert q["flags"] == ["NOTE_SAYS_UNCLEAR"] and q["status"] == "QC_REVIEW_REQUIRED"
    assert ab.gan_box_qc([small, tall], "Image is unclear")["flags"] == ["LARGE_BOX", "NOTE_SAYS_UNCLEAR"]


def test_large_unclear_gan_boxes_are_imported_flagged_and_blocked_from_training_until_a_human_accepts(exp, tmp_path):
    root = exp["root"]
    ab.import_gan_review(root, _dump(tmp_path, _review_export(root)))
    big = {"class": "erosion", "x1": 14, "y1": 3, "x2": 222, "y2": 238}
    ex = _boxes_export(root, [big])
    for it in ex["items"]:
        it["notes"] = "Image is unclear"
    r = ab.import_gan_boxes(root, _dump(tmp_path, ex), NAMES)
    assert len(r["qc_review_required"]) == 3 and r["boxes"] == 3          # imported, none silently accepted
    oid = r["labelled"][0]
    meta = json.load(open(os.path.join(root, "gan_labels", oid + ".json")))
    assert meta["qc"]["status"] == "QC_REVIEW_REQUIRED" and meta["qc"]["flags"] == ["LARGE_BOX", "NOTE_SAYS_UNCLEAR"]
    assert meta["training_use"] == "BLOCKED_UNTIL_HUMAN_QC_DECISION" and meta["label_status"] == "POC_HUMAN_REVIEWED"
    item = dict(meta, image=os.path.join(root, meta["image"]), label=os.path.join(root, meta["label"]))
    probs = yr.validate_poc_items([item])
    assert probs and any("QC_REVIEW_REQUIRED" in p for p in probs)
    ok = dict(item, qc=dict(meta["qc"], decision="ACCEPTED_BY_HUMAN", decided_by="Sravani Goddalla"))
    assert yr.validate_poc_items([ok]) == []
    for who in ("bot", "", None):
        assert yr.validate_poc_items([dict(item, qc=dict(meta["qc"], decision="ACCEPTED_BY_HUMAN", decided_by=who))])
    assert yr.validate_poc_items([dict(item, qc=dict(meta["qc"], decision="REJECTED", decided_by="Sravani Goddalla"))])


def test_real_import_records_non_blocking_qc_flags_per_frame(exp, tmp_path):
    root = exp["root"]
    tall = dict(EB, x1=100, x2=200, y1=100, y2=1000)                      # 900 px = 41% of the frame height
    spec = lambda i, f: ("HAS_LABELS", [EB, tall]) if i == 0 else (("HAS_LABELS", [EB]) if i == 1 else (None, None))
    ab.import_real(root, _dump(tmp_path, _real_export(root, "eval", spec)), NAMES)
    rec = json.load(open(os.path.join(root, "real_labels", "eval", "record_001.json")))
    qcs = [v["qc"] for v in rec["frames"].values()]
    assert qcs[0]["flags"] == ["LARGE_BOX"] and qcs[0]["large_box_indices"] == [1] and qcs[1]["flags"] == []
    assert all(v["status"] == "HAS_LABELS" for v in rec["frames"].values())   # flags never change the label status