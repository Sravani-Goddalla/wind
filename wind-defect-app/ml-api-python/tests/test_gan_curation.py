import json
import os
import stat
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gan_curation as gc  # noqa: E402

NAMES = ["crack", "rust", "dent"]  # deliberately not the production classes


def make_dataset(tmp_path, specs):
    """specs: {stem: (label_lines or None, kind)} kind in sharp|blur|dark"""
    img_dir = tmp_path / "images" / "train"
    lbl_dir = tmp_path / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for stem, (labels, kind) in specs.items():
        img = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
        if kind == "blur":
            img = cv2.GaussianBlur(img, (0, 0), 25)
        if kind == "dark":
            img = (img * 0.03).astype(np.uint8)
        cv2.imwrite(str(img_dir / f"{stem}.png"), img)
        if labels is not None:
            (lbl_dir / f"{stem}.txt").write_text("\n".join(labels))
    (tmp_path / "data.yaml").write_text(
        f"path: {tmp_path}\ntrain: images/train\nval: images/train\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    return tmp_path


def base_cfg(tmp_path, **over):
    cfg = gc.load_config(None, {"data_yaml": str(tmp_path / "data.yaml"),
                                "output_dir": str(tmp_path / "out")})
    cfg.update(over)
    return cfg


# ---- classes / yaml
def test_class_names_dict_and_list():
    assert gc.class_names_from_yaml({"names": {1: "b", 0: "a"}}) == ["a", "b"]
    assert gc.class_names_from_yaml({"names": ["x", "y"]}) == ["x", "y"]
    with pytest.raises(ValueError):
        gc.class_names_from_yaml({})


def test_find_data_yaml_skips_synthetic(tmp_path):
    (tmp_path / "synthetic" / "b").mkdir(parents=True)
    (tmp_path / "synthetic" / "b" / "data.yaml").write_text("names: [a]")
    assert gc.find_data_yaml(str(tmp_path)) is None
    (tmp_path / "real").mkdir()
    (tmp_path / "real" / "dataset.yaml").write_text("names: [a]")
    assert gc.find_data_yaml(str(tmp_path)).endswith("dataset.yaml")


# ---- labels
def test_read_yolo_labels(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("0 0.5 0.5 0.1 0.1\nbad line\n2 0.1 0.2 0.3 0.4\n")
    boxes, invalid = gc.read_yolo_labels(str(p))
    assert [b[0] for b in boxes] == [0, 2] and invalid == 1
    assert gc.read_yolo_labels(str(tmp_path / "none.txt")) == (None, 0)


def test_label_path_swaps_images_for_labels():
    p = os.sep.join(["", "d", "images", "train", "x.jpg"])
    assert gc.label_path_for(p) == os.sep.join(["", "d", "labels", "train", "x.txt"])


# ---- quality
def test_quality_blur_and_flags():
    rng = np.random.default_rng(1)
    sharp = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)
    blurred = cv2.GaussianBlur(sharp, (0, 0), 25)
    q = gc.DEFAULT_CONFIG["quality"]
    ms, mb = gc.compute_quality(sharp), gc.compute_quality(blurred)
    assert ms["blur_score"] > mb["blur_score"]
    assert gc.quality_flags(ms, q) == []
    assert "blurry" in gc.quality_flags(mb, q)


def test_quality_thresholds_configurable():
    m = {"blur_score": 100.0, "brightness": 128.0, "width": 1000, "height": 800}
    q = dict(gc.DEFAULT_CONFIG["quality"])
    assert gc.quality_flags(m, q) == []
    assert gc.quality_flags(m, {**q, "min_blur_score": 500}) == ["blurry"]
    assert gc.quality_flags({**m, "brightness": 5}, q) == ["too_dark"]
    assert gc.quality_flags({**m, "brightness": 250}, q) == ["too_bright"]
    assert gc.quality_flags({**m, "width": 100}, q) == ["low_resolution"]


# ---- inventory / counts
SPECS = {
    "a": (["0 .5 .5 .1 .1", "0 .2 .2 .1 .1", "1 .3 .3 .1 .1"], "sharp"),
    "b": (["1 .5 .5 .1 .1"], "sharp"),
    "c": ([], "sharp"),            # empty label file -> clean
    "d": (None, "sharp"),          # missing label -> unlabeled
    "e": (["2 .5 .5 .1 .1"], "blur"),
    "f": (["0 .5 .5 .1 .1"], "dark"),
}


def test_run_counts_clean_unlabeled_and_quality(tmp_path):
    make_dataset(tmp_path, SPECS)
    cfg = base_cfg(tmp_path)
    report, path = gc.run(cfg, component_predictor=None)
    s = report["summary"]
    assert report["defect_classes"] == NAMES
    assert s["images_per_defect_class"] == {"crack": 2, "rust": 2, "dent": 1}
    assert s["boxes_per_defect_class"]["crack"] == 3  # two in a, one in f
    assert s["clean_images"] == 1 and s["unlabeled_images"] == 1 and s["defective_images"] == 4
    assert s["images_per_component"] == {"blade": 0, "tower": 0, "nacelle": 0, "unknown": 6}
    assert s["component_source"] == "unknown" and report["component_source"] == "unknown"
    flags = {r["file"]: r["quality_flags"] for r in report["images"]}
    assert "blurry" in flags[os.path.join("images", "train", "e.png")]
    assert "too_dark" in flags[os.path.join("images", "train", "f.png")]
    assert json.load(open(path))["summary"] == s


def test_component_counts_via_predictor(tmp_path):
    make_dataset(tmp_path, SPECS)
    cfg = base_cfg(tmp_path)
    seq = iter([{"blade", "tower", "other"}, {"blade"}, {"nacelle"}, set(), {"blade"}, {"tower"}])
    report, _ = gc.run(cfg, component_predictor=lambda img: next(seq))
    pc = report["summary"]["images_per_component"]
    assert pc == {"blade": 3, "tower": 2, "nacelle": 1, "unknown": 1}  # "other" ignored, empty -> unknown
    assert report["summary"]["component_sources"] == {"component_predictor": 5, "unknown": 1}


def test_synthetic_images_excluded_from_scan(tmp_path):
    make_dataset(tmp_path, SPECS)
    syn = tmp_path / "images" / "train" / "syn_batch_0001.png"
    cv2.imwrite(str(syn), np.zeros((720, 1280, 3), np.uint8))
    report, _ = gc.run(base_cfg(tmp_path))
    assert report["summary"]["total_images"] == 6
    assert gc.is_synthetic(str(syn))


def test_is_synthetic_via_meta_flag(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "meta").mkdir()
    (tmp_path / "meta" / "x.json").write_text(json.dumps({"synthetic": True}))
    assert gc.is_synthetic(str(tmp_path / "images" / "x.jpg"))
    assert not gc.is_synthetic(str(tmp_path / "images" / "y.jpg"))


# ---- hold-out
def test_holdout_created_locked_deterministic_and_covers_classes(tmp_path):
    make_dataset(tmp_path, SPECS)
    cfg = base_cfg(tmp_path)
    cfg["holdout"].update(fraction=0.5, min_per_class=1)
    report, _ = gc.run(cfg, create_holdout_flag=True)
    m = gc.load_holdout(gc.resolve_output_dir(cfg))
    assert m["locked"] and m["synthetic_allowed"] is False
    files = [i["file"] for i in m["images"]]
    # unlabeled (d) and low-quality (e, f) are never eligible
    assert not any(x.endswith(("d.png", "e.png", "f.png")) for x in files)
    assert not os.access(os.path.join(gc.resolve_output_dir(cfg), gc.HOLDOUT_MANIFEST), os.W_OK) \
        or os.name == "nt"  # read-only bit is advisory on some Windows setups
    assert gc.verify_holdout(m) == []
    assert any(r["in_holdout"] for r in report["images"])


def test_holdout_is_fixed_cannot_be_regenerated(tmp_path):
    make_dataset(tmp_path, SPECS)
    cfg = base_cfg(tmp_path)
    gc.run(cfg, create_holdout_flag=True)
    first = gc.load_holdout(gc.resolve_output_dir(cfg))
    cfg["holdout"]["seed"] = 999
    gc.run(cfg, create_holdout_flag=True)  # existing set is reused, not replaced
    assert gc.load_holdout(gc.resolve_output_dir(cfg)) == first
    records = [{"file": "x", "synthetic": False, "low_quality": False, "status": "clean", "annotation_status": "clean_verified",
                "defect_classes": []}]
    with pytest.raises(gc.HoldoutExistsError):
        gc.create_holdout(records, str(tmp_path), NAMES, cfg, gc.resolve_output_dir(cfg))


def test_holdout_rejects_synthetic_candidates(tmp_path):
    cfg = gc.load_config(None)
    rec = {"file": "images/syn_1.png", "synthetic": False, "low_quality": False,
           "status": "defective", "annotation_status": "ground_truth", "defect_classes": ["crack"]}
    with pytest.raises(gc.HoldoutViolation):
        gc.create_holdout([rec], str(tmp_path), NAMES, cfg, str(tmp_path / "o"))
    with pytest.raises(gc.HoldoutViolation):
        gc.assert_valid_holdout_members([str(tmp_path / "synthetic" / "a.jpg")])
    gc.assert_valid_holdout_members([str(tmp_path / "real" / "a.jpg")])


def test_guard_blocks_holdout_paths_and_duplicates(tmp_path):
    make_dataset(tmp_path, SPECS)
    cfg = base_cfg(tmp_path)
    gc.run(cfg, create_holdout_flag=True)
    m = gc.load_holdout(gc.resolve_output_dir(cfg))
    held = os.path.join(m["root"], m["images"][0]["file"])
    copy_path = tmp_path / "copy.png"
    copy_path.write_bytes(open(held, "rb").read())
    other = tmp_path / "other.png"
    cv2.imwrite(str(other), np.full((100, 100, 3), 7, np.uint8))
    allowed, rejected = gc.guard_against_holdout([held, str(copy_path), str(other)], m)
    assert allowed == [str(other)]
    assert {r[1] for r in rejected} == {"in hold-out set", "duplicate of hold-out image"}


def test_verify_detects_tampering(tmp_path):
    make_dataset(tmp_path, SPECS)
    cfg = base_cfg(tmp_path)
    gc.run(cfg, create_holdout_flag=True)
    m = gc.load_holdout(gc.resolve_output_dir(cfg))
    target = os.path.join(m["root"], m["images"][0]["file"])
    cv2.imwrite(target, np.zeros((720, 1280, 3), np.uint8))
    assert any(p.startswith("modified") for p in gc.verify_holdout(m))


# =================================================================== class-name resolution
def res_cfg(tmp_path, **over):
    """Config with search confined to tmp_path so the real repo is never scanned."""
    cfg = gc.load_config(None, {"output_dir": str(tmp_path / "out")})
    cfg["class_resolution"]["dataset_search_roots"] = [str(tmp_path / "proj")]
    cfg["class_resolution"]["checkpoint"] = str(tmp_path / "model.pt")
    cfg.update(over)
    return cfg


def write_yaml(path, names):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    return path


def fake_loader(names):
    return lambda p: dict(enumerate(names))


def test_priority_explicit_yaml_beats_everything(tmp_path):
    explicit = write_yaml(tmp_path / "x" / "data.yaml", ["e1", "e2"])
    write_yaml(tmp_path / "proj" / "data.yaml", ["d1"])
    cfg = res_cfg(tmp_path, data_yaml=str(explicit), class_names=["c1"])
    names, src = gc.resolve_class_names(cfg, fake_loader(["m1"]))
    assert names == ["e1", "e2"]
    assert src["type"] == "yaml" and src["authoritative"] is True
    assert src["path"] == str(explicit)


def test_priority_discovered_yaml_beats_config_and_checkpoint(tmp_path):
    found = write_yaml(tmp_path / "proj" / "sub" / "dataset.yaml", ["d1", "d2"])
    cfg = res_cfg(tmp_path, class_names=["c1"])
    names, src = gc.resolve_class_names(cfg, fake_loader(["m1"]))
    assert names == ["d1", "d2"] and src["type"] == "yaml" and src["path"] == str(found)


def test_discovery_ignores_synthetic_yaml(tmp_path):
    syn = write_yaml(tmp_path / "proj" / "synthetic" / "b" / "data.yaml", ["s1"])
    assert syn.exists()
    names, src = gc.resolve_class_names(res_cfg(tmp_path, class_names=["c1"]))
    assert names == ["c1"] and src["type"] == "project_config"


def test_discovery_ignores_synthetic_header_comment(tmp_path):
    p = tmp_path / "proj" / "data.yaml"
    p.parent.mkdir(parents=True)
    p.write_text("# SYNTHETIC data. Never use for evaluation or hold-out.\nnames:\n  0: s1\n")
    names, src = gc.resolve_class_names(res_cfg(tmp_path), fake_loader(["m1"]))
    assert src["type"] == "model_checkpoint" and names == ["m1"]


def test_priority_project_config_beats_checkpoint(tmp_path):
    (tmp_path / "proj").mkdir()
    names, src = gc.resolve_class_names(res_cfg(tmp_path, class_names={"1": "b", "0": "a"}),
                                        fake_loader(["m1"]))
    assert names == ["a", "b"]
    assert src["type"] == "project_config" and src["authoritative"] is True


def test_project_config_file(tmp_path):
    (tmp_path / "proj").mkdir()
    pc = tmp_path / "app.json"
    pc.write_text(json.dumps({"class_names": ["p1", "p2"]}))
    cfg = res_cfg(tmp_path)
    cfg["class_resolution"]["project_config_files"] = [str(pc)]
    names, src = gc.resolve_class_names(cfg, fake_loader(["m1"]))
    assert names == ["p1", "p2"] and src["type"] == "project_config" and src["path"] == str(pc)


def test_checkpoint_fallback_is_not_authoritative(tmp_path):
    (tmp_path / "proj").mkdir()
    names, src = gc.resolve_class_names(res_cfg(tmp_path), fake_loader(["crack", "rust"]))
    assert names == ["crack", "rust"]
    assert src == {"type": "model_checkpoint", "path": str(tmp_path / "model.pt"), "authoritative": False}


def test_fails_with_actionable_error_when_nothing_available(tmp_path):
    (tmp_path / "proj").mkdir()
    with pytest.raises(gc.ClassSourceError) as e:
        gc.resolve_class_names(res_cfg(tmp_path))  # checkpoint file does not exist
    assert "--data-yaml" in str(e.value) and "checkpoint not found" in str(e.value)
    cfg = res_cfg(tmp_path)
    cfg["class_resolution"]["allow_checkpoint_fallback"] = False
    with pytest.raises(gc.ClassSourceError) as e:
        gc.resolve_class_names(cfg, fake_loader(["m"]))
    assert "disabled" in str(e.value)


def test_broken_explicit_yaml_fails_instead_of_falling_through(tmp_path):
    cfg = res_cfg(tmp_path, data_yaml=str(tmp_path / "missing.yaml"), class_names=["c1"])
    with pytest.raises(gc.ClassSourceError):
        gc.resolve_class_names(cfg, fake_loader(["m1"]))


def test_checkpoint_name_loading_never_runs_inference(tmp_path, monkeypatch):
    import types
    calls = []

    class FakeYOLO:
        def __init__(self, path):
            calls.append(("load", path))
            self.names = {0: "crack", 1: "damage"}

        def __call__(self, *a, **k):
            raise AssertionError("inference was run")

        def predict(self, *a, **k):
            raise AssertionError("inference was run")

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    assert gc.load_checkpoint_class_names(str(tmp_path / "m.pt")) == ["crack", "damage"]
    assert calls == [("load", str(tmp_path / "m.pt"))]


# =================================================================== no-yaml run: honest status
def make_plain_images(folder, n=3):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    for i in range(n):
        cv2.imwrite(str(folder / f"img{i}.png"), rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8))
    return folder


def nolabel_cfg(tmp_path, images, **over):
    cfg = res_cfg(tmp_path, images_dir=str(images))
    cfg["class_resolution"]["dataset_search_roots"] = []
    cfg.update(over)
    return cfg


def test_checkpoint_fallback_run_keeps_unlabeled_and_blocks_holdout(tmp_path):
    imgs = make_plain_images(tmp_path / "Images" / "BN_1", 3)
    cfg = nolabel_cfg(tmp_path, imgs)
    report, path = gc.run(cfg, create_holdout_flag=True, checkpoint_loader=fake_loader(["crack", "rust"]))
    s = report["summary"]
    assert report["class_source"]["type"] == "model_checkpoint"
    assert report["class_source"]["authoritative"] is False
    assert s["total_images"] == 3 and s["unlabeled_images"] == 3
    assert s["clean_verified_images"] == 0 and s["ground_truth_images"] == 0 and s["labelled_images"] == 0
    assert all(r["annotation_status"] == "unlabeled" and r["clean"] is False for r in report["images"])
    assert s["images_per_defect_class"] == {"crack": 0, "rust": 0}
    assert s["images_per_component"]["unknown"] == 3
    assert report["holdout"]["status"] == "blocked"
    codes = {r["code"] for r in report["holdout"]["blocked_reasons"]}
    assert {"CLASS_NAMES_NOT_AUTHORITATIVE", "NO_GROUND_TRUTH_LABELS", "NO_ELIGIBLE_IMAGES"} <= codes
    assert not os.path.exists(os.path.join(gc.resolve_output_dir(cfg), gc.HOLDOUT_MANIFEST))
    lim = {d["code"] for d in report["data_limitations"]}
    assert {"NO_GROUND_TRUTH_LABELS", "UNLABELED_IMAGES", "COMPONENT_UNKNOWN", "HOLDOUT_BLOCKED",
            "CLASS_NAMES_NOT_AUTHORITATIVE"} <= lim
    assert report["us_gan_01_complete"] is False
    assert json.load(open(path))["class_source"]["type"] == "model_checkpoint"


def test_run_never_writes_labels_into_image_or_label_dirs(tmp_path):
    imgs = make_plain_images(tmp_path / "Images", 2)
    gc.run(nolabel_cfg(tmp_path, imgs), checkpoint_loader=fake_loader(["a"]))
    assert not list(imgs.rglob("*.txt"))


def test_no_class_source_exits_with_clear_message(tmp_path):
    imgs = make_plain_images(tmp_path / "Images", 1)
    with pytest.raises(SystemExit) as e:
        gc.run(nolabel_cfg(tmp_path, imgs))
    assert "ERROR" in str(e.value) and "--data-yaml" in str(e.value)


def test_nonauthoritative_classes_block_holdout_even_with_ground_truth(tmp_path):
    imgs = make_plain_images(tmp_path / "Images", 4)
    labels = tmp_path / "labels"
    labels.mkdir()
    for i in range(4):
        (labels / f"img{i}.txt").write_text("0 .5 .5 .1 .1\n")
    cfg = nolabel_cfg(tmp_path, imgs, labels_dir=str(labels))
    report, _ = gc.run(cfg, create_holdout_flag=True, checkpoint_loader=fake_loader(["crack"]))
    assert report["summary"]["ground_truth_images"] == 4
    assert report["holdout"]["status"] == "blocked"
    assert [r["code"] for r in report["holdout"]["blocked_reasons"]] == ["CLASS_NAMES_NOT_AUTHORITATIVE"]


# =================================================================== annotation status
def test_classify_annotation_rules():
    ac = {"empty_label_means_clean": True}
    assert gc.classify_annotation(None, 0, None, False, ac)["status"] == "unlabeled"      # missing != clean
    assert gc.classify_annotation(None, 0, [(0, 0, 0, 0, 0)], False, ac)["status"] == "model_predicted"
    assert gc.classify_annotation(None, 0, None, True, ac) == {"status": "clean_verified", "source": "verified_list"}
    assert gc.classify_annotation([], 0, None, False, ac)["status"] == "clean_verified"   # intentional empty
    assert gc.classify_annotation([], 0, None, False, {"empty_label_means_clean": False})["status"] == "unlabeled"
    assert gc.classify_annotation([], 2, None, False, ac)["status"] == "unlabeled"        # only invalid lines
    assert gc.classify_annotation([(0, .5, .5, .1, .1)], 0, None, False, ac)["status"] == "ground_truth"


def test_empty_label_policy_and_verified_list_in_run(tmp_path):
    imgs = make_plain_images(tmp_path / "Images", 3)
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "img0.txt").write_text("")          # intentional empty
    (labels / "img1.txt").write_text("0 .5 .5 .1 .1\n")
    ver = tmp_path / "verified.txt"
    ver.write_text("# verified defect free\nimg2.png\n")
    cfg = nolabel_cfg(tmp_path, imgs, labels_dir=str(labels), class_names=["crack"])
    cfg["annotation"]["verified_clean_list"] = str(ver)
    status = {r["file"]: r["annotation_status"] for r in gc.run(cfg)[0]["images"]}
    assert status == {"img0.png": "clean_verified", "img1.png": "ground_truth", "img2.png": "clean_verified"}
    cfg["annotation"]["empty_label_means_clean"] = False
    cfg["annotation"]["verified_clean_list"] = None
    status = {r["file"]: r["annotation_status"] for r in gc.run(cfg)[0]["images"]}
    assert status["img0.png"] == "unlabeled" and status["img2.png"] == "unlabeled"


def test_legacy_missing_label_is_clean_key_is_ignored(tmp_path):
    imgs = make_plain_images(tmp_path / "Images", 2)
    cfg = nolabel_cfg(tmp_path, imgs, class_names=["crack"], missing_label_is_clean=True)
    report, _ = gc.run(cfg)
    assert report["summary"]["clean_verified_images"] == 0 and report["summary"]["unlabeled_images"] == 2


def test_model_predicted_labels_are_excluded_and_never_ground_truth(tmp_path):
    imgs = make_plain_images(tmp_path / "Images", 2)
    pred = tmp_path / "pred"
    pred.mkdir()
    (pred / "img0.txt").write_text("0 .5 .5 .1 .1\n")
    cfg = nolabel_cfg(tmp_path, imgs, class_names=["crack"])
    cfg["annotation"]["predicted_labels_dir"] = str(pred)
    report, _ = gc.run(cfg, create_holdout_flag=True)
    r0 = next(r for r in report["images"] if r["file"] == "img0.png")
    assert r0["annotation_status"] == "model_predicted"
    assert r0["defect_classes"] == [] and r0["predicted_defect_classes"] == ["crack"]
    assert report["summary"]["images_per_defect_class"] == {"crack": 0}
    assert report["summary"]["model_predicted_images"] == 1
    assert report["holdout"]["status"] == "blocked"
    assert "MODEL_PREDICTED_LABELS_EXCLUDED" in {d["code"] for d in report["data_limitations"]}


def test_predicted_marker_file_demotes_labels(tmp_path):
    imgs = make_plain_images(tmp_path / "Images", 1)
    labels = tmp_path / "labels"
    labels.mkdir()
    (labels / "img0.txt").write_text("0 .5 .5 .1 .1\n")
    (labels / ".predicted").write_text("")
    cfg = nolabel_cfg(tmp_path, imgs, labels_dir=str(labels), class_names=["crack"])
    report, _ = gc.run(cfg)
    assert report["images"][0]["annotation_status"] == "model_predicted"


def test_predicted_dir_must_be_separate_from_ground_truth_dir(tmp_path):
    imgs = make_plain_images(tmp_path / "Images", 1)
    gt = tmp_path / "labels"
    gt.mkdir()
    cfg = nolabel_cfg(tmp_path, imgs, labels_dir=str(gt), class_names=["crack"])
    cfg["annotation"]["predicted_labels_dir"] = str(gt / "pred")
    with pytest.raises(ValueError):
        gc.run(cfg)


def test_holdout_only_uses_ground_truth_and_verified_clean(tmp_path):
    make_dataset(tmp_path, SPECS)
    cfg = base_cfg(tmp_path)
    cfg["holdout"].update(fraction=1.0, min_per_class=1)
    pred = tmp_path / "pred"
    pred.mkdir()
    (pred / "d.txt").write_text("0 .5 .5 .1 .1\n")        # d has no GT label -> model_predicted
    cfg["annotation"]["predicted_labels_dir"] = str(pred)
    report, _ = gc.run(cfg, create_holdout_flag=True)
    m = gc.load_holdout(gc.resolve_output_dir(cfg))
    assert report["holdout"]["status"] == "created"
    assert {i["annotation_status"] for i in m["images"]} <= {"ground_truth", "clean_verified"}
    assert not any(i["file"].endswith("d.png") for i in m["images"])


# =================================================================== components
def comp_cfg(tmp_path, imgs, **over):
    return nolabel_cfg(tmp_path, imgs, class_names=["crack"], **over)


def test_components_unknown_by_default_and_filenames_not_guessed(tmp_path):
    imgs = tmp_path / "Images" / "BN_9"
    imgs.mkdir(parents=True)
    for n in ("blade_01.png", "tower_view.png", "nacelle.png"):
        cv2.imwrite(str(imgs / n), np.full((720, 1280, 3), 90, np.uint8))
    report, _ = gc.run(comp_cfg(tmp_path, imgs.parent))
    assert all(r["components"] == ["unknown"] and r["component_source"] == "unknown" for r in report["images"])
    assert report["summary"]["images_per_component"] == {"blade": 0, "tower": 0, "nacelle": 0, "unknown": 3}


def test_components_from_directory_map_filename_rule_and_metadata(tmp_path):
    root = tmp_path / "Images"
    for d, f in (("blade_imgs", "a.png"), ("misc", "tw_1.png"), ("misc", "z.png"), ("misc", "meta.png")):
        (root / d).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(root / d / f), np.full((720, 1280, 3), 90, np.uint8))
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"meta.png": ["nacelle"]}))
    cfg = comp_cfg(tmp_path, root,
                   component_directory_map={"blade_imgs": "blade"},
                   component_filename_rules=[{"pattern": r"^tw_", "component": "tower"}],
                   component_metadata_file=str(meta))
    report, _ = gc.run(cfg)
    got = {r["file"]: (r["components"], r["component_source"]) for r in report["images"]}
    assert got[os.path.join("blade_imgs", "a.png")] == (["blade"], "directory_name")
    assert got[os.path.join("misc", "tw_1.png")] == (["tower"], "filename_rule")
    assert got[os.path.join("misc", "meta.png")] == (["nacelle"], "metadata")
    assert got[os.path.join("misc", "z.png")] == (["unknown"], "unknown")
    assert report["component_source"] == "mixed"


def test_components_from_class_mapping_labels(tmp_path):
    root = tmp_path / "Images"
    root.mkdir()
    cv2.imwrite(str(root / "a.png"), np.full((720, 1280, 3), 90, np.uint8))
    cl = tmp_path / "comp_labels"
    cl.mkdir()
    (cl / "a.txt").write_text("0 .5 .5 .1 .1\n3 .5 .5 .1 .1\n2 .5 .5 .1 .1\n")  # blade, nacelle, hub
    cy = write_yaml(tmp_path / "comp.yaml", ["blade", "tower", "hub", "nacelle"])
    cfg = comp_cfg(tmp_path, root, components_data_yaml=str(cy), components_labels_dir=str(cl))
    report, _ = gc.run(cfg)
    assert report["images"][0]["components"] == ["blade", "nacelle"]  # hub not a target component
    assert report["images"][0]["component_source"] == "class_mapping"
