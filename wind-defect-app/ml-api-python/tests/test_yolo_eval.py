"""US-GAN-06 evaluation arithmetic and mode separation. FAKE predictions only; no model is loaded or run."""
import os
import shutil

import numpy as np
import pytest

from conftest import NAMES, sha_file, write_holdout_manifest, write_png
from gan import synthetic_registry as sr
from gan import yolo_eval as ye
from test_gan_jobs import flaky_req, flaky_runner

B = [0.1, 0.1, 0.3, 0.3]  # normalised xyxy


def gt(c, box=B):
    return {"class_id": c, "box": box}


def pr(c, conf, box=B):
    return {"class_id": c, "box": box, "confidence": conf}


# ------------------------------------------------------------------ matching
def test_iou_and_tp_fp_fn_types():
    assert ye.iou_xyxy(B, B) == pytest.approx(1.0) and ye.iou_xyxy(B, [0.5, 0.5, 0.6, 0.6]) == 0.0
    r = ye.match_image([gt(0)], [pr(0, 0.9)])
    assert r["predictions"][0]["tp"] is True and r["false_negative_class_ids"] == []
    r = ye.match_image([gt(0)], [pr(0, 0.9, [0.6, 0.6, 0.7, 0.7])])
    assert r["predictions"][0]["fp_type"] == "background" and r["false_negative_class_ids"] == [0]
    r = ye.match_image([gt(0)], [pr(1, 0.9)])
    assert r["predictions"][0]["fp_type"] == "wrong_class" and r["false_negative_class_ids"] == [0]
    r = ye.match_image([gt(0)], [pr(0, 0.9), pr(0, 0.8)])
    assert [p["tp"] for p in r["predictions"]] == [True, False] and r["predictions"][1]["fp_type"] == "duplicate"
    r = ye.match_image([gt(0)], [pr(0, 0.5), pr(0, 0.95)])  # highest confidence matches first
    assert [p["tp"] for p in r["predictions"]] == [False, True]


def _fixture_images():
    """class 0 (crack): 3 GT, 4 preds -> TP 2, FP 2, FN 1. class 2 (erosion): 1 GT, 1 pred TP. class 1: 1 FP, no GT."""
    far = [0.7, 0.7, 0.8, 0.8]
    return [
        {"image_id": "a", "gts": [gt(0), gt(2, far)], "preds": [pr(0, 0.9), pr(2, 0.7, far), pr(0, 0.4, [0.4, 0.4, 0.5, 0.5])]},
        {"image_id": "b", "gts": [gt(0), gt(0, far)], "preds": [pr(0, 0.8), pr(0, 0.3, [0.45, 0.1, 0.55, 0.2]), pr(1, 0.6, far)]},
    ]


def test_precision_recall_f1_and_mean_confidence():
    m = ye.compute_metrics(_fixture_images(), NAMES)
    c = m["per_class"]["crack"]
    assert (c["tp"], c["fp"], c["fn"]) == (2, 2, 1)
    assert c["precision"] == pytest.approx(0.5) and c["recall"] == pytest.approx(2 / 3)
    assert c["f1"] == pytest.approx(2 * 0.5 * (2 / 3) / (0.5 + 2 / 3))
    assert c["mean_confidence"] == pytest.approx(np.mean([0.9, 0.4, 0.8, 0.3]))
    e = m["per_class"]["erosion"]
    assert (e["tp"], e["fp"], e["fn"], e["precision"], e["recall"], e["f1"]) == (1, 0, 0, 1.0, 1.0, 1.0)
    d = m["per_class"]["damage"]
    assert d["precision"] == 0.0 and d["recall"] is None and d["ground_truth_boxes"] == 0 and d["ap50"] is None
    s = m["per_class"]["shoe mark"]
    assert s["precision"] is None and s["recall"] is None and s["mean_confidence"] is None
    o = m["overall"]
    assert (o["tp"], o["fp"], o["fn"]) == (3, 3, 1) and o["precision"] == pytest.approx(0.5) and o["recall"] == pytest.approx(0.75)


def test_false_positives_by_class():
    m = ye.compute_metrics(_fixture_images(), NAMES)
    fp = {k: v["false_positive_types"] for k, v in m["per_class"].items()}
    assert fp["crack"] == {"background": 2, "wrong_class": 0, "duplicate": 0}
    assert fp["damage"] == {"background": 0, "wrong_class": 1, "duplicate": 0}


def test_average_precision_and_map():
    assert ye.average_precision([True, True], [0.9, 0.8], 2) == pytest.approx(1.0)
    assert ye.average_precision([False, True], [0.9, 0.8], 1) == pytest.approx(0.5)
    assert ye.average_precision([], [], 3) == 0.0 and ye.average_precision([True], [0.5], 0) is None
    m = ye.compute_metrics([{"image_id": "x", "gts": [gt(0)], "preds": [pr(0, 0.9)]}], NAMES)
    assert m["overall"]["map50"] == pytest.approx(1.0) and m["overall"]["map50_95"] == pytest.approx(1.0)
    m2 = ye.compute_metrics(_fixture_images(), NAMES, external_map={"source": "ultralytics val", "map50": 0.1})
    assert m2["external_map"]["source"] == "ultralytics val" and m2["map_source"] == "in-repository all-point AP"


def test_precision_first_report_order():
    rep = ye.precision_first_report(ye.compute_metrics(_fixture_images(), NAMES))
    assert [s["section"] for s in rep] == ["precision", "false_positives_by_class", "recall", "f1", "map", "mean_confidence"]
    assert rep[0]["per_class"]["crack"] == pytest.approx(0.5) and rep[1]["crack"]["fp"] == 2


@pytest.mark.parametrize("bad", [{"image_id": "x", "gts": [], "preds": [pr(0, 1.5)]},
                                 {"image_id": "x", "gts": [gt(9)], "preds": []},
                                 {"image_id": "x", "gts": [gt(0, [0.3, 0.3, 0.1, 0.1])], "preds": []},
                                 {"image_id": "x", "gts": [], "preds": [pr(0, float("nan"))]}])
def test_invalid_inputs_rejected(bad):
    with pytest.raises(ye.EvaluationError):
        ye.compute_metrics([bad], NAMES)


# ------------------------------------------------------------------ modes
def test_production_without_holdout_is_blocked(gan_env):
    r = ye.evaluate(ye.PRODUCTION, gan_env.cfg, NAMES, predictor=lambda p: [])
    assert r["status"] == "BLOCKED" and r["reasons"] == ["HOLDOUT_NOT_AVAILABLE"]
    assert r["production_metrics"] is None and r["poc_demo_metrics"] is None
    with pytest.raises(ye.EvaluationError):
        ye.evaluate(ye.PRODUCTION, gan_env.cfg, NAMES, poc_images=_fixture_images())  # never substituted


def _holdout(env, tmp_path, extra=None):
    root = tmp_path / "holdout_pool"
    root.mkdir()
    items = []
    for i in range(2):
        p = root / f"real{i}.png"
        write_png(str(p), np.random.default_rng(i).integers(0, 255, (64, 64, 3), dtype=np.uint8))
        (root / f"real{i}.txt").write_text("2 0.2 0.2 0.2 0.2\n")
        items.append((p.name, sha_file(str(p))))
    for name, src in (extra or {}).items():
        shutil.copyfile(src, root / name)
        (root / (os.path.splitext(name)[0] + ".txt")).write_text("2 0.2 0.2 0.2 0.2\n")
        items.append((name, sha_file(str(root / name))))
    write_holdout_manifest(env.cfg, str(root), items)
    return root


def test_production_on_verified_holdout_runs_with_a_predictor(gan_env, tmp_path):
    _holdout(gan_env, tmp_path)
    reg = sr.build_registry(synthetic_root=gan_env.root, poc_root=str(tmp_path / "nopoc"))
    called = []
    r = ye.evaluate(ye.PRODUCTION, gan_env.cfg, NAMES, registry=reg, model_version="candidate-x",
                    predictor=lambda p: called.append(p) or [pr(2, 0.9, [0.1, 0.1, 0.3, 0.3])])
    assert r["status"] == "COMPLETED" and r["evaluated_on"] == "REAL_HOLDOUT" and len(called) == 2
    m = ye.assert_production_result(r)
    assert m["per_class"]["erosion"]["tp"] == 2 and r["precision_first_report"][0]["section"] == "precision"
    assert ye.evaluate(ye.PRODUCTION, gan_env.cfg, NAMES, registry=reg)["reasons"] == ["PREDICTOR_UNAVAILABLE"]


def test_synthetic_content_in_holdout_is_rejected(gan_env, tmp_path):
    m = flaky_runner(gan_env).execute(flaky_req(quantity=1))
    reg = sr.build_registry(synthetic_root=gan_env.root, poc_root=str(tmp_path / "nopoc"))
    syn = reg.records[0]["image_path"]
    _holdout(gan_env, tmp_path, {"innocent_frame.png": syn})  # renamed exact synthetic copy, no sidecar
    r = ye.evaluate(ye.PRODUCTION, gan_env.cfg, NAMES, registry=reg, predictor=lambda p: [])
    assert r["status"] == "BLOCKED" and "SYNTHETIC_IN_EVALUATION" in r["reasons"] and r["production_metrics"] is None


def test_poc_demo_metrics_are_separated(gan_env):
    r = ye.evaluate(ye.POC_DEMO, gan_env.cfg, NAMES, poc_images=_fixture_images())
    assert r["status"] == "POC_DEMO_ONLY" and r["metrics_label"] == "POC_DEMO_METRICS_NOT_PRODUCTION"
    assert r["production_metrics"] is None and r["precision_first_report"] is None
    assert r["poc_demo_metrics"]["label"] == "POC_DEMO_METRICS_NOT_PRODUCTION"
    with pytest.raises(ye.EvaluationError, match="not a production evaluation"):
        ye.assert_production_result(r)
    assert ye.evaluate(ye.POC_DEMO, gan_env.cfg, NAMES)["reasons"] == ["NO_POC_DEMO_DATA"]
