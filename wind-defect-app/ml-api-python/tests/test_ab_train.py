"""A/B POC Phase 2: pure parts (tiling, matching, AP, verdict). No model is trained here."""
import math

import numpy as np
import pytest

from gan.poc import ab_poc as ab
from gan.poc import ab_train as at

NAMES = ["crack", "damage", "erosion", "corrosion", "shoe mark"]
CID = {n: i for i, n in enumerate(NAMES)}


def _tile(key):
    return {t["key"]: t for t in ab.tile_grid()}[key]


def test_long_box_is_split_into_both_tiles_and_slivers_are_dropped():
    long = {"class": "erosion", "x1": 40, "y1": 10, "x2": 630, "y2": 1680}         # crosses row 0 -> row 1
    l0, d0 = at.tile_parts([long], CID, _tile("r0c0"))
    l1, d1 = at.tile_parts([long], CID, _tile("r1c0"))
    assert len(l0) == 1 and len(l1) == 1 and not d0 and not d1
    c, cx, cy, w, h = map(float, l1[0].split())
    assert c == 2 and abs(h * 1024 - (1680 - 1024)) < 0.01
    sliver = {"class": "erosion", "x1": 100, "y1": 1018, "x2": 300, "y2": 1030}     # 6 px into each row
    assert at.tile_parts([sliver], CID, _tile("r0c0"))[0] == [] and at.tile_parts([sliver], CID, _tile("r0c0"))[1]


def test_partial_tile_is_black_padded_top_left_like_the_application():
    img = np.full((ab.FRAME_H, ab.FRAME_W, 3), 200, np.uint8)
    t = _tile("r0c3")                                   # 768 px of content
    out = at.crop_tile(img, t)
    assert out.shape == (1024, 1024, 3) and out[:, :768].min() == 200 and out[:, 768:].max() == 0


def test_matching_is_class_aware_one_to_one_and_ap_is_exact_on_simple_cases():
    gts = {"t": [(2, [0, 0, 100, 100]), (2, [200, 200, 300, 300])]}
    preds = [{"tile": "t", "cls": 2, "conf": 0.9, "box": [0, 0, 100, 100]},
             {"tile": "t", "cls": 2, "conf": 0.8, "box": [0, 0, 100, 100]},           # duplicate -> FP
             {"tile": "t", "cls": 0, "conf": 0.7, "box": [200, 200, 300, 300]}]       # wrong class -> FP
    f = at.match(preds, gts, 0.5)
    assert [x for _, x in f] == [True, False, False]
    assert at.ap_101(at.match(preds, gts, 0.5, 2), 2) == pytest.approx(0.5, abs=0.01)
    perfect = [{"tile": "t", "cls": 2, "conf": 0.9, "box": g} for _, g in gts["t"]]
    assert at.ap_101(at.match(perfect, gts, 0.5, 2), 2) == pytest.approx(1.0)
    assert at.ap_101([], 2) == 0.0


def test_metrics_count_tp_fp_fn_and_ignore_low_confidence_at_the_operating_point():
    gts = {"a": [(2, [0, 0, 100, 100])], "b": []}
    preds = [{"tile": "a", "cls": 2, "conf": 0.9, "box": [0, 0, 100, 100]},
             {"tile": "b", "cls": 2, "conf": 0.5, "box": [0, 0, 50, 50]},
             {"tile": "b", "cls": 1, "conf": 0.1, "box": [0, 0, 50, 50]}]            # below 0.25: not counted at the operating point
    m = at.metrics(preds, gts, NAMES, n_tiles=2, n_frames=1)
    o, e = m["overall"], m["erosion"]
    assert (o["tp"], o["fp"], o["fn"]) == (1, 1, 0) and o["precision"] == 0.5 and o["recall"] == 1.0
    assert o["fppi_per_tile"] == 0.5 and o["false_positives_by_class"]["damage"] == 0 and e["fp"] == 1
    assert o["mean_confidence"] == pytest.approx(0.7) and o["map_classes"] == ["erosion"]


def _m(p, r, f1, ap50, m50, m95, fp, n_gt=100):
    return {"overall": {"precision": p, "recall": r, "map50": m50, "map50_95": m95, "fp": fp, "n_gt": n_gt},
            "erosion": {"f1": f1, "ap50": ap50}}


def test_verdict_needs_every_condition_and_never_uses_confidence():
    a = _m(0.5, 0.5, 0.5, 0.5, 0.5, 0.3, 20)
    assert at.verdict(a, _m(0.6, 0.5, 0.6, 0.6, 0.6, 0.35, 21))["result"] == "GAN_BENEFIT_INDICATED"
    assert at.verdict(a, _m(0.6, 0.5, 0.6, 0.6, 0.6, 0.35, 23))["result"] == "NO_CLEAR_GAN_BENEFIT"     # +3 FP
    assert at.verdict(a, _m(0.6, 0.5, 0.6, 0.6, 0.6, 0.35, 22.5))["fp_materially_worse"] is True        # +12.5%
    assert at.verdict(a, _m(0.6, 0.48, 0.6, 0.6, 0.6, 0.35, 20))["result"] == "NO_CLEAR_GAN_BENEFIT"    # recall drop > 1 TP
    assert at.verdict(a, _m(0.5, 0.5, 0.6, 0.6, 0.6, 0.35, 20))["result"] == "NO_CLEAR_GAN_BENEFIT"     # precision not up
    z = _m(0.5, 0.5, 0.5, 0.5, 0.5, 0.3, 0)
    assert at.verdict(z, _m(0.6, 0.5, 0.6, 0.6, 0.6, 0.35, 1))["fp_materially_worse"] is True           # 0 -> 1
    assert at.verdict(a, a)["mean_confidence_used"] is False and at.verdict(a, a)["result"] == "NO_CLEAR_GAN_BENEFIT"


def test_one_parameter_dict_for_both_arms_with_augmentation_off():
    params = {"training_common": {"imgsz": 1024, "epochs": 30, "batch": 4, "device": "cpu", "workers": 0, "optimizer": "AdamW", "lr0": 0.0005,
                                  "lrf": 0.1, "momentum": 0.937, "weight_decay": 0.0005, "warmup_epochs": 1.0, "cos_lr": False,
                                  "freeze_backbone_layers": 10, "patience": 0, "amp": False, "val": False, "seed": 0, "deterministic": True},
              "online_augmentation": {"params": {"mosaic": 0.0, "fliplr": 0.0, "hsv_v": 0.0}}}
    kw = at.train_kwargs(params)
    assert kw["freeze"] == 10 and kw["seed"] == 0 and kw["optimizer"] == "AdamW" and kw["lr0"] == 0.0005 and kw["imgsz"] == 1024
    assert all(kw[k] == 0.0 for k in ("mosaic", "fliplr", "hsv_v", "bgr", "cutmix")) and "data" not in kw


def test_report_and_chart_render_with_labels_and_limitations(tmp_path):
    import json, os
    from gan.poc import ab_report as rp
    gts = {"a": [(2, [0, 0, 100, 100])], "b": [(2, [0, 0, 80, 80])]}
    pa = [{"tile": "a", "cls": 2, "conf": 0.9, "box": [0, 0, 100, 100]}, {"tile": "b", "cls": 1, "conf": 0.6, "box": [0, 0, 50, 50]}]
    pb = pa + [{"tile": "b", "cls": 2, "conf": 0.7, "box": [0, 0, 80, 80]}]
    A, B = at.metrics(pa, gts, NAMES, 2, 1), at.metrics(pb, gts, NAMES, 2, 1)
    res = {"A": A, "B": B, "verdict": at.verdict(A, B)}
    for d in ("eval", "model_A", "model_B"):
        os.makedirs(tmp_path / d)
    (tmp_path / "eval" / "ab_comparison.json").write_text(json.dumps(res))
    rr = {"training_images": 137, "wall_clock_s": 3600.0, "checkpoint_sha256": "a" * 64, "dataset_sha256": "b" * 64, "train_kwargs_sha256": "c" * 64,
          "final_losses": {"train/box_loss": 1.0, "train/cls_loss": 1.0, "train/dfl_loss": 1.0}, "losses_finite": True}
    (tmp_path / "model_A" / "run_record.json").write_text(json.dumps(rr))
    (tmp_path / "model_B" / "run_record.json").write_text(json.dumps(dict(rr, training_images=144)))
    (tmp_path / "params_runtime_adjustment.json").write_text(json.dumps({"label": "POC_RUNTIME_ADJUSTMENT", "changed": {"training_common.epochs": {"from": 30, "to": 20}}, "reason": "r"}))
    (tmp_path / "phase2_datasets.json").write_text(json.dumps({"counts": {"evaluation_tiles": 2}}))
    out = rp.write(str(tmp_path))
    md = open(out["report"], encoding="utf-8").read()
    assert "POC DEMO - REAL ONLY vs REAL + GAN" in md and "NOT PRODUCTION VALIDATED" in md and "20 epochs" in md
    assert "| Erosion AP50 |" in md and "| False positives |" in md and os.path.getsize(out["chart"]) > 10000
    assert out["verdict"] == res["verdict"]["result"]
