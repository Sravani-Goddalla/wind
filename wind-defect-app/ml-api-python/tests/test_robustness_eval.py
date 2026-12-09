"""US-GAN-07 robustness evaluation: FPPI (headline), false-positive share, low-quality subset, before/after comparison.
FAKE predictions only; no model is run. Hold-out images are only read."""
import json
import os

import numpy as np
import pytest

from conftest import NAMES, sha_file, write_holdout_manifest, write_png
from gan import cli
from gan import synthetic_registry as sr
from gan import yolo_eval as ye
from test_yolo_eval import _fixture_images, gt, pr

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAR = [0.6, 0.6, 0.7, 0.7]


def test_fppi_and_false_positive_share_arithmetic():
    m = ye.compute_metrics(_fixture_images(), NAMES)
    assert m["overall"]["fppi"] == pytest.approx(3 / 2) and m["overall"]["false_positive_share"] == pytest.approx(3 / 6)
    c = m["per_class"]
    assert c["crack"]["fppi"] == pytest.approx(1.0) and c["crack"]["false_positive_share"] == pytest.approx(0.5)
    assert c["damage"]["fppi"] == pytest.approx(0.5) and c["damage"]["false_positive_share"] == 1.0
    assert c["erosion"]["fppi"] == 0.0 and c["shoe mark"]["false_positive_share"] is None


def test_robustness_report_puts_fppi_first():
    rep = ye.robustness_report(ye.compute_metrics(_fixture_images(), NAMES))
    assert [s["section"] for s in rep] == ["fppi", "false_positive_share", "false_positives_by_class"]
    assert rep[0]["overall"] == pytest.approx(1.5) and rep[0]["per_class"]["crack"] == pytest.approx(1.0)


def test_low_quality_subset_uses_only_flagged_frames(gan_env):
    imgs = _fixture_images()
    imgs[0]["quality_flags"], imgs[1]["quality_flags"] = ["blurry"], []
    s = ye.low_quality_subset(imgs, gan_env.cfg, NAMES, 0.5, poc=True)
    assert s["status"] == "READY" and s["low_quality_image_ids"] == ["a"] and s["metrics"]["images"] == 1
    assert s["metrics"]["overall"]["fppi"] == pytest.approx(1.0) and s["headline_metric"] == "fppi"
    for im in imgs:
        im["quality_flags"] = []
    s = ye.low_quality_subset(imgs, gan_env.cfg, NAMES, 0.5, poc=True)
    assert s["status"] == "BLOCKED" and s["reasons"] == ["NO_LOW_QUALITY_POC_FRAMES"]


def _holdout(env, tmp_path):
    """2 low-quality (64 px, low resolution) and 1 good-quality hold-out frame, each with one erosion box (TEST FIXTURE)."""
    root = tmp_path / "holdout_pool"
    root.mkdir()
    items = []
    for name, size in (("lq0.png", 64), ("lq1.png", 64), ("ok0.png", 700)):
        write_png(str(root / name), np.random.default_rng(len(items)).integers(40, 220, (size, size, 3), dtype=np.uint8))
        (root / name.replace(".png", ".txt")).write_text("2 0.2 0.2 0.2 0.2\n")
        items.append((name, sha_file(str(root / name))))
    write_holdout_manifest(env.cfg, str(root), items)
    return root


def _eval(env, tmp_path, fp_per_image, version):
    reg = sr.build_registry(synthetic_root=env.root, poc_root=str(tmp_path / "nopoc"))
    return ye.evaluate(ye.PRODUCTION, env.cfg, NAMES, registry=reg, model_version=version,
                       predictor=lambda p: [pr(2, 0.9, [0.1, 0.1, 0.3, 0.3])] + [pr(0, 0.5, FAR)] * 0 +
                       [pr(0, 0.5 + 0.01 * i, [0.6 + 0.01 * i, 0.6, 0.7 + 0.01 * i, 0.7]) for i in range(fp_per_image)])


def test_production_low_quality_subset_and_before_after(gan_env, tmp_path):
    root = _holdout(gan_env, tmp_path)
    before_hashes = {f: sha_file(str(root / f)) for f in os.listdir(root)}
    before = _eval(gan_env, tmp_path, 3, "baseline")
    after = _eval(gan_env, tmp_path, 1, "candidate")
    lq = before["low_quality_subset"]
    assert lq["status"] == "READY" and lq["low_quality_image_ids"] == ["lq0.png", "lq1.png"]
    assert lq["metrics"]["overall"]["fppi"] == pytest.approx(3.0) and lq["robustness_report"][0]["section"] == "fppi"
    c = ye.compare_before_after(ye.PRODUCTION, before, after)
    assert c["status"] == "COMPLETED" and c["poc_demo_comparison"] is None and c["headline_metric"] == "fppi_on_low_quality_frames"
    pc = c["production_comparison"]
    assert pc["before"]["fppi"] == pytest.approx(3.0) and pc["after"]["fppi"] == pytest.approx(1.0)
    assert pc["delta_after_minus_before"]["fppi"] == pytest.approx(-2.0) and pc["low_quality_frames"] == 2
    assert pc["delta_after_minus_before"]["per_class_fppi"]["crack"] == pytest.approx(-2.0)
    assert {f: sha_file(str(root / f)) for f in os.listdir(root)} == before_hashes  # hold-out never modified or augmented


def test_production_comparison_blocks_without_a_real_holdout(gan_env, tmp_path):
    blocked = ye.evaluate(ye.PRODUCTION, gan_env.cfg, NAMES, predictor=lambda p: [])
    c = ye.compare_before_after(ye.PRODUCTION, blocked, blocked)
    assert c["status"] == "BLOCKED" and "HOLDOUT_NOT_AVAILABLE" in c["reasons"] and c["production_comparison"] is None
    c = ye.compare_before_after(ye.PRODUCTION, None, None)
    assert c["status"] == "BLOCKED" and c["reasons"][0] == "HOLDOUT_NOT_AVAILABLE"


def test_production_comparison_rejects_mismatches_and_poc_results(gan_env, tmp_path):
    _holdout(gan_env, tmp_path)
    a, b = _eval(gan_env, tmp_path, 2, "a"), _eval(gan_env, tmp_path, 1, "b")
    assert "HOLDOUT_MISMATCH" in ye.compare_before_after(ye.PRODUCTION, a, dict(b, holdout_manifest_sha256="0" * 64))["reasons"]
    b2 = json.loads(json.dumps(b))
    b2["low_quality_subset"]["low_quality_ids_sha256"] = "f" * 64
    assert ye.compare_before_after(ye.PRODUCTION, a, b2)["reasons"] == ["LOW_QUALITY_SUBSET_MISMATCH"]
    poc = ye.evaluate(ye.POC_DEMO, gan_env.cfg, NAMES, poc_images=_fixture_images())
    assert "NOT_A_PRODUCTION_RESULT" in ye.compare_before_after(ye.PRODUCTION, a, poc)["reasons"]
    no_lq = json.loads(json.dumps(a))
    no_lq["low_quality_subset"] = {"status": "BLOCKED", "reasons": ["NO_LOW_QUALITY_HOLDOUT_FRAMES"]}
    assert ye.compare_before_after(ye.PRODUCTION, no_lq, b)["reasons"] == ["NO_LOW_QUALITY_HOLDOUT_FRAMES"]


def test_poc_demo_comparison_is_labelled_and_separate(gan_env):
    def run(n_fp):
        imgs = [{"image_id": "a", "gts": [gt(2)], "preds": [pr(2, 0.9)] + [pr(0, 0.4, FAR)] * 0 +
                 [pr(0, 0.4 + 0.01 * i, [0.6 + 0.01 * i, 0.6, 0.7 + 0.01 * i, 0.7]) for i in range(n_fp)], "quality_flags": ["blurry"]},
                {"image_id": "b", "gts": [gt(2)], "preds": [pr(2, 0.9)], "quality_flags": []}]
        return ye.evaluate(ye.POC_DEMO, gan_env.cfg, NAMES, poc_images=imgs)
    c = ye.compare_before_after(ye.POC_DEMO, run(2), run(0))
    assert c["status"] == "POC_DEMO_ONLY" and c["metrics_label"] == "POC_DEMO_METRICS_NOT_PRODUCTION"
    assert c["production_comparison"] is None and c["poc_demo_comparison"]["label"] == "POC_DEMO_METRICS_NOT_PRODUCTION"
    assert c["poc_demo_comparison"]["delta_after_minus_before"]["fppi"] == pytest.approx(-2.0)
    assert ye.compare_before_after(ye.POC_DEMO, run(1), {"mode": "PRODUCTION", "status": "COMPLETED"})["reasons"] == ["NOT_A_POC_DEMO_RESULT"]


def test_cli_evaluate_compare(gan_env, tmp_path, capsys):
    real_cfg = os.path.join(HERE, "gan_curation_config.json")
    assert cli.main(["--config", real_cfg, "evaluate-compare"]) == 2
    assert json.loads(capsys.readouterr().out)["reasons"][0] == "HOLDOUT_NOT_AVAILABLE"
    imgs = _fixture_images()
    imgs[0]["quality_flags"] = ["blurry"]
    r = ye.evaluate(ye.POC_DEMO, gan_env.cfg, NAMES, poc_images=imgs)
    p = tmp_path / "r.json"
    p.write_text(json.dumps(r))
    assert cli.main(["--config", real_cfg, "evaluate-compare", "--mode", "POC_DEMO", "--baseline", str(p), "--candidate", str(p)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["metrics_label"] == "POC_DEMO_METRICS_NOT_PRODUCTION" and out["production_comparison"] is None
