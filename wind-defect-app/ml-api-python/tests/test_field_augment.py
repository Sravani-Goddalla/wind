"""US-GAN-07 field augmentation: transforms, determinism, box transforms, provenance and US-GAN-06 integration.
FAKE trainer only (no YOLO training). Throw-away folders; TEST_ONLY augmentation values."""
import copy
import json
import os

import cv2
import numpy as np
import pytest

import gan_curation as gc
from conftest import NAMES, sha_file, write_holdout_manifest, write_png
from gan import field_augment as fa
from gan import synthetic_labels as sl
from gan import yolo_retrain as yr
from test_yolo_retrain import FakeTrainer, world  # noqa: F401

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALWAYS = {"label": "TEST_ONLY", "enabled": True, "seed": 7, "copies_per_image": 1, "apply_to_roles": ["train"],
          "motion_blur": {"probability": 1.0, "kernel_size_px": [5, 13], "angle_deg": [0, 180]},
          "glare": {"probability": 1.0, "radius_frac": [0.10, 0.30], "strength": [40, 110]},
          "perspective": {"probability": 1.0, "max_corner_shift_frac": 0.08, "min_box_visibility": 0.5, "border_mode": "reflect"}}


def noise(h=200, w=240, seed=1):
    return np.random.default_rng(seed).integers(0, 255, (h, w, 3), dtype=np.uint8)


# ------------------------------------------------------------------ configuration
def test_poc_config_is_labelled_and_production_is_not_configured():
    c = fa.validate_config(fa.POC_DEMO_CONFIG)
    assert c["label"] == "POC_DEMO_NOT_PRODUCTION" and c["seed"] == 42 and c["copies_per_image"] == 1
    assert c["motion_blur"] == {"probability": 0.35, "kernel_size_px": [5, 13], "angle_deg": [0, 180]}
    assert c["glare"] == {"probability": 0.35, "radius_frac": [0.10, 0.30], "strength": [40, 110]}
    assert c["perspective"]["max_corner_shift_frac"] == 0.08 and c["perspective"]["min_box_visibility"] == 0.5
    d = gc.load_config(None, {})["retrain"]["field_augmentation"]
    assert d["label"] == "NOT_CONFIGURED" and d["enabled"] is False and d["motion_blur"]["probability"] is None
    assert fa.validate_config(d) == {"enabled": False, "label": "NOT_CONFIGURED"}


def test_enabled_without_values_is_not_configured():
    d = dict(gc.load_config(None, {})["retrain"]["field_augmentation"], enabled=True)
    with pytest.raises(fa.AugmentationError) as e:
        fa.validate_config(d)
    assert e.value.reasons[0] == "AUGMENTATION_NOT_CONFIGURED" and len(e.value.reasons) > 5


@pytest.mark.parametrize("roles", [["train", "val"], ["val"], ["holdout"], []])
def test_only_training_role_can_be_augmented(roles):
    with pytest.raises(fa.AugmentationError, match="apply_to_roles"):
        fa.validate_config(dict(ALWAYS, apply_to_roles=roles))


# ------------------------------------------------------------------ determinism
def test_seed_and_params_are_deterministic_and_order_independent():
    a = fa.copy_seed(42, "a" * 64, 0)
    assert a == fa.copy_seed(42, "a" * 64, 0) and a != fa.copy_seed(42, "a" * 64, 1) and a != fa.copy_seed(42, "b" * 64, 0)
    conf = fa.validate_config(ALWAYS)
    assert fa.sample_params(conf, a, 240, 200) == fa.sample_params(conf, a, 240, 200)
    assert [s["transform"] for s in fa.sample_params(conf, a, 240, 200)] == ["perspective", "motion_blur", "glare"]
    img = noise()
    steps = fa.sample_params(conf, a, 240, 200)
    o1, b1, _ = fa.apply_params(img, [(2, 0.5, 0.5, 0.3, 0.3)], steps)
    o2, b2, _ = fa.apply_params(img, [(2, 0.5, 0.5, 0.3, 0.3)], json.loads(json.dumps(steps)))  # replay from the log
    assert np.array_equal(o1, o2) and b1 == b2


def test_poc_probabilities_fire_at_roughly_the_configured_rate():
    conf = fa.validate_config(fa.POC_DEMO_CONFIG)
    fired = {t: 0 for t in fa.TRANSFORM_ORDER}
    for i in range(600):
        for s in fa.sample_params(conf, fa.copy_seed(42, f"{i:064x}", 0), 512, 512):
            fired[s["transform"]] += 1
    assert all(0.28 < v / 600 < 0.42 for v in fired.values()), fired


# ------------------------------------------------------------------ transforms
def test_motion_blur_reduces_sharpness():
    img = noise(700, 700)
    out = fa.motion_blur(img, 9, 30.0)
    q = {"analysis_width": 700}
    assert gc.compute_quality(out, 700)["blur_score"] < 0.5 * gc.compute_quality(img, 700)["blur_score"]
    assert out.shape == img.shape and abs(float(out.mean()) - float(img.mean())) < 3


def test_glare_brightens_around_its_centre_only():
    img = np.full((200, 200, 3), 100, np.uint8)
    out = fa.glare(img, [0.25, 0.25], radius_px=30, strength=80)
    assert int(out[50, 50, 0]) == 180 and int(out[190, 190, 0]) == 100
    _, boxes, dropped = fa.apply_params(img, [(1, 0.5, 0.5, 0.2, 0.2)],
                                        [{"transform": "glare", "center_xy_frac": [0.5, 0.5], "radius_px": 30, "strength": 80}])
    assert boxes == [(1, 0.5, 0.5, 0.2, 0.2)] and dropped == []  # optics never move boxes


def test_perspective_identity_and_known_shift():
    img = noise()
    box = [(2, 0.5, 0.5, 0.2, 0.3)]
    zero = [{"transform": "perspective", "corner_shifts_frac": [[0, 0]] * 4, "min_box_visibility": 0.5, "border_mode": "reflect"}]
    out, b, d = fa.apply_params(img, box, zero)
    assert np.abs(out.astype(int) - img.astype(int)).max() <= 1 and d == []
    assert all(abs(x - y) < 1e-6 for x, y in zip(b[0][1:], box[0][1:]))
    shift = [{"transform": "perspective", "corner_shifts_frac": [[0.05, 0]] * 4, "min_box_visibility": 0.5, "border_mode": "reflect"}]
    _, b, d = fa.apply_params(img, box, shift)  # a pure horizontal translation by 5% of the width
    assert b[0][1] == pytest.approx(0.55, abs=1e-5) and b[0][2] == pytest.approx(0.5, abs=1e-5) and b[0][3] == pytest.approx(0.2, abs=1e-5)


def test_perspective_drops_boxes_that_leave_the_view_and_records_them():
    img = noise()
    edge = [(0, 0.97, 0.5, 0.1, 0.1), (1, 0.5, 0.5, 0.2, 0.2)]
    shift = [{"transform": "perspective", "corner_shifts_frac": [[0.06, 0]] * 4, "min_box_visibility": 0.5, "border_mode": "reflect"}]
    _, kept, dropped = fa.apply_params(img, edge, shift)
    assert [k[0] for k in kept] == [1] and dropped[0]["box_index"] == 0 and dropped[0]["class_id"] == 0
    assert dropped[0]["reason"] == "below_min_box_visibility" and dropped[0]["visibility"] < 0.5
    sl.validate_yolo_text(fa.yolo_text(kept), n_classes=5)


def test_random_perspective_labels_always_pass_us_gan_03_validation():
    conf = fa.validate_config(ALWAYS)
    for i in range(60):
        rng = np.random.default_rng(i)
        boxes = [(int(rng.integers(0, 5)), float(rng.uniform(0.15, 0.85)), float(rng.uniform(0.15, 0.85)),
                  float(rng.uniform(0.05, 0.25)), float(rng.uniform(0.05, 0.25))) for _ in range(3)]
        _, kept, _ = fa.apply_params(noise(seed=i), boxes, fa.sample_params(conf, fa.copy_seed(1, f"{i:064x}", 0), 240, 200))
        if kept:
            sl.validate_yolo_text(fa.yolo_text(kept), n_classes=5)


# ------------------------------------------------------------------ one copy
def _src(tmp_path, label="2 0.5 0.5 0.3 0.3\n"):
    ip, lp = tmp_path / "src.png", tmp_path / "src.txt"
    write_png(str(ip), noise())
    lp.write_text(label)
    return str(ip), str(lp)


def test_augment_copy_is_exact_reproducible_and_leaves_the_source_alone(tmp_path):
    ip, lp = _src(tmp_path)
    conf = fa.validate_config(ALWAYS)
    kw = dict(source_id="s", source_kind="real", source_sha256=sha_file(ip), label_sha256=sha_file(lp), role="train",
              copy_index=0, n_classes=5)
    r1 = fa.augment_copy(ip, lp, str(tmp_path / "o1" / "a.png"), str(tmp_path / "o1" / "a.txt"), conf, **kw)
    r2 = fa.augment_copy(ip, lp, str(tmp_path / "o2" / "a.png"), str(tmp_path / "o2" / "a.txt"), conf, **kw)
    assert r1["status"] == "WRITTEN" and r1["output_image_sha256"] == r2["output_image_sha256"] == sha_file(str(tmp_path / "o1" / "a.png"))
    assert [s["transform"] for s in r1["transforms"]] == ["perspective", "motion_blur", "glare"]
    assert set(r1["transforms"][2]) == {"transform", "center_xy_frac", "radius_frac", "radius_px", "strength"}
    assert r1["seed"] == fa.copy_seed(7, sha_file(ip), 0) and sha_file(ip) == kw["source_sha256"]
    sl.validate_yolo_text(open(tmp_path / "o1" / "a.txt").read(), n_classes=5)
    with pytest.raises(fa.AugmentationError, match="only training copies"):
        fa.augment_copy(ip, lp, str(tmp_path / "v.png"), str(tmp_path / "v.txt"), conf, **dict(kw, role="val"))
    with pytest.raises(fa.AugmentationError, match="changed"):
        fa.augment_copy(ip, lp, str(tmp_path / "x.png"), str(tmp_path / "x.txt"), conf, **dict(kw, source_sha256="0" * 64))


def test_source_without_boxes_is_skipped_never_an_empty_label(tmp_path):
    ip, lp = _src(tmp_path, label="")
    r = fa.augment_copy(ip, lp, str(tmp_path / "o.png"), str(tmp_path / "o.txt"), fa.validate_config(ALWAYS),
                        source_id="c", source_kind="real", source_sha256=sha_file(ip), label_sha256=sha_file(lp),
                        role="train", copy_index=0, n_classes=5)
    assert r["status"] == "SKIPPED_SOURCE_HAS_NO_BOXES" and not os.path.exists(tmp_path / "o.txt")


# ------------------------------------------------------------------ US-GAN-06 integration
def _enable(env, conf=ALWAYS):
    env.cfg["retrain"]["field_augmentation"] = copy.deepcopy(conf)


def test_training_copies_only_are_augmented_and_fully_logged(world):
    env, m, bdir, w = world
    v_off = yr.plan_dataset(env.cfg)["dataset_version"]
    _enable(env)
    plan = yr.plan_dataset(env.cfg)
    assert plan["status"] == "READY" and plan["augmentation"]["enabled"] and plan["dataset_version"] != v_off
    sources = {it["id"]: sha_file(it["image"]) for it in plan["items"]}
    t = FakeTrainer()
    rec = yr.run_training(env.cfg, plan, t, run_id="yr_aug_1")
    ds = os.path.join(os.path.dirname(rec["path"]), "dataset")
    train_aug = [f for f in os.listdir(os.path.join(ds, "images", "train")) if f.startswith("aug")]
    n_train = sum(1 for it in plan["items"] if it["role"] == "train")
    assert len(train_aug) == n_train and not [f for f in os.listdir(os.path.join(ds, "images", "val")) if f.startswith("aug")]
    lines = [json.loads(l) for l in open(os.path.join(ds, "augmentation_log.jsonl"))]
    assert len(lines) == n_train and all(l["role"] == "train" and l["status"] == "WRITTEN" for l in lines)
    for l in lines:  # every copy is reproducible from its log line alone
        it = next(i for i in plan["items"] if i["id"] == l["source_id"])
        img = cv2.imread(it["image"])
        out, kept, _ = fa.apply_params(img, fa.read_boxes(open(it["label"]).read()), l["transforms"])
        ok, buf = cv2.imencode(".png", out)
        assert __import__("hashlib").sha256(buf.tobytes()).hexdigest() == l["output_image_sha256"]
        sl.validate_yolo_text(open(os.path.join(ds, "labels", "train", l["output_label"])).read(), n_classes=5)
    a = json.load(open(rec["path"]))["augmentation"]
    off = a["offline_field_augmentation"]
    assert off["enabled"] and off["config_sha256"] == plan["augmentation"]["config_sha256"] and off["copies_written"] == n_train
    assert off["log_sha256"] == sha_file(os.path.join(ds, "augmentation_log.jsonl")) and off["sources_unchanged"] is True
    assert a["applied_to_roles"] == ["train"] and a["validation_augmented"] is False and a["holdout_augmented"] is False
    assert a["online_augmentation"]["policy"] == "DISABLED_EXPLICITLY"
    assert all(t.calls[0][2][k] == 0.0 for k in yr.ONLINE_AUGMENTATION_KEYS)  # passed to the trainer explicitly
    assert sources == {it["id"]: sha_file(it["image"]) for it in plan["items"]}


def test_holdout_source_is_rejected_before_any_augmentation(world, tmp_path):
    env, m, bdir, w = world
    _enable(env)
    plan = yr.plan_dataset(env.cfg)
    victim = next(it for it in plan["items"] if it["role"] == "train")
    write_holdout_manifest(env.cfg, os.path.dirname(victim["image"]), [(os.path.basename(victim["image"]), victim["image_sha256"])])
    out = tmp_path / "run"
    with pytest.raises(yr.RetrainError, match="HOLDOUT_SOURCE_REJECTED"):
        yr.build_dataset(env.cfg, plan, str(out))
    assert not os.path.exists(out / "dataset" / "augmentation_log.jsonl")
    assert not [f for f in os.listdir(out / "dataset" / "images" / "train") if f.startswith("aug")]


def test_poc_settings_never_enter_production(world):
    env, m, bdir, w = world
    _enable(env, fa.POC_DEMO_CONFIG)
    p = yr.plan_dataset(env.cfg)
    assert p["status"] == "BLOCKED" and "POC_AUGMENTATION_IN_PRODUCTION" in p["reasons"]
    env.cfg["retrain"]["field_augmentation"] = dict(fa.PRODUCTION_DEFAULT, enabled=True)
    assert "AUGMENTATION_NOT_CONFIGURED" in yr.plan_dataset(env.cfg)["reasons"]


def test_poc_demo_plan_uses_the_labelled_poc_settings(world, tmp_path):
    env, m, bdir, w = world
    good = {"id": "p1", "kind": "real", "image": str(tmp_path / "p1.png"), "image_sha256": "a" * 64, "label": "x",
            "label_sha256": "b" * 64, "instances": {2: 1}, "label_status": "POC_PSEUDO_LABEL_NOT_GROUND_TRUTH",
            "provenance": {"source": "s", "created_by": "c", "created_at": "t", "reason": "r"}}
    p = yr.plan_dataset(env.cfg, yr.POC_DEMO, poc_items=[good, dict(good, id="p2", image_sha256="c" * 64)])
    assert p["augmentation"]["label"] == "POC_DEMO_NOT_PRODUCTION" and p["augmentation"]["enabled"] is True
    prod = yr.plan_dataset(env.cfg)
    assert prod["augmentation"]["enabled"] is False and prod["augmentation"]["label"] == "NOT_CONFIGURED"


def test_online_augmentation_must_be_explicit_and_not_duplicated(world):
    env, m, bdir, w = world
    env.cfg["retrain"]["online_augmentation"] = {"params": {"mosaic": 1.0}}
    assert "ONLINE_AUGMENTATION_INVALID" in yr.plan_dataset(env.cfg)["reasons"]
    env.cfg["retrain"]["online_augmentation"] = {"params": dict(yr.ONLINE_AUGMENTATION_DISABLED)}
    env.cfg["retrain"]["hyperparameters"] = dict(env.cfg["retrain"]["hyperparameters"], mosaic=1.0)
    assert "ONLINE_AUGMENTATION_INVALID" in yr.plan_dataset(env.cfg)["reasons"]


def test_real_repository_production_augmentation_is_not_configured():
    cfg = gc.load_config(os.path.join(HERE, "gan_curation_config.json"))
    p = yr.plan_dataset(cfg)
    assert p["augmentation"]["enabled"] is False and p["augmentation"]["label"] == "NOT_CONFIGURED"
    assert p["online_augmentation"]["policy"] == "DISABLED_EXPLICITLY"
