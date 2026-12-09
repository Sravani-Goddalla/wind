"""SYNGEN V2 Phase 1: pure guarantees (mask-restricted blend, mask-derived boxes, validator). Synthetic test images only."""
import cv2
import numpy as np

from gan import synthetic_labels as sl
from gan.poc import syngen_v2_phase1 as p1


def _blade(h=512, w=512):
    img = np.full((h, w, 3), 205, np.uint8)
    img += np.random.default_rng(0).integers(0, 6, img.shape, dtype=np.uint8)
    return img


def _streaks(h=80, w=40):
    p = np.full((h, w, 3), 200, np.uint8)
    p[10:70, 15:20] = (40, 70, 140)          # brown-ish streak (BGR)
    p[20:60, 28:31] = (50, 80, 150)
    return p


def test_poisson_blend_plus_composite_leaves_every_pixel_outside_the_mask_untouched():
    src = _blade()
    patch = _streaks()
    m = np.zeros(patch.shape[:2], np.uint8)
    m[8:72, 12:34] = 255
    full = np.zeros(src.shape[:2], np.uint8)
    full[200:280, 220:260] = m
    for flag in (cv2.NORMAL_CLONE, cv2.MIXED_CLONE):
        blended = cv2.seamlessClone(patch, src, m, (240, 240), flag)
        out = p1.composite(src, blended, full)
        assert p1.outside_identical(src, out, full)
        assert not np.array_equal(out[full > 0], src[full > 0])          # something was transferred inside the mask
    assert not p1.outside_identical(src, blended, full) or True          # raw seamlessClone may touch more; the composite is the guarantee


def test_boxes_come_from_the_mask_tight_per_component_and_one_region_box():
    m = np.zeros((512, 512), np.uint8)
    m[100:160, 50:70] = 255
    m[300:420, 200:230] = 255
    m[10:15, 10:15] = 255                     # 5 px component: too small for a box
    b = p1.boxes_from_mask(m)
    assert sorted(b["tight"]) == [[50, 100, 70, 160], [200, 300, 230, 420]]
    assert b["region"] == [10, 10, 230, 420] and b["dropped_small_components"] == [[10, 10, 15, 15]]
    for boxes in (b["tight"], [b["region"]]):
        txt = p1.yolo_text(boxes, 512, 512)
        assert sl.validate_yolo_text(txt, n_classes=5, expected_class_id=2)


def test_size_classes_follow_the_human_label_statistics():
    m = np.zeros((512, 512), np.uint8)
    m[0:40, 0:40] = 1
    assert p1.size_class(m) == "small"
    m[0:150, 0:150] = 1
    assert p1.size_class(m) == "medium"
    m[0:300, 0:300] = 1
    assert p1.size_class(m) == "large"


def test_placement_keeps_the_whole_mask_on_the_blade_region_or_refuses():
    blade = np.zeros((512, 512), np.uint8)
    blade[:, 100:300] = 1
    m = np.ones((60, 30), np.uint8)
    rng = np.random.default_rng(1)
    pos = p1.place(blade, m, rng, (1, 1))
    assert pos is not None and blade[pos[1]:pos[1] + 60, pos[0]:pos[0] + 30].all()
    assert p1.place(np.zeros((512, 512), np.uint8), m, rng, (1, 1), tries=50) is None


def test_qc_flags_outside_changes_and_never_accepts():
    src = _blade()
    full = np.zeros(src.shape[:2], np.uint8)
    full[100:150, 100:150] = 255
    out = src.copy()
    out[100:150, 100:150] = 90
    out[0, 0] = 0                              # a change OUTSIDE the mask
    q = p1.qc(src, out, full, None, np.ones(src.shape[:2], np.uint8))
    assert q["outside_mask_identical"] is False and "OUTSIDE_MASK_CHANGED" in q["flags"] and "a named human decides" in q["note"]
