import json
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import build_holdout as bh  # noqa: E402
import gan_curation as gc  # noqa: E402


def cfg_for(tmp_path, **over):
    cfg = gc.load_config(None, over)
    cfg["class_resolution"]["dataset_search_roots"] = []
    cfg["class_resolution"]["checkpoint"] = str(tmp_path / "m.pt")
    return cfg


def verdicts(tmp_path, cls="rust", frame="frame1.png", verdict="real"):
    p = tmp_path / "v.json"
    p.write_text(json.dumps([{"frame_path": str(tmp_path / "real" / frame), "class": cls,
                              "bbox_xyxy": [10, 20, 110, 70], "img_w": 200, "img_h": 100, "verdict": verdict},
                             {"frame_path": str(tmp_path / "real" / "f2.png"), "class": "crack",
                              "bbox_xyxy": [0, 0, 10, 10], "img_w": 200, "img_h": 100, "verdict": "false"}]))
    return str(p)


def write_yaml(tmp_path, names):
    y = tmp_path / "data.yaml"
    y.write_text("names:\n" + "".join(f"  {i}: {n}\n" for i, n in enumerate(names)))
    return str(y)


def test_no_hardcoded_defect_classes_in_source():
    src = open(os.path.join(os.path.dirname(bh.__file__), "build_holdout.py"), encoding="utf-8").read()
    assert "shoe mark" not in src and not re.search(r"CLASSES\s*=", src)


def test_class_ids_come_from_resolved_yaml(tmp_path):
    y = write_yaml(tmp_path, ["crack", "dent", "rust"])
    root, m = bh.build(verdicts(tmp_path), cfg=cfg_for(tmp_path, data_yaml=y), out_parent=str(tmp_path))
    assert m["classes"] == ["crack", "dent", "rust"] and m["class_source"]["authoritative"] is True
    label = open(os.path.join(root, "labels", "frame1.txt")).read().split()
    assert label[0] == "2"  # 'rust' index in the yaml, not a hardcoded table
    assert m["locked"] and m["synthetic_allowed"] is False


def test_nonauthoritative_checkpoint_classes_are_refused_by_default(tmp_path):
    loader = lambda p: {0: "crack", 1: "rust"}  # noqa: E731
    with pytest.raises(SystemExit) as e:
        bh.build(verdicts(tmp_path), cfg=cfg_for(tmp_path), out_parent=str(tmp_path), checkpoint_loader=loader)
    assert "not authoritative" in str(e.value)
    root, m = bh.build(verdicts(tmp_path), allow_nonauthoritative=True, cfg=cfg_for(tmp_path),
                       out_parent=str(tmp_path), checkpoint_loader=loader)
    assert m["class_source"]["type"] == "model_checkpoint"


def test_unknown_class_in_verdicts_fails_clearly(tmp_path):
    y = write_yaml(tmp_path, ["crack"])
    with pytest.raises(SystemExit) as e:
        bh.build(verdicts(tmp_path, cls="rust"), cfg=cfg_for(tmp_path, data_yaml=y), out_parent=str(tmp_path))
    assert "not in the resolved class names" in str(e.value)


def test_synthetic_frames_cannot_enter_holdout(tmp_path):
    y = write_yaml(tmp_path, ["crack", "rust"])
    with pytest.raises(gc.HoldoutViolation):
        bh.build(verdicts(tmp_path, frame="syn_0001.png"), cfg=cfg_for(tmp_path, data_yaml=y),
                 out_parent=str(tmp_path))
