import json
import os
import stat
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import annotation_review as ar  # noqa: E402
import gan_curation as gc  # noqa: E402

NAMES = ["crack", "damage", "erosion"]
LOADER = lambda p: dict(enumerate(NAMES))  # noqa: E731


class FakeEngine:
    """Stands in for AdvancedCombinedWindTurbineInference (no real model needed)."""

    def __init__(self):
        self.calls = []

    def process_single_image(self, path, **kw):
        self.calls.append(path)
        stem = os.path.splitext(os.path.basename(path))[0]
        blade = {"class": "blade", "confidence": 0.91, "bbox": [0, 0, 700, 500]}
        tower = {"class": "tower", "confidence": 0.55, "bbox": [600, 0, 790, 590]}
        defects = {"a": [("crack", 0.88, [100, 100, 300, 200]), ("erosion", 0.41, [400, 300, 500, 360])],
                   "b": [("damage", 0.77, [50, 60, 150, 160])],
                   "c": []}.get(stem, [])
        an = [{"class": c, "confidence": conf, "bbox": b} for c, conf, b in defects]
        return {"components": [blade, tower], "anomalies": an,
                "associations": [{"anomaly": a, "component": blade, "score": 1.0, "method": "inside",
                                  "status": "associated"} for a in an]}


@pytest.fixture
def env(tmp_path):
    imgs = tmp_path / "Images"
    imgs.mkdir()
    rng = np.random.default_rng(5)
    for s in "abcd":
        cv2.imwrite(str(imgs / f"{s}.png"), rng.integers(0, 255, (600, 800, 3), dtype=np.uint8))
    cfg = gc.load_config(None, {})
    cfg["class_resolution"]["dataset_search_roots"] = []
    cfg["class_resolution"]["checkpoint"] = str(tmp_path / "m.pt")
    cfg["annotation_workflow"].update(workspace_dir=str(tmp_path / "ws"), ground_truth_dir=str(tmp_path / "gt"),
                                      anomaly_model=str(tmp_path / "m.pt"),
                                      components_model=str(tmp_path / "p.pt"), preview_width=400)
    cfg["output_dir"] = str(tmp_path / "out")
    engine = FakeEngine()
    res = ar.generate_suggestions(cfg, str(imgs), engine=engine, checkpoint_loader=LOADER)
    return {"cfg": cfg, "imgs": imgs, "engine": engine, "res": res, "tmp": tmp_path,
            "paths": ar.workflow_paths(cfg)}


def approve(env, names=None):
    return ar.approve_class_mapping(env["cfg"], "Alice", names or NAMES)


# ---------------------------------------------------------------- suggestions
def test_suggestions_are_model_predicted_and_complete(env):
    s = ar.load_suggestion(env["cfg"], "a")
    assert s["annotation_status"] == "model_predicted" and s["model_predicted"] is True
    assert s["ground_truth"] is False
    assert [d["class"] for d in s["defects"]] == ["crack", "erosion"]
    d0 = s["defects"][0]
    assert d0["confidence"] == 0.88 and d0["class_id"] == 0
    assert d0["component"] == {"class": "blade", "confidence": 0.91, "method": "inside"}
    assert s["suggested_component"] == {"class": "blade", "confidence": 0.91}
    assert len(s["components"]) == 2 and s["image_sha256"] and s["models"]["anomaly"]["path"]
    cx, cy, w, h = d0["yolo"]
    assert (cx, cy, w, h) == (0.25, 0.25, 0.25, round(100 / 600, 6))
    assert s["class_source"]["type"] == "model_checkpoint"
    assert len(env["res"]["created"]) == 4


def test_suggestions_never_touch_ground_truth_dir(env):
    p = env["paths"]
    assert not os.path.exists(p["gt"])
    assert os.path.isfile(os.path.join(p["suggestion_labels"], "a.txt"))
    assert os.path.isfile(os.path.join(p["suggestion_labels"], ".predicted"))
    assert not list(env["imgs"].rglob("*.txt"))  # nothing next to the real images either
    assert not os.access(os.path.join(p["suggestions"], "a.json"), os.W_OK) or os.name == "nt"
    mode = os.stat(os.path.join(p["suggestions"], "a.json")).st_mode
    assert not mode & stat.S_IWRITE


def test_suggest_is_write_once(env):
    again = ar.generate_suggestions(env["cfg"], str(env["imgs"]), engine=env["engine"], checkpoint_loader=LOADER)
    assert again["created"] == [] and len(again["skipped_existing"]) == 4
    assert len(env["engine"].calls) == 4  # models not re-run


def test_separation_guard_rejects_nested_trees(env):
    cfg = env["cfg"]
    cfg["annotation_workflow"]["ground_truth_dir"] = os.path.join(env["paths"]["ws"], "gt")
    with pytest.raises(ar.SeparationError):
        ar.assert_separated(ar.workflow_paths(cfg))
    with pytest.raises(ar.SeparationError):
        ar.generate_suggestions(cfg, str(env["imgs"]), engine=env["engine"], checkpoint_loader=LOADER)
    with pytest.raises(ar.SeparationError):
        ar._guard_prediction_write(os.path.join(env["paths"]["gt"], "labels", "x.txt"), env["paths"])
    with pytest.raises(ar.SeparationError):
        ar._guard_ground_truth_write(os.path.join(env["paths"]["ws"], "x.txt"), env["paths"])


def test_image_ids_unique_on_collision():
    ids = ar.make_image_ids(["/x/BN1/f.png", "/x/BN2/f.png"])
    assert len(set(ids.values())) == 2


# ---------------------------------------------------------------- decisions
def test_review_requires_class_mapping_first(env):
    with pytest.raises(ar.ReviewError, match="approve the class mapping"):
        ar.record_review(env["cfg"], "a", "approved", "Alice")


def test_reviewer_name_must_be_a_person(env):
    approve(env)
    for bad in ("", "  ", "model", "AUTO", "system"):
        with pytest.raises(ar.ReviewError):
            ar.record_review(env["cfg"], "a", "approved", bad)


def test_approved_maps_class_ids_by_name_from_approved_mapping(env):
    approve(env, ["erosion", "crack", "damage"])  # different order than the model's
    ev = ar.record_review(env["cfg"], "a", "approved", "Alice")
    boxes = ev["final_label"]["boxes"]
    assert [(b["class"], b["class_id"]) for b in boxes] == [("crack", 1), ("erosion", 0)]
    assert ev["final_label"]["yolo_lines"][0].startswith("1 0.250000 0.250000")


def test_approved_rejects_inline_boxes_and_empty_suggestions(env):
    approve(env)
    with pytest.raises(ar.ReviewError):
        ar.record_review(env["cfg"], "a", "approved", "Alice", boxes=["0 .5 .5 .1 .1"])
    with pytest.raises(ar.ReviewError, match="nothing to approve"):
        ar.record_review(env["cfg"], "c", "approved", "Alice")


def test_approved_class_missing_from_mapping_is_an_error(env):
    approve(env, ["crack", "damage"])  # 'erosion' (suggested for image a) is not approved
    with pytest.raises(ar.ReviewError, match="not in the approved class mapping"):
        ar.record_review(env["cfg"], "a", "approved", "Alice")


def test_corrected_accepts_new_boxes_and_class_ids(env):
    approve(env)
    ev = ar.record_review(env["cfg"], "a", "corrected", "Bob", boxes=["2 0.5 0.5 0.2 0.1", "0 0.1 0.1 0.05 0.05"])
    assert [b["class"] for b in ev["final_label"]["boxes"]] == ["erosion", "crack"]
    # original prediction is preserved untouched inside the event
    assert ev["original_prediction"]["defects"][0]["class"] == "crack"
    assert ev["original_prediction"]["annotation_status"] == "model_predicted"


@pytest.mark.parametrize("line", ["9 .5 .5 .1 .1", "0 1.5 .5 .1 .1", "0 .5 .5 0 .1", "0 .5 .5 .1", "x .5 .5 .1 .1"])
def test_corrected_validates_boxes(env, line):
    approve(env)
    with pytest.raises(ar.ReviewError):
        ar.record_review(env["cfg"], "a", "corrected", "Bob", boxes=[line])


def test_corrected_without_boxes_is_an_error(env):
    approve(env)
    with pytest.raises(ar.ReviewError):
        ar.record_review(env["cfg"], "a", "corrected", "Bob")


def test_rejected_and_verified_clean(env):
    approve(env)
    rej = ar.record_review(env["cfg"], "a", "rejected", "Alice", notes="not a defect")
    assert rej["final_label"]["yolo_lines"] == [] and rej["notes"] == "not a defect"
    vc = ar.record_review(env["cfg"], "c", "verified_clean", "Alice")
    assert vc["final_label"]["boxes"] == [] and vc["decision"] == "verified_clean"
    with pytest.raises(ar.ReviewError):
        ar.record_review(env["cfg"], "c", "verified_clean", "Alice", boxes=["0 .5 .5 .1 .1"])
    with pytest.raises(ar.ReviewError):
        ar.record_review(env["cfg"], "c", "maybe", "Alice")


# ---------------------------------------------------------------- audit trail
def test_audit_event_records_reviewer_time_prediction_and_final_label(env):
    approve(env)
    ev = ar.record_review(env["cfg"], "b", "approved", "Alice", now="2026-11-10T10:00:00+00:00")
    assert ev["reviewer"] == "Alice" and ev["timestamp"] == "2026-11-10T10:00:00+00:00"
    assert ev["original_prediction"]["defects"][0]["confidence"] == 0.77
    assert ev["final_label"]["yolo_lines"] and ev["original_prediction_sha256"]
    assert ev["type"] == "review" and ev["seq"] == 2 and len(ev["hash"]) == 64


def test_audit_chain_detects_tampering(env):
    approve(env)
    ar.record_review(env["cfg"], "a", "approved", "Alice")
    ar.record_review(env["cfg"], "b", "approved", "Alice")
    log = ar.audit_for(env["cfg"])
    assert log.verify() == []
    text = open(log.path, encoding="utf-8").read().replace('"Alice"', '"Mallory"', 1)
    open(log.path, "w", encoding="utf-8").write(text)
    assert any("tampered" in p or "broken" in p for p in log.verify())


def test_audit_removed_line_breaks_chain(env):
    approve(env)
    ar.record_review(env["cfg"], "a", "approved", "Alice")
    ar.record_review(env["cfg"], "b", "approved", "Alice")
    log = ar.audit_for(env["cfg"])
    lines = open(log.path, encoding="utf-8").read().splitlines()
    open(log.path, "w", encoding="utf-8").write("\n".join([lines[0], lines[2]]) + "\n")
    assert log.verify()


def test_rereview_appends_and_keeps_history(env):
    approve(env)
    ar.record_review(env["cfg"], "a", "approved", "Alice")
    ev2 = ar.record_review(env["cfg"], "a", "rejected", "Bob")
    assert ev2["previous_decision"] == "approved"
    events = ar.audit_for(env["cfg"]).events()
    assert [e["type"] for e in events] == ["class_mapping_approved", "review", "review"]
    assert ar.review_status_map(env["cfg"])["a"] == "rejected"


# ---------------------------------------------------------------- status / package
def test_status_counts_awaiting_review(env):
    assert ar.status_summary(env["cfg"]) == {"total_images": 4, "awaiting_review": 4,
                                             "counts": {"pending": 4, "approved": 0, "corrected": 0,
                                                        "rejected": 0, "verified_clean": 0}}
    approve(env)
    ar.record_review(env["cfg"], "a", "approved", "Alice")
    assert ar.status_summary(env["cfg"])["awaiting_review"] == 3


def test_review_package_contents(env):
    approve(env)
    ar.record_review(env["cfg"], "b", "approved", "Alice")
    idx = ar.build_review_package(env["cfg"])
    a = next(i for i in idx["images"] if i["image_id"] == "a")
    assert a["annotation_status"] == "model_predicted" and a["review_status"] == "pending"
    assert a["original_image"].endswith("a.png")
    assert a["suggested_defects"][0]["class"] == "crack" and a["suggested_defects"][0]["confidence"] == 0.88
    assert a["suggested_defects"][0]["component"]["confidence"] == 0.91
    assert a["suggested_component"] == {"class": "blade", "confidence": 0.91}
    assert next(i for i in idx["images"] if i["image_id"] == "b")["review_status"] == "approved"
    pkg = env["paths"]["package"]
    for f in ("index.json", "index.html", "previews/a_original.jpg", "previews/a_suggested.jpg"):
        assert os.path.isfile(os.path.join(pkg, f))
    page = open(os.path.join(pkg, "index.html"), encoding="utf-8").read()
    assert "review a --decision approved" in page and "model_predicted" in page
    assert idx["summary"]["awaiting_review"] == 3


# ---------------------------------------------------------------- class mapping approval
def test_approve_class_mapping_from_resolved_source_and_override(env):
    m = ar.approve_class_mapping(env["cfg"], "Alice", checkpoint_loader=LOADER)
    assert m["names"] == NAMES and m["resolved_from"]["type"] == "model_checkpoint"
    assert m["approved_by"] == "Alice"
    m2 = ar.approve_class_mapping(env["cfg"], "Alice", ["x", "y"])
    assert m2["resolved_from"]["type"] == "reviewer_supplied" and m2["mapping_hash"] != m["mapping_hash"]
    with pytest.raises(ar.ReviewError):
        ar.approve_class_mapping(env["cfg"], "Alice", ["x", "x"])
    with pytest.raises(ar.ReviewError):
        ar.approve_class_mapping(env["cfg"], "model", ["x"])


# ---------------------------------------------------------------- export
def full_review(env):
    approve(env)
    ar.record_review(env["cfg"], "a", "corrected", "Bob", boxes=["2 0.5 0.5 0.2 0.1"])  # differs from model
    ar.record_review(env["cfg"], "b", "approved", "Alice")
    ar.record_review(env["cfg"], "c", "verified_clean", "Alice")
    ar.record_review(env["cfg"], "d", "rejected", "Alice")


def test_export_only_reviewed_decisions_and_blocks_predictions(env):
    cfg, p = env["cfg"], env["paths"]
    full_review(env)
    res = ar.export_ground_truth(cfg)
    assert res["exported"] == 3 and res["verified_clean"] == 1 and res["ground_truth_with_boxes"] == 2
    assert sorted(os.listdir(p["gt_labels"])) == ["a.txt", "b.txt", "c.txt"]  # rejected d never exported
    # corrected label (from the audit event), not the model's suggestion
    assert open(os.path.join(p["gt_labels"], "a.txt")).read() == "2 0.500000 0.500000 0.200000 0.100000\n"
    assert open(os.path.join(p["gt_labels"], "b.txt")).read().startswith("1 ")  # damage -> id 1
    assert os.path.getsize(os.path.join(p["gt_labels"], "c.txt")) == 0  # intentional empty label
    assert sorted(os.listdir(p["gt_images"])) == ["a.png", "b.png", "c.png"]


def test_unreviewed_and_pending_images_are_never_exported(env):
    approve(env)
    res = ar.export_ground_truth(env["cfg"])
    assert res["exported"] == 0 and os.listdir(env["paths"]["gt_labels"]) == []


def test_export_writes_authoritative_data_yaml_from_approved_mapping(env):
    approve(env, ["crack", "damage", "erosion"])
    ar.record_review(env["cfg"], "c", "verified_clean", "Alice")
    ar.export_ground_truth(env["cfg"])
    data = gc.load_yaml(env["paths"]["data_yaml"])
    assert gc.class_names_from_yaml(data) == NAMES
    assert data["train"] == "images" and data["path"] == env["paths"]["gt"]
    assert not gc._is_synthetic_yaml(env["paths"]["data_yaml"])  # discoverable as a real dataset


def test_export_requires_approved_mapping_and_intact_audit(env):
    with pytest.raises(ar.ReviewError, match="class mapping"):
        ar.export_ground_truth(env["cfg"])
    full_review(env)
    log = ar.audit_for(env["cfg"])
    text = open(log.path, encoding="utf-8").read().replace('"Bob"', '"Eve"', 1)
    open(log.path, "w", encoding="utf-8").write(text)
    with pytest.raises(ar.ReviewError, match="audit log failed"):
        ar.export_ground_truth(env["cfg"])


def test_verified_clean_has_empty_label_and_audit_entries(env):
    approve(env)
    ar.record_review(env["cfg"], "c", "verified_clean", "Alice")
    ar.export_ground_truth(env["cfg"])
    events = ar.audit_for(env["cfg"]).events()
    review = [e for e in events if e["type"] == "review"][0]
    export = [e for e in events if e["type"] == "export"][0]
    assert review["decision"] == "verified_clean" and review["reviewer"] == "Alice"
    assert export["verified_clean_images"] == ["c"]
    assert os.path.getsize(os.path.join(env["paths"]["gt_labels"], "c.txt")) == 0


def test_rereview_to_rejected_removes_exported_label(env):
    full_review(env)
    ar.export_ground_truth(env["cfg"])
    ar.record_review(env["cfg"], "b", "rejected", "Alice", notes="was wrong")
    res = ar.export_ground_truth(env["cfg"])
    assert res["removed"] == ["b"]
    assert not os.path.exists(os.path.join(env["paths"]["gt_labels"], "b.txt"))
    assert not os.path.lexists(os.path.join(env["paths"]["gt_images"], "b.png"))
    assert any(e["type"] == "export_removed" and e["image_id"] == "b" for e in ar.audit_for(env["cfg"]).events())


def test_decisions_under_old_mapping_are_not_exported(env):
    approve(env)
    ar.record_review(env["cfg"], "b", "approved", "Alice")
    ar.approve_class_mapping(env["cfg"], "Alice", ["damage", "crack", "erosion"])
    res = ar.export_ground_truth(env["cfg"])
    assert res["exported"] == 0 and res["stale_mapping"] == ["b"]


def test_changed_source_image_is_skipped(env):
    approve(env)
    ar.record_review(env["cfg"], "c", "verified_clean", "Alice")
    cv2.imwrite(str(env["imgs"] / "c.png"), np.zeros((600, 800, 3), np.uint8))
    res = ar.export_ground_truth(env["cfg"])
    assert res["exported"] == 0 and res["skipped"][0]["image_id"] == "c"


def test_exported_dataset_feeds_gan_curation_as_ground_truth(env):
    full_review(env)
    ar.export_ground_truth(env["cfg"])
    cfg = gc.load_config(None, {"data_yaml": env["paths"]["data_yaml"], "output_dir": str(env["tmp"] / "cur")})
    report, _ = gc.run(cfg)
    s = report["summary"]
    assert report["class_source"]["type"] == "yaml" and report["class_source"]["authoritative"] is True
    assert s["ground_truth_images"] == 2 and s["clean_verified_images"] == 1 and s["unlabeled_images"] == 0
    assert s["images_per_defect_class"] == {"crack": 0, "damage": 1, "erosion": 1}


def test_suggestions_alone_stay_model_predicted_in_curation(env):
    cfg = gc.load_config(None, {"images_dir": str(env["imgs"]), "output_dir": str(env["tmp"] / "cur"),
                                "class_names": NAMES})
    cfg["class_resolution"]["dataset_search_roots"] = []
    cfg["annotation"]["predicted_labels_dir"] = env["paths"]["suggestion_labels"]
    report, _ = gc.run(cfg, create_holdout_flag=True)
    s = report["summary"]
    assert s["ground_truth_images"] == 0 and s["model_predicted_images"] >= 2
    assert s["images_per_defect_class"] == {"crack": 0, "damage": 0, "erosion": 0}
    assert report["holdout"]["status"] == "blocked"


def test_cli_review_flow(env, monkeypatch, capsys):
    cfgfile = env["tmp"] / "cfg.json"
    cfg = {k: v for k, v in env["cfg"].items() if not k.startswith("_")}
    cfgfile.write_text(json.dumps(cfg))
    ar.main(["--config", str(cfgfile), "approve-classes", "--reviewer", "Alice", "--names", *NAMES])
    ar.main(["--config", str(cfgfile), "review", "b", "--decision", "approved", "--reviewer", "Alice"])
    with pytest.raises(SystemExit) as e:
        ar.main(["--config", str(cfgfile), "review", "b", "--decision", "approved", "--reviewer", "model"])
    assert "ERROR" in str(e.value)
    ar.main(["--config", str(cfgfile), "status"])
    assert '"awaiting_review": 3' in capsys.readouterr().out
