import hashlib
import json
import os
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import annotation_review as ar  # noqa: E402
import gan_curation as gc  # noqa: E402

NAMES = ["crack", "damage", "erosion"]
LOADER = lambda p: dict(enumerate(NAMES))  # noqa: E731
REV = "Alice"


class Engine:
    """a: crack+erosion, b: damage, c: nothing, d: two overlapping cracks + a separate damage."""

    def process_single_image(self, path, **kw):
        stem = os.path.splitext(os.path.basename(path))[0]
        blade = {"class": "blade", "confidence": 0.91, "bbox": [0, 0, 700, 500]}
        boxes = {"a": [("crack", 0.88, [100, 100, 300, 200]), ("erosion", 0.41, [400, 300, 500, 360])],
                 "b": [("damage", 0.77, [50, 60, 150, 160])],
                 "d": [("crack", 0.90, [100, 100, 300, 200]), ("crack", 0.50, [110, 105, 310, 210]),
                       ("damage", 0.45, [600, 400, 700, 500])]}.get(stem, [])
        an = [{"class": c, "confidence": v, "bbox": b} for c, v, b in boxes]
        return {"components": [blade], "anomalies": an,
                "associations": [{"anomaly": a, "component": blade, "method": "inside", "score": 1.0,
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
    ar.generate_suggestions(cfg, str(imgs), engine=Engine(), checkpoint_loader=LOADER)
    ar.approve_class_mapping(cfg, REV, NAMES)
    return {"cfg": cfg, "imgs": imgs, "tmp": tmp_path, "paths": ar.workflow_paths(cfg)}


def events(env):
    return ar.audit_for(env["cfg"]).events()


def state(env, iid):
    return ar.replay_box_state(ar.load_suggestion(env["cfg"], iid), events(env))


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


# ------------------------------------------------------------------ box ids
def test_box_ids_are_stable_and_derived_not_stored(env):
    p = os.path.join(env["paths"]["suggestions"], "a.json")
    before = sha(p)
    assert ar.box_id_for("a", 0) == "a:000" and ar.box_id_for("a", 12) == "a:012"
    s = state(env, "a")
    assert list(s) == ["a:000", "a:001"] and all(v["status"] == "pending" for v in s.values())
    assert "box_id" not in ar.load_suggestion(env["cfg"], "a")["defects"][0]
    assert sha(p) == before  # suggestion file untouched


def test_parse_box_id_forms_and_errors():
    assert ar.parse_box_id("a:3") == ("a", "003")
    assert ar.parse_box_id("a:m2") == ("a", "m002")
    assert ar.parse_box_id("5", "img") == ("img", "005")
    with pytest.raises(ar.ReviewError):
        ar.parse_box_id("5")
    with pytest.raises(ar.ReviewError):
        ar.parse_box_id("a:xyz")
    with pytest.raises(ar.ReviewError):
        ar.parse_box_id("a:001", "b")
    with pytest.raises(ar.ReviewError, match="same image"):
        ar.resolve_box_ids(["a:000", "b:000"])
    assert ar.resolve_box_ids(["a:0", "a:000", "a:1"]) == ("a", ["a:000", "a:001"])


# ------------------------------------------------------------------ accept / reject
def test_accept_multiple_boxes_records_full_audit_fields(env):
    evs = ar.accept_boxes(env["cfg"], ["a:000", "a:001"], REV, notes="looks right", now="2026-11-10T10:00:00+00:00")
    assert [e["box_id"] for e in evs] == ["a:000", "a:001"]
    e0 = evs[0]
    assert e0["type"] == "box_action" and e0["action"] == "accept" and e0["reviewer"] == REV
    assert e0["timestamp"] == "2026-11-10T10:00:00+00:00" and e0["notes"] == "looks right"
    assert e0["original_class"] == "crack" and e0["final_class"] == "crack"
    assert e0["original_box"]["confidence"] == 0.88 and e0["original_box"]["bbox_xyxy"] == [100.0, 100.0, 300.0, 200.0]
    assert e0["final_box"]["status"] == "accepted" and e0["final_box"]["class_id"] == 0
    assert e0["original_box"]["yolo"][:3] == [0.25, 0.25, 0.25]
    assert e0["previous_box"]["status"] == "pending"
    assert {s["status"] for s in state(env, "a").values()} == {"accepted"}


def test_reject_multiple_boxes(env):
    evs = ar.reject_boxes(env["cfg"], ["a:000", "a:001"], REV, notes="not defects")
    assert all(e["final_class"] is None and e["final_box"]["status"] == "rejected" for e in evs)
    assert evs[0]["original_class"] == "crack"
    assert {s["status"] for s in state(env, "a").values()} == {"rejected"}


def test_bulk_command_is_atomic(env):
    n = len(events(env))
    with pytest.raises(ar.ReviewError):
        ar.accept_boxes(env["cfg"], ["a:000", "a:009"], REV)  # second id does not exist
    assert len(events(env)) == n and state(env, "a")["a:000"]["status"] == "pending"


def test_accept_requires_class_in_approved_mapping_and_mapping_itself(env):
    ar.approve_class_mapping(env["cfg"], REV, ["crack", "damage"])  # erosion dropped
    with pytest.raises(ar.ReviewError, match="not in the approved class mapping"):
        ar.accept_boxes(env["cfg"], ["a:001"], REV)
    ar.reject_boxes(env["cfg"], ["a:001"], REV)  # reject never needs a class id


def test_accept_requires_mapping_but_reject_does_not(tmp_path, env):
    os.chmod(env["paths"]["class_mapping"], 0o666)
    os.remove(env["paths"]["class_mapping"])
    with pytest.raises(ar.ReviewError, match="approve the class mapping"):
        ar.accept_boxes(env["cfg"], ["a:000"], REV)
    assert ar.reject_boxes(env["cfg"], ["a:000"], REV)


@pytest.mark.parametrize("bad", ["", "model", "auto", "SYSTEM"])
def test_box_actions_need_real_reviewer(env, bad):
    with pytest.raises(ar.ReviewError):
        ar.accept_boxes(env["cfg"], ["a:000"], bad)
    with pytest.raises(ar.ReviewError):
        ar.reject_boxes(env["cfg"], ["a:000"], bad)
    with pytest.raises(ar.ReviewError):
        ar.change_class(env["cfg"], "a:000", 1, bad)


def test_reaccept_after_reject_restores_box(env):
    ar.reject_boxes(env["cfg"], ["a:000"], REV)
    ar.accept_boxes(env["cfg"], ["a:000"], REV)
    assert state(env, "a")["a:000"]["status"] == "accepted"


# ------------------------------------------------------------------ change-class / update-box
def test_change_class_marks_corrected_and_keeps_original_class(env):
    ev = ar.change_class(env["cfg"], "a:000", 1, REV, notes="actually damage")
    assert ev["action"] == "change_class" and ev["original_class"] == "crack" and ev["final_class"] == "damage"
    assert ev["final_box"]["status"] == "corrected" and ev["final_box"]["class_id"] == 1
    assert ev["original_box"]["class"] == "crack"  # original prediction preserved in the event
    assert state(env, "a")["a:000"]["class"] == "damage"


def test_change_class_back_to_original_is_plain_accept(env):
    ar.change_class(env["cfg"], "a:000", 1, REV)
    ev = ar.change_class(env["cfg"], "a:000", 0, REV)
    assert ev["final_box"]["status"] == "accepted"


@pytest.mark.parametrize("cid", [-1, 3, 99])
def test_change_class_rejects_bad_class_id(env, cid):
    with pytest.raises(ar.ReviewError, match="outside"):
        ar.change_class(env["cfg"], "a:000", cid, REV)


def test_update_box_changes_geometry(env):
    ev = ar.update_box(env["cfg"], "a:000", 0.3, 0.3, 0.2, 0.2, REV, notes="tighter")
    assert ev["action"] == "update_box" and ev["final_box"]["status"] == "corrected"
    assert [ev["final_box"][k] for k in ("cx", "cy", "w", "h")] == [0.3, 0.3, 0.2, 0.2]
    assert ev["original_box"]["yolo"][:3] == [0.25, 0.25, 0.25] and ev["final_class"] == "crack"


@pytest.mark.parametrize("geom", [(1.5, .5, .1, .1), (.5, .5, 0, .1), (.5, .5, .1, -.1), (.98, .5, .1, .1),
                                  (.5, .02, .1, .1)])
def test_update_box_validates_geometry(env, geom):
    with pytest.raises(ar.ReviewError):
        ar.update_box(env["cfg"], "a:000", *geom, REV)


def test_update_box_back_to_original_geometry_is_accepted(env):
    orig = ar.load_suggestion(env["cfg"], "a")["defects"][0]["yolo"]
    ar.update_box(env["cfg"], "a:000", 0.3, 0.3, 0.2, 0.2, REV)
    assert ar.update_box(env["cfg"], "a:000", *orig, REV)["final_box"]["status"] == "accepted"


# ------------------------------------------------------------------ add-box
def test_add_box_gets_manual_ids_and_has_no_original(env):
    e1 = ar.add_box(env["cfg"], "c", 2, 0.5, 0.5, 0.2, 0.1, REV, notes="missed erosion")
    e2 = ar.add_box(env["cfg"], "c", 0, 0.2, 0.2, 0.1, 0.1, REV)
    assert (e1["box_id"], e2["box_id"]) == ("c:m001", "c:m002")
    assert e1["original_box"] is None and e1["original_class"] is None
    assert e1["final_class"] == "erosion" and e1["final_box"]["status"] == "added" and e1["action"] == "add_box"
    assert state(env, "c")["c:m001"]["origin"] == "manual"


def test_add_box_validation_and_manual_box_edits(env):
    with pytest.raises(ar.ReviewError):
        ar.add_box(env["cfg"], "c", 7, .5, .5, .1, .1, REV)
    with pytest.raises(ar.ReviewError):
        ar.add_box(env["cfg"], "c", 0, .5, .5, 2, .1, REV)
    ar.add_box(env["cfg"], "c", 0, .5, .5, .1, .1, REV)
    assert ar.change_class(env["cfg"], "c:m001", 2, REV)["final_box"]["status"] == "added"
    with pytest.raises(ar.ReviewError, match="manually added"):
        ar.accept_boxes(env["cfg"], ["c:m001"], REV)
    ar.reject_boxes(env["cfg"], ["c:m001"], REV)
    assert state(env, "c")["c:m001"]["status"] == "rejected"


def test_manual_ids_are_never_reused_after_undo(env):
    ar.add_box(env["cfg"], "c", 0, .5, .5, .1, .1, REV)
    ar.undo_last(env["cfg"], "c", REV)
    assert "c:m001" not in state(env, "c")
    assert ar.add_box(env["cfg"], "c", 0, .5, .5, .1, .1, REV)["box_id"] == "c:m002"


# ------------------------------------------------------------------ duplicates
def test_duplicate_detection_threshold_is_configurable(env):
    sug = ar.load_suggestion(env["cfg"], "d")
    pairs = ar.suggestion_duplicates(env["cfg"], sug)
    assert [(p["a"], p["b"], p["same_class"], p["higher_confidence"]) for p in pairs] == \
        [("d:000", "d:001", True, "d:000")]
    assert 0.7 < pairs[0]["iou"] < 0.8
    env["cfg"]["annotation_workflow"]["duplicate_iou_threshold"] = 0.99
    assert ar.suggestion_duplicates(env["cfg"], sug) == []
    assert ar.find_duplicate_candidates(
        [{"box_id": "x", "class": "c", "yolo": [.5, .5, .2, .2]},
         {"box_id": "y", "class": "d", "yolo": [.9, .9, .1, .1]}], 0.1) == []


def test_package_shows_duplicate_candidates(env):
    idx = ar.build_review_package(env["cfg"])
    d = next(i for i in idx["images"] if i["image_id"] == "d")
    assert d["has_duplicates"] and len(d["duplicate_candidates"]) == 1
    boxes = {b["box_id"]: b for b in d["suggested_defects"]}
    assert boxes["d:000"]["duplicate_candidates"] == ["d:001"] and boxes["d:002"]["duplicate_candidates"] == []
    page = open(os.path.join(env["paths"]["package"], "index.html"), encoding="utf-8").read()
    assert "possible duplicate" in page and "DUP?" in page and "duplicate candidates" in page
    assert "higher confidence: 000" in page


def test_finalize_blocks_overlapping_kept_boxes_until_resolved(env):
    ar.accept_boxes(env["cfg"], ["d:000", "d:001", "d:002"], REV)
    with pytest.raises(ar.ReviewError, match="overlap"):
        ar.finalize_image(env["cfg"], "d", REV)
    ev = ar.finalize_image(env["cfg"], "d", REV, allow_overlaps=True)
    assert ev["overlap_override"] is True


def test_rejecting_the_duplicate_resolves_the_block(env):
    ar.accept_boxes(env["cfg"], ["d:000", "d:002"], REV)
    ar.reject_boxes(env["cfg"], ["d:001"], REV, notes="duplicate of 000")
    ev = ar.finalize_image(env["cfg"], "d", REV)
    assert len(ev["final_label"]["yolo_lines"]) == 2 and ev["overlap_override"] is False
    assert ev["decision"] == "corrected"  # one suggested box was rejected


# ------------------------------------------------------------------ finalize
def test_finalize_requires_every_box_decided(env):
    ar.accept_boxes(env["cfg"], ["a:000"], REV)
    with pytest.raises(ar.ReviewError) as e:
        ar.finalize_image(env["cfg"], "a", REV)
    assert "a:001" in str(e.value) and "--confirm-remaining" in str(e.value)


def test_finalize_confirm_remaining_accept_writes_explicit_per_box_events(env):
    ar.reject_boxes(env["cfg"], ["a:000"], REV)
    ev = ar.finalize_image(env["cfg"], "a", REV, confirm_remaining="accept", now="2026-11-10T11:00:00+00:00")
    assert ev["auto_decided_boxes"] == ["a:001"] and ev["confirmed_remaining"] == "accept"
    bulk = [e for e in events(env) if e["type"] == "box_action" and e["box_id"] == "a:001"]
    assert bulk and "confirmed remaining" in bulk[0]["notes"] and bulk[0]["reviewer"] == REV
    assert ev["final_label"]["yolo_lines"] == ["2 0.562500 0.550000 0.125000 0.100000"]
    assert ev["decision"] == "corrected" and ev["source"] == "per_box" and ev["type"] == "review"


def test_finalize_confirm_remaining_reject(env):
    ar.accept_boxes(env["cfg"], ["d:000", "d:002"], REV)
    ev = ar.finalize_image(env["cfg"], "d", REV, confirm_remaining="reject")
    assert ev["auto_decided_boxes"] == ["d:001"] and len(ev["final_label"]["yolo_lines"]) == 2


def test_finalize_uses_only_accepted_corrected_and_added_boxes(env):
    ar.accept_boxes(env["cfg"], ["a:000"], REV)
    ar.reject_boxes(env["cfg"], ["a:001"], REV)
    ar.add_box(env["cfg"], "a", 1, 0.8, 0.8, 0.1, 0.1, REV)
    ev = ar.finalize_image(env["cfg"], "a", REV)
    lines = ev["final_label"]["yolo_lines"]
    assert [l.split()[0] for l in lines] == ["0", "1"]  # crack (accepted) + damage (added); erosion rejected
    assert [b["box_id"] for b in ev["final_label"]["boxes"]] == ["a:000", "a:m001"]
    assert ev["decision"] == "corrected" and ev["final_label"]["mapping_hash"]


def test_finalize_approved_only_when_everything_accepted_unchanged(env):
    ar.accept_boxes(env["cfg"], ["a:000", "a:001"], REV)
    assert ar.finalize_image(env["cfg"], "a", REV)["decision"] == "approved"
    ar.change_class(env["cfg"], "a:000", 1, REV)
    assert ar.finalize_image(env["cfg"], "a", REV)["decision"] == "corrected"


def test_finalize_snapshot_keeps_original_prediction_unchanged(env):
    before = ar.load_suggestion(env["cfg"], "a")
    ar.update_box(env["cfg"], "a:000", 0.3, 0.3, 0.2, 0.2, REV)
    ar.accept_boxes(env["cfg"], ["a:001"], REV)
    ev = ar.finalize_image(env["cfg"], "a", REV)
    assert ev["original_prediction"] == before
    assert ev["final_label"]["yolo_lines"][0] == "0 0.300000 0.300000 0.200000 0.200000"


def test_finalize_empty_list_needs_explicit_choice(env):
    ar.reject_boxes(env["cfg"], ["a:000", "a:001"], REV)
    with pytest.raises(ar.ReviewError, match="--empty-as"):
        ar.finalize_image(env["cfg"], "a", REV)
    assert ar.finalize_image(env["cfg"], "a", REV, empty_as="rejected")["decision"] == "rejected"
    ev = ar.finalize_image(env["cfg"], "a", REV, empty_as="verified_clean")
    assert ev["decision"] == "verified_clean" and ev["final_label"]["yolo_lines"] == []


def test_finalize_image_without_suggestions_can_be_verified_clean(env):
    assert ar.finalize_image(env["cfg"], "c", REV, empty_as="verified_clean")["decision"] == "verified_clean"


def test_empty_as_not_allowed_when_boxes_are_kept(env):
    ar.accept_boxes(env["cfg"], ["b:000"], REV)
    with pytest.raises(ar.ReviewError, match="only applies"):
        ar.finalize_image(env["cfg"], "b", REV, empty_as="verified_clean")


def test_finalize_validates_arguments(env):
    with pytest.raises(ar.ReviewError):
        ar.finalize_image(env["cfg"], "c", REV, confirm_remaining="maybe")
    with pytest.raises(ar.ReviewError):
        ar.finalize_image(env["cfg"], "c", REV, empty_as="approved")
    with pytest.raises(ar.ReviewError):
        ar.finalize_image(env["cfg"], "c", "model", empty_as="rejected")


def test_failed_finalize_writes_nothing(env):
    ar.accept_boxes(env["cfg"], ["d:000"], REV)
    n = len(events(env))
    with pytest.raises(ar.ReviewError):
        ar.finalize_image(env["cfg"], "d", REV, confirm_remaining="accept")  # would create overlapping kept boxes
    assert len(events(env)) == n


# ------------------------------------------------------------------ verified_clean safety
def test_verified_clean_blocked_while_boxes_are_accepted(env):
    ar.accept_boxes(env["cfg"], ["b:000"], REV)
    with pytest.raises(ar.ReviewError, match="verified_clean"):
        ar.record_review(env["cfg"], "b", "verified_clean", REV)
    with pytest.raises(ar.ReviewError):
        ar.finalize_image(env["cfg"], "b", REV, empty_as="verified_clean")
    ar.reject_boxes(env["cfg"], ["b:000"], REV)  # empty list now
    assert ar.record_review(env["cfg"], "b", "verified_clean", REV)["decision"] == "verified_clean"


def test_verified_clean_blocked_for_corrected_and_added_boxes(env):
    ar.add_box(env["cfg"], "c", 0, .5, .5, .1, .1, REV)
    with pytest.raises(ar.ReviewError):
        ar.record_review(env["cfg"], "c", "verified_clean", REV)
    ar.change_class(env["cfg"], "a:000", 1, REV)
    with pytest.raises(ar.ReviewError):
        ar.record_review(env["cfg"], "a", "verified_clean", REV)


def test_verified_clean_blocked_when_latest_label_has_boxes_until_undone(env):
    ar.record_review(env["cfg"], "b", "approved", REV)
    with pytest.raises(ar.ReviewError, match="undo"):
        ar.record_review(env["cfg"], "b", "verified_clean", REV)
    ar.undo_last(env["cfg"], "b", REV)
    assert ar.record_review(env["cfg"], "b", "verified_clean", REV)["decision"] == "verified_clean"


# ------------------------------------------------------------------ undo (append-only)
def test_undo_appends_event_and_never_edits_history(env):
    ar.accept_boxes(env["cfg"], ["a:000"], REV)
    ar.change_class(env["cfg"], "a:000", 1, REV)
    log = ar.audit_for(env["cfg"])
    before = open(log.path, "rb").read()
    ev = ar.undo_last(env["cfg"], "a", REV, notes="oops")
    after = open(log.path, "rb").read()
    assert after.startswith(before) and len(after) > len(before)  # strictly appended
    assert ev["type"] == "undo" and ev["undone_action"] == "change_class" and ev["target_seq"] == ev["seq"] - 1
    assert ev["box_id"] == "a:000" and ev["original_class"] == "crack"
    assert ev["final_class"] == "crack" and ev["final_box"]["status"] == "accepted"
    assert state(env, "a")["a:000"]["class"] == "crack" and state(env, "a")["a:000"]["status"] == "accepted"
    assert log.verify() == []


def test_undo_steps_back_one_action_at_a_time_and_by_seq(env):
    e1 = ar.accept_boxes(env["cfg"], ["a:000"], REV)[0]
    ar.reject_boxes(env["cfg"], ["a:001"], REV)
    ar.undo_last(env["cfg"], "a", REV)  # undoes the reject
    assert state(env, "a")["a:001"]["status"] == "pending" and state(env, "a")["a:000"]["status"] == "accepted"
    ar.undo_last(env["cfg"], "a", REV)  # undoes the accept
    assert state(env, "a")["a:000"]["status"] == "pending"
    with pytest.raises(ar.ReviewError, match="nothing to undo"):
        ar.undo_last(env["cfg"], "a", REV)
    with pytest.raises(ar.ReviewError):
        ar.undo_last(env["cfg"], "a", REV, seq=e1["seq"])  # already undone


def test_undo_rejects_foreign_or_invalid_targets(env):
    ev = ar.accept_boxes(env["cfg"], ["a:000"], REV)[0]
    with pytest.raises(ar.ReviewError):
        ar.undo_last(env["cfg"], "b", REV, seq=ev["seq"])  # belongs to another image
    with pytest.raises(ar.ReviewError):
        ar.undo_last(env["cfg"], "a", REV, seq=1)  # class mapping approval is not undoable
    undo = ar.undo_last(env["cfg"], "a", REV)
    with pytest.raises(ar.ReviewError):
        ar.undo_last(env["cfg"], "a", REV, seq=undo["seq"])  # an undo cannot be undone
    with pytest.raises(ar.ReviewError):
        ar.undo_last(env["cfg"], "a", "model")


def test_undo_of_finalize_reopens_image_and_export_drops_label(env):
    ar.accept_boxes(env["cfg"], ["b:000"], REV)
    ar.finalize_image(env["cfg"], "b", REV)
    ar.export_ground_truth(env["cfg"])
    assert os.path.exists(os.path.join(env["paths"]["gt_labels"], "b.txt"))
    ar.undo_last(env["cfg"], "b", REV)  # undo the finalize event
    assert ar.review_status_map(env["cfg"])["b"] == "pending"
    res = ar.export_ground_truth(env["cfg"])
    assert res["removed"] == ["b"] and not os.path.exists(os.path.join(env["paths"]["gt_labels"], "b.txt"))


def test_undo_of_legacy_image_level_review(env):
    ar.record_review(env["cfg"], "b", "approved", REV)
    ar.undo_last(env["cfg"], "b", REV)
    assert ar.review_status_map(env["cfg"])["b"] == "pending"
    assert ar.audit_for(env["cfg"]).verify() == []


def test_audit_chain_covers_box_events_and_detects_tampering(env):
    ar.accept_boxes(env["cfg"], ["a:000"], REV)
    ar.undo_last(env["cfg"], "a", REV)
    log = ar.audit_for(env["cfg"])
    assert log.verify() == []
    text = open(log.path, encoding="utf-8").read().replace('"action":"accept"', '"action":"reject"', 1)
    open(log.path, "w", encoding="utf-8").write(text)
    assert log.verify()


# ------------------------------------------------------------------ separation from ground truth
def test_nothing_is_written_to_ground_truth_until_export(env):
    ar.accept_boxes(env["cfg"], ["a:000", "a:001"], REV)
    ar.add_box(env["cfg"], "a", 0, .8, .8, .1, .1, REV)
    ar.finalize_image(env["cfg"], "a", REV)
    ar.finalize_image(env["cfg"], "c", REV, empty_as="verified_clean")
    ar.build_review_package(env["cfg"])
    assert not os.path.exists(env["paths"]["gt"])
    res = ar.export_ground_truth(env["cfg"])
    assert res["exported"] == 2 and res["verified_clean"] == 1
    assert open(os.path.join(env["paths"]["gt_labels"], "a.txt")).read().count("\n") == 3
    assert os.path.getsize(os.path.join(env["paths"]["gt_labels"], "c.txt")) == 0


def test_export_uses_final_label_not_suggestion(env):
    ar.reject_boxes(env["cfg"], ["a:000"], REV)
    ar.accept_boxes(env["cfg"], ["a:001"], REV)
    ar.finalize_image(env["cfg"], "a", REV)
    ar.export_ground_truth(env["cfg"])
    assert open(os.path.join(env["paths"]["gt_labels"], "a.txt")).read() == \
        "2 0.562500 0.550000 0.125000 0.100000\n"


def test_edits_after_finalize_do_not_change_export_until_refinalized(env):
    ar.accept_boxes(env["cfg"], ["b:000"], REV)
    ar.finalize_image(env["cfg"], "b", REV)
    ar.change_class(env["cfg"], "b:000", 2, REV)
    idx = ar.build_review_package(env["cfg"])
    b = next(i for i in idx["images"] if i["image_id"] == "b")
    assert b["progress"]["edits_after_finalize"] is True
    ar.export_ground_truth(env["cfg"])
    assert open(os.path.join(env["paths"]["gt_labels"], "b.txt")).read().startswith("1 ")  # still damage
    ar.finalize_image(env["cfg"], "b", REV)
    ar.export_ground_truth(env["cfg"])
    assert open(os.path.join(env["paths"]["gt_labels"], "b.txt")).read().startswith("2 ")


# ------------------------------------------------------------------ HTML package and filters
@pytest.mark.parametrize("conf,bucket", [(0.25, "low"), (0.39, "low"), (0.40, "mid"), (0.69, "mid"),
                                         (0.70, "high"), (0.95, "high")])
def test_confidence_buckets(conf, bucket):
    assert ar.confidence_bucket(conf, [0.40, 0.70]) == bucket


def test_package_html_has_all_filters_and_box_attributes(env, monkeypatch):
    monkeypatch.setattr(ar, "make_engine", lambda cfg: (_ for _ in ()).throw(AssertionError("YOLO must not run")))
    ar.accept_boxes(env["cfg"], ["b:000"], REV)
    ar.finalize_image(env["cfg"], "b", REV)
    idx = ar.build_review_package(env["cfg"])
    page = open(os.path.join(env["paths"]["package"], "index.html"), encoding="utf-8").read()
    for needle in ('id="st"', 'value="pending"', 'value="reviewed"', 'id="du"', "duplicate candidates only",
                   'id="cl"', 'id="cp"', 'id="cf"', "below 0.40", "0.40 to 0.69", "0.70 and above",
                   "data-conf='mid'", "data-conf='high'", "data-class='crack'",
                   "data-comp='blade'", "data-dup='yes'", "data-dup='no'", 'data-status="pending"',
                   'data-status="reviewed"', "accept-box", "reject-box", "change-class", "update-box",
                   "add-box", "finalize", "undo", "review a --decision approved"):
        assert needle in page, needle
    assert idx["filters"]["classes"] == ["crack", "damage", "erosion"] and idx["filters"]["components"] == ["blade"]
    a = next(i for i in idx["images"] if i["image_id"] == "a")
    assert [d["confidence_bucket"] for d in a["suggested_defects"]] == ["high", "mid"]
    assert a["suggested_defects"][0]["box_id"] == "a:000" and a["suggested_defects"][0]["box_status"] == "pending"
    b = next(i for i in idx["images"] if i["image_id"] == "b")
    assert b["suggested_defects"][0]["box_status"] == "accepted" and b["progress"]["finalized_via"] == "per_box"
    assert b["progress"]["decided"] == 1 and b["progress"]["pending_boxes"] == []
    assert os.path.getsize(os.path.join(env["paths"]["package"], "previews", "b_suggested.jpg")) > 0


def test_confidence_bounds_are_configurable_in_html(env):
    env["cfg"]["annotation_workflow"]["confidence_filter_bounds"] = [0.5, 0.9]
    idx = ar.build_review_package(env["cfg"])
    a = next(i for i in idx["images"] if i["image_id"] == "a")
    assert [d["confidence_bucket"] for d in a["suggested_defects"]] == ["mid", "low"]
    page = open(os.path.join(env["paths"]["package"], "index.html"), encoding="utf-8").read()
    assert "below 0.50" in page and "0.90 and above" in page and "data-conf='low'" in page


def test_regenerating_package_never_touches_suggestions_or_log(env):
    sugs = {f: sha(os.path.join(env["paths"]["suggestions"], f)) for f in os.listdir(env["paths"]["suggestions"])}
    log_before = open(env["paths"]["audit_log"], "rb").read()
    ar.build_review_package(env["cfg"])
    ar.build_review_package(env["cfg"])
    assert sugs == {f: sha(os.path.join(env["paths"]["suggestions"], f)) for f in os.listdir(env["paths"]["suggestions"])}
    assert open(env["paths"]["audit_log"], "rb").read() == log_before


def test_full_box_workflow_leaves_suggestions_unchanged(env):
    sugs = {f: sha(os.path.join(env["paths"]["suggestions"], f)) for f in os.listdir(env["paths"]["suggestions"])}
    ar.accept_boxes(env["cfg"], ["a:000"], REV)
    ar.change_class(env["cfg"], "a:001", 0, REV)
    ar.add_box(env["cfg"], "a", 1, .8, .8, .1, .1, REV)
    ar.undo_last(env["cfg"], "a", REV)
    ar.finalize_image(env["cfg"], "a", REV)
    ar.export_ground_truth(env["cfg"])
    assert sugs == {f: sha(os.path.join(env["paths"]["suggestions"], f)) for f in os.listdir(env["paths"]["suggestions"])}


# ------------------------------------------------------------------ legacy commands still work
def test_legacy_image_level_review_still_supersedes(env):
    ar.accept_boxes(env["cfg"], ["a:000", "a:001"], REV)
    ar.finalize_image(env["cfg"], "a", REV)
    ar.record_review(env["cfg"], "a", "rejected", REV)
    assert ar.review_status_map(env["cfg"])["a"] == "rejected"


# ------------------------------------------------------------------ CLI
def test_cli_box_by_box_flow(env, capsys):
    cfgfile = env["tmp"] / "cfg.json"
    cfgfile.write_text(json.dumps({k: v for k, v in env["cfg"].items() if not k.startswith("_")}))
    base = ["--config", str(cfgfile)]
    ar.main(base + ["accept-box", "d:000", "d:002", "--reviewer", REV, "--notes", "ok"])
    ar.main(base + ["reject-box", "1", "--image", "d", "--reviewer", REV])
    ar.main(base + ["change-class", "d:002", "2", "--reviewer", REV])
    ar.main(base + ["update-box", "d:000", "0.3", "0.3", "0.2", "0.2", "--reviewer", REV])
    ar.main(base + ["add-box", "0", "0.6", "0.6", "0.1", "0.1", "--image", "d", "--reviewer", REV])
    capsys.readouterr()
    ar.main(base + ["boxes", "d"])
    out = capsys.readouterr().out
    assert "d:001" in out and "rejected" in out and "d:m001" in out and "added" in out
    ar.main(base + ["undo", "d", "--reviewer", REV])
    ar.main(base + ["finalize", "d", "--reviewer", REV])
    assert "finalize corrected" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        ar.main(base + ["accept-box", "d:000", "--reviewer", "model"])
    assert "ERROR" in str(e.value)
    with pytest.raises(SystemExit):
        ar.main(base + ["finalize", "a", "--reviewer", REV])  # undecided boxes
    assert not os.path.exists(env["paths"]["gt"])
    assert ar.audit_for(env["cfg"]).verify() == []
