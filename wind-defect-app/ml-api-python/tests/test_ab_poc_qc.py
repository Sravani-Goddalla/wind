"""Human QC of the imported GAN erosion boxes (A/B POC, POC_DEMO only)."""
import hashlib
import json
import os
import re
import subprocess

import pytest

from gan import synthetic_labels as sl
from gan import yolo_retrain as yr
from gan.poc import ab_poc as ab
from gan.poc import ab_poc_qc as qc

from test_ab_poc import NAMES, NODE, _dump, _review_export, exp, inputs  # noqa: F401  (fixtures)

BIG = {"class": "erosion", "x1": 10, "y1": 10, "x2": 200, "y2": 220}     # 66% of the image: flagged
SMALL = {"class": "erosion", "x1": 60, "y1": 70, "x2": 100, "y2": 100}


@pytest.fixture
def labelled(exp, tmp_path):
    """Three GAN images with human boxes, all noted 'Image is unclear' except the third (small box, clear note)."""
    root = exp["root"]
    ab.import_gan_review(root, _dump(tmp_path, _review_export(root)))
    rec = ab.latest_record(os.path.join(root, "gan_review", "human_review"), "review")
    man = json.load(open(os.path.join(root, "gan_review", "review_manifest.json")))
    ex = {"schema": 1, "kind": "AB_POC_GAN_BOXES", "experiment_id": man["experiment_id"], "partition": "gan",
          "manifest_sha256": man["manifest_sha256"] + ":" + str(rec["record"]), "reviewer": "Sravani Goddalla", "exported_at": "2026-02-01T11:00:00Z",
          "complete": True, "items": [
              {"id": rec["selected"][0], "status": "HAS_LABELS", "boxes": [BIG], "notes": "Image is unclear"},
              {"id": rec["selected"][1], "status": "HAS_LABELS", "boxes": [BIG, SMALL], "notes": "Image is unclear"},
              {"id": rec["selected"][2], "status": "HAS_LABELS", "boxes": [SMALL], "notes": "clear erosion patch"}]}
    ab.import_gan_boxes(root, _dump(tmp_path, ex, "gb.json"), NAMES)
    return root, rec["selected"]


def _qc_export(root, decisions, reviewer="Sravani Goddalla", **over):
    metas = qc._label_metas(root)
    man = ab.load_manifest(root)
    items = []
    for m in metas:
        d = decisions[m["id"]]
        items.append({"id": m["id"], "decision": d[0], "notes": d[1] if len(d) > 1 else "", "boxes": d[2] if len(d) > 2 else []})
    ex = {"schema": 1, "kind": "AB_POC_GAN_QC", "experiment_id": man["experiment_id"], "manifest_sha256": qc.qc_binding(metas),
          "reviewer": reviewer, "exported_at": "2026-02-02T09:00:00Z", "items": items}
    ex.update(over)
    return ex


def _page_cfg(root):
    page = open(os.path.join(root, "gan_qc", "index.html"), encoding="utf-8").read()
    return json.loads(re.search(r"const CFG=(\{.*?\});\n/\*QC_CORE_START\*/", page, re.S).group(1).replace("<\\/", "</")), page


def _tree_hashes(root, sub):
    out = {}
    for dp, _, fs in os.walk(os.path.join(root, sub)):
        for f in fs:
            out[os.path.join(dp, f)] = hashlib.sha256(open(os.path.join(dp, f), "rb").read()).hexdigest()
    return out


def test_all_flagged_labels_start_blocked(labelled):
    root, _ = labelled
    metas = qc._label_metas(root)
    flagged = [m for m in metas if m["qc"]["status"] == "QC_REVIEW_REQUIRED"]
    assert len(flagged) == 2 and len(metas) == 3
    bad = yr.validate_poc_items([dict(m, image=os.path.join(root, m["image"])) for m in flagged])
    assert bad and all("QC_REVIEW_REQUIRED" in b for b in bad)


def test_page_shows_every_required_fact_and_preselects_nothing(labelled):
    root, sel = labelled
    assert qc.build_gan_qc(root)["images"] == 3
    cfg, page = _page_cfg(root)
    assert cfg["decisions"] == ["ACCEPT_LABELS", "REJECT_LABELS", "NEEDS_BOX_CORRECTION"]
    by = {i["id"]: i for i in cfg["items"]}
    a = by[sel[1]]
    assert a["crop_id"].startswith("CRP-") and a["n_boxes"] == 2 and a["largest_area_pct"] == 60.9
    assert a["note"] == "Image is unclear" and "../gan_review/images/source/" in a["src_rel"] and "../gan_review/images/output/" in a["out_rel"]
    assert "checked" not in page.split("<script>")[0] and "selected" not in page.split("<script>")[0]
    assert "predict" not in json.dumps(cfg).lower()
    for needle in ("Original healthy source", "Crop ID", "Largest box", "Existing note", "NEEDS_BOX_CORRECTION", "never modified"):
        assert needle in page
    with pytest.raises(FileExistsError):
        qc.build_gan_qc(root)


def test_import_accepts_corrects_rejects_and_leaves_the_originals_alone(labelled, tmp_path):
    root, sel = labelled
    before_out = _tree_hashes(root, os.path.join("gan_review", "images"))
    before_lab = _tree_hashes(root, "gan_labels")
    fixed = {"class": "erosion", "x1": 40, "y1": 50, "x2": 120, "y2": 120}
    ex = _qc_export(root, {sel[0]: ("ACCEPT_LABELS",), sel[1]: ("NEEDS_BOX_CORRECTION", "box was too big", [fixed]), sel[2]: ("REJECT_LABELS", "no erosion visible")})
    rec = qc.import_gan_qc(root, _dump(tmp_path, ex), NAMES)
    assert rec["accepted"] == [sel[0]] and rec["corrected"] == [sel[1]] and rec["rejected"] == [sel[2]]
    assert rec["final_usable"] == sorted([sel[0], sel[1]]) and rec["final_erosion_boxes"] == 1 + 1
    assert _tree_hashes(root, os.path.join("gan_review", "images")) == before_out and _tree_hashes(root, "gan_labels") == before_lab
    final = qc.final_gan_items(root)
    assert {i["id"] for i in final} == {sel[0], sel[1]}
    for i in final:
        assert i["qc"]["decision"] == "ACCEPTED_BY_HUMAN" and i["qc"]["decided_by"] == "Sravani Goddalla"
        assert i["training_use"] == "ALLOWED_IN_MODEL_B_ONLY" and i["authoritative"] is False and i["production_use_allowed"] is False
        txt = open(os.path.join(root, i["label"]), encoding="utf-8").read()
        assert sl.validate_yolo_text(txt, n_classes=5, expected_class_id=2)
        assert hashlib.sha256(txt.encode()).hexdigest() == i["label_sha256"]
        assert yr.validate_poc_items([dict(i, image=os.path.join(root, i["image"]))]) == []
    cor = {i["id"]: i for i in final}[sel[1]]
    assert cor["boxes_px_256"] == [{"x1": 40.0, "y1": 50.0, "x2": 120.0, "y2": 120.0}] and cor["qc"]["decision_basis"] == "CORRECTED_BY_HUMAN"
    assert cor["provenance"]["original_boxes_px_256"] and cor["provenance"]["boxes_corrected_by"] == "Sravani Goddalla"
    assert not os.path.exists(os.path.join(root, "gan_labels_final", sel[2] + ".txt"))       # rejected: excluded from Dataset B
    with pytest.raises(ab.AbPocError, match="write-once"):
        qc.import_gan_qc(root, _dump(tmp_path, ex, "again.json"), NAMES)
    st = ab.status(root)["gan_qc"]
    assert st["final_usable"] == rec["final_usable"] and st["final_erosion_boxes"] == 2


@pytest.mark.parametrize("mutate,needle", [
    (lambda ex, s: ex["items"][2].update(decision="REJECT_LABELS", notes="  "), "note is required"),
    (lambda ex, s: ex["items"][0].update(decision="NEEDS_BOX_CORRECTION", boxes=[]), "requires redrawn boxes"),
    (lambda ex, s: ex["items"][0].update(decision="NEEDS_BOX_CORRECTION", boxes=[{"class": "erosion", "x1": 0, "y1": 0, "x2": 300, "y2": 40}]), "outside the 256 px"),
    (lambda ex, s: ex["items"][0].update(decision="NEEDS_BOX_CORRECTION", boxes=[{"class": "erosion", "x1": 5, "y1": 5, "x2": 7, "y2": 40}]), "smaller than"),
    (lambda ex, s: ex["items"][0].update(decision="NEEDS_BOX_CORRECTION", boxes=[{"class": "crack", "x1": 5, "y1": 5, "x2": 70, "y2": 40}]), "class must be erosion"),
    (lambda ex, s: ex["items"][0].update(boxes=[{"class": "erosion", "x1": 5, "y1": 5, "x2": 70, "y2": 40}]), "only allowed with NEEDS_BOX_CORRECTION"),
    (lambda ex, s: ex["items"][0].update(decision="MAYBE"), "invalid decision"),
    (lambda ex, s: ex["items"][0].update(training_eligible=True), "cannot set"),
    (lambda ex, s: ex.update(items=ex["items"][:2]), "no QC decision for 1"),
    (lambda ex, s: ex["items"].append(dict(ex["items"][0])), "duplicate item"),
    (lambda ex, s: ex.update(reviewer="auto"), "named person"),
    (lambda ex, s: ex.update(manifest_sha256="0" * 64), "does not belong"),
    (lambda ex, s: ex.update(exported_at="yesterday"), "ISO"),
])
def test_bad_qc_exports_are_refused_and_write_nothing(labelled, tmp_path, mutate, needle):
    root, sel = labelled
    ex = _qc_export(root, {s: ("ACCEPT_LABELS",) for s in sel})
    mutate(ex, sel)
    with pytest.raises(ab.AbPocError, match=needle):
        qc.import_gan_qc(root, _dump(tmp_path, ex), NAMES)
    assert not os.path.exists(os.path.join(root, "gan_labels_final")) and not os.path.exists(os.path.join(root, "gan_qc", "records"))
    assert qc.final_gan_items(root) == []


def test_a_changed_cyclegan_output_blocks_the_import(labelled, tmp_path):
    root, sel = labelled
    m = qc._label_metas(root)[0]
    p = os.path.join(root, m["image"])
    os.chmod(p, 0o666)
    with open(p, "ab") as f:
        f.write(b"x")
    with pytest.raises(ab.AbPocError, match="missing or changed"):
        qc.import_gan_qc(root, _dump(tmp_path, _qc_export(root, {s: ("ACCEPT_LABELS",) for s in sel})), NAMES)


def test_all_rejected_leaves_no_usable_gan_image(labelled, tmp_path):
    root, sel = labelled
    rec = qc.import_gan_qc(root, _dump(tmp_path, _qc_export(root, {s: ("REJECT_LABELS", "unclear") for s in sel})), NAMES)
    assert rec["final_usable"] == [] and rec["final_erosion_boxes"] == 0 and qc.final_gan_items(root) == []


NODE_RUN = (
    "const fs=require('fs');(0,eval)(fs.readFileSync(process.argv[2],'utf8'));const cfg=JSON.parse(fs.readFileSync(process.argv[3],'utf8'));"
    "const sc=JSON.parse(fs.readFileSync(process.argv[4],'utf8'));const ann={};"
    "cfg.items.forEach(it=>{ann[it.id]={decision:null,notes:'',boxes:[]};});"
    "Object.keys(sc.scenario).forEach(id=>{const s=sc.scenario[id],a=ann[id];if(s.decision){a.decision=s.decision;}a.notes=s.notes||'';"
    "(s.drags||[]).forEach(d=>{const b=qBox(d[0],d[1],d[2],d[3],256);if(qBoxOk(b,cfg.min_box_px)){a.boxes.push(b);}});});"
    "console.log(JSON.stringify({problems:qcProblems(cfg,ann,sc.reviewer),out:qcExport(cfg,ann,sc.reviewer,'2026-02-03T08:00:00.000Z')}));")


def _node(root, scenario, reviewer, tmp_path):
    cfg, page = _page_cfg(root)
    (tmp_path / "core.js").write_text(page[page.index("/*QC_CORE_START*/"): page.index("/*QC_CORE_END*/") + 15], encoding="utf-8")
    (tmp_path / "cfg.json").write_text(json.dumps(cfg), encoding="utf-8")
    (tmp_path / "sc.json").write_text(json.dumps({"scenario": scenario, "reviewer": reviewer}), encoding="utf-8")
    (tmp_path / "run.js").write_text(NODE_RUN, encoding="utf-8")
    r = subprocess.run([NODE, str(tmp_path / "run.js"), str(tmp_path / "core.js"), str(tmp_path / "cfg.json"), str(tmp_path / "sc.json")],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout), cfg


@pytest.mark.skipif(NODE is None, reason="node is not installed")
def test_page_logic_requires_a_decision_a_reject_note_a_redraw_and_imports_cleanly(labelled, tmp_path):
    root, sel = labelled
    qc.build_gan_qc(root)
    res, cfg = _node(root, {}, "Sravani Goddalla", tmp_path)
    assert len(res["problems"]) == 3 and all(p.startswith("No decision") for p in res["problems"])      # nothing pre-selected
    assert _node(root, {}, "bot", tmp_path)[0]["problems"][0] == "Enter your full name as reviewer."
    ids = [i["id"] for i in cfg["items"]]
    sc = {ids[0]: {"decision": "REJECT_LABELS", "notes": " "}, ids[1]: {"decision": "NEEDS_BOX_CORRECTION"}, ids[2]: {"decision": "ACCEPT_LABELS"}}
    probs = _node(root, sc, "Sravani Goddalla", tmp_path)[0]["problems"]
    assert len(probs) == 2 and any("note is required" in p for p in probs) and any("Redraw at least one" in p for p in probs)
    sc = {ids[0]: {"decision": "REJECT_LABELS", "notes": "blurred"}, ids[1]: {"decision": "NEEDS_BOX_CORRECTION", "drags": [[200, 120, 40, 50], [1, 1, 3, 3]]},
          ids[2]: {"decision": "ACCEPT_LABELS", "drags": [[5, 5, 60, 60]]}}
    res = _node(root, sc, "Sravani Goddalla", tmp_path)[0]
    assert res["problems"] == []
    out = {i["id"]: i for i in res["out"]["items"]}
    assert out[ids[1]]["boxes"] == [{"class": "erosion", "x1": 40, "y1": 50, "x2": 200, "y2": 120}]       # reversed drag normalised, 2 px box dropped
    assert out[ids[2]]["boxes"] == [] and out[ids[0]]["boxes"] == []                                    # stray boxes are never exported unless correcting
    rec = qc.import_gan_qc(root, _dump(tmp_path, res["out"], "js.json"), NAMES)
    assert len(rec["rejected"]) == 1 and len(rec["corrected"]) == 1 and len(rec["accepted"]) == 1


def test_dataset_freeze_lists_identical_real_data_and_only_accepted_gan_for_b(labelled, tmp_path, monkeypatch):
    from test_ab_poc import _real_export, _erosion_everywhere
    root, sel = labelled
    with pytest.raises(ab.AbPocError) as e:
        qc.freeze_datasets(root)
    assert e.value.code == "SPLIT_NOT_FROZEN"
    monkeypatch.setitem(ab.TARGETS, "eval_min", 3)
    monkeypatch.setitem(ab.TARGETS, "train_min", 3)
    ab.import_real(root, _dump(tmp_path, _real_export(root, "eval", _erosion_everywhere), "e.json"), NAMES)
    ab.import_real(root, _dump(tmp_path, _real_export(root, "train", _erosion_everywhere), "t.json"), NAMES)
    tab = ab._rj(os.path.join(root, "real_selection", "selection_proposal.json"))["frame_table"]
    ab.freeze(root, tab, NAMES)
    with pytest.raises(ab.AbPocError) as e:
        qc.freeze_datasets(root)
    assert e.value.code == "GAN_QC_MISSING"
    qc.import_gan_qc(root, _dump(tmp_path, _qc_export(root, {sel[0]: ("ACCEPT_LABELS",), sel[1]: ("ACCEPT_LABELS",), sel[2]: ("REJECT_LABELS", "blurred")})), NAMES)
    fz = qc.freeze_datasets(root)
    assert fz["dataset_A"]["real_training"] == fz["dataset_B"]["real_training"] and fz["dataset_A"]["gan_training"] == []
    assert sorted(g["id"] for g in fz["dataset_B"]["gan_training"]) == sorted(sel[:2]) and all(fz["checks"].values())
    assert fz["yolo_training_started"] is False and fz["production_use_allowed"] is False
    assert fz["totals"]["gan_images_B"] == 2 and fz["totals"]["gan_erosion_boxes_B"] == 3
    with pytest.raises(ab.AbPocError, match="already frozen"):
        qc.freeze_datasets(root)


def test_dataset_freeze_refuses_when_every_gan_image_was_rejected(labelled, tmp_path, monkeypatch):
    from test_ab_poc import _real_export, _erosion_everywhere
    root, sel = labelled
    monkeypatch.setitem(ab.TARGETS, "eval_min", 3)
    monkeypatch.setitem(ab.TARGETS, "train_min", 3)
    ab.import_real(root, _dump(tmp_path, _real_export(root, "eval", _erosion_everywhere), "e.json"), NAMES)
    ab.import_real(root, _dump(tmp_path, _real_export(root, "train", _erosion_everywhere), "t.json"), NAMES)
    ab.freeze(root, ab._rj(os.path.join(root, "real_selection", "selection_proposal.json"))["frame_table"], NAMES)
    qc.import_gan_qc(root, _dump(tmp_path, _qc_export(root, {s: ("REJECT_LABELS", "unclear") for s in sel})), NAMES)
    with pytest.raises(ab.AbPocError) as e:
        qc.freeze_datasets(root)
    assert e.value.code == "NO_ACCEPTED_GAN_IMAGE"
