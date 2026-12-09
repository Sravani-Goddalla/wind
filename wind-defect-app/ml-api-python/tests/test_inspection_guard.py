"""US-GAN-05 inspection guard: synthetic images never reach inspection results or reports.

main.py is imported with a FAKE inference module (no YOLO is loaded or run) inside a throw-away working folder, so
its real routes are exercised over HTTP. The real-repository checks at the end are READ-ONLY."""
import hashlib
import importlib
import json
import os
import shutil
import sys
import types

import numpy as np
import pytest

import gan_curation as gc
from conftest import sha_file, write_png
from gan import inspection_guard as ig
from gan import synthetic_registry as sr
from test_synthetic_registry import make_poc_run, tree
from test_gan_jobs import flaky_req, flaky_runner

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeModel:
    calls = []

    def __init__(self, *a, **k):
        pass

    def process_single_image(self, path, **kw):
        FakeModel.calls.append(path)
        return {"summary": {"total_anomalies": 0}, "components": [], "anomalies": [], "associations": []}

    def draw_combined_results(self, path, result, out):
        open(out, "wb").write(b"annotated")


@pytest.fixture
def reg_world(gan_env, tmp_path):
    m = flaky_runner(gan_env).execute(flaky_req(quantity=2))
    poc_root, poc_img = make_poc_run(tmp_path / "poc")
    reg = sr.build_registry(synthetic_root=gan_env.root, poc_root=poc_root)
    syn = next(r for r in reg.records if r["kind"] == "procedural-v2")
    real_png = open(gan_env.frames[0], "rb").read()
    return reg, open(syn["image_path"], "rb").read(), open(poc_img, "rb").read(), real_png


@pytest.fixture
def api(reg_world, tmp_path, monkeypatch):
    reg = reg_world[0]
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    from model_fixtures import bootstrapped_registry  # US-GAN-08: main.py now starts only from a verified active.json
    mreg, _, _ = bootstrapped_registry(tmp_path / "model_registry")
    monkeypatch.setenv("MODEL_REGISTRY_DIR", mreg.root)
    fake = types.ModuleType("advanced_combined_inference")
    fake.AdvancedCombinedWindTurbineInference = FakeModel
    monkeypatch.setitem(sys.modules, "advanced_combined_inference", fake)
    sys.modules.pop("main", None)
    main = importlib.import_module("main")
    monkeypatch.setattr(main, "create_pdf_report", lambda result, img, pdf: open(pdf, "wb").write(b"%PDF-test"))
    monkeypatch.setattr(ig, "build_registry", lambda *a, **k: reg)
    FakeModel.calls = []
    from fastapi.testclient import TestClient
    yield TestClient(main.app), main, work
    sys.modules.pop("main", None)


def written(work):
    return sorted(os.path.relpath(os.path.join(a, f), work) for a, _, fs in os.walk(work) for f in fs)


# ------------------------------------------------------------------ check_upload
def test_check_upload_rules(reg_world):
    reg, syn, poc, real = reg_world
    r = ig.check_upload(syn, "DJI_0001.png", reg)
    assert r["error_code"] == "SYNTHETIC_IMAGE_REJECTED" and r["reason"] == "REGISTRY_SHA256" and r["synthetic_id"]
    assert ig.check_upload(b"random bytes", "syn_20261104_x_0001.jpg", reg)["reason"] == "SYNTHETIC_FILENAME"
    assert ig.check_upload(b"random bytes", "testA_x__cyclegan_fakeB.png", reg)["reason"] == "CYCLEGAN_POC_FILENAME"
    assert ig.check_upload(poc, "innocent.png", reg)["reason"] == "REGISTRY_SHA256"
    assert ig.check_upload(real, "vlcsnap-2025-09-30-16h39m29s298.png", reg) is None
    for ok in ("synopsis.png", "DJI_syntax.jpg", "blade_fake.png"):
        assert ig.check_upload(b"x", ok, reg) is None, ok
    assert ig.rejection_body() == {"error": "Synthetic images cannot be used for turbine inspection",
                                   "error_code": "SYNTHETIC_IMAGE_REJECTED"}


# ------------------------------------------------------------------ /predict and /bulk_predict
@pytest.mark.parametrize("which,name", [("syn", "DJI_0001.png"), ("real", "syn_20261104_225826_e96ff7_0001.png"),
                                        ("poc", "frame.png"), ("real", "testA_x__cyclegan_fakeB.png")])
def test_predict_rejects_synthetic_before_anything(api, reg_world, which, name):
    client, main, work = api
    data = {"syn": reg_world[1], "poc": reg_world[2], "real": reg_world[3]}[which]
    before = written(work)
    r = client.post("/predict", files={"file": (name, data, "image/png")})
    assert r.status_code == 422 and r.json() == ig.rejection_body()
    assert FakeModel.calls == []  # model inference never invoked
    assert written(work) == before  # no upload, annotated image, PDF or results_log.json written
    assert not os.path.exists(work / "results_log.json")


def test_predict_accepts_genuine_real_upload(api, reg_world):
    client, main, work = api
    r = client.post("/predict", files={"file": ("vlcsnap-real.png", reg_world[3], "image/png")})
    assert r.status_code == 200 and len(FakeModel.calls) == 1
    log = json.load(open(work / "results_log.json"))
    assert len(log) == 1 and log[0]["session_id"] == r.json()["session_id"]
    saved = os.path.join(main.OUTPUT_DIR, r.json()["session_id"], "vlcsnap-real.png")
    assert open(saved, "rb").read() == reg_world[3]  # identical bytes reach the unchanged inference path


def test_bulk_predict_rejects_whole_request_with_any_synthetic(api, reg_world):
    client, main, work = api
    before = written(work)
    r = client.post("/bulk_predict", files=[("files", ("a.png", reg_world[3], "image/png")),
                                             ("files", ("b.png", reg_world[1], "image/png"))])
    assert r.status_code == 422 and r.json()["error_code"] == "SYNTHETIC_IMAGE_REJECTED" and r.json()["rejected_files"] == ["b.png"]
    assert FakeModel.calls == [] and written(work) == before
    r = client.post("/bulk_predict", files=[("files", ("a.png", reg_world[3], "image/png"))])
    assert r.status_code == 200 and len(FakeModel.calls) == 1


# ------------------------------------------------------------------ historical results
def _history(work, reg_world):
    """Stored history: real, synthetic-by-name, real, synthetic-by-content (innocent name), real, synthetic stored under
    an extension-less hash-like name."""
    out = work / "outputs_new"
    entries = []
    for sid, fname, data in (("upload_1_real_a.png", "real_a.png", reg_world[3]),
                             ("upload_2_syn_20261104_x_0001.jpg", "syn_20261104_x_0001.jpg", b"legacy synthetic"),
                             ("upload_3", "real_b.png", reg_world[3] + b"\x00"),
                             ("upload_4", "DJI_0001.png", reg_world[1]),
                             ("upload_5", "real_c.png", reg_world[3] + b"\x01"),
                             ("upload_6", "2b6add1c56dd1603c3cf64ed34727554", reg_world[1])):
        (out / sid).mkdir(parents=True)
        (out / sid / fname).write_bytes(data)
        (out / sid / f"{sid}_annotated.jpg").write_bytes(b"annotated")
        (out / sid / f"{sid}_report.pdf").write_bytes(b"%PDF")
        entries.append({"session_id": sid, "summary": {}, "components": [], "anomalies": [], "associations": [],
                        "output_paths": {"annotated_image_rel": f"outputs_new/{sid}/{sid}_annotated.jpg",
                                         "pdf_report_rel": f"outputs_new/{sid}/{sid}_report.pdf"}})
    json.dump(entries, open(work / "results_log.json", "w"))
    json.dump(entries[:2], open(work / "reports.json", "w"))
    return entries


def test_all_results_hides_synthetic_history_and_keeps_order(api, reg_world):
    client, main, work = api
    entries = _history(work, reg_world)
    before = sha_file(str(work / "results_log.json"))
    r = client.get("/all_results")
    assert r.status_code == 200
    assert [e["session_id"] for e in r.json()] == ["upload_1_real_a.png", "upload_3", "upload_5"]
    assert sha_file(str(work / "results_log.json")) == before  # stored history is not modified
    rep = ig.filter_results(entries, main.OUTPUT_DIR, reg_world[0])
    assert rep["stored"] == 6 and rep["hidden"] == 3 and len(rep["visible"]) == 3
    assert rep["hidden_reasons"] == {"SYNTHETIC_FILENAME": 1, "SESSION_CONTAINS_SYNTHETIC_IMAGE": 2}
    assert [e["session_id"] for e in client.get("/get_reports").json()] == ["upload_1_real_a.png"]


def test_synthetic_session_outputs_are_not_served(api, reg_world):
    client, main, work = api
    _history(work, reg_world)
    for p in ("upload_2_syn_20261104_x_0001.jpg/upload_2_syn_20261104_x_0001.jpg_report.pdf",
              "upload_4/upload_4_report.pdf", "upload_4/upload_4_annotated.jpg", "upload_4/DJI_0001.png",
              "outputs_new/upload_4/upload_4_report.pdf", "upload_1_real_a.png/../upload_4/upload_4_report.pdf",
              "upload_6/upload_6_report.pdf", "upload_6/2b6add1c56dd1603c3cf64ed34727554"):
        r = client.get(f"/outputs_new/{p}")
        assert r.status_code == 404 and r.json() == {"error": "File not found"}, p
        assert "work" not in r.text and "upload_4" not in r.text
    r = client.get("/outputs_new/upload_3/upload_3_report.pdf")
    assert r.status_code == 200 and r.content == b"%PDF"
    assert os.path.isfile(work / "outputs_new" / "upload_4" / "upload_4_report.pdf")  # kept on disk


def test_synthetic_sessions_cannot_be_reported_or_tagged(api, reg_world):
    client, main, work = api
    _history(work, reg_world)
    before = (sha_file(str(work / "results_log.json")), sha_file(str(work / "reports.json")))
    for sid in ("upload_4", "upload_2_syn_20261104_x_0001.jpg"):
        assert client.post("/report_issue", data={"session_id": sid, "reason": "x"}).json() == {"error": "Session not found"}
        assert client.post("/tag_supervisor", data={"session_id": sid, "supervisor": "s", "comment": "c"}).json() == {
            "error": "Session not found"}
    assert (sha_file(str(work / "results_log.json")), sha_file(str(work / "reports.json"))) == before
    assert not os.path.exists(work / "supervisors.json")


def test_main_routes_call_the_guard():
    src = open(os.path.join(HERE, "main.py"), encoding="utf-8").read()
    assert "from gan import inspection_guard" in src
    for needle in ("inspection_guard.check_upload(data, file.filename)", "inspection_guard.check_upload(data, f.filename)",
                   "inspection_guard.customer_visible_results(load_json(RESULTS_FILE), OUTPUT_DIR)",
                   "inspection_guard.output_path_is_synthetic(OUTPUT_DIR, normalized)"):
        assert needle in src, needle
    pred = src[src.index("async def predict"):src.index("async def bulk_predict")]
    assert pred.index("check_upload") < pred.index("os.makedirs") < pred.index("process_single_image")
    bulk = src[src.index("async def bulk_predict"):src.index("@app.get(\"/progress\")")]
    assert bulk.index("check_upload") < bulk.index("os.makedirs") < bulk.index("process_single_image")


# ------------------------------------------------------------------ real repository (READ-ONLY)
def test_real_history_filtering_is_dynamic_and_read_only():
    log_p, out_dir = os.path.join(HERE, "results_log.json"), os.path.join(HERE, "outputs_new")
    before = (sha_file(log_p), tree(out_dir))
    entries = json.load(open(log_p, encoding="utf-8"))
    rep = ig.filter_results(entries, out_dir)
    by_name = sum(1 for e in entries if "syn_" in e["session_id"].lower())
    assert rep["stored"] == len(entries) and rep["hidden"] >= by_name > 0
    assert len(rep["visible"]) == rep["stored"] - rep["hidden"]
    visible_ids = [e["session_id"] for e in rep["visible"]]
    assert visible_ids == [e["session_id"] for e in entries if e["session_id"] in set(visible_ids)]  # order kept
    assert all("syn_" not in s.lower() for s in visible_ids)
    assert (sha_file(log_p), tree(out_dir)) == before
