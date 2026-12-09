"""US-GAN-08 detection-to-model-version traceability in main.py. A FAKE inference module is injected (no YOLO is loaded or
run); the service starts from an isolated, bootstrapped registry. Historical files are never rewritten."""
import importlib
import json
import os
import re
import sys
import types
import zlib

import cv2
import numpy as np
import pytest

from conftest import sha_file, write_png
from gan import active_model
from gan import inspection_guard as ig
from gan import synthetic_registry as sr
from model_fixtures import bootstrapped_registry

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FakeModel:
    calls = []

    def __init__(self, components_model_path=None, anomaly_model_path=None, **kw):
        FakeModel.paths = {"components": components_model_path, "anomaly": anomaly_model_path}

    def process_single_image(self, path, **kw):
        FakeModel.calls.append(path)
        an = {"bbox": [1, 1, 20, 20], "class": "erosion", "confidence": 0.81}
        comp = {"bbox": [0, 0, 60, 60], "class": "blade", "confidence": 0.9}
        return {"summary": {"total_anomalies": 1, "total_components": 1, "associated_anomalies": 1,
                            "unassociated_anomalies": 0, "association_methods": {}},
                "components": [comp], "anomalies": [an], "associations": [{"anomaly": an, "component": comp}]}

    def draw_combined_results(self, path, result, out):
        cv2.imwrite(out, np.full((40, 60, 3), 120, np.uint8))


def _import_main(monkeypatch, work, registry_root):
    monkeypatch.chdir(work)
    monkeypatch.setenv("MODEL_REGISTRY_DIR", registry_root)
    fake = types.ModuleType("advanced_combined_inference")
    fake.AdvancedCombinedWindTurbineInference = FakeModel
    monkeypatch.setitem(sys.modules, "advanced_combined_inference", fake)
    sys.modules.pop("main", None)
    return importlib.import_module("main")


@pytest.fixture
def api(tmp_path, monkeypatch):
    reg, a, c = bootstrapped_registry(tmp_path / "mreg")
    work = tmp_path / "work"
    work.mkdir()
    main = _import_main(monkeypatch, work, reg.root)
    empty = sr.SyntheticRegistry([], {})
    monkeypatch.setattr(ig, "build_registry", lambda *a, **k: empty)
    FakeModel.calls = []
    from fastapi.testclient import TestClient
    yield TestClient(main.app), main, work, reg, a, c
    sys.modules.pop("main", None)


def _pdf_text(path):
    raw = open(path, "rb").read()
    out = b""
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", raw, re.S):
        try:
            out += zlib.decompress(m.group(1))
        except zlib.error:
            out += m.group(1)
    return out.decode("latin-1")


def test_service_loads_the_verified_active_weights(api):
    client, main, work, reg, a, c = api
    assert FakeModel.paths == {"components": os.path.abspath(c), "anomaly": os.path.abspath(a)}
    r = client.get("/model_version").json()
    assert r["activation_policy"] == "SERVICE_RESTART_ONLY" and r["registry"] == "production"
    assert r["models"]["anomaly"] == {"version_id": reg.active()["active"]["anomaly"], "weights_sha256": sha_file(a),
                                      "weights_file": "anomaly_base.pt"}
    assert "weights_path" not in json.dumps(r)  # no file-system paths are exposed


def test_new_inspection_records_carry_model_version_and_weights_hash(api):
    client, main, work, reg, a, c = api
    img = np.random.default_rng(1).integers(0, 255, (60, 80, 3), dtype=np.uint8)
    ok, buf = cv2.imencode(".png", img)
    r = client.post("/predict", files={"file": ("vlcsnap-real.png", buf.tobytes(), "image/png")})
    assert r.status_code == 200
    body = r.json()
    av, cv = reg.active()["active"]["anomaly"], reg.active()["active"]["components"]
    assert body["model_versions"]["anomaly"]["version_id"] == av and body["model_versions"]["components"]["version_id"] == cv
    assert body["anomalies"][0]["model_version"] == av and body["anomalies"][0]["model_weights_sha256"] == sha_file(a)
    assert body["components"][0]["model_version"] == cv and body["components"][0]["model_weights_sha256"] == sha_file(c)
    stored = json.load(open(work / "results_log.json"))[-1]
    assert stored["model_versions"] == body["model_versions"] and stored["anomalies"][0]["model_version"] == av
    pdf = os.path.join(main.OUTPUT_DIR, body["session_id"], f"{body['session_id']}_report.pdf")
    assert f"Model versions: anomaly {av} | components {cv}" in _pdf_text(pdf)  # PDF footer


def test_historical_results_are_unrecorded_legacy_at_response_time_only(api):
    client, main, work, reg, a, c = api
    hist = [{"session_id": "upload_1", "summary": {}, "components": [], "anomalies": [], "associations": [], "output_paths": {}},
            {"session_id": "upload_2", "summary": {}, "components": [], "anomalies": [], "associations": [], "output_paths": {},
             "model_versions": {"anomaly": {"version_id": "anomaly-x"}}}]
    (work / "results_log.json").write_text(json.dumps(hist))
    (work / "reports.json").write_text(json.dumps(hist[:1]))
    before = (sha_file(str(work / "results_log.json")), sha_file(str(work / "reports.json")))
    out = client.get("/all_results").json()
    assert out[0]["model_versions"] == "UNRECORDED_LEGACY" and out[0]["model_version_status"] == "UNRECORDED_LEGACY"
    assert out[1]["model_version_status"] == "RECORDED" and out[1]["model_versions"]["anomaly"]["version_id"] == "anomaly-x"
    assert client.get("/get_reports").json()[0]["model_versions"] == "UNRECORDED_LEGACY"
    assert (sha_file(str(work / "results_log.json")), sha_file(str(work / "reports.json"))) == before


def test_startup_is_refused_when_weights_do_not_verify(tmp_path, monkeypatch):
    reg, a, c = bootstrapped_registry(tmp_path / "mreg")
    work = tmp_path / "work"
    work.mkdir()
    with open(a, "ab") as f:
        f.write(b"tampered")
    with pytest.raises(active_model.ActiveModelError, match="REFUSING MODEL STARTUP: weights SHA-256"):
        _import_main(monkeypatch, work, reg.root)
    os.remove(c)
    with pytest.raises(active_model.ActiveModelError, match="REFUSING MODEL STARTUP"):
        active_model.resolve_active(reg.root)
    with pytest.raises(active_model.ActiveModelError, match="no production model registry"):
        active_model.resolve_active(str(tmp_path / "missing"))
    sys.modules.pop("main", None)


def test_poc_registry_can_never_start_the_service(tmp_path):
    from gan import model_registry as mr
    reg, a, c = bootstrapped_registry(tmp_path / "poc", mode=mr.POC_DEMO)
    with pytest.raises(active_model.ActiveModelError, match="is POC_DEMO, not PRODUCTION"):
        active_model.resolve_active(reg.root)


def test_main_has_no_hard_coded_weight_loading_and_no_reload_endpoint():
    src = open(os.path.join(HERE, "main.py"), encoding="utf-8").read()
    assert 'anomaly_model_path=ACTIVE_MODELS["anomaly"]["weights_path"]' in src
    assert 'components_model_path=ACTIVE_MODELS["components"]["weights_path"]' in src
    assert 'model_path="best_data_patch_v8s.pt"' not in src and 'model_path="parts_model.pt"' not in src
    routes = re.findall(r'@app\.(?:get|post|put|patch)\("([^"]+)"', src)
    assert routes and not [r for r in routes if "reload" in r.lower() or "activate" in r.lower()]  # restart-only activation
    assert "resolve_active(" in src.split("model = AdvancedCombinedWindTurbineInference")[0]  # verified before loading


def test_database_is_not_written_by_the_inspection_api():
    """No current code writes winddefects.db; any future writer must store model_version (US-GAN-08)."""
    for f in ("main.py",):
        src = open(os.path.join(HERE, f), encoding="utf-8").read()
        assert "sqlite3" not in src and "winddefects" not in src
    node = open(os.path.join(os.path.dirname(HERE), "backend-node", "index.js"), encoding="utf-8").read()
    assert not re.search(r"sqlite|winddefects|INSERT", node, re.I)
