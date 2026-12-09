"""US-GAN-08 model registry: bootstrap by reference, candidate registration, states, audit, atomic activation, rollback.
Throw-away registries with tiny fake weights; the real-registry checks are READ-ONLY."""
import json
import os

import pytest

import gan_curation as gc
from conftest import sha_file
from gan import model_registry as mr
from model_fixtures import bootstrapped_registry, fake_run, fake_weights

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REAL_A = ("best_data_patch_v8s.pt", "c9337dbfa5f229f51f2a81689681428113a78de930bd084a7968db43cf488a47")
REAL_C = ("parts_model.pt", "ed837966e80196e2826dbfbf8c95a351e2ed828dec7bc236883696cdb7ea6673")


def approve_directly(reg, vid, root):
    """Walk a candidate to APPROVED with a write-once approval record (registry-level test only)."""
    reg._set_status(vid, mr.COMPARED, report_id="r")
    reg._set_status(vid, mr.GATE_PASSED, gate_id="g")
    reg._set_status(vid, mr.APPROVED, approval_id="a")
    p = os.path.join(str(root), f"approval_{vid}.json")
    mr.write_once(p, {"candidate_version_id": vid, "decision": "APPROVE", "mode": reg.mode})
    return p


# ------------------------------------------------------------------ bootstrap
def test_bootstrap_by_reference_never_touches_the_weights(tmp_path):
    reg, a, c = bootstrapped_registry(tmp_path)
    before = (sha_file(a), os.stat(a).st_mtime_ns, sha_file(c))
    act = reg.active()
    assert act["active"] == {"anomaly": mr.version_id("anomaly", sha_file(a)), "components": mr.version_id("components", sha_file(c))}
    v = reg.get(act["active"]["anomaly"])
    assert v["weights_path"] == os.path.abspath(a) and v["source"] == "BOOTSTRAP_EXISTING_PRODUCTION" and v["status"] == "ACTIVE"
    assert v["provenance_status"].startswith("UNKNOWN") and act["activation_policy"] == "SERVICE_RESTART_ONLY"
    assert reg.bootstrap_existing("anomaly", a, sha_file(a), "x")["version_id"] == v["version_id"]  # idempotent
    assert (sha_file(a), os.stat(a).st_mtime_ns, sha_file(c)) == before
    assert sorted(os.listdir(os.path.dirname(a))) == ["anomaly_base.pt", "components_base.pt"]  # nothing copied next to them


def test_bootstrap_refuses_wrong_hash_and_a_second_baseline(tmp_path):
    w = fake_weights(tmp_path / "w.pt", b"x")
    reg = mr.ModelRegistry(str(tmp_path / "r"))
    with pytest.raises(mr.RegistryError, match="differs from the expected"):
        reg.bootstrap_existing("anomaly", w, "0" * 64, "op")
    reg.bootstrap_existing("anomaly", w, sha_file(w), "op")
    w2 = fake_weights(tmp_path / "w2.pt", b"y")
    with pytest.raises(mr.RegistryError, match="already exists"):
        reg.bootstrap_existing("anomaly", w2, sha_file(w2), "op")


# ------------------------------------------------------------------ candidates
def test_candidate_registration_binds_run_json_and_weights(tmp_path):
    reg, a, c = bootstrapped_registry(tmp_path)
    p, sha = fake_run(tmp_path / "runs" / "yr_1")
    v = reg.register_candidate(p, "op")
    assert v["status"] == "REGISTERED" and v["weights_sha256"] == sha and v["run_json_sha256"] == sha_file(p)
    assert v["version_id"] == mr.version_id("anomaly", sha) and v["source"] == "US-GAN-06_RUN"
    with pytest.raises(mr.RegistryError, match="already registered"):
        reg.register_candidate(p, "op")


def test_candidate_registration_refusals(tmp_path):
    reg, a, c = bootstrapped_registry(tmp_path)
    p, _ = fake_run(tmp_path / "runs" / "t", tamper=True)
    with pytest.raises(mr.RegistryError, match="tampered"):
        reg.register_candidate(p, "op")
    p, _ = fake_run(tmp_path / "runs" / "poc", content=b"poc", run_mode="POC_DEMO")
    with pytest.raises(mr.RegistryError, match="never be registered in the production"):
        reg.register_candidate(p, "op")
    p, _ = fake_run(tmp_path / "runs" / "chg", content=b"changed")
    with open(os.path.join(os.path.dirname(p), "trainer", "train", "weights", "best.pt"), "ab") as f:
        f.write(b"!")
    with pytest.raises(mr.RegistryError, match="changed since training"):
        reg.register_candidate(p, "op")


def test_illegal_transitions_are_refused(tmp_path):
    reg, a, c = bootstrapped_registry(tmp_path)
    p, sha = fake_run(tmp_path / "runs" / "yr_1")
    vid = reg.register_candidate(p, "op")["version_id"]
    with pytest.raises(mr.RegistryError, match="only an APPROVED"):
        reg.activate(vid, "op", str(tmp_path / "nope.json"))
    with pytest.raises(mr.RegistryError, match="not allowed"):
        reg._set_status(vid, mr.APPROVED)


# ------------------------------------------------------------------ audit
def test_audit_chain_detects_tampering(tmp_path):
    reg, a, c = bootstrapped_registry(tmp_path)
    assert reg.verify_audit() == [] and reg.status()["audit_events"] == 2
    lines = open(reg.audit_path).read().splitlines()
    ev = json.loads(lines[0])
    ev["operator"] = "someone else"
    lines[0] = json.dumps(ev)
    open(reg.audit_path, "w").write("\n".join(lines) + "\n")
    assert any("hash mismatch" in p for p in reg.verify_audit())


# ------------------------------------------------------------------ activation and rollback
def test_activation_is_atomic_keeps_previous_and_never_overwrites_baseline(tmp_path, monkeypatch):
    reg, a, c = bootstrapped_registry(tmp_path)
    base = reg.active()["active"]["anomaly"]
    p, sha = fake_run(tmp_path / "runs" / "yr_1")
    vid = reg.register_candidate(p, "op")["version_id"]
    appr = approve_directly(reg, vid, tmp_path)
    before = open(reg.active_path).read()
    real = mr._replace
    monkeypatch.setattr(mr, "_replace", lambda s, d: (_ for _ in ()).throw(OSError("simulated crash")) if d == reg.active_path else real(s, d))
    with pytest.raises(OSError, match="simulated crash"):
        reg.activate(vid, "op", appr)
    assert open(reg.active_path).read() == before and reg.get(vid)["status"] == "APPROVED"  # old pointer intact
    monkeypatch.setattr(mr, "_replace", real)
    a_sha = sha_file(a)
    out = reg.activate(vid, "op", appr)
    assert out == {"role": "anomaly", "active": vid, "previous_active": base, "takes_effect": "after service restart"}
    act = reg.active()
    assert act["active"]["anomaly"] == vid and act["previous_active"]["anomaly"] == base
    assert reg.get(base)["status"] == "RETIRED_AVAILABLE" and reg.get(vid)["status"] == "ACTIVE"
    assert sha_file(a) == a_sha and reg.get(vid)["weights_path"] != reg.get(base)["weights_path"]


def test_rollback_restores_the_previous_version(tmp_path):
    reg, a, c = bootstrapped_registry(tmp_path)
    base = reg.active()["active"]["anomaly"]
    p, _ = fake_run(tmp_path / "runs" / "yr_1")
    vid = reg.register_candidate(p, "op")["version_id"]
    reg.activate(vid, "op", approve_directly(reg, vid, tmp_path))
    with pytest.raises(mr.RegistryError, match="reason"):
        reg.rollback("anomaly", "op", "")
    out = reg.rollback("anomaly", "op", "candidate regression found in the field")
    assert out["active"] == base and out["rolled_back"] == vid
    act = reg.active()
    assert act["active"]["anomaly"] == base and act["previous_active"]["anomaly"] is None
    assert reg.get(base)["status"] == "ACTIVE" and reg.get(vid)["status"] == "ROLLED_BACK"
    with pytest.raises(mr.RegistryError, match="no previous"):
        reg.rollback("anomaly", "op", "again")
    assert reg.verify_audit() == []


def test_rollback_refuses_when_previous_weights_changed(tmp_path):
    reg, a, c = bootstrapped_registry(tmp_path)
    p, _ = fake_run(tmp_path / "runs" / "yr_1")
    vid = reg.register_candidate(p, "op")["version_id"]
    reg.activate(vid, "op", approve_directly(reg, vid, tmp_path))
    with open(a, "ab") as f:
        f.write(b"changed")
    before = open(reg.active_path).read()
    with pytest.raises(mr.RegistryError, match="SHA-256 differs"):
        reg.rollback("anomaly", "op", "try")
    assert open(reg.active_path).read() == before


# ------------------------------------------------------------------ separation
def test_poc_registry_is_separate_from_production(tmp_path):
    with pytest.raises(mr.RegistryError, match="never use the production registry folder"):
        mr.ModelRegistry.poc_demo(mr.default_registry_dir())
    reg, a, c = bootstrapped_registry(tmp_path, mode=mr.POC_DEMO)
    assert reg.status()["label"] == "POC_DEMO_NOT_PRODUCTION"
    with pytest.raises(mr.RegistryError, match="is POC_DEMO, not PRODUCTION"):
        mr.ModelRegistry(reg.root, mr.PRODUCTION)


def test_real_production_registry_read_only():
    files = [os.path.join(HERE, f) for f in (REAL_A[0], REAL_C[0])]
    before = [sha_file(f) for f in files]
    root = os.path.join(HERE, "gan_data", "model_registry")
    if not os.path.isdir(root):
        pytest.skip("production registry not bootstrapped in this checkout")
    reg_before = {f: sha_file(os.path.join(root, f)) for f in os.listdir(root) if os.path.isfile(os.path.join(root, f))}
    st = mr.ModelRegistry.production().status()
    assert st["active"] == {"anomaly": "anomaly-" + REAL_A[1][:12], "components": "components-" + REAL_C[1][:12]}
    assert st["weights_check"] == {"anomaly": "WEIGHTS_VERIFIED", "components": "WEIGHTS_VERIFIED"} and st["audit_problems"] == []
    assert [sha_file(f) for f in files] == before == [REAL_A[1], REAL_C[1]]
    assert reg_before == {f: sha_file(os.path.join(root, f)) for f in reg_before}
