"""Shared US-GAN-08 TEST fixtures: throw-away registries with tiny fake weight files (never the real weights)."""
import json
import os

from gan import model_registry as mr
from gan.provenance import canonical, sha256_bytes, sha256_file


def fake_weights(path, content):
    os.makedirs(os.path.dirname(str(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(content)
    return str(path)


def bootstrapped_registry(root, mode=mr.PRODUCTION, tag=b""):
    """A registry in `root` with fake anomaly / components weights bootstrapped as the active baseline."""
    a = fake_weights(os.path.join(str(root), "_weights", "anomaly_base.pt"), b"FAKE ANOMALY BASELINE (TEST FIXTURE)" + tag)
    c = fake_weights(os.path.join(str(root), "_weights", "components_base.pt"), b"FAKE COMPONENTS BASELINE (TEST FIXTURE)" + tag)
    reg = mr.ModelRegistry(os.path.join(str(root), "registry"), mode)
    reg.bootstrap_existing("anomaly", a, sha256_file(a), "Test Operator")
    reg.bootstrap_existing("components", c, sha256_file(c), "Test Operator")
    return reg, a, c


def fake_run(run_dir, content=b"FAKE CANDIDATE WEIGHTS (TEST FIXTURE)", run_mode="PRODUCTION", tamper=False):
    """A US-GAN-06-shaped write-once run.json with candidate weights (no training is run)."""
    os.makedirs(os.path.join(str(run_dir), "trainer", "train", "weights"), exist_ok=True)
    w = fake_weights(os.path.join(str(run_dir), "trainer", "train", "weights", "best.pt"), content)
    sha = sha256_file(w)
    rid = os.path.basename(str(run_dir))
    rec = {"schema": 1, "run_id": rid, "run_mode": run_mode, "dataset_version": "ds-test", "class_mapping_hash": "h",
           "resulting_model": "trainer/train/weights/best.pt", "resulting_model_sha256": sha,
           "candidate_model_version": f"candidate-{rid}-{sha[:12]}", "base_model_version": "base@test",
           "status": "CANDIDATE_NOT_PROMOTED", "poc_demo": run_mode == "POC_DEMO"}
    rec["record_hash"] = sha256_bytes(canonical(rec).encode())
    if tamper:
        rec["dataset_version"] = "ds-tampered"
    p = os.path.join(str(run_dir), "run.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(rec, f)
    return p, sha
