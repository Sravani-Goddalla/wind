"""Stage 1/2 CycleGAN CPU PoC tests: sandbox stand-ins, network guard, runner, inference driver, records.
Hermetic: temp folders, loopback sockets only, no torch, no external network. Run by the application interpreter."""
import glob
import hashlib
import importlib.util
import json
import os
import socket
import subprocess
import sys

import pytest

import gan_curation as gc
from gan import separation
from gan.licensing import ApprovalRegistry, DEFAULT_APPROVALS_FILE
from gan.poc import cyclegan_infer as inf
from gan.poc import cyclegan_runner as runner
from gan.poc import cyclegan_env_record as rec

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POC_DIR = os.path.join(ROOT, "gan", "poc")
STUBS = os.path.join(POC_DIR, "sandbox_stubs")
POC = "POC_SYNTHETIC_WORKING_DATA"
OPT_TEXT = """----------------- Options ---------------
               batch_size: 1
                direction: AtoB
                init_gain: 0.02
                init_type: normal
                 input_nc: 3
                crop_size: 128                           \t[default: 256]
                    model: cycle_gan
                      ngf: 16                            \t[default: 64]
                     netG: resnet_6blocks                \t[default: resnet_9blocks]
               no_dropout: True
                     norm: instance
                output_nc: 3
               preprocess: resize_and_crop
----------------- End -------------------
"""
LOSS_LINE = ("[Rank 0] (epoch: 1, iters: 2, time: 1.675, data: 0.088) , D_A: 0.548, G_A: 0.692, cycle_A: 3.958, "
             "idt_A: 2.930, D_B: 0.644, G_B: 1.322, cycle_B: 5.874, idt_B: 2.023")


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_child(code, **env_over):
    env = dict(os.environ)
    env.update({"PYTHONPATH": STUBS, "POC_BLOCK_NETWORK": "1"})
    env.update(env_over)
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
    return (p.stdout + p.stderr).strip()


# ----------------------------------------------------------------- fail-closed stand-ins
def test_wandb_stub_imports_but_every_use_raises():
    w = load_module("poc_wandb_stub", os.path.join(STUBS, "wandb", "__init__.py"))
    assert w.__poc_stub__ is True
    for attr in ("init", "run", "Image", "log", "login"):
        with pytest.raises(RuntimeError, match="wandb is disabled"):
            getattr(w, attr)


def test_dominate_stub_imports_but_every_call_raises():
    d = load_module("poc_dominate_stub", os.path.join(STUBS, "dominate", "__init__.py"))
    t = load_module("poc_dominate_tags_stub", os.path.join(STUBS, "dominate", "tags.py"))
    assert d.__poc_stub__ is True and t.__poc_stub__ is True
    for name in ("meta", "h3", "table", "tr", "td", "p", "a", "img", "br"):  # the exact names util/html.py imports
        fn = getattr(t, name)  # importing the name succeeds
        with pytest.raises(RuntimeError, match="not available"):
            fn()
    with pytest.raises(RuntimeError, match="not installed"):
        d.document(title="x")


def test_stubs_import_through_pythonpath_in_a_fresh_interpreter():
    out = run_child("import wandb, dominate\nfrom dominate.tags import meta, h3, table, tr, td, p, a, img, br\n"
                    "print(wandb.__poc_stub__, dominate.__poc_stub__)")
    assert out.endswith("True True"), out


# ----------------------------------------------------------------- network guard
def test_network_guard_blocks_connect_dns_and_child_processes():
    code = ("import socket\n"
            "def attempt(f):\n"
            "    try:\n        f(); return 'ALLOWED'\n    except RuntimeError as e:\n        return 'BLOCKED' if 'network blocked' in str(e) else 'OTHER'\n"
            "print(attempt(lambda: socket.create_connection(('example.com', 80), timeout=2)),\n"
            "      attempt(lambda: socket.getaddrinfo('example.com', 80)),\n"
            "      attempt(lambda: socket.socket().connect(('93.184.216.34', 80))),\n"
            "      attempt(lambda: socket.gethostbyname('example.com')))")
    assert run_child(code) == "BLOCKED BLOCKED BLOCKED BLOCKED"
    child_of_child = "import subprocess,sys;print(subprocess.run([sys.executable,'-c',%r],capture_output=True,text=True).stdout.strip())" % \
        "import socket\ntry:\n    socket.getaddrinfo('example.com',80);print('ALLOWED')\nexcept RuntimeError:\n    print('BLOCKED')"
    assert run_child(child_of_child) == "BLOCKED"


def test_network_guard_is_what_blocks_loopback_control():
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    srv.settimeout(10)
    port = srv.getsockname()[1]
    code = f"import socket\ntry:\n    socket.create_connection(('127.0.0.1',{port}),timeout=5).close();print('CONNECTED')\nexcept RuntimeError as e:\n    print('BLOCKED')"
    try:
        assert run_child(code, POC_BLOCK_NETWORK="0") == "CONNECTED"  # guard off: loopback works
        try:
            srv.accept()[0].close()
        except OSError:
            pass
    finally:
        srv.close()
    assert run_child(code, POC_BLOCK_NETWORK="1") == "BLOCKED"  # guard on: even loopback is refused


# ----------------------------------------------------------------- runner
def test_parse_losses_reads_the_official_console_format():
    recs = runner.parse_losses("noise\n" + LOSS_LINE + "\nlearning rate 0.0002 -> 0.0001\n")
    assert len(recs) == 1 and recs[0]["epoch"] == 1 and recs[0]["iters"] == 2
    assert set(recs[0]["losses"]) == {"D_A", "G_A", "cycle_A", "idt_A", "D_B", "G_B", "cycle_B", "idt_B"}
    assert recs[0]["losses"]["cycle_B"] == 5.874
    assert runner.losses_finite(recs) is True


def test_non_finite_or_missing_losses_are_not_finite():
    assert runner.losses_finite(runner.parse_losses(LOSS_LINE.replace("G_A: 0.692", "G_A: nan"))) is False
    assert runner.losses_finite(runner.parse_losses(LOSS_LINE.replace("D_A: 0.548", "D_A: inf"))) is False
    assert runner.losses_finite([]) is False


def test_runner_refuses_dirs_outside_cyclegan_poc(tmp_path):
    with pytest.raises(ValueError):
        runner.assert_poc_run_dir(str(tmp_path / "somewhere"))
    assert runner.assert_poc_run_dir(str(tmp_path / "gan_data" / "cyclegan_poc" / "run"))


def _manifest(tmp_path, status=runner.STATUS_COMPLETED, ckpts=True, unchanged=True, text=LOSS_LINE):
    ck = [{"file": "suzlon_cyclegan_cpu_smoke/latest_net_G_A.pth", "size": 1, "sha256": "a" * 64}] if ckpts else []
    return runner.build_train_manifest(run_id="r", run_dir=str(tmp_path), status=status, command=["python"], seed=1,
                                       repo_commit=runner.PINNED_COMMIT, start="s", end="e", elapsed_s=1.0, cpu_seconds=2.0,
                                       peak_working_set_bytes=3, stdout_text=text, stderr_text="", dataset_root="d",
                                       dataset_manifest_sha256="b" * 64, originals_unchanged=unchanged, checkpoints=ck,
                                       versions={"torch": "2.4.0"})


def test_train_manifest_is_poc_only_and_never_eligible(tmp_path):
    m = _manifest(tmp_path)
    for k, v in {"synthetic": True, "generator": "CycleGAN", "status": "POC_ONLY", "license_gate_status": "NOT_APPROVED",
                 "domain_semantics": "UNVERIFIED_NONE", "label_source": "none", "training_eligible": False,
                 "evaluation_eligible": False, "production_use_allowed": False,
                 "holdout_validation_status": "HOLDOUT_NOT_AVAILABLE", "data_classification": POC}.items():
        assert m[k] == v, k
    assert m["software_poc_success"] is True
    assert m["meaningful_healthy_to_defect_training_validated"] is False


@pytest.mark.parametrize("kw", [{"status": runner.STATUS_PERF}, {"status": runner.STATUS_FAILED}, {"ckpts": False},
                                {"unchanged": False}, {"text": ""}, {"text": LOSS_LINE.replace("G_B: 1.322", "G_B: nan")}])
def test_software_success_requires_every_pass_criterion(tmp_path, kw):
    assert _manifest(tmp_path, **kw)["software_poc_success"] is False


def test_perf_timeout_is_recorded_as_status_not_model_failure(tmp_path):
    m = _manifest(tmp_path, status=runner.STATUS_PERF)
    assert m["execution_status"] == "CPU_PERFORMANCE_INSUFFICIENT" and m["pass_criteria"]["losses_finite"] is True


def test_runner_end_line_is_parsed():
    r = runner.parse_runner_end("x\nRUNNER_END 2026-11-12T08:38:33+00:00 wall_seconds=14.262 cpu_seconds=17.953 peak_working_set_bytes=429506560\n")
    assert r == {"end": "2026-11-12T08:38:33+00:00", "wall_seconds": 14.262, "cpu_seconds": 17.953, "peak_working_set_bytes": 429506560}
    assert runner.parse_runner_end("nothing") == {}


def test_list_checkpoints_hashes_files(tmp_path):
    d = tmp_path / "ck" / "exp"
    d.mkdir(parents=True)
    (d / "latest_net_G_A.pth").write_bytes(b"abc")
    (d / "loss_log.txt").write_text("x")
    rows = runner.list_checkpoints(str(tmp_path / "ck"))
    assert [r["file"] for r in rows] == ["exp/latest_net_G_A.pth"]
    assert rows[0]["sha256"] == hashlib.sha256(b"abc").hexdigest()


def test_train_refuses_without_network_guard_and_without_safe_flags(tmp_path, monkeypatch):
    argv = ["train", "--repo", str(tmp_path), "--seed", "1", "--", "--no_html"]
    monkeypatch.delenv("POC_BLOCK_NETWORK", raising=False)
    assert runner.main(argv) == 3  # guard missing -> stop, nothing imported or run
    monkeypatch.setenv("POC_BLOCK_NETWORK", "1")
    monkeypatch.setattr(socket, "__poc_network_guard__", True, raising=False)
    fake = type(sys)("wandb")
    fake.__poc_stub__ = True
    monkeypatch.setitem(sys.modules, "wandb", fake)
    assert runner.main(argv) == 3  # no train.py in the repo folder
    (tmp_path / "train.py").write_text("print('would train')")
    assert runner.main(["train", "--repo", str(tmp_path), "--seed", "1", "--", "--no_html", "--use_wandb"]) == 3
    assert runner.main(["train", "--repo", str(tmp_path), "--seed", "1", "--", "--batch_size", "1"]) == 3  # --no_html missing


# ----------------------------------------------------------------- inference driver helpers
def test_opt_file_parsing_and_architecture_checks():
    opts = inf.parse_opt_text(OPT_TEXT)
    assert opts["ngf"] == "16" and opts["netG"] == "resnet_6blocks" and opts["crop_size"] == "128"
    arch = inf.check_arch_opts(opts)
    assert arch == {"input_nc": 3, "output_nc": 3, "ngf": 16, "netG": "resnet_6blocks", "norm": "instance", "use_dropout": False,
                    "init_type": "normal", "init_gain": 0.02, "preprocess": "resize_and_crop", "crop_size": 128}
    for bad in ({"direction": "BtoA"}, {"model": "pix2pix"}):
        with pytest.raises(ValueError):
            inf.check_arch_opts({**opts, **bad})
    with pytest.raises(ValueError, match="missing"):
        inf.check_arch_opts({k: v for k, v in opts.items() if k != "ngf"})


def test_head_commit_is_read_without_subprocess(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "HEAD").write_text(runner.PINNED_COMMIT + "\n")
    assert inf.read_head_commit(str(tmp_path)) == runner.PINNED_COMMIT


def _stage0(tmp_path, n=4, tamper=None, semantics="UNVERIFIED_NONE"):
    run = tmp_path / "gan_data" / "cyclegan_poc" / "stage0_x"
    ta = run / "dataset" / "testA"
    ta.mkdir(parents=True)
    images = []
    for i in range(n):
        data = f"img{i}".encode()
        name = f"testA_{i}.png"
        (ta / name).write_bytes(data if tamper != i else b"changed")
        images.append({"name": name, "partition": "testA", "working_sha256": hashlib.sha256(data).hexdigest(),
                       "source_sha256": "c" * 64})
    (run / "poc_manifest.json").write_text(json.dumps({"run_id": "stage0_x", "images": images, "domain_semantics": semantics,
                                                       "training_eligible": False}))
    return str(ta)


def test_inputs_must_be_stage0_testA_and_are_capped_at_two(tmp_path):
    srcs = inf.load_stage0_testA_sources(_stage0(tmp_path), max_images=10)
    assert len(srcs) == 2 == inf.MAX_OUTPUTS
    assert all(s["partition"] == "testA" and s["stage0_run_id"] == "stage0_x" for s in srcs)


def test_inputs_with_wrong_folder_unlisted_file_or_hash_mismatch_are_refused(tmp_path):
    ta = _stage0(tmp_path / "a")
    with pytest.raises(ValueError, match="testA"):
        inf.load_stage0_testA_sources(os.path.dirname(ta), 2)
    with pytest.raises(ValueError, match="hash"):
        inf.load_stage0_testA_sources(_stage0(tmp_path / "b", tamper=0), 2)
    with pytest.raises(ValueError, match="neutral"):
        inf.load_stage0_testA_sources(_stage0(tmp_path / "c", semantics="HEALTHY"), 2)
    extra = _stage0(tmp_path / "d")
    open(os.path.join(extra, "not_in_manifest.png"), "wb").write(b"x")
    with pytest.raises(ValueError, match="not a testA working copy"):
        inf.load_stage0_testA_sources(extra, 10)


def _train_dir(tmp_path, status="COMPLETED", success=True, listed=True, content=b"weights"):
    d = tmp_path / "gan_data" / "cyclegan_poc" / "train_x"
    ck = d / "checkpoints" / "suzlon_cyclegan_cpu_smoke"
    ck.mkdir(parents=True)
    (ck / "latest_net_G_A.pth").write_bytes(content)
    sha = hashlib.sha256(b"weights").hexdigest()
    cks = [{"file": "suzlon_cyclegan_cpu_smoke/latest_net_G_A.pth", "size": 7, "sha256": sha}] if listed else []
    (d / "poc_train_manifest.json").write_text(json.dumps({"run_id": "train_x", "execution_status": status,
                                                           "software_poc_success": success, "checkpoints": cks}))
    return str(d)


def test_checkpoint_needs_recorded_sha_and_a_successful_training_run(tmp_path):
    ok = inf.verify_checkpoint(_train_dir(tmp_path / "ok"), inf.DEFAULT_CHECKPOINT)
    assert ok["sha256"] == hashlib.sha256(b"weights").hexdigest() and ok["training_run_id"] == "train_x"
    for kw, msg in (({"status": "FAILED", "success": False}, "COMPLETED"), ({"listed": False}, "no recorded SHA-256"),
                    ({"content": b"tampered"}, "changed")):
        with pytest.raises(ValueError, match=msg):
            inf.verify_checkpoint(_train_dir(tmp_path / msg.split()[0], **kw), inf.DEFAULT_CHECKPOINT)
    with pytest.raises(ValueError, match="manifest missing"):
        inf.verify_checkpoint(str(tmp_path / "nowhere"), inf.DEFAULT_CHECKPOINT)


def test_output_metadata_carries_every_required_poc_field():
    src = {"name": "a.png", "path": "p", "sha256": "1" * 64, "partition": "testA", "stage0_run_id": "s0",
           "stage0_manifest_sha256": "2" * 64, "source_frame_sha256": "3" * 64}
    ck = {"relative": "x/latest_net_G_A.pth", "sha256": "4" * 64, "size": 9, "training_run_id": "train_x"}
    m = inf.build_output_meta(run_id="infer_x", source=src, output_file="outputs/a.png", output_sha256="5" * 64, checkpoint=ck,
                              versions={"torch": "2.4.0+cpu"}, seed=1234, runtime_s=0.5, repo_commit=runner.PINNED_COMMIT,
                              created_at="2026-11-12T00:00:00+00:00")
    expected = {"synthetic": True, "generator": "CycleGAN", "status": "POC_ONLY", "license_gate_status": "NOT_APPROVED",
                "domain_semantics": "UNVERIFIED_NONE", "label_source": "none", "training_eligible": False,
                "evaluation_eligible": False, "production_use_allowed": False,
                "holdout_validation_status": "HOLDOUT_NOT_AVAILABLE", "yolo_label_created": False, "device": "CPU", "seed": 1234}
    for k, v in expected.items():
        assert m[k] == v, k
    assert m["source_image"]["sha256"] == "1" * 64 and m["checkpoint"]["sha256"] == "4" * 64 and m["output_sha256"] == "5" * 64
    assert m["training_run_id"] == "train_x" and m["repository_commit"] == runner.PINNED_COMMIT
    assert "NOT healthy-to-defect" in m["translation"]


def test_generate_refuses_without_the_network_guard(tmp_path, monkeypatch):
    monkeypatch.delenv("POC_BLOCK_NETWORK", raising=False)
    rc = inf.main(["--repo", str(tmp_path), "--train-run-dir", str(tmp_path), "--input-dir", str(tmp_path), "--out-parent", str(tmp_path),
                   "--run-id", "infer_x", "--seed", "1"])
    assert rc == 3


def test_driver_source_never_uses_official_reporting_or_labels():
    src = open(os.path.join(POC_DIR, "cyclegan_infer.py"), encoding="utf-8").read()
    code = "\n".join(l for l in src.splitlines() if not l.strip().startswith(("#", '"""')))
    assert "import wandb" not in code and "import dominate" not in code and "visualizer" not in code.replace("util.visualizer", "")
    assert ".txt" not in code.replace("train_opt.txt", "") and "yolo_line" not in code  # no label files are written


# ----------------------------------------------------------------- records, separation, approvals
def test_lock_file_has_exactly_the_reviewed_cpu_set():
    lock = rec.parse_lock(open(os.path.join(POC_DIR, "requirements-cyclegan.txt"), encoding="utf-8").read())
    assert len(lock) == 12 and lock["pillow"]["version"] == "11.3.0" and lock["torch"]["version"] == "2.4.0"
    assert not {"wandb", "dominate", "pyyaml", "visdom", "triton"} & set(lock)
    assert not [k for k in lock if k.startswith("nvidia")]


def test_sbom_lists_components_with_purls_and_hashes():
    comps = [{"name": "torch", "version": "2.4.0", "license": "BSD-3", "wheel_sha256": "a" * 64}]
    s = rec.build_sbom(comps, "3.11.9", "2026-11-12T00:00:00+00:00")
    assert s["bomFormat"] == "CycloneDX" and s["specVersion"] == "1.5"
    c = s["components"][0]
    assert c["purl"] == "pkg:pypi/torch@2.4.0" and c["hashes"][0]["content"] == "a" * 64


def test_new_poc_run_dirs_are_poc_data_and_not_eligible(tmp_path):
    for name in ("train_suzlon_cyclegan_cpu_smoke_x", "infer_suzlon_cyclegan_cpu_smoke_x", "_environment"):
        d = tmp_path / "gan_data" / "cyclegan_poc" / name
        (d / "outputs").mkdir(parents=True)
        f = d / "outputs" / "o.png"
        f.write_bytes(b"x")
        assert gc.classify_data_path(str(f)) == POC and gc.is_synthetic(str(f))
        assert gc.list_real_images([str(d)], [".png"]) == []
        res = separation.evaluate_eligibility(str(d), separation.HoldoutLineage())
        assert res["training_eligible"] is False and res["evaluation_eligible"] is False and res["reasons"] == [POC]
        with pytest.raises(gc.HoldoutViolation):
            gc.assert_valid_holdout_members([str(f)])


def test_approval_evidence_is_recorded_without_touching_the_generator_register():
    ev = json.load(open(os.path.join(POC_DIR, "stage1_approval.json"), encoding="utf-8"))
    assert ev["output_status"]["status"] == "POC_ONLY" and ev["output_status"]["license_gate_status"] == "NOT_APPROVED"
    assert ev["output_status"]["training_eligible"] is False and ev["output_status"]["production_use_allowed"] is False
    assert any("generator_approvals.json" in x for x in ev["explicitly_not_approved"])
    reg = ApprovalRegistry.load(DEFAULT_APPROVALS_FILE)
    assert all(reg.status(k).value != "APPROVED" for k in reg.data["generators"])
    assert reg.tool_status("cyclegan").value == "UNKNOWN" and "cyclegan-poc-v0" not in reg.data["generators"]


# ----------------------------------------------------------------- the real smoke-run artifacts (skipped if absent)
def _real_runs(pattern):
    return sorted(glob.glob(os.path.join(ROOT, "gan_data", "cyclegan_poc", pattern, "poc_*_manifest.json")))


def test_real_training_run_manifest_matches_files_on_disk():
    manifests = [m for m in _real_runs("train_suzlon_cyclegan_cpu_smoke_*") if json.load(open(m))["execution_status"] == "COMPLETED"]
    if not manifests:
        pytest.skip("no completed smoke training run present")
    m = json.load(open(manifests[-1], encoding="utf-8"))
    assert m["status"] == "POC_ONLY" and m["device"] == "CPU" and m["losses_finite"] is True
    assert m["repository"]["matches_pinned_commit"] is True and m["software_poc_success"] is True
    assert m["meaningful_healthy_to_defect_training_validated"] is False
    assert "--no_html" in m["command"] and "--use_wandb" not in m["command"]
    for c in m["checkpoints"]:
        p = os.path.join(m["run_dir"], "checkpoints", *c["file"].split("/"))
        assert runner.sha256_file(p) == c["sha256"]
    assert m["training_eligible"] is False and m["evaluation_eligible"] is False and m["production_use_allowed"] is False


def test_real_inference_run_has_at_most_two_outputs_with_matching_hashes_and_no_labels():
    manifests = _real_runs("infer_suzlon_cyclegan_cpu_smoke_*")
    if not manifests:
        pytest.skip("no inference run present")
    m = json.load(open(manifests[-1], encoding="utf-8"))
    run_dir = os.path.dirname(manifests[-1])
    assert 1 <= m["output_count"] <= 2 and len(m["outputs"]) == m["output_count"]
    for o in m["outputs"]:
        assert runner.sha256_file(os.path.join(run_dir, *o["file"].split("/"))) == o["sha256"]
    assert m["yolo_label_created"] is False and m["environment"]["official_test_py_used"] is False
    assert not glob.glob(os.path.join(run_dir, "**", "*.txt"), recursive=True)
    assert m["status"] == "POC_ONLY" and m["label_source"] == "none" and m["holdout_validation_status"] == "HOLDOUT_NOT_AVAILABLE"
