"""Stage 0 CycleGAN PoC tests. Hermetic: temp folders only; no network, no subprocess, no torch."""
import ast
import hashlib
import json
import os
import socket
import stat
import subprocess
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

import gan_curation as gc
from conftest import NAMES, sha_file, write_holdout_manifest, write_png
from gan import settings
from gan.generators.cyclegan_adapter import CycleGANPocGenerator
from gan.generators.registry import GeneratorRegistry, default_registry
from gan.hints import StaticHints
from gan.licensing import DEFAULT_APPROVALS_FILE, ApprovalRegistry
from gan.models import (GeneratorNotApproved, GeneratorNotAvailable, InvalidRequest, LicenseStatus,
                        SeparationViolation)
from gan.poc import cyclegan_poc as poc

POC_SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gan", "poc", "cyclegan_poc.py")
BLADE = [100.0, 60.0, 420.0, 420.0]
N_DISTINCT = 14
DUP_OF = (1, 2, 3)  # seeds that also get a near-duplicate file
NO_HINT, LOW_CONF, TINY, TOWER_ONLY = 5, 6, 7, 8  # seeds with unusable blade hints


def block_frame(path, seed, noise_seed=None):
    rng = np.random.default_rng(seed)
    low = rng.integers(20, 235, (9, 12), dtype=np.uint8)
    img = cv2.resize(low, (640, 480), interpolation=cv2.INTER_NEAREST)
    img = np.stack([img, img, img], axis=-1).astype(np.int16)
    if noise_seed is not None:  # near-duplicate: same scene, different bytes
        img = img + np.random.default_rng(noise_seed).integers(-2, 3, img.shape)
    write_png(path, np.clip(img, 0, 255).astype(np.uint8))


def comp(cls, conf, bbox):
    return {"class": cls, "confidence": conf, "bbox_xyxy": list(bbox)}


def hints_for_seed(seed, bbox=BLADE, conf=0.9, defects=()):
    if seed == NO_HINT:
        return None
    if seed == LOW_CONF:
        return {"components": [comp("blade", 0.3, bbox)], "predicted_defects": []}
    if seed == TINY:
        return {"components": [comp("blade", 0.9, [10, 10, 60, 60])], "predicted_defects": []}
    if seed == TOWER_ONLY:
        return {"components": [comp("tower", 0.9, [0, 0, 200, 400])], "predicted_defects": []}
    return {"components": [comp("blade", conf, bbox), comp("tower", 0.8, [0, 0, 50, 50])],
            "predicted_defects": [list(map(float, d)) for d in defects]}


@pytest.fixture
def env(tmp_path):
    real = tmp_path / "real"
    real.mkdir()
    files = {}  # name -> seed
    for s in range(1, N_DISTINCT + 1):
        block_frame(str(real / f"f{s:02d}.png"), s)
        files[f"f{s:02d}.png"] = s
    for s in DUP_OF:
        block_frame(str(real / f"f{s:02d}_dup.png"), s, noise_seed=900 + s)
        files[f"f{s:02d}_dup.png"] = s
    seed_of_sha = {sha_file(str(real / n)): s for n, s in files.items()}
    ws = tmp_path / "ws"
    os.makedirs(ws / "suggestions", exist_ok=True)
    cfg = gc.load_config(None, {"output_dir": str(tmp_path / "curation")})
    cfg["class_resolution"]["dataset_search_roots"] = []
    cfg["annotation_workflow"].update(workspace_dir=str(ws), ground_truth_dir=str(tmp_path / "gt"))
    cfg["synthetic_generation"].update(synthetic_root=str(tmp_path / "synthetic"))
    e = SimpleNamespace(cfg=cfg, tmp=tmp_path, real=str(real), files=files, seed_of_sha=seed_of_sha,
                        out=str(tmp_path / "poc_out"))

    def hints(**kw):
        by = {}
        for sha, s in seed_of_sha.items():
            h = hints_for_seed(s, **kw)
            if h:
                by[sha] = h
        return StaticHints(by)

    e.hints = hints
    e.run = lambda run_id="r1", out=None, provider=None, **kw: poc.prepare_smoke(
        cfg, run_id=run_id, source_dirs=[e.real], out_root=out or e.out, hint_provider=provider or hints(), **kw)
    return e


def snapshot_dir(d):
    return {n: (sha_file(os.path.join(d, n)), os.stat(os.path.join(d, n)).st_mtime_ns) for n in sorted(os.listdir(d))}


def sel(m):
    return [(i["source_sha256"], i["partition"], i["crop_xyxy"], i["working_sha256"]) for i in m["images"]]


# ----------------------------------------------------------------- fixture sanity
def test_fixture_distinct_frames_are_not_accidentally_similar(env):
    hs = {}
    for n, s in env.files.items():
        if n.endswith("_dup.png"):
            continue
        hs[s] = poc.dhash(poc.load_bgr(os.path.join(env.real, n)))
    seeds = sorted(hs)
    assert all(poc.hamming(hs[a], hs[b]) > poc.DEFAULT_SIMILARITY_THRESHOLD for a in seeds for b in seeds if a < b)


# ----------------------------------------------------------------- selection + partitions
def test_selection_is_deterministic_by_sha(env):
    a = env.run("r1")
    b = env.run("r2", out=str(env.tmp / "other_out"))
    assert sel(a) == sel(b)
    shas = [i["source_sha256"] for i in a["images"]]
    assert shas == sorted(shas)  # rank follows source sha256 order
    assert [i["selection_rank"] for i in a["images"]] == list(range(8))


def test_exactly_8_working_images_with_required_counts(env):
    m = env.run()
    run_dir = os.path.join(env.out, "r1")
    ds = os.path.join(run_dir, "dataset")
    assert sorted(os.listdir(ds)) == ["testA", "testB", "trainA", "trainB"]
    counts = {p: len(os.listdir(os.path.join(ds, p))) for p in os.listdir(ds)}
    assert counts == {"trainA": 2, "trainB": 2, "testA": 2, "testB": 2}
    assert sum(counts.values()) == 8 and len(m["images"]) == 8
    assert m["partition_counts"] == counts


def test_partition_depends_only_on_rank(env):
    assert [poc.partition_for_rank(i) for i in range(8)] == list(poc.PARTITION_PLAN)


def test_near_duplicates_never_split_or_both_selected(env):
    m = env.run()
    groups = m["similarity"]["groups"]
    dup_groups = [g for g in groups if g["size"] > 1]
    assert len(dup_groups) == len(DUP_OF) and all(g["size"] == 2 for g in dup_groups)
    sel_groups = [i["similarity_group"] for i in m["images"]]
    assert len(sel_groups) == len(set(sel_groups))
    hs = [int(i["perceptual_hash"], 16) for i in m["images"]]
    assert all(poc.hamming(a, b) > m["similarity"]["threshold_hamming_bits"] for k, a in enumerate(hs) for b in hs[k + 1:])
    status = {os.path.basename(c["source_path"]): c["selection_status"] for c in m["candidates"]}
    for s in DUP_OF:  # of each pair at most one is selected, the other is recorded as excluded or not chosen
        pair = [status[f"f{s:02d}.png"], status[f"f{s:02d}_dup.png"]]
        assert pair.count("selected") <= 1
        assert "excluded_similarity_group_already_represented" in pair


def test_chain_of_similar_frames_stays_in_one_group():
    ph = {"a": 0b0, "b": 0b1111111111, "c": 0b11111111111111111111}  # a~b (10 bits), b~c (10 bits), a!~c (20)
    g = poc.group_by_similarity({k: v for k, v in ph.items()}, 10)
    assert poc.hamming(ph["a"], ph["c"]) > 10 and len(set(g.values())) == 1


# ----------------------------------------------------------------- hints: crop only, never domain
def test_domain_assignment_is_independent_of_hints_and_predictions(env):
    base = env.run("r1")
    moved = env.run("r2", out=str(env.tmp / "o2"), provider=env.hints(bbox=[60.0, 40.0, 400.0, 380.0], conf=0.75))
    with_defects = env.run("r3", out=str(env.tmp / "o3"),
                           provider=env.hints(defects=[[10, 10, 100, 100], [200, 200, 300, 300]]))
    part = lambda m: {i["source_sha256"]: i["partition"] for i in m["images"]}
    assert part(base) == part(moved) == part(with_defects)
    crops = lambda m: {i["source_sha256"]: i["crop_xyxy"] for i in m["images"]}
    assert crops(base) != crops(moved)  # the hint does change the crop placement
    assert crops(base) == crops(with_defects)  # predicted defect boxes change nothing


def test_hint_metadata_marks_crop_placement_only(env):
    m = env.run()
    assert m["component_source"] == "model_predicted_hint" and m["hint_used_for"] == "crop_placement_only"
    for i in m["images"]:
        assert i["component_source"] == "model_predicted_hint" and i["hint_used_for"] == "crop_placement_only"
        assert i["component_hint"]["class"] == "blade"
        x1, y1, x2, y2 = i["crop_xyxy"]
        bx1, by1, bx2, by2 = i["component_hint"]["clipped_bbox_xyxy"]
        assert x2 - x1 == y2 - y1 and bx1 <= x1 and by1 <= y1 and x2 <= bx2 and y2 <= by2


def test_no_prediction_or_defect_logic_in_source():
    src = open(POC_SRC, encoding="utf-8").read()
    assert "predicted_defects" not in src and '"defects"' not in src
    assert not any(w in " ".join(poc.PARTITIONS).lower() for w in ("healthy", "defect", "clean"))


def test_missing_blade_hints_are_recorded_and_next_source_is_used(env):
    m = env.run()
    by_seed = {}
    for c in m["candidates"]:
        by_seed.setdefault(env.files[os.path.basename(c["source_path"])], c)
    assert by_seed[NO_HINT]["blade_hint_status"] == "no_hint_record"
    assert by_seed[LOW_CONF]["blade_hint_status"] == "blade_below_confidence"
    assert by_seed[TINY]["blade_hint_status"] == "blade_region_unusable"
    assert by_seed[TOWER_ONLY]["blade_hint_status"] == "no_blade_component"
    for s in (NO_HINT, LOW_CONF, TINY, TOWER_ONLY):
        assert by_seed[s]["selection_status"] == "excluded_no_usable_blade_hint"
    reasons = {e["reason"] for e in m["exclusions"]}
    assert "excluded_no_usable_blade_hint" in reasons
    assert len(m["images"]) == 8
    assert not {i["source_sha256"] for i in m["images"]} & {c["source_sha256"] for c in m["candidates"]
                                                             if c["blade_hint_status"] != "usable"}
    assert any(c["selection_status"] == "eligible_not_selected_quota_full" for c in m["candidates"])


# ----------------------------------------------------------------- outputs
def test_working_images_are_128x128_png(env):
    m = env.run()
    for i in m["images"]:
        im = poc.load_bgr(os.path.join(env.out, "r1", *i["working_file"].split("/")))
        assert im.shape == (128, 128, 3)
        assert i["output_size"] == 128 and i["resize_method"] == "cv2.INTER_AREA"
        assert sha_file(os.path.join(env.out, "r1", *i["working_file"].split("/"))) == i["working_sha256"]


def test_source_images_are_unchanged(env):
    before = snapshot_dir(env.real)
    m = env.run()
    assert snapshot_dir(env.real) == before
    assert m["original_preservation"]["unchanged"] is True
    assert m["original_preservation"]["checked"] == len(env.files)
    assert not os.path.commonpath([env.real, os.path.join(env.out, "r1")]) == env.real  # outputs live elsewhere


def test_manifest_and_metadata_complete(env):
    m = env.run()
    assert not [f for f in poc.REQUIRED_MANIFEST_FIELDS if f not in m]
    run_dir = os.path.join(env.out, "r1")
    assert os.path.isfile(os.path.join(run_dir, ".poc")) and os.path.isfile(os.path.join(run_dir, "poc_manifest.json"))
    assert json.load(open(os.path.join(run_dir, ".poc")))["not_training_data"] is True
    on_disk = json.load(open(os.path.join(run_dir, "poc_manifest.json")))
    assert on_disk["run_id"] == "r1" and on_disk["created_at"] and on_disk["source_root"] == env.real
    for i in m["images"]:
        meta = json.load(open(os.path.join(run_dir, "meta", i["name"][:-4] + ".json")))
        assert meta == i
        assert not [f for f in poc.REQUIRED_IMAGE_FIELDS if meta.get(f) in (None, "")]
    for c in m["candidates"]:
        assert {"source_path", "source_sha256", "perceptual_hash", "similarity_group", "blade_hint_status",
                "selection_status"} <= set(c)
    assert m["resize_method"] and m["split_rule"] and m["crop_rule"]


def test_domains_unverified_and_not_eligible_everywhere(env):
    m = env.run()
    for obj in [m] + m["images"]:
        assert obj["domain_semantics"] == "UNVERIFIED_NONE"
        assert obj["split_status"] == "UNVERIFIED_SPLIT_SMOKE_ONLY"
        assert obj["training_eligible"] is False and obj["evaluation_eligible"] is False
        assert obj["production_use_allowed"] is False
        assert obj["license_gate_status"] == "NOT_APPROVED" and obj["label_source"] == "none"
    assert m["downloads"] == {"python": False, "repository": False, "packages": False, "weights": False}


def test_holdout_unavailable_is_not_pass(env):
    m = env.run()
    assert m["holdout_validation_status"] == "HOLDOUT_NOT_AVAILABLE" != "PASS"
    assert m["holdout_lineage_available"] is False
    assert all(i["holdout_validation_status"] == "HOLDOUT_NOT_AVAILABLE" for i in m["images"])


def test_holdout_members_are_excluded_when_a_holdout_exists(env):
    first = env.run("r1")
    victim = first["images"][0]
    write_holdout_manifest(env.cfg, env.real, [(os.path.basename(victim["source_path"]), victim["source_sha256"])])
    second = env.run("r2", out=str(env.tmp / "o2"))
    assert victim["source_sha256"] not in {i["source_sha256"] for i in second["images"]}
    assert second["holdout_validation_status"] == "PASS" and second["holdout_lineage_available"] is True
    row = next(c for c in second["candidates"] if c["source_sha256"] == victim["source_sha256"])
    assert row["selection_status"] == "excluded_holdout_member"


# ----------------------------------------------------------------- guards
def test_not_enough_sources_writes_nothing(env):
    few = env.tmp / "few"
    few.mkdir()
    for s in range(1, 6):
        block_frame(str(few / f"f{s}.png"), s)
    shas = {sha_file(str(few / f"f{s}.png")): s for s in range(1, 6)}
    prov = StaticHints({k: hints_for_seed(9) for k in shas})
    with pytest.raises(poc.NotEnoughSources):
        poc.prepare_smoke(env.cfg, run_id="x", source_dirs=[str(few)], out_root=env.out, hint_provider=prov)
    assert not os.path.exists(env.out)


def test_output_root_must_not_overlap_real_data(env):
    with pytest.raises(SeparationViolation):
        env.run(out=os.path.join(env.real, "poc"))
    with pytest.raises(SeparationViolation):
        env.run(out=str(env.tmp))  # contains the real folder


def test_existing_run_and_bad_run_id_are_refused(env):
    env.run("r1")
    with pytest.raises(InvalidRequest):
        env.run("r1")
    with pytest.raises(InvalidRequest):
        env.run("../escape")


# ----------------------------------------------------------------- verify-smoke
def test_verify_passes_then_detects_tampering(env):
    env.run("r1")
    run_dir = os.path.join(env.out, "r1")
    res = poc.verify_smoke(run_dir)
    assert res["ok"], [c for c in res["checks"] if not c["ok"]]
    name = sorted(os.listdir(os.path.join(run_dir, "dataset", "trainA")))[0]
    p = os.path.join(run_dir, "dataset", "trainA", name)
    os.chmod(p, stat.S_IWRITE | stat.S_IREAD)
    write_png(p, np.zeros((128, 128, 3), np.uint8))
    bad = poc.verify_smoke(run_dir)
    assert not bad["ok"] and not next(c for c in bad["checks"] if c["check"] == "working_copy_hashes_match")["ok"]


def test_verify_detects_changed_original(env):
    m = env.run("r1")
    victim = m["images"][0]["source_path"]
    block_frame(victim, 777)  # simulate an original being altered after preparation
    res = poc.verify_smoke(os.path.join(env.out, "r1"))
    assert not res["ok"]
    assert not next(c for c in res["checks"] if c["check"] == "original_hashes_still_match")["ok"]


# ----------------------------------------------------------------- adapter + blocked stages
def test_adapter_is_disabled_unregistered_and_unapproved():
    g = CycleGANPocGenerator()
    assert g.available is False and g.license_status is LicenseStatus.UNKNOWN
    assert g.capabilities()["supported_classes"] == []
    with pytest.raises(GeneratorNotAvailable):
        g.generate(None)
    assert "cyclegan-poc-v0" not in default_registry().keys()
    reg = GeneratorRegistry()
    reg.register(CycleGANPocGenerator)
    approvals = ApprovalRegistry.load(DEFAULT_APPROVALS_FILE)
    for dev in (False, True):
        with pytest.raises(GeneratorNotApproved):
            reg.resolve("cyclegan-poc-v0", approvals, dev)
    assert "cyclegan-poc-v0" not in approvals.data["generators"]
    assert all(approvals.status(k) is not LicenseStatus.APPROVED for k in approvals.data["generators"])


def test_train_and_translate_are_blocked(capsys):
    for fn in (poc.train_smoke, poc.translate):
        with pytest.raises(poc.StageNotApproved) as ex:
            fn()
        assert str(ex.value).startswith("STAGE_NOT_APPROVED")
    for cmd in ("train-smoke", "translate"):
        assert poc.main([cmd]) == 4
        assert capsys.readouterr().out.startswith("STAGE_NOT_APPROVED")


def test_approvals_file_untouched_and_readiness_reports_gated_stages(env):
    before = sha_file(DEFAULT_APPROVALS_FILE)
    r = poc.inspect_readiness(env.cfg, out_root=env.out)
    assert sha_file(DEFAULT_APPROVALS_FILE) == before
    assert r["adapter"] == {"key": "cyclegan-poc-v0", "available": False, "registered": False}
    assert r["stages"]["stage1_environment_setup"] == "STAGE_NOT_APPROVED"
    assert r["stages"]["stage2_train_smoke"] == "STAGE_NOT_APPROVED"
    assert r["approvals"]["cyclegan-poc-v0"] == "UNKNOWN" and r["approvals"]["translation-v0"] == "UNKNOWN"
    assert r["data"]["holdout_validation_status"] == "HOLDOUT_NOT_AVAILABLE"
    assert r["data"]["authoritative_domain_split"] is False
    assert r["downloads_performed"] == {"python": False, "repository": False, "packages": False, "weights": False}


# ----------------------------------------------------------------- no install / network / subprocess
FORBIDDEN_IMPORTS = {"subprocess", "socket", "urllib", "http", "requests", "ftplib", "pip", "torch", "torchvision",
                     "ultralytics", "wandb", "visdom", "shlex", "multiprocessing"}


@pytest.mark.parametrize("path", [POC_SRC, POC_SRC.replace("poc" + os.sep + "cyclegan_poc.py",
                                                            "generators" + os.sep + "cyclegan_adapter.py")])
def test_source_has_no_install_network_subprocess_or_torch_imports(path):
    tree = ast.parse(open(path, encoding="utf-8").read())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            mods.add(n.module.split(".")[0])
    assert not mods & FORBIDDEN_IMPORTS
    calls = {ast.unparse(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    assert not {c for c in calls if c in ("os.system", "os.popen", "exec", "eval", "__import__")}


def test_prepare_runs_with_network_subprocess_and_install_blocked(env, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("forbidden call during Stage 0")

    monkeypatch.setattr(socket.socket, "connect", boom)
    monkeypatch.setattr(socket, "create_connection", boom)
    monkeypatch.setattr(socket, "getaddrinfo", boom)
    monkeypatch.setattr(subprocess, "Popen", boom)
    monkeypatch.setattr(subprocess, "run", boom)
    monkeypatch.setattr(os, "system", boom)
    m = env.run()
    assert poc.verify_smoke(os.path.join(env.out, "r1"))["ok"]
    poc.inspect_readiness(env.cfg, out_root=env.out)
    assert len(m["images"]) == 8
    assert m["environment"]["network_used"] is False and m["environment"]["subprocess_used"] is False


# ================================================================= separation: POC_SYNTHETIC_WORKING_DATA
import annotation_review as ar  # noqa: E402
from gan import separation  # noqa: E402
from test_annotation_review import LOADER as AR_LOADER, FakeEngine  # noqa: E402

EXTS = [".png", ".jpg", ".jpeg", ".bmp"]
POC = "POC_SYNTHETIC_WORKING_DATA"


def poc_tree(tmp_path, name="cyclegan_poc"):
    d = tmp_path / "gan_data" / name / "run1" / "dataset" / "trainA"
    d.mkdir(parents=True)
    p = d / "trainA_x.png"
    block_frame(str(p), 1)
    return p


def real_file(tmp_path, name="a.png", seed=2):
    d = tmp_path / "gan_data" / "Images"
    d.mkdir(parents=True, exist_ok=True)
    p = d / name
    block_frame(str(p), seed)
    return p


def test_every_path_under_cyclegan_poc_is_classified_poc(tmp_path):
    p = poc_tree(tmp_path)
    root = tmp_path / "gan_data" / "cyclegan_poc"
    for q in (p, p.parent, root, root / "run1" / "meta" / "x.json", root / "not_yet_created" / "y.png"):
        assert gc.classify_data_path(str(q)) == POC
        assert gc.is_poc_working_data(str(q)) and gc.is_synthetic(str(q))
    assert gc.classify_data_path(str(real_file(tmp_path))) is None


def test_poc_marker_classifies_a_custom_output_root(tmp_path):
    custom = tmp_path / "elsewhere" / "run9" / "dataset" / "testA"
    custom.mkdir(parents=True)
    f = custom / "w.png"
    block_frame(str(f), 3)
    assert gc.classify_data_path(str(f)) is None
    (tmp_path / "elsewhere" / "run9" / ".poc").write_text("{}")
    assert gc.classify_data_path(str(f)) == POC
    assert gc.list_real_images([str(tmp_path / "elsewhere")], EXTS) == []


def test_prepared_run_is_classified_and_hidden_from_real_scans(env):
    m = env.run()
    run_dir = os.path.join(env.out, "r1")
    assert m["data_classification"] == POC and all(i["data_classification"] == POC for i in m["images"])
    assert json.load(open(os.path.join(run_dir, ".poc")))["data_classification"] == POC
    assert gc.classify_data_path(run_dir) == POC
    assert gc.list_real_images([env.out, run_dir], EXTS) == []
    assert poc.verify_smoke(run_dir)["ok"]


def test_verify_still_accepts_a_run_without_the_classification_field(env):
    """Stage 0 files created before this field existed must stay valid and are never rewritten."""
    env.run()
    mp = os.path.join(env.out, "r1", "poc_manifest.json")
    m = json.load(open(mp))
    del m["data_classification"]
    os.chmod(mp, stat.S_IWRITE | stat.S_IREAD)
    json.dump(m, open(mp, "w"))
    res = poc.verify_smoke(os.path.join(env.out, "r1"))
    assert res["ok"], [c for c in res["checks"] if not c["ok"]]
    assert next(c for c in res["checks"] if c["check"] == "path_classified_poc_working_data")["ok"]


# ---- cannot be treated as real images
def test_real_image_scans_exclude_poc_data(tmp_path):
    poc_tree(tmp_path)
    keep = real_file(tmp_path)
    assert gc.list_real_images([str(tmp_path / "gan_data")], EXTS) == [str(keep)]
    assert gc.list_real_images([str(tmp_path / "gan_data" / "cyclegan_poc")], EXTS) == []


def test_separation_source_listing_and_dataset_discovery_skip_poc(tmp_path):
    from gan.hints import NoHints
    poc_tree(tmp_path)
    (tmp_path / "gan_data" / "cyclegan_poc" / "data.yaml").write_text("names: [a]\ntrain: x\n")
    assert gc.find_data_yaml(str(tmp_path / "gan_data")) in (None, "") or "cyclegan_poc" not in gc.find_data_yaml(
        str(tmp_path / "gan_data"))
    elig, stats = separation.list_eligible_sources([str(tmp_path / "gan_data" / "cyclegan_poc")], "blade", NoHints(),
                                                   separation.HoldoutLineage(), EXTS)
    assert elig == [] and stats["considered"] == 0


def test_curation_run_finds_no_poc_images(tmp_path):
    p = poc_tree(tmp_path)
    cfg = gc.load_config(None, {"output_dir": str(tmp_path / "curation"), "images_dir": str(p.parent),
                                "class_names": NAMES})
    cfg["class_resolution"]["dataset_search_roots"] = []
    with pytest.raises(SystemExit) as ex:
        gc.run(cfg)
    assert "No real images" in str(ex.value)


def test_legacy_folder_scanners_filter_poc_data():
    base = os.path.dirname(POC_SRC)
    root = os.path.dirname(os.path.dirname(base))
    for f in ("gan_inventory.py", "gan_audit.py", "gan_synth.py"):
        src = open(os.path.join(root, f), encoding="utf-8").read()
        assert "gc.is_poc_working_data(f)" in src and "import gan_curation as gc" in src, f


# ---- cannot be treated as ground truth
def _annotation_setup(tmp_path, with_poc_marker):
    imgs = tmp_path / "Images"
    imgs.mkdir()
    rng = np.random.default_rng(5)
    for s in "ab":
        write_png(str(imgs / f"{s}.png"), rng.integers(0, 255, (600, 800, 3), dtype=np.uint8))
    cfg = gc.load_config(None, {})
    cfg["class_resolution"]["dataset_search_roots"] = []
    cfg["class_resolution"]["checkpoint"] = str(tmp_path / "m.pt")
    cfg["annotation_workflow"].update(workspace_dir=str(tmp_path / "ws"), ground_truth_dir=str(tmp_path / "gt"),
                                      anomaly_model=str(tmp_path / "m.pt"), components_model=str(tmp_path / "p.pt"),
                                      preview_width=400)
    cfg["output_dir"] = str(tmp_path / "out")
    ar.generate_suggestions(cfg, str(imgs), engine=FakeEngine(), checkpoint_loader=AR_LOADER)
    ar.approve_class_mapping(cfg, "Alice", ["crack", "damage", "erosion"])
    ar.record_review(cfg, "b", "verified_clean", "Alice")
    if with_poc_marker:
        (imgs / ".poc").write_text("{}")
    return cfg, ar.workflow_paths(cfg)


def test_poc_images_cannot_be_exported_as_ground_truth(tmp_path):
    ok_cfg, ok_paths = _annotation_setup(tmp_path / "control", False) if (tmp_path / "control").mkdir() is None else (None, None)
    assert ar.export_ground_truth(ok_cfg)["exported"] == 1  # control: the same flow does export real data
    (tmp_path / "bad").mkdir()
    cfg, paths = _annotation_setup(tmp_path / "bad", True)
    res = ar.export_ground_truth(cfg)
    assert res["exported"] == 0 and os.listdir(paths["gt_labels"]) == []
    assert any(s.get("reason") == POC for s in res.get("skipped", []))


def test_suggestions_are_not_generated_for_poc_folders(tmp_path):
    p = poc_tree(tmp_path)
    cfg, _ = _annotation_setup(tmp_path / "ws_case", False) if (tmp_path / "ws_case").mkdir() is None else (None, None)
    try:
        res = ar.generate_suggestions(cfg, str(p.parent), engine=FakeEngine(), checkpoint_loader=AR_LOADER)
        assert res["created"] == []
    except (SystemExit, ar.ReviewError):
        pass  # refusing outright is also acceptable: no suggestion, hence no ground truth, can exist


# ---- cannot be hold-out candidates
def test_poc_data_cannot_enter_a_holdout(tmp_path):
    p = poc_tree(tmp_path)
    with pytest.raises(gc.HoldoutViolation):
        gc.assert_valid_holdout_members([str(p)])
    root = str(tmp_path / "gan_data" / "cyclegan_poc")
    rec = {"synthetic": False, "file": os.path.relpath(str(p), root), "status": "clean", "annotation_status": "clean_verified",
           "defect_classes": []}
    cfg = gc.load_config(None, {"output_dir": str(tmp_path / "out")})
    with pytest.raises(gc.HoldoutViolation):
        gc.create_holdout([rec], root, NAMES, cfg, str(tmp_path / "out"))
    manifest = {"root": root, "images": [{"file": rec["file"], "sha256": sha_file(str(p))}]}
    assert any(x.startswith("synthetic:") for x in gc.verify_holdout(manifest))


# ---- cannot be training-eligible synthetic data
def _forged_v2_manifest(d):
    os.makedirs(d, exist_ok=True)
    json.dump({"batch_id": "forged", "status": "COMPLETED", "license_gate_status": "APPROVED",
               "class_source": {"authoritative": True}, "source_frames": []},
              open(os.path.join(d, "batch_manifest.json"), "w"))


def test_poc_data_is_never_training_eligible_even_with_a_forged_manifest(tmp_path):
    lineage = separation.lineage_from_manifest({"root": "", "images": [{"file": "z.png", "sha256": "0" * 64}]})
    control = str(tmp_path / "synthetic" / "b_control")
    _forged_v2_manifest(control)
    res = separation.evaluate_eligibility(control, lineage)
    # control: outside a PoC tree the forged manifest is judged as a governed batch. Since US-GAN-03 it is blocked only by
    # the label checks (no labeled image) and the class-mapping production approval, not by the PoC rule.
    assert res["kind"] == "v2" and res["training_eligible"] is False
    assert set(res["reasons"]) == {"CLASS_MAPPING_NOT_PRODUCTION_APPROVED", "NO_LABELED_IMAGES", "QUALITY_GATE_NOT_PASSED"}
    forged = str(tmp_path / "gan_data" / "cyclegan_poc" / "forged")
    _forged_v2_manifest(forged)
    bad = separation.evaluate_eligibility(forged, lineage)
    assert bad["training_eligible"] is False and bad["evaluation_eligible"] is False
    assert bad["kind"] == "poc_working_data" and bad["reasons"] == [POC]
    marker_dir = str(tmp_path / "custom_root" / "forged2")
    _forged_v2_manifest(marker_dir)
    open(os.path.join(marker_dir, ".poc"), "w").write("{}")
    assert separation.evaluate_eligibility(marker_dir, lineage)["reasons"] == [POC]


def test_prepared_run_is_not_eligible(env):
    env.run()
    res = separation.evaluate_eligibility(os.path.join(env.out, "r1"), separation.HoldoutLineage())
    assert res["training_eligible"] is False and res["evaluation_eligible"] is False and res["reasons"] == [POC]