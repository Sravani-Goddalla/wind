"""Shared fixtures for the gan/ package tests. Nothing here touches the real repo data."""
import hashlib
import json
import os
import sys
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import gan_curation as gc  # noqa: E402

NAMES = ["crack", "damage", "erosion", "corrosion", "shoe mark"]
RECT = (150, 100, 750, 620)  # smooth red "blade" region inside each test frame (x1, y1, x2, y2)


def sha_file(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def write_png(path, arr):
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def make_frame(path, seed, w=900, h=700, rect=RECT, smooth=True):
    rng = np.random.default_rng(seed)
    img = rng.integers(55, 125, (h, w, 3), dtype=np.uint8)
    x1, y1, x2, y2 = rect
    if smooth:
        base = np.array([40, 55, 205], np.int16)
        img[y1:y2, x1:x2] = np.clip(base + rng.integers(-1, 2, (y2 - y1, x2 - x1, 3)), 0, 255).astype(np.uint8)
    write_png(path, img)


def write_suggestion(sdir, image_path, sha, comps, defects=()):
    os.makedirs(sdir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(image_path))[0]
    with open(os.path.join(sdir, stem + ".json"), "w", encoding="utf-8") as f:
        json.dump({"image_id": stem, "image_path": image_path, "image_sha256": sha,
                   "annotation_status": "model_predicted", "model_predicted": True,
                   "components": comps, "defects": [{"bbox_xyxy": list(b)} for b in defects]}, f)


def write_holdout_manifest(cfg, root, items):
    """items: [(relative_file, sha256)] -> a minimal locked-hold-out-shaped manifest in the curation dir."""
    out = gc.resolve_output_dir(cfg)
    os.makedirs(out, exist_ok=True)
    m = {"created": "2026-01-01T00:00:00", "locked": True, "synthetic_allowed": False, "root": root,
         "classes": NAMES, "image_count": len(items), "images_per_defect_class": {}, "clean_images": 0,
         "images": [{"file": f, "sha256": s, "status": "defective", "annotation_status": "ground_truth",
                     "defect_classes": []} for f, s in items]}
    with open(os.path.join(out, gc.HOLDOUT_MANIFEST), "w", encoding="utf-8") as fh:
        json.dump(m, fh)
    return m


@pytest.fixture
def gan_env(tmp_path):
    imgs = tmp_path / "real"
    imgs.mkdir()
    frames, shas = [], []
    ws = tmp_path / "ws"
    for i in range(3):
        p = str(imgs / f"frame{i}.png")
        make_frame(p, seed=100 + i)
        sha = sha_file(p)
        frames.append(p)
        shas.append(sha)
        write_suggestion(str(ws / "suggestions"), p, sha,
                         [{"class": "blade", "confidence": 0.9, "bbox_xyxy": list(map(float, RECT))},
                          {"class": "tower", "confidence": 0.8, "bbox_xyxy": [0.0, 0.0, 60.0, 60.0]}])
    os.makedirs(ws, exist_ok=True)
    with open(ws / "class_mapping.json", "w", encoding="utf-8") as f:
        json.dump({"names": NAMES, "mapping_hash": "h" * 64, "approved_by": "tester"}, f)

    cfg = gc.load_config(None, {"output_dir": str(tmp_path / "curation")})
    cfg["class_resolution"]["dataset_search_roots"] = []
    cfg["class_resolution"]["checkpoint"] = str(tmp_path / "missing.pt")
    cfg["annotation_workflow"].update(workspace_dir=str(ws), ground_truth_dir=str(tmp_path / "gt"))
    cfg["synthetic_generation"].update(synthetic_root=str(tmp_path / "synthetic"), crop_size=512, patch_size=256,
                                       surface_window=100, max_attempts_per_sample=4)
    return SimpleNamespace(cfg=cfg, tmp=tmp_path, imgs=str(imgs), frames=frames, shas=shas, ws=str(ws),
                           root=str(tmp_path / "synthetic"))


@pytest.fixture(autouse=True)
def _registered_test_guidelines(tmp_path_factory, monkeypatch):
    """Review tests use the made-up version 'G-1.0'. Unregistered guideline versions fail closed, so G-1.0 is registered here.

    It is registered with a SYNTHETIC, TEST-ONLY approval (status TEST_ONLY, the reserved synthetic values, a visible warning) in a
    throw-away folder that also holds a COPY of the real guideline. A TEST_ONLY approval never makes a verdict count. Nothing in the
    repository, the real guideline folder or the real crop-review audit log is touched."""
    wf = sys.modules.get("gan.review.workflow")
    if wf is None:  # tests that never import the review workflow need nothing
        yield
        return
    import shutil
    d = tmp_path_factory.mktemp("guidelines_TEST_ONLY")
    src = wf.REAL_GUIDELINE_DIR  # always the real folder, never a folder another test redirected to
    for name in os.listdir(src):
        p = os.path.join(src, name)
        if os.path.isfile(p) and name.endswith(".md"):
            shutil.copyfile(p, os.path.join(str(d), name))
        elif os.path.isdir(p):
            shutil.copytree(p, os.path.join(str(d), name))
    (d / "g_1_0.md").write_text("---\nguideline_version: G-1.0\nguideline_status: PROJECT_REVIEW_REQUIRED\ndomain_expert_reviewed: false\n---\n\n"
                                "# SYNTHETIC test guideline G-1.0 (TEST DATA ONLY)\n\n**guideline_status = PROJECT_REVIEW_REQUIRED**\n",
                                encoding="utf-8")
    wf.approve_guideline("G-1.0", wf.SYNTHETIC_APPROVER_NAME, wf.SYNTHETIC_APPROVER_ROLE, "2026-01-01T00:00:00+00:00",
                         wf.SYNTHETIC_EVIDENCE_REF, "Test Operator", directory=str(d), test_only=True)
    monkeypatch.setattr(wf, "GUIDELINE_DIR", str(d))
    yield


@pytest.fixture
def count_test_only_approvals(monkeypatch):
    """OPT-IN and TEST-ONLY: lets verdicts recorded under a SYNTHETIC test-only approval count, so the agreement / adjudication / ratification
    ARITHMETIC can be tested in a throw-away workspace. It changes an in-memory setting for one test only (monkeypatch undoes it). It is
    never used by the CLI or the real workspace, which keep counting only genuine APPROVED_BY_PROJECT guidelines."""
    import gan.review.workflow as wf
    monkeypatch.setattr(wf, "VERIFYING_GUIDELINE_STATUSES", (wf.APPROVED_STATUS, wf.TEST_ONLY_STATUS))
    yield
