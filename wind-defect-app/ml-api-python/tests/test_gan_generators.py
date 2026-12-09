import copy
import hashlib

import numpy as np
import pytest

import gan_curation as gc
from conftest import NAMES, RECT, make_frame, sha_file  # noqa: E402
from gan import settings
from gan.generators.base import SyntheticGenerator
from gan.generators.inpainting import InpaintingGenerator
from gan.generators.procedural import ProceduralV2Generator
from gan.generators.registry import GeneratorRegistry, default_registry
from gan.generators.translation import TranslationGenerator
from gan.jobs import BatchRunner
from gan.licensing import ApprovalRegistry
from gan.models import (ApprovalRecordInvalid, BatchRequest, GenerationMode, GeneratorNotApproved,
                        GeneratorNotAvailable, InvalidRequest, LicenseStatus, SampleFailure, SampleRequest,
                        SourceFrame, UnsupportedClass, UnsupportedComponent)

OK_EVIDENCE = {"approved_by": "owner", "approved_at": "2026-01-01T00:00:00+00:00", "evidence": "ticket-123"}
PARAMS = {"crop_size": 512, "patch_size": 256, "surface_window": 100, "surface_tries": 150,
          "other_component_overlap_max": 0.2, "avoid_predicted_defects": True, "label_alpha_threshold": 0.10,
          "min_mask_pixels": 20, "field_conditions": False}


def approvals(**records):
    return ApprovalRegistry.from_dict({"generators": records})


def sample_request(path, seed=7, cls="erosion", comp="blade", boxes=None, defects=None, params=None, img=None):
    import cv2
    image = img if img is not None else cv2.imread(path)
    image.setflags(write=False)
    return SampleRequest(
        sample_index=0, target_class=cls, class_id=NAMES.index(cls), component=comp, seed=seed,
        source=SourceFrame(path, sha_file(path), image.shape[1], image.shape[0]), image=image,
        component_boxes=boxes if boxes is not None else [
            {"class": "blade", "confidence": 0.9, "bbox_xyxy": list(map(float, RECT))}],
        predicted_defect_boxes=defects or [], parameters=params or dict(PARAMS))


# ------------------------------------------------------------------ interface
def test_interface_is_abstract_and_exposes_required_capabilities():
    with pytest.raises(TypeError):
        SyntheticGenerator()
    cap = ProceduralV2Generator().capabilities()
    for k in ("name", "version", "generation_modes", "supported_classes", "supported_components",
              "requires_gpu", "requires_weights", "declared_license_status", "technique", "available"):
        assert k in cap
    assert (cap["name"], cap["version"], cap["key"]) == ("procedural", "v2", "procedural-v2")
    assert cap["generation_modes"] == ["MASK_GUIDED_SYNTHESIS"]
    assert cap["requires_gpu"] is False and cap["requires_weights"] is False
    assert cap["supported_components"] == ["blade"]  # tower / nacelle are NOT claimed
    assert cap["technique"] == "PROCEDURAL_RENDERING"  # never presented as GAN or diffusion


def test_no_backend_declares_itself_approved():
    for key in default_registry().keys():
        assert default_registry().get_class(key).license_status is not LicenseStatus.APPROVED


def test_registry_registers_defaults_and_rejects_duplicates():
    reg = default_registry()
    assert reg.keys() == ["inpainting-v0", "procedural-v2", "translation-v0"]
    with pytest.raises(InvalidRequest, match="already registered"):
        reg.register(ProceduralV2Generator)
    with pytest.raises(InvalidRequest, match="unknown generator"):
        reg.get_class("nope-v1")


# ------------------------------------------------------------------ license gate
def test_unapproved_generator_is_rejected_in_production():
    reg = default_registry()
    for key in reg.keys():
        with pytest.raises(GeneratorNotApproved) as e:
            reg.resolve(key, ApprovalRegistry.load(), development_only=False)
        assert str(e.value).startswith("GENERATOR_NOT_APPROVED")


def test_development_only_is_distinct_from_approved():
    reg = default_registry()
    gen, gate = reg.resolve("procedural-v2", ApprovalRegistry.load(), development_only=True)
    assert gate == "DEVELOPMENT_ONLY" and gate != "APPROVED"
    assert isinstance(gen, ProceduralV2Generator)
    appr = approvals(**{"procedural-v2": {"license_status": "APPROVED", **OK_EVIDENCE}})
    assert reg.resolve("procedural-v2", appr, development_only=False)[1] == "APPROVED"
    assert reg.resolve("procedural-v2", appr, development_only=True)[1] == "APPROVED"  # flag is irrelevant then


@pytest.mark.parametrize("status", ["UNKNOWN", "NOT_APPROVED", "RESEARCH_ONLY"])
def test_development_only_never_unlocks_third_party_or_unapproved(status):
    reg = default_registry()
    appr = approvals(**{"procedural-v2": {"license_status": status, "development_only_allowed": True}})
    with pytest.raises(GeneratorNotApproved, match="only permits internal code"):
        reg.resolve("procedural-v2", appr, development_only=True)


def test_development_only_requires_the_flag_in_the_register():
    appr = approvals(**{"procedural-v2": {"license_status": "INTERNAL_CODE_PENDING_PROJECT_APPROVAL",
                                          "development_only_allowed": False}})
    with pytest.raises(GeneratorNotApproved):
        default_registry().resolve("procedural-v2", appr, development_only=True)


def test_approved_requires_evidence():
    with pytest.raises(ApprovalRecordInvalid, match="evidence"):
        approvals(**{"x-v1": {"license_status": "APPROVED", "approved_by": "a", "approved_at": "t"}})
    with pytest.raises(ApprovalRecordInvalid):
        approvals(**{"x-v1": {"license_status": "APPROVED"}})
    with pytest.raises(ApprovalRecordInvalid, match="unknown license_status"):
        approvals(**{"x-v1": {"license_status": "SORT_OF_FINE"}})
    approvals(**{"x-v1": {"license_status": "APPROVED", **OK_EVIDENCE}})


def test_shipped_register_approves_nothing():
    reg = ApprovalRegistry.load()
    assert reg.sha256 and len(reg.sha256) == 64
    for kind in ("generators", "tools"):
        for key, rec in reg.data[kind].items():
            assert rec["license_status"] != "APPROVED", f"{kind}:{key}"
    assert reg.status("procedural-v2") is LicenseStatus.INTERNAL_CODE_PENDING_PROJECT_APPROVAL
    assert reg.status("procedural-v1") is LicenseStatus.NOT_APPROVED
    for name in ("cyclegan", "pix2pix", "diffusion", "ultralytics", "model_weights"):
        assert reg.tool_status(name) is LicenseStatus.UNKNOWN
    assert reg.status("never-heard-of-it") is LicenseStatus.UNKNOWN


def test_describe_reports_runnability():
    rows = {r["key"]: r for r in default_registry().describe(ApprovalRegistry.load())}
    assert rows["procedural-v2"]["runnable_production"] is False
    assert rows["procedural-v2"]["runnable_development_only"] is True
    assert rows["translation-v0"]["runnable_development_only"] is False
    assert rows["inpainting-v0"]["blocked_by_production"] == "GENERATOR_NOT_APPROVED"


# ------------------------------------------------------------------ disabled backends
@pytest.mark.parametrize("cls,mode", [(TranslationGenerator, GenerationMode.HEALTHY_TO_DEFECT_TRANSLATION),
                                      (InpaintingGenerator, GenerationMode.MASK_GUIDED_SYNTHESIS)])
def test_disabled_backends_declare_but_cannot_run(cls, mode):
    cap = cls().capabilities()
    assert cap["available"] is False and cap["requires_weights"] is True and cap["requires_gpu"] is True
    assert cap["generation_modes"] == [mode.value] and cap["technique"] == "UNIMPLEMENTED_DECLARATION"
    assert cap["supported_classes"] == [] and cap["supported_components"] == []
    reg = default_registry()
    for dev in (False, True):  # the development flag does not unlock them
        with pytest.raises(GeneratorNotApproved) as e:
            reg.resolve(cls.key(), ApprovalRegistry.load(), development_only=dev)
        assert "GENERATOR_NOT_APPROVED" in str(e.value)
    with pytest.raises(GeneratorNotAvailable) as e:  # even an APPROVED record cannot make a stub run
        reg.resolve(cls.key(), approvals(**{cls.key(): {"license_status": "APPROVED", **OK_EVIDENCE}}))
    assert str(e.value).startswith("GENERATOR_NOT_AVAILABLE")
    with pytest.raises(GeneratorNotAvailable):
        cls().generate(None)


def test_runner_refuses_disabled_backends(gan_env):
    runner = BatchRunner(gan_env.cfg)
    for key in ("translation-v0", "inpainting-v0"):
        with pytest.raises(GeneratorNotApproved):
            runner.submit(BatchRequest(generator=key, target_class="erosion", component="blade", quantity=1,
                                       batch_seed=1, development_only=True))
    import os
    assert not os.path.exists(gan_env.root)  # nothing was created


# ------------------------------------------------------------------ class mapping + component
def test_class_mapping_prefers_approved_mapping(gan_env):
    names, src = settings.resolve_classes(gan_env.cfg)
    assert names == NAMES and src["type"] == "approved_class_mapping" and src["authoritative"] is True


def test_class_mapping_falls_back_to_existing_resolution_and_records_source(gan_env):
    import os
    os.remove(os.path.join(gan_env.ws, "class_mapping.json"))
    cfg = copy.deepcopy(gan_env.cfg)
    cfg["class_names"] = ["a", "b"]
    names, src = settings.resolve_classes(cfg)
    assert names == ["a", "b"] and src["type"] == "project_config" and src["authoritative"] is True
    cfg["class_names"] = None
    names, src = settings.resolve_classes(cfg, checkpoint_loader=lambda p: {0: "crack", 1: "erosion"})
    assert names == ["crack", "erosion"] and src["type"] == "model_checkpoint" and src["authoritative"] is False
    cfg["class_resolution"]["allow_checkpoint_fallback"] = False
    with pytest.raises(InvalidRequest, match="no class mapping"):
        settings.resolve_classes(cfg)


def test_unsupported_component_is_rejected_clearly(gan_env):
    runner = BatchRunner(gan_env.cfg)
    for comp in ("tower", "nacelle", "hub"):
        with pytest.raises(UnsupportedComponent) as e:
            runner.submit(BatchRequest(generator="procedural-v2", target_class="erosion", component=comp,
                                       quantity=1, batch_seed=1, development_only=True))
        assert str(e.value).startswith("UNSUPPORTED_COMPONENT")


def test_unsupported_class_rejected_when_not_in_mapping_or_without_recipe(gan_env):
    runner = BatchRunner(gan_env.cfg)
    with pytest.raises(UnsupportedClass, match="not in the class mapping"):
        runner.submit(BatchRequest(generator="procedural-v2", target_class="rust", component="blade",
                                   quantity=1, batch_seed=1, development_only=True))
    import json, os
    with open(os.path.join(gan_env.ws, "class_mapping.json"), "w") as f:
        json.dump({"names": NAMES + ["rust"], "mapping_hash": "x" * 64}, f)
    with pytest.raises(UnsupportedClass, match="no recipe"):
        runner.submit(BatchRequest(generator="procedural-v2", target_class="rust", component="blade",
                                   quantity=1, batch_seed=1, development_only=True))


# ------------------------------------------------------------------ procedural-v2 behaviour
def test_procedural_generates_mask_label_box_and_records_parameters(gan_env):
    res = ProceduralV2Generator().generate(sample_request(gan_env.frames[0]))
    assert res.image.shape == (512, 512, 3) and res.image.dtype == np.uint8
    assert res.mask.shape == (512, 512) and res.mask.dtype == np.uint8 and int(res.mask.max()) > 0
    x1, y1, x2, y2 = res.label_box_xyxy
    assert 0 <= x1 < x2 <= 512 and 0 <= y1 < y2 <= 512
    inside = res.mask[y1:y2, x1:x2]
    assert (res.mask >= 26).sum() == (inside >= 26).sum()  # the label box encloses the whole mask
    assert res.mode is GenerationMode.MASK_GUIDED_SYNTHESIS and res.target_class == "erosion"
    p = res.parameters
    assert p["recipe"]["name"] == "erosion" and "rx" in p["recipe"]
    assert p["placement"]["crop_origin_xy"] and p["label"]["source"] == "generation_mask"
    assert p["limits"]["surface_window"] == 100


@pytest.mark.parametrize("cls", NAMES)
def test_every_recipe_runs(gan_env, cls):
    res = ProceduralV2Generator().generate(sample_request(gan_env.frames[1], cls=cls, seed=11))
    assert res.mask.max() > 0 and res.parameters["recipe"]["name"] == cls


def test_procedural_does_not_modify_the_source_frame(gan_env):
    import cv2
    img = cv2.imread(gan_env.frames[0])
    before = hashlib.sha256(img.tobytes()).hexdigest()
    ProceduralV2Generator().generate(sample_request(gan_env.frames[0], img=img))
    assert hashlib.sha256(img.tobytes()).hexdigest() == before
    with pytest.raises(ValueError):  # the request view is read-only
        img[0, 0, 0] = 1
    only_patch = ProceduralV2Generator().generate(sample_request(gan_env.frames[0], img=img))
    assert (only_patch.image != 0).any()


def test_procedural_same_request_same_pixels_and_masks(gan_env):
    a = ProceduralV2Generator().generate(sample_request(gan_env.frames[0], seed=1234))
    b = ProceduralV2Generator().generate(sample_request(gan_env.frames[0], seed=1234))
    c = ProceduralV2Generator().generate(sample_request(gan_env.frames[0], seed=1235))
    assert np.array_equal(a.image, b.image) and np.array_equal(a.mask, b.mask)
    assert a.parameters == b.parameters
    assert not np.array_equal(a.mask, c.mask)


def test_field_conditions_are_deterministic_and_leave_mask_unchanged(gan_env):
    p = dict(PARAMS, field_conditions=True)
    a = ProceduralV2Generator().generate(sample_request(gan_env.frames[0], seed=5, params=p))
    b = ProceduralV2Generator().generate(sample_request(gan_env.frames[0], seed=5, params=p))
    plain = ProceduralV2Generator().generate(sample_request(gan_env.frames[0], seed=5))
    assert np.array_equal(a.image, b.image) and np.array_equal(a.mask, plain.mask)


def test_procedural_failure_modes_are_explicit(gan_env, tmp_path):
    g = ProceduralV2Generator()
    with pytest.raises(SampleFailure) as e:
        g.generate(sample_request(gan_env.frames[0], boxes=[]))
    assert e.value.code == "NO_COMPONENT_HINT"
    small = str(tmp_path / "small.png")
    make_frame(small, 1, w=300, h=300, rect=(10, 10, 290, 290))
    with pytest.raises(SampleFailure) as e:
        g.generate(sample_request(small))
    assert e.value.code == "FRAME_TOO_SMALL"
    rough = str(tmp_path / "rough.png")
    make_frame(rough, 2, smooth=False)
    with pytest.raises(SampleFailure) as e:
        g.generate(sample_request(rough))
    assert e.value.code == "NO_SUITABLE_SURFACE"


def test_placement_avoids_other_components_and_predicted_defects(gan_env):
    g = ProceduralV2Generator()
    cover_tower = [{"class": "blade", "confidence": 0.9, "bbox_xyxy": list(map(float, RECT))},
                   {"class": "tower", "confidence": 0.9, "bbox_xyxy": list(map(float, RECT))}]
    with pytest.raises(SampleFailure) as e:
        g.generate(sample_request(gan_env.frames[0], boxes=cover_tower))
    assert e.value.code == "NO_SUITABLE_SURFACE"
    with pytest.raises(SampleFailure) as e:
        g.generate(sample_request(gan_env.frames[0], defects=[list(map(float, RECT))]))
    assert e.value.code == "NO_SUITABLE_SURFACE"
    p = dict(PARAMS, avoid_predicted_defects=False)
    g.generate(sample_request(gan_env.frames[0], defects=[list(map(float, RECT))], params=p))
