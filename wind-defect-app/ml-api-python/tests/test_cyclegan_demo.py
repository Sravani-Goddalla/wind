"""CycleGAN client demo path (DEMO_EXPERIMENT_ONLY): selection, policy and metadata. No model is run here."""
import json
import os

import pytest

from gan.poc import cyclegan_demo as demo
from gan.poc import cyclegan_infer, cyclegan_poc

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSET = os.path.join(HERE, "gan_data", "crop_review", "candidates", "cset_6ec0b49164e3")
LOG = os.path.join(HERE, "gan_data", "crop_review", "audit", "crop_review_log.jsonl")


def _real():
    man = json.load(open(os.path.join(CSET, "candidate_manifest.json"), encoding="utf-8"))
    events = [json.loads(l) for l in open(LOG, encoding="utf-8") if l.strip()]
    return man, events


def test_policy_is_demo_only_and_never_eligible():
    p = demo.DEMO_POLICY
    assert p["purpose"] == "DEMO_EXPERIMENT_ONLY" and p["synthetic"] is True and p["production_validated"] is False
    assert p["training_eligible"] is False and p["evaluation_eligible"] is False and p["label_source"] == "none"
    assert p["production_use_allowed"] is False and p["data_classification"] == "POC_SYNTHETIC_WORKING_DATA"
    assert demo.DEMO_MAX_OUTPUTS == 30 and cyclegan_infer.MAX_OUTPUTS == 2  # the smoke cap is unchanged
    assert any("NOT evidence of real erosion" in l for l in demo.LIMITATIONS) and len(demo.LIMITATIONS) >= 8


def test_generic_stage_commands_stay_locked():
    src = open(cyclegan_poc.__file__, encoding="utf-8").read()
    assert "STAGE_NOT_APPROVED" in src


def test_selection_on_real_candidates_matches_the_group_safe_plan_read_only():
    man, events = _real()
    sel = demo.select_demo(man["crops"], demo.agreed_verdicts(events), {e["crop_id"] for e in events if e.get("type") == "crop_review"})
    ck = sel["checks"]
    assert ck["counts"] == {"trainA": 19, "trainB": 16, "inputs_A": 13, "inputs_B": 7} and ck["counts_match_plan"]
    assert ck["group_overlap_train_vs_inference"] == [] and ck["frame_overlap_train_vs_inference"] == []
    assert ck["excluded_crops_used"] == []
    assert len({c["visual_group_id"] for c in sel["trainA"]}) == 12 and len({c["visual_group_id"] for c in sel["trainB"]}) == 11
    assert all(r["crop"]["crop_id"] != "CRP-52a0e0b31f0b4848" for r in sel["inputs"])


def test_agreed_verdicts_only_counts_matching_reviewers():
    ev = [{"type": "crop_review", "crop_id": "a", "reviewer_slot": "reviewer_1", "verdict": "x"},
          {"type": "crop_review", "crop_id": "a", "reviewer_slot": "reviewer_2", "verdict": "x"},
          {"type": "crop_review", "crop_id": "b", "reviewer_slot": "reviewer_1", "verdict": "x"},
          {"type": "crop_review", "crop_id": "b", "reviewer_slot": "reviewer_2", "verdict": "y"},
          {"type": "crop_review", "crop_id": "c", "reviewer_slot": "reviewer_1", "verdict": "x"}]
    assert demo.agreed_verdicts(ev) == {"a": "x"}


def _item(**over):
    it = {"crop_id": "CRP-1", "file": "inputs/A/CRP-1.png", "sha256": "a" * 64, "visual_group_id": "G1", "source_frame": "f.png",
          "source_frame_sha256": "b" * 64, "review_status": "unreviewed", "coarse_similarity_to_training_crop": True,
          "min_dhash_bits_to_training_crop": 6}
    it.update(over)
    return it


def test_output_metadata_records_every_required_field():
    m = demo.build_demo_meta(run_id="r", item=_item(), direction="G_A healthy->erosion style", output_file="outputs/x.png",
                             output_sha256="c" * 64, checkpoint={"relative": "e/latest_net_G_A.pth", "sha256": "d" * 64, "size": 1,
                                                                 "training_run_id": "t"},
                             repo_commit="2a7a", generated_at="2026-01-01T00:00:00+00:00", seed=1, demo_dir="D")
    for k, v in {"synthetic": True, "purpose": "DEMO_EXPERIMENT_ONLY", "generator": "CycleGAN", "run_id": "r",
                 "source_crop_id": "CRP-1", "source_frame": "f.png", "source_sha256": "a" * 64, "checkpoint_sha256": "d" * 64,
                 "cyclegan_repository_commit": "2a7a", "output_sha256": "c" * 64, "production_validated": False,
                 "training_eligible": False, "evaluation_eligible": False, "label_source": "none", "label_file": None,
                 "coarse_similarity_to_training_crop": True}.items():
        assert m[k] == v, k
    assert m["generated_at"] and m["direction"].startswith("G_A") and m["yolo_label_created"] is False


def test_contact_sheet_is_watermarked_and_shows_every_row():
    rows = [dict(_item(crop_id=f"CRP-{i}", coarse_similarity_to_training_crop=(i == 0)), direction="G_A", source_crop_id=f"CRP-{i}",
                 source_review_status="unreviewed", output_file=f"outputs/{i}.png", original_rel=f"../in/{i}.png") for i in range(20)]
    page = demo.contact_sheet_html(rows, "run")
    assert "CYCLEGAN POC - DEMO EXPERIMENT ONLY" in page and "NOT PRODUCTION VALIDATED" in page
    assert page.count("<tr><td>") == 20 and page.count("coarse similarity to a training crop") == 1
    assert "none were selected or hidden" in page
