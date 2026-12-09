"""Validation of the US-GAN-09 documentation artifacts (no network, no model, no production code)."""
import csv
import hashlib
import json
import os
import re

import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR = os.path.join(HERE, "gan", "evaluations", "us_gan_09")
APPROVALS = os.path.join(HERE, "gan", "generator_approvals.json")
# SHA-256 of gan/generator_approvals.json recorded before US-GAN-09 started. It must never change in this task.
APPROVALS_SHA256 = "53c6342f9e34299519bc10e34d50e2e1959ba92dec0122d92205d4a01eeb760f"

FILES = ["evaluation.json", "decision_matrix.csv", "license_register_draft.json", "model_review_template.json",
         "environment_recommendation.md", "US_GAN_09_Evaluation_Report.md", "sources.md"]
ASSESSMENTS = {"PERMISSIVE_BUT_REVIEW_REQUIRED", "NON_COMMERCIAL", "MODEL_SPECIFIC_REVIEW_REQUIRED", "UNKNOWN",
               "INTERNAL_APPROVAL_REQUIRED", "NOT_SUITABLE_FOR_CLIENT_PRODUCTION", "BLOCKED_PENDING_LEGAL_REVIEW"}
ORDER = ["NOT_RECOMMENDED", "RESEARCH_ONLY", "DEVELOPMENT_ONLY", "PRODUCTION_CANDIDATE_PENDING_APPROVAL"]
GATE = ("LEGAL", "LICENSE", "PRIVACY", "DATA")
SPEC_WEIGHTS = {"license_client": 0.25, "controllability_labels": 0.20, "realism": 0.15, "data_readiness": 0.15,
                "integration": 0.10, "runtime": 0.10, "reproducibility_audit": 0.05}
LAYERS = ("software", "model_weights", "training_data", "outputs")


def load(name):
    with open(os.path.join(DIR, name), encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def ev():
    return load("evaluation.json")


@pytest.fixture(scope="module")
def rows():
    with open(os.path.join(DIR, "decision_matrix.csv"), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def eligible(c, f, w):
    """Independent re-implementation of the documented eligibility rules."""
    if any(b["prohibits_client_production"] for b in c["blockers"]):
        cleared = "NOT_RECOMMENDED" if w < 3.0 else "RESEARCH_ONLY"
    elif not c["rankable_as_generator"]:
        cleared = "RESEARCH_ONLY"
    elif c["executable_now"] and f["F10"] < 3:
        cleared = "DEVELOPMENT_ONLY"
    elif w < 3.0:
        cleared = "NOT_RECOMMENDED"
    elif f["F10"] < 3:
        cleared = "RESEARCH_ONLY"
    else:
        cleared = "PRODUCTION_CANDIDATE_PENDING_APPROVAL" if f["F18"] >= 2 else "RESEARCH_ONLY"
    gated = any(b["open"] and b["category"] in GATE for b in c["blockers"])
    cap = ("DEVELOPMENT_ONLY" if c["executable_now"] else "RESEARCH_ONLY") if gated else ORDER[-1]
    return cleared, min(cleared, cap, key=ORDER.index)


def strings(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from strings(v)


# ------------------------------------------------------------------ presence / parsing
def test_all_deliverables_exist_and_json_parses():
    for name in FILES:
        assert os.path.getsize(os.path.join(DIR, name)) > 200, name
    for name in ("evaluation.json", "license_register_draft.json", "model_review_template.json"):
        assert isinstance(load(name), dict)


def test_weights_total_100_percent_and_match_spec(ev, rows):
    assert ev["weights"] == SPEC_WEIGHTS and abs(sum(ev["weights"].values()) - 1.0) < 1e-9
    assert abs(ev["weights_total"] - 1.0) < 1e-9
    for r in rows:
        assert {g: float(r["weight_" + g]) for g in SPEC_WEIGHTS} == pytest.approx(SPEC_WEIGHTS)


def test_every_factor_is_in_exactly_one_group(ev):
    ids = [f["id"] for f in ev["factors"]]
    assert len(ids) == 19 and len(set(ids)) == 19
    grouped = [f for fs in ev["factor_groups"].values() for f in fs]
    assert sorted(grouped) == sorted(ids)


# ------------------------------------------------------------------ scores and arithmetic
def test_scores_are_1_to_5_with_reason_and_basis(ev):
    ids = [f["id"] for f in ev["factors"]]
    for c in ev["candidates"]:
        assert sorted(c["scores"]) == sorted(ids), c["id"]
        for fid, s in c["scores"].items():
            assert isinstance(s["score"], int) and 1 <= s["score"] <= 5, (c["id"], fid)
            assert len(s["reason"]) >= 40, (c["id"], fid)
            assert s["basis"], (c["id"], fid)
            for b in s["basis"]:
                assert b in ev["sources"] or b in ("ANALYSIS", "GENERAL_METHOD_KNOWLEDGE"), (c["id"], fid, b)


def test_csv_columns_and_weighted_scores_recompute(ev, rows):
    fids = [f["id"] for f in ev["factors"]]
    for col in ["candidate_id", "candidate", *fids, "weighted_score", "license_assessment", "blocking_conditions",
                "eligible_use_now", "eligible_use_if_blockers_cleared"] + ["weight_" + g for g in SPEC_WEIGHTS]:
        assert col in rows[0], col
    assert [r["candidate_id"] for r in rows] == [c["id"] for c in ev["candidates"]] and len(rows) == 7
    for r, c in zip(rows, ev["candidates"]):
        f = {k: int(r[k]) for k in fids}
        assert f == {k: v["score"] for k, v in c["scores"].items()}
        groups = {g: sum(f[x] for x in xs) / len(xs) for g, xs in ev["factor_groups"].items()}
        weighted = sum(groups[g] * SPEC_WEIGHTS[g] for g in SPEC_WEIGHTS)
        assert float(r["weighted_score"]) == pytest.approx(weighted, abs=1e-3)
        assert c["weighted_score"] == pytest.approx(weighted, abs=1e-3)
        for g in SPEC_WEIGHTS:
            assert float(r["group_" + g]) == pytest.approx(groups[g], abs=1e-3)
        assert r["blocking_conditions"].strip(), r["candidate_id"]


def test_ranking_is_consistent_with_scores(ev, rows):
    ranked = [(c["weighted_score"], c["id"]) for c in ev["candidates"] if c["rankable_as_generator"]]
    ranked.sort(reverse=True)
    by_id = {c["id"]: c for c in ev["candidates"]}
    for pos, (_, cid) in enumerate(ranked, 1):
        assert by_id[cid]["rank_among_generators"] == pos
    assert all(c["rank_among_generators"] is None for c in ev["candidates"] if not c["rankable_as_generator"])
    assert [cid for _, cid in ranked] == ev["sensitivity"]["rankings_among_generators"]["default"]


# ------------------------------------------------------------------ sources
def test_sources_have_explicit_urls_and_access_dates(ev):
    assert ev["evidence_access_date"] == "2026-11-12"
    for sid, s in ev["sources"].items():
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", s["accessed"]), sid
        assert s["access_status"], sid
        if s["type"] == "external":
            assert s["url"].startswith("https://"), sid
        else:
            assert s["path"], sid
        if s["access_status"].startswith("HTTP_"):
            assert not s["supports"] and s["note"], sid  # unreadable: nothing is claimed from it


def test_every_candidate_has_primary_sources(ev):
    by_id = {c["id"]: c for c in ev["candidates"]}
    for cid in ("C2", "C3", "C4", "C5"):  # candidates backed by an official repository
        kinds = [ev["sources"][b] for b in by_id[cid]["software"]["basis"]]
        assert any(k["type"] == "external" and k["kind"] in ("software", "maintenance") for k in kinds), cid
        assert by_id[cid]["official_url"].startswith("https://github.com/"), cid
    assert any(ev["sources"][b]["type"] == "external" for b in by_id["C6"]["license_assessment_basis"])
    assert any(ev["sources"][b]["type"] == "external" for b in by_id["C7"]["license_assessment_basis"])
    assert by_id["C1"]["software"]["basis"] and by_id["C1"]["official_url"] is None


def test_every_licence_conclusion_has_a_resolvable_source(ev):
    for c in ev["candidates"]:
        assert c["license_assessment"] in ASSESSMENTS, c["id"]
        assert c["license_assessment_basis"], c["id"]
        for layer in LAYERS:
            blk = c[layer]
            assert blk["basis"], (c["id"], layer)
            for b in blk["basis"]:
                assert b in ev["sources"], (c["id"], layer, b)
        for b in c["license_assessment_basis"]:
            assert b in ev["sources"]
        for m in ("software",):
            assert c[m]["assessment"] in ASSESSMENTS
        assert c["model_weights"]["assessment"] in ASSESSMENTS | {"NOT_APPLICABLE"}
        assert c["training_data"]["assessment"] in ASSESSMENTS | {"NOT_APPLICABLE"}
        assert c["outputs"]["assessment"] in ASSESSMENTS | {"NOT_APPLICABLE"}


def test_sources_md_lists_every_source_and_its_date(ev):
    text = open(os.path.join(DIR, "sources.md"), encoding="utf-8").read()
    for sid, s in ev["sources"].items():
        assert f"### {sid}:" in text, sid
        loc = s["url"] if s["type"] == "external" else s["path"]
        assert loc in text, sid
    assert text.count("Accessed: 2026-11-12") == len(ev["sources"])
    for heading in ("Software licence", "Model-weight evidence", "Training-data evidence"):
        assert heading in text


# ------------------------------------------------------------------ nothing approved / licences not conflated
def test_nothing_is_marked_approved(ev):
    assert "APPROVED" not in set(strings(ev))
    st = ev["status"]
    assert st["any_candidate_approved"] is False and st["legal_review_complete"] is False
    assert st["us_gan_09_complete"] is False
    assert not any(c["eligible_use_now"] == "PRODUCTION_CANDIDATE_PENDING_APPROVAL" for c in ev["candidates"])
    assert not any(m["assessment"] == "APPROVED" for m in ev["model_license_examples"])
    assert ev["recommendation"]["outcome"] == "NO PRODUCTION GENERATOR CAN CURRENTLY BE APPROVED"


def test_software_and_model_licences_are_not_conflated(ev):
    by_id = {c["id"]: c for c in ev["candidates"]}
    d = by_id["C5"]
    assert "Apache" in d["software"]["license_name"] and "Apache" not in d["model_weights"]["license"]
    assert d["software"]["assessment"] == "PERMISSIVE_BUT_REVIEW_REQUIRED"
    assert d["model_weights"]["assessment"] == "MODEL_SPECIFIC_REVIEW_REQUIRED"
    assert "NOT COVERED" in d["model_weights"]["license"]
    for cid in ("C2", "C3", "C4"):  # a software licence never implies a weight licence
        assert by_id[cid]["model_weights"]["assessment"] == "UNKNOWN"
    assert by_id["C4"]["software"]["assessment"] == "NOT_SUITABLE_FOR_CLIENT_PRODUCTION"
    assert by_id["C4"]["license_assessment"] == "NOT_SUITABLE_FOR_CLIENT_PRODUCTION"
    for c in ev["candidates"]:
        if c["software"]["assessment"] == "PERMISSIVE_BUT_REVIEW_REQUIRED":
            assert c["model_weights"]["assessment"] != "PERMISSIVE_BUT_REVIEW_REQUIRED", c["id"]
    assert by_id["C1"]["license_assessment"] == "INTERNAL_APPROVAL_REQUIRED"
    models = {m["model_id"]: m for m in ev["model_license_examples"]}
    assert len({m["hub_license_tag"] for m in models.values()}) >= 3  # not one licence
    assert all(m["status"] == "NOT_SELECTED" for m in models.values())


def test_stylegan_licence_facts_are_recorded(ev):
    c = next(x for x in ev["candidates"] if x["id"] == "C4")
    assert "non-commercial" in c["software"]["commercial_use"].lower() or "not allowed" in c["software"]["commercial_use"].lower()
    assert any(b["prohibits_client_production"] for b in c["blockers"])
    assert c["eligible_use_now"] == "NOT_RECOMMENDED" and c["license_assessment"] == "NOT_SUITABLE_FOR_CLIENT_PRODUCTION"


# ------------------------------------------------------------------ blockers override scores
def test_recorded_eligibility_matches_the_documented_rules(ev):
    for c in ev["candidates"]:
        f = {k: v["score"] for k, v in c["scores"].items()}
        cleared, now = eligible(c, f, c["weighted_score"])
        assert c["eligible_use_if_blockers_cleared"] == cleared, c["id"]
        assert c["eligible_use_now"] == now, c["id"]
        assert c["eligible_use_now"] in ORDER


def test_legal_data_privacy_blockers_override_a_high_score(ev):
    top = max(ev["candidates"], key=lambda c: c["weighted_score"])
    assert top["id"] == "C1" and top["weighted_score"] > 3.5
    assert top["eligible_use_now"] == "DEVELOPMENT_ONLY"  # best score, still capped
    for c in ev["candidates"]:
        if any(b["open"] and b["category"] in GATE for b in c["blockers"]):
            cap = "DEVELOPMENT_ONLY" if c["executable_now"] else "RESEARCH_ONLY"
            assert ORDER.index(c["eligible_use_now"]) <= ORDER.index(cap), c["id"]
    c6 = next(c for c in ev["candidates"] if c["id"] == "C6")
    assert c6["eligible_use_if_blockers_cleared"] == "PRODUCTION_CANDIDATE_PENDING_APPROVAL"
    assert c6["eligible_use_now"] == "RESEARCH_ONLY"


def test_rules_cap_a_perfect_score_with_an_open_legal_blocker():
    hypo = {"rankable_as_generator": True, "executable_now": False,
            "blockers": [{"open": True, "category": "LEGAL", "prohibits_client_production": False}]}
    perfect = {f"F{i:02d}": 5 for i in range(1, 20)}
    cleared, now = eligible(hypo, perfect, 5.0)
    assert cleared == "PRODUCTION_CANDIDATE_PENDING_APPROVAL" and now == "RESEARCH_ONLY"
    hypo["blockers"][0]["category"] = "RUNTIME"
    assert eligible(hypo, perfect, 5.0)[1] == "PRODUCTION_CANDIDATE_PENDING_APPROVAL"  # only gate categories cap
    hypo["blockers"] = [{"open": True, "category": "LICENSE", "prohibits_client_production": True}]
    assert eligible(hypo, perfect, 5.0) == ("RESEARCH_ONLY", "RESEARCH_ONLY")


# ------------------------------------------------------------------ data readiness / security
def test_data_readiness_values_and_needed_items(ev):
    for c in ev["candidates"]:
        d = c["data_readiness"]
        assert d["status"] in {"READY", "PARTIALLY_READY", "NOT_READY"}, c["id"]
        assert d["needed"], c["id"]
    st = {c["id"]: c["data_readiness"]["status"] for c in ev["candidates"]}
    assert st["C2"] == st["C3"] == st["C4"] == "NOT_READY"
    assert st["C6"] == "PARTIALLY_READY" and st["C1"] == "READY"


def test_security_items_use_unknown_without_evidence(ev):
    sec = {s["id"]: s for s in ev["security_privacy"]}
    for sid in ("SEC-01", "SEC-06", "SEC-07"):
        assert sec[sid]["status"] == "UNKNOWN"
    assert "approved internal environment" in sec["SEC-01"]["finding"]
    for s in ev["security_privacy"]:
        assert s["basis"] and all(b in ev["sources"] or b == "ANALYSIS" for b in s["basis"])


# ------------------------------------------------------------------ register draft / template
def test_register_draft_is_recommendations_only():
    d = load("license_register_draft.json")
    assert d["kind"] == "DRAFT_RECOMMENDATIONS_ONLY"
    entries = d["generators"] + d["tools"] + d["model_license_examples"]
    assert entries and all(e["recommended_register_status"] in d["allowed_register_statuses"] for e in entries)
    assert all(e["recommended_register_status"] != "APPROVED" and e["approval_evidence"] is None for e in entries)
    gen = {e["key"]: e for e in d["generators"]}
    assert gen["procedural-v2"]["recommended_register_status"] == "INTERNAL_CODE_PENDING_PROJECT_APPROVAL"
    tools = {e["key"]: e for e in d["tools"]}
    assert tools["stylegan2-ada"]["recommended_register_status"] == "NOT_APPROVED"
    assert tools["diffusers"]["recommended_register_status"] == "UNKNOWN"


def test_generator_approvals_json_is_byte_identical():
    assert hashlib.sha256(open(APPROVALS, "rb").read()).hexdigest() == APPROVALS_SHA256
    reg = json.load(open(APPROVALS, encoding="utf-8"))
    assert "APPROVED" not in {r["license_status"] for k in ("generators", "tools") for r in reg[k].values()}
    assert reg["generators"]["procedural-v2"]["license_status"] == "INTERNAL_CODE_PENDING_PROJECT_APPROVAL"


def test_model_review_template_has_every_required_field():
    t = load("model_review_template.json")
    need = ["model_id", "model_owner", "exact_revision_commit", "weight_hash", "model_card_url", "model_license",
            "acceptable_use_policy", "training_data_statement", "commercial_client_use_terms",
            "redistribution_restrictions", "output_restrictions", "safety_restrictions", "approval_evidence"]
    for n in need:
        assert n in t["required_fields"] and n in t["blank_record"], n
    rec = t["blank_record"]
    assert rec["decision"] == "NOT_REVIEWED"
    assert all(rec[n]["status"] == "UNKNOWN" and rec[n]["value"] is None for n in t["required_fields"] if n != "decision")
    assert "derivative_of_model_analysis" in t["required_fields"]
    assert any("library" in i.lower() for i in t["instructions"])


# ------------------------------------------------------------------ prose
def test_report_and_environment_documents_state_their_limits():
    rep = open(os.path.join(DIR, "US_GAN_09_Evaluation_Report.md"), encoding="utf-8").read()
    env = open(os.path.join(DIR, "environment_recommendation.md"), encoding="utf-8").read()
    for needle in ("NO PRODUCTION GENERATOR CAN CURRENTLY BE APPROVED", "Legal review is **not** complete",
                   "US-GAN-09 is **not** complete", "## 1. Executive summary", "## 9. Decision matrix",
                   "## 11. Blockers", "## 12. Required approvals", "## 13. Next actions", "Proof-of-concept entry criteria",
                   "Exit criteria for US-GAN-09", "DEVELOPMENT_ONLY"):
        assert needle in rep, needle
    assert "proposal only" in env and "No package was installed" in env and "SHA-256" in env
    assert "software bill of materials" in env.lower() and "Vulnerability scanning" in env


def test_no_generation_dependency_was_added_to_the_project():
    req = open(os.path.join(HERE, "requirements.txt"), encoding="utf-8").read().lower()
    for pkg in ("diffusers", "transformers", "accelerate", "safetensors", "stylegan", "cyclegan", "pix2pix", "xformers"):
        assert pkg not in req, pkg
