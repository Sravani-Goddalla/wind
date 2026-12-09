"""BLADE_EROSION_REVIEW_V1 guideline tests: content, status, verdict mapping, and enforcement in the workflow. No model, no CycleGAN."""
import os
import re
import shutil

import pytest

from conftest import sha_file
from gan.review import workflow as wf
from test_crop_review import build, decisions, env, frame_template, template, two_reviewers  # noqa: F401  (shared fixtures/helpers)

GUIDE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "gan", "review", "guidelines", "blade_erosion_review_v1.md")
VERSION = "BLADE_EROSION_REVIEW_V1"


@pytest.fixture(scope="module")
def text():
    return open(GUIDE, encoding="utf-8").read()


def section(text, start, end):
    s = text.index(start)
    return text[s:text.index(end, s + 1)] if end else text[s:]


# ----------------------------------------------------------------- identity and status
def test_guideline_declares_its_version_and_project_review_status(text):
    fm = wf.parse_front_matter(text)
    assert fm["guideline_version"] == VERSION
    assert fm["guideline_status"] == "PROJECT_REVIEW_REQUIRED"
    assert fm["domain_expert_reviewed"] == "false"
    assert "guideline_status = PROJECT_REVIEW_REQUIRED" in text


def test_guideline_is_not_presented_as_a_substitute_for_a_domain_expert(text):
    low = text.lower().replace("*", "")  # ignore Markdown bold markers
    assert "not a substitute for a suzlon domain expert" in low
    assert "not been reviewed or approved by a domain expert" in low
    assert not re.search(r"(certified|approved by suzlon|official standard|industry standard)", re.sub(r"not an engineering standard", "", low))
    assert text.count("[CONFIRM]") >= 5  # open items are visibly marked for the expert


def test_the_file_is_registered_and_hashable():
    info = wf.guideline_info(VERSION)
    assert info and info["status"] == "PROJECT_REVIEW_REQUIRED" and info["sha256"] == sha_file(GUIDE)
    assert wf.guideline_info("NO_SUCH_GUIDELINE") is None


# ----------------------------------------------------------------- the five verdicts
def test_all_five_verdicts_are_defined_and_match_the_workflow(text):
    assert wf.VERDICTS == ("healthy_blade_verified", "erosion_blade_verified", "other_defect", "uncertain_unusable", "not_blade")
    table = section(text, "## 2. The five verdicts", "### 2.1")
    for v in wf.VERDICTS:
        assert f"`{v}`" in table, v
    used = set(re.findall(r"`([a-z]+(?:_[a-z]+)+)`", text)) & set(
        v for v in re.findall(r"`([a-z_]+)`", text) if v.endswith(("_verified", "_defect", "_unusable", "_blade")))
    assert used == set(wf.VERDICTS)  # the guideline introduces no sixth verdict


@pytest.mark.parametrize("phrase", [
    "predominantly blade surface", "No visible erosion", "No visible crack", "No visible corrosion", "No obvious coating damage",
    "shoe mark or scuff", "No severe blur, glare or occlusion"])
def test_healthy_requires_every_listed_condition(text, phrase):
    healthy = section(text, "### 2.1", "### 2.2")
    assert phrase.lower() in healthy.lower()
    rules = re.findall(r"\| (HEALTHY-\d) \|", healthy)
    assert rules == [f"HEALTHY-{i}" for i in range(1, 8)]
    assert "All seven must be true" in healthy and "cannot be \"healthy\"" in healthy


@pytest.mark.parametrize("phrase", ["coating or material loss", "roughened or worn", "irregular edge wear", "exposed underlying material or primer",
                                    "progressive surface loss", "clean structural boundary"])
def test_erosion_indicators_are_described(text, phrase):
    assert phrase in section(text, "### 2.2", "### 2.3")


def test_erosion_is_distinguished_from_every_lookalike(text):
    sec3 = section(text, "## 3. Telling erosion apart", "## 4.")
    for head, key in (("### 3.2 Crack", "narrow, linear fracture or split"), ("### 3.3 Corrosion", "rust-like degradation or discoloration"),
                      ("### 3.4 General damage", "discrete chip, break, impact damage, gouge or missing structure"),
                      ("### 3.5 Shoe mark or scuff mark", "superficial surface mark without material loss"),
                      ("### 3.6 Normal blade-tip", "consistent, manufactured transition or feature")):
        assert head in sec3 and key in sec3, head
    assert "### 3.7 Quick comparison" in sec3


def test_uncertain_and_not_blade_triggers_are_listed(text):
    u = section(text, "### 2.4", "### 2.5")
    for phrase in ("Resolution is insufficient", "Lighting or glare", "ambiguous", "cannot be told apart confidently"):
        assert phrase in u
    assert [m for m in re.findall(r"\| (UNSURE-\d) \|", u)] == [f"UNSURE-{i}" for i in range(1, 5)]
    n = section(text, "### 2.5", "## 3.")
    for phrase in ("tower", "nacelle", "hub", "sky", "vegetation", "ground", "non-blade region"):
        assert phrase in n
    assert "NOTBLADE-1" in n


def test_notes_are_required_where_the_workflow_requires_them(text):
    assert set(wf.NOTES_REQUIRED) == {"other_defect", "uncertain_unusable"}
    assert "A note is **required** for `other_defect` and `uncertain_unusable`" in text


def test_every_verdict_maps_to_at_least_one_numbered_acceptance_rule(text):
    mapping = {"healthy_blade_verified": "HEALTHY-", "erosion_blade_verified": "EROSION-", "other_defect": "OTHER-",
               "uncertain_unusable": "UNSURE-", "not_blade": "NOTBLADE-"}
    prec = section(text, "## 4. Precedence", "## 5.")
    for verdict, prefix in mapping.items():
        assert len(set(re.findall(prefix + r"\d", text))) >= 1, verdict
        assert prefix in prec and f"`{verdict}`" in prec, verdict


def test_guideline_never_lets_a_model_or_prediction_decide(text):
    low = text.lower()
    assert "you are **not shown any defect prediction**" in low
    assert "a named human reviewer decides every crop" in low
    assert "two different reviewers" in low
    assert not re.search(r"(accept|use|follow)\s+(the\s+)?(model|detector|yolo)\s+(label|prediction|output)", low)


# ----------------------------------------------------------------- enforcement in the workflow
def test_verdicts_under_the_unapproved_guideline_are_recorded_but_never_verify(env):
    m, pkg = build(env, size=2)
    h, e_ = "healthy_blade_verified", "erosion_blade_verified"
    two_reviewers(env, pkg, [h, e_], [h, e_], gv_b=VERSION)  # Alice uses the SYNTHETIC test-only G-1.0, Bob the pending real one
    wf.record_verdicts(env.root, pkg["package_id"], "Carol", VERSION, decisions(pkg, [h, e_]))
    wf.record_verdicts(env.root, pkg["package_id"], "Dave", VERSION, decisions(pkg, [h, e_]))
    evs = [e for e in wf.audit_log(env.root).events() if e["type"] == "crop_review" and e["guideline_version"] == VERSION]
    assert len(evs) == 6 and {e["guideline_status"] for e in evs} == {"PROJECT_REVIEW_REQUIRED"}
    assert {e["guideline_sha256"] for e in evs} == {sha_file(GUIDE)}
    st = wf.domain_status(env.root, m["set_id"])
    assert st["verdict_events_under_unapproved_guideline"] == 8  # 6 under the pending guideline + Alice's 2 under the synthetic G-1.0
    assert st["verdict_events_under_test_only_guideline"] == 2
    # neither a test-only nor a pending guideline counts, so there is no 2-reviewer agreement
    assert not st["any_domain_verified"] and st["counts"]["awaiting_more_reviewers"] == 2
    with pytest.raises(wf.NotVerified):
        wf.verified_domain_selection(env.root, m["set_id"])


def test_a_later_approved_guideline_text_would_make_new_verdicts_count(env, tmp_path, monkeypatch, count_test_only_approvals):
    approved_dir = tmp_path / "guidelines"
    approved_dir.mkdir()
    shutil.copyfile(GUIDE, str(approved_dir / "blade_erosion_review_v1.md"))  # a COPY: the real file is never touched
    wf.approve_guideline(VERSION, wf.SYNTHETIC_APPROVER_NAME, wf.SYNTHETIC_APPROVER_ROLE, "2026-01-01T00:00:00+00:00",
                         wf.SYNTHETIC_EVIDENCE_REF, "Test Operator", directory=str(approved_dir), test_only=True)  # SYNTHETIC, on a COPY
    monkeypatch.setattr(wf, "GUIDELINE_DIR", str(approved_dir))
    assert wf.guideline_info(VERSION)["status"] == "TEST_ONLY"  # counts here only because of the explicit test switch
    m, pkg = build(env, size=2)
    h, e_ = "healthy_blade_verified", "erosion_blade_verified"
    wf.record_verdicts(env.root, pkg["package_id"], "Carol", VERSION, decisions(pkg, [h, e_]))
    wf.record_verdicts(env.root, pkg["package_id"], "Dave", VERSION, decisions(pkg, [h, e_]))
    st = wf.domain_status(env.root, m["set_id"])
    assert st["verified_healthy_blade"] == 1 and st["verified_erosion_blade"] == 1 and st["verdict_events_under_unapproved_guideline"] == 0
    assert set(wf.verified_domain_selection(env.root, m["set_id"])) == {"healthy_blade", "erosion_blade"}


def test_only_events_under_an_approved_guideline_with_a_recorded_hash_count():
    ok = {"guideline_is_draft": False, "guideline_status": "APPROVED_BY_PROJECT", "guideline_sha256": "a" * 64}
    assert wf.counts_toward_verification(ok) is True
    assert wf.counts_toward_verification({**ok, "guideline_is_draft": True}) is False
    for status in ("PROJECT_REVIEW_REQUIRED", "UNREGISTERED", "APPROVAL_UNVERIFIED", "DRAFT", "UNKNOWN", "", None):
        assert wf.counts_toward_verification({**ok, "guideline_status": status}) is False, status
    assert wf.counts_toward_verification({"guideline_is_draft": False}) is False  # no status recorded -> fail closed
    assert wf.counts_toward_verification({**ok, "guideline_sha256": None}) is False


# ----------------------------------------------------------------- the real workspace stays untouched
def test_real_workspace_still_has_no_verdicts_and_the_existing_package_is_unchanged():
    from test_crop_review import REAL_ROOT, _real_set
    sid = _real_set()
    st = wf.domain_status(REAL_ROOT, sid)
    if st["verdict_events_total"]:
        pytest.skip("human verdicts have been recorded since this guideline was written")
    assert st["verdict_events_total"] == 0 and st["automatically_classified_crops"] == 0
    pdirs = os.listdir(os.path.join(REAL_ROOT, "package"))
    for p in pdirs:
        page = open(os.path.join(wf.package_dir(REAL_ROOT, p), "index.html"), encoding="utf-8").read()
        assert VERSION not in page  # the existing package was not edited to reference the new guideline
