"""Command line for the human-review candidate workflow. Run from the ml-api-python folder.

  python -m gan.review.cli generate-candidates [--per-group 5] [--images DIR] [--out-root DIR]
  python -m gan.review.cli build-package [--set SET_ID] [--size 20]
  python -m gan.review.cli record-verdicts --package PKG --file decisions.json      (HUMAN verdicts exported from index.html)
        [--as-reviewer "Full Name"] [--expect-guideline V] [--expect healthy=12,erosion=8,...] [--require-complete] [--slot reviewer_1]
  python -m gan.review.cli build-round2-package --source-package PKG      blinded package: same crops, random order, no decisions
  python -m gan.review.cli build-batch-package --size 25 --label 2 [--set SET]  blinded FIRST-review package of NEW crops only
  python -m gan.review.cli create-guideline-correction --package PKG --file F --corrected-guideline V --reason TEXT --reviewer R --operator O
  python -m gan.review.cli compare-reviewers --reviewer-a A --reviewer-b B [--set SET]     read-only; run only when both reviews are in
  python -m gan.review.cli approve-guideline --version V --approver-name N --approver-role R --approved-at ISO --evidence-ref REF --operator O
        [--domain-expert-reviewed] [--pilot-ratification-permitted]      every value comes from the approval evidence; nothing is defaulted
  python -m gan.review.cli ratification-assessment --version V [--set SET]    read-only: can pilot reviews be explicitly ratified?
  python -m gan.review.cli open-adjudication --crop CRP-... --reviewer-a A --reviewer-b B --operator O [--set SET]
  python -m gan.review.cli record-verdict --package PKG --crop CRP-... --verdict V --reviewer NAME --guideline VER [--notes TEXT]
  python -m gan.review.cli status [--set SET_ID]          counts only; creates nothing
  python -m gan.review.cli pilot-summary --package PKG [--reviewer NAME]   tally of recorded verdicts (PILOT evidence; read-only)
  python -m gan.review.cli verify [--set SET_ID]          re-hash crops and sources, verify the audit hash chain
  python -m gan.review.cli export-domains                 BLOCKED: trainA/trainB are not created at this stage

Nothing here classifies a crop, runs a model or runs CycleGAN. Only a named human reviewer can create a verdict.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from typing import List, Optional

import gan_curation as gc
from ..models import GanError
from . import candidates as cand
from . import workflow as wf


def _root(a) -> str:
    return cand.workspace_root(gc.load_config(a.config), a.out_root)


def _set(a, root) -> str:
    sid = a.set or cand.latest_set_id(root)
    if not sid:
        raise wf.CropReviewError(f"no candidate set found under {root}")
    return sid


def cmd_generate(a) -> int:
    cfg = gc.load_config(a.config)
    m = cand.generate_candidates(cfg, source_dirs=[a.images] if a.images else None, out_root=a.out_root, per_group=a.per_group)
    c = m["counts"]
    print(f"set_id: {m['set_id']}  created_at: {m['created_at']}")
    print(f"frames listed {c['real_frames_listed']} | grouped {c['frames_used_for_grouping']} | visual groups {c['visual_groups']} "
          f"| with candidates {c['visual_groups_with_candidates']} | candidate crops {c['candidate_crops']}")
    print(f"excluded frames: {len(m['excluded_frames'])} {[e['reason'] for e in m['excluded_frames']][:6]}")
    print(f"originals unchanged: {m['original_preservation']['unchanged']} (checked {m['original_preservation']['checked']})")
    print("classification: none | domain labels assigned: 0 | automatically classified crops: 0")
    print("dir:", cand.candidate_dir(cand.workspace_root(cfg, a.out_root), m["set_id"]))
    return 0


def cmd_package(a) -> int:
    root = _root(a)
    sid = _set(a, root)
    p = wf.build_package(root, sid, size=a.size)
    print(f"package_id: {p['package_id']}  crops: {p['crop_count']}  visual groups covered: {p['visual_groups_covered']} "
          f"of {p['visual_groups_in_set']}")
    print("defect predictions in package:", p["defect_predictions_in_package"], "| preselected verdicts:", p["preselected_verdicts"])
    print("open:", os.path.join(wf.package_dir(root, p["package_id"]), "index.html"))
    return 0


def cmd_record_many(a) -> int:
    root = _root(a)
    evs = wf.ingest_file(root, a.package, a.file, reviewer_override=a.as_reviewer, expect_guideline=a.expect_guideline,
                         expect_counts=wf.parse_expected_counts(a.expect) if a.expect else None, require_complete=a.require_complete,
                         reviewer_slot=a.slot, correction_id=a.correction)
    print(f"recorded {len(evs)} verdict events as '{evs[0]['reviewer']}' (name typed in the file: '{evs[0]['reviewer_name_in_file']}'); "
          f"chain head {wf.audit_log(root).head()[:16]}")
    print("evidence level: PILOT_NOT_VERIFIED | training_eligible: False | guideline status:", evs[0]["guideline_status"])
    return 0


def cmd_correction(a) -> int:
    root = _root(a)
    rec = wf.create_guideline_correction(root, a.package, a.file, a.corrected_guideline, a.reason, a.reviewer, a.operator)
    print(f"correction record {rec['correction_id']} written (read-only) and anchored in the audit chain")
    print(f"  original file sha256 : {rec['original_file_sha256']}")
    print(f"  guideline_version    : {rec['original_guideline_version']!r} -> {rec['corrected_guideline_version']!r}")
    print(f"  reviewer {rec['reviewer']} | operator {rec['operator']} | {rec['created_at']}")
    return 0


def cmd_approve(a) -> int:
    root = _root(a)
    rec = wf.approve_guideline(a.version, a.approver_name, a.approver_role, a.approved_at, a.evidence_ref, a.operator,
                               domain_expert_reviewed=a.domain_expert_reviewed, pilot_ratification_permitted=a.pilot_ratification_permitted, root=root)
    print(f"{rec['guideline_version']}: {rec['previous_status']} -> {rec['approved_status']}  (text changed: {rec['text_change']})")
    print(f"  guideline sha256 {rec['guideline_sha256']}  (previous {rec['previous_guideline_sha256'][:16]}...)")
    print(f"  approver: {rec['approver_name']} | role: {rec['approver_role']} | approved_at: {rec['approved_at']}")
    print(f"  evidence: {rec['evidence_reference']} | operator: {rec['operator']} | recorded {rec['recorded_at']}")
    print("  historical verdict events modified: False | pilot reviews ratified: False (they keep their original status)")
    return 0


def cmd_ratification(a) -> int:
    root = _root(a)
    print(json.dumps(wf.ratification_assessment(root, _set(a, root), a.version), indent=2))
    return 0


def cmd_adjudication(a) -> int:
    root = _root(a)
    res = wf.open_adjudication_case(root, _set(a, root), a.crop, a.reviewer_a, a.reviewer_b, a.operator)
    print(f"adjudication case {res['case']['case_id']} opened for {a.crop}; nothing decided")
    print("package for the adjudicator (blind):", os.path.join(wf.package_dir(root, res["package"]["package_id"]), "index.html"))
    print("coordinator case file (shows both verdicts; do NOT give to the adjudicator):", res["case_file"])
    return 0


def cmd_compare(a) -> int:
    root = _root(a)
    print(json.dumps(wf.compare_reviewers(root, _set(a, root), a.reviewer_a, a.reviewer_b), indent=2))
    return 0


def cmd_batch(a) -> int:
    root = _root(a)
    res = wf.build_batch_package(root, _set(a, root), None if a.all_eligible else a.size, a.label,
                                 time_window_s=tuple(a.time_window) if a.time_window else None)
    p, plan = res["package"], res["plan"]
    print(f"batch package_id: {p['package_id']}  crops: {p['crop_count']}  blinded: {p['blinded']}")
    if plan["time_window_s"]:
        print(f"time window {plan['time_window_s']} s | new crops outside window: {plan['new_crops_outside_time_window']} | "
              f"pool in window: {plan['pool_size']} | left out as near-duplicates: {len(plan['left_out_as_near_duplicates'])}")
    print(f"visual groups covered: {plan['visual_groups_covered']} (new {plan['groups_not_in_any_earlier_batch']}, also in an earlier batch "
          f"{plan['groups_also_in_an_earlier_batch']}) | overlap with earlier crops: {plan['overlap_with_earlier_crops']} | "
          f"same-view near-duplicates taken: {plan['same_view_near_duplicates_taken']} | similar-appearance flags: "
          f"{plan['crops_with_similar_appearance_flag']}")
    print("open:", os.path.join(res["package_dir"], "index.html"))
    return 0


def cmd_round2(a) -> int:
    root = _root(a)
    p = wf.build_round2_package(root, a.source_package)
    print(f"round-2 package_id: {p['package_id']}  crops: {p['crop_count']}  blinded: {p['blinded']}")
    print("display order vs round 1: spearman", p["display_order"]["spearman_vs_round1_order"], "| neighbours still adjacent:",
          p["display_order"]["round1_neighbours_still_adjacent"])
    print("open:", os.path.join(wf.package_dir(root, p["package_id"]), "index.html"))
    return 0


def cmd_record_one(a) -> int:
    root = _root(a)
    evs = wf.record_verdicts(root, a.package, a.reviewer, a.guideline,
                             [{"crop_id": a.crop, "verdict": a.verdict, "notes": a.notes or ""}])
    print(f"recorded 1 verdict event (seq {evs[0]['seq']})")
    return 0


def cmd_status(a) -> int:
    root = _root(a)
    sid = _set(a, root)
    print(json.dumps(wf.domain_status(root, sid, a.required_reviewers), indent=2))
    return 0


def cmd_pilot(a) -> int:
    root = _root(a)
    s = wf.pilot_summary(root, a.package, a.reviewer)
    print(f"PILOT SUMMARY (not verified data)  package {s['package_id']}  crops {s['crops_in_package']}")
    if not s["by_reviewer"]:
        print("no verdicts recorded yet")
    for rv, r in s["by_reviewer"].items():
        print(f"\nreviewer: {rv}  reviewed {r['reviewed']}/{s['crops_in_package']}  pending {r['pending']}")
        print(f"  guideline: {r['guideline_versions']} status {r['guideline_statuses']}  verdicts that count toward verification: "
              f"{r['verdicts_counting_toward_verification']}")
        names = {"healthy_blade_verified": "Healthy", "erosion_blade_verified": "Erosion", "other_defect": "Other defect",
                 "uncertain_unusable": "Uncertain", "not_blade": "Not blade"}
        for v in wf.VERDICTS:
            print(f"  {names[v]:<13}: {r['verdicts'][v]:>3}   (visual groups: {r['visual_groups_by_verdict'][v]})")
    print("\n" + s["note"])
    return 0


def cmd_verify(a) -> int:
    root = _root(a)
    sid = _set(a, root)
    c = cand.verify_candidate_set(root, sid)
    au = wf.verify_audit(root, sid)
    print(json.dumps({"candidate_set": c, "audit": au}, indent=2))
    return 0 if c["ok"] and au["ok"] else 3


def cmd_export(a) -> int:
    print("EXPORT_NOT_ENABLED: trainA/trainB are not created at this stage. They may only be derived later from crops that two reviewers "
          "verified under an approved guideline.")
    return 4


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m gan.review.cli", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out-root", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate-candidates")
    g.add_argument("--per-group", type=int, default=cand.PER_GROUP_DEFAULT)
    g.add_argument("--images", default=None)
    g.set_defaults(fn=cmd_generate)
    p = sub.add_parser("build-package")
    p.add_argument("--set", default=None)
    p.add_argument("--size", type=int, default=wf.PACKAGE_SIZE_DEFAULT)
    p.set_defaults(fn=cmd_package)
    r = sub.add_parser("record-verdicts")
    r.add_argument("--package", required=True)
    r.add_argument("--file", required=True)
    r.add_argument("--as-reviewer", default=None, help="record under this full name (the name typed in the file is kept in the event)")
    r.add_argument("--expect-guideline", default=None)
    r.add_argument("--expect", default=None, help="expected distribution, e.g. healthy=12,erosion=8,other=0,uncertain=0,not_blade=0")
    r.add_argument("--require-complete", action="store_true")
    r.add_argument("--slot", default=None, help="e.g. reviewer_1")
    r.add_argument("--correction", default=None, help="ID of an import correction record (ICR-...) that fixes the file's guideline label")
    r.set_defaults(fn=cmd_record_many)
    cc = sub.add_parser("create-guideline-correction")
    for opt in ("--package", "--file", "--corrected-guideline", "--reason", "--reviewer", "--operator"):
        cc.add_argument(opt, required=True)
    cc.set_defaults(fn=cmd_correction)
    ap_ = sub.add_parser("approve-guideline")
    for opt in ("--version", "--approver-name", "--approver-role", "--approved-at", "--evidence-ref", "--operator"):
        ap_.add_argument(opt, required=True)
    ap_.add_argument("--domain-expert-reviewed", action="store_true")
    ap_.add_argument("--pilot-ratification-permitted", action="store_true")
    ap_.set_defaults(fn=cmd_approve)
    ra = sub.add_parser("ratification-assessment")
    ra.add_argument("--version", required=True)
    ra.add_argument("--set", default=None)
    ra.set_defaults(fn=cmd_ratification)
    oa = sub.add_parser("open-adjudication")
    for opt in ("--crop", "--reviewer-a", "--reviewer-b", "--operator"):
        oa.add_argument(opt, required=True)
    oa.add_argument("--set", default=None)
    oa.set_defaults(fn=cmd_adjudication)
    cp = sub.add_parser("compare-reviewers")
    cp.add_argument("--reviewer-a", required=True)
    cp.add_argument("--reviewer-b", required=True)
    cp.add_argument("--set", default=None)
    cp.set_defaults(fn=cmd_compare)
    bb = sub.add_parser("build-batch-package")
    bsz = bb.add_mutually_exclusive_group(required=True)
    bsz.add_argument("--size", type=int)
    bsz.add_argument("--all-eligible", action="store_true", help="every eligible new crop (near-duplicates left out, never forced in)")
    bb.add_argument("--time-window", type=float, nargs=2, metavar=("START_S", "END_S"), default=None,
                    help="only crops whose frame is START..END seconds after the first frame of the clip")
    bb.add_argument("--label", required=True)
    bb.add_argument("--set", default=None)
    bb.set_defaults(fn=cmd_batch)
    r2 = sub.add_parser("build-round2-package")
    r2.add_argument("--source-package", required=True)
    r2.set_defaults(fn=cmd_round2)
    o = sub.add_parser("record-verdict")
    o.add_argument("--package", required=True)
    o.add_argument("--crop", required=True)
    o.add_argument("--verdict", required=True)
    o.add_argument("--reviewer", required=True)
    o.add_argument("--guideline", required=True)
    o.add_argument("--notes", default="")
    o.set_defaults(fn=cmd_record_one)
    s = sub.add_parser("status")
    s.add_argument("--set", default=None)
    s.add_argument("--required-reviewers", type=int, default=wf.REQUIRED_REVIEWERS_DEFAULT)
    s.set_defaults(fn=cmd_status)
    pl = sub.add_parser("pilot-summary")
    pl.add_argument("--package", required=True)
    pl.add_argument("--reviewer", default=None)
    pl.set_defaults(fn=cmd_pilot)
    v = sub.add_parser("verify")
    v.add_argument("--set", default=None)
    v.set_defaults(fn=cmd_verify)
    sub.add_parser("export-domains").set_defaults(fn=cmd_export)
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    a = build_parser().parse_args(argv)
    try:
        return a.fn(a)
    except GanError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
