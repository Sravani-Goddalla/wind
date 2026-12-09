"""Lead-facing A/B POC report + chart from eval/ab_comparison.json (read-only inputs; writes only report/ under the A/B root)."""
from __future__ import annotations

import html
import json
import os
import sys

from . import ab_poc as ab

TITLE = "POC DEMO - REAL ONLY vs REAL + GAN"
SUB = "NOT PRODUCTION VALIDATED"
LIMITS = ["POC only (POC_DEMO_NOT_PRODUCTION); neither model is promoted, registered or activated",
          "One turbine / one 134.5 s video clip: train and evaluation frames are separated in time, not by turbine",
          "One training seed (0) per arm: run-to-run variance is not measured",
          "Small evaluation set: 12 real frames (96 tiles)",
          "Only 7 GAN images (10 erosion boxes) added to Model B",
          "All 7 GAN labels carried large/unclear-box QC warnings; accepted by a human as they are",
          "Labels are human PoC labels (POC_HUMAN_LABEL), not production ground truth",
          "20 epochs (POC_RUNTIME_ADJUSTMENT from 30) selected for CPU runtime"]
ROWS = [("Precision", "overall", "precision", 3), ("Recall", "overall", "recall", 3), ("F1", "overall", "f1", 3),
        ("mAP50", "overall", "map50", 3), ("mAP50-95", "overall", "map50_95", 3), ("Mean confidence", "overall", "mean_confidence", 3),
        ("False positives", "overall", "fp", 0), ("False negatives", "overall", "fn", 0), ("FPPI (per tile)", "overall", "fppi_per_tile", 3),
        ("FPPI (per frame)", "overall", "fppi_per_frame", 2),
        ("Erosion precision", "erosion", "precision", 3), ("Erosion recall", "erosion", "recall", 3), ("Erosion F1", "erosion", "f1", 3),
        ("Erosion AP50", "erosion", "ap50", 3), ("Erosion AP50-95", "erosion", "ap50_95", 3), ("Erosion mean confidence", "erosion", "mean_confidence", 3),
        ("Erosion false positives", "erosion", "fp", 0), ("Erosion false negatives", "erosion", "fn", 0)]


def _f(v, d):
    if v is None:
        return "n/a"
    return f"{v:.{d}f}" if d else f"{int(v)}"


def _chg(a, b, d):
    if a is None or b is None:
        return "n/a"
    x = b - a
    s = f"{x:+.{d}f}" if d else f"{int(x):+d}"
    if a:
        s += f" ({x / a * 100:+.0f}%)"
    return s


def table(res):
    return [(n, _f(res["A"][g][k], d), _f(res["B"][g][k], d), _chg(res["A"][g][k], res["B"][g][k], d)) for n, g, k, d in ROWS]


def chart(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    sc = [("Precision", "overall", "precision"), ("Recall", "overall", "recall"), ("F1", "overall", "f1"), ("mAP50", "overall", "map50"),
          ("mAP50-95", "overall", "map50_95"), ("Erosion\nprecision", "erosion", "precision"), ("Erosion\nrecall", "erosion", "recall"),
          ("Erosion\nF1", "erosion", "f1"), ("Erosion\nAP50", "erosion", "ap50")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), gridspec_kw={"width_ratios": [3.2, 1]})
    x = np.arange(len(sc))
    a = [res["A"][g][k] or 0 for _, g, k in sc]
    b = [res["B"][g][k] or 0 for _, g, k in sc]
    ax1.bar(x - 0.2, a, 0.4, label="Real only (Model A)", color="#546e7a")
    ax1.bar(x + 0.2, b, 0.4, label="Real + GAN (Model B)", color="#ef6c00")
    for i, (u, v) in enumerate(zip(a, b)):
        ax1.text(i - 0.2, u + 0.01, f"{u:.2f}", ha="center", fontsize=8)
        ax1.text(i + 0.2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax1.set_xticks(x, [s[0] for s in sc], fontsize=9)
    ax1.set_ylim(0, max(1.0, max(a + b) * 1.15))
    ax1.set_title("Detection quality on the same 12 real evaluation frames (higher is better)", fontsize=11)
    ax1.legend(loc="upper right")
    fa, fb = res["A"]["overall"]["fp"], res["B"]["overall"]["fp"]
    ax2.bar([0, 1], [fa, fb], color=["#546e7a", "#ef6c00"])
    for i, v in enumerate([fa, fb]):
        ax2.text(i, v + 0.5, str(v), ha="center")
    ax2.set_ylim(0, max(fa, fb, 1) * 1.25)
    ax2.set_xticks([0, 1], ["Real only", "Real + GAN"])
    ax2.set_title("False positives at conf 0.25 (lower is better)", fontsize=11)
    v = res["verdict"]["result"]
    fig.suptitle(f"{TITLE}\n{SUB}  |  verdict: {v}", fontsize=14, color="#b00020", fontweight="bold")
    fig.text(0.5, 0.01, "POC_DEMO_NOT_PRODUCTION - one turbine, one clip, one seed, 12 eval frames, 7 GAN images, 20 epochs, human PoC labels. "
             "Mean confidence is not used for the verdict.", ha="center", fontsize=9, color="#555")
    fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def write(root: str) -> dict:
    res = ab._rj(os.path.join(root, "eval", "ab_comparison.json"))
    ra, rb = (ab._rj(os.path.join(root, f"model_{x}", "run_record.json")) for x in "AB")
    adj = ab._rj(os.path.join(root, "params_runtime_adjustment.json"))
    p2 = ab._rj(os.path.join(root, "phase2_datasets.json"))
    out = os.path.join(root, "report")
    os.makedirs(out, exist_ok=True)
    png = os.path.join(out, "AB_POC_comparison_chart.png")
    chart(res, png)
    t = table(res)
    v = res["verdict"]
    conds = "\n".join(f"| {k} | {'yes' if ok else 'NO'} |" for k, ok in v["conditions"].items())
    md = [f"# {TITLE}", f"## {SUB}", "", "**POC_DEMO_NOT_PRODUCTION. Neither model is promoted, registered or activated. Production weights and active.json are unchanged.**", "",
          f"## Verdict: **{v['result']}**", "",
          "Decision rule (POC_DEMO_DECISION_RULE, NOT_PRODUCTION_THRESHOLD): GAN_BENEFIT_INDICATED only if every condition holds. "
          "False positives are materially worse when they rise more than 10% (relative) or by more than 2. Mean confidence is never used.", "",
          "| Condition | Met |", "|---|---|", conds, "",
          "## Comparison (same frozen 12 real evaluation frames, 96 tiles)", "",
          "| Metric | Real Only | Real + GAN | Change |", "|---|---|---|---|"] + [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in t] + ["",
          "## What was compared", "",
          f"- Model A (REAL_ONLY): {ra['training_images']} real 1024 px tiles from 26 human-labelled frames (124 erosion boxes; 52 negative tiles).",
          f"- Model B (REAL_PLUS_GAN): the same {ra['training_images']} real tiles + 7 human-accepted CycleGAN images (10 erosion boxes) = {rb['training_images']}.",
          "- Both start from anomaly-c9337dbfa5f2 (best_data_patch_v8s.pt, SHA-256 c9337dbf...488a47), with identical settings: imgsz 1024, "
          "20 epochs, batch 4, AdamW, lr0 0.0005, seed 0, first 10 layers frozen, online augmentation off.",
          f"- Evaluation: {p2['counts']['evaluation_tiles']} tiles from the 12 frozen real frames, {res['A']['settings']['gt_box_parts']} human erosion "
          "box parts (the 85 frame boxes clipped to tiles; 3 boxes lie in the excluded bottom strip). No synthetic image in evaluation.",
          "- Operating point conf 0.25, NMS IoU 0.7, match IoU 0.5; mAP from conf 0.001 (101-point interpolation). One evaluator for both models.", "",
          "## Runs", "", "| | Model A | Model B |", "|---|---|---|",
          f"| Training time | {ra['wall_clock_s'] / 3600:.2f} h | {rb['wall_clock_s'] / 3600:.2f} h |",
          f"| Checkpoint SHA-256 | `{ra['checkpoint_sha256']}` | `{rb['checkpoint_sha256']}` |",
          f"| Dataset SHA-256 | `{ra['dataset_sha256'][:16]}...` | `{rb['dataset_sha256'][:16]}...` |",
          f"| Parameter hash | `{ra['train_kwargs_sha256'][:16]}...` | `{rb['train_kwargs_sha256'][:16]}...` |",
          f"| Final losses (box/cls/dfl) | {ra['final_losses']['train/box_loss']:.3f} / {ra['final_losses']['train/cls_loss']:.3f} / {ra['final_losses']['train/dfl_loss']:.3f} "
          f"| {rb['final_losses']['train/box_loss']:.3f} / {rb['final_losses']['train/cls_loss']:.3f} / {rb['final_losses']['train/dfl_loss']:.3f} |",
          f"| Losses finite | {ra['losses_finite']} | {rb['losses_finite']} |", "",
          f"Runtime adjustment: {adj['label']} - epochs {adj['changed']['training_common.epochs']['from']} -> {adj['changed']['training_common.epochs']['to']} for both arms. "
          f"Reason: {adj['reason']}", "", "## Limitations", ""] + [f"- {x}" for x in LIMITS] + ["",
          "A negative or inconclusive result is a valid outcome of this POC and is reported as measured.", "",
          "![chart](AB_POC_comparison_chart.png)"]
    mdp = os.path.join(out, "AB_POC_REPORT.md")
    with open(mdp, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(md) + "\n")
    rows = "".join(f"<tr><td>{html.escape(a)}</td><td>{b}</td><td>{c}</td><td>{d}</td></tr>" for a, b, c, d in t)
    page = ("<!doctype html><html><head><meta charset='utf-8'><title>" + TITLE + "</title><style>body{font-family:sans-serif;margin:24px;max-width:1150px}"
            "h1,h2.sub{color:#b00020}table{border-collapse:collapse}td,th{border:1px solid #bbb;padding:4px 10px;text-align:right}td:first-child{text-align:left}"
            ".v{font-size:22px;font-weight:bold}</style></head><body>"
            f"<h1>{TITLE}</h1><h2 class='sub'>{SUB}</h2><p><b>POC_DEMO_NOT_PRODUCTION.</b> Neither model is promoted.</p>"
            f"<p class='v'>Verdict: {v['result']}</p><img src='AB_POC_comparison_chart.png' style='max-width:100%'>"
            "<h2>Comparison (same 12 real evaluation frames)</h2><table><tr><th>Metric</th><th>Real Only</th><th>Real + GAN</th><th>Change</th></tr>"
            + rows + "</table><h2>Limitations</h2><ul>" + "".join(f"<li>{html.escape(x)}</li>" for x in LIMITS) + "</ul></body></html>")
    with open(os.path.join(out, "AB_POC_REPORT.html"), "w", encoding="utf-8", newline="\n") as f:
        f.write(page)
    return {"report": mdp, "chart": png, "verdict": v["result"]}


if __name__ == "__main__":
    print(json.dumps(write(os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ab.latest_root())), indent=1))
