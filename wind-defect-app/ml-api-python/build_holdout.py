"""
US-GAN-01 AC-3: build a locked real hold-out test set from audited verdicts.

Takes the audit_verdicts.json exported from audit.html and keeps only
detections marked 'real'. Writes YOLO-format labels per frame plus a manifest,
into a timestamped folder that is then marked read-only (locked). Synthetic
images can never enter this set: they are rejected by the gan_curation guard.

Class names are NOT hardcoded. They are resolved with gan_curation.resolve_class_names
(explicit --data-yaml, project dataset yaml, project config, then checkpoint names).
Label ids are only trusted when the class source is authoritative, unless
--allow-nonauthoritative-classes is passed.

Usage:
  python build_holdout.py path\\to\\audit_verdicts.json [--data-yaml data.yaml]
"""
import argparse
import json
import os
import stat
import sys
from collections import Counter
from datetime import datetime

import gan_curation as gc

HERE = os.path.dirname(os.path.abspath(__file__))


def build(verdict_file, data_yaml=None, allow_nonauthoritative=False, out_parent=None,
          cfg=None, checkpoint_loader=None):
    cfg = cfg or gc.load_config(None, {"data_yaml": data_yaml})
    names, source = gc.resolve_class_names(cfg, checkpoint_loader)
    if not source["authoritative"] and not allow_nonauthoritative:
        raise SystemExit(
            f"Class names come from {source['type']} (not authoritative), so label ids cannot be "
            "trusted for a final hold-out. Provide --data-yaml (e.g. gan_data/ground_truth/data.yaml "
            "after annotation_review.py export) or pass --allow-nonauthoritative-classes.")

    with open(verdict_file, encoding="utf-8") as f:
        items = json.load(f)
    real = [it for it in items if it.get("verdict") == "real"]
    if not real:
        raise SystemExit("No detections marked 'real' - nothing to lock.")
    unknown = sorted({it["class"] for it in real if it["class"] not in names})
    if unknown:
        raise SystemExit(f"Verdict classes not in the resolved class names {names}: {unknown}")

    frame_paths = sorted({it["frame_path"] for it in real})
    gc.assert_valid_holdout_members(frame_paths)  # synthetic images can never enter

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    root = os.path.join(out_parent or os.path.join(HERE, "gan_data"), "holdout_real_" + stamp)
    labels_dir = os.path.join(root, "labels")
    os.makedirs(labels_dir)

    frames = {}
    for it in real:
        frames.setdefault(it["frame_path"], []).append(it)

    per_class = Counter()
    for frame_path, dets in frames.items():
        W, H = dets[0]["img_w"], dets[0]["img_h"]
        base = os.path.splitext(os.path.basename(frame_path))[0]
        lines = []
        for d in dets:
            x1, y1, x2, y2 = d["bbox_xyxy"]
            cx, cy = (x1 + x2) / 2 / W, (y1 + y2) / 2 / H
            bw, bh = (x2 - x1) / W, (y2 - y1) / H
            lines.append(f"{names.index(d['class'])} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            per_class[d["class"]] += 1
        with open(os.path.join(labels_dir, base + ".txt"), "w") as f:
            f.write("\n".join(lines) + "\n")

    manifest = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source_verdicts": os.path.abspath(verdict_file),
        "locked": True,
        "synthetic_allowed": False,
        "class_source": source,
        "classes": names,
        "frames": len(frames),
        "verified_detections": len(real),
        "per_class": dict(per_class),
        "frame_paths": sorted(frames),
    }
    with open(os.path.join(root, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    # Lock: make label files and manifest read-only
    for dirpath, _, fnames in os.walk(root):
        for n in fnames:
            os.chmod(os.path.join(dirpath, n), stat.S_IREAD)
    return root, manifest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("verdict_file")
    ap.add_argument("--data-yaml", default=None)
    ap.add_argument("--allow-nonauthoritative-classes", action="store_true")
    a = ap.parse_args(argv)
    try:
        root, m = build(a.verdict_file, a.data_yaml, a.allow_nonauthoritative_classes)
    except gc.ClassSourceError as e:
        raise SystemExit(f"ERROR: {e}")
    print("LOCKED HOLD-OUT SET")
    print("  dir:", root)
    print("  class source:", m["class_source"])
    print("  frames:", m["frames"], "verified detections:", m["verified_detections"])
    print("  per class:", m["per_class"])


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: python build_holdout.py path\\to\\audit_verdicts.json [--data-yaml data.yaml]")
    main()
