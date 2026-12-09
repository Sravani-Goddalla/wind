#!/usr/bin/env python3
"""
open_pt_file_safe.py

Safely open a PyTorch .pt file and inspect its contents (no inference).
- Uses weights_only=True with an allowlist of common torch.nn containers
  and (if available) Ultralytics YOLO classes.
- Optional unsafe fallback (weights_only=False) for trusted files.
- Optional dump of keys/shapes to weights_summary.txt

Usage:
  python open_pt_file_safe.py best_data_patch.pt [--dump] [--unsafe-fallback]
"""

import argparse
import glob
import os
import sys
import torch
import torch.nn as nn

def parse_args():
    p = argparse.ArgumentParser(description="Safely open a .pt file and inspect its contents.")
    p.add_argument("path", nargs="?", help="Path to the .pt file. If omitted and only one .pt is in CWD, it will be used.")
    p.add_argument("--dump", action="store_true", help="Write a weights_summary.txt with keys and shapes.")
    p.add_argument("--unsafe-fallback", action="store_true",
                   help="If safe load fails, try weights_only=False (CAN execute code). Use ONLY for trusted files.")
    return p.parse_args()

def pick_default_pt():
    pts = sorted(glob.glob("*.pt"))
    if len(pts) == 1:
        return pts[0]
    elif len(pts) == 0:
        print("No .pt files found in the current folder and no path provided.", file=sys.stderr)
    else:
        print("Multiple .pt files found. Please specify one explicitly:", file=sys.stderr)
        for f in pts:
            print("  ", f, file=sys.stderr)
    return None

def try_import_ultralytics_classes():
    allowed = []
    try:
        from ultralytics.nn.tasks import DetectionModel, SegmentationModel, ClassificationModel
        allowed.extend([DetectionModel, SegmentationModel, ClassificationModel])
    except Exception:
        pass
    return allowed

def torch_nn_allowlist():
    """Common torch.nn containers & layers often referenced in checkpoints."""
    allowed = [
        nn.Module,
        nn.Sequential,
        nn.ModuleList,
        nn.ModuleDict,
        # Common layers/activations (harmless to allowlist for weights-only)
        nn.Conv2d,
        nn.ConvTranspose2d,
        nn.Linear,
        nn.BatchNorm1d,
        nn.BatchNorm2d,
        nn.BatchNorm3d,
        nn.GroupNorm,
        nn.LayerNorm,
        nn.InstanceNorm1d,
        nn.InstanceNorm2d,
        nn.ReLU,
        nn.ReLU6,
        nn.LeakyReLU,
        nn.SiLU,
        nn.Sigmoid,
        nn.Tanh,
        nn.Hardswish,
        nn.Hardsigmoid,
        nn.Dropout,
        nn.Dropout2d,
        nn.Upsample,
        nn.MaxPool2d,
        nn.AvgPool2d,
        nn.AdaptiveAvgPool2d,
        nn.AdaptiveMaxPool2d,
        nn.Identity,
    ]
    return allowed

def safe_load_pt(file_path, allowlist):
    from torch.serialization import safe_globals
    with safe_globals(allowlist):
        return torch.load(file_path, map_location="cpu", weights_only=True)

def summarize_dict(d, limit=30):
    lines = []
    keys = list(d.keys())
    lines.append(f"Top-level keys (up to {limit} shown):")
    for k in keys[:limit]:
        v = d[k]
        shape = getattr(v, "shape", None)
        lines.append(f"  - {k}  {tuple(shape) if shape is not None else '—'}")
    lines.append(f"\nTotal keys: {len(keys)}")
    return "\n".join(lines)

def summarize_state_dictish(obj, limit=30):
    try:
        sd = obj.state_dict()
    except Exception:
        return None
    lines = []
    lines.append(f"Object has state_dict with {len(sd)} keys. Showing first {limit}:")
    for k in list(sd.keys())[:limit]:
        v = sd[k]
        shape = getattr(v, "shape", None)
        lines.append(f"  - {k}  {tuple(shape) if shape is not None else '—'}")
    return "\n".join(lines)

def main():
    args = parse_args()

    file_path = args.path or pick_default_pt()
    if not file_path:
        sys.exit(1)

    if not os.path.exists(file_path):
        print(f"File not found: {file_path}", file=sys.stderr)
        sys.exit(1)

    print(f"\nOpening: {file_path}\n")

    # Build allowlist: torch.nn containers/layers + Ultralytics classes (if present)
    allowlist = torch_nn_allowlist() + try_import_ultralytics_classes()

    # 1) Safe load with allowlist
    try:
        data = safe_load_pt(file_path, allowlist)
        print(f"✅ Loaded with weights_only=True. Type: {type(data)}")
    except Exception as e:
        print(f"⚠️ weights_only=True load failed:\n   {e}\n")
        if args.unsafe_fallback:
            print("Attempting UNSAFE fallback (weights_only=False). ONLY do this if you fully trust the file...")
            try:
                data = torch.load(file_path, map_location="cpu", weights_only=False)  # unsafe
                print(f"✅ Loaded with weights_only=False. Type: {type(data)}")
            except Exception as e2:
                print(f"❌ Failed to load even with weights_only=False:\n   {e2}")
                sys.exit(1)
        else:
            print("Tip: If this is your own/trusted file, rerun with --unsafe-fallback to try the legacy loader.")
            sys.exit(1)

    # 2) Summarize without running inference
    output_lines = []
    output_lines.append(f"Object type: {type(data)}\n")

    if isinstance(data, dict):
        output_lines.append(summarize_dict(data))
    else:
        sd_summary = summarize_state_dictish(data)
        if sd_summary:
            output_lines.append(sd_summary)
        else:
            output_lines.append("Loaded object is not a dict and has no state_dict().")
            output_lines.append("repr(data):")
            output_lines.append(repr(data))

    summary_text = "\n".join(output_lines)
    print("\n" + summary_text)

    # 3) Optional dump to file
    if args.dump:
        out_path = "weights_summary.txt"
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                f.write(f"File: {os.path.abspath(file_path)}\n\n")
                f.write(summary_text + "\n")
            print(f"\n📝 Summary written to {out_path}")
        except Exception as e:
            print(f"\n⚠️ Could not write summary file: {e}")

if __name__ == "__main__":
    main()
