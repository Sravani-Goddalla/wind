import torch
import os

IN_PATH  = r"best_data_patch.pt"  # your current file
OUT_PATH = r"best_data_patch_state_dict.pt"  # safe, weights-only

ckpt = torch.load(IN_PATH, map_location="cpu", weights_only=False)  # unsafe, but we're converting once
# Prefer EMA weights if present (often better for inference), else raw model
model_obj = ckpt.get("ema", None) or ckpt.get("model", None)

if model_obj is None:
    raise RuntimeError("No 'model' or 'ema' found in checkpoint.")

# Get a pure state_dict (just tensors)
if hasattr(model_obj, "state_dict"):
    state_dict = model_obj.state_dict()
elif isinstance(model_obj, dict) and "state_dict" in model_obj:
    state_dict = model_obj["state_dict"]
else:
    raise RuntimeError("Could not extract state_dict from model object.")

# Save weights-only file
torch.save(state_dict, OUT_PATH)
print(f"Saved weights-only file: {os.path.abspath(OUT_PATH)} (safe to open with weights_only=True)")
