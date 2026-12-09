import torch

file_path = "best_data_patch.pt"   # change this to your file name

# Load file (map to CPU so it works everywhere)
data = torch.load(file_path, map_location="cpu")

print(f"✅ File loaded successfully!")
print(f"Type of object: {type(data)}\n")

# If it's a dictionary (most common case)
if isinstance(data, dict):
    print("📂 Keys inside the file:")
    for k in list(data.keys())[:20]:   # show first 20 keys
        print("  -", k)
    print("\n🔍 Total keys:", len(data))

# If it's a model object
elif isinstance(data, torch.nn.Module):
    print("🧠 This file contains a full PyTorch model:")
    print(data)

# If it’s something else (custom data)
else:
    print("ℹ️ The file contains a custom Python object:")
    print(data)
