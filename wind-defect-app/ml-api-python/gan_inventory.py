"""
US-GAN-01: dataset inventory and class balance report.

Runs the existing detectors over a folder of real images (read only) and writes
gan_data/inventory.json and gan_data/inventory.csv. Frames with no anomaly
detections are tagged "clean" (candidates for synthetic defect generation).
Also flags blurry frames using the variance of the Laplacian.

Usage:  python gan_inventory.py "<image folder>"
"""
import csv
import glob
import json
import os
import gan_curation as gc
import sys
from collections import Counter

import cv2

from advanced_combined_inference import AdvancedCombinedWindTurbineInference

BLUR_THRESHOLD = 60.0  # Laplacian variance below this is flagged as blurry
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "gan_data")


def blur_score(image):
    small = cv2.resize(image, (1920, 1080))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def main(folder):
    os.makedirs(OUT_DIR, exist_ok=True)
    files = sorted(
        glob.glob(os.path.join(folder, "**", "*.png"), recursive=True)
        + glob.glob(os.path.join(folder, "**", "*.jpg"), recursive=True)
    )
    files = [f for f in files if not gc.is_poc_working_data(f)]  # PoC working data is never a real frame
    model = AdvancedCombinedWindTurbineInference(
        components_model_path="parts_model.pt",
        anomaly_model_path="best_data_patch_v8s.pt",
        slice_size=1024,
    )
    rows = []
    for i, path in enumerate(files, 1):
        image = cv2.imread(path)
        res = model.process_single_image(path, save_slices=False)
        blur = blur_score(image)
        anomalies = res["anomalies"]
        rows.append({
            "file": path,
            "width": image.shape[1],
            "height": image.shape[0],
            "components": res["component_counts"],
            "anomaly_counts": res["anomaly_counts"],
            "max_anomaly_conf": max([a["confidence"] for a in anomalies], default=0),
            "blur_score": round(blur, 1),
            "blurry": blur < BLUR_THRESHOLD,
            "clean": len(anomalies) == 0,
        })
        print(f"[{i}/{len(files)}] {os.path.basename(path)} anomalies={len(anomalies)}", flush=True)

    totals = Counter()
    for r in rows:
        totals.update(r["anomaly_counts"])
    summary = {
        "images": len(rows),
        "clean_frames": sum(r["clean"] for r in rows),
        "frames_with_defects": sum(not r["clean"] for r in rows),
        "blurry_frames": sum(r["blurry"] for r in rows),
        "detections_per_class": dict(totals),
    }
    with open(os.path.join(OUT_DIR, "inventory.json"), "w") as f:
        json.dump({"summary": summary, "images": rows}, f, indent=2)
    with open(os.path.join(OUT_DIR, "inventory.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["file", "clean", "blurry", "blur_score", "max_anomaly_conf", "anomaly_counts", "components"])
        for r in rows:
            w.writerow([r["file"], r["clean"], r["blurry"], r["blur_score"],
                        r["max_anomaly_conf"], json.dumps(r["anomaly_counts"]), json.dumps(r["components"])])
    print("SUMMARY", json.dumps(summary))


if __name__ == "__main__":
    main(sys.argv[1])
