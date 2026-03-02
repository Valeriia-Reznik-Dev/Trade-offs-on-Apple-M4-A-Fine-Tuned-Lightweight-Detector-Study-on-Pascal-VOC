"""
Auto-generate a comprehensive comparison summary table from all results.

Reads JSON/text files from results/ and produces:
  - results/summary_table.md   — Markdown table
  - results/summary_table.txt  — plain text

Usage:
    python -m src.generate_summary
"""

import json
import os
import re

from .utils_refactor import get_env_info


def load_json(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def extract_map_from_txt(path, model_key):
    """Extract mAP value for a specific model from a text result file."""
    if not os.path.exists(path):
        return None
    with open(path) as f:
        text = f.read()
    pattern = rf"MODEL:\s*{re.escape(model_key)}.*?mAP@\S+.*?:\s*([0-9.]+)"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return float(match.group(1))
    return None


def main():
    os.makedirs("results", exist_ok=True)
    lines = []

    def log(msg=""):
        lines.append(msg)

    log("# Comparison Summary: SSDLite320 vs Faster R-CNN (MobileNetV3-Large)")
    log()
    log(get_env_info())
    log()

    # --- Model Size ---
    size_data = load_json("results/model_size.json")
    if size_data:
        log("## Model Size & Parameters")
        log()
        log("| Metric | SSDLite320+MBV3-L | FasterRCNN+MBV3-L-FPN |")
        log("|--------|-------------------|----------------------|")
        ssd = next((m for m in size_data if "SSD" in m.get("model", "")),
                   None)
        frcnn = next((m for m in size_data if "Faster" in m.get("model", "")),
                     None)
        if ssd and frcnn:
            log(f"| Params (M) | {ssd['total_params_M']} | "
                f"{frcnn['total_params_M']} |")
            log(f"| Trainable (M) | {ssd['trainable_params_M']} | "
                f"{frcnn['trainable_params_M']} |")
            log(f"| FP32 Size (MB) | {ssd['size_total_fp32_MB']} | "
                f"{frcnn['size_total_fp32_MB']} |")
            log(f"| Disk Size (MB) | {ssd['state_dict_disk_MB']} | "
                f"{frcnn['state_dict_disk_MB']} |")
        log()

    # --- FLOPs ---
    flops_data = load_json("results/flops.json")
    if flops_data:
        log("## Computational Complexity (FLOPs)")
        log()
        log("| Model | Input | GFLOPs |")
        log("|-------|-------|--------|")
        for entry in flops_data:
            log(f"| {entry['model']} | {entry['input_resolution']} | "
                f"{entry['gflops']} |")
        log()

    # --- Speed ---
    speed_data = load_json("results/bench_speed.json")
    if speed_data:
        log("## Latency & FPS (batch=1)")
        log()
        log("| Model | Device | Resolution | Latency (ms) | FPS |")
        log("|-------|--------|------------|-------------|-----|")
        for entry in speed_data:
            log(f"| {entry['model']} | {entry['device']} | "
                f"{entry['resolution']} | {entry['latency_ms']} | "
                f"{entry['fps']} |")
        log()

    # --- VOC mAP ---
    log("## Detection Accuracy (VOC2007 test, mAP@0.5)")
    log()

    models_eval = [
        ("ssdlite320_mbv3", "SSDLite320+MBV3-L"),
        ("fasterrcnn_mbv3_fpn", "FasterRCNN+MBV3-L-FPN"),
    ]

    voc_results = {}
    for key, display in models_eval:
        native = extract_map_from_txt("results/voc_native.txt", key)
        r320 = extract_map_from_txt("results/voc_r320.txt", key)
        voc_results[display] = {"native": native, "r320": r320}

    log("| Model | Native | Resize 320 |")
    log("|-------|--------|-----------|")
    for display, vals in voc_results.items():
        n = f"{vals['native']:.4f}" if vals["native"] else "—"
        r = f"{vals['r320']:.4f}" if vals["r320"] else "—"
        log(f"| {display} | {n} | {r} |")
    log()

    # --- COCO stress ---
    coco_results = {}
    for key, display in models_eval:
        coco_map = extract_map_from_txt("results/coco_stress.txt", key)
        coco_results[display] = coco_map

    if any(v is not None for v in coco_results.values()):
        log("## COCO val2017 Stress-Test (1000 images, mAP@0.5)")
        log()
        log("| Model | mAP@0.5 |")
        log("|-------|---------|")
        for display, val in coco_results.items():
            v = f"{val:.4f}" if val else "—"
            log(f"| {display} | {v} |")
        log()

    # --- Print and save ---
    text = "\n".join(lines)
    print(text)

    with open("results/summary_table.md", "w") as f:
        f.write(text + "\n")
    print("\nSaved to results/summary_table.md")

    # Plain text version (strip markdown)
    plain = text.replace("|", " ").replace("#", "").replace("---", "")
    with open("results/summary_table.txt", "w") as f:
        f.write(plain + "\n")
    print("Saved to results/summary_table.txt")


if __name__ == "__main__":
    main()
