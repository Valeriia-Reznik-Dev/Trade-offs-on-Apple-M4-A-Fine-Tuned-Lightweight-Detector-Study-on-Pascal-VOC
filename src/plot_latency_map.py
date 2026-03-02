"""
Latency vs mAP scatter plot — the canonical efficiency comparison.

Reads existing results from results/ directory and produces:
  - results/latency_vs_map.png

Each point = one model at one (device, resolution) configuration.
Point size encodes model size (MB). Color encodes model family.

Usage:
    python -m src.plot_latency_map
"""

import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def extract_maps(txt_path):
    """Extract per-model mAP from evaluation text file."""
    if not os.path.exists(txt_path):
        return {}
    with open(txt_path) as f:
        text = f.read()
    results = {}
    for match in re.finditer(
        r"MODEL:\s*(\S+).*?mAP@\S+.*?:\s*([0-9.]+)", text, re.DOTALL
    ):
        results[match.group(1)] = float(match.group(2))
    return results


MODEL_KEY_MAP = {
    "SSDLite320+MBV3-L": "ssdlite320_mbv3",
    "FasterRCNN+MBV3-L-FPN": "fasterrcnn_mbv3_fpn",
}

MODEL_SIZES_MB = {
    "SSDLite320+MBV3-L": 13.2,
    "FasterRCNN+MBV3-L-FPN": 74.1,
}


def main():
    os.makedirs("results", exist_ok=True)

    speed_data = []
    speed_path = "results/bench_speed.json"
    if os.path.exists(speed_path):
        with open(speed_path) as f:
            speed_data = json.load(f)

    if not speed_data:
        print("ERROR: results/bench_speed.json not found. Run bench_speed first.")
        return

    maps = extract_maps("results/voc_native.txt")

    colors = {
        "SSDLite320+MBV3-L": "#e74c3c",
        "FasterRCNN+MBV3-L-FPN": "#2980b9",
    }
    markers = {
        "cpu": "o",
        "mps": "s",
    }

    fig, ax = plt.subplots(figsize=(10, 7))
    plotted_labels = set()

    for entry in speed_data:
        model = entry["model"]
        device = entry["device"]
        res = entry["resolution"]
        latency = entry["latency_ms"]

        model_key = MODEL_KEY_MAP.get(model)
        mAP = maps.get(model_key) if model_key else None
        if mAP is None:
            continue

        size_mb = MODEL_SIZES_MB.get(model, 30)
        marker_size = max(40, size_mb * 3)

        label = f"{model} ({device})"
        show_label = label not in plotted_labels
        plotted_labels.add(label)

        ax.scatter(
            latency, mAP,
            s=marker_size,
            c=colors.get(model, "#999"),
            marker=markers.get(device, "^"),
            edgecolors="black", linewidths=0.5,
            alpha=0.85,
            label=label if show_label else None,
        )
        if res == 320:
            ax.annotate(
                f"{res}px",
                (latency, mAP),
                textcoords="offset points", xytext=(8, 5),
                fontsize=8, alpha=0.7,
            )

    ax.set_xlabel("Latency (ms, batch=1)", fontsize=13)
    ax.set_ylabel("mAP@0.5 (VOC2007 test)", fontsize=13)
    ax.set_title("Latency vs Accuracy Trade-off", fontsize=14)
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True, alpha=0.3)

    # Annotate model sizes
    ax.text(0.02, 0.02,
            "Point size ∝ model size (MB)\n○ = CPU, □ = MPS",
            transform=ax.transAxes, fontsize=9, alpha=0.6,
            verticalalignment="bottom")

    fig.tight_layout()
    fig.savefig("results/latency_vs_map.png", dpi=150)
    print("Saved results/latency_vs_map.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
