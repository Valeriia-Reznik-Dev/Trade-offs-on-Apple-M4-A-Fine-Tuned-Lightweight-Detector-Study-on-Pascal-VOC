"""
Confidence calibration analysis and reliability diagram.

Answers the question: "When a model says 80% confidence, is it correct
80% of the time?"

Produces:
  - results/calibration.png  — reliability diagram
  - results/calibration.txt  — ECE and per-bin statistics

Metric: Expected Calibration Error (ECE)
  ECE = Σ (n_bin / N) * |accuracy_bin - confidence_bin|

Usage:
    python -m src.calibration_analysis --root data --device cpu
    python -m src.calibration_analysis --root data --n 1000 --device cpu
"""

import argparse
import json
import os
import random
import time
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torchvision
from torchvision.datasets import VOCDetection
from torchvision.transforms import functional as F

from .utils_refactor import (
    VOC_CLASSES,
    set_seeds,
    get_env_info,
    build_coco_to_voc_label_map,
    remap_predictions_to_voc,
    parse_voc_target,
    box_iou,
)


def compute_calibration(det_boxes, det_labels, det_scores,
                        gt_boxes, gt_labels, gt_difficult,
                        iou_thr=0.5, n_bins=10):
    """
    Compute per-bin accuracy and confidence for calibration analysis.

    A detection is "accurate" if it is a TP (IoU ≥ iou_thr, correct class).
    """
    # greedy matching per class
    valid_gt = [
        (b, l, i) for i, (b, l, d) in
        enumerate(zip(gt_boxes, gt_labels, gt_difficult)) if not d
    ]
    matched = set()

    # Sort detections by score descending
    order = sorted(range(len(det_scores)),
                   key=lambda i: det_scores[i], reverse=True)

    results = []  # (score, is_correct)

    for i in order:
        db = det_boxes[i]
        dl = det_labels[i]
        ds = det_scores[i]

        is_correct = False
        best_iou = 0.0
        best_j = -1
        for j, (gb, gl, orig_idx) in enumerate(valid_gt):
            if orig_idx in matched:
                continue
            if gl != dl:
                continue
            iou_val = box_iou(db, gb)
            if iou_val > best_iou:
                best_iou = iou_val
                best_j = j

        if best_iou >= iou_thr and best_j >= 0:
            matched.add(valid_gt[best_j][2])
            is_correct = True

        results.append((ds, is_correct))

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Confidence calibration analysis")
    parser.add_argument("--root", type=str, default="data")
    parser.add_argument("--n", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--n_bins", type=int, default=10)
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    set_seeds(args.seed)
    print(get_env_info())

    device = args.device
    ds = VOCDetection(root=args.root, year="2007", image_set="test",
                      download=False)
    idxs = list(range(len(ds)))
    random.shuffle(idxs)
    if args.n > 0:
        idxs = idxs[:args.n]
    print(f"Images: {len(idxs)}")

    ssd_w = torchvision.models.detection \
        .SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    fr_w = torchvision.models.detection \
        .FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT

    model_defs = [
        ("SSDLite320", torchvision.models.detection
         .ssdlite320_mobilenet_v3_large(weights=ssd_w).to(device),
         build_coco_to_voc_label_map(ssd_w)),
        ("Faster R-CNN", torchvision.models.detection
         .fasterrcnn_mobilenet_v3_large_fpn(weights=fr_w).to(device),
         build_coco_to_voc_label_map(fr_w)),
    ]

    lines = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    n_bins = args.n_bins
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    colors = {"SSDLite320": "#e74c3c", "Faster R-CNN": "#2980b9"}

    for ax_idx, (mname, model, label_map) in enumerate(model_defs):
        model.eval()
        if hasattr(model, "roi_heads"):
            model.roi_heads.score_thresh = 0.0
            model.roi_heads.detections_per_img = 200

        all_results = []
        t0 = time.time()

        for k, idx in enumerate(idxs, 1):
            img, target = ds[idx]
            gt_boxes, gt_labels, gt_difficult = parse_voc_target(target)
            img_t = F.to_tensor(img).to(device)

            with torch.no_grad():
                pred = model([img_t])[0]
            det_boxes, det_labels, det_scores = remap_predictions_to_voc(
                pred, label_map)

            results = compute_calibration(
                det_boxes, det_labels, det_scores,
                gt_boxes, gt_labels, gt_difficult)
            all_results.extend(results)

            if k % 500 == 0:
                print(f"  [{mname}] {k}/{len(idxs)}")

        dt = time.time() - t0

        # Bin results
        bin_edges = [i / n_bins for i in range(n_bins + 1)]
        bin_accs = []
        bin_confs = []
        bin_counts = []

        for b in range(n_bins):
            lo, hi = bin_edges[b], bin_edges[b + 1]
            in_bin = [(s, c) for s, c in all_results if lo <= s < hi]
            if in_bin:
                acc = sum(1 for _, c in in_bin if c) / len(in_bin)
                conf = sum(s for s, _ in in_bin) / len(in_bin)
            else:
                acc = 0.0
                conf = (lo + hi) / 2
            bin_accs.append(acc)
            bin_confs.append(conf)
            bin_counts.append(len(in_bin))

        # ECE
        total = len(all_results)
        ece = sum(
            (n / max(total, 1)) * abs(a - c)
            for n, a, c in zip(bin_counts, bin_accs, bin_confs)
        )

        log(f"\n{'='*50}")
        log(f"Calibration: {mname}")
        log(f"  N_detections={total}, N_bins={n_bins}")
        log(f"  ECE (Expected Calibration Error): {ece:.4f}")
        log(f"{'='*50}")
        log(f"  {'Bin':>8s}  {'Count':>6s}  {'Acc':>6s}  {'Conf':>6s}  "
            f"{'|Acc-Conf|':>10s}")
        log("  " + "-" * 42)
        for b in range(n_bins):
            lo, hi = bin_edges[b], bin_edges[b + 1]
            gap = abs(bin_accs[b] - bin_confs[b])
            log(f"  [{lo:.1f},{hi:.1f})  {bin_counts[b]:6d}  "
                f"{bin_accs[b]:6.3f}  {bin_confs[b]:6.3f}  {gap:10.4f}")
        log(f"  Done in {dt:.0f}s")

        # Plot reliability diagram
        ax = axes[ax_idx]
        bar_width = 1.0 / n_bins
        positions = [(bin_edges[b] + bin_edges[b + 1]) / 2
                     for b in range(n_bins)]

        ax.bar(positions, bin_accs, width=bar_width * 0.8,
               color=colors.get(mname, "#999"), alpha=0.7,
               edgecolor="black", linewidth=0.5,
               label=f"Accuracy (ECE={ece:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Perfect calibration")
        ax.set_xlabel("Predicted Confidence", fontsize=12)
        ax.set_ylabel("Actual Accuracy", fontsize=12)
        ax.set_title(f"{mname}", fontsize=13)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Confidence Calibration — Reliability Diagram",
                 fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig("results/calibration.png", dpi=150, bbox_inches="tight")
    print("\nSaved results/calibration.png")
    plt.close(fig)

    with open("results/calibration.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Saved to results/calibration.txt")


if __name__ == "__main__":
    main()
