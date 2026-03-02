"""
PR curve visualization for SSDLite320 and Faster R-CNN on VOC2007 test.

Produces:
  - results/pr_curves_mean.png   — mean PR curve (SSD vs FRCNN)
  - results/pr_curves_class.png  — per-class PR curves (grid)
  - results/pr_data.json         — raw PR data for external plotting

Usage:
    python -m src.plot_pr_curves --root data --device cpu
    python -m src.plot_pr_curves --root data --n 1000 --device cpu
"""

import argparse
import json
import os
import random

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
    match_detections_to_gt,
    compute_pr_ap_for_class,
)


def collect_detections(model, ds, idxs, label_map, device):
    """Run inference, return per-class (scores, is_tp) and GT counts."""
    model.eval()
    if hasattr(model, "roi_heads"):
        model.roi_heads.score_thresh = 0.0
        model.roi_heads.detections_per_img = 200

    per_class = {c: {"scores": [], "is_tp": []} for c in range(1, 21)}
    per_class_gt = {c: 0 for c in range(1, 21)}

    from collections import defaultdict

    for k, idx in enumerate(idxs, 1):
        img, target = ds[idx]
        gt_boxes, gt_labels, gt_difficult = parse_voc_target(target)
        for lab, diff in zip(gt_labels, gt_difficult):
            if not diff:
                per_class_gt[lab] += 1

        img_t = F.to_tensor(img).to(device)
        with torch.no_grad():
            pred = model([img_t])[0]
        det_boxes, det_labels, det_scores = remap_predictions_to_voc(
            pred, label_map)

        gt_by_c = defaultdict(list)
        gt_diff_by_c = defaultdict(list)
        for b, l, d in zip(gt_boxes, gt_labels, gt_difficult):
            gt_by_c[l].append(b)
            gt_diff_by_c[l].append(d)

        det_by_c = defaultdict(list)
        sc_by_c = defaultdict(list)
        for b, l, s in zip(det_boxes, det_labels, det_scores):
            det_by_c[l].append(b)
            sc_by_c[l].append(s)

        for c in range(1, 21):
            gtb = gt_by_c.get(c, [])
            gtd = gt_diff_by_c.get(c, [])
            db = det_by_c.get(c, [])
            dsc = sc_by_c.get(c, [])
            if not gtb and not db:
                continue
            s_out, tp_out, _ = match_detections_to_gt(
                db, dsc, gtb, gtd, iou_thr=0.5)
            per_class[c]["scores"].extend(s_out)
            per_class[c]["is_tp"].extend(tp_out)

        if k % 200 == 0:
            print(f"    {k}/{len(idxs)}")

    return per_class, per_class_gt


def main():
    parser = argparse.ArgumentParser(description="PR curve visualization")
    parser.add_argument("--root", type=str, default="data")
    parser.add_argument("--n", type=int, default=0,
                        help="0 = full test set")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    set_seeds(args.seed)
    print(get_env_info())

    ds = VOCDetection(root=args.root, year="2007", image_set="test",
                      download=False)
    idxs = list(range(len(ds)))
    random.shuffle(idxs)
    if args.n > 0:
        idxs = idxs[:args.n]
    print(f"Images: {len(idxs)}")

    device = args.device
    ssd_w = torchvision.models.detection \
        .SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    fr_w = torchvision.models.detection \
        .FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT

    models = [
        ("SSDLite320", torchvision.models.detection
         .ssdlite320_mobilenet_v3_large(weights=ssd_w).to(device),
         build_coco_to_voc_label_map(ssd_w)),
        ("Faster R-CNN", torchvision.models.detection
         .fasterrcnn_mobilenet_v3_large_fpn(weights=fr_w).to(device),
         build_coco_to_voc_label_map(fr_w)),
    ]

    all_pr_data = {}
    model_curves = {}

    for mname, model, label_map in models:
        print(f"\nCollecting detections: {mname}")
        per_class, per_class_gt = collect_detections(
            model, ds, idxs, label_map, device)

        curves = {}
        for c in range(1, 21):
            prec, rec, ap = compute_pr_ap_for_class(
                per_class[c]["scores"], per_class[c]["is_tp"],
                per_class_gt[c])
            curves[c] = {"precision": prec, "recall": rec, "ap": ap}

        model_curves[mname] = curves
        all_pr_data[mname] = {
            VOC_CLASSES[c - 1]: {"ap": curves[c]["ap"],
                                 "n_points": len(curves[c]["recall"])}
            for c in range(1, 21)
        }

    # --- Plot 1: Mean PR curve ---
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = {"SSDLite320": "#e74c3c", "Faster R-CNN": "#2980b9"}

    for mname, curves in model_curves.items():
        all_rec, all_prec = [], []
        for c in range(1, 21):
            if curves[c]["recall"]:
                all_rec.extend(curves[c]["recall"])
                all_prec.extend(curves[c]["precision"])
        if not all_rec:
            continue
        paired = sorted(zip(all_rec, all_prec))
        rec_sorted = [r for r, _ in paired]
        prec_sorted = [p for _, p in paired]
        # Smooth: envelope (max precision at recall >= t)
        for i in range(len(prec_sorted) - 2, -1, -1):
            prec_sorted[i] = max(prec_sorted[i], prec_sorted[i + 1])

        mean_ap = sum(curves[c]["ap"] for c in range(1, 21)) / 20
        ax.plot(rec_sorted, prec_sorted, color=colors.get(mname, "#333"),
                linewidth=2, label=f"{mname} (mAP={mean_ap:.3f})")

    ax.set_xlabel("Recall", fontsize=13)
    ax.set_ylabel("Precision", fontsize=13)
    ax.set_title("Precision-Recall Curve (VOC2007 test, IoU=0.5)", fontsize=14)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=12, loc="lower left")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig("results/pr_curves_mean.png", dpi=150)
    print("Saved results/pr_curves_mean.png")
    plt.close(fig)

    # --- Plot 2: Per-class PR curves (4x5 grid) ---
    fig, axes = plt.subplots(4, 5, figsize=(20, 16))
    for c in range(1, 21):
        row, col = (c - 1) // 5, (c - 1) % 5
        ax = axes[row][col]
        for mname, curves in model_curves.items():
            rec = curves[c]["recall"]
            prec = curves[c]["precision"]
            if rec:
                paired = sorted(zip(rec, prec))
                r = [x[0] for x in paired]
                p = [x[1] for x in paired]
                for i in range(len(p) - 2, -1, -1):
                    p[i] = max(p[i], p[i + 1])
                ax.plot(r, p, color=colors.get(mname, "#333"),
                        linewidth=1.5,
                        label=f"{mname} ({curves[c]['ap']:.2f})")
        ax.set_title(VOC_CLASSES[c - 1], fontsize=11, fontweight="bold")
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.05)
        ax.legend(fontsize=7, loc="lower left")
        ax.grid(True, alpha=0.3)

    fig.suptitle("Per-Class PR Curves (VOC2007 test, IoU=0.5)",
                 fontsize=16, y=1.01)
    fig.tight_layout()
    fig.savefig("results/pr_curves_class.png", dpi=120, bbox_inches="tight")
    print("Saved results/pr_curves_class.png")
    plt.close(fig)

    # --- Save JSON ---
    with open("results/pr_data.json", "w") as f:
        json.dump(all_pr_data, f, indent=2)
    print("Saved results/pr_data.json")


if __name__ == "__main__":
    main()
