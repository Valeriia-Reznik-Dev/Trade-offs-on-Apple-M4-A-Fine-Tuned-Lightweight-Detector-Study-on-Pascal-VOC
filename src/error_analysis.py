"""
Error analysis: classify detection errors by type.

For each detection above a score threshold, classifies it as:
  - **Correct (TP)**: IoU ≥ 0.5 with same-class GT, GT not yet matched
  - **Localization**: IoU 0.1–0.5 with same-class GT (box too loose)
  - **Classification**: IoU ≥ 0.5 with wrong-class GT (confused class)
  - **Duplicate**: IoU ≥ 0.5 with same-class GT, but GT already matched
  - **Background**: IoU < 0.1 with any GT (hallucinated object)

For each undetected GT, classified as **Missed**.

Based on the methodology of Hoiem et al., "Diagnosing Error in Object
Detectors" (ECCV 2012).

Usage:
    python -m src.error_analysis --root data --device cpu
    python -m src.error_analysis --root data --n 1000 --device cpu
"""

import argparse
import json
import os
import random
import time
from collections import defaultdict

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


def classify_errors(det_boxes, det_labels, det_scores,
                    gt_boxes, gt_labels, gt_difficult,
                    iou_thr=0.5, score_thr=0.3):
    """
    Classify each detection into an error type.

    Returns dict with counts and per-error lists.
    """
    errors = {
        "correct": 0,
        "localization": 0,
        "classification": 0,
        "duplicate": 0,
        "background": 0,
    }

    # Filter by score
    keep = [(b, l, s) for b, l, s in
            zip(det_boxes, det_labels, det_scores) if s >= score_thr]
    keep.sort(key=lambda x: x[2], reverse=True)

    # Non-difficult GT
    valid_gt = [
        (b, l) for b, l, d in zip(gt_boxes, gt_labels, gt_difficult)
        if not d
    ]
    matched_gt = [False] * len(valid_gt)

    for db, dl, ds in keep:
        best_iou = 0.0
        best_j = -1
        best_label = -1
        for j, (gb, gl) in enumerate(valid_gt):
            iou_val = box_iou(db, gb)
            if iou_val > best_iou:
                best_iou = iou_val
                best_j = j
                best_label = gl

        if best_iou >= iou_thr:
            if best_label == dl:
                if not matched_gt[best_j]:
                    errors["correct"] += 1
                    matched_gt[best_j] = True
                else:
                    errors["duplicate"] += 1
            else:
                errors["classification"] += 1
        elif best_iou >= 0.1 and best_label == dl:
            errors["localization"] += 1
        else:
            errors["background"] += 1

    missed = sum(1 for m in matched_gt if not m)
    errors["missed"] = missed
    errors["total_detections"] = len(keep)
    errors["total_gt"] = len(valid_gt)

    return errors


def main():
    parser = argparse.ArgumentParser(description="Detection error analysis")
    parser.add_argument("--root", type=str, default="data")
    parser.add_argument("--n", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--score_thr", type=float, default=0.3)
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
    print(f"Images: {len(idxs)}, score_thr: {args.score_thr}")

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
    all_results = {}

    def log(msg=""):
        print(msg)
        lines.append(msg)

    for mname, model, label_map in model_defs:
        model.eval()
        if hasattr(model, "roi_heads"):
            model.roi_heads.score_thresh = 0.0
            model.roi_heads.detections_per_img = 200

        totals = defaultdict(int)
        t0 = time.time()

        for k, idx in enumerate(idxs, 1):
            img, target = ds[idx]
            gt_boxes, gt_labels, gt_difficult = parse_voc_target(target)
            img_t = F.to_tensor(img).to(device)

            with torch.no_grad():
                pred = model([img_t])[0]
            det_boxes, det_labels, det_scores = remap_predictions_to_voc(
                pred, label_map)

            errs = classify_errors(
                det_boxes, det_labels, det_scores,
                gt_boxes, gt_labels, gt_difficult,
                score_thr=args.score_thr)
            for key, val in errs.items():
                totals[key] += val

            if k % 500 == 0:
                print(f"  [{mname}] {k}/{len(idxs)}")

        dt = time.time() - t0

        log(f"\n{'='*60}")
        log(f"Error Analysis: {mname}")
        log(f"  N={len(idxs)}, score_thr={args.score_thr}, IoU=0.5")
        log(f"{'='*60}")

        total_det = totals["total_detections"]
        total_gt = totals["total_gt"]

        log(f"  Total detections (score >= {args.score_thr}): {total_det}")
        log(f"  Total GT (non-difficult):  {total_gt}")
        log()

        log("  Error breakdown (detections):")
        for err_type in ["correct", "localization", "classification",
                         "duplicate", "background"]:
            count = totals[err_type]
            pct = count / max(total_det, 1) * 100
            bar = "█" * int(pct / 2)
            log(f"    {err_type:16s}  {count:6d}  ({pct:5.1f}%)  {bar}")

        log()
        missed = totals["missed"]
        recall = (total_gt - missed) / max(total_gt, 1)
        log(f"  Missed GT (not detected):  {missed:6d}  "
            f"({missed / max(total_gt, 1) * 100:.1f}%)")
        log(f"  Recall at thr={args.score_thr}:       {recall:.4f}")
        log(f"  Done in {dt:.0f}s")

        all_results[mname] = dict(totals)

    with open("results/error_analysis.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nSaved to results/error_analysis.txt")

    with open("results/error_analysis.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("Saved to results/error_analysis.json")


if __name__ == "__main__":
    main()
