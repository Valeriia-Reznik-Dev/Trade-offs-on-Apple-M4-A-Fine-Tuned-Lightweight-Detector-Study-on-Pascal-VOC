"""
Per-size object analysis: mAP breakdown by object area.

Classifies ground-truth objects by bounding-box area:
  - Small:  area < 32² = 1024 px²
  - Medium: 32² ≤ area < 96² = 9216 px²
  - Large:  area ≥ 96²

This mirrors the COCO evaluation protocol for size-dependent analysis.
Helps reveal where SSD (320px input) struggles vs Faster R-CNN (800px).

Usage:
    python -m src.evaluate_per_size --root data --device cpu
    python -m src.evaluate_per_size --root data --n 1000 --device cpu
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
    compute_pr_ap_for_class,
)

SIZE_BINS = {
    "small":  (0, 1024),     # < 32²
    "medium": (1024, 9216),  # 32² to 96²
    "large":  (9216, float("inf")),
}


def box_area(box):
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def size_bin(area):
    for name, (lo, hi) in SIZE_BINS.items():
        if lo <= area < hi:
            return name
    return "large"


def main():
    parser = argparse.ArgumentParser(description="Per-size object analysis")
    parser.add_argument("--root", type=str, default="data")
    parser.add_argument("--n", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--iou", type=float, default=0.5)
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

    for mname, model, label_map in model_defs:
        model.eval()
        if hasattr(model, "roi_heads"):
            model.roi_heads.score_thresh = 0.0
            model.roi_heads.detections_per_img = 200

        # per-size, per-class accumulators
        size_dets = {s: defaultdict(list) for s in SIZE_BINS}
        size_gt_count = {s: defaultdict(int) for s in SIZE_BINS}

        log(f"\n{'='*60}")
        log(f"Model: {mname}")
        log(f"{'='*60}")

        t0 = time.time()
        for k, idx in enumerate(idxs, 1):
            img, target = ds[idx]
            gt_boxes, gt_labels, gt_difficult = parse_voc_target(target)
            img_t = F.to_tensor(img).to(device)

            with torch.no_grad():
                pred = model([img_t])[0]
            det_boxes, det_labels, det_scores = remap_predictions_to_voc(
                pred, label_map)

            # Classify each non-difficult GT by size
            for b, lab, diff in zip(gt_boxes, gt_labels, gt_difficult):
                if diff:
                    continue
                s = size_bin(box_area(b))
                size_gt_count[s][lab] += 1

            # Match detections to GT, per size bucket
            # Group GT by (size, class)
            gt_by_size_class = defaultdict(lambda: ([], []))
            for b, lab, diff in zip(gt_boxes, gt_labels, gt_difficult):
                s = size_bin(box_area(b))
                gt_by_size_class[(s, lab)][0].append(b)
                gt_by_size_class[(s, lab)][1].append(diff)

            # For each detection, find which size bucket its best GT match is in
            # Simplified: assign detection to the size of its best-IoU GT
            det_by_class = defaultdict(list)
            sc_by_class = defaultdict(list)
            for b, lab, s in zip(det_boxes, det_labels, det_scores):
                det_by_class[lab].append(b)
                sc_by_class[lab].append(s)

            for c in range(1, 21):
                for s_name in SIZE_BINS:
                    key = (s_name, c)
                    gtb, gtd = gt_by_size_class.get(key, ([], []))
                    if not gtb and c not in det_by_class:
                        continue
                    db = det_by_class.get(c, [])
                    dsc = sc_by_class.get(c, [])
                    # Filter detections that best-match this size bucket
                    bucket_db = []
                    bucket_sc = []
                    for bi, (bbox, score) in enumerate(zip(db, dsc)):
                        best_iou = 0
                        best_size = None
                        for gb, gl, gd in zip(gt_boxes, gt_labels, gt_difficult):
                            if gl != c:
                                continue
                            iou_val = box_iou(bbox, gb)
                            if iou_val > best_iou:
                                best_iou = iou_val
                                best_size = size_bin(box_area(gb))
                        if best_size == s_name or (best_size is None and s_name == "large"):
                            bucket_db.append(bbox)
                            bucket_sc.append(score)

                    if not gtb and not bucket_db:
                        continue

                    from .utils_refactor import match_detections_to_gt
                    s_out, tp_out, _ = match_detections_to_gt(
                        bucket_db, bucket_sc, gtb, gtd, args.iou)
                    for sv, tv in zip(s_out, tp_out):
                        size_dets[s_name][c].append((sv, tv))

            if k % 500 == 0:
                print(f"  {k}/{len(idxs)}")

        dt = time.time() - t0

        # Compute per-size mAP
        for s_name in ["small", "medium", "large"]:
            lo, hi = SIZE_BINS[s_name]
            total_gt = sum(size_gt_count[s_name].values())
            ap_list = []
            present = 0
            for c in range(1, 21):
                scores_c = [s for s, _ in size_dets[s_name].get(c, [])]
                is_tp_c = [tp for _, tp in size_dets[s_name].get(c, [])]
                n_gt = size_gt_count[s_name].get(c, 0)
                _, _, ap = compute_pr_ap_for_class(scores_c, is_tp_c, n_gt)
                ap_list.append(ap)
                if n_gt > 0:
                    present += 1
            mAP = sum(ap_list) / max(present, 1)
            log(f"  {s_name:8s}  mAP={mAP:.4f}  "
                f"GT={total_gt:5d}  classes_with_GT={present}")

        log(f"  Done in {dt:.0f}s")

    with open("results/per_size_analysis.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nSaved to results/per_size_analysis.txt")


if __name__ == "__main__":
    main()
