"""
Sensitivity analysis for SSDLite320 and FasterRCNN-MBV3-FPN.

Sweeps over:
  1. Input resolution:  {320, 480, 640, 800}
  2. Score threshold:   {0.1, 0.2, 0.3, 0.5, 0.7}  → P/R/F1 only (AP fixed)
  3. IoU threshold:     {0.3, 0.5, 0.75}

Design principles (scientifically correct):
  - **AP is computed with ap_score_thr=0.0** (full ranked detections) and
    VOC07 11-point interpolation.  Changing the operating-point score
    threshold does NOT change AP.
  - **P/R/F1 at op_score_thr**: computed at a fixed operating point.
    Score-threshold sweep varies only this value.
  - Both macro and micro averages are reported.
  - For the score-threshold sweep, inference + matching are done ONCE
    and metrics are recomputed at each threshold (efficient).
  - For the IoU sweep, matching is redone at each IoU threshold using
    cached raw predictions (inference is done once).

Evaluates on a fixed N=500 subset of VOC2007 test (seed=42).

Usage:
    python sensitivity_analysis.py --root data --n 500
"""

import argparse
import json
import os
import random
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import torch
import torchvision
from PIL import ImageOps
from torchvision.datasets import VOCDetection
from torchvision.transforms import functional as F

from .utils_refactor import (
    VOC_CLASSES,
    set_seeds,
    get_env_info,
    parse_voc_target,
    resize_boxes,
    match_detections_to_gt,
    compute_pr_ap_for_class,
    compute_prf1_at_threshold,
    compute_aggregate_prf1,
    build_coco_to_voc_label_map,
    remap_predictions_to_voc,
    voc07_11pt_ap,
)


# ============================================================
#  Core building blocks (cacheable pipeline)
# ============================================================

def run_inference_on_subset(
    model,
    ds,
    idxs: List[int],
    label_map: Dict[int, int],
    device: str,
    resize: int,
    ap_score_thr: float = 0.0,
    max_det: int = 200,
) -> List[Dict[str, Any]]:
    """
    Run inference on dataset subset and return per-image raw data.

    Each element of the returned list is a dict with:
      - det_by_class: {class_id: [boxes]}
      - score_by_class: {class_id: [scores]}
      - gt_by_class: {class_id: [boxes]}
      - gt_diff_by_class: {class_id: [difficult_flags]}
      - per_class_gt_counts: {class_id: count_non_difficult}

    This allows re-matching at different IoU thresholds without
    re-running inference.
    """
    model.eval()
    image_data: List[Dict[str, Any]] = []

    for idx in idxs:
        img, target = ds[idx]
        gt_boxes, gt_labels, gt_difficult = parse_voc_target(target)

        orig_w, orig_h = img.size
        if resize > 0:
            img = ImageOps.contain(img, (resize, resize))
            nw, nh = img.size
            gt_boxes = resize_boxes(gt_boxes, (orig_w, orig_h), (nw, nh))

        img_t = F.to_tensor(img).to(device)
        with torch.no_grad():
            if device == "mps":
                torch.mps.synchronize()
            pred = model([img_t])[0]
            if device == "mps":
                torch.mps.synchronize()

        det_boxes, det_labels, det_scores = remap_predictions_to_voc(
            pred, label_map)

        # Filter by ap_score_thr (default 0.0 = keep all)
        filtered = [
            (b, l, s) for b, l, s in zip(det_boxes, det_labels, det_scores)
            if s >= ap_score_thr
        ]
        filtered.sort(key=lambda x: x[2], reverse=True)
        filtered = filtered[:max_det]

        # Group GT by class
        gt_by_c: Dict[int, List] = defaultdict(list)
        gt_diff_by_c: Dict[int, List] = defaultdict(list)
        for b, l, d in zip(gt_boxes, gt_labels, gt_difficult):
            gt_by_c[l].append(b)
            gt_diff_by_c[l].append(d)

        # Group detections by class
        det_by_c: Dict[int, List] = defaultdict(list)
        sc_by_c: Dict[int, List] = defaultdict(list)
        for b, l, s in filtered:
            det_by_c[l].append(b)
            sc_by_c[l].append(s)

        # GT counts (non-difficult) per class for this image
        gt_counts: Dict[int, int] = defaultdict(int)
        for lab, diff in zip(gt_labels, gt_difficult):
            if not diff:
                gt_counts[lab] += 1

        image_data.append({
            "det_by_class": dict(det_by_c),
            "score_by_class": dict(sc_by_c),
            "gt_by_class": dict(gt_by_c),
            "gt_diff_by_class": dict(gt_diff_by_c),
            "per_class_gt_counts": dict(gt_counts),
        })

    return image_data


def match_from_cache(
    image_data: List[Dict[str, Any]],
    iou_thr: float,
) -> Tuple[Dict[int, List[Tuple[float, bool]]], Dict[int, int]]:
    """
    Match cached raw predictions to GT at a specific IoU threshold.

    Returns:
      per_class_dets: {class_id: [(score, is_tp), ...]}
      per_class_gt:   {class_id: total_non_difficult_gt}
    """
    per_class_dets: Dict[int, list] = {c: [] for c in range(1, 21)}
    per_class_gt: Dict[int, int] = {c: 0 for c in range(1, 21)}

    for img in image_data:
        for c in range(1, 21):
            per_class_gt[c] += img["per_class_gt_counts"].get(c, 0)

        for c in range(1, 21):
            gtb = img["gt_by_class"].get(c, [])
            gtd = img["gt_diff_by_class"].get(c, [])
            db = img["det_by_class"].get(c, [])
            dsc = img["score_by_class"].get(c, [])
            if not gtb and not db:
                continue

            det_sc, det_tp, _ = match_detections_to_gt(
                db, dsc, gtb, gtd, iou_thr)
            for s, tp in zip(det_sc, det_tp):
                per_class_dets[c].append((s, tp))

    return per_class_dets, per_class_gt


def compute_all_metrics(
    per_class_dets: Dict[int, List[Tuple[float, bool]]],
    per_class_gt: Dict[int, int],
    op_score_thr: float,
) -> Dict[str, Any]:
    """
    Compute AP (full ranked) and operating-point P/R/F1 (at threshold).

    Returns dict with: mAP, macro_P/R/F1, micro_P/R/F1.
    """
    ap_dict: Dict[int, float] = {}
    prf1_per_class: Dict[int, dict] = {}

    for c in range(1, 21):
        scores_c = [s for s, _ in per_class_dets[c]]
        is_tp_c = [tp for _, tp in per_class_dets[c]]
        total = per_class_gt[c]

        _, _, ap = compute_pr_ap_for_class(scores_c, is_tp_c, total)
        ap_dict[c] = ap

        prf1 = compute_prf1_at_threshold(scores_c, is_tp_c, total,
                                         op_score_thr)
        prf1_per_class[c] = prf1

    agg = compute_aggregate_prf1(prf1_per_class, per_class_gt,
                                 list(range(1, 21)))

    present = [c for c in range(1, 21) if per_class_gt[c] > 0]
    if present:
        mAP = sum(ap_dict[c] for c in present) / len(present)
    else:
        mAP = 0.0

    return {
        "mAP": round(mAP, 4),
        "macro_P": round(agg["macro"]["precision"], 4),
        "macro_R": round(agg["macro"]["recall"], 4),
        "macro_F1": round(agg["macro"]["f1"], 4),
        "micro_P": round(agg["micro"]["precision"], 4),
        "micro_R": round(agg["micro"]["recall"], 4),
        "micro_F1": round(agg["micro"]["f1"], 4),
    }


# ============================================================
#  Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Sensitivity analysis")
    parser.add_argument("--root", type=str, default="data")
    parser.add_argument("--n", type=int, default=500,
                        help="images for each evaluation")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="mps",
                        choices=["mps", "cpu"])
    parser.add_argument("--op_score_thr", type=float, default=0.3,
                        help="default operating-point threshold for non-sweep "
                             "configs")
    parser.add_argument("--out", type=str, default="results/sensitivity.json")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    if args.device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU.")
        device = "cpu"
    else:
        device = args.device

    set_seeds(args.seed)

    print(get_env_info())
    print()

    ds = VOCDetection(root=args.root, year="2007", image_set="test",
                      download=False)
    idxs = list(range(len(ds)))
    random.shuffle(idxs)
    idxs = idxs[:args.n]

    ssd_w = torchvision.models.detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    fr_w = torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT

    model_defs = [
        ("ssdlite320_mbv3",
         torchvision.models.detection.ssdlite320_mobilenet_v3_large(
             weights=ssd_w).to(device),
         build_coco_to_voc_label_map(ssd_w)),
        ("fasterrcnn_mbv3_fpn",
         torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
             weights=fr_w).to(device),
         build_coco_to_voc_label_map(fr_w)),
    ]

    # Sweep parameters
    resolutions = [320, 480, 640, 800]
    op_score_thresholds = [0.1, 0.2, 0.3, 0.5, 0.7]
    iou_thresholds = [0.3, 0.5, 0.75]

    all_results: list = []

    for model_name, model, label_map in model_defs:
        # Ensure both models use the same score floor and max detections
        if hasattr(model, "roi_heads"):
            model.roi_heads.score_thresh = 0.0
            model.roi_heads.detections_per_img = 200

        print(f"\n{'='*60}")
        print(f"Sensitivity: {model_name}")
        print(f"  (difficult excluded, 1-indexed corrected)")
        print(f"  AP: ap_score_thr=0.0 (full ranked detections; VOC07 11pt)")
        print(f"  P/R/F1: fixed operating point (macro + micro)")
        print(f"{'='*60}")

        # =============================================================
        #  Sweep 1: Resolution  (fix op_score_thr, IoU=0.5)
        #  Needs fresh inference at each resolution.
        # =============================================================
        print(f"\n--- Resolution sweep "
              f"(op_score_thr={args.op_score_thr}, IoU=0.5) ---")
        for res in resolutions:
            t0 = time.time()
            cache = run_inference_on_subset(
                model, ds, idxs, label_map, device,
                resize=res, ap_score_thr=0.0)
            dets, gt = match_from_cache(cache, iou_thr=0.5)
            m = compute_all_metrics(dets, gt, args.op_score_thr)
            dt = time.time() - t0

            m.update({
                "model": model_name, "sweep": "resolution",
                "resolution": res, "op_score_thr": args.op_score_thr,
                "iou_thr": 0.5,
            })
            all_results.append(m)
            print(f"  res={res:4d}  mAP={m['mAP']:.4f}  "
                  f"macro(P={m['macro_P']:.4f} R={m['macro_R']:.4f} "
                  f"F1={m['macro_F1']:.4f})  "
                  f"micro(P={m['micro_P']:.4f} R={m['micro_R']:.4f} "
                  f"F1={m['micro_F1']:.4f})  ({dt:.0f}s)")

        # =============================================================
        #  Sweep 2: Score threshold (native res, IoU=0.5)
        #  Inference + matching done ONCE; only P/R/F1 recomputed.
        #  AP is constant across all thresholds.
        # =============================================================
        print("\n--- Score threshold sweep (native res, IoU=0.5) ---")
        print("    AP is FIXED (ap_score_thr=0.0); only P/R/F1 varies.")

        t0 = time.time()
        cache_native = run_inference_on_subset(
            model, ds, idxs, label_map, device,
            resize=0, ap_score_thr=0.0)
        dets_native, gt_native = match_from_cache(cache_native, iou_thr=0.5)
        inference_dt = time.time() - t0
        print(f"    (inference + matching: {inference_dt:.0f}s)")

        for st in op_score_thresholds:
            m = compute_all_metrics(dets_native, gt_native, op_score_thr=st)
            m.update({
                "model": model_name, "sweep": "op_score_thr",
                "resolution": 0, "op_score_thr": st, "iou_thr": 0.5,
            })
            all_results.append(m)
            print(f"  op_score_thr={st:.2f}  mAP={m['mAP']:.4f}  "
                  f"macro(P={m['macro_P']:.4f} R={m['macro_R']:.4f} "
                  f"F1={m['macro_F1']:.4f})  "
                  f"micro(P={m['micro_P']:.4f} R={m['micro_R']:.4f} "
                  f"F1={m['micro_F1']:.4f})")

        # =============================================================
        #  Sweep 3: IoU threshold (native res, fixed op_score_thr)
        #  Reuse cached raw predictions; only re-match at each IoU.
        # =============================================================
        print(f"\n--- IoU threshold sweep "
              f"(native res, op_score_thr={args.op_score_thr}) ---")
        for iou in iou_thresholds:
            t0 = time.time()
            dets_iou, gt_iou = match_from_cache(cache_native, iou_thr=iou)
            m = compute_all_metrics(dets_iou, gt_iou, args.op_score_thr)
            dt = time.time() - t0

            m.update({
                "model": model_name, "sweep": "iou_thr",
                "resolution": 0, "op_score_thr": args.op_score_thr,
                "iou_thr": iou,
            })
            all_results.append(m)
            print(f"  IoU={iou:.2f}  mAP={m['mAP']:.4f}  "
                  f"macro(P={m['macro_P']:.4f} R={m['macro_R']:.4f} "
                  f"F1={m['macro_F1']:.4f})  "
                  f"micro(P={m['micro_P']:.4f} R={m['micro_R']:.4f} "
                  f"F1={m['micro_F1']:.4f})  ({dt:.0f}s)")

    # Save JSON
    with open(args.out, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nAll sensitivity results saved to {args.out}")

    # Save human-readable summary
    txt_out = args.out.replace(".json", ".txt")
    with open(txt_out, "w") as f:
        f.write("Sensitivity Analysis Summary\n")
        f.write(f"N={args.n} images, seed={args.seed}, device={device}\n")
        f.write(f"Protocol: difficult excluded, 1-indexed corrected\n")
        f.write(f"AP: ap_score_thr=0.0 (full ranked detections, VOC07 11pt)\n")
        f.write(f"P/R/F1: fixed operating point (macro + micro)\n\n")
        for r in all_results:
            f.write(
                f"{r['model']:25s}  sweep={r['sweep']:14s}  "
                f"res={r['resolution']:4d}  op_thr={r['op_score_thr']:.2f}  "
                f"iou={r['iou_thr']:.2f}  →  mAP={r['mAP']:.4f}  "
                f"macro(P={r['macro_P']:.4f} R={r['macro_R']:.4f} "
                f"F1={r['macro_F1']:.4f})  "
                f"micro(P={r['micro_P']:.4f} R={r['micro_R']:.4f} "
                f"F1={r['micro_F1']:.4f})\n"
            )
    print(f"Summary saved to {txt_out}")


if __name__ == "__main__":
    main()
