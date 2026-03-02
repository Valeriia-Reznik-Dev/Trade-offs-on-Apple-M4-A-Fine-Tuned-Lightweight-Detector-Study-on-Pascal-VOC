"""
Evaluate SSDLite320 + MobileNetV3-Large and Faster R-CNN + MobileNetV3-Large FPN
on Pascal VOC 2007 test set.

Two modes depending on ``--ckpt``:
  - **Without --ckpt** (default): COCO-pretrained weights (zero-shot transfer).
  - **With --ckpt <dir>**: VOC-trained checkpoints (ImageNet backbone only,
    NO COCO detector weights).  Loads from the given directory.

Metrics
-------
- **mAP@IoU (VOC07 11pt)**: AP uses full ranked detections (ap_score_thr
  controls the minimum score; default 0.0 = all detections).
  Changing op_score_thr does NOT affect mAP.
- **P / R / F1 at op_score_thr**: computed at a *fixed* operating-point
  score threshold (default 0.3).  Both **macro** and **micro** averages
  are reported.

VOC protocol:
  - 'difficult' objects are handled correctly: they are excluded from
    num_gt and detections matching them are ignored (neither TP nor FP).
  - Coordinates are converted from VOC 1-indexed to 0-indexed.
  - GT boxes are clipped to image boundaries.

Usage:
    python evaluate_voc_subset.py --root data --device mps
    python evaluate_voc_subset.py --root data --ckpt checkpoints/voc
    python evaluate_voc_subset.py --root data --resize 320 --op_score_thr 0.5
"""

import argparse
import json
import os
import time
from collections import defaultdict

import torch
import torchvision
from torchvision.datasets import VOCDetection
from torchvision.transforms import functional as F
from PIL import ImageOps

from .utils_refactor import (
    VOC_CLASSES,
    set_seeds,
    get_env_info,
    get_env_dict,
    build_coco_to_voc_label_map,
    remap_predictions_to_voc,
    parse_voc_target,
    resize_boxes,
    match_detections_to_gt,
    compute_pr_ap_for_class,
    compute_prf1_at_threshold,
    compute_aggregate_prf1,
    make_run_dir,
    save_run_artifacts,
    sanity_check_max_iou,
)


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate SSDLite320 & FasterRCNN-MBV3 on VOC2007 test"
    )
    parser.add_argument("--root", type=str, default="data",
                        help="path to VOC data root")
    parser.add_argument("--n", type=int, default=0,
                        help="number of VOC07 test images (0 = full test set)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="mps",
                        choices=["mps", "cpu"])
    parser.add_argument("--iou", type=float, default=0.5,
                        help="IoU threshold for matching")
    parser.add_argument("--ap_score_thr", type=float, default=0.0,
                        help="min score for AP computation (default 0.0 = all "
                             "detections); AP uses full ranked list above this")
    parser.add_argument("--op_score_thr", type=float, default=0.3,
                        help="fixed score threshold for operating-point P/R/F1")
    parser.add_argument("--max_det", type=int, default=200,
                        help="max detections per image after score filtering")
    parser.add_argument("--ap_max_det", type=int, default=100000,
                        help="Max detections per image for AP computation (default: very large)")
    parser.add_argument("--resize", type=int, default=0,
                        help="resize longest side (0 = native resolution)")
    parser.add_argument("--avg", type=str, default="both",
                        choices=["macro", "micro", "both"],
                        help="P/R/F1 averaging mode")
    parser.add_argument("--save_preds", action="store_true",
                        help="save per-image predictions to predictions.jsonl")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="directory with VOC-trained checkpoints "
                             "(omit to use COCO-pretrained weights)")
    parser.add_argument("--out", type=str, default=None,
                        help="output text file for results")
    parser.add_argument("--debug", type=int, default=0,
                        help="debug: log inference stats for first N images (0=off)")
    args = parser.parse_args()

    # --- Device ---
    if args.device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU.")
        device = "cpu"
    else:
        device = args.device

    # --- Reproducibility ---
    set_seeds(args.seed)
    import random

    resize_tag = f"r{args.resize}" if args.resize > 0 else "native"

    # --- Output file ---
    if args.out is None:
        args.out = f"results/voc_{resize_tag}.txt"
    os.makedirs(os.path.dirname(args.out) if os.path.dirname(args.out) else ".",
                exist_ok=True)

    log_lines = []

    def log(msg=""):
        print(msg)
        log_lines.append(msg)

    # --- Environment info ---
    log(get_env_info())
    log()

    # --- Dataset ---
    ds = VOCDetection(root=args.root, year="2007", image_set="test",
                      download=False)

    idxs = list(range(len(ds)))
    random.shuffle(idxs)
    if args.n > 0:
        idxs = idxs[:args.n]

    log(f"Dataset: VOC2007 test, N={len(idxs)}, seed={args.seed}")
    log(f"Device: {device}, IoU: {args.iou}")
    log(f"AP: ap_score_thr={args.ap_score_thr}  "
        f"(full ranked detections above this score)")
    log(f"P/R/F1: op_score_thr={args.op_score_thr}  (fixed operating point)")
    log(f"Resize: {resize_tag}, max_det: {args.max_det}")
    log(f"VOC protocol: difficult objects excluded from eval, "
        f"1-indexed coords corrected, bbox clipped")
    log()

    # --- Models + weights ---
    # Checkpoint filename convention (must match train_voc.py)
    # Support both mnv3/mbv3 spelling for Faster R-CNN
    CKPT_FILENAMES = {
        "ssdlite320_mbv3": ["ssdlite320_voc.pth"],
        "fasterrcnn_mbv3_fpn": ["fasterrcnn_mnv3_fpn_voc.pth", "fasterrcnn_mbv3_fpn_voc.pth"],
    }

    if args.ckpt:
        # ---- VOC-trained checkpoints (NO COCO weights) ----
        if not os.path.isdir(args.ckpt):
            print(f"ERROR: checkpoint directory not found: {args.ckpt}")
            return

        from torchvision.models import MobileNet_V3_Large_Weights
        bb_w = MobileNet_V3_Large_Weights.IMAGENET1K_V2
        identity_map = {i: i for i in range(1, 21)}
        mode = "voc_finetuned_voc"

        log(f"Loading VOC-trained checkpoints from {args.ckpt}")
        log(f"  Backbone: MobileNet_V3_Large (ImageNet only, NO COCO weights)")

        model_builders = [
            ("ssdlite320_mbv3",
             lambda: torchvision.models.detection
             .ssdlite320_mobilenet_v3_large(
                 weights=None, weights_backbone=bb_w, num_classes=21)),
            ("fasterrcnn_mbv3_fpn",
             lambda: torchvision.models.detection
             .fasterrcnn_mobilenet_v3_large_fpn(
                 weights=None, weights_backbone=bb_w, num_classes=21)),
        ]

        models = []
        for mname, build_fn in model_builders:
            candidates = CKPT_FILENAMES[mname] if isinstance(CKPT_FILENAMES[mname], list) else [CKPT_FILENAMES[mname]]
            ckpt_path = None
            for cand in candidates:
                p = os.path.join(args.ckpt, cand)
                if os.path.exists(p):
                    ckpt_path = p
                    break
            if ckpt_path is None:
                log(f"  WARNING: none of {candidates} found in {args.ckpt}, skipping {mname}")
                continue
            m = build_fn()
            obj = torch.load(ckpt_path, map_location=device)
            if isinstance(obj, dict) and "model_state_dict" in obj:
                state_dict = obj["model_state_dict"]
                epoch = obj.get("epoch", None)
                num_classes = obj.get("num_classes", None)
            else:
                state_dict = obj
                epoch = None
                num_classes = None
            if num_classes is not None and num_classes != 21:
                log(f"  WARNING: ckpt num_classes={num_classes} != 21 (VOC); metrics may be wrong")
            # Verify checkpoint keys (roi_heads, box_predictor for Faster R-CNN)
            ckpt_keys = set(state_dict.keys())
            if mname == "fasterrcnn_mbv3_fpn":
                roi_keys = [k for k in sorted(ckpt_keys) if "roi_heads" in k]
                box_pred_keys = [k for k in sorted(ckpt_keys) if "box_predictor" in k]
                if roi_keys:
                    log(f"  Checkpoint roi_heads keys (first 5): {roi_keys[:5]}")
                else:
                    log(f"  WARNING: no roi_heads keys in checkpoint (Faster R-CNN head may be missing)")
                if box_pred_keys:
                    log(f"  Checkpoint box_predictor keys (first 3): {box_pred_keys[:3]}")
                else:
                    log(f"  WARNING: no box_predictor keys in checkpoint")
            m.load_state_dict(state_dict, strict=True)
            m.to(device)
            # Faster R-CNN: use all detections in eval; our ap_score_thr/op_score_thr do the filtering
            if hasattr(m, "roi_heads") and getattr(m.roi_heads, "score_thresh", None) is not None:
                m.roi_heads.score_thresh = 0.0
                m.roi_heads.detections_per_img = args.max_det
                log(f"  Set roi_heads.score_thresh=0, detections_per_img={args.max_det} for eval")
            models.append((mname, m, identity_map))
            log(f"  Loaded {mname} (epoch {epoch if epoch is not None else '?'})")

        if not models:
            print("ERROR: no checkpoints found, nothing to evaluate.")
            return
        log()

    else:
        # ---- COCO-pretrained (zero-shot cross-dataset transfer) ----
        mode = "zero_shot_voc"
        ssd_w = torchvision.models.detection \
            .SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        fr_w = torchvision.models.detection \
            .FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT

        log("Building label maps (COCO → VOC)...")
        label_map_ssd = build_coco_to_voc_label_map(ssd_w)
        label_map_frcnn = build_coco_to_voc_label_map(fr_w)
        log(f"  SSD:   {len(label_map_ssd)}/20 VOC classes mapped")
        log(f"  FRCNN: {len(label_map_frcnn)}/20 VOC classes mapped")
        log()

        models = [
            ("ssdlite320_mbv3",
             torchvision.models.detection.ssdlite320_mobilenet_v3_large(
                 weights=ssd_w).to(device),
             label_map_ssd),
            ("fasterrcnn_mbv3_fpn",
             torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
                 weights=fr_w).to(device),
             label_map_frcnn),
        ]

    for name, model, label_map in models:
        model.eval()

        # Ensure both models use the same score floor and max detections
        if hasattr(model, "roi_heads"):
            model.roi_heads.score_thresh = 0.0
            model.roi_heads.detections_per_img = args.max_det

        # Accumulators: per-class list of (score, is_tp) across all images
        per_class_dets: dict = {c: [] for c in range(1, 21)}
        per_class_total_gt: dict = {c: 0 for c in range(1, 21)}

        # Optional per-image predictions
        all_predictions: list = [] if args.save_preds else None

        t0 = time.time()
        for k, idx in enumerate(idxs, 1):
            img, target = ds[idx]
            gt_boxes, gt_labels, gt_difficult = parse_voc_target(target)

            # Count non-difficult GT per class
            for lab, diff in zip(gt_labels, gt_difficult):
                if not diff:
                    per_class_total_gt[lab] += 1

            orig_w, orig_h = img.size

            # Optional external resize (aspect-ratio preserving)
            if args.resize > 0:
                img = ImageOps.contain(img, (args.resize, args.resize))
                new_w, new_h = img.size
                gt_boxes = resize_boxes(gt_boxes, (orig_w, orig_h),
                                        (new_w, new_h))

            img_tensor = F.to_tensor(img).to(device)

            with torch.no_grad():
                if device == "mps":
                    torch.mps.synchronize()
                pred = model([img_tensor])[0]
                if device == "mps":
                    torch.mps.synchronize()

            det_boxes, det_labels, det_scores = remap_predictions_to_voc(
                pred, label_map)

            # ---- Debug: inference stats for first N images ----
            if args.debug > 0 and k <= args.debug:
                assert "boxes" in pred and "labels" in pred and "scores" in pred, "pred must have boxes, labels, scores"
                if k == 1:
                    log(f"  [DEBUG {name}] input: shape={img_tensor.shape} dtype={img_tensor.dtype} "
                        f"value_range=[{img_tensor.min().item():.3f}, {img_tensor.max().item():.3f}]")
                raw_boxes = pred["boxes"].detach().cpu()
                raw_scores = pred["scores"].detach().cpu().tolist()
                raw_labels = pred["labels"].detach().cpu().tolist()
                n_raw = len(raw_scores)
                log(f"  [DEBUG {name}] image {k} idx={idx}: raw preds={n_raw}")
                if n_raw > 0:
                    log(f"    scores: min={min(raw_scores):.4f} max={max(raw_scores):.4f} "
                        f"top5={sorted(raw_scores, reverse=True)[:5]}")
                    log(f"    labels unique: {sorted(set(raw_labels))}")
                    log(f"    after remap: boxes={len(det_boxes)} labels={sorted(set(det_labels)) if det_labels else []}")
                    for i, (b, l, s) in enumerate(zip(det_boxes[:5], det_labels[:5], det_scores[:5])):
                        log(f"    box[{i}] {b} label={l} score={s:.4f}")
                else:
                    log(f"    WARNING: model returned 0 detections (check roi_heads.score_thresh)")
                if n_raw > 0 and any(s != s for s in raw_scores):
                    log(f"    WARNING: NaN in scores")

            # ---- Max-IoU sanity check for first 2-5 images ----
            if args.debug > 0 and k <= min(5, args.debug) and len(det_boxes) > 0:
                for line in sanity_check_max_iou(
                    gt_boxes, gt_labels, gt_difficult,
                    det_boxes, det_labels, det_scores,
                    score_thr_after=args.op_score_thr,
                    top_k_pred=5,
                    class_names=VOC_CLASSES,
                ):
                    log(f"  [DEBUG {name}] {line}")

            # ---- Filter by ap_score_thr (default 0.0 = keep all) ----
            # AP uses full ranked detections; this threshold is a floor.
            filtered = [
                (b, l, s)
                for b, l, s in zip(det_boxes, det_labels, det_scores)
                if s >= args.ap_score_thr
            ]
            filtered.sort(key=lambda x: x[2], reverse=True)
            filtered = filtered[:args.ap_max_det]

            # Save predictions if requested
            if all_predictions is not None:
                all_predictions.append({
                    "image_idx": idx,
                    "boxes": [list(b) for b, _, _ in filtered],
                    "labels": [l for _, l, _ in filtered],
                    "scores": [s for _, _, s in filtered],
                })

            # Group GT by class
            gt_by_class: dict = defaultdict(list)
            gt_diff_by_class: dict = defaultdict(list)
            for b, l, d in zip(gt_boxes, gt_labels, gt_difficult):
                gt_by_class[l].append(b)
                gt_diff_by_class[l].append(d)

            # Group detections by class
            det_by_class: dict = defaultdict(list)
            score_by_class: dict = defaultdict(list)
            for b, l, s in filtered:
                det_by_class[l].append(b)
                score_by_class[l].append(s)

            # Per-class matching within this image
            for c in range(1, 21):
                gtb = gt_by_class.get(c, [])
                gtd = gt_diff_by_class.get(c, [])
                db = det_by_class.get(c, [])
                dscores = score_by_class.get(c, [])
                if len(gtb) == 0 and len(db) == 0:
                    continue

                det_sc, det_tp, _ = match_detections_to_gt(
                    db, dscores, gtb, gtd, args.iou)

                for s_val, tp_flag in zip(det_sc, det_tp):
                    per_class_dets[c].append((s_val, tp_flag))

            if k % 200 == 0 or k == len(idxs):
                elapsed = time.time() - t0
                eta = elapsed / k * (len(idxs) - k)
                print(f"  [{name}] {k}/{len(idxs)}  "
                      f"elapsed={elapsed:.0f}s  ETA={eta:.0f}s")

        # ---- Sanity checks ----
        total_dets = sum(len(per_class_dets[c]) for c in range(1, 21))
        total_gt = sum(per_class_total_gt[c] for c in range(1, 21))
        if total_dets == 0 and total_gt > 0:
            log(f"  [SANITY] WARNING: {name} produced 0 detections on {len(idxs)} images with {total_gt} GT boxes. Check roi_heads.score_thresh / checkpoint.")
        if total_dets > 0:
            all_scores = [s for c in range(1, 21) for s, _ in per_class_dets[c]]
            if any(s != s for s in all_scores):
                log(f"  [SANITY] WARNING: NaN in detection scores for {name}")
        assert total_gt >= 0, "per_class_total_gt sanity"

        # ==============================================================
        #  Compute & print metrics
        # ==============================================================
        elapsed_min = (time.time() - t0) / 60.0

        log("")
        log("=" * 78)
        log(f"MODEL: {name}")
        log(f"  device={device}  N={len(idxs)}  IoU={args.iou}  "
            f"resize={resize_tag}")
        log(f"  AP: ap_score_thr={args.ap_score_thr} "
            f"(full ranked detections; VOC07 11pt)")
        log(f"  P/R/F1: op_score_thr={args.op_score_thr} "
            f"(fixed operating point)")
        log(f"  difficult: excluded (standard VOC protocol)")
        log("=" * 78)

        # --- Per-class AP ---
        ap_dict: dict = {}
        log("")
        log("--- Per-class AP (VOC07 11-point interpolation) ---")
        log(f"  {'Class':14s}  {'AP':>7s}  {'GT':>5s}")
        log("  " + "-" * 30)

        for c in range(1, 21):
            scores_c = [s for s, _ in per_class_dets[c]]
            is_tp_c = [tp for _, tp in per_class_dets[c]]
            total_gt = per_class_total_gt[c]

            _, _, ap = compute_pr_ap_for_class(scores_c, is_tp_c, total_gt)
            ap_dict[c] = ap

            cls_name = VOC_CLASSES[c - 1]
            log(f"  {cls_name:14s}  {ap:7.4f}  {total_gt:5d}")

        present_classes = [c for c in range(1, 21) if per_class_total_gt[c] > 0]
        if present_classes:
            mAP = sum(ap_dict[c] for c in present_classes) / len(present_classes)
        else:
            mAP = 0.0
        log("  " + "-" * 30)
        log(f" mAP@{args.iou} (VOC07 11pt): {mAP:.4f} "
            f"(classes with GT>0: {len(present_classes)}/20)")
        log("")

        # --- Per-class P/R/F1 at operating point ---
        prf1_dict: dict = {}
        log(f"--- P/R/F1 at op_score_thr={args.op_score_thr} ---")
        log(f"  {'Class':14s}  {'P':>7s}  {'R':>7s}  {'F1':>7s}  "
            f"{'TP':>5s}  {'FP':>5s}  {'FN':>5s}  {'GT':>5s}")
        log("  " + "-" * 62)

        for c in range(1, 21):
            scores_c = [s for s, _ in per_class_dets[c]]
            is_tp_c = [tp for _, tp in per_class_dets[c]]
            total_gt = per_class_total_gt[c]

            prf1 = compute_prf1_at_threshold(
                scores_c, is_tp_c, total_gt, args.op_score_thr)
            prf1_dict[c] = prf1

            cls_name = VOC_CLASSES[c - 1]
            log(f"  {cls_name:14s}  {prf1['precision']:7.4f}  "
                f"{prf1['recall']:7.4f}  {prf1['f1']:7.4f}  "
                f"{prf1['tp']:5d}  {prf1['fp']:5d}  {prf1['fn']:5d}  "
                f"{total_gt:5d}")

        log("  " + "-" * 62)

        # --- Aggregate P/R/F1 ---
        agg = compute_aggregate_prf1(
            prf1_dict, per_class_total_gt, list(range(1, 21)))

        if args.avg in ("macro", "both"):
            m = agg["macro"]
            log(f"  Macro ({m['n_classes']} classes with GT):  "
                f"P={m['precision']:.4f}  R={m['recall']:.4f}  "
                f"F1={m['f1']:.4f}")
        if args.avg in ("micro", "both"):
            m = agg["micro"]
            log(f"  Micro:  P={m['precision']:.4f}  R={m['recall']:.4f}  "
                f"F1={m['f1']:.4f}  "
                f"(TP={m['tp']}  FP={m['fp']}  FN={m['fn']})")

        log(f"\nDone in {elapsed_min:.1f} min")
        log("")

        # --- Save structured artifacts ---
        run_dir = make_run_dir(base="runs", mode=mode, model=name)

        metrics_payload = {
            "mAP": round(mAP, 6),
            "present_classes_count": len(present_classes),
            "iou_thr": args.iou,
            "ap_score_thr": args.ap_score_thr,
            "op_score_thr": args.op_score_thr,
            "per_class_ap": {
                VOC_CLASSES[c - 1]: round(ap_dict[c], 6)
                for c in range(1, 21)
            },
            "per_class_prf1": {
                VOC_CLASSES[c - 1]: {
                    k: (round(v, 6) if isinstance(v, float) else v)
                    for k, v in prf1_dict[c].items()
                }
                for c in range(1, 21)
            },
            "aggregate_prf1": {
                avg_type: {
                    k: (round(v, 6) if isinstance(v, float) else v)
                    for k, v in vals.items()
                }
                for avg_type, vals in agg.items()
            },
        }

        config_payload = {
            "script": "evaluate_voc_subset.py",
            "mode": mode,
            "model": name,
            "ckpt": args.ckpt,
            "dataset": "VOC2007_test",
            "n_images": len(idxs),
            "seed": args.seed,
            "device": device,
            "iou_thr": args.iou,
            "ap_score_thr": args.ap_score_thr,
            "op_score_thr": args.op_score_thr,
            "max_det": args.max_det,
            "ap_max_det": args.ap_max_det,
            "resize": args.resize,
            "avg": args.avg,
        }

        save_run_artifacts(
            run_dir, metrics_payload, config_payload,
            predictions=all_predictions,
        )
        log(f"Artifacts saved to {run_dir}/")

    # --- Save text results ---
    with open(args.out, "w") as f:
        f.write("\n".join(log_lines) + "\n")
    print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
