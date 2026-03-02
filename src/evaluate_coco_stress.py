"""
COCO val2017 evaluation: evaluate both detectors on a random N-image
subset of COCO val2017, mapped to the 20 VOC classes.

Two modes depending on ``--ckpt``:
  - **Without --ckpt** (default): COCO-pretrained weights (in-distribution
    sanity check).
  - **With --ckpt <dir>**: VOC-trained checkpoints.  This is a
    **COCO stress-test without overlap with any training** — the models
    were trained on VOC only and have never seen COCO data.

Metrics
-------
- **mAP@IoU (VOC07 11pt)**: AP uses full ranked detections (ap_score_thr
  controls the minimum score; default 0.0 = all detections).
- **P / R / F1 at op_score_thr**: computed at a *fixed* operating point.
  Both macro and micro averages are reported.

Protocol:
  - iscrowd annotations are filtered (standard COCO protocol).
  - No 'difficult' concept — gt_difficult is always None.
  - Full reproducibility (torch + random seeds).

Usage:
    python evaluate_coco_stress.py --coco_root data/coco --n 1000 --seed 42
    python evaluate_coco_stress.py --coco_root data/coco --ckpt checkpoints/voc
"""

import argparse
import json
import os
import random
import time
from collections import defaultdict
from typing import Dict, List, Tuple

import torch
import torchvision
from PIL import Image
from torchvision.transforms import functional as F

from .utils_refactor import (
    VOC_CLASSES,
    VOC_TO_COCO_NAME,
    set_seeds,
    get_env_info,
    get_env_dict,
    match_detections_to_gt,
    compute_pr_ap_for_class,
    compute_prf1_at_threshold,
    compute_aggregate_prf1,
    build_coco_to_voc_label_map,
    remap_predictions_to_voc,
    make_run_dir,
    save_run_artifacts,
)

# ---- COCO category_id → VOC label mapping ----

# COCO category_id → COCO name (only the 20 that overlap with VOC)
# These are the OFFICIAL COCO category IDs (not contiguous).
COCO_VOC_OVERLAP: Dict[int, str] = {
    5:  "airplane",       # VOC: aeroplane
    2:  "bicycle",
    16: "bird",
    9:  "boat",
    44: "bottle",
    6:  "bus",
    3:  "car",
    17: "cat",
    62: "chair",
    21: "cow",
    67: "dining table",   # VOC: diningtable
    18: "dog",
    19: "horse",
    4:  "motorcycle",     # VOC: motorbike
    1:  "person",
    64: "potted plant",   # VOC: pottedplant
    20: "sheep",
    63: "couch",          # VOC: sofa
    7:  "train",
    72: "tv",             # VOC: tvmonitor
}

# Build COCO name → VOC label (1..20)
COCO_NAME_TO_VOC_LABEL: Dict[str, int] = {}
for _i, _voc_name in enumerate(VOC_CLASSES):
    _coco_name = VOC_TO_COCO_NAME.get(_voc_name, _voc_name)
    COCO_NAME_TO_VOC_LABEL[_coco_name] = _i + 1

# COCO category_id → VOC label
COCO_CATID_TO_VOC_LABEL: Dict[int, int] = {}
for _cat_id, _coco_name in COCO_VOC_OVERLAP.items():
    COCO_CATID_TO_VOC_LABEL[_cat_id] = COCO_NAME_TO_VOC_LABEL[_coco_name]


# ---- COCO ground-truth loader ----

def load_coco_gt(
    ann_file: str,
    image_ids: List[int],
) -> Dict[int, Tuple[List[List[float]], List[int]]]:
    """
    Load COCO annotations for selected image_ids.

    Filters:
      - Only VOC-overlapping categories
      - Skips iscrowd annotations (standard COCO protocol)
      - Skips degenerate boxes (w <= 0 or h <= 0)

    Returns:
        dict: img_id → (boxes, labels)
            boxes: list of [xmin, ymin, xmax, ymax]
            labels: list of int (1..20, VOC label space)
    """
    with open(ann_file) as f:
        coco = json.load(f)

    id_set = set(image_ids)
    gt: Dict[int, Tuple[List[List[float]], List[int]]] = defaultdict(
        lambda: ([], [])
    )

    skipped_crowd = 0
    for ann in coco["annotations"]:
        if ann["image_id"] not in id_set:
            continue

        # Skip crowd annotations (standard COCO evaluation protocol)
        if ann.get("iscrowd", 0):
            skipped_crowd += 1
            continue

        cat_id = ann["category_id"]
        if cat_id not in COCO_CATID_TO_VOC_LABEL:
            continue

        x, y, w, h = ann["bbox"]   # COCO format: [x, y, width, height]
        if w <= 0 or h <= 0:
            continue

        box = [x, y, x + w, y + h]
        voc_label = COCO_CATID_TO_VOC_LABEL[cat_id]
        boxes, labels = gt[ann["image_id"]]
        boxes.append(box)
        labels.append(voc_label)

    print(f"  Skipped {skipped_crowd} iscrowd annotations")
    return dict(gt)


def main():
    parser = argparse.ArgumentParser(
        description="COCO val2017 evaluation (N images, VOC-class subset)"
    )
    parser.add_argument("--coco_root", type=str, default="data/coco",
                        help="path to COCO root (val2017/ + annotations/)")
    parser.add_argument("--n", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="mps",
                        choices=["mps", "cpu"])
    parser.add_argument("--iou", type=float, default=0.5)
    parser.add_argument("--ap_score_thr", type=float, default=0.0,
                        help="min score for AP computation (default 0.0 = all)")
    parser.add_argument("--op_score_thr", type=float, default=0.3,
                        help="fixed score threshold for P/R/F1")
    parser.add_argument("--max_det", type=int, default=200)
    parser.add_argument("--ap_max_det", type=int, default=100000,
                        help="Max detections per image for AP computation (default: very large)")
    parser.add_argument("--avg", type=str, default="both",
                        choices=["macro", "micro", "both"],
                        help="P/R/F1 averaging mode")
    parser.add_argument("--save_preds", action="store_true",
                        help="save per-image predictions to predictions.jsonl")
    parser.add_argument("--ckpt", type=str, default=None,
                        help="directory with VOC-trained checkpoints "
                             "(omit to use COCO-pretrained weights)")
    parser.add_argument("--out", type=str, default="results/coco_stress.txt")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    lines: list = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    # --- Device ---
    if args.device == "mps" and not torch.backends.mps.is_available():
        log("MPS not available, falling back to CPU.")
        device = "cpu"
    else:
        device = args.device

    # --- Reproducibility ---
    set_seeds(args.seed)

    # --- Environment ---
    log(get_env_info())
    log()

    # ---- Load COCO annotations ----
    ann_file = os.path.join(args.coco_root, "annotations",
                            "instances_val2017.json")
    if not os.path.exists(ann_file):
        print(f"ERROR: annotation file not found: {ann_file}")
        print("Please download COCO val2017 annotations first. See docstring.")
        return

    log(f"Loading COCO annotations from {ann_file} ...")
    with open(ann_file) as f:
        coco_meta = json.load(f)

    all_image_ids = [img["id"] for img in coco_meta["images"]]
    id_to_filename = {img["id"]: img["file_name"]
                      for img in coco_meta["images"]}

    # Sample N images with fixed seed
    random.shuffle(all_image_ids)
    selected_ids = all_image_ids[:args.n]
    selected_ids.sort()  # deterministic order

    log(f"Selected {len(selected_ids)} images (seed={args.seed})")
    log(f"Device: {device}, IoU: {args.iou}")
    log(f"AP: ap_score_thr={args.ap_score_thr}  "
        f"(full ranked detections above this score)")
    log(f"P/R/F1: op_score_thr={args.op_score_thr}  (fixed operating point)")

    if args.ckpt:
        log(f"NOTE: COCO stress-test without overlap with any training")
        log(f"      (models trained on VOC only; ckpt={args.ckpt})")
    else:
        log(f"NOTE: This is an IN-DISTRIBUTION evaluation "
            f"(models trained on COCO train2017).")
    log(f"      iscrowd annotations excluded (standard COCO protocol).")
    log()

    # Load GT for selected images
    gt_data = load_coco_gt(ann_file, selected_ids)
    total_gt_objects = sum(len(v[0]) for v in gt_data.values())
    images_with_gt = sum(1 for v in gt_data.values() if len(v[0]) > 0)
    log(f"GT: {total_gt_objects} VOC-class objects in "
        f"{images_with_gt}/{len(selected_ids)} images")
    log()

    # ---- Models ----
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
        mode = "domain_shift"

        log(f"Loading VOC-trained checkpoints from {args.ckpt}")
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
            # (опционально) проверка num_classes
            # print("ckpt num_classes:", num_classes)
            m.load_state_dict(state_dict, strict=True)
            m.to(device)
            models.append((mname, m, identity_map))
            log(f"  Loaded {mname} (epoch {epoch if epoch is not None else '?'})")

        if not models:
            print("ERROR: no checkpoints found, nothing to evaluate.")
            return
        log()

    else:
        # ---- COCO-pretrained (in-distribution sanity check) ----
        mode = "coco_sanity"
        ssd_w = torchvision.models.detection \
            .SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        fr_w = torchvision.models.detection \
            .FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT

        label_map_ssd = build_coco_to_voc_label_map(ssd_w)
        label_map_frcnn = build_coco_to_voc_label_map(fr_w)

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

    img_dir = os.path.join(args.coco_root, "val2017")

    for name, model, label_map in models:
        model.eval()

        # Ensure both models use the same score floor and max detections
        if hasattr(model, "roi_heads"):
            model.roi_heads.score_thresh = 0.0
            model.roi_heads.detections_per_img = args.max_det

        per_class_dets: dict = {c: [] for c in range(1, 21)}
        per_class_gt: dict = {c: 0 for c in range(1, 21)}

        all_predictions: list = [] if args.save_preds else None

        t0 = time.time()
        for k, img_id in enumerate(selected_ids, 1):
            fname = id_to_filename[img_id]
            img_path = os.path.join(img_dir, fname)
            if not os.path.exists(img_path):
                continue

            img = Image.open(img_path).convert("RGB")
            img_tensor = F.to_tensor(img).to(device)

            # GT (no difficult concept in COCO — iscrowd already filtered)
            gt_boxes, gt_labels = gt_data.get(img_id, ([], []))
            for lab in gt_labels:
                per_class_gt[lab] += 1

            # Predict
            with torch.no_grad():
                if device == "mps":
                    torch.mps.synchronize()
                pred = model([img_tensor])[0]
                if device == "mps":
                    torch.mps.synchronize()

            det_boxes, det_labels, det_scores = remap_predictions_to_voc(
                pred, label_map)

            # ---- Filter by ap_score_thr (default 0.0 = keep all) ----
            # AP uses full ranked detections; op_score_thr NOT applied here.
            filtered = [
                (b, l, s)
                for b, l, s in zip(det_boxes, det_labels, det_scores)
                if s >= args.ap_score_thr
            ]
            filtered.sort(key=lambda x: x[2], reverse=True)
            filtered = filtered[:args.ap_max_det]

            if all_predictions is not None:
                all_predictions.append({
                    "image_id": img_id,
                    "boxes": [list(b) for b, _, _ in filtered],
                    "labels": [l for _, l, _ in filtered],
                    "scores": [s for _, _, s in filtered],
                })

            gt_by_class: dict = defaultdict(list)
            for b, l in zip(gt_boxes, gt_labels):
                gt_by_class[l].append(b)

            det_by_class: dict = defaultdict(list)
            score_by_class: dict = defaultdict(list)
            for b, l, s in filtered:
                det_by_class[l].append(b)
                score_by_class[l].append(s)

            for c in range(1, 21):
                gtb = gt_by_class.get(c, [])
                db = det_by_class.get(c, [])
                dsc = score_by_class.get(c, [])
                if not gtb and not db:
                    continue
                det_sc, det_tp, _ = match_detections_to_gt(
                    db, dsc, gtb, None, args.iou)
                for s, tp in zip(det_sc, det_tp):
                    per_class_dets[c].append((s, tp))

            if k % 100 == 0 or k == len(selected_ids):
                el = time.time() - t0
                eta = el / k * (len(selected_ids) - k)
                print(f"  [{name}] {k}/{len(selected_ids)}  "
                      f"elapsed={el:.0f}s  ETA={eta:.0f}s")

        elapsed_min = (time.time() - t0) / 60

        # ==============================================================
        #  Compute & print metrics
        # ==============================================================
        if args.ckpt:
            eval_desc = "COCO stress-test without overlap with any training"
        else:
            eval_desc = "COCO val2017, in-distribution eval"

        log("")
        log("=" * 78)
        log(f"MODEL: {name}  ({eval_desc})")
        log(f"  device={device}  N={len(selected_ids)}  IoU={args.iou}")
        log(f"  AP: ap_score_thr={args.ap_score_thr} "
            f"(full ranked detections; VOC07 11pt)")
        log(f"  P/R/F1: op_score_thr={args.op_score_thr} "
            f"(fixed operating point)")
        log(f"  iscrowd: excluded")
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
            total = per_class_gt[c]

            _, _, ap = compute_pr_ap_for_class(scores_c, is_tp_c, total)
            ap_dict[c] = ap

            cls_name = VOC_CLASSES[c - 1]
            log(f"  {cls_name:14s}  {ap:7.4f}  {total:5d}")

        present_classes = [c for c in range(1, 21) if per_class_gt[c] > 0]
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
            total = per_class_gt[c]

            prf1 = compute_prf1_at_threshold(
                scores_c, is_tp_c, total, args.op_score_thr)
            prf1_dict[c] = prf1

            cls_name = VOC_CLASSES[c - 1]
            log(f"  {cls_name:14s}  {prf1['precision']:7.4f}  "
                f"{prf1['recall']:7.4f}  {prf1['f1']:7.4f}  "
                f"{prf1['tp']:5d}  {prf1['fp']:5d}  {prf1['fn']:5d}  "
                f"{total:5d}")

        log("  " + "-" * 62)

        agg = compute_aggregate_prf1(
            prf1_dict, per_class_gt, list(range(1, 21)))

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
            "script": "evaluate_coco_stress.py",
            "mode": mode,
            "model": name,
            "ckpt": args.ckpt,
            "dataset": "COCO_val2017",
            "n_images": len(selected_ids),
            "seed": args.seed,
            "device": device,
            "iou_thr": args.iou,
            "ap_score_thr": args.ap_score_thr,
            "op_score_thr": args.op_score_thr,
            "max_det": args.max_det,
            "ap_max_det": args.ap_max_det,
            "avg": args.avg,
        }

        save_run_artifacts(
            run_dir, metrics_payload, config_payload,
            predictions=all_predictions,
        )
        log(f"Artifacts saved to {run_dir}/")

    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
