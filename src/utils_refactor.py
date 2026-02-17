"""
Shared utilities for 2D Object Detection evaluation (refactored).

Key design principles
---------------------
- **AP uses full ranked detections** (ap_score_thr default 0.0);
  it does NOT depend on the operating-point score threshold.
- **Operating-point P/R/F1** uses a fixed ``op_score_thr`` and is reported
  separately from AP.  Default mode is a fixed threshold (no "best-F1 on test").
- Both **macro** and **micro** averaging are supported for P/R/F1.
- VOC2007 11-point interpolated AP is used and labelled explicitly.

This module replaces the compiled ``utils.cpython-*.pyc`` and the
previous ``utils.py`` for all metric-critical code paths.
"""

from __future__ import annotations

import json
import os
import platform
import random
from collections import defaultdict
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torchvision

# ============================================================
#  VOC class definitions
# ============================================================

VOC_CLASSES: List[str] = [
    "aeroplane", "bicycle", "bird", "boat", "bottle",
    "bus", "car", "cat", "chair", "cow",
    "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

# VOC name → COCO name (the 6 naming differences)
VOC_TO_COCO_NAME: Dict[str, str] = {
    "aeroplane":   "airplane",
    "diningtable": "dining table",
    "motorbike":   "motorcycle",
    "pottedplant": "potted plant",
    "sofa":        "couch",
    "tvmonitor":   "tv",
}


# ============================================================
#  Geometry helpers
# ============================================================

def box_iou(box_a: List[float], box_b: List[float]) -> float:
    """Compute IoU between two boxes ``[xmin, ymin, xmax, ymax]``."""
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b

    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter = inter_w * inter_h

    area_a = max(0.0, xa2 - xa1) * max(0.0, ya2 - ya1)
    area_b = max(0.0, xb2 - xb1) * max(0.0, yb2 - yb1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def resize_boxes(
    boxes: List[List[float]],
    orig_size: Tuple[int, int],
    new_size: Tuple[int, int],
) -> List[List[float]]:
    """Rescale boxes from *orig_size* ``(W, H)`` to *new_size* ``(W, H)``."""
    ow, oh = orig_size
    nw, nh = new_size
    sx = nw / ow
    sy = nh / oh
    return [[x1 * sx, y1 * sy, x2 * sx, y2 * sy]
            for x1, y1, x2, y2 in boxes]


def clip_boxes(
    boxes: List[List[float]], img_w: int, img_h: int,
) -> List[List[float]]:
    """Clip boxes to image boundaries ``[0, W) × [0, H)``."""
    return [
        [max(0.0, x1), max(0.0, y1),
         min(float(img_w), x2), min(float(img_h), y2)]
        for x1, y1, x2, y2 in boxes
    ]


def sanity_check_max_iou(
    gt_boxes: List[List[float]],
    gt_labels: List[int],
    gt_difficult: List[bool],
    det_boxes: List[List[float]],
    det_labels: List[int],
    det_scores: List[float],
    score_thr_after: float = 0.0,
    top_k_pred: int = 5,
    class_names: Optional[List[str]] = None,
) -> List[str]:
    """
    Sanity check: GT counts, pred counts (before/after score thr),
    max IoU per GT with same-class preds, top-K preds with IoU to nearest GT.
    Returns list of log lines.
    """
    if class_names is None:
        class_names = VOC_CLASSES
    lines: List[str] = []
    gt_by_c: Dict[int, List[Tuple[List[float], bool]]] = defaultdict(list)
    for b, l, d in zip(gt_boxes, gt_labels, gt_difficult):
        gt_by_c[l].append((b, d))
    det_by_c: Dict[int, List[Tuple[List[float], float]]] = defaultdict(list)
    for b, l, s in zip(det_boxes, det_labels, det_scores):
        det_by_c[l].append((b, s))

    # GT count per class (non-difficult)
    lines.append("    [IoU sanity] GT per class (non-diff):")
    for c in range(1, 21):
        n_gt = sum(1 for _, d in gt_by_c.get(c, []) if not d)
        if n_gt > 0:
            lines.append(f"      class {c} ({class_names[c-1]}): {n_gt}")

    # Pred count before/after score filter
    n_before = len(det_boxes)
    det_after = [(b, l, s) for b, l, s in zip(det_boxes, det_labels, det_scores) if s >= score_thr_after]
    n_after = len(det_after)
    lines.append(f"    [IoU sanity] preds: before score filter={n_before}, after score>={score_thr_after}={n_after}")
    lines.append("    [IoU sanity] pred per class (after filter):")
    det_by_c_after: Dict[int, List[Tuple[List[float], float]]] = defaultdict(list)
    for b, l, s in det_after:
        det_by_c_after[l].append((b, s))
    for c in range(1, 21):
        n = len(det_by_c_after.get(c, []))
        if n > 0:
            lines.append(f"      class {c} ({class_names[c-1]}): {n}")

    # Max IoU for each GT (same class) with preds of that class
    lines.append("    [IoU sanity] max IoU per GT (with same-class preds):")
    for c in range(1, 21):
        gtb = [(b, d) for b, d in gt_by_c.get(c, []) if not d]
        db = [(b, s) for b, s in det_by_c.get(c, [])]
        if not gtb or not db:
            continue
        for i, (gb, _) in enumerate(gtb):
            max_iou = max(box_iou(gb, pb) for pb, _ in db)
            lines.append(f"      class {c} GT[{i}] max_iou={max_iou:.4f}")
        if len(gtb) > 3:
            lines.append(f"      ... ({len(gtb)} GT total)")

    # Top-K preds by score + IoU with nearest GT (same class)
    lines.append(f"    [IoU sanity] top-{top_k_pred} preds by score + IoU to nearest GT (same class):")
    all_det = sorted(
        list(zip(det_boxes, det_labels, det_scores)),
        key=lambda x: x[2], reverse=True
    )[:top_k_pred]
    for i, (pb, lc, sc) in enumerate(all_det):
        same_class_gt = [b for b, d in gt_by_c.get(lc, []) if not d]
        if same_class_gt:
            iou_with_best = max(box_iou(pb, gb) for gb in same_class_gt)
        else:
            iou_with_best = float("nan")
        lines.append(f"      pred[{i}] class={lc} ({class_names[lc-1]}) score={sc:.4f} box={[round(x,1) for x in pb]} IoU_nearest_GT={iou_with_best:.4f}")

    return lines


# ============================================================
#  VOC XML target parsing
# ============================================================

def parse_voc_target(
    target: dict,
) -> Tuple[List[List[float]], List[int], List[bool]]:
    """
    Parse a VOC annotation dict into boxes, labels, difficult flags.

    Fixes applied:
      - VOC XML uses 1-indexed coordinates → subtract 1 for 0-indexed.
      - Boxes clipped to image boundaries.
      - Degenerate boxes (w ≤ 0 or h ≤ 0) are skipped.

    Returns
    -------
    boxes : list of [xmin, ymin, xmax, ymax]  (0-indexed)
    labels : list of int (1..20)
    difficult : list of bool
    """
    ann = target["annotation"]
    objs = ann.get("object", [])
    if isinstance(objs, dict):
        objs = [objs]

    size = ann.get("size", {})
    img_w = int(size.get("width", 99999))
    img_h = int(size.get("height", 99999))

    boxes: List[List[float]] = []
    labels: List[int] = []
    difficult: List[bool] = []

    for obj in objs:
        name = obj["name"]
        if name not in VOC_CLASSES:
            continue

        is_difficult = int(obj.get("difficult", "0")) == 1

        bb = obj["bndbox"]
        xmin = float(bb["xmin"]) - 1.0
        ymin = float(bb["ymin"]) - 1.0
        xmax = float(bb["xmax"]) - 1.0
        ymax = float(bb["ymax"]) - 1.0

        xmin = max(0.0, xmin)
        ymin = max(0.0, ymin)
        xmax = min(float(img_w - 1), xmax)
        ymax = min(float(img_h - 1), ymax)

        if xmax <= xmin or ymax <= ymin:
            continue

        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(VOC_CLASSES.index(name) + 1)
        difficult.append(is_difficult)

    return boxes, labels, difficult


# ============================================================
#  Detection matching (greedy, one-to-one, per class per image)
# ============================================================

def match_detections_to_gt(
    pred_boxes: List[List[float]],
    pred_scores: List[float],
    gt_boxes: List[List[float]],
    gt_difficult: Optional[List[bool]],
    iou_thr: float,
) -> Tuple[List[float], List[bool], int]:
    """
    Greedy matching for **one class** within **one image**.

    Standard VOC protocol for difficult objects:
      - Difficult GT objects are NOT counted toward ``num_gt``.
      - A detection matching a difficult GT is neither TP nor FP (ignored).

    Parameters
    ----------
    pred_boxes : list of [x1, y1, x2, y2]
    pred_scores : confidence scores (aligned with pred_boxes)
    gt_boxes : ground-truth boxes for this class in this image
    gt_difficult : optional bool flag per GT box
    iou_thr : IoU threshold for a positive match

    Returns
    -------
    det_scores : scores of non-ignored detections (descending)
    det_is_tp : True/False for each non-ignored detection
    num_gt : number of non-difficult GT boxes in this image
    """
    num_gt_all = len(gt_boxes)
    if gt_difficult is None:
        gt_difficult = [False] * num_gt_all

    num_gt = sum(1 for d in gt_difficult if not d)

    if len(pred_boxes) == 0:
        return [], [], num_gt

    # Process detections highest-score first (greedy)
    order = sorted(range(len(pred_scores)),
                   key=lambda i: pred_scores[i], reverse=True)

    matched_gt = [False] * num_gt_all
    det_scores: List[float] = []
    det_is_tp: List[bool] = []

    for i in order:
        db = pred_boxes[i]
        ds = pred_scores[i]

        best_iou = 0.0
        best_j = -1
        for j, gb in enumerate(gt_boxes):
            if matched_gt[j]:
                continue
            iou = box_iou(db, gb)
            if iou > best_iou:
                best_iou = iou
                best_j = j

        if best_iou >= iou_thr and best_j >= 0:
            matched_gt[best_j] = True
            if gt_difficult[best_j]:
                # Matched a difficult GT → ignore (do not append)
                continue
            det_scores.append(ds)
            det_is_tp.append(True)
        else:
            det_scores.append(ds)
            det_is_tp.append(False)

    return det_scores, det_is_tp, num_gt


# ============================================================
#  AP computation  (VOC2007 11-point interpolation)
# ============================================================

def voc07_11pt_ap(recalls: List[float], precisions: List[float]) -> float:
    """
    VOC2007 11-point interpolated AP.

    For each of the 11 recall thresholds ``{0.0, 0.1, ..., 1.0}`` the
    interpolated precision is the maximum precision at any recall ≥ t.
    AP is the mean of these 11 values.
    """
    if not recalls or not precisions:
        return 0.0
    ap = 0.0
    for t in (i / 10.0 for i in range(11)):
        p = max(
            (p for p, r in zip(precisions, recalls) if r >= t),
            default=0.0,
        )
        ap += p / 11.0
    return ap


def compute_pr_ap_for_class(
    all_scores: List[float],
    all_is_tp: List[bool],
    num_gt: int,
) -> Tuple[List[float], List[float], float]:
    """
    Compute PR curve and VOC07 11-pt AP for **one class**.

    AP uses **full ranked detections** — no score-threshold filtering.

    Parameters
    ----------
    all_scores : concatenated detection scores across all images
    all_is_tp : aligned TP flags (True = TP, False = FP)
    num_gt : total non-difficult GT boxes for this class

    Returns
    -------
    precision_curve : cumulative precision at each rank position
    recall_curve : cumulative recall at each rank position
    ap : VOC2007 11-point interpolated AP
    """
    if num_gt == 0 or len(all_scores) == 0:
        return [], [], 0.0

    # Sort by score descending (stable sort preserves order for ties)
    order = sorted(range(len(all_scores)),
                   key=lambda i: all_scores[i], reverse=True)

    tps = 0
    fps = 0
    prec_curve: List[float] = []
    rec_curve: List[float] = []

    for idx in order:
        if all_is_tp[idx]:
            tps += 1
        else:
            fps += 1
        p = tps / (tps + fps) if (tps + fps) > 0 else 0.0
        r = tps / num_gt
        prec_curve.append(p)
        rec_curve.append(r)

    ap = voc07_11pt_ap(rec_curve, prec_curve)
    return prec_curve, rec_curve, ap


# ============================================================
#  Operating-point P / R / F1  (fixed score threshold)
# ============================================================

def compute_prf1_at_threshold(
    det_scores: List[float],
    det_is_tp: List[bool],
    num_gt: int,
    score_thr: float,
) -> Dict[str, Union[float, int]]:
    """
    Compute Precision / Recall / F1 at a **fixed** score threshold
    for one class.

    Operating-point P/R/F1 uses ``op_score_thr``; it is separate from AP.

    Parameters
    ----------
    det_scores : all detection scores (not necessarily sorted)
    det_is_tp : aligned TP flags
    num_gt : total non-difficult GT for this class
    score_thr : only detections with ``score >= score_thr`` count

    Returns
    -------
    dict with keys: precision, recall, f1, tp, fp, fn
    """
    tp = sum(1 for s, hit in zip(det_scores, det_is_tp)
             if s >= score_thr and hit)
    fp = sum(1 for s, hit in zip(det_scores, det_is_tp)
             if s >= score_thr and not hit)
    fn = max(0, num_gt - tp)

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # tp + fn == num_gt
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def compute_aggregate_prf1(
    per_class_prf1: Dict[int, Dict[str, Union[float, int]]],
    per_class_num_gt: Dict[int, int],
    class_ids: Optional[List[int]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Compute **macro** and **micro** averaged P / R / F1.

    Parameters
    ----------
    per_class_prf1 : ``{class_id: {precision, recall, f1, tp, fp, fn}}``
    per_class_num_gt : ``{class_id: num_gt}``
    class_ids : classes to consider (default: keys of per_class_prf1)

    Returns
    -------
    dict with ``"macro"`` and ``"micro"`` sub-dicts.

    Macro averages over classes with GT > 0 (classes without ground
    truth are skipped; the count of included classes is reported as
    ``n_classes``).

    Micro aggregates TP / FP / FN across all classes, then computes
    P / R / F1 from the totals.
    """
    if class_ids is None:
        class_ids = sorted(per_class_prf1.keys())

    # --- Macro (skip classes with no GT) ---
    classes_with_gt = [c for c in class_ids
                       if per_class_num_gt.get(c, 0) > 0]
    if classes_with_gt:
        macro_p = (sum(per_class_prf1[c]["precision"] for c in classes_with_gt)
                   / len(classes_with_gt))
        macro_r = (sum(per_class_prf1[c]["recall"] for c in classes_with_gt)
                   / len(classes_with_gt))
        macro_f1 = (sum(per_class_prf1[c]["f1"] for c in classes_with_gt)
                    / len(classes_with_gt))
    else:
        macro_p = macro_r = macro_f1 = 0.0

    # --- Micro ---
    total_tp = sum(per_class_prf1[c]["tp"] for c in class_ids)
    total_fp = sum(per_class_prf1[c]["fp"] for c in class_ids)
    total_fn = sum(per_class_prf1[c]["fn"] for c in class_ids)

    micro_p = (total_tp / (total_tp + total_fp)
               if (total_tp + total_fp) > 0 else 0.0)
    micro_r = (total_tp / (total_tp + total_fn)
               if (total_tp + total_fn) > 0 else 0.0)
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)
                if (micro_p + micro_r) > 0 else 0.0)

    return {
        "macro": {
            "precision": macro_p,
            "recall": macro_r,
            "f1": macro_f1,
            "n_classes": len(classes_with_gt),
        },
        "micro": {
            "precision": micro_p,
            "recall": micro_r,
            "f1": micro_f1,
            "tp": total_tp,
            "fp": total_fp,
            "fn": total_fn,
        },
    }


# ============================================================
#  COCO ↔ VOC label mapping helpers
# ============================================================

def build_coco_to_voc_label_map(weights) -> Dict[int, int]:
    """
    Build mapping: model-output label (int) → VOC label (1..20).

    Uses ``weights.meta["categories"]`` names for robust matching
    (handles COCO↔VOC naming differences automatically).
    """
    coco_categories = weights.meta.get("categories", None)
    if coco_categories is None:
        raise RuntimeError("Cannot find 'categories' in weights.meta")

    coco_name_to_label = {name: i for i, name in enumerate(coco_categories)}

    model_label_to_voc_label: Dict[int, int] = {}
    for voc_idx, voc_name in enumerate(VOC_CLASSES):
        coco_name = VOC_TO_COCO_NAME.get(voc_name, voc_name)
        if coco_name in coco_name_to_label:
            model_label = coco_name_to_label[coco_name]
            model_label_to_voc_label[model_label] = voc_idx + 1

    return model_label_to_voc_label


def remap_predictions_to_voc(
    pred: dict,
    label_map: Dict[int, int],
) -> Tuple[List[List[float]], List[int], List[float]]:
    """Filter and remap model predictions to VOC label space (1..20)."""
    boxes = pred["boxes"].detach().cpu().tolist()
    labels = pred["labels"].detach().cpu().tolist()
    scores = pred["scores"].detach().cpu().tolist()

    voc_boxes: List[List[float]] = []
    voc_labels: List[int] = []
    voc_scores: List[float] = []

    for b, l, s in zip(boxes, labels, scores):
        if l in label_map:
            voc_boxes.append(b)
            voc_labels.append(label_map[l])
            voc_scores.append(s)

    return voc_boxes, voc_labels, voc_scores


# ============================================================
#  Reproducibility helpers
# ============================================================

def set_seeds(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_env_info() -> str:
    """Return a human-readable string with environment versions."""
    lines = [
        f"torch {torch.__version__}",
        f"torchvision {torchvision.__version__}",
        f"Python {platform.python_version()}",
        f"Platform {platform.platform()}",
        f"MPS available: {torch.backends.mps.is_available()}",
    ]
    return "\n".join(lines)


def get_env_dict() -> Dict[str, str]:
    """Return environment info as a dict (for JSON serialisation)."""
    return {
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "mps_available": str(torch.backends.mps.is_available()),
        "timestamp": datetime.now().isoformat(),
    }


# ============================================================
#  Run-artifact helpers
# ============================================================

def make_run_dir(
    base: str = "runs",
    mode: str = "default",
    model: str = "unknown",
) -> str:
    """
    Create and return ``runs/{mode}/{model}/{timestamp}/``.
    """
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(base, mode, model, ts)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def save_run_artifacts(
    run_dir: str,
    metrics: dict,
    config: dict,
    env: Optional[dict] = None,
    predictions: Optional[List[dict]] = None,
) -> None:
    """
    Save standard per-run artifacts:

    - ``metrics.json``
    - ``config.json``
    - ``env.json``
    - ``predictions.jsonl``  (optional, one JSON object per line)
    """
    with open(os.path.join(run_dir, "metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump(config, f, indent=2)

    if env is None:
        env = get_env_dict()
    with open(os.path.join(run_dir, "env.json"), "w") as f:
        json.dump(env, f, indent=2)

    if predictions is not None:
        with open(os.path.join(run_dir, "predictions.jsonl"), "w") as f:
            for p in predictions:
                f.write(json.dumps(p) + "\n")
