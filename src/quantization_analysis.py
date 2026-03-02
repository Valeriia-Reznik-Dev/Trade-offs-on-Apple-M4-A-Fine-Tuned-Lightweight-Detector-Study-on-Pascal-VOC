"""
Post-training quantization analysis for SSDLite320 and Faster R-CNN.

Applies dynamic quantization (INT8 weights for Linear layers) and
compares:
  - Model size on disk (FP32 vs INT8)
  - Inference latency (CPU only — quantization not supported on MPS)
  - Optionally: mAP on a small VOC subset to measure accuracy drop

Dynamic quantization is the simplest form — it quantizes weights of
Linear and (optionally) LSTM layers. Conv layers remain FP32.
For full conv quantization, static quantization with calibration
data would be needed.

Usage:
    python -m src.quantization_analysis
    python -m src.quantization_analysis --eval_n 200 --root data
"""

import argparse
import io
import json
import os
import random
import time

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


def measure_size_mb(model):
    """Measure serialized state_dict size."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024 ** 2)


def measure_latency(model, input_tensor, warmup=5, iters=20):
    """Measure mean inference latency on CPU."""
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model([input_tensor])
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            model([input_tensor])
            t1 = time.perf_counter()
            times.append(t1 - t0)
    return sum(times) / len(times) * 1000  # ms


def quantize_dynamic(model):
    """
    Apply dynamic quantization (INT8 weights for Linear layers).

    Sets the quantization backend explicitly (qnnpack for ARM / Apple Silicon,
    fbgemm for x86) to avoid NoQEngine errors.
    """
    import platform
    arch = platform.machine().lower()
    if "arm" in arch or "aarch" in arch:
        backend = "qnnpack"
    else:
        backend = "fbgemm"
    torch.backends.quantized.engine = backend

    import copy
    model_copy = copy.deepcopy(model)

    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        warnings.filterwarnings("ignore", message=".*quantize_dynamic.*")
        quantized = torch.ao.quantization.quantize_dynamic(
            model_copy,
            {torch.nn.Linear},
            dtype=torch.qint8,
        )
    return quantized


def evaluate_subset(model, ds, idxs, label_map, device="cpu"):
    """Quick mAP evaluation on a subset."""
    model.eval()
    if hasattr(model, "roi_heads"):
        model.roi_heads.score_thresh = 0.0
        model.roi_heads.detections_per_img = 200

    from collections import defaultdict

    per_class_dets = {c: [] for c in range(1, 21)}
    per_class_gt = {c: 0 for c in range(1, 21)}

    for idx in idxs:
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
            for s, tp in zip(s_out, tp_out):
                per_class_dets[c].append((s, tp))

    present = [c for c in range(1, 21) if per_class_gt[c] > 0]
    if not present:
        return 0.0
    aps = []
    for c in present:
        scores_c = [s for s, _ in per_class_dets[c]]
        is_tp_c = [tp for _, tp in per_class_dets[c]]
        _, _, ap = compute_pr_ap_for_class(scores_c, is_tp_c, per_class_gt[c])
        aps.append(ap)
    return sum(aps) / len(aps)


def main():
    parser = argparse.ArgumentParser(
        description="Post-training quantization analysis")
    parser.add_argument("--root", type=str, default="data")
    parser.add_argument("--eval_n", type=int, default=0,
                        help="evaluate mAP on N images (0 = skip)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    set_seeds(args.seed)
    lines = []
    results = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    log(get_env_info())
    log()

    import platform
    arch = platform.machine().lower()
    backend = "qnnpack" if ("arm" in arch or "aarch" in arch) else "fbgemm"

    log("Quantization: torch.ao.quantization.quantize_dynamic")
    log(f"  Backend: {backend} ({arch})")
    log("  Quantized layers: torch.nn.Linear (INT8 weights)")
    log("  Conv layers remain FP32 (dynamic quant limitation)")
    log("  Device: CPU only (quantized ops not supported on MPS)")
    log()

    ssd_w = torchvision.models.detection \
        .SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    fr_w = torchvision.models.detection \
        .FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT

    model_defs = [
        ("SSDLite320+MBV3-L",
         lambda: torchvision.models.detection.ssdlite320_mobilenet_v3_large(
             weights=ssd_w),
         build_coco_to_voc_label_map(ssd_w)),
        ("FasterRCNN+MBV3-L-FPN",
         lambda: torchvision.models.detection
         .fasterrcnn_mobilenet_v3_large_fpn(weights=fr_w),
         build_coco_to_voc_label_map(fr_w)),
    ]

    x = torch.rand(3, 320, 320)

    ds = None
    eval_idxs = None
    if args.eval_n > 0:
        ds = VOCDetection(root=args.root, year="2007", image_set="test",
                          download=False)
        eval_idxs = list(range(len(ds)))
        random.shuffle(eval_idxs)
        eval_idxs = eval_idxs[:args.eval_n]

    log(f"{'Model':<28s} {'Size FP32':>10s} {'Size INT8':>10s} "
        f"{'Compress':>8s} {'Lat FP32':>9s} {'Lat INT8':>9s} "
        f"{'Speedup':>8s}")
    log("-" * 90)

    for name, build_fn, label_map in model_defs:
        # FP32 baseline
        model_fp32 = build_fn().cpu().eval()
        size_fp32 = measure_size_mb(model_fp32)
        lat_fp32 = measure_latency(model_fp32, x)

        # Quantize
        try:
            model_int8 = quantize_dynamic(model_fp32)
            size_int8 = measure_size_mb(model_int8)
            lat_int8 = measure_latency(model_int8, x)

            compress = size_fp32 / max(size_int8, 0.1)
            speedup = lat_fp32 / max(lat_int8, 0.1)

            log(f"{name:<28s} {size_fp32:>9.1f}M {size_int8:>9.1f}M "
                f"{compress:>7.2f}x {lat_fp32:>8.1f}ms {lat_int8:>8.1f}ms "
                f"{speedup:>7.2f}x")

            entry = {
                "model": name,
                "size_fp32_MB": round(size_fp32, 1),
                "size_int8_MB": round(size_int8, 1),
                "compression_ratio": round(compress, 2),
                "latency_fp32_ms": round(lat_fp32, 1),
                "latency_int8_ms": round(lat_int8, 1),
                "speedup": round(speedup, 2),
                "status": "OK",
            }

            # Optional mAP evaluation
            if ds is not None and eval_idxs is not None:
                log(f"  Evaluating mAP on {len(eval_idxs)} images...")
                map_fp32 = evaluate_subset(model_fp32, ds, eval_idxs,
                                           label_map, "cpu")
                map_int8 = evaluate_subset(model_int8, ds, eval_idxs,
                                           label_map, "cpu")
                drop = map_fp32 - map_int8
                log(f"  mAP FP32={map_fp32:.4f}  INT8={map_int8:.4f}  "
                    f"drop={drop:.4f}")
                entry["mAP_fp32"] = round(map_fp32, 4)
                entry["mAP_int8"] = round(map_int8, 4)
                entry["mAP_drop"] = round(drop, 4)

        except Exception as e:
            log(f"{name:<28s} {size_fp32:>9.1f}M  QUANTIZATION FAILED: {e}")
            entry = {
                "model": name,
                "size_fp32_MB": round(size_fp32, 1),
                "status": f"FAILED: {e}",
            }

        results.append(entry)
        del model_fp32
        try:
            del model_int8
        except NameError:
            pass

    log()
    log("Notes:")
    log("  Dynamic quantization only affects Linear layers (INT8 weights).")
    log("  Convolutions remain FP32 — for conv quantization, use static")
    log("  quantization with a calibration dataset.")
    log("  Speedup for detection models is modest because Conv dominates.")

    with open("results/quantization.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nSaved to results/quantization.txt")

    with open("results/quantization.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved to results/quantization.json")


if __name__ == "__main__":
    main()
