"""
Qualitative results: for 5–10 VOC test images, save one PNG per sample with
Image | Ground Truth | SSD predictions | Faster R-CNN predictions.

Use VOC-trained checkpoints (--ckpt) so visuals match the reported mAP.
Output: results/qualitative/sample_001.png, ...

Usage:
    python -m src.visualize_voc_qualitative --root data --ckpt checkpoints/voc
    python -m src.visualize_voc_qualitative --root data --ckpt checkpoints/voc -n 10 --device cpu
"""

import argparse
import os
import random

import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont
from torchvision.datasets import VOCDetection
from torchvision.transforms import functional as F
from torchvision.utils import draw_bounding_boxes

from .utils_refactor import (
    VOC_CLASSES,
    set_seeds,
    parse_voc_target,
    remap_predictions_to_voc,
)

# Checkpoint filenames (same as evaluate_voc_subset / train_voc)
CKPT_FILENAMES = {
    "ssdlite320_mbv3": ["ssdlite320_voc.pth"],
    "fasterrcnn_mbv3_fpn": [
        "fasterrcnn_mnv3_fpn_voc.pth",
        "fasterrcnn_mbv3_fpn_voc.pth",
    ],
}


def load_models(ckpt_dir, device):
    """Load SSD and Faster R-CNN from VOC checkpoints. Returns list of (name, model, identity_map)."""
    from torchvision.models import MobileNet_V3_Large_Weights

    bb_w = MobileNet_V3_Large_Weights.IMAGENET1K_V2
    identity_map = {i: i for i in range(1, 21)}

    model_builders = [
        (
            "ssdlite320_mbv3",
            lambda: torchvision.models.detection.ssdlite320_mobilenet_v3_large(
                weights=None, weights_backbone=bb_w, num_classes=21
            ),
        ),
        (
            "fasterrcnn_mbv3_fpn",
            lambda: torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
                weights=None, weights_backbone=bb_w, num_classes=21
            ),
        ),
    ]

    models = []
    for mname, build_fn in model_builders:
        candidates = CKPT_FILENAMES.get(mname, [])
        if isinstance(candidates, str):
            candidates = [candidates]
        ckpt_path = None
        for cand in candidates:
            p = os.path.join(ckpt_dir, cand)
            if os.path.exists(p):
                ckpt_path = p
                break
        if ckpt_path is None:
            print(f"  WARNING: no checkpoint for {mname}, skipping")
            continue
        m = build_fn()
        obj = torch.load(ckpt_path, map_location=device)
        state_dict = (
            obj["model_state_dict"]
            if isinstance(obj, dict) and "model_state_dict" in obj
            else obj
        )
        m.load_state_dict(state_dict, strict=True)
        m.to(device)
        m.eval()
        if hasattr(m, "roi_heads") and getattr(m.roi_heads, "score_thresh", None) is not None:
            m.roi_heads.score_thresh = 0.0
            m.roi_heads.detections_per_img = 200
        models.append((mname, m, identity_map))
    return models


def draw_boxes_on_tensor(img_tensor_uint8, boxes_xyxy, labels_1_indexed, width=2):
    """boxes_xyxy: list of [x1,y1,x2,y2]; labels 1..20. Returns PIL Image."""
    if not boxes_xyxy:
        return F.to_pil_image(img_tensor_uint8)
    boxes_t = torch.tensor(boxes_xyxy, dtype=torch.float)
    labels_str = [VOC_CLASSES[i - 1] for i in labels_1_indexed]
    drawn = draw_bounding_boxes(
        img_tensor_uint8, boxes_t, labels=labels_str, width=width
    )
    return F.to_pil_image(drawn)


def run_model(model, img_tensor, device):
    model.eval()
    with torch.no_grad():
        out = model([img_tensor.to(device)])[0]
    return out


def main():
    parser = argparse.ArgumentParser(
        description="Save qualitative VOC results: image + GT + SSD + Faster R-CNN"
    )
    parser.add_argument("--root", type=str, default="data")
    parser.add_argument("--ckpt", type=str, default="checkpoints/voc")
    parser.add_argument("-n", type=int, default=16, help="number of samples (e.g. 8–20)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--score_thr", type=float, default=0.3)
    parser.add_argument("--out_dir", type=str, default="results/qualitative")
    args = parser.parse_args()

    device = args.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    set_seeds(args.seed)

    if not os.path.isdir(args.ckpt):
        print(f"ERROR: checkpoint dir not found: {args.ckpt}")
        return

    ds = VOCDetection(root=args.root, year="2007", image_set="test", download=False)
    idxs = list(range(len(ds)))
    random.shuffle(idxs)
    idxs = idxs[: args.n]

    models = load_models(args.ckpt, device)
    if len(models) != 2:
        print("ERROR: need both SSD and Faster R-CNN checkpoints")
        return

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"Output: {args.out_dir}/  (n={len(idxs)}, score_thr={args.score_thr})")

    for pos, idx in enumerate(idxs, 1):
        img, target = ds[idx]
        gt_boxes, gt_labels, gt_difficult = parse_voc_target(target)
        # only non-difficult for visualization
        gt_boxes = [b for b, d in zip(gt_boxes, gt_difficult) if not d]
        gt_labels = [l for l, d in zip(gt_labels, gt_difficult) if not d]

        img_tensor = F.to_tensor(img)
        img_u8 = (img_tensor * 255).to(torch.uint8)

        # Panels: Original, GT, SSD, FRCNN
        panels = []
        # 1) Original
        panels.append(F.to_pil_image(img_u8))
        # 2) GT
        panels.append(draw_boxes_on_tensor(img_u8.clone(), gt_boxes, gt_labels, width=2))

        for mname, model, label_map in models:
            pred = run_model(model, img_tensor, device)
            det_boxes, det_labels, det_scores = remap_predictions_to_voc(
                pred, label_map
            )
            keep = [i for i, s in enumerate(det_scores) if s >= args.score_thr]
            det_boxes = [det_boxes[i] for i in keep]
            det_labels = [det_labels[i] for i in keep]
            panels.append(
                draw_boxes_on_tensor(
                    img_u8.clone(), det_boxes, det_labels, width=2
                )
            )

        # Layout: 4 panels in a row (Image | GT | SSD | FRCNN)
        w, h = panels[0].size
        total_w = w * 4
        out_img = Image.new("RGB", (total_w, h), (255, 255, 255))
        titles = ["Image", "Ground Truth", "SSDLite320", "Faster R-CNN"]
        for i, (pil, title) in enumerate(zip(panels, titles)):
            out_img.paste(pil, (i * w, 0))
            draw = ImageDraw.Draw(out_img)
            try:
                font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
            except Exception:
                font = ImageFont.load_default()
            draw.rectangle([i * w, 0, (i + 1) * w, 22], fill=(240, 240, 240))
            draw.text((i * w + 4, 2), title, fill=(0, 0, 0), font=font)

        out_path = os.path.join(args.out_dir, f"sample_{pos:03d}.png")
        out_img.save(out_path)
        print(f"  {out_path}")

    print(f"Done. Use 1–2 images in the report; appendix can list all {len(idxs)}.")


if __name__ == "__main__":
    main()
