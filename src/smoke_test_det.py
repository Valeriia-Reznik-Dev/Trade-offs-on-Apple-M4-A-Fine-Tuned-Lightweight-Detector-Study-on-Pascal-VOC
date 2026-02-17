"""
Smoke test: run both detectors on a single image, draw bounding boxes,
save results as PNG for visual inspection.

Usage:
    python smoke_test_det.py              # uses test.jpg
    python smoke_test_det.py --img photo.jpg --score_thr 0.3
"""

import argparse
import time

import torch
import torchvision
from PIL import Image
from torchvision.transforms import functional as F
from torchvision.utils import draw_bounding_boxes

from .utils_refactor import set_seeds


def run_model(model, img_tensor, device):
    """Run inference and return (output_dict, elapsed_seconds)."""
    model.eval()
    with torch.no_grad():
        if device == "mps":
            torch.mps.synchronize()
        t0 = time.time()
        out = model([img_tensor.to(device)])[0]
        if device == "mps":
            torch.mps.synchronize()
        t1 = time.time()
    return out, (t1 - t0)


def postprocess(out, score_thr=0.5):
    """Filter detections by score threshold."""
    scores = out["scores"].detach().cpu()
    keep = scores >= score_thr
    boxes = out["boxes"].detach().cpu()[keep]
    labels = out["labels"].detach().cpu()[keep]
    scores = scores[keep]
    return boxes, labels, scores


def main():
    parser = argparse.ArgumentParser(description="Smoke test detection")
    parser.add_argument("--img", type=str, default="test.jpg")
    parser.add_argument("--score_thr", type=float, default=0.5)
    parser.add_argument("--device", type=str, default=None,
                        help="mps or cpu (auto-detect if omitted)")
    args = parser.parse_args()

    device = args.device
    if device is None:
        device = "mps" if torch.backends.mps.is_available() else "cpu"

    set_seeds(42)

    print(f"torch {torch.__version__}")
    print(f"torchvision {torchvision.__version__}")
    print(f"device: {device}")
    print(f"image: {args.img}")
    print(f"score_thr: {args.score_thr}")

    img = Image.open(args.img).convert("RGB")
    img_tensor = F.to_tensor(img)   # [C,H,W] float in [0,1]

    # Model 1: SSDLite320 + MobileNetV3-Large
    m1 = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
        weights=torchvision.models.detection
        .SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
    ).to(device)

    # Model 2: Faster R-CNN + MobileNetV3-Large FPN
    m2 = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
        weights=torchvision.models.detection
        .FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
    ).to(device)

    for name, model in [("ssdlite320_mbv3", m1), ("fasterrcnn_mbv3_fpn", m2)]:
        out, dt = run_model(model, img_tensor, device)
        boxes, labels, scores = postprocess(out, args.score_thr)
        print(f"\n{name}: {len(boxes)} boxes (score >= {args.score_thr}), "
              f"time={dt * 1000:.1f} ms")

        # Draw
        img_u8 = (img_tensor * 255).to(torch.uint8)
        drawn = draw_bounding_boxes(img_u8, boxes, width=3)

        out_img = F.to_pil_image(drawn)
        out_path = f"out_{name}.png"
        out_img.save(out_path)
        print(f"  saved: {out_path}")


if __name__ == "__main__":
    main()
