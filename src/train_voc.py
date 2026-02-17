"""
Train SSDLite320 and Faster R-CNN (MobileNetV3-Large) on VOC 2007+2012 trainval.

Key design constraint:
  **NO COCO-pretrained detector weights.**
  Only ImageNet backbone weights (MobileNet_V3_Large_Weights.IMAGENET1K_V2)
  are used.  The detection heads are trained from scratch on VOC data.

Checkpoints are saved to:
    checkpoints/voc/ssdlite320_voc.pth
    checkpoints/voc/fasterrcnn_mnv3_fpn_voc.pth

Each checkpoint is a dict with:
    model_state_dict, epoch, model_name, num_classes=21, args

Usage:
    python train_voc.py --root data --epochs 10 --device mps
    python train_voc.py --root data --epochs 1 --n 200   # quick smoke test
"""

from __future__ import annotations

import argparse
import os
import time
from typing import Dict, List

import torch
import torchvision
from torchvision.models import MobileNet_V3_Large_Weights
from torch.utils.data import DataLoader, Subset

from .voc_dataset import (
    RandomHorizontalFlip,
    build_voc_trainval_dataset,
    collate_fn,
)
from .utils_refactor import set_seeds, get_env_info

# Checkpoint filenames (must match what eval scripts expect)
CKPT_FILENAMES: Dict[str, str] = {
    "ssdlite320_mbv3": "ssdlite320_voc.pth",
    "fasterrcnn_mbv3_fpn": "fasterrcnn_mnv3_fpn_voc.pth",
}


# ============================================================
#  Model builder (ImageNet backbone only, NO COCO weights)
# ============================================================

def build_model(name: str, num_classes: int = 21) -> torch.nn.Module:
    """
    Build a detection model with ImageNet backbone — NO COCO weights.

    Parameters
    ----------
    name : one of ``"ssdlite320_mbv3"`` or ``"fasterrcnn_mbv3_fpn"``
    num_classes : 21 for VOC (20 classes + background)
    """
    bb_w = MobileNet_V3_Large_Weights.IMAGENET1K_V2

    if name == "ssdlite320_mbv3":
        model = torchvision.models.detection.ssdlite320_mobilenet_v3_large(
            weights=None,
            weights_backbone=bb_w,
            num_classes=num_classes,
        )
    elif name == "fasterrcnn_mbv3_fpn":
        model = torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
            weights=None,
            weights_backbone=bb_w,
            num_classes=num_classes,
        )
    else:
        raise ValueError(f"Unknown model: {name}")

    return model


# ============================================================
#  Training loop
# ============================================================

def train_one_epoch(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    data_loader: DataLoader,
    device: str,
    clip_grad_norm: float | None = None,
) -> float:
    """Train for one epoch; return mean loss."""
    model.train()
    total_loss = 0.0
    n_batches = 0

    for images, targets in data_loader:
        # Move to device
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        # Skip batch if every image has zero targets (all-difficult images)
        if all(t["boxes"].shape[0] == 0 for t in targets):
            continue

        # Filter out images with empty targets within the batch
        # (some models may not handle 0-box targets during training)
        valid = [
            (img, tgt)
            for img, tgt in zip(images, targets)
            if tgt["boxes"].shape[0] > 0
        ]
        if not valid:
            continue
        images, targets = zip(*valid)
        images, targets = list(images), list(targets)

        loss_dict = model(images, targets)
        losses = sum(loss for loss in loss_dict.values())

        if not torch.isfinite(losses):
            # Log which component is non-finite for debugging
            bad = [k for k, v in loss_dict.items() if not torch.isfinite(v)]
            msg = f"skipping batch (non-finite: {bad})" if bad else "skipping batch"
            print(f"    WARNING: non-finite loss ({losses.item():.4f}), {msg}")
            continue

        optimizer.zero_grad()
        losses.backward()
        if clip_grad_norm is not None and clip_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad_norm)
        optimizer.step()

        total_loss += losses.item()
        n_batches += 1

    return total_loss / max(n_batches, 1)


# ============================================================
#  Main
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Train detectors on VOC 2007+2012 trainval "
                    "(ImageNet backbone, NO COCO weights)"
    )
    parser.add_argument("--root", type=str, default="data",
                        help="path to VOC data root")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.005)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0.0005)
    parser.add_argument("--step_size", type=int, default=8,
                        help="StepLR: decay LR every step_size epochs")
    parser.add_argument("--gamma", type=float, default=0.1,
                        help="StepLR gamma")
    parser.add_argument("--n", type=int, default=0,
                        help="limit training images (0 = full dataset)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="mps",
                        choices=["mps", "cpu"])
    parser.add_argument("--ckpt_dir", type=str, default="checkpoints/voc",
                        help="directory for saving checkpoints")
    parser.add_argument("--models", nargs="+",
                        default=["ssdlite320_mbv3", "fasterrcnn_mbv3_fpn"],
                        help="which models to train")
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    # --- Device ---
    if args.device == "mps" and not torch.backends.mps.is_available():
        print("MPS not available, falling back to CPU.")
        device = "cpu"
    else:
        device = args.device

    set_seeds(args.seed)

    print(get_env_info())
    print()

    # --- Dataset ---
    transform = RandomHorizontalFlip(prob=0.5)

    print("Loading VOC training data ...")
    ds = build_voc_trainval_dataset(args.root, transforms=transform)

    # Optional subset (for --quick mode)
    if args.n > 0 and args.n < len(ds):
        ds = Subset(ds, list(range(args.n)))
        print(f"  Using subset: {args.n} images")

    print(f"  Total training images: {len(ds)}")
    print()

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
    )

    os.makedirs(args.ckpt_dir, exist_ok=True)

    # --- Train each model ---
    # Faster R-CNN from scratch is prone to NaN; use lower LR and gradient clipping
    FRCNN_LR = 0.001
    FRCNN_CLIP_GRAD = 10.0

    for model_name in args.models:
        if model_name not in CKPT_FILENAMES:
            print(f"WARNING: unknown model '{model_name}', skipping")
            continue

        use_frcnn_settings = model_name == "fasterrcnn_mbv3_fpn"
        lr = FRCNN_LR if use_frcnn_settings else args.lr
        clip_grad = FRCNN_CLIP_GRAD if use_frcnn_settings else None

        print(f"\n{'='*64}")
        print(f"Training: {model_name}")
        print(f"  dataset: VOC trainval ({len(ds)} images)")
        print(f"  device: {device},  epochs: {args.epochs}")
        print(f"  lr: {lr},  momentum: {args.momentum},  "
              f"wd: {args.weight_decay}")
        if clip_grad is not None:
            print(f"  clip_grad_norm: {clip_grad}")
        print(f"  StepLR: step_size={args.step_size},  gamma={args.gamma}")
        print(f"  backbone: MobileNet_V3_Large (ImageNet only, NO COCO weights)")
        print(f"{'='*64}")

        # Reset seeds per model for determinism
        set_seeds(args.seed)

        model = build_model(model_name, num_classes=21).to(device)

        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=args.momentum,
            weight_decay=args.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=args.step_size, gamma=args.gamma,
        )

        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            avg_loss = train_one_epoch(
                model, optimizer, loader, device, clip_grad_norm=clip_grad,
            )
            scheduler.step()
            dt = time.time() - t0
            lr_now = optimizer.param_groups[0]["lr"]
            print(f"  Epoch {epoch}/{args.epochs}  loss={avg_loss:.4f}  "
                  f"lr={lr_now:.6f}  time={dt:.0f}s")

        # --- Save checkpoint ---
        ckpt_path = os.path.join(args.ckpt_dir, CKPT_FILENAMES[model_name])
        checkpoint = {
            "model_state_dict": model.state_dict(),
            "epoch": args.epochs,
            "model_name": model_name,
            "num_classes": 21,
            "args": vars(args),
        }
        torch.save(checkpoint, ckpt_path)
        print(f"\n  Checkpoint saved: {ckpt_path}")

    print("\nTraining complete.")


if __name__ == "__main__":
    main()
