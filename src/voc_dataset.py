"""
VOC Detection dataset for training torchvision detection models.

Returns ``(image_tensor, target_dict)`` where ``target_dict`` has:
  - ``boxes``: FloatTensor [N, 4]  in  (xmin, ymin, xmax, ymax) format
  - ``labels``: Int64Tensor [N]   with values in 1..20 (VOC class indices)

Difficult objects are **excluded** from training targets.
"""

from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import torch
from torch.utils.data import ConcatDataset, Dataset
from torchvision.datasets import VOCDetection
from torchvision.transforms import functional as F

from .utils_refactor import VOC_CLASSES, parse_voc_target


# ============================================================
#  Augmentation transforms
# ============================================================

class RandomHorizontalFlip:
    """Randomly flip image and target boxes horizontally."""

    def __init__(self, prob: float = 0.5):
        self.prob = prob

    def __call__(
        self,
        img: torch.Tensor,
        target: Dict[str, torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if random.random() < self.prob:
            img = img.flip(-1)  # flip along width
            boxes = target["boxes"]
            if boxes.shape[0] > 0:
                w = img.shape[-1]
                new_boxes = boxes.clone()
                new_boxes[:, 0] = w - boxes[:, 2]
                new_boxes[:, 2] = w - boxes[:, 0]
                target = {**target, "boxes": new_boxes}
        return img, target


# ============================================================
#  Dataset
# ============================================================

class VOCDetectionDataset(Dataset):
    """
    VOC Detection dataset for training.

    Wraps ``torchvision.datasets.VOCDetection`` and produces
    ``(image_tensor, target_dict)`` pairs suitable for torchvision
    detection model training.

    - Difficult objects are **excluded** from training targets.
    - Coordinates converted from VOC 1-indexed to 0-indexed.
    - Boxes clipped to image boundaries.
    """

    def __init__(
        self,
        root: str,
        year: str,
        image_set: str,
        transforms: Optional[Any] = None,
    ):
        self.ds = VOCDetection(
            root=root, year=year, image_set=image_set, download=False,
        )
        self.transforms = transforms

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(
        self, idx: int,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img, target = self.ds[idx]

        # Re-use the shared parser (returns difficult flags too)
        boxes, labels, difficult = parse_voc_target(target)

        # Filter out difficult objects for training
        non_diff = [
            (b, l) for b, l, d in zip(boxes, labels, difficult) if not d
        ]
        if non_diff:
            nd_boxes, nd_labels = zip(*non_diff)
            nd_boxes = list(nd_boxes)
            nd_labels = list(nd_labels)
        else:
            nd_boxes: List[List[float]] = []
            nd_labels: List[int] = []

        img = F.to_tensor(img)

        target_dict: Dict[str, torch.Tensor] = {
            "boxes": (
                torch.tensor(nd_boxes, dtype=torch.float32)
                if nd_boxes
                else torch.zeros((0, 4), dtype=torch.float32)
            ),
            "labels": (
                torch.tensor(nd_labels, dtype=torch.int64)
                if nd_labels
                else torch.zeros((0,), dtype=torch.int64)
            ),
        }

        if self.transforms is not None:
            img, target_dict = self.transforms(img, target_dict)

        return img, target_dict


# ============================================================
#  Helpers
# ============================================================

def build_voc_trainval_dataset(
    root: str,
    transforms: Optional[Any] = None,
) -> ConcatDataset:
    """
    Build the combined VOC 2007 + 2012 trainval dataset.

    Falls back to VOC 2007 only if VOC 2012 is not available.
    """
    datasets: list = []

    ds_07 = VOCDetectionDataset(root, "2007", "trainval", transforms=transforms)
    datasets.append(ds_07)
    print(f"  VOC2007 trainval: {len(ds_07)} images")

    try:
        ds_12 = VOCDetectionDataset(root, "2012", "trainval", transforms=transforms)
        datasets.append(ds_12)
        print(f"  VOC2012 trainval: {len(ds_12)} images")
    except Exception as exc:
        print(f"  VOC2012 not available ({exc}); using VOC2007 only")

    return ConcatDataset(datasets)


def collate_fn(
    batch: List[Tuple[torch.Tensor, Dict[str, torch.Tensor]]],
) -> Tuple[Tuple[torch.Tensor, ...], Tuple[Dict[str, torch.Tensor], ...]]:
    """Custom collate for detection: variable-size images and targets."""
    return tuple(zip(*batch))
