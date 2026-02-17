"""
Model size & parameter count for SSDLite320 and FasterRCNN-MBV3-FPN.

Measures:
  - Total parameters (M)
  - Trainable parameters (M)
  - Buffers (M) — e.g. BatchNorm running_mean/running_var
  - Size FP32 (MB) — params + buffers (theoretical)
  - State dict on disk (MB) — actual serialized size

Results saved to results/model_size.txt and results/model_size.json.
"""

import io
import json
import os

import torch
import torchvision

from .utils_refactor import get_env_info


def model_stats(model):
    """
    Return comprehensive model size statistics.

    Returns:
        dict with keys:
            total_params_M, trainable_params_M, buffer_elements_M,
            size_params_fp32_MB, size_total_fp32_MB, state_dict_disk_MB
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters()
                          if p.requires_grad)
    total_buffers = sum(b.numel() for b in model.buffers())

    # FP32 = 4 bytes per element
    size_params_mb = total_params * 4 / (1024 ** 2)
    size_total_mb = (total_params + total_buffers) * 4 / (1024 ** 2)

    # Actual state_dict size on disk (includes params + buffers + overhead)
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    state_dict_mb = buf.tell() / (1024 ** 2)

    return {
        "total_params_M": round(total_params / 1e6, 2),
        "trainable_params_M": round(trainable_params / 1e6, 2),
        "buffer_elements_M": round(total_buffers / 1e6, 3),
        "size_params_fp32_MB": round(size_params_mb, 1),
        "size_total_fp32_MB": round(size_total_mb, 1),
        "state_dict_disk_MB": round(state_dict_mb, 1),
    }


def main():
    os.makedirs("results", exist_ok=True)
    lines = []
    results = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    log(get_env_info())
    log()

    models = [
        ("SSDLite320+MBV3-L",
         torchvision.models.detection.ssdlite320_mobilenet_v3_large(
             weights=torchvision.models.detection
             .SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
         )),
        ("FasterRCNN+MBV3-L-FPN",
         torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
             weights=torchvision.models.detection
             .FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
         )),
    ]

    header = (f"{'Model':<28s} {'Params(M)':>10s} {'Train(M)':>9s} "
              f"{'Buf(M)':>7s} {'P FP32(MB)':>11s} "
              f"{'Total(MB)':>10s} {'Disk(MB)':>9s}")
    log(header)
    log("-" * len(header))

    for name, m in models:
        stats = model_stats(m)
        log(f"{name:<28s} "
            f"{stats['total_params_M']:>10.2f} "
            f"{stats['trainable_params_M']:>9.2f} "
            f"{stats['buffer_elements_M']:>7.3f} "
            f"{stats['size_params_fp32_MB']:>11.1f} "
            f"{stats['size_total_fp32_MB']:>10.1f} "
            f"{stats['state_dict_disk_MB']:>9.1f}")
        stats["model"] = name
        results.append(stats)

    log()
    log("Notes:")
    log("  Params(M)   = total model parameters / 1e6")
    log("  Train(M)    = trainable parameters / 1e6")
    log("  Buf(M)      = buffer elements (BN stats etc.) / 1e6")
    log("  P FP32(MB)  = params * 4 bytes / 1MB")
    log("  Total(MB)   = (params + buffers) * 4 bytes / 1MB")
    log("  Disk(MB)    = torch.save(state_dict) serialized size")

    with open("results/model_size.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nSaved to results/model_size.txt")

    with open("results/model_size.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved to results/model_size.json")


if __name__ == "__main__":
    main()
