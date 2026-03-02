"""
FLOPs / MACs counting for SSDLite320 and Faster R-CNN (MobileNetV3-Large).

Measures computational complexity using torch.utils.flop_counter.
Reports GFLOPs (giga floating-point operations) for a single forward pass.

Note: detection models have data-dependent FLOPs (NMS, variable proposals).
We report FLOPs for a fixed synthetic input to capture backbone + head cost.

Usage:
    python -m src.compute_flops
"""

import json
import os

import torch
import torchvision

from .utils_refactor import get_env_info


def count_flops(model, input_tensor):
    """
    Count FLOPs for a single forward pass using torch.utils.flop_counter.

    Returns total FLOPs (multiply-accumulate counted as 2 ops).
    Falls back to parameter-based estimate if flop_counter is unavailable.
    """
    model.eval()

    try:
        from torch.utils.flop_counter import FlopCounterMode
        flop_counter = FlopCounterMode(display=False)
        with flop_counter:
            with torch.no_grad():
                model([input_tensor])
        return flop_counter.get_total_flops()
    except (ImportError, AttributeError):
        pass

    # Fallback: estimate via hooks on Conv2d and Linear
    total_flops = 0
    hooks = []

    def hook_fn(module, inp, out):
        nonlocal total_flops
        if isinstance(module, torch.nn.Conv2d):
            _, c_in, h_in, w_in = inp[0].shape
            c_out, _, kh, kw = module.weight.shape
            groups = module.groups
            h_out, w_out = out.shape[2], out.shape[3]
            flops = (c_in // groups) * kh * kw * c_out * h_out * w_out * 2
            total_flops += flops
        elif isinstance(module, torch.nn.Linear):
            flops = inp[0].shape[-1] * module.out_features * 2
            total_flops += flops

    for m in model.modules():
        if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
            hooks.append(m.register_forward_hook(hook_fn))

    with torch.no_grad():
        model([input_tensor])

    for h in hooks:
        h.remove()

    return total_flops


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
             .SSDLite320_MobileNet_V3_Large_Weights.DEFAULT),
         320),
        ("FasterRCNN+MBV3-L-FPN",
         torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
             weights=torchvision.models.detection
             .FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT),
         320),
    ]

    log(f"{'Model':<28s} {'Input':>10s} {'GFLOPs':>10s} {'MMACs':>10s}")
    log("-" * 62)

    for name, model, res in models:
        model.eval()
        x = torch.rand(3, res, res)
        flops = count_flops(model, x)
        gflops = flops / 1e9
        mmacs = flops / 2 / 1e6  # MACs = FLOPs / 2

        log(f"{name:<28s} {f'{res}x{res}':>10s} {gflops:>10.2f} {mmacs:>10.0f}")
        results.append({
            "model": name,
            "input_resolution": f"{res}x{res}",
            "flops": flops,
            "gflops": round(gflops, 2),
            "mmacs": round(mmacs, 0),
        })

    log()
    log("Notes:")
    log("  GFLOPs = giga floating-point operations (multiply + add)")
    log("  MMACs  = mega multiply-accumulate operations (= FLOPs / 2)")
    log("  FLOPs measured for a single forward pass at the given resolution.")
    log("  Detection models have data-dependent FLOPs (NMS, proposals).")

    with open("results/flops.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nSaved to results/flops.txt")

    with open("results/flops.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved to results/flops.json")


if __name__ == "__main__":
    main()
