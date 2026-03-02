"""
Peak memory profiling during inference for both detectors.

Measures:
  - CPU: peak RSS (resident set size) of the process via resource module
  - MPS: driver_allocated_memory (if available)

Reports memory for: baseline (before model), after model load, after inference.

Usage:
    python -m src.memory_profile
    python -m src.memory_profile --device cpu
"""

import argparse
import gc
import json
import os
import resource

import torch
import torchvision

from .utils_refactor import get_env_info


def get_rss_mb():
    """Get current RSS (Resident Set Size) in MB via resource module."""
    # ru_maxrss is in bytes on macOS
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_maxrss / (1024 ** 2)


def get_current_rss_mb():
    """Get current (not peak) RSS in MB by reading /proc or ps."""
    try:
        import subprocess
        pid = os.getpid()
        out = subprocess.check_output(
            ["ps", "-o", "rss=", "-p", str(pid)], text=True
        )
        return int(out.strip()) / 1024  # ps reports in KB
    except Exception:
        return get_rss_mb()


def profile_cpu_memory(model_fn, input_tensor, warmup=3, iters=5):
    """
    Profile CPU memory using process RSS.

    Measures real memory footprint including C++ tensor allocations.
    """
    gc.collect()
    rss_before = get_current_rss_mb()

    model = model_fn()
    model.eval()
    gc.collect()
    rss_after_load = get_current_rss_mb()

    with torch.no_grad():
        for _ in range(warmup):
            _ = model([input_tensor])

    gc.collect()
    rss_after_warmup = get_current_rss_mb()

    peak_during_infer = rss_after_warmup
    for _ in range(iters):
        with torch.no_grad():
            _ = model([input_tensor])
        current = get_current_rss_mb()
        peak_during_infer = max(peak_during_infer, current)

    model_mem = rss_after_load - rss_before
    infer_mem = peak_during_infer - rss_after_load

    del model
    gc.collect()

    return {
        "baseline_rss_MB": round(rss_before, 1),
        "after_load_rss_MB": round(rss_after_load, 1),
        "model_load_delta_MB": round(max(0, model_mem), 1),
        "inference_peak_delta_MB": round(max(0, infer_mem), 1),
        "total_peak_rss_MB": round(peak_during_infer, 1),
    }


def profile_mps_memory(model_fn, input_tensor, warmup=3, iters=5):
    """Profile MPS memory using torch.mps memory APIs."""
    if not torch.backends.mps.is_available():
        return {"error": "MPS not available"}

    gc.collect()
    torch.mps.empty_cache()

    device = "mps"
    mem_before_model = torch.mps.driver_allocated_memory()

    model = model_fn().to(device)
    model.eval()
    torch.mps.synchronize()
    mem_after_model = torch.mps.driver_allocated_memory()

    x = input_tensor.to(device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model([x])
            torch.mps.synchronize()

    torch.mps.synchronize()
    mem_before_infer = torch.mps.driver_allocated_memory()

    peak_mem = mem_before_infer
    for _ in range(iters):
        with torch.no_grad():
            _ = model([x])
        torch.mps.synchronize()
        current = torch.mps.driver_allocated_memory()
        peak_mem = max(peak_mem, current)

    model_mem = (mem_after_model - mem_before_model) / (1024 ** 2)
    infer_delta = (peak_mem - mem_before_infer) / (1024 ** 2)

    del model, x
    torch.mps.empty_cache()

    return {
        "model_on_device_MB": round(model_mem, 1),
        "inference_peak_delta_MB": round(max(0, infer_delta), 1),
        "total_peak_MB": round(peak_mem / (1024 ** 2), 1),
    }


def main():
    parser = argparse.ArgumentParser(description="Memory profiling")
    parser.add_argument("--device", type=str, default=None,
                        help="cpu, mps, or None (both)")
    args = parser.parse_args()

    os.makedirs("results", exist_ok=True)
    lines = []
    results = {}

    def log(msg=""):
        print(msg)
        lines.append(msg)

    log(get_env_info())
    log()
    log("Memory measurement method:")
    log("  CPU: process RSS (resident set size) via ps — captures")
    log("       both Python and C++/PyTorch tensor allocations")
    log("  MPS: torch.mps.driver_allocated_memory()")
    log()

    model_defs = [
        ("SSDLite320+MBV3-L",
         lambda: torchvision.models.detection.ssdlite320_mobilenet_v3_large(
             weights=torchvision.models.detection
             .SSDLite320_MobileNet_V3_Large_Weights.DEFAULT),
         320),
        ("FasterRCNN+MBV3-L-FPN",
         lambda: torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
             weights=torchvision.models.detection
             .FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT),
         320),
    ]

    devices = []
    if args.device is None:
        devices.append("cpu")
        if torch.backends.mps.is_available():
            devices.append("mps")
    else:
        devices.append(args.device)

    for device in devices:
        log(f"{'='*60}")
        log(f"DEVICE: {device}")
        log(f"{'='*60}")

        for name, model_fn, res in model_defs:
            x = torch.rand(3, res, res)
            log(f"\n{name} @ {res}x{res} on {device}")

            if device == "cpu":
                stats = profile_cpu_memory(model_fn, x)
                log(f"  Baseline RSS:          {stats['baseline_rss_MB']:>8.1f} MB")
                log(f"  After model load:      {stats['after_load_rss_MB']:>8.1f} MB  "
                    f"(+{stats['model_load_delta_MB']:.1f} MB)")
                log(f"  Inference peak:        {stats['total_peak_rss_MB']:>8.1f} MB  "
                    f"(+{stats['inference_peak_delta_MB']:.1f} MB over load)")
            elif device == "mps":
                stats = profile_mps_memory(model_fn, x)
                if "error" in stats:
                    log(f"  {stats['error']}")
                else:
                    log(f"  Model on device:       {stats['model_on_device_MB']:>8.1f} MB")
                    log(f"  Inference peak delta:  {stats['inference_peak_delta_MB']:>8.1f} MB")
                    log(f"  Total MPS peak:        {stats['total_peak_MB']:>8.1f} MB")

            results[f"{name}_{device}"] = stats
            gc.collect()

    log()

    with open("results/memory_profile.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nSaved to results/memory_profile.txt")

    with open("results/memory_profile.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved to results/memory_profile.json")


if __name__ == "__main__":
    main()
