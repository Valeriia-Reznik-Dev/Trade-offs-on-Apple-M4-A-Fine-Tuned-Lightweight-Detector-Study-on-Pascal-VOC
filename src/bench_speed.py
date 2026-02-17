"""
Latency & FPS benchmark for SSDLite320 and FasterRCNN-MBV3-FPN.

Measures on Apple M4 (MPS and CPU), multiple resolutions,
batch=1, 3 runs per configuration.

What is measured:
  - model([img_tensor]) — includes internal preprocessing
    (SSD: resize to 320x320; FRCNN: scale to ~800px min side),
    backbone forward, detection head, and NMS postprocessing.
  - Does NOT include PIL→tensor conversion or external resize.

Note on resolution independence:
  - SSDLite320 internally resizes ALL inputs to 320x320.
  - Faster R-CNN internally scales to min_size=800, max_size=1333.
  - Therefore latency is largely independent of external input resolution.

Results saved to results/bench_speed.txt and results/bench_speed.json.
"""

import argparse
import json
import os
import time

import torch
import torchvision
from PIL import Image, ImageOps
from torchvision.transforms import functional as F

from .utils_refactor import set_seeds, get_env_info

RUNS = 3


def timed_infer(model, img_tensor, device, warmup, iters):
    """Return list of per-iteration inference times (seconds)."""
    model.eval()
    x = img_tensor.to(device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = model([x])
            if device == "mps":
                torch.mps.synchronize()

        times = []
        for _ in range(iters):
            if device == "mps":
                torch.mps.synchronize()
            t0 = time.perf_counter()
            _ = model([x])
            if device == "mps":
                torch.mps.synchronize()
            t1 = time.perf_counter()
            times.append(t1 - t0)

    return times


def make_dummy_input(resolution, seed=42):
    """Create a reproducible random RGB tensor at given resolution."""
    # Use a local generator for reproducibility without affecting global state
    g = torch.Generator().manual_seed(seed)
    return torch.rand(3, resolution, resolution, generator=g)


def main():
    parser = argparse.ArgumentParser(description="Speed benchmark")
    parser.add_argument("--img", type=str, default=None,
                        help="path to a real test image (recommended for "
                             "realistic NMS timing)")
    parser.add_argument("--resolutions", type=int, nargs="+",
                        default=[320, 640, 800],
                        help="resolutions to benchmark")
    parser.add_argument("--warmup", type=int, default=5,
                        help="warmup iterations (default: 5)")
    parser.add_argument("--iters", type=int, default=30,
                        help="measurement iterations (default: 30)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="results/bench_speed.txt")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    set_seeds(args.seed)
    lines = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    log(get_env_info())
    log(f"Warmup: {args.warmup}, Iters: {args.iters}, Runs: {RUNS}")
    log(f"Resolutions: {args.resolutions}")
    log(f"Input: {'real image ' + args.img if args.img else 'random tensor (seed=' + str(args.seed) + ')'}")
    log()
    log("NOTE: SSDLite320 internally resizes to 320x320 regardless of input.")
    log("      Faster R-CNN internally scales to ~800px min side.")
    log("      Latency includes: internal preprocess + backbone + head + NMS.")
    log()

    devices_to_test = ["cpu"]
    if torch.backends.mps.is_available():
        devices_to_test.append("mps")

    model_defs = [
        ("SSDLite320+MBV3-L",
         torchvision.models.detection.ssdlite320_mobilenet_v3_large,
         torchvision.models.detection.SSDLite320_MobileNet_V3_Large_Weights.DEFAULT),
        ("FasterRCNN+MBV3-L-FPN",
         torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn,
         torchvision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT),
    ]

    results_json = []

    for device in devices_to_test:
        log(f"{'=' * 70}")
        log(f"DEVICE: {device}")
        log(f"{'=' * 70}")

        for model_name, model_fn, weights in model_defs:
            model = model_fn(weights=weights).to(device).eval()

            for res in args.resolutions:
                # Prepare input tensor
                if args.img is not None:
                    img = Image.open(args.img).convert("RGB")
                    img = ImageOps.contain(img, (res, res))
                    img_tensor = F.to_tensor(img)
                else:
                    img_tensor = make_dummy_input(res, seed=args.seed)

                log(f"\n{model_name} @ {res}x{res} on {device}")

                run_avgs = []
                all_times = []
                for r in range(RUNS):
                    times = timed_infer(model, img_tensor, device,
                                        args.warmup, args.iters)
                    avg = sum(times) / len(times)
                    std = (sum((t - avg) ** 2 for t in times)
                           / len(times)) ** 0.5
                    run_avgs.append(avg)
                    all_times.extend(times)
                    log(f"  run{r + 1}: {avg * 1000:.1f} ms "
                        f"+/- {std * 1000:.1f} ms  "
                        f"(FPS {1 / avg:.1f})")

                overall = sum(run_avgs) / len(run_avgs)
                overall_std = (sum((t - overall) ** 2 for t in all_times)
                               / len(all_times)) ** 0.5
                log(f"  MEAN: {overall * 1000:.1f} ms "
                    f"+/- {overall_std * 1000:.1f} ms  "
                    f"| FPS {1 / overall:.1f}")

                results_json.append({
                    "model": model_name,
                    "device": device,
                    "resolution": res,
                    "latency_ms": round(overall * 1000, 1),
                    "latency_std_ms": round(overall_std * 1000, 1),
                    "fps": round(1 / overall, 1),
                })

            # Free memory
            del model
            if device == "mps":
                torch.mps.empty_cache()

        log()

    # Save text results
    with open(args.out, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nText results saved to {args.out}")

    # Save JSON
    json_out = args.out.replace(".txt", ".json")
    with open(json_out, "w") as f:
        json.dump(results_json, f, indent=2)
    print(f"JSON results saved to {json_out}")


if __name__ == "__main__":
    main()
