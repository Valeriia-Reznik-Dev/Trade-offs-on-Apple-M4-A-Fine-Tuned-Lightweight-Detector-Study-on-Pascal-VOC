#!/usr/bin/env python
"""
Run the full evaluation pipeline: model size, speed benchmark,
VOC evaluation, COCO stress-test, and sensitivity analysis.

Usage:
    python run_all.py --device cpu
    python run_all.py --device mps
    python run_all.py --device cpu --skip coco_stress sensitivity
"""

import argparse
import os
import subprocess
import sys
import time

PYTHON = sys.executable

STEPS = [
    {
        "name": "model_size",
        "label": "Model size & parameter count",
        "cmd": [PYTHON, "-m", "src.model_size"],
    },
    {
        "name": "bench_speed",
        "label": "Speed benchmark (MPS + CPU, multiple resolutions)",
        "cmd": [
            PYTHON, "-m", "src.bench_speed",
            "--resolutions", "320", "640", "800",
            "--iters", "30", "--warmup", "5",
        ],
    },
    {
        "name": "voc_native",
        "label": "VOC2007 test evaluation (native resolution)",
        "cmd": [
            PYTHON, "-m", "src.evaluate_voc_subset",
            "--root", "data", "--resize", "0",
            "--out", "results/voc_native.txt",
        ],
    },
    {
        "name": "voc_r320",
        "label": "VOC2007 test evaluation (resize=320)",
        "cmd": [
            PYTHON, "-m", "src.evaluate_voc_subset",
            "--root", "data", "--resize", "320",
            "--out", "results/voc_r320.txt",
        ],
    },
    {
        "name": "coco_stress",
        "label": "COCO val2017 stress-test",
        "cmd": [
            PYTHON, "-m", "src.evaluate_coco_stress",
            "--coco_root", "data/coco", "--n", "1000",
        ],
    },
    {
        "name": "sensitivity",
        "label": "Sensitivity analysis",
        "cmd": [
            PYTHON, "-m", "src.sensitivity_analysis",
            "--root", "data", "--n", "500",
        ],
    },
    # --- Additional analyses ---
    {
        "name": "flops",
        "label": "FLOPs / MACs counting",
        "cmd": [PYTHON, "-m", "src.compute_flops"],
    },
    {
        "name": "pr_curves",
        "label": "PR curve visualization",
        "cmd": [
            PYTHON, "-m", "src.plot_pr_curves",
            "--root", "data", "--n", "1000",
        ],
    },
    {
        "name": "error_analysis",
        "label": "Error analysis (error types)",
        "cmd": [
            PYTHON, "-m", "src.error_analysis",
            "--root", "data", "--n", "1000",
        ],
    },
    {
        "name": "per_size",
        "label": "Per-size object analysis (small/medium/large)",
        "cmd": [
            PYTHON, "-m", "src.evaluate_per_size",
            "--root", "data", "--n", "1000",
        ],
    },
    {
        "name": "calibration",
        "label": "Confidence calibration analysis",
        "cmd": [
            PYTHON, "-m", "src.calibration_analysis",
            "--root", "data", "--n", "1000",
        ],
    },
    {
        "name": "memory",
        "label": "Peak memory profiling",
        "cmd": [PYTHON, "-m", "src.memory_profile"],
    },
    {
        "name": "quantization",
        "label": "INT8 quantization analysis",
        "cmd": [PYTHON, "-m", "src.quantization_analysis"],
    },
    {
        "name": "onnx_export",
        "label": "ONNX export",
        "cmd": [PYTHON, "-m", "src.export_onnx"],
    },
    {
        "name": "latency_map",
        "label": "Latency vs mAP plot",
        "cmd": [PYTHON, "-m", "src.plot_latency_map"],
    },
    {
        "name": "summary",
        "label": "Summary table generation",
        "cmd": [PYTHON, "-m", "src.generate_summary"],
    },
]


def main():
    parser = argparse.ArgumentParser(description="Run full evaluation pipeline")
    parser.add_argument(
        "--device", type=str, default="cpu", choices=["cpu", "mps"],
        help="device for evaluation steps (default: cpu)",
    )
    parser.add_argument(
        "--skip", nargs="*", default=[],
        help="step names to skip (e.g. --skip coco_stress sensitivity)",
    )
    args = parser.parse_args()

    skip_set = set(args.skip)
    results = {}

    for i, step in enumerate(STEPS, 1):
        name = step["name"]
        label = step["label"]

        if name in skip_set:
            print(f"\n  [SKIP] Step {i}/{len(STEPS)}: {label}\n")
            results[name] = "SKIPPED"
            continue

        cmd = list(step["cmd"])

        # Inject --device where supported
        no_device_flag = {
            "model_size", "bench_speed", "flops", "onnx_export",
            "quantization", "latency_map", "summary",
        }
        if name not in no_device_flag:
            cmd.extend(["--device", args.device])

        print(f"\n{'='*70}")
        print(f"  Step {i}/{len(STEPS)}: {label}")
        print(f"  CMD: {' '.join(cmd)}")
        print(f"{'='*70}\n")

        t0 = time.time()
        ret = subprocess.call(cmd)
        dt = int(time.time() - t0)

        if ret == 0:
            results[name] = "OK"
            print(f"\n  [OK] Step {i}/{len(STEPS)}: {label}  ({dt}s)\n")
        else:
            results[name] = f"FAIL (exit {ret})"
            print(f"\n  [FAIL] Step {i}/{len(STEPS)}: {label}  "
                  f"(exit code {ret}, {dt}s)\n")

    # Summary
    print(f"\n{'='*70}")
    print("  PIPELINE SUMMARY")
    print(f"{'='*70}")
    for name, status in results.items():
        print(f"  {name:22s} {status}")

    # List result files
    results_dir = "results"
    if os.path.isdir(results_dir):
        print(f"\nAll outputs in {results_dir}/ directory:")
        for fname in sorted(os.listdir(results_dir)):
            fpath = os.path.join(results_dir, fname)
            if os.path.isfile(fpath):
                size = os.path.getsize(fpath)
                print(f"  {fname:42s} {size:>10,} bytes")

    failed = [n for n, s in results.items() if "FAIL" in s]
    if failed:
        print(f"\nWARNING: {len(failed)} step(s) failed: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
