"""
Export SSDLite320 and Faster R-CNN to ONNX format.

Compares serialized sizes: PyTorch state_dict vs ONNX.

Falls back to JIT tracing when ONNX export fails (common for
detection models with dynamic control flow / missing onnxscript).

Usage:
    python -m src.export_onnx
"""

import io
import json
import os
import warnings

import torch
import torchvision

from .utils_refactor import get_env_info


def measure_pt_size(model):
    """Measure PyTorch state_dict serialized size in MB."""
    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.tell() / (1024 ** 2)


def try_onnx_export(model, name, input_tensor, output_dir):
    """
    Attempt ONNX export. Returns (path, size_mb) on success,
    (None, error_str) on failure.
    """
    onnx_path = os.path.join(output_dir, f"{name}.onnx")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            torch.onnx.export(
                model,
                ([input_tensor],),
                onnx_path,
                opset_version=17,
                input_names=["images"],
                output_names=["boxes", "labels", "scores"],
                dynamic_axes={
                    "images": {0: "height", 1: "width"},
                    "boxes": {0: "num_detections"},
                    "labels": {0: "num_detections"},
                    "scores": {0: "num_detections"},
                },
            )
        size = os.path.getsize(onnx_path) / (1024 ** 2)
        return onnx_path, size
    except Exception as e:
        return None, str(e)


class _DetectionWrapper(torch.nn.Module):
    """Wraps a detection model so its output is a tuple (traceable by JIT)."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        out = self.model(images)
        return out[0]["boxes"], out[0]["labels"].float(), out[0]["scores"]


def try_jit_export(model, name, input_tensor, output_dir):
    """
    Attempt TorchScript (JIT trace) export as fallback.
    Wraps detection model output to tuples for traceability.
    Returns (path, size_mb) on success, (None, error_str) on failure.
    """
    jit_path = os.path.join(output_dir, f"{name}.pt")
    try:
        wrapper = _DetectionWrapper(model)
        wrapper.eval()
        with torch.no_grad():
            traced = torch.jit.trace(wrapper, ([input_tensor],))
        torch.jit.save(traced, jit_path)
        size = os.path.getsize(jit_path) / (1024 ** 2)
        return jit_path, size
    except Exception as e:
        return None, str(e)


def export_model(model, name, input_tensor, output_dir):
    """
    Export model — tries ONNX first, then JIT, then reports sizes only.
    """
    model.eval()
    pt_size = measure_pt_size(model)

    result = {
        "model": name,
        "pt_state_dict_MB": round(pt_size, 1),
    }

    # Try ONNX
    onnx_path, onnx_res = try_onnx_export(
        model, name, input_tensor, output_dir)

    if onnx_path is not None:
        result["onnx_MB"] = round(onnx_res, 1)
        result["onnx_path"] = onnx_path
        result["export_format"] = "ONNX"
        result["status"] = "OK"
        return result

    result["onnx_error"] = onnx_res

    # Fallback: JIT trace
    jit_path, jit_res = try_jit_export(
        model, name, input_tensor, output_dir)

    if jit_path is not None:
        result["jit_MB"] = round(jit_res, 1)
        result["jit_path"] = jit_path
        result["export_format"] = "TorchScript"
        result["status"] = "OK (JIT fallback)"
        return result

    result["jit_error"] = jit_res
    result["export_format"] = "none"
    result["status"] = "FAILED (ONNX + JIT)"
    return result


def main():
    output_dir = "results/onnx"
    os.makedirs(output_dir, exist_ok=True)
    lines = []
    results = []

    def log(msg=""):
        print(msg)
        lines.append(msg)

    log(get_env_info())
    log()

    models = [
        ("ssdlite320_mbv3",
         torchvision.models.detection.ssdlite320_mobilenet_v3_large(
             weights=torchvision.models.detection
             .SSDLite320_MobileNet_V3_Large_Weights.DEFAULT),
         torch.rand(3, 320, 320)),
        ("fasterrcnn_mbv3_fpn",
         torchvision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(
             weights=torchvision.models.detection
             .FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT),
         torch.rand(3, 640, 480)),
    ]

    log("Model Export Results")
    log("=" * 60)

    for name, model, dummy_input in models:
        log(f"\nExporting {name}...")
        result = export_model(model, name, dummy_input, output_dir)
        results.append(result)

        log(f"  PyTorch state_dict:  {result['pt_state_dict_MB']:.1f} MB")
        log(f"  Export format:       {result['export_format']}")
        log(f"  Status:              {result['status']}")

        if result.get("onnx_MB") is not None:
            log(f"  ONNX file:           {result['onnx_MB']:.1f} MB")
            log(f"  Saved to:            {result['onnx_path']}")
            ratio = result["onnx_MB"] / result["pt_state_dict_MB"]
            log(f"  Size ratio (ONNX/PT): {ratio:.2f}x")
        elif result.get("jit_MB") is not None:
            log(f"  JIT file:            {result['jit_MB']:.1f} MB")
            log(f"  Saved to:            {result['jit_path']}")
            ratio = result["jit_MB"] / result["pt_state_dict_MB"]
            log(f"  Size ratio (JIT/PT):  {ratio:.2f}x")
            if result.get("onnx_error"):
                onnx_err = result["onnx_error"]
                if len(onnx_err) > 100:
                    onnx_err = onnx_err[:100] + "..."
                log(f"  ONNX failed:         {onnx_err}")
        else:
            if result.get("onnx_error"):
                onnx_err = result["onnx_error"]
                if len(onnx_err) > 100:
                    onnx_err = onnx_err[:100] + "..."
                log(f"  ONNX error:          {onnx_err}")
            if result.get("jit_error"):
                jit_err = result["jit_error"]
                if len(jit_err) > 100:
                    jit_err = jit_err[:100] + "..."
                log(f"  JIT error:           {jit_err}")

    log()
    log("Notes:")
    log("  ONNX / JIT include model architecture + weights (not just state_dict).")
    log("  Detection model ONNX export may fail due to dynamic control flow")
    log("  or missing onnxscript dependency. JIT trace is used as fallback.")
    log("  For production deployment, consider exporting backbone separately")
    log("  or using torch.compile / CoreML tools.")

    with open("results/onnx_export.txt", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nSaved to results/onnx_export.txt")

    with open("results/onnx_export.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Saved to results/onnx_export.json")


if __name__ == "__main__":
    main()
