# 2D Object Detection (VOC / COCO)

Training and evaluation for SSDLite320 and Faster R-CNN (MobileNetV3-Large) on Pascal VOC and COCO.

## Structure

- **src/** — training, evaluation, benchmarks, utilities
- **tests/** — unit tests (metrics)
- **data/** — datasets (VOC, COCO; gitignored)
- **checkpoints/** — saved model checkpoints (e.g. `checkpoints/voc/`; gitignored)
- **results/** — metrics, logs, qualitative visuals (`voc_native.txt`, `qualitative/*.png`, etc.; gitignored)
- **runs/** — per-run artifacts (config, metrics, env; gitignored)
- **docs/** — audit, notes
- **papers/** — references (optional, usually not committed)

Smoke-test detection saves `out_<model>.png` in the current directory.

## Setup

```bash
pip install -r requirements.txt
```

Put Pascal VOC and/or COCO under `data/` (VOC: `data/VOCdevkit/`, COCO: `data/coco/`).

All commands below are run from the **project root**; scripts are invoked as `python -m src.<script>`.

---

## Commands

### Training (VOC 2007+2012 trainval)

```bash
# Both models, 10 epochs (use mps on Apple Silicon, cpu otherwise)
python -m src.train_voc --root data --epochs 10 --device mps

# One model only
python -m src.train_voc --root data --epochs 10 --models fasterrcnn_mbv3_fpn --device mps

# Quick smoke: 1 epoch, 200 images
python -m src.train_voc --root data --epochs 1 --n 200 --device cpu
```

Checkpoints: `checkpoints/voc/ssdlite320_voc.pth`, `checkpoints/voc/fasterrcnn_mnv3_fpn_voc.pth`.  
Faster R-CNN is trained with lower LR (0.001) and gradient clipping to avoid NaN when training from scratch (no COCO detector weights).

### Evaluation

**VOC 2007 test (mAP, P/R/F1):**

```bash
# With VOC-trained checkpoints
python -m src.evaluate_voc_subset --root data --ckpt checkpoints/voc --device cpu

# COCO-pretrained (zero-shot)
python -m src.evaluate_voc_subset --root data --device cpu
```

Results: console + `results/voc_native.txt` + `runs/voc_finetuned_voc/<model>/`.

**COCO val2017 stress test (N=1000, seed=42):**

```bash
python -m src.evaluate_coco_stress --coco_root data/coco --n 1000 --seed 42
python -m src.evaluate_coco_stress --coco_root data/coco --ckpt checkpoints/voc
```

### Benchmarks & analysis

```bash
# Latency / FPS (CPU and MPS)
python -m src.bench_speed

# Model size (params, MB)
python -m src.model_size

# Sensitivity (resolution, score thr, IoU)
python -m src.sensitivity_analysis --root data --n 500
```

### Qualitative results (Image | GT | SSDLite320 | Faster R-CNN)

Requires VOC-trained checkpoints. Output: `results/qualitative/sample_001.png`, …

```bash
python -m src.visualize_voc_qualitative --root data --ckpt checkpoints/voc
python -m src.visualize_voc_qualitative --root data --ckpt checkpoints/voc -n 10 --device cpu
```

### Smoke test (detection on one image)

```bash
python -m src.smoke_test_det
python -m src.smoke_test_det --img path/to/image.jpg --score_thr 0.3
```

Saves `out_<model>.png` in the current directory.

### Tests

```bash
python -m pytest tests/test_metrics.py -v
```

### Stop stuck train/eval

```bash
ps aux | grep -E "train_voc|evaluate_voc"
kill <PID>
# or: pkill -f "train_voc"
```

---

## Requirements

- Python 3.10+ (tested with 3.13)
- PyTorch 2.1+, torchvision 0.16+ (see `requirements.txt`)
- Pascal VOC and/or COCO in `data/`
