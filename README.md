# MetricRoadVQA

Code for constructing MetricRoadVQA from Rope3D annotations and training Geometry-Aware Resampling (GAR) models. This directory contains code and question templates only. Raw Rope3D data, generated QA annotations/images, model weights, experiment outputs, and private working notes are not bundled.

## Layout

```text
data/
  build_rope3d_qa.py       Construct QA, marked images, SFT files and object-ID maps
  qa_templates.json       Question phrasing banks
  build_warped_images.py  Prepare vertical Log-Z glance images for GAR-VH
  build_id_box_map.py     Optional legacy ID-map reconstruction utility
scripts/
  train.py               Qwen2.5-VL baseline and GAR training
  test.py                Qwen inference followed by automatic scoring
gar/
  gar.py                 gar_v(), gar_h(), attention aggregation and rendering
  height_map.py          Calibration and ground-plane loading
  qa_prompt.py           Shared prompt conventions
  gp_rope.py             Optional geometry-RoPE dependency
  modules/lora.py        LoRA modules
  llm/qwen_vl.py         Qwen model loader
```

## Installation and external inputs

Python 3.10 is recommended. The original Qwen experiments used PyTorch 2.1.2 and Transformers 4.51.3; install a PyTorch build compatible with your GPU and CUDA installation before installing remaining dependencies.

```bash
pip install -r requirements.txt
export ROPE3D_ROOT=/path/to/Rope3D_data
export METRICROAD_IMAGE_POOL=/path/to/image_pool
```

## Construct the dataset

Run from this repository directory:

```bash
python data/build_rope3d_qa.py \
  --train-imgs 12000 --val-imgs 4676 \
  --target-train 45000 --target-test 8000 --seed 0
```

## Prepare GAR inputs

GAR-VH uses a pre-rendered vertical Log-Z image for its attention glance. Generate it after dataset construction:

```bash
python data/build_warped_images.py --workers 4
```

This reads the source images, calibration and the generated object-ID map, and writes local glance images under `data/MetricRoadVQA/warped/`. GAR then performs question-conditioned horizontal allocation online. The baseline uses the marked images directly. GAR-H uses `--gar-h` and does not need vertical glance images.

## Train Qwen baseline or GAR

```bash
# Four GPUs, microbatch 1 per GPU, accumulation 8, effective batch 32.

# baseline
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --epochs 2 --accum 8 --seed 0 --gpus 4 \
  --out outputs/qwen3b_baseline

# GAR
CUDA_VISIBLE_DEVICES=0,1,2,3 python scripts/train.py \
  --model /path/to/Qwen2.5-VL-3B-Instruct --gar-vh \
  --epochs 2 --accum 8 --seed 0 --gpus 4 \
  --out outputs/qwen3b_gar_vh
```

## Inference and scoring

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/test.py \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --lora outputs/qwen3b_gar_vh/lora_ep2.pt --gar-vh \
  --nshards 1 --shard 0 --out outputs/eval_gar_vh
```
