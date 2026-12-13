#!/usr/bin/env bash
set -euo pipefail
ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_PROGRESS_BARS=1
cd "$ROOT"
python3 -u worldnav/train/train_head_b.py \
  --model-name Qwen/Qwen2.5-VL-7B-Instruct \
  --train-manifest data/manifests/train.jsonl \
  --output-dir /content/smoke7b \
  --train-lora \
  --lora-r 32 \
  --lora-alpha 64 \
  --grad-checkpoint \
  --source-stats worldnav/configs/source_stats_train.json \
  --image-size 392 \
  --max-seq-len 1024 \
  --max-poses 32 \
  --batch-size 4 \
  --grad-accum 2 \
  --epochs 1 \
  --lr 1e-4 \
  --logging-steps 1 \
  --save-steps 0 \
  --num-workers 0 \
  --limit 64 \
  --metric-loss \
  --action-loss \
  --frf-loss \
  --frf-weight 0.5 \
  --frf-beta 4.0 \
  --mirror-prob 0.5 \
  --init-checkpoint "$DRIVE/checkpoints/head_b_qwen7b_frf/head_b_step2000.pt" \
  --skip-samples 16
