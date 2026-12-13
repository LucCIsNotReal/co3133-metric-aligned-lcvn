#!/usr/bin/env bash
set -euo pipefail
cd /content/worldnav
export PYTHONPATH=/content/worldnav
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -rf /tmp/smoke_phase_j
mkdir -p /tmp/smoke_phase_j
python3 -u worldnav/train/train_head_b.py \
  --train-manifest /tmp/phase_j_depth_smoke.jsonl \
  --source-stats worldnav/configs/source_stats_train.json \
  --model-name Qwen/Qwen2.5-VL-3B-Instruct \
  --image-size 392 \
  --depth-root /content/worldnav/data/depth_224 \
  --depth-image-size 224 \
  --temporal-layers 2 \
  --temporal-heads 8 \
  --train-lora \
  --lora-r 16 \
  --lora-alpha 32 \
  --metric-loss \
  --action-loss \
  --frf-loss \
  --frf-weight 0.5 \
  --mirror-prob 0.5 \
  --limit 32 \
  --epochs 1.0 \
  --batch-size 4 \
  --grad-accum 4 \
  --lr 1e-4 \
  --logging-steps 1 \
  --save-steps 100000 \
  --num-workers 2 \
  --output-dir /tmp/smoke_phase_j
echo SMOKE_TRAIN_OK
