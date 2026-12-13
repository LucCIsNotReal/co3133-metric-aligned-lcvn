#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
OUTPUT="$DRIVE/checkpoints/head_b_qwen7b_frf"
INIT="$OUTPUT/head_b_step2000.pt"
BATCH="${1:-4}"
ACCUM="${2:-4}"
SKIP="${3:-32000}"
SAVE_STEPS="${4:-250}"
LOG="$ROOT/logs/phase_h_train.log"
STATUS="$ROOT/logs/phase_h_train.status"

export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HUB_DISABLE_PROGRESS_BARS=1

cd "$ROOT"
mkdir -p logs "$OUTPUT" "$DRIVE/artifacts/phase_h"
exec >>"$LOG" 2>&1

step() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP $*"
    echo "$*" >"$STATUS"
}

step "patch_peft"
python3 -u worldnav/scripts/patch_peft_torchao.py

step "check_manifest"
test "$(wc -l < data/manifests/train.jsonl)" -eq 86439
test -s worldnav/configs/source_stats_train.json
test -s "$INIT"

step "resume_7b_batch${BATCH}_accum${ACCUM}_skip${SKIP}"
python3 -u worldnav/train/train_head_b.py \
    --model-name Qwen/Qwen2.5-VL-7B-Instruct \
    --train-manifest data/manifests/train.jsonl \
    --output-dir "$OUTPUT" \
    --train-lora \
    --lora-r 32 \
    --lora-alpha 64 \
    --grad-checkpoint \
    --source-stats worldnav/configs/source_stats_train.json \
    --image-size 392 \
    --max-seq-len 1024 \
    --max-poses 32 \
    --batch-size "$BATCH" \
    --grad-accum "$ACCUM" \
    --epochs 1 \
    --lr 1e-4 \
    --logging-steps 20 \
    --save-steps "$SAVE_STEPS" \
    --save-total-limit 3 \
    --num-workers 4 \
    --metric-loss \
    --action-loss \
    --frf-loss \
    --frf-weight 0.5 \
    --frf-beta 4.0 \
    --mirror-prob 0.5 \
    --init-checkpoint "$INIT" \
    --skip-samples "$SKIP"

step "done"
echo TRAIN_DONE
