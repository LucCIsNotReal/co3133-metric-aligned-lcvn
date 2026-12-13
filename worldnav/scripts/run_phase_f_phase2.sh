#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
OUT="$DRIVE/checkpoints/head_b_e2e_v2_392"
LOG="$ROOT/logs/phase_f_phase2.log"
STATUS="$ROOT/logs/phase_f_phase2.status"
SUBSET="$ROOT/data/manifests/train_balanced48k.jsonl"
export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$ROOT"
mkdir -p logs "$OUT" "$(dirname "$SUBSET")"
exec >>"$LOG" 2>&1

step() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP $*"
    echo "$*" >"$STATUS"
}

step "balanced_subset"
if [ ! -s "$SUBSET" ]; then
    python3 -u worldnav/data/subsample_manifest.py \
        --manifest data/manifests/train.jsonl \
        --output "$SUBSET" \
        --max-per-source 12000 \
        --seed 42
fi

step "train_head_b_392"
python3 -u worldnav/train/train_head_b.py \
    --train-manifest "$SUBSET" \
    --output-dir "$OUT" \
    --lora-adapter "$DRIVE/checkpoints/head_a_subset8k" \
    --init-checkpoint "$DRIVE/checkpoints/head_b_e2e/head_b.pt" \
    --train-lora --lora-r 16 --lora-alpha 32 \
    --source-stats worldnav/configs/source_stats_train.json \
    --image-size 392 --max-seq-len 1024 --max-poses 32 \
    --epochs 1 --batch-size 4 --grad-accum 4 \
    --lr 5e-5 --warmup-steps 200 \
    --metric-loss --action-loss --action-weight 0.5 --endpoint-weight 1.0 \
    --mirror-prob 0.5 \
    --logging-steps 20 --save-steps 1000 --save-total-limit 2 \
    --num-workers 8 --seed 42

step "done"
echo DONE
