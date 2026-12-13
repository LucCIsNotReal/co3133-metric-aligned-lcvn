#!/usr/bin/env bash
set -euo pipefail

ROOT="${WORLDNAV_ROOT:-/content/worldnav}"
DRIVE=/content/drive/MyDrive/RoboWorld
CHECKPOINT="$DRIVE/checkpoints/head_b_qwen3b_phase_k"
WARM_START="$DRIVE/checkpoints/head_b_qwen3b_rgbd_temporal/head_b.pt"
CACHE="$DRIVE/cache_preds"
STATS="$ROOT/worldnav/configs/source_stats_train.json"
LOG="$ROOT/logs/phase_k.log"
STATUS="$ROOT/logs/phase_k.status"
DONE_DIR="$DRIVE/phase_k_done"
TRAIN_TAR="${LCVN_TRAIN_TAR:-/content/train.tar}"
SMOKE_DIR=/tmp/smoke_phase_k
NUM_FUTURE_FRAMES=4
FUTURE_IMAGE_SIZE=168

export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$ROOT"
mkdir -p logs data data/manifests data/extracted "$CHECKPOINT" "$CACHE" "$DONE_DIR"
exec >>"$LOG" 2>&1

on_error() {
    printf 'error: %s\n' "$BASH_COMMAND" >"$STATUS"
}
trap on_error ERR

step() {
    printf '[%s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
    printf '%s\n' "$*" >"$STATUS"
}

run_step() {
    local name="$1"
    shift
    if [[ -f "$DONE_DIR/$name.done" ]]; then
        printf 'SKIP_DONE %s\n' "$name"
        return
    fi
    step "running:$name"
    "$@"
    touch "$DONE_DIR/$name.done"
    step "done:$name"
}

patch_peft() {
    python3 -u worldnav/scripts/patch_peft_torchao.py
}

manifest_has_future_frames() {
    python3 - <<'PY'
import json
from pathlib import Path

path = Path("data/manifests/train.jsonl")
if not path.exists():
    raise SystemExit(1)
with path.open(encoding="utf-8") as handle:
    for line in handle:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("future_image_paths"):
            raise SystemExit(0)
raise SystemExit(1)
PY
}

extract_future_frames() {
    test -s "$TRAIN_TAR"
    python3 -u worldnav/data/prepare_lcvn.py \
        --tar "$TRAIN_TAR" \
        --split train \
        --output-root data/extracted \
        --manifest data/manifests/train.jsonl \
        --source-stats "$STATS" \
        --extract-future-frames \
        --num-future-frames "$NUM_FUTURE_FRAMES" \
        --future-image-size "$FUTURE_IMAGE_SIZE"
}

ensure_future_frames() {
    if manifest_has_future_frames; then
        printf 'FUTURE_FRAMES_PRESENT\n'
        return
    fi
    step "extract_future_frames"
    extract_future_frames
    manifest_has_future_frames
}

train_args() {
    cat <<EOF
--train-manifest data/manifests/train.jsonl
--val-manifest data/manifests/val_seen_groups100.jsonl
--val-unseen-manifest data/manifests/val_unseen_groups100.jsonl
--source-stats $STATS
--model-name Qwen/Qwen2.5-VL-3B-Instruct
--image-size 392
--temporal-layers 2
--temporal-heads 8
--train-lora
--lora-r 16
--lora-alpha 32
--vision-lora
--vision-lora-blocks 4
--use-future-frames
--num-future-frames $NUM_FUTURE_FRAMES
--future-image-size $FUTURE_IMAGE_SIZE
--world-loss-weight 0.2
--world-dim 0
--use-flow-refiner
--flow-loss-weight 0.1
--flow-hidden-dim 256
--flow-steps 8
--metric-loss
--action-loss
--frf-loss
--frf-weight 0.5
--mirror-prob 0.5
--eval-every-steps 500
--early-stop-patience 2
--save-steps 500
EOF
}

smoke_test() {
    local extra=(--limit 32 --val-limit 8 --epochs 1.0 --batch-size 2 --grad-accum 8 --grad-checkpoint)
    local warm=()
    if [[ -s "$WARM_START" ]]; then
        warm=(--init-checkpoint "$WARM_START")
    fi
    rm -rf "$SMOKE_DIR"
    # shellcheck disable=SC2046
    python3 -u worldnav/train/train_head_b.py \
        $(train_args) \
        "${extra[@]}" \
        "${warm[@]}" \
        --output-dir "$SMOKE_DIR"
    test -s "$SMOKE_DIR/head_b.pt"
    rm -rf "$SMOKE_DIR"
    step "smoke_done"
}

train_phase_k() {
    local resume_args=()
    local latest
    latest="$(python3 -c 'from transformers.trainer_utils import get_last_checkpoint; import sys; print(get_last_checkpoint(sys.argv[1]) or "")' "$CHECKPOINT")"
    if [[ -n "$latest" ]]; then
        resume_args=(--resume "$latest")
        printf 'RESUMING_FROM %s\n' "$latest"
    elif [[ -s "$CHECKPOINT/head_b.pt" ]]; then
        resume_args=(--init-checkpoint "$CHECKPOINT/head_b.pt")
        printf 'INITIALIZING_FROM %s/head_b.pt\n' "$CHECKPOINT"
    elif [[ -s "$WARM_START" ]]; then
        resume_args=(--init-checkpoint "$WARM_START")
        printf 'WARM_START_FROM %s\n' "$WARM_START"
    fi
    # shellcheck disable=SC2046
    python3 -u worldnav/train/train_head_b.py \
        $(train_args) \
        --epochs 2.0 \
        --batch-size 4 \
        --grad-accum 8 \
        --lr 5e-5 \
        "${resume_args[@]}" \
        --output-dir "$CHECKPOINT"
    test -s "$CHECKPOINT/head_b.pt"
}

cache_one() {
    local checkpoint_file="$1"
    local manifest="$2"
    local output="$3"
    if [[ -s "$output" ]]; then
        printf 'CACHE_EXISTS %s\n' "$output"
        return
    fi
    python3 -u worldnav/infer/cache_predictions.py \
        --manifest "$manifest" \
        --checkpoint-dir "$CHECKPOINT" \
        --checkpoint-file "$checkpoint_file" \
        --model-name Qwen/Qwen2.5-VL-3B-Instruct \
        --source-stats "$STATS" \
        --output-npz "$output" \
        --image-size 392 \
        --batch-size 8 \
        --chunk-size 300 \
        --flow-samples 8
}

cache_predictions() {
    test -s "$CHECKPOINT/head_b.pt"
    local tag
    for tag in best_seen best_unseen; do
        local checkpoint_file="$CHECKPOINT/$tag.pt"
        test -s "$checkpoint_file"
        cache_one "$checkpoint_file" data/manifests/val_seen_groups100.jsonl \
            "$CACHE/head_b_phase_k_${tag}_val_seen_392.npz"
        cache_one "$checkpoint_file" data/manifests/val_unseen_groups100.jsonl \
            "$CACHE/head_b_phase_k_${tag}_val_unseen_392.npz"
        cache_one "$checkpoint_file" data/manifests/test_with_source.jsonl \
            "$CACHE/head_b_phase_k_${tag}_test_with_source_392.npz"
    done
    for tag in best_seen best_unseen; do
        test -s "$CACHE/head_b_phase_k_${tag}_val_seen_392.npz"
        test -s "$CACHE/head_b_phase_k_${tag}_val_unseen_392.npz"
        test -s "$CACHE/head_b_phase_k_${tag}_test_with_source_392.npz"
    done
}

for manifest in \
    data/manifests/train.jsonl \
    data/manifests/val_seen_groups100.jsonl \
    data/manifests/val_unseen_groups100.jsonl \
    data/manifests/test_with_source.jsonl; do
    test -s "$manifest"
done
test -d /content/drive/MyDrive

step "running:patch_peft"
patch_peft
run_step extract_future_frames ensure_future_frames
run_step smoke_test smoke_test
run_step train_phase_k train_phase_k
run_step prediction_caches cache_predictions
step done
printf 'PHASE_K_DONE\n'
