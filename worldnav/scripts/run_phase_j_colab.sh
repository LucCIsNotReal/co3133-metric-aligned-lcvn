#!/usr/bin/env bash
set -euo pipefail

ROOT="${WORLDNAV_ROOT:-/content/worldnav}"
DRIVE=/content/drive/MyDrive/RoboWorld
DEPTH_ROOT="$ROOT/data/depth_224"
CHECKPOINT="$DRIVE/checkpoints/head_b_qwen3b_rgbd_temporal"
CACHE="$DRIVE/cache_preds"
STATS="$ROOT/worldnav/configs/source_stats_train.json"
LOG="$ROOT/logs/phase_j.log"
STATUS="$ROOT/logs/phase_j.status"
DONE_DIR="$DRIVE/phase_j_done"

export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$ROOT"
mkdir -p logs data "$DEPTH_ROOT" "$CHECKPOINT" "$CACHE" "$DONE_DIR"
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

generate_depth() {
    python3 -u worldnav/scripts/generate_depth_maps.py \
        --manifests \
        data/manifests/train.jsonl \
        data/manifests/val_seen_groups100.jsonl \
        data/manifests/val_unseen_groups100.jsonl \
        data/manifests/test_with_source.jsonl \
        --output-dir "$DEPTH_ROOT" \
        --depth-size 224 \
        --batch-size 64 \
        --num-workers 4
}

train_rgbd() {
    local latest
    local resume_args=()
    latest="$(python3 -c 'from transformers.trainer_utils import get_last_checkpoint; import sys; print(get_last_checkpoint(sys.argv[1]) or "")' "$CHECKPOINT")"
    if [[ -n "$latest" ]]; then
        resume_args=(--resume "$latest")
        printf 'RESUMING_FROM %s\n' "$latest"
    elif [[ -s "$CHECKPOINT/head_b.pt" ]]; then
        resume_args=(--init-checkpoint "$CHECKPOINT/head_b.pt")
        printf 'INITIALIZING_FROM %s/head_b.pt\n' "$CHECKPOINT"
    fi
    python3 -u worldnav/train/train_head_b.py \
        --train-manifest data/manifests/train.jsonl \
        --val-manifest data/manifests/val_seen_groups100.jsonl \
        --source-stats "$STATS" \
        --model-name Qwen/Qwen2.5-VL-3B-Instruct \
        --image-size 392 \
        --depth-root "$DEPTH_ROOT" \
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
        --epochs 1.0 \
        --batch-size 4 \
        --grad-accum 4 \
        --lr 1e-4 \
        --save-steps 500 \
        --output-dir "$CHECKPOINT" \
        ${resume_args[@]+"${resume_args[@]}"}
}

cache_one() {
    local tag="$1"
    local manifest="$2"
    local mirror="$3"
    local output="$CACHE/head_b_qwen3b_rgbd_${tag}_392.npz"
    local extra=()
    if [[ "$mirror" -eq 1 ]]; then
        output="$CACHE/head_b_qwen3b_rgbd_mirror_${tag}_392.npz"
        extra+=(--mirror-tta)
    fi
    if [[ -s "$output" ]]; then
        printf 'CACHE_EXISTS %s\n' "$output"
        return
    fi
    python3 -u worldnav/infer/cache_predictions.py \
        --manifest "$manifest" \
        --checkpoint-dir "$CHECKPOINT" \
        --model-name Qwen/Qwen2.5-VL-3B-Instruct \
        --source-stats "$STATS" \
        --output-npz "$output" \
        --image-size 392 \
        --depth-root "$DEPTH_ROOT" \
        --depth-image-size 224 \
        --batch-size 16 \
        --chunk-size 500 \
        ${extra[@]+"${extra[@]}"}
}

cache_predictions() {
    test -s "$CHECKPOINT/head_b.pt"
    cache_one val_seen data/manifests/val_seen_groups100.jsonl 0
    cache_one val_seen data/manifests/val_seen_groups100.jsonl 1
    cache_one val_unseen data/manifests/val_unseen_groups100.jsonl 0
    cache_one val_unseen data/manifests/val_unseen_groups100.jsonl 1
    cache_one test_with_source data/manifests/test_with_source.jsonl 0
    cache_one test_with_source data/manifests/test_with_source.jsonl 1
    test -s "$CACHE/head_b_qwen3b_rgbd_val_seen_392.npz"
    test -s "$CACHE/head_b_qwen3b_rgbd_mirror_val_seen_392.npz"
    test -s "$CACHE/head_b_qwen3b_rgbd_val_unseen_392.npz"
    test -s "$CACHE/head_b_qwen3b_rgbd_mirror_val_unseen_392.npz"
    test -s "$CACHE/head_b_qwen3b_rgbd_test_with_source_392.npz"
    test -s "$CACHE/head_b_qwen3b_rgbd_mirror_test_with_source_392.npz"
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
step "running:depth_maps"
generate_depth
run_step train_rgbd train_rgbd
run_step prediction_caches cache_predictions
step done
printf 'PHASE_J_DONE\n'
