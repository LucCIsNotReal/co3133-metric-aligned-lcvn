#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
CKPT="$DRIVE/checkpoints/head_b_e2e_v2_392"
CACHE_DIR="$DRIVE/cache_preds"
VAL_OUT="$DRIVE/val_phase_f/ckpt3"
TEST_OUT="$DRIVE/phase_f_3way_ckpt3_cache"
LOG="$ROOT/logs/phase_f_3way_prep.log"
STATUS="$ROOT/logs/phase_f_3way_prep.status"
export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$ROOT"
mkdir -p logs "$CACHE_DIR" "$VAL_OUT" "$TEST_OUT"
exec >>"$LOG" 2>&1

step() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP $*"
    echo "$*" >"$STATUS"
}

run_val() {
    local split="$1"
    local manifest="$2"
    local cache="$3"
    step "cache_${split}"
    python3 -u worldnav/infer/run_pipeline.py \
        --test-manifest "$manifest" \
        --train-manifest data/manifests/train.jsonl \
        --checkpoint-dir "$CKPT" \
        --primary-cache "$cache" \
        --source-stats worldnav/configs/source_stats_train.json \
        --postprocess-config worldnav/configs/postprocess_phase_f_blend.json \
        --output-dir "$VAL_OUT" \
        --submission-prefix "ckpt3_${split}" \
        --split "$split" \
        --image-size 392 \
        --batch-size 64 \
        --weighted-pool --adaptive-pool --skip-cross-style
    step "score_${split}"
    python3 -u worldnav/eval/local_scorer.py \
        --reference "$manifest" \
        --prediction "$VAL_OUT/ckpt3_${split}_weighted_pool.json" \
        --split "$split" \
        --fast-frechet \
        --output "$VAL_OUT/ckpt3_${split}_weighted_pool_score.json"
}

step "check_checkpoint"
test -s "$CKPT/head_b.pt"

run_val val_seen data/manifests/val_seen_groups100.jsonl \
    "$CACHE_DIR/head_b_e2e_v2_392_val_seen_392.npz"
run_val val_unseen data/manifests/val_unseen_groups100.jsonl \
    "$CACHE_DIR/head_b_e2e_v2_392_val_unseen_392.npz"

step "cache_test"
python3 -u worldnav/infer/run_pipeline.py \
    --test-manifest data/manifests/test_with_source.jsonl \
    --train-manifest data/manifests/train.jsonl \
    --checkpoint-dir "$CKPT" \
    --primary-cache "$CACHE_DIR/head_b_e2e_v2_392_test_392.npz" \
    --source-stats worldnav/configs/source_stats_train.json \
    --postprocess-config worldnav/configs/postprocess_phase_f_blend.json \
    --output-dir "$TEST_OUT" \
    --submission-prefix test_phase_f_ckpt3 \
    --split test \
    --image-size 392 \
    --batch-size 64 \
    --weighted-pool --adaptive-pool --skip-cross-style

step "done"
echo DONE
