#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
OUT="$DRIVE/submissions/phase_f_blend"
LOG="$ROOT/logs/phase_f_test.log"
STATUS="$ROOT/logs/phase_f_test.status"
PRIMARY_CACHE="$DRIVE/cache_preds/head_b_e2e_test_with_source_256.npz"
SECONDARY_CACHE="$DRIVE/cache_preds/head_b_merged24k_test_with_source_256.npz"
export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$ROOT"
mkdir -p logs "$OUT"
exec >>"$LOG" 2>&1

step() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP $*"
    echo "$*" >"$STATUS"
}

step "check_caches"
test -s "$PRIMARY_CACHE"
test -s "$SECONDARY_CACHE"

step "run_pipeline"
python3 -u worldnav/infer/run_pipeline.py \
    --test-manifest data/manifests/test_with_source.jsonl \
    --train-manifest data/manifests/train.jsonl \
    --checkpoint-dir "$DRIVE/checkpoints/head_b_e2e" \
    --secondary-checkpoint-dir "$DRIVE/checkpoints/head_b_merged24k" \
    --secondary-lora-adapter "$DRIVE/checkpoints/head_a_subset8k" \
    --primary-cache "$PRIMARY_CACHE" \
    --secondary-cache "$SECONDARY_CACHE" \
    --source-stats worldnav/configs/source_stats_train.json \
    --postprocess-config worldnav/configs/postprocess_phase_f_blend.json \
    --output-dir "$OUT" \
    --submission-prefix test_phase_f_blend \
    --split test \
    --image-size 256 \
    --batch-size 64 \
    --weighted-pool --adaptive-pool --hybrid-blend \
    --hybrid-pool-weight 0.5 \
    --blend-seen-weight 1.0 \
    --blend-tartan-weight 0.7

step "finalize"
python3 -u worldnav/scripts/finalize_phase_f.py \
    --input-dir "$OUT" \
    --prefix test_phase_f_blend \
    --variants independent,weighted_pool,hybrid_blend \
    --expected 15303

step "done"
echo DONE
