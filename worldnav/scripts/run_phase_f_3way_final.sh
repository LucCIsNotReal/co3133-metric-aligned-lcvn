#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
OUT="$DRIVE/submissions/phase_f_3way"
LOG="$ROOT/logs/phase_f_3way_final.log"
STATUS="$ROOT/logs/phase_f_3way_final.status"
SEEN_WEIGHT="${SEEN_WEIGHT:?set SEEN_WEIGHT (ckpt2 weight)}"
TARTAN_WEIGHT="${TARTAN_WEIGHT:?set TARTAN_WEIGHT (ckpt1 weight)}"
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
test -s "$DRIVE/cache_preds/head_b_merged24k_test_with_source_256.npz"
test -s "$DRIVE/cache_preds/head_b_e2e_test_with_source_256.npz"
test -s "$DRIVE/cache_preds/head_b_e2e_v2_392_test_392.npz"

step "run_pipeline_3way"
python3 -u worldnav/infer/run_pipeline.py \
    --test-manifest data/manifests/test_with_source.jsonl \
    --train-manifest data/manifests/train.jsonl \
    --checkpoint-dir "$DRIVE/checkpoints/head_b_merged24k" \
    --lora-adapter "$DRIVE/checkpoints/head_a_subset8k" \
    --secondary-checkpoint-dir "$DRIVE/checkpoints/head_b_e2e" \
    --tertiary-checkpoint-dir "$DRIVE/checkpoints/head_b_e2e_v2_392" \
    --primary-cache "$DRIVE/cache_preds/head_b_merged24k_test_with_source_256.npz" \
    --secondary-cache "$DRIVE/cache_preds/head_b_e2e_test_with_source_256.npz" \
    --tertiary-cache "$DRIVE/cache_preds/head_b_e2e_v2_392_test_392.npz" \
    --source-stats worldnav/configs/source_stats_train.json \
    --postprocess-config worldnav/configs/postprocess_phase_f_blend.json \
    --output-dir "$OUT" \
    --submission-prefix test_phase_f_3way \
    --split test \
    --image-size 256 \
    --secondary-image-size 256 \
    --tertiary-image-size 392 \
    --batch-size 64 \
    --weighted-pool --adaptive-pool --hybrid-blend --skip-cross-style \
    --hybrid-pool-weight 0.5 \
    --blend-seen-weight 0.0 \
    --blend-tertiary-seen-weight "$(python3 -c "print(1.0 - float('$SEEN_WEIGHT'))")" \
    --blend-tartan-weight "$TARTAN_WEIGHT" \
    --blend-tertiary-tartan-weight "$(python3 -c "print(1.0 - float('$TARTAN_WEIGHT'))")"

step "finalize"
python3 -u worldnav/scripts/finalize_phase_f.py \
    --input-dir "$OUT" \
    --prefix test_phase_f_3way \
    --variants weighted_pool,hybrid_blend \
    --expected 15303 \
    --max-hypot 2.45 \
    --max-yaw 6.28

step "copy_final"
cp -f "$OUT/test_phase_f_3way_hybrid_blend_fixed.zip" \
    "$DRIVE/submissions/test_phase_f_3way_ensemble_fixed.zip"
sync

step "done"
echo DONE
