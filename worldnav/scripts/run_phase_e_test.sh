#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
OUT="$DRIVE/submissions/phase_e_run_e2e"
LOG="$ROOT/logs/phase_e_test.log"
STATUS="$ROOT/logs/phase_e_test.status"
export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$ROOT"
mkdir -p logs "$OUT" /content/eval
exec >>"$LOG" 2>&1

step() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP $*"
    echo "$*" >"$STATUS"
}

step "run_pipeline"
python3 -u worldnav/infer/run_pipeline.py \
    --test-manifest data/manifests/test_with_source.jsonl \
    --train-manifest data/manifests/train.jsonl \
    --checkpoint-dir "$DRIVE/checkpoints/head_b_e2e" \
    --source-stats worldnav/configs/source_stats_train.json \
    --postprocess-config /content/eval/e2e_tune_best.json \
    --output-dir "$OUT" \
    --split test \
    --pool-alpha 1.0 \
    --batch-size 64

step "finalize"
python3 -u worldnav/scripts/finalize_phase_e.py \
    --input-dir "$OUT" \
    --test-manifest data/manifests/test_with_source.jsonl \
    --expected 15303

step "done"
echo DONE
