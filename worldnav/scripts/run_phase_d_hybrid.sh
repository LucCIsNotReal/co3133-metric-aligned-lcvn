#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
OUT="$DRIVE/submissions/phase_d_run_hybrid"
LOG="$ROOT/logs/phase_d_hybrid.log"
STATUS="$ROOT/logs/phase_d_hybrid.status"
export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false

cd "$ROOT"
mkdir -p logs "$OUT" "$DRIVE/submissions"
exec >>"$LOG" 2>&1

step() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP $*"
    echo "$*" >"$STATUS"
}

step "run_pipeline"
python3 -u worldnav/infer/run_pipeline.py \
    --test-manifest data/manifests/test_with_source.jsonl \
    --train-manifest data/manifests/train.jsonl \
    --checkpoint-dir "$DRIVE/checkpoints/head_b_merged24k" \
    --lora-adapter "$DRIVE/checkpoints/head_a_subset8k" \
    --source-stats configs/source_stats_train.json \
    --postprocess-config "$DRIVE/checkpoints/head_b_merged24k/postprocess_per_source.json" \
    --output-dir "$OUT" \
    --batch-size 128

step "copy_submissions"
cp "$OUT/test_phase_d_independent.zip" "$DRIVE/submissions/"
cp "$OUT/test_phase_d_cross_style.zip" "$DRIVE/submissions/"
cp "$OUT/phase_d_report.json" "$DRIVE/submissions/"
cp "$DRIVE/checkpoints/head_b_merged24k/postprocess_per_source.json" "$DRIVE/submissions/"
ls -lh "$DRIVE/submissions/"*phase_d*

step "done"
echo "DONE"
