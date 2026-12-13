#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
LOG="$ROOT/logs/phase_d_final.log"
STATUS="$ROOT/logs/phase_d_final.status"
export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false

cd "$ROOT"
mkdir -p logs data/manifests data/predictions data/submissions/phase_d configs
exec >>"$LOG" 2>&1

step() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP $*"
    echo "$*" >"$STATUS"
}

step "head_b_tune_infer"
python3 -u worldnav/infer/head_b_infer.py \
    --manifest data/manifests/val_phase_d_tune.jsonl \
    --output data/predictions/head_b_tune.jsonl \
    --checkpoint-dir "$DRIVE/checkpoints/head_b_merged24k" \
    --lora-adapter "$DRIVE/checkpoints/head_a_subset8k" \
    --source-stats configs/source_stats_train.json \
    --batch-size 128

step "tune_postprocess"
python3 -u worldnav/eval/tune_head_b_postprocess.py \
    --reference data/manifests/val_phase_d_tune.jsonl \
    --prediction data/predictions/head_b_tune.jsonl \
    --output configs/postprocess_per_source.json \
    --fast-frechet

step "run_pipeline"
python3 -u worldnav/infer/run_pipeline.py \
    --test-manifest data/manifests/test_with_source.jsonl \
    --train-manifest data/manifests/train.jsonl \
    --checkpoint-dir "$DRIVE/checkpoints/head_b_merged24k" \
    --lora-adapter "$DRIVE/checkpoints/head_a_subset8k" \
    --source-stats configs/source_stats_train.json \
    --postprocess-config configs/postprocess_per_source.json \
    --output-dir data/submissions/phase_d \
    --batch-size 128

step "copy_submissions"
mkdir -p "$DRIVE/submissions"
cp data/submissions/phase_d/test_phase_d_independent.zip "$DRIVE/submissions/"
cp data/submissions/phase_d/test_phase_d_cross_style.zip "$DRIVE/submissions/"
cp data/submissions/phase_d/phase_d_report.json "$DRIVE/submissions/"
cp configs/postprocess_per_source.json "$DRIVE/submissions/"
ls -lh "$DRIVE/submissions/"*phase_d*

step "done"
echo "DONE"
