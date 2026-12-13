#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
CACHE="$DRIVE/cache_preds"
CKPT="$DRIVE/checkpoints/head_b_qwen7b_frf"
SUB="$DRIVE/submissions/phase_h"
ART="$DRIVE/artifacts/phase_h"
CONFIG="$ROOT/worldnav/configs/postprocess_phase_h.json"
TRIPLETS="$DRIVE/phase_g_test_triplets.json"
STATS="$ROOT/worldnav/configs/source_stats_train.json"
LOG="$ROOT/logs/phase_h_full.log"
STATUS="$ROOT/logs/phase_h_full.status"

export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$ROOT"
mkdir -p logs "$SUB" "$ART" "$CACHE"
exec >>"$LOG" 2>&1

step() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP $*"
    echo "$*" >"$STATUS"
}

cache_7b() {
    local tag="$1"
    local manifest="$2"
    local mirror="$3"
    local suffix="392"
    local output="$CACHE/head_b_qwen7b_${tag}_${suffix}.npz"
    local extra=()
    if [ "$mirror" -eq 1 ]; then
        output="$CACHE/head_b_qwen7b_mirror_${tag}_${suffix}.npz"
        extra+=(--mirror-tta)
    fi
    if [ -s "$output" ]; then
        echo "CACHE_EXISTS $output"
        return
    fi
    step "cache_7b_${tag}_mirror${mirror}"
    python3 -u worldnav/infer/cache_predictions.py \
        --manifest "$manifest" \
        --checkpoint-dir "$CKPT" \
        --model-name Qwen/Qwen2.5-VL-7B-Instruct \
        --source-stats "$STATS" \
        --output-npz "$output" \
        --image-size 392 \
        --batch-size 4 \
        --chunk-size 500 \
        ${extra[@]+"${extra[@]}"}
}

step "patch_peft"
python3 -u worldnav/scripts/patch_peft_torchao.py

step "check_inputs"
test -s "$CKPT/head_b.pt"
for path in \
    data/manifests/train.jsonl \
    data/manifests/val_seen_groups100.jsonl \
    data/manifests/val_unseen_groups100.jsonl \
    data/manifests/test_with_source.jsonl \
    "$CACHE/head_b_e2e_v2_392_val_seen_392.npz" \
    "$CACHE/head_b_e2e_v2_392_val_unseen_392.npz" \
    "$CACHE/head_b_e2e_v2_392_test_392.npz"; do
    test -s "$path"
done

cache_7b val_seen data/manifests/val_seen_groups100.jsonl 0
cache_7b val_seen data/manifests/val_seen_groups100.jsonl 1
cache_7b val_unseen data/manifests/val_unseen_groups100.jsonl 0
cache_7b val_unseen data/manifests/val_unseen_groups100.jsonl 1
cache_7b test_with_source data/manifests/test_with_source.jsonl 0
cache_7b test_with_source data/manifests/test_with_source.jsonl 1

step "tune"
python3 -u worldnav/scripts/tune_phase_h_per_source.py \
    --val-seen data/manifests/val_seen_groups100.jsonl \
    --val-unseen data/manifests/val_unseen_groups100.jsonl \
    --cache-dir "$CACHE" \
    --train-manifest data/manifests/train.jsonl \
    --source-stats "$STATS" \
    --output-config "$CONFIG" \
    --output-report "$ART/phase_h_tune_report.json"

step "evaluate_cross_scale"
python3 -u worldnav/scripts/evaluate_phase_h.py \
    --val-seen data/manifests/val_seen_groups100.jsonl \
    --val-unseen data/manifests/val_unseen_groups100.jsonl \
    --cache-dir "$CACHE" \
    --train-manifest data/manifests/train.jsonl \
    --source-stats "$STATS" \
    --config "$CONFIG" \
    --mode-override none \
    --output "$ART/phase_h_metrics_cross_scale.json"

step "evaluate_tta_support"
python3 -u worldnav/scripts/evaluate_phase_h.py \
    --val-seen data/manifests/val_seen_groups100.jsonl \
    --val-unseen data/manifests/val_unseen_groups100.jsonl \
    --cache-dir "$CACHE" \
    --train-manifest data/manifests/train.jsonl \
    --source-stats "$STATS" \
    --config "$CONFIG" \
    --mode-override tta_support \
    --output "$ART/phase_h_metrics_tta_support.json"

generate_and_repair() {
    local prefix="$1"
    local override="$2"
    local target="$3"
    step "generate_${prefix}"
    python3 -u worldnav/scripts/generate_phase_h_submission.py \
        --manifest data/manifests/test_with_source.jsonl \
        --cache-dir "$CACHE" \
        --train-manifest data/manifests/train.jsonl \
        --source-stats "$STATS" \
        --config "$CONFIG" \
        --output-dir "$SUB" \
        --prefix "$prefix" \
        --triplet-cache "$TRIPLETS" \
        --mode-override "$override"
    step "repair_${prefix}"
    python3 -u worldnav/eval/repair_submission.py \
        --input-zip "$SUB/${prefix}.zip" \
        --output-zip "$target" \
        --member test.json \
        --max-hypot 2.45 \
        --max-yaw 6.28
}

generate_and_repair test_phase_h_cross_scale none \
    "$DRIVE/submissions/test_phase_h_cross_scale_fixed.zip"
generate_and_repair test_phase_h_7b_tta_support tta_support \
    "$DRIVE/submissions/test_phase_h_7b_tta_support_fixed.zip"

step "validate_zips"
python3 -u worldnav/scripts/validate_phase_h_zips.py \
    --zip "$DRIVE/submissions/test_phase_h_cross_scale_fixed.zip" \
    --zip "$DRIVE/submissions/test_phase_h_7b_tta_support_fixed.zip" \
    --output "$ART/phase_h_zip_check.json"

step "collect_artifacts"
cp "$CONFIG" "$ART/postprocess_phase_h.json"
cp "$ART/phase_h_tune_report.json" "$ART/phase_h_metrics.json"
python3 - <<'PY'
import json
from pathlib import Path
art = Path('/content/drive/MyDrive/RoboWorld/artifacts/phase_h')
cross = json.loads((art / 'phase_h_metrics_cross_scale.json').read_text())
tta = json.loads((art / 'phase_h_metrics_tta_support.json').read_text())
order = ('recon', 'sacson', 'scand', 'stanford', 'tartan_drive')
header = ('source', 'split', 'sr', 'ate', 'rpe', 'frf', 'htf', 'score')
lines = ['\t'.join(header)]
for name, payload in (('cross_scale', cross), ('7b_tta_support', tta)):
    for source in order:
        row = payload[source]
        lines.append('\t'.join([f'{name}:{source}', row['split']] + [str(row[key]) for key in header[2:]]))
(art / 'phase_h_metrics_table.tsv').write_text('\n'.join(lines) + '\n')
print('\n'.join(lines))
PY

step "done"
echo FULL_DONE
