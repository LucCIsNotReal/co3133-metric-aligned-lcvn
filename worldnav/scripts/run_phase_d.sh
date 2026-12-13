#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
LOG="$ROOT/logs/phase_d.log"
STATUS="$ROOT/logs/phase_d.status"
export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false

cd "$ROOT"
mkdir -p logs data/manifests data/predictions data/submissions/phase_d configs
exec >>"$LOG" 2>&1

step() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP $*"
    echo "$*" >"$STATUS"
}

fail() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] FAIL $*"
    echo "FAIL $*" >"$STATUS"
    exit 1
}

wait_pid_file() {
    local pid_file="$1"
    if [[ ! -f "$pid_file" ]]; then
        return 0
    fi
    local pid
    pid=$(cat "$pid_file")
    if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
        echo "waiting for pid $pid"
        while kill -0 "$pid" 2>/dev/null; do
            sleep 20
        done
    fi
}

step "wait_extract"
wait_pid_file logs/extract_train.pid
wait_pid_file logs/extract_val_unseen.pid

train_rows=$(wc -l <data/manifests/train.jsonl)
val_rows=$(wc -l <data/manifests/val_unseen.jsonl)
train_images=$(find data/extracted/train -name 0.jpg | wc -l)
val_images=$(find data/extracted/val_unseen -name 0.jpg | wc -l)
echo "train_rows=$train_rows val_rows=$val_rows train_images=$train_images val_images=$val_images"
[[ "$train_rows" -eq 86439 ]] || fail "train manifest incomplete"
[[ "$val_rows" -eq 4500 ]] || fail "val_unseen manifest incomplete"
[[ "$train_images" -eq 86439 ]] || fail "train images incomplete"
[[ "$val_images" -eq 4500 ]] || fail "val_unseen images incomplete"

step "build_subsets"
python3 -u worldnav/data/subsample_manifest.py \
    --manifest data/manifests/train.jsonl \
    --output data/manifests/train_subset_24k.jsonl \
    --max-per-source 6000 --seed 42
python3 -u worldnav/data/subsample_manifest.py \
    --manifest data/manifests/val_unseen.jsonl \
    --output data/manifests/val_unseen_100.jsonl \
    --limit 100 --seed 42
python3 - <<'PY'
from pathlib import Path
root = Path("data/manifests")
out = root / "val_phase_d_tune.jsonl"
with out.open("w", encoding="utf-8") as handle:
    for name in ("val_seen_strat300.jsonl", "val_unseen_100.jsonl"):
        for line in (root / name).read_text(encoding="utf-8").splitlines():
            if line.strip():
                handle.write(line.strip() + "\n")
print(out, sum(1 for _ in out.open(encoding="utf-8")))
PY

step "build_source_cls_manifest"
python3 -u worldnav/data/build_source_cls_manifest.py \
    --train-manifest data/manifests/train.jsonl \
    --tartan-manifest data/manifests/val_unseen.jsonl \
    --output-train data/manifests/source_cls_train.jsonl \
    --output-val data/manifests/source_cls_val.jsonl \
    --per-source 3000 --val-per-source 300 --seed 42

step "train_source_cls"
mkdir -p "$DRIVE/checkpoints/source_cls_5src"
python3 -u worldnav/train/train_source_cls.py \
    --manifest data/manifests/source_cls_train.jsonl \
    --val-manifest data/manifests/source_cls_val.jsonl \
    --output-dir "$DRIVE/checkpoints/source_cls_5src" \
    --epochs 2 --batch-size 128 --lr 3e-4 --num-workers 8 --seed 42

step "source_cls_test"
python3 -u worldnav/infer/source_cls_infer.py \
    --manifest data/manifests/test.jsonl \
    --output data/manifests/test_with_source.jsonl \
    --checkpoint "$DRIVE/checkpoints/source_cls_5src/source_cls.pt" \
    --batch-size 128 --num-workers 8

step "train_head_b"
mkdir -p "$DRIVE/checkpoints/head_b_merged24k"
python3 -u worldnav/train/train_head_b.py \
    --train-manifest data/manifests/train_subset_24k.jsonl \
    --val-manifest data/manifests/val_seen_strat300.jsonl \
    --output-dir "$DRIVE/checkpoints/head_b_merged24k" \
    --lora-adapter "$DRIVE/checkpoints/head_a_subset8k" \
    --source-stats configs/source_stats_train.json \
    --epochs 1 --batch-size 4 --grad-accum 2 \
    --lr 1e-4 --warmup-steps 100 \
    --logging-steps 20 --save-steps 500 --save-total-limit 2 \
    --num-workers 4 --val-limit 40 --seed 42

step "head_b_tune_infer"
python3 -u worldnav/infer/head_b_infer.py \
    --manifest data/manifests/val_phase_d_tune.jsonl \
    --output data/predictions/head_b_tune.jsonl \
    --checkpoint-dir "$DRIVE/checkpoints/head_b_merged24k" \
    --lora-adapter "$DRIVE/checkpoints/head_a_subset8k" \
    --source-stats configs/source_stats_train.json \
    --batch-size 32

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
    --batch-size 64

step "copy_submissions"
mkdir -p "$DRIVE/submissions"
cp data/submissions/phase_d/test_phase_d_independent.zip "$DRIVE/submissions/"
cp data/submissions/phase_d/test_phase_d_cross_style.zip "$DRIVE/submissions/"
cp data/submissions/phase_d/phase_d_report.json "$DRIVE/submissions/"
ls -lh "$DRIVE/submissions/"*phase_d*

step "done"
echo "DONE"
