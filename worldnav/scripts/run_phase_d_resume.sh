#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
LOG="$ROOT/logs/phase_d_resume.log"
STATUS="$ROOT/logs/phase_d_resume.status"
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
    [[ -f "$pid_file" ]] || return 0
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
val_images=$(find data/extracted/val_unseen -name 0.jpg | wc -l)
test_rows=$(wc -l <data/manifests/test.jsonl)
test_images=$(find data/extracted/test -name 0.jpg | wc -l)
echo "train_rows=$train_rows val_rows=$val_rows val_images=$val_images test_rows=$test_rows test_images=$test_images"
[[ "$train_rows" -eq 86439 ]] || fail "train manifest incomplete"
[[ "$val_rows" -eq 4500 ]] || fail "val_unseen manifest incomplete"
[[ "$val_images" -eq 4500 ]] || fail "val_unseen images incomplete"
[[ "$test_rows" -eq 15303 ]] || fail "test manifest incomplete"
[[ "$test_images" -eq 15303 ]] || fail "test images incomplete"

step "build_tune_manifest"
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

step "source_cls_test"
python3 -u worldnav/infer/source_cls_infer.py \
    --manifest data/manifests/test.jsonl \
    --output data/manifests/test_with_source.jsonl \
    --checkpoint "$DRIVE/checkpoints/source_cls_5src/source_cls.pt" \
    --batch-size 256 --num-workers 8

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
