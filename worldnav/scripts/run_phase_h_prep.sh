#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
CACHE="$DRIVE/cache_preds"
STATS="$ROOT/worldnav/configs/source_stats_train.json"
LOG="$ROOT/logs/phase_h_prep.log"
STATUS="$ROOT/logs/phase_h_prep.status"

export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false

cd "$ROOT"
mkdir -p logs data/manifests data/extracted data/predictions "$CACHE"
exec >>"$LOG" 2>&1

step() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP $*"
    echo "$*" >"$STATUS"
}

wait_for_downloads() {
    step "wait_for_downloads"
    while pgrep -f 'wget.*fly1113/LCVN' >/dev/null 2>&1; do
        sleep 30
    done
    python3 - <<'PY'
from pathlib import Path
expected = {
    '/content/train.tar': 57581035520,
    '/content/val_seen.tar': 7409704960,
    '/content/val_unseen.tar': 20311838720,
}
for name, size in expected.items():
    path = Path(name)
    actual = path.stat().st_size if path.exists() else -1
    print(name, actual, flush=True)
    if actual != size:
        raise SystemExit(f'incomplete download: {name}: {actual} != {size}')
PY
}

prepare_split() {
    local split="$1"
    local tar="/content/${split}.tar"
    local manifest="data/manifests/${split}.jsonl"
    local expected="$2"
    step "prepare_${split}"
    if [ "$(wc -l <"$manifest" 2>/dev/null || echo 0)" -ne "$expected" ]; then
        rm -f "$manifest"
        python3 -u worldnav/data/prepare_lcvn.py \
            --tar "$tar" \
            --split "$split" \
            --output-root data/extracted \
            --manifest "$manifest" \
            --source-stats "$STATS"
    fi
    test "$(wc -l <"$manifest")" -eq "$expected"
}

step "check_caches"
for path in \
    "$CACHE/head_b_e2e_v2_392_val_seen_392.npz" \
    "$CACHE/head_b_e2e_v2_392_val_unseen_392.npz" \
    "$CACHE/head_b_merged24k_test_with_source_256.npz"; do
    test -s "$path"
done

wait_for_downloads
prepare_split train 86439
prepare_split val_seen 10806
prepare_split val_unseen 4500

step "rebuild_small_manifests"
python3 -u worldnav/data/rebuild_phase_h_manifests.py \
    --mode subset \
    --manifest data/manifests/val_seen.jsonl \
    --cache "$CACHE/head_b_e2e_v2_392_val_seen_392.npz" \
    --output data/manifests/val_seen_groups100.jsonl
python3 -u worldnav/data/rebuild_phase_h_manifests.py \
    --mode subset \
    --manifest data/manifests/val_unseen.jsonl \
    --cache "$CACHE/head_b_e2e_v2_392_val_unseen_392.npz" \
    --output data/manifests/val_unseen_groups100.jsonl

step "prepare_test"
if [ "$(wc -l < data/manifests/test.jsonl 2>/dev/null || echo 0)" -ne 15303 ]; then
    rm -f data/manifests/test.jsonl
    python3 -u worldnav/data/prepare_test.py \
        --zip "$DRIVE/Datasets/worldnav_test.zip" \
        --output-root data/extracted \
        --manifest data/manifests/test.jsonl
fi
python3 -u worldnav/data/rebuild_phase_h_manifests.py \
    --mode test \
    --manifest data/manifests/test.jsonl \
    --cache "$CACHE/head_b_merged24k_test_with_source_256.npz" \
    --output data/manifests/test_with_source.jsonl

step "verify"
python3 - <<'PY'
import json
from collections import Counter
from pathlib import Path
for name, expected in (
    ('train.jsonl', 86439),
    ('val_seen.jsonl', 10806),
    ('val_unseen.jsonl', 4500),
    ('val_seen_groups100.jsonl', 300),
    ('val_unseen_groups100.jsonl', 300),
    ('test.jsonl', 15303),
    ('test_with_source.jsonl', 15303),
):
    path = Path('data/manifests') / name
    rows = [json.loads(line) for line in path.open(encoding='utf-8') if line.strip()]
    assert len(rows) == expected, (name, len(rows), expected)
    print(name, len(rows), dict(Counter(str(row.get('source')) for row in rows)), flush=True)
PY

step "done"
echo PREP_DONE
