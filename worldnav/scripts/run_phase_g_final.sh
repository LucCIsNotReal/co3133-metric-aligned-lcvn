#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
CACHE="$DRIVE/cache_preds"
OUT="$DRIVE/submissions/phase_g"
CONFIG="$ROOT/worldnav/configs/postprocess_phase_g.json"
TRIPLETS="$DRIVE/phase_g_test_triplets.json"
LOG="$ROOT/logs/phase_g_final.log"
STATUS="$ROOT/logs/phase_g_final.status"
export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false

cd "$ROOT"
mkdir -p logs "$OUT"
exec >>"$LOG" 2>&1

step() {
    echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] STEP $*"
    echo "$*" >"$STATUS"
}

generate_and_repair() {
    local prefix="$1"
    local override="$2"
    local target="$3"
    step "generate_${prefix}"
    python3 -u worldnav/scripts/generate_phase_g_submission.py \
        --manifest data/manifests/test_with_source.jsonl \
        --cache-dir "$CACHE" \
        --train-manifest data/manifests/train.jsonl \
        --source-stats worldnav/configs/source_stats_train.json \
        --config "$CONFIG" \
        --output-dir "$OUT" \
        --prefix "$prefix" \
        --triplet-cache "$TRIPLETS" \
        --mode-override "$override"
    step "repair_${prefix}"
    python3 -u worldnav/eval/repair_submission.py \
        --input-zip "$OUT/${prefix}.zip" \
        --output-zip "$target" \
        --member test.json \
        --max-hypot 2.45 \
        --max-yaw 6.28
}

step "check_inputs"
test -s "$CONFIG"
for path in \
    "$CACHE/head_b_merged24k_test_with_source_256.npz" \
    "$CACHE/head_b_e2e_test_with_source_256.npz" \
    "$CACHE/head_b_e2e_v2_392_test_392.npz" \
    "$CACHE/head_b_e2e_v2_392_mirror_test_with_source_392.npz"; do
    test -s "$path"
done

generate_and_repair test_phase_g_per_source_optimal none \
    "$DRIVE/submissions/test_phase_g_per_source_optimal_fixed.zip"
generate_and_repair test_phase_g_consensus_tta pool \
    "$DRIVE/submissions/test_phase_g_consensus_tta_fixed.zip"
generate_and_repair test_phase_g_seen_mbr seen_mbr \
    "$DRIVE/submissions/test_phase_g_seen_mbr_fixed.zip"

step "validate"
python3 - <<'PY'
import json, math, zipfile
from pathlib import Path
root = Path("/content/drive/MyDrive/RoboWorld/submissions")
for name in (
    "test_phase_g_per_source_optimal_fixed.zip",
    "test_phase_g_consensus_tta_fixed.zip",
    "test_phase_g_seen_mbr_fixed.zip",
):
    path = root / name
    with zipfile.ZipFile(path) as archive:
        assert archive.namelist() == ["test.json"], archive.namelist()
        payload = json.loads(archive.read("test.json"))
    episodes = payload["episodes"]
    assert len(episodes) == 15303, len(episodes)
    for episode in episodes:
        actions = episode.get("actions")
        assert actions
        for action in actions:
            assert len(action) >= 3
            assert all(math.isfinite(float(value)) for value in action[:3])
    print(json.dumps({"zip": str(path), "episodes": len(episodes)}))
PY

step "sync"
sync

step "done"
echo DONE
