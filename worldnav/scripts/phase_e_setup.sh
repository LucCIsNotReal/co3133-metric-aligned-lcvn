#!/usr/bin/env bash
set -euo pipefail

ROOT=/content/worldnav
DRIVE=/content/drive/MyDrive/RoboWorld
OUT="$DRIVE/submissions/phase_e_run_e2e"
export PYTHONPATH="$ROOT"
export TOKENIZERS_PARALLELISM=false

cd "$ROOT"
mkdir -p data/manifests data/extracted worldnav/data/extracted logs "$OUT" /content/eval

python3 - <<'PY'
from pathlib import Path
path = Path("/usr/local/lib/python3.13/dist-packages/peft/import_utils.py")
text = path.read_text()
old = """    if torchao_version < TORCHAO_MINIMUM_VERSION:
        raise ImportError(
            f\"Found an incompatible version of torchao. Found version {torchao_version}, \"
            f\"but only versions above {TORCHAO_MINIMUM_VERSION} are supported\"
        )
    return True"""
new = """    if torchao_version < TORCHAO_MINIMUM_VERSION:
        return False
    return True"""
if old in text:
    path.write_text(text.replace(old, new, 1))
PY

if [ ! -f /content/train.tar ]; then
    curl -L --retry 5 --retry-delay 5 -C - \
        -o /content/train.tar \
        https://huggingface.co/datasets/fly1113/LCVN/resolve/main/train.tar
fi

if [ "$(wc -l < data/manifests/train.jsonl 2>/dev/null || echo 0)" -ne 86439 ]; then
    rm -f data/manifests/train.jsonl
    python3 -u worldnav/data/prepare_lcvn.py \
        --tar /content/train.tar \
        --split train \
        --no-images \
        --source-stats worldnav/configs/source_stats.json \
        --manifest data/manifests/train.jsonl
fi

if [ "$(wc -l < data/manifests/test.jsonl 2>/dev/null || echo 0)" -ne 15303 ]; then
    rm -f data/manifests/test.jsonl
    python3 -u worldnav/data/prepare_test.py \
        --zip "$DRIVE/Datasets/worldnav_test.zip" \
        --output-root "$ROOT/data/extracted" \
        --manifest data/manifests/test.jsonl
fi

if [ "$(wc -l < data/manifests/test_with_source.jsonl 2>/dev/null || echo 0)" -ne 15303 ]; then
    rm -f data/manifests/test_with_source.jsonl
    python3 -u worldnav/infer/source_cls_infer.py \
        --manifest data/manifests/test.jsonl \
        --output data/manifests/test_with_source.jsonl \
        --checkpoint "$DRIVE/checkpoints/source_cls_5src/source_cls.pt" \
        --batch-size 256
fi

cp worldnav/configs/postprocess_phase_e_e2e.json /content/eval/e2e_tune_best.json
echo SETUP_DONE
