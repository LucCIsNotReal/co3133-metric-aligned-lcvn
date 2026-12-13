"""Generate a raw mirror-TTA prediction cache for a Head B checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.data.lcvn_dataset import load_manifest_rows
from worldnav.infer.run_pipeline import _infer_all
from worldnav.models.prompt import load_source_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--output-cache", required=True, type=Path)
    parser.add_argument("--source-stats", required=True, type=Path)
    parser.add_argument("--model-name", default="Qwen/Qwen2.5-VL-3B-Instruct")
    parser.add_argument("--image-size", type=int, default=392)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-bf16", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.mirror_tta = True
    rows = load_manifest_rows(
        args.manifest, limit=args.limit, require_actions=False,
        require_image=True,
    )
    source_stats = load_source_stats(args.source_stats)
    raw = _infer_all(
        args,
        rows,
        source_stats,
        args.checkpoint_dir,
        None,
        args.image_size,
        args.output_cache,
    )
    print(
        json.dumps(
            {
                "rows": len(rows),
                "cache": str(args.output_cache),
                "mirror_tta": True,
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
