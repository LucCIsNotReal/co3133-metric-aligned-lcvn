"""Create a balanced source subset from a JSONL manifest."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.data.lcvn_dataset import load_manifest_rows


def subsample_rows(
    rows: list[dict],
    max_per_source: int = 0,
    limit: int = 0,
    seed: int = 42,
    shuffle: bool = True,
) -> list[dict]:
    """Return a shuffled subset with at most ``max_per_source`` rows/source."""
    rng = random.Random(seed)
    if max_per_source > 0:
        grouped: dict[str, list[dict]] = defaultdict(list)
        for row in rows:
            grouped[str(row.get("source") or "lcvn")].append(row)
        selected: list[dict] = []
        for source in sorted(grouped):
            items = list(grouped[source])
            rng.shuffle(items)
            selected.extend(items[:max_per_source])
    else:
        selected = list(rows)

    if shuffle:
        rng.shuffle(selected)
    if limit and limit > 0:
        selected = selected[:limit]
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-per-source", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-shuffle", action="store_true")
    args = parser.parse_args()

    rows = load_manifest_rows(
        args.manifest,
        limit=0,
        require_actions=False,
        require_image=False,
    )

    selected = subsample_rows(
        rows,
        max_per_source=args.max_per_source,
        limit=args.limit,
        seed=args.seed,
        shuffle=not args.no_shuffle,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in selected:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {
                "input_rows": len(rows),
                "output_rows": len(selected),
                "max_per_source": args.max_per_source,
                "limit": args.limit,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
