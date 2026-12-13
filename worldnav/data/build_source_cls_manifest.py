"""Build unique-image train/val manifests for the five-source classifier."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _unique_rows(path: Path) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    seen: dict[str, set[str]] = defaultdict(set)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            image = str(row.get("image_path") or "")
            source = str(row.get("source") or "lcvn")
            if not image or image in seen[source]:
                continue
            seen[source].add(image)
            grouped[source].append(row)
    return grouped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--tartan-manifest", required=True, type=Path)
    parser.add_argument("--output-train", required=True, type=Path)
    parser.add_argument("--output-val", required=True, type=Path)
    parser.add_argument("--per-source", type=int, default=3000)
    parser.add_argument("--val-per-source", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    train_rows = _unique_rows(args.train_manifest)
    tartan_rows = _unique_rows(args.tartan_manifest)

    train: list[dict] = []
    val: list[dict] = []
    for source in ("recon", "sacson", "scand", "stanford"):
        rows = list(train_rows.get(source, []))
        rng.shuffle(rows)
        take = args.per_source + args.val_per_source
        rows = rows[:take]
        train.extend(rows[: args.per_source])
        val.extend(rows[args.per_source :])
        print(json.dumps({"source": source, "available": len(train_rows.get(source, [])), "train": min(len(rows), args.per_source), "val": max(0, len(rows) - args.per_source)}))

    tartan = list(tartan_rows.get("tartan_drive", []))
    rng.shuffle(tartan)
    tartan_val = tartan[: args.val_per_source]
    tartan_train = tartan[args.val_per_source :]
    train.extend(tartan_train)
    val.extend(tartan_val)
    print(json.dumps({"source": "tartan_drive", "available": len(tartan), "train": len(tartan_train), "val": len(tartan_val)}))

    rng.shuffle(train)
    rng.shuffle(val)
    for path, rows in ((args.output_train, train), (args.output_val, val)):
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"train": len(train), "val": len(val), "output_train": str(args.output_train), "output_val": str(args.output_val)}, indent=2))


if __name__ == "__main__":
    main()
