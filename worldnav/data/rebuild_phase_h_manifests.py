"""Rebuild Phase G-compatible manifests from full manifests and raw caches.

The Colab reset removed the small validation/test manifests, but the raw
prediction caches on Drive still contain the exact episode ids and source
labels used in Phase G.  This script restores those manifests so the Phase H
7B cache and the existing 3B caches align row-for-row.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np


def _read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _cache_ids_and_sources(path: Path) -> tuple[list[str], list[str]]:
    with np.load(path, allow_pickle=False) as data:
        ids = [str(value) for value in data["episode_ids"]]
        sources = [str(value) for value in data["sources"]]
    if len(ids) != len(sources) or len(set(ids)) != len(ids):
        raise ValueError(f"invalid cache metadata: {path}")
    return ids, sources


def rebuild_subset(args: argparse.Namespace) -> None:
    ids, _ = _cache_ids_and_sources(args.cache)
    wanted = set(ids)
    rows = _read_rows(args.manifest)
    by_id = {str(row.get("episode_id")): row for row in rows}
    missing = [episode_id for episode_id in ids if episode_id not in by_id]
    if missing:
        raise KeyError(f"{len(missing)} cache ids missing: {missing[:5]}")
    output = [by_id[episode_id] for episode_id in ids]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in output:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"mode": "subset", "rows": len(output), "output": str(args.output)}))


def rebuild_test(args: argparse.Namespace) -> None:
    ids, sources = _cache_ids_and_sources(args.cache)
    source_by_id = dict(zip(ids, sources))
    rows = _read_rows(args.manifest)
    by_id = {str(row.get("episode_id")): row for row in rows}
    missing = [episode_id for episode_id in ids if episode_id not in by_id]
    if missing:
        raise KeyError(f"{len(missing)} cache ids missing: {missing[:5]}")
    output = []
    for episode_id, source in zip(ids, sources):
        row = dict(by_id[episode_id])
        row["source"] = source
        output.append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in output:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({"mode": "test", "rows": len(output), "output": str(args.output)}))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("subset", "test"), required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "subset":
        rebuild_subset(args)
    else:
        rebuild_test(args)


if __name__ == "__main__":
    main()
