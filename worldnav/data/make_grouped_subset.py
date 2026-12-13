"""Build a source-stratified subset of instruction groups sharing image 0."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

STYLE_ORDER = {"concise": 0, "intricate": 1, "landmark_grounded": 2}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--groups", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--allow-partial-groups",
        action="store_true",
        help="Keep groups with fewer than three styles.",
    )
    return parser.parse_args()


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    rows = [
        json.loads(line)
        for line in args.manifest.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[_sha256(str(row["image_path"]))].append(row)

    by_source: dict[str, list[list[dict]]] = defaultdict(list)
    for group in groups.values():
        styles = {row.get("style") for row in group}
        if not args.allow_partial_groups and len(styles) < 3:
            continue
        by_source[str(group[0].get("source") or "lcvn")].append(group)

    rng = random.Random(args.seed)
    for source_groups in by_source.values():
        source_groups.sort(key=lambda group: min(str(r["episode_id"]) for r in group))
        rng.shuffle(source_groups)

    selected: list[list[dict]] = []
    sources = sorted(by_source)
    while len(selected) < args.groups and any(by_source.values()):
        for source in sources:
            if len(selected) >= args.groups:
                break
            if by_source[source]:
                selected.append(by_source[source].pop())

    selected.sort(
        key=lambda group: min(str(row.get("episode_id")) for row in group)
    )
    output_rows = []
    for group in selected:
        output_rows.extend(
            sorted(
                group,
                key=lambda row: (
                    STYLE_ORDER.get(str(row.get("style")), 99),
                    str(row.get("episode_id")),
                ),
            )
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in output_rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    counts = defaultdict(int)
    style_counts = defaultdict(int)
    for row in output_rows:
        counts[str(row.get("source") or "lcvn")] += 1
        style_counts[str(row.get("style"))] += 1
    print(
        json.dumps(
            {
                "output": str(args.output),
                "groups": len(selected),
                "rows": len(output_rows),
                "sources": dict(counts),
                "styles": dict(style_counts),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
