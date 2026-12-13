"""Repair a submission JSON with the strict Phase H/I action limits."""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.scripts.phase_h_core import cap_actions_strict


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-json", required=True, type=Path)
    parser.add_argument("--output-json", required=True, type=Path)
    parser.add_argument("--output-zip", required=True, type=Path)
    parser.add_argument("--split", default="test")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input_json.read_text(encoding="utf-8"))
    episodes = payload.get("episodes") if isinstance(payload, dict) else None
    if not isinstance(episodes, list):
        raise ValueError("input JSON must contain an 'episodes' list")

    repaired: list[dict] = []
    seen: set[str] = set()
    for episode in episodes:
        episode_id = str(episode.get("episode_id") or "")
        if not episode_id or episode_id in seen:
            raise ValueError(f"invalid or duplicate episode_id: {episode_id!r}")
        seen.add(episode_id)
        actions = episode.get("actions")
        if not actions:
            raise ValueError(f"empty actions for {episode_id}")
        for action in actions:
            if len(action) < 3 or not all(
                math.isfinite(float(value)) for value in action[:3]
            ):
                raise ValueError(f"invalid action for {episode_id}")
        repaired.append(
            {
                "episode_id": episode_id,
                "actions": cap_actions_strict(actions),
            }
        )

    output = {"split": args.split, "episodes": repaired}
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(output, ensure_ascii=False), encoding="utf-8"
    )
    args.output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output_zip, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.write(args.output_json, arcname="test.json")
    print(
        json.dumps(
            {
                "episodes": len(repaired),
                "json": str(args.output_json),
                "zip": str(args.output_zip),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
