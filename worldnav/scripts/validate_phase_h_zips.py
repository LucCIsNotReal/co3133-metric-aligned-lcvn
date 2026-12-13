"""Validate Phase H submission ZIPs against the strict server constraints."""

from __future__ import annotations

import argparse
import json
import math
import zipfile
from pathlib import Path

EXPECTED_EPISODES = 15303
MAX_HYPOT = 2.45
MAX_YAW = 6.28
TOLERANCE = 1e-9


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", action="append", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def validate(path: Path) -> dict:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if names != ["test.json"]:
            raise AssertionError((str(path), names))
        payload = json.loads(archive.read("test.json"))
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or len(episodes) != EXPECTED_EPISODES:
        raise AssertionError((str(path), "episode count", len(episodes or [])))
    fixed_steps = 0
    total_steps = 0
    worst_hypot = 0.0
    worst_yaw = 0.0
    for episode in episodes:
        actions = episode.get("actions")
        if not actions:
            raise AssertionError((str(path), "empty episode", episode.get("episode_id")))
        for action in actions:
            dx, dy, dyaw = (float(value) for value in action[:3])
            total_steps += 1
            hypot = math.hypot(dx, dy)
            yaw = abs(dyaw)
            worst_hypot = max(worst_hypot, hypot)
            worst_yaw = max(worst_yaw, yaw)
            if not all(math.isfinite(value) for value in (dx, dy, dyaw)):
                raise AssertionError((str(path), "non-finite action"))
            if hypot > MAX_HYPOT + TOLERANCE or yaw > MAX_YAW + TOLERANCE:
                fixed_steps += 1
    return {
        "zip": str(path),
        "episodes": len(episodes),
        "total_steps": total_steps,
        "fixed_steps": fixed_steps,
        "max_hypot": round(worst_hypot, 6),
        "max_abs_yaw": round(worst_yaw, 6),
        "ok": fixed_steps == 0,
    }


def main() -> None:
    args = parse_args()
    results = [validate(path) for path in args.zip]
    for result in results:
        print(json.dumps(result, ensure_ascii=False))
    if not all(result["ok"] for result in results):
        raise SystemExit(1)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
