"""Validate and repair Phase F submission ZIPs."""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.eval.repair_submission import repair_payload


def _read_payload(path: Path, member: str) -> dict:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if names != [member]:
            raise ValueError(f"{path}: unexpected members {names}")
        return json.loads(archive.read(member))


def _validate(payload: dict, expected: int) -> None:
    episodes = payload.get("episodes", [])
    if len(episodes) != expected:
        raise ValueError(f"{len(episodes)} episodes != {expected}")
    for episode in episodes:
        if not episode.get("actions"):
            raise ValueError(f"{episode.get('episode_id')}: empty actions")
        for action in episode["actions"]:
            if len(action) < 3 or not all(
                math.isfinite(float(value)) for value in action[:3]
            ):
                raise ValueError(
                    f"{episode.get('episode_id')}: non-finite action"
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument(
        "--variants",
        default="independent,weighted_pool,hybrid_blend",
    )
    parser.add_argument("--expected", type=int, default=15303)
    parser.add_argument("--member", default="test.json")
    parser.add_argument("--max-hypot", type=float, default=2.45)
    parser.add_argument("--max-yaw", type=float, default=6.28)
    args = parser.parse_args()

    report = {"prefix": args.prefix, "episodes": args.expected, "outputs": {}}
    for variant in args.variants.split(","):
        variant = variant.strip()
        if not variant:
            continue
        stem = f"{args.prefix}_{variant}"
        source = args.input_dir / f"{stem}.zip"
        payload = _read_payload(source, args.member)
        _validate(payload, args.expected)
        payload, stats = repair_payload(
            payload,
            max_hypot=args.max_hypot,
            max_yaw=args.max_yaw,
        )
        target = args.input_dir / f"{stem}_fixed.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.writestr(
                args.member, json.dumps(payload, ensure_ascii=False)
            )
        _validate(payload, args.expected)
        stats["source"] = str(source)
        stats["fixed"] = str(target)
        report["outputs"][variant] = stats
        print(json.dumps(stats))

    report_path = args.input_dir / "phase_f_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"report": str(report_path)}))


if __name__ == "__main__":
    main()
