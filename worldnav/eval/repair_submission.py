"""Repair an existing submission ZIP so every action obeys server limits.

Server rule: hypot(dx, dy) <= 2.46 m and |dyaw| <= 6.29 rad per step.
Violating steps are rescaled (direction kept); nothing else is changed.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.eval.postprocess import MAX_STEP_HYPOT, MAX_STEP_YAW, cap_action


def repair_payload(
    payload: dict,
    max_hypot: float = MAX_STEP_HYPOT,
    max_yaw: float = MAX_STEP_YAW,
) -> tuple[dict, dict]:
    fixed_steps = 0
    fixed_episodes = 0
    total_steps = 0
    worst_before = 0.0
    worst_yaw_before = 0.0
    worst_after = 0.0
    worst_yaw_after = 0.0
    for episode in payload["episodes"]:
        changed = False
        new_actions = []
        for action in episode["actions"]:
            total_steps += 1
            dx, dy, dyaw = (float(v) for v in action[:3])
            norm = math.hypot(dx, dy)
            worst_before = max(worst_before, norm)
            worst_yaw_before = max(worst_yaw_before, abs(dyaw))
            if norm > max_hypot or abs(dyaw) > max_yaw:
                fixed_steps += 1
                changed = True
                if norm > max_hypot:
                    scale = max_hypot / norm
                    dx, dy = dx * scale, dy * scale
                dyaw = min(max(dyaw, -max_yaw), max_yaw)
            new_actions.append([dx, dy, dyaw])
            worst_after = max(worst_after, math.hypot(dx, dy))
            worst_yaw_after = max(worst_yaw_after, abs(dyaw))
        episode["actions"] = new_actions
        fixed_episodes += int(changed)
    return payload, {
        "episodes": len(payload["episodes"]),
        "total_steps": total_steps,
        "fixed_steps": fixed_steps,
        "fixed_episodes": fixed_episodes,
        "max_hypot": max_hypot,
        "max_yaw": max_yaw,
        "worst_hypot_before": round(worst_before, 4),
        "worst_hypot_after": round(worst_after, 4),
        "worst_yaw_before": round(worst_yaw_before, 4),
        "worst_yaw_after": round(worst_yaw_after, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-zip", required=True, type=Path)
    parser.add_argument("--output-zip", required=True, type=Path)
    parser.add_argument("--member", default="test.json")
    parser.add_argument("--max-hypot", type=float, default=MAX_STEP_HYPOT)
    parser.add_argument("--max-yaw", type=float, default=MAX_STEP_YAW)
    args = parser.parse_args()

    with zipfile.ZipFile(args.input_zip) as archive:
        payload = json.loads(archive.read(args.member).decode("utf-8"))
    payload, stats = repair_payload(
        payload, max_hypot=args.max_hypot, max_yaw=args.max_yaw
    )
    args.output_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.output_zip, "w", zipfile.ZIP_DEFLATED) as out:
        out.writestr(args.member, json.dumps(payload, ensure_ascii=False))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
