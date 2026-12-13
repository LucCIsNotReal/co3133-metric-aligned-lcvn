"""Keyword-based heuristic baseline for LCVN instructions."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.data.geometry import DATASET_RANGES, DEFAULT_SOURCE_STEP_SCALE

_DISTANCE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:m|meter|meters|metre|metres)\b", re.IGNORECASE
)
_DEGREE_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:degrees?|deg)\b", re.IGNORECASE
)
_CLAUSE_RE = re.compile(r"\b(?:then|and)\b|[;,.]", re.IGNORECASE)


def _split_clauses(text: str) -> list[str]:
    return [part.strip() for part in _CLAUSE_RE.split(text) if part.strip()]


def _turn_angle(clause: str) -> float:
    lower = clause.lower()
    if "u-turn" in lower or "turn around" in lower or "about face" in lower:
        return math.pi
    direction = 0.0
    if "left" in lower:
        direction = 1.0
    elif "right" in lower:
        direction = -1.0
    if direction == 0.0 and "turn" not in lower:
        return 0.0

    degree_match = _DEGREE_RE.search(lower)
    if degree_match:
        magnitude = math.radians(float(degree_match.group(1)))
    elif "slightly" in lower or "a little" in lower:
        magnitude = math.radians(15.0)
    elif "sharp" in lower or "sharply" in lower or "tight" in lower:
        magnitude = math.radians(90.0)
    else:
        magnitude = math.radians(45.0)
    return direction * magnitude


def _turn_steps(angle: float, source: str) -> list[list[float]]:
    if abs(angle) <= 1e-9:
        return []
    dyaw_range = DATASET_RANGES.get(source, DATASET_RANGES["lcvn"])["dyaw"]
    max_step = max(abs(dyaw_range[0]), abs(dyaw_range[1]))
    count = max(1, int(math.ceil(abs(angle) / max_step)))
    increment = angle / count
    return [[0.0, 0.0, increment] for _ in range(count)]


def heuristic_actions(
    instruction: str,
    source: str = "lcvn",
    step_scale: float | None = None,
    max_steps: int = 26,
    default_distance: float = 2.0,
) -> list[list[float]]:
    """Build a simple forward/turn trajectory from instruction keywords."""
    if step_scale is None:
        step_scale = DEFAULT_SOURCE_STEP_SCALE.get(
            source, DEFAULT_SOURCE_STEP_SCALE["lcvn"]
        )
    if step_scale <= 0:
        raise ValueError("step_scale must be positive")

    actions: list[list[float]] = []
    for clause in _split_clauses(instruction):
        lower = clause.lower()
        distance_match = _DISTANCE_RE.search(lower)
        distance = float(distance_match.group(1)) if distance_match else 0.0
        wants_backward = any(
            word in lower for word in ("backward", "back up", "reverse")
        )
        wants_forward = any(
            word in lower
            for word in ("forward", "straight", "go ", "move ", "head ", "walk ")
        )
        if distance <= 0.0 and wants_forward:
            distance = default_distance
        if wants_backward:
            distance = -abs(distance) if distance != 0.0 else -default_distance

        if abs(distance) > 1e-9:
            count = max(1, int(round(abs(distance) / step_scale)))
            dx = distance / count
            actions.extend([[dx, 0.0, 0.0] for _ in range(count)])

        actions.extend(_turn_steps(_turn_angle(clause), source))

    if not actions:
        count = max(1, int(round(default_distance / step_scale)))
        actions = [[step_scale, 0.0, 0.0] for _ in range(count)]

    return actions[:max_steps]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--instruction", required=True)
    parser.add_argument("--source", default="lcvn")
    parser.add_argument("--step-scale", type=float, default=None)
    parser.add_argument("--max-steps", type=int, default=26)
    parser.add_argument("--default-distance", type=float, default=2.0)
    args = parser.parse_args()
    actions = heuristic_actions(
        args.instruction,
        source=args.source,
        step_scale=args.step_scale,
        max_steps=args.max_steps,
        default_distance=args.default_distance,
    )
    print(json.dumps({"source": args.source, "actions": actions}, indent=2))


if __name__ == "__main__":
    main()
