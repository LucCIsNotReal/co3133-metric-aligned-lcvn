"""Prompt, target, and source-prior construction for Head A and Head B."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from worldnav.data.geometry import DEFAULT_SOURCE_STEP_SCALE
from worldnav.models.parser import format_target_string

PROMPT_TEMPLATE = (
    "Task: open-loop navigation. Predict the full future trajectory from the "
    "initial view.\n"
    "Frame: x forward, y left (meters); yaw CCW (radians, continuous), all "
    "relative to the start pose.\n"
    "Output: number of steps T, then T-1 poses, one per original time step.\n"
    "Source: {source}  | typical step: {med_step:.2f} m | typical route: "
    "{med_route:.1f} m | typical T: {med_T}\n"
    "Format:\n"
    "<src>{source}</src>\n"
    "<T>T</T>\n"
    "<p>x y yaw</p>  (repeat the <p> line T-1 times)\n"
    "Instruction: {instruction}"
)


def load_source_stats(path: str | Path | None) -> dict:
    """Load source statistics from an inspect_step0 JSON file."""
    if path is None:
        return {}
    stats_path = Path(path)
    if not stats_path.exists():
        return {}
    payload = json.loads(stats_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        return {}
    sources = payload.get("sources")
    if isinstance(sources, dict):
        merged = dict(sources)
        if isinstance(payload.get("overall"), dict):
            merged.setdefault("overall", payload["overall"])
        return merged
    return payload


def get_source_prior(source: str, source_stats: dict | None = None) -> dict:
    """Return median step/route/T priors for a source, with safe fallbacks."""
    stats = source_stats or {}
    if isinstance(stats.get("sources"), dict):
        stats = stats["sources"]
    source_name = str(source).strip() if source else "lcvn"
    entry = stats.get(source_name)
    if not isinstance(entry, dict):
        entry = stats.get("overall", {})
    if not isinstance(entry, dict):
        entry = {}

    fallback_step = DEFAULT_SOURCE_STEP_SCALE.get(
        source_name, DEFAULT_SOURCE_STEP_SCALE["lcvn"]
    )
    try:
        step = float(entry.get("median_step_length") or fallback_step)
    except (TypeError, ValueError):
        step = float(fallback_step)
    if step <= 0:
        step = float(fallback_step)
    try:
        route = float(entry.get("median_route_length") or max(step * 15.0, 1.0))
    except (TypeError, ValueError):
        route = max(step * 15.0, 1.0)
    try:
        median_t = int(round(float(entry.get("median_T") or 17.0)))
    except (TypeError, ValueError):
        median_t = 17
    return {
        "source": source_name,
        "median_step_length": step,
        "median_route_length": route,
        "median_T": max(1, median_t),
    }


def build_prompt(
    instruction: str,
    source: str,
    source_stats: dict | None = None,
    include_depth: bool = False,
) -> str:
    """Build the user prompt shown to Qwen2.5-VL."""
    prior = get_source_prior(source, source_stats)
    prompt = PROMPT_TEMPLATE.format(
        source=prior["source"],
        med_step=prior["median_step_length"],
        med_route=prior["median_route_length"],
        med_T=prior["median_T"],
        instruction=str(instruction),
    )
    if include_depth:
        prompt += (
            "\nInputs: Image 1 is the initial RGB camera view; Image 2 is its "
            "aligned monocular depth map (warmer/brighter colors indicate "
            "closer surfaces)."
        )
    return prompt


def build_target(
    poses_norm: np.ndarray,
    source: str,
    decimals: int = 2,
) -> str:
    """Build the Head A assistant target string for normalized local poses."""
    return format_target_string(
        np.asarray(poses_norm, dtype=float),
        source=source,
        decimals=decimals,
    )


def build_messages(
    instruction: str,
    source: str,
    source_stats: dict | None = None,
    include_image: bool = True,
    include_depth: bool = False,
) -> list[dict]:
    """Build Qwen2.5-VL messages with optional RGB and depth placeholders."""
    content: list[dict] = []
    if include_depth:
        content.extend([{"type": "image"}, {"type": "image"}])
    elif include_image:
        content.append({"type": "image"})
    content.append(
        {
            "type": "text",
            "text": build_prompt(
                instruction,
                source,
                source_stats,
                include_depth=include_depth,
            ),
        }
    )
    return [{"role": "user", "content": content}]


def poses_to_head_b_target(
    poses_norm: np.ndarray,
    max_poses: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert normalized poses into Head B regression targets.

    Head B predicts the T-1 local poses after the origin.  The returned arrays
    are padded to ``max_poses`` with a validity mask and a stop target that is
    0 for real steps and 1 from the first padded step onward.
    """
    poses = np.asarray(poses_norm, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 3:
        raise ValueError("poses_norm must have shape (T, 3)")
    if max_poses <= 0:
        raise ValueError("max_poses must be positive")

    target = np.zeros((max_poses, 3), dtype=np.float32)
    valid = np.zeros((max_poses,), dtype=np.float32)
    stop = np.ones((max_poses,), dtype=np.float32)
    steps = min(max(poses.shape[0] - 1, 0), max_poses)
    if steps > 0:
        target[:steps] = poses[1 : steps + 1]
        valid[:steps] = 1.0
        stop[:steps] = 0.0
    return target, valid, stop
