"""Sweep post-processing settings against a validation manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.data.geometry import DEFAULT_SOURCE_STEP_SCALE
from worldnav.eval.local_scorer import (
    build_reference_index,
    load_manifest,
    load_predictions,
    score_predictions,
)
from worldnav.eval.postprocess import postprocess_poses_to_actions
from worldnav.models.parser import parse_prediction_string
from worldnav.models.prompt import load_source_stats


def extend_poses(poses: np.ndarray, target_t: int) -> np.ndarray:
    poses = np.asarray(poses, dtype=float)
    if target_t <= poses.shape[0] or poses.shape[0] < 2:
        return poses[:target_t] if target_t > 0 else poses
    delta = poses[-1] - poses[-2]
    extended = list(poses)
    for _ in range(target_t - poses.shape[0]):
        extended.append(extended[-1] + delta)
    return np.asarray(extended, dtype=float)


def target_length(
    mode: str,
    poses: np.ndarray,
    declared_t: int,
    median_t: int,
    factor: float,
) -> int:
    current = int(poses.shape[0])
    if mode == "none":
        return current
    if mode == "declared":
        return max(current, int(declared_t))
    if mode == "median":
        return max(current, int(median_t))
    if mode == "plus2":
        return current + 2
    if mode == "plus4":
        return current + 4
    if mode == "factor":
        return max(current, int(round(current * factor)))
    raise ValueError(f"unknown target length mode: {mode}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--source-stats", type=Path, default=None)
    parser.add_argument("--split", default=None)
    parser.add_argument("--source", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--step-mults", default="0.85,0.9,0.95,1.0,1.05,1.1"
    )
    parser.add_argument("--shrink-factors", default="0.95,1.0")
    parser.add_argument("--deadbands", default="0.0,2.0,5.0")
    parser.add_argument(
        "--length-modes", default="none,declared,median,plus2,plus4"
    )
    parser.add_argument("--fast-frechet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    references = build_reference_index(
        load_manifest(args.reference), split=args.split
    )
    predictions = load_predictions(args.prediction)
    if args.source:
        predictions = [
            prediction
            for prediction in predictions
            if str(prediction.get("source")) == args.source
        ]
    if args.limit:
        predictions = predictions[: args.limit]
    stats = load_source_stats(args.source_stats)
    overall = stats.get("overall", {}) if isinstance(stats, dict) else {}
    default_median_t = int(round(float(overall.get("median_T") or 17)))

    step_mults = tuple(float(value) for value in args.step_mults.split(","))
    shrink_factors = tuple(
        float(value) for value in args.shrink_factors.split(",")
    )
    deadbands = tuple(float(value) for value in args.deadbands.split(","))
    length_modes = tuple(
        value.strip() for value in args.length_modes.split(",") if value.strip()
    )
    length_factor = 1.1

    results = []
    for length_mode in length_modes:
        for step_mult in step_mults:
            for shrink in shrink_factors:
                for deadband in deadbands:
                    variant = []
                    for prediction in predictions:
                        parsed = parse_prediction_string(
                            prediction.get("raw_text", ""),
                            default_source=str(
                                prediction.get("source") or "lcvn"
                            ),
                        )
                        source = str(
                            prediction.get("source")
                            or parsed.get("source")
                            or "lcvn"
                        )
                        entry = stats.get(source, {}) if stats else {}
                        median_t = int(
                            round(float(entry.get("median_T") or default_median_t))
                        )
                        poses = parsed["poses_norm"]
                        target_t = target_length(
                            length_mode,
                            poses,
                            int(parsed.get("declared_T") or poses.shape[0]),
                            median_t,
                            length_factor,
                        )
                        poses = extend_poses(poses, target_t)
                        base_scale = float(
                            DEFAULT_SOURCE_STEP_SCALE.get(source, 0.236)
                        )
                        actions = postprocess_poses_to_actions(
                            poses,
                            source,
                            step_scale=base_scale * step_mult,
                            deadband_deg=deadband,
                            shrink_factor=shrink,
                            clamp_margin=1.15,
                        )
                        variant.append(
                            {
                                "episode_id": prediction.get("episode_id"),
                                "actions": actions,
                            }
                        )
                    scored = score_predictions(
                        references,
                        variant,
                        fast_frechet=args.fast_frechet,
                    )
                    results.append(
                        {
                            "length_mode": length_mode,
                            "step_mult": step_mult,
                            "shrink_factor": shrink,
                            "deadband_deg": deadband,
                            "means": scored["means"],
                        }
                    )

    results.sort(
        key=lambda item: item["means"]["score"] or 0.0, reverse=True
    )
    payload = {
        "count": len(predictions),
        "top": results[:20],
        "all": results,
    }
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
    for row in results[:20]:
        means = row["means"]
        print(
            f"{means['score']:8.3f}  "
            f"{row['length_mode']:8s} "
            f"step={row['step_mult']:.2f} "
            f"shrink={row['shrink_factor']:.2f} "
            f"deadband={row['deadband_deg']:.1f}  "
            f"sr={means['sr']:.3f} ate={means['ate']:.3f} "
            f"frf={means['frf']:.3f} htf={means['htf']:.3f}"
        )


if __name__ == "__main__":
    main()
