"""Tune Head B stop threshold and pose post-processing per source."""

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", default=None)
    parser.add_argument("--sources", default="")
    parser.add_argument("--stop-thresholds", default="0.2,0.35,0.5,0.65,0.8")
    parser.add_argument("--step-mults", default="0.8,0.9,1.0,1.1,1.2")
    parser.add_argument("--shrink-factors", default="0.95,1.0")
    parser.add_argument("--deadbands", default="0.0,2.0,5.0")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--fast-frechet", action="store_true")
    return parser.parse_args()


def _truncate(poses: np.ndarray, stops: np.ndarray, threshold: float) -> np.ndarray:
    valid = poses.shape[0]
    for index, value in enumerate(stops):
        if float(value) >= threshold:
            valid = max(1, index)
            break
    return np.vstack((np.zeros((1, 3), dtype=float), poses[:valid]))


def main() -> None:
    args = parse_args()
    references = build_reference_index(
        load_manifest(args.reference), split=args.split
    )
    predictions = load_predictions(args.prediction)
    if args.limit:
        predictions = predictions[: args.limit]
    wanted = [item.strip() for item in args.sources.split(",") if item.strip()]
    if wanted:
        predictions = [
            prediction
            for prediction in predictions
            if str(prediction.get("source")) in wanted
        ]

    stops = tuple(float(value) for value in args.stop_thresholds.split(","))
    steps = tuple(float(value) for value in args.step_mults.split(","))
    shrinks = tuple(
        float(value) for value in args.shrink_factors.split(",")
    )
    deadbands = tuple(float(value) for value in args.deadbands.split(","))

    grouped: dict[str, list[dict]] = {}
    for prediction in predictions:
        source = str(prediction.get("source") or "lcvn")
        grouped.setdefault(source, []).append(prediction)

    results: dict[str, dict] = {}
    for source, source_predictions in sorted(grouped.items()):
        base_scale = float(
            DEFAULT_SOURCE_STEP_SCALE.get(source, DEFAULT_SOURCE_STEP_SCALE["lcvn"])
        )
        best = None
        for stop_threshold in stops:
            for step_mult in steps:
                for shrink in shrinks:
                    for deadband in deadbands:
                        variant = []
                        for prediction in source_predictions:
                            poses = np.asarray(
                                prediction.get("poses_norm") or [], dtype=float
                            )
                            stop_probs = np.asarray(
                                prediction.get("stop_probs") or [], dtype=float
                            )
                            if poses.ndim != 2 or poses.shape[1] != 3:
                                continue
                            if stop_probs.shape[0] != poses.shape[0]:
                                stop_probs = np.zeros((poses.shape[0],), dtype=float)
                            truncated = _truncate(
                                poses, stop_probs, stop_threshold
                            )
                            actions = postprocess_poses_to_actions(
                                truncated,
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
                        means = scored["means"]
                        record = {
                            "stop_threshold": stop_threshold,
                            "step_mult": step_mult,
                            "shrink_factor": shrink,
                            "deadband_deg": deadband,
                            "score": means["score"],
                            "sr": means["sr"],
                            "ate": means["ate"],
                            "rpe": means["rpe"],
                            "frf": means["frf"],
                            "htf": means["htf"],
                            "count": scored["count"],
                        }
                        if best is None or (
                            record["score"] or 0.0
                        ) > (best["score"] or 0.0):
                            best = record
        if best is not None:
            results[source] = best
            print(json.dumps({"source": source, **best}, ensure_ascii=False))

    payload = {
        "count": len(predictions),
        "sources": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
