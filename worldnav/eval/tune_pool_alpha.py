"""Tune pose-pool alpha across episodes that share the same first image."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.data.geometry import DEFAULT_SOURCE_STEP_SCALE
from worldnav.data.lcvn_dataset import load_manifest_rows
from worldnav.eval.ensemble import pool_group_poses
from worldnav.eval.local_scorer import (
    build_reference_index,
    load_manifest,
    load_predictions,
    score_predictions,
)
from worldnav.eval.postprocess import postprocess_poses_to_actions

DEFAULT_SETTINGS = {
    "stop_threshold": 0.5,
    "step_mult": 1.0,
    "shrink_factor": 0.95,
    "deadband_deg": 2.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--postprocess-config", type=Path, default=None)
    parser.add_argument("--alphas", default="0,0.25,0.5,0.75,1.0")
    parser.add_argument("--skip-sources", default="")
    parser.add_argument("--split", default=None)
    parser.add_argument("--fast-frechet", action="store_true")
    return parser.parse_args()


def _truncate(poses: np.ndarray, stops: np.ndarray, threshold: float) -> np.ndarray:
    valid = poses.shape[0]
    for index, value in enumerate(stops):
        if float(value) >= threshold:
            valid = max(1, index)
            break
    return np.vstack((np.zeros((1, 3), dtype=float), poses[:valid]))


def _settings_for(source: str, config: dict) -> dict:
    sources = config.get("sources", config) if isinstance(config, dict) else {}
    entry = sources.get(source) if isinstance(sources, dict) else None
    if not isinstance(entry, dict):
        entry = sources.get("overall", {}) if isinstance(sources, dict) else {}
    if not isinstance(entry, dict):
        entry = {}
    result = dict(DEFAULT_SETTINGS)
    for key in DEFAULT_SETTINGS:
        if entry.get(key) is not None:
            result[key] = float(entry[key])
    return result


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _actions_for(
    poses: np.ndarray,
    source: str,
    settings: dict,
) -> list[list[float]]:
    base_scale = float(
        DEFAULT_SOURCE_STEP_SCALE.get(source, DEFAULT_SOURCE_STEP_SCALE["lcvn"])
    )
    return postprocess_poses_to_actions(
        poses,
        source,
        step_scale=base_scale * float(settings["step_mult"]),
        deadband_deg=float(settings["deadband_deg"]),
        shrink_factor=float(settings["shrink_factor"]),
        clamp_margin=1.15,
    )


def main() -> None:
    args = parse_args()
    config = {}
    if args.postprocess_config and args.postprocess_config.exists():
        config = json.loads(
            args.postprocess_config.read_text(encoding="utf-8")
        )
    skip_sources = {
        name.strip()
        for name in args.skip_sources.split(",")
        if name.strip()
    }
    alphas = tuple(float(value) for value in args.alphas.split(","))

    reference_rows = load_manifest(args.reference)
    references = build_reference_index(reference_rows, split=args.split)
    predictions = load_predictions(args.prediction)
    prediction_by_id = {
        prediction.get("episode_id"): prediction for prediction in predictions
    }

    rows = load_manifest_rows(
        args.reference, limit=0, require_actions=False, require_image=True
    )
    if args.split is not None:
        rows = [row for row in rows if row.get("split") == args.split]

    hash_cache: dict[str, str] = {}
    groups: dict[str, list[dict]] = {}
    for row in rows:
        episode_id = row.get("episode_id")
        prediction = prediction_by_id.get(episode_id)
        if prediction is None:
            continue
        image_path = str(row.get("image_path") or "")
        if image_path not in hash_cache:
            hash_cache[image_path] = _sha256(image_path)
        groups.setdefault(hash_cache[image_path], []).append(
            {"row": row, "prediction": prediction}
        )

    prepared = []
    for members in groups.values():
        source = str(members[0]["prediction"].get("source") or "lcvn")
        settings = _settings_for(source, config)
        group_poses = []
        for member in members:
            prediction = member["prediction"]
            poses = np.asarray(prediction.get("poses_norm") or [], dtype=float)
            stops = np.asarray(prediction.get("stop_probs") or [], dtype=float)
            if poses.ndim != 2 or poses.shape[1] != 3:
                poses = np.zeros((1, 3), dtype=float)
            if stops.shape[0] != poses.shape[0]:
                stops = np.zeros((poses.shape[0],), dtype=float)
            group_poses.append(
                _truncate(poses, stops, float(settings["stop_threshold"]))
            )
        prepared.append(
            {
                "source": source,
                "settings": settings,
                "members": members,
                "poses": group_poses,
            }
        )

    results = {}
    for alpha in alphas:
        variant = []
        for group in prepared:
            group_alpha = 0.0 if group["source"] in skip_sources else alpha
            pooled = pool_group_poses(group["poses"], alpha=group_alpha)
            for member, poses in zip(group["members"], pooled):
                prediction = member["prediction"]
                variant.append(
                    {
                        "episode_id": prediction.get("episode_id"),
                        "source": group["source"],
                        "actions": _actions_for(
                            poses, group["source"], group["settings"]
                        ),
                    }
                )
        scored = score_predictions(
            references, variant, fast_frechet=args.fast_frechet
        )
        per_source = {}
        for source in sorted({item["source"] for item in variant}):
            source_variant = [
                item for item in variant if item["source"] == source
            ]
            source_scored = score_predictions(
                references, source_variant, fast_frechet=args.fast_frechet
            )
            per_source[source] = source_scored["means"]
        results[str(alpha)] = {
            "overall": scored["means"],
            "per_source": per_source,
        }
        print(
            json.dumps(
                {
                    "alpha": alpha,
                    "score": scored["means"]["score"],
                    "sr": scored["means"]["sr"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    best_alpha = max(
        results, key=lambda key: results[key]["overall"]["score"] or 0.0
    )
    per_source_best = {}
    sources = sorted(
        {
            source
            for result in results.values()
            for source in result["per_source"]
        }
    )
    for source in sources:
        best = max(
            results,
            key=lambda key: (
                results[key]["per_source"].get(source, {}).get("score") or 0.0
            ),
        )
        per_source_best[source] = {
            "alpha": float(best),
            "score": results[best]["per_source"][source]["score"],
        }

    payload = {
        "count": len(predictions),
        "groups": len(prepared),
        "alphas": results,
        "best_overall_alpha": float(best_alpha),
        "best_per_source": per_source_best,
        "skip_sources": sorted(skip_sources),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
