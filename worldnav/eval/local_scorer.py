"""Score prediction JSON/JSONL files against a reference manifest."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.eval.metric import compute_episode_metrics, integrate_local_actions


def _safe_actions(actions) -> list[list[float]]:
    if not actions:
        return [[0.0, 0.0, 0.0]]
    output = []
    for action in actions:
        if len(action) < 3:
            raise ValueError("each action must contain [dx, dy, dyaw]")
        output.append([float(action[0]), float(action[1]), float(action[2])])
    return output


def load_manifest(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_predictions(path: Path) -> list[dict]:
    if path.suffix.lower() == ".jsonl":
        return load_manifest(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and "episodes" in payload:
        return list(payload["episodes"])
    if isinstance(payload, dict):
        return [
            {"episode_id": episode_id, "actions": actions}
            for episode_id, actions in payload.items()
        ]
    if isinstance(payload, list):
        return payload
    raise ValueError("unsupported prediction format")


def build_reference_index(rows: list[dict], split: str | None = None) -> dict:
    index = {}
    for row in rows:
        if split is not None and row.get("split") not in (None, split):
            continue
        episode_id = row.get("episode_id")
        actions = row.get("actions")
        if not episode_id or not actions:
            continue
        if episode_id in index:
            continue
        xy, yaw = integrate_local_actions(_safe_actions(actions))
        index[episode_id] = {
            "row": row,
            "xy": xy,
            "yaw": yaw,
        }
    return index


def score_predictions(
    reference_index: dict,
    predictions: list[dict],
    limit: int = 0,
    fast_frechet: bool = False,
) -> dict:
    per_episode = []
    missing = []
    for prediction in predictions:
        if limit and len(per_episode) >= limit:
            break
        episode_id = prediction.get("episode_id")
        reference = reference_index.get(episode_id)
        if reference is None:
            missing.append(episode_id)
            continue
        actions = _safe_actions(prediction.get("actions", []))
        predicted_xy, predicted_yaw = integrate_local_actions(actions)
        metrics = compute_episode_metrics(
            predicted_xy,
            predicted_yaw,
            reference["xy"],
            reference["yaw"],
            fast_frechet=fast_frechet,
        )
        per_episode.append({"episode_id": episode_id, **metrics})

    keys = ("score", "sr", "ate", "rpe", "frf", "htf")
    means = {}
    for key in keys:
        values = [entry[key] for entry in per_episode]
        means[key] = float(np.mean(values)) if values else None
    return {
        "count": len(per_episode),
        "missing": len(missing),
        "missing_examples": missing[:20],
        "means": means,
        "episodes": per_episode,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--split", default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--fast-frechet", action="store_true")
    args = parser.parse_args()

    reference_rows = load_manifest(args.reference)
    reference_index = build_reference_index(reference_rows, split=args.split)
    predictions = load_predictions(args.prediction)
    summary = score_predictions(
        reference_index,
        predictions,
        limit=args.limit,
        fast_frechet=args.fast_frechet,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
