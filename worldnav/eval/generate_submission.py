"""Build and package CodaBench submission JSON files."""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.eval.local_scorer import load_predictions
from worldnav.eval.postprocess import cap_action


def _validate_actions(actions) -> list[list[float]]:
    if not isinstance(actions, list) or not actions:
        raise ValueError("actions must be a non-empty list")
    validated = []
    for action in actions:
        if not isinstance(action, (list, tuple)) or len(action) < 3:
            raise ValueError("each action must be [dx, dy, dyaw]")
        values = [float(action[0]), float(action[1]), float(action[2])]
        if not all(math.isfinite(value) for value in values):
            raise ValueError("action values must be finite")
        validated.append(cap_action(values))
    return validated


def build_submission(predictions: list[dict], split: str) -> dict:
    episodes = []
    for prediction in predictions:
        episode_id = prediction.get("episode_id")
        if episode_id is None or str(episode_id) == "":
            raise ValueError("episode_id must be non-empty")
        episodes.append(
            {
                "episode_id": str(episode_id),
                "actions": _validate_actions(prediction.get("actions")),
            }
        )
    return {"split": split, "episodes": episodes}


def deduplicate_predictions(predictions: list[dict]) -> tuple[list[dict], int]:
    unique = []
    seen = set()
    duplicates = 0
    for prediction in predictions:
        episode_id = prediction.get("episode_id")
        if episode_id in seen:
            duplicates += 1
            continue
        seen.add(episode_id)
        unique.append(prediction)
    return unique, duplicates


def validate_submission(submission: dict) -> dict:
    if not isinstance(submission, dict):
        raise ValueError("submission must be a JSON object")
    split = submission.get("split")
    episodes = submission.get("episodes")
    if not isinstance(episodes, list):
        raise ValueError("episodes must be a list")
    validated = []
    seen = set()
    for episode in episodes:
        if not isinstance(episode, dict):
            raise ValueError("each episode must be an object")
        episode_id = episode.get("episode_id")
        if episode_id is None or str(episode_id) == "":
            raise ValueError("episode_id must be non-empty")
        episode_id = str(episode_id)
        if episode_id in seen:
            raise ValueError(f"duplicate episode_id: {episode_id}")
        seen.add(episode_id)
        validated.append(
            {
                "episode_id": episode_id,
                "actions": _validate_actions(episode.get("actions")),
            }
        )
    return {"split": split, "episodes": validated}


def write_submission(
    submission: dict,
    output_json: Path,
    output_zip: Path | None = None,
    zip_member: str | None = None,
) -> dict:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(
        json.dumps(submission, ensure_ascii=False), encoding="utf-8"
    )
    if output_zip is not None:
        output_zip.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(output_zip, "w", zipfile.ZIP_DEFLATED) as archive:
            archive.write(output_json, arcname=zip_member or output_json.name)
    return {
        "split": submission.get("split"),
        "episodes": len(submission.get("episodes", [])),
        "json": str(output_json),
        "zip": str(output_zip) if output_zip is not None else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, default=None)
    parser.add_argument("--input-json", type=Path, default=None)
    parser.add_argument("--split", default="val_seen")
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output-zip",
        type=Path,
        default=None,
    )
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    if args.input_json is not None:
        submission = validate_submission(
            json.loads(args.input_json.read_text(encoding="utf-8"))
        )
        split = submission.get("split", args.split)
    else:
        if args.prediction is None:
            parser.error("--prediction or --input-json is required")
        predictions = load_predictions(args.prediction)
        if args.limit:
            predictions = predictions[: args.limit]
        unique_predictions, duplicates = deduplicate_predictions(predictions)
        submission = build_submission(unique_predictions, args.split)
        split = args.split

    output_json = args.output_json or Path("submissions") / f"{split}.json"
    output_zip = args.output_zip or Path("submissions") / f"{split}.zip"
    summary = write_submission(submission, output_json, output_zip)
    if args.input_json is None:
        summary["duplicates_skipped"] = duplicates
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
