"""Package Phase E submissions and build the seen/tartan hybrid."""

from __future__ import annotations

import argparse
import json
import math
import sys
import zipfile
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.eval.generate_submission import build_submission, write_submission
from worldnav.eval.local_scorer import load_manifest, load_predictions


def _validate_zip(path: Path, expected: int) -> dict:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if names != ["test.json"]:
            raise ValueError(f"{path}: unexpected members {names}")
        payload = json.loads(archive.read("test.json"))
    episodes = payload.get("episodes", [])
    if len(episodes) != expected:
        raise ValueError(f"{path}: {len(episodes)} episodes != {expected}")
    for episode in episodes:
        if not episode.get("actions"):
            raise ValueError(f"{path}: empty actions")
        for action in episode["actions"]:
            if len(action) < 3 or not all(
                math.isfinite(float(value)) for value in action[:3]
            ):
                raise ValueError(f"{path}: non-finite action")
    return {"members": names, "episodes": len(episodes)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--test-manifest", required=True, type=Path)
    parser.add_argument("--expected", type=int, default=15303)
    parser.add_argument("--hybrid-source", default="tartan_drive")
    args = parser.parse_args()

    independent = load_predictions(
        args.input_dir / "test_phase_d_independent.json"
    )
    cross = load_predictions(args.input_dir / "test_phase_d_cross_style.json")
    pool = load_predictions(args.input_dir / "test_phase_e_pose_pool.json")
    rows = load_manifest(args.test_manifest)
    source_by_id = {
        str(row.get("episode_id")): str(row.get("source") or "")
        for row in rows
    }

    outputs = {}
    for name, predictions in (
        ("test_phase_d_independent_e2e", independent),
        ("test_phase_d_cross_style_e2e", cross),
        ("test_phase_e_pose_pool_e2e", pool),
    ):
        json_path = args.input_dir / f"{name}.json"
        zip_path = args.input_dir / f"{name}.zip"
        summary = write_submission(
            build_submission(predictions, "test"),
            json_path,
            zip_path,
            zip_member="test.json",
        )
        summary["zip_check"] = _validate_zip(zip_path, args.expected)
        outputs[name] = summary

    pool_by_id = {
        str(item.get("episode_id")): item for item in pool
    }
    hybrid = []
    hybrid_counts = Counter()
    for prediction in cross:
        episode_id = str(prediction.get("episode_id"))
        source = source_by_id.get(episode_id, "")
        if source == args.hybrid_source:
            selected = pool_by_id[episode_id]
            hybrid_counts["pose_pool"] += 1
        else:
            selected = prediction
            hybrid_counts["cross_style"] += 1
        hybrid.append(
            {
                "episode_id": episode_id,
                "actions": selected.get("actions"),
            }
        )
    hybrid_json = args.input_dir / "test_phase_e_hybrid_e2e.json"
    hybrid_zip = args.input_dir / "test_phase_e_hybrid_e2e.zip"
    hybrid_summary = write_submission(
        build_submission(hybrid, "test"),
        hybrid_json,
        hybrid_zip,
        zip_member="test.json",
    )
    hybrid_summary["zip_check"] = _validate_zip(hybrid_zip, args.expected)
    hybrid_summary["selection"] = dict(hybrid_counts)
    outputs["test_phase_e_hybrid_e2e"] = hybrid_summary

    report = {
        "episodes": args.expected,
        "source_counts": dict(
            Counter(source_by_id.values())
        ),
        "hybrid_source": args.hybrid_source,
        "outputs": outputs,
    }
    report_path = args.input_dir / "phase_e_report.json"
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
