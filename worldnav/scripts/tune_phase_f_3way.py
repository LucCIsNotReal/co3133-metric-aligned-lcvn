"""Grid-search Phase F 3-way blend weights on grouped validation data."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.eval.local_scorer import (
    build_reference_index,
    load_manifest,
    load_predictions,
    score_predictions,
)

REPO_ROOT = Path(__file__).resolve().parents[2]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--primary-cache", required=True, type=Path)
    parser.add_argument("--secondary-cache", required=True, type=Path)
    parser.add_argument("--tertiary-cache", required=True, type=Path)
    parser.add_argument(
        "--weight-key", choices=("seen", "tartan"), required=True
    )
    parser.add_argument("--weights", required=True)
    parser.add_argument("--output-root", required=True, type=Path)
    parser.add_argument(
        "--primary-checkpoint",
        type=Path,
        default=Path(
            "/content/drive/MyDrive/RoboWorld/checkpoints/head_b_e2e"
        ),
    )
    parser.add_argument(
        "--secondary-checkpoint",
        type=Path,
        default=Path(
            "/content/drive/MyDrive/RoboWorld/checkpoints/head_b_merged24k"
        ),
    )
    parser.add_argument(
        "--tertiary-checkpoint",
        type=Path,
        default=Path(
            "/content/drive/MyDrive/RoboWorld/checkpoints/head_b_e2e_v2_392"
        ),
    )
    parser.add_argument(
        "--secondary-lora",
        type=Path,
        default=Path(
            "/content/drive/MyDrive/RoboWorld/checkpoints/head_a_subset8k"
        ),
    )
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--source-stats", type=Path, required=True)
    parser.add_argument("--postprocess-config", type=Path, required=True)
    return parser.parse_args()


def _score(path: Path, reference_index: dict) -> dict:
    summary = score_predictions(
        reference_index,
        load_predictions(path),
        fast_frechet=True,
    )
    return {
        "count": summary["count"],
        "missing": summary["missing"],
        **summary["means"],
    }


def main() -> None:
    args = parse_args()
    weights = [float(value) for value in args.weights.split(",") if value]
    reference_index = build_reference_index(load_manifest(args.manifest))
    args.output_root.mkdir(parents=True, exist_ok=True)
    results = []

    for weight in weights:
        tag = f"{args.split}_w{weight:.3f}"
        output_dir = args.output_root / tag
        seen_weight = weight if args.weight_key == "seen" else 0.5
        seen_tertiary = 1.0 - seen_weight
        tartan_weight = weight if args.weight_key == "tartan" else 0.5
        tartan_tertiary = 1.0 - tartan_weight
        command = [
            sys.executable,
            "-m",
            "worldnav.infer.run_pipeline",
            "--test-manifest",
            str(args.manifest),
            "--train-manifest",
            str(args.train_manifest),
            "--checkpoint-dir",
            str(args.primary_checkpoint),
            "--secondary-checkpoint-dir",
            str(args.secondary_checkpoint),
            "--secondary-lora-adapter",
            str(args.secondary_lora),
            "--tertiary-checkpoint-dir",
            str(args.tertiary_checkpoint),
            "--primary-cache",
            str(args.primary_cache),
            "--secondary-cache",
            str(args.secondary_cache),
            "--tertiary-cache",
            str(args.tertiary_cache),
            "--source-stats",
            str(args.source_stats),
            "--postprocess-config",
            str(args.postprocess_config),
            "--output-dir",
            str(output_dir),
            "--submission-prefix",
            tag,
            "--split",
            args.split,
            "--image-size",
            "256",
            "--secondary-image-size",
            "256",
            "--tertiary-image-size",
            "392",
            "--batch-size",
            "64",
            "--weighted-pool",
            "--adaptive-pool",
            "--hybrid-blend",
            "--blend-seen-weight",
            str(seen_weight),
            "--blend-tertiary-seen-weight",
            str(seen_tertiary),
            "--blend-tartan-weight",
            str(tartan_weight),
            "--blend-tertiary-tartan-weight",
            str(tartan_tertiary),
        ]
        log_path = args.output_root / f"{tag}.log"
        print(json.dumps({"running": tag, "log": str(log_path)}), flush=True)
        with log_path.open("w", encoding="utf-8") as handle:
            subprocess.run(
                command,
                cwd=REPO_ROOT,
                stdout=handle,
                stderr=subprocess.STDOUT,
                check=True,
            )

        entry = {
            "weight": weight,
            "seen_weight": seen_weight,
            "tartan_weight": tartan_weight,
            "outputs": {},
        }
        for kind in (
            "independent",
            "cross_style",
            "weighted_pool",
            "hybrid_blend",
        ):
            path = output_dir / f"{tag}_{kind}.json"
            if path.exists():
                entry["outputs"][kind] = _score(path, reference_index)
        results.append(entry)
        print(
            json.dumps(
                {
                    "weight": weight,
                    "scores": {
                        kind: round(metrics["score"], 3)
                        for kind, metrics in entry["outputs"].items()
                    },
                }
            ),
            flush=True,
        )

    summary_path = args.output_root / f"{args.split}_summary.json"
    summary_path.write_text(
        json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"summary": str(summary_path)}), flush=True)


if __name__ == "__main__":
    main()
