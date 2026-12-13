"""Generate Phase G test submissions from tuned per-source configurations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.eval.generate_submission import build_submission, write_submission
from worldnav.scripts.phase_g_core import (
    SourceConfig,
    build_retrieval,
    default_source_config,
    load_context,
    load_or_build_triplets,
    predict_with_config,
)

SOURCES = ("tartan_drive", "recon", "sacson", "scand", "stanford")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--source-stats", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--triplet-cache", type=Path, default=None)
    parser.add_argument(
        "--mode-override",
        choices=("none", "pool", "seen_mbr"),
        default="none",
        help="pool forces every source to pure consensus pooling; seen_mbr "
        "uses pool for tartan_drive and pooled_mbr for seen sources.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cache_paths = [
        args.cache_dir / "head_b_merged24k_test_with_source_256.npz",
        args.cache_dir / "head_b_e2e_test_with_source_256.npz",
        args.cache_dir / "head_b_e2e_v2_392_test_392.npz",
        args.cache_dir
        / "head_b_e2e_v2_392_mirror_test_with_source_392.npz",
    ]
    rows, raws, _ = load_context(
        args.manifest, cache_paths, args.source_stats
    )
    triplets = load_or_build_triplets(rows, args.triplet_cache)
    payload = json.loads(args.config.read_text(encoding="utf-8"))
    source_configs = payload.get("sources", payload)
    retrieval = build_retrieval(args.train_manifest)

    predictions: list[dict | None] = [None] * len(rows)
    for source in SOURCES:
        config_data = source_configs.get(source)
        if config_data is None:
            config = default_source_config(source)
        else:
            config = SourceConfig.from_dict(config_data)
        if args.mode_override == "pool":
            config = SourceConfig(
                weights=config.weights,
                stop_threshold=config.stop_threshold,
                step_mult=config.step_mult,
                shrink_factor=config.shrink_factor,
                deadband_deg=config.deadband_deg,
                pool_alpha=config.pool_alpha,
                stop_alpha=config.stop_alpha,
                adaptive_pool=config.adaptive_pool,
                closed_loop=config.closed_loop,
                mode="pool",
                retrieval_weight=0.0,
            )
        elif args.mode_override == "seen_mbr":
            is_tartan = source == "tartan_drive"
            config = SourceConfig(
                weights=config.weights,
                stop_threshold=config.stop_threshold,
                step_mult=config.step_mult,
                shrink_factor=config.shrink_factor,
                deadband_deg=config.deadband_deg,
                pool_alpha=config.pool_alpha,
                stop_alpha=config.stop_alpha,
                adaptive_pool=config.adaptive_pool,
                closed_loop=config.closed_loop,
                mode="pool" if is_tartan else "pooled_mbr",
                retrieval_weight=0.0 if is_tartan else (
                    config.retrieval_weight if config.retrieval_weight > 0 else 0.15
                ),
            )
        source_predictions = predict_with_config(
            rows,
            raws,
            triplets,
            config,
            retrieval if config.mode == "pooled_mbr" else None,
            {source},
        )
        for index, prediction in enumerate(source_predictions):
            if prediction is not None:
                predictions[index] = prediction

    missing = [
        str(row.get("episode_id"))
        for row, prediction in zip(rows, predictions)
        if prediction is None
    ]
    if missing:
        raise ValueError(f"{len(missing)} episodes have no prediction")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / f"{args.prefix}.json"
    zip_path = args.output_dir / f"{args.prefix}.zip"
    summary = write_submission(
        build_submission(predictions, "test"),
        json_path,
        zip_path,
        zip_member="test.json",
    )
    print(
        json.dumps(
            {
                "episodes": len(rows),
                "zip": str(zip_path),
                "summary": summary,
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
