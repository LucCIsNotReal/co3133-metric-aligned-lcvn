"""Generate Phase H 7B+3B cross-scale test submissions from raw caches."""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.eval.generate_submission import build_submission, write_submission
from worldnav.scripts.phase_h_core import (
    MODEL_NAMES,
    SourceConfig,
    build_retrieval,
    build_retrieval_anchors,
    load_context,
    load_or_build_triplets,
    predict_with_config,
)

SOURCES = ("tartan_drive", "recon", "sacson", "scand", "stanford")
TTA_SUPPORT_WEIGHTS = [0.0, 0.0, 0.05, 0.05, 0.45, 0.45]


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
    parser.add_argument("--test-triplets", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--mode-override",
        choices=("none", "tta_support", "pool"),
        default="none",
    )
    return parser.parse_args()


def _predict_chunk(task: tuple) -> list[tuple[int, dict]]:
    source, rows, raws, triplets, config_data, original_indices, anchors = task
    config = SourceConfig.from_dict(config_data)
    predictions = predict_with_config(
        rows,
        raws,
        triplets,
        config,
        None,
        {source},
        anchors,
    )
    return [
        (original_indices[index], prediction)
        for index, prediction in enumerate(predictions)
        if prediction is not None
    ]


def _chunk_tasks(
    source: str,
    rows: list[dict],
    raws: list[list[dict]],
    triplets: list[list[int]],
    config: SourceConfig,
    workers: int,
    retrieval_anchors: dict[str, list[list[list[float]]]],
) -> list[tuple]:
    if not triplets:
        return []
    chunk_size = max(1, math.ceil(len(triplets) / workers))
    tasks = []
    for start in range(0, len(triplets), chunk_size):
        groups = triplets[start : start + chunk_size]
        original_indices = sorted({index for group in groups for index in group})
        local_index = {
            original: index for index, original in enumerate(original_indices)
        }
        local_triplets = [
            [local_index[index] for index in group] for group in groups
        ]
        chunk_anchors = {
            str(rows[index].get("episode_id")): retrieval_anchors[
                str(rows[index].get("episode_id"))
            ]
            for index in original_indices
            if str(rows[index].get("episode_id")) in retrieval_anchors
        }
        tasks.append(
            (
                source,
                [rows[index] for index in original_indices],
                [
                    [model_raw[index] for index in original_indices]
                    for model_raw in raws
                ],
                local_triplets,
                config.to_dict(),
                original_indices,
                chunk_anchors,
            )
        )
    return tasks


def cache_paths(cache_dir: Path, split: str = "test") -> list[Path]:
    source_name = "test_with_source" if split == "test" else split
    return [
        cache_dir / f"head_b_merged24k_{source_name}_256.npz",
        cache_dir / f"head_b_e2e_{source_name}_256.npz",
        cache_dir / f"head_b_e2e_v2_392_{split}_392.npz",
        cache_dir / f"head_b_e2e_v2_392_mirror_{source_name}_392.npz",
        cache_dir / f"head_b_qwen7b_{source_name}_392.npz",
        cache_dir / f"head_b_qwen7b_mirror_{source_name}_392.npz",
    ]


def main() -> None:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    paths = cache_paths(args.cache_dir)
    for path in paths:
        if not path.exists():
            raise FileNotFoundError(path)
    rows, raws, _ = load_context(
        args.manifest, paths, args.source_stats, require_image=False
    )
    triplet_cache = args.test_triplets or args.triplet_cache
    triplets = load_or_build_triplets(rows, triplet_cache, split="test")
    payload = json.loads(args.config.read_text(encoding="utf-8"))
    source_configs = payload.get("sources", payload)
    for source in SOURCES:
        if source not in source_configs:
            raise KeyError(f"missing config for {source}")
    pooled_sources = (
        {
            source
            for source in SOURCES
            if source_configs[source].get("mode") == "pooled_mbr"
            and float(source_configs[source].get("retrieval_weight", 0.0)) != 0.0
        }
        if args.mode_override == "none"
        else set()
    )
    retrieval_anchors = {}
    if pooled_sources:
        retrieval = build_retrieval(args.train_manifest)
        retrieval_anchors = build_retrieval_anchors(
            rows, retrieval, pooled_sources
        )
        del retrieval

    predictions: list[dict | None] = [None] * len(rows)
    with ProcessPoolExecutor(max_workers=args.workers) as executor:
        for source in SOURCES:
            config_data = source_configs.get(source)
            config = SourceConfig.from_dict(config_data)
            if args.mode_override == "tta_support":
                config = SourceConfig(
                    weights=list(TTA_SUPPORT_WEIGHTS),
                    stop_threshold=config.stop_threshold,
                    step_mult=config.step_mult,
                    shrink_factor=config.shrink_factor,
                    deadband_deg=config.deadband_deg,
                    yaw_shrink=config.yaw_shrink,
                    smooth_xy=config.smooth_xy,
                    tangent_blend=config.tangent_blend,
                    pool_alpha=config.pool_alpha,
                    stop_alpha=config.stop_alpha,
                    adaptive_pool=config.adaptive_pool,
                    closed_loop=config.closed_loop,
                    mode="pool",
                    retrieval_weight=0.0,
                )
            elif args.mode_override == "pool":
                config = SourceConfig(
                    weights=config.weights,
                    stop_threshold=config.stop_threshold,
                    step_mult=config.step_mult,
                    shrink_factor=config.shrink_factor,
                    deadband_deg=config.deadband_deg,
                    yaw_shrink=config.yaw_shrink,
                    smooth_xy=config.smooth_xy,
                    tangent_blend=config.tangent_blend,
                    pool_alpha=config.pool_alpha,
                    stop_alpha=config.stop_alpha,
                    adaptive_pool=config.adaptive_pool,
                    closed_loop=config.closed_loop,
                    mode="pool",
                    retrieval_weight=0.0,
                )
            source_triplets = [
                group
                for group in triplets
                if any(str(rows[index].get("source")) == source for index in group)
            ]
            tasks = _chunk_tasks(
                source,
                rows,
                raws,
                source_triplets,
                config,
                args.workers,
                retrieval_anchors,
            )
            for chunk_predictions in executor.map(_predict_chunk, tasks):
                for index, prediction in chunk_predictions:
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
                "model_names": list(MODEL_NAMES),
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
