"""Compute full per-source Phase H validation metrics from raw caches."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.eval.local_scorer import build_reference_index, score_predictions
from worldnav.scripts.generate_phase_h_submission import (
    SOURCES,
    TTA_SUPPORT_WEIGHTS,
    cache_paths,
)
from worldnav.scripts.phase_h_core import (
    SourceConfig,
    build_retrieval,
    load_context,
    load_or_build_triplets,
    predict_with_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-seen", required=True, type=Path)
    parser.add_argument("--val-unseen", required=True, type=Path)
    parser.add_argument("--val-seen-triplets", type=Path, default=None)
    parser.add_argument("--val-unseen-triplets", type=Path, default=None)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--source-stats", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--mode-override", choices=("none", "tta_support"), default="none"
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.config.read_text(encoding="utf-8"))
    source_configs = payload.get("sources", payload)
    retrieval = build_retrieval(args.train_manifest)
    contexts = {}
    for split, manifest in (
        ("val_seen", args.val_seen),
        ("val_unseen", args.val_unseen),
    ):
        rows, raws, _ = load_context(
            manifest,
            cache_paths(args.cache_dir, split),
            args.source_stats,
            require_image=False,
        )
        triplet_cache = (
            args.val_seen_triplets
            if split == "val_seen"
            else args.val_unseen_triplets
        )
        contexts[split] = {
            "rows": rows,
            "raws": raws,
            "triplets": load_or_build_triplets(rows, triplet_cache, split=split),
            "reference": build_reference_index(rows, split=None),
        }

    output: dict[str, dict] = {}
    for source in SOURCES:
        split = "val_unseen" if source == "tartan_drive" else "val_seen"
        context = contexts[split]
        rows = context["rows"]
        raws = context["raws"]
        triplets = context["triplets"]
        source_indices = [
            index
            for index, row in enumerate(rows)
            if str(row.get("source")) == source
        ]
        source_triplets = [
            indices
            for indices in triplets
            if any(index in source_indices for index in indices)
        ]
        config = SourceConfig.from_dict(source_configs[source])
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
        predictions = predict_with_config(
            rows,
            raws,
            source_triplets,
            config,
            retrieval if config.mode == "pooled_mbr" else None,
            {source},
        )
        values = [prediction for prediction in predictions if prediction]
        scored = score_predictions(
            context["reference"],
            values,
            fast_frechet=False,
        )
        means = scored["means"]
        output[source] = {
            "split": split,
            "rows": len(values),
            "sr": round(means["sr"], 4),
            "ate": round(means["ate"], 4),
            "rpe": round(means["rpe"], 4),
            "frf": round(means["frf"], 4),
            "htf": round(means["htf"], 4),
            "score": round(means["score"], 4),
            "config": config.normalized(source).to_dict(),
        }
        print(
            json.dumps(
                {
                    "source": source,
                    "sr": output[source]["sr"],
                    "frf": output[source]["frf"],
                    "score": output[source]["score"],
                }
            ),
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"output": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
