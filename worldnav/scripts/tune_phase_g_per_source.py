"""Coordinate-grid tune Phase G parameters independently for each LCVN source."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.scripts.phase_g_core import (
    MODEL_NAMES,
    SourceConfig,
    build_retrieval,
    build_triplets,
    default_source_config,
    load_context,
    predict_with_config,
    score_predictions_for_source,
)

SOURCES = ("tartan_drive", "recon", "sacson", "scand", "stanford")

WEIGHT_CANDIDATES = (
    (0.40, 0.00, 0.30, 0.30),
    (0.40, 0.00, 0.40, 0.20),
    (0.30, 0.10, 0.30, 0.30),
    (0.00, 0.40, 0.30, 0.30),
    (0.00, 0.30, 0.35, 0.35),
    (0.00, 0.20, 0.40, 0.40),
    (0.10, 0.30, 0.30, 0.30),
    (0.10, 0.20, 0.35, 0.35),
    (0.15, 0.25, 0.30, 0.30),
    (0.20, 0.20, 0.30, 0.30),
    (0.25, 0.25, 0.25, 0.25),
    (0.00, 0.00, 0.50, 0.50),
)

GRID = {
    "pool_alpha": (0.5, 0.75, 0.9, 1.0),
    "stop_alpha": (0.5, 1.0),
    "adaptive_pool": (False, True),
    "stop_threshold": (0.25, 0.35, 0.45, 0.5, 0.55, 0.65),
    "step_mult": (0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2, 1.25),
    "shrink_factor": (0.9, 0.93, 0.95, 0.97, 1.0),
    "deadband_deg": (0.0, 1.5, 2.5, 4.0),
    "closed_loop": (False, True),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-seen", required=True, type=Path)
    parser.add_argument("--val-unseen", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--source-stats", required=True, type=Path)
    parser.add_argument("--output-config", required=True, type=Path)
    parser.add_argument("--output-report", required=True, type=Path)
    return parser.parse_args()


def _cache_paths(cache_dir: Path, split: str) -> list[Path]:
    old_suffix = "groups100" if split in ("val_seen", "val_unseen") else split
    return [
        cache_dir / f"head_b_merged24k_{split}_{old_suffix}_256.npz",
        cache_dir / f"head_b_e2e_{split}_{old_suffix}_256.npz",
        cache_dir / f"head_b_e2e_v2_392_{split}_392.npz",
        cache_dir / f"head_b_e2e_v2_392_mirror_{split}_392.npz",
    ]


def main() -> None:
    args = parse_args()
    contexts = {}
    for split, manifest in (
        ("val_seen", args.val_seen),
        ("val_unseen", args.val_unseen),
    ):
        rows, raws, stats = load_context(
            manifest, _cache_paths(args.cache_dir, split), args.source_stats
        )
        contexts[split] = {
            "rows": rows,
            "raws": raws,
            "stats": stats,
            "triplets": build_triplets(rows),
        }
    retrieval = build_retrieval(args.train_manifest)
    configs: dict[str, dict] = {}
    report: dict[str, dict] = {}

    for source in SOURCES:
        split = "val_unseen" if source == "tartan_drive" else "val_seen"
        context = contexts[split]
        rows = context["rows"]
        raws = context["raws"]
        triplets = context["triplets"]
        source_indices = {
            index
            for index, row in enumerate(rows)
            if str(row.get("source")) == source
        }
        source_triplets = [
            indices
            for indices in triplets
            if any(index in source_indices for index in indices)
        ]

        def score(config: SourceConfig) -> float:
            predictions = predict_with_config(
                rows,
                raws,
                source_triplets,
                config,
                retrieval if config.mode == "pooled_mbr" else None,
                {source},
            )
            return score_predictions_for_source(predictions, rows, source)

        best = default_source_config(source)
        baseline_score = score(best)
        best_score = baseline_score

        for weights in WEIGHT_CANDIDATES:
            candidate = replace(best, weights=list(weights))
            value = score(candidate)
            if value > best_score:
                best, best_score = candidate, value
        after_weights = best_score

        for _ in range(2):
            for key, values in GRID.items():
                for value in values:
                    candidate = replace(best, **{key: value})
                    score_value = score(candidate)
                    if score_value > best_score:
                        best, best_score = candidate, score_value

        after_params = best_score
        best_mode = "pool"
        for retrieval_weight in (0.0, 0.15, 0.3, 0.5):
            candidate = replace(
                best,
                mode="pooled_mbr",
                retrieval_weight=retrieval_weight,
            )
            value = score(candidate)
            if value > best_score:
                best, best_score = candidate, value
                best_mode = "pooled_mbr"

        configs[source] = best.to_dict()
        report[source] = {
            "split": split,
            "episodes": len(source_indices),
            "baseline": round(baseline_score, 4),
            "after_weights": round(after_weights, 4),
            "after_params": round(after_params, 4),
            "best": round(best_score, 4),
            "mode": best_mode,
            "config": best.to_dict(),
        }
        print(
            json.dumps(
                {
                    "source": source,
                    "baseline": round(baseline_score, 3),
                    "after_weights": round(after_weights, 3),
                    "after_params": round(after_params, 3),
                    "best": round(best_score, 3),
                    "mode": best_mode,
                }
            ),
            flush=True,
        )

    payload = {
        "model_names": list(MODEL_NAMES),
        "sources": configs,
    }
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps({"config": str(args.output_config)}), flush=True)


if __name__ == "__main__":
    main()
