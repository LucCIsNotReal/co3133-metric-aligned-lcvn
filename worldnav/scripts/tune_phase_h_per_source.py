"""Tune constrained 7B+3B cross-scale ensemble parameters per source.

Phase I extends the Phase H search with FRF/HTF-oriented parameters, expands
the seen-source grid, and uses a local CPU process pool.  The shortlist is
rescored with the exact CodaBench-style Frechet routine before selection.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.scripts.generate_phase_h_submission import cache_paths
from worldnav.scripts.phase_h_core import (
    MODEL_NAMES,
    SourceConfig,
    build_retrieval,
    default_source_config,
    load_context,
    load_or_build_triplets,
    metrics_for_source,
    predict_with_config,
)

SOURCES = ("tartan_drive", "recon", "sacson", "scand", "stanford")

WEIGHT_CANDIDATES = (
    (0.15, 0.00, 0.10, 0.10, 0.325, 0.325),
    (0.10, 0.00, 0.05, 0.05, 0.400, 0.400),
    (0.05, 0.05, 0.05, 0.05, 0.400, 0.400),
    (0.00, 0.00, 0.10, 0.10, 0.400, 0.400),
    (0.20, 0.00, 0.10, 0.10, 0.300, 0.300),
    (0.05, 0.10, 0.05, 0.05, 0.375, 0.375),
    (0.00, 0.10, 0.15, 0.15, 0.300, 0.300),
    (0.25, 0.00, 0.05, 0.05, 0.325, 0.325),
    (0.00, 0.00, 0.15, 0.15, 0.35, 0.35),
    (0.00, 0.00, 0.20, 0.20, 0.30, 0.30),
    (0.00, 0.00, 0.05, 0.05, 0.45, 0.45),
    (0.30, 0.00, 0.05, 0.05, 0.30, 0.30),
)

GRID_TARTAN = {
    "pool_alpha": (0.70, 0.85, 1.0),
    "stop_alpha": (0.5, 1.0),
    "stop_threshold": (0.25, 0.35, 0.45, 0.55, 0.65),
    "step_mult": (0.95, 1.0, 1.05, 1.10, 1.15, 1.20),
    "shrink_factor": (0.96, 0.98, 1.0),
    "deadband_deg": (0.0, 1.5, 2.0, 2.5),
    "yaw_shrink": (0.55, 0.65, 0.70, 0.75, 0.85, 0.90, 0.95, 1.0),
    "smooth_xy": (0.0, 0.20, 0.40, 0.60),
    "tangent_blend": (0.0, 0.15, 0.30, 0.50, 0.75),
    "closed_loop": (False, True),
    "adaptive_pool": (False, True),
}

GRID_SEEN = {
    "pool_alpha": (0.5, 0.7, 0.85, 1.0),
    "stop_alpha": (0.5, 1.0),
    "stop_threshold": (0.15, 0.20, 0.25, 0.30, 0.35, 0.45, 0.55, 0.65, 0.75),
    "step_mult": (0.85, 0.90, 0.95, 1.0, 1.05, 1.10, 1.15, 1.20),
    "shrink_factor": (0.78, 0.82, 0.86, 0.90, 0.93, 0.95, 0.96, 0.98, 1.0),
    "deadband_deg": (0.0, 1.5, 2.5, 4.0, 6.0),
    "yaw_shrink": (0.55, 0.65, 0.70, 0.75, 0.85, 0.90, 0.95, 1.0),
    "smooth_xy": (0.0, 0.20, 0.40, 0.60),
    "tangent_blend": (0.0, 0.15, 0.30, 0.50, 0.75),
    "closed_loop": (False, True),
    "adaptive_pool": (False, True),
}

RETRIEVAL_WEIGHTS_SEEN = (0.0, 0.15, 0.30, 0.50)
RETRIEVAL_WEIGHTS_TARTAN = (0.0, 0.15)

_WORKER: dict = {}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--val-seen", required=True, type=Path)
    parser.add_argument("--val-unseen", required=True, type=Path)
    parser.add_argument("--val-seen-triplets", type=Path, default=None)
    parser.add_argument("--val-unseen-triplets", type=Path, default=None)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--source-stats", required=True, type=Path)
    parser.add_argument("--output-config", required=True, type=Path)
    parser.add_argument("--output-report", required=True, type=Path)
    parser.add_argument("--output-metrics", type=Path, default=None)
    parser.add_argument("--init-config", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--fast-top-k", type=int, default=5)
    parser.add_argument("--rounds", type=int, default=2)
    return parser.parse_args()


def _split_for(source: str) -> str:
    return "val_unseen" if source == "tartan_drive" else "val_seen"


def _init_worker(init: dict) -> None:
    # Keep numpy/BLAS single-threaded; parallelism is at the process level.
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    _WORKER.clear()
    _WORKER["cache_dir"] = Path(init["cache_dir"])
    _WORKER["source_stats"] = Path(init["source_stats"])
    _WORKER["retrieval"] = build_retrieval(Path(init["train_manifest"]))
    _WORKER["contexts"] = {}
    for split, manifest_key, triplet_key in (
        ("val_seen", "val_seen", "val_seen_triplets"),
        ("val_unseen", "val_unseen", "val_unseen_triplets"),
    ):
        rows, raws, _ = load_context(
            Path(init[manifest_key]),
            cache_paths(_WORKER["cache_dir"], split),
            _WORKER["source_stats"],
            require_image=False,
        )
        triplets = load_or_build_triplets(
            rows,
            Path(init[triplet_key]) if init.get(triplet_key) else None,
            split=split,
        )
        _WORKER["contexts"][split] = {
            "rows": rows,
            "raws": raws,
            "triplets": triplets,
        }
    _WORKER["source_triplets"] = {}


def _source_triplets(source: str) -> list[list[int]]:
    split = _split_for(source)
    key = (split, source)
    cached = _WORKER["source_triplets"].get(key)
    if cached is not None:
        return cached
    context = _WORKER["contexts"][split]
    indices = {
        index
        for index, row in enumerate(context["rows"])
        if str(row.get("source")) == source
    }
    triplets = [
        group
        for group in context["triplets"]
        if any(index in indices for index in group)
    ]
    _WORKER["source_triplets"][key] = triplets
    return triplets


def _score_task(task: tuple[str, dict, bool]) -> dict[str, float]:
    source, config_data, fast_frechet = task
    split = _split_for(source)
    context = _WORKER["contexts"][split]
    config = SourceConfig.from_dict(config_data).normalized(source)
    predictions = predict_with_config(
        context["rows"],
        context["raws"],
        _source_triplets(source),
        config,
        _WORKER["retrieval"] if config.mode == "pooled_mbr" else None,
        {source},
    )
    return metrics_for_source(
        predictions, context["rows"], source, fast_frechet=fast_frechet
    )


def _config_key(config: SourceConfig) -> str:
    return json.dumps(config.to_dict(), sort_keys=True, separators=(",", ":"))


def _evaluate_stage(
    executor: ProcessPoolExecutor,
    source: str,
    candidates: list[SourceConfig],
    fast_frechet: bool,
    evaluated: list[tuple[float, SourceConfig]] | None,
    dedupe: set[str],
) -> list[tuple[SourceConfig, dict[str, float]]]:
    unique: list[SourceConfig] = []
    for config in candidates:
        key = _config_key(config)
        if key in dedupe:
            continue
        dedupe.add(key)
        unique.append(config)
    if not unique:
        return []
    tasks = [(source, config.to_dict(), fast_frechet) for config in unique]
    metrics_list = list(executor.map(_score_task, tasks))
    results = list(zip(unique, metrics_list))
    if evaluated is not None:
        evaluated.extend((metrics["score"], config) for config, metrics in results)
    return results


def _best(
    results: list[tuple[SourceConfig, dict[str, float]]]
) -> tuple[SourceConfig, dict[str, float]]:
    if not results:
        raise RuntimeError("no candidate results")
    return max(results, key=lambda item: item[1]["score"])


def _round_metrics(metrics: dict[str, float]) -> dict[str, float]:
    return {key: round(float(value), 4) for key, value in metrics.items()}


def main() -> None:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    if args.fast_top_k <= 0:
        raise ValueError("--fast-top-k must be positive")

    init = {
        "cache_dir": str(args.cache_dir),
        "source_stats": str(args.source_stats),
        "train_manifest": str(args.train_manifest),
        "val_seen": str(args.val_seen),
        "val_unseen": str(args.val_unseen),
        "val_seen_triplets": str(args.val_seen_triplets) if args.val_seen_triplets else "",
        "val_unseen_triplets": str(args.val_unseen_triplets) if args.val_unseen_triplets else "",
    }
    initial_configs = {}
    if args.init_config is not None:
        initial_payload = json.loads(
            args.init_config.read_text(encoding="utf-8")
        )
        initial_configs = initial_payload.get("sources", initial_payload)

    configs: dict[str, dict] = {}
    report: dict[str, dict] = {}
    exact_metrics: dict[str, dict] = {}

    with ProcessPoolExecutor(
        max_workers=args.workers, initializer=_init_worker, initargs=(init,)
    ) as executor:
        for source in SOURCES:
            split = _split_for(source)
            grid = GRID_TARTAN if source == "tartan_drive" else GRID_SEEN
            retrieval_weights = (
                RETRIEVAL_WEIGHTS_TARTAN
                if source == "tartan_drive"
                else RETRIEVAL_WEIGHTS_SEEN
            )

            initial_config = (
                SourceConfig.from_dict(initial_configs[source]).normalized(source)
                if source in initial_configs
                else default_source_config(source)
            )
            best = initial_config
            dedupe: set[str] = set()
            evaluated: list[tuple[float, SourceConfig]] = []
            baseline_result = _evaluate_stage(
                executor, source, [initial_config], True, evaluated, dedupe
            )
            baseline_metrics = _best(baseline_result)[1]
            best_score = baseline_metrics["score"]

            weight_results = _evaluate_stage(
                executor,
                source,
                [replace(best, weights=list(weights)) for weights in WEIGHT_CANDIDATES],
                True,
                evaluated,
                dedupe,
            )
            if weight_results:
                candidate, metrics = _best(weight_results)
                if metrics["score"] > best_score:
                    best, best_score = candidate, metrics["score"]
            after_weights = best_score

            for _ in range(args.rounds):
                for key, values in grid.items():
                    candidates = [replace(best, **{key: value}) for value in values]
                    results = _evaluate_stage(
                        executor, source, candidates, True, evaluated, dedupe
                    )
                    if results:
                        candidate, candidate_metrics = _best(results)
                        if candidate_metrics["score"] > best_score:
                            best, best_score = candidate, candidate_metrics["score"]
            after_params = best_score

            mode_candidates = [
                replace(best, mode=mode, retrieval_weight=retrieval_weight)
                for retrieval_weight in retrieval_weights
                for mode in ("pool", "pooled_mbr")
            ]
            mode_results = _evaluate_stage(
                executor, source, mode_candidates, True, evaluated, dedupe
            )
            if mode_results:
                mode_best, metrics = _best(mode_results)
                if metrics["score"] > best_score:
                    best, best_score = mode_best, metrics["score"]
            fast_best = best_score

            shortlist = [
                config
                for _, config in sorted(
                    evaluated, key=lambda item: item[0], reverse=True
                )[: args.fast_top_k]
            ]
            if all(_config_key(config) != _config_key(initial_config) for config in shortlist):
                shortlist.append(initial_config)
            exact_results = _evaluate_stage(
                executor, source, shortlist, False, None, set()
            )
            best, exact_metrics[source] = _best(exact_results)
            best = best.normalized(source)
            configs[source] = best.to_dict()
            report[source] = {
                "split": split,
                "baseline_fast": round(baseline_metrics["score"], 4),
                "after_weights_fast": round(after_weights, 4),
                "after_params_fast": round(after_params, 4),
                "fast_best": round(fast_best, 4),
                "exact_metrics": _round_metrics(exact_metrics[source]),
                "shortlist_exact_scores": [
                    round(result[1]["score"], 4) for result in exact_results
                ],
                "mode": best.mode,
                "config": best.to_dict(),
            }
            print(
                json.dumps(
                    {
                        "source": source,
                        "fast_best": round(fast_best, 3),
                        "exact_score": round(exact_metrics[source]["score"], 3),
                        "exact_frf": round(exact_metrics[source]["frf"], 4),
                        "exact_htf": round(exact_metrics[source]["htf"], 4),
                        "mode": best.mode,
                        "weights": [round(value, 3) for value in best.weights],
                    }
                ),
                flush=True,
            )

    payload = {"model_names": list(MODEL_NAMES), "sources": configs}
    args.output_config.parent.mkdir(parents=True, exist_ok=True)
    args.output_config.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    metrics_output = args.output_metrics or args.output_report.with_name(
        "phase_i_tune_metrics.json"
    )
    metrics_output.parent.mkdir(parents=True, exist_ok=True)
    metrics_output.write_text(
        json.dumps(exact_metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "config": str(args.output_config),
                "report": str(args.output_report),
                "metrics": str(metrics_output),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
