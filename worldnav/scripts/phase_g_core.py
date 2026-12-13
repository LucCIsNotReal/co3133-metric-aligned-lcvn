"""Shared Phase G inference helpers for cache-based consensus prediction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from worldnav.baselines.retrieval import RetrievalIndex
from worldnav.data.geometry import DEFAULT_SOURCE_STEP_SCALE
from worldnav.data.lcvn_dataset import load_manifest_rows
from worldnav.eval.ensemble import (
    adaptive_alpha_from_weight,
    instruction_detail_weights,
    pool_group_raw_predictions,
    split_into_style_triplets,
)
from worldnav.eval.mbr import select_best_trajectory_mbr
from worldnav.eval.metric import compute_episode_metrics, integrate_local_actions
from worldnav.eval.postprocess import postprocess_poses_to_actions
from worldnav.infer.prediction_cache import load_cache_for_rows
from worldnav.models.prompt import load_source_stats

MODEL_NAMES = (
    "merged24k",
    "e2e",
    "v2_392",
    "v2_392_mirror",
)

DEFAULT_SETTINGS = {
    "stop_threshold": 0.5,
    "step_mult": 1.0,
    "shrink_factor": 0.95,
    "deadband_deg": 2.0,
    "pool_alpha": 0.75,
    "stop_alpha": 1.0,
    "adaptive_pool": True,
    "closed_loop": False,
    "mode": "pool",
    "retrieval_weight": 0.0,
}


@dataclass
class SourceConfig:
    weights: list[float]
    stop_threshold: float = 0.5
    step_mult: float = 1.0
    shrink_factor: float = 0.95
    deadband_deg: float = 2.0
    pool_alpha: float = 0.75
    stop_alpha: float = 1.0
    adaptive_pool: bool = True
    closed_loop: bool = False
    mode: str = "pool"
    retrieval_weight: float = 0.0

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["model_names"] = list(MODEL_NAMES)
        return payload

    @classmethod
    def from_dict(cls, payload: dict) -> "SourceConfig":
        values = {key: payload[key] for key in cls.__dataclass_fields__}
        values["weights"] = [float(value) for value in values["weights"]]
        return cls(**values)


def load_context(
    manifest: Path,
    cache_paths: list[Path],
    source_stats: Path,
) -> tuple[list[dict], list[list[dict]], dict]:
    rows = load_manifest_rows(
        manifest, limit=0, require_actions=False, require_image=True
    )
    raws = [load_cache_for_rows(path, rows) for path in cache_paths]
    # Guard against mirror caches created before the step-1 origin-zeroing fix:
    # if raws[3] (v2_392_mirror) has step 1 zeroed out, restore its step-1 forward
    # x from raws[2] (v2_392) and negated lateral/yaw so step 1 is never stationary.
    if len(raws) >= 4:
        for orig_item, mir_item in zip(raws[2], raws[3]):
            mir_poses = np.asarray(mir_item["poses"], dtype=float)
            orig_poses = np.asarray(orig_item["poses"], dtype=float)
            if (
                mir_poses.shape[0] > 0
                and orig_poses.shape[0] > 0
                and np.allclose(mir_poses[0], 0.0)
                and not np.allclose(orig_poses[0], 0.0)
            ):
                fixed = mir_poses.copy()
                fixed[0, 0] = orig_poses[0, 0]
                fixed[0, 1] = orig_poses[0, 1]
                fixed[0, 2] = orig_poses[0, 2]
                mir_item["poses"] = fixed
    stats = load_source_stats(source_stats)
    return rows, raws, stats


def blend_raw(raws: list[list[dict]], weights: list[float]) -> list[dict]:
    if len(raws) != len(weights):
        raise ValueError("raws and weights must align")
    total = float(sum(weights))
    if total <= 0:
        raise ValueError("weights must sum to a positive value")
    result: list[dict] = []
    for records in zip(*raws):
        length = min(len(item["poses"]) for item in records)
        poses = sum(
            float(weight) * np.asarray(item["poses"][:length], dtype=float)
            for item, weight in zip(records, weights)
        ) / total
        stops = sum(
            float(weight) * np.asarray(item["stops"][:length], dtype=float)
            for item, weight in zip(records, weights)
        ) / total
        result.append(
            {"source": records[0]["source"], "poses": poses, "stops": stops}
        )
    return result


def build_triplets(rows: list[dict]) -> list[list[int]]:
    groups: dict[str, list[int]] = {}
    path_to_digest: dict[str, str] = {}
    for index, row in enumerate(rows):
        path = str(row.get("image_path") or "")
        if path not in path_to_digest:
            path_to_digest[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        digest = path_to_digest[path]
        if digest not in groups:
            groups[digest] = []
        groups[digest].append(index)
    triplets: list[list[int]] = []
    for indices in groups.values():
        triplets.extend(split_into_style_triplets(indices, rows))
    return triplets


def load_or_build_triplets(
    rows: list[dict], cache_path: Path | None = None
) -> list[list[int]]:
    if cache_path is not None and cache_path.exists():
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
        return [[int(index) for index in item] for item in payload]
    triplets = build_triplets(rows)
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(
            json.dumps(triplets), encoding="utf-8"
        )
    return triplets


def _truncate(poses: np.ndarray, stops: np.ndarray, threshold: float) -> np.ndarray:
    valid = int(poses.shape[0])
    for index, value in enumerate(stops):
        if float(value) >= threshold:
            valid = max(1, index)
            break
    return np.vstack((np.zeros((1, 3), dtype=float), poses[:valid]))


def _pool_triplet(
    rows: list[dict],
    raw: list[dict],
    indices: list[int],
    cfg: SourceConfig,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    instructions = [str(rows[index].get("instruction", "")) for index in indices]
    detail = instruction_detail_weights(instructions)
    if cfg.adaptive_pool:
        alphas = [adaptive_alpha_from_weight(weight) for weight in detail]
    else:
        alphas = [cfg.pool_alpha] * len(indices)
    return pool_group_raw_predictions(
        [raw[index]["poses"] for index in indices],
        [raw[index]["stops"] for index in indices],
        weights=detail,
        alpha=cfg.pool_alpha,
        stop_alpha=cfg.stop_alpha,
        adaptive_alphas=alphas if cfg.adaptive_pool else None,
    )


def _actions_from_pooled(
    poses: np.ndarray,
    stops: np.ndarray,
    source: str,
    cfg: SourceConfig,
) -> list[list[float]]:
    base_scale = float(
        DEFAULT_SOURCE_STEP_SCALE.get(source, DEFAULT_SOURCE_STEP_SCALE["lcvn"])
    )
    truncated = _truncate(poses, stops, cfg.stop_threshold)
    return postprocess_poses_to_actions(
        truncated,
        source,
        step_scale=base_scale * cfg.step_mult,
        deadband_deg=cfg.deadband_deg,
        shrink_factor=cfg.shrink_factor,
        clamp_margin=1.15,
        closed_loop=cfg.closed_loop,
    )


def _candidate_variants(
    rows: list[dict],
    model_sets: list[list[dict]],
    indices: list[int],
    cfg: SourceConfig,
) -> list[list[list[float]]]:
    candidates: list[list[list[float]]] = []
    offsets = (
        (cfg.stop_threshold, cfg.step_mult),
        (max(0.15, cfg.stop_threshold - 0.10), cfg.step_mult),
        (min(0.85, cfg.stop_threshold + 0.10), cfg.step_mult),
    )
    for model_index, model_raw in enumerate(model_sets):
        pooled_poses, pooled_stops = _pool_triplet(
            rows, model_raw, indices, cfg
        )
        # Use the consensus-pooled trajectory (alpha=1.0 across triplet) as candidate
        consensus_poses, consensus_stops = pool_group_raw_predictions(
            [model_raw[index]["poses"] for index in indices],
            [model_raw[index]["stops"] for index in indices],
            weights=instruction_detail_weights(
                [str(rows[index].get("instruction", "")) for index in indices]
            ),
            alpha=1.0,
            stop_alpha=1.0,
        )
        active_offsets = offsets if model_index == 0 else offsets[:1]
        for threshold, step_mult in active_offsets:
            variant_cfg = SourceConfig(
                weights=cfg.weights,
                stop_threshold=threshold,
                step_mult=step_mult,
                shrink_factor=cfg.shrink_factor,
                deadband_deg=cfg.deadband_deg,
                pool_alpha=cfg.pool_alpha,
                stop_alpha=cfg.stop_alpha,
                adaptive_pool=cfg.adaptive_pool,
                closed_loop=cfg.closed_loop,
            )
            candidates.append(
                _actions_from_pooled(
                    consensus_poses[0],
                    consensus_stops[0],
                    str(rows[indices[0]].get("source", "lcvn")),
                    variant_cfg,
                )
            )
        if model_index == 0:
            for pose, stop in zip(pooled_poses, pooled_stops):
                candidates.append(
                    _actions_from_pooled(
                        pose,
                        stop,
                        str(rows[indices[0]].get("source", "lcvn")),
                        cfg,
                    )
                )
    return candidates


def _utility(
    candidate: list[list[float]],
    candidates: list[list[list[float]]],
    anchors: list[list[list[float]]],
    retrieval_weight: float,
) -> float:
    candidate_xy, candidate_yaw = integrate_local_actions(candidate)
    total = 0.0
    count = 0
    for other in candidates:
        if other is candidate:
            continue
        xy, yaw = integrate_local_actions(other)
        total += compute_episode_metrics(
            candidate_xy, candidate_yaw, xy, yaw, fast_frechet=True
        )["score"]
        count += 1
    if count:
        total /= count
    anchor_total = 0.0
    anchor_count = 0
    for anchor in anchors:
        xy, yaw = integrate_local_actions(anchor)
        anchor_total += compute_episode_metrics(
            candidate_xy, candidate_yaw, xy, yaw, fast_frechet=True
        )["score"]
        anchor_count += 1
    if anchor_count:
        total = (
            total + retrieval_weight * anchor_total / anchor_count
        ) / (1.0 + retrieval_weight)
    return total


def predict_with_config(
    rows: list[dict],
    raws: list[list[dict]],
    triplets: list[list[int]],
    cfg: SourceConfig,
    retrieval: RetrievalIndex | None = None,
    sources: set[str] | None = None,
) -> list[dict | None]:
    blended = blend_raw(raws, cfg.weights)
    model_sets = (
        [
            blended,
            blend_raw(raws, [0.0, 0.4, 0.3, 0.3]),
            blend_raw(raws, [0.2, 0.2, 0.3, 0.3]),
            blend_raw(raws, [0.0, 0.0, 0.5, 0.5]),
        ]
        if cfg.mode == "pooled_mbr"
        else []
    )
    predictions: list[dict | None] = [None] * len(rows)
    for indices in triplets:
        if sources is not None and not any(
            str(rows[index].get("source")) in sources for index in indices
        ):
            continue
        source = str(rows[indices[0]].get("source", "lcvn"))
        if cfg.mode == "pooled_mbr":
            anchors: list[list[list[float]]] = []
            if retrieval is not None and source in retrieval.source_indices:
                for index in indices:
                    hits = retrieval.query(
                        str(rows[index].get("instruction", "")),
                        source=source,
                        top_m=3,
                        source_filter=True,
                    )
                    anchors.extend(
                        hit["actions"] for hit in hits if hit.get("actions")
                    )
            candidates = _candidate_variants(rows, model_sets, indices, cfg)
            utilities = [
                _utility(
                    candidate, candidates, anchors, cfg.retrieval_weight
                )
                for candidate in candidates
            ]
            selected = candidates[int(np.argmax(utilities))]
            for index in indices:
                predictions[index] = {
                    "episode_id": rows[index].get("episode_id"),
                    "actions": selected,
                    "source": source,
                }
        else:
            pooled_poses, pooled_stops = _pool_triplet(
                rows, blended, indices, cfg
            )
            for index, pose, stop in zip(
                indices, pooled_poses, pooled_stops
            ):
                predictions[index] = {
                    "episode_id": rows[index].get("episode_id"),
                    "actions": _actions_from_pooled(
                        pose, stop, source, cfg
                    ),
                    "source": source,
                }
    return predictions


def score_predictions_for_source(
    predictions: list[dict | None],
    rows: list[dict],
    source: str,
) -> float:
    values = []
    for row, prediction in zip(rows, predictions):
        if str(row.get("source")) != source or prediction is None:
            continue
        actions = prediction["actions"]
        xy, yaw = integrate_local_actions(actions)
        ref_xy, ref_yaw = integrate_local_actions(row["actions"])
        values.append(
            compute_episode_metrics(
                xy, yaw, ref_xy, ref_yaw, fast_frechet=True
            )["score"]
        )
    return float(np.mean(values)) if values else 0.0


def build_retrieval(train_manifest: Path) -> RetrievalIndex:
    train_rows = load_manifest_rows(
        train_manifest, limit=0, require_actions=True, require_image=False
    )
    return RetrievalIndex(train_rows)


def default_source_config(source: str) -> SourceConfig:
    weights = [0.0, 0.0, 0.0, 0.0]
    if source == "tartan_drive":
        weights[0] = 0.4
        weights[2] = 0.6
    else:
        weights[1] = 0.4
        weights[2] = 0.6
    return SourceConfig(weights=weights)
