"""Shared Phase H helpers for 7B + 3B cross-scale cache ensembles."""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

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
from worldnav.eval.metric import compute_episode_metrics, integrate_local_actions
from worldnav.eval.postprocess import postprocess_poses_to_actions
from worldnav.infer.prediction_cache import load_cache_for_rows
from worldnav.models.prompt import load_source_stats

MODEL_NAMES = (
    "merged24k",
    "e2e",
    "v2_392",
    "v2_392_mirror",
    "qwen7b",
    "qwen7b_mirror",
)

STRICT_MAX_HYPOT = 2.45
STRICT_MAX_YAW = 6.28

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TRIPLET_DIR = PROJECT_ROOT / "data" / "triplets"
TRIPLET_CACHE_NAMES = {
    "val_seen": "val_seen_triplets.json",
    "val_unseen": "val_unseen_triplets.json",
    "test": "phase_g_test_triplets.json",
}


def cap_actions_strict(
    actions: list[list[float]],
    max_hypot: float = STRICT_MAX_HYPOT,
    max_yaw: float = STRICT_MAX_YAW,
) -> list[list[float]]:
    """Cap actions to the exact Phase H ZIP limits so repair needs 0 fixes."""
    output = []
    for action in actions:
        dx, dy, dyaw = (float(value) for value in action[:3])
        norm = math.hypot(dx, dy)
        if norm > max_hypot:
            scale = max_hypot / norm
            dx, dy = dx * scale, dy * scale
        dyaw = min(max(dyaw, -max_yaw), max_yaw)
        output.append([dx, dy, dyaw])
    return output


DEFAULT_SETTINGS = {
    "stop_threshold": 0.5,
    "step_mult": 1.0,
    "shrink_factor": 0.96,
    "deadband_deg": 1.5,
    "yaw_shrink": 1.0,
    "pool_alpha": 0.75,
    "stop_alpha": 1.0,
    "adaptive_pool": False,
    "closed_loop": False,
    "mode": "pool",
    "retrieval_weight": 0.0,
}


@dataclass
class SourceConfig:
    weights: list[float]
    stop_threshold: float = 0.5
    step_mult: float = 1.0
    shrink_factor: float = 0.96
    deadband_deg: float = 1.5
    yaw_shrink: float = 1.0
    smooth_xy: float = 0.0
    tangent_blend: float = 0.0
    pool_alpha: float = 0.75
    stop_alpha: float = 1.0
    adaptive_pool: bool = False
    closed_loop: bool = False
    mode: str = "pool"
    retrieval_weight: float = 0.0

    def to_dict(self) -> dict:
        payload = asdict(self)
        payload["model_names"] = list(MODEL_NAMES)
        return payload

    def normalized(self, source: str = "") -> "SourceConfig":
        weights = [max(0.0, float(value)) for value in self.weights]
        if len(weights) != len(MODEL_NAMES):
            raise ValueError(f"expected {len(MODEL_NAMES)} model weights")
        # Keep orig/mirror TTA weights symmetric for both 3B and 7B pairs.
        mirror_3b = (weights[2] + weights[3]) / 2.0
        weights[2] = weights[3] = mirror_3b
        mirror_7b = (weights[4] + weights[5]) / 2.0
        weights[4] = weights[5] = mirror_7b
        total = sum(weights)
        if total <= 0:
            raise ValueError("weights must sum to a positive value")
        weights = [value / total for value in weights]
        shrink = float(self.shrink_factor)
        pool_alpha = float(self.pool_alpha)
        if source == "tartan_drive":
            shrink = max(shrink, 0.96)
            pool_alpha = max(pool_alpha, 0.70)
        return replace(
            self,
            weights=weights,
            shrink_factor=shrink,
            pool_alpha=pool_alpha,
        )

    @classmethod
    def from_dict(cls, payload: dict) -> "SourceConfig":
        values: dict = {}
        for key in cls.__dataclass_fields__:
            if key in payload:
                values[key] = payload[key]
            elif key == "yaw_shrink":
                # Backward compatible with Phase H/I configs.
                values[key] = 1.0
            elif key in ("smooth_xy", "tangent_blend"):
                values[key] = 0.0
                if key != "yaw_shrink":
                    values[key] = 0.0
            else:
                raise KeyError(f"missing config field: {key}")
        values["weights"] = [float(value) for value in values["weights"]]
        return cls(**values)


def load_context(
    manifest: Path,
    cache_paths: list[Path],
    source_stats: Path,
    require_image: bool = False,
) -> tuple[list[dict], list[list[dict]], dict]:
    rows = load_manifest_rows(
        manifest, limit=0, require_actions=False, require_image=require_image
    )
    raws = [load_cache_for_rows(path, rows) for path in cache_paths]
    # Restore any legacy mirror cache whose first step was zeroed.
    for original, mirrored in ((2, 3), (4, 5)):
        if len(raws) <= mirrored:
            continue
        for orig_item, mir_item in zip(raws[original], raws[mirrored]):
            mir_poses = np.asarray(mir_item["poses"], dtype=float)
            orig_poses = np.asarray(orig_item["poses"], dtype=float)
            if (
                mir_poses.shape[0] > 0
                and orig_poses.shape[0] > 0
                and np.allclose(mir_poses[0], 0.0)
                and not np.allclose(orig_poses[0], 0.0)
            ):
                fixed = mir_poses.copy()
                fixed[0] = orig_poses[0]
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
        sum_poses = np.zeros((length, 3), dtype=float)
        sum_stops = np.zeros((length,), dtype=float)
        for item, weight in zip(records, weights):
            sum_poses += float(weight) * np.asarray(
                item["poses"][:length], dtype=float
            )
            sum_stops += float(weight) * np.asarray(
                item["stops"][:length], dtype=float
            )
        result.append(
            {
                "source": records[0]["source"],
                "poses": sum_poses / total,
                "stops": sum_stops / total,
            }
        )
    return result


def _strip_style_suffix(value: str) -> str:
    """Remove trailing ``_0``/``_1``/``_2`` style suffixes from a path."""
    parts = value.replace("\\", "/").strip("/").split("/")
    cleaned = [re.sub(r"_(?:0|1|2)$", "", part) for part in parts]
    return "/".join(part for part in cleaned if part)


def _fallback_triplet_key(row: dict) -> str:
    relative = str(row.get("relative_dir") or "")
    if relative:
        return "prefix:" + _strip_style_suffix(relative)
    path = str(row.get("image_path") or "")
    if path:
        base = _strip_style_suffix(Path(path).stem)
        parent = _strip_style_suffix(str(Path(path).parent))
        return "prefix:" + (parent + "/" + base if parent else base)
    return "prefix:row:" + str(row.get("episode_id") or "")


def build_triplets(rows: list[dict]) -> list[list[int]]:
    """Group style triplets, using image hashes only when images are present."""
    paths = [str(row.get("image_path") or "") for row in rows]
    use_hashes = bool(paths) and all(path and Path(path).is_file() for path in paths)
    groups: dict[str, list[int]] = {}
    if use_hashes:
        path_to_digest: dict[str, str] = {}
        for index, row in enumerate(rows):
            path = str(row.get("image_path") or "")
            if path not in path_to_digest:
                path_to_digest[path] = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            groups.setdefault(path_to_digest[path], []).append(index)
    else:
        for index, row in enumerate(rows):
            groups.setdefault(_fallback_triplet_key(row), []).append(index)
    triplets: list[list[int]] = []
    for indices in groups.values():
        triplets.extend(split_into_style_triplets(indices, rows))
    return triplets


def default_triplet_cache(split: str) -> Path:
    name = TRIPLET_CACHE_NAMES.get(split)
    if name is None:
        raise KeyError(f"unknown split for triplet cache: {split}")
    return DEFAULT_TRIPLET_DIR / name


def load_or_build_triplets(
    rows: list[dict],
    cache_path: Path | None = None,
    split: str | None = None,
) -> list[list[int]]:
    """Load a triplet cache, auto-discover it, or group rows without images."""
    explicit = cache_path is not None
    target = Path(cache_path) if explicit else (
        default_triplet_cache(split) if split else None
    )
    if target is not None and target.is_file():
        payload = json.loads(target.read_text(encoding="utf-8"))
        return [[int(index) for index in item] for item in payload]
    triplets = build_triplets(rows)
    if explicit and target is not None:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(triplets), encoding="utf-8")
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
    alphas = (
        [adaptive_alpha_from_weight(weight) for weight in detail]
        if cfg.adaptive_pool
        else [cfg.pool_alpha] * len(indices)
    )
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
    actions = postprocess_poses_to_actions(
        truncated,
        source,
        step_scale=base_scale * cfg.step_mult,
        deadband_deg=cfg.deadband_deg,
        yaw_shrink=cfg.yaw_shrink,
        shrink_factor=cfg.shrink_factor,
        clamp_margin=1.15,
        closed_loop=cfg.closed_loop,
        smooth_xy=cfg.smooth_xy,
        tangent_blend=cfg.tangent_blend,
    )
    return cap_actions_strict(actions)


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
    detail = instruction_detail_weights(
        [str(rows[index].get("instruction", "")) for index in indices]
    )
    for model_index, model_raw in enumerate(model_sets):
        consensus_poses, consensus_stops = pool_group_raw_predictions(
            [model_raw[index]["poses"] for index in indices],
            [model_raw[index]["stops"] for index in indices],
            weights=detail,
            alpha=1.0,
            stop_alpha=1.0,
        )
        active_offsets = offsets if model_index == 0 else offsets[:1]
        for threshold, step_mult in active_offsets:
            variant_cfg = replace(cfg, stop_threshold=threshold, step_mult=step_mult)
            candidates.append(
                _actions_from_pooled(
                    consensus_poses[0],
                    consensus_stops[0],
                    str(rows[indices[0]].get("source", "lcvn")),
                    variant_cfg,
                )
            )
        if model_index == 0:
            pooled_poses, pooled_stops = _pool_triplet(rows, model_raw, indices, cfg)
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
    if anchors and retrieval_weight != 0.0:
        anchor_total = 0.0
        for anchor in anchors:
            xy, yaw = integrate_local_actions(anchor)
            anchor_total += compute_episode_metrics(
                candidate_xy, candidate_yaw, xy, yaw, fast_frechet=True
            )["score"]
        total = (total + retrieval_weight * anchor_total / len(anchors)) / (
            1.0 + retrieval_weight
        )
    return total


def predict_with_config(
    rows: list[dict],
    raws: list[list[dict]],
    triplets: list[list[int]],
    cfg: SourceConfig,
    retrieval: RetrievalIndex | None = None,
    sources: set[str] | None = None,
    retrieval_anchors: dict[str, list[list[list[float]]]] | None = None,
) -> list[dict | None]:
    constraint_source = ""
    if sources and len(sources) == 1:
        constraint_source = next(iter(sources))
    elif triplets:
        constraint_source = str(rows[triplets[0][0]].get("source", ""))
    cfg = cfg.normalized(constraint_source)
    blended = blend_raw(raws, cfg.weights)
    model_sets = (
        [
            blended,
            blend_raw(raws, [0.0, 0.0, 0.0, 0.0, 0.5, 0.5]),
            blend_raw(raws, [0.0, 0.0, 0.25, 0.25, 0.25, 0.25]),
            blend_raw(raws, [0.0, 0.0, 0.10, 0.10, 0.40, 0.40]),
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
            if cfg.retrieval_weight != 0.0:
                if retrieval_anchors is not None:
                    for index in indices:
                        anchors.extend(
                            retrieval_anchors.get(
                                str(rows[index].get("episode_id")), []
                            )
                        )
                elif retrieval is not None and source in retrieval.source_indices:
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
                _utility(candidate, candidates, anchors, cfg.retrieval_weight)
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
            pooled_poses, pooled_stops = _pool_triplet(rows, blended, indices, cfg)
            for index, pose, stop in zip(indices, pooled_poses, pooled_stops):
                predictions[index] = {
                    "episode_id": rows[index].get("episode_id"),
                    "actions": _actions_from_pooled(pose, stop, source, cfg),
                    "source": source,
                }
    return predictions


def metrics_for_source(
    predictions: list[dict | None],
    rows: list[dict],
    source: str,
    fast_frechet: bool = True,
) -> dict[str, float]:
    """Return official per-episode means for one source."""
    values: list[dict[str, float]] = []
    for row, prediction in zip(rows, predictions):
        if str(row.get("source")) != source or prediction is None:
            continue
        xy, yaw = integrate_local_actions(prediction["actions"])
        ref_xy, ref_yaw = integrate_local_actions(row["actions"])
        values.append(
            compute_episode_metrics(
                xy, yaw, ref_xy, ref_yaw, fast_frechet=fast_frechet
            )
        )
    keys = ("score", "sr", "ate", "rpe", "frf", "htf")
    if not values:
        return {key: 0.0 for key in keys}
    return {key: float(np.mean([item[key] for item in values])) for key in keys}


def score_predictions_for_source(
    predictions: list[dict | None],
    rows: list[dict],
    source: str,
    fast_frechet: bool = True,
) -> float:
    return metrics_for_source(predictions, rows, source, fast_frechet)["score"]


def build_retrieval(train_manifest: Path) -> RetrievalIndex:
    train_rows = load_manifest_rows(
        train_manifest, limit=0, require_actions=True, require_image=False
    )
    return RetrievalIndex(train_rows)


def build_retrieval_anchors(
    rows: list[dict],
    retrieval: RetrievalIndex,
    sources: set[str] | None = None,
) -> dict[str, list[list[list[float]]]]:
    """Precompute per-row retrieval actions for compact process-pool tasks."""
    anchors = {}
    for row in rows:
        source = str(row.get("source", "lcvn"))
        if sources is not None and source not in sources:
            continue
        if source not in retrieval.source_indices:
            continue
        hits = retrieval.query(
            str(row.get("instruction", "")),
            source=source,
            top_m=3,
            source_filter=True,
        )
        anchors[str(row.get("episode_id"))] = [
            hit["actions"] for hit in hits if hit.get("actions")
        ]
    return anchors


def default_source_config(source: str) -> SourceConfig:
    if source == "tartan_drive":
        weights = [0.15, 0.00, 0.10, 0.10, 0.325, 0.325]
    else:
        weights = [0.05, 0.10, 0.10, 0.10, 0.325, 0.325]
    return SourceConfig(weights=weights).normalized(source)
