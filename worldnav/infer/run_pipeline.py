"""Run Head B + retrieval ensemble and MBR for Phase D submissions."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from PIL import ImageOps

from worldnav.baselines.retrieval import RetrievalIndex
from worldnav.data.augment import mirror_poses_norm, swap_left_right
from worldnav.data.depth_utils import load_depth_image
from worldnav.data.geometry import DEFAULT_SOURCE_STEP_SCALE
from worldnav.data.lcvn_dataset import load_image, load_manifest_rows
from worldnav.eval.ensemble import (
    adaptive_alpha_from_weight,
    instruction_detail_weights,
    pool_group_poses,
    pool_group_raw_predictions,
    split_into_style_triplets,
)
from worldnav.eval.generate_submission import build_submission, write_submission
from worldnav.eval.mbr import select_best_trajectory_mbr
from worldnav.eval.postprocess import postprocess_poses_to_actions
from worldnav.infer.head_b_infer import load_model
from worldnav.infer.prediction_cache import (
    cache_filename,
    load_cache_for_rows,
    save_cache,
)
from worldnav.models.prompt import build_messages, load_source_stats

DEFAULT_SETTINGS = {
    "stop_threshold": 0.5,
    "step_mult": 1.0,
    "shrink_factor": 0.95,
    "deadband_deg": 2.0,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-manifest", required=True, type=Path)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--lora-adapter", type=Path, default=None)
    parser.add_argument("--secondary-checkpoint-dir", type=Path, default=None)
    parser.add_argument("--secondary-lora-adapter", type=Path, default=None)
    parser.add_argument("--tertiary-checkpoint-dir", type=Path, default=None)
    parser.add_argument("--tertiary-lora-adapter", type=Path, default=None)
    parser.add_argument("--primary-cache", type=Path, default=None)
    parser.add_argument("--secondary-cache", type=Path, default=None)
    parser.add_argument("--tertiary-cache", type=Path, default=None)
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=None,
        help="Write/reuse raw prediction caches named by checkpoint, manifest, "
        "and image size.",
    )
    parser.add_argument("--source-stats", type=Path, default=None)
    parser.add_argument("--postprocess-config", type=Path, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--model-name", default="Qwen/Qwen2.5-VL-3B-Instruct"
    )
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--depth-root", type=Path, default=None)
    parser.add_argument("--depth-image-size", type=int, default=224)
    parser.add_argument(
        "--secondary-image-size",
        type=int,
        default=0,
        help="Secondary checkpoint image size; 0 reuses --image-size.",
    )
    parser.add_argument(
        "--tertiary-image-size",
        type=int,
        default=0,
        help="Tertiary checkpoint image size; 0 reuses --image-size.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--retrieval-top-m", type=int, default=3)
    parser.add_argument(
        "--flow-samples",
        type=int,
        default=8,
        help="Number of flow-refiner samples to average when the checkpoint "
        "was trained with --use-flow-refiner.",
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--split",
        default="test",
        help="Split name written into the JSON (test, val_seen, val_unseen).",
    )
    parser.add_argument(
        "--pool-alpha",
        type=float,
        default=0.5,
        help="Blend of own poses with the mean of episodes sharing the same "
        "0.jpg (0 disables pooling).",
    )
    parser.add_argument(
        "--pool-skip-sources",
        default="",
        help="Comma-separated sources that keep alpha=0 in the pooled output.",
    )
    parser.add_argument(
        "--weighted-pool",
        action="store_true",
        help="Weight group pose pooling by instruction detail.",
    )
    parser.add_argument(
        "--adaptive-pool",
        action="store_true",
        help="Use per-instruction adaptive alphas for weighted pooling.",
    )
    parser.add_argument(
        "--hybrid-blend",
        action="store_true",
        help="Use weighted pose-pool for tartan and weighted-pool + cross-style "
        "MBR candidates for seen sources.",
    )
    parser.add_argument("--hybrid-pool-weight", type=float, default=0.5)
    parser.add_argument(
        "--blend-seen-weight",
        type=float,
        default=0.75,
        help="Weight of the primary checkpoint for non-tartan sources.",
    )
    parser.add_argument(
        "--blend-tartan-weight",
        type=float,
        default=0.30,
        help="Weight of the primary checkpoint for tartan_drive.",
    )
    parser.add_argument("--blend-tertiary-seen-weight", type=float, default=0.0)
    parser.add_argument(
        "--blend-tertiary-tartan-weight", type=float, default=0.0
    )
    parser.add_argument("--tartan-source", default="tartan_drive")
    parser.add_argument(
        "--submission-prefix",
        default=None,
        help="Output stem, e.g. test_phase_f_blend.",
    )
    parser.add_argument(
        "--skip-cross-style",
        action="store_true",
        help="Skip the slow grouped-MBR cross_style output.",
    )
    parser.add_argument(
        "--mirror-tta",
        action="store_true",
        help="Predict on mirrored images/instructions and map poses back.",
    )
    parser.add_argument(
        "--consensus-pool",
        action="store_true",
        help="Pool untruncated poses and stops before stop-based truncation.",
    )
    parser.add_argument("--stop-alpha", type=float, default=1.0)
    parser.add_argument("--closed-loop", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    return parser.parse_args()


def _truncate(poses: np.ndarray, stops: np.ndarray, threshold: float) -> np.ndarray:
    valid = poses.shape[0]
    for index, value in enumerate(stops):
        if float(value) >= threshold:
            valid = max(1, index)
            break
    return np.vstack((np.zeros((1, 3), dtype=float), poses[:valid]))


def _settings_for(source: str, config: dict) -> dict:
    sources = config.get("sources", config) if isinstance(config, dict) else {}
    entry = sources.get(source) if isinstance(sources, dict) else None
    if not isinstance(entry, dict):
        entry = sources.get("overall", {}) if isinstance(sources, dict) else {}
    if not isinstance(entry, dict):
        entry = {}
    result = dict(DEFAULT_SETTINGS)
    for key in DEFAULT_SETTINGS:
        if entry.get(key) is not None:
            result[key] = float(entry[key])
    return result


def _head_candidates(
    source: str,
    poses: np.ndarray,
    stops: np.ndarray,
    settings: dict,
) -> list[list[list[float]]]:
    base_scale = float(
        DEFAULT_SOURCE_STEP_SCALE.get(source, DEFAULT_SOURCE_STEP_SCALE["lcvn"])
    )
    base_stop = float(settings["stop_threshold"])
    base_step = float(settings["step_mult"])
    base_shrink = float(settings["shrink_factor"])
    base_deadband = float(settings["deadband_deg"])
    variants = (
        (base_stop, base_step),
        (max(0.05, base_stop - 0.15), base_step),
        (min(0.95, base_stop + 0.15), base_step),
        (base_stop, base_step * 0.9),
        (base_stop, base_step * 1.1),
    )
    candidates = []
    for stop_threshold, step_mult in variants:
        truncated = _truncate(poses, stops, stop_threshold)
        candidates.append(
            postprocess_poses_to_actions(
                truncated,
                source,
                step_scale=base_scale * step_mult,
                deadband_deg=base_deadband,
                shrink_factor=base_shrink,
                clamp_margin=1.15,
            )
        )
    return candidates


def _forward_batch(
    model,
    processor,
    rows: list[dict],
    source_stats: dict,
    args: argparse.Namespace,
) -> list[dict]:
    images = [load_image(row["image_path"], args.image_size) for row in rows]
    depth_root = getattr(args, "depth_root", None)
    depth_images = (
        [
            load_depth_image(
                row["image_path"],
                depth_root,
                relative_dir=row.get("relative_dir"),
                image_size=int(getattr(args, "depth_image_size", 224)),
            )
            for row in rows
        ]
        if depth_root is not None
        else []
    )
    if getattr(args, "mirror_tta", False):
        images = [ImageOps.mirror(image) for image in images]
        depth_images = [ImageOps.mirror(image) for image in depth_images]
    sources = [str(row.get("source") or "lcvn") for row in rows]
    prompts = []
    for row, source in zip(rows, sources):
        instruction = str(row.get("instruction", ""))
        if getattr(args, "mirror_tta", False):
            instruction = swap_left_right(instruction)
        messages = build_messages(
            instruction,
            source,
            source_stats,
            include_depth=depth_root is not None,
        )
        prompts.append(
            processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
        )
    processor.tokenizer.padding_side = "left"
    processor_images = (
        [img for pair in zip(images, depth_images) for img in pair]
        if depth_root is not None
        else images
    )
    inputs = processor(
        text=prompts,
        images=processor_images,
        return_tensors="pt",
        padding=True,
    )
    device = next(model.parameters()).device
    inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }
    with torch.inference_mode():
        if getattr(args, "use_flow_refiner", False):
            aux = model.forward_with_aux(**inputs)
            outputs = aux["outputs"]
            cond = model.head.flow_condition(aux["hidden"], outputs[..., :3])
            delta = model.head.sample_delta(
                cond,
                steps=model.head.flow_steps,
                num_samples=int(getattr(args, "flow_samples", 8) or 8),
            )
            outputs = outputs.clone()
            outputs[..., :3] = outputs[..., :3] + delta
        else:
            outputs = model(**inputs)
    poses = outputs[..., :3].detach().float().cpu().numpy()
    stops = torch.sigmoid(outputs[..., 3]).detach().float().cpu().numpy()
    if getattr(args, "mirror_tta", False):
        # Raw Head B outputs start at step 1 (no origin row at index 0), so
        # flip lateral y and yaw in-place without zeroing index 0.
        poses = poses.copy()
        poses[..., 1] *= -1.0
        poses[..., 2] *= -1.0
    return [
        {"source": source, "poses": pose, "stops": stop}
        for source, pose, stop in zip(sources, poses, stops)
    ]


def _infer_all(
    args: argparse.Namespace,
    rows: list[dict],
    source_stats: dict,
    checkpoint_dir: Path,
    lora_adapter: Path | None,
    image_size: int,
    cache_path: Path | None,
) -> list[dict]:
    if cache_path is not None and cache_path.exists():
        print(json.dumps({"loading_cache": str(cache_path)}), flush=True)
        return load_cache_for_rows(cache_path, rows)

    model_args = argparse.Namespace(**vars(args))
    model_args.checkpoint_dir = checkpoint_dir
    model_args.lora_adapter = lora_adapter
    model_args.image_size = image_size
    model, processor = load_model(model_args)
    raw = []
    start_time = time.time()
    try:
        for start in range(0, len(rows), args.batch_size):
            batch_rows = rows[start : start + args.batch_size]
            raw.extend(
                _forward_batch(
                    model, processor, batch_rows, source_stats, model_args
                )
            )
            processed = len(raw)
            if processed % 1000 == 0 or processed == len(rows):
                print(
                    json.dumps(
                        {
                            "inference_processed": processed,
                            "elapsed_s": round(time.time() - start_time, 1),
                        }
                    ),
                    flush=True,
                )
    finally:
        del model, processor
        torch.cuda.empty_cache()

    if cache_path is not None:
        save_cache(
            cache_path,
            [str(row.get("episode_id")) for row in rows],
            [str(item["source"]) for item in raw],
            raw,
        )
        print(json.dumps({"saved_cache": str(cache_path)}), flush=True)
    return raw


def _blend_raws(items: list[dict], weights: list[float], source: str) -> dict:
    length = min(len(item["poses"]) for item in items)
    poses = sum(
        weight * item["poses"][:length]
        for item, weight in zip(items, weights)
    )
    stops = sum(
        weight * item["stops"][:length]
        for item, weight in zip(items, weights)
    )
    return {"source": source, "poses": poses, "stops": stops}


def _sha256(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mbr(candidates, weights):
    if not candidates:
        return [[0.0, 0.0, 0.0]]
    if len(candidates) == 1:
        return candidates[0]
    result = select_best_trajectory_mbr(
        candidates,
        candidates_weights=weights,
        fast_frechet=True,
    )
    return result["best_actions"]


def main() -> None:
    args = parse_args()
    start_time = time.time()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    source_stats = load_source_stats(args.source_stats)
    postprocess_config = {}
    if args.postprocess_config and args.postprocess_config.exists():
        postprocess_config = json.loads(
            args.postprocess_config.read_text(encoding="utf-8")
        )

    rows = load_manifest_rows(
        args.test_manifest, limit=0, require_actions=False, require_image=True
    )
    if args.limit:
        rows = rows[: args.limit]

    if not (
        0.0 <= args.blend_seen_weight <= 1.0
        and 0.0 <= args.blend_tartan_weight <= 1.0
        and 0.0 <= args.blend_tertiary_seen_weight <= 1.0
        and 0.0 <= args.blend_tertiary_tartan_weight <= 1.0
    ):
        raise ValueError("blend weights must be in [0, 1]")
    if (
        args.blend_seen_weight + args.blend_tertiary_seen_weight > 1.0
        or args.blend_tartan_weight
        + args.blend_tertiary_tartan_weight
        > 1.0
    ):
        raise ValueError("primary + tertiary blend weights must sum to <= 1")
    if args.hybrid_pool_weight < 0:
        raise ValueError("hybrid pool weight must be non-negative")

    primary_cache = args.primary_cache
    if primary_cache is None and args.cache_dir is not None:
        primary_cache = cache_filename(
            args.cache_dir,
            args.checkpoint_dir,
            args.test_manifest,
            args.image_size,
            depth_image_size=(
                args.depth_image_size if args.depth_root is not None else None
            ),
        )
    primary_raw = _infer_all(
        args,
        rows,
        source_stats,
        args.checkpoint_dir,
        args.lora_adapter,
        args.image_size,
        primary_cache,
    )

    raw = primary_raw
    has_secondary = (
        args.secondary_checkpoint_dir is not None
        or args.secondary_cache is not None
    )
    has_tertiary = (
        args.tertiary_checkpoint_dir is not None
        or args.tertiary_cache is not None
    )
    if has_secondary or has_tertiary:
        secondary_raw = None
        if has_secondary:
            secondary_image_size = (
                args.secondary_image_size or args.image_size
            )
            secondary_cache = args.secondary_cache
            if (
                secondary_cache is None
                and args.cache_dir is not None
                and args.secondary_checkpoint_dir is not None
            ):
                secondary_cache = cache_filename(
                    args.cache_dir,
                    args.secondary_checkpoint_dir,
                    args.test_manifest,
                    secondary_image_size,
                    depth_image_size=(
                        args.depth_image_size
                        if args.depth_root is not None
                        else None
                    ),
                )
            if args.secondary_checkpoint_dir is None:
                if secondary_cache is None:
                    raise ValueError(
                        "secondary checkpoint or secondary cache is required"
                    )
                secondary_raw = load_cache_for_rows(secondary_cache, rows)
                print(
                    json.dumps({"loading_cache": str(secondary_cache)}),
                    flush=True,
                )
            else:
                secondary_raw = _infer_all(
                    args,
                    rows,
                    source_stats,
                    args.secondary_checkpoint_dir,
                    args.secondary_lora_adapter,
                    secondary_image_size,
                    secondary_cache,
                )

        tertiary_raw = None
        if has_tertiary:
            tertiary_image_size = (
                args.tertiary_image_size or args.image_size
            )
            tertiary_cache = args.tertiary_cache
            if (
                tertiary_cache is None
                and args.cache_dir is not None
                and args.tertiary_checkpoint_dir is not None
            ):
                tertiary_cache = cache_filename(
                    args.cache_dir,
                    args.tertiary_checkpoint_dir,
                    args.test_manifest,
                    tertiary_image_size,
                    depth_image_size=(
                        args.depth_image_size
                        if args.depth_root is not None
                        else None
                    ),
                )
            if args.tertiary_checkpoint_dir is None:
                if tertiary_cache is None:
                    raise ValueError(
                        "tertiary checkpoint or tertiary cache is required"
                    )
                tertiary_raw = load_cache_for_rows(tertiary_cache, rows)
                print(
                    json.dumps({"loading_cache": str(tertiary_cache)}),
                    flush=True,
                )
            else:
                tertiary_raw = _infer_all(
                    args,
                    rows,
                    source_stats,
                    args.tertiary_checkpoint_dir,
                    args.tertiary_lora_adapter,
                    tertiary_image_size,
                    tertiary_cache,
                )

        raw = []
        for index, primary in enumerate(primary_raw):
            source = str(primary["source"])
            if source == args.tartan_source:
                primary_weight = args.blend_tartan_weight
                tertiary_weight = args.blend_tertiary_tartan_weight
            else:
                primary_weight = args.blend_seen_weight
                tertiary_weight = args.blend_tertiary_seen_weight
            secondary_weight = 1.0 - primary_weight - tertiary_weight
            items = [primary]
            weights = [primary_weight]
            if secondary_raw is not None:
                items.append(secondary_raw[index])
                weights.append(secondary_weight)
            if tertiary_raw is not None:
                items.append(tertiary_raw[index])
                weights.append(tertiary_weight)
            raw.append(_blend_raws(items, weights, source))

    print(json.dumps({"loading_retrieval": len(rows)}), flush=True)
    train_rows = load_manifest_rows(
        args.train_manifest,
        limit=0,
        require_actions=True,
        require_image=False,
    )
    retrieval = RetrievalIndex(train_rows)
    print(json.dumps({"retrieval_rows": len(train_rows)}), flush=True)

    head_weights = [1.0, 0.9, 0.9, 0.9, 0.9]
    retrieval_weight = 0.5
    predictions = []
    all_candidates: list[list[list[list[float]]]] = []
    all_weights: list[list[float]] = []
    all_poses: list[np.ndarray] = []
    all_settings: list[dict] = []
    source_counts = Counter()
    retrieval_counts = Counter()
    processed = 0

    for row, item in zip(rows, raw):
        source = item["source"]
        source_counts[source] += 1
        settings = _settings_for(source, postprocess_config)
        head_candidates = _head_candidates(
            source, item["poses"], item["stops"], settings
        )
        retrieval_hits = retrieval.query(
            row.get("instruction", ""),
            source=source,
            top_m=args.retrieval_top_m,
            source_filter=source in retrieval.source_indices,
        )
        retrieval_actions = [
            hit["actions"] for hit in retrieval_hits if hit.get("actions")
        ]
        retrieval_counts[len(retrieval_actions)] += 1
        candidates = head_candidates + retrieval_actions
        weights = head_weights + [retrieval_weight for _ in retrieval_actions]
        if source in retrieval.source_indices:
            selected = _mbr(candidates, weights)
        else:
            selected = head_candidates[0]
        all_candidates.append(candidates)
        all_weights.append(weights)
        all_poses.append(
            _truncate(
                item["poses"], item["stops"], settings["stop_threshold"]
            )
        )
        all_settings.append(settings)
        predictions.append(
            {
                "episode_id": row.get("episode_id"),
                "source": source,
                "actions": selected,
                "num_candidates": len(candidates),
            }
        )
        processed += 1
        if processed % 100 == 0 or processed == len(rows):
            print(
                json.dumps(
                    {
                        "processed": processed,
                        "sources": dict(source_counts),
                        "elapsed_s": round(time.time() - start_time, 1),
                    }
                ),
                flush=True,
            )

    split = args.split
    member = f"{split}.json"
    if args.submission_prefix:
        independent_stem = f"{args.submission_prefix}_independent"
        cross_stem = f"{args.submission_prefix}_cross_style"
        pool_stem = (
            f"{args.submission_prefix}_weighted_pool"
            if args.weighted_pool
            else f"{args.submission_prefix}_pose_pool"
        )
        report_path = args.output_dir / f"{args.submission_prefix}_report.json"
    else:
        independent_stem = f"{split}_phase_d_independent"
        cross_stem = f"{split}_phase_d_cross_style"
        pool_stem = f"{split}_phase_e_pose_pool"
        report_path = args.output_dir / "phase_d_report.json"
    independent_json = args.output_dir / f"{independent_stem}.json"
    independent_zip = args.output_dir / f"{independent_stem}.zip"
    independent_summary = write_submission(
        build_submission(predictions, split),
        independent_json,
        independent_zip,
        zip_member=member,
    )

    print(json.dumps({"hashing_images": len(rows)}), flush=True)
    hash_cache: dict[str, str] = {}
    groups: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        image_path = str(row.get("image_path") or "")
        if image_path not in hash_cache:
            hash_cache[image_path] = _sha256(image_path)
        groups[hash_cache[image_path]].append(index)

    # Variant 1 (Phase D): pool MBR candidates of the whole group.  Sources
    # that are not in the retrieval index (tartan_drive) keep their own base
    # trajectory, because MBR with out-of-domain retrieval hurt them.
    cross_predictions = [None] * len(predictions)
    cross_summary = None
    for group_index, indices in enumerate(
        [] if args.skip_cross_style else groups.values()
    ):
        pooled = []
        pooled_weights = []
        for index in indices:
            pooled.extend(all_candidates[index])
            pooled_weights.extend(all_weights[index])
        needs_mbr = any(
            predictions[index]["source"] in retrieval.source_indices
            for index in indices
        )
        group_selected = _mbr(pooled, pooled_weights) if needs_mbr else None
        for index in indices:
            source = predictions[index]["source"]
            if source in retrieval.source_indices:
                selected = group_selected
            else:
                selected = all_candidates[index][0]
            cross_predictions[index] = {
                "episode_id": predictions[index]["episode_id"],
                "actions": selected,
            }
        if (group_index + 1) % 1000 == 0:
            print(
                json.dumps(
                    {"cross_groups": group_index + 1, "episodes": len(rows)}
                ),
                flush=True,
            )

    if not args.skip_cross_style:
        cross_json = args.output_dir / f"{cross_stem}.json"
        cross_zip = args.output_dir / f"{cross_stem}.zip"
        cross_summary = write_submission(
            build_submission(cross_predictions, split),
            cross_json,
            cross_zip,
            zip_member=member,
        )

    # Variant 2 (Phase E): pose-space pooling.  Average the regressed poses of
    # episodes sharing the same first image, then post-process each one with
    # its own source settings.  No MBR / retrieval involved.
    skip_sources = {
        name.strip()
        for name in args.pool_skip_sources.split(",")
        if name.strip()
    }
    pool_predictions = [None] * len(predictions)
    for indices in groups.values():
        if args.consensus_pool:
            for subgroup in split_into_style_triplets(indices, rows):
                poses_list = [raw[index]["poses"] for index in subgroup]
                stops_list = [raw[index]["stops"] for index in subgroup]
                group_weights = instruction_detail_weights(
                    [
                        str(rows[index].get("instruction", ""))
                        for index in subgroup
                    ]
                )
                group_alphas = (
                    [adaptive_alpha_from_weight(w) for w in group_weights]
                    if args.adaptive_pool
                    else None
                )
                if group_alphas is None:
                    alphas = args.pool_alpha
                else:
                    alphas = group_alphas[0]
                pooled_poses, pooled_stops = pool_group_raw_predictions(
                    poses_list,
                    stops_list,
                    weights=group_weights,
                    alpha=alphas,
                    stop_alpha=args.stop_alpha,
                )
                for index, poses, stops in zip(
                    subgroup, pooled_poses, pooled_stops
                ):
                    source = predictions[index]["source"]
                    settings = all_settings[index]
                    base_scale = float(
                        DEFAULT_SOURCE_STEP_SCALE.get(
                            source, DEFAULT_SOURCE_STEP_SCALE["lcvn"]
                        )
                    )
                    truncated = _truncate(
                        poses,
                        stops,
                        float(settings["stop_threshold"]),
                    )
                    pool_predictions[index] = {
                        "episode_id": predictions[index]["episode_id"],
                        "actions": postprocess_poses_to_actions(
                            truncated,
                            source,
                            step_scale=base_scale
                            * float(settings["step_mult"]),
                            deadband_deg=float(settings["deadband_deg"]),
                            shrink_factor=float(settings["shrink_factor"]),
                            clamp_margin=1.15,
                            closed_loop=args.closed_loop,
                        ),
                    }
            continue
        group_poses = [all_poses[index] for index in indices]
        group_source = predictions[indices[0]]["source"]
        if group_source in skip_sources:
            pooled_poses = pool_group_poses(group_poses, alpha=0.0)
        elif args.weighted_pool:
            group_weights = instruction_detail_weights(
                [str(rows[index].get("instruction", "")) for index in indices]
            )
            group_alphas = (
                [adaptive_alpha_from_weight(w) for w in group_weights]
                if args.adaptive_pool
                else None
            )
            pooled_poses = pool_group_poses(
                group_poses,
                alpha=args.pool_alpha,
                weights=group_weights,
                adaptive_alphas=group_alphas,
            )
        else:
            pooled_poses = pool_group_poses(
                group_poses, alpha=args.pool_alpha
            )
        for index, poses in zip(indices, pooled_poses):
            source = predictions[index]["source"]
            settings = all_settings[index]
            base_scale = float(
                DEFAULT_SOURCE_STEP_SCALE.get(
                    source, DEFAULT_SOURCE_STEP_SCALE["lcvn"]
                )
            )
            pool_predictions[index] = {
                "episode_id": predictions[index]["episode_id"],
                "actions": postprocess_poses_to_actions(
                    poses,
                    source,
                    step_scale=base_scale * float(settings["step_mult"]),
                    deadband_deg=float(settings["deadband_deg"]),
                    shrink_factor=float(settings["shrink_factor"]),
                    clamp_margin=1.15,
                ),
            }
    pool_json = args.output_dir / f"{pool_stem}.json"
    pool_zip = args.output_dir / f"{pool_stem}.zip"
    pool_summary = write_submission(
        build_submission(pool_predictions, split),
        pool_json,
        pool_zip,
        zip_member=member,
    )

    hybrid_summary = None
    if args.hybrid_blend:
        hybrid_predictions = [None] * len(predictions)
        for indices in groups.values():
            group_source = predictions[indices[0]]["source"]
            if (
                group_source == args.tartan_source
                or group_source not in retrieval.source_indices
            ):
                for index in indices:
                    selected = pool_predictions[index]["actions"]
                    hybrid_predictions[index] = {
                        "episode_id": predictions[index]["episode_id"],
                        "actions": selected,
                    }
                continue
            candidates = []
            weights = []
            for index in indices:
                candidates.append(pool_predictions[index]["actions"])
                weights.append(args.hybrid_pool_weight)
                candidates.extend(all_candidates[index])
                weights.extend(all_weights[index])
            selected = _mbr(candidates, weights)
            for index in indices:
                hybrid_predictions[index] = {
                    "episode_id": predictions[index]["episode_id"],
                    "actions": selected,
                }
        hybrid_stem = (
            f"{args.submission_prefix}_hybrid_blend"
            if args.submission_prefix
            else f"{split}_phase_f_hybrid_blend"
        )
        hybrid_json = args.output_dir / f"{hybrid_stem}.json"
        hybrid_zip = args.output_dir / f"{hybrid_stem}.zip"
        hybrid_summary = write_submission(
            build_submission(hybrid_predictions, split),
            hybrid_json,
            hybrid_zip,
            zip_member=member,
        )

    report = {
        "episodes": len(rows),
        "source_counts": dict(source_counts),
        "retrieval_hit_counts": dict(retrieval_counts),
        "groups": len(groups),
        "independent": independent_summary,
        "cross_style": cross_summary,
        "pose_pool": pool_summary,
        "hybrid_blend": hybrid_summary,
        "pool_alpha": args.pool_alpha,
        "weighted_pool": args.weighted_pool,
        "adaptive_pool": args.adaptive_pool,
        "blend_seen_weight": args.blend_seen_weight,
        "blend_tartan_weight": args.blend_tartan_weight,
        "blend_tertiary_seen_weight": args.blend_tertiary_seen_weight,
        "blend_tertiary_tartan_weight": args.blend_tertiary_tartan_weight,
        "hybrid_pool_weight": args.hybrid_pool_weight,
        "consensus_pool": args.consensus_pool,
        "stop_alpha": args.stop_alpha,
        "closed_loop": args.closed_loop,
        "mirror_tta": args.mirror_tta,
        "tartan_source": args.tartan_source,
        "primary_cache": str(primary_cache) if primary_cache else None,
        "secondary_cache": str(args.secondary_cache)
        if args.secondary_cache
        else None,
        "tertiary_cache": str(args.tertiary_cache)
        if args.tertiary_cache
        else None,
        "elapsed_s": round(time.time() - start_time, 1),
    }
    report_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
