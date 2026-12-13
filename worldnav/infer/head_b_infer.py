"""Generate Head B trajectory predictions using a trained regression head."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from PIL import ImageOps

from worldnav.baselines.heuristic import heuristic_actions
from worldnav.data.augment import mirror_poses_norm, swap_left_right
from worldnav.data.depth_utils import load_depth_image
from worldnav.data.geometry import DEFAULT_SOURCE_STEP_SCALE
from worldnav.data.lcvn_dataset import load_image, load_manifest_rows
from worldnav.eval.postprocess import postprocess_poses_to_actions
from worldnav.models.prompt import build_messages, load_source_stats
from worldnav.models.regression_head import (
    HeadBModel,
    TrajectoryRegressionHead,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument(
        "--checkpoint-file",
        type=Path,
        default=None,
        help="Load a specific checkpoint (e.g. best_seen.pt or best_unseen.pt) "
        "instead of <checkpoint-dir>/head_b.pt.",
    )
    parser.add_argument(
        "--model-name", default="Qwen/Qwen2.5-VL-3B-Instruct"
    )
    parser.add_argument("--source-stats", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--depth-root", type=Path, default=None)
    parser.add_argument("--depth-image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--stop-threshold", type=float, default=0.5)
    parser.add_argument("--deadband-deg", type=float, default=2.0)
    parser.add_argument("--shrink-factor", type=float, default=0.95)
    parser.add_argument("--clamp-margin", type=float, default=1.15)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument(
        "--flow-samples",
        type=int,
        default=8,
        help="Number of flow-refiner samples to average when the checkpoint "
        "was trained with --use-flow-refiner.",
    )
    parser.add_argument("--lora-adapter", type=Path, default=None)
    parser.add_argument(
        "--mirror-tta",
        action="store_true",
        help="Predict on horizontally mirrored images/instructions and map "
        "poses back to the original frame.",
    )
    parser.add_argument("--no-bf16", action="store_true")
    return parser.parse_args()


def load_model(args: argparse.Namespace):
    processor = AutoProcessor.from_pretrained(
        args.model_name, trust_remote_code=True
    )
    dtype = torch.float32 if args.no_bf16 else torch.bfloat16
    base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.lora_adapter is not None:
        from peft import PeftModel

        base_model = PeftModel.from_pretrained(
            base_model, str(args.lora_adapter)
        ).merge_and_unload()
    base_model.eval()

    if getattr(args, "checkpoint_file", None) is not None:
        ckpt_path = args.checkpoint_file
    elif getattr(args, "checkpoint_dir", None) is not None:
        ckpt_path = args.checkpoint_dir / "head_b.pt"
    else:
        raise ValueError(
            "provide either --checkpoint-dir or --checkpoint-file"
        )
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("use_depth", False)
        and getattr(args, "depth_root", None) is None
    ):
        raise ValueError(
            "this checkpoint requires depth input; provide --depth-root"
        )
    args.depth_image_size = int(
        checkpoint.get(
            "depth_image_size", getattr(args, "depth_image_size", 224)
        )
    )
    # --- Phase K metadata (older checkpoints simply omit these keys) ---
    args.world_dim = int(checkpoint.get("world_dim", 0) or 0)
    args.use_flow_refiner = bool(checkpoint.get("use_flow_refiner", False))
    args.flow_hidden_dim = int(checkpoint.get("flow_hidden_dim", 256) or 256)
    args.flow_steps = int(checkpoint.get("flow_steps", 8) or 8)
    args.vision_lora = bool(checkpoint.get("vision_lora", False))
    args.vision_lora_blocks = int(
        checkpoint.get("vision_lora_blocks", 4) or 4
    )
    if checkpoint.get("lora_state_dict"):
        from worldnav.models.lora_utils import (
            inject_head_b_lora,
            inject_vision_lora,
            load_lora_state,
        )

        cfg = checkpoint.get("lora_config", {})
        r = int(cfg.get("r", 16))
        alpha = int(cfg.get("alpha", 32))
        inject_head_b_lora(
            base_model,
            r=r,
            alpha=alpha,
            dropout=0.0,
        )
        if args.vision_lora:
            inject_vision_lora(
                base_model,
                num_blocks=args.vision_lora_blocks,
                r=r,
                alpha=alpha,
                dropout=0.0,
            )
        load_lora_state(base_model, checkpoint["lora_state_dict"])
        base_model.eval()
    hidden_size = int(checkpoint["hidden_size"])
    num_queries = int(checkpoint["num_queries"])
    head = TrajectoryRegressionHead(
        hidden_size=hidden_size,
        num_queries=num_queries,
        hidden_dim=int(checkpoint["head_hidden_dim"]),
        num_blocks=int(checkpoint["head_blocks"]),
        dropout=float(checkpoint["head_dropout"]),
        temporal_layers=int(checkpoint.get("temporal_layers", 0)),
        temporal_heads=int(checkpoint.get("temporal_heads", 8)),
        world_dim=args.world_dim,
        use_flow_refiner=args.use_flow_refiner,
        flow_hidden_dim=args.flow_hidden_dim,
        flow_steps=args.flow_steps,
    )
    head.load_state_dict(checkpoint["head_state_dict"])
    model = HeadBModel(base_model, head, num_queries=num_queries)
    model.eval()
    return model, processor


def generate_batch(
    model,
    processor,
    rows: list[dict],
    source_stats: dict,
    args: argparse.Namespace,
) -> list[dict]:
    images = [
        load_image(row["image_path"], args.image_size) for row in rows
    ]
    depth_root = getattr(args, "depth_root", None)
    depth_images = []
    if depth_root is not None:
        depth_size = int(getattr(args, "depth_image_size", 224))
        for row in rows:
            depth_images.append(load_depth_image(
                row["image_path"],
                depth_root,
                relative_dir=row.get("relative_dir"),
                image_size=depth_size,
            ))
    if getattr(args, "mirror_tta", False):
        images = [ImageOps.mirror(image) for image in images]
        depth_images = [ImageOps.mirror(image) for image in depth_images]
    sources = []
    prompts = []
    for row in rows:
        source = str(row.get("source") or "lcvn")
        sources.append(source)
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
                messages,
                tokenize=False,
                add_generation_prompt=True,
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
    # outputs: (B, num_queries, 4) -> [..., :3] poses, [..., 3] stop logits
    pred_poses = outputs[..., :3].detach().cpu().numpy()
    pred_stops = torch.sigmoid(outputs[..., 3]).detach().cpu().numpy()
    if getattr(args, "mirror_tta", False):
        pred_poses = np.stack(
            [mirror_poses_norm(pose) for pose in pred_poses], axis=0
        )

    predictions = []
    for row, source, poses, stops in zip(rows, sources, pred_poses, pred_stops):
        # Determine valid steps before stop threshold or take all valid
        valid_steps = len(poses)
        for idx, stop_val in enumerate(stops):
            if stop_val >= args.stop_threshold:
                valid_steps = max(1, idx)
                break
        poses_norm = np.vstack(
            (np.zeros((1, 3), dtype=float), poses[:valid_steps])
        )
        try:
            actions = postprocess_poses_to_actions(
                poses_norm,
                source,
                step_scale=row.get("step_scale"),
                deadband_deg=args.deadband_deg,
                shrink_factor=args.shrink_factor,
                clamp_margin=args.clamp_margin,
            )
        except Exception:
            actions = heuristic_actions(
                row.get("instruction", ""),
                source=source,
                step_scale=row.get("step_scale"),
            )
        predictions.append(
            {
                "episode_id": row.get("episode_id"),
                "split": row.get("split"),
                "source": source,
                "valid": True,
                "actions": actions,
                "poses_norm": poses.tolist(),
                "stop_probs": stops.tolist(),
            }
        )
    return predictions


def main() -> None:
    args = parse_args()
    source_stats = load_source_stats(args.source_stats)
    rows = load_manifest_rows(
        args.manifest, limit=0, require_actions=False, require_image=True
    )
    if args.start:
        rows = rows[args.start :]
    if args.limit:
        rows = rows[: args.limit]

    model, processor = load_model(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    batch_size = max(1, int(args.batch_size))
    processed = 0

    with args.output.open("w", encoding="utf-8") as handle:
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            predictions = generate_batch(
                model, processor, batch_rows, source_stats, args
            )
            for prediction in predictions:
                handle.write(
                    json.dumps(prediction, ensure_ascii=False) + "\n"
                )
            processed += len(predictions)
            handle.flush()
            if processed % 50 < batch_size or processed == len(rows):
                print(
                    json.dumps({"processed": processed}, ensure_ascii=False),
                    flush=True,
                )
    print(
        json.dumps(
            {"episodes": len(rows), "output": str(args.output)}, indent=2
        )
    )


if __name__ == "__main__":
    main()
