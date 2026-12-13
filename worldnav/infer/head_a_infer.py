"""Generate Head A trajectories for a manifest with a Qwen2.5-VL checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from peft import PeftModel
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from worldnav.baselines.heuristic import heuristic_actions
from worldnav.data.lcvn_dataset import load_image, load_manifest_rows
from worldnav.eval.postprocess import postprocess_poses_to_actions
from worldnav.models.parser import parse_prediction_string
from worldnav.models.prompt import build_messages, load_source_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--model-name", default="Qwen/Qwen2.5-VL-3B-Instruct"
    )
    parser.add_argument("--adapter", type=Path, default=None)
    parser.add_argument("--source-stats", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--deadband-deg", type=float, default=2.0)
    parser.add_argument("--shrink-factor", type=float, default=0.95)
    parser.add_argument("--clamp-margin", type=float, default=1.15)
    parser.add_argument("--no-bf16", action="store_true")
    return parser.parse_args()


def load_model(args: argparse.Namespace):
    processor = AutoProcessor.from_pretrained(
        args.model_name, trust_remote_code=True
    )
    dtype = torch.float32 if args.no_bf16 else torch.bfloat16
    base = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.adapter is not None:
        model = PeftModel.from_pretrained(base, str(args.adapter))
    else:
        model = base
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
    sources = []
    prompts = []
    for row in rows:
        source = str(row.get("source") or "lcvn")
        sources.append(source)
        messages = build_messages(
            row.get("instruction", ""), source, source_stats
        )
        prompts.append(
            processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        )
    inputs = processor(
        text=prompts,
        images=images,
        return_tensors="pt",
        padding=True,
    )
    device = next(model.parameters()).device
    inputs = {
        key: value.to(device) if torch.is_tensor(value) else value
        for key, value in inputs.items()
    }
    prompt_length = int(inputs["input_ids"].shape[1])

    generate_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": args.temperature > 0,
    }
    if args.temperature > 0:
        generate_kwargs["temperature"] = args.temperature
        generate_kwargs["top_p"] = args.top_p

    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generate_kwargs)
    generated_ids = output_ids[:, prompt_length:]
    raw_texts = processor.tokenizer.batch_decode(
        generated_ids, skip_special_tokens=True
    )

    predictions = []
    for row, source, raw_text in zip(rows, sources, raw_texts):
        parsed = parse_prediction_string(raw_text, default_source=source)
        if parsed["valid"]:
            actions = postprocess_poses_to_actions(
                parsed["poses_norm"],
                source,
                step_scale=row.get("step_scale"),
                deadband_deg=args.deadband_deg,
                shrink_factor=args.shrink_factor,
                clamp_margin=args.clamp_margin,
            )
        else:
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
                "valid": bool(parsed["valid"]),
                "actions": actions,
                "raw_text": raw_text,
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
    processor.tokenizer.padding_side = "left"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    batch_size = max(1, int(args.batch_size))
    valid_count = 0
    processed = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for start in range(0, len(rows), batch_size):
            batch_rows = rows[start : start + batch_size]
            predictions = generate_batch(
                model, processor, batch_rows, source_stats, args
            )
            for prediction in predictions:
                valid_count += int(prediction["valid"])
                handle.write(
                    json.dumps(prediction, ensure_ascii=False) + "\n"
                )
            processed += len(predictions)
            handle.flush()
            if processed % 25 < batch_size:
                print(
                    json.dumps(
                        {
                            "processed": processed,
                            "valid": valid_count,
                        }
                    ),
                    flush=True,
                )
    print(
        json.dumps(
            {
                "episodes": len(rows),
                "valid": valid_count,
                "output": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
