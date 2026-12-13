"""LoRA SFT for Head A (text trajectory generation) on Qwen2.5-VL."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from peft import LoraConfig, get_peft_model
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainingArguments,
    set_seed,
)

from worldnav.data.lcvn_dataset import LCVNDataset, make_collator
from worldnav.models.prompt import load_source_stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-manifest", required=True, type=Path)
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument(
        "--model-name", default="Qwen/Qwen2.5-VL-3B-Instruct"
    )
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--source-stats", type=Path, default=None)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--max-poses", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--target-decimals", type=int, default=2)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--freeze-vision", action="store_true")
    parser.add_argument(
        "--no-gradient-checkpointing", action="store_true"
    )
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def _strategy_kwargs() -> dict:
    parameters = inspect.signature(TrainingArguments.__init__).parameters
    if "eval_strategy" in parameters:
        return {"eval_strategy": "no", "save_strategy": "steps"}
    return {"evaluation_strategy": "no", "save_strategy": "steps"}


def _warmup_steps(args: argparse.Namespace, dataset_size: int) -> int:
    if args.warmup_steps > 0:
        return args.warmup_steps
    steps_per_epoch = max(
        1,
        dataset_size // max(1, args.batch_size * args.grad_accum),
    )
    return max(
        1,
        int(round(steps_per_epoch * args.epochs * args.warmup_ratio)),
    )


def load_model_and_processor(args: argparse.Namespace):
    processor = AutoProcessor.from_pretrained(
        args.model_name, trust_remote_code=True
    )
    dtype = torch.float32 if args.no_bf16 else torch.bfloat16
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_name,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.config.use_cache = False
    if args.freeze_vision:
        model.visual.requires_grad_(False)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    if not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
    return model, processor


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    source_stats = load_source_stats(args.source_stats)

    model, processor = load_model_and_processor(args)
    train_dataset = LCVNDataset(
        args.train_manifest,
        processor,
        mode="head_a",
        max_poses=args.max_poses,
        image_size=args.image_size,
        source_stats=source_stats,
        target_decimals=args.target_decimals,
        limit=args.limit,
    )
    collator = make_collator(
        processor, mode="head_a", max_length=args.max_seq_len
    )

    if args.dry_run:
        sample_count = min(args.batch_size, len(train_dataset))
        batch = collator(
            [train_dataset[index] for index in range(sample_count)]
        )
        print(
            json.dumps(
                {key: list(value.shape) for key, value in batch.items()},
                indent=2,
            )
        )
        return

    eval_dataset = None
    if args.val_manifest is not None:
        eval_dataset = LCVNDataset(
            args.val_manifest,
            processor,
            mode="head_a",
            max_poses=args.max_poses,
            image_size=args.image_size,
            source_stats=source_stats,
            target_decimals=args.target_decimals,
            limit=args.val_limit,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    warmup_steps = _warmup_steps(args, len(train_dataset))
    training_args = TrainingArguments(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        bf16=not args.no_bf16,
        gradient_checkpointing=not args.no_gradient_checkpointing,
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=args.num_workers,
        **_strategy_kwargs(),
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(str(args.output_dir))
    processor.save_pretrained(str(args.output_dir))
    print(json.dumps({"saved": str(args.output_dir)}))


if __name__ == "__main__":
    main()
