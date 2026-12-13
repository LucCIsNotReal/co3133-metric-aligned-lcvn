"""Train the Head B regression head on frozen Qwen2.5-VL features."""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Sampler
from transformers import (
    AutoProcessor,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)

from worldnav.data.lcvn_dataset import (
    LCVNDataset,
    make_collator,
)
from worldnav.data.geometry import DEFAULT_SOURCE_STEP_SCALE
from worldnav.eval.local_scorer import build_reference_index, score_predictions
from worldnav.eval.postprocess import postprocess_poses_to_actions
from worldnav.models.prompt import load_source_stats
from worldnav.train.head_b_loss import (
    action_frame_loss,
    flow_matching_loss,
    frf_proxy_loss,
    metric_aware_loss,
    world_model_loss,
)
from worldnav.models.regression_head import (
    HeadBModel,
    TrajectoryRegressionHead,
)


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
    parser.add_argument("--depth-root", type=Path, default=None)
    parser.add_argument("--depth-image-size", type=int, default=224)
    parser.add_argument("--max-poses", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--head-hidden-dim", type=int, default=0)
    parser.add_argument("--head-blocks", type=int, default=2)
    parser.add_argument("--head-dropout", type=float, default=0.1)
    parser.add_argument("--temporal-layers", type=int, default=0)
    parser.add_argument("--temporal-heads", type=int, default=8)
    parser.add_argument("--stop-weight", type=float, default=1.0)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--warmup-steps", type=int, default=0)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=500)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--skip-samples",
        type=int,
        default=0,
        help="Skip the first N samples of the epoch's shuffled order. "
        "Use with --init-checkpoint to continue a saved run without trainer state.",
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Initialize head and LoRA weights from an existing head_b.pt.",
    )
    parser.add_argument("--lora-adapter", type=Path, default=None)
    parser.add_argument(
        "--train-lora",
        action="store_true",
        help="Inject a NEW trainable LoRA into the Qwen LLM and train it "
        "end-to-end together with the regression head.",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument(
        "--metric-loss",
        action="store_true",
        help="Add step-delta, asymmetric length and heading loss terms.",
    )
    parser.add_argument("--step-weight", type=float, default=1.0)
    parser.add_argument("--length-weight", type=float, default=0.5)
    parser.add_argument("--heading-weight", type=float, default=0.5)
    parser.add_argument("--over-multiplier", type=float, default=2.5)
    parser.add_argument(
        "--action-loss",
        action="store_true",
        help="Add local action-consistency and endpoint losses.",
    )
    parser.add_argument("--action-weight", type=float, default=1.0)
    parser.add_argument("--endpoint-weight", type=float, default=1.0)
    parser.add_argument(
        "--frf-loss",
        action="store_true",
        help="Add span-normalized soft-max deviation loss (FRF proxy).",
    )
    parser.add_argument("--frf-weight", type=float, default=0.5)
    parser.add_argument("--frf-beta", type=float, default=4.0)
    parser.add_argument("--mirror-prob", type=float, default=0.0)
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable gradient checkpointing on the VLM backbone (for 7B).",
    )
    # --- Phase K: future-frame world model + flow refiner + vision LoRA ---
    parser.add_argument(
        "--use-future-frames",
        action="store_true",
        help="Load future frames from the manifest for the world-model loss.",
    )
    parser.add_argument("--num-future-frames", type=int, default=4)
    parser.add_argument("--future-image-size", type=int, default=168)
    parser.add_argument(
        "--vision-lora",
        action="store_true",
        help="Attach an extra LoRA to the last vision blocks (qkv/proj).",
    )
    parser.add_argument("--vision-lora-blocks", type=int, default=4)
    parser.add_argument("--world-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--world-dim",
        type=int,
        default=0,
        help="World-model output dim; 0 infers it from base_model.visual.",
    )
    parser.add_argument("--use-flow-refiner", action="store_true")
    parser.add_argument("--flow-loss-weight", type=float, default=0.0)
    parser.add_argument("--flow-hidden-dim", type=int, default=256)
    parser.add_argument("--flow-steps", type=int, default=8)
    parser.add_argument("--val-unseen-manifest", type=Path, default=None)
    parser.add_argument(
        "--eval-every-steps",
        type=int,
        default=0,
        help="Run fast validation every N steps (and at each epoch end).",
    )
    parser.add_argument("--early-stop-patience", type=int, default=2)
    parser.add_argument("--no-bf16", action="store_true")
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


def infer_hidden_size(model) -> int:
    config = model.config
    if hasattr(config, "hidden_size"):
        return int(config.hidden_size)
    text_config = getattr(config, "text_config", None)
    if text_config is not None and hasattr(text_config, "hidden_size"):
        return int(text_config.hidden_size)
    raise ValueError("cannot infer Qwen hidden size from model config")


def infer_visual_dim(model, fallback: int) -> int:
    """Infer the per-image feature width produced by ``base_model.visual``.

    Qwen2.5-VL's patch merger projects visual features back to the text hidden
    size, so scanning the merger's final ``nn.Linear`` (and the vision config's
    ``out_hidden_size``) is a reliable source.  Falls back to ``fallback``.
    """
    visual = getattr(model, "visual", None)
    if visual is None:
        visual = getattr(getattr(model, "model", None), "visual", None)
    candidates: list[int] = []
    if visual is not None:
        merger = getattr(visual, "merger", None)
        if merger is not None:
            for module in reversed(list(merger.modules())):
                if isinstance(module, torch.nn.Linear):
                    candidates.append(int(module.out_features))
                    break
        visual_config = getattr(visual, "config", None)
        if visual_config is not None:
            value = getattr(visual_config, "out_hidden_size", None)
            if value:
                candidates.append(int(value))
    model_config = getattr(model, "config", None)
    vision_config = (
        getattr(model_config, "vision_config", None)
        if model_config is not None
        else None
    )
    if vision_config is not None:
        value = getattr(vision_config, "out_hidden_size", None)
        if value:
            candidates.append(int(value))
    for value in candidates:
        if value > 0:
            return value
    return int(fallback)


def _load_lora_state_filtered(model, state: dict) -> tuple[int, int]:
    """Load LoRA tensors whose name/shape still match; report skipped keys."""
    import torch as _torch

    own = model.state_dict()
    filtered = {}
    skipped = 0
    for key, value in state.items():
        target = own.get(key)
        if target is not None and tuple(target.shape) == tuple(
            _torch.as_tensor(value).shape
        ):
            filtered[key] = value
        else:
            skipped += 1
    if filtered:
        model.load_state_dict(filtered, strict=False)
    return len(filtered), skipped


def load_base_model(
    args: argparse.Namespace,
    lora_r: int | None = None,
    lora_alpha: int | None = None,
):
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
    base_model.config.use_cache = False
    for parameter in base_model.parameters():
        parameter.requires_grad = False

    rank = int(args.lora_r if lora_r is None else lora_r)
    alpha = int(args.lora_alpha if lora_alpha is None else lora_alpha)
    # ``--vision-lora`` fine-tunes the visual tower on top of the existing LLM
    # LoRA, so both adapters are injected together in that mode.
    inject_llm_lora = bool(args.train_lora or args.vision_lora)
    lora_config = None
    if inject_llm_lora:
        from worldnav.models.lora_utils import inject_head_b_lora

        llm_config = inject_head_b_lora(
            base_model, r=rank, alpha=alpha, dropout=0.0
        )
        lora_config = dict(llm_config)
        lora_config["llm"] = True
    if args.vision_lora:
        from worldnav.models.lora_utils import inject_vision_lora

        vision_config = inject_vision_lora(
            base_model,
            num_blocks=args.vision_lora_blocks,
            r=rank,
            alpha=alpha,
            dropout=0.0,
        )
        if lora_config is None:
            lora_config = {}
        lora_config.update(vision_config)
        lora_config["r"] = rank
        lora_config["alpha"] = alpha
        lora_config.setdefault("dropout", 0.0)
    if args.grad_checkpoint:
        base_model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
        if hasattr(base_model, "enable_input_require_grads"):
            base_model.enable_input_require_grads()
    base_model.eval()
    return base_model, processor, lora_config


class IndexListSampler(Sampler):
    """Yield a fixed list of dataset indices in order."""

    def __init__(self, indices: list[int]) -> None:
        self.indices = list(indices)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self) -> int:
        return len(self.indices)


class HeadBTrainer(Trainer):
    """SmoothL1 pose loss + BCE stop loss (+ optional metric-aware terms)."""

    def __init__(
        self,
        *args,
        stop_weight: float = 1.0,
        metric_loss: bool = False,
        loss_kwargs: dict | None = None,
        action_loss: bool = False,
        action_weight: float = 1.0,
        action_kwargs: dict | None = None,
        frf_loss: bool = False,
        frf_weight: float = 0.5,
        frf_beta: float = 4.0,
        skip_samples: int = 0,
        world_loss_weight: float = 0.0,
        flow_loss_weight: float = 0.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.stop_weight = float(stop_weight)
        self.metric_loss = bool(metric_loss)
        self.loss_kwargs = loss_kwargs or {}
        self.action_loss = bool(action_loss)
        self.action_weight = float(action_weight)
        self.action_kwargs = action_kwargs or {}
        self.frf_loss = bool(frf_loss)
        self.frf_weight = float(frf_weight)
        self.frf_beta = float(frf_beta)
        self.skip_samples = int(skip_samples)
        self.world_loss_weight = float(world_loss_weight)
        self.flow_loss_weight = float(flow_loss_weight)

    def get_train_dataloader(self) -> DataLoader:
        loader = super().get_train_dataloader()
        if self.skip_samples <= 0:
            return loader
        all_indices = list(loader.sampler)
        if self.skip_samples >= len(all_indices):
            raise ValueError(
                f"skip_samples={self.skip_samples} >= samples={len(all_indices)}"
            )
        remaining = all_indices[self.skip_samples :]
        print(
            json.dumps(
                {
                    "train_skip_samples": self.skip_samples,
                    "remaining_samples": len(remaining),
                }
            ),
            flush=True,
        )
        kwargs = {
            "dataset": loader.dataset,
            "batch_size": self._train_batch_size,
            "sampler": IndexListSampler(remaining),
            "collate_fn": loader.collate_fn,
            "num_workers": loader.num_workers,
            "pin_memory": loader.pin_memory,
            "drop_last": self.args.dataloader_drop_last,
            "timeout": loader.timeout,
            "worker_init_fn": loader.worker_init_fn,
            "persistent_workers": loader.persistent_workers,
            "multiprocessing_context": loader.multiprocessing_context,
        }
        if loader.prefetch_factor is not None:
            kwargs["prefetch_factor"] = loader.prefetch_factor
        return DataLoader(**kwargs)

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        poses = inputs.pop("poses")
        valid = inputs.pop("valid")
        stop = inputs.pop("stop")
        # Phase K tensors are optional; always pop so they never leak into the
        # backbone kwargs when the world/flow losses are disabled.
        future_pixel_values = inputs.pop("future_pixel_values", None)
        future_image_grid_thw = inputs.pop("future_image_grid_thw", None)
        future_step_indices = inputs.pop("future_step_indices", None)
        future_valid = inputs.pop("future_valid", None)

        head = getattr(model, "head", None)
        use_aux = self.world_loss_weight > 0 or self.flow_loss_weight > 0
        hidden = None
        world_pred = None
        length_pred = None
        if use_aux:
            aux = model.forward_with_aux(**inputs)
            outputs = aux["outputs"]
            hidden = aux.get("hidden")
            world_pred = aux.get("world_pred")
            length_pred = aux.get("length_pred")
        else:
            outputs = model(**inputs)

        predicted_poses = outputs[..., :3]
        predicted_stop = outputs[..., 3]

        pose_loss = F.smooth_l1_loss(
            predicted_poses, poses, reduction="none"
        ).mean(dim=-1)
        pose_loss = (pose_loss * valid).sum() / valid.sum().clamp(min=1.0)
        stop_loss = F.binary_cross_entropy_with_logits(
            predicted_stop, stop
        )
        loss = pose_loss + self.stop_weight * stop_loss
        extra = None
        if self.metric_loss:
            extra = metric_aware_loss(
                predicted_poses, poses, valid, **self.loss_kwargs
            )
            loss = loss + extra["total"]
        extra_action = None
        if self.action_loss:
            extra_action = action_frame_loss(
                predicted_poses, poses, valid, **self.action_kwargs
            )
            loss = loss + self.action_weight * extra_action["total"]
        extra_frf = None
        if self.frf_loss:
            extra_frf = frf_proxy_loss(
                predicted_poses, poses, valid, beta=self.frf_beta
            )
            loss = loss + self.frf_weight * extra_frf["total"]

        extra_world = None
        if (
            self.world_loss_weight > 0
            and world_pred is not None
            and length_pred is not None
            and future_pixel_values is not None
            and future_step_indices is not None
        ):
            batch = poses.shape[0]
            try:
                target_feats = model.encode_visual_pooled(
                    future_pixel_values, future_image_grid_thw
                )
            except Exception:
                target_feats = None
            if target_feats is not None and target_feats.shape[0] % batch == 0:
                target_feats = target_feats.reshape(
                    batch, target_feats.shape[0] // batch, -1
                )
            else:
                target_feats = None
            if (
                target_feats is not None
                and target_feats.shape[-1] == world_pred.shape[-1]
                and target_feats.shape[1] >= future_step_indices.shape[1]
                and torch.isfinite(target_feats).all()
            ):
                step_indices = future_step_indices.clamp(
                    min=0, max=poses.shape[1] - 1
                )
                extra_world = world_model_loss(
                    world_pred,
                    target_feats,
                    step_indices,
                    future_valid,
                    length_pred,
                    poses,
                    valid,
                )
                loss = loss + self.world_loss_weight * extra_world["total"]

        extra_flow = None
        if (
            self.flow_loss_weight > 0
            and head is not None
            and getattr(head, "use_flow_refiner", False)
            and head.flow_refiner is not None
            and hidden is not None
        ):
            tau_base = predicted_poses
            cond = head.flow_condition(hidden, tau_base)
            extra_flow = flow_matching_loss(
                head.flow_refiner, cond, tau_base, poses, valid
            )
            loss = loss + self.flow_loss_weight * extra_flow["total"]

        if return_outputs:
            logs = {
                "loss": loss.detach(),
                "pose_loss": pose_loss.detach(),
                "stop_loss": stop_loss.detach(),
            }
            if extra is not None:
                logs["metric_loss"] = extra["total"].detach()
            if extra_action is not None:
                logs["action_loss"] = extra_action["action"]
                logs["endpoint_loss"] = extra_action["endpoint"]
            if extra_frf is not None:
                logs["frf_loss"] = extra_frf["frf_proxy"]
            if extra_world is not None:
                logs["world_loss"] = extra_world["world"]
                logs["route_len_loss"] = extra_world["route_len"]
            if extra_flow is not None:
                logs["flow_loss"] = extra_flow["flow"]
            return loss, logs
        return loss


def build_checkpoint_payload(
    args: argparse.Namespace,
    head: TrajectoryRegressionHead,
    base_model,
    lora_config: dict | None,
    hidden_size: int,
) -> dict:
    payload = {
        "model_name": args.model_name,
        "hidden_size": hidden_size,
        "num_queries": args.max_poses,
        "head_hidden_dim": args.head_hidden_dim or hidden_size,
        "head_blocks": args.head_blocks,
        "head_dropout": args.head_dropout,
        "head_state_dict": head.state_dict(),
        "lora_adapter": (
            str(args.lora_adapter) if args.lora_adapter else None
        ),
        "image_size": args.image_size,
        "temporal_layers": int(getattr(args, "temporal_layers", 0)),
        "temporal_heads": int(getattr(args, "temporal_heads", 8)),
        "use_depth": getattr(args, "depth_root", None) is not None,
        "depth_image_size": int(getattr(args, "depth_image_size", 224)),
        # --- Phase K metadata (needed to rebuild the head at inference) ---
        "world_dim": int(getattr(head, "world_dim", 0)),
        "use_flow_refiner": bool(getattr(head, "use_flow_refiner", False)),
        "flow_hidden_dim": int(getattr(head, "flow_hidden_dim", 256)),
        "flow_steps": int(getattr(head, "flow_steps", 8)),
        "vision_lora": bool(getattr(args, "vision_lora", False)),
        "vision_lora_blocks": int(getattr(args, "vision_lora_blocks", 4)),
    }
    if lora_config is not None:
        from worldnav.models.lora_utils import lora_state_dict

        payload["lora_config"] = lora_config
        payload["lora_state_dict"] = lora_state_dict(base_model)
    return payload


def save_checkpoint(
    path: Path,
    args: argparse.Namespace,
    head: TrajectoryRegressionHead,
    base_model,
    lora_config: dict | None,
    hidden_size: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        build_checkpoint_payload(
            args, head, base_model, lora_config, hidden_size
        ),
        path,
    )


class HeadBSaveCallback(TrainerCallback):
    def __init__(
        self,
        output_dir: Path,
        save_steps: int,
        args: argparse.Namespace,
        head: TrajectoryRegressionHead,
        base_model,
        lora_config: dict | None,
        hidden_size: int,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.save_steps = int(save_steps)
        self.train_args = args
        self.head = head
        self.base_model = base_model
        self.lora_config = lora_config
        self.hidden_size = hidden_size

    def on_step_end(self, args, state, control, **kwargs):
        if self.save_steps <= 0 or state.global_step == 0:
            return
        if state.global_step % self.save_steps != 0:
            return
        try:
            save_checkpoint(
                self.output_dir / "head_b.pt",
                self.train_args,
                self.head,
                self.base_model,
                self.lora_config,
                self.hidden_size,
            )
            print(
                json.dumps(
                    {"saved_step": state.global_step, "path": str(self.output_dir)}
                ),
                flush=True,
            )
        except Exception as exc:
            print(
                json.dumps(
                    {"save_error": str(exc), "step": state.global_step}
                ),
                flush=True,
            )


class PhaseKValidationCallback(TrainerCallback):
    """Fast per-step validation, best-checkpoint tracking and early stopping.

    Runs the lean local scorer (``fast_frechet=True``) on the seen/unseen
    validation manifests, appends a JSONL history, saves ``best_seen.pt`` /
    ``best_unseen.pt`` and stops training when the seen score stalls after the
    first epoch (overfit guard).
    """

    def __init__(
        self,
        output_dir: Path,
        args: argparse.Namespace,
        model,
        processor,
        source_stats: dict,
        head: TrajectoryRegressionHead,
        base_model,
        lora_config: dict | None,
        hidden_size: int,
    ) -> None:
        self.output_dir = Path(output_dir)
        self.train_args = args
        self.model = model
        self.processor = processor
        self.source_stats = source_stats
        self.head = head
        self.base_model = base_model
        self.lora_config = lora_config
        self.hidden_size = hidden_size
        self.eval_every_steps = int(getattr(args, "eval_every_steps", 0))
        self.patience = int(getattr(args, "early_stop_patience", 2))
        self.flow_samples = int(getattr(args, "flow_samples", 8))
        self.history_path = self.output_dir / "val_history.jsonl"
        self.best_seen = None
        self.best_unseen = None
        self._no_improve = 0
        self._last_step = -1
        self._cache: dict[str, dict] = {}

    # -- Trainer hooks -------------------------------------------------
    def on_step_end(self, args, state, control, **kwargs):
        if self.eval_every_steps <= 0 or state.global_step <= 0:
            return
        if state.global_step % self.eval_every_steps != 0:
            return
        self._run(control, state)

    def on_epoch_end(self, args, state, control, **kwargs):
        if self.eval_every_steps <= 0:
            return
        if state.global_step == self._last_step:
            return
        self._run(control, state)

    # -- evaluation ----------------------------------------------------
    def _run(self, control, state) -> None:
        seen_manifest = getattr(self.train_args, "val_manifest", None)
        if seen_manifest is None:
            return
        self._last_step = state.global_step
        try:
            seen = self._evaluate_manifest(seen_manifest)
            unseen = None
            unseen_manifest = getattr(
                self.train_args, "val_unseen_manifest", None
            )
            if unseen_manifest is not None:
                unseen = self._evaluate_manifest(unseen_manifest)
        except Exception as exc:  # pragma: no cover - defensive during training
            print(
                json.dumps(
                    {
                        "val_error": str(exc),
                        "step": int(state.global_step),
                    }
                ),
                flush=True,
            )
            return

        seen_score = None if seen is None else seen["score"]
        unseen_score = None if unseen is None else unseen["score"]
        epoch = float(state.epoch) if state.epoch is not None else 0.0
        record = {
            "step": int(state.global_step),
            "epoch": round(epoch, 4),
            "val_seen_score": seen_score,
            "per_source_seen": (None if seen is None else seen["per_source"]),
            "val_unseen_score": unseen_score,
        }
        self.output_dir.mkdir(parents=True, exist_ok=True)
        with self.history_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps({"val": record}, ensure_ascii=False), flush=True)

        if seen_score is not None and (
            self.best_seen is None or seen_score > self.best_seen
        ):
            self.best_seen = float(seen_score)
            self._save_best("best_seen.pt", state)
        if unseen_score is not None and (
            self.best_unseen is None or unseen_score > self.best_unseen
        ):
            self.best_unseen = float(unseen_score)
            self._save_best("best_unseen.pt", state)

        # Early stopping only after the first epoch has completed.
        if epoch >= 1.0 and seen_score is not None:
            improved = (
                self.best_seen is not None and seen_score >= self.best_seen
            )
            if improved:
                self._no_improve = 0
            else:
                self._no_improve += 1
            if self._no_improve >= self.patience:
                control.should_training_stop = True
                print(
                    json.dumps(
                        {
                            "EARLY_STOP_OVERFIT": True,
                            "step": int(state.global_step),
                            "epoch": round(epoch, 4),
                            "patience": self.patience,
                            "best_seen": self.best_seen,
                            "last_seen": seen_score,
                        }
                    ),
                    flush=True,
                )

    def _save_best(self, name: str, state) -> None:
        try:
            save_checkpoint(
                self.output_dir / name,
                self.train_args,
                self.head,
                self.base_model,
                self.lora_config,
                self.hidden_size,
            )
            print(
                json.dumps(
                    {
                        "best_saved": name,
                        "step": int(state.global_step),
                        "epoch": round(
                            float(state.epoch) if state.epoch is not None else 0.0,
                            4,
                        ),
                        "seen": self.best_seen,
                        "unseen": self.best_unseen,
                    }
                ),
                flush=True,
            )
        except Exception as exc:  # pragma: no cover - defensive
            print(
                json.dumps({"best_save_error": str(exc), "name": name}),
                flush=True,
            )

    def _evaluate_manifest(self, manifest: Path) -> dict | None:
        manifest = Path(manifest)
        if manifest not in self._cache:
            self._cache[manifest] = self._build_context(manifest)
        context = self._cache[manifest]
        if context is None:
            return None
        dataset = context["dataset"]
        if len(dataset) == 0:
            return None
        collator = make_collator(
            self.processor, mode="head_b", max_length=self.train_args.max_seq_len
        )
        loader = DataLoader(
            dataset,
            batch_size=max(1, int(self.train_args.batch_size)),
            shuffle=False,
            collate_fn=collator,
            num_workers=0,
        )
        device = next(self.model.parameters()).device
        use_flow = bool(getattr(self.head, "use_flow_refiner", False))
        predictions: dict[str, dict] = {}
        row_offset = 0
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                for batch in loader:
                    batch.pop("poses", None)
                    batch.pop("valid", None)
                    batch.pop("stop", None)
                    inputs = {
                        key: (value.to(device) if torch.is_tensor(value) else value)
                        for key, value in batch.items()
                    }
                    if use_flow:
                        aux = self.model.forward_with_aux(**inputs)
                        base = aux["outputs"]
                        cond = self.head.flow_condition(
                            aux["hidden"], base[..., :3]
                        )
                        delta = self.head.sample_delta(
                            cond,
                            steps=self.head.flow_steps,
                            num_samples=self.flow_samples,
                        )
                        outputs = base.clone()
                        outputs[..., :3] = base[..., :3] + delta
                    else:
                        outputs = self.model(**inputs)
                    poses = outputs[..., :3].float().cpu().numpy()
                    stops = (
                        torch.sigmoid(outputs[..., 3]).float().cpu().numpy()
                    )
                    batch_rows = context["rows"][
                        row_offset : row_offset + len(poses)
                    ]
                    row_offset += len(poses)
                    for row, pose, stop in zip(batch_rows, poses, stops):
                        source = str(row.get("source") or "lcvn")
                        valid_steps = len(pose)
                        for index, value in enumerate(stop):
                            if float(value) >= 0.5:
                                valid_steps = max(1, index)
                                break
                        poses_norm = np.vstack(
                            (np.zeros((1, 3), dtype=float), pose[:valid_steps])
                        )
                        try:
                            actions = postprocess_poses_to_actions(
                                poses_norm, source
                            )
                        except Exception:
                            actions = [[0.0, 0.0, 0.0]]
                        predictions[str(row.get("episode_id"))] = {
                            "episode_id": row.get("episode_id"),
                            "actions": actions,
                        }
        finally:
            if was_training:
                self.model.train()

        summary = score_predictions(
            context["reference_index"],
            list(predictions.values()),
            fast_frechet=True,
        )
        episodes = summary.get("episodes", [])
        source_of = context["source_of"]
        buckets: dict[str, list[float]] = defaultdict(list)
        for episode in episodes:
            source = source_of.get(
                str(episode.get("episode_id")), "lcvn"
            )
            buckets[source].append(float(episode["score"]))
        per_source = {
            source: float(np.mean(values))
            for source, values in buckets.items()
            if values
        }
        overall = summary.get("means", {}).get("score")
        if overall is None and per_source:
            overall = float(np.mean(list(per_source.values())))
        return {
            "score": None if overall is None else float(overall),
            "per_source": per_source if per_source else None,
            "count": summary.get("count", 0),
        }

    def _build_context(self, manifest: Path) -> dict | None:
        manifest = Path(manifest)
        if not manifest.exists():
            return None
        try:
            dataset = LCVNDataset(
                manifest,
                self.processor,
                mode="head_b",
                max_poses=self.train_args.max_poses,
                image_size=self.train_args.image_size,
                source_stats=self.source_stats,
                limit=int(getattr(self.train_args, "val_limit", 0) or 0),
                mirror_prob=0.0,
                depth_root=self.train_args.depth_root,
                depth_image_size=self.train_args.depth_image_size,
            )
        except ValueError:
            return None
        # Use the dataset's own row order so predictions line up 1:1 with it.
        rows = dataset.rows
        reference_index = build_reference_index(rows)
        source_of = {
            str(row.get("episode_id")): str(row.get("source") or "lcvn")
            for row in rows
        }
        return {
            "dataset": dataset,
            "rows": rows,
            "reference_index": reference_index,
            "source_of": source_of,
        }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    source_stats = load_source_stats(args.source_stats)

    init_payload = None
    if args.init_checkpoint is not None:
        init_payload = torch.load(
            args.init_checkpoint, map_location="cpu", weights_only=False
        )
    init_lora = (
        init_payload.get("lora_config")
        if init_payload is not None
        else None
    ) or {}
    base_model, processor, lora_config = load_base_model(
        args,
        lora_r=init_lora.get("r"),
        lora_alpha=init_lora.get("alpha"),
    )
    hidden_size = infer_hidden_size(base_model)

    world_dim = int(getattr(args, "world_dim", 0))
    if args.world_loss_weight > 0 and world_dim <= 0:
        world_dim = infer_visual_dim(base_model, hidden_size)
        args.world_dim = world_dim
        print(
            json.dumps({"inferred_world_dim": world_dim}), flush=True
        )

    head = TrajectoryRegressionHead(
        hidden_size=hidden_size,
        num_queries=args.max_poses,
        hidden_dim=args.head_hidden_dim or hidden_size,
        num_blocks=args.head_blocks,
        dropout=args.head_dropout,
        temporal_layers=args.temporal_layers,
        temporal_heads=args.temporal_heads,
        world_dim=world_dim,
        use_flow_refiner=args.use_flow_refiner,
        flow_hidden_dim=args.flow_hidden_dim,
        flow_steps=args.flow_steps,
    )
    model = HeadBModel(base_model, head, num_queries=args.max_poses)
    if init_payload is not None:
        result = head.load_state_dict(
            init_payload["head_state_dict"], strict=False
        )
        new_keys = [
            key
            for key in result.missing_keys
            if key.startswith(
                ("world_head.", "length_head.", "flow_refiner.")
            )
        ]
        print(
            json.dumps(
                {
                    "loaded_head": str(args.init_checkpoint),
                    "missing_keys": list(result.missing_keys),
                    "unexpected_keys": list(result.unexpected_keys),
                    "newly_initialized": new_keys,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if init_payload.get("lora_state_dict") and lora_config is not None:
            loaded, skipped = _load_lora_state_filtered(
                base_model, init_payload["lora_state_dict"]
            )
            print(
                json.dumps(
                    {
                        "loaded_lora": str(args.init_checkpoint),
                        "loaded_lora_tensors": loaded,
                        "skipped_lora_tensors": skipped,
                    }
                ),
                flush=True,
            )

    train_dataset = LCVNDataset(
        args.train_manifest,
        processor,
        mode="head_b",
        max_poses=args.max_poses,
        image_size=args.image_size,
        source_stats=source_stats,
        limit=args.limit,
        mirror_prob=args.mirror_prob,
        depth_root=args.depth_root,
        depth_image_size=args.depth_image_size,
        use_future_frames=args.use_future_frames,
        num_future_frames=args.num_future_frames,
        future_image_size=args.future_image_size,
    )
    collator = make_collator(
        processor, mode="head_b", max_length=args.max_seq_len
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
        for key in (
            "poses",
            "valid",
            "stop",
            "future_pixel_values",
            "future_image_grid_thw",
            "future_step_indices",
            "future_valid",
        ):
            batch.pop(key, None)
        model.eval()
        with torch.inference_mode():
            output = model(**batch)
        print(json.dumps({"output_shape": list(output.shape)}))
        return

    eval_dataset = None
    if args.val_manifest is not None:
        eval_dataset = LCVNDataset(
            args.val_manifest,
            processor,
            mode="head_b",
            max_poses=args.max_poses,
            image_size=args.image_size,
            source_stats=source_stats,
            limit=args.val_limit,
            mirror_prob=0.0,
            depth_root=args.depth_root,
            depth_image_size=args.depth_image_size,
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    warmup_steps = _warmup_steps(args, len(train_dataset))
    strategy = _strategy_kwargs()
    strategy["save_strategy"] = "no"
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
        remove_unused_columns=False,
        report_to="none",
        seed=args.seed,
        dataloader_num_workers=args.num_workers,
        log_level="info",
        **strategy,
    )
    callbacks = [
        HeadBSaveCallback(
            args.output_dir,
            args.save_steps,
            args,
            head,
            base_model,
            lora_config,
            hidden_size,
        )
    ]
    if args.eval_every_steps > 0 and args.val_manifest is not None:
        callbacks.append(
            PhaseKValidationCallback(
                args.output_dir,
                args,
                model,
                processor,
                source_stats,
                head,
                base_model,
                lora_config,
                hidden_size,
            )
        )
    trainer = HeadBTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=collator,
        stop_weight=args.stop_weight,
        metric_loss=args.metric_loss,
        loss_kwargs={
            "step_weight": args.step_weight,
            "length_weight": args.length_weight,
            "heading_weight": args.heading_weight,
            "over_multiplier": args.over_multiplier,
        },
        action_loss=args.action_loss,
        action_weight=args.action_weight,
        action_kwargs={"endpoint_weight": args.endpoint_weight},
        frf_loss=args.frf_loss,
        frf_weight=args.frf_weight,
        frf_beta=args.frf_beta,
        skip_samples=args.skip_samples,
        world_loss_weight=args.world_loss_weight,
        flow_loss_weight=args.flow_loss_weight,
        callbacks=callbacks,
    )
    trainer.train(resume_from_checkpoint=args.resume)
    processor.save_pretrained(str(args.output_dir))
    save_checkpoint(
        args.output_dir / "head_b.pt",
        args,
        head,
        base_model,
        lora_config,
        hidden_size,
    )
    print(json.dumps({"saved": str(args.output_dir)}))


if __name__ == "__main__":
    main()
