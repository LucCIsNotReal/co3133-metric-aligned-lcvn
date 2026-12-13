"""Inject a trainable LoRA into the Qwen LLM without wrapping the model.

``inject_adapter_in_model`` keeps the module tree unchanged, so ``HeadBModel``
(which calls ``base_model.model`` / ``get_input_embeddings``) keeps working.
The vision tower is excluded because its MLP also uses ``gate_proj`` names.
"""

from __future__ import annotations

LLM_TARGET_REGEX = (
    r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"
)


def inject_head_b_lora(
    model, r: int = 16, alpha: int = 32, dropout: float = 0.0
) -> dict:
    """Inject LoRA in place; only ``lora_`` parameters stay trainable."""
    from peft import LoraConfig, inject_adapter_in_model

    config = LoraConfig(
        r=int(r),
        lora_alpha=int(alpha),
        lora_dropout=float(dropout),
        bias="none",
        target_modules=LLM_TARGET_REGEX,
    )
    inject_adapter_in_model(config, model)
    trainable = 0
    for name, parameter in model.named_parameters():
        is_lora = "lora_" in name
        parameter.requires_grad = is_lora
        if is_lora:
            trainable += parameter.numel()
    if trainable == 0:
        raise RuntimeError("LoRA injection matched no modules")
    return {"r": int(r), "alpha": int(alpha), "dropout": float(dropout)}


def inject_vision_lora(
    model,
    num_blocks: int = 4,
    r: int = 16,
    alpha: int = 32,
    dropout: float = 0.0,
) -> dict:
    """Attach trainable LoRA into the last ``num_blocks`` vision blocks.

    Qwen2.5-VL keeps the image tower under ``base_model.visual`` (or
    ``base_model.model.visual``) with each block exposing ``attn.qkv`` and
    ``attn.proj`` linear projections.  This wraps those projections in a small
    LoRA layer while preserving the frozen base weights, so it can run next to
    the existing PEFT LoRA injected into the language model.
    """
    import math as _math

    import torch
    import torch.nn as nn

    class LoRALinear(nn.Module):
        def __init__(self, base, r, alpha, dropout):
            super().__init__()
            if not isinstance(base, nn.Linear):
                raise TypeError("vision LoRA expects nn.Linear targets")
            self.base = base
            for parameter in self.base.parameters():
                parameter.requires_grad = False
            if int(r) <= 0:
                raise ValueError("vision LoRA rank must be positive")
            self.r = int(r)
            self.scaling = float(alpha) / float(r)
            self.lora_A = nn.Linear(base.in_features, self.r, bias=False)
            self.lora_B = nn.Linear(self.r, base.out_features, bias=False)
            self.lora_dropout = nn.Dropout(float(dropout))
            nn.init.kaiming_uniform_(self.lora_A.weight, a=_math.sqrt(5))
            nn.init.zeros_(self.lora_B.weight)

        def forward(self, x):
            delta = self.lora_B(self.lora_A(self.lora_dropout(x)))
            return self.base(x) + delta * self.scaling

    visual = getattr(model, "visual", None)
    if visual is None:
        visual = getattr(getattr(model, "model", None), "visual", None)
    if visual is None:
        raise RuntimeError("cannot locate base_model.visual for vision LoRA")
    blocks = getattr(visual, "blocks", None)
    if blocks is None or len(blocks) == 0:
        raise RuntimeError("vision tower has no .blocks to adapt")

    total = len(blocks)
    count = max(1, min(int(num_blocks), total))
    start = total - count
    replaced = 0
    for index in range(start, total):
        attn = getattr(blocks[index], "attn", None)
        if attn is None:
            continue
        for name in ("qkv", "proj"):
            module = getattr(attn, name, None)
            if isinstance(module, nn.Linear):
                setattr(
                    attn, name, LoRALinear(module, r, alpha, dropout)
                )
                replaced += 1
    if replaced == 0:
        raise RuntimeError("vision LoRA matched no qkv/proj modules")

    trainable = 0
    for name, parameter in model.named_parameters():
        is_lora = "lora_" in name
        parameter.requires_grad = is_lora
        if is_lora:
            trainable += parameter.numel()
    if trainable == 0:
        raise RuntimeError("vision LoRA injection produced no trainable params")
    return {
        "vision_lora": True,
        "vision_lora_blocks": count,
        "r": int(r),
        "alpha": int(alpha),
        "dropout": float(dropout),
    }


def lora_state_dict(model) -> dict:
    return {
        key: value.detach().cpu()
        for key, value in model.state_dict().items()
        if "lora_" in key
    }


def load_lora_state(model, state: dict) -> None:
    result = model.load_state_dict(state, strict=False)
    unexpected = [key for key in result.unexpected_keys if "lora_" in key]
    if unexpected:
        raise RuntimeError(f"unexpected LoRA keys: {unexpected[:5]}")
