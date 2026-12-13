"""PyTorch datasets and collators for Head A and Head B training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from worldnav.data.augment import mirror_poses_norm, swap_left_right
from worldnav.data.depth_utils import load_depth_image
from worldnav.models.prompt import (
    build_messages,
    build_target,
    poses_to_head_b_target,
)

try:  # Keep this module importable on the local CPU-only machine.
    import torch
    from torch.utils.data import Dataset

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - exercised on machines without torch
    torch = None
    Dataset = object
    _HAS_TORCH = False


def _resolve_image_path(
    value: str | None,
    relative_dir: str | None = None,
    manifest_path: str | Path | None = None,
) -> str | None:
    candidates: list[Path] = []
    if value:
        candidates.append(Path(value))
    if relative_dir:
        relative = Path(str(relative_dir).replace("\\", "/"))
        if manifest_path is not None:
            extracted = Path(manifest_path).resolve().parent.parent / "extracted"
            candidates.extend(
                [extracted / relative / "0.jpg", extracted / relative / "0000.jpg"]
            )
        candidates.extend(
            [
                Path("data/extracted") / relative / "0.jpg",
                Path("data/extracted") / relative / "0000.jpg",
                Path("worldnav/data/extracted") / relative / "0.jpg",
                Path("worldnav/data/extracted") / relative / "0000.jpg",
            ]
        )
    for candidate in candidates:
        if candidate.exists():
            return str(candidate)
    if value:
        normalized = str(value).replace("\\", "/")
        if normalized.startswith("worldnav/"):
            candidate = Path(normalized[len("worldnav/") :])
            if candidate.exists():
                return str(candidate)
        return str(Path(value))
    return None


def _resolve_future_image_path(
    value: str | None,
    manifest_path: str | Path | None = None,
) -> str | None:
    if not value:
        return None
    candidate = Path(value)
    if candidate.exists():
        return str(candidate)
    normalized = str(value).replace("\\", "/")
    if normalized.startswith("worldnav/"):
        trimmed = Path(normalized[len("worldnav/") :])
        if trimmed.exists():
            return str(trimmed)
    # Best-effort relative to manifest's extracted root.
    if manifest_path is not None:
        # value may already be absolute-like in another workspace; try basename fallback.
        pass
    return str(candidate)


def load_manifest_rows(
    manifest_path: str | Path,
    limit: int = 0,
    require_actions: bool = True,
    require_image: bool = False,
) -> list[dict]:
    """Load JSONL manifest rows with optional filtering."""
    rows: list[dict] = []
    with Path(manifest_path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if require_actions and not row.get("actions"):
                continue
            if row.get("image_path") or row.get("relative_dir"):
                row["image_path"] = _resolve_image_path(
                    row.get("image_path"),
                    row.get("relative_dir"),
                    manifest_path,
                )
            if row.get("future_image_paths"):
                row["future_image_paths"] = [
                    _resolve_future_image_path(path, manifest_path)
                    for path in (row.get("future_image_paths") or [])
                    if path
                ]
            if require_image and not row.get("image_path"):
                continue
            rows.append(row)
            if limit and len(rows) >= limit:
                break
    return rows


def load_image(image_path: str | Path, image_size: int = 256) -> Image.Image:
    """Load an RGB image and resize it to the requested square size."""
    with Image.open(image_path) as handle:
        image = handle.convert("RGB")
    if image_size and image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.BICUBIC)
    return image


class LCVNDataset(Dataset):
    """Manifest-backed dataset returning Head A text or Head B regression items."""

    def __init__(
        self,
        manifest_path: str | Path,
        processor,
        mode: str = "head_a",
        max_poses: int = 32,
        image_size: int = 256,
        source_stats: dict | None = None,
        target_decimals: int = 2,
        limit: int = 0,
        require_image: bool = True,
        mirror_prob: float = 0.0,
        depth_root: str | Path | None = None,
        depth_image_size: int = 224,
        use_future_frames: bool = False,
        num_future_frames: int = 4,
        future_image_size: int = 168,
    ) -> None:
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required to use LCVNDataset")
        if mode not in ("head_a", "head_b"):
            raise ValueError("mode must be 'head_a' or 'head_b'")
        if max_poses <= 0:
            raise ValueError("max_poses must be positive")
        if not 0.0 <= mirror_prob <= 1.0:
            raise ValueError("mirror_prob must be between 0 and 1")
        if depth_image_size <= 0:
            raise ValueError("depth_image_size must be positive")
        if num_future_frames < 0:
            raise ValueError("num_future_frames must be non-negative")
        if future_image_size <= 0:
            raise ValueError("future_image_size must be positive")

        self.rows = load_manifest_rows(
            manifest_path,
            limit=limit,
            require_actions=True,
            require_image=require_image,
        )
        if not self.rows:
            raise ValueError(f"no usable manifest rows in {manifest_path}")
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", processor)
        self.mode = mode
        self.max_poses = int(max_poses)
        self.image_size = int(image_size)
        self.source_stats = source_stats or {}
        self.target_decimals = int(target_decimals)
        self.mirror_prob = float(mirror_prob)
        self.depth_root = Path(depth_root) if depth_root is not None else None
        self.depth_image_size = int(depth_image_size)
        self.use_future_frames = bool(use_future_frames)
        self.num_future_frames = int(num_future_frames)
        self.future_image_size = int(future_image_size)

    def __len__(self) -> int:
        return len(self.rows)

    def _encode_prompt(
        self,
        row: dict,
        image: Image.Image | None = None,
        instruction: str | None = None,
        depth_img: Image.Image | None = None,
    ) -> tuple[dict, str]:
        source = str(row.get("source") or "lcvn")
        if image is None:
            image = load_image(row["image_path"], self.image_size)
        if instruction is None:
            instruction = str(row.get("instruction", ""))
        images = [image]
        include_depth = self.depth_root is not None
        if include_depth:
            if depth_img is None:
                depth_img = load_depth_image(
                    row["image_path"],
                    self.depth_root,
                    relative_dir=row.get("relative_dir"),
                    image_size=self.depth_image_size,
                )
            images.append(depth_img)
        messages = build_messages(
            instruction,
            source,
            self.source_stats,
            include_depth=include_depth,
        )
        prompt_text = self.processor.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.processor(
            text=[prompt_text],
            images=images,
            return_tensors="pt",
        )
        return inputs, source

    def _load_future_frames(
        self, row: dict
    ) -> tuple[list[Image.Image], list[int]]:
        """Load configured future frames; repeat last frame to keep fixed shape."""
        paths = [p for p in (row.get("future_image_paths") or []) if p]
        indices = list(row.get("future_step_indices") or [])
        images: list[Image.Image] = []
        used_indices: list[int] = []
        for i, path in enumerate(paths[: self.num_future_frames]):
            try:
                images.append(load_image(path, self.future_image_size))
                if i < len(indices):
                    used_indices.append(int(indices[i]))
                else:
                    used_indices.append(-1)
            except Exception:
                continue
        if not images and self.num_future_frames > 0:
            # No valid future frames available.
            return [], []
        while len(images) < self.num_future_frames:
            images.append(images[-1].copy())
            used_indices.append(used_indices[-1] if used_indices else -1)
        return images[: self.num_future_frames], used_indices[: self.num_future_frames]

    def __getitem__(self, index: int) -> dict:
        row = self.rows[index]
        poses_norm = np.asarray(row["poses_norm"], dtype=float)
        image = load_image(row["image_path"], self.image_size)
        depth_img = None
        if self.depth_root is not None:
            depth_img = load_depth_image(
                row["image_path"],
                self.depth_root,
                relative_dir=row.get("relative_dir"),
                image_size=self.depth_image_size,
            )
        future_images: list[Image.Image] = []
        future_step_indices: list[int] = []
        if self.use_future_frames and self.num_future_frames > 0:
            future_images, future_step_indices = self._load_future_frames(row)
        instruction = str(row.get("instruction", ""))
        if self.mirror_prob > 0.0 and float(torch.rand(())) < self.mirror_prob:
            image = ImageOps.mirror(image)
            if depth_img is not None:
                depth_img = ImageOps.mirror(depth_img)
            if future_images:
                future_images = [ImageOps.mirror(img) for img in future_images]
            instruction = swap_left_right(instruction)
            poses_norm = mirror_poses_norm(poses_norm)
        inputs, source = self._encode_prompt(
            row, image=image, instruction=instruction, depth_img=depth_img
        )

        future_payload: dict[str, torch.Tensor] = {}
        if self.use_future_frames and self.num_future_frames > 0:
            if future_images:
                # Encode future frames with the same image processor to get
                # pixel_values/grid_thw compatible with Qwen2.5-VL vision tower.
                future_inputs = self.processor.image_processor(
                    images=future_images,
                    return_tensors="pt",
                )
                future_payload["future_pixel_values"] = future_inputs["pixel_values"]
                future_payload["future_image_grid_thw"] = future_inputs["image_grid_thw"]
                future_payload["future_step_indices"] = torch.tensor(
                    future_step_indices[: self.num_future_frames],
                    dtype=torch.long,
                )
                future_payload["future_valid"] = torch.ones(
                    (len(future_images),), dtype=torch.float32
                )
            else:
                # Keep fixed-shape placeholders so collator can stack cleanly.
                sample_inputs = self.processor.image_processor(
                    images=[image], return_tensors="pt"
                )
                pv = sample_inputs["pixel_values"]
                thw = sample_inputs["image_grid_thw"]
                if pv.ndim >= 2:
                    pv_zero = torch.zeros(
                        (self.num_future_frames,) + tuple(pv.shape[1:]),
                        dtype=pv.dtype,
                    )
                else:
                    pv_zero = torch.zeros((self.num_future_frames,), dtype=pv.dtype)
                if thw.ndim >= 2:
                    thw_zero = torch.zeros(
                        (self.num_future_frames,) + tuple(thw.shape[1:]),
                        dtype=thw.dtype,
                    )
                else:
                    thw_zero = torch.zeros((self.num_future_frames,), dtype=thw.dtype)
                future_payload["future_pixel_values"] = pv_zero
                future_payload["future_image_grid_thw"] = thw_zero
                future_payload["future_step_indices"] = torch.full(
                    (self.num_future_frames,), -1, dtype=torch.long
                )
                future_payload["future_valid"] = torch.zeros(
                    (self.num_future_frames,), dtype=torch.float32
                )

        if self.mode == "head_a":
            prompt_ids = inputs["input_ids"][0]
            target_text = build_target(
                poses_norm,
                source,
                decimals=self.target_decimals,
            )
            target_ids = self.tokenizer(
                target_text,
                add_special_tokens=False,
                return_tensors="pt",
            )["input_ids"][0]
            eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
            if eos_token_id is not None:
                target_ids = torch.cat(
                    [
                        target_ids,
                        torch.tensor(
                            [eos_token_id], dtype=target_ids.dtype
                        ),
                    ]
                )
            input_ids = torch.cat([prompt_ids, target_ids])
            labels = torch.full_like(input_ids, -100)
            labels[prompt_ids.shape[0] :] = target_ids
            attention_mask = torch.ones_like(input_ids)
            item = {
                "input_ids": input_ids,
                "labels": labels,
                "attention_mask": attention_mask,
                "pixel_values": inputs["pixel_values"],
                "image_grid_thw": inputs["image_grid_thw"],
            }
            item.update(future_payload)
            return item

        poses, valid, stop = poses_to_head_b_target(
            poses_norm,
            max_poses=self.max_poses,
        )
        item = {
            "input_ids": inputs["input_ids"][0],
            "attention_mask": inputs["attention_mask"][0],
            "pixel_values": inputs["pixel_values"],
            "image_grid_thw": inputs["image_grid_thw"],
            "poses": torch.tensor(poses, dtype=torch.float32),
            "valid": torch.tensor(valid, dtype=torch.float32),
            "stop": torch.tensor(stop, dtype=torch.float32),
        }
        item.update(future_payload)
        return item


class LCVNDataCollator:
    """Pad text tensors and concatenate image tensors for Qwen2.5-VL."""

    def __init__(self, tokenizer, mode: str = "head_a", max_length: int = 0):
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required to use LCVNDataCollator")
        if mode not in ("head_a", "head_b"):
            raise ValueError("mode must be 'head_a' or 'head_b'")
        self.mode = mode
        self.max_length = int(max_length)
        self.pad_token_id = (
            getattr(tokenizer, "pad_token_id", None)
            or getattr(tokenizer, "eos_token_id", None)
            or 0
        )

    def __call__(self, features: list[dict]) -> dict:
        max_len = max(len(item["input_ids"]) for item in features)
        if self.max_length and self.max_length > 0:
            max_len = min(max_len, self.max_length)

        left_pad = self.mode == "head_b"
        input_ids = []
        attention_mask = []
        labels = []
        for item in features:
            if left_pad:
                ids = item["input_ids"][-max_len:]
                mask = item["attention_mask"][-max_len:]
            else:
                ids = item["input_ids"][:max_len]
                mask = item["attention_mask"][:max_len]
            pad = max_len - ids.shape[0]
            pad_ids = torch.full(
                (pad,), self.pad_token_id, dtype=ids.dtype
            )
            pad_mask = torch.zeros(pad, dtype=mask.dtype)
            if left_pad:
                input_ids.append(torch.cat([pad_ids, ids]))
                attention_mask.append(torch.cat([pad_mask, mask]))
            else:
                input_ids.append(torch.cat([ids, pad_ids]))
                attention_mask.append(torch.cat([mask, pad_mask]))
            if "labels" in item:
                item_labels = item["labels"][:max_len]
                labels.append(
                    torch.cat(
                        [
                            item_labels,
                            torch.full(
                                (pad,), -100, dtype=item_labels.dtype
                            ),
                        ]
                    )
                )

        batch = {
            "input_ids": torch.stack(input_ids),
            "attention_mask": torch.stack(attention_mask),
        }
        if labels:
            batch["labels"] = torch.stack(labels)
        for key in ("pixel_values", "image_grid_thw"):
            if key in features[0]:
                batch[key] = torch.cat(
                    [item[key] for item in features], dim=0
                )
        for key in ("poses", "valid", "stop", "future_step_indices", "future_valid"):
            if key in features[0]:
                batch[key] = torch.stack([item[key] for item in features])
        # Future frame tensors are optional (Phase K). Keep old behavior unchanged
        # when absent. When present, cat pixel/grid tensors like main images and
        # stack index/mask tensors per sample.
        for key in ("future_pixel_values", "future_image_grid_thw"):
            if key in features[0]:
                batch[key] = torch.cat([item[key] for item in features], dim=0)
        return batch


def make_collator(
    processor,
    mode: str = "head_a",
    max_length: int = 0,
) -> LCVNDataCollator:
    """Build a collator using the tokenizer attached to a processor."""
    tokenizer = getattr(processor, "tokenizer", processor)
    return LCVNDataCollator(
        tokenizer, mode=mode, max_length=max_length
    )
