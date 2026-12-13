#!/usr/bin/env python3
"""Generate resumable, colorized monocular depth maps from JSONL manifests."""

from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.data.depth_utils import depth_map_to_rgb, resolve_depth_path
from worldnav.data.lcvn_dataset import _resolve_image_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", nargs="+", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--model-name",
        default="depth-anything/Depth-Anything-V2-Small-hf",
    )
    parser.add_argument("--depth-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--colormap", choices=("turbo", "inferno"), default="turbo")
    return parser.parse_args()


def collect_images(manifests: list[Path], depth_root: Path) -> list[tuple[str, Path]]:
    unique: dict[str, tuple[str, Path]] = {}
    for manifest in manifests:
        if not manifest.is_file():
            raise FileNotFoundError(f"manifest not found: {manifest}")
        with manifest.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                image_path = _resolve_image_path(
                    row.get("image_path"), row.get("relative_dir"), manifest
                )
                if not image_path:
                    raise ValueError(
                        f"missing image_path/relative_dir at {manifest}:{line_number}"
                    )
                relative_dir = row.get("relative_dir")
                output_path = resolve_depth_path(
                    image_path, depth_root, relative_dir=relative_dir
                )
                canonical = os.path.normcase(
                    str(Path(image_path).resolve(strict=False))
                )
                unique.setdefault(canonical, (image_path, output_path))
    return list(unique.values())


def _is_valid_image(path: Path, depth_size: int) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return (
                image.format == "JPEG"
                and image.size == (depth_size, depth_size)
            )
    except (OSError, ValueError):
        return False


def _load_rgb(item: tuple[str, int]) -> Image.Image:
    path, size = item
    with Image.open(path) as image:
        rgb = image.convert("RGB")
    if rgb.size != (size, size):
        rgb = rgb.resize((size, size), Image.BICUBIC)
    return rgb


def generate_depth_maps(args: argparse.Namespace) -> None:
    if args.depth_size <= 0 or args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError(
            "depth-size and batch-size must be positive; num-workers cannot be negative"
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    images = collect_images(args.manifests, args.output_dir)
    pending = [
        (image, output)
        for image, output in images
        if not _is_valid_image(output, args.depth_size)
    ]
    print(
        json.dumps(
            {
                "unique_images": len(images),
                "already_valid": len(images) - len(pending),
                "pending": len(pending),
            }
        ),
        flush=True,
    )
    if not pending:
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
    else:
        dtype = torch.float32

    processor = AutoImageProcessor.from_pretrained(args.model_name)
    model = AutoModelForDepthEstimation.from_pretrained(
        args.model_name, torch_dtype=dtype
    )
    model.to(device)
    model.eval()

    completed = 0
    with ThreadPoolExecutor(max_workers=max(1, args.num_workers)) as pool:
        for start in range(0, len(pending), args.batch_size):
            batch = pending[start : start + args.batch_size]
            rgb_images = list(
                pool.map(
                    _load_rgb,
                    [(item[0], args.depth_size) for item in batch],
                )
            )
            inputs = processor(images=rgb_images, return_tensors="pt")
            model_inputs = {}
            for key, value in inputs.items():
                if torch.is_tensor(value):
                    if key == "pixel_values":
                        value = value.to(device=device, dtype=dtype)
                    else:
                        value = value.to(device)
                model_inputs[key] = value
            with torch.inference_mode():
                predicted = model(**model_inputs).predicted_depth
                if predicted.ndim == 4:
                    predicted = predicted[:, 0]
            depth_arrays = predicted.float().cpu().numpy()

            for depth, (_, output_path) in zip(depth_arrays, batch):
                output_path.parent.mkdir(parents=True, exist_ok=True)
                colored = depth_map_to_rgb(depth, colormap=args.colormap)
                image = Image.fromarray(colored, mode="RGB")
                if image.size != (args.depth_size, args.depth_size):
                    image = image.resize(
                        (args.depth_size, args.depth_size), Image.BICUBIC
                    )
                image.save(
                    output_path, format="JPEG", quality=90
                )
            completed += len(batch)
            print(
                json.dumps(
                    {
                        "completed": completed,
                        "total_pending": len(pending),
                    }
                ),
                flush=True,
            )


def main() -> None:
    generate_depth_maps(parse_args())


if __name__ == "__main__":
    main()
