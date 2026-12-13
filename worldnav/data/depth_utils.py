"""Path and NumPy colormap helpers for aligned monocular depth images."""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
from PIL import Image


def resolve_depth_path(
    image_path: str | Path,
    depth_root: str | Path,
    relative_dir: str | None = None,
) -> Path:
    """Resolve the deterministic JPEG path for an image's depth map."""
    root = Path(depth_root)
    if relative_dir:
        normalized = str(relative_dir).replace("\\", "/")
        relative = PurePosixPath(normalized)
        if (
            relative.is_absolute()
            or PureWindowsPath(normalized).drive
            or not relative.parts
            or ".." in relative.parts
        ):
            raise ValueError("relative_dir must be a safe relative path")
        return root.joinpath(*relative.parts[:-1], f"{relative.name}.jpg")

    normalized_image_path = str(image_path).replace("\\", "/")
    digest = hashlib.sha1(normalized_image_path.encode("utf-8")).hexdigest()
    return root / f"{digest}.jpg"


def load_depth_image(
    image_path: str | Path,
    depth_root: str | Path,
    relative_dir: str | None = None,
    image_size: int = 224,
) -> Image.Image:
    """Load an RGB depth visualization and resize it to a square."""
    if image_size <= 0:
        raise ValueError("image_size must be positive")
    path = resolve_depth_path(image_path, depth_root, relative_dir)
    with Image.open(path) as image:
        depth_image = image.convert("RGB")
    if depth_image.size != (image_size, image_size):
        depth_image = depth_image.resize(
            (image_size, image_size), Image.BICUBIC
        )
    return depth_image


def depth_map_to_rgb(
    depth_map: np.ndarray,
    colormap: str = "turbo",
) -> np.ndarray:
    """Normalize a 2D depth array robustly and colorize it as uint8 RGB."""
    values = np.asarray(depth_map, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError("depth_map must have shape (H, W)")

    finite = np.isfinite(values)
    if not finite.any():
        normalized = np.zeros(values.shape, dtype=np.float32)
    else:
        lower, upper = np.percentile(values[finite], (1.0, 99.0))
        if upper <= lower:
            normalized = np.zeros(values.shape, dtype=np.float32)
        else:
            safe_values = np.nan_to_num(
                values, nan=float(lower), posinf=float(upper), neginf=float(lower)
            )
            normalized = np.clip(
                (safe_values - lower) / (upper - lower), 0.0, 1.0
            )

    if colormap == "turbo":
        x = normalized
        x2 = x * x
        x3 = x2 * x
        x4 = x3 * x
        x5 = x4 * x
        rgb = np.stack(
            (
                0.13572138
                + 4.61539260 * x
                - 42.66032258 * x2
                + 132.13108234 * x3
                - 152.94239396 * x4
                + 59.28637943 * x5,
                0.09140261
                + 2.19418839 * x
                + 4.84296658 * x2
                - 14.18503333 * x3
                + 4.27729857 * x4
                + 2.82956604 * x5,
                0.10667330
                + 12.64194608 * x
                - 60.58204836 * x2
                + 110.36276771 * x3
                - 89.90310912 * x4
                + 27.34824973 * x5,
            ),
            axis=-1,
        )
    elif colormap == "inferno":
        anchors = np.asarray(
            [
                (0.0015, 0.0005, 0.0139),
                (0.2582, 0.0386, 0.4065),
                (0.5783, 0.1480, 0.4044),
                (0.8650, 0.3168, 0.2261),
                (0.9871, 0.6453, 0.0399),
                (0.9884, 0.9984, 0.6449),
            ],
            dtype=np.float32,
        )
        positions = normalized * (len(anchors) - 1)
        lower = np.floor(positions).astype(np.intp)
        upper = np.minimum(lower + 1, len(anchors) - 1)
        blend = (positions - lower)[..., None]
        rgb = anchors[lower] * (1.0 - blend) + anchors[upper] * blend
    else:
        raise ValueError("colormap must be 'turbo' or 'inferno'")

    return np.rint(np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
