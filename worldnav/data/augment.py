"""Horizontal-mirror augmentation for LCVN manifests."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

_LEFT_RIGHT_RE = re.compile(r"\b(left|right)\b", re.IGNORECASE)


def swap_left_right(text: str) -> str:
    """Swap left/right words while preserving simple capitalization."""
    def _replace(match: re.Match) -> str:
        word = match.group(0)
        replacement = "right" if word.lower() == "left" else "left"
        if word.isupper():
            return replacement.upper()
        if word[:1].isupper():
            return replacement.capitalize()
        return replacement

    return _LEFT_RIGHT_RE.sub(_replace, text)


def mirror_poses_norm(poses_norm: np.ndarray) -> np.ndarray:
    """Mirror normalized local poses across the initial forward axis."""
    poses = np.asarray(poses_norm, dtype=float).copy()
    if poses.ndim != 2 or poses.shape[1] != 3:
        raise ValueError("poses_norm must have shape (T, 3)")
    poses[:, 1] *= -1.0
    poses[:, 2] *= -1.0
    poses[0] = (0.0, 0.0, 0.0)
    return poses


def mirror_actions(actions: list[list[float]]) -> list[list[float]]:
    """Mirror local actions: forward is unchanged, lateral and yaw flip."""
    mirrored = []
    for action in actions:
        if len(action) < 3:
            raise ValueError("each action must contain [dx, dy, dyaw]")
        mirrored.append(
            [float(action[0]), -float(action[1]), -float(action[2])]
        )
    return mirrored


def augment_row(
    row: dict,
    image_output_root: Path | None = None,
    mirror_images: bool = True,
) -> dict:
    """Create one mirrored manifest row from an original row."""
    augmented = dict(row)
    original_id = str(row.get("episode_id", ""))
    new_id = f"{original_id}_mirror"
    augmented["episode_id"] = new_id
    augmented["augmented"] = True
    augmented["mirror_of"] = original_id
    augmented["instruction"] = swap_left_right(str(row.get("instruction", "")))
    augmented["poses_norm"] = mirror_poses_norm(
        np.asarray(row["poses_norm"], dtype=float)
    ).tolist()
    augmented["actions"] = mirror_actions(row.get("actions", []))

    image_path = row.get("image_path")
    if mirror_images and image_path:
        source_path = Path(image_path)
        if not source_path.exists():
            raise FileNotFoundError(source_path)
        target_root = image_output_root or source_path.parent
        target_path = target_root / f"{new_id}.jpg"
        target_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(source_path) as image:
            ImageOps.mirror(image.convert("RGB")).save(target_path, quality=95)
        augmented["image_path"] = str(target_path)
        augmented["image_mirrored"] = True
    else:
        augmented["image_path"] = image_path
        augmented["image_mirrored"] = False
    return augmented


def augment_manifest(
    manifest_path: Path,
    output_manifest: Path,
    image_output_root: Path | None = None,
    limit: int = 0,
    mirror_images: bool = True,
) -> dict:
    output_manifest.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with manifest_path.open("r", encoding="utf-8") as source, output_manifest.open(
        "w", encoding="utf-8"
    ) as target:
        for line in source:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            target.write(
                json.dumps(
                    augment_row(row, image_output_root, mirror_images),
                    ensure_ascii=False,
                )
                + "\n"
            )
            count += 1
            if limit and count >= limit:
                break
    return {
        "source_manifest": str(manifest_path),
        "output_manifest": str(output_manifest),
        "rows": count,
        "images_mirrored": mirror_images,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output-manifest", required=True, type=Path)
    parser.add_argument("--image-output-root", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--skip-images", action="store_true")
    args = parser.parse_args()
    summary = augment_manifest(
        args.manifest,
        args.output_manifest,
        image_output_root=args.image_output_root,
        limit=args.limit,
        mirror_images=not args.skip_images,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
