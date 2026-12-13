"""Extract a test zip into images plus a manifest for inference."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import zipfile
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def _episode_id(name: str) -> str:
    return name.split("/")[1]


def prepare_test_zip(
    archive_path: Path,
    output_root: Path,
    manifest_path: Path,
    split: str = "test",
    limit: int = 0,
    extract_images: bool = True,
) -> dict:
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    with zipfile.ZipFile(archive_path) as archive:
        names = archive.namelist()
        pkl_names = sorted(
            name for name in names if name.endswith("/traj_data.pkl")
        )
        if limit:
            pkl_names = pkl_names[:limit]
        for pkl_name in pkl_names:
            episode_id = _episode_id(pkl_name)
            image_name = pkl_name[: -len("traj_data.pkl")] + "0.jpg"
            if image_name not in names:
                raise FileNotFoundError(
                    f"missing image for {episode_id}: {image_name}"
                )
            data = pickle.loads(archive.read(pkl_name))
            instruction = str(data.get("instruction", "")).strip()
            image_path = output_root / split / episode_id / "0.jpg"
            if extract_images:
                image_path.parent.mkdir(parents=True, exist_ok=True)
                image_path.write_bytes(archive.read(image_name))
            rows.append(
                {
                    "episode_id": episode_id,
                    "split": split,
                    "source": "unknown",
                    "instruction": instruction,
                    "image_path": str(image_path),
                }
            )
    with manifest_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "archive": str(archive_path),
        "split": split,
        "episodes": len(rows),
        "manifest": str(manifest_path),
        "output_root": str(output_root),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--zip", required=True, type=Path)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("worldnav/data/extracted"),
    )
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-images", action="store_true")
    args = parser.parse_args()

    manifest_path = args.manifest or (
        Path("worldnav/data/manifests") / f"{args.split}.jsonl"
    )
    summary = prepare_test_zip(
        args.zip,
        args.output_root,
        manifest_path,
        split=args.split,
        limit=args.limit,
        extract_images=not args.no_images,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
