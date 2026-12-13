"""Save and load raw Head B pose/stop predictions as compressed npz files."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def cache_filename(
    cache_dir: Path,
    checkpoint_dir: Path,
    manifest: Path,
    image_size: int,
    depth_image_size: int | None = None,
) -> Path:
    depth_suffix = (
        f"_rgbd{int(depth_image_size)}" if depth_image_size is not None else ""
    )
    return (
        Path(cache_dir)
        / f"{checkpoint_dir.name}_{manifest.stem}_{image_size}{depth_suffix}.npz"
    )


def save_cache(
    path: Path,
    episode_ids: list[str],
    sources: list[str],
    records: list[dict],
) -> Path:
    if not (len(episode_ids) == len(sources) == len(records)):
        raise ValueError("episode_ids, sources, and records must align")
    if not records:
        raise ValueError("cannot save an empty prediction cache")

    lengths = np.asarray([len(item["poses"]) for item in records], dtype=np.int32)
    max_len = int(lengths.max())
    poses = np.zeros((len(records), max_len, 3), dtype=np.float32)
    stops = np.zeros((len(records), max_len), dtype=np.float32)
    for index, item in enumerate(records):
        length = int(lengths[index])
        poses[index, :length] = np.asarray(item["poses"], dtype=np.float32)
        stops[index, :length] = np.asarray(item["stops"], dtype=np.float32)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("wb") as handle:
        np.savez_compressed(
            handle,
            episode_ids=np.asarray(episode_ids, dtype=str),
            sources=np.asarray(sources, dtype=str),
            poses=poses,
            stops=stops,
            lengths=lengths,
        )
    tmp.replace(path)
    return path


def load_cache(path: Path) -> dict[str, dict]:
    with np.load(path, allow_pickle=False) as data:
        episode_ids = data["episode_ids"].astype(str)
        sources = data["sources"].astype(str)
        poses = data["poses"]
        stops = data["stops"]
        lengths = data["lengths"].astype(int)
    if not (
        len(episode_ids) == len(sources) == len(poses) == len(stops) == len(lengths)
    ):
        raise ValueError(f"cache arrays do not align: {path}")
    result = {}
    for episode_id, source, pose, stop, length in zip(
        episode_ids, sources, poses, stops, lengths
    ):
        if episode_id in result:
            raise ValueError(f"duplicate episode_id in cache: {episode_id}")
        result[episode_id] = {
            "source": str(source),
            "poses": np.asarray(pose[:length], dtype=float),
            "stops": np.asarray(stop[:length], dtype=float),
        }
    return result


def load_cache_for_rows(path: Path, rows: list[dict]) -> list[dict]:
    cache = load_cache(path)
    missing = [
        str(row.get("episode_id"))
        for row in rows
        if str(row.get("episode_id")) not in cache
    ]
    if missing:
        preview = ", ".join(missing[:5])
        raise KeyError(
            f"{len(missing)} episodes missing from {path}: {preview}"
        )
    return [cache[str(row.get("episode_id"))] for row in rows]
