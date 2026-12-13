"""Inspect LCVN tar data and optional example submission ZIP."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import sys
import tarfile
import zipfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.data.geometry import detect_source_from_id, parse_position_yaw


def _source_stats(records: list[dict]) -> dict:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[record["source"]].append(record)

    output: dict[str, dict] = {}
    for source, items in sorted(grouped.items()):
        step_lengths = [item["median_step_length"] for item in items]
        route_lengths = [item["route_length"] for item in items]
        lengths = [item["T"] for item in items]
        output[source] = {
            "count": len(items),
            "median_step_length": float(np.median(step_lengths)),
            "median_route_length": float(np.median(route_lengths)),
            "median_T": float(np.median(lengths)),
            "p95_T": float(np.percentile(lengths, 95)),
        }
    return output


def _inspect_pickle(payload: bytes) -> dict:
    data = pickle.loads(payload)
    if not isinstance(data, dict):
        return {"type": type(data).__name__}
    summary = {"keys": sorted(data.keys())}
    for key in ("instruction", "position", "yaw", "delta"):
        if key not in data:
            continue
        value = data[key]
        entry = {"type": type(value).__name__}
        if isinstance(value, str):
            entry["preview"] = value[:200]
        elif isinstance(value, dict):
            entry["keys"] = sorted(str(item) for item in value.keys())
        elif isinstance(value, (list, tuple, np.ndarray)):
            array = np.asarray(value)
            entry["shape"] = list(array.shape)
            entry["dtype"] = str(array.dtype)
        summary[key] = entry
    return summary


def _load_example_zip(path: Path) -> dict:
    summary: dict = {"path": str(path), "files": [], "splits": {}}
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        summary["files"] = names[:100]
        summary["file_count"] = len(names)
        for name in names:
            if not name.lower().endswith(".json"):
                continue
            try:
                with archive.open(name) as handle:
                    payload = json.load(handle)
            except Exception as exc:
                summary["splits"][name] = {"error": str(exc)}
                continue
            episodes = payload.get("episodes", []) if isinstance(payload, dict) else []
            action_lengths = [
                len(episode.get("actions", []))
                for episode in episodes
                if isinstance(episode, dict)
            ]
            summary["splits"][name] = {
                "split": payload.get("split") if isinstance(payload, dict) else None,
                "episode_count": len(episodes),
                "first_episode_id": (
                    episodes[0].get("episode_id") if episodes else None
                ),
                "action_length_min": min(action_lengths) if action_lengths else None,
                "action_length_max": max(action_lengths) if action_lengths else None,
            }
    return summary


def inspect_tar(
    tar_path: Path,
    split: str,
    limit: int = 0,
    hash_images: bool = True,
    print_samples: int = 3,
) -> dict:
    records: list[dict] = []
    image_hashes: dict[str, list[str]] = defaultdict(list)
    samples: list[dict] = []
    with tarfile.open(tar_path, mode="r|*") as archive:
        for member in archive:
            if not member.isfile():
                continue
            basename = PurePosixPath(member.name).name
            relative_dir = str(PurePosixPath(member.name).parent)
            if basename == "0.jpg" and hash_images:
                handle = archive.extractfile(member)
                if handle is None:
                    continue
                digest = hashlib.sha256(handle.read()).hexdigest()
                image_hashes[digest].append(relative_dir)
                continue
            if basename != "traj_data.pkl":
                continue
            handle = archive.extractfile(member)
            if handle is None:
                continue
            payload = handle.read()
            if len(samples) < print_samples:
                samples.append(
                    {
                        "relative_dir": relative_dir,
                        "structure": _inspect_pickle(payload),
                    }
                )
            data = pickle.loads(payload)
            positions, yaws = parse_position_yaw(data)
            if positions is None or yaws is None or len(positions) < 2:
                continue
            step_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
            source = detect_source_from_id(relative_dir)
            records.append(
                {
                    "relative_dir": relative_dir,
                    "episode_id": PurePosixPath(relative_dir).name,
                    "source": source,
                    "T": int(len(positions)),
                    "median_step_length": (
                        float(np.median(step_lengths)) if step_lengths.size else 0.0
                    ),
                    "route_length": float(step_lengths.sum()),
                }
            )
            if limit and len(records) >= limit:
                break

    duplicate_hashes = {
        digest: dirs
        for digest, dirs in image_hashes.items()
        if len(dirs) > 1
    }
    return {
        "split": split,
        "tar": str(tar_path),
        "record_count": len(records),
        "sources": _source_stats(records),
        "overall": (
            {
                "count": len(records),
                "median_step_length": float(
                    np.median([record["median_step_length"] for record in records])
                ),
                "median_route_length": float(
                    np.median([record["route_length"] for record in records])
                ),
                "median_T": float(np.median([record["T"] for record in records])),
                "p95_T": float(np.percentile([record["T"] for record in records], 95)),
            }
            if records
            else None
        ),
        "samples": samples,
        "duplicate_0jpg": {
            "hashed_images": sum(len(dirs) for dirs in image_hashes.values()),
            "duplicate_hash_count": len(duplicate_hashes),
            "examples": list(duplicate_hashes.items())[:10],
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tar", required=True, type=Path)
    parser.add_argument("--split", default="val_seen")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("worldnav/configs/source_stats.json"),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--hash-images",
        action="store_true",
        dest="hash_images",
        default=True,
    )
    parser.add_argument(
        "--no-hash-images",
        action="store_false",
        dest="hash_images",
        default=True,
    )
    parser.add_argument("--example-zip", type=Path, default=None)
    parser.add_argument("--print-samples", type=int, default=3)
    args = parser.parse_args()

    stats = inspect_tar(
        args.tar,
        args.split,
        limit=args.limit,
        hash_images=args.hash_images,
        print_samples=args.print_samples,
    )
    if args.example_zip is not None:
        stats["example_submission"] = _load_example_zip(args.example_zip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
