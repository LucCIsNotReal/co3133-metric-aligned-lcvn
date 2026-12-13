"""Stream-extract LCVN tar episodes and build normalized JSONL manifests."""

from __future__ import annotations

import argparse
import io
import json
import pickle
import sys
import tarfile
from collections import defaultdict
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from worldnav.data.geometry import (
    DEFAULT_SOURCE_STEP_SCALE,
    detect_source_from_id,
    global_to_local_poses,
    local_poses_to_actions,
    parse_position_yaw,
    scale_normalized_poses,
)


def _safe_relative_dir(name: str) -> Path:
    parts = [
        part
        for part in PurePosixPath(name).parent.parts
        if part not in ("", ".", "..")
    ]
    return Path(*parts) if parts else Path(".")


_STYLE_BY_SUFFIX: dict[str, str] = {
    "0": "concise",
    "1": "intricate",
    "2": "landmark_grounded",
}


def _extract_instructions(
    data: dict, episode_id: str = ""
) -> list[tuple[str, str]]:
    inferred_style = "default"
    if "_" in episode_id:
        suffix = episode_id.rsplit("_", 1)[-1]
        inferred_style = _STYLE_BY_SUFFIX.get(suffix, "default")

    raw = data.get("instruction")
    if raw is None:
        raw = data.get("instruction_str")
    if raw is None:
        raw = data.get("instructions")
    if raw is None:
        return [(inferred_style, "")]

    if isinstance(raw, str):
        return [(inferred_style, raw)]
    if isinstance(raw, dict):
        if "text" in raw:
            return [(str(raw.get("style", inferred_style)), str(raw["text"]))]
        return [(str(style), str(text)) for style, text in raw.items()]
    if isinstance(raw, (list, tuple)):
        output: list[tuple[str, str]] = []
        for index, item in enumerate(raw):
            if isinstance(item, dict):
                text = item.get("text", item.get("instruction", ""))
                style = item.get("style", f"style_{index}")
                output.append((str(style), str(text)))
            else:
                output.append((f"style_{index}", str(item)))
        return output or [(inferred_style, "")]
    return [(inferred_style, str(raw))]


def _load_source_stats(path: Path | None) -> dict:
    if path is None or not path.exists():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("sources", payload)


def _step_scale_for(source: str, source_stats: dict) -> float:
    entry = source_stats.get(source, {})
    value = entry.get("median_step_length") if isinstance(entry, dict) else None
    if value is None or value <= 0:
        return DEFAULT_SOURCE_STEP_SCALE.get(source, DEFAULT_SOURCE_STEP_SCALE["lcvn"])
    return float(value)


def _build_rows(
    data: dict,
    relative_dir: Path,
    split: str,
    source_stats: dict,
    image_path: Path | None,
    traj_path: Path | None,
    future_image_paths: list[Path] | None = None,
    future_step_indices: list[int] | None = None,
) -> list[dict]:
    positions, yaws = parse_position_yaw(data)
    if positions is None or yaws is None or len(positions) < 2:
        raise ValueError("invalid position/yaw")

    source = detect_source_from_id(relative_dir.as_posix())
    step_scale = _step_scale_for(source, source_stats)
    poses_norm = global_to_local_poses(positions, yaws, step_scale)
    poses_metres = scale_normalized_poses(poses_norm, step_scale)
    actions = local_poses_to_actions(poses_metres)
    step_lengths = np.linalg.norm(np.diff(positions, axis=0), axis=1)
    route_length = float(step_lengths.sum())
    episode_id = relative_dir.name or relative_dir.as_posix().replace("/", "_")
    base = {
        "split": split,
        "episode_id": episode_id,
        "relative_dir": relative_dir.as_posix(),
        "source": source,
        "step_scale": step_scale,
        "image_path": str(image_path) if image_path is not None else None,
        "traj_path": str(traj_path) if traj_path is not None else None,
        "T": int(poses_norm.shape[0]),
        "route_length": route_length,
        "start_pose": [
            float(positions[0, 0]),
            float(positions[0, 1]),
            float(yaws[0]),
        ],
        "poses_norm": poses_norm.tolist(),
        "actions": actions,
        "future_image_paths": [str(path) for path in (future_image_paths or [])],
        "future_step_indices": list(future_step_indices or []),
    }
    rows = []
    for style, instruction in _extract_instructions(data, episode_id):
        row = dict(base)
        row["style"] = style
        row["instruction"] = instruction
        rows.append(row)
    return rows


def _select_future_frame_numbers(
    available_frame_numbers: list[int],
    num_future_frames: int,
) -> list[int]:
    """Pick future frame numbers at 25/50/75/100% of the available frame sequence.

    If fewer than num_future_frames frames are available, repeat the last frame.
    """
    if num_future_frames <= 0:
        return []
    if not available_frame_numbers:
        return []
    frames = sorted(int(x) for x in available_frame_numbers)
    if len(frames) == 1:
        return [frames[0]] * num_future_frames

    fractions = [0.25, 0.5, 0.75, 1.0]
    if num_future_frames != 4:
        fractions = [(i + 1) / num_future_frames for i in range(num_future_frames)]

    max_pos = len(frames) - 1
    selected: list[int] = []
    for frac in fractions:
        pos = int(round(frac * max_pos))
        pos = min(max(pos, 0), max_pos)
        selected.append(frames[pos])

    # If trajectory shorter than num_future_frames, ensure we still return
    # num_future_frames by repeating the last selected frame.
    if len(frames) < num_future_frames:
        last = selected[-1] if selected else frames[-1]
        while len(selected) < num_future_frames:
            selected.append(last)
    return selected[:num_future_frames]


def _resize_and_save_future_frame(
    payload: bytes,
    destination: Path,
    image_size: int,
    jpeg_quality: int = 85,
) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(payload)) as handle:
        image = handle.convert("RGB")
        if image_size and image.size != (image_size, image_size):
            image = image.resize((image_size, image_size), Image.BICUBIC)
        image.save(destination, format="JPEG", quality=jpeg_quality)


def _finalize_future_frames(
    record: dict,
    relative_dir: Path,
    output_root: Path,
    num_future_frames: int,
    future_image_size: int,
) -> tuple[list[Path], list[int]]:
    """Write selected future frames and return (paths, step_indices)."""
    if num_future_frames <= 0:
        record.pop("future_frames", None)
        return [], []
    data = record.get("data")
    if data is None:
        record.pop("future_frames", None)
        return [], []
    try:
        positions, yaws = parse_position_yaw(data)
    except Exception:
        positions, yaws = None, None
    total_steps = len(positions) if positions is not None and yaws is not None else 0
    if total_steps <= 0:
        record.pop("future_frames", None)
        return [], []

    frame_payloads: dict[int, bytes] = record.get("future_frames", {})
    if not frame_payloads:
        record.pop("future_frames", None)
        return [], []

    available = sorted(frame_payloads)
    if not available:
        record.pop("future_frames", None)
        return [], []
    # Select by position in available frame sequence (25/50/75/100%).
    selected_frame_numbers = _select_future_frame_numbers(
        available, num_future_frames
    )
    if not selected_frame_numbers:
        record.pop("future_frames", None)
        return [], []
    last = selected_frame_numbers[-1]

    out_paths: list[Path] = []
    out_steps: list[int] = []
    for out_index, frame_number in enumerate(selected_frame_numbers):
        payload = frame_payloads.get(frame_number)
        if payload is None:
            payload = frame_payloads.get(last)
            frame_number = last
        if payload is None:
            # Fallback: should not happen, but keep manifest shape stable.
            continue
        destination = output_root / relative_dir / f"future_{out_index}.jpg"
        _resize_and_save_future_frame(payload, destination, future_image_size)
        out_paths.append(destination)
        # Step index aligned to pose/query space; clamp to [0 .. max_poses-1].
        # Default query horizon is 32 tokens (max_poses=32).
        max_query_index = 31
        step_idx = min(max(frame_number - 1, 0), max(0, total_steps - 1), max_query_index)
        out_steps.append(int(step_idx))

    # Ensure exact length by repeating last.
    while len(out_paths) < num_future_frames and out_paths:
        out_paths.append(out_paths[-1])
        out_steps.append(out_steps[-1])
    record.pop("future_frames", None)
    return out_paths[:num_future_frames], out_steps[:num_future_frames]


def prepare_tar(
    tar_path: Path,
    split: str,
    output_root: Path,
    manifest_path: Path,
    source_stats: dict,
    limit: int = 0,
    extract_images: bool = True,
    extract_future_frames: bool = False,
    num_future_frames: int = 4,
    future_image_size: int = 168,
) -> dict:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(parents=True, exist_ok=True)
    pending: dict[str, dict] = {}
    counts = defaultdict(int)
    written = 0
    episodes = 0
    seen_sources = defaultdict(int)

    def process(relative_dir: Path) -> None:
        nonlocal written, episodes
        key = relative_dir.as_posix()
        record = pending.get(key)
        if record is None or record.get("traj_path") is None:
            return
        data = record.get("data")
        if data is None:
            return
        future_paths: list[Path] = []
        future_steps: list[int] = []
        if extract_images and extract_future_frames:
            future_paths, future_steps = _finalize_future_frames(
                record,
                relative_dir,
                output_root,
                num_future_frames=num_future_frames,
                future_image_size=future_image_size,
            )
        else:
            record.pop("future_frames", None)
        try:
            rows = _build_rows(
                data,
                relative_dir,
                split,
                source_stats,
                record.get("image_path"),
                record.get("traj_path"),
                future_image_paths=future_paths,
                future_step_indices=future_steps,
            )
        except Exception as exc:
            counts[f"skipped:{type(exc).__name__}"] += 1
            pending.pop(key, None)
            return
        for row in rows:
            manifest_handle.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )
            written += 1
            seen_sources[row["source"]] += 1
        episodes += 1
        pending.pop(key, None)

    def _is_frame_jpg(name: str) -> tuple[bool, int | None]:
        if not name.lower().endswith(".jpg"):
            return False, None
        stem = Path(name).stem
        if not stem.isdigit():
            return False, None
        return True, int(stem)

    with tarfile.open(tar_path, mode="r|*") as archive, manifest_path.open(
        "w", encoding="utf-8"
    ) as manifest_handle:
        for member in archive:
            if not member.isfile():
                continue
            basename = PurePosixPath(member.name).name
            is_frame, frame_number = _is_frame_jpg(basename)
            is_main_frame = basename in ("0.jpg", "0000.jpg")
            is_future_candidate = (
                extract_images
                and extract_future_frames
                and is_frame
                and frame_number is not None
                and frame_number >= 1
            )
            if basename != "traj_data.pkl" and not is_main_frame and not is_future_candidate:
                continue
            relative_dir = _safe_relative_dir(member.name)
            key = relative_dir.as_posix()
            record = pending.setdefault(key, {})
            handle = archive.extractfile(member)
            if handle is None:
                continue
            payload = handle.read()
            if is_main_frame:
                if extract_images:
                    image_path = output_root / relative_dir / "0.jpg"
                    image_path.parent.mkdir(parents=True, exist_ok=True)
                    image_path.write_bytes(payload)
                    record["image_path"] = image_path
                else:
                    record["image_path"] = None
                # When future-frame extraction is enabled we must defer processing
                # until the tar stream ends so we can see 1.jpg..N.jpg that may
                # appear after 0.jpg/traj_data.pkl.
                if "traj_path" in record and not (
                    extract_images and extract_future_frames
                ):
                    process(relative_dir)
            elif basename == "traj_data.pkl":
                traj_path = output_root / relative_dir / "traj_data.pkl"
                traj_path.parent.mkdir(parents=True, exist_ok=True)
                traj_path.write_bytes(payload)
                record["traj_path"] = traj_path
                record["data"] = pickle.loads(payload)
                if "image_path" in record and not (
                    extract_images and extract_future_frames
                ):
                    process(relative_dir)
            elif is_future_candidate and frame_number is not None:
                # Buffer future frames; finalized when the episode is processed.
                future_frames = record.setdefault("future_frames", {})
                # Keep first-seen payload for a frame number.
                future_frames.setdefault(int(frame_number), payload)
            if limit and episodes >= limit and not (extract_images and extract_future_frames):
                break

        if not (limit and episodes >= limit):
            for relative_dir in list(pending):
                process(Path(relative_dir))

    return {
        "split": split,
        "tar": str(tar_path),
        "manifest": str(manifest_path),
        "output_root": str(output_root),
        "episodes": episodes,
        "rows": written,
        "sources": dict(seen_sources),
        "counts": dict(counts),
        "future_frames": {
            "enabled": bool(extract_images and extract_future_frames),
            "num_future_frames": int(num_future_frames),
            "future_image_size": int(future_image_size),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tar", required=True, type=Path)
    parser.add_argument("--split", default="val_seen")
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("worldnav/data/extracted"),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--source-stats",
        type=Path,
        default=Path("worldnav/configs/source_stats.json"),
    )
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--extract-future-frames", action="store_true")
    parser.add_argument("--num-future-frames", type=int, default=4)
    parser.add_argument("--future-image-size", type=int, default=168)
    args = parser.parse_args()

    manifest_path = args.manifest or (
        Path("worldnav/data/manifests") / f"{args.split}.jsonl"
    )
    source_stats = _load_source_stats(args.source_stats)
    summary = prepare_tar(
        args.tar,
        args.split,
        args.output_root,
        manifest_path,
        source_stats,
        limit=args.limit,
        extract_images=not args.no_images,
        extract_future_frames=args.extract_future_frames,
        num_future_frames=args.num_future_frames,
        future_image_size=args.future_image_size,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
