"""Stream representative LCVN RGB frames and verify qualitative episodes for the paper."""

from __future__ import annotations

import argparse
import io
import json
import math
import pathlib
import pickle
import sys
import tarfile
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import requests
from huggingface_hub import hf_hub_url
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from worldnav.data.geometry import (  # noqa: E402
    DEFAULT_SOURCE_STEP_SCALE,
    detect_source_from_id,
    global_to_local_poses,
    parse_position_yaw,
)

DATASET_REPO = "fly1113/LCVN"
METADATA_TAIL_OFFSET = 93632512
PROBE_BYTES = 1024 * 1024  # 1 MiB covers multiple headers even for 260 KB frames
MAX_IMAGE_WIDTH = 512

QUALITATIVE_TARGETS: list[dict[str, Any]] = [
    {
        "key": "tartan_drive",
        "filename": "qual_tartan_drive.jpg",
        "split": "val_unseen",
        "metadata_file": "validation_unseen.pt",
        "tar_name": "val_unseen.tar",
        "instruction_prefix": "Drive straight across the gravel lot, then turn rig",
        "num_frames": 20,
        "expected_end_neg_yx": (7.14, 2.80),
        "paper_err_m": 1.87,
        "label": "(a) Success: tartan_drive (unseen)",
    },
    {
        "key": "scand",
        "filename": "qual_scand.jpg",
        "split": "val_seen",
        "metadata_file": "validation_seen.pt",
        "tar_name": "val_seen.tar",
        "instruction_prefix": "Walk straight ahead under the overpass and stop nea",
        "num_frames": 12,
        "expected_end_neg_yx": (-0.32, 4.06),
        "paper_err_m": 0.47,
        "label": "(b) Success: scand (outdoor)",
    },
    {
        "key": "sacson",
        "filename": "qual_sacson.jpg",
        "split": "val_seen",
        "metadata_file": "validation_seen.pt",
        "tar_name": "val_seen.tar",
        "instruction_prefix": "Walk straight ahead, then turn left and stop near t",
        "num_frames": 19,
        "expected_end_neg_yx": (-4.86, 2.70),
        "paper_err_m": 3.93,
        "label": "(c) Failure: sacson (blind turn)",
    },
    {
        "key": "stanford",
        "filename": "qual_stanford.jpg",
        "split": "val_seen",
        "metadata_file": "validation_seen.pt",
        "tar_name": "val_seen.tar",
        "instruction_prefix": "Walk straight down the hallway and stop near the pe",
        "num_frames": 19,
        "expected_end_neg_yx": (-1.21, 1.48),
        "paper_err_m": 1.31,
        "label": "(d) Failure: stanford (dense steps)",
    },
]

OVERVIEW_SOURCES: list[dict[str, str]] = [
    {"source": "tartan_drive", "filename": "source_tartan_drive.jpg", "split": "val_unseen", "metadata_file": "validation_unseen.pt", "tar_name": "val_unseen.tar"},
    {"source": "scand", "filename": "source_scand.jpg", "split": "val_seen", "metadata_file": "validation_seen.pt", "tar_name": "val_seen.tar"},
    {"source": "recon", "filename": "source_recon.jpg", "split": "val_seen", "metadata_file": "validation_seen.pt", "tar_name": "val_seen.tar"},
    {"source": "sacson", "filename": "source_sacson.jpg", "split": "val_seen", "metadata_file": "validation_seen.pt", "tar_name": "val_seen.tar"},
    {"source": "stanford", "filename": "source_stanford.jpg", "split": "val_seen", "metadata_file": "validation_seen.pt", "tar_name": "val_seen.tar"},
]


def _resolve_hf_url(session: requests.Session, filename: str) -> tuple[str, int]:
    hub_url = hf_hub_url(DATASET_REPO, filename, repo_type="dataset")
    resp = session.head(hub_url, allow_redirects=True, timeout=30)
    resp.raise_for_status()
    return resp.url, int(resp.headers["Content-Length"])


def _fetch_range(session: requests.Session, url: str, start: int, end_inclusive: int) -> bytes:
    resp = session.get(url, headers={"Range": f"bytes={start}-{end_inclusive}"}, timeout=60)
    if resp.status_code not in (200, 206):
        resp.raise_for_status()
    return resp.content


def _is_valid_tar_header(block: bytes) -> bool:
    if len(block) < 512:
        return False
    if block[257:262] != b"ustar":
        return False
    chksum_raw = block[148:156].split(b"\x00", 1)[0].decode("ascii", "ignore").strip()
    if not chksum_raw:
        return False
    try:
        expected = int(chksum_raw, 8)
    except ValueError:
        return False
    unsigned_sum = sum(block[:148]) + 8 * 32 + sum(block[156:512])
    return unsigned_sum == expected


def _scan_regular_headers(buf: bytes, base_offset: int) -> list[tuple[int, str]]:
    """Return (absolute_header_offset, member_name) for valid non-PAX tar headers."""
    found: list[tuple[int, str]] = []
    limit = len(buf) - 512
    for rel in range(0, limit + 1, 512):
        block = buf[rel : rel + 512]
        if not _is_valid_tar_header(block):
            continue
        typeflag = chr(block[156])
        if typeflag in ("x", "g", "L", "K"):
            continue
        name = block[0:100].split(b"\x00", 1)[0].decode("utf-8", "ignore")
        if name.startswith("./"):
            name = name[2:]
        if not name:
            continue
        found.append((base_offset + rel, name))
    return found


class _HttpRangeStream(io.RawIOBase):
    """Buffered forward reader over a remote tar starting at a byte offset."""

    def __init__(
        self,
        session: requests.Session,
        url: str,
        file_size: int,
        start_offset: int,
        chunk_size: int = 1024 * 1024,
    ) -> None:
        self._session = session
        self._url = url
        self._file_size = file_size
        self._pos = start_offset
        self._chunk_size = chunk_size
        self._buf = b""
        self._buf_idx = 0

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        if not self._buf or self._buf_idx >= len(self._buf):
            if self._pos >= self._file_size:
                return 0
            end = min(self._file_size - 1, self._pos + self._chunk_size - 1)
            self._buf = _fetch_range(self._session, self._url, self._pos, end)
            self._pos += len(self._buf)
            self._buf_idx = 0
            if not self._buf:
                return 0
        n = min(len(b), len(self._buf) - self._buf_idx)
        b[:n] = self._buf[self._buf_idx : self._buf_idx + n]
        self._buf_idx += n
        return n


def _locate_start_offset(
    session: requests.Session,
    url: str,
    file_size: int,
    target_dir: str,
) -> int:
    """Binary search sorted tar entries for a header just before or inside target_dir."""
    target_prefix = f"{target_dir}/"
    lo = 0
    hi = file_size
    best_before = 0

    for _ in range(28):
        if hi - lo <= 2 * PROBE_BYTES:
            break
        mid = (((lo + hi) // 2) // 512) * 512
        end = min(file_size - 1, mid + PROBE_BYTES - 1)
        chunk = _fetch_range(session, url, mid, end)
        headers = _scan_regular_headers(chunk, mid)
        if not headers:
            # Landed inside a large payload or trailer; step left.
            hi = mid
            continue

        # Check if any header belongs to target_dir
        for off, name in headers:
            if name.startswith(target_prefix):
                # Walk slightly earlier from lo/mid-1MB so we don't miss 0.jpg
                return max(best_before, mid - 2 * PROBE_BYTES)

        first_off, first_name = headers[0]
        last_off, last_name = headers[-1]
        if first_name >= target_prefix:
            hi = mid
        elif last_name < target_prefix:
            best_before = max(best_before, last_off)
            lo = mid + PROBE_BYTES
        else:
            # Target lies between headers in this chunk
            for off, name in headers:
                if name < target_prefix:
                    best_before = max(best_before, off)
            return best_before

    return best_before


def extract_episode_files(
    session: requests.Session,
    url: str,
    file_size: int,
    target_dir: str,
    wanted_basenames: set[str],
) -> dict[str, bytes]:
    """Stream tar from binary-searched offset until wanted episode files are collected."""
    target_prefix = f"{target_dir}/"
    start_off = _locate_start_offset(session, url, file_size, target_dir)
    # Re-align start_off onto an exact valid regular header if > 0
    if start_off > 0:
        probe_end = min(file_size - 1, start_off + PROBE_BYTES - 1)
        probe = _fetch_range(session, url, start_off, probe_end)
        headers = _scan_regular_headers(probe, start_off)
        chosen = start_off
        for off, name in headers:
            if name < target_prefix:
                chosen = off
            else:
                break
        start_off = chosen

    results: dict[str, bytes] = {}
    stream = _HttpRangeStream(session, url, file_size, start_off, chunk_size=1024 * 1024)
    with tarfile.open(fileobj=stream, mode="r|*") as tf:
        for member in tf:
            name = member.name[2:] if member.name.startswith("./") else member.name
            if not member.isfile():
                continue
            if name.startswith(target_prefix):
                base = PurePosixPath(name).name
                if base in wanted_basenames:
                    fobj = tf.extractfile(member)
                    if fobj is not None:
                        results[base] = fobj.read()
                    if len(results) == len(wanted_basenames):
                        break
            elif name > target_prefix and results:
                break
            elif name > f"{target_dir}~" and not results:
                break
    return results


def load_validation_metadata(session: requests.Session) -> dict[str, dict[str, Any]]:
    url, size = _resolve_hf_url(session, "metadata.tar")
    raw = _fetch_range(session, url, METADATA_TAIL_OFFSET, size - 1)
    loaded: dict[str, dict[str, Any]] = {}
    orig_posix = pathlib.PosixPath
    try:
        pathlib.PosixPath = pathlib.PurePosixPath  # type: ignore[misc]
        for rel in range(0, len(raw) - 512, 512):
            block = raw[rel : rel + 512]
            if not _is_valid_tar_header(block):
                continue
            typeflag = chr(block[156])
            if typeflag in ("x", "g"):
                continue
            name = block[0:100].split(b"\x00", 1)[0].decode("utf-8", "ignore")
            sz_str = block[124:136].split(b"\x00", 1)[0].decode("ascii", "ignore").strip()
            if name.endswith(".pt") and sz_str:
                sz = int(sz_str, 8)
                payload = raw[rel + 512 : rel + 512 + sz]
                loaded[name] = torch_load_bytes(payload)
    finally:
        pathlib.PosixPath = orig_posix  # type: ignore[misc]
    return loaded


def torch_load_bytes(payload: bytes) -> dict[str, Any]:
    import torch

    return torch.load(io.BytesIO(payload), map_location="cpu", weights_only=False)


def _normalize_episode_tar_dir(video_path_str: str) -> str:
    """Convert '../data/lcvn/val_seen/foo' -> 'val_seen/foo'."""
    parts = PurePosixPath(video_path_str.replace("\\", "/")).parts
    for split in ("val_seen", "val_unseen", "train", "test"):
        if split in parts:
            idx = parts.index(split)
            return "/".join(parts[idx:])
    return "/".join(parts[-2:])


def _save_clean_jpeg(payload: bytes, out_path: Path, max_width: int = MAX_IMAGE_WIDTH) -> tuple[int, int]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(io.BytesIO(payload)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        if w > max_width:
            new_h = max(1, int(round(h * (max_width / w))))
            rgb = rgb.resize((max_width, new_h), Image.BICUBIC)
            w, h = rgb.size
        rgb.save(out_path, format="JPEG", quality=90)
        return w, h


def _verify_gt_endpoint(pkl_bytes: bytes, expected_neg_yx: tuple[float, float]) -> tuple[list[float], float]:
    data = pickle.loads(pkl_bytes)
    positions, yaws = parse_position_yaw(data)
    if positions is None or yaws is None:
        raise ValueError("Invalid position/yaw in traj_data.pkl")
    poses = global_to_local_poses(positions, yaws, step_scale=1.0)
    neg_y = float(-poses[-1, 1])
    fwd_x = float(poses[-1, 0])
    err = math.hypot(neg_y - expected_neg_yx[0], fwd_x - expected_neg_yx[1])
    return [round(neg_y, 4), round(fwd_x, 4)], round(err, 5)


def _find_style_siblings(meta: dict[str, Any], tar_dir: str) -> dict[str, str]:
    """Find concise/intricate/landmark instructions for the episode group ending in _0/_1/_2."""
    stem = tar_dir.rsplit("_", 1)[0] if tar_dir.rsplit("_", 1)[-1] in ("0", "1", "2") else tar_dir
    style_map = {"0": "concise", "1": "intricate", "2": "landmark_grounded"}
    out: dict[str, str] = {}
    for vp, instr in zip(meta["video_path"], meta["instruction"]):
        norm = _normalize_episode_tar_dir(str(vp))
        suffix = norm.rsplit("_", 1)[-1]
        if norm.rsplit("_", 1)[0] == stem and suffix in style_map:
            out[style_map[suffix]] = str(instr).strip()
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "paper" / "figures",
    )
    parser.add_argument(
        "--overview-index",
        type=int,
        default=0,
        help="Default candidate index per source for overview images.",
    )
    parser.add_argument(
        "--source-indices",
        type=str,
        default="",
        help="Optional comma-separated overrides, e.g. sacson=2,stanford=1",
    )
    args = parser.parse_args()

    per_source_idx: dict[str, int] = {}
    if args.source_indices.strip():
        for item in args.source_indices.split(","):
            k, v = item.split("=", 1)
            per_source_idx[k.strip()] = int(v.strip())

    session = requests.Session()
    session.headers.update({"User-Agent": "co3133-paper-figure-fetcher/1.0"})

    print("[1/4] Downloading validation metadata from metadata.tar...", flush=True)
    metadata = load_validation_metadata(session)
    print(
        f"  Loaded validation_seen.pt ({len(metadata['validation_seen.pt']['video_path'])} rows) "
        f"and validation_unseen.pt ({len(metadata['validation_unseen.pt']['video_path'])} rows).",
        flush=True,
    )

    print("[2/4] Resolving HuggingFace archive URLs...", flush=True)
    tar_urls = {
        "val_seen.tar": _resolve_hf_url(session, "val_seen.tar"),
        "val_unseen.tar": _resolve_hf_url(session, "val_unseen.tar"),
    }

    manifest: dict[str, Any] = {"qualitative": [], "overview": []}
    used_stems: set[str] = set()

    print("[3/4] Fetching and mathematically verifying 4 Fig. 3 episodes...", flush=True)
    for spec in QUALITATIVE_TARGETS:
        meta = metadata[spec["metadata_file"]]
        tar_url, tar_size = tar_urls[spec["tar_name"]]
        img_name = "0000.jpg" if spec["split"] == "val_unseen" else "0.jpg"
        prefix = spec["instruction_prefix"]
        target_nf = int(spec["num_frames"])

        candidates: list[tuple[str, str]] = []
        for vp, nf, instr in zip(meta["video_path"], meta["num_frames"], meta["instruction"]):
            if int(nf) == target_nf and str(instr).startswith(prefix):
                candidates.append((_normalize_episode_tar_dir(str(vp)), str(instr).strip()))
        if not candidates:
            raise RuntimeError(f"No metadata candidates for qualitative target {spec['key']}")

        matched = None
        for tar_dir, instr in candidates:
            files = extract_episode_files(
                session, tar_url, tar_size, tar_dir, {img_name, "traj_data.pkl"}
            )
            if img_name not in files or "traj_data.pkl" not in files:
                continue
            gt_end, err = _verify_gt_endpoint(files["traj_data.pkl"], spec["expected_end_neg_yx"])
            if err < 0.05:
                matched = (tar_dir, instr, files[img_name], gt_end, err)
                break

        if matched is None:
            raise RuntimeError(f"Failed endpoint verification (<0.05m) for {spec['key']}")

        tar_dir, instr, img_bytes, gt_end, err = matched
        out_path = args.out_dir / spec["filename"]
        w, h = _save_clean_jpeg(img_bytes, out_path)
        stem = tar_dir.rsplit("_", 1)[0]
        used_stems.add(stem)

        entry = {
            "key": spec["key"],
            "filename": spec["filename"],
            "split": spec["split"],
            "tar_dir": tar_dir,
            "episode_id": tar_dir.split("/", 1)[-1],
            "num_frames": target_nf,
            "instruction": instr,
            "expected_end_neg_yx": list(spec["expected_end_neg_yx"]),
            "verified_gt_end_neg_yx": gt_end,
            "endpoint_diff_m": err,
            "paper_err_m": spec["paper_err_m"],
            "image_size": [w, h],
        }
        manifest["qualitative"].append(entry)
        print(
            f"  [OK] {spec['filename']}: {tar_dir} | GT={gt_end} (diff={err:.4f}m) | {w}x{h}",
            flush=True,
        )

    print("[4/4] Fetching 5 distinct Dataset Overview episodes across all sources...", flush=True)
    for spec in OVERVIEW_SOURCES:
        src = spec["source"]
        meta = metadata[spec["metadata_file"]]
        tar_url, tar_size = tar_urls[spec["tar_name"]]
        img_name = "0000.jpg" if spec["split"] == "val_unseen" else "0.jpg"

        # Group by physical scene stem so we prefer trajectories with all 3 instruction styles
        grouped: dict[str, dict[str, Any]] = {}
        for vp, nf, instr in zip(meta["video_path"], meta["num_frames"], meta["instruction"]):
            tar_dir = _normalize_episode_tar_dir(str(vp))
            ep_id = tar_dir.split("/", 1)[-1]
            if detect_source_from_id(tar_dir) != src:
                continue
            stem = tar_dir.rsplit("_", 1)[0]
            if stem in used_stems:
                continue
            suffix = tar_dir.rsplit("_", 1)[-1]
            grp = grouped.setdefault(
                stem,
                {"tar_dirs": {}, "num_frames": int(nf), "styles": {}},
            )
            grp["tar_dirs"][suffix] = tar_dir
            style_map = {"0": "concise", "1": "intricate", "2": "landmark_grounded"}
            if suffix in style_map:
                grp["styles"][style_map[suffix]] = str(instr).strip()

        clean_stems = [
            stem
            for stem, info in grouped.items()
            if len(info["styles"]) == 3 and 8 <= info["num_frames"] <= 24 and "0" in info["tar_dirs"]
        ]
        if not clean_stems:
            clean_stems = [stem for stem, info in grouped.items() if "0" in info["tar_dirs"]]
        clean_stems.sort()

        pick_idx = per_source_idx.get(src, args.overview_index)
        # Spread picks cleanly if default 0 lands very early; pick evenly across valid pool
        if src not in per_source_idx and args.overview_index == 0 and len(clean_stems) > 10:
            pick_idx = len(clean_stems) // 5

        chosen_stem = clean_stems[pick_idx % len(clean_stems)]
        info = grouped[chosen_stem]
        tar_dir = info["tar_dirs"]["0"]
        files = extract_episode_files(session, tar_url, tar_size, tar_dir, {img_name})
        if img_name not in files:
            raise RuntimeError(f"Failed to stream {img_name} for {tar_dir}")

        out_path = args.out_dir / spec["filename"]
        w, h = _save_clean_jpeg(files[img_name], out_path)
        entry = {
            "source": src,
            "filename": spec["filename"],
            "split": spec["split"],
            "tar_dir": tar_dir,
            "episode_id": tar_dir.split("/", 1)[-1],
            "num_frames": info["num_frames"],
            "step_scale_m": round(DEFAULT_SOURCE_STEP_SCALE[src], 3),
            "instructions": info["styles"],
            "image_size": [w, h],
            "pick_index": pick_idx % len(clean_stems),
            "pool_size": len(clean_stems),
        }
        manifest["overview"].append(entry)
        print(
            f"  [OK] {spec['filename']}: {tar_dir} (idx={entry['pick_index']}/{len(clean_stems)}) | {w}x{h}",
            flush=True,
        )

    manifest_path = args.out_dir / "lcvn_samples_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved manifest to {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
