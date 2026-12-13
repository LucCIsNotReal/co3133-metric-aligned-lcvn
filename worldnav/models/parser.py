"""Format and parse Head A trajectory strings."""

from __future__ import annotations

import re

import numpy as np

_SOURCE_RE = re.compile(r"<src>\s*([^<]*?)\s*</src>", re.IGNORECASE)
_T_RE = re.compile(r"<T>\s*(\d+)\s*</T>", re.IGNORECASE)
_POSE_RE = re.compile(
    r"<p>\s*"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s+"
    r"([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*"
    r"</p>",
    re.IGNORECASE,
)


def format_target_string(
    poses_norm: np.ndarray,
    source: str = "lcvn",
    decimals: int = 2,
) -> str:
    """Serialize normalized local poses into the official target format."""
    poses = np.asarray(poses_norm, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 3:
        raise ValueError("poses_norm must have shape (T, 3)")
    if poses.shape[0] == 0:
        raise ValueError("poses_norm must contain at least the origin row")
    source_name = str(source).strip() if source is not None else "lcvn"
    if not source_name:
        source_name = "lcvn"
    lines = [
        f"<src>{source_name}</src>",
        f"<T>{poses.shape[0]}</T>",
    ]
    for row in poses[1:]:
        lines.append(
            f"<p>{row[0]:.{decimals}f} {row[1]:.{decimals}f} "
            f"{row[2]:.{decimals}f}</p>"
        )
    return "\n".join(lines)


def parse_prediction_string(
    text: str,
    default_source: str = "lcvn",
    max_poses: int = 64,
) -> dict:
    """Parse a possibly truncated Head A string into normalized local poses."""
    raw_text = "" if text is None else str(text)
    source_match = _SOURCE_RE.search(raw_text)
    if source_match and source_match.group(1).strip():
        source = source_match.group(1).strip()
    else:
        source = default_source

    matches = _POSE_RE.findall(raw_text)
    if max_poses is not None and max_poses > 0:
        matches = matches[:max_poses]
    poses = [[float(value) for value in match] for match in matches]
    pose_array = np.asarray(poses, dtype=float).reshape(-1, 3)
    poses_norm = np.vstack((np.zeros((1, 3), dtype=float), pose_array))

    declared_match = _T_RE.search(raw_text)
    if declared_match:
        declared_t = int(declared_match.group(1))
    else:
        declared_t = len(poses) + 1

    return {
        "valid": bool(poses),
        "source": source,
        "declared_T": declared_t,
        "poses_norm": poses_norm,
    }
