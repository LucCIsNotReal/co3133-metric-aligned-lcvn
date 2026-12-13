"""Geometry helpers for LCVN global poses, local poses, and local actions."""

from __future__ import annotations

import math

import numpy as np

DEFAULT_SOURCE_STEP_SCALE: dict[str, float] = {
    "tartan_drive": 0.5226502177188944,
    "recon": 0.257,
    "scand": 0.355,
    "sacson": 0.248,
    "stanford": 0.147,
    "lcvn": 0.236,
}

DATASET_RANGES: dict[str, dict[str, tuple[float, float]]] = {
    "tartan_drive": {"dxy": (-2.05, 2.05), "dyaw": (-0.17, 0.17)},
    "recon": {"dxy": (-2.46, 2.46), "dyaw": (-1.87, 1.87)},
    "scand": {"dxy": (-0.7879, 0.8518), "dyaw": (-0.48, 0.48)},
    "sacson": {"dxy": (-1.35, 1.35), "dyaw": (-2.82, 2.82)},
    "stanford": {"dxy": (-0.18, 0.18), "dyaw": (-0.63, 0.63)},
    "lcvn": {"dxy": (-2.46, 2.46), "dyaw": (-2.82, 2.82)},
}


def detect_source_from_id(episode_or_path: str) -> str:
    """Infer the LCVN source from an episode id or dataset path."""
    path = str(episode_or_path).replace("\\", "/")
    for name in DATASET_RANGES:
        if name != "lcvn" and f"/{name}/" in path:
            return name

    parts = [part for part in path.split("/") if part]
    for candidate in reversed(parts):
        if candidate.lower().endswith((".jpg", ".jpeg", ".png", ".pkl")):
            continue
        if candidate.startswith("jackal_"):
            return "recon"
        if candidate.startswith("random_mdps_"):
            return "scand"
        if candidate.startswith(
            (
                "Jan-", "Feb-", "Mar-", "Apr-", "May-", "Jun-",
                "Jul-", "Aug-", "Sep-", "Oct-", "Nov-", "Dec-",
            )
        ):
            return "sacson"
        if candidate.startswith("no") or candidate.startswith("sim"):
            return "stanford"
    if "val_unseen" in parts:
        return "tartan_drive"
    return "lcvn"


def wrap_angle(angle: float | np.ndarray) -> float | np.ndarray:
    """Wrap angle(s) to [-pi, pi)."""
    array = np.asarray(angle, dtype=float)
    wrapped = np.arctan2(np.sin(array), np.cos(array))
    if np.isscalar(angle):
        return float(wrapped)
    return wrapped


def unwrap_angles(yaws: list[float] | np.ndarray) -> np.ndarray:
    """Return a continuous yaw sequence by accumulating wrapped increments."""
    values = np.asarray(yaws, dtype=float).reshape(-1)
    if values.size == 0:
        return values.copy()
    result = np.empty_like(values)
    result[0] = values[0]
    for index in range(1, values.size):
        result[index] = result[index - 1] + wrap_angle(
            values[index] - values[index - 1]
        )
    return result


def global_to_local_poses(
    positions_xy: np.ndarray,
    yaws: np.ndarray,
    step_scale: float = 1.0,
) -> np.ndarray:
    """Convert global XY/yaw poses into normalized local poses."""
    positions = np.asarray(positions_xy, dtype=float)
    yaw_values = np.asarray(yaws, dtype=float).reshape(-1)
    if positions.ndim != 2 or positions.shape[1] != 2:
        raise ValueError("positions_xy must have shape (T, 2)")
    if positions.shape[0] != yaw_values.size:
        raise ValueError("positions_xy and yaws must have equal length")
    if step_scale <= 0:
        raise ValueError("step_scale must be positive")
    if positions.shape[0] == 0:
        return np.zeros((0, 3), dtype=float)

    psi0 = float(yaw_values[0])
    dx_global = positions[:, 0] - positions[0, 0]
    dy_global = positions[:, 1] - positions[0, 1]
    x_local = (
        math.cos(psi0) * dx_global + math.sin(psi0) * dy_global
    ) / step_scale
    y_local = (
        -math.sin(psi0) * dx_global + math.cos(psi0) * dy_global
    ) / step_scale
    psi = unwrap_angles(yaw_values) - psi0
    result = np.column_stack((x_local, y_local, psi))
    result[0] = (0.0, 0.0, 0.0)
    return result


def local_poses_to_actions(poses_local: np.ndarray) -> list[list[float]]:
    """Convert a local pose sequence into local-frame action deltas."""
    poses = np.asarray(poses_local, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 3:
        raise ValueError("poses_local must have shape (T, 3)")
    if poses.shape[0] < 2:
        return []

    actions: list[list[float]] = []
    for index in range(poses.shape[0] - 1):
        x_t, y_t, psi_t = poses[index]
        delta_x = poses[index + 1, 0] - x_t
        delta_y = poses[index + 1, 1] - y_t
        dx = math.cos(psi_t) * delta_x + math.sin(psi_t) * delta_y
        dy = -math.sin(psi_t) * delta_x + math.cos(psi_t) * delta_y
        dyaw = float(wrap_angle(poses[index + 1, 2] - psi_t))
        actions.append([float(dx), float(dy), float(dyaw)])
    return actions


def scale_normalized_poses(poses_norm: np.ndarray, step_scale: float) -> np.ndarray:
    """Scale normalized local XY coordinates back to metres."""
    poses = np.asarray(poses_norm, dtype=float)
    if poses.ndim != 2 or poses.shape[1] != 3:
        raise ValueError("poses_norm must have shape (T, 3)")
    if step_scale <= 0:
        raise ValueError("step_scale must be positive")
    result = poses.copy()
    result[:, :2] *= float(step_scale)
    return result


def parse_position_yaw(data: dict) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Robustly extract position (T, 2) and yaw (T,) from trajectory data dict."""
    if not isinstance(data, dict):
        return None, None
    pos = data.get("position")
    yaw = data.get("yaw")
    if pos is None or yaw is None:
        return None, None
    try:
        pos_arr = np.asarray(pos, dtype=float)
        if pos_arr.ndim == 1 and pos_arr.size > 0:
            pos_arr = pos_arr.reshape(-1, 2)
        elif pos_arr.ndim > 2:
            pos_arr = pos_arr.reshape(-1, pos_arr.shape[-1])
        if pos_arr.ndim != 2 or pos_arr.shape[1] < 2:
            return None, None

        yaw_arr = np.asarray(yaw)
        if yaw_arr.dtype == object or yaw_arr.ndim > 1:
            yaw_flat = []
            for item in yaw_arr.flat:
                if hasattr(item, "__len__") and not isinstance(item, (str, bytes)):
                    yaw_flat.append(float(np.squeeze(item).flat[0]))
                else:
                    yaw_flat.append(float(item))
            yaw_arr = np.asarray(yaw_flat, dtype=float)
        else:
            yaw_arr = yaw_arr.astype(float).reshape(-1)

        count = min(len(pos_arr), yaw_arr.size)
        if count < 1:
            return None, None
        return pos_arr[:count, :2], yaw_arr[:count]
    except Exception:
        return None, None
