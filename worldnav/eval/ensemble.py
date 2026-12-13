"""Pose-space ensembling across episodes that share the same first image."""

from __future__ import annotations

import re

import numpy as np

from worldnav.data.geometry import unwrap_angles, wrap_angle

_CLUE_RE = re.compile(
    r"\b(?:\d+|left|right|turn|around|past|until|forward|backward|ahead|"
    r"proceed|start)\b",
    re.IGNORECASE,
)


def instruction_detail_weights(instructions: list[str]) -> list[float]:
    """Return per-instruction detail weights for pose pooling.

    Longer instructions with more numbers, direction words, and procedural
    markers receive more weight. Weights are normalized to sum to one.
    """
    if not instructions:
        return []
    if len(instructions) == 1:
        return [1.0]

    scores = []
    for instruction in instructions:
        words = len(str(instruction).split())
        clues = len(_CLUE_RE.findall(str(instruction)))
        scores.append(max(1.0, words + 5 * clues) ** 0.7)
    total = float(sum(scores))
    return [score / total for score in scores]


def adaptive_alpha_from_weight(weight: float) -> float:
    """Map a detail weight to a pooling alpha in ``[0.35, 0.75]``.

    Concise instructions keep more of their own trajectory (high alpha), while
    detailed instructions lean on the group consensus (low alpha).
    """
    return min(0.75, max(0.35, 0.95 - 1.2 * float(weight)))


def pool_group_poses(
    poses_list: list[np.ndarray],
    alpha: float = 0.5,
    weights: list[float] | None = None,
    adaptive_alphas: list[float] | None = None,
) -> list[np.ndarray]:
    """Blend each episode's normalized poses with the group's mean pose.

    ``poses_list`` holds ``(T_i, 3)`` arrays (origin row included). Each output
    keeps its own length; step ``t`` becomes
    ``(1 - alpha_i) * own[t] + alpha_i * weighted_mean_t`` where the mean runs
    over the members that actually have a step ``t``. ``adaptive_alphas``
    overrides the scalar ``alpha`` per member. ``alpha = 0`` is a no-op.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    arrays = [np.asarray(p, dtype=float) for p in poses_list]
    if not arrays:
        return []
    for array in arrays:
        if array.ndim != 2 or array.shape[1] != 3:
            raise ValueError("each poses array must have shape (T, 3)")
    if weights is None:
        weights = [1.0] * len(arrays)
    if len(weights) != len(arrays):
        raise ValueError("weights must match poses_list")
    weight = np.asarray(weights, dtype=float)
    if np.any(weight < 0):
        raise ValueError("weights must be non-negative")
    if float(weight.sum()) <= 0.0:
        raise ValueError("weights must sum to a positive value")

    if adaptive_alphas is None:
        alphas = [alpha] * len(arrays)
    else:
        if len(adaptive_alphas) != len(arrays):
            raise ValueError("adaptive_alphas must match poses_list")
        alphas = [float(a) for a in adaptive_alphas]
        if any(not 0.0 <= a <= 1.0 for a in alphas):
            raise ValueError("adaptive_alphas must be in [0, 1]")

    max_len = max(a.shape[0] for a in arrays)
    mean = np.zeros((max_len, 3), dtype=float)
    for t in range(max_len):
        total = 0.0
        acc = np.zeros(3, dtype=float)
        for array, w in zip(arrays, weight):
            if t < array.shape[0]:
                acc += w * array[t]
                total += w
        mean[t] = acc / total if total > 0 else 0.0

    pooled = []
    for array, member_alpha in zip(arrays, alphas):
        out = (1.0 - member_alpha) * array + member_alpha * mean[: array.shape[0]]
        out[0] = array[0]
        pooled.append(out)
    return pooled


def split_into_style_triplets(
    indices: list[int],
    rows: list[dict],
    raw_poses: list[np.ndarray] | None = None,
) -> list[list[int]]:
    """Split a first-image group into consecutive triplets of related episodes.

    LCVN trajectories normally appear as three instruction styles for one
    episode.  Some first images are reused by several trajectories, producing
    groups of 6/9/12 episodes; those are split into consecutive triplets.
    """
    values = [int(index) for index in indices]
    if len(values) <= 3:
        return [values]

    def _style_order(index: int) -> int:
        episode_id = str(rows[index].get("episode_id", ""))
        if "_" not in episode_id:
            return 999
        suffix = episode_id.rsplit("_", 1)[1]
        return int(suffix) if suffix.isdigit() else 999

    ordered = sorted(values)
    triplets: list[list[int]] = []
    for start in range(0, len(ordered), 3):
        chunk = ordered[start : start + 3]
        triplets.append(sorted(chunk, key=_style_order))
    return triplets


def pool_group_raw_predictions(
    poses_list: list[np.ndarray],
    stops_list: list[np.ndarray],
    weights: list[float] | None = None,
    alpha: float = 1.0,
    stop_alpha: float = 1.0,
    adaptive_alphas: list[float] | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Consensus-pool untruncated poses and stop probabilities.

    ``poses_list`` holds raw ``(Q, 3)`` Head B outputs (step 1 .. step Q,
    *without* the prepended origin row). Poses are unwrapped per member before
    averaging; yaw uses a circular mean. Pooling happens before stop-based
    truncation so all members share the consensus trajectory length.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if not 0.0 <= stop_alpha <= 1.0:
        raise ValueError("stop_alpha must be in [0, 1]")
    if len(poses_list) != len(stops_list):
        raise ValueError("poses_list and stops_list must align")
    if not poses_list:
        return [], []

    poses = [np.asarray(item, dtype=float) for item in poses_list]
    stops = [np.asarray(item, dtype=float).reshape(-1) for item in stops_list]
    for array in poses:
        if array.ndim != 2 or array.shape[1] != 3:
            raise ValueError("each pose array must have shape (T, 3)")
    for array, stop in zip(poses, stops):
        if stop.shape[0] != array.shape[0]:
            raise ValueError("poses and stops must have equal time length")

    if weights is None:
        weights = [1.0] * len(poses)
    if len(weights) != len(poses):
        raise ValueError("weights must match poses_list")
    weight = np.asarray(weights, dtype=float)
    if np.any(weight < 0) or float(weight.sum()) <= 0.0:
        raise ValueError("weights must be non-negative with a positive sum")
    weight = weight / float(weight.sum())

    if adaptive_alphas is None:
        alphas = [float(alpha)] * len(poses)
    else:
        if len(adaptive_alphas) != len(poses):
            raise ValueError("adaptive_alphas must match poses_list")
        alphas = [float(a) for a in adaptive_alphas]
        if any(not 0.0 <= a <= 1.0 for a in alphas):
            raise ValueError("adaptive_alphas must be in [0, 1]")

    unwrapped = [unwrap_angles(array[:, 2]) for array in poses]
    max_len = max(array.shape[0] for array in poses)
    mean_xy = np.zeros((max_len, 2), dtype=float)
    mean_sin = np.zeros(max_len, dtype=float)
    mean_cos = np.zeros(max_len, dtype=float)
    mean_stops = np.zeros(max_len, dtype=float)
    total = np.zeros(max_len, dtype=float)
    for array, yaw, stop, w in zip(poses, unwrapped, stops, weight):
        length = array.shape[0]
        mean_xy[:length] += w * array[:, :2]
        mean_sin[:length] += w * np.sin(yaw)
        mean_cos[:length] += w * np.cos(yaw)
        mean_stops[:length] += w * stop
        total[:length] += w
    mean_xy /= np.maximum(total[:, None], 1e-12)
    mean_sin /= np.maximum(total, 1e-12)
    mean_cos /= np.maximum(total, 1e-12)
    mean_stops /= np.maximum(total, 1e-12)

    pooled_poses: list[np.ndarray] = []
    pooled_stops: list[np.ndarray] = []
    for array, yaw, stop, member_alpha in zip(
        poses, unwrapped, stops, alphas
    ):
        length = array.shape[0]
        out = np.empty_like(array)
        out[:, :2] = (
            1.0 - member_alpha
        ) * array[:, :2] + member_alpha * mean_xy[:length]
        sin_y = (
            1.0 - member_alpha
        ) * np.sin(yaw) + member_alpha * mean_sin[:length]
        cos_y = (
            1.0 - member_alpha
        ) * np.cos(yaw) + member_alpha * mean_cos[:length]
        out[:, 2] = wrap_angle(np.arctan2(sin_y, cos_y))
        pooled_poses.append(out)
        pooled_stops.append(
            (1.0 - stop_alpha) * stop + stop_alpha * mean_stops[:length]
        )
    return pooled_poses, pooled_stops
