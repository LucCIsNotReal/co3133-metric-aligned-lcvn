"""Minimum Bayes Risk selection over candidate trajectories."""

from __future__ import annotations

from worldnav.eval.metric import compute_episode_metrics, integrate_local_actions


def select_best_trajectory_mbr(
    candidates_actions: list[list[list[float]]],
    candidates_weights: list[float] | None = None,
    fast_frechet: bool = True,
) -> dict:
    """Select the candidate with the highest expected official score."""
    count = len(candidates_actions)
    if count == 0:
        return {"best_index": -1, "best_actions": [], "utilities": []}
    for actions in candidates_actions:
        if len(actions) == 0:
            raise ValueError("each candidate must contain at least one action")

    if candidates_weights is None:
        weights = [1.0] * count
    else:
        if len(candidates_weights) != count:
            raise ValueError("candidates_weights must match candidates_actions")
        weights = [float(weight) for weight in candidates_weights]
        if any(weight < 0 for weight in weights):
            raise ValueError("candidate weights must be non-negative")

    if count == 1:
        return {
            "best_index": 0,
            "best_actions": list(candidates_actions[0]),
            "utilities": [1.0],
        }

    integrated = [
        integrate_local_actions(actions) for actions in candidates_actions
    ]
    utilities: list[float] = []
    for index in range(count):
        numerator = 0.0
        denominator = 0.0
        predicted_xy, predicted_yaw = integrated[index]
        for other in range(count):
            if other == index:
                continue
            weight = weights[other]
            if weight == 0.0:
                continue
            reference_xy, reference_yaw = integrated[other]
            metrics = compute_episode_metrics(
                predicted_xy,
                predicted_yaw,
                reference_xy,
                reference_yaw,
                fast_frechet=fast_frechet,
            )
            numerator += weight * metrics["score"]
            denominator += weight
        utilities.append(numerator / denominator if denominator > 0 else 0.0)

    best_index = max(range(count), key=lambda idx: utilities[idx])
    return {
        "best_index": best_index,
        "best_actions": list(candidates_actions[best_index]),
        "utilities": utilities,
    }
