"""Phase A unit tests for worldnav geometry, metrics, parser, and MBR."""

from __future__ import annotations

import math
import unittest

import numpy as np

from worldnav.data.geometry import (
    global_to_local_poses,
    local_poses_to_actions,
    scale_normalized_poses,
    wrap_angle,
)
from worldnav.eval.mbr import select_best_trajectory_mbr
from worldnav.eval.metric import (
    compute_episode_metrics,
    full_route_fidelity,
    heading_and_turn_fidelity,
    integrate_local_actions,
)
from worldnav.eval.postprocess import apply_yaw_deadband
from worldnav.models.parser import format_target_string, parse_prediction_string


def _make_curve(steps: int = 15, step_length: float = 0.8):
    yaw_continuous = 2.8 + 0.07 * np.arange(steps + 1)
    x = np.zeros(steps + 1, dtype=float)
    y = np.zeros(steps + 1, dtype=float)
    for index in range(steps):
        x[index + 1] = x[index] + step_length * math.cos(yaw_continuous[index])
        y[index + 1] = y[index] + step_length * math.sin(yaw_continuous[index])
    positions = np.column_stack((x, y))
    yaws_wrapped = wrap_angle(yaw_continuous)
    return positions, yaws_wrapped


def _resample_poses(poses: np.ndarray, step: float = 0.1) -> np.ndarray:
    xy = np.asarray(poses[:, :2], dtype=float)
    distances = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(distances)))
    total = float(cumulative[-1])
    if total <= 0.0:
        return np.asarray(poses, dtype=float).copy()
    samples = np.arange(0.0, total, step, dtype=float)
    if samples.size == 0 or samples[-1] < total - 1e-12:
        samples = np.append(samples, total)
    else:
        samples[-1] = total
    x = np.interp(samples, cumulative, xy[:, 0])
    y = np.interp(samples, cumulative, xy[:, 1])
    yaw = np.interp(samples, cumulative, poses[:, 2])
    result = np.column_stack((x, y, yaw))
    result[0] = poses[0]
    return result


class PhaseATests(unittest.TestCase):
    def test_roundtrip_geometry(self):
        positions, yaws_wrapped = _make_curve()
        poses_norm = global_to_local_poses(
            positions, yaws_wrapped, step_scale=0.8
        )
        poses_metres = scale_normalized_poses(poses_norm, 0.8)
        actions = local_poses_to_actions(poses_metres)
        predicted_xy, predicted_yaw = integrate_local_actions(actions)

        np.testing.assert_allclose(
            np.asarray(predicted_xy), poses_metres[:, :2], atol=1e-6
        )
        np.testing.assert_allclose(
            np.asarray(predicted_yaw), poses_metres[:, 2], atol=1e-6
        )

        metrics = compute_episode_metrics(
            predicted_xy,
            predicted_yaw,
            [tuple(row) for row in poses_metres[:, :2]],
            list(poses_metres[:, 2]),
        )
        self.assertAlmostEqual(metrics["score"], 100.0, places=6)

    def test_step_density_bug_regression(self):
        positions, yaws_wrapped = _make_curve()
        poses_norm = global_to_local_poses(
            positions, yaws_wrapped, step_scale=0.8
        )
        poses_metres = scale_normalized_poses(poses_norm, 0.8)
        actions = local_poses_to_actions(poses_metres)
        predicted_xy, predicted_yaw = integrate_local_actions(actions)
        reference_xy = [tuple(row) for row in poses_metres[:, :2]]
        reference_yaw = list(poses_metres[:, 2])

        original = compute_episode_metrics(
            predicted_xy, predicted_yaw, reference_xy, reference_yaw
        )

        poses_dense = _resample_poses(poses_metres, step=0.1)
        dense_actions = local_poses_to_actions(poses_dense)
        dense_xy, dense_yaw = integrate_local_actions(dense_actions)
        dense = compute_episode_metrics(
            dense_xy,
            dense_yaw,
            reference_xy,
            reference_yaw,
            fast_frechet=True,
        )

        self.assertLess(original["ate"], 1e-6)
        self.assertLess(original["rpe"], 1e-6)
        self.assertGreater(dense["ate"], original["ate"] + 0.2)
        self.assertGreater(dense["rpe"], original["rpe"] + 0.2)

    def test_length_asymmetry(self):
        reference_xy = [(float(i), 0.0) for i in range(11)]
        short_xy = [(0.8 * i, 0.0) for i in range(11)]
        long_xy = [(1.2 * i, 0.0) for i in range(11)]
        frf_short = full_route_fidelity(short_xy, reference_xy)
        frf_long = full_route_fidelity(long_xy, reference_xy)

        self.assertGreater(frf_short, frf_long)
        self.assertAlmostEqual(frf_short, 0.8, places=2)
        self.assertAlmostEqual(frf_long, 0.8 / 1.2, places=2)

    def test_yaw_deadband_improves_htf(self):
        count = 20
        xy = [(0.5 * i, 0.0) for i in range(count)]
        increments = [
            math.radians(1.5) * (1.0 if i % 2 == 0 else -1.0)
            for i in range(count - 1)
        ]
        yaw_noisy = np.concatenate(([0.0], np.cumsum(increments)))
        reference_yaw = np.zeros(count, dtype=float)

        htf_before = heading_and_turn_fidelity(
            xy, yaw_noisy, xy, reference_yaw
        )
        poses = np.column_stack((np.asarray(xy, dtype=float), yaw_noisy))
        cleaned = apply_yaw_deadband(poses, math.radians(2.0))
        htf_after = heading_and_turn_fidelity(
            xy, cleaned[:, 2], xy, reference_yaw
        )

        self.assertLess(htf_before, 0.95)
        self.assertGreater(htf_after, 0.99)
        self.assertGreater(htf_after, htf_before)

    def test_parser_format_and_fault_tolerance(self):
        poses_norm = np.asarray(
            [
                [0.0, 0.0, 0.0],
                [1.02, 0.01, 0.00],
                [2.06, 0.04, 0.02],
                [2.88, 0.50, 0.61],
                [3.19, 1.38, 1.20],
            ],
            dtype=float,
        )
        text = format_target_string(poses_norm, source="recon", decimals=2)
        parsed = parse_prediction_string(text)

        self.assertTrue(parsed["valid"])
        self.assertEqual(parsed["source"], "recon")
        self.assertEqual(parsed["declared_T"], 5)
        np.testing.assert_allclose(
            parsed["poses_norm"], np.round(poses_norm, 2), atol=1e-9
        )

        truncated = (
            "<T>4</T>\n"
            "<p>1.00 0.00 0.00</p>\n"
            "<p>2.00 0.00 0.00</p>\n"
            "<p>3.00 0.00"
        )
        parsed_truncated = parse_prediction_string(truncated)
        self.assertTrue(parsed_truncated["valid"])
        self.assertEqual(parsed_truncated["source"], "lcvn")
        self.assertEqual(parsed_truncated["declared_T"], 4)
        self.assertEqual(parsed_truncated["poses_norm"].shape, (3, 3))

    def test_mbr_with_retrieval_anchor(self):
        reference_actions = np.asarray(
            [[0.8, 0.0, 0.0] for _ in range(10)], dtype=float
        )
        rng = np.random.default_rng(1)
        levels = np.asarray([-2.0, -1.0, 0.0, 1.0, 2.0])
        direction_xy = rng.normal(size=(len(reference_actions), 2))
        direction_yaw = rng.normal(size=len(reference_actions))

        vlm_candidates = []
        for level in levels:
            actions = reference_actions.copy()
            actions[:, :2] += level * 0.025 * direction_xy
            actions[:, 2] += level * 0.005 * direction_yaw
            vlm_candidates.append(actions.tolist())

        candidates = vlm_candidates + [
            [[0.78, 0.0, 0.0] for _ in range(10)],
            [[0.82, 0.0, 0.0] for _ in range(10)],
            [[2.0, 1.0, 0.5] for _ in range(10)],
            [[-1.0, 2.0, -0.5] for _ in range(10)],
        ]
        weights = [1.0, 1.0, 1.0, 1.0, 1.0, 0.7, 0.7, 0.3, 0.3]

        result = select_best_trajectory_mbr(
            candidates, candidates_weights=weights, fast_frechet=True
        )

        self.assertEqual(result["best_index"], 2)
        self.assertEqual(len(result["utilities"]), len(candidates))
        self.assertEqual(result["best_actions"], candidates[2])


if __name__ == "__main__":
    unittest.main()
