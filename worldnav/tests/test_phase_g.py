"""Tests for Phase G consensus pooling, mirror TTA, and closed-loop actions."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from worldnav.data.augment import mirror_poses_norm, swap_left_right
from worldnav.eval.ensemble import (
    pool_group_raw_predictions,
    split_into_style_triplets,
)
from worldnav.eval.metric import integrate_local_actions
from worldnav.eval.postprocess import (
    closed_loop_poses_to_actions,
    postprocess_poses_to_actions,
)
from worldnav.scripts.phase_g_core import build_triplets


class MirrorTTATests(unittest.TestCase):
    def test_swap_left_right(self):
        self.assertEqual(
            swap_left_right("turn left then right"),
            "turn right then left",
        )

    def test_mirror_poses_flips_lateral_and_yaw(self):
        poses = np.array([[0.0, 0.0, 0.0], [1.0, 0.3, 0.5]])
        mirrored = mirror_poses_norm(poses)
        np.testing.assert_allclose(mirrored[1], [1.0, -0.3, -0.5])
        np.testing.assert_allclose(mirrored[0], [0.0, 0.0, 0.0])
        np.testing.assert_allclose(mirror_poses_norm(mirrored), poses)


class ConsensusPoolingTests(unittest.TestCase):
    def test_triplet_splitting(self):
        rows = [
            {"episode_id": "ep_0"},
            {"episode_id": "ep_1"},
            {"episode_id": "ep_2"},
            {"episode_id": "ep_0"},
            {"episode_id": "ep_1"},
            {"episode_id": "ep_2"},
        ]
        result = split_into_style_triplets(list(range(6)), rows)
        self.assertEqual(result, [[0, 1, 2], [3, 4, 5]])

    def test_short_group_unchanged(self):
        rows = [{"episode_id": "ep_0"}, {"episode_id": "ep_1"}]
        self.assertEqual(
            split_into_style_triplets([0, 1], rows), [[0, 1]]
        )

    def test_pool_uses_circular_yaw_mean_and_stop_consensus(self):
        poses = [
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 3.10]]),
            np.array([[0.0, 0.0, 0.0], [1.0, 0.0, -3.10]]),
        ]
        stops = [
            np.array([0.0, 0.4]),
            np.array([0.0, 0.6]),
        ]
        pooled_poses, pooled_stops = pool_group_raw_predictions(
            poses, stops, alpha=1.0, stop_alpha=1.0
        )
        for pose, stop in zip(pooled_poses, pooled_stops):
            self.assertAlmostEqual(
                abs(float(pose[1, 2])), math.pi, places=4
            )
            self.assertAlmostEqual(float(pose[1, 0]), 1.0, places=4)
            self.assertAlmostEqual(float(stop[1]), 0.5, places=4)

    def test_build_triplets_groups_identical_images(self):
        with tempfile.TemporaryDirectory() as directory:
            first = Path(directory) / "a.jpg"
            second = Path(directory) / "b.jpg"
            first.write_bytes(b"same")
            second.write_bytes(b"other")
            rows = [
                {"image_path": str(first), "episode_id": "ep_0"},
                {"image_path": str(second), "episode_id": "ep_1"},
                {"image_path": str(first), "episode_id": "ep_2"},
                {"image_path": str(second), "episode_id": "ep_0"},
                {"image_path": str(first), "episode_id": "ep_1"},
                {"image_path": str(second), "episode_id": "ep_2"},
            ]
            self.assertEqual(
                build_triplets(rows), [[0, 2, 4], [1, 3, 5]]
            )

    def test_pool_alpha_zero_is_noop(self):
        poses = [
            np.array([[0.3, 0.1, 0.05], [1.0, 0.2, 0.4]]),
            np.array([[0.25, -0.1, -0.05], [0.4, -0.2, -0.1]]),
        ]
        stops = [np.array([0.0, 0.4]), np.array([0.0, 0.7])]
        pooled, pooled_stops = pool_group_raw_predictions(
            poses, stops, alpha=0.0, stop_alpha=0.0
        )
        for before, after, stop_before, stop_after in zip(
            poses, pooled, stops, pooled_stops
        ):
            np.testing.assert_allclose(before, after)
            np.testing.assert_allclose(stop_before, stop_after)

    def test_pool_preserves_step_one_nonzero_pose(self):
        poses = [
            np.array([[0.30, 0.02, 0.04], [0.60, 0.05, 0.08]]),
            np.array([[0.28, -0.02, -0.04], [0.58, -0.05, -0.08]]),
        ]
        stops = [np.array([0.05, 0.8]), np.array([0.05, 0.9])]
        pooled, _ = pool_group_raw_predictions(
            poses, stops, alpha=1.0, stop_alpha=1.0
        )
        self.assertAlmostEqual(float(pooled[0][0, 0]), 0.29, places=5)
        self.assertAlmostEqual(float(pooled[0][0, 1]), 0.0, places=5)
        self.assertAlmostEqual(float(pooled[0][0, 2]), 0.0, places=5)


class ClosedLoopTests(unittest.TestCase):
    def test_closed_loop_tracks_clamped_trajectory_better(self):
        poses = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.05, 0.0, 0.05],
                [0.10, 0.0, 6.0],
                [0.15, 0.0, 6.05],
                [0.20, 0.0, 6.10],
            ]
        )
        source = "stanford"
        closed = closed_loop_poses_to_actions(poses, source)
        closed_xy, closed_yaw = integrate_local_actions(closed)
        target_xy, target_yaw = integrate_local_actions(
            postprocess_poses_to_actions(
                poses, source, step_scale=1.0, shrink_factor=1.0
            )
        )
        self.assertLess(
            float(np.abs(closed_yaw[-1] - target_yaw[-1])),
            float(np.abs(target_yaw[-1] - poses[-1, 2])) + 1e-6,
        )
        self.assertEqual(len(closed), len(poses) - 1)


if __name__ == "__main__":
    unittest.main()
