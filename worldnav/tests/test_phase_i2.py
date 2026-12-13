import math
import unittest

import numpy as np

from worldnav.baselines.retrieval import RetrievalIndex
from worldnav.eval.postprocess import (
    align_yaw_to_tangent,
    smooth_xy_trajectory,
)
from worldnav.scripts.phase_h_core import SourceConfig, default_source_config


class PhaseI2PostprocessTests(unittest.TestCase):
    def test_smooth_xy_preserves_endpoints_and_reduces_path_length(self):
        poses = np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 1.0, 0.2],
                [2.0, -1.0, 0.4],
                [3.0, 0.0, 0.6],
            ]
        )
        smoothed = smooth_xy_trajectory(poses, smooth_xy=0.5)

        self.assertTrue(np.array_equal(smoothed[[0, -1], :2], poses[[0, -1], :2]))
        self.assertTrue(np.array_equal(smoothed[:, 2], poses[:, 2]))
        self.assertLess(
            np.linalg.norm(np.diff(smoothed[:, :2], axis=0), axis=1).sum(),
            np.linalg.norm(np.diff(poses[:, :2], axis=0), axis=1).sum(),
        )

    def test_align_yaw_follows_tangent_and_handles_stationary_steps(self):
        poses = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 2.0, 0.0],
            ]
        )
        aligned = align_yaw_to_tangent(poses, tangent_blend=1.0)

        self.assertEqual(aligned[0, 2], 0.0)
        self.assertTrue(np.allclose(aligned[1:, 2], math.pi / 2.0))
        self.assertTrue(np.isfinite(aligned).all())

    def test_phase_i_config_defaults_new_fields_to_zero(self):
        config_data = default_source_config("recon").to_dict()
        config_data.pop("smooth_xy")
        config_data.pop("tangent_blend")

        config = SourceConfig.from_dict(config_data)

        self.assertEqual(config.smooth_xy, 0.0)
        self.assertEqual(config.tangent_blend, 0.0)

    def test_source_filtered_retrieval_returns_only_requested_source(self):
        index = RetrievalIndex(
            [
                {
                    "episode_id": "recon_a",
                    "source": "recon",
                    "instruction": "walk across room",
                    "actions": [[0.1, 0.0, 0.0]],
                },
                {
                    "episode_id": "recon_b",
                    "source": "recon",
                    "instruction": "walk room room",
                    "actions": [[0.2, 0.0, 0.0]],
                },
                {
                    "episode_id": "sacson_a",
                    "source": "sacson",
                    "instruction": "walk room",
                    "actions": [[0.3, 0.0, 0.0]],
                },
            ]
        )

        results = index.query(
            "walk room", source="recon", top_m=3, source_filter=True
        )

        self.assertEqual(
            [result["episode_id"] for result in results],
            ["recon_b", "recon_a"],
        )
