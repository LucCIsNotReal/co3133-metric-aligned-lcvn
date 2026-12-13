"""Phase C tests for prompts, targets, source labels, and optional torch heads."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from worldnav.data.subsample_manifest import subsample_rows
from worldnav.models.parser import parse_prediction_string
from worldnav.models.prompt import (
    build_messages,
    build_prompt,
    build_target,
    get_source_prior,
    load_source_stats,
    poses_to_head_b_target,
)
from worldnav.models.source_labels import (
    INDEX_TO_SOURCE,
    SOURCE_CLASSES,
    index_to_source,
    source_to_index,
)

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


class PhaseCTests(unittest.TestCase):
    def test_prompt_contains_source_prior_and_instruction(self):
        stats = {
            "sacson": {
                "median_step_length": 0.25,
                "median_route_length": 3.6,
                "median_T": 16,
            }
        }
        prompt = build_prompt("Turn left at the door.", "sacson", stats)
        self.assertIn("sacson", prompt)
        self.assertIn("0.25", prompt)
        self.assertIn("3.6", prompt)
        self.assertIn("16", prompt)
        self.assertIn("Turn left at the door.", prompt)
        self.assertIn("<src>", prompt)
        self.assertIn("<p>", prompt)

    def test_source_prior_falls_back_to_overall(self):
        stats = {
            "overall": {
                "median_step_length": 0.3,
                "median_route_length": 4.0,
                "median_T": 12,
            }
        }
        prior = get_source_prior("LCVN_test_00001", stats)
        self.assertAlmostEqual(prior["median_step_length"], 0.3)
        self.assertAlmostEqual(prior["median_route_length"], 4.0)
        self.assertEqual(prior["median_T"], 12)

    def test_source_prior_has_positive_defaults(self):
        prior = get_source_prior("unknown_source", {})
        self.assertGreater(prior["median_step_length"], 0.0)
        self.assertGreater(prior["median_route_length"], 0.0)
        self.assertGreater(prior["median_T"], 0)

    def test_build_target_roundtrip(self):
        poses = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.5, 0.1, 0.05],
                [1.0, 0.2, 0.10],
                [1.5, 0.5, 0.40],
            ],
            dtype=float,
        )
        target = build_target(poses, "recon", decimals=3)
        parsed = parse_prediction_string(target)
        self.assertTrue(parsed["valid"])
        self.assertEqual(parsed["source"], "recon")
        self.assertEqual(parsed["declared_T"], 4)
        np.testing.assert_allclose(parsed["poses_norm"], poses, atol=1e-3)

    def test_build_messages_include_image_and_text(self):
        messages = build_messages("Go straight.", "scand", {})
        self.assertEqual(len(messages), 1)
        self.assertEqual(messages[0]["role"], "user")
        content_types = [part["type"] for part in messages[0]["content"]]
        self.assertEqual(content_types, ["image", "text"])

    def test_head_b_target_mask_and_stop(self):
        poses = np.array(
            [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
            dtype=float,
        )
        target, valid, stop = poses_to_head_b_target(poses, max_poses=4)
        self.assertEqual(target.shape, (4, 3))
        np.testing.assert_allclose(target[:2], poses[1:3])
        np.testing.assert_allclose(valid, [1.0, 1.0, 0.0, 0.0])
        np.testing.assert_allclose(stop, [0.0, 0.0, 1.0, 1.0])

    def test_head_b_target_truncates_long_sequences(self):
        poses = np.zeros((10, 3), dtype=float)
        poses[:, 0] = np.arange(10)
        target, valid, stop = poses_to_head_b_target(poses, max_poses=3)
        self.assertEqual(target.shape, (3, 3))
        self.assertEqual(float(valid.sum()), 3.0)
        self.assertEqual(float(stop.sum()), 0.0)

    def test_head_b_target_rejects_bad_shape(self):
        with self.assertRaises(ValueError):
            poses_to_head_b_target(np.zeros((4, 2)), max_poses=4)

    def test_source_label_roundtrip(self):
        for name in SOURCE_CLASSES:
            self.assertEqual(index_to_source(source_to_index(name)), name)
        self.assertEqual(
            source_to_index("not-a-source"), source_to_index("lcvn")
        )

    def test_subsample_balances_sources(self):
        rows = [{"source": "a", "index": index} for index in range(10)]
        rows += [{"source": "b", "index": index} for index in range(5)]
        selected = subsample_rows(
            rows, max_per_source=3, seed=7, shuffle=False
        )
        self.assertEqual(len(selected), 6)
        self.assertEqual(
            sum(row["source"] == "a" for row in selected), 3
        )
        self.assertEqual(
            sum(row["source"] == "b" for row in selected), 3
        )

    def test_load_source_stats_merges_overall(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "stats.json"
            path.write_text(
                json.dumps(
                    {
                        "sources": {
                            "recon": {"median_step_length": 0.26}
                        },
                        "overall": {"median_T": 17},
                    }
                ),
                encoding="utf-8",
            )
            stats = load_source_stats(path)
        self.assertIn("recon", stats)
        self.assertIn("overall", stats)

    @unittest.skipUnless(_HAS_TORCH, "torch is not installed")
    def test_regression_head_shapes(self):
        from worldnav.models.regression_head import (
            TrajectoryRegressionHead,
        )

        head = TrajectoryRegressionHead(
            hidden_size=16, num_queries=5, hidden_dim=16
        )
        output = head(torch.randn(2, 5, 16))
        self.assertEqual(tuple(output.shape), (2, 5, 4))

    @unittest.skipUnless(_HAS_TORCH, "torch is not installed")
    def test_regression_head_split_outputs(self):
        from worldnav.models.regression_head import (
            TrajectoryRegressionHead,
        )

        head = TrajectoryRegressionHead(hidden_size=8, num_queries=3)
        poses, stop_logits = head.split_outputs(head(torch.randn(1, 3, 8)))
        self.assertEqual(tuple(poses.shape), (1, 3, 3))
        self.assertEqual(tuple(stop_logits.shape), (1, 3))


if __name__ == "__main__":
    unittest.main()
