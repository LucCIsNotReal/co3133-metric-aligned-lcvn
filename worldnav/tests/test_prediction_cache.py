"""Tests for resumable raw prediction caches."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from worldnav.infer.prediction_cache import (
    load_cache,
    load_cache_for_rows,
    save_cache,
)


class PredictionCacheTests(unittest.TestCase):
    def test_round_trip_and_row_order(self):
        records = [
            {
                "source": "recon",
                "poses": np.array([[0.0, 0.0, 0.0], [1.0, 0.2, 0.1]]),
                "stops": np.array([0.1, 0.8]),
            },
            {
                "source": "tartan_drive",
                "poses": np.array([[0.0, 0.0, 0.0]]),
                "stops": np.array([0.9]),
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.npz"
            save_cache(path, ["b", "a"], ["recon", "tartan_drive"], records)
            loaded = load_cache(path)
            self.assertEqual(list(loaded), ["b", "a"])
            np.testing.assert_allclose(loaded["b"]["poses"], records[0]["poses"])
            np.testing.assert_allclose(loaded["a"]["stops"], records[1]["stops"])

            rows = [{"episode_id": "a"}, {"episode_id": "b"}]
            ordered = load_cache_for_rows(path, rows)
            self.assertEqual(ordered[0]["source"], "tartan_drive")
            self.assertEqual(ordered[1]["source"], "recon")

    def test_missing_episode_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cache.npz"
            save_cache(
                path,
                ["a"],
                ["recon"],
                [
                    {
                        "source": "recon",
                        "poses": np.zeros((2, 3)),
                        "stops": np.zeros(2),
                    }
                ],
            )
            with self.assertRaises(KeyError):
                load_cache_for_rows(path, [{"episode_id": "missing"}])


if __name__ == "__main__":
    unittest.main()
