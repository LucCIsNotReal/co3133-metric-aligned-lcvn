"""Phase B smoke tests using a synthetic LCVN tar fixture."""

from __future__ import annotations

import json
import pickle
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path

from PIL import Image

from worldnav.baselines.heuristic import heuristic_actions
from worldnav.baselines.retrieval import RetrievalIndex
from worldnav.baselines.run_baselines import run_baselines
from worldnav.data.augment import augment_row, swap_left_right
from worldnav.data.inspect_step0 import inspect_tar
from worldnav.data.prepare_lcvn import prepare_tar
from worldnav.eval.generate_submission import (
    build_submission,
    deduplicate_predictions,
    validate_submission,
    write_submission,
)
from worldnav.eval.local_scorer import (
    build_reference_index,
    load_manifest,
    score_predictions,
)


class PhaseBTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.tar_path = self.root / "val_seen.tar"
        self.example_zip = self.root / "example_submission.zip"
        self._make_fixture()

    def _make_fixture(self):
        fixture = self.root / "fixture"
        recon_dir = fixture / "val_seen/recon/sceneA/jackal_001"
        scand_dir = fixture / "val_seen/scand/sceneB/random_mdps_001"
        for directory in (recon_dir, scand_dir):
            directory.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (24, 16), color=(20, 40, 80)).save(
                directory / "0.jpg", format="JPEG"
            )

        recon = {
            "position": [[0.8 * i, 0.0] for i in range(8)],
            "yaw": [0.1 + 0.02 * i for i in range(8)],
            "instruction": {
                "concise": "Go forward 2 meters then turn left",
                "intricate": "Walk forward 4 meters, then turn slightly right",
                "landmark_grounded": "Pass the blue door and turn left",
            },
        }
        scand = {
            "position": [
                [0.0, 0.0], [0.0, 0.4], [0.1, 0.8],
                [0.3, 1.2], [0.6, 1.5], [1.0, 1.7],
            ],
            "yaw": [0.5 + 0.02 * i for i in range(6)],
            "instruction": "Move forward 2 meters then turn right",
        }
        for directory, payload in ((recon_dir, recon), (scand_dir, scand)):
            with (directory / "traj_data.pkl").open("wb") as handle:
                pickle.dump(payload, handle)

        with tarfile.open(self.tar_path, "w") as archive:
            for path in sorted(fixture.rglob("*")):
                if path.is_file():
                    archive.add(path, arcname=str(path.relative_to(fixture)))

        submission = {
            "split": "val_seen",
            "episodes": [
                {"episode_id": "jackal_001", "actions": [[0.8, 0.0, 0.0]] * 3},
                {"episode_id": "random_mdps_001", "actions": [[0.4, 0.0, 0.0]] * 3},
            ],
        }
        with zipfile.ZipFile(self.example_zip, "w") as archive:
            archive.writestr("val_seen.json", json.dumps(submission))

    def test_inspect_and_prepare(self):
        stats = inspect_tar(
            self.tar_path, "val_seen", hash_images=True, print_samples=1
        )
        self.assertEqual(stats["record_count"], 2)
        self.assertEqual(set(stats["sources"]), {"recon", "scand"})
        self.assertEqual(stats["duplicate_0jpg"]["hashed_images"], 2)
        self.assertEqual(stats["duplicate_0jpg"]["duplicate_hash_count"], 1)

        manifest_path = self.root / "val_seen.jsonl"
        output_root = self.root / "extracted"
        summary = prepare_tar(
            self.tar_path,
            "val_seen",
            output_root,
            manifest_path,
            source_stats={},
            extract_images=True,
        )
        self.assertEqual(summary["episodes"], 2)
        self.assertEqual(summary["rows"], 4)
        rows = load_manifest(manifest_path)
        self.assertEqual(len(rows), 4)
        styles = {row["style"] for row in rows if row["source"] == "recon"}
        self.assertEqual(
            styles, {"concise", "intricate", "landmark_grounded"}
        )
        for row in rows:
            self.assertEqual(len(row["actions"]), row["T"] - 1)
            self.assertEqual(len(row["poses_norm"]), row["T"])
            self.assertTrue(Path(row["image_path"]).exists())
            self.assertTrue(Path(row["traj_path"]).exists())

    def test_augment_and_heuristic(self):
        manifest_path = self.root / "val_seen.jsonl"
        prepare_tar(
            self.tar_path,
            "val_seen",
            self.root / "extracted",
            manifest_path,
            source_stats={},
            extract_images=True,
        )
        rows = load_manifest(manifest_path)
        recon_row = next(row for row in rows if row["source"] == "recon")
        augmented = augment_row(
            recon_row, image_output_root=self.root / "mirrored", mirror_images=True
        )
        self.assertEqual(augmented["episode_id"], "jackal_001_mirror")
        self.assertTrue(augmented["instruction"].startswith("Go forward"))
        self.assertIn("right", augmented["instruction"])
        self.assertAlmostEqual(
            augmented["poses_norm"][1][1], -recon_row["poses_norm"][1][1]
        )
        self.assertAlmostEqual(
            augmented["actions"][0][1], -recon_row["actions"][0][1]
        )
        self.assertTrue(Path(augmented["image_path"]).exists())
        self.assertEqual(swap_left_right("turn LEFT now"), "turn RIGHT now")

        actions = heuristic_actions(
            "Go forward 2 meters then turn left",
            source="recon",
            step_scale=0.8,
        )
        self.assertGreater(len(actions), 1)
        self.assertGreater(actions[0][0], 0.0)
        self.assertGreater(actions[-1][2], 0.0)

    def test_retrieval_and_baseline_runner(self):
        manifest_path = self.root / "val_seen.jsonl"
        prepare_tar(
            self.tar_path,
            "val_seen",
            self.root / "extracted",
            manifest_path,
            source_stats={},
            extract_images=True,
        )
        index = RetrievalIndex.from_manifest(manifest_path)
        results = index.query(
            "Go forward 2 meters then turn left", source="recon", top_m=1
        )
        self.assertTrue(results)
        self.assertEqual(results[0]["episode_id"], "jackal_001")

        output_path = self.root / "predictions.jsonl"
        summary = run_baselines(
            manifest_path,
            "mixed",
            output_path,
            retrieval_manifest=manifest_path,
            threshold=0.0,
        )
        self.assertEqual(summary["episodes"], 2)
        predictions = load_manifest(output_path)
        self.assertEqual(len(predictions), 2)
        self.assertTrue(all(prediction["actions"] for prediction in predictions))

    def test_scorer_and_submission(self):
        manifest_path = self.root / "val_seen.jsonl"
        prepare_tar(
            self.tar_path,
            "val_seen",
            self.root / "extracted",
            manifest_path,
            source_stats={},
            extract_images=True,
        )
        rows = load_manifest(manifest_path)
        reference_index = build_reference_index(rows, split="val_seen")
        predictions = []
        seen = set()
        for row in rows:
            if row["episode_id"] in seen:
                continue
            seen.add(row["episode_id"])
            predictions.append(
                {"episode_id": row["episode_id"], "actions": row["actions"]}
            )
        summary = score_predictions(reference_index, predictions)
        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["means"]["score"], 100.0, places=5)
        self.assertEqual(summary["means"]["sr"], 1.0)

        unique, duplicates = deduplicate_predictions(rows)
        self.assertEqual(len(unique), 2)
        self.assertEqual(duplicates, 2)
        submission = build_submission(unique, "val_seen")
        self.assertEqual(len(submission["episodes"]), 2)
        output_json = self.root / "submission/val_seen.json"
        output_zip = self.root / "submission/val_seen.zip"
        write_submission(submission, output_json, output_zip)
        validated = validate_submission(
            json.loads(output_json.read_text(encoding="utf-8"))
        )
        self.assertEqual(validated["split"], "val_seen")
        self.assertEqual(len(validated["episodes"]), 2)
        with zipfile.ZipFile(output_zip) as archive:
            self.assertEqual(archive.namelist(), ["val_seen.json"])
        output_zip_test = self.root / "submission/test.zip"
        write_submission(
            submission, output_json, output_zip_test, zip_member="test.json"
        )
        with zipfile.ZipFile(output_zip_test) as archive:
            self.assertEqual(archive.namelist(), ["test.json"])


if __name__ == "__main__":
    unittest.main()
