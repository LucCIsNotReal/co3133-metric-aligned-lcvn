"""Phase K integration tests: trainer flags, colab script, and bundle.

These tests intentionally avoid importing the training/inference modules,
because doing so pulls in ``transformers`` which is not installed on every
development machine.  They inspect source text and the packaged bundle instead.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
TRAINER = ROOT / "worldnav" / "train" / "train_head_b.py"
INFER = ROOT / "worldnav" / "infer" / "head_b_infer.py"
RUN_PIPELINE = ROOT / "worldnav" / "infer" / "run_pipeline.py"
CACHE_PREDICTIONS = ROOT / "worldnav" / "infer" / "cache_predictions.py"
SCRIPT = ROOT / "worldnav" / "scripts" / "run_phase_k_colab.sh"
BUNDLE_TOOL = ROOT / "tools" / "make_phase_k_bundle.py"


class TrainerFlagTests(unittest.TestCase):
    def setUp(self):
        self.source = TRAINER.read_text(encoding="utf-8")

    def test_phase_k_cli_flags_are_declared(self):
        expected = [
            "--use-future-frames",
            "--num-future-frames",
            "--future-image-size",
            "--vision-lora",
            "--vision-lora-blocks",
            "--world-loss-weight",
            "--world-dim",
            "--use-flow-refiner",
            "--flow-loss-weight",
            "--flow-hidden-dim",
            "--flow-steps",
            "--val-unseen-manifest",
            "--eval-every-steps",
            "--early-stop-patience",
        ]
        for flag in expected:
            self.assertIn(f'"{flag}"', self.source, flag)

    def test_trainer_wires_phase_k_components(self):
        for token in (
            "world_model_loss",
            "flow_matching_loss",
            "PhaseKValidationCallback",
            "EARLY_STOP_OVERFIT",
            "val_history.jsonl",
            "best_seen.pt",
            "best_unseen.pt",
            "encode_visual_pooled",
            "inject_vision_lora",
        ):
            self.assertIn(token, self.source, token)


class InferenceWiringTests(unittest.TestCase):
    def test_head_infer_reads_phase_k_metadata(self):
        source = INFER.read_text(encoding="utf-8")
        for token in (
            "checkpoint_file",
            "world_dim",
            "use_flow_refiner",
            "flow_hidden_dim",
            "flow_steps",
            "sample_delta",
        ):
            self.assertIn(token, source, token)

    def test_pipeline_and_cache_support_flow_samples(self):
        pipeline = RUN_PIPELINE.read_text(encoding="utf-8")
        cache = CACHE_PREDICTIONS.read_text(encoding="utf-8")
        for source in (pipeline, cache):
            self.assertIn("--flow-samples", source)
        self.assertIn("forward_with_aux", pipeline)
        self.assertIn("sample_delta", pipeline)
        self.assertIn("--checkpoint-file", cache)


class ColabScriptTests(unittest.TestCase):
    def setUp(self):
        self.data = SCRIPT.read_bytes()

    def test_script_uses_unix_line_endings(self):
        self.assertNotIn(b"\r", self.data)

    def test_script_runs_expected_steps(self):
        text = self.data.decode("utf-8")
        for token in (
            "patch_peft",
            "--extract-future-frames",
            "--limit 32",
            "--epochs 1.0",
            "--batch-size 2",
            "--grad-accum 8",
            "--grad-checkpoint",
            "smoke_phase_k",
            "best_seen",
            "best_unseen",
            "--flow-samples",
        ):
            self.assertIn(token, text, token)


class BundleTests(unittest.TestCase):
    def test_bundle_contains_phase_k_sources(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "phase_k_bundle.zip"
            subprocess.run(
                [
                    sys.executable,
                    str(BUNDLE_TOOL),
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertTrue(output.is_file())
            with ZipFile(output) as archive:
                names = set(archive.namelist())
            for expected in (
                "worldnav/scripts/run_phase_k_colab.sh",
                "worldnav/train/train_head_b.py",
                "worldnav/models/regression_head.py",
                "worldnav/models/lora_utils.py",
                "worldnav/train/head_b_loss.py",
                "worldnav/data/lcvn_dataset.py",
                "worldnav/infer/head_b_infer.py",
                "tools/make_phase_k_bundle.py",
            ):
                self.assertIn(expected, names)
            self.assertFalse(any("/extracted/" in name for name in names))


if __name__ == "__main__":
    unittest.main()
