from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from worldnav.data.depth_utils import depth_map_to_rgb, resolve_depth_path
from worldnav.models.prompt import build_messages, build_prompt

ROOT = Path(__file__).resolve().parents[2]
HAS_TORCH = find_spec("torch") is not None


class DepthUtilityTests(unittest.TestCase):
    def test_depth_path_normalizes_separators_and_is_deterministic(self):
        root = Path("depth-cache")
        slash = resolve_depth_path("data/images/0.jpg", root, "train/episode")
        backslash = resolve_depth_path(
            r"data\images\0.jpg", root, r"train\episode"
        )
        self.assertEqual(slash, backslash)
        self.assertEqual(slash, root / "train" / "episode.jpg")

        hashed_slash = resolve_depth_path("data/images/0.jpg", root)
        hashed_backslash = resolve_depth_path(r"data\images\0.jpg", root)
        self.assertEqual(hashed_slash, hashed_backslash)
        self.assertEqual(hashed_slash, resolve_depth_path("data/images/0.jpg", root))

    def test_depth_colormap_returns_finite_rgb_uint8(self):
        depth = np.asarray(
            [[0.0, 1.0, 2.0], [3.0, np.nan, np.inf]], dtype=np.float32
        )
        rgb = depth_map_to_rgb(depth)
        self.assertEqual(rgb.shape, (2, 3, 3))
        self.assertEqual(rgb.dtype, np.uint8)
        self.assertTrue(np.isfinite(rgb).all())

        empty = depth_map_to_rgb(np.full((2, 2), np.nan, dtype=np.float32))
        self.assertEqual(empty.shape, (2, 2, 3))
        self.assertEqual(empty.dtype, np.uint8)


class PromptDepthTests(unittest.TestCase):
    def test_depth_mode_adds_two_images_and_instruction(self):
        messages = build_messages(
            "go forward", "recon", include_depth=True
        )
        content = messages[0]["content"]
        self.assertEqual(content[:2], [{"type": "image"}, {"type": "image"}])
        self.assertEqual(content[2]["type"], "text")
        self.assertIn("Image 1 is the initial RGB camera view", content[2]["text"])
        self.assertIn("aligned monocular depth map", content[2]["text"])

    def test_default_prompt_and_message_behavior_is_unchanged(self):
        default = build_messages("turn left", "recon")
        explicitly_disabled = build_messages(
            "turn left", "recon", include_depth=False
        )
        self.assertEqual(default, explicitly_disabled)
        self.assertEqual(
            default[0]["content"],
            [
                {"type": "image"},
                {
                    "type": "text",
                    "text": build_prompt("turn left", "recon"),
                },
            ],
        )


class BundleTests(unittest.TestCase):
    def test_bundle_contains_phase_j_sources(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "phase_j_bundle.zip"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tools" / "make_phase_j_bundle.py"),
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
            self.assertIn("worldnav/data/depth_utils.py", names)
            self.assertIn("worldnav/scripts/generate_depth_maps.py", names)
            self.assertIn("worldnav/scripts/run_phase_j_colab.sh", names)
            self.assertIn("tools/make_phase_j_bundle.py", names)
            self.assertFalse(any("/extracted/" in name for name in names))


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class TorchPhaseJTests(unittest.TestCase):
    def test_temporal_head_is_optional_and_preserves_legacy_state_dict(self):
        import torch

        from worldnav.models.regression_head import TrajectoryRegressionHead

        legacy = TrajectoryRegressionHead(hidden_size=8, num_queries=3)
        self.assertFalse(any("temporal" in key or "step_pos" in key for key in legacy.state_dict()))
        temporal = TrajectoryRegressionHead(
            hidden_size=8,
            num_queries=3,
            temporal_layers=2,
            temporal_heads=2,
        )
        output = temporal(torch.randn(2, 3, 8))
        self.assertEqual(tuple(output.shape), (2, 3, 4))
        self.assertTrue(torch.isfinite(output).all())

    def test_dataset_mirrors_rgb_and_depth_together(self):
        import torch
        from unittest.mock import patch
        from PIL import Image

        from worldnav.data.depth_utils import resolve_depth_path
        from worldnav.data.lcvn_dataset import LCVNDataset

        class FakeProcessor:
            tokenizer = None

            def __init__(self):
                self.images = None

            def apply_chat_template(self, messages, **kwargs):
                return "prompt"

            def __call__(self, **kwargs):
                self.images = kwargs["images"]
                return {
                    "input_ids": torch.ones((1, 2), dtype=torch.long),
                    "attention_mask": torch.ones((1, 2), dtype=torch.long),
                    "pixel_values": torch.zeros((2, 3, 2, 2)),
                    "image_grid_thw": torch.ones((2, 3), dtype=torch.long),
                }

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rgb_path = root / "rgb.png"
            rgb = Image.new("RGB", (2, 2))
            rgb.putpixel((0, 0), (255, 0, 0))
            rgb.putpixel((1, 0), (0, 255, 0))
            rgb.putpixel((0, 1), (0, 0, 255))
            rgb.putpixel((1, 1), (255, 255, 0))
            rgb.save(rgb_path)

            depth_root = root / "depth"
            depth_path = resolve_depth_path(rgb_path, depth_root, "seq/ep")
            depth_path.parent.mkdir(parents=True)
            # Depth maps are always stored as JPEG (see resolve_depth_path), so
            # use maximal 0/255 contrast and tolerant assertions to avoid
            # lossy-compression false failures.
            depth = Image.new("RGB", (2, 2))
            depth.putpixel((0, 0), (0, 0, 0))
            depth.putpixel((1, 0), (255, 0, 0))
            depth.putpixel((0, 1), (0, 0, 0))
            depth.putpixel((1, 1), (255, 0, 0))
            depth.save(depth_path, quality=95)

            manifest = root / "train.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "image_path": str(rgb_path),
                        "relative_dir": "seq/ep",
                        "source": "recon",
                        "instruction": "turn left",
                        "actions": [[1.0, 0.0, 0.0]],
                        "poses_norm": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            processor = FakeProcessor()
            dataset = LCVNDataset(
                manifest,
                processor,
                mode="head_b",
                image_size=2,
                mirror_prob=1.0,
                depth_root=depth_root,
                depth_image_size=2,
            )
            with patch(
                "worldnav.data.lcvn_dataset.torch.rand",
                return_value=torch.tensor(0.0),
            ):
                dataset[0]

            self.assertEqual(len(processor.images), 2)
            self.assertEqual(processor.images[0].getpixel((0, 0)), (0, 255, 0))
            mirrored_depth = processor.images[1].getpixel((0, 0))
            self.assertGreater(mirrored_depth[0], 128)
            self.assertLess(mirrored_depth[1], 64)
            self.assertLess(mirrored_depth[2], 64)


if __name__ == "__main__":
    unittest.main()
