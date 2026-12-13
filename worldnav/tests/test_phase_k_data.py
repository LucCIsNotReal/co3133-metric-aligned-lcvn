from __future__ import annotations

import json
import pickle
import subprocess
import sys
import tarfile
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HAS_TORCH = find_spec("torch") is not None


def _make_tar_with_future_frames(tar_path: Path, *, frame_count: int = 9) -> Path:
    fixture = tar_path.parent / "fixture"
    episode_dir = fixture / "val_seen" / "recon" / "sceneA" / "jackal_001"
    episode_dir.mkdir(parents=True, exist_ok=True)

    # 0.jpg (main)
    Image.new("RGB", (32, 24), color=(10, 20, 30)).save(episode_dir / "0.jpg", format="JPEG")
    # Future frames 1..frame_count with distinct colors/sizes to verify resize.
    for i in range(1, frame_count + 1):
        img = Image.new("RGB", (64 + i, 48 + i), color=(i * 10 % 255, 40, 80))
        img.save(episode_dir / f"{i}.jpg", format="JPEG")

    payload = {
        "position": [[0.2 * i, 0.0] for i in range(8)],
        "yaw": [0.01 * i for i in range(8)],
        "instruction": "Go forward then stop",
    }
    with (episode_dir / "traj_data.pkl").open("wb") as handle:
        pickle.dump(payload, handle)

    with tarfile.open(tar_path, "w") as archive:
        for path in sorted(fixture.rglob("*")):
            if path.is_file():
                archive.add(path, arcname=str(path.relative_to(fixture)))
    return tar_path


class PhaseKPrepareTests(unittest.TestCase):
    def test_prepare_extracts_future_frames_and_manifest_fields(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tar_path = _make_tar_with_future_frames(root / "val_seen.tar", frame_count=8)
            out_root = root / "extracted"
            manifest = root / "manifest.jsonl"

            cmd = [
                sys.executable,
                str(ROOT / "worldnav" / "data" / "prepare_lcvn.py"),
                "--tar",
                str(tar_path),
                "--split",
                "val_seen",
                "--output-root",
                str(out_root),
                "--manifest",
                str(manifest),
                "--extract-future-frames",
                "--num-future-frames",
                "4",
                "--future-image-size",
                "168",
            ]
            subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)

            rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 1)
            row = rows[0]

            future_paths = row["future_image_paths"]
            future_steps = row["future_step_indices"]
            self.assertEqual(len(future_paths), 4)
            self.assertEqual(len(future_steps), 4)

            for rel in future_paths:
                p = Path(rel)
                self.assertTrue(p.exists(), f"missing future frame: {p}")
                with Image.open(p) as img:
                    self.assertEqual(img.size, (168, 168))

            # 8 available future frames (1..8): 25/50/75/100% of the sequence.
            # With round(0.25/0.5/0.75/1.0 * 7) this selects positions 2,4,5,7 -> frames 3,5,6,8.
            # Step indices are frame_number-1 clamped to [0, T-1], T=8 => [2,4,5,7].
            self.assertEqual(future_steps, [2, 4, 5, 7])

            # Main image remains original resolution (not resized to 168).
            with Image.open(row["image_path"]) as img0:
                self.assertEqual(img0.size, (32, 24))

    def test_prepare_backward_compat_without_future_flag(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tar_path = _make_tar_with_future_frames(root / "val_seen.tar", frame_count=4)
            out_root = root / "extracted"
            manifest = root / "manifest.jsonl"

            cmd = [
                sys.executable,
                str(ROOT / "worldnav" / "data" / "prepare_lcvn.py"),
                "--tar",
                str(tar_path),
                "--split",
                "val_seen",
                "--output-root",
                str(out_root),
                "--manifest",
                str(manifest),
            ]
            subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)

            rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["future_image_paths"], [])
            self.assertEqual(row["future_step_indices"], [])
            self.assertFalse((out_root / "val_seen" / "recon" / "sceneA" / "jackal_001" / "future_0.jpg").exists())

    def test_prepare_short_trajectory_repeats_last_future_frame(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            tar_path = _make_tar_with_future_frames(root / "val_seen.tar", frame_count=2)
            out_root = root / "extracted"
            manifest = root / "manifest.jsonl"

            cmd = [
                sys.executable,
                str(ROOT / "worldnav" / "data" / "prepare_lcvn.py"),
                "--tar",
                str(tar_path),
                "--split",
                "val_seen",
                "--output-root",
                str(out_root),
                "--manifest",
                str(manifest),
                "--extract-future-frames",
                "--num-future-frames",
                "4",
                "--future-image-size",
                "168",
            ]
            subprocess.run(cmd, cwd=ROOT, check=True, capture_output=True, text=True)

            row = json.loads(manifest.read_text(encoding="utf-8").strip().splitlines()[0])
            self.assertEqual(len(row["future_image_paths"]), 4)
            # Available future frames 1,2 -> 25/50/75/100% selection repeats to fill 4
            # selected frame numbers are [1,1,2,2] => step indices [0,0,1,1]
            self.assertEqual(row["future_step_indices"], [0, 0, 1, 1])


@unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
class PhaseKDatasetTests(unittest.TestCase):
    def test_dataset_returns_future_tensors_and_mirrors_all_images(self):
        import torch
        from unittest.mock import patch

        from worldnav.data.lcvn_dataset import LCVNDataCollator, LCVNDataset

        class FakeImageProcessor:
            def __call__(self, images=None, return_tensors=None):
                # Encode each image into a deterministic 1x4 token vector based on top-left pixel sum.
                vals = []
                for img in images:
                    r, g, b = img.getpixel((0, 0))[:3]
                    vals.append(float(r + g + b))
                pixel_values = torch.tensor(vals, dtype=torch.float32).unsqueeze(1).repeat(1, 4)
                image_grid_thw = torch.tensor([[1, 1, 4] for _ in images], dtype=torch.long)
                return {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw}

        class FakeTokenizer:
            pad_token_id = 0
            eos_token_id = 2

            def __call__(self, text, add_special_tokens=False, return_tensors="pt"):
                # Minimal deterministic tokenization.
                n = max(1, len(text.split()))
                return {"input_ids": torch.arange(1, n + 1, dtype=torch.long).unsqueeze(0)}

        class FakeProcessor:
            def __init__(self):
                self.image_processor = FakeImageProcessor()
                self.tokenizer = FakeTokenizer()
                self.last_prompt_images = None

            def apply_chat_template(self, messages, **kwargs):
                return "prompt"

            def __call__(self, text=None, images=None, return_tensors=None):
                self.last_prompt_images = list(images or [])
                # Prompt image encoding (RGB [+ depth]) uses same fake encoding.
                enc = self.image_processor(images=images, return_tensors=return_tensors)
                return {
                    "input_ids": torch.tensor([[11, 12]], dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1]], dtype=torch.long),
                    "pixel_values": enc["pixel_values"],
                    "image_grid_thw": enc["image_grid_thw"],
                }

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rgb_path = root / "rgb.png"
            rgb = Image.new("RGB", (2, 2), color=(0, 0, 0))
            rgb.putpixel((0, 0), (255, 0, 0))
            rgb.putpixel((1, 0), (0, 255, 0))
            rgb.putpixel((0, 1), (0, 0, 255))
            rgb.putpixel((1, 1), (255, 255, 255))
            rgb.save(rgb_path)

            fut_dir = root / "fut"
            fut_dir.mkdir()
            future_paths = []
            # Distinct top-left pixels so mirror is observable.
            # Use PNG to avoid JPEG compression artifacts in this unit test.
            colors = [(10, 0, 0), (20, 0, 0), (30, 0, 0), (40, 0, 0)]
            for i, color in enumerate(colors):
                p = fut_dir / f"future_{i}.png"
                img = Image.new("RGB", (2, 2), color=(0, 0, 0))
                img.putpixel((0, 0), color)
                img.putpixel((1, 0), (200, 200, 200))
                img.putpixel((0, 1), (1, 1, 1))
                img.putpixel((1, 1), (2, 2, 2))
                img.save(p, format="PNG")
                future_paths.append(str(p))

            manifest = root / "manifest.jsonl"
            row = {
                "image_path": str(rgb_path),
                "source": "recon",
                "instruction": "turn left then go right",
                "actions": [[1.0, 0.0, 0.0]],
                "poses_norm": [[0.0, 0.0, 0.0], [1.0, 0.5, 0.1], [2.0, 1.0, 0.2]],
                "future_image_paths": future_paths,
                "future_step_indices": [1, 2, 3, 4],
            }
            manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")

            processor = FakeProcessor()
            dataset = LCVNDataset(
                manifest,
                processor,
                mode="head_b",
                image_size=2,
                mirror_prob=1.0,
                use_future_frames=True,
                num_future_frames=4,
                future_image_size=2,
            )
            with patch("worldnav.data.lcvn_dataset.torch.rand", return_value=torch.tensor(0.0)):
                item = dataset[0]

            # Prompt/main image mirrored: original top-left (255,0,0) should move to top-right.
            self.assertEqual(processor.last_prompt_images[0].getpixel((0, 0)), (0, 255, 0))

            # Future tensors present and shaped as expected (4 frames * token rows).
            self.assertIn("future_pixel_values", item)
            self.assertIn("future_image_grid_thw", item)
            self.assertEqual(tuple(item["future_pixel_values"].shape), (4, 4))
            self.assertEqual(tuple(item["future_image_grid_thw"].shape), (4, 3))
            self.assertTrue(torch.equal(item["future_step_indices"], torch.tensor([1, 2, 3, 4])))
            self.assertTrue(torch.equal(item["future_valid"], torch.ones(4)))

            # Mirroring should affect future frames too. Our fake encoding stores sum(top-left pixel)
            # in pixel_values[:, 0]; original top-left sums were 10,20,30,40 but after mirror top-left
            # becomes (200,200,200)=600 for all frames in this fixture.
            self.assertTrue(torch.allclose(item["future_pixel_values"][:, 0], torch.full((4,), 600.0)))

            # Collator should batch future fields cleanly.
            collate = LCVNDataCollator(processor.tokenizer, mode="head_b")
            batch = collate([item, item])
            self.assertEqual(tuple(batch["future_pixel_values"].shape), (8, 4))
            self.assertEqual(tuple(batch["future_image_grid_thw"].shape), (8, 3))
            self.assertEqual(tuple(batch["future_step_indices"].shape), (2, 4))
            self.assertEqual(tuple(batch["future_valid"].shape), (2, 4))

    def test_dataset_backward_compat_without_future_frames(self):
        import torch
        from unittest.mock import patch

        from worldnav.data.lcvn_dataset import LCVNDataCollator, LCVNDataset

        class FakeImageProcessor:
            def __call__(self, images=None, return_tensors=None):
                pixel_values = torch.zeros((len(images), 4), dtype=torch.float32)
                image_grid_thw = torch.tensor([[1, 1, 4] for _ in images], dtype=torch.long)
                return {"pixel_values": pixel_values, "image_grid_thw": image_grid_thw}

        class FakeTokenizer:
            pad_token_id = 0
            eos_token_id = 2

        class FakeProcessor:
            def __init__(self):
                self.image_processor = FakeImageProcessor()
                self.tokenizer = FakeTokenizer()

            def apply_chat_template(self, messages, **kwargs):
                return "prompt"

            def __call__(self, text=None, images=None, return_tensors=None):
                enc = self.image_processor(images=images, return_tensors=return_tensors)
                return {
                    "input_ids": torch.tensor([[11, 12]], dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1]], dtype=torch.long),
                    "pixel_values": enc["pixel_values"],
                    "image_grid_thw": enc["image_grid_thw"],
                }

        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            rgb_path = root / "rgb.png"
            Image.new("RGB", (2, 2), color=(255, 0, 0)).save(rgb_path)
            manifest = root / "manifest.jsonl"
            manifest.write_text(
                json.dumps(
                    {
                        "image_path": str(rgb_path),
                        "source": "recon",
                        "instruction": "go",
                        "actions": [[1.0, 0.0, 0.0]],
                        "poses_norm": [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            dataset = LCVNDataset(manifest, FakeProcessor(), mode="head_b", image_size=2)
            with patch("worldnav.data.lcvn_dataset.torch.rand", return_value=torch.tensor(0.0)):
                item = dataset[0]
            self.assertNotIn("future_pixel_values", item)
            batch = LCVNDataCollator(FakeTokenizer(), mode="head_b")([item, item])
            self.assertNotIn("future_pixel_values", batch)


if __name__ == "__main__":
    unittest.main()
