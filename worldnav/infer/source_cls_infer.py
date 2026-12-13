"""Fill a manifest's source field with a trained source classifier."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch.utils.data import DataLoader, Dataset

from worldnav.data.lcvn_dataset import load_image, load_manifest_rows
from worldnav.models.source_cls import SourceClassifier, build_transform
from worldnav.models.source_labels import SOURCE_CLASSES


class _ImageDataset(Dataset):
    def __init__(self, rows: list[dict], transform, image_size: int) -> None:
        self.rows = rows
        self.transform = transform
        self.image_size = int(image_size)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        image = load_image(self.rows[index]["image_path"], self.image_size)
        return self.transform(image), index


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--no-bf16", action="store_true")
    return parser.parse_args()


def load_classifier(checkpoint_path: Path, device: torch.device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    classes = list(checkpoint.get("classes", SOURCE_CLASSES))
    model = SourceClassifier(num_classes=len(classes), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    image_size = int(checkpoint.get("image_size", 224))
    return model, classes, image_size


def main() -> None:
    args = parse_args()
    rows = load_manifest_rows(
        args.manifest, limit=0, require_actions=False, require_image=True
    )
    if args.start:
        rows = rows[args.start :]
    if args.limit:
        rows = rows[: args.limit]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, classes, checkpoint_image_size = load_classifier(
        args.checkpoint, device
    )
    image_size = int(args.image_size or checkpoint_image_size)
    transform = build_transform(image_size=image_size, train=False)
    dataset = _ImageDataset(rows, transform, image_size)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )

    predictions: list[dict | None] = [None] * len(rows)
    correct = 0
    labeled = 0
    use_bf16 = device.type == "cuda" and not args.no_bf16
    with torch.inference_mode():
        for pixel_values, indices in loader:
            pixel_values = pixel_values.to(device, non_blocking=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16,
            ):
                logits = model(pixel_values)
            probs = torch.softmax(logits.float(), dim=-1).cpu()
            confidences, best = probs.max(dim=-1)
            for row_index, best_index, confidence, prob_row in zip(
                indices.tolist(),
                best.tolist(),
                confidences.tolist(),
                probs.tolist(),
            ):
                row = dict(rows[row_index])
                source = classes[best_index]
                row["source"] = source
                row["source_confidence"] = float(confidence)
                row["source_probs"] = {
                    classes[index]: float(value)
                    for index, value in enumerate(prob_row)
                }
                predictions[row_index] = row
                gold = str(rows[row_index].get("source", "")).lower()
                if gold in classes:
                    labeled += 1
                    correct += int(gold == source)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in predictions:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    summary = {
        "episodes": len(rows),
        "output": str(args.output),
        "device": str(device),
        "checkpoint": str(args.checkpoint),
    }
    if labeled:
        summary["labeled"] = labeled
        summary["accuracy"] = correct / labeled
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
