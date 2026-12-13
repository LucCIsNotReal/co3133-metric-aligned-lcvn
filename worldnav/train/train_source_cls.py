"""Train the image-based source classifier used for hidden-source test episodes."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from worldnav.data.lcvn_dataset import load_manifest_rows
from worldnav.models.source_cls import (
    SourceClassifier,
    build_transform,
)
from worldnav.models.source_labels import SOURCE_CLASSES, source_to_index


class SourceImageDataset(Dataset):
    """Manifest image rows labeled with their LCVN source."""

    def __init__(self, rows: list[dict], transform) -> None:
        self.rows = [row for row in rows if row.get("image_path")]
        self.transform = transform
        if not self.rows:
            raise ValueError("no rows with image_path")

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        with Image.open(row["image_path"]) as handle:
            image = handle.convert("RGB")
        tensor = self.transform(image)
        target = source_to_index(row.get("source"))
        return tensor, target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--val-manifest", type=Path, default=None)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--val-limit", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true")
    return parser.parse_args()


def run_epoch(model, loader, criterion, optimizer, device, train: bool):
    model.train(train)
    total_loss = 0.0
    total_correct = 0
    total_count = 0
    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, targets)
            if train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
        total_loss += float(loss.detach()) * images.shape[0]
        total_correct += int((logits.argmax(dim=-1) == targets).sum())
        total_count += images.shape[0]
    return {
        "loss": total_loss / max(total_count, 1),
        "accuracy": total_correct / max(total_count, 1),
        "count": total_count,
    }


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    train_rows = load_manifest_rows(
        args.manifest,
        limit=args.limit,
        require_actions=False,
        require_image=True,
    )
    train_dataset = SourceImageDataset(
        train_rows, build_transform(args.image_size, train=True)
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    val_loader = None
    if args.val_manifest is not None:
        val_rows = load_manifest_rows(
            args.val_manifest,
            limit=args.val_limit,
            require_actions=False,
            require_image=True,
        )
        val_dataset = SourceImageDataset(
            val_rows, build_transform(args.image_size, train=False)
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=True,
        )

    model = SourceClassifier(
        num_classes=len(SOURCE_CLASSES),
        pretrained=not args.no_pretrained,
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(args.epochs, 1)
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0
    history = []
    for epoch in range(args.epochs):
        train_metrics = run_epoch(
            model, train_loader, criterion, optimizer, device, train=True
        )
        scheduler.step()
        record = {"epoch": epoch + 1, "train": train_metrics}
        if val_loader is not None:
            val_metrics = run_epoch(
                model, val_loader, criterion, optimizer, device, train=False
            )
            record["val"] = val_metrics
            if val_metrics["accuracy"] > best_accuracy:
                best_accuracy = val_metrics["accuracy"]
                torch.save(
                    {
                        "state_dict": model.state_dict(),
                        "classes": list(SOURCE_CLASSES),
                        "image_size": args.image_size,
                        "accuracy": best_accuracy,
                    },
                    args.output_dir / "source_cls.pt",
                )
        else:
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "classes": list(SOURCE_CLASSES),
                    "image_size": args.image_size,
                    "accuracy": train_metrics["accuracy"],
                },
                args.output_dir / "source_cls.pt",
            )
        history.append(record)
        print(json.dumps(record))

    (args.output_dir / "source_cls_history.json").write_text(
        json.dumps(history, indent=2), encoding="utf-8"
    )
    print(json.dumps({"saved": str(args.output_dir / "source_cls.pt")}))


if __name__ == "__main__":
    main()
