"""Image-based source classifier for hidden-source test episodes."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from worldnav.models.source_labels import (
    INDEX_TO_SOURCE,
    SOURCE_CLASSES,
    source_to_index,
)

try:
    import torch
    import torch.nn as nn

    _HAS_TORCH = True
except ImportError:  # pragma: no cover - local CPU-only machine
    torch = None
    nn = None
    _HAS_TORCH = False


def _build_resnet18(num_classes: int, pretrained: bool, dropout: float):
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(float(dropout)),
        nn.Linear(in_features, int(num_classes)),
    )
    return model


def build_transform(image_size: int = 224, train: bool = False):
    """Build the torchvision transform used by the source classifier."""
    from torchvision import transforms

    if train:
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2
                ),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ]
    )


if _HAS_TORCH:

    class SourceClassifier(nn.Module):
        """ResNet-18 based six-way source classifier."""

        def __init__(
            self,
            num_classes: int = len(SOURCE_CLASSES),
            pretrained: bool = True,
            dropout: float = 0.1,
        ) -> None:
            super().__init__()
            self.num_classes = int(num_classes)
            self.backbone = _build_resnet18(
                self.num_classes, pretrained, dropout
            )

        def forward(self, pixel_values):
            return self.backbone(pixel_values)

    def predict_source(
        model: SourceClassifier,
        image: Image.Image | str | Path,
        transform=None,
        device: str | None = None,
    ) -> dict:
        """Predict the source name and class probabilities for one image."""
        if transform is None:
            transform = build_transform()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if not isinstance(image, Image.Image):
            with Image.open(image) as handle:
                image = handle.convert("RGB")
        else:
            image = image.convert("RGB")

        model.eval()
        with torch.no_grad():
            tensor = transform(image).unsqueeze(0).to(device)
            logits = model(tensor)
            probs = torch.softmax(logits, dim=-1)[0].detach().cpu()
        best = int(probs.argmax())
        return {
            "source": INDEX_TO_SOURCE.get(best, "lcvn"),
            "confidence": float(probs[best]),
            "probs": {
                INDEX_TO_SOURCE.get(index, "lcvn"): float(value)
                for index, value in enumerate(probs.tolist())
            },
        }

    def source_target_from_name(source: str) -> int:
        """Map a manifest source name to a classifier target index."""
        return source_to_index(source)

else:  # pragma: no cover - local CPU-only machine

    class SourceClassifier:
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for SourceClassifier")

    def predict_source(*args, **kwargs):
        raise ImportError("PyTorch is required for source prediction")
