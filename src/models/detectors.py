"""Standardized detector factory for Xception, EfficientNet-B4, and MesoNet.

All detectors expose a uniform interface returning logits or `fake`-class
probabilities (`predict_proba`) for 224x224 RGB input tensors.
"""

from __future__ import annotations

import argparse
from typing import List, Optional

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]

try:
    import timm
except ImportError:  # pragma: no cover
    timm = None  # type: ignore[assignment]


SUPPORTED_MODELS = ("xception", "efficientnet_b4", "mesonet")


def _require_torch() -> None:
    if torch is None or nn is None:
        raise ImportError(
            "PyTorch is required to instantiate detector models. "
            "Install dependencies from requirements.txt."
        )


if nn is not None:

    class MesoNet4(nn.Module):
        """Compact Meso-4 CNN architecture for binary face-swap detection."""

        def __init__(self, num_classes: int = 1) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(3, 8, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(8),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(8, 8, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm2d(8),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(8, 16, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(2, 2),
                nn.Conv2d(16, 16, kernel_size=5, padding=2, bias=False),
                nn.BatchNorm2d(16),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(4, 4),
            )
            self.classifier = nn.Sequential(
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
                nn.Dropout(0.5),
                nn.Linear(16, 16),
                nn.LeakyReLU(0.1, inplace=True),
                nn.Dropout(0.5),
                nn.Linear(16, num_classes),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.classifier(self.features(x))

    class DeepfakeDetector(nn.Module):
        """Unified wrapper returning binary logits and fake-class probabilities."""

        def __init__(self, backbone: nn.Module, name: str) -> None:
            super().__init__()
            self.backbone = backbone
            self.name = name

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            return self.backbone(x)

        @torch.no_grad()
        def predict_proba(self, x: "torch.Tensor") -> "torch.Tensor":
            """Return probability of class `fake` (label=1) with shape (B,)."""
            logits = self.forward(x).squeeze(-1)
            return torch.sigmoid(logits)

else:

    class MesoNet4:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            _require_torch()

    class DeepfakeDetector:  # type: ignore[no-redef]
        def __init__(self, *args, **kwargs) -> None:
            _require_torch()


def build_detector(
    model_name: str,
    pretrained: bool = True,
    num_classes: int = 1,
) -> DeepfakeDetector:
    """Instantiate a standardized deepfake detector by name.

    Args:
        model_name: One of 'xception', 'efficientnet_b4', 'mesonet'.
        pretrained: Whether to load ImageNet pretrained weights (for timm backbones).
        num_classes: Number of output logits (default 1 for binary BCEWithLogitsLoss).
    """
    _require_torch()
    key = model_name.lower()
    if key not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unsupported model '{model_name}'. Choose from {SUPPORTED_MODELS}."
        )

    if key == "mesonet":
        backbone = MesoNet4(num_classes=num_classes)
        return DeepfakeDetector(backbone=backbone, name=key)

    if timm is None:
        raise ImportError(
            f"timm is required to build '{key}'. Install dependencies from requirements.txt."
        )

    timm_name = "legacy_xception" if key == "xception" else "efficientnet_b4"
    backbone = timm.create_model(
        timm_name, pretrained=pretrained, num_classes=num_classes
    )
    return DeepfakeDetector(backbone=backbone, name=key)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments to verify detector construction and dummy forward pass."""
    parser = argparse.ArgumentParser(description="Verify detector model instantiation.")
    parser.add_argument(
        "--model",
        type=str,
        default="mesonet",
        choices=list(SUPPORTED_MODELS),
        help="Detector architecture name.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Disable pretrained weights.",
    )
    return parser.parse_args(argv)


def main() -> None:
    args = parse_args()
    detector = build_detector(args.model, pretrained=not args.no_pretrained)
    dummy = torch.zeros(2, 3, 224, 224)
    probs = detector.predict_proba(dummy)
    print(f"Built {detector.name} | output shape={tuple(probs.shape)}")


if __name__ == "__main__":
    main()
