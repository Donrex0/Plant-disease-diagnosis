"""
EfficientNet image branch and image-only classifiers.

Phase 3 uses EfficientNet-B3 as the main baseline. The optional comparison
experiment can use EfficientNet-B4 with the same interface.
"""
from __future__ import annotations

import torch
from torch import nn
from torchvision import models

from . import config


def _build_torchvision_efficientnet(model_name: str = "efficientnet_b3", pretrained: bool = True):
    model_name = model_name.lower()
    if model_name in {"efficientnet_b3", "b3", "efficientnet-b3"}:
        weights = models.EfficientNet_B3_Weights.DEFAULT if pretrained else None
        return models.efficientnet_b3(weights=weights), "efficientnet_b3"
    if model_name in {"efficientnet_b4", "b4", "efficientnet-b4"}:
        weights = models.EfficientNet_B4_Weights.DEFAULT if pretrained else None
        return models.efficientnet_b4(weights=weights), "efficientnet_b4"
    raise ValueError("model_name must be 'efficientnet_b3' or 'efficientnet_b4'.")


class EfficientNetFeatureExtractor(nn.Module):
    """Torchvision EfficientNet feature extractor returning pooled feature vectors."""

    def __init__(self, model_name: str = "efficientnet_b3", pretrained: bool = True) -> None:
        super().__init__()
        backbone, canonical_name = _build_torchvision_efficientnet(model_name, pretrained=pretrained)
        self.model_name = canonical_name
        self.features = backbone.features
        self.avgpool = backbone.avgpool
        self.feature_dim = int(backbone.classifier[1].in_features)
        self.target_layer = self.features[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x


class EfficientNetImageClassifier(nn.Module):
    """Image-only EfficientNet classifier for five tomato classes."""

    def __init__(
        self,
        num_classes: int = config.NUM_CLASSES,
        model_name: str = "efficientnet_b3",
        pretrained: bool = True,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.feature_extractor = EfficientNetFeatureExtractor(model_name=model_name, pretrained=pretrained)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.feature_extractor.feature_dim, num_classes)

    @property
    def feature_dim(self) -> int:
        return self.feature_extractor.feature_dim

    def forward_features(self, image: torch.Tensor) -> torch.Tensor:
        return self.feature_extractor(image)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        features = self.forward_features(image)
        logits = self.classifier(self.dropout(features))
        return logits

    def get_gradcam_target_layer(self):
        return self.feature_extractor.target_layer


def build_image_model(
    model_name: str = "efficientnet_b3",
    num_classes: int = config.NUM_CLASSES,
    pretrained: bool = True,
    dropout: float = 0.3,
) -> EfficientNetImageClassifier:
    return EfficientNetImageClassifier(
        num_classes=num_classes,
        model_name=model_name,
        pretrained=pretrained,
        dropout=dropout,
    )


def load_image_checkpoint(
    checkpoint_path: str,
    model_name: str = "efficientnet_b3",
    device: torch.device | str = "cpu",
) -> EfficientNetImageClassifier:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    ckpt_model_name = checkpoint.get("model_name") or checkpoint.get("model_type") or model_name
    if "b4" in str(ckpt_model_name).lower():
        model_name = "efficientnet_b4"
    model = build_image_model(model_name=model_name, pretrained=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    model = build_image_model("efficientnet_b3", pretrained=False)
    dummy = torch.randn(2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    with torch.no_grad():
        out = model(dummy)
    print(model)
    print(f"Feature dim: {model.feature_dim}")
    print(f"Output shape: {tuple(out.shape)}")
