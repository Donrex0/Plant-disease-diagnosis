"""
Feature-level fusion model: EfficientNet-B3 image features + DistilBERT text
features.
"""
from __future__ import annotations

import torch
from torch import nn

from . import config
from .image_model import EfficientNetFeatureExtractor
from .text_model import DistilBertTextEncoder


class MultimodalPlantDiseaseModel(nn.Module):
    """EfficientNet-B3 + DistilBERT feature-level concatenation classifier."""

    def __init__(
        self,
        num_classes: int = config.NUM_CLASSES,
        image_model_name: str = "efficientnet_b3",
        image_pretrained: bool = True,
        text_model_name: str = config.TEXT_MODEL_NAME,
        freeze_text: bool = True,
        unfreeze_last_text_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.image_model_name = image_model_name
        self.image_encoder = EfficientNetFeatureExtractor(model_name=image_model_name, pretrained=image_pretrained)
        self.text_encoder = DistilBertTextEncoder(
            model_name=text_model_name,
            freeze=freeze_text,
            unfreeze_last_n_layers=unfreeze_last_text_layers,
        )
        self.image_feature_dim = self.image_encoder.feature_dim
        self.text_feature_dim = self.text_encoder.hidden_size
        self.fusion_dim = self.image_feature_dim + self.text_feature_dim
        self.classifier = nn.Sequential(
            nn.Linear(self.fusion_dim, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward_features(
        self,
        image: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_features = self.image_encoder(image)
        text_features = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask)
        fused_features = torch.cat([image_features, text_features], dim=1)
        return image_features, text_features, fused_features

    def forward(self, image: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        _, _, fused_features = self.forward_features(image, input_ids, attention_mask)
        return self.classifier(fused_features)

    def get_gradcam_target_layer(self):
        return self.image_encoder.target_layer

    def load_image_branch_checkpoint(self, checkpoint_path: str, strict: bool = False) -> None:
        """Initialize the image encoder from a trained image-only checkpoint when available."""
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        state = checkpoint.get("model_state_dict", checkpoint)
        image_state = {
            key.replace("feature_extractor.", ""): value
            for key, value in state.items()
            if key.startswith("feature_extractor.")
        }
        missing, unexpected = self.image_encoder.load_state_dict(image_state, strict=strict)
        if missing:
            print(f"Image encoder missing keys when loading checkpoint: {missing[:5]} ...")
        if unexpected:
            print(f"Image encoder unexpected keys when loading checkpoint: {unexpected[:5]} ...")


def build_multimodal_model(
    num_classes: int = config.NUM_CLASSES,
    image_model_name: str = "efficientnet_b3",
    image_pretrained: bool = True,
    freeze_text: bool = True,
    unfreeze_last_text_layers: int = 2,
) -> MultimodalPlantDiseaseModel:
    return MultimodalPlantDiseaseModel(
        num_classes=num_classes,
        image_model_name=image_model_name,
        image_pretrained=image_pretrained,
        freeze_text=freeze_text,
        unfreeze_last_text_layers=unfreeze_last_text_layers,
    )


def load_multimodal_checkpoint(checkpoint_path: str, device: torch.device | str = "cpu") -> MultimodalPlantDiseaseModel:
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_multimodal_model(image_pretrained=False)
    state_dict = checkpoint.get("model_state_dict", checkpoint)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


if __name__ == "__main__":
    model = build_multimodal_model(image_pretrained=False)
    dummy_image = torch.randn(2, 3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    dummy_ids = torch.ones(2, config.MAX_TEXT_LENGTH, dtype=torch.long)
    dummy_mask = torch.ones(2, config.MAX_TEXT_LENGTH, dtype=torch.long)
    with torch.no_grad():
        out = model(dummy_image, dummy_ids, dummy_mask)
    print(model)
    print(f"Image feature dim: {model.image_feature_dim}")
    print(f"Text feature dim: {model.text_feature_dim}")
    print(f"Fusion dim: {model.fusion_dim}")
    print(f"Output shape: {tuple(out.shape)}")
