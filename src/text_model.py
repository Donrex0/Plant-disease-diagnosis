"""
DistilBERT text branch for symptom descriptions.

Phase 4 command:

    python -m src.text_model --test
"""
from __future__ import annotations

import argparse

import torch
from torch import nn
from transformers import DistilBertModel, DistilBertTokenizerFast

from . import config


class DistilBertTextEncoder(nn.Module):
    """DistilBERT encoder returning the first-token ([CLS]-position) embedding."""

    def __init__(
        self,
        model_name: str = config.TEXT_MODEL_NAME,
        freeze: bool = True,
        unfreeze_last_n_layers: int = 2,
    ) -> None:
        super().__init__()
        self.model_name = model_name
        self.bert = DistilBertModel.from_pretrained(model_name)
        self.hidden_size = int(self.bert.config.dim)
        if freeze:
            self.freeze_all_layers()
            if unfreeze_last_n_layers > 0:
                self.unfreeze_last_layers(unfreeze_last_n_layers)

    def freeze_all_layers(self) -> None:
        for param in self.bert.parameters():
            param.requires_grad = False

    def unfreeze_last_layers(self, n_layers: int = 2) -> None:
        layers = self.bert.transformer.layer
        n_layers = min(max(int(n_layers), 0), len(layers))
        for layer in layers[-n_layers:]:
            for param in layer.parameters():
                param.requires_grad = True

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_embedding = outputs.last_hidden_state[:, 0, :]
        return cls_embedding


def get_tokenizer(model_name: str = config.TEXT_MODEL_NAME) -> DistilBertTokenizerFast:
    return DistilBertTokenizerFast.from_pretrained(model_name)


def tokenize_texts(texts: list[str], tokenizer=None, device: torch.device | str | None = None):
    tokenizer = tokenizer or get_tokenizer()
    encoded = tokenizer(
        texts,
        padding="max_length",
        truncation=True,
        max_length=config.MAX_TEXT_LENGTH,
        return_tensors="pt",
    )
    if device is not None:
        encoded = {key: value.to(device) for key, value in encoded.items()}
    return encoded


def test_embedding_extraction() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = get_tokenizer()
    encoder = DistilBertTextEncoder(freeze=True, unfreeze_last_n_layers=2).to(device)
    encoder.eval()
    sample_texts = [
        config.SYMPTOM_TEMPLATES["Tomato Early Blight"][0],
        config.SYMPTOM_TEMPLATES["Tomato Healthy"][0],
    ]
    encoded = tokenize_texts(sample_texts, tokenizer=tokenizer, device=device)
    with torch.no_grad():
        embeddings = encoder(encoded["input_ids"], encoded["attention_mask"])
    trainable_params = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in encoder.parameters())
    print("DistilBERT text embedding test")
    print(f"Device: {device}")
    print(f"Embedding shape: {tuple(embeddings.shape)}")
    print(f"Expected feature dim: 768, actual: {embeddings.shape[-1]}")
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 4 DistilBERT text branch utilities.")
    parser.add_argument("--test", action="store_true", help="Run sample tokenization and embedding extraction.")
    args = parser.parse_args()
    if args.test:
        test_embedding_extraction()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
