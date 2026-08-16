"""
Trained binary plant/non-plant safety-gate classifier.

Two earlier approaches to "is this even a plant photo" were tested and both failed in
practice: (1) a classical color+edge heuristic (src/leaf_roi.py) whose Otsu-relative
thresholding flags roughly half of *any* image's pixels as "vegetation-colored"
regardless of whether the image is actually green, and (2) zero-shot keyword matching
against a general ImageNet classifier's top-5 labels, whose raw confidence turned out
not to separate real leaf photos from ordinary photos of cars, charts, or people at all
(calibration showed OOD confidences from 0.26 up to 1.00 -- fully overlapping the
in-distribution range). Both let clearly non-plant photos through.

This module instead fine-tunes a dedicated binary classifier:
  - Positive class ("plant"): real leaf photos from PlantVillage (data/processed/
    multicrop_split_manifest.csv), the same images used to train the multi-crop
    disease model.
  - Negative class ("not plant"): CIFAR-100 images, with the plant-related fine
    labels (flowers, trees, fruit/vegetables) excluded so the negative class isn't
    contaminated with actual plant photos.

Commands:
    python -u -m src.plant_classifier --train --epochs 4 --batch-size 32
    python -u -m src.plant_classifier --evaluate
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.datasets import CIFAR100
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from . import config
from .utils import get_device, save_json, seed_worker, set_seed

PLANT_GATE_CHECKPOINT = config.CHECKPOINTS_DIR / "best_plant_gate_binary_model.pth"
PLANT_GATE_CIFAR_ROOT = config.RAW_DATA_DIR / "cifar100"
MULTICROP_MANIFEST = config.PROCESSED_DATA_DIR / "multicrop_split_manifest.csv"

# CIFAR-100 fine labels that are themselves plants -- excluded from the "not plant"
# class so the negative set isn't contaminated with actual plant photos.
_CIFAR100_PLANT_LABELS = {
    "orchid", "poppy", "rose", "sunflower", "tulip",
    "apple", "mushroom", "orange", "pear", "sweet_pepper",
    "maple_tree", "oak_tree", "palm_tree", "pine_tree", "willow_tree",
}

IMAGE_SIZE = 224
_NORMALIZE = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    _NORMALIZE,
])
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    _NORMALIZE,
])


class PlantGateDataset(Dataset):
    """image_path/pil-image + binary label (1=plant, 0=not plant), unified across a
    PlantVillage image-path list and a CIFAR-100 in-memory split."""

    def __init__(self, positive_paths: list[str], negative_images: list[Image.Image], transform):
        self.items: list[tuple[str | Image.Image, int]] = [(p, 1) for p in positive_paths] + [(im, 0) for im in negative_images]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        item, label = self.items[idx]
        image = Image.open(item).convert("RGB") if isinstance(item, str) else item.convert("RGB")
        return self.transform(image), label


def _sample_positive_paths(split: str, n: int, seed: int) -> list[str]:
    df = pd.read_csv(MULTICROP_MANIFEST)
    df = df[df["split"] == split]
    n = min(n, len(df))
    rng = np.random.default_rng(seed)
    per_class = max(1, n // df["class_label"].nunique())
    parts = []
    for _label, group in df.groupby("class_label"):
        take = min(per_class, len(group))
        parts.append(group.sample(n=take, random_state=seed))
    sampled = pd.concat(parts)
    if len(sampled) > n:
        sampled = sampled.sample(n=n, random_state=seed)
    return sampled["image_path"].tolist()


def _load_cifar_negatives(train: bool, n: int, seed: int) -> list[Image.Image]:
    dataset = CIFAR100(root=str(PLANT_GATE_CIFAR_ROOT), train=train, download=True)
    allowed_labels = {i for i, c in enumerate(dataset.classes) if c not in _CIFAR100_PLANT_LABELS}
    candidate_indices = [i for i, label in enumerate(dataset.targets) if label in allowed_labels]
    rng = np.random.default_rng(seed)
    chosen = rng.choice(candidate_indices, size=min(n, len(candidate_indices)), replace=False)
    return [dataset[int(i)][0].convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)) for i in chosen]


def build_model() -> nn.Module:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 2)
    return model


@dataclass
class TrainConfig:
    epochs: int = 4
    batch_size: int = 32
    num_workers: int = 4
    lr: float = 3e-4
    n_train_pos: int = 4000
    n_train_neg: int = 4000
    n_val_pos: int = 500
    n_val_neg: int = 500


def train(cfg: TrainConfig, seed: int = config.SEED) -> dict:
    set_seed(seed)
    device = get_device()
    config.ensure_project_dirs()

    print("Sampling positive (plant) images from the multi-crop manifest...")
    train_pos = _sample_positive_paths("train", cfg.n_train_pos, seed)
    val_pos = _sample_positive_paths("val", cfg.n_val_pos, seed)
    print(f"  train positives: {len(train_pos)} | val positives: {len(val_pos)}")

    print("Loading CIFAR-100 negative (not-plant) images (downloads on first run)...")
    train_neg = _load_cifar_negatives(train=True, n=cfg.n_train_neg, seed=seed)
    val_neg = _load_cifar_negatives(train=False, n=cfg.n_val_neg, seed=seed)
    print(f"  train negatives: {len(train_neg)} | val negatives: {len(val_neg)}")

    train_ds = PlantGateDataset(train_pos, train_neg, TRAIN_TRANSFORM)
    val_ds = PlantGateDataset(val_pos, val_neg, EVAL_TRANSFORM)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=cfg.num_workers, worker_init_fn=seed_worker)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, worker_init_fn=seed_worker)

    model = build_model().to(device)
    optimizer = AdamW(model.parameters(), lr=cfg.lr)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    history = []
    for epoch in range(1, cfg.epochs + 1):
        t0 = time.time()
        model.train()
        train_loss, train_correct, train_n = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * images.size(0)
            train_correct += (logits.argmax(1) == labels).sum().item()
            train_n += images.size(0)

        model.eval()
        val_loss, val_correct, val_n = 0.0, 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                logits = model(images)
                loss = criterion(logits, labels)
                val_loss += loss.item() * images.size(0)
                val_correct += (logits.argmax(1) == labels).sum().item()
                val_n += images.size(0)

        train_acc, val_acc = train_correct / train_n, val_correct / val_n
        elapsed = time.time() - t0
        print(f"Epoch {epoch}/{cfg.epochs} | train_loss={train_loss/train_n:.4f} train_acc={train_acc:.4f} "
              f"| val_loss={val_loss/val_n:.4f} val_acc={val_acc:.4f} | {elapsed:.1f}s")
        history.append({"epoch": epoch, "train_loss": train_loss/train_n, "train_acc": train_acc, "val_loss": val_loss/val_n, "val_acc": val_acc})

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            PLANT_GATE_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model_state_dict": model.state_dict(), "val_acc": val_acc, "epoch": epoch, "image_size": IMAGE_SIZE}, PLANT_GATE_CHECKPOINT)
            print(f"  Saved new best checkpoint (val_acc={val_acc:.4f}) -> {PLANT_GATE_CHECKPOINT}")

    save_json({"history": history, "best_val_acc": best_val_acc, "config": cfg.__dict__}, config.REPORTS_DIR / "plant_gate_training_summary.json")
    return {"best_val_acc": best_val_acc, "history": history}


def load_plant_gate_classifier(device: torch.device | str | None = None):
    device = device or get_device()
    model = build_model()
    checkpoint = torch.load(PLANT_GATE_CHECKPOINT, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device).eval()
    return model


def predict_is_plant(image: Image.Image, model: nn.Module, device: torch.device | str) -> dict:
    tensor = EVAL_TRANSFORM(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    plant_prob = float(probs[1])
    return {"plant_prob": plant_prob, "not_plant_prob": float(probs[0])}


def evaluate_on_holdout(seed: int = config.SEED, n_pos: int = 500, n_neg: int = 500) -> dict:
    device = get_device()
    model = load_plant_gate_classifier(device)
    test_pos = _sample_positive_paths("test", n_pos, seed)
    test_neg = _load_cifar_negatives(train=False, n=n_neg, seed=seed + 1)  # different draw than val
    correct, total = 0, 0
    for p in test_pos:
        pred = predict_is_plant(Image.open(p).convert("RGB"), model, device)
        correct += int(pred["plant_prob"] >= 0.5)
        total += 1
    pos_acc = correct / max(total, 1)
    correct2, total2 = 0, 0
    for im in test_neg:
        pred = predict_is_plant(im, model, device)
        correct2 += int(pred["plant_prob"] < 0.5)
        total2 += 1
    neg_acc = correct2 / max(total2, 1)
    result = {"held_out_plant_recall": pos_acc, "held_out_nonplant_recall": neg_acc, "n_pos": total, "n_neg": total2}
    print(result)
    return result


def main():
    parser = argparse.ArgumentParser(description="Train/evaluate the binary plant/non-plant safety-gate classifier.")
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    if args.train:
        train(TrainConfig(epochs=args.epochs, batch_size=args.batch_size, num_workers=args.num_workers))
    if args.evaluate:
        evaluate_on_holdout()


if __name__ == "__main__":
    main()
