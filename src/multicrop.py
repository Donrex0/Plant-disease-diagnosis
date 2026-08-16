"""
Phase 10 multi-crop extension.

This keeps the completed tomato thesis pipeline intact and adds an optional
image-only multi-crop EfficientNet-B3 model.

Commands:
    python -u -m src.multicrop --prepare --plantvillage-root data/raw/PlantVillage --min-images 50
    python -u -m src.multicrop --train --epochs 20 --batch-size 32 --num-workers 4
    python -u -m src.multicrop --evaluate --batch-size 32
"""
from __future__ import annotations

import argparse
import json
import re
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from . import config
from .dataset import image_file_paths
from .image_model import build_image_model
from .utils import get_device, plot_confusion_matrix, plot_training_history, print_environment_info, print_gpu_summary, resolve_project_path, save_json, seed_worker, set_seed

MULTICROP_MANIFEST = config.PROCESSED_DATA_DIR / "multicrop_split_manifest.csv"
MULTICROP_CLASS_NAMES = config.PROCESSED_DATA_DIR / "multicrop_class_names.json"
MULTICROP_CHECKPOINT = config.CHECKPOINTS_DIR / "best_multicrop_image_model.pth"
MULTICROP_MODEL_TAG = "multicrop_image_efficientnet_b3"
CAMEROON_RELEVANT_PLANT_KEYWORDS = {"tomato", "corn", "maize", "potato", "pepper", "soybean", "bean", "squash"}


def normalize_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def folder_to_readable_label(folder_name: str) -> str:
    text = folder_name.replace("___", " ").replace("__", " ").replace("_", " ")
    text = re.sub(r"\s+", " ", text).strip().title()
    text = text.replace("Tomato Tomato", "Tomato").replace("Corn Maize", "Maize Corn").replace("Pepper Bell", "Bell Pepper")
    text = text.replace("Haunglongbing", "Huanglongbing")
    return text


def label_to_plant(label: str) -> str:
    low = label.lower()
    if low.startswith("maize corn"):
        return "Maize / Corn"
    if low.startswith("bell pepper"):
        return "Pepper / Bell pepper"
    return label.split()[0] if label.split() else "Unknown"


def discover_plantvillage_class_dirs(plantvillage_root: str | Path, min_images: int = 50, cameroon_relevant_only: bool = False) -> pd.DataFrame:
    root = resolve_project_path(plantvillage_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"PlantVillage root not found: {root}")
    candidates: list[dict[str, Any]] = []
    for directory in [p for p in root.rglob("*") if p.is_dir()]:
        paths = image_file_paths(directory)
        if len(paths) < min_images:
            continue
        label = folder_to_readable_label(directory.name)
        norm_label = normalize_text(label)
        if cameroon_relevant_only and not any(k in norm_label for k in CAMEROON_RELEVANT_PLANT_KEYWORDS):
            continue
        # Avoid selecting large parent directories that merely contain many class folders.
        direct_images = [p for p in directory.iterdir() if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS]
        if len(direct_images) < min_images and len(paths) > len(direct_images):
            continue
        candidates.append({"class_label": label, "source_class_folder": directory.name, "source_dir": str(directory), "image_count": len(paths)})
    if not candidates:
        raise RuntimeError("No PlantVillage class folders found. Check root path and --min-images.")
    df = pd.DataFrame(candidates).sort_values(["class_label", "image_count"], ascending=[True, False])
    rows = []
    for label, group in df.groupby("class_label", sort=True):
        group = group.copy()
        group["score"] = group["image_count"] + group["source_dir"].str.lower().str.contains("color").astype(int) * 100000
        rows.append(group.sort_values("score", ascending=False).iloc[0])
    return pd.DataFrame(rows).drop(columns=["score"], errors="ignore").sort_values("class_label").reset_index(drop=True)


def prepare_multicrop_manifest(plantvillage_root: str | Path, min_images: int = 50, cameroon_relevant_only: bool = False, seed: int = config.SEED):
    set_seed(seed)
    config.ensure_project_dirs()
    class_dirs = discover_plantvillage_class_dirs(plantvillage_root, min_images=min_images, cameroon_relevant_only=cameroon_relevant_only)
    class_names = sorted(class_dirs["class_label"].tolist())
    class_to_idx = {label: idx for idx, label in enumerate(class_names)}
    rows = []
    for row in class_dirs.to_dict("records"):
        label = row["class_label"]
        for path in image_file_paths(Path(row["source_dir"])):
            rows.append({"image_path": str(path.resolve()), "source_class_folder": row["source_class_folder"], "class_label": label, "class_index": class_to_idx[label], "plant": label_to_plant(label)})
    df = pd.DataFrame(rows)
    train_df, temp_df = train_test_split(df, train_size=config.TRAIN_RATIO, stratify=df["class_label"], random_state=seed, shuffle=True)
    val_df, test_df = train_test_split(temp_df, test_size=config.TEST_RATIO / (config.VAL_RATIO + config.TEST_RATIO), stratify=temp_df["class_label"], random_state=seed, shuffle=True)
    train_df = train_df.copy(); train_df["split"] = "train"
    val_df = val_df.copy(); val_df["split"] = "val"
    test_df = test_df.copy(); test_df["split"] = "test"
    split_df = pd.concat([train_df, val_df, test_df], ignore_index=True).sample(frac=1, random_state=seed).reset_index(drop=True)
    split_df.to_csv(MULTICROP_MANIFEST, index=False)
    with open(MULTICROP_CLASS_NAMES, "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    stats = split_df.pivot_table(index="class_label", columns="split", values="image_path", aggfunc="count", fill_value=0).reindex(class_names).reset_index().rename(columns={"class_label": "Class name", "train": "Train count", "val": "Validation count", "test": "Test count"})
    for col in ["Train count", "Validation count", "Test count"]:
        if col not in stats:
            stats[col] = 0
    stats["Total"] = stats[["Train count", "Validation count", "Test count"]].sum(axis=1)
    stats.to_csv(config.REPORTS_DIR / "multicrop_dataset_statistics_table.csv", index=False)
    class_dirs.to_csv(config.REPORTS_DIR / "multicrop_discovered_class_folders.csv", index=False)
    print("\nDiscovered multi-crop PlantVillage classes:")
    print(stats.to_string(index=False))
    print(f"\nSaved manifest: {MULTICROP_MANIFEST}")
    return split_df, class_names


def load_class_names(path: str | Path = MULTICROP_CLASS_NAMES) -> list[str]:
    with open(resolve_project_path(path), "r", encoding="utf-8") as f:
        return json.load(f)


def multicrop_transforms(split: str):
    if split == "train":
        return transforms.Compose([transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)), transforms.RandomHorizontalFlip(0.5), transforms.RandomVerticalFlip(0.2), transforms.RandomRotation(25), transforms.ColorJitter(0.2, 0.2, 0.15, 0.04), transforms.ToTensor(), transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)])
    return transforms.Compose([transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)), transforms.ToTensor(), transforms.Normalize(config.IMAGENET_MEAN, config.IMAGENET_STD)])


class MultiCropImageDataset(Dataset):
    def __init__(self, split: str, manifest_csv: str | Path = MULTICROP_MANIFEST, transform=None):
        df = pd.read_csv(resolve_project_path(manifest_csv))
        df = df[df["split"] == split].copy()
        if df.empty:
            raise ValueError(f"No multi-crop samples found for split={split!r}.")
        self.df = df.reset_index(drop=True)
        self.transform = transform or multicrop_transforms(split)
    def __len__(self): return len(self.df)
    def __getitem__(self, index: int):
        row = self.df.iloc[index]
        path = Path(row["image_path"])
        image = Image.open(path).convert("RGB")
        if self.transform:
            image = self.transform(image)
        return {"image": image, "label": int(row["class_index"]), "path": str(path), "class_label": row["class_label"], "plant": row.get("plant", "")}


def create_multicrop_loaders(batch_size: int = 32, num_workers: int = config.NUM_WORKERS):
    generator = torch.Generator().manual_seed(config.SEED)
    loaders = {}
    for split in ["train", "val", "test"]:
        ds = MultiCropImageDataset(split=split)
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"), num_workers=num_workers, pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker, generator=generator)
    return loaders


def multicrop_class_weights() -> torch.Tensor:
    df = pd.read_csv(MULTICROP_MANIFEST)
    train = df[df["split"] == "train"]
    counts = train["class_index"].value_counts().sort_index()
    n_classes = int(df["class_index"].max()) + 1
    total = counts.sum()
    weights = [float(total / (n_classes * max(1, int(counts.get(idx, 1))))) for idx in range(n_classes)]
    pd.DataFrame({"class_label": load_class_names(), "class_index": list(range(n_classes)), "class_weight": weights}).to_csv(config.REPORTS_DIR / "multicrop_class_weights.csv", index=False)
    return torch.tensor(weights, dtype=torch.float32)


def autocast_context(device: torch.device, enabled: bool = True):
    return torch.cuda.amp.autocast() if device.type == "cuda" and enabled else nullcontext()


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None, amp_enabled: bool = True, epoch: int = 0, phase: str = "train"):
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0; y_true = []; y_pred = []
    for batch in tqdm(loader, desc=f"{phase.capitalize()} epoch {epoch}", leave=False):
        images = batch["image"].to(device, non_blocking=True); labels = batch["label"].to(device, non_blocking=True)
        if is_train: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_train):
            with autocast_context(device, enabled=amp_enabled):
                logits = model(images); loss = criterion(logits, labels)
            if is_train:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward(); scaler.unscale_(optimizer); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); scaler.step(optimizer); scaler.update()
                else:
                    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); optimizer.step()
        total_loss += float(loss.detach().cpu()) * labels.size(0)
        preds = logits.detach().argmax(dim=1)
        y_true.extend(labels.detach().cpu().tolist()); y_pred.extend(preds.detach().cpu().tolist())
    return {"loss": total_loss / max(1, len(loader.dataset)), "accuracy": accuracy_score(y_true, y_pred)}


def train_multicrop(epochs: int = 20, batch_size: int = 32, num_workers: int = config.NUM_WORKERS, lr: float = config.LEARNING_RATE, patience: int = 5, amp: bool = True):
    if not MULTICROP_MANIFEST.exists() or not MULTICROP_CLASS_NAMES.exists():
        raise FileNotFoundError("Run --prepare before --train.")
    set_seed(config.SEED); print_environment_info(save=True); print_gpu_summary("Multi-crop training start")
    device = get_device(); class_names = load_class_names(); loaders = create_multicrop_loaders(batch_size, num_workers)
    model = build_image_model("efficientnet_b3", num_classes=len(class_names), pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=multicrop_class_weights().to(device))
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=config.WEIGHT_DECAY); scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and amp))
    history = []; best_val_loss = float("inf"); best_epoch = 0; bad_epochs = 0
    print(f"\nMulti-crop classes: {len(class_names)} | Train: {len(loaders['train'].dataset):,} | Val: {len(loaders['val'].dataset):,} | Test: {len(loaders['test'].dataset):,}")
    for epoch in range(1, epochs + 1):
        tr = run_epoch(model, loaders["train"], criterion, device, optimizer, scaler, amp, epoch, "train")
        va = run_epoch(model, loaders["val"], criterion, device, None, None, amp, epoch, "val")
        scheduler.step(); row = {"epoch": epoch, "train_loss": tr["loss"], "train_accuracy": tr["accuracy"], "val_loss": va["loss"], "val_accuracy": va["accuracy"], "lr": optimizer.param_groups[0]["lr"]}; history.append(row)
        print(f"Epoch {epoch:03d}/{epochs} | train_loss={row['train_loss']:.4f} train_acc={row['train_accuracy']:.4f} | val_loss={row['val_loss']:.4f} val_acc={row['val_accuracy']:.4f}")
        if va["loss"] < best_val_loss:
            best_val_loss = va["loss"]; best_epoch = epoch; bad_epochs = 0; MULTICROP_CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"epoch": epoch, "model_tag": MULTICROP_MODEL_TAG, "model_name": "efficientnet_b3", "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "scheduler_state_dict": scheduler.state_dict(), "best_val_loss": best_val_loss, "class_names": class_names, "class_to_idx": {l: i for i, l in enumerate(class_names)}, "image_size": config.IMAGE_SIZE, "created_unix_time": time.time()}, MULTICROP_CHECKPOINT)
            print(f"Saved new best checkpoint: {MULTICROP_CHECKPOINT}")
        else:
            bad_epochs += 1
            if bad_epochs >= patience:
                print(f"Early stopping after epoch {epoch}. Best epoch: {best_epoch}"); break
    plot_training_history(history, MULTICROP_MODEL_TAG)
    save_json({"model_tag": MULTICROP_MODEL_TAG, "best_epoch": best_epoch, "best_val_loss": best_val_loss, "checkpoint_path": str(MULTICROP_CHECKPOINT), "num_classes": len(class_names)}, config.REPORTS_DIR / f"{MULTICROP_MODEL_TAG}_training_summary.json")


def load_multicrop_checkpoint(checkpoint_path: str | Path = MULTICROP_CHECKPOINT, device: str | torch.device = "cpu"):
    checkpoint = torch.load(resolve_project_path(checkpoint_path), map_location=device)
    class_names = checkpoint.get("class_names") or load_class_names()
    model = build_image_model("efficientnet_b3", num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"]); model.to(device); model.eval()
    return model, class_names


def evaluate_multicrop(batch_size: int = 32, num_workers: int = config.NUM_WORKERS):
    if not MULTICROP_CHECKPOINT.exists(): raise FileNotFoundError(f"Multi-crop checkpoint not found: {MULTICROP_CHECKPOINT}")
    device = get_device(); model, class_names = load_multicrop_checkpoint(device=device); loader = create_multicrop_loaders(batch_size, num_workers)["test"]
    rows = []; model.eval()
    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating multi-crop"):
            logits = model(batch["image"].to(device, non_blocking=True)); probs = torch.softmax(logits, dim=1).cpu(); preds = probs.argmax(dim=1); labels = batch["label"]
            for i in range(len(labels)):
                pred_idx = int(preds[i]); true_idx = int(labels[i]); rows.append({"image_path": batch["path"][i], "true_index": true_idx, "true_label": class_names[true_idx], "pred_index": pred_idx, "pred_label": class_names[pred_idx], "confidence": float(probs[i, pred_idx]), "correct": bool(pred_idx == true_idx)})
    pred_df = pd.DataFrame(rows); pred_df.to_csv(config.REPORTS_DIR / f"{MULTICROP_MODEL_TAG}_test_predictions.csv", index=False)
    y_true = pred_df["true_index"].astype(int).to_numpy(); y_pred = pred_df["pred_index"].astype(int).to_numpy()
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(range(len(class_names))), average="macro", zero_division=0)
    overall = pd.DataFrame([{"model": MULTICROP_MODEL_TAG, "dataset": "multicrop_plantvillage_test", "accuracy": accuracy_score(y_true, y_pred), "precision_macro": p, "recall_macro": r, "f1_macro": f1, "n_samples": len(pred_df), "n_classes": len(class_names)}])
    overall.to_csv(config.REPORTS_DIR / f"{MULTICROP_MODEL_TAG}_test_overall_metrics.csv", index=False)
    report = pd.DataFrame(classification_report(y_true, y_pred, labels=list(range(len(class_names))), target_names=class_names, output_dict=True, zero_division=0)).transpose().reset_index().rename(columns={"index": "class_or_average"})
    report.to_csv(config.REPORTS_DIR / f"{MULTICROP_MODEL_TAG}_test_classification_report.csv", index=False)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    plot_confusion_matrix(cm, class_names, config.CONFUSION_DIR / f"{MULTICROP_MODEL_TAG}_test_confusion_matrix_raw.png", normalized=False, title="Multi-crop confusion matrix")
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    plot_confusion_matrix(cm_norm, class_names, config.CONFUSION_DIR / f"{MULTICROP_MODEL_TAG}_test_confusion_matrix_normalized.png", normalized=True, title="Multi-crop normalized confusion matrix")
    print("\nMulti-crop test metrics:"); print(overall.to_string(index=False)); return overall


def main():
    parser = argparse.ArgumentParser(description="Phase 10 multi-crop training/evaluation extension.")
    parser.add_argument("--prepare", action="store_true"); parser.add_argument("--train", action="store_true"); parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--plantvillage-root", type=str, default=str(config.RAW_DATA_DIR / "PlantVillage")); parser.add_argument("--min-images", type=int, default=50); parser.add_argument("--cameroon-relevant-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=20); parser.add_argument("--batch-size", type=int, default=32); parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS); parser.add_argument("--lr", type=float, default=config.LEARNING_RATE); parser.add_argument("--patience", type=int, default=5); parser.add_argument("--no-amp", action="store_true")
    args = parser.parse_args()
    if args.prepare: prepare_multicrop_manifest(args.plantvillage_root, args.min_images, args.cameroon_relevant_only)
    if args.train: train_multicrop(args.epochs, args.batch_size, args.num_workers, args.lr, args.patience, not args.no_amp)
    if args.evaluate: evaluate_multicrop(args.batch_size, args.num_workers)
    if not (args.prepare or args.train or args.evaluate): parser.print_help()

if __name__ == "__main__":
    main()
