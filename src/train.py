"""
Training entry point for Phase 3 and Phase 5.

Examples:

    python -m src.train --mode image --epochs 30 --batch-size 32
    python -m src.train --mode multimodal --epochs 30 --batch-size 16
    python -m src.train --mode image_b4 --epochs 30 --batch-size 16
"""
from __future__ import annotations

import argparse
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from . import config
from .dataset import compute_class_weights_tensor, create_dataloaders
from .image_model import build_image_model
from .multimodal_model import build_multimodal_model
from .text_model import get_tokenizer
from .utils import (
    get_device,
    get_gpu_info,
    plot_training_history,
    print_environment_info,
    print_gpu_summary,
    save_json,
    set_seed,
)


def autocast_context(device: torch.device, enabled: bool = True):
    if device.type == "cuda" and enabled:
        return torch.cuda.amp.autocast()
    return nullcontext()


def move_batch_to_device(batch: dict[str, Any], device: torch.device, mode: str) -> dict[str, Any]:
    moved = {
        "image": batch["image"].to(device, non_blocking=True),
        "label": batch["label"].to(device, non_blocking=True),
    }
    if mode == "multimodal":
        moved["input_ids"] = batch["input_ids"].to(device, non_blocking=True)
        moved["attention_mask"] = batch["attention_mask"].to(device, non_blocking=True)
    return moved


def forward_model(model: nn.Module, batch: dict[str, Any], mode: str) -> torch.Tensor:
    if mode == "multimodal":
        return model(batch["image"], batch["input_ids"], batch["attention_mask"])
    return model(batch["image"])


def run_epoch(
    model: nn.Module,
    loader,
    criterion,
    device: torch.device,
    mode: str,
    optimizer=None,
    scaler=None,
    amp_enabled: bool = True,
    epoch: int = 0,
    phase: str = "train",
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    y_true: list[int] = []
    y_pred: list[int] = []
    progress = tqdm(loader, desc=f"{phase.capitalize()} epoch {epoch}", leave=False)

    for batch in progress:
        batch_device = move_batch_to_device(batch, device, mode)
        labels = batch_device["label"]

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            with autocast_context(device, enabled=amp_enabled):
                logits = forward_model(model, batch_device, mode)
                loss = criterion(logits, labels)

            if is_train:
                if scaler is not None and scaler.is_enabled():
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                    optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.detach().float().item() * batch_size
        preds = torch.argmax(logits.detach(), dim=1)
        y_true.extend(labels.detach().cpu().tolist())
        y_pred.extend(preds.cpu().tolist())
        progress.set_postfix(loss=loss.detach().float().item())

    avg_loss = total_loss / max(1, len(loader.dataset))
    acc = accuracy_score(y_true, y_pred)
    return {"loss": float(avg_loss), "accuracy": float(acc)}


class EarlyStopping:
    def __init__(self, patience: int = config.EARLY_STOPPING_PATIENCE, min_delta: float = 0.0) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best = float("inf")
        self.bad_epochs = 0

    def step(self, value: float) -> bool:
        if value < self.best - self.min_delta:
            self.best = value
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def make_optimizer(model: nn.Module, mode: str, learning_rate: float, weight_decay: float):
    if mode != "multimodal":
        return AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    text_params = []
    other_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("text_encoder"):
            text_params.append(param)
        else:
            other_params.append(param)
    param_groups = [
        {"params": other_params, "lr": learning_rate, "weight_decay": weight_decay},
        {"params": text_params, "lr": learning_rate * config.TEXT_LEARNING_RATE_MULTIPLIER, "weight_decay": weight_decay},
    ]
    return AdamW(param_groups)


def save_checkpoint(
    model: nn.Module,
    optimizer,
    scheduler,
    epoch: int,
    best_val_loss: float,
    checkpoint_path: str | Path,
    model_tag: str,
    extra: dict[str, Any] | None = None,
) -> None:
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "epoch": epoch,
        "model_tag": model_tag,
        "model_name": model_tag,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
        "best_val_loss": best_val_loss,
        "class_names": config.CLASS_NAMES,
        "class_to_idx": config.CLASS_TO_IDX,
        "image_size": config.IMAGE_SIZE,
        "text_model_name": config.TEXT_MODEL_NAME,
        "created_unix_time": time.time(),
    }
    if extra:
        payload.update(extra)
    torch.save(payload, checkpoint_path)


def train_model(
    mode: str = "image",
    epochs: int = config.EPOCHS,
    batch_size: int | None = None,
    learning_rate: float = config.LEARNING_RATE,
    weight_decay: float = config.WEIGHT_DECAY,
    patience: int = config.EARLY_STOPPING_PATIENCE,
    num_workers: int = config.NUM_WORKERS,
    pretrained: bool = True,
    init_image_checkpoint: str | None = None,
    amp: bool = config.USE_AMP,
) -> list[dict[str, float]]:
    set_seed(config.SEED)
    config.ensure_project_dirs()

    print_environment_info(save=True)
    print_gpu_summary("Training start")

    device = get_device()
    if mode == "image":
        model_tag = "image_only_efficientnet_b3"
        model = build_image_model("efficientnet_b3", pretrained=pretrained)
        checkpoint_path = config.BEST_IMAGE_ONLY_MODEL
        loader_mode = "image"
    elif mode == "image_b4":
        model_tag = "image_only_efficientnet_b4"
        model = build_image_model("efficientnet_b4", pretrained=pretrained)
        checkpoint_path = config.BEST_IMAGE_B4_MODEL
        loader_mode = "image"
    elif mode == "multimodal":
        model_tag = "multimodal_efficientnet_b3_distilbert"
        tokenizer = get_tokenizer()
        model = build_multimodal_model(image_pretrained=pretrained)
        if init_image_checkpoint:
            model.load_image_branch_checkpoint(init_image_checkpoint, strict=False)
        checkpoint_path = config.BEST_MULTIMODAL_MODEL
        loader_mode = "multimodal"
    else:
        raise ValueError("mode must be 'image', 'image_b4', or 'multimodal'.")

    tokenizer = get_tokenizer() if mode == "multimodal" else None
    loaders = create_dataloaders(
        mode=loader_mode,
        batch_size=batch_size,
        tokenizer=tokenizer,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    model = model.to(device)
    class_weights = compute_class_weights_tensor(use_original_train=True).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = make_optimizer(model, loader_mode, learning_rate, weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    scaler = torch.cuda.amp.GradScaler(enabled=(device.type == "cuda" and amp))
    early_stopping = EarlyStopping(patience=patience)

    class_weights_df = pd.DataFrame(
        {
            "class_label": config.CLASS_NAMES,
            "class_index": list(range(config.NUM_CLASSES)),
            "class_weight_used_in_loss": class_weights.detach().cpu().numpy(),
        }
    )
    class_weights_df.to_csv(config.REPORTS_DIR / f"{model_tag}_class_weights_used.csv", index=False)

    history: list[dict[str, float]] = []
    best_val_loss = float("inf")
    best_epoch = 0

    print(f"\nTraining mode: {mode}")
    print(f"Checkpoint target: {checkpoint_path}")
    print(f"Train samples: {len(loaders['train'].dataset):,}")
    print(f"Validation samples: {len(loaders['val'].dataset):,}")
    print(f"Test samples: {len(loaders['test'].dataset):,}")

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(
            model,
            loaders["train"],
            criterion,
            device,
            loader_mode,
            optimizer=optimizer,
            scaler=scaler,
            amp_enabled=amp,
            epoch=epoch,
            phase="train",
        )
        val_metrics = run_epoch(
            model,
            loaders["val"],
            criterion,
            device,
            loader_mode,
            optimizer=None,
            scaler=None,
            amp_enabled=amp,
            epoch=epoch,
            phase="val",
        )
        scheduler.step()
        gpu_info = get_gpu_info()

        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_accuracy": train_metrics["accuracy"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "lr": float(optimizer.param_groups[0]["lr"]),
            "allocated_vram_gb": gpu_info.get("allocated_vram_gb"),
            "reserved_vram_gb": gpu_info.get("reserved_vram_gb"),
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{epochs} | "
            f"train_loss={row['train_loss']:.4f} train_acc={row['train_accuracy']:.4f} | "
            f"val_loss={row['val_loss']:.4f} val_acc={row['val_accuracy']:.4f} | "
            f"lr={row['lr']:.6g}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            best_epoch = epoch
            save_checkpoint(
                model,
                optimizer,
                scheduler,
                epoch,
                best_val_loss,
                checkpoint_path,
                model_tag=model_tag,
                extra={"mode": mode, "loader_mode": loader_mode},
            )
            print(f"Saved new best checkpoint: {checkpoint_path}")

        if early_stopping.step(val_metrics["loss"]):
            print(f"Early stopping triggered after epoch {epoch}. Best epoch: {best_epoch}")
            break

    plot_training_history(history, model_tag=model_tag)
    summary = {
        "mode": mode,
        "model_tag": model_tag,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "checkpoint_path": str(checkpoint_path),
        "epochs_requested": epochs,
        "epochs_completed": len(history),
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "weight_decay": weight_decay,
        "patience": patience,
    }
    save_json(summary, config.REPORTS_DIR / f"{model_tag}_training_summary.json")
    print("\nTraining complete.")
    print(f"Best epoch: {best_epoch}")
    print(f"Best validation loss: {best_val_loss:.6f}")
    print(f"Saved checkpoint: {checkpoint_path}")
    return history


def main() -> None:
    parser = argparse.ArgumentParser(description="Train image-only or multimodal plant disease model.")
    parser.add_argument("--mode", choices=["image", "multimodal", "image_b4"], default="image")
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=config.WEIGHT_DECAY)
    parser.add_argument("--patience", type=int, default=config.EARLY_STOPPING_PATIENCE)
    parser.add_argument("--num-workers", type=int, default=config.NUM_WORKERS)
    parser.add_argument("--no-pretrained", action="store_true", help="Disable ImageNet pretrained weights.")
    parser.add_argument("--init-image-checkpoint", type=str, default=None, help="Optional image-only checkpoint for multimodal image-branch initialization.")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision training.")
    args = parser.parse_args()

    try:
        train_model(
            mode=args.mode,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            num_workers=args.num_workers,
            pretrained=not args.no_pretrained,
            init_image_checkpoint=args.init_image_checkpoint,
            amp=not args.no_amp,
        )
    except RuntimeError as exc:
        message = str(exc).lower()
        if "out of memory" in message or "cuda" in message and "memory" in message:
            print("\nCUDA out-of-memory detected.")
            print("For multimodal training, re-run with --batch-size 8. For EfficientNet-B4, try --batch-size 8 or 4.")
            torch.cuda.empty_cache()
        raise


if __name__ == "__main__":
    main()
