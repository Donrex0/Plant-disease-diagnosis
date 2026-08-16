"""
Evaluation, model comparison, and PlantDoc generalization testing.

Examples:

    python -m src.evaluate --mode image
    python -m src.evaluate --mode multimodal
    python -m src.evaluate --mode compare
    python -m src.evaluate --mode plantdoc --plantdoc-root data/raw/PlantDoc-Dataset --plantdoc-text-policy true_class_generic
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, classification_report
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import config
from .dataset import (
    PlantDiseaseImageDataset,
    PlantDiseaseMultimodalDataset,
    collect_plantdoc_manifest,
    create_dataloaders,
    get_image_transforms,
)
from .image_model import load_image_checkpoint
from .multimodal_model import load_multimodal_checkpoint
from .text_model import get_tokenizer
from .utils import get_device, plot_confusion_matrix, print_environment_info, save_json, seed_worker, set_seed


def load_model_for_mode(mode: str, device: torch.device, checkpoint_path: str | None = None):
    if mode == "image":
        checkpoint = checkpoint_path or str(config.BEST_IMAGE_ONLY_MODEL)
        if not Path(checkpoint).exists():
            raise FileNotFoundError(f"Image-only checkpoint not found: {checkpoint}")
        model = load_image_checkpoint(checkpoint, model_name="efficientnet_b3", device=device)
        return model, "image_only_efficientnet_b3"
    if mode == "image_b4":
        checkpoint = checkpoint_path or str(config.BEST_IMAGE_B4_MODEL)
        if not Path(checkpoint).exists():
            raise FileNotFoundError(f"EfficientNet-B4 checkpoint not found: {checkpoint}")
        model = load_image_checkpoint(checkpoint, model_name="efficientnet_b4", device=device)
        return model, "image_only_efficientnet_b4"
    if mode == "multimodal":
        checkpoint = checkpoint_path or str(config.BEST_MULTIMODAL_MODEL)
        if not Path(checkpoint).exists():
            raise FileNotFoundError(f"Multimodal checkpoint not found: {checkpoint}")
        model = load_multimodal_checkpoint(checkpoint, device=device)
        return model, "multimodal_efficientnet_b3_distilbert"
    raise ValueError("mode must be image, image_b4, or multimodal")


def forward_eval(model, batch: dict[str, Any], mode: str, device: torch.device) -> torch.Tensor:
    image = batch["image"].to(device, non_blocking=True)
    if mode == "multimodal":
        input_ids = batch["input_ids"].to(device, non_blocking=True)
        attention_mask = batch["attention_mask"].to(device, non_blocking=True)
        return model(image, input_ids, attention_mask)
    return model(image)


def predict_loader(model, loader, mode: str, device: torch.device) -> pd.DataFrame:
    model.eval()
    rows: list[dict[str, Any]] = []
    with torch.no_grad():
        for batch in tqdm(loader, desc="Predicting", leave=False):
            logits = forward_eval(model, batch, mode, device)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(probs, dim=1)
            labels = batch["label"]
            paths = batch.get("path", [""] * len(labels))
            class_labels = batch.get("class_label", [config.IDX_TO_CLASS[int(x)] for x in labels])
            symptom_texts = batch.get("symptom_text", [""] * len(labels))
            for i in range(len(labels)):
                row = {
                    "image_path": paths[i],
                    "true_index": int(labels[i]),
                    "true_label": class_labels[i],
                    "pred_index": int(preds[i].cpu()),
                    "pred_label": config.IDX_TO_CLASS[int(preds[i].cpu())],
                    "confidence": float(probs[i].max().cpu()),
                    "correct": bool(int(labels[i]) == int(preds[i].cpu())),
                    "symptom_text": symptom_texts[i] if isinstance(symptom_texts, list) else "",
                }
                for class_idx, class_name in enumerate(config.CLASS_NAMES):
                    row[f"prob_{class_name}"] = float(probs[i, class_idx].cpu())
                rows.append(row)
    return pd.DataFrame(rows)


def compute_and_save_metrics(pred_df: pd.DataFrame, model_tag: str, dataset_tag: str = "plantvillage_test") -> dict[str, float]:
    y_true = pred_df["true_index"].astype(int).values
    y_pred = pred_df["pred_index"].astype(int).values
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(config.NUM_CLASSES)), average="macro", zero_division=0
    )
    precision_weighted, recall_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(config.NUM_CLASSES)), average="weighted", zero_division=0
    )

    overall = {
        "model": model_tag,
        "dataset": dataset_tag,
        "accuracy": float(accuracy),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(precision_weighted),
        "recall_weighted": float(recall_weighted),
        "f1_weighted": float(f1_weighted),
        "n_samples": int(len(pred_df)),
    }
    overall_df = pd.DataFrame([overall])
    overall_path = config.REPORTS_DIR / f"{model_tag}_{dataset_tag}_overall_metrics.csv"
    overall_df.to_csv(overall_path, index=False)
    # Standard aliases used by comparison table.
    if dataset_tag == "plantvillage_test":
        overall_df.to_csv(config.REPORTS_DIR / f"{model_tag}_overall_metrics.csv", index=False)

    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(config.NUM_CLASSES)),
        target_names=config.CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report_df = pd.DataFrame(report).transpose().reset_index().rename(columns={"index": "class_or_average"})
    report_path = config.REPORTS_DIR / f"{model_tag}_{dataset_tag}_classification_report.csv"
    report_df.to_csv(report_path, index=False)
    if dataset_tag == "plantvillage_test":
        report_df.to_csv(config.REPORTS_DIR / f"{model_tag}_classification_report.csv", index=False)

    pred_path = config.REPORTS_DIR / f"{model_tag}_{dataset_tag}_predictions.csv"
    pred_df.to_csv(pred_path, index=False)

    cm_raw = confusion_matrix(y_true, y_pred, labels=list(range(config.NUM_CLASSES)))
    cm_norm = confusion_matrix(y_true, y_pred, labels=list(range(config.NUM_CLASSES)), normalize="true")
    pd.DataFrame(cm_raw, index=config.CLASS_NAMES, columns=config.CLASS_NAMES).to_csv(
        config.CONFUSION_DIR / f"{model_tag}_{dataset_tag}_confusion_matrix_raw.csv"
    )
    pd.DataFrame(cm_norm, index=config.CLASS_NAMES, columns=config.CLASS_NAMES).to_csv(
        config.CONFUSION_DIR / f"{model_tag}_{dataset_tag}_confusion_matrix_normalized.csv"
    )
    plot_confusion_matrix(
        cm_raw,
        config.CLASS_NAMES,
        config.CONFUSION_DIR / f"{model_tag}_{dataset_tag}_confusion_matrix_raw.png",
        normalized=False,
        title=f"Raw confusion matrix — {model_tag} on {dataset_tag}",
    )
    plot_confusion_matrix(
        cm_norm,
        config.CLASS_NAMES,
        config.CONFUSION_DIR / f"{model_tag}_{dataset_tag}_confusion_matrix_normalized.png",
        normalized=True,
        title=f"Normalized confusion matrix — {model_tag} on {dataset_tag}",
    )
    save_json(overall, config.REPORTS_DIR / f"{model_tag}_{dataset_tag}_overall_metrics.json")
    return overall


def evaluate_plantvillage_test(mode: str = "image", checkpoint_path: str | None = None, batch_size: int | None = None) -> dict[str, float]:
    set_seed(config.SEED)
    print_environment_info(save=True)
    device = get_device()
    model, model_tag = load_model_for_mode(mode, device=device, checkpoint_path=checkpoint_path)
    loader_mode = "multimodal" if mode == "multimodal" else "image"
    tokenizer = get_tokenizer() if loader_mode == "multimodal" else None
    loaders = create_dataloaders(mode=loader_mode, batch_size=batch_size, tokenizer=tokenizer, pin_memory=(device.type == "cuda"))
    pred_df = predict_loader(model, loaders["test"], loader_mode, device)
    metrics = compute_and_save_metrics(pred_df, model_tag=model_tag, dataset_tag="plantvillage_test")
    print(pd.DataFrame([metrics]).to_string(index=False))
    return metrics


def make_dataframe_loader(df: pd.DataFrame, mode: str, batch_size: int, tokenizer=None):
    transform = get_image_transforms("test")
    if mode == "multimodal":
        dataset = PlantDiseaseMultimodalDataset(
            split="plantdoc",
            dataframe=df,
            tokenizer=tokenizer,
            transform=transform,
            dynamic_text=False,
            neutral_text=False,
        )
    else:
        dataset = PlantDiseaseImageDataset(split="plantdoc", dataframe=df, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
    )


def evaluate_plantdoc_generalization(
    plantdoc_root: str | Path,
    min_images: int = 50,
    text_policy: str = "true_class_generic",
    batch_size_image: int = 32,
    batch_size_multimodal: int = 16,
) -> pd.DataFrame:
    set_seed(config.SEED)
    print_environment_info(save=True)
    device = get_device()
    plantdoc_df, overlap_df = collect_plantdoc_manifest(
        plantdoc_root=plantdoc_root,
        min_images_per_class=min_images,
        text_policy=text_policy,
    )
    print("\nPlantDoc overlap summary:")
    print(overlap_df.to_string(index=False))

    results: list[dict[str, Any]] = []
    for mode, batch_size in [("image", batch_size_image), ("multimodal", batch_size_multimodal)]:
        model, model_tag = load_model_for_mode(mode, device=device)
        tokenizer = get_tokenizer() if mode == "multimodal" else None
        loader = make_dataframe_loader(plantdoc_df, mode=mode, batch_size=batch_size, tokenizer=tokenizer)
        pred_df = predict_loader(model, loader, mode, device)
        metrics = compute_and_save_metrics(pred_df, model_tag=model_tag, dataset_tag="plantdoc")
        results.append(metrics)

    plantdoc_results_df = pd.DataFrame(results)
    plantdoc_results_df.to_csv(config.REPORTS_DIR / "plantdoc_generalization_metrics.csv", index=False)

    rows = []
    for model_tag in ["image_only_efficientnet_b3", "multimodal_efficientnet_b3_distilbert"]:
        pv_path = config.REPORTS_DIR / f"{model_tag}_plantvillage_test_overall_metrics.csv"
        alias_path = config.REPORTS_DIR / f"{model_tag}_overall_metrics.csv"
        if pv_path.exists():
            pv_metrics = pd.read_csv(pv_path).iloc[0].to_dict()
        elif alias_path.exists():
            pv_metrics = pd.read_csv(alias_path).iloc[0].to_dict()
        else:
            pv_metrics = {"accuracy": np.nan}
        pd_metrics = plantdoc_results_df[plantdoc_results_df["model"] == model_tag].iloc[0].to_dict()
        rows.append(
            {
                "Model": "EfficientNet-B3 (Image Only)" if model_tag == "image_only_efficientnet_b3" else "EfficientNet-B3 + DistilBERT",
                "PlantVillage Test Acc": float(pv_metrics.get("accuracy", np.nan)),
                "PlantDoc Test Acc": float(pd_metrics.get("accuracy", np.nan)),
                "Performance Drop": float(pv_metrics.get("accuracy", np.nan)) - float(pd_metrics.get("accuracy", np.nan)),
                "PlantDoc samples": int(pd_metrics.get("n_samples", 0)),
                "PlantDoc text policy": text_policy if model_tag == "multimodal_efficientnet_b3_distilbert" else "not_used",
            }
        )
    drop_df = pd.DataFrame(rows)
    drop_df.to_csv(config.REPORTS_DIR / "plantvillage_vs_plantdoc_performance_drop.csv", index=False)
    print("\nPlantVillage vs PlantDoc performance drop table:")
    print(drop_df.to_string(index=False))
    return drop_df


def compare_models(include_b4: bool = False) -> pd.DataFrame:
    model_rows = []
    mapping = {
        "image_only_efficientnet_b3": "EfficientNet-B3 (Image Only)",
        "multimodal_efficientnet_b3_distilbert": "EfficientNet-B3 + DistilBERT (Multimodal)",
    }
    if include_b4:
        mapping["image_only_efficientnet_b4"] = "EfficientNet-B4 (Image Only) [optional]"

    for model_tag, display_name in mapping.items():
        path = config.REPORTS_DIR / f"{model_tag}_plantvillage_test_overall_metrics.csv"
        alias_path = config.REPORTS_DIR / f"{model_tag}_overall_metrics.csv"
        if path.exists():
            row = pd.read_csv(path).iloc[0].to_dict()
        elif alias_path.exists():
            row = pd.read_csv(alias_path).iloc[0].to_dict()
        else:
            print(f"Missing metrics for {model_tag}. Run python -m src.evaluate --mode ... first.")
            continue
        model_rows.append(
            {
                "Model": display_name,
                "Accuracy": row.get("accuracy"),
                "Precision": row.get("precision_macro"),
                "Recall": row.get("recall_macro"),
                "F1-Score": row.get("f1_macro"),
            }
        )
    comparison_df = pd.DataFrame(model_rows)
    comparison_df.to_csv(config.REPORTS_DIR / "overall_metrics_comparison_table.csv", index=False)

    # Build per-class comparison for main two models.
    per_class_frames = []
    for model_tag, display_name in list(mapping.items())[:2]:
        report_path = config.REPORTS_DIR / f"{model_tag}_plantvillage_test_classification_report.csv"
        alias_path = config.REPORTS_DIR / f"{model_tag}_classification_report.csv"
        if report_path.exists():
            report_df = pd.read_csv(report_path)
        elif alias_path.exists():
            report_df = pd.read_csv(alias_path)
        else:
            continue
        report_df = report_df[report_df["class_or_average"].isin(config.CLASS_NAMES)].copy()
        report_df.insert(0, "Model", display_name)
        per_class_frames.append(report_df)
    if per_class_frames:
        per_class_df = pd.concat(per_class_frames, ignore_index=True)
        per_class_df.to_csv(config.REPORTS_DIR / "per_class_metrics_comparison_table.csv", index=False)

    print("\nModel comparison table:")
    print(comparison_df.to_string(index=False))
    return comparison_df


def evaluate_all(plantdoc_root: str | None = None, include_b4: bool = False) -> None:
    evaluate_plantvillage_test("image")
    evaluate_plantvillage_test("multimodal")
    if include_b4 and config.BEST_IMAGE_B4_MODEL.exists():
        evaluate_plantvillage_test("image_b4")
    compare_models(include_b4=include_b4)
    if plantdoc_root:
        evaluate_plantdoc_generalization(plantdoc_root=plantdoc_root)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained plant disease models.")
    parser.add_argument("--mode", choices=["image", "multimodal", "image_b4", "compare", "plantdoc", "all"], default="image")
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--include-b4", action="store_true")
    parser.add_argument("--plantdoc-root", type=str, default=str(config.RAW_DATA_DIR / "PlantDoc-Dataset"))
    parser.add_argument("--min-plantdoc-images", type=int, default=50)
    parser.add_argument("--plantdoc-text-policy", choices=["true_class_generic", "neutral"], default="true_class_generic")
    args = parser.parse_args()

    config.ensure_project_dirs()
    if args.mode in {"image", "multimodal", "image_b4"}:
        evaluate_plantvillage_test(mode=args.mode, checkpoint_path=args.checkpoint, batch_size=args.batch_size)
    elif args.mode == "compare":
        compare_models(include_b4=args.include_b4)
    elif args.mode == "plantdoc":
        evaluate_plantdoc_generalization(
            plantdoc_root=args.plantdoc_root,
            min_images=args.min_plantdoc_images,
            text_policy=args.plantdoc_text_policy,
        )
    elif args.mode == "all":
        evaluate_all(plantdoc_root=args.plantdoc_root, include_b4=args.include_b4)


if __name__ == "__main__":
    main()
