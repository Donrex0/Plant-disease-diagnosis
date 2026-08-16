"""
Dataset preparation and PyTorch Dataset/DataLoader utilities.

Phase 2 command examples:

    python -m src.dataset --prepare-plantvillage --plantvillage-root data/raw/plantvillage --offline-balance --force
    python -m src.dataset --inspect-splits

The preparation step:
- searches a PlantVillage download for the five selected tomato classes,
- performs a stratified 70/15/15 split,
- copies or symlinks images into data/train, data/val, data/test,
- optionally creates offline augmented minority-class images in train,
- generates metadata/symptoms.csv,
- saves Chapter 4 dataset tables and graphs.
"""
from __future__ import annotations

import argparse
import hashlib
import random
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

from . import config
from .utils import (
    clean_directory_contents,
    copy_or_link_file,
    relative_to_root,
    resolve_project_path,
    save_json,
    seed_worker,
    set_seed,
    plot_class_distribution,
    save_sample_grid,
)


# ---------------------------------------------------------------------------
# Label/path helpers
# ---------------------------------------------------------------------------

def normalize_label_text(text: str) -> str:
    """Normalize a folder/class label for robust matching."""
    return re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()


def image_file_paths(root: Path) -> list[Path]:
    return [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in config.IMAGE_EXTENSIONS]


def stable_short_hash(path: Path) -> str:
    return hashlib.sha1(path.as_posix().encode("utf-8")).hexdigest()[:10]


def destination_filename(source: Path) -> str:
    suffix = source.suffix.lower() if source.suffix else ".jpg"
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", source.stem)[:90]
    return f"{safe_stem}_{stable_short_hash(source)}{suffix}"


def class_folder_for_label(label: str) -> str:
    return config.PLANTVILLAGE_CLASS_FOLDERS[label]


def class_label_from_folder_name(folder_name: str) -> str | None:
    normalized = normalize_label_text(folder_name)
    for label, aliases in config.PLANTVILLAGE_FOLDER_ALIASES.items():
        alias_norms = {normalize_label_text(alias) for alias in aliases}
        if normalized in alias_norms:
            return label
    return None


# ---------------------------------------------------------------------------
# PlantVillage discovery and preparation
# ---------------------------------------------------------------------------

def find_plantvillage_class_dirs(plantvillage_root: str | Path) -> dict[str, Path]:
    """Find the best matching source directory for each selected class.

    Some downloads contain multiple versions such as raw/color, raw/grayscale,
    and segmented. If multiple matching folders are found, folders whose path
    contains "color" are preferred, then the folder with the most images.
    """
    root = resolve_project_path(plantvillage_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"PlantVillage root not found: {root}")

    all_dirs = [p for p in root.rglob("*") if p.is_dir()]
    selected: dict[str, Path] = {}
    debug_candidates: dict[str, list[dict[str, Any]]] = {}

    for label, aliases in config.PLANTVILLAGE_FOLDER_ALIASES.items():
        alias_norms = {normalize_label_text(alias) for alias in aliases}
        candidates = []
        for directory in all_dirs:
            if normalize_label_text(directory.name) in alias_norms:
                count = len(image_file_paths(directory))
                if count == 0:
                    continue
                path_parts = {part.lower() for part in directory.parts}
                color_bonus = 100_000 if "color" in path_parts else 0
                score = color_bonus + count
                candidates.append((score, count, directory))
        if not candidates:
            raise FileNotFoundError(
                f"Could not find a PlantVillage folder for '{label}'. Expected one of: {aliases} under {root}"
            )
        candidates.sort(key=lambda item: item[0], reverse=True)
        selected[label] = candidates[0][2]
        debug_candidates[label] = [
            {"path": str(path), "image_count": int(count), "score": int(score)}
            for score, count, path in candidates[:5]
        ]

    save_json(debug_candidates, config.REPORTS_DIR / "plantvillage_class_folder_candidates.json")
    return selected


def collect_plantvillage_source_manifest(plantvillage_root: str | Path) -> pd.DataFrame:
    class_dirs = find_plantvillage_class_dirs(plantvillage_root)
    rows: list[dict[str, Any]] = []
    for label in config.CLASS_NAMES:
        class_dir = class_dirs[label]
        paths = sorted(image_file_paths(class_dir))
        for path in paths:
            rows.append(
                {
                    "source_path": str(path.resolve()),
                    "source_class_folder": class_dir.name,
                    "class_label": label,
                    "class_index": config.CLASS_TO_IDX[label],
                }
            )
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No PlantVillage images found for the selected classes.")
    return df


def stratified_split_manifest(df: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    train_df, temp_df = train_test_split(
        df,
        train_size=config.TRAIN_RATIO,
        stratify=df["class_label"],
        random_state=seed,
        shuffle=True,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=config.TEST_RATIO / (config.VAL_RATIO + config.TEST_RATIO),
        stratify=temp_df["class_label"],
        random_state=seed,
        shuffle=True,
    )
    train_df = train_df.copy(); train_df["split"] = "train"
    val_df = val_df.copy(); val_df["split"] = "val"
    test_df = test_df.copy(); test_df["split"] = "test"
    split_df = pd.concat([train_df, val_df, test_df], ignore_index=True)
    return split_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def materialize_splits(split_df: pd.DataFrame, use_symlink: bool = False, force: bool = False) -> pd.DataFrame:
    """Copy/symlink split images into data/train, data/val, and data/test."""
    if force:
        for split_dir in [config.TRAIN_DIR, config.VAL_DIR, config.TEST_DIR]:
            clean_directory_contents(split_dir)
    else:
        for split_dir in [config.TRAIN_DIR, config.VAL_DIR, config.TEST_DIR]:
            existing_images = image_file_paths(split_dir)
            if existing_images:
                raise FileExistsError(
                    f"{split_dir} already contains images. Re-run with --force to overwrite prepared splits."
                )

    rows: list[dict[str, Any]] = []
    for row in tqdm(split_df.to_dict("records"), desc="Copying PlantVillage split images"):
        source = Path(row["source_path"])
        split = row["split"]
        label = row["class_label"]
        dest_dir = config.DATA_DIR / split / class_folder_for_label(label)
        dest = dest_dir / destination_filename(source)
        copy_or_link_file(source, dest, use_symlink=use_symlink)
        new_row = dict(row)
        new_row["image_path"] = relative_to_root(dest)
        new_row["is_augmented"] = False
        new_row["augmentation_source"] = ""
        rows.append(new_row)
    return pd.DataFrame(rows)


def offline_augment_minority_classes(manifest_df: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    """Create augmented training images for minority classes until train counts match the majority class.

    Class weights are still saved from the original training counts, while this
    step provides a clear after-balancing distribution and additional variation
    for minority classes.
    """
    try:
        import albumentations as A
        import cv2
    except Exception as exc:
        raise ImportError("Offline balancing requires albumentations and opencv-python.") from exc

    rng = random.Random(seed)
    train_df = manifest_df[(manifest_df["split"] == "train") & (~manifest_df["is_augmented"].astype(bool))].copy()
    counts = train_df["class_label"].value_counts().reindex(config.CLASS_NAMES, fill_value=0)
    target_count = int(counts.max())

    transform = A.Compose(
        [
            A.RandomResizedCrop(size=(config.IMAGE_SIZE, config.IMAGE_SIZE), scale=(0.75, 1.0), ratio=(0.85, 1.15), p=1.0),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.25),
            A.Rotate(limit=30, border_mode=cv2.BORDER_REFLECT_101, p=0.7),
            A.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05, p=0.6),
            A.GaussianBlur(blur_limit=(3, 5), p=0.25),
        ]
    )

    augmented_rows: list[dict[str, Any]] = []
    for label in config.CLASS_NAMES:
        class_rows = train_df[train_df["class_label"] == label].to_dict("records")
        current_count = len(class_rows)
        needed = max(0, target_count - current_count)
        if needed == 0:
            continue
        dest_dir = config.TRAIN_DIR / class_folder_for_label(label)
        dest_dir.mkdir(parents=True, exist_ok=True)
        for aug_idx in tqdm(range(needed), desc=f"Offline augmenting {label}"):
            base_row = rng.choice(class_rows)
            source = resolve_project_path(base_row["image_path"])
            image = np.array(Image.open(source).convert("RGB"))
            augmented = transform(image=image)["image"]
            filename = f"aug_{aug_idx:05d}_{Path(base_row['image_path']).stem}.jpg"
            dest = dest_dir / filename
            Image.fromarray(augmented).save(dest, quality=95)
            new_row = dict(base_row)
            new_row["source_path"] = base_row.get("source_path", str(source))
            new_row["image_path"] = relative_to_root(dest)
            new_row["is_augmented"] = True
            new_row["augmentation_source"] = base_row["image_path"]
            augmented_rows.append(new_row)

    if augmented_rows:
        return pd.concat([manifest_df, pd.DataFrame(augmented_rows)], ignore_index=True)
    return manifest_df


def build_symptoms_csv(manifest_df: pd.DataFrame, seed: int = config.SEED) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for row in manifest_df.to_dict("records"):
        label = row["class_label"]
        templates = config.SYMPTOM_TEMPLATES[label]
        if row.get("split") == "train" and rng.random() < config.TEXT_NOISE_PROBABILITY:
            text = rng.choice(config.NOISY_SYMPTOM_TEMPLATES)
        else:
            text = rng.choice(templates)
        rows.append(
            {
                "image_path": row["image_path"],
                "class_label": label,
                "symptom_text": text,
            }
        )
    symptoms_df = pd.DataFrame(rows)
    symptoms_df.to_csv(config.SYMPTOMS_CSV, index=False)
    return symptoms_df


def compute_dataset_statistics(manifest_df: pd.DataFrame, table_name: str = "dataset_statistics_table.csv") -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for label in config.CLASS_NAMES:
        split_counts = {
            split: int(len(manifest_df[(manifest_df["class_label"] == label) & (manifest_df["split"] == split)]))
            for split in ["train", "val", "test"]
        }
        rows.append(
            {
                "Class name": label,
                "Train count": split_counts["train"],
                "Validation count": split_counts["val"],
                "Test count": split_counts["test"],
                "Total": split_counts["train"] + split_counts["val"] + split_counts["test"],
            }
        )
    stats_df = pd.DataFrame(rows)
    stats_df.to_csv(config.REPORTS_DIR / table_name, index=False)
    return stats_df


def compute_class_weights_dataframe(manifest_df: pd.DataFrame, use_original_train: bool = True) -> pd.DataFrame:
    train_df = manifest_df[manifest_df["split"] == "train"].copy()
    if use_original_train and "is_augmented" in train_df.columns:
        train_df = train_df[~train_df["is_augmented"].astype(bool)]
    counts = train_df["class_label"].value_counts().reindex(config.CLASS_NAMES, fill_value=0).astype(int)
    if (counts == 0).any():
        missing = counts[counts == 0].index.tolist()
        raise ValueError(f"Cannot compute class weights. Missing training images for: {missing}")
    total = counts.sum()
    weights = total / (config.NUM_CLASSES * counts)
    weights = weights / weights.mean()
    return pd.DataFrame(
        {
            "class_label": config.CLASS_NAMES,
            "class_index": [config.CLASS_TO_IDX[label] for label in config.CLASS_NAMES],
            "train_count_used_for_weight": [int(counts[label]) for label in config.CLASS_NAMES],
            "class_weight": [float(weights[label]) for label in config.CLASS_NAMES],
        }
    )


def prepare_plantvillage_dataset(
    plantvillage_root: str | Path,
    use_symlink: bool = False,
    force: bool = False,
    offline_balance: bool = True,
    seed: int = config.SEED,
) -> dict[str, Path]:
    """Run the full Phase 2 PlantVillage preparation pipeline."""
    set_seed(seed)
    config.ensure_project_dirs()

    source_df = collect_plantvillage_source_manifest(plantvillage_root)
    source_manifest_path = config.PROCESSED_DATA_DIR / "plantvillage_source_manifest.csv"
    source_df.to_csv(source_manifest_path, index=False)

    source_counts = source_df["class_label"].value_counts().reindex(config.CLASS_NAMES, fill_value=0).astype(int)
    print("\nPlantVillage selected-class source distribution:")
    print(source_counts.to_string())

    split_df = stratified_split_manifest(source_df, seed=seed)
    original_manifest_df = materialize_splits(split_df, use_symlink=use_symlink, force=force)
    original_manifest_path = config.PROCESSED_DATA_DIR / "plantvillage_split_manifest_original.csv"
    original_manifest_df.to_csv(original_manifest_path, index=False)

    before_train_counts = (
        original_manifest_df[original_manifest_df["split"] == "train"]["class_label"]
        .value_counts()
        .reindex(config.CLASS_NAMES, fill_value=0)
        .astype(int)
        .to_dict()
    )

    if offline_balance:
        manifest_df = offline_augment_minority_classes(original_manifest_df, seed=seed)
    else:
        manifest_df = original_manifest_df

    manifest_path = config.PROCESSED_DATA_DIR / "plantvillage_split_manifest.csv"
    manifest_df.to_csv(manifest_path, index=False)

    symptoms_df = build_symptoms_csv(manifest_df, seed=seed)
    symptoms_merged = manifest_df.merge(symptoms_df, on=["image_path", "class_label"], how="left")
    symptoms_merged.to_csv(config.PROCESSED_DATA_DIR / "plantvillage_split_manifest_with_symptoms.csv", index=False)

    original_stats = compute_dataset_statistics(original_manifest_df, "dataset_statistics_original_split.csv")
    stats_df = compute_dataset_statistics(manifest_df, "dataset_statistics_table.csv")

    class_weights_df = compute_class_weights_dataframe(manifest_df, use_original_train=True)
    class_weights_df.to_csv(config.REPORTS_DIR / "class_weights.csv", index=False)

    after_train_counts = (
        manifest_df[manifest_df["split"] == "train"]["class_label"]
        .value_counts()
        .reindex(config.CLASS_NAMES, fill_value=0)
        .astype(int)
        .to_dict()
    )
    before_after_df = pd.DataFrame(
        {
            "class_label": config.CLASS_NAMES,
            "train_count_before_balancing": [before_train_counts[label] for label in config.CLASS_NAMES],
            "train_count_after_balancing": [after_train_counts[label] for label in config.CLASS_NAMES],
        }
    )
    before_after_df.to_csv(config.REPORTS_DIR / "class_distribution_before_after_balancing.csv", index=False)
    plot_class_distribution(before_train_counts, after_train_counts, config.GRAPHS_DIR / "class_distribution_before_after_balancing.png")

    sample_paths: dict[str, list[Path]] = {}
    for label in config.CLASS_NAMES:
        rows = manifest_df[(manifest_df["class_label"] == label) & (manifest_df["split"] == "train")].head(1)
        sample_paths[label] = [resolve_project_path(p) for p in rows["image_path"].tolist()]
    save_sample_grid(sample_paths, config.GRAPHS_DIR / "sample_images_grid.png")

    print("\nOriginal split statistics:")
    print(original_stats.to_string(index=False))
    print("\nFinal dataset statistics after balancing:")
    print(stats_df.to_string(index=False))
    print("\nClass weights computed from original training frequencies:")
    print(class_weights_df.to_string(index=False))

    outputs = {
        "source_manifest": source_manifest_path,
        "original_manifest": original_manifest_path,
        "final_manifest": manifest_path,
        "symptoms_csv": config.SYMPTOMS_CSV,
        "dataset_statistics": config.REPORTS_DIR / "dataset_statistics_table.csv",
        "class_weights": config.REPORTS_DIR / "class_weights.csv",
        "distribution_chart": config.GRAPHS_DIR / "class_distribution_before_after_balancing.png",
        "sample_grid": config.GRAPHS_DIR / "sample_images_grid.png",
    }
    save_json({key: str(path) for key, path in outputs.items()}, config.REPORTS_DIR / "phase2_outputs.json")
    return outputs


# ---------------------------------------------------------------------------
# PyTorch datasets and transforms
# ---------------------------------------------------------------------------

def get_image_transforms(split: str = "train"):
    if split == "train":
        return transforms.Compose(
            [
                transforms.RandomResizedCrop(config.IMAGE_SIZE, scale=(0.75, 1.0), ratio=(0.85, 1.15)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.25),
                transforms.RandomRotation(degrees=30),
                transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2, hue=0.05),
                transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
                transforms.ToTensor(),
                transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((config.IMAGE_SIZE, config.IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=config.IMAGENET_MEAN, std=config.IMAGENET_STD),
        ]
    )


def load_manifest(manifest_csv: str | Path | None = None) -> pd.DataFrame:
    manifest_csv = Path(manifest_csv) if manifest_csv else config.PROCESSED_DATA_DIR / "plantvillage_split_manifest_with_symptoms.csv"
    if not manifest_csv.exists():
        fallback = config.PROCESSED_DATA_DIR / "plantvillage_split_manifest.csv"
        if fallback.exists():
            manifest_csv = fallback
        else:
            raise FileNotFoundError(
                "Processed manifest not found. Run Phase 2 first: "
                "python -m src.dataset --prepare-plantvillage --plantvillage-root data/raw/plantvillage --offline-balance --force"
            )
    df = pd.read_csv(manifest_csv)
    if "symptom_text" not in df.columns and config.SYMPTOMS_CSV.exists():
        symptoms_df = pd.read_csv(config.SYMPTOMS_CSV)
        df = df.merge(symptoms_df, on=["image_path", "class_label"], how="left")
    if "class_index" not in df.columns:
        df["class_index"] = df["class_label"].map(config.CLASS_TO_IDX)
    return df


class PlantDiseaseImageDataset(Dataset):
    """Image-only dataset for PlantVillage or a compatible manifest DataFrame."""

    def __init__(
        self,
        split: str = "train",
        manifest_csv: str | Path | None = None,
        dataframe: pd.DataFrame | None = None,
        transform=None,
    ) -> None:
        if dataframe is not None:
            df = dataframe.copy()
        else:
            df = load_manifest(manifest_csv)
            df = df[df["split"] == split].copy()
        if df.empty:
            raise ValueError(f"No samples found for split='{split}'.")
        self.split = split
        self.df = df.reset_index(drop=True)
        self.transform = transform or get_image_transforms(split)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.df.iloc[index]
        path = resolve_project_path(row["image_path"])
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        label = int(row.get("class_index", config.CLASS_TO_IDX[row["class_label"]]))
        return {
            "image": image,
            "label": label,
            "path": str(path),
            "class_label": row["class_label"],
        }


class PlantDiseaseMultimodalDataset(PlantDiseaseImageDataset):
    """Image + symptom text dataset with dynamic training-time symptom sampling."""

    def __init__(
        self,
        split: str = "train",
        tokenizer=None,
        manifest_csv: str | Path | None = None,
        dataframe: pd.DataFrame | None = None,
        transform=None,
        dynamic_text: bool = True,
        neutral_text: bool = False,
    ) -> None:
        super().__init__(split=split, manifest_csv=manifest_csv, dataframe=dataframe, transform=transform)
        if tokenizer is None:
            from transformers import DistilBertTokenizerFast

            tokenizer = DistilBertTokenizerFast.from_pretrained(config.TEXT_MODEL_NAME)
        self.tokenizer = tokenizer
        self.dynamic_text = dynamic_text and split == "train"
        self.neutral_text = neutral_text

    def _sample_text(self, row: pd.Series) -> str:
        label = row["class_label"]
        if self.neutral_text:
            return config.NEUTRAL_SYMPTOM_TEXT
        if self.dynamic_text:
            if random.random() < config.TEXT_NOISE_PROBABILITY:
                return random.choice(config.NOISY_SYMPTOM_TEMPLATES)
            return random.choice(config.SYMPTOM_TEMPLATES[label])
        text = row.get("symptom_text", None)
        if isinstance(text, str) and text.strip():
            return text
        return config.GENERIC_SYMPTOM_BY_CLASS[label]

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = super().__getitem__(index)
        row = self.df.iloc[index]
        text = self._sample_text(row)
        encoded = self.tokenizer(
            text,
            padding="max_length",
            truncation=True,
            max_length=config.MAX_TEXT_LENGTH,
            return_tensors="pt",
        )
        item.update(
            {
                "input_ids": encoded["input_ids"].squeeze(0),
                "attention_mask": encoded["attention_mask"].squeeze(0),
                "symptom_text": text,
            }
        )
        return item


def compute_class_weights_tensor(manifest_csv: str | Path | None = None, use_original_train: bool = True):
    import torch

    manifest = load_manifest(manifest_csv)
    weights_df = compute_class_weights_dataframe(manifest, use_original_train=use_original_train)
    return torch.tensor(weights_df["class_weight"].values, dtype=torch.float32)


def create_dataloaders(
    mode: str = "image",
    batch_size: int | None = None,
    tokenizer=None,
    manifest_csv: str | Path | None = None,
    num_workers: int = config.NUM_WORKERS,
    pin_memory: bool = config.PIN_MEMORY,
) -> dict[str, DataLoader]:
    import torch

    if batch_size is None:
        batch_size = config.IMAGE_BATCH_SIZE if mode == "image" else config.MULTIMODAL_BATCH_SIZE

    generator = torch.Generator()
    generator.manual_seed(config.SEED)

    loaders: dict[str, DataLoader] = {}
    for split in ["train", "val", "test"]:
        transform = get_image_transforms(split)
        if mode == "multimodal":
            dataset = PlantDiseaseMultimodalDataset(
                split=split,
                tokenizer=tokenizer,
                manifest_csv=manifest_csv,
                transform=transform,
                dynamic_text=(split == "train"),
            )
        else:
            dataset = PlantDiseaseImageDataset(split=split, manifest_csv=manifest_csv, transform=transform)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=pin_memory,
            worker_init_fn=seed_worker,
            generator=generator,
        )
    return loaders


# ---------------------------------------------------------------------------
# PlantDoc utilities
# ---------------------------------------------------------------------------

def map_plantdoc_label(raw_label: str) -> str | None:
    norm = normalize_label_text(raw_label)
    if "tomato" not in norm:
        return None
    if "early" in norm and "blight" in norm:
        return "Tomato Early Blight"
    if "late" in norm and "blight" in norm:
        return "Tomato Late Blight"
    if "bacterial" in norm and "spot" in norm:
        return "Tomato Bacterial Spot"
    if "leaf" in norm and "mold" in norm:
        return "Tomato Leaf Mold"
    if "healthy" in norm:
        return "Tomato Healthy"
    # In many PlantDoc classification folders, "Tomato leaf" refers to healthy tomato leaf.
    if norm in {"tomato leaf", "tomato leaves", "tomato"}:
        return "Tomato Healthy"
    return None


def collect_plantdoc_manifest(
    plantdoc_root: str | Path,
    min_images_per_class: int = 50,
    text_policy: str = "true_class_generic",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collect PlantDoc tomato images and map them to the five thesis classes.

    text_policy:
    - true_class_generic: assign the generic symptom description for the mapped true class.
    - neutral: assign the same neutral no-symptom text to every image.
    """
    root = resolve_project_path(plantdoc_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"PlantDoc root not found: {root}")

    rows: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    # Folder-based classification layout.
    for image_path in image_file_paths(root):
        mapped = map_plantdoc_label(image_path.parent.name)
        if mapped is None:
            mapped = map_plantdoc_label(" ".join(image_path.parts[-4:-1]))
        if mapped is None:
            continue
        path_str = str(image_path.resolve())
        if path_str in seen_paths:
            continue
        seen_paths.add(path_str)
        rows.append(
            {
                "image_path": path_str,
                "source_label": image_path.parent.name,
                "class_label": mapped,
                "class_index": config.CLASS_TO_IDX[mapped],
                "split": "plantdoc",
            }
        )

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(
            "No PlantDoc tomato images could be mapped. Use the PlantDoc classification folders or verify folder names."
        )

    overlap_rows = []
    counts = df["class_label"].value_counts().reindex(config.CLASS_NAMES, fill_value=0)
    for label in config.CLASS_NAMES:
        count = int(counts[label])
        overlap_rows.append(
            {
                "class_label": label,
                "mapped_image_count": count,
                "sufficient_overlap_ge_50": bool(count >= min_images_per_class),
                "included_in_generalization_test": bool(count >= min_images_per_class),
            }
        )
    overlap_df = pd.DataFrame(overlap_rows)

    sufficient_classes = overlap_df[overlap_df["included_in_generalization_test"]]["class_label"].tolist()
    filtered_df = df[df["class_label"].isin(sufficient_classes)].copy()
    if filtered_df.empty:
        raise RuntimeError(
            f"PlantDoc images were mapped, but no class reached min_images_per_class={min_images_per_class}. "
            "Lower --min-plantdoc-images for exploratory analysis."
        )

    if text_policy == "neutral":
        filtered_df["symptom_text"] = config.NEUTRAL_SYMPTOM_TEXT
    elif text_policy == "true_class_generic":
        filtered_df["symptom_text"] = filtered_df["class_label"].map(config.GENERIC_SYMPTOM_BY_CLASS)
    else:
        raise ValueError("text_policy must be 'true_class_generic' or 'neutral'.")

    config.ensure_project_dirs()
    filtered_df.to_csv(config.PROCESSED_DATA_DIR / "plantdoc_mapped_manifest.csv", index=False)
    overlap_df.to_csv(config.REPORTS_DIR / "plantdoc_class_overlap_summary.csv", index=False)
    return filtered_df.reset_index(drop=True), overlap_df


def inspect_splits() -> None:
    df = load_manifest()
    stats = compute_dataset_statistics(df, "dataset_statistics_table.csv")
    print(stats.to_string(index=False))
    if config.SYMPTOMS_CSV.exists():
        symptoms = pd.read_csv(config.SYMPTOMS_CSV)
        print(f"\nSymptoms rows: {len(symptoms):,}")
        print(symptoms.groupby("class_label").size().reindex(config.CLASS_NAMES, fill_value=0).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 2 dataset preparation utilities.")
    parser.add_argument("--prepare-plantvillage", action="store_true", help="Run PlantVillage filtering/splitting/preparation.")
    parser.add_argument("--plantvillage-root", type=str, default=str(config.RAW_DATA_DIR / "plantvillage"), help="Path to PlantVillage dataset root.")
    parser.add_argument("--symlink", action="store_true", help="Symlink files instead of copying. Copy is safer on Windows.")
    parser.add_argument("--force", action="store_true", help="Delete existing prepared split images before writing new splits.")
    parser.add_argument("--offline-balance", action="store_true", help="Create augmented minority-class training images to match the majority class.")
    parser.add_argument("--no-offline-balance", action="store_true", help="Disable offline minority balancing.")
    parser.add_argument("--inspect-splits", action="store_true", help="Print split statistics from the processed manifest.")
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    if args.prepare_plantvillage:
        offline_balance = args.offline_balance or (config.OFFLINE_BALANCE_MINORITY_CLASSES and not args.no_offline_balance)
        prepare_plantvillage_dataset(
            plantvillage_root=args.plantvillage_root,
            use_symlink=args.symlink,
            force=args.force,
            offline_balance=offline_balance,
            seed=args.seed,
        )
    elif args.inspect_splits:
        inspect_splits()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
