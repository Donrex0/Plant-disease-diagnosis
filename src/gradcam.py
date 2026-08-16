"""
Grad-CAM explainability for the EfficientNet image branch.

Examples:

    python -m src.gradcam --mode image --split test --max-per-class 2 --include-misclassified 2
    python -m src.gradcam --mode multimodal --split test --max-per-class 2 --include-misclassified 2
    python -m src.gradcam --mode image --plantdoc-root data/raw/PlantDoc-Dataset --plantdoc-examples 2
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import config
from .dataset import (
    PlantDiseaseImageDataset,
    PlantDiseaseMultimodalDataset,
    collect_plantdoc_manifest,
    get_image_transforms,
    load_manifest,
)
from .evaluate import forward_eval, load_model_for_mode, predict_loader
from .text_model import get_tokenizer, tokenize_texts
from .utils import get_device, resolve_project_path, save_json, seed_worker, set_seed


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def preprocess_single_image(image_path: str | Path) -> torch.Tensor:
    transform = get_image_transforms("test")
    image = Image.open(image_path).convert("RGB")
    return transform(image).unsqueeze(0)


def resize_rgb_image(image_path: str | Path, size: tuple[int, int] | None = None) -> np.ndarray:
    image = Image.open(image_path).convert("RGB")
    if size is not None:
        image = image.resize(size)
    return np.array(image)


def overlay_cam_on_image(rgb_image: np.ndarray, cam: np.ndarray, alpha: float = 0.45) -> tuple[np.ndarray, np.ndarray]:
    cam_uint8 = np.uint8(255 * cam)
    heatmap_bgr = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
    overlay = np.uint8(np.clip((1 - alpha) * rgb_image + alpha * heatmap_rgb, 0, 255))
    return heatmap_rgb, overlay


def save_side_by_side(original: np.ndarray, heatmap: np.ndarray, overlay: np.ndarray, output_path: str | Path, title: str = "") -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    h, w, _ = original.shape
    gap = 12
    header = 42 if title else 0
    canvas = Image.new("RGB", (w * 3 + gap * 2, h + header), "white")
    if title:
        draw = ImageDraw.Draw(canvas)
        draw.text((10, 10), title, fill=(0, 0, 0))
    y0 = header
    canvas.paste(Image.fromarray(original), (0, y0))
    canvas.paste(Image.fromarray(heatmap), (w + gap, y0))
    canvas.paste(Image.fromarray(overlay), (2 * (w + gap), y0))
    canvas.save(output_path)


# ---------------------------------------------------------------------------
# Grad-CAM implementation
# ---------------------------------------------------------------------------

class GradCAMGenerator:
    """Minimal Grad-CAM implementation using hooks on the EfficientNet target layer."""

    def __init__(self, model, mode: str, device: torch.device, tokenizer=None) -> None:
        self.model = model
        self.mode = mode
        self.device = device
        self.tokenizer = tokenizer
        self.target_layer = model.get_gradcam_target_layer()
        self.activations = None
        self.gradients = None

    def _forward_hook(self, _module, _inputs, output):
        self.activations = output.detach()

    def _backward_hook(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def _forward(self, image_tensor: torch.Tensor, symptom_text: str | None = None) -> torch.Tensor:
        if self.mode == "multimodal":
            text = symptom_text or config.NEUTRAL_SYMPTOM_TEXT
            encoded = tokenize_texts([text], tokenizer=self.tokenizer, device=self.device)
            return self.model(image_tensor, encoded["input_ids"], encoded["attention_mask"])
        return self.model(image_tensor)

    def generate(
        self,
        image_path: str | Path,
        symptom_text: str | None = None,
        target_class: int | None = None,
    ) -> dict[str, Any]:
        self.model.eval()
        self.activations = None
        self.gradients = None
        image_tensor = preprocess_single_image(image_path).to(self.device)

        forward_handle = self.target_layer.register_forward_hook(self._forward_hook)
        backward_handle = self.target_layer.register_full_backward_hook(self._backward_hook)
        try:
            logits = self._forward(image_tensor, symptom_text=symptom_text)
            probs = torch.softmax(logits, dim=1)
            pred_class = int(torch.argmax(probs, dim=1).item())
            class_index = pred_class if target_class is None else int(target_class)
            score = logits[:, class_index].sum()
            self.model.zero_grad(set_to_none=True)
            score.backward()

            if self.activations is None or self.gradients is None:
                raise RuntimeError("Grad-CAM hooks did not capture activations/gradients.")

            weights = self.gradients.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * self.activations).sum(dim=1, keepdim=True))
            cam = torch.nn.functional.interpolate(
                cam,
                size=(config.IMAGE_SIZE, config.IMAGE_SIZE),
                mode="bilinear",
                align_corners=False,
            )
            cam = cam.squeeze().detach().cpu().numpy()
            cam = cam - cam.min()
            cam = cam / (cam.max() + 1e-8)
            original = resize_rgb_image(image_path, size=(config.IMAGE_SIZE, config.IMAGE_SIZE))
            heatmap, overlay = overlay_cam_on_image(original, cam)
            return {
                "cam": cam,
                "original": original,
                "heatmap": heatmap,
                "overlay": overlay,
                "pred_class": pred_class,
                "pred_label": config.IDX_TO_CLASS[pred_class],
                "confidence": float(probs[0, pred_class].detach().cpu()),
                "target_class": class_index,
                "target_label": config.IDX_TO_CLASS[class_index],
            }
        finally:
            forward_handle.remove()
            backward_handle.remove()


# ---------------------------------------------------------------------------
# Required thesis heatmap selection
# ---------------------------------------------------------------------------

def build_split_loader_for_selection(mode: str, split: str = "test", batch_size: int = 32):
    tokenizer = get_tokenizer() if mode == "multimodal" else None
    transform = get_image_transforms("test")
    if mode == "multimodal":
        dataset = PlantDiseaseMultimodalDataset(
            split=split,
            tokenizer=tokenizer,
            transform=transform,
            dynamic_text=False,
        )
    else:
        dataset = PlantDiseaseImageDataset(split=split, transform=transform)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=seed_worker,
    )
    return loader, tokenizer


def select_required_examples(
    model,
    mode: str,
    device: torch.device,
    split: str = "test",
    max_per_class: int = 2,
    include_misclassified: int = 2,
) -> tuple[pd.DataFrame, Any]:
    loader, tokenizer = build_split_loader_for_selection(mode, split=split)
    pred_df = predict_loader(model, loader, "multimodal" if mode == "multimodal" else "image", device)

    selected_rows: list[pd.Series] = []
    correct_df = pred_df[pred_df["correct"]].copy()
    for label in config.CLASS_NAMES:
        rows = correct_df[correct_df["true_label"] == label].head(max_per_class)
        for _, row in rows.iterrows():
            row = row.copy()
            row["selection_reason"] = f"correct_{label}"
            selected_rows.append(row)

    incorrect_df = pred_df[~pred_df["correct"]].head(include_misclassified)
    for _, row in incorrect_df.iterrows():
        row = row.copy()
        row["selection_reason"] = "misclassified"
        selected_rows.append(row)

    selected_df = pd.DataFrame(selected_rows)
    return selected_df, tokenizer


def save_gradcam_outputs(
    generator: GradCAMGenerator,
    selected_df: pd.DataFrame,
    output_subdir: str,
) -> pd.DataFrame:
    out_dir = config.GRADCAM_DIR / output_subdir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows: list[dict[str, Any]] = []
    for idx, row in tqdm(list(selected_df.iterrows()), desc="Saving Grad-CAM outputs"):
        image_path = row["image_path"]
        true_label = row.get("true_label", "unknown")
        symptom_text = row.get("symptom_text", config.GENERIC_SYMPTOM_BY_CLASS.get(true_label, config.NEUTRAL_SYMPTOM_TEXT))
        result = generator.generate(image_path=image_path, symptom_text=symptom_text)
        base = f"{len(manifest_rows):03d}_{row.get('selection_reason', 'example')}_{Path(image_path).stem}"
        base = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in base)
        original_path = out_dir / f"{base}_original.png"
        heatmap_path = out_dir / f"{base}_heatmap.png"
        overlay_path = out_dir / f"{base}_overlay.png"
        side_path = out_dir / f"{base}_side_by_side.png"
        Image.fromarray(result["original"]).save(original_path)
        Image.fromarray(result["heatmap"]).save(heatmap_path)
        Image.fromarray(result["overlay"]).save(overlay_path)
        title = (
            f"True: {true_label} | Pred: {result['pred_label']} "
            f"({result['confidence']:.2%}) | {row.get('selection_reason', '')}"
        )
        save_side_by_side(result["original"], result["heatmap"], result["overlay"], side_path, title=title)
        manifest_rows.append(
            {
                "image_path": image_path,
                "true_label": true_label,
                "pred_label": result["pred_label"],
                "confidence": result["confidence"],
                "selection_reason": row.get("selection_reason", ""),
                "original_output": str(original_path),
                "heatmap_output": str(heatmap_path),
                "overlay_output": str(overlay_path),
                "side_by_side_output": str(side_path),
            }
        )
    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(out_dir / "gradcam_manifest.csv", index=False)
    return manifest_df


def generate_required_gradcams(
    mode: str = "image",
    split: str = "test",
    max_per_class: int = 2,
    include_misclassified: int = 2,
    plantdoc_root: str | None = None,
    plantdoc_examples: int = 2,
) -> pd.DataFrame:
    set_seed(config.SEED)
    config.ensure_project_dirs()
    device = get_device()
    model, model_tag = load_model_for_mode(mode, device=device)
    selected_df, tokenizer = select_required_examples(
        model=model,
        mode=mode,
        device=device,
        split=split,
        max_per_class=max_per_class,
        include_misclassified=include_misclassified,
    )
    generator = GradCAMGenerator(model=model, mode=mode, device=device, tokenizer=tokenizer)
    manifest_df = save_gradcam_outputs(generator, selected_df, output_subdir=f"{model_tag}_{split}")

    if plantdoc_root:
        plantdoc_df, _ = collect_plantdoc_manifest(plantdoc_root, min_images_per_class=1, text_policy="true_class_generic")
        plantdoc_examples_df = plantdoc_df.groupby("class_label", group_keys=False).head(plantdoc_examples).copy()
        plantdoc_examples_df["true_label"] = plantdoc_examples_df["class_label"]
        plantdoc_examples_df["selection_reason"] = "plantdoc_real_world"
        plantdoc_manifest = save_gradcam_outputs(generator, plantdoc_examples_df, output_subdir=f"{model_tag}_plantdoc")
        manifest_df = pd.concat([manifest_df, plantdoc_manifest], ignore_index=True)

    save_json(
        {
            "mode": mode,
            "split": split,
            "max_per_class": max_per_class,
            "include_misclassified": include_misclassified,
            "total_gradcam_outputs": int(len(manifest_df)),
        },
        config.REPORTS_DIR / f"{model_tag}_gradcam_summary.json",
    )
    print(f"Saved Grad-CAM outputs under {config.GRADCAM_DIR}")
    return manifest_df


# ---------------------------------------------------------------------------
# App helper
# ---------------------------------------------------------------------------

def generate_gradcam_for_app(model, mode: str, image_path: str | Path, symptom_text: str | None, device, tokenizer=None) -> np.ndarray:
    generator = GradCAMGenerator(model=model, mode=mode, device=device, tokenizer=tokenizer)
    result = generator.generate(image_path=image_path, symptom_text=symptom_text)
    return result["overlay"]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM heatmaps.")
    parser.add_argument("--mode", choices=["image", "multimodal"], default="image")
    parser.add_argument("--split", choices=["train", "val", "test"], default="test")
    parser.add_argument("--max-per-class", type=int, default=2)
    parser.add_argument("--include-misclassified", type=int, default=2)
    parser.add_argument("--plantdoc-root", type=str, default=None)
    parser.add_argument("--plantdoc-examples", type=int, default=2)
    args = parser.parse_args()
    generate_required_gradcams(
        mode=args.mode,
        split=args.split,
        max_per_class=args.max_per_class,
        include_misclassified=args.include_misclassified,
        plantdoc_root=args.plantdoc_root,
        plantdoc_examples=args.plantdoc_examples,
    )


if __name__ == "__main__":
    main()
