"""
Leaf/branch foreground localization utilities for Phase 10.

Uses classical computer vision so the app can suppress background and run the
classifier/Grad-CAM on a foreground-focused image without requiring annotated
segmentation masks.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from PIL import Image


@dataclass
class LeafROIResult:
    original: Image.Image
    processed: Image.Image
    mask: np.ndarray
    bbox: tuple[int, int, int, int]
    cropped: bool
    mask_coverage: float
    debug_overlay: Image.Image
    is_plant: bool
    plant_reason: str


@dataclass
class PlantDetectionResult:
    is_plant: bool
    vegetation_coverage: float
    green_ratio: float
    edge_density: float
    reason: str


def pil_to_rgb_array(image: Image.Image) -> np.ndarray:
    return np.array(image.convert("RGB"))


def assess_image_quality(image: Image.Image) -> dict[str, float | bool | str]:
    """Estimate whether image is too dark, blurry, or very low contrast."""
    rgb = pil_to_rgb_array(image)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    too_dark = brightness < 45
    too_bright = brightness > 235
    low_contrast = contrast < 22
    blurry = blur_score < 35
    problems = []
    if too_dark:
        problems.append("too dark")
    if too_bright:
        problems.append("too bright/overexposed")
    if low_contrast:
        problems.append("low contrast")
    if blurry:
        problems.append("blurry")
    return {
        "brightness": brightness,
        "contrast": contrast,
        "blur_score": blur_score,
        "too_dark": bool(too_dark),
        "too_bright": bool(too_bright),
        "low_contrast": bool(low_contrast),
        "blurry": bool(blurry),
        "has_quality_warning": bool(problems),
        "message": "; ".join(problems),
    }


def enhance_if_needed(image: Image.Image) -> tuple[Image.Image, dict[str, float | bool | str]]:
    """Apply mild CLAHE/gamma correction only when the image is dark/low contrast."""
    quality = assess_image_quality(image)
    rgb = pil_to_rgb_array(image)
    if not (quality["too_dark"] or quality["low_contrast"]):
        return image.convert("RGB"), quality
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    enhanced = cv2.merge([l2, a, b])
    enhanced_rgb = cv2.cvtColor(enhanced, cv2.COLOR_LAB2RGB)
    if quality["too_dark"]:
        arr = enhanced_rgb.astype(np.float32) / 255.0
        gamma = 0.75
        enhanced_rgb = np.uint8(np.clip((arr ** gamma) * 255, 0, 255))
    return Image.fromarray(enhanced_rgb), quality


def _largest_components(mask: np.ndarray, max_components: int = 8, min_area_ratio: float = 0.002) -> np.ndarray:
    mask = (mask > 0).astype(np.uint8)
    h, w = mask.shape[:2]
    min_area = max(20, int(h * w * min_area_ratio))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    components: list[tuple[int, int]] = []
    for component_id in range(1, n):
        area = int(stats[component_id, cv2.CC_STAT_AREA])
        if area >= min_area:
            components.append((area, component_id))
    components.sort(reverse=True)
    out = np.zeros_like(mask)
    for _area, component_id in components[:max_components]:
        out[labels == component_id] = 255
    return out


def estimate_leaf_branch_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green = ((h >= 25) & (h <= 95) & (s >= 35) & (v >= 30)).astype(np.uint8)
    yellow_brown = ((h >= 8) & (h <= 40) & (s >= 40) & (v >= 32)).astype(np.uint8)
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    exg = 2.0 * g - r - b
    exg_norm = cv2.normalize(exg, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    _thr, exg_otsu = cv2.threshold(exg_norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    exg_mask = ((exg_otsu > 0) & (s >= 25) & (v >= 25)).astype(np.uint8)
    raw = ((green | yellow_brown | exg_mask) * 255).astype(np.uint8)
    cleaned = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8), iterations=1)
    cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8), iterations=2)
    cleaned = cv2.medianBlur(cleaned, 5)
    cleaned = _largest_components(cleaned, max_components=8, min_area_ratio=0.0015)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(cleaned)
    if contours:
        cv2.drawContours(filled, contours, -1, 255, thickness=cv2.FILLED)
    return filled


def _strict_green_ratio(rgb: np.ndarray) -> float:
    """Fraction of pixels that are unambiguously green (true foliage hue), not just
    yellow/brown tones that many non-plant objects (food, wood, skin) can also match.
    Capped at hue 85 (OpenCV 0-179 scale) to exclude cyan/teal fabrics and similar
    non-plant objects that spill into the green band above ~90."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    green = (h >= 25) & (h <= 85) & (s >= 35) & (v >= 30)
    return float(green.mean())


def _edge_density(rgb: np.ndarray, mask: np.ndarray) -> float:
    """Fine-edge density (venation/lesion texture) inside the candidate mask.
    Real leaf close-ups are texture-rich; flat-colored objects are not."""
    if (mask > 0).sum() == 0:
        return 0.0
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 60, 150)
    mask_bool = mask > 0
    return float((edges[mask_bool] > 0).mean())


def detect_plant_content(
    rgb: np.ndarray,
    mask: np.ndarray | None = None,
    min_coverage: float = 0.015,
    min_green_ratio: float = 0.004,
    min_edge_density: float = 0.05,
) -> PlantDetectionResult:
    """Decide whether an image plausibly contains leaf/branch material at all,
    combining color-based vegetation coverage with two checks that resist
    false positives from non-plant objects that happen to share a brown/yellow hue
    across most of the frame (e.g. food, wood, skin): a minimum true-green pixel
    ratio and a minimum leaf-like edge/texture density. Both checks apply no matter
    how much of the frame the color mask covers, since a uniformly colored non-plant
    object (a pie, a wooden table) can otherwise match the hue heuristic wall-to-wall."""
    if mask is None:
        mask = estimate_leaf_branch_mask(rgb)
    coverage = float((mask > 0).mean())
    green_ratio = _strict_green_ratio(rgb)
    edge_density = _edge_density(rgb, mask)

    if coverage < min_coverage:
        return PlantDetectionResult(
            False, coverage, green_ratio, edge_density,
            "No significant leaf/branch-colored region was detected in the image.",
        )
    if green_ratio < min_green_ratio and edge_density < min_edge_density:
        return PlantDetectionResult(
            False, coverage, green_ratio, edge_density,
            "Detected colors resemble foliage tones, but the image lacks the greenness and leaf texture expected of a real plant photo.",
        )
    return PlantDetectionResult(True, coverage, green_ratio, edge_density, "Plant-like leaf/branch content detected.")


def mask_bbox(mask: np.ndarray, margin_ratio: float = 0.08) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    h, w = mask.shape[:2]
    if len(xs) == 0 or len(ys) == 0:
        return 0, 0, w, h
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    margin = int(max(w, h) * margin_ratio)
    return max(0, x1 - margin), max(0, y1 - margin), min(w, x2 + margin), min(h, y2 + margin)


def apply_mask_to_rgb(rgb: np.ndarray, mask: np.ndarray, background_rgb: tuple[int, int, int] = (242, 242, 242)) -> np.ndarray:
    out = np.empty_like(rgb)
    out[:, :] = np.array(background_rgb, dtype=np.uint8)
    out[mask > 0] = rgb[mask > 0]
    return out


def make_debug_overlay(rgb: np.ndarray, mask: np.ndarray, bbox: tuple[int, int, int, int]) -> Image.Image:
    overlay = rgb.copy()
    mask_bool = mask > 0
    tint = overlay.copy()
    tint[:, :, 1] = np.maximum(tint[:, :, 1], 220)
    overlay[mask_bool] = (0.55 * overlay[mask_bool] + 0.45 * tint[mask_bool]).astype(np.uint8)
    x1, y1, x2, y2 = bbox
    cv2.rectangle(overlay, (x1, y1), (x2 - 1, y2 - 1), (255, 0, 0), 3)
    return Image.fromarray(overlay)


def focus_leaf_or_branch(
    image: Image.Image,
    crop: bool = True,
    suppress_background: bool = True,
    enhance_dark: bool = True,
    min_coverage: float = 0.015,
    max_coverage: float = 0.92,
) -> LeafROIResult:
    original = image.convert("RGB")
    working, _quality = enhance_if_needed(original) if enhance_dark else (original, assess_image_quality(original))
    rgb = pil_to_rgb_array(working)
    h, w = rgb.shape[:2]
    mask = estimate_leaf_branch_mask(rgb)
    coverage = float((mask > 0).mean())
    detection = detect_plant_content(rgb, mask=mask, min_coverage=min_coverage)
    if coverage < min_coverage or coverage > max_coverage:
        full_mask = np.full((h, w), 255, dtype=np.uint8)
        return LeafROIResult(
            original=original, processed=working, mask=full_mask, bbox=(0, 0, w, h), cropped=False,
            mask_coverage=coverage, debug_overlay=make_debug_overlay(rgb, full_mask, (0, 0, w, h)),
            is_plant=detection.is_plant, plant_reason=detection.reason,
        )
    bbox = mask_bbox(mask)
    processed_rgb = apply_mask_to_rgb(rgb, mask) if suppress_background else rgb.copy()
    cropped_flag = False
    if crop:
        x1, y1, x2, y2 = bbox
        processed_rgb = processed_rgb[y1:y2, x1:x2]
        cropped_flag = True
    return LeafROIResult(
        original=original, processed=Image.fromarray(processed_rgb), mask=mask, bbox=bbox, cropped=cropped_flag,
        mask_coverage=coverage, debug_overlay=make_debug_overlay(rgb, mask, bbox),
        is_plant=detection.is_plant, plant_reason=detection.reason,
    )


def save_roi_debug(result: LeafROIResult, output_dir: str | Path, prefix: str = "leaf_roi") -> dict[str, str]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "original": output_dir / f"{prefix}_original.png",
        "processed": output_dir / f"{prefix}_processed.png",
        "mask": output_dir / f"{prefix}_mask.png",
        "debug_overlay": output_dir / f"{prefix}_debug_overlay.png",
    }
    result.original.save(paths["original"])
    result.processed.save(paths["processed"])
    Image.fromarray(result.mask).save(paths["mask"])
    result.debug_overlay.save(paths["debug_overlay"])
    return {k: str(v) for k, v in paths.items()}
