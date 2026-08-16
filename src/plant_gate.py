"""Secondary, model-based sanity check for whether an uploaded image plausibly shows
plant material, layered on top of the classical-CV leaf/branch heuristic in
leaf_roi.py. The classical heuristic (color + edge texture) can be fooled by
non-plant objects that happen to share a leaf-like hue (e.g. a pie crust, a wooden
surface). This module adds a second opinion from a general-purpose ImageNet-pretrained
classifier: if it confidently recognizes the image as a specific non-plant object
(a dog, a car, a dish, a landscape...), that overrides a color-only "plant" verdict.

No training data for a bespoke plant/non-plant classifier exists in this project, so
rather than skip the check, this reuses a pretrained model's existing knowledge of
1000 everyday object categories as a zero-shot filter.
"""
from __future__ import annotations

import torch
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

from .cameroon_advice import UNKNOWN_PLANT

_PLANT_KEYWORDS = (
    "corn", "daisy", "rapeseed", "cardoon", "artichoke", "cabbage", "broccoli",
    "cauliflower", "zucchini", "squash", "cucumber", "gourd", "pepper", "fig",
    "pineapple", "banana", "jackfruit", "pomegranate", "strawberry", "lemon",
    "orange", "granny smith", "custard apple", "acorn", "buckeye", "hip,",
    "mushroom", "agaric", "bolete", "gyromitra", "earthstar", "stinkhorn",
    "coral fungus", "hen-of-the-woods", "lady's slipper", "vegetable", "fruit",
    "flower", "tree", "leaf", "branch", "vine", "root", "seed", "pod", "husk",
    "sunflower", "cardoon",
)


def load_generic_classifier(device: torch.device) -> tuple[torch.nn.Module, MobileNet_V3_Small_Weights]:
    weights = MobileNet_V3_Small_Weights.IMAGENET1K_V1
    model = mobilenet_v3_small(weights=weights).to(device).eval()
    return model, weights


def _is_plant_label(label: str) -> bool:
    label_lower = label.lower()
    return any(keyword in label_lower for keyword in _PLANT_KEYWORDS)


def generic_plant_check(
    image: Image.Image,
    model: torch.nn.Module,
    weights: MobileNet_V3_Small_Weights,
    device: torch.device,
    confidence_threshold: float = 0.70,
    topk: int = 5,
) -> dict:
    """Run a general-purpose ImageNet classifier as a second opinion on plant content.

    Returns whether the top predictions look plant/plant-part-related, and whether the
    model is confidently predicting a specific *non*-plant object (which should override
    a color-only "plant" verdict from the classical heuristic). A low-confidence or
    plant-adjacent prediction is treated as inconclusive-but-not-disqualifying, since a
    genuine leaf close-up often doesn't resemble any of ImageNet's 1000 object classes
    well and yields low, scattered confidence -- that is expected, not a red flag.
    """
    preprocess = weights.transforms()
    tensor = preprocess(image.convert("RGB")).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.softmax(model(tensor), dim=1)[0]
    top_probs, top_idx = probs.topk(topk)
    categories = weights.meta["categories"]
    top_labels = [(categories[i], float(p)) for p, i in zip(top_probs.tolist(), top_idx.tolist())]
    plant_like = any(_is_plant_label(label) for label, _p in top_labels)
    top1_label, top1_prob = top_labels[0]
    confident_non_plant = (not plant_like) and top1_prob >= confidence_threshold
    return {
        "top_labels": top_labels,
        "plant_like": plant_like,
        "confident_non_plant": confident_non_plant,
    }


# ---------------------------------------------------------------------------
# Crop-identity cross-check: once an image is confirmed to be a plant, use the
# already-trained multi-crop model's prediction to catch a mismatched crop
# selector (e.g. the photo is an apple leaf, but "Tomato" is selected).
# ---------------------------------------------------------------------------

# Ordered by the exact prefix each multi-crop class label (from
# data/processed/multicrop_class_names.json) starts with. None of these prefixes
# are a substring of another, so plain startswith matching is unambiguous.
_CROP_FAMILY_PREFIXES = (
    "Corn (Maize)", "Cherry (Including Sour)", "Pepper, Bell",
    "Apple", "Blueberry", "Grape", "Orange", "Peach", "Potato",
    "Raspberry", "Soybean", "Squash", "Strawberry", "Tomato",
)

# Maps a multi-crop crop family to the matching src.cameroon_advice.PLANT_CHOICES
# entry. Families with no entry here (Blueberry, Cherry, Orange, Peach, Raspberry)
# aren't selectable in the crop dropdown, so a match against them can't be cross-checked.
_CROP_FAMILY_TO_PLANT_CHOICE = {
    "Apple": "Apple",
    "Corn (Maize)": "Maize / Corn",
    "Grape": "Grape",
    "Pepper, Bell": "Pepper / Bell pepper",
    "Potato": "Potato / Irish potato",
    "Soybean": "Soybean",
    "Squash": "Squash",
    "Strawberry": "Strawberry",
    "Tomato": "Tomato",
}


def crop_family_from_multicrop_label(label: str) -> str | None:
    for prefix in _CROP_FAMILY_PREFIXES:
        if label.startswith(prefix):
            return prefix
    return None


def check_crop_match(predicted_label: str, confidence: float, selected_plant_choice: str, confidence_threshold: float = 0.90) -> dict:
    """Cross-check the crop family implied by the multi-crop model's top prediction
    against the user-selected crop/plant dropdown. Only flags a mismatch when the
    model is confident and the predicted crop maps to a selectable dropdown entry;
    otherwise it's inconclusive rather than wrong, so it doesn't block anything."""
    family = crop_family_from_multicrop_label(predicted_label)
    predicted_choice = _CROP_FAMILY_TO_PLANT_CHOICE.get(family) if family else None
    mismatch = (
        confidence >= confidence_threshold
        and predicted_choice is not None
        and selected_plant_choice != UNKNOWN_PLANT
        and predicted_choice != selected_plant_choice
    )
    return {"predicted_choice": predicted_choice, "confidence": confidence, "mismatch": mismatch}
