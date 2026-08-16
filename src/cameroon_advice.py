"""Cameroon/Buea-aware farmer advice for the Streamlit app."""
from __future__ import annotations

import re

UNKNOWN_PLANT = "Unknown / I am not sure"
PLANT_CHOICES = [
    UNKNOWN_PLANT,
    "Tomato",
    "Maize / Corn",
    "Cassava",
    "Cocoa",
    "Plantain / Banana",
    "Beans",
    "Potato / Irish potato",
    "Pepper / Bell pepper",
    "Huckleberry / Njama njama",
    "Cocoyam / Taro",
    "Yam",
    "Apple",
    "Grape",
    "Soybean",
    "Squash",
    "Strawberry",
]
COMMON_BUEA_CROPS = ["plantain/banana", "cassava", "cocoyam/taro", "maize/corn", "beans", "tomato", "pepper", "huckleberry/njama njama", "cocoa", "potato/Irish potato"]
CAMEROON_CONTEXT_NOTE = (
    "Cameroon/Buea context: start with sanitation, pruning, drainage, crop rotation, clean seedlings, and early scouting. "
    "For chemicals, buy only labelled products from a licensed agro-input shop and confirm crop, disease, dosage, PPE, and pre-harvest interval locally."
)
FUNGICIDE_SUGGESTIONS = {
    "Tomato Early Blight": ["mancozeb/contact protectant", "chlorothalonil/contact protectant where registered", "copper-based protectant where registered"],
    "Tomato Late Blight": ["mancozeb/contact protectant", "registered late-blight oomycete fungicide where legal", "copper-based protectant where registered"],
    "Tomato Leaf Mold": ["copper-based fungicide where registered", "chlorothalonil/contact protectant where registered", "registered broad-spectrum tomato fungicide after improving ventilation"],
    "Tomato Bacterial Spot": ["copper hydroxide/copper oxychloride where registered", "copper + mancozeb mixtures only if locally recommended and registered"],
    "Tomato Healthy": [],
}
TOMATO_LOCAL_DISEASE_TEXT = {
    "Tomato Healthy": {"summary": "The tomato leaf looks healthy based on the current model output.", "management": "Continue scouting twice per week, especially after rain. Keep leaves away from wet soil, water near the base, remove weeds, and avoid unnecessary spraying."},
    "Tomato Early Blight": {"summary": "Early blight usually starts on older lower tomato leaves as brown spots, often with yellowing or target-like rings. Humid Buea conditions can speed spread.", "management": "Remove infected lower leaves, stake/prune for airflow, avoid overhead watering, mulch to reduce soil splash, rotate away from tomato/pepper/potato, and remove residues."},
    "Tomato Late Blight": {"summary": "Late blight is fast-moving and favored by cool, wet, humid weather. It often causes large water-soaked brown patches and rapid leaf collapse.", "management": "Act quickly: remove severely infected leaves/plants, avoid wet foliage, do not compost badly infected material, improve spacing, and seek urgent local advice after rainfall."},
    "Tomato Bacterial Spot": {"summary": "Bacterial spot often appears as many small dark leaf spots, sometimes with yellow halos, and spreads easily when leaves are wet.", "management": "Use clean seedlings, avoid handling/pruning wet plants, remove infected debris, avoid overhead watering, rotate crops, and disinfect tools. Prevention is very important."},
    "Tomato Leaf Mold": {"summary": "Leaf mold is favored by humid, poorly ventilated conditions and often shows yellow patches on top with fuzzy olive growth underneath.", "management": "Reduce humidity, space/stake plants, prune for airflow, remove affected leaves, avoid dense canopy, and use resistant varieties when available."},
}
GENERAL_PLANT_ADVICE = {
    "Maize / Corn": "For maize, check whether lesions are rust-like, streak-like, gray leaf spot-like, or nutrient stress. Avoid continuous maize on infected residues and seek local diagnosis before spraying.",
    "Cassava": "For cassava, many serious problems are viral or bacterial, so fungicides may not help. Use clean cuttings, rogue severely diseased plants, and ask for resistant varieties locally.",
    "Cocoa": "For cocoa, leaf symptoms alone may not identify black pod or mirids. Improve shade/airflow, remove diseased pods/debris, and ask for crop-specific advice before copper use.",
    "Plantain / Banana": "For plantain/banana, leaf streak symptoms may indicate Sigatoka-like disease, but nutrient stress can look similar. Remove old infected leaves carefully and improve drainage/spacing.",
    "Beans": "For beans, consider angular leaf spot, rust, bacterial blight, or nutrient stress. Use clean seed, rotate crops, and avoid working crop when wet.",
    "Potato / Irish potato": "For potato, early/late blight can resemble tomato blights. Remove infected foliage when severe, improve spacing, and verify a registered potato fungicide before spraying.",
    "Pepper / Bell pepper": "For pepper, bacterial spot and fungal leaf spots are possible. Use clean seedlings, avoid overhead irrigation, and rotate with non-solanaceous crops.",
}
QUESTION_WORDS = {"what", "why", "how", "when", "where", "which", "can", "should", "do", "does", "is", "are", "spray", "fungicide", "chemical", "treat", "control", "manage", "cure", "prevent"}
SYMPTOM_TERMS = ["spot", "spots", "yellow", "yellowing", "brown", "black", "mold", "mould", "wilt", "wilting", "dry", "holes", "curl", "curling", "patch", "lesion", "rot", "rust", "blight", "powder", "fuzzy", "underside", "water-soaked", "burnt"]


def normalize_plant_name(plant_choice: str | None) -> str:
    return plant_choice.strip() if plant_choice and plant_choice.strip() else UNKNOWN_PLANT


def is_question_or_request(text: str | None) -> bool:
    if not text or not text.strip():
        return False
    lowered = text.strip().lower()
    if "?" in lowered:
        return True
    return bool(set(re.findall(r"[a-zA-Z]+", lowered)).intersection(QUESTION_WORDS))


def looks_like_symptoms(text: str | None) -> bool:
    if not text or not text.strip():
        return False
    lowered = text.lower()
    return any(term in lowered for term in SYMPTOM_TERMS)


def text_for_model(user_text: str | None, neutral_text: str) -> str:
    return user_text.strip() if user_text and looks_like_symptoms(user_text) else neutral_text


def fungicide_text(pred_label: str, plant_choice: str) -> str:
    plant_choice = normalize_plant_name(plant_choice)
    if plant_choice == UNKNOWN_PLANT:
        return "No crop-specific fungicide suggestion is shown because the crop is unknown. Select the crop first or ask a local extension worker to identify it."
    if plant_choice != "Tomato":
        return f"No disease-specific fungicide suggestion is shown for {plant_choice} from the tomato checkpoint. Train/use the multi-crop model or get crop-specific local diagnosis."
    suggestions = FUNGICIDE_SUGGESTIONS.get(pred_label, [])
    if not suggestions:
        return "No fungicide is recommended for a healthy prediction. Monitor and avoid unnecessary pesticide use."
    return "Ask a licensed agro-input dealer or extension worker about registered products containing: " + "; ".join(suggestions) + ". Use label rate only; respect PPE and pre-harvest interval."


def build_question_answer(pred_label: str, plant_choice: str, user_text: str | None, confidence: float) -> str:
    if not is_question_or_request(user_text):
        return ""
    plant_choice = normalize_plant_name(plant_choice)
    if plant_choice == UNKNOWN_PLANT:
        return "You asked a question, but the crop is not known. The app can discuss general plant-health risk, but it should not recommend a crop-specific fungicide."
    if plant_choice != "Tomato" and pred_label.startswith("Tomato"):
        return f"You selected {plant_choice}, but the currently loaded core checkpoint is tomato-trained. Treat the tomato result as a limitation, not a reliable diagnosis for this crop."
    if confidence < 0.60:
        return "Prediction confidence is low. Retake a clearer close-up image and verify with a local extension worker before treatment."
    if any(word in (user_text or "").lower() for word in ["fungicide", "spray", "chemical"]):
        return fungicide_text(pred_label, plant_choice)
    return f"Based on the selected crop and model result, the likely issue is {pred_label}. Use the management recommendation first and consider chemical control only after local confirmation."


def disease_information(pred_label: str, plant_choice: str, confidence: float, user_text: str | None = None) -> dict[str, str]:
    plant_choice = normalize_plant_name(plant_choice)
    if plant_choice == "Tomato" or pred_label.startswith("Tomato"):
        base = TOMATO_LOCAL_DISEASE_TEXT.get(pred_label, {})
        summary = base.get("summary", "The model returned a tomato-class prediction.")
        management = base.get("management", "Use sanitation, monitoring, and local extension support.")
    else:
        summary = f"The selected crop is {plant_choice}, but the current tomato model cannot diagnose this crop reliably."
        management = GENERAL_PLANT_ADVICE.get(plant_choice, "Use a clear close-up image, inspect both leaf surfaces, isolate badly affected plants where possible, and seek local expert diagnosis.")
    return {"summary": summary, "management": management, "fungicides": fungicide_text(pred_label, plant_choice), "question_answer": build_question_answer(pred_label, plant_choice, user_text, confidence), "context_note": CAMEROON_CONTEXT_NOTE}


def plant_warning_for_model(plant_choice: str, using_multicrop_model: bool = False) -> str:
    plant_choice = normalize_plant_name(plant_choice)
    if using_multicrop_model:
        return ""
    if plant_choice == UNKNOWN_PLANT:
        return "Crop not selected. The tomato checkpoint can still run, but crop-specific fungicide advice is suppressed."
    if plant_choice != "Tomato":
        return f"You selected {plant_choice}. The current trained checkpoint is tomato-only, so do not treat a tomato-class output as reliable for this crop. Train the multi-crop model first."
    return ""
