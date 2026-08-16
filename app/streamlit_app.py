"""Streamlit app with Phase 10 upgrades: ROI foreground focus, image-quality checks,
Cameroon-aware advice, question/symptom text handling, and optional multi-crop model.
"""
from __future__ import annotations

import hmac
import html
import json
import os
import re
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src import config  # noqa: E402
from src.cameroon_advice import PLANT_CHOICES, UNKNOWN_PLANT, COMMON_BUEA_CROPS, disease_information, plant_warning_for_model, text_for_model  # noqa: E402
from src.dataset import get_image_transforms  # noqa: E402
from src.evaluate import load_model_for_mode  # noqa: E402
from src.gradcam import generate_gradcam_for_app  # noqa: E402
from src.leaf_roi import assess_image_quality, focus_leaf_or_branch  # noqa: E402
from src.multicrop import MULTICROP_CHECKPOINT, load_multicrop_checkpoint  # noqa: E402
from src.plant_classifier import PLANT_GATE_CHECKPOINT, load_plant_gate_classifier, predict_is_plant  # noqa: E402
from src.plant_gate import check_crop_match, generic_plant_check, load_generic_classifier  # noqa: E402
from src.text_model import get_tokenizer, tokenize_texts  # noqa: E402
from src.utils import get_device, set_seed  # noqa: E402

st.set_page_config(page_title="Tomato Disease Diagnosis", page_icon="🍅", layout="wide")
set_seed(config.SEED)

@st.cache_resource(show_spinner=False)
def cached_device():
    return get_device()

@st.cache_data(show_spinner=False)
def load_test_accuracy(report_name: str) -> float | None:
    path = config.REPORTS_DIR / report_name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text())["accuracy"]
    except (KeyError, ValueError):
        return None

@st.cache_resource(show_spinner=True)
def cached_tomato_model(mode: str):
    device = cached_device()
    model, model_tag = load_model_for_mode(mode, device=device)
    tokenizer = get_tokenizer() if mode == "multimodal" else None
    return model, model_tag, tokenizer, device

@st.cache_resource(show_spinner=True)
def cached_multicrop_model():
    device = cached_device()
    model, class_names = load_multicrop_checkpoint(device=device)
    return model, class_names, device

@st.cache_resource(show_spinner="Loading plant-content safety check...")
def cached_generic_classifier():
    return load_generic_classifier(cached_device())

@st.cache_resource(show_spinner="Loading trained plant/non-plant safety gate...")
def cached_plant_gate_classifier():
    return load_plant_gate_classifier(cached_device())

PLANT_GATE_THRESHOLD = 0.5

def preprocess_image(pil_image: Image.Image) -> torch.Tensor:
    return get_image_transforms("test")(pil_image.convert("RGB")).unsqueeze(0)

def save_temp(pil_image: Image.Image, name: str) -> Path:
    temp_dir = Path(tempfile.gettempdir()) / "plant_disease_multimodal_app"
    temp_dir.mkdir(parents=True, exist_ok=True)
    path = temp_dir / name
    pil_image.convert("RGB").save(path)
    return path

def speak_button(text: str, key: str, label: str = "\U0001F50A Listen to this") -> None:
    """Browser-native text-to-speech button (Web Speech API) so users who cannot read
    or write can hear results/instructions spoken aloud. Runs entirely client-side in
    the browser -- no server-side TTS model, no external API, no internet call."""
    safe_key = re.sub(r"[^a-zA-Z0-9_]", "_", key)
    safe_text = html.escape(re.sub(r"\s+", " ", text).strip())
    components.html(
        f"""
        <div style="font-family: sans-serif; display:flex; gap:8px; align-items:center;">
          <button id="speak_{safe_key}" style="background:#2E7D32;color:#fff;border:none;
            padding:10px 16px;border-radius:8px;font-size:15px;cursor:pointer;">
            {label}
          </button>
          <button id="stop_{safe_key}" style="background:#EFF5EE;color:#1B2B1E;
            border:1px solid #2E7D32;padding:10px 16px;border-radius:8px;font-size:15px;cursor:pointer;">
            &#9209; Stop
          </button>
          <span id="status_{safe_key}" style="font-size:13px;color:#555;"></span>
        </div>
        <div id="text_{safe_key}" style="display:none;">{safe_text}</div>
        <script>
          (function() {{
            const spokenText = document.getElementById("text_{safe_key}").innerText;
            const statusEl = document.getElementById("status_{safe_key}");
            document.getElementById("speak_{safe_key}").onclick = function() {{
              if (!("speechSynthesis" in window)) {{
                statusEl.innerText = "Speech not supported in this browser.";
                return;
              }}
              window.speechSynthesis.cancel();
              const utter = new SpeechSynthesisUtterance(spokenText);
              utter.lang = "en-US";
              utter.rate = 0.95;
              statusEl.innerText = "Speaking...";
              utter.onend = function() {{ statusEl.innerText = ""; }};
              window.speechSynthesis.speak(utter);
            }};
            document.getElementById("stop_{safe_key}").onclick = function() {{
              window.speechSynthesis.cancel();
              statusEl.innerText = "";
            }};
          }})();
        </script>
        """,
        height=54,
    )


def probability_table(probs: np.ndarray, class_names: Sequence[str]) -> pd.DataFrame:
    return pd.DataFrame({"Class": list(class_names), "Probability": probs}).sort_values("Probability", ascending=False).reset_index(drop=True)

def predict_tomato(mode: str, image: Image.Image, symptom_text: str | None = None):
    model, _tag, tokenizer, device = cached_tomato_model(mode)
    image_tensor = preprocess_image(image).to(device)
    model.eval()
    with torch.no_grad():
        if mode == "multimodal":
            encoded = tokenize_texts([symptom_text or config.NEUTRAL_SYMPTOM_TEXT], tokenizer=tokenizer, device=device)
            logits = model(image_tensor, encoded["input_ids"], encoded["attention_mask"])
        else:
            logits = model(image_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy()[0]
    pred_idx = int(np.argmax(probs))
    return probs, pred_idx, float(probs[pred_idx]), model, tokenizer, device, config.CLASS_NAMES

def predict_multicrop(image: Image.Image):
    model, class_names, device = cached_multicrop_model()
    image_tensor = preprocess_image(image).to(device)
    model.eval()
    with torch.no_grad():
        probs = torch.softmax(model(image_tensor), dim=1).cpu().numpy()[0]
    pred_idx = int(np.argmax(probs))
    return probs, pred_idx, float(probs[pred_idx]), model, None, device, class_names

def dynamic_image_gradcam(model, image: Image.Image, device, alpha: float = 0.45) -> np.ndarray:
    image_tensor = preprocess_image(image).to(device)
    target_layer = model.get_gradcam_target_layer()
    activations = {}; gradients = {}
    def fwd(_m, _i, out): activations["v"] = out.detach()
    def bwd(_m, _gin, gout): gradients["v"] = gout[0].detach()
    h1 = target_layer.register_forward_hook(fwd); h2 = target_layer.register_full_backward_hook(bwd)
    try:
        model.eval(); logits = model(image_tensor); idx = int(logits.argmax(1).item()); score = logits[:, idx].sum()
        model.zero_grad(set_to_none=True); score.backward()
        weights = gradients["v"].mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations["v"]).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(cam, size=(config.IMAGE_SIZE, config.IMAGE_SIZE), mode="bilinear", align_corners=False)
        cam = cam.squeeze().detach().cpu().numpy(); cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
        base = np.array(image.convert("RGB").resize((config.IMAGE_SIZE, config.IMAGE_SIZE)))
        return np.uint8(np.clip((1 - alpha) * base + alpha * heatmap, 0, 255))
    finally:
        h1.remove(); h2.remove()

def render_result(mode_label: str, probs: np.ndarray, pred_idx: int, confidence: float, model, tokenizer, device, processed_image: Image.Image, processed_path: Path, symptom_text_for_model: str, user_text: str, plant_choice: str, class_names: Sequence[str], is_multicrop: bool = False):
    pred_label = class_names[pred_idx]
    st.subheader(mode_label)
    c1, c2 = st.columns([1, 1])
    with c1:
        st.metric("Predicted class", pred_label, f"{confidence * 100:.1f}% confidence")
        if confidence < 0.60:
            st.warning("Confidence is below 60%. Retake a clearer close-up leaf image and verify locally before treatment.")
        warning = plant_warning_for_model(plant_choice, using_multicrop_model=is_multicrop)
        if warning:
            st.warning(warning)
        advice = disease_information(pred_label, plant_choice, confidence, user_text=user_text)
        st.write("**Disease information**"); st.write(advice["summary"])
        st.write("**Management recommendation**"); st.info(advice["management"])
        if advice.get("question_answer"):
            st.write("**Answer to farmer/user question**"); st.success(advice["question_answer"])
        st.write("**Fungicide / input guidance**"); st.warning(advice["fungicides"])
        st.caption(advice["context_note"])
        spoken = (
            f"Result: {mode_label}. Predicted class: {pred_label}, {confidence * 100:.0f} percent confidence. "
            + ("Warning: confidence is below 60 percent, retake a clearer close-up leaf image and verify locally before treatment. " if confidence < 0.60 else "")
            + (f"{warning}. " if warning else "")
            + f"Disease information: {advice['summary']} "
            + f"Management recommendation: {advice['management']} "
            + (f"Answer to your question: {advice['question_answer']} " if advice.get("question_answer") else "")
            + f"Fungicide or input guidance: {advice['fungicides']} "
            + advice["context_note"]
        )
        speak_button(spoken, key=f"result_{mode_label}")
    with c2:
        df = probability_table(probs, class_names)
        st.bar_chart(df.set_index("Class")); st.dataframe(df, width="stretch", hide_index=True)
    try:
        if is_multicrop:
            overlay = dynamic_image_gradcam(model, processed_image, device)
        else:
            mode_key = "multimodal" if mode_label.lower().startswith("multimodal") else "image"
            overlay = generate_gradcam_for_app(model=model, mode=mode_key, image_path=processed_path, symptom_text=symptom_text_for_model if mode_key == "multimodal" else None, device=device, tokenizer=tokenizer)
        st.image(overlay, caption="Grad-CAM heatmap on detected leaf/branch ROI", width=650)
    except Exception as exc:
        st.warning(f"Grad-CAM could not be generated: {exc}")

def _admin_password() -> str:
    """Resolve the admin password from Streamlit secrets or an environment
    variable, falling back to a documented local-dev default so the demo
    still runs out of the box. Real deployments should set this via
    .streamlit/secrets.toml (key "admin_password") or the ADMIN_PASSWORD
    env var rather than relying on the default."""
    try:
        secret = st.secrets.get("admin_password")
    except Exception:
        secret = None
    return secret or os.environ.get("ADMIN_PASSWORD") or "admin123"

def _bytes_to_human(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ["B", "KB", "MB", "GB"]:
        if size < 1024:
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} TB"

def render_admin_login() -> None:
    st.caption("Restricted to the system administrator. Authenticate to manage checkpoints, project files, and deployment resources.")
    password = st.text_input("Admin password", type="password", key="admin_password_input")
    if st.button("Authenticate", key="admin_authenticate_button"):
        if hmac.compare_digest(password, _admin_password()):
            st.session_state["admin_authenticated"] = True
            st.rerun()
        else:
            st.error("Incorrect password.")

def render_admin_panel() -> None:
    st.success("Authenticated as System Administrator.")
    if st.button("Log out", key="admin_logout_button"):
        st.session_state["admin_authenticated"] = False
        st.rerun()

    st.markdown("**Checkpoints**")
    checkpoint_files = sorted(config.CHECKPOINTS_DIR.glob("*.pth")) if config.CHECKPOINTS_DIR.exists() else []
    if not checkpoint_files:
        st.write("No checkpoint files found.")
    else:
        for ckpt in checkpoint_files:
            stat = ckpt.stat()
            c1, c2, c3 = st.columns([3, 1, 1])
            c1.write(ckpt.name)
            c2.write(_bytes_to_human(stat.st_size))
            c3.write(datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M"))
        active = {"Image-only": config.BEST_IMAGE_ONLY_MODEL.name, "Multimodal": config.BEST_MULTIMODAL_MODEL.name}
        st.caption("Active checkpoints -- " + ", ".join(f"{label}: {name}" for label, name in active.items()))
        removable = [c for c in checkpoint_files if c.name not in active.values()]
        if removable:
            to_delete = st.selectbox("Remove a non-active checkpoint", [c.name for c in removable], key="admin_ckpt_delete_select")
            if st.checkbox(f"Confirm permanent deletion of {to_delete}", key="admin_ckpt_delete_confirm"):
                if st.button("Delete checkpoint", key="admin_ckpt_delete_button"):
                    (config.CHECKPOINTS_DIR / to_delete).unlink()
                    st.success(f"Deleted {to_delete}.")
                    st.rerun()

    st.markdown("**Project files**")
    if config.REPORTS_DIR.exists():
        report_files = sorted(config.REPORTS_DIR.glob("*"))
        st.write(f"{len(report_files)} file(s) in `{config.REPORTS_DIR.relative_to(config.ROOT_DIR)}`")
        with st.expander("Show report/output files"):
            for f in report_files:
                st.write(f"{f.name} -- {_bytes_to_human(f.stat().st_size)}")
    else:
        st.write("Reports directory not found.")

    st.markdown("**Deployment resources**")
    d1, d2, d3 = st.columns(3)
    d1.metric("Device", str(cached_device()))
    d2.metric("Image-only checkpoint", "loaded" if config.BEST_IMAGE_ONLY_MODEL.exists() else "missing")
    d3.metric("Multimodal checkpoint", "loaded" if config.BEST_MULTIMODAL_MODEL.exists() else "missing")

st.title("🍅 Tomato Leaf Disease Diagnosis")
st.caption("Multimodal deep learning (EfficientNet-B3 image encoder + DistilBERT symptom-text encoder) for 5 tomato leaf conditions, with Grad-CAM explainability.")

with st.sidebar:
    st.header("Model status")
    st.write(f"Image-only checkpoint: {'✅ loaded' if config.BEST_IMAGE_ONLY_MODEL.exists() else '❌ missing'}")
    st.write(f"Multimodal checkpoint: {'✅ loaded' if config.BEST_MULTIMODAL_MODEL.exists() else '❌ missing'}")
    st.write(f"Device: `{cached_device()}`")

    image_acc = load_test_accuracy("image_only_efficientnet_b3_plantvillage_test_overall_metrics.json")
    multimodal_acc = load_test_accuracy("multimodal_efficientnet_b3_distilbert_plantvillage_test_overall_metrics.json")
    if image_acc is not None or multimodal_acc is not None:
        st.subheader("Held-out test accuracy")
        if image_acc is not None:
            st.metric("Image-only", f"{image_acc * 100:.1f}%")
        if multimodal_acc is not None:
            st.metric("Multimodal", f"{multimodal_acc * 100:.1f}%")
        st.caption("PlantVillage test split, n=1137.")

    with st.expander("Multi-crop extension (experimental)"):
        st.write(f"Multi-crop checkpoint: {'✅ loaded' if MULTICROP_CHECKPOINT.exists() else '❌ missing'}")
        st.markdown("**Other crops explored:** " + ", ".join(COMMON_BUEA_CROPS))

    st.subheader("System Administrator")
    with st.expander("🔐 Admin access"):
        if st.session_state.get("admin_authenticated"):
            render_admin_panel()
        else:
            render_admin_login()

mode_options = ["Image-only", "Both"]
if MULTICROP_CHECKPOINT.exists():
    mode_options.append("Multi-crop image-only (experimental)")
mode_choice = st.radio(
    "Prediction mode", mode_options, horizontal=True,
    help=(
        "**Image-only** — EfficientNet-B3 image classifier alone; ignores the symptom text box.\n\n"
        "**Both** — runs Image-only *and* Multimodal (EfficientNet-B3 image encoder + DistilBERT "
        "symptom-text encoder) and shows both results side by side, so you can compare whether adding "
        "symptom text changed the prediction. There is no standalone 'Multimodal' option: its result "
        "is always one of the two panels shown here, so 'Both' never leaves it out.\n\n"
        "**Multi-crop (experimental)** — a separate model trained across other Cameroon-relevant crops "
        "(cassava, cocoyam, maize, etc.), not the tomato-specific checkpoints used above. See the "
        "sidebar's 'Multi-crop extension' expander."
    ),
)
if mode_choice == "Multi-crop image-only (experimental)":
    mode_choice = "Multi-crop image-only"
plant_choice = st.selectbox("Crop/plant type, if known", PLANT_CHOICES, index=PLANT_CHOICES.index("Tomato"))
with st.expander("Advanced preprocessing options"):
    col1, col2, col3 = st.columns(3)
    with col1: focus_roi = st.checkbox("Detect leaves/branches and suppress background", value=True)
    with col2: crop_roi = st.checkbox("Crop to detected leaf/branch ROI", value=True)
    with col3: show_roi_debug = st.checkbox("Show ROI/debug view", value=True)

uploaded_file = st.file_uploader("Upload a leaf, branch, or plant image", type=["jpg", "jpeg", "png", "bmp", "webp"])
user_text = st.text_area("Symptoms or question", placeholder="Example: 'The lower leaves have brown circular spots.' Or ask: 'What should I spray for this?'", height=130)

if uploaded_file is None:
    st.info("Upload a plant image to begin.")
else:
    original_image = Image.open(uploaded_file).convert("RGB")
    quality = assess_image_quality(original_image)
    if quality["has_quality_warning"]:
        st.warning(f"Image quality warning: {quality['message']}. Brightness={quality['brightness']:.1f}, contrast={quality['contrast']:.1f}, blur={quality['blur_score']:.1f}. The app will try mild enhancement, but a clearer daylight close-up is better.")
    # Always run leaf/branch detection + the safety gate to decide whether to analyze
    # at all, regardless of the foreground-suppression display toggle below. The gate
    # is a dedicated binary classifier (src/plant_classifier.py) trained specifically
    # to tell real leaf photos apart from everything else -- an earlier classical
    # color/edge heuristic and a zero-shot ImageNet-label check both let ordinary
    # photos of cars, charts, and people through, since neither was actually trained
    # for this decision. A general-purpose ImageNet classifier is kept as a cheap
    # second opinion that can only veto an accept, never force one.
    roi_result = focus_leaf_or_branch(original_image, crop=crop_roi, suppress_background=True, enhance_dark=True)
    generic_model, generic_weights = cached_generic_classifier()
    generic_check = generic_plant_check(original_image, generic_model, generic_weights, cached_device())
    if PLANT_GATE_CHECKPOINT.exists():
        gate_model = cached_plant_gate_classifier()
        gate_result = predict_is_plant(original_image, gate_model, cached_device())
        is_plant = gate_result["plant_prob"] >= PLANT_GATE_THRESHOLD and not generic_check["confident_non_plant"]
        reject_reason = f"A dedicated plant-detection classifier is only {gate_result['plant_prob'] * 100:.0f}% confident this is a plant leaf or branch."
    else:
        gate_result = None
        is_plant = roi_result.is_plant and not generic_check["confident_non_plant"]
        reject_reason = roi_result.plant_reason
    if is_plant and generic_check["confident_non_plant"]:
        top1_label, top1_prob = generic_check["top_labels"][0]
        reject_reason = f"A general-purpose image classifier is {top1_prob * 100:.0f}% confident this shows '{top1_label}', not a plant leaf or branch."
        is_plant = False

    processed_image = roi_result.processed if focus_roi else original_image
    processed_path = save_temp(processed_image, "uploaded_processed_roi.png")
    left, middle, right = st.columns([1, 1, 1])
    with left: st.image(original_image, caption="Original upload", width="stretch")
    with middle: st.image(processed_image, caption="Image used by model", width="stretch")
    with right:
        if show_roi_debug:
            st.image(roi_result.debug_overlay, caption=f"Detected leaf/branch ROI; coverage={roi_result.mask_coverage:.1%}", width="stretch")
        else:
            st.write("ROI debug hidden.")

    crop_mismatch = None
    if is_plant and MULTICROP_CHECKPOINT.exists() and plant_choice != UNKNOWN_PLANT:
        mc_probs, mc_pred_idx, mc_conf, _mc_model, _mc_tok, _mc_device, mc_labels = predict_multicrop(processed_image)
        crop_mismatch = check_crop_match(mc_labels[mc_pred_idx], mc_conf, plant_choice)

    if not is_plant:
        rejection_message = (
            f"No plant leaf or branch was detected in this image. {reject_reason} "
            "Please re-upload a clear, well-lit close-up of the leaf/branch you want diagnosed. "
            "No diagnosis will be run on an image that isn't a plant."
        )
        st.error("🚫 " + rejection_message)
        speak_button(rejection_message, key="rejection_message", label="\U0001F50A Listen to this message")
    else:
        if crop_mismatch is not None and crop_mismatch["mismatch"]:
            # This cross-check is only trained on clean, single-leaf PlantVillage photos.
            # On real-world photos (different lighting/background/framing) or non-leaf plant
            # parts such as fruit, it is frequently confidently wrong -- e.g. on a held-out
            # sample of real-world tomato-leaf photos it mispredicted the crop family more
            # often than not even above 99% confidence, with "Pepper, Bell" and "Cherry" as
            # the most common wrong guesses. So this is shown as a hint only and never blocks
            # diagnosis; the user's own crop selection is trusted.
            article = "an" if crop_mismatch["predicted_choice"][:1].lower() in "aeiou" else "a"
            mismatch_message = (
                f"Heads up: our best-effort crop check thinks this might look like {article} "
                f"{crop_mismatch['predicted_choice']} leaf rather than {plant_choice} "
                f"({crop_mismatch['confidence'] * 100:.0f}% confident). This check is trained "
                "only on clean single-leaf reference photos, so it is often wrong on real-world "
                "photos or on plant parts like fruit -- it's shown for information only and does "
                f"not block diagnosis. If {plant_choice} is correct, ignore this and continue."
            )
            st.warning("ℹ️ " + mismatch_message)
        if plant_choice not in {UNKNOWN_PLANT, "Tomato"} and mode_choice in {"Image-only", "Both"}:
            st.warning("The selected crop is not tomato, but this mode uses the tomato-only checkpoint. Train/use the multi-crop model for non-tomato diagnosis.")
        if st.button("Predict", type="primary"):
            st.divider(); symptom_text_for_model = text_for_model(user_text, config.NEUTRAL_SYMPTOM_TEXT)
            if mode_choice == "Both" and symptom_text_for_model == config.NEUTRAL_SYMPTOM_TEXT:
                st.info("No clear symptom text was detected, so the multimodal branch will use neutral text.")
            if mode_choice in {"Image-only", "Both"}:
                if not config.BEST_IMAGE_ONLY_MODEL.exists():
                    st.error("Image-only tomato checkpoint missing. Train Phase 3 first.")
                else:
                    probs, pred_idx, conf, model, tokenizer, device, labels = predict_tomato("image", processed_image)
                    render_result("Image-only tomato result", probs, pred_idx, conf, model, tokenizer, device, processed_image, processed_path, symptom_text_for_model, user_text, plant_choice, labels, is_multicrop=False)
            if mode_choice == "Both":
                if not config.BEST_MULTIMODAL_MODEL.exists():
                    st.error("Multimodal tomato checkpoint missing. Train Phase 5 first.")
                else:
                    probs, pred_idx, conf, model, tokenizer, device, labels = predict_tomato("multimodal", processed_image, symptom_text_for_model)
                    render_result("Multimodal tomato result", probs, pred_idx, conf, model, tokenizer, device, processed_image, processed_path, symptom_text_for_model, user_text, plant_choice, labels, is_multicrop=False)
            if mode_choice == "Multi-crop image-only":
                if not MULTICROP_CHECKPOINT.exists():
                    st.error("Multi-crop checkpoint missing. Run: python -m src.multicrop --prepare ... then --train")
                else:
                    probs, pred_idx, conf, model, tokenizer, device, labels = predict_multicrop(processed_image)
                    render_result("Multi-crop image-only result", probs, pred_idx, conf, model, tokenizer, device, processed_image, processed_path, symptom_text_for_model, user_text, plant_choice, labels, is_multicrop=True)
