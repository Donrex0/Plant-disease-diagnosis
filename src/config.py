"""
Global configuration for the multimodal plant disease diagnosis project.

This file centralizes paths, labels, training defaults, symptom templates,
PlantDoc mapping rules, and disease-management text used by the training,
evaluation, Grad-CAM, and Streamlit modules.
"""
from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
TRAIN_DIR = DATA_DIR / "train"
VAL_DIR = DATA_DIR / "val"
TEST_DIR = DATA_DIR / "test"
METADATA_DIR = ROOT_DIR / "metadata"
SYMPTOMS_CSV = METADATA_DIR / "symptoms.csv"
NOTEBOOKS_DIR = ROOT_DIR / "notebooks"
CHECKPOINTS_DIR = ROOT_DIR / "checkpoints"
OUTPUTS_DIR = ROOT_DIR / "outputs"
GRAPHS_DIR = OUTPUTS_DIR / "graphs"
CONFUSION_DIR = OUTPUTS_DIR / "confusion_matrices"
GRADCAM_DIR = OUTPUTS_DIR / "gradcam"
REPORTS_DIR = OUTPUTS_DIR / "reports"
APP_DIR = ROOT_DIR / "app"

# ---------------------------------------------------------------------------
# Dataset labels. Keep this exact order everywhere for reproducible label IDs.
# ---------------------------------------------------------------------------
CLASS_NAMES = [
    "Tomato Healthy",
    "Tomato Early Blight",
    "Tomato Late Blight",
    "Tomato Bacterial Spot",
    "Tomato Leaf Mold",
]

PLANTVILLAGE_CLASS_FOLDERS = {
    "Tomato Healthy": "Tomato_healthy",
    "Tomato Early Blight": "Tomato_Early_blight",
    "Tomato Late Blight": "Tomato_Late_blight",
    "Tomato Bacterial Spot": "Tomato_Bacterial_spot",
    "Tomato Leaf Mold": "Tomato_Leaf_Mold",
}

# Common aliases found in PlantVillage downloads from Kaggle/GitHub.
PLANTVILLAGE_FOLDER_ALIASES = {
    "Tomato Healthy": ["Tomato_healthy", "Tomato___healthy", "Tomato healthy"],
    "Tomato Early Blight": ["Tomato_Early_blight", "Tomato___Early_blight", "Tomato Early blight"],
    "Tomato Late Blight": ["Tomato_Late_blight", "Tomato___Late_blight", "Tomato Late blight"],
    "Tomato Bacterial Spot": ["Tomato_Bacterial_spot", "Tomato___Bacterial_spot", "Tomato Bacterial spot"],
    "Tomato Leaf Mold": ["Tomato_Leaf_Mold", "Tomato___Leaf_Mold", "Tomato Leaf Mold"],
}

CLASS_TO_IDX = {class_name: idx for idx, class_name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {idx: class_name for class_name, idx in CLASS_TO_IDX.items()}
NUM_CLASSES = len(CLASS_NAMES)

# ---------------------------------------------------------------------------
# Data split and preprocessing
# ---------------------------------------------------------------------------
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
IMAGE_SIZE = 300
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Offline minority balancing is used during Phase 2 to create a clear
# before/after balancing table. Online augmentations are still applied during
# training.
OFFLINE_BALANCE_MINORITY_CLASSES = True

# ---------------------------------------------------------------------------
# Text preprocessing
# ---------------------------------------------------------------------------
TEXT_MODEL_NAME = "distilbert-base-uncased"
MAX_TEXT_LENGTH = 128
TEXT_NOISE_PROBABILITY = 0.15
NEUTRAL_SYMPTOM_TEXT = (
    "A tomato leaf image is provided, but no reliable farmer symptom description "
    "is available. Use visual evidence as the main diagnostic signal."
)

# Ten varied templates per class. Some are intentionally incomplete or uncertain
# to avoid a single fixed class-description shortcut.
SYMPTOM_TEMPLATES = {
    "Tomato Healthy": [
        "Leaves look green and firm with no visible spots, mold, or yellow patches. Plant appears normal.",
        "Healthy tomato foliage observed. Leaf surface is mostly smooth, evenly green, and without lesions.",
        "No disease symptoms noticed. Leaves have natural green color and normal texture.",
        "Plant appears vigorous with clean leaves. No brown spots, wilting, or fuzzy growth seen.",
        "Leaf looks normal overall. Slight natural color variation, but no clear disease signs.",
        "Tomato leaf has uniform green tissue and intact edges. No infection pattern is visible.",
        "No obvious blight, bacterial spotting, or mold. Leaf condition seems healthy.",
        "Foliage is fresh and green. I do not see yellow halos, dark lesions, or underside mold.",
        "Mostly healthy-looking tomato leaf. A few tiny marks may be dirt or handling damage, not clear disease.",
        "Leaf blade appears clean with normal veins and color. Disease symptoms are absent or very mild.",
    ],
    "Tomato Early Blight": [
        "Dark brown circular spots on lower leaves with a yellow ring around each lesion. Older leaves affected first.",
        "Leaf has brown-black target-like rings. Yellowing visible near spots. Disease started from bottom of plant.",
        "Small dark lesions with concentric rings appearing on mature leaves. Some spots merging together.",
        "Yellow patches on leaves, some with brown centers. Lower canopy mostly affected.",
        "Irregular brown spots noticed. A few leaves turning yellow. Unsure if early or late stage.",
        "Bullseye-pattern spots on tomato leaves. Plant looks stressed. Lower leaves worse than upper leaves.",
        "Leaf discoloration with brown spots. Rings visible on some lesions. Moderate spread across plant.",
        "Brown lesions with yellow border. Mostly on older leaves near soil. Early stages of infection suspected.",
        "Several dry brown spots are visible, some forming circular target patterns. Yellowing is mild to moderate.",
        "Spots began as small dark marks and expanded into ring-like lesions. Some symptoms overlap with blight.",
    ],
    "Tomato Late Blight": [
        "Large dark water-soaked patches on tomato leaves. Edges look pale and tissue is collapsing quickly.",
        "Irregular brown-green lesions spreading fast across leaves. Some areas look wet rather than dry.",
        "Leaf has dark blotches with possible whitish growth near the underside during humid conditions.",
        "Severe blight-like symptoms. Leaves are turning brown and soft, with patches expanding rapidly.",
        "Dark lesions appear on leaf edges and tips. Yellowing is present but the main symptom is water-soaked damage.",
        "Plant looks badly infected after wet weather. Brown patches are broad and not circular like target spots.",
        "Large irregular spots with gray-green margins. Unsure if late blight or severe early blight.",
        "Leaves show rapid browning and wilting. Some lesions look greasy or soaked with water.",
        "Dark olive-brown patches are merging across the leaf. Faint mold may be visible in damp areas.",
        "Damage is widespread and fast moving. Lesions are broad, uneven, and associated with humid conditions.",
    ],
    "Tomato Bacterial Spot": [
        "Many tiny dark spots scattered across the leaf. Some spots have yellow halos around them.",
        "Small black-brown specks visible on tomato leaves. Lesions are numerous and angular in places.",
        "Leaf surface shows pepper-like spots with mild yellowing. Spots are smaller than typical blight lesions.",
        "Several small circular lesions appear across young and older leaves. Yellow halo is visible on some spots.",
        "Tiny dark water-soaked marks noticed. Symptoms are mild and could overlap with early fungal spotting.",
        "Leaf has many small brown dots, some merging into larger damaged patches. Spread appears moderate.",
        "Bacterial-spot-like speckling seen on foliage. Lesions are dark, small, and scattered widely.",
        "Small black lesions with yellow margins. Leaf tissue between spots remains mostly green.",
        "Numerous pinhead-sized spots are present. The leaf does not show clear concentric rings.",
        "Fine spotting across the tomato leaf, especially near veins. Yellowing is patchy and uncertain.",
    ],
    "Tomato Leaf Mold": [
        "Yellow patches appear on the upper leaf surface with fuzzy olive-gray mold on the underside.",
        "Leaf shows pale yellow areas and possible velvety growth underneath. Humid greenhouse conditions reported.",
        "Upper leaf has irregular yellow blotches. Underside may have greenish-brown mold growth.",
        "Mild leaf mold suspected: yellow spots on top and dusty fungal growth below the leaf.",
        "Leaves are yellowing in patches, especially older foliage. Mold is faint and not easy to confirm.",
        "Tomato leaf has chlorotic areas with brown-gray fuzzy patches on the lower surface.",
        "Irregular yellow leaf spots without strong target rings. Fuzzy underside growth suggests leaf mold.",
        "Disease appears in humid conditions. Yellow blotches and olive mold are visible on affected leaves.",
        "Some leaves have yellow patches that later turn brown. Underside growth looks powdery or velvety.",
        "Leaf discoloration is present with possible mold underneath. Symptoms overlap with nutrient stress in early stages.",
    ],
}

GENERIC_SYMPTOM_BY_CLASS = {label: templates[0] for label, templates in SYMPTOM_TEMPLATES.items()}

# Ambiguous/noisy farmer-like texts used with small probability during training.
NOISY_SYMPTOM_TEMPLATES = [
    "Leaves are yellowing with a few brown marks, but the exact disease pattern is unclear.",
    "Some spots are visible on tomato leaves. I cannot tell if the problem is fungal or bacterial.",
    "The plant looks stressed with leaf discoloration. Symptoms are incomplete and uncertain.",
    "Brown patches and yellowing are present, but lighting makes the leaf symptoms hard to inspect.",
    "Only a few damaged areas are visible. The disease may be in an early stage or the image may be unclear.",
]

# PlantDoc label mapping. The code also applies keyword rules, so this does not
# need to contain every possible spelling.
PLANTDOC_KEYWORD_RULES = {
    "Tomato Healthy": ["tomato leaf", "tomato healthy", "tomato_healthy", "tomato leaf healthy"],
    "Tomato Early Blight": ["early blight", "early_blight"],
    "Tomato Late Blight": ["late blight", "late_blight"],
    "Tomato Bacterial Spot": ["bacterial spot", "bacterial_spot"],
    "Tomato Leaf Mold": ["leaf mold", "leaf_mold"],
}

DISEASE_INFORMATION = {
    "Tomato Healthy": {
        "summary": "The leaf appears healthy, with no clear disease symptoms detected.",
        "management": "Continue regular monitoring, maintain balanced watering, and inspect leaves weekly for early symptoms.",
    },
    "Tomato Early Blight": {
        "summary": "Early blight commonly produces dark concentric lesions, often starting on older lower leaves.",
        "management": "Remove infected lower leaves, avoid overhead irrigation, improve airflow, rotate crops, and apply an appropriate fungicide if infection spreads.",
    },
    "Tomato Late Blight": {
        "summary": "Late blight is aggressive and often causes large water-soaked brown lesions under humid conditions.",
        "management": "Remove severely infected material, avoid wet foliage, isolate affected plants, and seek local agricultural guidance for approved fungicide treatment.",
    },
    "Tomato Bacterial Spot": {
        "summary": "Bacterial spot typically appears as many small dark lesions, sometimes with yellow halos.",
        "management": "Use clean seed/seedlings, avoid working plants when wet, remove infected debris, and apply locally recommended copper-based control where appropriate.",
    },
    "Tomato Leaf Mold": {
        "summary": "Leaf mold often appears as yellow upper-surface patches with fuzzy olive-gray growth on the underside in humid environments.",
        "management": "Reduce humidity, increase ventilation, space plants properly, remove infected leaves, and use resistant varieties where available.",
    },
}

# ---------------------------------------------------------------------------
# Training defaults
# ---------------------------------------------------------------------------
SEED = 42
IMAGE_BATCH_SIZE = 32
MULTIMODAL_BATCH_SIZE = 16
EPOCHS = 30
EARLY_STOPPING_PATIENCE = 5
LEARNING_RATE = 3e-4
TEXT_LEARNING_RATE_MULTIPLIER = 0.3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 4
PIN_MEMORY = True
USE_AMP = True

# Checkpoint paths
BEST_IMAGE_ONLY_MODEL = CHECKPOINTS_DIR / "best_image_only_model.pth"
BEST_MULTIMODAL_MODEL = CHECKPOINTS_DIR / "best_multimodal_model.pth"
BEST_IMAGE_B4_MODEL = CHECKPOINTS_DIR / "best_image_only_b4_model.pth"


def ensure_project_dirs() -> None:
    """Create all required project directories if they are missing."""
    for path in [
        RAW_DATA_DIR,
        PROCESSED_DATA_DIR,
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
        METADATA_DIR,
        NOTEBOOKS_DIR,
        CHECKPOINTS_DIR,
        GRAPHS_DIR,
        CONFUSION_DIR,
        GRADCAM_DIR,
        REPORTS_DIR,
        APP_DIR,
    ]:
        path.mkdir(parents=True, exist_ok=True)
