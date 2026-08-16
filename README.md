# Multimodal-Based Model for Early and Accurate Plant Disease Diagnosis Using Deep Learning

Master's thesis implementation project for tomato disease diagnosis using leaf images and symptom text descriptions.

Architecture:

- Image branch: EfficientNet-B3
- Text branch: DistilBERT (`distilbert-base-uncased`)
- Fusion: feature-level concatenation
- Explainability: Grad-CAM
- Frontend: Streamlit
- Framework: PyTorch

---

## 0. Folder structure

```text
plant_disease_multimodal/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── train/
│   ├── val/
│   └── test/
├── metadata/
│   └── symptoms.csv
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_image_baseline.ipynb
│   ├── 03_multimodal_training.ipynb
│   └── 04_results_visualization.ipynb
├── src/
│   ├── config.py
│   ├── dataset.py
│   ├── image_model.py
│   ├── text_model.py
│   ├── multimodal_model.py
│   ├── train.py
│   ├── evaluate.py
│   ├── gradcam.py
│   └── utils.py
├── checkpoints/
├── outputs/
│   ├── graphs/
│   ├── confusion_matrices/
│   ├── gradcam/
│   └── reports/
├── app/
│   └── streamlit_app.py
├── requirements.txt
└── README.md
```

---

## Phase 1 — Environment setup

### Windows PowerShell

```powershell
cd plant_disease_multimodal
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python -m src.utils --check-env
python -m pip freeze > outputs/reports/phase1_requirements_lock.txt
```

### Linux / WSL

```bash
cd plant_disease_multimodal
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
python -m src.utils --check-env
python -m pip freeze > outputs/reports/phase1_requirements_lock.txt
```

Expected successful GPU output on RTX 4060:

```text
CUDA available     : True
CUDA device name   : NVIDIA GeForce RTX 4060
Total VRAM (GB)    : about 8
```

If CUDA is not detected, reinstall PyTorch using the official PyTorch selector for your OS and CUDA version, then rerun `python -m src.utils --check-env`.

---

## Dataset download layout

Place raw datasets under:

```text
data/raw/plantvillage/
data/raw/PlantDoc-Dataset/
```

### PlantVillage options

Kaggle option:

```bash
kaggle datasets download -d emmarex/plantdisease -p data/raw/plantvillage --unzip
```

Alternative Kaggle option:

```bash
kaggle datasets download -d abdallahalidev/plantvillage-dataset -p data/raw/plantvillage --unzip
```

GitHub option:

```bash
git clone https://github.com/spMohanty/PlantVillage-Dataset.git data/raw/plantvillage
```

The code supports common folder names such as `Tomato_healthy`, `Tomato___healthy`, `Tomato_Early_blight`, and `Tomato___Early_blight`.

### PlantDoc option

```bash
git clone https://github.com/pratikkayal/PlantDoc-Dataset.git data/raw/PlantDoc-Dataset
```

---

## Phase 2 — Dataset preparation

Run:

```bash
python -m src.dataset --prepare-plantvillage --plantvillage-root data/raw/plantvillage --offline-balance --force
python -m src.dataset --inspect-splits
```

Saved outputs:

```text
metadata/symptoms.csv
metadata/symptoms.csv columns: image_path, class_label, symptom_text

data/processed/plantvillage_source_manifest.csv
data/processed/plantvillage_split_manifest_original.csv
data/processed/plantvillage_split_manifest.csv
data/processed/plantvillage_split_manifest_with_symptoms.csv

outputs/reports/dataset_statistics_original_split.csv
outputs/reports/dataset_statistics_table.csv
outputs/reports/class_weights.csv
outputs/reports/class_distribution_before_after_balancing.csv
outputs/graphs/class_distribution_before_after_balancing.png
outputs/graphs/sample_images_grid.png
```

Notes:

- The split is stratified 70/15/15.
- Offline minority augmentation balances training counts.
- Class weights are computed from the original unaugmented training frequencies.
- Training still applies online augmentation: random crop, horizontal/vertical flip, rotation, color jitter, Gaussian blur, ImageNet normalization.
- Symptom text is varied and dynamically sampled during multimodal training.

---

## Phase 3 — Image-only EfficientNet-B3 baseline

Run training:

```bash
python -m src.train --mode image --epochs 30 --batch-size 32
```

If VRAM is tight:

```bash
python -m src.train --mode image --epochs 30 --batch-size 16
```

Run evaluation:

```bash
python -m src.evaluate --mode image
```

Saved outputs:

```text
checkpoints/best_image_only_model.pth
outputs/graphs/image_only_efficientnet_b3_loss_curve.png
outputs/graphs/image_only_efficientnet_b3_accuracy_curve.png
outputs/reports/image_only_efficientnet_b3_training_history.csv
outputs/reports/image_only_efficientnet_b3_overall_metrics.csv
outputs/reports/image_only_efficientnet_b3_classification_report.csv
outputs/confusion_matrices/image_only_efficientnet_b3_plantvillage_test_confusion_matrix_raw.png
outputs/confusion_matrices/image_only_efficientnet_b3_plantvillage_test_confusion_matrix_normalized.png
```

---

## Phase 4 — DistilBERT text branch test

Run:

```bash
python -m src.text_model --test
```

Expected output includes:

```text
Embedding shape: (2, 768)
Expected feature dim: 768
```

---

## Phase 5 — Multimodal EfficientNet-B3 + DistilBERT training

Recommended command:

```bash
python -m src.train --mode multimodal --epochs 30 --batch-size 16 --init-image-checkpoint checkpoints/best_image_only_model.pth
```

If RTX 4060 VRAM runs out:

```bash
python -m src.train --mode multimodal --epochs 30 --batch-size 8 --init-image-checkpoint checkpoints/best_image_only_model.pth
```

Run evaluation:

```bash
python -m src.evaluate --mode multimodal
```

Saved outputs:

```text
checkpoints/best_multimodal_model.pth
outputs/graphs/multimodal_efficientnet_b3_distilbert_loss_curve.png
outputs/graphs/multimodal_efficientnet_b3_distilbert_accuracy_curve.png
outputs/reports/multimodal_efficientnet_b3_distilbert_training_history.csv
outputs/reports/multimodal_efficientnet_b3_distilbert_overall_metrics.csv
outputs/reports/multimodal_efficientnet_b3_distilbert_classification_report.csv
outputs/confusion_matrices/multimodal_efficientnet_b3_distilbert_plantvillage_test_confusion_matrix_raw.png
outputs/confusion_matrices/multimodal_efficientnet_b3_distilbert_plantvillage_test_confusion_matrix_normalized.png
```

---

## Phase 6 — Model comparison

Run:

```bash
python -m src.evaluate --mode compare
```

Saved outputs:

```text
outputs/reports/overall_metrics_comparison_table.csv
outputs/reports/per_class_metrics_comparison_table.csv
```

Optional EfficientNet-B4 image-only comparison:

```bash
python -m src.train --mode image_b4 --epochs 30 --batch-size 16
python -m src.evaluate --mode image_b4
python -m src.evaluate --mode compare --include-b4
```

---

## Phase 7 — PlantDoc real-world generalization

Run after both main models are trained and evaluated on PlantVillage:

```bash
python -m src.evaluate --mode plantdoc --plantdoc-root data/raw/PlantDoc-Dataset --min-plantdoc-images 50 --plantdoc-text-policy true_class_generic
```

For a stricter no-text-leakage check, also run:

```bash
python -m src.evaluate --mode plantdoc --plantdoc-root data/raw/PlantDoc-Dataset --min-plantdoc-images 50 --plantdoc-text-policy neutral
```

Saved outputs:

```text
data/processed/plantdoc_mapped_manifest.csv
outputs/reports/plantdoc_class_overlap_summary.csv
outputs/reports/plantdoc_generalization_metrics.csv
outputs/reports/plantvillage_vs_plantdoc_performance_drop.csv
outputs/reports/image_only_efficientnet_b3_plantdoc_classification_report.csv
outputs/reports/multimodal_efficientnet_b3_distilbert_plantdoc_classification_report.csv
outputs/confusion_matrices/*_plantdoc_confusion_matrix_normalized.png
```

The key Chapter 4 table is:

```text
outputs/reports/plantvillage_vs_plantdoc_performance_drop.csv
```

---

## Phase 8 — Grad-CAM explainability

Image-only heatmaps:

```bash
python -m src.gradcam --mode image --split test --max-per-class 2 --include-misclassified 2 --plantdoc-root data/raw/PlantDoc-Dataset --plantdoc-examples 2
```

Multimodal heatmaps:

```bash
python -m src.gradcam --mode multimodal --split test --max-per-class 2 --include-misclassified 2 --plantdoc-root data/raw/PlantDoc-Dataset --plantdoc-examples 2
```

Saved outputs:

```text
outputs/gradcam/image_only_efficientnet_b3_test/
outputs/gradcam/multimodal_efficientnet_b3_distilbert_test/
outputs/gradcam/image_only_efficientnet_b3_plantdoc/
outputs/gradcam/multimodal_efficientnet_b3_distilbert_plantdoc/
```

Each example saves:

```text
*_original.png
*_heatmap.png
*_overlay.png
*_side_by_side.png
gradcam_manifest.csv
```

---

## Phase 9 — Streamlit app

Run:

```bash
streamlit run app/streamlit_app.py
```

The app supports:

- image upload,
- symptom text input,
- image-only prediction,
- multimodal prediction,
- probability bar chart,
- Grad-CAM heatmap overlay,
- disease information and management recommendation,
- warning if confidence is below 60%.

---

## Chapter 4 output checklist

Dataset:

- `outputs/reports/dataset_statistics_table.csv`
- `outputs/reports/class_distribution_before_after_balancing.csv`
- `outputs/graphs/class_distribution_before_after_balancing.png`
- `outputs/graphs/sample_images_grid.png`

Training:

- `outputs/graphs/image_only_efficientnet_b3_loss_curve.png`
- `outputs/graphs/image_only_efficientnet_b3_accuracy_curve.png`
- `outputs/graphs/multimodal_efficientnet_b3_distilbert_loss_curve.png`
- `outputs/graphs/multimodal_efficientnet_b3_distilbert_accuracy_curve.png`

Evaluation:

- `outputs/reports/image_only_efficientnet_b3_classification_report.csv`
- `outputs/reports/multimodal_efficientnet_b3_distilbert_classification_report.csv`
- `outputs/reports/overall_metrics_comparison_table.csv`
- `outputs/confusion_matrices/*normalized.png`

Real-world generalization:

- `outputs/reports/plantdoc_class_overlap_summary.csv`
- `outputs/reports/plantvillage_vs_plantdoc_performance_drop.csv`

Explainability:

- `outputs/gradcam/**/gradcam_manifest.csv`
- `outputs/gradcam/**/*side_by_side.png`

App:

- Capture at least three screenshots from `streamlit run app/streamlit_app.py`.

---

## Dataset provenance paragraph for Chapter 4

PlantVillage is used as the controlled laboratory-style training and initial evaluation dataset. It is an open-access plant health image repository introduced by Hughes and Salathé in 2015, containing over 50,000 curated images of healthy and diseased plant leaves. PlantDoc is used only for real-world generalization testing because it contains images collected under more natural field-like conditions with variable backgrounds, lighting, and pose. PlantDoc was introduced by Singh et al. and contains approximately 2,598 images across multiple plant species and disease classes. This project does not train on PlantDoc; it uses PlantDoc to test whether models trained on controlled PlantVillage images degrade under real-world conditions.
