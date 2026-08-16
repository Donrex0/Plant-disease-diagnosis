# Phase 10 Upgrade — Multi-crop, Leaf/Branch Focus, Cameroon-Aware App

This upgrade keeps the completed five-class tomato thesis pipeline intact and adds:

1. Leaf/branch foreground localization before inference.
2. Image-quality checks for dark, blurry, low-contrast, or overexposed images.
3. Grad-CAM overlays on the foreground-focused image rather than empty/background regions.
4. Cameroon/Buea-aware disease information and management recommendations.
5. Symptom-or-question text input for farmer-style use.
6. Crop selector: Tomato, maize/corn, cassava, cocoa, plantain/banana, beans, potato, pepper, etc.
7. Optional multi-crop EfficientNet-B3 training path using all available PlantVillage classes.

## Important model truth

Your current checkpoints are tomato-only:

- `checkpoints/best_image_only_model.pth`
- `checkpoints/best_multimodal_model.pth`

They predict only:

- Tomato Healthy
- Tomato Early Blight
- Tomato Late Blight
- Tomato Bacterial Spot
- Tomato Leaf Mold

For non-tomato plants, the upgraded app warns the user instead of pretending the tomato model can diagnose maize/cassava/cocoa.

## Copy update files into your project

After extracting the ZIP, assume the extracted update folder is:

```text
C:\Users\tuf\Desktop\plant_disease_multimodal_phase10_upgrade
```

Copy only the new/changed files into your existing project. Do not delete your datasets, checkpoints, outputs, or `.venv`.

```powershell
cd C:\Users\tuf\Desktop\plant_disease_multimodal
.\.venv\Scripts\Activate.ps1

robocopy "C:\Users\tuf\Desktop\plant_disease_multimodal_phase10_upgrade\src" "C:\Users\tuf\Desktop\plant_disease_multimodal\src" leaf_roi.py cameroon_advice.py multicrop.py /IS
Copy-Item "C:\Users\tuf\Desktop\plant_disease_multimodal_phase10_upgrade\app\streamlit_app.py" "C:\Users\tuf\Desktop\plant_disease_multimodal\app\streamlit_app.py" -Force
Copy-Item "C:\Users\tuf\Desktop\plant_disease_multimodal_phase10_upgrade\README_PHASE10_UPGRADE.md" "C:\Users\tuf\Desktop\plant_disease_multimodal\README_PHASE10_UPGRADE.md" -Force

New-Item -ItemType Directory -Force .streamlit | Out-Null
Copy-Item "C:\Users\tuf\Desktop\plant_disease_multimodal_phase10_upgrade\.streamlit\config.toml" "C:\Users\tuf\Desktop\plant_disease_multimodal\.streamlit\config.toml" -Force
```

## Run the improved app

```powershell
cd C:\Users\tuf\Desktop\plant_disease_multimodal
.\.venv\Scripts\Activate.ps1
streamlit run app\streamlit_app.py
```

## Multi-crop model training

Prepare all PlantVillage classes found in your dataset:

```powershell
python -u -m src.multicrop --prepare --plantvillage-root "C:\Users\tuf\Desktop\plant_disease_multimodal\data\raw\PlantVillage" --min-images 50
```

Optional: restrict to PlantVillage crops closer to Cameroon/common crops available in PlantVillage:

```powershell
python -u -m src.multicrop --prepare --plantvillage-root "C:\Users\tuf\Desktop\plant_disease_multimodal\data\raw\PlantVillage" --min-images 50 --cameroon-relevant-only
```

Train the multi-crop image-only model:

```powershell
python -u -m src.multicrop --train --epochs 20 --batch-size 32 --patience 5 --num-workers 4
```

If CUDA memory is tight:

```powershell
python -u -m src.multicrop --train --epochs 20 --batch-size 16 --patience 5 --num-workers 4
```

Evaluate:

```powershell
python -u -m src.multicrop --evaluate --batch-size 32
```

The app will automatically show `Multi-crop image-only` once this file exists:

```text
checkpoints\best_multicrop_image_model.pth
```

## Outputs

```text
data\processed\multicrop_split_manifest.csv
data\processed\multicrop_class_names.json
outputs\reports\multicrop_dataset_statistics_table.csv
outputs\reports\multicrop_class_weights.csv
outputs\reports\multicrop_image_efficientnet_b3_training_summary.json
outputs\reports\multicrop_image_efficientnet_b3_test_overall_metrics.csv
outputs\reports\multicrop_image_efficientnet_b3_test_classification_report.csv
outputs\confusion_matrices\multicrop_image_efficientnet_b3_test_confusion_matrix_normalized.png
checkpoints\best_multicrop_image_model.pth
```

## Dark or unclear images

The app now prints warnings when the image is too dark, low contrast, blurry, or overexposed. It applies mild contrast enhancement for dark/low-contrast images, but the result should still be treated as uncertain if the confidence is low.

## Fungicide caution

The app suggests only active ingredient categories, not exact product names or doses. Farmers must verify legal registration, crop, disease, label rate, personal protective equipment, and pre-harvest interval with a licensed agro-input dealer or MINADER/local extension support.
