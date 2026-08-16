from pathlib import Path
import textwrap
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont
import shutil
import json
import random

ROOT = Path.cwd()
REPORTS = ROOT / "outputs" / "reports"
GRAPHS = ROOT / "outputs" / "graphs"
CONF = ROOT / "outputs" / "confusion_matrices"
REPORTS.mkdir(parents=True, exist_ok=True)
GRAPHS.mkdir(parents=True, exist_ok=True)
CONF.mkdir(parents=True, exist_ok=True)


def save_text_as_png(text_path: Path, out_path: Path, title: str = "Environment Verification"):
    if not text_path.exists():
        print(f"[SKIP] Missing text file: {text_path}")
        return

    text = text_path.read_text(encoding="utf-8", errors="ignore")
    lines = []
    for line in text.splitlines():
        if len(line) <= 105:
            lines.append(line)
        else:
            lines.extend(textwrap.wrap(line, width=105))

    lines = [title, "=" * len(title), ""] + lines[:55]

    try:
        font = ImageFont.truetype("consola.ttf", 20)
        title_font = ImageFont.truetype("consolab.ttf", 24)
    except Exception:
        font = ImageFont.load_default()
        title_font = font

    width = 1800
    line_height = 30
    height = max(900, 80 + line_height * len(lines))
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)

    y = 30
    for i, line in enumerate(lines):
        draw.text((40, y), line, fill="black", font=title_font if i == 0 else font)
        y += line_height

    img.save(out_path)
    print(f"[OK] Saved {out_path}")


def make_final_model_comparison_chart():
    csv_path = REPORTS / "overall_metrics_comparison_table.csv"
    out_path = GRAPHS / "final_model_comparison_bar_chart.png"

    if not csv_path.exists():
        print(f"[SKIP] Missing {csv_path}")
        return

    df = pd.read_csv(csv_path)
    metric_cols = ["Accuracy", "Precision", "Recall", "F1-Score"]
    for col in metric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    ax = df.set_index("Model")[metric_cols].plot(kind="bar", figsize=(13, 7))
    ax.set_title("Final Model Comparison on PlantVillage Test Set")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Saved {out_path}")


def make_plantdoc_comparison_chart():
    true_path = REPORTS / "plantvillage_vs_plantdoc_performance_drop_true_class_generic.csv"
    neutral_path = REPORTS / "plantvillage_vs_plantdoc_performance_drop_neutral.csv"
    out_path = GRAPHS / "plantdoc_generalization_comparison_chart.png"

    frames = []
    if true_path.exists():
        df = pd.read_csv(true_path)
        df["Experiment"] = "true_class_generic"
        frames.append(df)
    if neutral_path.exists():
        df = pd.read_csv(neutral_path)
        df["Experiment"] = "neutral"
        frames.append(df)

    if not frames:
        print("[SKIP] No PlantDoc performance-drop files found.")
        return

    df = pd.concat(frames, ignore_index=True)
    for col in ["PlantVillage Test Acc", "PlantDoc Test Acc", "Performance Drop"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    plot_rows = []
    for _, row in df.iterrows():
        plot_rows.append({
            "Model": row["Model"],
            "Experiment": row["Experiment"],
            "PlantVillage Test Accuracy": row["PlantVillage Test Acc"],
            "PlantDoc Test Accuracy": row["PlantDoc Test Acc"],
            "Performance Drop": row["Performance Drop"],
        })

    plot_df = pd.DataFrame(plot_rows)
    plot_df["Label"] = plot_df["Experiment"] + " | " + plot_df["Model"]

    fig, ax = plt.subplots(figsize=(16, 8))
    x = range(len(plot_df))
    width = 0.26

    ax.bar([i - width for i in x], plot_df["PlantVillage Test Accuracy"], width=width, label="PlantVillage Test Accuracy")
    ax.bar([i for i in x], plot_df["PlantDoc Test Accuracy"], width=width, label="PlantDoc Test Accuracy")
    ax.bar([i + width for i in x], plot_df["Performance Drop"], width=width, label="Performance Drop")

    ax.set_title("PlantVillage vs PlantDoc Generalisation Comparison")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(list(x))
    ax.set_xticklabels(plot_df["Label"], rotation=25, ha="right")
    ax.legend(loc="upper right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"[OK] Saved {out_path}")


def make_plantdoc_sample_grid():
    manifest = ROOT / "data" / "processed" / "plantdoc_mapped_manifest.csv"
    out_path = GRAPHS / "plantdoc_sample_image_grid.png"

    if not manifest.exists():
        print(f"[SKIP] Missing {manifest}")
        return

    df = pd.read_csv(manifest)

    path_col = None
    for candidate in ["image_path", "path", "filepath", "file_path"]:
        if candidate in df.columns:
            path_col = candidate
            break

    class_col = None
    for candidate in ["class_label", "mapped_class_label", "label", "target_label"]:
        if candidate in df.columns:
            class_col = candidate
            break

    if path_col is None:
        print(f"[SKIP] Could not identify image path column in {manifest}. Columns: {list(df.columns)}")
        return

    if class_col is None:
        class_col = path_col

    samples = []
    for label, g in df.groupby(class_col):
        candidates = g.sample(min(2, len(g)), random_state=42)
        for _, row in candidates.iterrows():
            p = Path(str(row[path_col]))
            if not p.is_absolute():
                p = ROOT / p
            if p.exists():
                samples.append((str(label), p))
        if len(samples) >= 10:
            break

    if not samples:
        print("[SKIP] No valid PlantDoc sample images found.")
        return

    thumbs = []
    for label, path in samples:
        img = Image.open(path).convert("RGB")
        img.thumbnail((260, 220))
        canvas = Image.new("RGB", (280, 270), "white")
        x = (280 - img.width) // 2
        canvas.paste(img, (x, 10))
        draw = ImageDraw.Draw(canvas)
        try:
            font = ImageFont.truetype("arial.ttf", 14)
        except Exception:
            font = ImageFont.load_default()
        wrapped = textwrap.wrap(label, width=30)[:2]
        y = 230
        for line in wrapped:
            draw.text((10, y), line, fill="black", font=font)
            y += 17
        thumbs.append(canvas)

    cols = 5
    rows = (len(thumbs) + cols - 1) // cols
    grid = Image.new("RGB", (cols * 280, rows * 270), "white")
    for i, img in enumerate(thumbs):
        grid.paste(img, ((i % cols) * 280, (i // cols) * 270))

    grid.save(out_path)
    print(f"[OK] Saved {out_path}")


def make_phase10_multicrop_summary():
    cam_path = REPORTS / "multicrop_image_efficientnet_b3_test_overall_metrics_cameroon_relevant.csv"
    all_path = REPORTS / "multicrop_image_efficientnet_b3_test_overall_metrics_all_available.csv"
    out_path = REPORTS / "phase10_multicrop_summary.csv"

    frames = []
    if cam_path.exists():
        df = pd.read_csv(cam_path)
        df["Experiment"] = "Cameroon-relevant PlantVillage colour"
        frames.append(df)
    if all_path.exists():
        df = pd.read_csv(all_path)
        df["Experiment"] = "All-available PlantVillage colour"
        frames.append(df)

    if not frames:
        print("[SKIP] Multi-crop preserved metrics were not found.")
        return

    df = pd.concat(frames, ignore_index=True)
    keep = ["Experiment", "model", "dataset", "accuracy", "precision_macro", "recall_macro", "f1_macro", "n_samples", "n_classes"]
    existing = [c for c in keep if c in df.columns]
    df[existing].to_csv(out_path, index=False)
    print(f"[OK] Saved {out_path}")


def copy_active_multicrop_confusion_matrix_as_all_available():
    src_norm = CONF / "multicrop_image_efficientnet_b3_test_confusion_matrix_normalized.png"
    src_raw = CONF / "multicrop_image_efficientnet_b3_test_confusion_matrix_raw.png"
    if src_norm.exists():
        shutil.copy2(src_norm, CONF / "multicrop_image_efficientnet_b3_test_confusion_matrix_normalized_all_available.png")
        print("[OK] Copied all-available normalized multi-crop confusion matrix.")
    if src_raw.exists():
        shutil.copy2(src_raw, CONF / "multicrop_image_efficientnet_b3_test_confusion_matrix_raw_all_available.png")
        print("[OK] Copied all-available raw multi-crop confusion matrix.")


if __name__ == "__main__":
    env_txt = REPORTS / "phase1_environment_check.txt"
    if not env_txt.exists():
        env_txt = REPORTS / "environment_check.txt"

    save_text_as_png(env_txt, REPORTS / "phase1_environment_check.png")
    make_final_model_comparison_chart()
    make_plantdoc_comparison_chart()
    make_plantdoc_sample_grid()
    make_phase10_multicrop_summary()
    copy_active_multicrop_confusion_matrix_as_all_available()

    print("\nAsset generation finished.")
