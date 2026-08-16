"""
Shared utilities for environment verification, reproducibility, metrics,
plotting, and file IO.

Run after installing requirements:

    python -m src.utils --check-env
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import random
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from . import config


def set_seed(seed: int = config.SEED) -> None:
    """Set seeds for Python, NumPy, and PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True
    except Exception:
        pass


def seed_worker(worker_id: int) -> None:
    """Seed PyTorch DataLoader workers reproducibly."""
    worker_seed = (config.SEED + worker_id) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def save_json(data: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def save_text(text: str, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def safe_mkdir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def relative_to_root(path: str | Path) -> str:
    path = Path(path).resolve()
    try:
        return path.relative_to(config.ROOT_DIR.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def resolve_project_path(path_value: str | Path) -> Path:
    """Resolve an absolute path or a path relative to the project root."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    return config.ROOT_DIR / path


def _safe_version(import_name: str) -> str:
    try:
        module = importlib.import_module(import_name)
        return str(getattr(module, "__version__", "version not exposed"))
    except Exception as exc:
        return f"not importable ({exc})"


def get_device():
    import torch

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_gpu_info() -> dict[str, Any]:
    """Return CUDA/GPU information without crashing on CPU-only machines."""
    info: dict[str, Any] = {
        "cuda_available": False,
        "device_count": 0,
        "device_name": None,
        "total_vram_gb": None,
        "allocated_vram_gb": None,
        "reserved_vram_gb": None,
    }
    try:
        import torch

        info["cuda_available"] = bool(torch.cuda.is_available())
        info["device_count"] = int(torch.cuda.device_count()) if info["cuda_available"] else 0
        if info["cuda_available"]:
            device_index = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(device_index)
            info["device_name"] = torch.cuda.get_device_name(device_index)
            info["total_vram_gb"] = round(props.total_memory / (1024**3), 3)
            info["allocated_vram_gb"] = round(torch.cuda.memory_allocated(device_index) / (1024**3), 3)
            info["reserved_vram_gb"] = round(torch.cuda.memory_reserved(device_index) / (1024**3), 3)
    except Exception as exc:
        info["error"] = str(exc)
    return info


def print_gpu_summary(prefix: str = "") -> None:
    info = get_gpu_info()
    title = f"{prefix} GPU/CUDA SUMMARY".strip()
    print("=" * 80)
    print(title)
    print("=" * 80)
    print(f"CUDA available     : {info['cuda_available']}")
    print(f"CUDA device count  : {info['device_count']}")
    print(f"CUDA device name   : {info['device_name']}")
    print(f"Total VRAM (GB)    : {info['total_vram_gb']}")
    print(f"Allocated VRAM (GB): {info['allocated_vram_gb']}")
    print(f"Reserved VRAM (GB) : {info['reserved_vram_gb']}")


def print_environment_info(save: bool = True) -> dict[str, Any]:
    """Print and optionally save Python/package/GPU environment details."""
    config.ensure_project_dirs()
    package_versions = {
        "torch": _safe_version("torch"),
        "torchvision": _safe_version("torchvision"),
        "transformers": _safe_version("transformers"),
        "efficientnet_pytorch": _safe_version("efficientnet_pytorch"),
        "cv2": _safe_version("cv2"),
        "sklearn": _safe_version("sklearn"),
        "pandas": _safe_version("pandas"),
        "numpy": _safe_version("numpy"),
        "matplotlib": _safe_version("matplotlib"),
        "seaborn": _safe_version("seaborn"),
        "streamlit": _safe_version("streamlit"),
        "PIL": _safe_version("PIL"),
        "tqdm": _safe_version("tqdm"),
        "albumentations": _safe_version("albumentations"),
        "pytorch_grad_cam": _safe_version("pytorch_grad_cam"),
    }
    env = {
        "python_executable": os.sys.executable,
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": package_versions,
        "gpu": get_gpu_info(),
    }

    print("=" * 80)
    print("ENVIRONMENT CHECK")
    print("=" * 80)
    print(f"Python executable : {env['python_executable']}")
    print(f"Python version    : {env['python_version']}")
    print(f"Platform          : {env['platform']}")
    for name, version in package_versions.items():
        print(f"{name:20s}: {version}")
    print_gpu_summary("Runtime")

    if save:
        save_json(env, config.REPORTS_DIR / "environment_check.json")
        lines = [
            "Environment check",
            f"Python executable: {env['python_executable']}",
            f"Python version: {env['python_version']}",
            f"Platform: {env['platform']}",
            "",
            "Packages:",
        ]
        lines.extend([f"- {name}: {version}" for name, version in package_versions.items()])
        lines.extend([
            "",
            "GPU:",
            f"- CUDA available: {env['gpu']['cuda_available']}",
            f"- Device count: {env['gpu']['device_count']}",
            f"- Device name: {env['gpu']['device_name']}",
            f"- Total VRAM GB: {env['gpu']['total_vram_gb']}",
        ])
        save_text("\n".join(lines), config.REPORTS_DIR / "environment_check.txt")
    return env


def verify_project_structure() -> None:
    config.ensure_project_dirs()
    required_paths = [
        config.DATA_DIR / "raw",
        config.DATA_DIR / "processed",
        config.DATA_DIR / "train",
        config.DATA_DIR / "val",
        config.DATA_DIR / "test",
        config.METADATA_DIR,
        config.SYMPTOMS_CSV,
        config.NOTEBOOKS_DIR / "01_data_exploration.ipynb",
        config.NOTEBOOKS_DIR / "02_image_baseline.ipynb",
        config.NOTEBOOKS_DIR / "03_multimodal_training.ipynb",
        config.NOTEBOOKS_DIR / "04_results_visualization.ipynb",
        config.ROOT_DIR / "requirements.txt",
        config.ROOT_DIR / "README.md",
        config.APP_DIR / "streamlit_app.py",
    ]
    missing = [str(path.relative_to(config.ROOT_DIR)) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing required project paths: " + ", ".join(missing))
    print("Project folder structure is valid.")


def copy_or_link_file(source: Path, destination: Path, use_symlink: bool = False) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    if use_symlink:
        try:
            destination.symlink_to(source.resolve())
            return
        except OSError:
            print(f"Symlink failed for {source}; falling back to copy.")
    shutil.copy2(source, destination)


def clean_directory_contents(path: str | Path) -> None:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    for item in path.iterdir():
        if item.name == ".gitkeep":
            continue
        if item.is_dir():
            shutil.rmtree(item)
        else:
            item.unlink()


def save_requirements_lock(path: str | Path | None = None) -> None:
    """Save pip freeze output for reproducibility."""
    path = Path(path) if path else config.REPORTS_DIR / "requirements_lock.txt"
    try:
        result = subprocess.run(
            [os.sys.executable, "-m", "pip", "freeze"],
            check=True,
            capture_output=True,
            text=True,
        )
        save_text(result.stdout, path)
        print(f"Saved requirements lock to {path}")
    except Exception as exc:
        print(f"Could not save pip freeze output: {exc}")


def plot_class_distribution(before_counts: dict[str, int], after_counts: dict[str, int], output_path: str | Path) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(
        {
            "Class": list(config.CLASS_NAMES),
            "Before balancing": [before_counts.get(label, 0) for label in config.CLASS_NAMES],
            "After balancing": [after_counts.get(label, 0) for label in config.CLASS_NAMES],
        }
    )
    ax = df.set_index("Class").plot(kind="bar", figsize=(12, 6))
    ax.set_ylabel("Image count")
    ax.set_title("Class distribution before and after minority augmentation")
    ax.tick_params(axis="x", rotation=35)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def save_sample_grid(image_paths_by_class: dict[str, list[Path]], output_path: str | Path) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n = len(config.CLASS_NAMES)
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 4))
    if n == 1:
        axes = [axes]
    for ax, label in zip(axes, config.CLASS_NAMES):
        paths = image_paths_by_class.get(label, [])
        ax.axis("off")
        ax.set_title(label)
        if paths:
            img = Image.open(paths[0]).convert("RGB")
            ax.imshow(img)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_training_history(history: list[dict[str, float]], model_tag: str) -> None:
    import matplotlib.pyplot as plt
    import pandas as pd

    config.ensure_project_dirs()
    df = pd.DataFrame(history)
    history_csv = config.REPORTS_DIR / f"{model_tag}_training_history.csv"
    df.to_csv(history_csv, index=False)

    for metric_name, y_label, title in [
        ("loss", "Loss", "Training and validation loss"),
        ("accuracy", "Accuracy", "Training and validation accuracy"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(df["epoch"], df[f"train_{metric_name}"], label=f"Train {metric_name}")
        ax.plot(df["epoch"], df[f"val_{metric_name}"], label=f"Validation {metric_name}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(y_label)
        ax.set_title(f"{title} — {model_tag}")
        ax.legend()
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(config.GRAPHS_DIR / f"{model_tag}_{metric_name}_curve.png", dpi=300)
        plt.close(fig)


def plot_confusion_matrix(
    cm: np.ndarray,
    labels: list[str],
    output_path: str | Path,
    normalized: bool = False,
    title: str | None = None,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fmt = ".2f" if normalized else "d"
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title or ("Normalized confusion matrix" if normalized else "Confusion matrix"))
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def accuracy_from_logits(logits, labels) -> float:
    import torch

    preds = torch.argmax(logits, dim=1)
    return (preds == labels).float().mean().item()


def format_metric_table(rows: Iterable[dict[str, Any]]) -> str:
    """Create a compact markdown table for console/report summaries."""
    rows = list(rows)
    if not rows:
        return ""
    headers = list(rows[0].keys())
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(row.get(h, "")) for h in headers) + " |")
    return "\n".join(out)


def run_phase1_check() -> None:
    set_seed(config.SEED)
    verify_project_structure()
    print_environment_info(save=True)
    save_requirements_lock(config.REPORTS_DIR / "phase1_requirements_lock.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description="Project utility commands.")
    parser.add_argument("--check-env", action="store_true", help="Run environment and folder verification.")
    parser.add_argument("--verify-env", action="store_true", help="Alias for --check-env.")
    args = parser.parse_args()

    if args.check_env or args.verify_env:
        run_phase1_check()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
