#!/usr/bin/env python3
"""
List all files and folders in the plant_disease_multimodal project.

Usage examples:
  python list_project_files.py --root plant_disease_multimodal
  python list_project_files.py --root plant_disease_multimodal --images-only
  python list_project_files.py --root plant_disease_multimodal --output project_files.txt
"""
from __future__ import annotations

import argparse
from pathlib import Path

IGNORE_DIRS = {
    ".git", ".venv", "venv", "env", "__pycache__", ".ipynb_checkpoints",
    ".mypy_cache", ".pytest_cache", "node_modules"
}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


def should_skip(path: Path) -> bool:
    return any(part in IGNORE_DIRS for part in path.parts)


def format_size(path: Path) -> str:
    if path.is_dir():
        return ""
    size = path.stat().st_size
    if size < 1024:
        return f" {size} B"
    if size < 1024 * 1024:
        return f" {size / 1024:.1f} KB"
    return f" {size / (1024 * 1024):.2f} MB"


def main() -> None:
    parser = argparse.ArgumentParser(description="Print project file and folder names.")
    parser.add_argument("--root", default=".", help="Project root folder. Default: current folder")
    parser.add_argument("--images-only", action="store_true", help="Print only image files")
    parser.add_argument("--output", default="", help="Optional output .txt file")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Project root does not exist: {root}")

    lines: list[str] = []
    lines.append(f"Project root: {root}")
    lines.append("=" * 80)

    for path in sorted(root.rglob("*")):
        if should_skip(path):
            continue
        if args.images_only and (path.is_dir() or path.suffix.lower() not in IMAGE_EXTS):
            continue
        rel = path.relative_to(root)
        label = "DIR " if path.is_dir() else "FILE"
        lines.append(f"{label}  {rel}{format_size(path)}")

    text = "\n".join(lines)
    print(text)

    if args.output:
        out = Path(args.output)
        out.write_text(text, encoding="utf-8")
        print(f"\nSaved list to: {out.resolve()}")


if __name__ == "__main__":
    main()
