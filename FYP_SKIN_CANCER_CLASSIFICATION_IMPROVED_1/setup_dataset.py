from __future__ import annotations

import argparse
import shutil
from pathlib import Path
from typing import List, Optional

import pandas as pd


IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def copy_if_needed(src: Path, dst: Path) -> None:
    if src.resolve() == dst.resolve():
        return
    shutil.copy2(src, dst)


def find_image_dirs(root: Path) -> List[Path]:
    candidates = []
    for directory in root.rglob("*"):
        if directory.is_dir():
            image_count = sum(1 for item in directory.iterdir() if item.is_file() and item.suffix.lower() in IMAGE_EXTS)
            if image_count > 0:
                candidates.append(directory)
    return sorted(candidates)


def normalize_ham10000_dataset(source_dir: Path, output_dir: Path) -> None:
    csv_files = list(source_dir.rglob("*metadata*.csv")) + list(source_dir.rglob("HAM10000_metadata.csv"))
    if not csv_files:
        raise FileNotFoundError("Could not find HAM10000 metadata CSV inside the source directory.")

    metadata_path = csv_files[0]
    df = pd.read_csv(metadata_path)
    if "image_id" not in df.columns or "dx" not in df.columns:
        raise ValueError("Metadata CSV must contain at least 'image_id' and 'dx' columns.")

    dest_root = output_dir / "HAM10000"
    dest_images = dest_root / "images"
    ensure_dir(dest_images)

    image_dirs = find_image_dirs(source_dir)
    copied = 0
    for image_id in df["image_id"].astype(str).tolist():
        found = None
        for image_dir in image_dirs:
            for ext in IMAGE_EXTS:
                candidate = image_dir / f"{image_id}{ext}"
                if candidate.exists():
                    found = candidate
                    break
            if found:
                break
        if found is None:
            continue
        copy_if_needed(found, dest_images / found.name)
        copied += 1

    shutil.copy2(metadata_path, dest_root / "HAM10000_metadata.csv")
    print(f"Copied {copied} images into {dest_images}")
    print(f"Metadata saved to {dest_root / 'HAM10000_metadata.csv'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Organize HAM10000 dataset into project structure.")
    parser.add_argument("--source_dir", required=True, help="Folder containing downloaded HAM10000 files")
    parser.add_argument("--output_dir", default="data", help="Project data directory")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    normalize_ham10000_dataset(Path(args.source_dir), Path(args.output_dir))


if __name__ == "__main__":
    main()
