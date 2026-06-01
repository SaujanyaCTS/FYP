from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from data_loader import build_image_index, discover_image_roots, filter_metadata_to_available_images, load_metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect HAM10000 or ISIC-style dataset wiring")
    parser.add_argument("--metadata_csv", default="data/HAM10000/HAM10000_metadata.csv")
    parser.add_argument("--image_dir", default="data/HAM10000")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = load_metadata(args.metadata_csv)
    image_roots = discover_image_roots(args.image_dir, args.metadata_csv)
    image_index = build_image_index(image_roots)
    matched_df = filter_metadata_to_available_images(df, image_index)

    print("Metadata columns:", df.columns.tolist())
    print("Metadata rows:", len(df))
    print("Matched image rows:", len(matched_df))
    print("Image roots used:")
    for root in image_roots:
        print(" -", Path(root).resolve())
    print("Class distribution:")
    print(matched_df["dx"].value_counts().to_string())
    if "lesion_id" in matched_df.columns:
        print("Unique lesion_id:", matched_df["lesion_id"].nunique())
    if "localization" in matched_df.columns:
        print("Localization distribution:")
        print(matched_df["localization"].value_counts().head(10).to_string())


if __name__ == "__main__":
    main()
