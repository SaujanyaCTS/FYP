from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from torch.utils.data import DataLoader, Dataset
import torch

from preprocess import PreprocessConfig, preprocess_sample


HAM10000_LABELS = {
    "akiec": "Actinic keratoses",
    "bcc": "Basal cell carcinoma",
    "bkl": "Benign keratosis-like lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic nevi",
    "vasc": "Vascular lesions",
}


@dataclass
class DatasetSplit:
    train_df: pd.DataFrame
    val_df: pd.DataFrame
    test_df: pd.DataFrame
    class_to_idx: Dict[str, int]


def discover_image_roots(image_dir: str | Path, metadata_csv: Optional[str | Path] = None) -> List[Path]:
    requested = Path(image_dir)
    candidates: List[Path] = []

    if requested.exists():
        candidates.append(requested)

    parent_candidates: List[Path] = []
    if metadata_csv is not None:
        metadata_parent = Path(metadata_csv).resolve().parent
        parent_candidates.extend([metadata_parent, metadata_parent.parent])
        candidates.append(metadata_parent)
    parent_candidates.extend([requested.parent, requested])

    common_names = ["images", "HAM10000_images_part_1", "HAM10000_images_part_2"]
    for parent in parent_candidates:
        if not parent.exists():
            continue
        for name in common_names:
            candidate = parent / name
            if candidate.exists() and candidate.is_dir():
                candidates.append(candidate)

    unique_candidates: List[Path] = []
    seen = set()
    for path in candidates:
        resolved = str(path.resolve())
        if resolved not in seen:
            seen.add(resolved)
            unique_candidates.append(path)
    return unique_candidates


def build_image_index(image_roots: List[Path]) -> Dict[str, Path]:
    image_index: Dict[str, Path] = {}
    valid_exts = {".jpg", ".jpeg", ".png"}
    for root in image_roots:
        for path in root.rglob("*"):
            if path.is_file() and path.suffix.lower() in valid_exts:
                image_index.setdefault(path.stem, path)
    return image_index


def resolve_mask_path(mask_dir: Optional[str | Path], image_id: str) -> Optional[Path]:
    if not mask_dir:
        return None
    mask_dir = Path(mask_dir)
    for suffix in ("_segmentation.png", ".png", ".jpg"):
        candidate = mask_dir / f"{image_id}{suffix}"
        if candidate.exists():
            return candidate
    return None


def load_metadata(metadata_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(metadata_csv)
    required = {"image_id", "dx"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Metadata file is missing columns: {sorted(missing)}")
    df = df.copy()
    df["image_id"] = df["image_id"].astype(str).str.strip()
    df["dx"] = df["dx"].astype(str).str.strip().str.lower()
    df = df.dropna(subset=["image_id", "dx"])
    return df


def filter_metadata_to_available_images(
    df: pd.DataFrame,
    image_index: Dict[str, Path],
) -> pd.DataFrame:
    filtered = df[df["image_id"].isin(image_index)].copy()
    if filtered.empty:
        raise ValueError(
            "No metadata rows matched image files. Check your image folder structure. "
            "Expected either an images folder or HAM10000_images_part_1 / HAM10000_images_part_2."
        )
    return filtered


def grouped_split(
    df: pd.DataFrame,
    group_column: str,
    first_test_size: float,
    second_test_size: float,
    random_state: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    groups = df[group_column].fillna(df["image_id"]).astype(str)
    splitter = GroupShuffleSplit(n_splits=1, test_size=first_test_size, random_state=random_state)
    train_idx, temp_idx = next(splitter.split(df, groups=groups))
    train_df = df.iloc[train_idx].copy()
    temp_df = df.iloc[temp_idx].copy()

    temp_groups = temp_df[group_column].fillna(temp_df["image_id"]).astype(str)
    relative_test = second_test_size / first_test_size
    second_splitter = GroupShuffleSplit(n_splits=1, test_size=relative_test, random_state=random_state)
    val_idx, test_idx = next(second_splitter.split(temp_df, groups=temp_groups))
    val_df = temp_df.iloc[val_idx].copy()
    test_df = temp_df.iloc[test_idx].copy()
    return train_df, val_df, test_df


def create_splits(
    metadata_csv: str | Path,
    image_dir: str | Path,
    val_size: float = 0.1,
    test_size: float = 0.1,
    random_state: int = 42,
) -> DatasetSplit:
    df = load_metadata(metadata_csv)
    image_roots = discover_image_roots(image_dir, metadata_csv)
    image_index = build_image_index(image_roots)
    df = filter_metadata_to_available_images(df, image_index)
    classes = sorted(df["dx"].unique().tolist())
    class_to_idx = {label: idx for idx, label in enumerate(classes)}
    if "lesion_id" in df.columns and df["lesion_id"].notna().any():
        train_df, val_df, test_df = grouped_split(
            df,
            group_column="lesion_id",
            first_test_size=val_size + test_size,
            second_test_size=test_size,
            random_state=random_state,
        )
    else:
        class_counts = df["dx"].value_counts()
        use_stratify_first = class_counts.min() >= 3

        train_df, temp_df = train_test_split(
            df,
            test_size=val_size + test_size,
            random_state=random_state,
            stratify=df["dx"] if use_stratify_first else None,
        )

        relative_test = test_size / (val_size + test_size)
        temp_class_counts = temp_df["dx"].value_counts()
        use_stratify_second = len(temp_class_counts) > 1 and temp_class_counts.min() >= 2
        val_df, test_df = train_test_split(
            temp_df,
            test_size=relative_test,
            random_state=random_state,
            stratify=temp_df["dx"] if use_stratify_second else None,
        )

    return DatasetSplit(train_df, val_df, test_df, class_to_idx)


class SkinLesionDataset(Dataset):
    def __init__(
        self,
        dataframe: pd.DataFrame,
        image_dir: str | Path,
        class_to_idx: Dict[str, int],
        preprocess_config: PreprocessConfig,
        mask_dir: Optional[str | Path] = None,
    ) -> None:
        self.dataframe = dataframe.reset_index(drop=True)
        self.image_dir = Path(image_dir)
        self.image_roots = discover_image_roots(image_dir)
        self.image_index = build_image_index(self.image_roots)
        self.mask_dir = Path(mask_dir) if mask_dir else None
        self.class_to_idx = class_to_idx
        self.preprocess_config = preprocess_config

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index: int) -> Dict:
        row = self.dataframe.iloc[index]
        image_path = self.image_index.get(str(row["image_id"]))
        if image_path is None:
            raise FileNotFoundError(f"Image not found for id: {row['image_id']}")
        mask_path = resolve_mask_path(self.mask_dir, row["image_id"])

        image = Image.open(image_path).convert("RGB")
        mask = Image.open(mask_path).convert("L") if mask_path else None
        image_tensor, mask_tensor, raw_image = preprocess_sample(
            image,
            mask,
            self.preprocess_config,
        )

        return {
            "image": image_tensor,
            "mask": mask_tensor if mask_tensor is not None else torch.zeros((1, self.preprocess_config.image_size, self.preprocess_config.image_size), dtype=torch.float32),
            "has_mask": mask_tensor is not None,
            "label": self.class_to_idx[row["dx"]],
            "image_id": row["image_id"],
            "raw_image": raw_image,
        }


def create_dataloaders(
    metadata_csv: str | Path,
    image_dir: str | Path,
    mask_dir: Optional[str | Path],
    image_size: int,
    batch_size: int,
    num_workers: int,
    val_size: float,
    test_size: float,
    random_state: int,
) -> Tuple[Dict[str, DataLoader], Dict[str, int]]:
    splits = create_splits(metadata_csv, image_dir, val_size, test_size, random_state)

    train_ds = SkinLesionDataset(
        splits.train_df,
        image_dir,
        splits.class_to_idx,
        PreprocessConfig(image_size=image_size, augment=True),
        mask_dir=mask_dir,
    )
    val_ds = SkinLesionDataset(
        splits.val_df,
        image_dir,
        splits.class_to_idx,
        PreprocessConfig(image_size=image_size, augment=False),
        mask_dir=mask_dir,
    )
    test_ds = SkinLesionDataset(
        splits.test_df,
        image_dir,
        splits.class_to_idx,
        PreprocessConfig(image_size=image_size, augment=False),
        mask_dir=mask_dir,
    )

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    }
    return loaders, splits.class_to_idx
