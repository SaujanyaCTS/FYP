from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch


@dataclass
class TrainingConfig:
    data_dir: str = "data/HAM10000"
    metadata_csv: str = "data/HAM10000/HAM10000_metadata.csv"
    image_dir: str = "data/HAM10000"
    mask_dir: Optional[str] = None
    output_dir: str = "outputs"
    image_size: int = 300             # was 224 — bigger = more detail
    batch_size: int = 16
    num_workers: int = 0
    num_epochs: int = 30              # was 10 — much more training
    learning_rate: float = 3e-4       # was 1e-4 — slightly faster start
    weight_decay: float = 1e-4
    val_size: float = 0.1
    test_size: float = 0.1
    random_state: int = 42
    backbone: str = "efficientnet_b2" # was resnet50 — better backbone
    num_classes: int = 7
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    hair_removal: bool = False
    focal_gamma: float = 2.0
    label_smoothing: float = 0.1      # NEW
    ensemble_alpha: float = 0.6
    lesion_only: bool = True
    patience: int = 7                 # NEW: early stopping patience
    use_balanced_sampler: bool = True  # NEW


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_json(data: Dict, path: str | Path) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)


def load_json(path: str | Path) -> Dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    extra: Optional[Dict] = None,
) -> None:
    payload = {"model_state": model.state_dict()}
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    if extra:
        payload["extra"] = extra
    torch.save(payload, path)


def load_checkpoint(path: str | Path, model: torch.nn.Module, device: str) -> Dict:
    payload = torch.load(path, map_location=device)
    model.load_state_dict(payload["model_state"])
    return payload.get("extra", {})


def accuracy_from_logits(logits: torch.Tensor, labels: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=1)
    return (preds == labels).float().mean().item()


def list_images(folder: str | Path) -> List[Path]:
    folder = Path(folder)
    exts = {".jpg", ".jpeg", ".png"}
    return sorted([path for path in folder.iterdir() if path.suffix.lower() in exts])


def config_to_dict(config: TrainingConfig) -> Dict:
    return asdict(config)


def print_metrics_table(metrics: Dict[str, float]) -> None:
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")
