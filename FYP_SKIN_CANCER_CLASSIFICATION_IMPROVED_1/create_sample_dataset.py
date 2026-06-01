from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import pandas as pd


CLASS_SPECS: Dict[str, Tuple[Tuple[int, int, int], str]] = {
    "nv": ((160, 90, 60), "circle"),
    "mel": ((30, 30, 30), "irregular"),
    "bcc": ((180, 120, 110), "ellipse"),
    "bkl": ((150, 120, 70), "ring"),
    "akiec": ((200, 140, 90), "polygon"),
    "df": ((110, 70, 60), "small"),
    "vasc": ((170, 40, 60), "vascular"),
}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def noisy_skin_background(size: int = 224) -> np.ndarray:
    base = np.full((size, size, 3), (214, 183, 160), dtype=np.uint8)
    noise = np.random.normal(0, 8, (size, size, 3))
    out = np.clip(base + noise, 0, 255).astype(np.uint8)
    return out


def lesion_mask(shape: str, size: int = 224) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    center = (size // 2 + np.random.randint(-10, 10), size // 2 + np.random.randint(-10, 10))
    if shape == "circle":
        cv2.circle(mask, center, np.random.randint(35, 55), 255, -1)
    elif shape == "ellipse":
        axes = (np.random.randint(35, 55), np.random.randint(25, 45))
        angle = np.random.randint(0, 180)
        cv2.ellipse(mask, center, axes, angle, 0, 360, 255, -1)
    elif shape == "ring":
        radius = np.random.randint(35, 50)
        cv2.circle(mask, center, radius, 255, -1)
        cv2.circle(mask, center, radius // 2, 0, -1)
    elif shape == "polygon":
        pts = np.array(
            [[70, 90], [110, 60], [155, 85], [160, 145], [115, 165], [75, 135]],
            dtype=np.int32,
        )
        pts = pts + np.random.randint(-12, 12, pts.shape)
        cv2.fillPoly(mask, [pts], 255)
    elif shape == "irregular":
        pts = np.array(
            [[65, 85], [98, 62], [145, 70], [170, 108], [152, 158], [104, 172], [67, 135]],
            dtype=np.int32,
        )
        pts = pts + np.random.randint(-15, 15, pts.shape)
        cv2.fillPoly(mask, [pts], 255)
    elif shape == "small":
        cv2.circle(mask, center, np.random.randint(20, 30), 255, -1)
    elif shape == "vascular":
        cv2.ellipse(mask, center, (45, 20), np.random.randint(0, 180), 0, 360, 255, -1)
        cv2.line(mask, (center[0] - 35, center[1]), (center[0] + 35, center[1]), 255, 6)
    return mask


def render_lesion(mask: np.ndarray, color: Tuple[int, int, int]) -> np.ndarray:
    image = noisy_skin_background(mask.shape[0])
    lesion = np.zeros_like(image)
    lesion[:] = color
    lesion_noise = np.random.normal(0, 14, lesion.shape)
    lesion = np.clip(lesion + lesion_noise, 0, 255).astype(np.uint8)
    image[mask > 0] = lesion[mask > 0]
    image = cv2.GaussianBlur(image, (5, 5), 0)
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def create_dataset(root: Path, samples_per_class: int = 6) -> None:
    data_root = root / "data" / "HAM10000"
    image_dir = data_root / "images"
    mask_dir = data_root / "masks"
    ensure_dir(image_dir)
    ensure_dir(mask_dir)

    rows: List[Dict[str, str]] = []
    for label, (color, shape) in CLASS_SPECS.items():
        for idx in range(samples_per_class):
            image_id = f"{label}_{idx:03d}"
            mask = lesion_mask(shape)
            image = render_lesion(mask, color)

            cv2.imwrite(str(image_dir / f"{image_id}.jpg"), image)
            cv2.imwrite(str(mask_dir / f"{image_id}_segmentation.png"), mask)
            rows.append({"image_id": image_id, "dx": label})

    df = pd.DataFrame(rows)
    df.to_csv(data_root / "HAM10000_metadata.csv", index=False)
    print(f"Sample dataset created at {data_root}")
    print(f"Images: {len(rows)}")


def main() -> None:
    create_dataset(Path.cwd())


if __name__ == "__main__":
    main()
