from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageFilter
from torchvision.transforms import functional as TF


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


@dataclass
class PreprocessConfig:
    image_size: int = 224
    augment: bool = False
    hair_removal: bool = False
    normalize: bool = True


def remove_hair(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, threshold = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
    return cv2.inpaint(image, threshold, 1, cv2.INPAINT_TELEA)


def resize_image_and_mask(
    image: Image.Image,
    mask: Optional[Image.Image],
    size: int,
) -> Tuple[Image.Image, Optional[Image.Image]]:
    image = image.resize((size, size), Image.BILINEAR)
    if mask is not None:
        mask = mask.resize((size, size), Image.NEAREST)
    return image, mask


# ── IMPROVED: Much stronger augmentation pipeline ─────────────────────
def apply_basic_augmentation(
    image: Image.Image,
    mask: Optional[Image.Image],
) -> Tuple[Image.Image, Optional[Image.Image]]:
    # Horizontal flip (50%)
    if random.random() < 0.5:
        image = TF.hflip(image)
        if mask is not None:
            mask = TF.hflip(mask)

    # Vertical flip (50%)
    if random.random() < 0.5:
        image = TF.vflip(image)
        if mask is not None:
            mask = TF.vflip(mask)

    # Rotation — WIDER range than before (was ±20, now ±30)
    angle = random.uniform(-30, 30)
    image = TF.rotate(image, angle)
    if mask is not None:
        mask = TF.rotate(mask, angle)

    # Color jitter — MUCH STRONGER than before (was ±0.1, now ±0.2-0.3)
    brightness = random.uniform(0.7, 1.3)
    contrast = random.uniform(0.7, 1.3)
    saturation = random.uniform(0.7, 1.3)
    hue = random.uniform(-0.1, 0.1)
    image = TF.adjust_brightness(image, brightness)
    image = TF.adjust_contrast(image, contrast)
    image = TF.adjust_saturation(image, saturation)
    image = TF.adjust_hue(image, hue)

    # ── NEW: Random affine (scale + translate) ────────────────────────
    if random.random() < 0.3:
        scale = random.uniform(0.85, 1.15)
        translate_x = random.uniform(-0.1, 0.1)
        translate_y = random.uniform(-0.1, 0.1)
        w, h = image.size
        image = TF.affine(
            image, angle=0, translate=[int(translate_x * w), int(translate_y * h)],
            scale=scale, shear=0
        )
        if mask is not None:
            mask = TF.affine(
                mask, angle=0, translate=[int(translate_x * w), int(translate_y * h)],
                scale=scale, shear=0
            )

    # ── NEW: Gaussian blur (15% chance) ───────────────────────────────
    if random.random() < 0.15:
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.5, 1.5)))

    # ── NEW: Random erasing / cutout (20% chance) ─────────────────────
    # Masks out a small rectangle — forces the model to not rely on one spot
    if random.random() < 0.2:
        image_np = np.array(image)
        h, w, _ = image_np.shape
        erase_h = random.randint(h // 8, h // 4)
        erase_w = random.randint(w // 8, w // 4)
        top = random.randint(0, h - erase_h)
        left = random.randint(0, w - erase_w)
        image_np[top:top + erase_h, left:left + erase_w] = np.random.randint(
            0, 256, (erase_h, erase_w, 3), dtype=np.uint8
        )
        image = Image.fromarray(image_np)

    return image, mask


def pil_to_tensor(image: Image.Image, normalize: bool = True) -> torch.Tensor:
    tensor = TF.to_tensor(image)
    if normalize:
        tensor = TF.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)
    return tensor


def mask_to_tensor(mask: Image.Image) -> torch.Tensor:
    mask_array = np.array(mask, dtype=np.float32)
    if mask_array.max() > 1:
        mask_array = mask_array / 255.0
    return torch.from_numpy(mask_array).unsqueeze(0)


def preprocess_sample(
    image: Image.Image,
    mask: Optional[Image.Image],
    config: PreprocessConfig,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], np.ndarray]:
    image_np = np.array(image.convert("RGB"))
    if config.hair_removal:
        image_np = remove_hair(image_np)
    processed = Image.fromarray(image_np)
    processed, mask = resize_image_and_mask(processed, mask, config.image_size)
    if config.augment:
        processed, mask = apply_basic_augmentation(processed, mask)

    lesion_np = np.array(processed)
    image_tensor = pil_to_tensor(processed, normalize=config.normalize)
    mask_tensor = mask_to_tensor(mask) if mask is not None else None
    return image_tensor, mask_tensor, lesion_np


def apply_mask_to_image(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    if mask.ndim == 3:
        mask = mask.squeeze()
    binary_mask = (mask > 0.5).astype(np.uint8)
    if binary_mask.max() == 0:
        return image
    return image * binary_mask[..., None]
