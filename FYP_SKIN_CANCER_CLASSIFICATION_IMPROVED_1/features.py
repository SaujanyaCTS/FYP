from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn

from preprocess import apply_mask_to_image


def lesion_bbox(mask: np.ndarray) -> Tuple[int, int, int, int]:
    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return 0, 0, mask.shape[1], mask.shape[0]
    return xs.min(), ys.min(), xs.max(), ys.max()


def asymmetry_score(mask: np.ndarray) -> float:
    mask = (mask > 0).astype(np.uint8)
    h, w = mask.shape
    vertical_left = mask[:, : w // 2]
    vertical_right = np.fliplr(mask[:, w - vertical_left.shape[1] :])
    horizontal_top = mask[: h // 2, :]
    horizontal_bottom = np.flipud(mask[h - horizontal_top.shape[0] :, :])
    vertical_diff = np.mean(np.abs(vertical_left - vertical_right))
    horizontal_diff = np.mean(np.abs(horizontal_top - horizontal_bottom))
    return float((vertical_diff + horizontal_diff) / 2.0)


def border_irregularity(mask: np.ndarray) -> float:
    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return 0.0
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    if area == 0:
        return 0.0
    circularity = (4.0 * np.pi * area) / (perimeter * perimeter + 1e-8)
    return float(1.0 - circularity)


def color_variation(image: np.ndarray, mask: np.ndarray) -> float:
    region = image[mask > 0]
    if region.size == 0:
        return 0.0
    return float(np.std(region.astype(np.float32) / 255.0))


# ── NEW: per-channel color stats (R, G, B means + stds) ──────────────
def color_channel_stats(image: np.ndarray, mask: np.ndarray) -> List[float]:
    """Return mean and std of R, G, B channels inside the lesion mask."""
    region = image[mask > 0]
    if region.size == 0:
        return [0.0] * 6
    region = region.astype(np.float32) / 255.0
    stats: List[float] = []
    for ch in range(3):
        stats.append(float(np.mean(region[:, ch])))
        stats.append(float(np.std(region[:, ch])))
    return stats


def diameter_score(mask: np.ndarray) -> float:
    x1, y1, x2, y2 = lesion_bbox(mask)
    return float(max(x2 - x1, y2 - y1))


# ── NEW: compactness and area ratio ──────────────────────────────────
def shape_features(mask: np.ndarray) -> List[float]:
    """Compactness and lesion-to-image area ratio."""
    binary = (mask > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [0.0, 0.0]
    contour = max(contours, key=cv2.contourArea)
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)
    compactness = (perimeter * perimeter) / (area + 1e-8)
    area_ratio = area / (mask.shape[0] * mask.shape[1] + 1e-8)
    return [float(compactness), float(area_ratio)]


def glcm_features(image: np.ndarray, mask: np.ndarray) -> List[float]:
    lesion = apply_mask_to_image(image, mask)
    gray = cv2.cvtColor(lesion.astype(np.uint8), cv2.COLOR_RGB2GRAY)
    if np.count_nonzero(mask) == 0:
        return [0.0, 0.0, 0.0, 0.0]

    levels = 32
    gray_q = (gray.astype(np.float32) / 256.0 * levels).astype(np.int32)
    gray_q = np.clip(gray_q, 0, levels - 1)

    glcm = np.zeros((levels, levels), dtype=np.float64)
    for row in range(gray_q.shape[0]):
        for col in range(gray_q.shape[1] - 1):
            if mask[row, col] > 0 and mask[row, col + 1] > 0:
                i = gray_q[row, col]
                j = gray_q[row, col + 1]
                glcm[i, j] += 1
                glcm[j, i] += 1

    total = glcm.sum()
    if total == 0:
        return [0.0, 0.0, 0.0, 0.0]
    glcm /= total

    i_idx, j_idx = np.indices(glcm.shape)
    contrast = np.sum(((i_idx - j_idx) ** 2) * glcm)
    homogeneity = np.sum(glcm / (1.0 + np.abs(i_idx - j_idx)))
    energy = np.sqrt(np.sum(glcm ** 2))

    mu_i = np.sum(i_idx * glcm)
    mu_j = np.sum(j_idx * glcm)
    sigma_i = np.sqrt(np.sum(((i_idx - mu_i) ** 2) * glcm))
    sigma_j = np.sqrt(np.sum(((j_idx - mu_j) ** 2) * glcm))
    if sigma_i == 0 or sigma_j == 0:
        correlation = 0.0
    else:
        correlation = float(np.sum(((i_idx - mu_i) * (j_idx - mu_j) * glcm)) / (sigma_i * sigma_j))

    return [float(contrast), float(correlation), float(homogeneity), float(energy)]


def extract_handcrafted_features(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Extract handcrafted features: ABCD + GLCM + color stats + shape.
    
    IMPROVED: Now returns 18 features instead of 8.
    Old: [asymmetry, border, color_var, diameter, contrast, correlation, homogeneity, energy]
    New: + [R_mean, R_std, G_mean, G_std, B_mean, B_std, compactness, area_ratio]
    """
    binary_mask = (mask > 0.5).astype(np.uint8)
    features = [
        asymmetry_score(binary_mask),
        border_irregularity(binary_mask),
        color_variation(image, binary_mask),
        diameter_score(binary_mask),
    ]
    features.extend(glcm_features(image, binary_mask))
    features.extend(color_channel_stats(image, binary_mask))   # +6 features
    features.extend(shape_features(binary_mask))                # +2 features
    return np.array(features, dtype=np.float32)


# ── HANDCRAFTED_DIM updated from 8 to 18 ─────────────────────────────
HANDCRAFTED_DIM = 18


class CNNFeatureExtractor(nn.Module):
    def __init__(self, backbone: str = "resnet50") -> None:
        super().__init__()
        self.backbone_name = backbone
        if backbone == "resnet50":
            from torchvision.models import ResNet50_Weights, resnet50

            try:
                base_model = resnet50(weights=ResNet50_Weights.DEFAULT)
            except Exception:
                base_model = resnet50(weights=None)
            self.feature_dim = base_model.fc.in_features
            self.features = nn.Sequential(*list(base_model.children())[:-1])

        elif backbone == "efficientnet_b0":
            from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0

            try:
                base_model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
            except Exception:
                base_model = efficientnet_b0(weights=None)
            self.feature_dim = base_model.classifier[1].in_features
            self.features = nn.Sequential(base_model.features, base_model.avgpool)

        # ── NEW BACKBONES ─────────────────────────────────────────────
        elif backbone == "efficientnet_b2":
            from torchvision.models import EfficientNet_B2_Weights, efficientnet_b2

            try:
                base_model = efficientnet_b2(weights=EfficientNet_B2_Weights.DEFAULT)
            except Exception:
                base_model = efficientnet_b2(weights=None)
            self.feature_dim = base_model.classifier[1].in_features
            self.features = nn.Sequential(base_model.features, base_model.avgpool)

        elif backbone == "efficientnet_b3":
            from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3

            try:
                base_model = efficientnet_b3(weights=EfficientNet_B3_Weights.DEFAULT)
            except Exception:
                base_model = efficientnet_b3(weights=None)
            self.feature_dim = base_model.classifier[1].in_features
            self.features = nn.Sequential(base_model.features, base_model.avgpool)
        # ──────────────────────────────────────────────────────────────

        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        embeddings = self.features(x)
        return torch.flatten(embeddings, 1)


@torch.no_grad()
def batch_extract_cnn_features(
    model: nn.Module,
    loader,
    device: str,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    deep_features: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    for batch in loader:
        images = batch["image"].to(device)
        feats = model(images).cpu().numpy()
        deep_features.append(feats)
        labels.append(batch["label"].numpy())
    return np.concatenate(deep_features, axis=0), np.concatenate(labels, axis=0)


def fuse_features(deep_features: np.ndarray, handcrafted_features: np.ndarray) -> np.ndarray:
    return np.concatenate([deep_features, handcrafted_features], axis=1)
