from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import CNNFeatureExtractor, HANDCRAFTED_DIM


class CNNClassifier(nn.Module):
    """IMPROVED: Deeper classifier head with batch norm + higher dropout."""
    def __init__(self, backbone: str, num_classes: int) -> None:
        super().__init__()
        self.extractor = CNNFeatureExtractor(backbone=backbone)
        feat_dim = self.extractor.feature_dim
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),                      # was 0.3
            nn.Linear(feat_dim, 512),              # NEW hidden layer
            nn.BatchNorm1d(512),                   # NEW batch norm
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.extractor(x)
        return self.classifier(feats)


class HybridFusionClassifier(nn.Module):
    def __init__(self, backbone: str, num_classes: int, handcrafted_dim: int = HANDCRAFTED_DIM) -> None:
        super().__init__()
        self.extractor = CNNFeatureExtractor(backbone=backbone)
        fusion_dim = self.extractor.feature_dim + handcrafted_dim
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, images: torch.Tensor, handcrafted_features: torch.Tensor) -> torch.Tensor:
        deep_features = self.extractor(images)
        fused = torch.cat([deep_features, handcrafted_features], dim=1)
        return self.classifier(fused)


def build_svm_classifier() -> SVC:
    """IMPROVED: Tuned SVM hyperparameters for better accuracy."""
    return make_pipeline(
        StandardScaler(),
        SVC(
            kernel="rbf",
            C=10.0,                    # was default 1.0 — stronger regularization
            gamma="scale",             # explicit scale
            probability=True,
            class_weight="balanced",
            random_state=42,
        ),
    )


class FocalLoss(nn.Module):
    """IMPROVED: Added label smoothing to prevent overconfidence."""
    def __init__(
        self,
        gamma: float = 2.0,
        weight: Optional[torch.Tensor] = None,
        label_smoothing: float = 0.1,        # NEW
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(weight=weight, label_smoothing=label_smoothing)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        pt = torch.exp(-ce_loss)
        return ((1 - pt) ** self.gamma) * ce_loss
