from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score
from torch.optim import AdamW                          # was Adam
from torch.optim.lr_scheduler import CosineAnnealingLR # NEW
from torch.utils.data import DataLoader, WeightedRandomSampler  # NEW
from tqdm import tqdm

from data_loader import create_dataloaders, create_splits, SkinLesionDataset
from evaluate import save_svm
from features import batch_extract_cnn_features, extract_handcrafted_features, fuse_features, HANDCRAFTED_DIM
from model import CNNClassifier, FocalLoss, build_svm_classifier
from preprocess import apply_mask_to_image, PreprocessConfig
from segmentation import UNet, dice_loss, predict_mask
from utils import TrainingConfig, ensure_dir, save_checkpoint, save_json, set_seed


def train_segmentation_epoch(model, loader, optimizer, device: str) -> float:
    model.train()
    losses: List[float] = []
    for batch in tqdm(loader, desc="Segmentation train", leave=False):
        if not batch["has_mask"].any():
            continue
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = dice_loss(logits, masks)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else 0.0


@torch.no_grad()
def validate_segmentation(model, loader, device: str) -> float:
    model.eval()
    losses: List[float] = []
    for batch in tqdm(loader, desc="Segmentation val", leave=False):
        if not batch["has_mask"].any():
            continue
        images = batch["image"].to(device)
        masks = batch["mask"].to(device)
        logits = model(images)
        losses.append(dice_loss(logits, masks).item())
    return float(np.mean(losses)) if losses else 0.0


def train_segmentation(config: TrainingConfig) -> Path:
    loaders, _ = create_dataloaders(
        metadata_csv=config.metadata_csv,
        image_dir=config.image_dir,
        mask_dir=config.mask_dir,
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        val_size=config.val_size,
        test_size=config.test_size,
        random_state=config.random_state,
    )
    model = UNet().to(config.device)
    optimizer = AdamW(model.parameters(), lr=config.learning_rate)

    best_val = float("inf")
    output_dir = ensure_dir(Path(config.output_dir) / "segmentation")
    best_path = output_dir / "best_unet.pt"
    for epoch in range(config.num_epochs):
        train_loss = train_segmentation_epoch(model, loaders["train"], optimizer, config.device)
        val_loss = validate_segmentation(model, loaders["val"], config.device)
        print(f"[Segmentation] Epoch {epoch + 1}/{config.num_epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f}")
        if val_loss < best_val:
            best_val = val_loss
            save_checkpoint(best_path, model, optimizer, extra={"val_loss": val_loss})
    return best_path


def build_handcrafted_matrix(loader, segmentation_model, device: str, lesion_only: bool) -> Tuple[np.ndarray, np.ndarray]:
    handcrafted_features: List[np.ndarray] = []
    labels: List[int] = []
    if segmentation_model is not None:
        segmentation_model.eval()

    for batch in tqdm(loader, desc="Handcrafted feats", leave=False):
        images = batch["image"].to(device)
        raw_images = batch["raw_image"]
        if lesion_only and segmentation_model is not None:
            pred_masks = predict_mask(segmentation_model, images).cpu().numpy()
        else:
            pred_masks = np.ones((images.size(0), 1, images.size(2), images.size(3)), dtype=np.float32)

        for image_np, mask_np, label in zip(raw_images, pred_masks, batch["label"].numpy()):
            if isinstance(image_np, torch.Tensor):
                image_np = image_np.numpy()
            if lesion_only and segmentation_model is not None:
                masked = apply_mask_to_image(image_np, mask_np[0])
            else:
                masked = image_np
            handcrafted_features.append(extract_handcrafted_features(masked, mask_np[0]))
            labels.append(int(label))

    return np.stack(handcrafted_features), np.array(labels)


def train_classifier_epoch(model, loader, criterion, optimizer, device: str) -> Tuple[float, float]:
    model.train()
    losses: List[float] = []
    accuracies: List[float] = []
    for batch in tqdm(loader, desc="Classifier train", leave=False):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        preds = torch.argmax(logits, dim=1)
        accuracies.append((preds == labels).float().mean().item())
    return float(np.mean(losses)), float(np.mean(accuracies))


def compute_class_weights(metadata_csv: str, class_to_idx: Dict[str, int], device: str) -> torch.Tensor:
    df = pd.read_csv(metadata_csv)
    labels = df["dx"].astype(str).str.strip().str.lower()
    counts = labels.value_counts()
    total = float(sum(counts.get(label, 0) for label in class_to_idx))
    weights = []
    for label in sorted(class_to_idx, key=class_to_idx.get):
        count = max(float(counts.get(label, 0)), 1.0)
        weights.append(total / (len(class_to_idx) * count))
    weights_tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    return weights_tensor / weights_tensor.mean()


# ── NEW: Balanced sampler — gives rare classes more training chances ──
def make_balanced_sampler(dataset) -> WeightedRandomSampler:
    """Create a sampler that oversamples rare classes so each class
    gets roughly equal training time."""
    labels = [dataset[i]["label"] for i in range(len(dataset))]
    class_counts = np.bincount(labels)
    class_weights = 1.0 / (class_counts + 1e-8)
    sample_weights = [class_weights[label] for label in labels]
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(labels),
        replacement=True,
    )


@torch.no_grad()
def validate_classifier(model, loader, criterion, device: str) -> Tuple[float, float]:
    model.eval()
    losses: List[float] = []
    accuracies: List[float] = []
    for batch in tqdm(loader, desc="Classifier val", leave=False):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        logits = model(images)
        loss = criterion(logits, labels)
        preds = torch.argmax(logits, dim=1)
        losses.append(loss.item())
        accuracies.append((preds == labels).float().mean().item())
    return float(np.mean(losses)), float(np.mean(accuracies))


def train_classifier(config: TrainingConfig, class_to_idx: Dict[str, int]) -> Path:
    # ── Build datasets manually so we can attach a balanced sampler ───
    splits = create_splits(
        metadata_csv=config.metadata_csv,
        image_dir=config.image_dir,
        val_size=config.val_size,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    train_ds = SkinLesionDataset(
        splits.train_df, config.image_dir, splits.class_to_idx,
        PreprocessConfig(image_size=config.image_size, augment=True),
        mask_dir=config.mask_dir,
    )
    val_ds = SkinLesionDataset(
        splits.val_df, config.image_dir, splits.class_to_idx,
        PreprocessConfig(image_size=config.image_size, augment=False),
        mask_dir=config.mask_dir,
    )

    # ── NEW: Use balanced sampler if configured ───────────────────────
    if config.use_balanced_sampler:
        train_sampler = make_balanced_sampler(train_ds)
        train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                                  sampler=train_sampler, num_workers=config.num_workers)
    else:
        train_loader = DataLoader(train_ds, batch_size=config.batch_size,
                                  shuffle=True, num_workers=config.num_workers)

    val_loader = DataLoader(val_ds, batch_size=config.batch_size,
                            shuffle=False, num_workers=config.num_workers)

    model = CNNClassifier(config.backbone, num_classes=len(class_to_idx)).to(config.device)

    # ── IMPROVED: AdamW + Cosine Annealing LR scheduler ───────────────
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=config.num_epochs, eta_min=1e-6)

    class_weights = compute_class_weights(config.metadata_csv, class_to_idx, config.device)
    criterion = FocalLoss(
        gamma=config.focal_gamma,
        weight=class_weights,
        label_smoothing=config.label_smoothing,
    )

    output_dir = ensure_dir(Path(config.output_dir) / "classification")
    best_path = output_dir / "best_cnn.pt"
    best_val_acc = -1.0
    epochs_without_improvement = 0    # NEW: early stopping counter

    for epoch in range(config.num_epochs):
        train_loss, train_acc = train_classifier_epoch(
            model, train_loader, criterion, optimizer, config.device
        )
        val_loss, val_acc = validate_classifier(
            model, val_loader, criterion, config.device
        )

        # ── NEW: Step the learning rate scheduler ─────────────────────
        current_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        print(
            f"[Classifier] Epoch {epoch + 1}/{config.num_epochs} "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} "
            f"lr={current_lr:.6f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            epochs_without_improvement = 0
            save_checkpoint(best_path, model, optimizer, extra={
                "val_acc": val_acc, "class_to_idx": class_to_idx, "epoch": epoch + 1
            })
            print(f"  ✓ New best val_acc: {val_acc:.4f}")
        else:
            epochs_without_improvement += 1
            print(f"  No improvement for {epochs_without_improvement}/{config.patience} epochs")

        # ── NEW: Early stopping ───────────────────────────────────────
        if epochs_without_improvement >= config.patience:
            print(f"[Early Stopping] No improvement for {config.patience} epochs. Stopping.")
            break

    print(f"[Classifier] Best val_acc: {best_val_acc:.4f}")
    return best_path


def train_fusion_svm(config: TrainingConfig, class_to_idx: Dict[str, int], segmentation_checkpoint: Path) -> Path:
    loaders, _ = create_dataloaders(
        metadata_csv=config.metadata_csv,
        image_dir=config.image_dir,
        mask_dir=config.mask_dir,
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        val_size=config.val_size,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    segmentation_model = None
    if config.mask_dir and segmentation_checkpoint.exists():
        segmentation_model = UNet().to(config.device)
        payload = torch.load(segmentation_checkpoint, map_location=config.device)
        segmentation_model.load_state_dict(payload["model_state"])
    elif config.lesion_only:
        print("[SVM Fusion] No real segmentation checkpoint configured; using full-image handcrafted features.")

    cnn_model = CNNClassifier(config.backbone, num_classes=len(class_to_idx)).to(config.device)
    cnn_checkpoint = Path(config.output_dir) / "classification" / "best_cnn.pt"
    if not cnn_checkpoint.exists():
        raise FileNotFoundError(
            f"Fusion training needs a trained CNN checkpoint at {cnn_checkpoint}. "
            "Run --train_classification before --train_fusion."
        )
    payload = torch.load(cnn_checkpoint, map_location=config.device)
    cnn_model.load_state_dict(payload["model_state"])
    cnn_model.eval()

    train_deep, train_labels = batch_extract_cnn_features(cnn_model.extractor, loaders["train"], config.device)
    val_deep, val_labels = batch_extract_cnn_features(cnn_model.extractor, loaders["val"], config.device)
    test_deep, test_labels = batch_extract_cnn_features(cnn_model.extractor, loaders["test"], config.device)

    train_hand, _ = build_handcrafted_matrix(loaders["train"], segmentation_model, config.device, config.lesion_only)
    val_hand, _ = build_handcrafted_matrix(loaders["val"], segmentation_model, config.device, config.lesion_only)
    test_hand, _ = build_handcrafted_matrix(loaders["test"], segmentation_model, config.device, config.lesion_only)

    train_fused = fuse_features(train_deep, train_hand)
    val_fused = fuse_features(val_deep, val_hand)
    test_fused = fuse_features(test_deep, test_hand)

    svm = build_svm_classifier()
    svm.fit(train_fused, train_labels)
    val_acc = accuracy_score(val_labels, svm.predict(val_fused))
    test_acc = accuracy_score(test_labels, svm.predict(test_fused))
    print(f"[SVM Fusion] val_acc={val_acc:.4f} test_acc={test_acc:.4f}")

    output_dir = ensure_dir(Path(config.output_dir) / "fusion")
    svm_path = output_dir / "svm_fusion.joblib"
    save_svm(svm_path, svm)
    np.save(output_dir / "test_fused.npy", test_fused)
    np.save(output_dir / "test_labels.npy", test_labels)
    return svm_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Skin cancer hybrid feature fusion training")
    parser.add_argument("--metadata_csv", default="data/HAM10000/HAM10000_metadata.csv")
    parser.add_argument("--image_dir", default="data/HAM10000")
    parser.add_argument("--mask_dir", default=None)
    parser.add_argument("--output_dir", default="outputs")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--image_size", type=int, default=300)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--backbone", default="efficientnet_b2",
                        choices=["resnet50", "efficientnet_b0", "efficientnet_b2", "efficientnet_b3"])
    parser.add_argument("--train_segmentation", action="store_true")
    parser.add_argument("--train_classification", action="store_true")
    parser.add_argument("--train_fusion", action="store_true")
    parser.add_argument("--hair_removal", action="store_true")
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--no_balanced_sampler", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainingConfig(
        metadata_csv=args.metadata_csv,
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        image_size=args.image_size,
        learning_rate=args.learning_rate,
        num_workers=args.num_workers,
        backbone=args.backbone,
        hair_removal=args.hair_removal,
        patience=args.patience,
        use_balanced_sampler=not args.no_balanced_sampler,
    )

    set_seed(config.random_state)
    ensure_dir(config.output_dir)
    save_json(config.__dict__, Path(config.output_dir) / "config.json")

    loaders, class_to_idx = create_dataloaders(
        metadata_csv=config.metadata_csv,
        image_dir=config.image_dir,
        mask_dir=config.mask_dir,
        image_size=config.image_size,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        val_size=config.val_size,
        test_size=config.test_size,
        random_state=config.random_state,
    )
    del loaders
    save_json(class_to_idx, Path(config.output_dir) / "class_to_idx.json")

    segmentation_path = Path(config.output_dir) / "segmentation" / "best_unet.pt"
    if args.train_segmentation and config.mask_dir:
        segmentation_path = train_segmentation(config)
    elif args.train_segmentation and not config.mask_dir:
        print("Skipping segmentation training because --mask_dir was not provided.")

    if args.train_classification:
        train_classifier(config, class_to_idx)

    if args.train_fusion:
        train_fusion_svm(config, class_to_idx, segmentation_path)

    print("Training pipeline completed.")


if __name__ == "__main__":
    main()
