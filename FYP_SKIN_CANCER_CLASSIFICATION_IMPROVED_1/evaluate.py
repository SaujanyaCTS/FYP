from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import argparse
import joblib
import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score

from data_loader import create_dataloaders
from features import batch_extract_cnn_features, extract_handcrafted_features, fuse_features
from model import CNNClassifier
from preprocess import apply_mask_to_image
from segmentation import UNet, predict_mask
from utils import load_checkpoint, load_json, print_metrics_table, save_json


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def align_probabilities(probabilities: np.ndarray, model_classes: np.ndarray, label_ids: List[int]) -> np.ndarray:
    aligned = np.zeros((probabilities.shape[0], len(label_ids)), dtype=np.float64)
    class_to_column = {int(label): column for column, label in enumerate(model_classes)}
    for output_column, label in enumerate(label_ids):
        if label in class_to_column:
            aligned[:, output_column] = probabilities[:, class_to_column[label]]
    row_sums = aligned.sum(axis=1, keepdims=True)
    np.divide(aligned, row_sums, out=aligned, where=row_sums > 0)
    return aligned


@torch.no_grad()
def evaluate_torch_model(model, loader, device: str) -> Dict:
    model.eval()
    y_true: List[int] = []
    y_pred: List[int] = []
    probabilities: List[np.ndarray] = []
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].cpu().numpy()
        logits = model(images)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        preds = np.argmax(probs, axis=1)
        y_true.extend(labels.tolist())
        y_pred.extend(preds.tolist())
        probabilities.append(probs)
    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    metrics = compute_classification_metrics(y_true_arr, y_pred_arr)
    metrics["classification_report"] = classification_report(y_true_arr, y_pred_arr, zero_division=0)
    metrics["confusion_matrix"] = confusion_matrix(y_true_arr, y_pred_arr).tolist()
    return metrics


def plot_confusion_matrix(cm: np.ndarray, class_names: List[str], save_path: str | Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 6))
    im = ax.imshow(cm, cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set_xticks(np.arange(len(class_names)))
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_xticklabels(class_names, rotation=45, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Confusion Matrix")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")

    fig.tight_layout()
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_svm(path: str | Path, svm_model) -> None:
    joblib.dump(svm_model, path)


def load_svm(path: str | Path):
    return joblib.load(path)


def build_handcrafted_features(loader, segmentation_model, device: str) -> np.ndarray:
    handcrafted = []
    for batch in loader:
        images = batch["image"].to(device)
        raw_images = batch["raw_image"]
        if segmentation_model is not None:
            pred_masks = predict_mask(segmentation_model, images).cpu().numpy()
        else:
            pred_masks = np.ones((images.size(0), 1, images.size(2), images.size(3)), dtype=np.float32)

        for image_np, mask_np in zip(raw_images, pred_masks):
            if isinstance(image_np, torch.Tensor):
                image_np = image_np.numpy()
            masked = apply_mask_to_image(image_np, mask_np[0])
            handcrafted.append(extract_handcrafted_features(masked, mask_np[0]))
    return np.stack(handcrafted)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate CNN and fused SVM on test set")
    parser.add_argument("--metadata_csv", default="data/HAM10000/HAM10000_metadata.csv")
    parser.add_argument("--image_dir", default="data/HAM10000")
    parser.add_argument("--mask_dir", default=None)
    parser.add_argument("--cnn_checkpoint", default="outputs/classification/best_cnn.pt")
    parser.add_argument("--svm_checkpoint", default="outputs/fusion/svm_fusion.joblib")
    parser.add_argument("--segmentation_checkpoint", default="outputs/segmentation/best_unet.pt")
    parser.add_argument("--class_map", default="outputs/class_to_idx.json")
    parser.add_argument("--backbone", default="efficientnet_b2", choices=["resnet50", "efficientnet_b0", "efficientnet_b2", "efficientnet_b3"])
    parser.add_argument("--image_size", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--ensemble_alpha", type=float, default=0.8)
    parser.add_argument("--output_dir", default="outputs/evaluation")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    class_to_idx = load_json(args.class_map)
    idx_to_class = {idx: label for label, idx in class_to_idx.items()}
    class_names = [idx_to_class[idx] for idx in sorted(idx_to_class)]

    loaders, _ = create_dataloaders(
        metadata_csv=args.metadata_csv,
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        image_size=args.image_size,
        batch_size=args.batch_size,
        num_workers=0,
        val_size=0.1,
        test_size=0.1,
        random_state=42,
    )

    cnn_model = CNNClassifier(args.backbone, num_classes=len(class_to_idx)).to(device)
    load_checkpoint(args.cnn_checkpoint, cnn_model, device)
    cnn_metrics = evaluate_torch_model(cnn_model, loaders["test"], device)
    print("CNN metrics")
    print_metrics_table({k: v for k, v in cnn_metrics.items() if k not in {"classification_report", "confusion_matrix"}})
    print(cnn_metrics["classification_report"])

    svm_model = load_svm(args.svm_checkpoint)
    segmentation_model = None
    if args.mask_dir and Path(args.segmentation_checkpoint).exists():
        segmentation_model = UNet().to(device)
        load_checkpoint(args.segmentation_checkpoint, segmentation_model, device)
        segmentation_model.eval()

    deep_features, y_true = batch_extract_cnn_features(cnn_model.extractor, loaders["test"], device)
    hand_features = build_handcrafted_features(loaders["test"], segmentation_model, device)
    fused = fuse_features(deep_features, hand_features)
    y_pred = svm_model.predict(fused)
    label_ids = list(range(len(class_names)))
    svm_metrics = compute_classification_metrics(y_true, y_pred)
    svm_metrics["classification_report"] = classification_report(
        y_true,
        y_pred,
        labels=label_ids,
        target_names=class_names,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, y_pred, labels=label_ids)
    print("Fusion SVM metrics")
    print_metrics_table({k: v for k, v in svm_metrics.items() if k != "classification_report"})
    print(svm_metrics["classification_report"])

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cnn_cm = np.array(cnn_metrics["confusion_matrix"])
    plot_confusion_matrix(cnn_cm, class_names, output_dir / "confusion_matrix.png")
    plot_confusion_matrix(cnn_cm, class_names, output_dir / "cnn_confusion_matrix.png")
    plot_confusion_matrix(cm, class_names, output_dir / "svm_confusion_matrix.png")

    svm_probs = align_probabilities(svm_model.predict_proba(fused), svm_model.classes_, label_ids)
    cnn_probs = []
    with torch.no_grad():
        for batch in loaders["test"]:
            images = batch["image"].to(device)
            logits = cnn_model(images)
            cnn_probs.append(torch.softmax(logits, dim=1).cpu().numpy())
    cnn_probs_arr = np.concatenate(cnn_probs, axis=0)
    ensemble_probs = args.ensemble_alpha * cnn_probs_arr + (1.0 - args.ensemble_alpha) * svm_probs
    ensemble_pred = np.argmax(ensemble_probs, axis=1)
    ensemble_metrics = compute_classification_metrics(y_true, ensemble_pred)
    ensemble_metrics["classification_report"] = classification_report(
        y_true,
        ensemble_pred,
        labels=label_ids,
        target_names=class_names,
        zero_division=0,
    )
    ensemble_cm = confusion_matrix(y_true, ensemble_pred, labels=label_ids)
    plot_confusion_matrix(ensemble_cm, class_names, output_dir / "ensemble_confusion_matrix.png")
    print("Ensemble metrics")
    print_metrics_table({k: v for k, v in ensemble_metrics.items() if k != "classification_report"})
    print(ensemble_metrics["classification_report"])

    save_json(
        {
            "cnn": cnn_metrics,
            "svm": {k: v for k, v in svm_metrics.items() if k != "classification_report"},
            "svm_report": svm_metrics["classification_report"],
            "ensemble": {k: v for k, v in ensemble_metrics.items() if k != "classification_report"},
            "ensemble_report": ensemble_metrics["classification_report"],
        },
        output_dir / "metrics.json",
    )
    print(f"Saved evaluation outputs to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
