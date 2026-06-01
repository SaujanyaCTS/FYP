from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np
import torch
from PIL import Image

from features import CNNFeatureExtractor, extract_handcrafted_features, fuse_features
from model import CNNClassifier
from preprocess import PreprocessConfig, apply_mask_to_image, preprocess_sample
from segmentation import UNet, predict_mask
from utils import load_checkpoint, load_json


def load_class_mapping(path: str | Path) -> Dict[int, str]:
    raw = load_json(path)
    return {idx: label for label, idx in raw.items()}


def align_probabilities(probabilities: np.ndarray, model_classes: np.ndarray, num_classes: int) -> np.ndarray:
    aligned = np.zeros(num_classes, dtype=np.float64)
    for column, label in enumerate(model_classes):
        label_idx = int(label)
        if 0 <= label_idx < num_classes:
            aligned[label_idx] = probabilities[column]
    total = aligned.sum()
    if total > 0:
        aligned /= total
    return aligned


def load_models(
    cnn_path: str | Path,
    svm_path: str | Path,
    segmentation_path: str | Path | None,
    backbone: str,
    num_classes: int,
    device: str,
) -> Tuple[CNNClassifier, object, UNet | None]:
    cnn_model = CNNClassifier(backbone, num_classes=num_classes).to(device)
    load_checkpoint(cnn_path, cnn_model, device)
    cnn_model.eval()

    svm_model = joblib.load(svm_path)
    segmentation_model = None
    if segmentation_path and Path(segmentation_path).exists():
        segmentation_model = UNet().to(device)
        load_checkpoint(segmentation_path, segmentation_model, device)
        segmentation_model.eval()

    return cnn_model, svm_model, segmentation_model


def predict_single_image(
    image_path: str | Path,
    cnn_model: CNNClassifier,
    svm_model,
    segmentation_model,
    class_names: Dict[int, str],
    device: str,
    image_size: int = 224,
    ensemble_alpha: float = 0.8,
) -> Dict:
    image = Image.open(image_path).convert("RGB")
    image_tensor, _, raw_image = preprocess_sample(image, None, PreprocessConfig(image_size=image_size, augment=False))
    input_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        cnn_logits = cnn_model(input_tensor)
        cnn_probs = torch.softmax(cnn_logits, dim=1).cpu().numpy()[0]

        if segmentation_model is not None:
            mask = predict_mask(segmentation_model, input_tensor).cpu().numpy()[0, 0]
        else:
            mask = np.ones((image_size, image_size), dtype=np.float32)

        resized_raw = np.array(image.resize((image_size, image_size)))
        lesion_image = apply_mask_to_image(resized_raw, mask)
        handcrafted = extract_handcrafted_features(lesion_image, mask)[None, :]
        deep_features = cnn_model.extractor(input_tensor).cpu().numpy()
        fused = fuse_features(deep_features, handcrafted)
        svm_probs = align_probabilities(svm_model.predict_proba(fused)[0], svm_model.classes_, len(class_names))

        ensemble_probs = ensemble_alpha * cnn_probs + (1.0 - ensemble_alpha) * svm_probs
        pred_idx = int(np.argmax(ensemble_probs))

    return {
        "predicted_index": pred_idx,
        "predicted_label": class_names[pred_idx],
        "confidence": float(ensemble_probs[pred_idx]),
        "cnn_probabilities": cnn_probs.tolist(),
        "svm_probabilities": svm_probs.tolist(),
        "ensemble_probabilities": ensemble_probs.tolist(),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict skin lesion class for a new image")
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--cnn_checkpoint", default="outputs/classification/best_cnn.pt")
    parser.add_argument("--svm_checkpoint", default="outputs/fusion/svm_fusion.joblib")
    parser.add_argument("--segmentation_checkpoint", default=None)
    parser.add_argument("--class_map", default="outputs/class_to_idx.json")
    parser.add_argument("--backbone", default="efficientnet_b2", choices=["resnet50", "efficientnet_b0", "efficientnet_b2", "efficientnet_b3"])
    parser.add_argument("--image_size", type=int, default=300)
    parser.add_argument("--ensemble_alpha", type=float, default=0.8)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    class_map = load_class_mapping(args.class_map)
    cnn_model, svm_model, segmentation_model = load_models(
        args.cnn_checkpoint,
        args.svm_checkpoint,
        args.segmentation_checkpoint,
        args.backbone,
        num_classes=len(class_map),
        device=device,
    )
    result = predict_single_image(
        args.image_path,
        cnn_model,
        svm_model,
        segmentation_model,
        class_map,
        device,
        image_size=args.image_size,
        ensemble_alpha=args.ensemble_alpha,
    )
    print(f"Predicted label: {result['predicted_label']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print("Ensemble probabilities:", result["ensemble_probabilities"])


if __name__ == "__main__":
    main()
