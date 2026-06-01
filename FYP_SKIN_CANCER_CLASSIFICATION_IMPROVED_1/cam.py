from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from gradcam import GradCAM, overlay_gradcam
from model import CNNClassifier
from preprocess import PreprocessConfig, preprocess_sample
from utils import load_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM visualization")
    parser.add_argument("--image_path", required=True)
    parser.add_argument("--cnn_checkpoint", default="outputs/classification/best_cnn.pt")
    parser.add_argument("--backbone", default="efficientnet_b2", choices=["resnet50", "efficientnet_b0", "efficientnet_b2", "efficientnet_b3"])
    parser.add_argument("--num_classes", type=int, default=7)
    parser.add_argument("--image_size", type=int, default=300)
    parser.add_argument("--output_path", default="outputs/gradcam_overlay.png")
    return parser.parse_args()


def get_target_layer(model: CNNClassifier, backbone: str):
    if backbone == "resnet50":
        return model.extractor.features[-2][-1].conv3
    return model.extractor.features[0][-1]


def main() -> None:
    args = parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CNNClassifier(args.backbone, args.num_classes).to(device)
    load_checkpoint(args.cnn_checkpoint, model, device)
    model.eval()

    image = Image.open(args.image_path).convert("RGB")
    tensor, _, _ = preprocess_sample(image, None, PreprocessConfig(image_size=args.image_size, augment=False))
    input_tensor = tensor.unsqueeze(0).to(device)
    image_np = np.array(image.resize((args.image_size, args.image_size)))

    gradcam = GradCAM(model, get_target_layer(model, args.backbone))
    heatmap = gradcam.generate(input_tensor)
    overlay_gradcam(image_np, heatmap, args.output_path)
    gradcam.close()
    print(f"Grad-CAM saved to {Path(args.output_path).resolve()}")


if __name__ == "__main__":
    main()
