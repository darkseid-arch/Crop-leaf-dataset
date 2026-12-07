"""
Single-image inference: given a weed image, output class probabilities and
the predicted result.

Usage:
    python predict.py --image test.jpg --checkpoint checkpoints/best.pth
"""

import argparse
import os

import numpy as np
import torch
from gpu_runtime import require_device
from PIL import Image

from models import MPFNet
from data.dataset import build_transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def load_model(checkpoint: str, class_names, device, img_size=227, act="relu"):
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    act = ckpt.get("model_config", {}).get("act", act)
    model = MPFNet(num_classes=len(class_names), act=act).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


def predict_image(model, image_path, class_names, device, img_size=227, topk=3):
    transform = build_transforms(img_size, is_train=False)
    image = Image.open(image_path).convert("RGB")
    x = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(x)
        probs = torch.softmax(outputs, dim=1)
        top_probs, top_idx = torch.topk(probs, min(topk, len(class_names)), dim=1)

    top_probs = top_probs.cpu().numpy().ravel()
    top_idx = top_idx.cpu().numpy().ravel()
    results = [(class_names[i], float(p)) for i, p in zip(top_idx, top_probs)]
    return results


def main():
    parser = argparse.ArgumentParser(description="Predict weed species with MPF-Net")
    parser.add_argument("--image", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pth")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--img_size", type=int, default=None)
    parser.add_argument("--topk", type=int, default=3)
    args = parser.parse_args()

    device = require_device(args.device or "auto")
    metadata = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    args.img_size = args.img_size or metadata.get("img_size", 227)

    names_path = os.path.join(os.path.dirname(args.checkpoint), "classes.txt")
    if not os.path.exists(names_path):
        raise FileNotFoundError(
            f"{names_path} not found. Please provide classes.txt next to the checkpoint."
        )
    with open(names_path, "r", encoding="utf-8") as f:
        class_names = [line.strip() for line in f if line.strip()]

    model = load_model(args.checkpoint, class_names, device, args.img_size)
    results = predict_image(model, args.image, class_names, device, args.img_size, args.topk)

    print(f"Image: {args.image}")
    for i, (name, prob) in enumerate(results, 1):
        print(f"  {i}. {name:20s} {prob*100:.2f}%")


if __name__ == "__main__":
    main()
