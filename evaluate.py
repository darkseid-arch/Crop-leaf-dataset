"""
Evaluate a trained model on the validation/test set; reports the five metrics
from the paper and the confusion matrix.

Usage:
    python evaluate.py --checkpoint checkpoints/best.pth --data_root /path/to/weeds
"""

import argparse
import os

import numpy as np
import torch
from gpu_runtime import Precision, floats, require_device

from models import MPFNet
from data.dataset import build_dataloaders
from utils.common import load_config
from utils.metrics import ConfusionMatrix, compute_metrics_from_confusion, per_class_accuracy


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained MPF-Net")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pth")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--train_dir", type=str, default=None)
    parser.add_argument("--val_dir", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    return parser.parse_args()


def main():
    args = parse_args()
    device = require_device(args.device or "auto")
    config = load_config(args.config)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    data_config = ckpt.get("config", config).get("data", {})
    model_config = ckpt.get("model_config", config.get("model", {}))

    names_path = os.path.join(os.path.dirname(args.checkpoint), "classes.txt")
    class_names = []
    if os.path.exists(names_path):
        with open(names_path, "r", encoding="utf-8") as f:
            class_names = [line.strip() for line in f if line.strip()]

    train_loader, val_loader, discovered = build_dataloaders(
        data_root=args.data_root or data_config.get("data_root", "./data/weeds"),
        img_size=ckpt.get("img_size", data_config.get("img_size", 227)),
        num_workers=0,
        batch_size=args.batch_size,
        split=True,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
    )
    class_names = ckpt.get("classes", class_names or discovered)
    if class_names != discovered:raise ValueError("Checkpoint and dataset class order differ")
    num_classes = len(class_names)

    model = MPFNet(num_classes=num_classes, act=model_config.get("act", "relu")).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    cm = ConfusionMatrix(num_classes)
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            cm.update(labels.numpy(), outputs.argmax(1).cpu().numpy())

    metrics = compute_metrics_from_confusion(cm.value())
    print(f"Classes: {class_names}")
    print(
        f"AC={metrics['accuracy']:.2f}%  PE={metrics['precision']:.2f}%  "
        f"RE={metrics['recall']:.2f}%  SP={metrics['specificity']:.2f}%  "
        f"F1={metrics['f1']:.2f}%"
    )
    print("Per-class accuracy:")
    for name, acc in per_class_accuracy(cm.value(), class_names).items():
        print(f"  {name:20s}: {acc:.2f}%")
    print("Confusion matrix:")
    print(cm.value())

    os.makedirs("results", exist_ok=True)
    np.save("results/confusion_matrix.npy", cm.value())


if __name__ == "__main__":
    main()
