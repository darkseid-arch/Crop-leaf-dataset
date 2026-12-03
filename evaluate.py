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

from models import MPFNet
from data.dataset import build_dataloaders
from utils.metrics import ConfusionMatrix, compute_metrics_from_confusion, per_class_accuracy


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained MPF-Net")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best.pth")
    parser.add_argument("--data_root", type=str, default="./data/weeds")
    parser.add_argument("--train_dir", type=str, default=None)
    parser.add_argument("--val_dir", type=str, default=None)
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=16)
    return parser.parse_args()


def main():
    args = parse_args()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    names_path = os.path.join(os.path.dirname(args.checkpoint), "classes.txt")
    class_names = []
    if os.path.exists(names_path):
        with open(names_path, "r", encoding="utf-8") as f:
            class_names = [line.strip() for line in f if line.strip()]

    train_loader, val_loader, discovered = build_dataloaders(
        data_root=args.data_root,
        batch_size=args.batch_size,
        split=True,
        train_dir=args.train_dir,
        val_dir=args.val_dir,
    )
    if not class_names:
        class_names = discovered
    num_classes = len(class_names)

    model = MPFNet(num_classes=num_classes).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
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
