"""
MPF-Net training script.

Usage:
    python train.py --config configs/default.yaml
    python train.py --data_root /path/to/weeds --epochs 100 --device cuda

Paper hyperparameters (default config):
    epochs=3000, lr=0.001, momentum=0.9, weight_decay=0.005, batch_size=16
"""

import argparse
import os
import time

import torch
from gpu_runtime import Precision, floats, require_device
import torch.nn as nn

from models import MPFNet, count_parameters
from data.dataset import build_dataloaders
from utils.common import load_config, set_seed, WarmupCosineScheduler, Logger
from utils.metrics import ConfusionMatrix, compute_metrics_from_confusion, per_class_accuracy


def parse_args():
    parser = argparse.ArgumentParser(description="Train MPF-Net for weed identification")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--train_dir", type=str, default=None)
    parser.add_argument("--val_dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None, help="checkpoint path to resume")
    parser.add_argument("--precision", choices=["fp32", "fp16", "bf16"], default="fp32")
    parser.add_argument("--split", action="store_true", help="data_root has train/val subdirs")
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config) if os.path.exists(args.config) else {}

    data_cfg = cfg.get("data", {})
    train_cfg = cfg.get("train", {})
    model_cfg = cfg.get("model", {})

    data_root = args.data_root or data_cfg.get("data_root", "./data/weeds")
    train_dir = args.train_dir or data_cfg.get("train_dir")
    val_dir = args.val_dir or data_cfg.get("val_dir")
    split = args.split or data_cfg.get("split", True)
    img_size = data_cfg.get("img_size", 227)
    batch_size = args.batch_size or train_cfg.get("batch_size", 16)
    num_workers = args.num_workers if args.num_workers is not None else train_cfg.get("num_workers", 4)
    epochs = args.epochs or train_cfg.get("epochs", 3000)
    lr = args.lr or train_cfg.get("lr", 0.001)
    momentum = train_cfg.get("momentum", 0.9)
    weight_decay = train_cfg.get("weight_decay", 0.005)
    use_scheduler = train_cfg.get("use_scheduler", False)
    warmup_epochs = train_cfg.get("warmup_epochs", 5)
    min_lr = train_cfg.get("min_lr", 1e-6)
    device = args.device or train_cfg.get("device", "auto")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = require_device(device)
    precision = Precision(device, args.precision)
    ckpt_dir = train_cfg.get("checkpoint_dir", "./checkpoints")
    log_dir = train_cfg.get("log_dir", "./logs")

    os.makedirs(ckpt_dir, exist_ok=True)
    logger = Logger(os.path.join(log_dir, "train.log"))

    set_seed(cfg.get("seed", 42))

    train_loader, val_loader, class_names = build_dataloaders(
        data_root=data_root,
        img_size=img_size,
        batch_size=batch_size,
        num_workers=num_workers,
        split=split,
        train_dir=train_dir,
        val_dir=val_dir,
        seed=cfg.get("seed", 42),
    )
    num_classes = len(class_names)
    logger.log(f"Classes ({num_classes}): {class_names}")
    logger.log(f"Train batches: {len(train_loader)}, Val batches: {len(val_loader)}")

    with open(os.path.join(ckpt_dir, "classes.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(class_names))

    model = MPFNet(
        num_classes=num_classes,
        act=model_cfg.get("act", "relu"),
    ).to(device)
    logger.log(f"Model parameters: {count_parameters(model):,}")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    scheduler = None
    if use_scheduler:
        scheduler = WarmupCosineScheduler(
            optimizer, lr, warmup_epochs, epochs, min_lr=min_lr
        )

    start_epoch = 0
    best_acc = -float("inf")
    if args.resume and os.path.exists(args.resume):
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if ckpt.get("classes") != class_names:raise ValueError("Resume class ordering differs")
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        precision.restore(ckpt)
        if scheduler is not None and ckpt.get("scheduler_state") is not None:
            scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt.get("epoch", 0) + 1
        best_acc = ckpt.get("best_acc", 0.0)
        logger.log(f"Resumed from {args.resume} (epoch {start_epoch})")

    logger.log(
        f"Training: epochs={epochs}, lr={lr}, momentum={momentum}, "
        f"weight_decay={weight_decay}, batch_size={batch_size}, device={device}"
    )

    for epoch in range(start_epoch, epochs):
        set_seed(cfg.get("seed", 42) + epoch)
        if scheduler is not None:
            scheduler.step()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        t0 = time.time()

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            with precision.autocast():
                outputs = model(images)
            loss = criterion(outputs.float(), labels)
            precision.backward_step(loss, optimizer, model.parameters(), 5.)

            running_loss += loss.item() * images.size(0)
            _, preds = outputs.max(1)
            correct += preds.eq(labels).sum().item()
            total += labels.size(0)

        train_loss = running_loss / max(1, total)
        train_acc = 100.0 * correct / max(1, total)

        # ----- validation -----
        model.eval()
        cm = ConfusionMatrix(num_classes)
        val_loss = 0.0
        val_total = 0
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * images.size(0)
                val_total += labels.size(0)
                cm.update(labels.cpu().numpy(), outputs.argmax(1).cpu().numpy())

        metrics = compute_metrics_from_confusion(cm.value())
        dt = time.time() - t0
        logger.log(
            f"Epoch [{epoch+1:4d}/{epochs}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.2f}% | "
            f"val_loss={val_loss/max(1,val_total):.4f} "
            f"val_acc={metrics['accuracy']:.2f}% f1={metrics['f1']:.2f}% "
            f"({dt:.1f}s)"
        )

        is_best = metrics["accuracy"] > best_acc
        if is_best:
            best_acc = metrics["accuracy"]

        ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_acc": best_acc,
            "classes": class_names, "config": cfg, "img_size": img_size, "model_config": model_cfg,
            "scheduler_state": scheduler.state_dict() if scheduler is not None else None, **precision.state(),
        }
        torch.save(ckpt, os.path.join(ckpt_dir, "last.pth"))
        if is_best:
            torch.save(ckpt, os.path.join(ckpt_dir, "best.pth"))

    # Final evaluation with the best checkpoint
    model.load_state_dict(torch.load(os.path.join(ckpt_dir, "best.pth"), map_location="cpu", weights_only=False)["model_state_dict"])
    model.eval()
    cm = ConfusionMatrix(num_classes)
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device, non_blocking=True)
            outputs = model(images)
            cm.update(labels.numpy(), outputs.argmax(1).cpu().numpy())

    metrics = compute_metrics_from_confusion(cm.value())
    pca = per_class_accuracy(cm.value(), class_names)
    logger.log("=" * 60)
    logger.log(f"Best accuracy: {best_acc:.2f}%")
    logger.log(
        f"AC={metrics['accuracy']:.2f}% PE={metrics['precision']:.2f}% "
        f"RE={metrics['recall']:.2f}% SP={metrics['specificity']:.2f}% "
        f"F1={metrics['f1']:.2f}%"
    )
    for name, acc in pca.items():
        logger.log(f"  {name:20s}: {acc:.2f}%")
    logger.log("Confusion matrix:")
    logger.log(str(cm.value()))
    logger.close()


if __name__ == "__main__":
    main()
