"""
Data loading module.

Supports two common dataset directory layouts:

1) ImageFolder layout (recommended):
       root/
         class_a/  img1.jpg img2.jpg ...
         class_b/  img1.jpg img2.jpg ...

2) Split ImageFolder layout:
       root/
         train/  class_a/ ...  class_b/ ...
         val/    class_a/ ...  class_b/ ...

Dataset notes (from the paper):
    The collected weed dataset contains 1650 images in 6 classes. Augmented
    with 2955 weed images from the Plant Seedlings dataset, it has 3955 images
    in total: 2670 for training and 1285 for validation. Images were resized
    to 256x256; this network takes 227x227 inputs.
"""

import os
from typing import Optional, Tuple

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def build_transforms(
    img_size: int = 227,
    is_train: bool = True,
    mean=IMAGENET_MEAN,
    std=IMAGENET_STD,
):
    """Build the preprocessing and augmentation pipeline."""
    if is_train:
        return transforms.Compose(
            [
                transforms.Resize((img_size, img_size)),
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomVerticalFlip(p=0.5),
                transforms.RandomRotation(degrees=15),
                transforms.ColorJitter(
                    brightness=0.2, contrast=0.2, saturation=0.2
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=mean, std=std),
            ]
        )
    return transforms.Compose(
        [
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )


class WeedDataset(Dataset):
    """Generic image classification dataset (ImageFolder style)."""

    def __init__(self, root: str, transform=None, class_names=None):
        self.root = root
        self.transform = transform
        self.samples = []  # (path, label)
        self.classes = class_names or sorted(
            d
            for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d))
        )
        self.class_to_idx = {c: i for i, c in enumerate(self.classes)}

        for c in self.classes:
            folder = os.path.join(root, c)
            if not os.path.isdir(folder):
                continue
            for name in sorted(os.listdir(folder)):
                path = os.path.join(folder, name)
                if os.path.isfile(path) and name.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
                ):
                    self.samples.append((path, self.class_to_idx[c]))

        if len(self.samples) == 0:
            raise RuntimeError(f"No images found under: {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, label = self.samples[index]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def build_dataloaders(
    data_root: str,
    img_size: int = 227,
    batch_size: int = 16,
    num_workers: int = 4,
    split: bool = True,
    train_dir: Optional[str] = None,
    val_dir: Optional[str] = None,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, list]:
    """
    Build train / validation DataLoaders.

    Args:
        data_root: root directory of the dataset.
        split: if True, data_root should contain train/ and val/ subdirs;
               if False, randomly split data_root by val_ratio.
        train_dir, val_dir: explicit train/val directories (override split).
        val_ratio: validation fraction when no explicit split is given.
        seed: random seed.

    Returns:
        train_loader, val_loader, class_names
    """
    if train_dir and val_dir:
        train_root, val_root = train_dir, val_dir
    elif split:
        train_root = os.path.join(data_root, "train")
        val_root = os.path.join(data_root, "val")
    else:
        train_root = val_root = data_root

    train_tf = build_transforms(img_size, is_train=True)
    val_tf = build_transforms(img_size, is_train=False)

    if train_root == val_root:
        full = WeedDataset(train_root, transform=train_tf)
        class_names = full.classes
        gen = torch.Generator().manual_seed(seed)
        n_val = int(len(full) * val_ratio)
        n_train = len(full) - n_val
        train_set, val_set = torch.utils.data.random_split(
            full, [n_train, n_val], generator=gen
        )
        val_set.dataset = WeedDataset(val_root, transform=val_tf,
                                      class_names=class_names)
    else:
        train_set = WeedDataset(train_root, transform=train_tf)
        class_names = train_set.classes
        val_set = WeedDataset(val_root, transform=val_tf,
                              class_names=class_names)

    train_loader = DataLoader(
        train_set,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )
    return train_loader, val_loader, class_names
