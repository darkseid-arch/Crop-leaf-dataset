"""Common utilities: config loading, random seed, LR scheduling, logging."""

import os
import random
import yaml
import numpy as np
import torch


def load_config(path: str) -> dict:
    """Load a YAML configuration file."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_seed(seed: int = 42) -> None:
    """Fix random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class WarmupCosineScheduler:
    """
    Optional linear warmup + cosine annealing learning rate schedule.

    The paper uses a fixed learning rate of 0.001; this scheduler is an
    optional enhancement, enabled through the configuration.
    """

    def __init__(self, optimizer, base_lr, warmup_epochs, total_epochs, min_lr=1e-6):
        self.optimizer = optimizer
        self.base_lr = base_lr
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        self.epoch = 0

    def state_dict(self):
        return {"epoch": self.epoch, "base_lr": self.base_lr, "warmup_epochs": self.warmup_epochs,
                "total_epochs": self.total_epochs, "min_lr": self.min_lr}

    def load_state_dict(self, state):
        for key in ("epoch", "base_lr", "warmup_epochs", "total_epochs", "min_lr"):
            setattr(self, key, state[key])

    def step(self) -> None:
        if self.epoch < self.warmup_epochs:
            lr = self.base_lr * (self.epoch + 1) / max(1, self.warmup_epochs)
        else:
            import math

            progress = (self.epoch - self.warmup_epochs) / max(
                1, self.total_epochs - self.warmup_epochs
            )
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (
                1 + math.cos(math.pi * min(progress, 1.0))
            )
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.epoch += 1


class Logger:
    """A simple logger that writes to both the terminal and a file."""

    def __init__(self, log_file: str):
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        self.file = open(log_file, "a", encoding="utf-8")

    def log(self, message: str) -> None:
        print(message, flush=True)
        self.file.write(message + "\n")
        self.file.flush()

    def close(self) -> None:
        self.file.close()
