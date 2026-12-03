"""
Dataset-free example: build the model and print the output shape of each layer
plus the parameter count.

Usage:
    python examples/demo_model.py
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from models import MPFNet, count_parameters, count_flops


def main():
    model = MPFNet(num_classes=6)
    model.eval()

    x = torch.randn(1, 3, 227, 227)
    print("MPF-Net layer output shapes:")
    print("-" * 46)

    def hook(name):
        def fn(module, inp, out):
            if isinstance(out, torch.Tensor):
                print(f"{name:14s}: {tuple(out.shape)}")
        return fn

    hooks = []
    for name, layer in [
        ("conv1", model.conv1),
        ("conv2", model.conv2),
        ("sr1", model.sr1),
        ("pl1", model.pl1),
        ("sr2", model.sr2),
        ("pl2", model.pl2),
        ("sr3", model.sr3),
        ("pl3", model.pl3),
        ("pl4", model.pl4),
        ("conv7", model.conv7),
        ("avgpool", model.avgpool),
        ("fc", model.fc),
    ]:
        hooks.append(layer.register_forward_hook(hook(name)))

    with torch.no_grad():
        out = model(x)

    for h in hooks:
        h.remove()

    print("-" * 46)
    print(f"Final output   : {tuple(out.shape)}")
    print(f"Parameters     : {count_parameters(model):,}")
    print(f"FLOPs          : {count_flops(model)}")


if __name__ == "__main__":
    main()
