"""
MPF-Net: Lightweight Convolutional Neural Network based on Multi-Scale
Parallel Fusion for Weed Identification
=======================================================================

Paper: Zhen Wang, Jianxin Guo, Shanwen Zhang.
       "Lightweight Convolution Neural Network Based on Multi-Scale Parallel
       Fusion for Weed Identification", International Journal of Pattern
       Recognition and Artificial Intelligence, 36(7), 2250028, 2022.

This file faithfully reproduces the architecture described in Section 3 and
Table 1 of the paper:

    * DepthwiseSeparableConv  -- Section 3.2, depthwise separable convolution
    * PLModule                -- Section 3.3, parallel lightweight module (Fig. 6)
    * SRModule                -- Section 3.4, scale-reduced module (Fig. 7)
    * MPFNet                  -- Table 1, full network

Table 1 (input 227x227x3):
    Conv1/BN        3x3/2/0                     -> 113x113x32
    Conv2/BN        3x3/2/0                     ->  56x56x64
    SR-Module       3x3dw/2                     ->  28x28x64
    PL-Module       3x3dw/1/1 + 5x5dw/1/2       ->  28x28x128
    SR-Module       3x3dw/2                     ->  14x14x128
    PL-Module                                    ->  14x14x256
    SR-Module       3x3dw/2                     ->   7x7x256
    PL-Module                                    ->   7x7x384
    PL-Module                                    ->   7x7x384
    Conv7/BN        1x1/1/0                     ->   7x7x256
    AvgPooling                                   ->   1x1x256
    FC              256/num_classes             ->   num_classes

Note: The paper annotates the SR downsampling as stride=2/pad=0, but to obtain
the output sizes reported in the paper (28/14/7, i.e. SAME padding, ceil(in/2)),
the depthwise convolution here uses kernel=3, stride=2, padding=1. This matches
the output dimensions of the original work.
"""

from typing import Type

import torch
import torch.nn as nn


def _get_activation(act: str) -> Type[nn.Module]:
    """Return the activation module class for the given string."""
    act = act.lower()
    if act == "relu":
        return nn.ReLU
    if act == "relu6":
        return nn.ReLU6
    if act == "silu":
        return nn.SiLU
    raise ValueError(f"Unsupported activation: {act}")


class ConvBNReLU(nn.Sequential):
    """Standard convolution + batch normalization + activation."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        act: str = "relu",
    ) -> None:
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_ch),
            _get_activation(act)(inplace=True),
        )


class DepthwiseSeparableConv(nn.Module):
    """
    Depthwise separable convolution (paper Section 3.2).

    Factorizes a standard convolution into:
        1) Depthwise  : spatial convolution applied independently per channel (groups=in_ch)
        2) Pointwise  : 1x1 convolution for cross-channel information fusion

    The computational cost drops from Cin*Cout*k*k to Cin*k*k + Cin*Cout,
    greatly reducing the number of parameters.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        stride: int = 1,
        padding: int = 0,
        act: str = "relu",
    ) -> None:
        super().__init__()
        Act = _get_activation(act)
        self.depthwise = nn.Sequential(
            nn.Conv2d(
                in_ch,
                in_ch,
                kernel_size,
                stride,
                padding,
                groups=in_ch,
                bias=False,
            ),
            nn.BatchNorm2d(in_ch),
            Act(inplace=True),
        )
        self.pointwise = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_ch),
            Act(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pointwise(self.depthwise(x))


class PLModule(nn.Module):
    """
    Parallel Lightweight Module, PL-Module (paper Section 3.3, Fig. 6).

    Structure:
        input x
          |-- branch_1: 3x3 DW (pad=1) -> 1x1 PW ->   (out_ch)
          |-- branch_2: 5x5 DW (pad=2) -> 1x1 PW ->   (out_ch)
          -> element-wise add
          -> 1x1 convolution fusion
          -> + shortcut (residual connection; 1x1 projection if channel mismatch)
          -> ReLU

    The multi-scale (3x3 / 5x5) branches enrich feature diversity, while the
    residual connection increases network depth and gradient flow.
    Output channels = out_ch.
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        act: str = "relu",
    ) -> None:
        super().__init__()
        # Branch 1: 3x3 depthwise separable convolution (same size)
        self.branch_3x3 = DepthwiseSeparableConv(
            in_ch, out_ch, kernel_size=3, stride=1, padding=1, act=act
        )
        # Branch 2: 5x5 depthwise separable convolution (same size)
        self.branch_5x5 = DepthwiseSeparableConv(
            in_ch, out_ch, kernel_size=5, stride=1, padding=2, act=act
        )
        # 1x1 convolution that fuses the two branches
        self.fusion = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        # Residual connection: identity if channel counts match, otherwise 1x1 projection
        if in_ch == out_ch:
            self.shortcut = nn.Identity()
        else:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, 1, 0, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        self.act = _get_activation(act)(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b1 = self.branch_3x3(x)
        b2 = self.branch_5x5(x)
        out = self.fusion(b1 + b2)
        out = out + self.shortcut(x)
        return self.act(out)


class SRModule(nn.Module):
    """
    Scale-Reduced Module, SR-Module (paper Section 3.4, Fig. 7).

    Uses a 3x3 depthwise separable convolution (stride=2) followed by a 1x1
    pointwise convolution in tandem, replacing pooling operations. It
    downsamples feature maps while still performing feature extraction, and
    keeps the number of channels unchanged.

    Input: in_ch channels -> Output: in_ch channels, spatial size halved.
    """

    def __init__(self, in_ch: int, act: str = "relu") -> None:
        super().__init__()
        self.downsample = DepthwiseSeparableConv(
            in_ch, in_ch, kernel_size=3, stride=2, padding=1, act=act
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.downsample(x)


class MPFNet(nn.Module):
    """
    Full MPF-Net architecture (paper Table 1).

    Args:
        num_classes: number of classes. The weed dataset in the paper has
                     6 classes (default 6). Table 1 writes 256/101 for the FC
                     layer, inherited from another configuration; set freely
                     to match your dataset.
        act: activation function ('relu' / 'relu6' / 'silu').
        in_channels: number of input channels, default 3 (RGB).

    Input : (N, 3, 227, 227)
    Output: (N, num_classes)
    """

    def __init__(
        self,
        num_classes: int = 6,
        act: str = "relu",
        in_channels: int = 3,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes

        # Input 227x227x3 -> 113x113x32 -> 56x56x64
        self.conv1 = ConvBNReLU(in_channels, 32, 3, stride=2, padding=0, act=act)
        self.conv2 = ConvBNReLU(32, 64, 3, stride=2, padding=0, act=act)

        # 56x56x64 -> 28x28x64 -> 28x28x128
        self.sr1 = SRModule(64, act=act)
        self.pl1 = PLModule(64, 128, act=act)

        # 28x28x128 -> 14x14x128 -> 14x14x256
        self.sr2 = SRModule(128, act=act)
        self.pl2 = PLModule(128, 256, act=act)

        # 14x14x256 -> 7x7x256 -> 7x7x384
        self.sr3 = SRModule(256, act=act)
        self.pl3 = PLModule(256, 384, act=act)

        # 7x7x384 -> 7x7x384
        self.pl4 = PLModule(384, 384, act=act)

        # 7x7x384 -> 7x7x256 -> 1x1x256 -> num_classes
        self.conv7 = ConvBNReLU(384, 256, 1, stride=1, padding=0, act=act)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256, num_classes)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Paper: weights and biases are randomly initialized (Kaiming init)."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)   # 113x113x32
        x = self.conv2(x)   # 56x56x64

        x = self.sr1(x)     # 28x28x64
        x = self.pl1(x)     # 28x28x128

        x = self.sr2(x)     # 14x14x128
        x = self.pl2(x)     # 14x14x256

        x = self.sr3(x)     # 7x7x256
        x = self.pl3(x)     # 7x7x384
        x = self.pl4(x)     # 7x7x384

        x = self.conv7(x)   # 7x7x256
        x = self.avgpool(x) # 1x1x256
        x = torch.flatten(x, 1)
        x = self.fc(x)      # num_classes
        return x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract the 256-D fused features (for visualization / transfer learning)."""
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.sr1(x)
        x = self.pl1(x)
        x = self.sr2(x)
        x = self.pl2(x)
        x = self.sr3(x)
        x = self.pl3(x)
        x = self.pl4(x)
        x = self.conv7(x)
        x = self.avgpool(x)
        return torch.flatten(x, 1)


def count_parameters(model: nn.Module) -> int:
    """Count the trainable parameters of a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def count_flops(model: nn.Module, input_size=(1, 3, 227, 227)) -> str:
    """Roughly estimate multiply-accumulate operations (MACs); requires thop."""
    try:
        from thop import profile

        dummy = torch.randn(*input_size)
        macs, _ = profile(model, inputs=(dummy,), verbose=False)
        return f"{macs / 1e6:.2f} M MACs"
    except ImportError:
        return "thop not installed (pip install thop)"


if __name__ == "__main__":
    model = MPFNet(num_classes=6)
    dummy = torch.randn(2, 3, 227, 227)
    out = model(dummy)
    print(f"Output shape: {tuple(out.shape)}")
    print(f"Parameters   : {count_parameters(model):,}")
    print(f"FLOPs        : {count_flops(model)}")
