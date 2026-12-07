# MPF-Net: Multi-Scale Parallel Fusion

Official PyTorch implementation of **MPF-Net** for weed image classification.

> Zhen Wang, Jianxin Guo and Shanwen Zhang. **Lightweight Convolution Neural Network Based on Multi-Scale Parallel Fusion for Weed Identification**. International Journal of Pattern Recognition and Artificial Intelligence, 36(7), 2250028, 2022.

[Overview](#overview) | [Demo](#interactive-demo) | [Method](#method) | [Installation](#installation) | [Data Preparation](#data-preparation) | [Training](#training) | [Evaluation](#evaluation) | [Inference](#inference) | [Repository Structure](#repository-structure) | [Validation](#validation) | [Reported Results](#reported-results) | [Citation](#citation) | [License](#license)

## Overview

MPF-Net combines parallel multi-scale depthwise separable convolutions and residual fusion for lightweight weed identification.

### Interactive demo

Run a synthetic demonstration without datasets or pretrained weights:

```bash
python demo.py
```

Open `outputs/demo/index.html` for interactive controls. See [DEMO.md](DEMO.md) for installation, configuration and output details. A ready-made [offline report](demo.html) can be downloaded and opened locally.

![MPF-Net synthetic demo preview](demo_preview.png)

This example runs the repository model with synthetic demo settings; it does not report real-data accuracy or robustness.

## Method

1. **Multi-Scale Parallel Fusion**: `3x3` and `5x5` kernels extract features in parallel; the fused features are richer and more robust. Ablation shows `3x3 + 5x5` outperforms `1x1+3x3` and `5x5+7x7`.
2. **Depthwise Separable Convolution**: factorizes a standard convolution into depthwise + `1x1` pointwise convolution, greatly reducing parameters and computation.
3. **Parallel Lightweight Module (PL-Module)**: dual-branch depthwise separable conv + `1x1` pointwise conv + residual connection extracts multi-scale features at shallow layers and deepens the network.
4. **Scale-Reduced Module (SR-Module)**: a `3x3` depthwise separable conv (stride=2) + `1x1` pointwise conv in tandem replaces pooling, preserving more feature information while downsampling.

### Network architecture

Overall architecture (input `227x227x3`, from paper Table 1):

| Layer | Configuration | Output size |
|---|---|---|
| Conv1 / BN | `3x3 / s2 / p0` | `113x113x32` |
| Conv2 / BN | `3x3 / s2 / p0` | `56x56x64` |
| SR-Module | `3x3 dw / s2` | `28x28x64` |
| PL-Module | `3x3 dw + 5x5 dw` | `28x28x128` |
| SR-Module | `3x3 dw / s2` | `14x14x128` |
| PL-Module | — | `14x14x256` |
| SR-Module | `3x3 dw / s2` | `7x7x256` |
| PL-Module | — | `7x7x384` |
| PL-Module | — | `7x7x384` |
| Conv7 / BN | `1x1 / s1 / p0` | `7x7x256` |
| AvgPooling | — | `1x1x256` |
| FC | `256 -> num_classes` | `num_classes` |

**PL-Module (Fig. 6)**

```
                +- 3x3 DW -> 1x1 PW -+
   input -------+                     +-- Add -> 1x1 -> Add(shortcut) -> ReLU -> output
                +- 5x5 DW -> 1x1 PW -+
```

**SR-Module (Fig. 7)**: `3x3 DW (stride=2) -> 1x1 PW`, replacing pooling for downsampling.

> Note: the paper annotates the SR layer as `pad=0`, but to produce the reported output sizes (`28/14/7`, i.e. SAME padding), the depthwise convolution here uses `kernel=3, stride=2, padding=1`.

## GPU training and validation

See [GPU.md](GPU.md) for CUDA wheel installation, device diagnostics, dataset requirements, smaller-batch starting profiles, training/validation commands and memory troubleshooting. The shared entry points are `python gpu.py doctor`, `python gpu.py train ...` and `python gpu.py validate ...`. This GPU update was statically reviewed; no local model training or GPU execution was performed.

## Installation

```bash
git clone https://github.com/darkseid-arch/Crop-leaf-dataset.git
cd Crop-leaf-dataset
pip install -r requirements.txt
```

## Data Preparation

Organize the images in ImageFolder format (see [`data/README.md`](data/README.md)):

```
data/weeds/
├── train/
│   ├── Bedstraw/     *.jpg
│   ├── Big_vetch/    *.jpg
│   ├── Chenopodium/  *.jpg
│   ├── Bristle_grass/*.jpg
│   ├── Purslane/     *.jpg
│   └── Shepherd_purse/*.jpg
└── val/
    └── ... (same as above)
```

## Training

```bash
# Default configuration (paper hyperparameters)
python train.py --config configs/default.yaml

# Custom settings
python train.py --data_root /path/to/weeds --epochs 100 --batch_size 16 --device cuda

# Resume from a checkpoint
python train.py --resume checkpoints/last.pth
```

## Evaluation

```bash
python evaluate.py --checkpoint checkpoints/best.pth --data_root /path/to/weeds
```

## Inference

```bash
python predict.py --image test.jpg --checkpoint checkpoints/best.pth
```

Example output:

```
Image: test.jpg
  1. Purslane           98.31%
  2. Chenopodium         1.02%
  3. Bedstraw            0.45%
```

## Repository Structure

```
Crop-leaf-dataset/
├── models/
│   ├── __init__.py
│   └── mpf_net.py          # network: DepthwiseSeparableConv / PLModule / SRModule / MPFNet
├── data/
│   ├── __init__.py
│   ├── dataset.py          # data loading and augmentation
│   └── README.md           # dataset directory guide
├── utils/
│   ├── __init__.py
│   ├── metrics.py          # AC/PE/RE/SP/F1 and confusion matrix
│   └── common.py           # config / seed / scheduler / logging
├── configs/
│   └── default.yaml        # default hyperparameters (paper settings)
├── examples/               # example scripts
├── checkpoints/            # trained weights (best.pth / last.pth / classes.txt)
├── logs/                   # training logs
├── train.py                # training entry point
├── evaluate.py             # evaluation entry point
├── predict.py              # single-image inference
├── requirements.txt
├── LICENSE
└── README.md
```

## Validation

```bash
python models/mpf_net.py
```

Running `python models/mpf_net.py` prints the output shape, parameter count, and MACs (requires `thop`).

## Reported Results

Comparison on the constructed weed dataset (3955 images, 6 classes):

| Method | AC (%) | PE (%) | RE (%) | SP (%) | F1 (%) | Parameters |
|---|---|---|---|---|---|---|
| SqueezeNet | 94.38 | 94.13 | 95.14 | 94.08 | 94.51 | 21,138,602 |
| MobileNets | 95.72 | 95.48 | 95.82 | 95.12 | 95.98 | 18,246,304 |
| ShuffleNets | 96.43 | 96.13 | 96.78 | 95.94 | 96.74 | 20,173,108 |
| Xception | 96.85 | 96.52 | 96.94 | 96.13 | 97.02 | 19,874,432 |
| **MPF-Net** | **97.82** | **97.65** | **97.85** | **97.26** | **97.96** | **17,852,153** |

MPF-Net outperforms the compared methods in both accuracy and model size, with a per-image test time of about `0.18s`, meeting real-time and embedded deployment requirements.

These are paper-reported results, not measurements from this documentation update.

## Citation

If you use this code, please cite the original paper:

```bibtex
@article{wang2022lightweight,
  title={Lightweight Convolution Neural Network Based on Multi-Scale Parallel Fusion for Weed Identification},
  author={Wang, Zhen and Guo, Jianxin and Zhang, Shanwen},
  journal={International Journal of Pattern Recognition and Artificial Intelligence},
  volume={36},
  number={7},
  pages={2250028},
  year={2022},
  publisher={World Scientific}
}
```

Original dataset source: [Crop-leaf-dataset](https://github.com/darkseid-arch/Crop-leaf-dataset)

## License

This project is released under the [MIT License](LICENSE).
