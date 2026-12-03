# Dataset Directory Structure

Organize the weed images in ImageFolder format:

```
data/weeds/
├── train/
│   ├── Bedstraw/        *.jpg
│   ├── Big_vetch/       *.jpg
│   ├── Chenopodium/     *.jpg
│   ├── Bristle_grass/   *.jpg
│   ├── Purslane/        *.jpg
│   └── Shepherd_purse/  *.jpg
└── val/
    ├── Bedstraw/        *.jpg
    ├── ...
```

Class names (six weed species in the paper):
- Bedstraw
- Big vetch
- Chenopodium
- Bristle grass
- Purslane
- Shepherd's purse

If you do not want to split train/val manually, disable `--split` and the
loader will split the data automatically using `val_ratio`.

Augmentation includes random horizontal/vertical flips, rotation and color
jitter; the validation set uses only resize + normalization.
