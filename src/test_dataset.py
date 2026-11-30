import pathlib

import torch

from constants import (
    DATA_ROOT,
    IGNORE_INDEX,
    IMAGE_SIZE,
    NUM_CLASSES,
    SPLITS_DIR,
    TRAIN_SUBSET_FILENAME
)
from datasets.loveda import LoveDADataset

dataset = LoveDADataset(csv_file=pathlib.Path(SPLITS_DIR, TRAIN_SUBSET_FILENAME), data_root=DATA_ROOT)

print(f"Dataset size: {len(dataset)}")

image, mask = dataset[0]

print(f"Image shape: {image.shape}")
print(f"Image dtype: {image.dtype}")
print(f"Mask shape: {mask.shape}")
print(f"Mask dtype: {mask.dtype}")
print(f"Image range: {image.min():.3f} - {image.max():.3f}")
print(f"Mask unique values: {torch.unique(mask).tolist()}")

assert image.shape == (3, IMAGE_SIZE, IMAGE_SIZE)
assert mask.shape == (IMAGE_SIZE, IMAGE_SIZE)
assert image.dtype == torch.float32
assert mask.dtype == torch.int64
valid_classes = set(range(NUM_CLASSES)) | {IGNORE_INDEX}
actual_classes = set(torch.unique(mask).tolist())

assert actual_classes.issubset(valid_classes)
print("Dataset test passed!")
