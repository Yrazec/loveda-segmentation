import torch

from constants import (
    CROP_SIZE,
    IGNORE_INDEX,
    IMAGE_SIZE,
    NUM_CLASSES,
    TRAIN_BATCH_SIZE,
    VAL_BATCH_SIZE
)
from datasets.build import build_dataloaders

train_loader, val_loader = build_dataloaders()

train_images, train_masks = next(iter(train_loader))

print("TRAIN")
print("Images:", train_images.shape)
print("Masks:", train_masks.shape)

assert train_images.shape == (TRAIN_BATCH_SIZE, 3, CROP_SIZE, CROP_SIZE)
assert train_masks.shape == (TRAIN_BATCH_SIZE, CROP_SIZE, CROP_SIZE)
val_images, val_masks = next(iter(val_loader))

print("\nVALIDATION")
print("Images:", val_images.shape)
print("Masks:", val_masks.shape)

assert val_images.shape == (VAL_BATCH_SIZE, 3, IMAGE_SIZE, IMAGE_SIZE)
assert val_masks.shape == (VAL_BATCH_SIZE, IMAGE_SIZE, IMAGE_SIZE)
valid_classes = set(range(NUM_CLASSES)) | {IGNORE_INDEX}

assert set(torch.unique(train_masks).tolist()).issubset(valid_classes)
assert set(torch.unique(val_masks).tolist()).issubset(valid_classes)
print("\nDataLoader test passed!")
