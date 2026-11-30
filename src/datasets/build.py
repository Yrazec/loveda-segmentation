import pathlib

from torch.utils.data import DataLoader

from constants import (
    CROP_SIZE,
    DATA_ROOT,
    SPLITS_DIR,
    TRAIN_BATCH_SIZE,
    TRAIN_SUBSET_FILENAME,
    VAL_BATCH_SIZE,
    VAL_SUBSET_FILENAME
)
from datasets.loveda import LoveDADataset
from datasets.transforms import TrainTransform, ValTransform


def build_dataloaders(
    batch_size: int = TRAIN_BATCH_SIZE,
    num_workers: int = 0
) -> tuple:

    train_dataset = LoveDADataset(
        csv_file=pathlib.Path(SPLITS_DIR, TRAIN_SUBSET_FILENAME),
        data_root=DATA_ROOT,
        transform=TrainTransform(crop_size=CROP_SIZE)
    )

    val_dataset = LoveDADataset(
        csv_file=pathlib.Path(SPLITS_DIR, VAL_SUBSET_FILENAME),
        data_root=DATA_ROOT,
        transform=ValTransform()
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=VAL_BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, val_loader
