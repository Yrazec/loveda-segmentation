import csv
import pathlib
import random
import time

import numpy
import torch

from constants import (
    BEST_MODEL_FILENAME,
    CE_DICE_DIR_NAME,
    CE_DICE_HISTORY_FILENAME,
    CHECKPOINT_DIR,
    CUDA_DEVICE_TYPE,
    DEVICE,
    DICE_WEIGHT,
    EPOCHS,
    EPOCH_COLUMN,
    IGNORE_INDEX,
    IMAGENET,
    IOU_PER_CLASS_COLUMN,
    LEARNING_RATE,
    MIOU_SEGMENTATION,
    NUM_CLASSES,
    REPORT_DIR,
    SEED,
    VAL_LOSS_COLUMN,
    WEIGHT_DECAY
)
from datasets.build import build_dataloaders
from losses.segmentation_loss import CombinedLoss
from metrics import SegmentationMetrics
from models.deeplabv3plus import build_model
from src.utils import Utils

CHECKPOINT_DIR = pathlib.Path(CHECKPOINT_DIR, CE_DICE_DIR_NAME)


CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    numpy.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_one_epoch(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: CombinedLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler
) -> float:

    model.train()
    total_loss = 0.0

    for images, masks in loader:
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == CUDA_DEVICE_TYPE)):
            logits = model(images)
            loss = criterion(logits, masks)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item()

    return total_loss / len(loader)


@torch.no_grad()
def validate(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: CombinedLoss
) -> dict[str, float | list[float]]:

    model.eval()

    segmentation_metrics = SegmentationMetrics(num_classes=NUM_CLASSES, ignore_index=IGNORE_INDEX)
    total_loss = 0.0

    for images, masks in loader:

        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == CUDA_DEVICE_TYPE)):
            logits = model(images)
            loss = criterion(logits, masks)

        total_loss += loss.item()
        segmentation_metrics.update(logits, masks)

    results = segmentation_metrics.compute()
    results[VAL_LOSS_COLUMN] = total_loss / len(loader)

    return results


def main() -> None:

    set_seed(seed=SEED)

    print(f"Device: {DEVICE}")
    if DEVICE.type == CUDA_DEVICE_TYPE:
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    train_loader, val_loader = build_dataloaders(batch_size=2, num_workers=0)

    model = build_model(encoder_weights=IMAGENET).to(DEVICE)

    criterion = CombinedLoss(
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
        dice_weight=DICE_WEIGHT
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    scaler = torch.amp.GradScaler(CUDA_DEVICE_TYPE, enabled=(DEVICE.type == CUDA_DEVICE_TYPE))

    history_path = pathlib.Path(REPORT_DIR, CE_DICE_HISTORY_FILENAME)

    best_miou = -1.0
    training_started = time.perf_counter()
    total_training_time = 0.0

    with open(history_path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow([
            EPOCH_COLUMN,
            "train_loss",
            VAL_LOSS_COLUMN,
            MIOU_SEGMENTATION,
            "iou_background",
            "iou_building",
            "iou_road",
            "iou_water",
            "iou_barren",
            "iou_forest",
            "iou_agriculture"
        ])

        for epoch in range(1, EPOCHS + 1):
            epoch_started = time.perf_counter()
            train_loss = train_one_epoch(
                model=model,
                loader=train_loader,
                criterion=criterion,
                optimizer=optimizer,
                scaler=scaler
            )
            val_results = validate(model=model, loader=val_loader, criterion=criterion)

            if DEVICE.type == CUDA_DEVICE_TYPE:
                torch.cuda.synchronize()

            epoch_elapsed = time.perf_counter() - epoch_started
            total_training_time += epoch_elapsed

            miou = val_results[MIOU_SEGMENTATION]
            iou = val_results[IOU_PER_CLASS_COLUMN]

            writer.writerow([
                epoch,
                train_loss,
                val_results[VAL_LOSS_COLUMN],
                miou,
                *iou
            ])
            file.flush()

            print(" ".join([
                f"Epoch [{epoch}/{EPOCHS}] Train Loss: {train_loss:.4f}",
                f"| Val Loss: {val_results['val_loss']:.4f} | mIoU: {miou:.4f}",
                f"| Epoch Time: {Utils.format_elapsed(seconds=epoch_elapsed)}"
            ]))

            if miou > best_miou:
                best_miou = miou

                torch.save({
                    EPOCH_COLUMN: epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    MIOU_SEGMENTATION: best_miou
                }, pathlib.Path(CHECKPOINT_DIR, BEST_MODEL_FILENAME))

                print("Saved new best model.")

    if DEVICE.type == CUDA_DEVICE_TYPE:
        torch.cuda.synchronize()
    total_elapsed = time.perf_counter() - training_started

    print(" ".join([
        f"\nTraining finished. Best mIoU: {best_miou:.4f}",
        f"| Training Time: {Utils.format_elapsed(seconds=total_elapsed)}",
        f"| Train+Validation Time: {Utils.format_elapsed(seconds=total_training_time)}"
    ]))


if __name__ == "__main__":
    main()
