import csv
import pathlib

from constants import (
    BASELINE_HISTORY_FILENAME,
    CE_DICE_HISTORY_FILENAME,
    CLASS_NAMES,
    EPOCH_COLUMN,
    MIOU_SEGMENTATION,
    REPORT_DIR
)


def load_best_epoch(csv_path: pathlib.Path) -> dict[str, str]:

    with open(csv_path, "r", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"No training results found in {csv_path}")

    return max(rows, key=lambda row: float(row[MIOU_SEGMENTATION]))


def main() -> None:

    baseline = load_best_epoch(csv_path=pathlib.Path(REPORT_DIR, BASELINE_HISTORY_FILENAME))
    ce_dice = load_best_epoch(csv_path=pathlib.Path(REPORT_DIR, CE_DICE_HISTORY_FILENAME))

    print("EXPERIMENT COMPARISON")
    print("=" * 65)
    print(f"{'Metric':<20}{'Baseline':>15}{'CE + Dice':>15}{'Difference':>15}")
    print("-" * 65)

    baseline_miou = float(baseline[MIOU_SEGMENTATION])
    dice_miou = float(ce_dice[MIOU_SEGMENTATION])

    print(f"{'mIoU':<20}{baseline_miou:>15.4f}{dice_miou:>15.4f}{dice_miou - baseline_miou:>+15.4f}")

    baseline_epoch = int(baseline[EPOCH_COLUMN])
    dice_epoch = int(ce_dice[EPOCH_COLUMN])

    print(f"\nBest Baseline epoch: {baseline_epoch}")
    print(f"Best CE + Dice epoch: {dice_epoch}")

    print("\nIOU PER CLASS")
    print("-" * 65)

    for index, class_name in enumerate(CLASS_NAMES):
        column = f"iou_{class_name.lower()}"
        baseline_iou = float(baseline[column])
        dice_iou = float(ce_dice[column])
        difference = dice_iou - baseline_iou
        print(f"{class_name:<20}{baseline_iou:>15.4f}{dice_iou:>15.4f}{difference:>+15.4f}")


if __name__ == "__main__":
    main()
