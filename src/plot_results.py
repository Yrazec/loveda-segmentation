import csv
import pathlib

import matplotlib.pyplot

from constants import (
    BASELINE_EXPERIMENT,
    BASELINE_HISTORY_FILENAME,
    CE_DICE_EXPERIMENT,
    CE_DICE_HISTORY_FILENAME,
    CLASS_IOU_COMPARISON_FILENAME,
    CLASS_NAMES,
    DOMAIN_COLUMN,
    DOMAIN_COMPARISON_FILENAME,
    DOMAIN_MIOU_COMPARISON_FILENAME,
    DOMAIN_NAMES,
    FIGURES_DIR,
    MIOU_SEGMENTATION,
    MODEL_COLUMN,
    REPORT_DIR
)


def load_best_epoch(csv_path: pathlib.Path) -> dict[str, str]:

    with open(csv_path, "r", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"No results found in {csv_path}")

    return max(rows, key=lambda row: float(row[MIOU_SEGMENTATION]))


def load_domain_results(csv_path: pathlib.Path) -> list[dict[str, str]]:
    with open(csv_path, "r", newline="") as file:
        return list(csv.DictReader(file))


def plot_class_iou() -> None:

    baseline = load_best_epoch(csv_path=pathlib.Path(REPORT_DIR, BASELINE_HISTORY_FILENAME))
    ce_dice = load_best_epoch(csv_path=pathlib.Path(REPORT_DIR, CE_DICE_HISTORY_FILENAME))

    baseline_values = [float(baseline[f"iou_{name.lower()}"]) for name in CLASS_NAMES]
    dice_values = [float(ce_dice[f"iou_{name.lower()}"]) for name in CLASS_NAMES]

    figure, axis = matplotlib.pyplot.subplots(figsize=(12, 6))

    positions = list(range(len(CLASS_NAMES)))
    width = 0.35

    axis.bar([position - width / 2 for position in positions], baseline_values, width, label="Baseline")
    axis.bar([position + width / 2 for position in positions], dice_values, width, label="CE + Dice")

    axis.set_title("IoU per class: Baseline vs CE + Dice")
    axis.set_ylabel("IoU")
    axis.set_xticks(positions)
    axis.set_xticklabels(CLASS_NAMES, rotation=25, ha="right")
    axis.set_ylim(0, 1)
    axis.legend()
    axis.grid(axis="y", alpha=0.3)

    figure.tight_layout()
    figure.savefig(pathlib.Path(FIGURES_DIR, CLASS_IOU_COMPARISON_FILENAME), dpi=200)
    matplotlib.pyplot.close(figure)


def plot_domain_miou() -> None:

    results = load_domain_results(csv_path=pathlib.Path(REPORT_DIR, DOMAIN_COMPARISON_FILENAME))

    baseline_values = [
        float(next(row[MIOU_SEGMENTATION] for row in results if row[MODEL_COLUMN] == BASELINE_EXPERIMENT and row[DOMAIN_COLUMN] == domain))
        for domain in DOMAIN_NAMES
    ]

    dice_values = [
        float(next(row[MIOU_SEGMENTATION] for row in results if row[MODEL_COLUMN] == CE_DICE_EXPERIMENT and row[DOMAIN_COLUMN] == domain))
        for domain in DOMAIN_NAMES
    ]

    figure, axis = matplotlib.pyplot.subplots(figsize=(8, 5))

    positions = [0, 1]
    width = 0.35

    axis.bar([position - width / 2 for position in positions], baseline_values, width, label="Baseline")
    axis.bar([position + width / 2 for position in positions], dice_values, width, label="CE + Dice")

    axis.set_title("mIoU comparison by domain")
    axis.set_ylabel(MIOU_SEGMENTATION)
    axis.set_xticks(positions)
    axis.set_xticklabels(DOMAIN_NAMES)
    axis.set_ylim(0, 1)
    axis.legend()
    axis.grid(axis="y", alpha=0.3)

    figure.tight_layout()
    figure.savefig(pathlib.Path(FIGURES_DIR, DOMAIN_MIOU_COMPARISON_FILENAME), dpi=200)
    matplotlib.pyplot.close(figure)


def main() -> None:

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    plot_class_iou()
    plot_domain_miou()

    print(f"Charts saved to: {FIGURES_DIR}")


if __name__ == "__main__":
    main()
