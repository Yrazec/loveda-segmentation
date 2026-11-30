import csv
import pathlib

import torch
import torch.utils.data

from constants import (
    BASELINE_DIR_NAME,
    BASELINE_EXPERIMENT,
    BEST_MODEL_FILENAME,
    CE_DICE_DIR_NAME,
    CE_DICE_EXPERIMENT,
    CHECKPOINT_DIR,
    CLASS_NAMES,
    CUDA_DEVICE_TYPE,
    DATA_ROOT,
    DEVICE,
    DOMAIN_COLUMN,
    DOMAIN_COMPARISON_FILENAME,
    DOMAIN_NAMES,
    IGNORE_INDEX,
    IOU_PER_CLASS_COLUMN,
    MIOU_SEGMENTATION,
    MODEL_COLUMN,
    NUM_CLASSES,
    REPORT_DIR,
    SPLITS_DIR,
    VAL_SUBSET_FILENAME
)
from datasets.loveda import LoveDADataset
from datasets.transforms import ValTransform
from metrics import SegmentationMetrics
from models.deeplabv3plus import build_model


def load_model(checkpoint_path: pathlib.Path) -> torch.nn.Module:
    model = build_model(encoder_weights=None).to(DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader
) -> dict[str, float | list[float]]:

    segmentation_metrics = SegmentationMetrics(
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX
    )

    for images, masks in loader:
        images = images.to(DEVICE, non_blocking=True)
        masks = masks.to(DEVICE, non_blocking=True)

        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == CUDA_DEVICE_TYPE)):
            logits = model(images)

        segmentation_metrics.update(logits, masks)

    return segmentation_metrics.compute()


def main() -> None:

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    dataset = LoveDADataset(
        csv_file=pathlib.Path(SPLITS_DIR, VAL_SUBSET_FILENAME),
        data_root=DATA_ROOT,
        transform=ValTransform()
    )

    models = {
        BASELINE_EXPERIMENT: pathlib.Path(CHECKPOINT_DIR, BASELINE_DIR_NAME, BEST_MODEL_FILENAME),
        CE_DICE_EXPERIMENT: pathlib.Path(CHECKPOINT_DIR, CE_DICE_DIR_NAME, BEST_MODEL_FILENAME)
    }

    results = []

    for model_name, checkpoint_path in models.items():

        print(f"\nEvaluating {model_name}...")

        model = load_model(checkpoint_path=checkpoint_path)

        for domain in DOMAIN_NAMES:

            domain_indices = dataset.samples.index[dataset.samples[DOMAIN_COLUMN] == domain].tolist()

            domain_dataset = torch.utils.data.Subset(dataset, domain_indices)

            domain_loader = torch.utils.data.DataLoader(
                domain_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=0,
                pin_memory=True
            )

            metrics_results = evaluate_model(model=model, loader=domain_loader)

            result = {
                MODEL_COLUMN: model_name,
                DOMAIN_COLUMN: domain,
                "images": len(domain_indices),
                MIOU_SEGMENTATION: metrics_results[MIOU_SEGMENTATION]
            }

            for class_index, class_name in enumerate(CLASS_NAMES):
                result[f"iou_{class_name.lower()}"] = metrics_results[IOU_PER_CLASS_COLUMN][class_index]

            results.append(result)

            print(f"{domain}: mIoU = {metrics_results['miou']:.4f} ({len(domain_indices)} images)")

        del model
        if DEVICE.type == CUDA_DEVICE_TYPE:
            torch.cuda.empty_cache()

    output_path = pathlib.Path(REPORT_DIR, DOMAIN_COMPARISON_FILENAME)

    fieldnames = [
        MODEL_COLUMN,
        DOMAIN_COLUMN,
        "images",
        MIOU_SEGMENTATION,
        *[f"iou_{class_name.lower()}" for class_name in CLASS_NAMES]
    ]

    with open(output_path, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
