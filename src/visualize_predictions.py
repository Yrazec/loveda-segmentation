import pathlib

import matplotlib.pyplot
import numpy
import torch

from constants import (
    BASELINE_DIR_NAME,
    BASELINE_EXPERIMENT,
    BEST_MODEL_FILENAME,
    CE_DICE_DIR_NAME,
    CHECKPOINT_DIR,
    CLASS_COLORS,
    CUDA_DEVICE_TYPE,
    DATA_ROOT,
    DEVICE,
    DOMAIN_COLUMN,
    DOMAIN_NAMES,
    FIGURES_DIR,
    IGNORE_INDEX,
    IMAGE_PATH_COLUMN,
    NUM_CLASSES,
    PREDICTION_COMPARISON_FILENAME,
    SPLITS_DIR,
    VAL_SUBSET_FILENAME
)
from datasets.loveda import LoveDADataset
from datasets.transforms import ValTransform
from models.deeplabv3plus import build_model


def load_model(checkpoint_path: pathlib.Path) -> torch.nn.Module:
    model = build_model(encoder_weights=None).to(DEVICE)
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def denormalize_image(image: torch.Tensor) -> numpy.ndarray:

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    image = image.cpu() * std + mean
    image = image.clamp(0.0, 1.0)

    return image.permute(1, 2, 0).numpy()


def colorize_mask(mask: numpy.ndarray) -> numpy.ndarray:

    colored_mask = numpy.zeros((*mask.shape, 3), dtype=numpy.uint8)

    for class_id in range(NUM_CLASSES):
        colored_mask[mask == class_id] = CLASS_COLORS[class_id]

    colored_mask[mask == IGNORE_INDEX] = CLASS_COLORS[NUM_CLASSES]

    return colored_mask


def predict(model: torch.nn.Module, image: torch.Tensor) -> numpy.ndarray:

    image = image.unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        with torch.amp.autocast(device_type=DEVICE.type, dtype=torch.float16, enabled=(DEVICE.type == CUDA_DEVICE_TYPE)):
            logits = model(image)

    return torch.argmax(logits, dim=1).squeeze(0).cpu().numpy()


def main() -> None:

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    dataset = LoveDADataset(
        csv_file=pathlib.Path(SPLITS_DIR, VAL_SUBSET_FILENAME),
        data_root=DATA_ROOT,
        transform=ValTransform()
    )

    selected_indices = []

    for domain in DOMAIN_NAMES:
        domain_indices = dataset.samples.index[dataset.samples[DOMAIN_COLUMN] == domain].tolist()
        selected_indices.extend(domain_indices[:2])

    baseline_model = load_model(checkpoint_path=pathlib.Path(CHECKPOINT_DIR, BASELINE_DIR_NAME, BEST_MODEL_FILENAME))
    dice_model = load_model(checkpoint_path=pathlib.Path(CHECKPOINT_DIR, CE_DICE_DIR_NAME, BEST_MODEL_FILENAME))

    figure, axes = matplotlib.pyplot.subplots(
        nrows=len(selected_indices),
        ncols=4,
        figsize=(16, 4 * len(selected_indices))
    )

    for row_index, sample_index in enumerate(selected_indices):

        image, mask = dataset[sample_index]

        baseline_prediction = predict(model=baseline_model, image=image)
        dice_prediction = predict(model=dice_model, image=image)

        display_image = denormalize_image(image=image)
        display_mask = colorize_mask(mask=mask.numpy())
        display_baseline = colorize_mask(mask=baseline_prediction)
        display_dice = colorize_mask(mask=dice_prediction)

        domain = dataset.samples.iloc[sample_index][DOMAIN_COLUMN]
        image_name = dataset.samples.iloc[sample_index][IMAGE_PATH_COLUMN]

        axes[row_index, 0].imshow(display_image)
        axes[row_index, 1].imshow(display_mask)
        axes[row_index, 2].imshow(display_baseline)
        axes[row_index, 3].imshow(display_dice)

        axes[row_index, 0].set_ylabel(f"{domain}\n{image_name}", fontsize=9)

        for column_index in range(4):
            axes[row_index, column_index].set_xticks([])
            axes[row_index, column_index].set_yticks([])

    titles = ["RGB Image", "Ground Truth", BASELINE_EXPERIMENT, "CE + Dice"]

    for column_index, title in enumerate(titles):
        axes[0, column_index].set_title(title, fontsize=12)

    figure.suptitle("LoveDA Semantic Segmentation Comparison", fontsize=16)
    figure.tight_layout()

    output_path = pathlib.Path(FIGURES_DIR, PREDICTION_COMPARISON_FILENAME)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    matplotlib.pyplot.close(figure)

    print(f"Visualization saved to: {output_path}")


if __name__ == "__main__":
    main()
