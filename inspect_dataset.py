import collections
import pathlib

import matplotlib.pyplot
import numpy
from PIL import Image

from src.constants import (
    DATASET_SAMPLES_FILENAME,
    DATA_ROOT,
    DOMAIN_NAMES,
    FIGURES_DIR,
    IMAGES_DIR_NAME,
    IMAGE_MODE,
    MASKS_DIR_NAME,
    PNG_PATTERN,
    SPLIT_NAMES
)

OUTPUT_DIR = FIGURES_DIR

SEPARATOR_LENGTH = 65

NUM_VISUALIZATIONS = 4


def get_files(directory: pathlib.Path, pattern: str = PNG_PATTERN) -> list:
    return sorted(directory.glob(pattern))


def inspect_split(split: str, domain: str) -> tuple:

    base = pathlib.Path(DATA_ROOT, split, domain)

    images = get_files(directory=pathlib.Path(base, IMAGES_DIR_NAME))

    mask_dir = pathlib.Path(base, MASKS_DIR_NAME)
    masks = get_files(directory=mask_dir) if mask_dir.exists() else []

    image_map = {p.stem: p for p in images}
    mask_map = {p.stem: p for p in masks}

    missing_masks = sorted(set(image_map) - set(mask_map))
    orphan_masks = sorted(set(mask_map) - set(image_map))

    print(f"\n{'=' * SEPARATOR_LENGTH}")
    print(f"{split} / {domain}")
    print("=" * SEPARATOR_LENGTH)

    print(f"Images: {len(images)}")
    print(f"Masks:  {len(masks)}")

    if masks:
        print(f"Images without masks: {len(missing_masks)}")
        print(f"Masks without images: {len(orphan_masks)}")

    return image_map, mask_map, missing_masks, orphan_masks


def analyze_pair(image_path: pathlib.Path, mask_path: pathlib.Path) -> tuple:

    with Image.open(image_path) as img:
        image = numpy.array(img.convert(IMAGE_MODE))

    with Image.open(mask_path) as mask_file:
        mask = numpy.array(mask_file)

    print(f"\nImage: {image_path.name}")
    print(f"\tImage shape: {image.shape}")
    print(f"\tImage dtype: {image.dtype}")
    print(f"\tImage mode: {IMAGE_MODE}")

    print(f"\tMask shape: {mask.shape}")
    print(f"\tMask dtype: {mask.dtype}")

    if mask.ndim != 2:
        print("\tWARNING: Mask is not a single-channel image!")

    if image.shape[:2] != mask.shape[:2]:
        print("\tERROR: Image and mask dimensions do not match!")

    values, counts = numpy.unique(mask, return_counts=True)
    print("\tMask pixel values:")
    for value, count in zip(values, counts):
        print(f"\t\tID {value}: {count:,} pixels ({100 * count / mask.size:.2f}%)")

    return image, mask


def collect_mask_statistics(split: str, domain: str, mask_map: dict) -> collections.Counter:

    total_pixels = collections.Counter()

    for mask_path in mask_map.values():

        with Image.open(mask_path) as mask_file:
            mask = numpy.array(mask_file)

        if mask.ndim != 2:
            print(f"WARNING: Invalid mask: {mask_path}")
            continue

        values, counts = numpy.unique(mask, return_counts=True)
        for value, count in zip(values, counts):
            total_pixels[int(value)] += int(count)

    print(f"\nPixel statistics: {split}/{domain}")

    for class_id, count in sorted(total_pixels.items()):
        print(f"\nID {class_id}: {count:,} pixels")

    return total_pixels


def visualize_samples(samples: list) -> None:

    if not samples:
        print("No samples available for visualization.")
        return

    _, axes = matplotlib.pyplot.subplots(
        len(samples),
        2,
        figsize=(12, 5 * len(samples)),
        squeeze=False
    )

    for row, (image_path, mask_path) in enumerate(samples):

        image, mask = analyze_pair(image_path=image_path, mask_path=mask_path)

        axes[row, 0].imshow(image)
        axes[row, 0].set_title(f"{IMAGE_MODE}: {image_path.name}")

        axes[row, 1].imshow(mask, cmap="tab10", interpolation="nearest")
        axes[row, 1].set_title("Ground Truth Mask")

        axes[row, 0].axis("off")
        axes[row, 1].axis("off")

    matplotlib.pyplot.tight_layout()

    output_path = pathlib.Path(OUTPUT_DIR, DATASET_SAMPLES_FILENAME)
    matplotlib.pyplot.savefig(output_path, dpi=150, bbox_inches="tight")
    matplotlib.pyplot.close()

    print(f"\nVisualization saved to: {output_path}")


def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("LoveDA Dataset Inspection")
    print(f"Dataset root: {DATA_ROOT}")

    if not DATA_ROOT.exists():
        raise FileNotFoundError(DATA_ROOT)

    all_samples = []

    for split in SPLIT_NAMES:

        for domain in DOMAIN_NAMES:

            image_map, mask_map, missing, orphan = inspect_split(split=split, domain=domain)

            if split == "Test":
                continue
            if missing or orphan:
                print("WARNING: Image-mask pairing requires investigation.")

            collect_mask_statistics(split=split, domain=domain, mask_map=mask_map)

            for stem in sorted(set(image_map) & set(mask_map))[:2]:
                all_samples.append((image_map[stem], mask_map[stem]))

    print("\n" + "=" * SEPARATOR_LENGTH)
    print("GENERATING VISUALIZATIONS")
    print("=" * SEPARATOR_LENGTH)

    visualize_samples(samples=all_samples[:NUM_VISUALIZATIONS])

    print("\nDataset inspection completed.")


if __name__ == "__main__":
    main()
