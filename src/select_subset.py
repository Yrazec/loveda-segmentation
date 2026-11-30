import pathlib

import numpy
import pandas
from PIL import Image

from constants import (
    CLASS_NAMES_BY_MASK_ID,
    DATA_ROOT,
    DOMAIN_COLUMN,
    IMAGES_DIR_NAME,
    IMAGE_PATH_COLUMN,
    MASKS_DIR_NAME,
    MASK_PATH_COLUMN,
    PNG_PATTERN,
    RURAL_DOMAIN,
    SEED,
    SPLITS_DIR,
    SPLIT_COLUMN,
    SPLIT_NAMES,
    SUBSET_CLASS_STATISTICS_FILENAME,
    SUBSET_FILENAMES,
    TRAIN_IMAGES_PER_DOMAIN,
    TRAIN_SPLIT,
    URBAN_DOMAIN,
    VAL_IMAGES_PER_DOMAIN,
    VAL_SPLIT
)

OUTPUT_DIR = SPLITS_DIR

SPLIT_SIZES = {
    TRAIN_SPLIT: {
        URBAN_DOMAIN: TRAIN_IMAGES_PER_DOMAIN,
        RURAL_DOMAIN: TRAIN_IMAGES_PER_DOMAIN
    },
    VAL_SPLIT: {
        URBAN_DOMAIN: VAL_IMAGES_PER_DOMAIN,
        RURAL_DOMAIN: VAL_IMAGES_PER_DOMAIN
    }
}


def select_images(rng: numpy.random._generator.Generator, split: str, domain: str, sample_size: int, pattern: str = PNG_PATTERN) -> list:

    base_dir = pathlib.Path(DATA_ROOT, split, domain)

    image_map = {p.stem: p for p in sorted(pathlib.Path(base_dir, IMAGES_DIR_NAME).glob(pattern))}
    mask_map = {p.stem: p for p in sorted(pathlib.Path(base_dir, MASKS_DIR_NAME).glob(pattern))}

    if set(image_map) != set(mask_map):
        raise ValueError(f"Image-mask mismatch in {split}/{domain}")
    filenames = sorted(image_map.keys())

    if sample_size > len(filenames):
        raise ValueError(f"Requested {sample_size} images, but only {len(filenames)} available.")
    selected_indices = rng.choice(len(filenames), size=sample_size, replace=False)

    selected_names = sorted(filenames[i] for i in selected_indices)

    records = []

    for name in selected_names:
        records.append({
            SPLIT_COLUMN: split,
            DOMAIN_COLUMN: domain,
            IMAGE_PATH_COLUMN: image_map[name].relative_to(DATA_ROOT).as_posix(),
            MASK_PATH_COLUMN: mask_map[name].relative_to(DATA_ROOT).as_posix()
        })

    return records


def calculate_class_statistics(records: list) -> pandas.DataFrame:

    statistics = []

    for split in SPLIT_NAMES:

        for domain in (URBAN_DOMAIN, RURAL_DOMAIN):

            group = [
                record for record in records
                if record[SPLIT_COLUMN] == split
                and record[DOMAIN_COLUMN] == domain
            ]

            pixel_counts = numpy.zeros(8, dtype=numpy.int64)
            image_presence = numpy.zeros(8, dtype=numpy.int64)

            for record in group:

                mask_path = pathlib.Path(DATA_ROOT, record[MASK_PATH_COLUMN])

                with Image.open(mask_path) as mask_file:
                    mask = numpy.array(mask_file)

                if mask.ndim != 2:
                    raise ValueError(f"Invalid mask: {mask_path}")
                values, counts = numpy.unique(mask, return_counts=True)
                for value, count in zip(values, counts):

                    if value not in range(8):
                        raise ValueError(f"Unexpected class ID {value}")
                    pixel_counts[value] += count
                    image_presence[value] += 1

            total_pixels = pixel_counts.sum()

            for class_id, class_name in CLASS_NAMES_BY_MASK_ID.items():

                percentage = 100 * pixel_counts[class_id] / total_pixels if total_pixels > 0 else 0

                statistics.append({
                    SPLIT_COLUMN: split,
                    DOMAIN_COLUMN: domain,
                    "class_id": class_id,
                    "class_name": class_name,
                    "pixel_count": int(pixel_counts[class_id]),
                    "pixel_percentage": percentage,
                    "images_containing_class": int(image_presence[class_id]),
                    "total_images": len(group)
                })

    return pandas.DataFrame(statistics)


def main() -> None:

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = numpy.random.default_rng(SEED)

    all_records = []

    for split, domains in SPLIT_SIZES.items():

        split_records = []

        for domain, sample_size in domains.items():
            records = select_images(rng=rng, split=split, domain=domain, sample_size=sample_size)
            split_records.extend(records)
            print(f"{split}/{domain}: {len(records)} images selected")

        output_path = pathlib.Path(OUTPUT_DIR, SUBSET_FILENAMES[split])
        pandas.DataFrame(split_records).to_csv(output_path, index=False)
        all_records.extend(split_records)
        print(f"Saved: {output_path}")

    statistics = calculate_class_statistics(records=all_records)

    statistics_path = pathlib.Path(OUTPUT_DIR, SUBSET_CLASS_STATISTICS_FILENAME)

    statistics.to_csv(statistics_path, index=False)

    print("\nCLASS DISTRIBUTION")
    print(statistics.to_string(index=False))

    print("\nSUMMARY")

    print(f"Seed: {SEED}")
    print(f"Total training images: {SPLIT_SIZES[TRAIN_SPLIT][URBAN_DOMAIN] + SPLIT_SIZES[TRAIN_SPLIT][RURAL_DOMAIN]}")
    print(f"Total validation images: {SPLIT_SIZES[VAL_SPLIT][URBAN_DOMAIN] + SPLIT_SIZES[VAL_SPLIT][RURAL_DOMAIN]}")

    print("\nSelected subsets saved successfully.")


if __name__ == "__main__":
    main()
