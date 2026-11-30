import collections
import pathlib

import numpy
import pandas
import torch
from PIL import Image
from torch.utils.data import Dataset

from constants import (
    CLASS_MAPPING,
    IGNORE_INDEX,
    IMAGE_MODE,
    IMAGE_PATH_COLUMN,
    MASK_PATH_COLUMN
)


class LoveDADataset(Dataset):

    def __init__(
        self,
        csv_file: str | pathlib.Path,
        data_root: str | pathlib.Path,
        transform: collections.abc.Callable | None = None
    ) -> None:

        self.data_root = pathlib.Path(data_root)
        self.samples = pandas.read_csv(csv_file)
        self.transform = transform

        required_columns = {IMAGE_PATH_COLUMN, MASK_PATH_COLUMN}
        if not required_columns.issubset(self.samples.columns):
            raise ValueError(f"CSV must contain columns: {required_columns}")

        self.samples = self.samples.reset_index(drop=True)

        for _, row in self.samples.iterrows():

            image_path = pathlib.Path(self.data_root, row[IMAGE_PATH_COLUMN])
            mask_path = pathlib.Path(self.data_root, row[MASK_PATH_COLUMN])

            if not image_path.is_file():
                raise FileNotFoundError(image_path)

            if not mask_path.is_file():
                raise FileNotFoundError(mask_path)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple:

        row = self.samples.iloc[index]

        image_path = pathlib.Path(self.data_root, row[IMAGE_PATH_COLUMN])
        mask_path = pathlib.Path(self.data_root, row[MASK_PATH_COLUMN])

        image = Image.open(image_path).convert(IMAGE_MODE)
        mask = numpy.asarray(Image.open(mask_path), dtype=numpy.uint8)

        mapped_mask = numpy.full(mask.shape, IGNORE_INDEX, dtype=numpy.uint8)

        for original_id, model_id in CLASS_MAPPING.items():
            mapped_mask[mask == original_id] = model_id

        mapped_mask = Image.fromarray(mapped_mask)

        if self.transform is not None:
            return self.transform(image, mapped_mask)
        image = torch.from_numpy(numpy.asarray(image, dtype=numpy.float32) / 255.0).permute(2, 0, 1).float()

        mapped_mask = torch.from_numpy(numpy.asarray(mapped_mask, dtype=numpy.int64).copy())

        return image, mapped_mask
