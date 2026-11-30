import random

import numpy
import torch
from PIL import Image
from torchvision.transforms import functional

from constants import CROP_SIZE, IMAGE_MEAN, IMAGE_STD


class TrainTransform:

    def __init__(self, crop_size: int = CROP_SIZE) -> None:
        self.crop_size = crop_size

    def __call__(self, image: Image.Image, mask: Image.Image) -> tuple:

        image = functional.to_tensor(image)
        mask = torch.as_tensor(numpy.array(mask, dtype=numpy.int64).copy())

        i = torch.randint(0, image.shape[1] - self.crop_size + 1, (1,)).item()
        j = torch.randint(0, image.shape[2] - self.crop_size + 1, (1,)).item()
        h = self.crop_size
        w = self.crop_size

        image = functional.crop(image, i, j, h, w)
        mask = functional.crop(mask.unsqueeze(0), i, j, h, w).squeeze(0)

        if random.random() < 0.5:
            image = functional.hflip(image)
            mask = functional.hflip(mask)

        image = functional.normalize(image, IMAGE_MEAN, IMAGE_STD)

        return image, mask


class ValTransform:

    def __call__(self, image: Image.Image, mask: Image.Image) -> tuple:

        image = functional.to_tensor(image)
        mask = torch.as_tensor(numpy.array(mask, dtype=numpy.int64).copy())

        image = functional.normalize(image, IMAGE_MEAN, IMAGE_STD)

        return image, mask
