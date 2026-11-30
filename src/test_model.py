import torch

import models.deeplabv3plus
from constants import CROP_SIZE, CUDA_DEVICE_TYPE, DEVICE, IMAGENET, NUM_CLASSES


def main() -> None:

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available!")

    print(f"GPU: {torch.cuda.get_device_name(0)}")

    model = models.deeplabv3plus.build_model(encoder_weights=IMAGENET)
    model = model.to(DEVICE)
    model.eval()

    x = torch.randn(1, 3, CROP_SIZE, CROP_SIZE, device=DEVICE)

    with torch.inference_mode():
        with torch.autocast(device_type=CUDA_DEVICE_TYPE, dtype=torch.float16):
            output = model(x)

    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Output dtype: {output.dtype}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")

    assert output.shape == (1, NUM_CLASSES, CROP_SIZE, CROP_SIZE)
    print("Model test passed!")


if __name__ == "__main__":
    main()
