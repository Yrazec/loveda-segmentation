import torch

import losses.segmentation_loss
from constants import CROP_SIZE, DEVICE, IGNORE_INDEX, NUM_CLASSES


def main() -> None:

    logits = torch.randn(2, NUM_CLASSES, CROP_SIZE, CROP_SIZE, device=DEVICE)
    targets = torch.randint(0, NUM_CLASSES, (2, CROP_SIZE, CROP_SIZE), device=DEVICE)

    targets[:, :10, :10] = IGNORE_INDEX

    criterion = losses.segmentation_loss.CrossEntropyLoss(ignore_index=IGNORE_INDEX).to(DEVICE)

    loss = criterion(logits, targets)

    print(f"Device: {DEVICE}")
    print(f"Loss: {loss.item()}")

    assert torch.isfinite(loss)
    assert loss.item() > 0
    print("Loss test passed!")


if __name__ == "__main__":
    main()
