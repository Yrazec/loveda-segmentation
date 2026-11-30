import torch

from constants import CROP_SIZE, DEVICE, DICE_WEIGHT, IGNORE_INDEX, NUM_CLASSES
from losses.segmentation_loss import CombinedLoss


def main() -> None:

    logits = torch.randn(2, NUM_CLASSES, CROP_SIZE, CROP_SIZE, device=DEVICE, requires_grad=True)

    targets = torch.randint(0, NUM_CLASSES, (2, CROP_SIZE, CROP_SIZE), device=DEVICE)

    targets[:, :10, :10] = IGNORE_INDEX

    criterion = CombinedLoss(
        num_classes=NUM_CLASSES,
        ignore_index=IGNORE_INDEX,
        dice_weight=DICE_WEIGHT
    ).to(DEVICE)

    loss = criterion(logits, targets)

    print(f"Device: {DEVICE}")
    print(f"Combined Loss: {loss.item()}")

    assert torch.isfinite(loss)
    assert loss.item() > 0
    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    print("Combined Loss test passed!")


if __name__ == "__main__":
    main()
