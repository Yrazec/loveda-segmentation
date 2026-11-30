import torch
import torch.nn

from constants import DICE_WEIGHT, IGNORE_INDEX, NUM_CLASSES
from losses.dice_loss import DiceLoss

CrossEntropyLoss = torch.nn.CrossEntropyLoss


class CombinedLoss(torch.nn.Module):

    def __init__(
        self,
        num_classes: int = NUM_CLASSES,
        ignore_index: int = IGNORE_INDEX,
        dice_weight: float = DICE_WEIGHT
    ) -> None:

        super().__init__()
        self.ce = torch.nn.CrossEntropyLoss(ignore_index=ignore_index)
        self.dice = DiceLoss(num_classes=num_classes, ignore_index=ignore_index)
        self.dice_weight = dice_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        ce_loss = self.ce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return ce_loss + self.dice_weight * dice_loss
