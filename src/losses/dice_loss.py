import torch
import torch.nn
import torch.nn.functional

from constants import IGNORE_INDEX, NUM_CLASSES


class DiceLoss(torch.nn.Module):

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_index: int = IGNORE_INDEX, smooth: float = 1.0) -> None:

        super().__init__()

        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor | float:

        probabilities = torch.nn.functional.softmax(logits, dim=1)

        valid_mask = targets != self.ignore_index

        safe_targets = targets.clone()
        safe_targets[~valid_mask] = 0

        one_hot = torch.nn.functional.one_hot(safe_targets, num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        valid_mask = valid_mask.unsqueeze(1)

        probabilities = probabilities * valid_mask
        one_hot = one_hot * valid_mask

        intersection = (probabilities * one_hot).sum(dim=(0, 2, 3))
        denominator = probabilities.sum(dim=(0, 2, 3)) + one_hot.sum(dim=(0, 2, 3))

        dice = (2.0 * intersection + self.smooth) / (denominator + self.smooth)

        return 1.0 - dice.mean()
