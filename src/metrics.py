import torch

from constants import IGNORE_INDEX, IOU_PER_CLASS_COLUMN, MIOU_SEGMENTATION, NUM_CLASSES


class SegmentationMetrics:

    def __init__(self, num_classes: int = NUM_CLASSES, ignore_index: int = IGNORE_INDEX) -> None:
        self.num_classes = num_classes
        self.ignore_index = ignore_index
        self.confusion_matrix = torch.zeros(num_classes, num_classes, dtype=torch.int64)

    @torch.no_grad()
    def update(self, logits: torch.Tensor, targets: torch.Tensor) -> None:

        predictions = torch.argmax(logits, dim=1)

        predictions = predictions.detach().cpu().reshape(-1)
        targets = targets.detach().cpu().reshape(-1)

        valid = targets != self.ignore_index
        predictions = predictions[valid]
        targets = targets[valid]

        indices = targets * self.num_classes + predictions

        self.confusion_matrix += torch.bincount(indices, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes)

    def compute(self) -> dict:

        matrix = self.confusion_matrix.float()

        intersection = torch.diag(matrix)
        union = matrix.sum(dim=0) + matrix.sum(dim=1) - intersection

        iou = intersection / union.clamp(min=1)

        present = union > 0
        miou = iou[present].mean().item()

        return {IOU_PER_CLASS_COLUMN: iou.tolist(), MIOU_SEGMENTATION: miou}

    def reset(self) -> None:
        self.confusion_matrix.zero_()
