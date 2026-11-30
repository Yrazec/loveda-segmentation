import torch

from constants import IGNORE_INDEX, IOU_PER_CLASS_COLUMN, MIOU_SEGMENTATION, NUM_CLASSES
from metrics import SegmentationMetrics

metrics = SegmentationMetrics(num_classes=NUM_CLASSES)

targets = torch.tensor([[
    [0, 0, 1, 1],
    [0, 1, 1, 0]
]])

logits = torch.zeros(1, NUM_CLASSES, 2, 4)
logits.scatter_(1, targets.unsqueeze(1), 10.0)

targets[:, 0, 0] = IGNORE_INDEX

metrics.update(logits, targets)
results = metrics.compute()

iou = results[IOU_PER_CLASS_COLUMN]
print(f"IoU per class: {iou}")
miou = results[MIOU_SEGMENTATION]
print(f"mIoU: {miou}")

assert abs(results[IOU_PER_CLASS_COLUMN][0] - 1.0) < 1e-6
assert abs(results[IOU_PER_CLASS_COLUMN][1] - 1.0) < 1e-6
assert abs(results[MIOU_SEGMENTATION] - 1.0) < 1e-6
print("Metrics test passed!")
