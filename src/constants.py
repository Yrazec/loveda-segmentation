import pathlib

import numpy
import torch

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[1]
CUDA_DEVICE_TYPE = "cuda"
CPU_DEVICE_TYPE = "cpu"
DEVICE = torch.device(CUDA_DEVICE_TYPE if torch.cuda.is_available() else CPU_DEVICE_TYPE)

DATA_ROOT = pathlib.Path(PROJECT_ROOT, "data", "raw", "LoveDA")
SPLITS_DIR = pathlib.Path(PROJECT_ROOT, "data", "splits")
CHECKPOINT_DIR = pathlib.Path(PROJECT_ROOT, "checkpoints")
REPORT_DIR = pathlib.Path(PROJECT_ROOT, "reports")
FIGURES_DIR = pathlib.Path(REPORT_DIR, "figures")

MIOU_SEGMENTATION = "miou"

IMAGENET = "imagenet"

TRAIN_SPLIT = "Train"
VAL_SPLIT = "Val"
URBAN_DOMAIN = "Urban"
RURAL_DOMAIN = "Rural"

SPLIT_NAMES = (TRAIN_SPLIT, VAL_SPLIT)
DOMAIN_NAMES = (URBAN_DOMAIN, RURAL_DOMAIN)

TRAIN_SUBSET_FILENAME = "train_subset.csv"
VAL_SUBSET_FILENAME = "val_subset.csv"
SUBSET_FILENAMES = {
    TRAIN_SPLIT: TRAIN_SUBSET_FILENAME,
    VAL_SPLIT: VAL_SUBSET_FILENAME
}
SUBSET_CLASS_STATISTICS_FILENAME = "subset_class_statistics.csv"
BASELINE_HISTORY_FILENAME = "baseline_history.csv"
CE_DICE_HISTORY_FILENAME = "ce_dice_history.csv"
DOMAIN_COMPARISON_FILENAME = "domain_comparison.csv"
BEST_MODEL_FILENAME = "best_model.pth"
DATASET_SAMPLES_FILENAME = "dataset_samples.png"
CLASS_IOU_COMPARISON_FILENAME = "class_iou_comparison.png"
DOMAIN_MIOU_COMPARISON_FILENAME = "domain_miou_comparison.png"
PREDICTION_COMPARISON_FILENAME = "prediction_comparison.png"

IMAGES_DIR_NAME = "images_png"
MASKS_DIR_NAME = "masks_png"
CE_DICE_DIR_NAME = "ce_dice"
BASELINE_DIR_NAME = "baseline"
PNG_PATTERN = "*.png"

DOMAIN_COLUMN = "domain"
EPOCH_COLUMN = "epoch"
IMAGE_PATH_COLUMN = "image_path"
IOU_PER_CLASS_COLUMN = "iou_per_class"
MASK_PATH_COLUMN = "mask_path"
MODEL_COLUMN = "model"
SPLIT_COLUMN = "split"
VAL_LOSS_COLUMN = "val_loss"

NUM_CLASSES = 7
IGNORE_INDEX = 255
IMAGE_SIZE = 1024
CROP_SIZE = 512
TRAIN_BATCH_SIZE = 2
VAL_BATCH_SIZE = 1

TRAIN_IMAGES_PER_DOMAIN = 100
VAL_IMAGES_PER_DOMAIN = 40

SEED = 42
EPOCHS = 20
LEARNING_RATE = 1e-4
WEIGHT_DECAY = 1e-4
DICE_WEIGHT = 1.0

IMAGE_MODE = "RGB"
IMAGE_MEAN = (0.485, 0.456, 0.406)
IMAGE_STD = (0.229, 0.224, 0.225)

CLASS_NAMES = (
    "Background",
    "Building",
    "Road",
    "Water",
    "Barren",
    "Forest",
    "Agriculture"
)

CLASS_MAPPING = {
    0: IGNORE_INDEX,
    1: 0,
    2: 1,
    3: 2,
    4: 3,
    5: 4,
    6: 5,
    7: 6
}

CLASS_NAMES_BY_MASK_ID = {
    0: "No-data",
    1: "Background",
    2: "Building",
    3: "Road",
    4: "Water",
    5: "Barren",
    6: "Forest",
    7: "Agriculture"
}

CLASS_COLORS = numpy.array(
    [
        [0, 0, 0],
        [255, 0, 0],
        [255, 255, 0],
        [0, 0, 255],
        [159, 129, 183],
        [0, 255, 0],
        [255, 195, 128],
        [128, 128, 128]
    ],
    dtype=numpy.uint8
)

BASELINE_EXPERIMENT = "Baseline"
CE_DICE_EXPERIMENT = "CE_Dice"
