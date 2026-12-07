# LoveDA Semantic Segmentation

## Table of Contents

- [Overview](#overview)
- [Project Status](#project-status)
- [Data Analysis](#data-analysis)
- [Environment Configuration](#environment-configuration)
  - [Project Structure](#project-structure)
  - [Hardware](#hardware)
  - [Quick Start](#quick-start)
- [Preparing the LoveDA Dataset](#preparing-the-loveda-dataset)
- [Dataset Verification](#dataset-verification)
- [Selection of Experimental Subsets](#selection-of-experimental-subsets)
- [Adding Transformations and a DataLoader](#adding-transformations-and-a-dataloader)
- [DeepLabV3+ ResNet50 + Cross Entropy + Dice Loss](#deeplabv3-resnet50--cross-entropy--dice-loss)
  - [Baseline Training](#baseline-training-20-epochs)
  - [CE + Dice Training](#ce--dice-training)
  - [Experiment Comparison](#experiment-comparison)
  - [Urban/Rural Evaluation](#urbanrural-evaluation)
- [Limitations and Reproducibility](#limitations-and-reproducibility)
- [Conclusion](#conclusion)
- [Reproducible Execution Sequence](#reproducible-execution-sequence)
- [Data License and Citation](#data-license-and-citation)
- [Q&A](#qa)
  - [Architecture Selection](#1-architecture-selection)
  - [Choice of Loss Function](#2-choice-of-loss-function)
  - [Dice Loss Implementation](#3-dice-loss-implementation)
  - [Training Stability](#4-training-stability)
  - [Class Distribution and Results](#5-class-distribution-and-results)
  - [How mIoU Is Calculated](#6-how-miou-is-calculated)
  - [Verifying the Improvement](#7-verifying-the-improvement)
  - [Training Time](#8-training-time)

## Overview

Abstract available: 

```
/abstract/Semantic Segmentation of Remote Sensing Images Using DeepLabV3+ - A Comparative Study of Cross-Entropy and Dice Loss.pdf
```

This project analyzes the LoveDA land-cover dataset and implements a PyTorch-based semantic-segmentation pipeline using DeepLabV3+ with a ResNet-50 encoder. It covers dataset inspection, deterministic subset selection, image preprocessing, model training, metric calculation, domain evaluation, and prediction visualization.

> **Scope of reported metrics:** All training and validation results in this README use the selected subset of 200 training images and 80 validation images. These metrics do **not** describe the full LoveDA dataset.

## Project Status

The project setup, dataset pipeline, baseline experiment, and CE + Dice experiment are implemented and have been run. Saved checkpoints, training histories, domain-comparison results, and generated visualizations are available in the `checkpoints/` and `reports/` directories.

The reported results use a selected subset of 200 training images and 80 validation images. They are experimental findings for this subset rather than a full-dataset LoveDA benchmark.

> **Historical example:** Captured command output, package versions, hardware details, test results, and training values below document the recorded project run. They may differ if dependencies, CUDA versions, hardware, source data, or execution settings change.
>
> **Measured experiment:** Dataset inventory, subset statistics, baseline training, CE + Dice training, and domain evaluation.
>
> **Illustrative check:** CUDA/GPU verification, package snapshots, dataset-pipeline tests, model tests, loss tests, and metric tests.

## Data Analysis

LoveDA (_Land-cover Dataset for Domain Adaptive Semantic Segmentation_) is a public dataset of remote sensing imagery designed for semantic segmentation. 
It contains images depicting urban and rural areas, along with their corresponding land-cover masks. 

(_The number of images is an estimate, as I do not keep track of the exact count while working on the project - some may have been moved during analysis, and others might have been deleted by accident, though never intentionally_)

| Parameter                | Value                            |
|--------------------------|----------------------------------|
| Number of images         | ~5987                            |
| Resolution               | 1024 x 1024                      |
| Spatial resolution (GSD) | 0.3 m/pixel                      |
| Number of channels       | 3 (RGB)                          |
| Image format             | PNG                              |
| Mask format              | PNG                              |
| Number of classes        | 7                                |
| Area                     | Nanjing, Changzhou, Wuhan, China |
| Source                   | Google Earth                     |
| Task                     | Semantic Segmentation            |

The images are high-resolution optical images. Each RGB pixel has three values: Red, Green, and Blue.

| Dataset | Number of images | Usage                             |
|---------|------------------|-----------------------------------|
| Train   | ~2522            | Model training                    |
| Val     | ~1669            | Validation and model selection    |
| Test    | ~1796            | Testing, when masks are available |

Each dataset is further divided into two subsets: 

- Urban data represents urban areas, built-up areas, infrastructure, and roads.
- Rural data represents rural areas, farmland, forests, and other natural landscapes.

| Dataset | Urban | Rural |
|---------|-------|-------|
| Train   | ~1156 | ~1366 | 
| Val     | ~677  | ~992  |
| Test    | ~820  | ~976  |

Each pixel in an image has an assigned label that specifies the type of land cover - 7 semantic classes:

0. No-data - Pixels without a label - ignored during training and evaluation.
1. Background - Remaining background.
2. Building - Buildings and structures.
3. Road - Roads and road infrastructure.
4. Water - Rivers, lakes, and reservoirs.
5. Barren - Areas without vegetation.
6. Forest - Forests.
7. Agriculture - Cultivated fields and agricultural land.

The names above describe the classes. The actual identifier values contained within the masks are:

| Color     | Class       | ID mask | Model ID |
|-----------|-------------|---------|----------|
| -         | No-data     | 0       | 255      |
| White     | Background  | 1       | 0        |
| Red       | Building    | 2       | 1        |
| Heavy Red | Road        | 3       | 2        |
| Blue      | Water       | 4       | 3        |
| Gray      | Barren      | 5       | 4        |
| Green     | Forest      | 6       | 5        |
| Yellow    | Agriculture | 7       | 6        |

The model gets two matrices:

RGB input image

$$
X \in \mathbb{R}^{1024 \times 1024 \times 3}
$$

_Three channels: R, G, B. Each channel value is a number from 0 to 255._

Reference mask

$$
Y \in \{0, 1, 2, 3, 4, 5, 6, 7\}^{1024 \times 1024}
$$

_One integer value per pixel, representing the land cover class._

Output of our model

$$
P \in \mathbb{R}^{7 \times H \times W}
$$

_Seven result maps – one for each class. Selecting the highest probability yields the predicted class for each pixel._

The dataset consists of RGB raster images and raster label masks.

## Environment Configuration

### Project Structure

```text
loveda-segmentation/
|-- check_gpu.py
|-- inspect_dataset.py
|-- requirements.txt
|-- data/
|   |-- raw/LoveDA/
|   `-- splits/
|-- src/
|   |-- datasets/
|   |-- losses/
|   |-- models/
|   `-- *.py
|-- checkpoints/
|   |-- baseline/
|   `-- ce_dice/
`-- reports/
    |-- *.csv
    `-- figures/
```

### Expected Outputs

| Output                                       | Generated by                   | Purpose                                      |
|----------------------------------------------|--------------------------------|----------------------------------------------|
| `data/splits/train_subset.csv`               | `src/select_subset.py`         | Training image and mask paths                |
| `data/splits/val_subset.csv`                 | `src/select_subset.py`         | Validation image and mask paths              |
| `data/splits/subset_class_statistics.csv`    | `src/select_subset.py`         | Pixel and class-distribution statistics      |
| `checkpoints/baseline/best_model.pth`        | `src/train.py`                 | Best cross-entropy baseline checkpoint       |
| `reports/baseline_history.csv`               | `src/train.py`                 | Epoch-by-epoch baseline losses and mIoU      |
| `checkpoints/ce_dice/best_model.pth`         | `src/train_dice.py`            | Best CE + Dice checkpoint                    |
| `reports/ce_dice_history.csv`                | `src/train_dice.py`            | Epoch-by-epoch CE + Dice losses and mIoU     |
| `reports/domain_comparison.csv`              | `src/evaluate_domains.py`      | Urban and Rural metrics for both checkpoints |
| `reports/figures/dataset_samples.png`        | `inspect_dataset.py`           | Representative RGB images and masks          |
| `reports/figures/class_iou_comparison.png`   | `src/plot_results.py`          | Per-class IoU comparison                     |
| `reports/figures/domain_miou_comparison.png` | `src/plot_results.py`          | Urban/Rural mIoU comparison                  |
| `reports/figures/prediction_comparison.png`  | `src/visualize_predictions.py` | Ground truth and prediction comparison       |

### Project Directory and Base Libraries

1. Create a project directory.

```commandline
mkdir loveda-segmentation
```

2. Update the base libraries. 

```commandline
python -m pip install --upgrade pip
python -m pip install --upgrade wheel
python -m pip install --upgrade setuptools
```

### Hardware

3. Validate the local hardware.

| Component    | Model                                        |
|--------------|----------------------------------------------|
| CPU          | Intel Core i9-14900K (Raptor Lake Refreshed) |
| CPU Graphics | Intel UHD Graphics 770                       |
| GPU          | NVIDIA GeForce RTX 4060 (8 GB GDDR6)         |
| RAM          | Kingston Fury 4x 16 GB DDR5                  |

### CUDA Installation

4. Check the CUDA version.

```commandline
nvidia-smi
```

**Historical example - Illustrative environment check:**

```
... CUDA UMD Version: 13.5 ...
```

5. Install PyTorch.

```commandline
pip3 install torch torchvision --index-url https://download.pytorch.org/whl/cu134
```

6. The `check_gpu.py` utility validates the PyTorch, CUDA, and GPU environment. Execute the following command after installation:

```powershell
python check_gpu.py
```

**Historical example - Illustrative GPU setup check:**

```
+-----------------+--------------------------+
| Check           | Result                   |
+-----------------+--------------------------+
| PyTorch         | 2.15.0+cu134             |
| Torchvision     | 0.29.2+cu134             |
| CUDA runtime    | 13.4                     |
| CUDA available  | True                     |
| GPU             | NVIDIA GeForce RTX 4060  |
| GPU computation | success                  |
| Output shape    | torch.Size([4096, 4096]) |
+-----------------+--------------------------+
```

### Peripheral Libraries

7. Install the pinned dependencies listed in `requirements.txt`.

The updated file records the complete environment with exact package versions, including the CUDA 13.4 builds of PyTorch and Torchvision used for this project (`torch==2.15.0+cu134` and `torchvision==0.29.2+cu134`). Install a compatible PyTorch/CUDA build as shown above before installing the remaining requirements.

```powershell
python -m pip install -r requirements.txt
```

8. Validate the installed dependencies.

```commandline
python -m pip check
```

Expected, positive result:

```
No broken requirements found.
```

9. Refresh the pinned environment snapshot only when intentionally updating the dependencies.

```commandline
python -m pip freeze > requirements.txt
```

### Quick Start

After installing dependencies and extracting LoveDA into `data/raw/LoveDA`, run the project stages with these commands:

```powershell
python inspect_dataset.py
python src/select_subset.py
python src/train.py
python src/train_dice.py
python src/evaluate_domains.py
python src/plot_results.py
python src/visualize_predictions.py
```

This sequence inspects the source data, creates reproducible subsets, trains both models, evaluates the Urban and Rural domains, and generates the comparison reports and figures. Run the commands from the project root.

**Historical example - Illustrative package snapshot:**

```
albucore==0.0.24
albumentations==2.0.8
annotated-types==0.8.0
cloudpickle==3.1.2
colorama==0.4.6
contourpy==1.3.3
cycler==0.12.1
filelock==4.2.4
fonttools==4.68.0
fsspec==2026.9.0
Jinja2==3.1.6
joblib==1.6.0
kiwisolver==1.5.1
MarkupSafe==3.0.3
matplotlib==3.11.2
mpmath==1.3.0
narwhals==2.28.0
networkx==3.6.1
numpy==2.4.6
opencv-python==5.0.0.93
opencv-python-headless==5.0.0.93
packaging==26.3
pandas==3.1.1
pillow==13.0.0
pydantic==2.14.3
pydantic_core==2.50.4
pyparsing==3.3.3
python-dateutil==4.0.0
PyYAML==6.0.3
scikit-learn==1.9.1
scipy==1.17.1
simsimd==6.5.16
stringzilla==5.3.2
sympy==1.14.0
threadpoolctl==3.8.0
torch==2.15.0+cu134
torchvision==0.29.2+cu134
tqdm==4.70.1
typing-inspection==0.4.5
typing_extensions==4.16.0
tzdata==2026.6
```

## Preparing the LoveDA Dataset

### Dataset Preparation Checklist

1. Before starting DeepLabV3 training, verify that the RGB images are correctly matched to their masks.
2. Confirm that all original class identifiers are interpreted and mapped consistently.
3. Ensure that both Urban and Rural categories are represented appropriately.
4. Preserve a consistent train/validation split.
5. Make the selected subset reproducible by retaining the random seed and generated CSV files.

### Source Code

2. Clone the LoveDA source code from GitHub.

```commandline
git clone https://github.com/Junjue-Wang/LoveDA.git love-da
```

Note: The source code is used for project documentation, dataset descriptions, class information, and supplementary materials.

### Dataset Download

3. Download the dataset for current and future experiments from [LoveDA: A Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation](https://zenodo.org/records/5706578).

```
Test.zip  (3.1 GB)	 
Train.zip (4.0 GB)
Val.zip   (2.4 GB)
```

## Dataset Verification

### Verification Scope

1. Randomly select `200` training images and `80` validation images. The verification process should confirm:

- The number of images in each subset is correct.
- The number of masks matches the number of images.
- The image and mask filenames correspond to one another.
- The image resolution is `1024 x 1024`.
- The RGB images contain three channels.
- The masks contain only valid pixel identifiers.
- Sample images and their corresponding masks are visually consistent.

### Inspection Procedure

The `inspect_dataset.py` utility checks image-mask pairing and produces dataset statistics and sample visualizations. Execute it from the project root:

```powershell
python inspect_dataset.py
```

**Historical example - Measured dataset inventory:**

```
LoveDA Dataset Inspection
Dataset root: .\loveda-segmentation\data\raw\LoveDA

=================================================================
Train / Urban
=================================================================
Images: 1156
Masks:  1156
Images without masks: 0
Masks without images: 0

Pixel statistics: Train/Urban

ID 0: 58,395,411 pixels

ID 1: 559,004,254 pixels

ID 2: 244,601,897 pixels

ID 3: 107,065,867 pixels

ID 4: 43,055,087 pixels

ID 5: 87,288,280 pixels

ID 6: 91,339,922 pixels

ID 7: 21,403,138 pixels

=================================================================
Train / Rural
=================================================================
Images: 1366
Masks:  1366
Images without masks: 0
Masks without images: 0

Pixel statistics: Train/Rural

ID 0: 41,236,648 pixels

ID 1: 351,704,076 pixels

ID 2: 36,891,628 pixels

ID 3: 27,053,972 pixels

ID 4: 119,674,656 pixels

ID 5: 45,460,577 pixels

ID 6: 317,735,062 pixels

ID 7: 492,598,197 pixels

=================================================================
Val / Urban
=================================================================
Images: 677
Masks:  677
Images without masks: 0
Masks without images: 0

Pixel statistics: Val/Urban

ID 0: 27,531,051 pixels

ID 1: 177,131,635 pixels

ID 2: 85,167,955 pixels

ID 3: 52,956,965 pixels

ID 4: 80,594,412 pixels

ID 5: 37,172,547 pixels

ID 6: 74,195,464 pixels

ID 7: 175,135,923 pixels

=================================================================
Val / Rural
=================================================================
Images: 992
Masks:  992
Images without masks: 0
Masks without images: 0

Pixel statistics: Val/Rural

ID 0: 18,246,022 pixels

ID 1: 438,119,047 pixels

ID 2: 37,637,836 pixels

ID 3: 26,633,535 pixels

ID 4: 118,973,404 pixels

ID 5: 37,210,586 pixels

ID 6: 51,420,183 pixels

ID 7: 311,946,779 pixels

=================================================================
GENERATING VISUALIZATIONS
=================================================================

Image: 1366.png
        Image shape: (1024, 1024, 3)
        Image dtype: uint8
        Image mode: RGB
        Mask shape: (1024, 1024)
        Mask dtype: uint8
        Mask pixel values:
                ID 1: 454,360 pixels (43.33%)
                ID 2: 70,935 pixels (6.76%)
                ID 3: 145,675 pixels (13.89%)
                ID 5: 355,060 pixels (33.86%)
                ID 6: 22,546 pixels (2.15%)

Image: 1367.png
        Image shape: (1024, 1024, 3)
        Image dtype: uint8
        Image mode: RGB
        Mask shape: (1024, 1024)
        Mask dtype: uint8
        Mask pixel values:
                ID 1: 421,920 pixels (40.24%)
                ID 2: 408,860 pixels (38.99%)
                ID 3: 76,226 pixels (7.27%)
                ID 5: 141,570 pixels (13.50%)

Image: 0.png
        Image shape: (1024, 1024, 3)
        Image dtype: uint8
        Image mode: RGB
        Mask shape: (1024, 1024)
        Mask dtype: uint8
        Mask pixel values:
                ID 1: 142,441 pixels (13.58%)
                ID 2: 14,427 pixels (1.38%)
                ID 3: 19,208 pixels (1.83%)
                ID 4: 3.888 pixels (0.37%)
                ID 7: 868,612 pixels (82.84%)

Image: 1.png
        Image shape: (1024, 1024, 3)
        Image dtype: uint8
        Image mode: RGB
        Mask shape: (1024, 1024)
        Mask dtype: uint8
        Mask pixel values:
                ID 1: 226,400 pixels (21.59%)
                ID 2: 3.503 pixels (0.33%)
                ID 3: 2.485 pixels (0.24%)
                ID 4: 244,616 pixels (23.33%)
                ID 6: 43,126 pixels (4.11%)
                ID 7: 528,446 pixels (50.40%)

Visualization saved to: .\loveda-segmentation\reports\figures\dataset_samples.png

Dataset inspection completed.
```

![Dataset Samples](/reports/figures/dataset_samples.png)

### Dataset Inventory

Conclusions:

| Set   | Urban | Rural | Total                  |
|-------|-------|-------|------------------------|
| Train | 1156  | 1366  | 2522                   |
| Val   | 677   | 992   | 1669                   |
| Test  | 820   | 976   | 1796 (no public masks) |

In total, 4191 images have corresponding masks across the `Train` and `Val` sets.

**Key findings:**

- The number of images matches the number of masks.
- No images are missing their corresponding masks.
- No masks are orphaned.
- The images have a resolution of `1024 x 1024`.
- The RGB images contain three channels.
- The masks are single-channel images stored as `uint8`.

## Selection of Experimental Subsets

### Subset Configuration

Selected configuration:

| Parameter     | Value |
|---------------|-------| 
| Train / Urban | 100   |
| Train / Rural | 100   |
| Val / Urban   | 40    |
| Val / Rural   | 40    |
| Random seed   | 42    |
| Total         | 280   |

### Subset Selection Procedure

The `select_subset.py` script creates reproducible experimental subsets from the source dataset using seed 42. Execute it to generate the training and validation CSV files:

```powershell
python src/select_subset.py
```

**Historical example - Measured subset-selection results:**

```
Train/Urban: 100 images selected
Train/Rural: 100 images selected
Saved: .\loveda-segmentation\data\splits\train_subset.csv
Val/Urban: 40 images selected
Val/Rural: 40 images selected
Saved: .\loveda-segmentation\data\splits\val_subset.csv

CLASS DISTRIBUTION
split domain  class_id  class_name  pixel_count  pixel_percentage  images_containing_class  total_images
Train Urban 0 No-data 5009293 4.8 19 100
Train Urban 1 Background 46912954 44.7 97 100
Train Urban 2 Building 24298517 23.2 96 100
Train Urban 3 Road 9236801 8.8 93 100
Train Urban 4 Water 2453857 2.3 30 100
Train Urban 5 Barren 6645784 6.3 53 100
Train Urban 6 Forest 7583386 7.2 73 100
Train Urban 7 Agriculture 2717008 2.6 20 100
Train Rural 0 No-data 3155252 3.0 13 100
Train Rural 1 Background 23679127 22.6 97 100
Train Rural 2 Building 2602498 2.5 62 100
Train Rural 3 Road 2015840 1.9 68 100
Train Rural 4 Water 8713954 8.3 85 100
Train Rural 5 Barren 3192137 3.0 30 100
Train Rural 6 Forest 29889543 28.5 80 100
Train Rural 7 Agriculture 31609249 30.1 70 100
 Val Urban 0 No-data 1619307 3.9 6 40
 Val Urban 1 Background 10760484 25.7 39 40
 Val Urban 2 Building 5973106 14.2 32 40
 Val Urban 3 Road 3214308 7.7 33 40
 Val Urban 4 Water 5180415 12.4 30 40
 Val Urban 5 Barren 2053131 4.9 15 40
 Val Urban 6 Forest 4986745 11.9 35 40
 Val Urban 7 Agriculture 8155544 19.4 26 40
 Val Rural 0 No-data 0 0.0 0 40
 Val Rural 1 Background 17450353 41.6 40 40
 Val Rural 2 Building 1230119 2.9 21 40
 Val Rural 3 Road 1441715 3.4 27 40
 Val Rural 4 Water 4916702 11.7 36 40
 Val Rural 5 Barren 1822861 4.3 15 40
 Val Rural 6 Forest 2481876 5.9 22 40
 Val Rural 7 Agriculture 12599414 30.0 34 40

SUMMARY
Seed: 42
Total training images: 200
Total validation images: 80

Selected subsets saved successfully.
```

The subset-selection script generated three CSV files:

- `subset_class_statistics.csv` contains the class distribution.
- `train_subset.csv` contains the selected training samples.
- `val_subset.csv` contains the selected validation samples.

### Subset Inspection

**Inspection results:** the experimental subset contains 200 training images and 80 validation images.

Key observations:

- All classes, from "Background" through "Agriculture," are present in both domains.
- In the training set (Train), each class appears in at least 20 images in the "Urban" domain and 30 images in the "Rural" domain.
- In the validation set (Val), each semantic class appears in at least 15 images within each domain.
- The "No-data" class is absent from the selected "Val/Rural" subset. This is not an error because this class is neither trained nor included in the metrics.

### Training-Class Distribution

Class distribution in the training set (Train): percentage share of pixels within a given domain.

| Class       | Urban  | Rural  |
|-------------|--------|--------|
| Background  | 44.74% | 22.58% |
| Building    | 23.17% | 2.48%  |
| Road        | 8.81%  | 1.92%  |
| Water       | 2.34%  | 8.31%  |
| Barren      | 6.34%  | 3.04%  |
| Forest      | 7.23%  | 28.50% |
| Agriculture | 2.59%  | 30.14% |

There is a clear distinction between "Urban" and "Rural." The data contains a diverse class distribution, and the model must account for several types of landscapes.

### Dataset Class

The `LoveDADataset` class in `loveda.py` provides the interface used to load LoveDA images, map mask identifiers to model identifiers, and return PyTorch tensors.

The `test_dataset.py` check validates the resulting dataset size, tensor shapes, data types, pixel range, and mapped mask values:

```powershell
python src/test_dataset.py
```

**Historical example - Illustrative dataset-pipeline test:**

```
Dataset size: 200
Image shape: torch.Size([3, 1024, 1024])
Image dtype: torch.float32
Mask shape: torch.Size([1024, 1024])
Mask dtype: torch.int64
Image range: 0.173 - 1.000
Mask unique values: [0, 1]
Dataset test passed!
```

### Adding Transformations and a DataLoader

### Training Transformations

The transformation pipeline provides random cropping of `512 x 512` patches for training, random horizontal flipping for training, image normalization consistent with ImageNet, validation on full `1024 x 1024` images, and a training DataLoader with a batch size of 2.

### Data Pipeline Implementation

The `transforms.py` module implements `TrainTransform` and `ValTransform` for training augmentation and validation preprocessing.

Update `loveda.py`.

The `build.py` module constructs the training and validation DataLoaders from the generated subset CSV files.

### DataLoader Verification

The `test_dataloaders.py` utility verifies batch shapes and the configured preprocessing behavior:

```powershell
python src/test_dataloaders.py
```

**Historical example - Illustrative DataLoader test:**

```
TRAIN
Images: torch.Size([2, 3, 512, 512])
Masks: torch.Size([2, 512, 512])

VALIDATION
Images: torch.Size([1, 3, 1024, 1024])
Masks: torch.Size([1, 1024, 1024])

DataLoader test passed!
```

### DeepLabV3+ Model Setup

The next stage is the implementation and testing of a `DeepLabV3+` model with a `ResNet50` encoder.

Install the library that provides a ready-to-use implementation of `DeepLabV3+` and allows for the use of `ResNet50` with `ImageNet` weights: 

```commandline
pip install segmentation-models-pytorch
```

Validate module: 

```commandline
python -c "import segmentation_models_pytorch as smp; print(smp.__version__)"
```

For example, the expected version is:

```
0.6.0
```

### Model Implementation

The `deeplabv3plus.py` module creates a DeepLabV3+ model with a ResNet-50 encoder and seven segmentation outputs.

### Model Verification

The `test_model.py` utility sends a synthetic batch through the model on the GPU and verifies the output shape and dimensions:

```powershell
python src/test_model.py
```

**Historical example - Illustrative model test:**

```
GPU: NVIDIA GeForce RTX 4060
Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.
config.json: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 156/156 [00:00<00:00, 312kB/s]
model.safetensors: downloading bytes: █████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 96.1MB, 8.50MB/s  
model.safetensors: reconstructing file: 100%|█████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████|  102MB /  102MB, 9.45MB/s  
Input shape: torch.Size([1, 3, 512, 512])
Output shape: torch.Size([1, 7, 512, 512])
Output dtype: torch.float32
Parameters: 26679127
Model test passed!
```

### Cross-Entropy Loss

The `segmentation_loss.py` module defines the Cross-Entropy loss used by the baseline experiment. Pixels with mask identifier 255 are excluded from the loss calculation.

The `test_loss.py` utility verifies that Cross-Entropy loss is finite and positive on a synthetic segmentation batch:

```powershell
python src/test_loss.py
python src/test_metrics.py
```

### Metrics Implementation

The `metrics.py` module calculates per-class IoU and mean IoU from a confusion matrix. The `test_metrics.py` utility verifies the metric implementation on known predictions:

**Historical example - Illustrative metrics test:**

```
IoU per class: [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
mIoU: 1.0
Metrics test passed!
```

### Baseline Training: Preliminary Run

The `train.py` script performs a preliminary two-epoch training run for the baseline configuration:

```powershell
python src/train.py
```

**Historical example - Measured preliminary baseline training:**

```
Device: cuda
GPU: NVIDIA GeForce RTX 4060
Epoch [1/2] Train Loss: 1.6924 | Val Loss: 1.4565 | mIoU: 0.3056
Saved new best model.
Epoch [2/2] Train Loss: 1.4545 | Val Loss: 1.2802 | mIoU: 0.3202
Saved new best model.

Training finished. Best mIoU: 0.3202
```

### Baseline Training: 20 Epochs

The training configuration in `train.py` uses 20 epochs. Run the same command to execute the complete baseline experiment:

```powershell
python src/train.py
```

**Historical example - Measured baseline training:**

```
Device: cuda
GPU: NVIDIA GeForce RTX 4060
Epoch [1/20] Train Loss: 1.6979 | Val Loss: 1.4955 | mIoU: 0.2846
Saved new best model.
Epoch [2/20] Train Loss: 1.4383 | Val Loss: 1.3279 | mIoU: 0.3108
Saved new best model.
Epoch [3/20] Train Loss: 1.3043 | Val Loss: 1.3963 | mIoU: 0.2969
Epoch [4/20] Train Loss: 1.2832 | Val Loss: 1.4696 | mIoU: 0.2880
Epoch [5/20] Train Loss: 1.2600 | Val Loss: 1.2303 | mIoU: 0.3357
Saved new best model.
Epoch [6/20] Train Loss: 1.2256 | Val Loss: 1.3676 | mIoU: 0.3020
Epoch [7/20] Train Loss: 1.2506 | Val Loss: 1.3531 | mIoU: 0.3466
Saved new best model.
Epoch [8/20] Train Loss: 1.1756 | Val Loss: 1.1621 | mIoU: 0.3936
Saved new best model.
Epoch [9/20] Train Loss: 1.1580 | Val Loss: 6.0768 | mIoU: 0.2096
Epoch [10/20] Train Loss: 1.1468 | Val Loss: 1.6230 | mIoU: 0.3184
Epoch [11/20] Train Loss: 1.1277 | Val Loss: 1.0525 | mIoU: 0.4130
Saved new best model.
Epoch [12/20] Train Loss: 1.0923 | Val Loss: 1.1899 | mIoU: 0.3756
Epoch [13/20] Train Loss: 1.0859 | Val Loss: 1.1132 | mIoU: 0.3834
Epoch [14/20] Train Loss: 1.0690 | Val Loss: 1.4514 | mIoU: 0.3565
Epoch [15/20] Train Loss: 1.1120 | Val Loss: 1.1792 | mIoU: 0.3720
Epoch [16/20] Train Loss: 1.0044 | Val Loss: 1.2277 | mIoU: 0.3349
Epoch [17/20] Train Loss: 1.0279 | Val Loss: 1.3100 | mIoU: 0.4151
Saved new best model.
Epoch [18/20] Train Loss: 1.0172 | Val Loss: 1.1601 | mIoU: 0.4322
Saved new best model.
Epoch [19/20] Train Loss: 1.0402 | Val Loss: 1.4147 | mIoU: 0.3292
Epoch [20/20] Train Loss: 1.0551 | Val Loss: 1.1974 | mIoU: 0.3934

Training finished. Best mIoU: 0.4322
```

### Baseline Results

The best mIoU score was `0.4322` at epoch 18 (43.22%). This result was calculated on the selected 80-image validation subset, not on the complete LoveDA validation split.

### Baseline Analysis

The training loss decreased from `1.6979` to `1.0551`. The best mIoU was `0.4322`, achieved at epoch 18. Validation loss was unstable, with a notable spike at epoch 9 (`6.0768`), and validation results fluctuated significantly. Despite this instability, the overall mIoU trend was upward.

This could indicate training instability or that the small validation subset is not sufficiently representative. It is not sufficient evidence to conclude that overfitting occurred.

## DeepLabV3+ ResNet50 + Cross Entropy + Dice Loss

### Combined-Loss Implementation

The `dice_loss.py` module implements multiclass Dice loss, and `segmentation_loss.py` combines it with Cross-Entropy loss for the second experiment.

Assuming:

$$
L = L_{CE} + 1.0 \times L_{Dice}
$$

### Combined-Loss Verification

The `test_combined_loss.py` utility confirms that the combined loss is finite and differentiable:

```powershell
python src/test_combined_loss.py
```

**Historical example - Illustrative combined-loss test:**

```
Device: cuda
Combined Loss: 3.1997056007385254
Combined Loss test passed!
```

### CE + Dice Training

The `train_dice.py` script trains the DeepLabV3+ model with Cross-Entropy and Dice loss:

```powershell
python src/train_dice.py
```

**Historical example - Measured CE + Dice training:**

```
Device: cuda
GPU: NVIDIA GeForce RTX 4060
Epoch [1/20] Train Loss: 2.5537 | Val Loss: 2.3745 | mIoU: 0.2788
Saved new best model.
Epoch [2/20] Train Loss: 2.2529 | Val Loss: 2.1728 | mIoU: 0.3036
Saved new best model.
Epoch [3/20] Train Loss: 2.1001 | Val Loss: 2.2112 | mIoU: 0.3208
Saved new best model.
Epoch [4/20] Train Loss: 2.0435 | Val Loss: 2.0274 | mIoU: 0.3569
Saved new best model.
Epoch [5/20] Train Loss: 2.0003 | Val Loss: 2.0586 | mIoU: 0.3642
Saved new best model.
Epoch [6/20] Train Loss: 1.9228 | Val Loss: 2.1606 | mIoU: 0.3563
Epoch [7/20] Train Loss: 1.9307 | Val Loss: 2.1179 | mIoU: 0.3687
Saved new best model.
Epoch [8/20] Train Loss: 1.8635 | Val Loss: 2.0446 | mIoU: 0.4214
Saved new best model.
Epoch [9/20] Train Loss: 1.8068 | Val Loss: 2.0222 | mIoU: 0.4042
Epoch [10/20] Train Loss: 1.7919 | Val Loss: 2.0497 | mIoU: 0.3782
Epoch [11/20] Train Loss: 1.7715 | Val Loss: 1.9170 | mIoU: 0.4160
Epoch [12/20] Train Loss: 1.7223 | Val Loss: 1.7559 | mIoU: 0.4654
Saved new best model.
Epoch [13/20] Train Loss: 1.7418 | Val Loss: 1.8412 | mIoU: 0.4162
Epoch [14/20] Train Loss: 1.6666 | Val Loss: 1.9556 | mIoU: 0.4165
Epoch [15/20] Train Loss: 1.7187 | Val Loss: 2.6002 | mIoU: 0.3706
Epoch [16/20] Train Loss: 1.5955 | Val Loss: 1.9510 | mIoU: 0.4093
Epoch [17/20] Train Loss: 1.6572 | Val Loss: 2.1517 | mIoU: 0.4150
Epoch [18/20] Train Loss: 1.6529 | Val Loss: 2.0675 | mIoU: 0.4396
Epoch [19/20] Train Loss: 1.7153 | Val Loss: 2.2515 | mIoU: 0.3280
Epoch [20/20] Train Loss: 1.6725 | Val Loss: 1.8837 | mIoU: 0.4363

Training finished. Best mIoU: 0.4654
```

### CE + Dice Results

The best mIoU score was `0.4654` at epoch 12 (46.54%). This result was calculated on the selected 80-image validation subset, not on the complete LoveDA validation split.

mIoU change: `+0.0332` absolute, or `+7.68%` relative.

Results comparison:

| Experiment  | Training objective   | Checkpoint                            | Best epoch | Best validation mIoU |
|-------------|----------------------|---------------------------------------|-----------:|---------------------:|
| Baseline CE | Cross-Entropy        | `checkpoints/baseline/best_model.pth` |         18 |               0.4322 |
| CE + Dice   | Cross-Entropy + Dice | `checkpoints/ce_dice/best_model.pth`  |         12 |               0.4654 |

### Experiment Comparison

The `compare_experiments.py` utility reads both training histories and summarizes the best epoch, overall mIoU, and per-class IoU:

```powershell
python src/compare_experiments.py
```

**Historical example - Measured experiment comparison:**

```
EXPERIMENT COMPARISON
=================================================================
Metric                     Baseline      CE + Dice     Difference
-----------------------------------------------------------------
mIoU                         0.4322         0.4654        +0.0332

Best Baseline epoch: 18
Best CE + Dice epoch: 12

IOU PER CLASS
-----------------------------------------------------------------
Background                   0.4604         0.4538        -0.0066
Building                     0.3792         0.4488        +0.0696
Road                         0.4044         0.4819        +0.0775
Water                        0.6880         0.6357        -0.0523
Barren                       0.3027         0.3849        +0.0822
Forest                       0.3669         0.3531        -0.0138
Agriculture                  0.4237         0.4994        +0.0757
```

#### Comparison Observations

The combined loss produced the greatest improvement for **Barren**, with an IoU increase of `+0.0822`. **Agriculture**, **Road**, and **Building** also showed significant improvements. **Water** recorded a decrease of `0.0523`, although it still had the highest IoU. **Background** and **Forest** recorded slight decreases.

### Prediction Visualization

The `visualize_predictions.py` script loads the best checkpoints and creates a side-by-side comparison of RGB images, ground-truth masks, baseline predictions, and CE + Dice predictions:

```powershell
python src/visualize_predictions.py
```

The comparison image is written to `reports/figures/prediction_comparison.png`.

![Prediction Comparison](/reports/figures/prediction_comparison.png)

The visualization is informative: CE + Dice provides, in some areas, a noticeably better representation of objects. However, classification errors and fragmented segments remain.

#### CE + Dice Observable Benefits

- In the second Urban sample, the model represents large areas of "Agriculture" and parts of the built environment reasonably well.
- In the second Rural sample, the model identifies large "Agriculture" areas and portions of the "Background" class effectively.
- In several locations, the segment boundaries align more closely with the ground truth than those produced by the baseline.

#### Persistent Issues

The models continue to struggle with accurate class recognition and boundary preservation in the Rural domain. Misclassifications occur between **Forest** and **Barren**, while small **Building** and **Road** objects are sometimes overlooked or assigned to the wrong class. The predictions also contain numerous small, irregular segments.

### Urban/Rural Evaluation

The `evaluate_domains.py` script evaluates both saved checkpoints separately on the Urban and Rural validation subsets:

```powershell
python src/evaluate_domains.py
```

**Historical example - Measured domain evaluation:**

```
Evaluating Baseline...
Urban: mIoU = 0.4423 (40 images)
Rural: mIoU = 0.3892 (40 images)

Evaluating CE_Dice...
Urban: mIoU = 0.4901 (40 images)
Rural: mIoU = 0.4100 (40 images)

Results saved to: .\loveda-segmentation\reports\domain_comparison.csv
```

CE + Dice improved mIoU in both Urban and Rural settings within the selected 80-image validation subset, although the amount of improvement varies by domain. These domain metrics do not represent evaluation on the full LoveDA dataset.

| Class | Before | After  | Change  | % Change |
|-------|--------|--------|---------|----------|
| Urban | 0.4423 | 0.4901 | +0.0478 | +10.8%   |
| Rural | 0.3892 | 0.4100 | +0.0208 | +5.3%    |

#### Urban Per-Class Changes

The Urban-domain IoU increased by `+0.1436` for Barren and `+0.1420` for Agriculture. Road, Forest, and Building increased by `+0.0368`, `+0.0121`, and `+0.0085`, respectively. Background and Water showed small decreases.

#### Rural Per-Class Changes

The Rural-domain IoU increased by `+0.1630` for Road, `+0.1249` for Building, `+0.0307` for Agriculture, and `+0.0052` for Barren. It decreased by `−0.0945` for Water, `−0.0660` for Forest, and `−0.0177` for Background.

### Result Charts

The `plot_results.py` script converts the saved experiment and domain results into comparison charts:

```powershell
python src/plot_results.py
```

The generated charts are saved under `reports/figures/`.

![Class IoU comparison](/reports/figures/class_iou_comparison.png)

![Domain mIoU comparison](/reports/figures/domain_miou_comparison.png)

#### Class IoU Chart

The largest improvements occurred for **Barren**, **Agriculture**, **Road**, and **Building**. **Water** recorded the largest decline. Dice loss improved IoU for exactly 4 of the 7 classes: **Building**, **Road**, **Barren**, and **Agriculture**. The remaining three classes-Background, **Water**, and **Forest** - decreased.

#### Domain mIoU Chart

Urban mIoU increased from `0.4423` to `0.4901`, while Rural mIoU increased from `0.3892` to `0.4100`. Dice loss improved performance in both domains, with a larger absolute gain in the Urban domain.

## Limitations and Reproducibility

### Experimental Scope

The experiments use a balanced subset of 200 training images and 80 validation images rather than the complete LoveDA dataset. Consequently, the reported losses and mIoU values demonstrate behavior on this selected subset; they are not official or full-dataset LoveDA benchmarks.

### Random Selection

The subset is selected randomly with NumPy seed `42`, and the generated training and validation CSV files preserve the selected samples. Recreating the subset from the same source data and seed should reproduce the same experiment. Training also uses a fixed seed and therefore retains the existing reproducibility controls.

### Test-Split Coverage

For this project, the downloaded and extracted local Test split contains RGB images but no corresponding mask files. It therefore cannot support supervised validation or test-set mIoU evaluation in the current setup. Future LoveDA downloads or dataset releases may provide different Test data or mask availability. Before using the Test split, verify that `masks_png/` exists and matches the image filenames; otherwise, limit evaluation to the validation subset.

### Hardware Dependence

The training scripts automatically use CUDA when it is available and fall back to CPU execution otherwise. The recorded experiments use an NVIDIA GeForce RTX 4060 GPU, CUDA 13.4, and the installed PyTorch build. Results may vary with different hardware, CUDA versions, library versions, or system configurations.

### Troubleshooting Missing Dataset Folders

If a script reports a missing LoveDA directory or no such file, verify that the source archives are extracted under `data/raw/LoveDA`. The expected directories are:

```text
data/raw/LoveDA/Train/Urban/
data/raw/LoveDA/Train/Rural/
data/raw/LoveDA/Val/Urban/
data/raw/LoveDA/Val/Rural/
data/raw/LoveDA/Test/Urban/
data/raw/LoveDA/Test/Rural/
```

Each Train and Val domain folder must contain `images_png/` and `masks_png/`. Confirm the extracted layout before running the inspection or subset scripts:

```powershell
Get-ChildItem data\raw\LoveDA -Recurse -Directory | Where-Object { $_.Name -in @('images_png', 'masks_png') }
```

If the folders are located elsewhere, place the extracted data at `data/raw/LoveDA` or update `DATA_ROOT` consistently in `inspect_dataset.py`, `src/datasets/build.py`, and the related dataset/evaluation scripts. Do not point the project at an archive file or its parent directory unless the archive is fully extracted.

## Conclusion

The CE + Dice experiment was beneficial on the selected 200/80-image subset. It improved best validation mIoU from `0.4322` to `0.4654` and increased mIoU in both Urban and Rural domains. The largest overall IoU gains occurred for Barren, Agriculture, Road, and Building, although Water and Forest performance decreased. These results support CE + Dice as a promising alternative to cross-entropy alone, but a full-dataset evaluation is needed before drawing broader conclusions.

## Reproducible Execution Sequence

Run the following commands in order from the project root after preparing the LoveDA dataset and activating the virtual environment:

```powershell
python src/select_subset.py
python src/test_dataset.py
python src/test_dataloaders.py
python src/test_model.py
python src/test_loss.py
python src/test_metrics.py
python src/test_combined_loss.py
python src/train.py
python src/train_dice.py
python src/compare_experiments.py
python src/evaluate_domains.py
python src/plot_results.py
python src/visualize_predictions.py
```

The sequence creates the reproducible 200/80-image subset, verifies the data and model components, runs both 20-epoch experiments, compares the saved results, evaluates both domains, and generates the final figures.

## Data License and Citation

LoveDA is an external remote-sensing dataset. Review the dataset's terms and redistribution conditions before downloading or publishing derived data. The source dataset is available at [LoveDA: A Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation](https://zenodo.org/records/5706578).

Please cite the LoveDA publication when using the dataset or reporting results based on it:

```text
Junjue Wang, Zhuo Zheng, Ailong Ma, Xiaoyan Lu, and Yanfei Zhong.
"LoveDA: A Remote Sensing Land-Cover Dataset for Domain Adaptive Semantic Segmentation."
NeurIPS Datasets and Benchmarks, 2021.
```

The project code and implementation described in this README are separate from the LoveDA data license. Verify third-party package licenses and dataset terms before distributing derivatives or trained models.

## Q&A

### 1. Architecture Selection

**Q: Why did you choose DeepLabV3+ with a ResNet-50 encoder, and did you consider other segmentation architectures?**

First of all, I chose this tech stack because I have commercial experience with it.

Secondly, DeepLabV3+ was chosen because it combines an encoder-decoder structure with atrous spatial pyramid pooling, which is suitable for remote-sensing scenes containing objects of very different scales. ResNet-50 provides pretrained ImageNet features and a practical compromise between capacity and GPU memory. It was also easy to reproduce with `segmentation-models-pytorch`.

Other architectures such as U-Net, HRNet, SegFormer, or a lighter ResNet-based decoder were reasonable alternatives, but they were not implemented or compared in this repository. Therefore, the current result shows that DeepLabV3+ works for this subset; it does not prove that it is the best architecture for LoveDA.

### 2. Choice of Loss Function

**Q: Why combine Cross-Entropy Loss and Dice Loss, and why was the Dice Loss weight set to 1.0? What would changing it affect?**

Cross-Entropy provides stable pixel-wise supervision and is well suited to the 7-class labels, while Dice loss directly optimizes overlap and can give more attention to medium- and small-area regions. The combined objective is `CE + 1.0 * Dice`.

A weight of `1.0` was selected as a simple, balanced starting point. Lowering the weight moves the objective closer to CE, potentially preserving more stable pixel classification but retaining less Dice-driven shape/overlap benefit. Increasing it strengthens overlap and class-imbalance effects, but may reduce pixel-level calibration or introduce more local noise. The result should be considered an initial weight choice rather than an established optimum.

### 3. Dice Loss Implementation

**Q: Did you deliberately include all seven classes in Dice Loss, including classes absent from a batch, and what are the consequences?**

Yes, the implementation is explicitly multiclass and averages a Dice term over `num_classes=7`. It therefore includes absent classes. With no positive reference pixels, the target sum is zero, but the probability sum and smoothing term still contribute. An absent class is not silently ignored: Dice becomes approximately `smooth / (predicted_area + smooth)`, and `1-Dice` penalizes false-positive probability for that class.

This can be useful as a regularizing pressure against false positives, but with batch size 2 and random 512 x 512 crops, class coverage may vary strongly from batch to batch. A cropped batch can contain few or no examples of rare classes, causing noisy gradients and making absent-class updates unstable. Masking or only averaging present classes would reduce this batch-dependent noise, although it could weaken supervision for rare classes; a common alternative is `max(union, eps)`-style reduction or present-class averaging.

### 4. Training Stability

**Q: What could cause the large mIoU fluctuations, including the baseline drop from about 0.394 to 0.210 in epoch 9, and how could stability be improved?**

Likely contributors are the very small 200-image training subset, a batch size of 2, random 512 x 512 crops, and evaluation on only 80 validation images. The baseline validation loss spike to `6.0768` in epoch 9 coincides with the mIoU collapse, suggesting a poor optimization state or unrepresentative validation batch, rather than evidence of a systematic trend by itself. AdamW has no scheduler or warmup in the scripts, and mixed-precision training can also make a sensitive run less stable.

Stability could be improved with larger effective batches and more crop diversity, gradient clipping, cosine or step learning-rate scheduling, a warmup stage, stronger/less aggressive augmentation, and cosine annealing. I would also apply early stopping and keep the best checkpoint based on a smoothed validation metric, while recording several training runs per configuration.

### 5. Class Distribution and Results

**Q: Is there a relationship between class distribution and the IoU changes from adding Dice Loss, particularly Road and Building in Rural and the Water drop?**

There is a plausible relationship. Rural is underrepresented for Building and Road in the training distribution-2.48% and 1.92% of pixels, respectively-while the two classes improve strongly in Rural by `+0.1249` and `+0.1630`. Dice loss adds a region-overlap objective that can help rare, spatially coherent classes. Urban also improves for Road and contains a much larger Road share (8.81% training pixels), although the observed gain is smaller (`+0.0368`).

Water has a low training share in Urban (2.34%) but a higher one in Rural (8.31%). It falls in Rural by `−0.0945` while its Urban IoU is almost unchanged (`−0.0042`). This is not a simple “frequent classes improve” pattern: class confusion, domain appearance, the crop distribution, and the new loss trade-off can shift probability mass toward classes that gain overlap. The observed Water decline is therefore consistent with redistribution under a multiclass overlap objective, but it does not prove Dice caused it in isolation.

### 6. How mIoU Is Calculated

**Q: Why does whole-validation mIoU differ from the arithmetic mean of Urban and Rural mIoU despite 40 images in each domain?**

The two domain scores are macro means obtained independently from each domain's confusion matrix. The whole-validation score is computed after pooling all 80 images into one confusion matrix. The implementation accumulates true positives and class-level unions over every pixel, then averages the present-class IoUs. Equal image counts do not imply equal numbers of valid pixels or equal class unions: Urban and Rural have different class proportions and domain-specific union sizes. The pooled IoU is therefore a weighted outcome at the pixel/confusion-matrix level, not the average of the two domain mIoU values.

### 7. Verifying the Improvement

**Q: How would you design further experiments to confirm whether the improvement comes from Dice Loss rather than training randomness?**

Run at least 5 independent seeds for each of CE-only and CE+Dice, keeping data, preprocessing, optimizer, epochs, and hardware settings identical except for the loss. Report mean and standard deviation or median and confidence intervals for final and best validation mIoU, and perform a paired or bootstrap comparison on the same seeds. The subset selection should also be fixed or repeated across 3-5 subset seeds to separate sampling variability from optimization randomness.

The loss weight is another controlled variable: compare CE with Dice weights 0.25, 0.5, 1.0, and 2.0. Evaluate on a held-out full LoveDA validation split if possible, and keep best checkpoints or evaluate validation periodically rather than choosing only by the final epoch.

### 8. Training Time

**Q: How long did it take to train each model?**

On an NVIDIA GeForce RTX 4060 using CUDA, the 20-epoch baseline Cross-Entropy training took `00:06:14` total (`00:06:12` for training and validation epochs), averaging about 18 seconds per epoch. The 20-epoch CE + Dice training took `00:06:25` total (`00:06:23` for epochs), averaging about 19 seconds per epoch. The additional Dice term added approximately 11 seconds to the complete run under these conditions.

#  
###### Cezary Pietruszyński ∙ [LinkedIn](https://www.linkedin.com/in/cezary-pietruszynski-tkd/)
_Yrazec is just Cezary but reversed!_
