import segmentation_models_pytorch

from constants import IMAGENET, NUM_CLASSES


def build_model(encoder_weights: str = IMAGENET) -> segmentation_models_pytorch.DeepLabV3Plus:

    model = segmentation_models_pytorch.DeepLabV3Plus(
        encoder_name="resnet50",
        encoder_weights=encoder_weights,
        in_channels=3,
        classes=NUM_CLASSES,
        activation=None
    )

    return model
