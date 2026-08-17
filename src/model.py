from typing import Optional

import torch.nn as nn
from torchvision import models

try:
    from .utils import set_requires_grad
except ImportError:
    from utils import set_requires_grad

MODEL_INPUT_SIZES = {
    "resnet34": 256,
    "resnet50": 232,
    "inceptionv3": 299,
    "vgg16": 256,
    "mobile_net_v3_large": 232,
    "efficient_net_b0": 256,
    "efficient_net_b1": 255,
}


def initialize_model(
    model_name: str,
    num_classes: int,
    feature_extract: bool,
    use_pretrained: Optional[bool] = None,
) -> tuple[nn.Module, int]:
    """Build a torchvision backbone with the classifier head replaced.

    Args:
        model_name: Name of the backbone architecture to load.
        num_classes: Number of output classes.
        feature_extract: If True, freeze all backbone weights (only the
            classifier head is trained). If False, the whole model is trained.
        use_pretrained: Optional pretrained weights to load.

    Returns:
        A tuple of the prepared model and the input size it expects.
    """
    if model_name == "resnet50":
        model_ft = models.resnet50(weights=use_pretrained)
        set_requires_grad(model_ft, feature_extract)
        model_ft.fc = nn.Linear(model_ft.fc.in_features, num_classes)

    elif model_name == "resnet34":
        model_ft = models.resnet34(weights=use_pretrained)
        set_requires_grad(model_ft, feature_extract)
        model_ft.fc = nn.Linear(model_ft.fc.in_features, num_classes)

    elif model_name == "inceptionv3":
        model_ft = models.inception_v3(weights=use_pretrained)
        set_requires_grad(model_ft, feature_extract)
        model_ft.AuxLogits.fc = nn.Linear(model_ft.AuxLogits.fc.in_features, num_classes)
        model_ft.fc = nn.Linear(model_ft.fc.in_features, num_classes)

    elif model_name == "vgg16":
        model_ft = models.vgg16_bn(weights=use_pretrained)
        set_requires_grad(model_ft, feature_extract)
        model_ft.classifier[6] = nn.Linear(model_ft.classifier[6].in_features, num_classes)

    elif model_name == "mobile_net_v3_large":
        model_ft = models.mobilenet_v3_large(weights=use_pretrained)
        set_requires_grad(model_ft, feature_extract)
        model_ft.classifier[3] = nn.Linear(
            model_ft.classifier[3].in_features, num_classes, bias=True
        )

    elif model_name == "efficient_net_b0":
        model_ft = models.efficientnet_b0(weights=use_pretrained)
        set_requires_grad(model_ft, feature_extract)
        model_ft.classifier[1] = nn.Linear(
            model_ft.classifier[1].in_features, num_classes, bias=True
        )

    elif model_name == "efficient_net_b1":
        model_ft = models.efficientnet_b1(weights=use_pretrained)
        set_requires_grad(model_ft, feature_extract)
        model_ft.classifier[1] = nn.Linear(
            model_ft.classifier[1].in_features, num_classes, bias=True
        )

    else:
        raise ValueError(f"Unavailable model selected: {model_name!r}")

    input_size = MODEL_INPUT_SIZES.get(model_name)
    if input_size is None:
        raise ValueError(f"Unavailable model selected: {model_name!r}")

    return model_ft, input_size