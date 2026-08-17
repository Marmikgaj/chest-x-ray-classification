import os
from typing import List

import torch
import torch.nn as nn


def set_requires_grad(model: nn.Module, freeze: bool) -> None:
    """Freeze (or unfreeze) every parameter of a model in place."""
    if freeze:
        for param in model.parameters():
            param.requires_grad = False


def save_model(model: nn.Module, path: str, name: str) -> bool:
    """Save a torch model to ``os.path.join(path, name)``."""
    torch.save(model, os.path.join(path, name))
    return True


def encode_label(label: List[str], classes_list: List[str]) -> torch.Tensor:
    """Encode a list of class names into a multi-hot binary target tensor."""
    target = torch.zeros(len(classes_list))
    for l in label:
        idx = classes_list.index(l)
        target[idx] = 1
    return target


def decode_target(classes: List[str], target: torch.Tensor, threshold: float = 0.5) -> str:
    """Decode a multi-hot prediction tensor back into class names."""
    result = [classes[i] for i, x in enumerate(target) if x >= threshold]
    return " ".join(result)