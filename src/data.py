import os
from typing import Dict, Tuple

import torch.utils.data as td
from torchvision import datasets, transforms as T


def load_data(
    path: str,
    batch_size: int,
    input_size: int,
    norm_arr: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    num_workers: int = 0,
) -> Dict[str, td.DataLoader]:
    """Load an ImageFolder-based train/val/test split as DataLoaders.

    The data is expected at ``path/train``, ``path/val`` and ``path/test``.
    Training uses augmentation (horizontal flip, sharpness, autocontrast);
    validation and test use only resize + normalize.
    """
    transform_dict = {
        "train": T.Compose(
            [
                T.Resize(size=input_size),
                T.RandomHorizontalFlip(),
                T.RandomAdjustSharpness(2),
                T.RandomAutocontrast(),
                T.ToTensor(),
                T.Normalize(*norm_arr),
            ]
        ),
        "test_val": T.Compose(
            [
                T.Resize(size=input_size),
                T.ToTensor(),
                T.Normalize(*norm_arr),
            ]
        ),
    }

    train_dataset = datasets.ImageFolder(
        root=os.path.join(path, "train"), transform=transform_dict["train"]
    )
    val_dataset = datasets.ImageFolder(
        root=os.path.join(path, "val"), transform=transform_dict["test_val"]
    )
    test_dataset = datasets.ImageFolder(
        root=os.path.join(path, "test"), transform=transform_dict["test_val"]
    )

    loader_kwargs = dict(
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
    )
    data_loader_train = td.DataLoader(
        train_dataset, shuffle=True, drop_last=False, **loader_kwargs
    )
    data_loader_val = td.DataLoader(
        val_dataset, shuffle=False, drop_last=False, **loader_kwargs
    )
    data_loader_test = td.DataLoader(
        test_dataset, shuffle=False, drop_last=False, **loader_kwargs
    )

    return {"train": data_loader_train, "val": data_loader_val, "test": data_loader_test}