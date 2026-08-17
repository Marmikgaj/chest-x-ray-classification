import os
from typing import Dict, Tuple

import pandas as pd
import torch.utils.data as td
from torchvision import transforms as T

try:
    from .loader import MultiLabelDataset
except (ImportError, ValueError):
    try:
        from multilabel.loader import MultiLabelDataset
    except (ImportError, ValueError):
        from src.multilabel.loader import MultiLabelDataset

LABEL_COLUMNS_TO_DROP = ["FilePath", "Patient ID"]


def load_data(
    path: str,
    batch_size: int,
    input_size: int,
    norm_arr: Tuple[Tuple[float, float, float], Tuple[float, float, float]],
    num_workers: int = 0,
) -> Dict[str, td.DataLoader]:
    """Load a CSV-based multilabel train/val/test split as DataLoaders.

    Requires ``path/{train,val,test}.csv`` label files plus image directories.
    Training uses augmentation; validation and test use only resize + normalize.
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

    def _read_labels(name: str):
        return (
            pd.read_csv(os.path.join(path, name))
            .drop(LABEL_COLUMNS_TO_DROP, axis=1)
            .set_index("Image Index")
        )

    train = _read_labels("train.csv")
    val = _read_labels("val.csv")
    test = _read_labels("test.csv")

    train_dataset = MultiLabelDataset(
        root=os.path.join(path, "train"),
        dataframe=train,
        transform=transform_dict["train"],
    )
    val_dataset = MultiLabelDataset(
        root=os.path.join(path, "val"),
        dataframe=val,
        transform=transform_dict["test_val"],
    )
    test_dataset = MultiLabelDataset(
        root=os.path.join(path, "test"),
        dataframe=test,
        transform=transform_dict["test_val"],
    )

    loader_kwargs = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=True)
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