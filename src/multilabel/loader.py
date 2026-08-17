from typing import List

import torch
from PIL import Image
from torch.utils.data import Dataset


class MultiLabelDataset(Dataset):
    """Dataset for multilabel chest X-ray data backed by a CSV label matrix.

    The dataframe is indexed by image filename and each column is a class
    (values 0/1, i.e. multi-hot labels). An image can belong to several classes.
    """

    def __init__(self, root: str, dataframe, transform=None):
        self.dataframe = dataframe
        self.root = root
        self.transform = transform
        self.file_names = dataframe.index
        self.labels = dataframe.values.tolist()
        self.classes: List[str] = list(dataframe.columns)

    def __len__(self) -> int:
        return len(self.dataframe)

    def __getitem__(self, index):
        image = Image.open(f"{self.root}/{self.file_names[index]}")
        label = self.labels[index]
        if self.transform:
            image = self.transform(image)
        return image, torch.tensor(label, dtype=torch.float)