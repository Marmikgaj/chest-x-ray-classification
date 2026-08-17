from typing import Tuple

import numpy as np
from matplotlib import pyplot as plt
from torch.utils.data import DataLoader


def plot_data_loader(data_loader: DataLoader, grid_dims: Tuple[int, int]) -> None:
    """Plot a grid of sample images from a DataLoader."""
    fig, axes = plt.subplots(nrows=grid_dims[0], ncols=grid_dims[1], figsize=(5, 5))
    dataiter = iter(data_loader)
    for i in range(grid_dims[0]):
        for j in range(grid_dims[1]):
            images, _ = next(dataiter)
            axes[i, j].imshow(np.transpose(images[0].numpy(), (1, 2, 0)), cmap="gray")