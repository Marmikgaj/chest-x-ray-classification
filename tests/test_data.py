import os
from pathlib import Path

import numpy as np
import pytest

PIL = pytest.importorskip("PIL")
from PIL import Image

from data import load_data

NORM = ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))


@pytest.fixture
def image_folder(tmp_path: Path):
    """Create a tiny ImageFolder dataset with 2 classes."""
    for split in ["train", "val", "test"]:
        for cls in ["normal", "disease"]:
            (tmp_path / split / cls).mkdir(parents=True)
            for i in range(3):
                img = Image.fromarray(
                    np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
                )
                img.save(tmp_path / split / cls / f"{cls}_{i}.png")
    return tmp_path


def test_load_data_returns_three_splits(image_folder):
    loaders = load_data(str(image_folder), batch_size=2, input_size=32, norm_arr=NORM)
    assert set(loaders.keys()) == {"train", "val", "test"}
    assert len(loaders["train"].dataset) == 6
    assert len(loaders["val"].dataset) == 6
    assert len(loaders["test"].dataset) == 6


def test_load_data_resizes_images(image_folder):
    loaders = load_data(str(image_folder), batch_size=2, input_size=32, norm_arr=NORM)
    images, _ = next(iter(loaders["train"]))
    assert images.shape[2:] == (32, 32)