# Lung Disease Classification from Chest X-Rays

[![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-red.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Comparative study of deep CNN architectures for detecting lung diseases from chest X-ray scans. Three backbone architectures — **ResNet-34**, **MobileNet V3 Large** and **EfficientNet B1** — are trained from scratch and with transfer learning on three public datasets. Models are analyzed with **t-SNE** and **Grad-CAM** to understand the features they learn and correlate them with the physical effect of the diseases on the lungs.

## Highlights

- 12 models trained across 3 datasets with fixed hyperparameters for fair comparison
- Handles both **multiclass** (COVID, Pneumonia) and **multilabel** (ChestX-ray8) problems
- Pre-processing pipeline (histogram equalization + Gaussian blur) shown to improve F1
- Transfer learning, class-weighted loss, learning-rate ablation study
- Explainability via t-SNE clusters and Grad-CAM heatmaps

## Datasets

| Dataset | No. of Images | Classes | Task | Image Size |
|---------|---------------|---------|------|------------|
| [COVID-19 Radiography](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) | `10k:3.6k:1.3k` | 3 | Multiclass | 299x299 |
| [Labeled Chest X-ray](https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images) | `3k:1.5k:1.5k` | 3 | Multiclass | 224x224 |
| [NIH Chest X-ray 8](https://www.kaggle.com/datasets/nih-chest-xrays/data) | `25k:12k:6k:5k:3k:2.7k:2.6k` | 7 | Multilabel | 1024x1024 |

> A small sample of the pre-processed data is available [here](https://drive.google.com/file/d1OpvSkIDzOlJUSCLJ-wfXSVsBbfhntun4/view?usp=sharing).

## Methodology

### Pre-processing
Before training, scans were analyzed and processed with **histogram equalization** and **Gaussian blur** (5x5 kernel), which [Giełczyk et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0265949) showed improves F1 by ~4% for chest X-ray classification. Contrast improvement makes disease regions stand out.

### Data augmentation
- `RandomHorizontalFlip` — makes models invariant to anterior-posterior vs posterior-anterior scans
- `RandomAdjustSharpness` and `RandomAutocontrast` — robustness to different imaging machines

### Architectures

| Architecture | Params (M) | Layers | FLOPs (B) | ImageNet Acc. |
|--------------|-----------|--------|-----------|---------------|
| MobileNet V3 Large | 5.5 | 18 | 8.7 | 92.6 |
| EfficientNet B1 | 7.8 | 25 | 25.8 | 94.9 |
| ResNet-34 | 21.8 | 34 | 153.9 | 91.4 |

Backbones come from `torchvision` with the classification head replaced (see `src/model.py`). From-scratch models use random initialization; transfer-learning models use `IMAGENET1K_V2` weights with full fine-tuning (deep-tuning), since ImageNet content differs greatly from chest X-rays.

### Training setup
- 100 epochs, batch size 32, per-epoch learning-rate scheduler
- Multiclass: `CrossEntropyLoss`, best model kept by validation accuracy
- Multilabel: `BCEWithLogitsLoss` (sigmoid + BCE in one numerically stable class) with **class-weighted** loss to counter imbalance; best model kept by validation loss

## Installation

```bash
# Create the conda environment
conda env create -f environment.yml

# Or install via pip
pip install -r requirements.txt

# PyTorch with CUDA 11.3 (for GPU training)
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 --extra-index-url https://download.pytorch.org/whl/cu113
```

## Running experiments

1. Copy the (pre-processed) data into the `data/` folder in the expected `train/val/test` layout.
2. Run the relevant notebook from `notebooks/`. For example:
   - `notebooks/covid-pneumonia/0.01_Training_covid_pneumonia_EfficientNet_100_epochs_32_batch.ipynb`
   - `notebooks/xray8/Multilabel_Training_efficient_net_b1_100_epoch_32_batch_transfer.ipynb`

### Using the source code directly

```python
import sys
sys.path.append("src")

from model import initialize_model
from data import load_data

model, input_size = initialize_model("efficient_net_b1", num_classes=3, feature_extract=False)
loaders = load_data("data/pneumonia", batch_size=32, input_size=input_size,
                    norm_arr=((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
```

## Running tests

```bash
pytest tests/
```

Tests cover model construction, the multilabel thresholding logic, data loading, and the label encode/decode helpers.

## Results

Best F1 scores (macro) on the test set:

| Model | ResNet-34 | MobileNet V3 | EfficientNet B1 |
|-------|-----------|--------------|-----------------|
| Pneumonia | 0.784 | **0.804** | 0.768 |
| COVID | 0.959 | 0.967 | **0.979** |
| ChestXray8 | 0.411 | 0.406 | **0.445** |

Transfer learning (EfficientNet B1, `IMAGENET1K_V2`):

| Dataset | F1 Score | Epochs to converge |
|---------|----------|--------------------|
| Pneumonia | 0.782 | 70 |
| COVID | 0.978 | 43 |
| ChestXray8 | **0.457** | 29 |

### Key findings
- **EfficientNet B1** performs best on COVID and ChestXray8; compound scaling helps for X-ray data.
- **MobileNet** is fastest per epoch but most unstable; ResNet converges in ~half the epochs.
- ChestXray8 scores lowest due to high class count, imbalance and multilabel nature.
- Transfer learning converges faster and produces cleaner t-SNE clusters (better generalization).
- Ablation study: learning rate **0.001** is most stable and achieves the best test F1 on COVID.

### Explainability
- **t-SNE** plots show models separate normal from diseased classes well, but struggle between viral vs bacterial pneumonia. Transfer-learning models produce the best cluster separation.
- **Grad-CAM** reveals ResNet learns different (less useful) features than the other models; EfficientNet highlights affected lung regions — e.g., both sides of the lungs for viral pneumonia, right side for bacterial.

## Project structure

```
├── data/           <- Datasets (not tracked by git)
├── models/         <- Trained model artifacts (not tracked by git)
├── notebooks/      <- Jupyter notebooks for each dataset + Grad-CAM / t-SNE
├── src/            <- Source code
│   ├── multilabel/ <- Multilabel training/eval/data/loader
│   ├── data.py     <- ImageFolder data loading + augmentation
│   ├── model.py    <- Model construction (backbone + head swap)
│   ├── train.py    <- Training loop
│   ├── eval.py     <- Evaluation (acc, F1, confusion matrix)
│   └── utils.py    <- Helpers (label encode/decode, save)
├── tests/          <- Pytest suite
├── figures/        <- Generated figures for the report
├── latex/          <- LaTeX source of the reports
├── environment.yml <- Conda environment
├── requirements.txt <- Pip requirements
└── LICENSE
```

## License
MIT — see [LICENSE](LICENSE).
