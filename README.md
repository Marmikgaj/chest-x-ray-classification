<div align="center">

# 🫁 Lung Disease Classification from Chest X-Rays

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=38BDF8&center=true&vCenter=true&multiline=true&repeat=false&width=700&height=80&lines=Deep+Learning+%7C+Medical+Imaging+%7C+Explainable+AI;ResNet+%E2%80%A2+MobileNet+%E2%80%A2+EfficientNet" alt="Typing SVG" />

<br/>

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.12+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.1+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)](https://scikit-learn.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=for-the-badge&logo=opensourceinitiative&logoColor=white)](LICENSE)

<br/>

> **Comparative study of deep CNN architectures for detecting lung diseases from chest X-ray scans.**
>
> Three backbone architectures — **ResNet-34**, **MobileNet V3 Large** & **EfficientNet B1** — are trained from scratch and with transfer learning on three public datasets. Models are analyzed with **t-SNE** and **Grad-CAM** to understand the features they learn and correlate them with the physical effect of the diseases on the lungs.

<br/>

[🔬 Methodology](#-methodology) · [📊 Results](#-results) · [🚀 Quick Start](#-quick-start) · [🧪 Tests](#-running-tests)

</div>

<br/>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">

## ✨ Highlights

<table>
<tr>
<td>

🔬 **12 models** trained across 3 datasets with fixed hyperparameters for fair comparison

🏷️ Handles both **multiclass** (COVID, Pneumonia) and **multilabel** (ChestX-ray8) problems

🖼️ Pre-processing pipeline (**histogram equalization** + **Gaussian blur**) shown to improve F1

🔄 Transfer learning, class-weighted loss, learning-rate **ablation study**

🧠 Explainability via **t-SNE** clusters and **Grad-CAM** heatmaps

</td>
</tr>
</table>

<br/>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">

## 📁 Datasets

| Dataset | Images | Classes | Task | Size |
|:--------|:------:|:-------:|:----:|:----:|
| [🦠 COVID-19 Radiography](https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database) | `10k : 3.6k : 1.3k` | 3 | Multiclass | 299×299 |
| [🫁 Labeled Chest X-ray](https://www.kaggle.com/datasets/tolgadincer/labeled-chest-xray-images) | `3k : 1.5k : 1.5k` | 3 | Multiclass | 224×224 |
| [🏥 NIH Chest X-ray 8](https://www.kaggle.com/datasets/nih-chest-xrays/data) | `25k : 12k : 6k : 5k : 3k : 2.7k : 2.6k` | 7 | Multilabel | 1024×1024 |

> 📂 A small sample of the pre-processed data is available [here](https://drive.google.com/file/d1OpvSkIDzOlJUSCLJ-wfXSVsBbfhntun4/view?usp=sharing).

<br/>

<div align="center">
<img src="figures/sample-dataset.png" width="85%" alt="Sample dataset visualisation"/>
<br/>
<sub><b>Figure 1.</b> Sample images from each dataset after pre-processing</sub>
</div>

<br/>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">

## 🔬 Methodology

<details open>
<summary><b>🖼️ Pre-processing</b></summary>
<br/>

Scans were analyzed and processed with **histogram equalization** and **Gaussian blur** (5×5 kernel), which [Giełczyk et al.](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0265949) showed improves F1 by ~4% for chest X-ray classification. Contrast improvement makes disease regions stand out.

<div align="center">
<img src="figures/histogram-equilization.png" width="80%" alt="Histogram equalization comparison"/>
<br/>
<sub><b>Figure 2.</b> Effect of histogram equalization on chest X-ray contrast</sub>
</div>

</details>

<details open>
<summary><b>🔄 Data Augmentation</b></summary>
<br/>

| Augmentation | Purpose |
|:-------------|:--------|
| `RandomHorizontalFlip` | Invariance to anterior-posterior vs posterior-anterior scans |
| `RandomAdjustSharpness` | Robustness to different imaging machines |
| `RandomAutocontrast` | Robustness to varying contrast levels |

</details>

<details open>
<summary><b>🏗️ Architectures</b></summary>
<br/>

| Architecture | Params (M) | Layers | FLOPs (B) | ImageNet Acc. |
|:-------------|:----------:|:------:|:---------:|:-------------:|
| 📱 MobileNet V3 Large | **5.5** | 18 | 8.7 | 92.6% |
| ⚡ EfficientNet B1 | 7.8 | 25 | 25.8 | **94.9%** |
| 🔷 ResNet-34 | 21.8 | 34 | 153.9 | 91.4% |

Backbones come from `torchvision` with the classification head replaced (see [`src/model.py`](src/model.py)). From-scratch models use random initialization; transfer-learning models use `IMAGENET1K_V2` weights with full fine-tuning (deep-tuning), since ImageNet content differs greatly from chest X-rays.

</details>

<details open>
<summary><b>⚙️ Training Setup</b></summary>
<br/>

- **100 epochs**, batch size **32**, per-epoch learning-rate scheduler
- **Multiclass:** `CrossEntropyLoss` — best model kept by validation accuracy
- **Multilabel:** `BCEWithLogitsLoss` (sigmoid + BCE in one numerically stable class) with **class-weighted** loss to counter imbalance — best model kept by validation loss

</details>

<br/>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">

## 📊 Results

### 🏆 Best F1 Scores (Macro) — Test Set

<div align="center">

| Model | 🔷 ResNet-34 | 📱 MobileNet V3 | ⚡ EfficientNet B1 |
|:------|:------------:|:---------------:|:------------------:|
| **Pneumonia** | 0.784 | **0.804** 🥇 | 0.768 |
| **COVID** | 0.959 | 0.967 | **0.979** 🥇 |
| **ChestXray8** | 0.411 | 0.406 | **0.445** 🥇 |

</div>

### 🔄 Transfer Learning — EfficientNet B1 (`IMAGENET1K_V2`)

<div align="center">

| Dataset | F1 Score | Epochs to Converge |
|:--------|:--------:|:------------------:|
| Pneumonia | 0.782 | 70 |
| COVID | 0.978 | 43 |
| ChestXray8 | **0.457** 🥇 | **29** ⚡ |

</div>

<br/>

<div align="center">
<img src="figures/f1&loss_9_plots.png" width="85%" alt="F1 and loss curves for all 9 from-scratch models"/>
<br/>
<sub><b>Figure 3.</b> F1 & loss curves — from-scratch training (3 architectures × 3 datasets)</sub>
</div>

<br/>

<div align="center">
<img src="figures/f1&loss_transfer_plots.png" width="85%" alt="F1 and loss curves for transfer learning models"/>
<br/>
<sub><b>Figure 4.</b> F1 & loss curves — transfer learning (EfficientNet B1)</sub>
</div>

<br/>

### 🔑 Key Findings

> [!NOTE]
> - **EfficientNet B1** performs best on COVID and ChestXray8 — compound scaling helps for X-ray data
> - **MobileNet** is fastest per epoch but most unstable; ResNet converges in ~half the epochs
> - ChestXray8 scores lowest due to high class count, imbalance and multilabel nature
> - Transfer learning converges faster and produces cleaner t-SNE clusters (better generalization)

<br/>

<div align="center">
<img src="figures/ablation-study.png" width="85%" alt="Learning rate ablation study"/>
<br/>
<sub><b>Figure 5.</b> Learning rate ablation study — <b>lr=0.001</b> is most stable and achieves the best test F1</sub>
</div>

<br/>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">

## 🧠 Explainability

<table>
<tr>
<td width="50%">

### 📊 t-SNE Visualizations

Models separate normal from diseased classes well, but struggle between viral vs bacterial pneumonia. Transfer-learning models produce the **best cluster separation**.

</td>
<td width="50%">

### 🔥 Grad-CAM Heatmaps

ResNet learns different (less useful) features than the other models. EfficientNet highlights affected lung regions — e.g., **both sides** for viral pneumonia, **right side** for bacterial.

</td>
</tr>
</table>

<div align="center">

| t-SNE — COVID Dataset | t-SNE — Pneumonia Dataset |
|:----------------------:|:-------------------------:|
| <img src="figures/t-sne-all-covid.png" width="100%" alt="t-SNE COVID"/> | <img src="figures/t-sne-all-pneumonia.png" width="100%" alt="t-SNE Pneumonia"/> |

</div>

<br/>

<div align="center">
<img src="figures/grad-cam-COVID.png" width="85%" alt="Grad-CAM heatmaps for COVID"/>
<br/>
<sub><b>Figure 6.</b> Grad-CAM heatmaps — COVID classification across all architectures</sub>
</div>

<br/>

<div align="center">
<img src="figures/grad-cam-pneumonia.png" width="85%" alt="Grad-CAM heatmaps for Pneumonia"/>
<br/>
<sub><b>Figure 7.</b> Grad-CAM heatmaps — Pneumonia classification (viral vs bacterial)</sub>
</div>

<br/>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/marmikgaj/chest-x-ray-classification.git
cd chest-x-ray-classification

# Option 1: Create the conda environment
conda env create -f environment.yml

# Option 2: Install via pip
pip install -r requirements.txt

# PyTorch with CUDA 11.3 (for GPU training)
pip install torch==1.12.1+cu113 torchvision==0.13.1+cu113 \
    --extra-index-url https://download.pytorch.org/whl/cu113
```

### Running Experiments

1. Copy the (pre-processed) data into the `data/` folder in the expected `train/val/test` layout.
2. Run the relevant notebook from `notebooks/`:

```
notebooks/
├── covid-pneumonia/   ← Multiclass COVID + Pneumonia training
├── Pneumonia/         ← Multiclass Pneumonia training
├── xray8/             ← Multilabel ChestX-ray8 training
├── Grad-CAM/          ← Explainability heatmaps
└── t-SNE/             ← Feature-space visualizations
```

### Using the Source Code Directly

```python
import sys
sys.path.append("src")

from model import initialize_model
from data import load_data

# Initialize an EfficientNet B1 backbone with 3 output classes
model, input_size = initialize_model(
    "efficient_net_b1", num_classes=3, feature_extract=False
)

# Load ImageFolder-based data splits
loaders = load_data(
    "data/pneumonia",
    batch_size=32,
    input_size=input_size,
    norm_arr=((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
)
```

<br/>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">

## 🧪 Running Tests

```bash
pytest tests/
```

Tests cover model construction, the multilabel thresholding logic, data loading, and the label encode/decode helpers.

<br/>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">

## 📂 Project Structure

```
chest-x-ray-classification/
│
├── 📁 data/                ← Datasets (not tracked by git)
├── 📁 models/              ← Trained model artifacts (not tracked by git)
├── 📁 notebooks/           ← Jupyter notebooks for each dataset + Grad-CAM / t-SNE
├── 📁 figures/             ← Generated figures for the report
├── 📁 latex/               ← LaTeX source of the reports
├── 📁 deliverables/        ← Final & progress reports (PDF)
├── 📁 documentation/       ← Proposal & methodology docs
│
├── 📁 src/                 ← Source code
│   ├── 📁 multilabel/      ← Multilabel training / eval / data / loader
│   ├── 🐍 model.py         ← Model construction (backbone + head swap)
│   ├── 🐍 data.py          ← ImageFolder data loading + augmentation
│   ├── 🐍 train.py         ← Training loop (multiclass)
│   ├── 🐍 eval.py          ← Evaluation (accuracy, F1, confusion matrix)
│   ├── 🐍 plotting.py      ← Visualization helpers
│   └── 🐍 utils.py         ← Helpers (label encode/decode, save)
│
├── 📁 tests/               ← Pytest suite
│   ├── test_model.py       ← Model init & head replacement
│   ├── test_data.py        ← DataLoader construction
│   ├── test_multilabel.py  ← Threshold & multilabel eval
│   └── test_utils.py       ← Encode / decode helpers
│
├── 📄 environment.yml      ← Conda environment
├── 📄 requirements.txt     ← Pip requirements
├── 📄 .gitignore
└── 📄 LICENSE              ← MIT License
```

<br/>

<img src="https://user-images.githubusercontent.com/73097560/115834477-dbab4500-a447-11eb-908a-139a6edaec5c.gif" width="100%">

## 📜 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

<br/>

<div align="center">

---

<br/>

**⭐ If you found this project useful, consider giving it a star!**

<br/>

Made with ❤️ by [Marmik Gajbhiye](https://github.com/marmikgaj)

<br/>

[![GitHub](https://img.shields.io/badge/GitHub-marmikgaj-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/marmikgaj)

</div>
