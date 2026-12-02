# Cervical Cancer: Deep Learning Based Classification

[![Conference](https://img.shields.io/badge/IEEE-CI2A%202026-00629B?logo=ieee&logoColor=white)](https://ieeexplore.ieee.org/)
[![Framework](https://img.shields.io/badge/TensorFlow-2.14-FF6F00?logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Dataset](https://img.shields.io/badge/Dataset-SIPaKMeD-20BEFF?logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)

Official implementation for the paper **"Cervical Cancer: Deep Learning Based Classification"**, presented at the **International Conference on Connected Intelligence for Industrial Applications (CI2A-2026)**, organized by the Department of Computer Science and Engineering, Akal University, Talwandi Sabo, Bathinda (Punjab), India (April 3–5, 2026).

---

## Overview

Cervical cancer remains one of the leading causes of cancer-related mortality among women worldwide, making early and accurate screening critical. Manual examination of Pap smear cytology slides is time-consuming, subjective, and heavily reliant on skilled cytopathologists.

This repository provides a deep learning framework for automated 5-class cervical cell classification on the **SIPaKMeD** dataset, systematically evaluating:
- **Five CNN Backbone Architectures**: ResNet-50 (ResNetV2), MobileNetV3-Large, DenseNet-169, VGG16, and VGG19 with selective layer freezing and a custom classification head.
- **Three Training Paradigms**:
  1. **Standard Fine-Tuning**
  2. **Cost-Sensitive Learning** (Weighted Log Loss to mitigate class imbalance)
  3. **Supervised Contrastive Learning** (representation learning via positive/negative pair optimization prior to downstream classification)
- **Explainable AI (XAI)**: Visual interpretability using **Grad-CAM**, **Grad-CAM++**, **Score-CAM**, and **LIME** to highlight clinically relevant cellular regions.

---

## Dataset & Preprocessing

Experiments are conducted on the publicly available **SIPaKMeD** Pap smear cytology dataset ([Kaggle link](https://www.kaggle.com/datasets/prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed)), covering five cervical cell categories:

| Class | Single-Cell Images | Cost-Sensitive Weight |
| :--- | :---: | :---: |
| **Dyskeratotic** | 813 | 0.996 |
| **Koilocytotic** | 825 | 0.984 |
| **Metaplastic** | 793 | 1.021 |
| **Parabasal** | 727 | 1.028 |
| **Superficial-Intermediate** | 813 | 0.972 |

### Preprocessing Pipeline
1. **Optimal Resolution Selection**: A 2D density histogram of raw image dimensions (ranging from `62×48` to `531×553` px) identified a dominant cluster around `98.5×108.9` px; all images were standardized to **`110×110` px** to preserve cellular aspect ratios while minimizing information loss.
2. **Data Split**:
   - **Training**: 2,589 original images → expanded to **18,123 images** via geometric (rotation, translation, scaling, zooming, shearing, horizontal/vertical flipping), photometric (brightness, contrast, intensity), and noise augmentations.
   - **Validation**: 648 images
   - **Test**: 812 images

---

## Methodology

Each ImageNet-pretrained backbone uses selective layer freezing (ResNet-50: 86, MobileNetV3-Large: 100, DenseNet-169: 249, VGG16: 13, VGG19: 17 frozen layers) followed by a shared custom classification head:

```text
Pretrained CNN Backbone (Selective Layer Freezing)
  └── Global Max Pooling
        └── Batch Normalization → Dropout
              └── Dense (1024, ReLU) → Batch Normalization → Dropout
                    └── Softmax (5 Classes)
```

For **Supervised Contrastive Learning**, augmented views from the same class form positive pairs and different classes form negative pairs. Features from the backbone encoder pass through a projection head trained with supervised contrastive loss; the converged encoder is then frozen and used to train the downstream classifier.

---

## Experimental Results

All models were evaluated on the held-out test set of **812 images** under identical hyperparameters.

### Overall Accuracy Comparison (Fine-Tuning vs. Cost-Sensitive)

| Model | Fine-Tuning Accuracy | Cost-Sensitive Accuracy |
| :--- | :---: | :---: |
| **ResNetV2 (ResNet-50)** | **95.57%** | **95.07%** |
| **VGG16** | 94.82% | 94.08% |
| **MobileNetV3-Large** | 94.46% | 94.43% |
| **DenseNet-169** | 93.72% | 94.09% |
| **VGG19** | 92.49% | 93.80% |

> **Supervised Contrastive Learning Highlight**: Applying supervised contrastive learning to **VGG16** boosted test classification accuracy from **94.08%** to **95.80%**, demonstrating improved inter-class separability and feature robustness.

### Per-Class Performance (Fine-Tuning)

| Classifier | Class | Weighted Precision | Weighted Recall | Weighted F1 | Overall Accuracy |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **VGG16** | Dyskeratotic | 0.919 | 0.981 | 0.950 | 94.83% |
| | Koilocytotic | 0.930 | 0.850 | 0.880 | |
| | Metaplastic | 0.916 | 0.960 | 0.940 | |
| | Parabasal | 0.990 | 0.970 | 0.980 | |
| | Superficial-Intermediate | 0.980 | 0.976 | 0.978 | |
| **VGG19** | Dyskeratotic | 0.916 | 0.938 | 0.927 | 92.49% |
| | Koilocytotic | 0.950 | 0.840 | 0.850 | |
| | Metaplastic | 0.900 | 0.910 | 0.900 | |
| | Parabasal | 0.980 | 0.968 | 0.974 | |
| | Superficial-Intermediate | 0.969 | 0.958 | 0.960 | |
| **DenseNet-169** | Dyskeratotic | 0.910 | 0.950 | 0.930 | 93.72% |
| | Koilocytotic | 0.890 | 0.870 | 0.880 | |
| | Metaplastic | 0.920 | 0.920 | 0.920 | |
| | Parabasal | 0.970 | 0.980 | 0.970 | |
| | Superficial-Intermediate | 0.980 | 0.960 | 0.970 | |
| **MobileNet-V2 / V3** | Dyskeratotic | 0.930 | 0.960 | 0.940 | 94.46% |
| | Koilocytotic | 0.900 | 0.860 | 0.880 | |
| | Metaplastic | 0.920 | 0.930 | 0.930 | |
| | Parabasal | 0.980 | 0.970 | 0.980 | |
| | Superficial-Intermediate | 0.980 | 0.988 | 0.980 | |
| **ResNet-50** | Dyskeratotic | 0.920 | 0.980 | 0.950 | **95.57%** |
| | Koilocytotic | 0.950 | 0.860 | 0.900 | |
| | Metaplastic | 0.920 | 0.960 | 0.940 | |
| | Parabasal | 0.990 | 0.980 | 0.990 | |
| | Superficial-Intermediate | 0.990 | 0.990 | 0.990 | |

---

## Repository Structure

```text
.
├── Codes/
│   ├── MainResNet50.ipynb                  # Standard & cost-sensitive fine-tuning (ResNet-50)
│   ├── MainMobileNet.ipynb                 # Standard & cost-sensitive fine-tuning (MobileNet)
│   ├── MaindenseNet.ipynb                  # Standard & cost-sensitive fine-tuning (DenseNet-169)
│   ├── MainVGG16.ipynb                     # Standard & cost-sensitive fine-tuning (VGG16)
│   ├── MainVGG19.ipynb                     # Standard & cost-sensitive fine-tuning (VGG19)
│   ├── Contrastivelearning_resnet.ipynb    # Supervised contrastive learning (ResNet-50)
│   ├── Contrastivelearning__mobilenet.ipynb# Supervised contrastive learning (MobileNet)
│   ├── Contrastivelearning_densenet.ipynb  # Supervised contrastive learning (DenseNet-169)
│   ├── Contrastivelearning__Vgg16.ipynb    # Supervised contrastive learning (VGG16)
│   ├── Contrastivelearning_vgg19.ipynb     # Supervised contrastive learning (VGG19)
│   ├── densenet__loss1.ipynb               # DenseNet custom loss experiment 1
│   ├── desnet_loss2.ipynb                  # DenseNet custom loss experiment 2
│   ├── xai.ipynb                           # Explainable AI visualizations (Grad-CAM, LIME, etc.)
│   └── requiremets.txt                     # Python dependencies
├── Dataset/
│   ├── DatasetPreprocessing.ipynb          # SIPaKMeD preprocessing, resizing, & augmentation
│   ├── FinalData/                          # Directory for processed train/val/test splits
│   └── README.md                           # Dataset source details
└── README.md
```

---

## Getting Started

### 1. Clone the Repository
```bash
git clone https://github.com/SriAarushAray/Cervical_cancer_classification-using-dl.git
cd Cervical_cancer_classification-using-dl
```

### 2. Set Up the Environment
Python 3.11 and GPU acceleration (CUDA) are recommended:
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r Codes/requiremets.txt
```

### 3. Prepare the Dataset
1. Download the **SIPaKMeD** dataset from [Kaggle](https://www.kaggle.com/datasets/prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed).
2. Run `Dataset/DatasetPreprocessing.ipynb` to resize images (`110×110`), create the train/validation/test splits, and generate augmented training samples.

### 4. Train & Evaluate Models
Launch Jupyter Notebook or JupyterLab and run any of the experiment notebooks under `Codes/`:
```bash
jupyter notebook
```
- **Fine-tuning / Cost-sensitive experiments**: `Codes/Main*.ipynb`
- **Supervised contrastive learning**: `Codes/Contrastivelearning_*.ipynb`
- **Explainability (Grad-CAM / LIME)**: `Codes/xai.ipynb`

---

## Authors

- **Shivam Kumar** — Dept. of Computer Science and Engineering, SRM University, AP, India (`shivam_kumar@srmap.edu.in`)
- **Piyusha Mukherjee** — Dept. of Computer Science and Engineering, SRM University, AP, India (`mukherjee_piyusha@srmap.edu.in`)
- **Akshat Gupta** — Dept. of Computer Science and Engineering, SRM University, AP, India (`akshat_gupta@srmap.edu.in`)
- **Sri Aarush Aray** — Dept. of Computer Science and Engineering, SRM University, AP, India (`sriaarush_aray@srmap.edu.in`)
- **Anil Carie Ch** — Dept. of Computer Science and Engineering, SRM University, AP, India (`anilcarie.c@srmap.edu.in`)
- **Chanchal Biswas** — Dept. of Computer Science and Engineering, SRM University, AP, India (`Chanchal_biswas@srmap.edu.in`)

---

## Citation

If you find this repository or paper useful in your research, please consider citing:

```bibtex
@inproceedings{kumar2026cervical,
  title     = {Cervical Cancer: Deep Learning Based Classification},
  author    = {Kumar, Shivam and Mukherjee, Piyusha and Gupta, Akshat and Aray, Sri Aarush and Carie Ch, Anil and Biswas, Chanchal},
  booktitle = {International Conference on Connected Intelligence for Industrial Applications (CI2A-2026)},
  year      = {2026},
  organization = {IEEE}
}
```
