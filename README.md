# AMFT-Net: Asymmetric Multimodal Fusion for RGB-D Tomato Segmentation

Official PyTorch implementation of **AMFT-Net**, a heterogeneity-aware asymmetric fusion network for RGB-D tomato segmentation in complex agricultural environments.

---

## 🔍 Overview

RGB-D segmentation in real-world agricultural scenes is challenging due to occlusion, illumination variation, and modality heterogeneity between RGB appearance and depth geometry. To address these issues, we propose **AMFT-Net**, which explicitly models modality heterogeneity and achieves an efficient balance between segmentation accuracy and computational cost.

---

## 🚀 Key Contributions

* **Heterogeneity-aware formulation**
  We formulate RGB-D tomato segmentation as a multimodal representation problem with explicit modality heterogeneity, highlighting the complementary roles of RGB appearance and depth geometric priors.

* **Asymmetric dual-branch encoder**
  Unlike conventional symmetric designs or fusion-stage asymmetry, we allocate different representational capacities to RGB and depth at the feature extraction stage, improving efficiency and reducing redundancy.

* **Global–local interaction mapping module**
  A channel-group-wise operator design enables joint modeling of:

  * global context
  * local details
  * information preservation
    This extends asymmetry from modality level to feature level.

* **CrossMamba interaction module**
  A state-space-based cross-modal interaction mechanism that progressively captures hierarchical RGB-D dependencies, especially effective under occlusion and overlap.

* **Progressive dual-attention decoder**
  Enhances structural recovery and boundary refinement for precise segmentation.

---

# 📦 Project Structure

```bash
AMFT-Net/
│
├── configs/                # Configuration files (YAML)
├── datasets/               # Dataset loaders
├── model/                 # Model definitions
├── utils/                  # Metrics, losses, logging
│
├── train.py
├── test.py
│
│
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

### 1. Create environment

```bash
conda create -n amft python=3.10
conda activate amft
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

---

## 📊 Dataset Preparation

Your dataset should be organized as follows:

```bash
datasets/
    train/
        rgb/
        depth/
        GT/
    val/
        rgb/
        depth/
        GT/
```

### Notes:

* `rgb/`: RGB images (e.g., `.jpg`, `.png`)
* `depth/`: aligned depth maps
* `GT/`: segmentation masks
* Filenames must be consistent across modalities

Example:

```bash
train/rgb/0001.png
train/depth/0001.png
train/GT/0001.png
```

---

## 🏋️ Training

```bash
python train.py
```
---

## 🧪 Evaluation

```bash
python test.py 
```

---

---

## 📈 Results

> AMFT-Net achieves a favorable balance between accuracy and efficiency compared to existing segmentation methods.

---

## 🔧 Configuration

We use **YAML-based configuration** for reproducibility.

Example:

```bash
configs/amft_rgbd.yaml
```

You can modify:

* model architecture
* training hyperparameters
* dataset paths

---


    