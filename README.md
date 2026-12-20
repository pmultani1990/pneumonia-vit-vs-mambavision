# Pneumonia Detection: Vision Transformer vs MambaVision

Detecting pneumonia in children's chest X-rays by fine-tuning two pretrained models, a **Vision Transformer (DeiT-Small)** and **MambaVision-T**, and comparing them fairly on the same data. Everything runs on **Google Colab** with a free T4 GPU.

This repository is a capstone teaching project: each notebook is written step by step, with simple code and a visualization at each step.

## The problem

Pneumonia is a leading cause of death in young children, and chest X-rays are a key tool to confirm it. Reading X-rays needs trained radiologists, who are in short supply in many places. The goal is a model that classifies a chest X-ray as **NORMAL** or **PNEUMONIA**, so that suspicious X-rays can be flagged and checked by a doctor first. The model is a helper, not a replacement for the doctor.

## Notebooks

| # | Notebook | What it covers | Open |
|---|---|---|---|
| 1 | `01_Problem_Statement.ipynb` | Problem, dataset, objectives, research questions, metrics (no code to run) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pmultani1990/pneumonia-vit-vs-mambavision/blob/main/notebooks/01_Problem_Statement.ipynb) |
| 2 | `02_ViT_Pneumonia.ipynb` | Data pipeline, fine-tuning a pretrained ViT, evaluation | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pmultani1990/pneumonia-vit-vs-mambavision/blob/main/notebooks/02_ViT_Pneumonia.ipynb) |
| 3 | `03_MambaVision_Pneumonia.ipynb` | Fine-tuning MambaVision-T and comparing it with the ViT | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/pmultani1990/pneumonia-vit-vs-mambavision/blob/main/notebooks/03_MambaVision_Pneumonia.ipynb) |

Run them in order: notebook 3 loads the best ViT saved by notebook 2 for the final comparison.

## Dataset

**Chest X-Ray Images (Pneumonia)**, Kermany et al., *Cell* 2018: 5,856 front-view chest X-rays of children aged 1–5 from Guangzhou Women and Children's Medical Center.

Download it from Kaggle: https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia

| Folder | NORMAL | PNEUMONIA |
|---|---|---|
| train | 1,341 | 3,875 |
| test | 234 | 390 |

The dataset is **not** included in this repository.

## How to run

1. Download the dataset from Kaggle and upload the `train` and `test` folders to your Google Drive at:
   `MyDrive/AIT_Projects/Capstone_Project/Chest_X_Ray/`
2. Open notebook 2 in Colab and choose **Runtime › Change runtime type › T4 GPU**.
3. Run the cells from Step 1. The notebook mounts Drive, resizes the X-rays once to Colab's local disk, and saves checkpoints and results to `Capstone_Project/results/` on Drive, so training can resume after a disconnect.
4. Then run notebook 3 the same way.

## Method

- **Images:** resized once (shorter side 256), then random crop to 224 × 224, small rotation and brightness changes for training. No horizontal flip.
- **Split:** the training folder is split 85 / 15 into train (4,295) and validation (921), stratified, with a fixed seed. Kaggle's tiny `val/` folder is not used.
- **Class imbalance:** weighted cross-entropy loss (NORMAL 1.945, PNEUMONIA 0.673).
- **Training:** AdamW, learning rate 1e-4, weight decay 0.05, 20 epochs, validation every 4 epochs, best model chosen by validation macro-F1.
- **Same recipe for both models**, so the comparison is fair. The test set is used only once, at the end.

| Model | Pretrained on | Weights |
|---|---|---|
| ViT: `deit_small_patch16_224` (timm) | ImageNet-1k | 21.7M |
| MambaVision-T (NVIDIA) | ImageNet-1k | 31.2M |

## Results (test set, 624 X-rays)

| Metric | ViT (DeiT-S) | MambaVision-T |
|---|---|---|
| Accuracy | 0.875 | **0.909** |
| Balanced accuracy | 0.834 | **0.878** |
| Macro-F1 | 0.855 | **0.897** |
| AUROC | **0.977** | 0.972 |
| Sensitivity (pneumonia found) | 0.997 | **1.000** |
| Specificity (normal cleared) | 0.671 | **0.756** |
| Test-set time on T4 | **2.8 s** | 5.5 s |

**Takeaway:** both models find almost every pneumonia case. MambaVision makes fewer false alarms on healthy children, but it is about twice as slow here.

**Limitations:** one training run per model (no repeated seeds); one hospital and young children only; the test set is harder than the validation set. In this Colab setup, MambaVision uses a plain-PyTorch version of Mamba's scan step instead of NVIDIA's fast CUDA kernel, which makes its timing slower than it would be with the official kernel.

## Notes on MambaVision installation

The default `pip install mambavision` pins older versions of `timm`, `transformers` and `mamba-ssm` and tries to compile CUDA code. The notebook avoids this by installing `mambavision` with `--no-deps` and providing a small pure-PyTorch replacement for `selective_scan_fn`, based on the reference implementation in `mamba-ssm`. Pretrained weights are downloaded from Hugging Face (`nvidia/MambaVision-T-1K`).

## Credits and licenses

- Dataset: Kermany, D. S. et al. (2018). *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning.* Cell, 172(5).
- ViT: Dosovitskiy, A. et al. (2021). *An Image is Worth 16x16 Words.* ICLR. DeiT: Touvron, H. et al. (2021). ICML. Implementation and weights from [timm](https://github.com/huggingface/pytorch-image-models).
- Mamba: Gu, A. & Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.*
- MambaVision: Hatamizadeh, A. & Kautz, J. (2025). *MambaVision: A Hybrid Mamba-Transformer Vision Backbone.* CVPR. **MambaVision code and weights are under the NVIDIA Source Code License-NC (non-commercial use only).** This repository does not include NVIDIA's code; the notebook installs it from PyPI.

This project is for teaching and research only. It is not a medical device and must not be used to diagnose patients.
