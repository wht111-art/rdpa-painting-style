# RDPA-Net
RDPA-Net: A Residual-Gated Dual-Branch Parallel Attention Framework for Painting Style Classification

# Project Overview
The project aims to construct an efficient painting style classification model using deep learning techniques. Built on a lightweight MobileNetV1 backbone, RDPA-Net introduces a dual-branch parallel attention module that combines ShuffleAttention and CBAM, fuses the two branches with L1-normalized learnable weights, and inserts the fused module through a residual gate. The residual gate preserves the feature distribution of the pretrained backbone and avoids the severe performance degradation caused by naive attention insertion. On the five-class Pandora18K subset, RDPA-Net achieves 88.91% accuracy and 89.65% Macro-F1 with only 3.50M parameters; on the full 18-class data, it achieves 68.93% accuracy.

# Project Structure
```
RDPA-Net/
├── model.py                         # Definition of RDPA-Net
├── train_general.py                 # Main script for model training
├── predict_single.py                # Model prediction script
├── requirements.txt                 # Python dependencies
├── LICENSE
├── splits/
│   └── art5_seed42.csv              # Fixed five-class split used in the paper
└── runs/
    └── pre100_branch_full/
        ├── best_model.pth           # Released weight file
        ├── results.json             # Class list and training configuration
        └── classification_report.txt
```
The Pandora18K images are not included in this repository. See the dataset section below.

# Core Technologies
__1. Dual-branch parallel attention__: ShuffleAttention captures grouped channel and spatial information, while CBAM captures channel and spatial attention; the two branches are connected in parallel and fused by L1-normalized learnable weights.

__2. Residual gate__: The fused attention output is inserted as `A(X) = X + gamma * (F(X) - X)`, where `gamma` is initialized to 0.1. This keeps the module close to an identity mapping at the beginning of training and enables safe insertion into the pretrained MobileNetV1 backbone.

__3. Lightweight MobileNetV1 backbone__: The model uses depthwise separable convolutions and inserts attention after the 1st–9th and 12th MobileNet blocks (10 positions in total), keeping the model at about 3.50M parameters.

__4. Fine-grained painting style classification__: The model is trained at 320×320 with label smoothing, MixUp, RandomResizedCrop, horizontal flip, rotation, ColorJitter, and RandomErasing for fine-grained style recognition.

# Recommended Environment
Python 3.10  
PyTorch == 2.6.0 (CUDA 11.8)  
torchvision == 0.21.0  
timm  
NVIDIA RTX 4070 Laptop GPU (tested)

Install PyTorch for your CUDA version first, then install the remaining dependencies:
```
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

# Dataset acquisition and structure
Pandora18K contains 18,038 painting images spanning 18 art styles. The five-class subset used in this work contains 5,497 images from Early Renaissance, Realism, Impressionism, Cubism, and Abstract art. Please download Pandora18K from the official dataset release associated with Florea et al. (2017); the images are not redistributed here.

The dataset should be organized in the following structure:
```
data/Pandora18K_5class/
├── 02_Early_Renaissance/
├── 08_Realism/
├── 09_Impressionism/
├── 14_Cubism/
└── 16_AbstractArt/
```
Each class folder contains the painting images of that style. The fixed training/validation/test assignment used in the paper is provided in `splits/art5_seed42.csv` (`path,split`, where `path` is relative to `data/Pandora18K_5class/`).

| Style | Training set | Validation set | Test set | Total |
|:------|------:|------:|------:|------:|
| Early Renaissance | 451 | 150 | 150 | 751 |
| Realism | 719 | 240 | 240 | 1,199 |
| Impressionism | 754 | 251 | 252 | 1,257 |
| Cubism | 736 | 245 | 246 | 1,227 |
| Abstract art | 638 | 213 | 212 | 1,063 |
| **Total** | **3,298** | **1,099** | **1,100** | **5,497** |

Note: the five-class and 18-class splits are image-level rather than artist-disjoint, so works by the same artist may appear in both training and test sets. This limitation is discussed in the paper.

# Model Training
Use the `train_general.py` script for model training. The default `--config art` expects the dataset at `data/Pandora18K_5class/`:
```
python train_general.py \
  --config art \
  --split-file splits/art5_seed42.csv \
  --pretrained \
  --img-size 320 \
  --epochs 100 \
  --batch-size 16 \
  --lr 1e-3 \
  --lr-backbone 1e-5 \
  --attn full \
  --attn-from 1 \
  --gamma-init 0.1 \
  --seed 42 \
  --out runs/pre100_branch_full
```
If the dataset is stored elsewhere, add `--data /path/to/Pandora18K_5class`.

During training, model weights and evaluation results are automatically saved to the output directory. After training, the model is evaluated on the test set.

To run inference with the released checkpoint:
```
python predict_single.py --run pre100_branch_full --image path/to/painting.jpg --en
```

# Training Parameter Description
| Initial learning rate (head/attention) | Initial learning rate (backbone) | Epoch | Batch size | Input size |
|:------|:------|:----:|-------:|-------:|
| 1e-3 | 1e-5 | 100 | 16 | 320×320 |

Optimizer: AdamW with weight decay 1e-4 and cosine annealing. Label smoothing is 0.1, dropout is 0.5, MixUp is 0.2, and the random seed is 42. The residual gate is initialized with `gamma_0 = 0.1`.

# Performance Evaluation
After training, the model is evaluated on the test set. The main results are:

| Setting | Classes | Accuracy | Macro-F1 | Parameters |
|:------|:----:|------:|------:|------:|
| Pretrained fine-tuning, 320×320 | 5 | 88.91% | 89.65% | 3.50M (3,497,711) |
| Pretrained fine-tuning, 320×320 | 18 | 68.93% | — | 3.50M (3,497,711) |

The reported 88.91% / 89.65% uses `Resize(320) + CenterCrop(320)`, no test-time augmentation, and evaluation batch size 32. `results.json` stores the training-time test result (88.82% / 89.54%, batch size 16); the difference is one borderline sample. Use batch size 32 when reproducing the paper number.

# References and contact information
The paper is in the submission stage and the BiBTeX citation format will be updated after official publication. It can be temporarily cited as:
```
@article{rdpa_net_2026,
  title={RDPA-Net: A Residual-Gated Dual-Branch Parallel Attention Framework for Painting Style Classification},
  author={[Author's name, to be added when published]},
  journal={[Journal name, to be supplemented after acceptance]},
  year={2026},
  note={Manuscript submitted for publication}
}
```

Dataset reference:
```
Florea C, Toca C and Gieske F. (2017) Artistic movement recognition by boosted fusion of color structure and topographic description, IEEE Winter Conference on Applications of Computer Vision (WACV 2017): 569-577.
```

# Contact Information
If you encounter code running issues or academic exchange needs, please contact:  
Email: wanghuiting@huuc.edu.cn  
GitHub Issue: Submit an issue directly in this repository
