# RDPA-Net

**A Residual-Gated Dual-Branch Parallel Attention Framework for Painting Style Classification**

This repository contains the official code and the main checkpoint for the paper:

> *A Dual-Branch Parallel Attention Framework Based on Improved MobileNetV1 for Painting Style Classification*

RDPA-Net combines ShuffleAttention and CBAM in parallel, fuses the two branches with L1-normalized learnable weights, and inserts the resulting module into a MobileNetV1 backbone through a residual gate.

## Highlights

- Lightweight MobileNetV1 backbone with dual-branch parallel attention.
- ShuffleAttention and CBAM branches fused by learnable, L1-normalized weights.
- Residual gate `A(X) = X + gamma * (F(X) - X)` for safe insertion into a pretrained backbone.
- 3.50M parameters; 88.91% accuracy / 89.65% Macro-F1 on the five-class Pandora18K subset; 68.93% on the full 18-class data.

## Repository structure

```
.
├── model.py                         # RDPA-Net architecture
├── train_general.py                 # training / evaluation entry point
├── predict_single.py                # single-image or directory inference
├── requirements.txt
├── splits/
│   └── art5_seed42.csv              # fixed five-class split used in the paper
└── runs/
    └── pre100_branch_full/
        ├── best_model.pth           # main checkpoint (about 14 MB)
        ├── results.json             # class list and training configuration
        └── classification_report.txt
```

## Environment

Tested with:

- Python 3.10
- PyTorch 2.6.0 + CUDA 11.8
- torchvision 0.21.0
- NVIDIA RTX 4070 Laptop GPU

Install PyTorch matching your CUDA version first, then the remaining dependencies:

```bash
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Dataset

The Pandora18K images are **not** included in this repository. Please download them from the official Pandora18K source and arrange the five-class subset as:

```
data/Pandora18K_5class/
├── 02_Early_Renaissance/
├── 08_Realism/
├── 09_Impressionism/
├── 14_Cubism/
└── 16_AbstractArt/
```

Each class directory should contain the corresponding painting images. The fixed training/validation/test assignment used in the paper is provided in `splits/art5_seed42.csv` (`path,split`, where `path` is relative to `data/Pandora18K_5class/`).

## Inference

```bash
python predict_single.py \
  --run pre100_branch_full \
  --image path/to/painting.jpg \
  --en
```

`predict_single.py` reads the model configuration and class names from `runs/pre100_branch_full/results.json`.

## Training

```bash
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

The training script uses ImageNet-pretrained MobileNetV1 weights loaded through `timm`; the attention modules and the classifier are initialized randomly.

## Evaluation protocol

The paper reports the five-class result with:

- `Resize(320) + CenterCrop(320)`
- no test-time augmentation
- evaluation batch size 32

`results.json` stores the training-time test result (88.82% / 89.54%, batch size 16). The paper's 88.91% / 89.65% is obtained with batch size 32; the difference is one borderline sample. Use batch size 32 when reproducing the paper number.

## Important limitation

The five-class and 18-class splits are **image-level**, not artist-disjoint. Works by the same artist may therefore appear in both training and test sets, so part of the learned evidence may reflect artist-level cues. See the paper's limitations section for details.

## Citation

Please cite the paper when using this code or checkpoint:

```bibtex
@article{rdpa_net_2026,
  title   = {RDPA-Net: A Residual-Gated Dual-Branch Parallel Attention Framework for Painting Style Classification},
  author  = {[Author's name, to be added when published]},
  journal = {[Journal name, to be supplemented after acceptance]}
  year    = {2026},
  note={Manuscript submitted for publication}  
}
```

# Contact Information

If you encounter code running issues or academic exchange needs, please contact:  
Email:wanghuiting@huuc.edu.cn 
GitHub Issue：Submit an issue directly in this warehouse
