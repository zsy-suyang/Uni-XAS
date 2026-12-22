<div align="center">

# Uni-XAS: Alignment-Driven Bidirectional Multimodal Learning for X-ray Absorption Spectroscopy

Suyang Zhong, Yuhao Zhao, Boying Huang, Fanjie Xu, Pengwei Xu, Haoyi Tao, Xi Fang, Jun Cheng\*, Fujie Tang\* (\* indicates corresponding authors)

[![arXiv](https://img.shields.io/badge/arXiv-2607.20906-b31b1b?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2607.20906)
[![Conference](https://img.shields.io/badge/ACM%20MM-2026-4A90D9?style=flat-square)](https://arxiv.org/abs/2607.20906)
[![HF Weights](https://img.shields.io/badge/Weights-Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/zsysuyang/Uni-XAS)
[![HF Dataset](https://img.shields.io/badge/Dataset-Hugging%20Face-FFD21E?style=flat-square&logo=huggingface&logoColor=000)](https://huggingface.co/datasets/zsysuyang/Uni-XAS-dataset)
[![License](https://img.shields.io/badge/License-Apache%202.0-green?style=flat-square)](LICENSE)

</div>

---

This is the **official code repository** for *Uni-XAS: Alignment-Driven Bidirectional Multimodal Learning for X-ray Absorption Spectroscopy* (accepted by **ACM MM 2026**).

## 📖 Overview

![Uni-XAS Framework](images/model-xas.png)

**Uni-XAS** is a unified multimodal benchmark and bidirectional learning framework bridging 1D continuous X-ray absorption near-edge structure (XANES) spectra and absorber-centered 3D local atomic environments. Built upon a shared $\ell_2$-normalized latent interface trained via cross-modal alignment, Uni-XAS integrates three coupled modules:

| Module | Description |
|--------|-------------|
| **XASLip** | Cross-modal alignment coupling a physics-aware spectral encoder with dual-stream matching and absorber-aware manifold regularization for fine-grained bidirectional retrieval |
| **Uni-XAS Forward** | Anchored absolute-spectrum prediction ($E_0$ + non-normalized intensity $\mathbf{I}$) via retrieval-augmented cross-attention decoding and latent manifold consistency |
| **Uni-XAS Inverse (PR-Flow)** | Composition-conditional 3D local-coordinate generation via Permutation-Rectified Flow Matching (type-wise optimal transport) with retrieval-conditioned latent prototypes |

Pretrained weights and the standardized benchmark dataset (328,839 structure–spectrum pairs across 43 K-edge absorber elements) are hosted on Hugging Face:
- **Model Checkpoints:** [zsysuyang/Uni-XAS](https://huggingface.co/zsysuyang/Uni-XAS)
- **Benchmark Dataset:** [zsysuyang/Uni-XAS-dataset](https://huggingface.co/datasets/zsysuyang/Uni-XAS-dataset)

---

## 🗞️ News

| Date | Update |
|------|--------|
| 🛠️ **2026.12.22** | Completed full codebase release (all model modules, self-contained evaluation suite, shell scripts, `Energy_Ele_Norm.csv`, and exact 128-point energy-grid specification) and updated verified checkpoints on [Hugging Face](https://huggingface.co/zsysuyang/Uni-XAS) |
| 📄 **2026.07.23** | 🎉 Paper accepted by **ACM MM 2026** and published on [arXiv (2607.20906)](https://arxiv.org/abs/2607.20906) |
| 🎞️ **2026.07.23** | Benchmark dataset and initial model checkpoints released on [Hugging Face](https://huggingface.co/zsysuyang/Uni-XAS) |
| 🏷️ **2026.07.22** | Initial code repository released on [GitHub](https://github.com/zsy-suyang/Uni-XAS) |

---

## ⚙️ Installation

### 1. Create and activate conda environment

```bash
conda create -n unixas python=3.10 -y
conda activate unixas
```

### 2. Install dependencies

```bash
# 2.1 Install PyTorch with CUDA support (adjust CUDA version to match your environment)
pip install torch==2.0.0+cu118 torchvision==0.15.1+cu118 torchaudio==2.0.1+cu118 \
    --index-url https://download.pytorch.org/whl/cu118

# 2.2 Install Uni-Core
git clone https://github.com/dptech-corp/Uni-Core.git
cd Uni-Core
python setup.py install
cd ..

# 2.3 Clone Uni-XAS and install remaining dependencies
git clone https://github.com/zsy-suyang/Uni-XAS.git
cd Uni-XAS
pip install -r requirements.txt
```

Detailed installation instructions for other PyTorch / CUDA versions of `unicore` can be found at [Uni-Core](https://github.com/dptech-corp/Uni-Core).

### 3. Download dataset and pretrained weights

All benchmark splits, element-wise normalization metadata, and model checkpoints are available on Hugging Face:

```bash
# Download the Uni-XAS benchmark dataset (~1.3 GB)
huggingface-cli download zsysuyang/Uni-XAS-dataset \
    --repo-type dataset \
    --local-dir ./datasets

# Download pretrained backbone and trained Uni-XAS checkpoints (~3.7 GB)
huggingface-cli download zsysuyang/Uni-XAS \
    --repo-type model \
    --local-dir ./weights
```

---

## 📁 Repository Structure

After downloading the dataset and checkpoints, organize the repository as follows:

```text
Uni-XAS/
├── config/
│   ├── xaslip.yml                      # Stage 1: XASLip cross-modal alignment config
│   ├── forward.yml                     # Stage 2: Forward anchored-spectrum prediction config
│   └── inverse.yml                     # Stage 2: Inverse PR-Flow generation config
├── datasets/
│   ├── Energy_Ele_Norm.csv             # Element-wise E0 normalization bounds (43 elements)
│   ├── local_structure_by_dis_5/       # Benchmark LMDB splits (downloaded from Hugging Face)
│   │   ├── dict.txt                    # Atom token vocabulary
│   │   ├── train.lmdb                  # 263,072 training pairs
│   │   └── valid.lmdb                  # 65,767 held-out evaluation pairs
│   └── README.md
├── images/
│   └── model-xas.png                   # Framework overview figure
├── models/
│   ├── flow_transformer.py             # E(3)-equivariant flow decoder (PR-Flow)
│   ├── forward_rag.py                  # Retrieval-augmented forward decoder & direct baseline
│   ├── inverse_diffusion.py            # PR-Flow inverse structure generator
│   ├── latent_module.py                # Retrieval-conditioned latent module
│   ├── physics_local_encoder.py        # Local geometric physics encoder
│   ├── spec_encoder.py                 # Physics-aware spectral encoder
│   ├── structure_encoder.py            # 3D geometric Transformer structure encoder
│   ├── xas_clip_vanilla.py             # CLIP InfoNCE baseline
│   ├── xas_lip_core.py                 # XASLip cross-modal alignment model
│   ├── xas_siglip.py                   # SigLIP baseline
│   └── xas_siglip2.py                  # SigLIP2 dual-stream baseline
├── scripts/
│   ├── train_xaslip.sh                 # Stage 1 training script
│   ├── train_forward.sh                # Stage 2 forward training script
│   ├── train_inverse.sh                # Stage 2 inverse training script
│   ├── eval_xaslip.sh                  # XASLip retrieval evaluation script
│   ├── eval_forward.sh                 # Forward prediction evaluation script
│   └── eval_inverse.sh                 # Inverse generation evaluation script
├── testing/
│   ├── clip_eval_helper.py             # Shared retrieval evaluation utilities
│   ├── xaslip_test.py                  # Bidirectional retrieval evaluation (Table 1)
│   ├── forward_test.py                 # Forward prediction evaluation & plotting (Table 2)
│   └── inverse_test.py                 # Inverse PR-Flow evaluation & plotting (Table 3)
├── training/
│   └── train.py                        # Unified three-stage training engine (DDP-ready)
├── uninmr/                             # 3D crystal Transformer backbone & LMDB datasets
├── utils/                              # Dataloader wrapper and dictionary helpers
├── weights/                            # Downloaded from Hugging Face (zsysuyang/Uni-XAS)
│   ├── pretraining_inorganic_crystal.pt
│   ├── pretraining_inorganic_crystal.txt
│   ├── xaslip/
│   │   ├── best_score.pth
│   │   └── best_loss.pth
│   ├── forward/
│   │   ├── best_score.pth
│   │   └── best_loss.pth
│   └── inverse/
│       ├── best_score.pth
│       └── best_loss.pth
├── main.py                             # Unified training entry point
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 📊 Benchmark Dataset & Spectral Protocol

The Uni-XAS benchmark contains **328,839** paired 3D absorber-centered local structures (5 Å cutoff) and 1D K-edge XANES spectra across **43 absorber elements**, partitioned with an absorber-stratified 80/20 split (`train.lmdb`: 263,072 samples; `valid.lmdb`: 65,767 held-out evaluation samples).

### Target Format & 128-Point Energy Grid

Each sample stores a 129-dimensional spectral target $\mathbf{Y} = [\tilde{E}_0,\; I_0, I_1, \dots, I_{127}]$:

1. **Energy Anchor $E_0$ (`atoms_target[0]`):** Stored as an element-wise min–max normalized scalar $\tilde{E}_0 \in [0, 1]$. Physical energy in electronvolts (eV) is restored using `datasets/Energy_Ele_Norm.csv`:

   $$
   E_0 = \tilde{E}_0 \cdot (\mathrm{Max\_X} - \mathrm{Min\_X}) + \mathrm{Min\_X}
   $$

2. **Absolute Intensity Profile (`atoms_target[1:129]`):** Non-normalized absorption cross-section $\mathbf{I} \in \mathbb{R}^{128}$ preserving physical scale across elements and coordination environments.

3. **128-Point Energy Grid:** Raw FEFF9 spectra are linearly interpolated onto 256 uniform grid points over $[E_0,\; E_0 + 55.0\text{ eV}]$ (step size $\Delta E = \frac{55.0}{255} \approx 0.215686\text{ eV}$). The 128-point near-edge XANES profile retains the first 128 grid points ($[E_0,\; E_0 + 27.3922\text{ eV}]$):

   $$
   E_k = E_0 + k \cdot \frac{55.0}{255}\text{ eV}, \qquad k = 0, 1, \dots, 127
   $$

   All quantitative benchmark metrics (`MAE(E0)`, `MSE(E0)`, `MAE(I)`, `MSE(I)`, `R²(I)`, retrieval, and inverse geometry metrics) operate directly on index-aligned $\mathbf{I}$ and denormalized $E_0$ (eV).

> **Split Naming Note:** The held-out 20% evaluation split is named `valid.lmdb` for compatibility with the Uni-Core data loader and corresponds to the fixed evaluation split reported across all tables in the paper.

---

## 🚀 Usage

### Evaluation (Reproducing Paper Results)

> **Self-Contained Inference Checkpoints:** Both `weights/forward/best_score.pth` and `weights/inverse/best_score.pth` embed their frozen Stage-1 structure and spectrum encoders inside the checkpoint file. Therefore, evaluating forward prediction or inverse generation does **not** require passing a separate Stage-1 checkpoint.

#### 1. Cross-Modal Retrieval (`XASLip`)

```bash
bash scripts/eval_xaslip.sh
```

Or run directly with custom flags (e.g., evaluating a single absorber element such as `Fe`):

```bash
python testing/xaslip_test.py \
    --config config/xaslip.yml \
    --checkpoint weights/xaslip/best_score.pth \
    --retrieval-modes global,within_absorber,within_absorber_same_node \
    --output-dir outputs/eval_xaslip
```

#### 2. Forward Anchored Absolute-Spectrum Prediction

```bash
bash scripts/eval_forward.sh
```

Or run directly (omit `--no-vis` to also export structure–spectrum visualizations):

```bash
python testing/forward_test.py \
    --config config/forward.yml \
    --checkpoint weights/forward/best_score.pth \
    --energy-csv datasets/Energy_Ele_Norm.csv \
    --split valid \
    --batch-size 256 \
    --bank-batch-size 256 \
    --output-dir outputs/eval_forward \
    --no-vis
```

#### 3. Inverse PR-Flow 3D Local-Structure Generation

```bash
bash scripts/eval_inverse.sh
```

Or run directly (add `--show-vis --vis-count 30` to render 3D structure comparisons):

```bash
python testing/inverse_test.py \
    --config config/inverse.yml \
    --checkpoint weights/inverse/best_score.pth \
    --energy-csv datasets/Energy_Ele_Norm.csv \
    --split valid \
    --batch-size 64 \
    --bank-batch-size 256 \
    --sample-steps 150 \
    --num-hypotheses 5 \
    --output-dir outputs/eval_inverse
```

---

### Training

Uni-XAS follows a progressive three-stage training pipeline. All training scripts support single-GPU execution by default and multi-GPU DDP via `NPROC=<num_gpus>`.

#### Stage 1: Train XASLip Alignment

```bash
# Single GPU
bash scripts/train_xaslip.sh

# Multi-GPU (e.g., 4 GPUs)
NPROC=4 bash scripts/train_xaslip.sh
```

#### Stage 2 (Forward): Train Anchored Absolute-Spectrum Predictor

Update `rag.clip_checkpoint` in `config/forward.yml` if using a newly trained Stage-1 checkpoint (defaults to `./weights/xaslip/best_score.pth`):

```bash
NPROC=4 bash scripts/train_forward.sh
```

#### Stage 2 (Inverse): Train PR-Flow Generator

Update `inverse.clip_checkpoint` in `config/inverse.yml` if using a newly trained Stage-1 checkpoint (defaults to `./weights/xaslip/best_score.pth`):

```bash
NPROC=4 bash scripts/train_inverse.sh
```

---

## 📈 Main Results

### Bidirectional Cross-Modal Retrieval (Table 1)

| Method | S2P R@1 ↑ | S2P R@5 ↑ | S2P R@10 ↑ | S2P MRR ↑ | P2S R@1 ↑ | P2S R@5 ↑ | P2S R@10 ↑ | P2S MRR ↑ |
|--------|-----------|-----------|------------|-----------|-----------|-----------|------------|-----------|
| CLIP | 0.2726 | 0.6304 | 0.7672 | 0.4324 | 0.2897 | 0.6604 | 0.7893 | 0.4534 |
| SigLIP | 0.3113 | 0.6661 | 0.7818 | 0.4682 | 0.3064 | 0.6699 | 0.7894 | 0.4672 |
| SigLIP2 | 0.3171 | 0.6826 | 0.7993 | 0.4780 | 0.3108 | 0.6807 | 0.8022 | 0.4737 |
| **XASLip (Ours)** | **0.3800** | **0.7435** | **0.8483** | **0.5387** | **0.3815** | **0.7490** | **0.8526** | **0.5423** |

### Forward Anchored Absolute-Spectrum Prediction (Table 2)

| Method | MAE($E_0$, eV) ↓ | MSE($E_0$, eV²) ↓ | MAE($\mathbf{I}$) ↓ | MSE($\mathbf{I}$) ↓ | $R^2(\mathbf{I})$ ↑ |
|--------|------------------|-------------------|---------------------|---------------------|---------------------|
| OmniXAS | 0.8032 | 1.1805 | 0.1546 | 0.1241 | 0.8600 |
| XAStruct | 0.3981 | 0.3139 | 0.1332 | 0.1101 | 0.8813 |
| CGXAS | 0.5032 | 0.4637 | 0.1267 | 0.1025 | 0.8899 |
| Uni-XAS (w/o RAG) | 0.1295 | 0.0489 | 0.1200 | 0.1083 | 0.8995 |
| **Uni-XAS (Full)** | **0.0896** | **0.0238** | **0.1139** | **0.1006** | **0.9067** |

### Inverse Composition-Conditional 3D Generation (Table 3)

| Method | OT-RMSD$_{\text{Exp}}$ (Å) ↓ | Best-of-5 OT-RMSD (Å) ↓ | RDF-L1$_{\text{Exp}}$ ↓ | Best-of-5 RDF-L1 ↓ |
|--------|------------------------------|-------------------------|-------------------------|--------------------|
| EDM | 2.5405 | 2.3023 | 0.6051 | 0.5532 |
| DiffCSP-PP | 3.4815 | 2.6976 | 0.5343 | 0.4325 |
| FlowMol3 | 2.4403 | 2.2424 | 0.5279 | 0.4609 |
| IDFlow | 2.2323 | 2.0498 | 0.6817 | 0.6254 |
| Uni-XAS (w/o RAG) | 2.0306 | 1.7668 | 0.4662 | 0.4078 |
| **Uni-XAS (Full)** | **2.0222** | **1.7510** | **0.4569** | **0.3968** |

---

## 📜 Citation

If you find **Uni-XAS** useful in your research, please cite:

```bibtex
@misc{zhong2026unixasalignmentdrivenbidirectionalmultimodal,
  title={Uni-XAS: Alignment-Driven Bidirectional Multimodal Learning for X-ray Absorption Spectroscopy},
  author={Suyang Zhong and Yuhao Zhao and Boying Huang and Fanjie Xu and Pengwei Xu and Haoyi Tao and Xi Fang and Jun Cheng and Fujie Tang},
  year={2026},
  eprint={2607.20906},
  archivePrefix={arXiv},
  primaryClass={cond-mat.mtrl-sci},
  url={https://arxiv.org/abs/2607.20906}
}
```

---

## ⚖️ License

This project is licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for full details.

---

## 📬 Contact

For questions, bug reports, or collaboration inquiries, please open a [GitHub Issue](https://github.com/zsy-suyang/Uni-XAS/issues) or contact the corresponding authors:
- Fujie Tang: [tangfujie@xmu.edu.cn](mailto:tangfujie@xmu.edu.cn)
- Jun Cheng: [chengjun@xmu.edu.cn](mailto:chengjun@xmu.edu.cn)

---

<div align="center">
<sub>
State Key Laboratory of Physical Chemistry of Solid Surfaces · Xiamen University
</sub>
</div>
