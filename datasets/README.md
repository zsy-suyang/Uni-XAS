# Uni-XAS Benchmark Dataset

The curated Uni-XAS benchmark comprises **328,839 paired structure–spectrum samples** spanning **43 K-edge absorber elements**, split 80/20 (absorber-stratified) into training (`train.lmdb`, 263,072 samples) and held-out evaluation (`valid.lmdb`, 65,767 samples) sets.

## Download

The full LMDB splits and normalization metadata are hosted on Hugging Face:

- **Dataset Repository:** [zsysuyang/Uni-XAS-dataset](https://huggingface.co/datasets/zsysuyang/Uni-XAS-dataset)

```bash
huggingface-cli download zsysuyang/Uni-XAS-dataset \
    --repo-type dataset \
    --local-dir ./datasets
```

## Expected Directory Layout

```text
datasets/
├── Energy_Ele_Norm.csv                 # Element-wise E0 normalization bounds (43 elements)
├── local_structure_by_dis_5/
│   ├── dict.txt                        # Atom token vocabulary
│   ├── train.lmdb                      # 263,072 training pairs
│   └── valid.lmdb                      # 65,767 held-out evaluation pairs
└── README.md
```

## Spectral Representation & 128-Point Energy Grid

Each LMDB entry stores a Python `dict` with keys:
- `atoms`: list of element symbols (index `0` is the absorbing atom; 5 Å local cluster).
- `coordinates`: `(N, 3)` Cartesian coordinates in Å.
- `atoms_target`: `129`-dimensional target vector $\mathbf{Y} = [\tilde{E}_0, I_0, I_1, \dots, I_{127}]$:
  - `atoms_target[0]` ($\tilde{E}_0 \in [0, 1]$): element-wise min–max normalized physical energy anchor $E_0$ (eV). Restore to physical eV via `Energy_Ele_Norm.csv`:

    $$
    E_0 = \tilde{E}_0 \cdot (\mathrm{Max\_X} - \mathrm{Min\_X}) + \mathrm{Min\_X}
    $$

  - `atoms_target[1:129]` ($\mathbf{I} \in \mathbb{R}^{128}$): non-normalized absolute absorption intensity profile.
  - **Energy grid:** Raw FEFF9 K-edge XANES spectra are linearly interpolated onto 256 uniform points over $[E_0,\; E_0 + 55.0\text{ eV}]$ with uniform spacing $\Delta E = \frac{55.0}{255} \approx 0.215686\text{ eV}$. The 128-point near-edge window retains the first 128 grid points ($[E_0,\; E_0 + 27.3922\text{ eV}]$):

    $$
    E_k = E_0 + k \cdot \frac{55.0}{255}\text{ eV}, \qquad k = 0, 1, \dots, 127
    $$
- `atoms_target_mask`: `(N,)` integer mask.
- `absorbing_atom_type`: absorbing element symbol (e.g., `"Fe"`, `"O"`, `"Co"`).

> **Split Naming Note:** The held-out evaluation split is stored under the filename `valid.lmdb` to remain compatible with the underlying Uni-Core / Uni-Mol data loader. It corresponds to the fixed 20% held-out evaluation set reported in the paper.
