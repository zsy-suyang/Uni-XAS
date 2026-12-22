"""
Example:
    python testing/inverse_test.py \
      --config config/inverse.yml \
      --checkpoint weights/inverse/best_score.pth \
      --output-dir outputs/eval_inverse \
      --split valid --sample-steps 150 --num-hypotheses 5
"""

import argparse
import csv
import json
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import torch
import torch.nn as nn
import yaml
from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors
from matplotlib import font_manager
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm

# Keep project imports available when running from repo root.
sys.path.append(os.getcwd())
from models.inverse_diffusion import XASInverseDiffusion
from models.spec_encoder import SPTSpecEncoder
from models.structure_encoder import SPTStructureEncoder


ARIAL_TTF_PATH = "arial.ttf"
# Raw FEFF9 spectra are interpolated onto 256 uniform points over [E0, E0 + 55.0 eV]
# (step = 55.0 / 255.0 eV); the 128-point near-edge XANES window retains the first 128 points.
SPECTRUM_RAW_WINDOW_EV = 55.0
SPECTRUM_RAW_POINTS = 256
SPECTRUM_STEP_EV = SPECTRUM_RAW_WINDOW_EV / (SPECTRUM_RAW_POINTS - 1)
SPECTRUM_WINDOW_EV = SPECTRUM_STEP_EV * 127.0


@dataclass
class VisCase:
    sample_id: int
    formula: str
    absorber: str
    atoms: List[str]
    spectrum: np.ndarray
    e0_anchor_ev: float
    gt_coord: np.ndarray
    pred_coord: np.ndarray
    rdf_l1: float
    rmsd: float


def serialize_vis_case(c: VisCase) -> dict:
    return {
        "sample_id": int(c.sample_id),
        "formula": str(c.formula),
        "absorber": str(c.absorber),
        "num_atoms": len(c.atoms),
        "e0_anchor_ev": float(c.e0_anchor_ev),
        "rdf_l1": float(c.rdf_l1),
        "rmsd": float(c.rmsd),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate inverse diffusion model with Permutation-Invariant metrics and conditional visualization."
    )
    parser.add_argument("--config", type=str, default="config/inverse.yml")
    parser.add_argument("--checkpoint", type=str, default="weights/inverse/best_score.pth")
    parser.add_argument("--output-dir", type=str, default="outputs/eval_inverse")
    parser.add_argument("--split", type=str, default="valid")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--bank-batch-size", type=int, default=256)
    parser.add_argument("--bank-max-samples", type=int, default=0)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--sample-steps", type=int, default=150)
    parser.add_argument("--num-hypotheses", type=int, default=5)
    parser.add_argument("--disable-sampling-metrics", action="store_true")
    parser.add_argument("--show-vis", action="store_true", help="Generate qualitative plots first.")
    parser.add_argument("--vis-count", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--energy-csv",
        type=str,
        default="datasets/Energy_Ele_Norm.csv",
        help="CSV containing Element,Min_X,Max_X for E0 denormalization.",
    )
    # Optional robustness evaluation controls (spectral noise/shift & composition perturbation)
    parser.add_argument("--spec-noise-sigma", type=float, default=0.0,
                        help="Add Gaussian noise to input spectrum intensities (fraction of peak intensity).")
    parser.add_argument("--spec-shift-norm", type=float, default=0.0,
                        help="Shift normalized E0 anchor (in normalized [0,1] units). For element-wise denorm range "
                             "(~5000 eV span / 50 eV per unit), 0.01 corresponds to ~0.5 eV.")
    parser.add_argument("--comp-noise", type=int, default=0,
                        help="Composition relaxation: drop +/-N atoms (uses absolute value) at random from non-absorber atoms.")
    parser.add_argument("--log-retrieval-fallback", action="store_true",
                        help="Track fraction of test samples that trigger retrieval fallback "
                             "(mean similarity < retrieval_conf_threshold).")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def set_plot_style() -> None:
    font_name = None
    if os.path.exists(ARIAL_TTF_PATH):
        try:
            font_manager.fontManager.addfont(ARIAL_TTF_PATH)
            font_name = font_manager.FontProperties(fname=ARIAL_TTF_PATH).get_name()
        except Exception as exc:
            print(f"[WARN] Failed to load optional font '{ARIAL_TTF_PATH}': {exc}")
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 450,
        "font.family": "sans-serif",
        "font.sans-serif": [font_name, "DejaVu Sans"] if font_name else ["DejaVu Sans"],
        "axes.titlesize": 12,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.linewidth": 1.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("train", {})
    cfg["train"].setdefault("seed", 42)
    return cfg


def restore_energy_from_norm(norm_val, element: str, ele_energy_dict: Dict[str, Tuple[float, float]]) -> float:
    if torch.is_tensor(norm_val):
        norm_val = norm_val.item()
    if element not in ele_energy_dict:
        raise ValueError(f"Element '{element}' not found in energy range dictionary.")
    min_x, max_x = ele_energy_dict[element]
    return float(norm_val) * (float(max_x) - float(min_x)) + float(min_x)


def load_element_energy_dict(csv_path: str) -> Dict[str, Tuple[float, float]]:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Energy csv not found: {csv_path}")
    mapping: Dict[str, Tuple[float, float]] = {}
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ele = str(row.get("Element", "")).strip()
            if not ele:
                continue
            mapping[ele] = (float(row["Min_X"]), float(row["Max_X"]))
    if not mapping:
        raise ValueError(f"No valid energy rows in csv: {csv_path}")
    return mapping


def parse_bool(value, default=False):
    if isinstance(value, bool): return value
    if isinstance(value, (int, float)): return bool(value)
    if isinstance(value, str):
        if value.strip().lower() in {"1", "true", "yes", "y", "on", "ture"}: return True
        if value.strip().lower() in {"0", "false", "no", "n", "off"}: return False
    return bool(default)


def resolve_checkpoint_path(path_like: str) -> str:
    p = Path(path_like)
    if p.is_file() and p.suffix == ".pth": return str(p)
    if p.is_file() and p.name.endswith("result.txt"):
        for c in [p.parent / "best_loss.pth", p.parent / "best_score.pth", p.parent / "rmsd_ot_best.pth"]:
            if c.exists(): return str(c)
    if p.is_dir():
        for c in [p / "rmsd_ot_best.pth", p / "best_loss.pth", p / "best_score.pth"]:
            if c.exists(): return str(c)
    raise FileNotFoundError(f"Checkpoint not found: {path_like}")


def move_to_device(obj, device: torch.device):
    if torch.is_tensor(obj): return obj.to(device)
    if isinstance(obj, dict): return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list): return [move_to_device(v, device) for v in obj]
    return obj


def perturb_batch_spectrum_(batch, noise_sigma: float, shift_norm: float, generator: torch.Generator) -> None:
    """In-place perturbation of input spectrum (anchor + intensity) for sim-to-real tests.
    Spec layout follows the unified target Y = [E0_norm, I_128]."""
    if noise_sigma <= 0.0 and abs(shift_norm) <= 0.0:
        return
    spec = batch["target"]["finetune_target"]
    if spec.dim() == 3 and spec.shape[-1] == 1:
        spec_view = spec.squeeze(-1)
    else:
        spec_view = spec
    intensity = spec_view[..., 1:]
    if noise_sigma > 0.0:
        peak = intensity.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6)
        noise = torch.randn(intensity.shape, generator=generator, device=intensity.device,
                            dtype=intensity.dtype) * (noise_sigma * peak)
        intensity.add_(noise)
    if abs(shift_norm) > 0.0:
        spec_view[..., 0].add_(shift_norm)


def perturb_batch_composition_(batch, drop_k: int, pad_idx: int, real_atom_id_mask: torch.Tensor) -> None:
    """In-place composition relaxation: drop |drop_k| non-absorber atoms per sample (set to pad).
    The absorber sits at the first valid atom position by construction (SI Sec.~B); we never drop it."""
    if int(drop_k) == 0:
        return
    k_abs = max(1, int(abs(drop_k)))
    tokens = batch["net_input"]["src_tokens"]
    coords = batch["net_input"]["src_coord"]
    distance = batch["net_input"].get("src_distance", None)
    bsz, n = tokens.shape[0], tokens.shape[1]
    for b in range(bsz):
        ids = tokens[b]
        real = real_atom_id_mask[ids.clamp(min=0)].clone()
        real = real & (ids != pad_idx)
        idxs = torch.nonzero(real, as_tuple=False).view(-1).tolist()
        # Drop from the tail (non-absorber neighbors); keep at least 3 atoms for OT-RMSD validity.
        droppable = [int(i) for i in idxs[1:]]
        if len(droppable) <= 3 or len(droppable) - k_abs < 2:
            continue
        drop_idx = droppable[-k_abs:]
        tokens[b, drop_idx] = pad_idx
        coords[b, drop_idx] = 0.0
        if distance is not None:
            distance[b, drop_idx, :] = 0.0
            distance[b, :, drop_idx] = 0.0


def load_state_robust(model: nn.Module, checkpoint_path: str, device: torch.device) -> None:
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    if all(k.startswith("module.") for k in list(state.keys())):
        state = {k[7:]: v for k, v in state.items()}

    model_state = model.state_dict()
    compatible = {}
    for k, v in state.items():
        if k in model_state and torch.is_tensor(v) and torch.is_tensor(model_state[k]):
            if model_state[k].shape == v.shape:
                compatible[k] = v

    missing, _ = model.load_state_dict(compatible, strict=False)
    print(f"[INFO] Checkpoint load | loaded={len(compatible)} missing={len(missing)}")


def build_inverse_model(config: dict, checkpoint_path: str, device: torch.device) -> XASInverseDiffusion:
    struct_enc = SPTStructureEncoder(config)
    spec_cfg = config["spectrum"]
    spec_enc = SPTSpecEncoder(
        input_dim=int(spec_cfg["input_dim"]), seq_len=int(spec_cfg["seq_len"]),
        embed_dim=int(config["model"]["embed_dim"]), d_model=int(spec_cfg["d_model"]),
        d_ff=int(spec_cfg["d_ff"]), num_layers=int(spec_cfg["num_layers"]),
        physics_aware=bool(spec_cfg.get("physics_aware", False)),
        edge_pool_window=int(spec_cfg.get("edge_pool_window", 9)),
    )

    inv_cfg = config.get("inverse", {})
    proj_dim = int(config["clip"]["projection_dim"])
    struct_proj = nn.Linear(int(config["model"]["embed_dim"]), proj_dim, bias=False)
    spec_proj = nn.Linear(int(config["model"]["embed_dim"]), proj_dim, bias=False)

    model = XASInverseDiffusion(
        structure_encoder=struct_enc, spec_encoder=spec_enc, struct_proj=struct_proj, spec_proj=spec_proj,
        embed_dim=proj_dim, top_k=int(inv_cfg.get("top_k", 8)),
        retrieval_enabled=bool(inv_cfg.get("retrieval_enabled", True)),
        pr_flow_enabled=parse_bool(inv_cfg.get("pr_flow_enabled", True), default=True),
        direct_cond_k=int(inv_cfg.get("direct_cond_k", 1)),
        num_atom_types=len(struct_enc.task.dictionary), pad_idx=struct_enc.task.dictionary.pad(),
        latent_len=int(inv_cfg.get("latent_len", 16)), d_latent=int(inv_cfg.get("d_latent", 256)),
        latent_layers=int(inv_cfg.get("latent_layers", 4)), decoder_layers=int(inv_cfg.get("decoder_layers", 8)),
        decoder_heads=int(inv_cfg.get("decoder_heads", 8)), num_rbf=int(inv_cfg.get("num_rbf", 64)),
        rbf_r_max=float(inv_cfg.get("rbf_r_max", 10.0)), coord_update_freq=int(inv_cfg.get("coord_update_freq", 2)),
        sigma_min=float(inv_cfg.get("sigma_min", 1e-4)),
        retrieval_conf_threshold=float(inv_cfg.get("retrieval_conf_threshold", -1.0)),
        retrieval_softmax_temp=float(inv_cfg.get("retrieval_softmax_temp", 1.0)),
        cond_drop_prob=float(inv_cfg.get("cond_drop_prob", 0.0)), cfg_scale=float(inv_cfg.get("cfg_scale", 1.0)),
        cfg_ramp=parse_bool(inv_cfg.get("cfg_ramp", True), default=True),
    ).to(device)
    load_state_robust(model, checkpoint_path, device)
    model.eval()
    return model


def build_iterator(task, split: str, batch_size: int, num_workers: int, seed: int):
    task.load_dataset(split, combine=False)
    return task.get_batch_iterator(
        dataset=task.datasets[split], batch_size=batch_size, ignore_invalid_inputs=True,
        required_batch_size_multiple=1, seed=seed, num_workers=num_workers,
    ).next_epoch_itr(shuffle=False)


@torch.no_grad()
def build_structure_bank(model, task, batch_size, num_workers, seed, device, max_bank_samples) -> None:
    iterator = build_iterator(task, split="train", batch_size=batch_size, num_workers=num_workers, seed=seed)
    bank_list, bank_id_list = [], []
    consumed = 0
    for batch in tqdm(iterator, desc="Build inverse bank", leave=False):
        batch = move_to_device(batch, device)
        feat = model.encode_structure_embedding(batch)
        if max_bank_samples > 0:
            rest = max_bank_samples - consumed
            if rest <= 0: break
            if feat.shape[0] > rest: feat = feat[:rest]
        bank_list.append(feat.detach().cpu())
        sid = batch.get("target", {}).get("sample_idx", None)
        if sid is not None and torch.is_tensor(sid):
            sid_keep = sid.detach().cpu().view(-1).long()
            if sid_keep.shape[0] > feat.shape[0]: sid_keep = sid_keep[: feat.shape[0]]
            bank_id_list.append(sid_keep)
        consumed += int(feat.shape[0])
        if max_bank_samples > 0 and consumed >= max_bank_samples: break
            
    bank = torch.cat(bank_list, dim=0).to(device)
    bank_ids = torch.cat(bank_id_list, dim=0).to(device) if len(bank_id_list) > 0 else None
    model.set_bank(bank, bank_ids=bank_ids)


# --- Geometry Metric Functions ---

def center_coord_with_mask(coord: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    center = (coord * mask).sum(dim=1, keepdim=True) / denom
    return (coord - center) * mask

def coord_mse_per_item(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    sq = ((pred - target) ** 2) * mask
    num = sq.sum(dim=(1, 2))
    den = (mask.sum(dim=(1, 2)) * 3.0).clamp_min(1.0)
    return num / den

def kabsch_rmsd_ot_per_item(pred: torch.Tensor, target: torch.Tensor, atom_types: torch.Tensor, mask: torch.Tensor, max_iters: int = 4) -> torch.Tensor:
    """Permutation-invariant RMSD via iterative Hungarian-Kabsch (ICP-style)."""
    bsz = pred.size(0)
    out = pred.new_full((bsz,), float("nan"))
    valid_bool = mask.squeeze(-1) > 0.5

    for i in range(bsz):
        keep = valid_bool[i]
        p = pred[i][keep]
        q = target[i][keep]
        t = atom_types[i][keep]
        if p.size(0) < 3: continue

        p_cent = p - p.mean(dim=0, keepdim=True)
        q_cent = q - q.mean(dim=0, keepdim=True)
        q_match = q_cent.clone()
        p_aligned = p_cent

        for _ in range(max(1, int(max_iters))):
            h = p_cent.transpose(0, 1) @ q_match
            try:
                u, _, vh = torch.linalg.svd(h)
            except RuntimeError: break
            r = u @ vh
            if torch.det(r) < 0:
                u_clone = u.clone()
                u_clone[:, -1] *= -1.0
                r = u_clone @ vh
            p_aligned = p_cent @ r

            new_q_match = torch.empty_like(q_cent)
            for typ in torch.unique(t):
                idx = torch.nonzero(t.eq(typ), as_tuple=False).squeeze(-1)
                if idx.numel() <= 1:
                    new_q_match[idx] = q_cent[idx]
                    continue
                cost = torch.cdist(p_aligned[idx], q_cent[idx], p=2).pow(2)
                row_ind, col_ind = linear_sum_assignment(cost.detach().cpu().numpy())
                row_t = idx[torch.as_tensor(row_ind, device=idx.device, dtype=torch.long)]
                col_t = idx[torch.as_tensor(col_ind, device=idx.device, dtype=torch.long)]
                new_q_match[row_t] = q_cent[col_t]
            q_match = new_q_match

        out[i] = torch.sqrt(((p_aligned - q_match) ** 2).sum(dim=-1).mean().clamp_min(0.0))
    return out

def rdf_l1_per_item(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, num_bins: int = 64, r_max: float = 8.0) -> torch.Tensor:
    bsz = pred.size(0)
    out = pred.new_full((bsz,), float("nan"))
    valid_bool = mask.squeeze(-1) > 0.5
    for i in range(bsz):
        keep = valid_bool[i]
        p = pred[i][keep]
        q = target[i][keep]
        if p.size(0) < 2: continue
        pd = torch.pdist(p, p=2)
        qd = torch.pdist(q, p=2)
        if pd.numel() == 0 or qd.numel() == 0: continue
        ph = torch.histc(pd, bins=int(num_bins), min=0.0, max=float(r_max))
        qh = torch.histc(qd, bins=int(num_bins), min=0.0, max=float(r_max))
        ph = ph / ph.sum().clamp_min(1.0)
        qh = qh / qh.sum().clamp_min(1.0)
        out[i] = torch.abs(ph - qh).sum()
    return out


# --- Plotting Helpers (OT-Aligned) ---

def align_for_vis(p_np: np.ndarray, q_np: np.ndarray, atoms: List[str]) -> Tuple[np.ndarray, np.ndarray]:
    """Applies OT-Kabsch to visually align the predicted structure to the GT."""
    if p_np.shape[0] < 3:
        return p_np - p_np.mean(axis=0, keepdims=True), q_np - q_np.mean(axis=0, keepdims=True)

    p = torch.tensor(p_np)
    q = torch.tensor(q_np)
    unique_atoms = list(set(atoms))
    t = torch.tensor([unique_atoms.index(a) for a in atoms])

    p_cent = p - p.mean(dim=0, keepdim=True)
    q_cent = q - q.mean(dim=0, keepdim=True)
    q_match = q_cent.clone()
    p_aligned = p_cent.clone()

    for _ in range(4): # ICP iterations
        h = p_cent.T @ q_match
        try:
            u, _, vh = torch.linalg.svd(h)
        except RuntimeError: break
        r = u @ vh
        if torch.det(r) < 0:
            u_clone = u.clone()
            u_clone[:, -1] *= -1.0
            r = u_clone @ vh
        p_aligned = p_cent @ r

        new_q_match = torch.empty_like(q_cent)
        for typ in torch.unique(t):
            idx = torch.nonzero(t == typ, as_tuple=False).squeeze(-1)
            if idx.numel() <= 1:
                new_q_match[idx] = q_cent[idx]
                continue
            cost = torch.cdist(p_aligned[idx], q_cent[idx], p=2).pow(2)
            row_ind, col_ind = linear_sum_assignment(cost.numpy())
            new_q_match[idx[row_ind]] = q_cent[idx[col_ind]]
        q_match = new_q_match

    return p_aligned.numpy(), q_cent.numpy()

def token_to_symbol(dictionary, token_id: int) -> str:
    try: return str(dictionary[int(token_id)])
    except Exception: return ""

def build_real_atom_id_mask(dictionary, device: torch.device) -> torch.Tensor:
    mask = torch.zeros(len(dictionary), dtype=torch.bool, device=device)
    for token_id in range(len(dictionary)):
        sym = token_to_symbol(dictionary, token_id)
        if sym in atomic_numbers:
            mask[token_id] = True
    return mask

def build_real_atom_mask(token_ids: torch.Tensor, real_atom_id_mask: torch.Tensor) -> torch.Tensor:
    ids = token_ids.long()
    valid = (ids >= 0) & (ids < real_atom_id_mask.numel())
    out = torch.zeros_like(ids, dtype=torch.bool)
    out[valid] = real_atom_id_mask[ids[valid]]
    return out

def extract_real_atoms_and_coords(token_ids, coords, dictionary, pad_idx) -> Tuple[List[str], np.ndarray]:
    atoms, keep_idx = [], []
    ids = token_ids.detach().cpu().view(-1).tolist()
    for i, tk in enumerate(ids):
        if int(tk) == int(pad_idx): continue
        sym = token_to_symbol(dictionary, int(tk))
        if sym in atomic_numbers:
            atoms.append(sym)
            keep_idx.append(i)
    xyz = coords.detach().cpu().float().numpy()
    if keep_idx: xyz = xyz[np.asarray(keep_idx, dtype=np.int64)]
    return atoms, np.asarray(xyz, dtype=np.float32)

def formula_from_symbols(symbols: Sequence[str]) -> str:
    counts = {}
    for s in symbols: counts[str(s)] = counts.get(str(s), 0) + 1
    if not counts: return "Unknown"
    ordered = ["C"] + (["H"] if "H" in counts else []) if "C" in counts else []
    ordered += sorted([s for s in counts.keys() if s not in {"C", "H"}], key=lambda x: atomic_numbers.get(x, 999))
    return "".join(f"{s}{'' if counts[s] == 1 else counts[s]}" for s in ordered)

def atom_color(symbol: str) -> Tuple[float, float, float]:
    z = atomic_numbers.get(symbol, 0)
    if 0 < z < len(jmol_colors): return tuple(jmol_colors[z])
    return 0.55, 0.55, 0.55

def atom_size(symbol: str) -> float:
    z = atomic_numbers.get(symbol, 0)
    r = covalent_radii[z] if 0 <= z < len(covalent_radii) and covalent_radii[z] > 0 else 0.85
    return 110.0 * (r / 0.75) ** 2

def draw_cube(ax, radius: float) -> None:
    r = float(radius)
    verts = np.array([
        [-r,-r,-r], [r,-r,-r], [r,r,-r], [-r,r,-r],
        [-r,-r,r], [r,-r,r], [r,r,r], [-r,r,r],
    ], dtype=np.float32)
    edges = [(0,1), (1,2), (2,3), (3,0), (4,5), (5,6), (6,7), (7,4), (0,4), (1,5), (2,6), (3,7)]
    for i, j in edges:
        ax.plot([verts[i, 0], verts[j, 0]], [verts[i, 1], verts[j, 1]], [verts[i, 2], verts[j, 2]], color="#b7b7b7", lw=0.8, alpha=0.85, zorder=1)

def draw_structure_aligned(ax, atoms: Sequence[str], xyz: np.ndarray, rad: float) -> None:
    if xyz.shape[0] == 0:
        ax.set_axis_off()
        return
    colors = [atom_color(str(s)) for s in atoms]
    sizes = np.asarray([atom_size(str(s)) for s in atoms], dtype=np.float32)
    ax.scatter(xyz[:, 0], xyz[:, 1], xyz[:, 2], c=colors, s=sizes, edgecolors="#222222", linewidths=0.28, alpha=0.97, depthshade=True, zorder=3)
    draw_cube(ax, radius=rad)
    ax.set_xlim(-rad, rad); ax.set_ylim(-rad, rad); ax.set_zlim(-rad, rad)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=20, azim=-58)
    ax.set_axis_off()

def save_figure(fig: plt.Figure, base_path: str, dpi: int) -> None:
    fig.savefig(f"{base_path}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)

def plot_separate_cases(cases: List[VisCase], out_dir: str, dpi: int) -> List[str]:
    saved_paths = []
    os.makedirs(out_dir, exist_ok=True)
    
    for c in tqdm(cases, desc="Saving visualizations"):
        fig = plt.figure(figsize=(12.5, 3.4))

        gs_main = fig.add_gridspec(1, 2, width_ratios=[1.2, 2.0], wspace=0.15)
        gs_3d = gs_main[1].subgridspec(1, 2, wspace=0.0)

        # 1. Spectrum
        ax_spec = fig.add_subplot(gs_main[0])
        intensity = np.asarray(c.spectrum[1:], dtype=np.float32)
        if np.isfinite(c.e0_anchor_ev):
            x = c.e0_anchor_ev + np.arange(intensity.shape[0], dtype=np.float32) * np.float32(SPECTRUM_STEP_EV)
            ax_spec.set_xlabel("Energy Grid (eV)")
        else:
            x = np.arange(1, c.spectrum.shape[0], dtype=np.int32)
            ax_spec.set_xlabel("Energy Grid")
        ax_spec.plot(x, intensity, color="#1f1f1f", lw=1.45)
        ax_spec.grid(alpha=0.2, linestyle="--", linewidth=0.55)
        ax_spec.set_ylabel("Intensity")
        ax_spec.set_title("Conditional Spectrum", fontweight="bold")

        if np.isfinite(c.e0_anchor_ev):
            ax_spec.axvline(c.e0_anchor_ev, color="#d62728", linewidth=1.2, linestyle="--", alpha=0.95)
            y_max = float(np.max(intensity)) if intensity.size > 0 else 1.0
            ax_spec.annotate(
                r"$E_0$",
                xy=(c.e0_anchor_ev, y_max),
                xytext=(4, -6),
                textcoords="offset points",
                ha="left",
                va="top",
                fontsize=12,
                color="#d62728",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#d62728", alpha=0.88),
            )

        ax_spec.text(0.98, 0.96, c.formula, transform=ax_spec.transAxes,
                     ha="right", va="top", fontsize=12, fontweight="bold",
                     bbox=dict(boxstyle="round,pad=0.3", fc="#f8f9fa", ec="#d0d0d0", alpha=0.9))

        metric_text = ""
        if np.isfinite(c.rmsd): metric_text += f"OT-RMSD: {c.rmsd:.4f}\n"
        if np.isfinite(c.rdf_l1): metric_text += f"RDF-L1: {c.rdf_l1:.4f}"
        metric_text = metric_text.strip()
        ax_spec.text(0.98, 0.04, metric_text, transform=ax_spec.transAxes, 
                     ha="right", va="bottom", fontsize=12, 
                     bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#cccccc", alpha=0.9))

        # 2. OT-Kabsch Alignment before plotting
        p_aligned, q_cent = align_for_vis(c.pred_coord, c.gt_coord, c.atoms)
        max_rad_q = np.max(np.linalg.norm(q_cent, axis=1)) if q_cent.shape[0] > 0 else 1.0
        max_rad_p = np.max(np.linalg.norm(p_aligned, axis=1)) if p_aligned.shape[0] > 0 else 1.0
        rad = max(1.05, max(max_rad_q, max_rad_p) * 1.15)

        # 3. GT Structure (using nested gridspec)
        ax_gt = fig.add_subplot(gs_3d[0], projection="3d")
        draw_structure_aligned(ax_gt, c.atoms, q_cent, rad)
        ax_gt.set_title("GT Structure", fontweight="bold")

        # 4. Pred Structure (using nested gridspec)
        ax_pred = fig.add_subplot(gs_3d[1], projection="3d")
        draw_structure_aligned(ax_pred, c.atoms, p_aligned, rad)
        ax_pred.set_title("Generated Structure", fontweight="bold")

        # Add element legend on the right.
        unique_elements = sorted(list(set(c.atoms)))
        legend_elements = [
            Line2D([0], [0], marker='o', color='w', label=elem,
                   markerfacecolor=atom_color(elem), markersize=9, markeredgecolor="#222222")
            for elem in unique_elements
        ]
        # Place it outside the axes on the right
        ax_pred.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1.05, 0.5),
                       title="Elements", title_fontproperties={'weight':'bold'}, frameon=False)

        base_path = os.path.join(out_dir, f"inverse_sample_{c.sample_id}")
        save_figure(fig, base_path, dpi)
        saved_paths.append(f"{base_path}.png")
        
    return saved_paths


# --- Orchestration ---

@torch.no_grad()
def generate_visualizations(
    model: XASInverseDiffusion, task, split: str, batch_size: int, num_workers: int,
    seed: int, device: torch.device, sample_steps: int, vis_count: int, out_dir: str, dpi: int,
    real_atom_id_mask: torch.Tensor, ele_energy_dict: Dict[str, Tuple[float, float]],
) -> Tuple[List[VisCase], List[str]]:
    
    pool_size = vis_count * 10
    print(f"\n[VIS] Phase 1: Generating {pool_size} candidates to select the best {vis_count} qualitative examples...")
    iterator = build_iterator(task, split, batch_size, num_workers, seed)
    vis_cases = []
    dictionary = task.dictionary

    for batch in iterator:
        if len(vis_cases) >= pool_size: break
        batch = move_to_device(batch, device)
        gt_coord = batch["net_input"]["src_coord"].float()
        atom_types = batch["net_input"]["src_tokens"].long()
        real_atom_mask = build_real_atom_mask(atom_types, real_atom_id_mask)
        mask = real_atom_mask.float().unsqueeze(-1)
        
        # Sample 1 hypothesis for visualization
        pred_coord = model.sample_structure(batch, steps=sample_steps)
        
        rmsd_ot_val = kabsch_rmsd_ot_per_item(pred_coord, gt_coord, atom_types, mask).cpu()
        rdf_val = rdf_l1_per_item(pred_coord, gt_coord, mask, num_bins=64, r_max=8.0).cpu()

        sid_t = batch["target"].get("sample_idx", None)
        sid_arr = sid_t.detach().cpu().view(-1).tolist() if torch.is_tensor(sid_t) else []
        spec_t = batch["target"]["finetune_target"].detach().cpu().float()
        if spec_t.ndim == 3 and spec_t.shape[-1] == 1:
            spec_t = spec_t.squeeze(-1)
            
        tok_t = atom_types.detach().cpu()
        gt_t = gt_coord.detach().cpu().float()
        pred_t = pred_coord.detach().cpu().float()

        for bi in range(tok_t.shape[0]):
            if len(vis_cases) >= pool_size: break
            atoms, gt_real = extract_real_atoms_and_coords(tok_t[bi], gt_t[bi], dictionary, model.pad_idx)
            _, pred_real = extract_real_atoms_and_coords(tok_t[bi], pred_t[bi], dictionary, model.pad_idx)
            sid = int(sid_arr[bi]) if bi < len(sid_arr) else int(bi)
            absorber = str(atoms[0]) if len(atoms) > 0 else ""
            e0_anchor_ev = float("nan")
            if absorber:
                try:
                    e0_anchor_ev = restore_energy_from_norm(float(spec_t[bi, 0]), absorber, ele_energy_dict)
                except Exception:
                    e0_anchor_ev = float("nan")
            
            vis_cases.append(VisCase(
                sample_id=sid, formula=formula_from_symbols(atoms), absorber=absorber, atoms=atoms,
                spectrum=spec_t[bi].numpy(), e0_anchor_ev=e0_anchor_ev, gt_coord=gt_real, pred_coord=pred_real,
                rdf_l1=float(rdf_val[bi].item()), rmsd=float(rmsd_ot_val[bi].item())
            ))
            
    vis_cases.sort(key=lambda c: c.rmsd)
    best_cases = vis_cases[:vis_count]
    print(f"[VIS] Selected top {vis_count} examples (OT-RMSD ranges from {best_cases[0].rmsd:.4f} to {best_cases[-1].rmsd:.4f}).")
    
    saved_paths = plot_separate_cases(best_cases, out_dir=out_dir, dpi=dpi)
    print(f"[VIS] Successfully saved {len(saved_paths)} images to {out_dir}\n")
    return best_cases, saved_paths


@torch.no_grad()
def evaluate_inverse(
    model: XASInverseDiffusion, task, split: str, batch_size: int, num_workers: int,
    seed: int, device: torch.device, enable_sampling_metrics: bool, sample_steps: int,
    num_hypotheses: int, max_batches: int, real_atom_id_mask: torch.Tensor,
    spec_noise_sigma: float = 0.0, spec_shift_norm: float = 0.0, comp_noise: int = 0,
    log_retrieval_fallback: bool = False,
) -> Dict[str, float]:
    print("[EVAL] Phase 2: Starting full quantitative evaluation...")
    iterator = build_iterator(task, split, batch_size, num_workers, seed)
    perturb_gen = torch.Generator(device=device).manual_seed(seed)
    fallback_total, fallback_below_thr, fallback_mean_sim_acc = 0, 0, 0.0

    val_loss, count = 0.0, 0
    denoise_sum, x0_sum, radial_sum, cycle_sum = 0.0, 0.0, 0.0, 0.0

    sample_mse_sum, sample_item_cnt = 0.0, 0
    rmsd_ot_exp_sum, rmsd_ot_exp_cnt = 0.0, 0
    rmsd_ot_best_sum, rmsd_ot_best_cnt = 0.0, 0
    rdf_exp_sum, rdf_exp_cnt = 0.0, 0
    rdf_best_sum, rdf_best_cnt = 0.0, 0

    pbar = tqdm(iterator, desc=f"Inverse eval [{split}]")
    for batch_idx, batch in enumerate(pbar, start=1):
        if max_batches > 0 and batch_idx > max_batches:
            break
        batch = move_to_device(batch, device)
        if spec_noise_sigma > 0.0 or abs(spec_shift_norm) > 0.0:
            perturb_batch_spectrum_(batch, spec_noise_sigma, spec_shift_norm, perturb_gen)
        if int(comp_noise) != 0:
            perturb_batch_composition_(batch, int(comp_noise),
                                       pad_idx=model.pad_idx, real_atom_id_mask=real_atom_id_mask)
        if log_retrieval_fallback and bool(getattr(model, "retrieval_enabled", False)):
            spec_for_emb = batch["target"]["finetune_target"]
            spec_emb_dbg = model.encode_spectrum_embedding(spec_for_emb)
            query_ids = batch["target"].get("sample_idx", None)
            _e_mols_dbg, sim_dbg = model.retrieve(spec_emb_dbg, query_ids=query_ids)
            mean_sim_b = sim_dbg.mean(dim=1)
            fallback_mean_sim_acc += float(mean_sim_b.sum().item())
            thr = float(getattr(model, "retrieval_conf_threshold", -1.0))
            if thr >= 0.0:
                fallback_below_thr += int((mean_sim_b < thr).sum().item())
            fallback_total += int(mean_sim_b.numel())
        out = model(batch)
        val_loss += float(out["loss"].item())
        count += 1
        denoise_sum += float(out["denoise_loss"])
        x0_sum += float(out.get("x0_loss", 0.0))
        radial_sum += float(out.get("radial_loss", 0.0))
        cycle_sum += float(out["cycle_loss"])

        if not enable_sampling_metrics:
            continue

        gt_coord = batch["net_input"]["src_coord"].float()
        atom_types = batch["net_input"]["src_tokens"].long()
        real_atom_mask = build_real_atom_mask(atom_types, real_atom_id_mask)
        mask = real_atom_mask.float().unsqueeze(-1)
        gt_coord_centered = center_coord_with_mask(gt_coord, mask)

        mse_hyp, rmsd_ot_hyp, rdf_hyp = [], [], [] 
        for _ in range(max(1, int(num_hypotheses))):
            pred_coord = model.sample_structure(batch, steps=int(sample_steps))
            pred_centered = center_coord_with_mask(pred_coord, mask)
            
            mse_hyp.append(coord_mse_per_item(pred_centered, gt_coord_centered, mask))
            rmsd_ot_hyp.append(kabsch_rmsd_ot_per_item(pred_coord, gt_coord, atom_types, mask))
            rdf_hyp.append(rdf_l1_per_item(pred_coord, gt_coord, mask, num_bins=64, r_max=8.0))

        mse_hyp = torch.stack(mse_hyp, dim=0)
        rmsd_ot_hyp = torch.stack(rmsd_ot_hyp, dim=0)
        rdf_hyp = torch.stack(rdf_hyp, dim=0)

        def accumulate(tensor_matrix, sum_acc, cnt_acc):
            exp_val = tensor_matrix.mean(dim=0)
            finite = torch.isfinite(exp_val)
            sum_acc += exp_val[finite].sum().item()
            cnt_acc += int(finite.sum().item())
            return sum_acc, cnt_acc

        def accumulate_best(tensor_matrix, sum_acc, cnt_acc):
            best_val = tensor_matrix.min(dim=0).values
            finite = torch.isfinite(best_val)
            sum_acc += best_val[finite].sum().item()
            cnt_acc += int(finite.sum().item())
            return sum_acc, cnt_acc

        sample_mse_sum, sample_item_cnt = accumulate(mse_hyp, sample_mse_sum, sample_item_cnt)
        rmsd_ot_exp_sum, rmsd_ot_exp_cnt = accumulate(rmsd_ot_hyp, rmsd_ot_exp_sum, rmsd_ot_exp_cnt)
        rmsd_ot_best_sum, rmsd_ot_best_cnt = accumulate_best(rmsd_ot_hyp, rmsd_ot_best_sum, rmsd_ot_best_cnt)
        rdf_exp_sum, rdf_exp_cnt = accumulate(rdf_hyp, rdf_exp_sum, rdf_exp_cnt)
        rdf_best_sum, rdf_best_cnt = accumulate_best(rdf_hyp, rdf_best_sum, rdf_best_cnt)

    results = {
        "loss": val_loss / max(1, count),
        "denoise_loss": denoise_sum / max(1, count),
        "x0_loss": x0_sum / max(1, count),
        "radial_loss": radial_sum / max(1, count),
        "cycle_loss": cycle_sum / max(1, count),
    }

    if enable_sampling_metrics:
        results["sample_coord_mse"] = sample_mse_sum / max(1, sample_item_cnt)
        results["OT-RMSD_exp"] = rmsd_ot_exp_sum / max(1, rmsd_ot_exp_cnt)
        results["OT-RMSD_best"] = rmsd_ot_best_sum / max(1, rmsd_ot_best_cnt)
        results["RDF-L1_exp"] = rdf_exp_sum / max(1, rdf_exp_cnt)
        results["RDF-L1_best"] = rdf_best_sum / max(1, rdf_best_cnt)
    else:
        results.update({k: float("nan") for k in ["sample_coord_mse", "OT-RMSD_exp", "OT-RMSD_best", "RDF-L1_exp", "RDF-L1_best"]})

    if log_retrieval_fallback and fallback_total > 0:
        results["retrieval_mean_similarity"] = fallback_mean_sim_acc / max(1, fallback_total)
        results["retrieval_fallback_fraction"] = fallback_below_thr / max(1, fallback_total)
        results["retrieval_fallback_threshold"] = float(getattr(model, "retrieval_conf_threshold", -1.0))

    return results


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    set_plot_style()
    os.makedirs(args.output_dir, exist_ok=True)

    config = load_config(args.config)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    ele_energy_dict = load_element_energy_dict(args.energy_csv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Inverse checkpoint: {checkpoint_path}")

    model = build_inverse_model(config, checkpoint_path, device)
    task = model.structure_encoder.task
    real_atom_id_mask = build_real_atom_id_mask(task.dictionary, device)

    if bool(getattr(model, "retrieval_enabled", True)):
        bank_bs = int(args.bank_batch_size)
        if bank_bs <= 0:
            bank_bs = int(config.get("inverse", {}).get("bank_batch_size", 256))
        build_structure_bank(
            model=model, task=task, batch_size=bank_bs,
            num_workers=int(args.num_workers), seed=int(args.seed),
            device=device, max_bank_samples=int(args.bank_max_samples),
        )

    split = str(args.split).strip()
    test_path = os.path.join(config["paths"]["data_dir"], f"{split}.lmdb")
    if not os.path.exists(test_path) and split != "valid":
        print(f"[WARN] split='{split}' not found at {test_path}; fallback to 'valid'.")
        split = "valid"

    # Step 1: Generate Visualizations First
    vis_cases, vis_paths = [], []
    if args.show_vis:
        vis_cases, vis_paths = generate_visualizations(
            model, task, split, int(args.batch_size), int(args.num_workers),
            int(args.seed), device, int(args.sample_steps), int(args.vis_count),
            args.output_dir, int(args.dpi), real_atom_id_mask, ele_energy_dict
        )

    # Step 2: Run Full Quantitative Evaluation
    enable_sampling = not bool(args.disable_sampling_metrics)
    results = evaluate_inverse(
        model, task, split, int(args.batch_size), int(args.num_workers),
        int(args.seed), device, enable_sampling, int(args.sample_steps),
        int(args.num_hypotheses), int(args.max_batches), real_atom_id_mask,
        spec_noise_sigma=float(args.spec_noise_sigma),
        spec_shift_norm=float(args.spec_shift_norm),
        comp_noise=int(args.comp_noise),
        log_retrieval_fallback=bool(args.log_retrieval_fallback),
    )

    payload = {
        "config": args.config,
        "checkpoint": checkpoint_path,
        "split": split,
        "sampling_enabled": enable_sampling,
        "sample_steps": int(args.sample_steps),
        "num_hypotheses": int(args.num_hypotheses),
        "max_batches": int(args.max_batches),
        "metrics": results,
        "vis_count": len(vis_cases),
        "vis_paths": vis_paths,
        "vis_cases": [serialize_vis_case(v) for v in vis_cases],
    }
    
    out_json = os.path.join(args.output_dir, "inverse_test_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print("\n[METRICS] Full Evaluation Results:")
    for k in sorted(results.keys()):
        v = results[k]
        if isinstance(v, float):
            print(f"  - {k}: {v:.6f}")
        else:
            print(f"  - {k}: {v}")
    print(f"[DONE] Metrics JSON saved: {out_json}")

if __name__ == "__main__":
    main()