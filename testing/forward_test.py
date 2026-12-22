import argparse
import csv
import json
import math
import os
import pickle
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import lmdb
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import yaml
from ase.data import atomic_numbers, covalent_radii
from ase.data.colors import jmol_colors
from matplotlib import font_manager
from matplotlib.lines import Line2D
from scipy.spatial.distance import pdist, squareform

# Keep project imports available when running from repo root.
sys.path.append(os.getcwd())
from models.forward_rag import XASForwardDirect, XASForwardRAG, compute_intensity_stats
from models.spec_encoder import SPTSpecEncoder
from models.structure_encoder import SPTStructureEncoder


ARIAL_TTF_PATH = "arial.ttf"
# Raw FEFF9 spectra are interpolated onto 256 uniform points over [E0, E0 + 55.0 eV]
# (step = 55.0 / 255.0 eV); the 128-point near-edge XANES window retains the first 128 points.
SPECTRUM_RAW_WINDOW_EV = 55.0
SPECTRUM_RAW_POINTS = 256
SPECTRUM_STEP_EV = SPECTRUM_RAW_WINDOW_EV / (SPECTRUM_RAW_POINTS - 1)
SPECTRUM_WINDOW_EV = SPECTRUM_STEP_EV * 127.0
SPECTRUM_LEFT_PAD_EV = 1.0
SPECTRUM_RIGHT_PAD_EV = 1.0
SPECTRUM_TICK_STEP_EV = 5.0


@dataclass
class VisSample:
    sample_id: int
    r2_intensity: float
    e0_pred_ev: float
    e0_true_ev: float
    e0_abs_ev: float
    mae_intensity: float
    mse_intensity: float
    atoms: List[str]
    coordinates: np.ndarray
    pred: np.ndarray
    target: np.ndarray
    formula: str
    absorber: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Forward inference + publication visualization for Uni-XAS."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/forward.yml",
        help="Forward config path.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="weights/forward/best_score.pth",
        help="Forward checkpoint path (.pth), folder, or result.txt.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/eval_forward",
        help="Output directory for metrics and optional visualizations.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="valid",
        choices=["train", "valid"],
        help="Inference split.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Data loader workers (recommend 0 for maximum compatibility).",
    )
    parser.add_argument(
        "--bank-batch-size",
        type=int,
        default=256,
        help="Batch size used for building RAG retrieval bank.",
    )
    parser.add_argument(
        "--bank-max-samples",
        type=int,
        default=0,
        help="Maximum train samples for bank build (0 means full train split).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Maximum inference samples (0 means full split).",
    )
    parser.add_argument(
        "--topn",
        type=int,
        default=50,
        help="How many best-matching samples to save metadata for.",
    )
    parser.add_argument(
        "--plot-topn",
        type=int,
        default=50,
        help="How many best-matching samples to draw as figures.",
    )
    parser.add_argument(
        "--random-plot-topn",
        type=int,
        default=50,
        help="How many random samples to draw into a separate subfolder after exporting the best cases.",
    )
    parser.add_argument(
        "--random-dir-name",
        type=str,
        default="random_samples",
        help="Subdirectory name under output-dir used for randomly selected visualizations.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="Figure export dpi.",
    )
    parser.add_argument(
        "--energy-csv",
        type=str,
        default="datasets/Energy_Ele_Norm.csv",
        help="CSV containing Element,Min_X,Max_X for E0 denormalization.",
    )
    parser.add_argument(
        "--draw-bonds",
        action="store_true",
        default=False,
        help="Draw inferred bonds for structure panel (default: off).",
    )
    parser.add_argument(
        "--no-vis",
        action="store_true",
        default=False,
        help="Metrics-only mode: compute and print aggregate metrics, skip visualization.",
    )
    parser.add_argument(
        "--plot-formula",
        type=str,
        default="",
        help="Optional: plot samples matching an exact chemical formula (e.g., O21NaGe3Y5) into a separate folder.",
    )
    parser.add_argument(
        "--plot-formula-topn",
        type=int,
        default=1,
        help="How many matching samples to export for --plot-formula.",
    )
    parser.add_argument(
        "--plot-formula-dir-name",
        type=str,
        default="formula_samples",
        help="Subdirectory name under output-dir used for formula-matched visualizations.",
    )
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
            candidate = font_manager.FontProperties(fname=ARIAL_TTF_PATH).get_name()
            if "arial" in candidate.lower():
                font_name = candidate
        except Exception as exc:
            print(f"[WARN] Failed to load optional font '{ARIAL_TTF_PATH}': {exc}")

    plt.rcParams.update(
        {
            "figure.dpi": 300,
            "savefig.dpi": 450,
            "font.family": "sans-serif",
            "font.sans-serif": [font_name, "DejaVu Sans"] if font_name else ["DejaVu Sans"],
            "axes.titlesize": 12,
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.linewidth": 1.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg.setdefault("train", {})
    cfg["train"].setdefault("seed", 42)
    return cfg


def parse_bool(value, default=False) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in {"1", "true", "yes", "y", "on", "ture"}:
            return True
        if v in {"0", "false", "no", "n", "off"}:
            return False
    if value is None:
        return bool(default)
    return bool(value)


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
            min_x = float(row["Min_X"])
            max_x = float(row["Max_X"])
            mapping[ele] = (min_x, max_x)
    if len(mapping) == 0:
        raise ValueError(f"No valid energy rows in csv: {csv_path}")
    return mapping


def resolve_checkpoint_path(path_like: str) -> str:
    p = Path(path_like)
    if p.is_file() and p.suffix == ".pth":
        return str(p)

    if p.is_file() and p.name.endswith("result.txt"):
        candidates = [p.parent / "best_score.pth", p.parent / "best_loss.pth"]
        for c in candidates:
            if c.exists():
                print(f"[INFO] Resolved checkpoint from result.txt -> {c}")
                return str(c)
        raise FileNotFoundError(f"No best_score.pth / best_loss.pth under: {p.parent}")

    if p.is_dir():
        candidates = [p / "best_score.pth", p / "best_loss.pth"]
        for c in candidates:
            if c.exists():
                print(f"[INFO] Resolved checkpoint from folder -> {c}")
                return str(c)
        raise FileNotFoundError(f"No best_score.pth / best_loss.pth under: {p}")

    raise FileNotFoundError(f"Checkpoint not found: {path_like}")


def move_to_device(obj, device: torch.device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    return obj


def _strip_module_prefix(state_dict: dict) -> dict:
    if not isinstance(state_dict, dict) or len(state_dict) == 0:
        return state_dict
    keys = list(state_dict.keys())
    if all(k.startswith("module.") for k in keys):
        return {k[len("module."):]: v for k, v in state_dict.items()}
    return state_dict


def load_state_robust(
    model: nn.Module,
    checkpoint_path: str,
    device: torch.device,
) -> None:
    ckpt = torch.load(checkpoint_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt.get("model", ckpt))
    state = _strip_module_prefix(state)

    model_state = model.state_dict()
    physics_local_enabled = bool(getattr(model, "local_physics_enabled", False))
    ckpt_has_local_physics = any(
        k.startswith("local_encoder.") or k.startswith("local_gate.")
        for k in state.keys()
    )
    optional_prefixes = (
        "decoder.prototype_token_proj.",
        "decoder.residual_gate.",
        "decoder.residual_gate_e0.",
        "decoder.residual_gate_i.",
    )

    def _is_optional_key(k: str) -> bool:
        if k in ("decoder.type_embedding.weight", "absorber_cond_gate"):
            return True
        if k.startswith("absorber_emb."):
            return True
        return any(k.startswith(p) for p in optional_prefixes)

    compatible = {}
    mismatched = []
    for k, v in state.items():
        if k in model_state:
            if model_state[k].shape == v.shape:
                compatible[k] = v
            else:
                # Backward compatibility: old checkpoints may have type_embedding
                # with 2 token types while new decoder expects 3.
                if k == "decoder.type_embedding.weight" and v.ndim == 2 and model_state[k].ndim == 2:
                    patched = model_state[k].detach().clone()
                    rows = min(patched.shape[0], v.shape[0])
                    cols = min(patched.shape[1], v.shape[1])
                    patched[:rows, :cols] = v[:rows, :cols]
                    compatible[k] = patched
                else:
                    mismatched.append(k)

    missing_optional = [k for k in model_state.keys() if (k not in compatible) and _is_optional_key(k)]
    missing_required = [k for k in model_state.keys() if (k not in compatible) and (not _is_optional_key(k))]
    mismatched_optional = [k for k in mismatched if _is_optional_key(k)]
    mismatched_required = [k for k in mismatched if not _is_optional_key(k)]
    unexpected = [k for k in state.keys() if k not in model_state]
    if physics_local_enabled and (not ckpt_has_local_physics):
        raise RuntimeError(
            "Checkpoint/config mismatch: `physics_local.enabled=true`, but the checkpoint "
            "does not contain `local_encoder` / `local_gate` weights. "
            "This would silently use randomly initialized physics-local parameters and "
            "invalidate strict reproduction. Use a checkpoint trained with physics_local, "
            "or set `physics_local.enabled: false` for old checkpoints."
        )
    if len(missing_required) > 0 or len(mismatched_required) > 0:
        missing_preview = ", ".join(missing_required[:8])
        mismatched_preview = ", ".join(mismatched_required[:8])
        raise RuntimeError(
            "Strict checkpoint load failed: "
            f"missing={len(missing_required)} [{missing_preview}] | "
            f"mismatched={len(mismatched_required)} [{mismatched_preview}] | "
            "checkpoint/model architecture mismatch."
        )

    missing, _ = model.load_state_dict(compatible, strict=False)
    print(
        f"[INFO] Checkpoint load | loaded={len(compatible)} "
        f"missing={len(missing)} mismatched={len(mismatched_required)} "
        f"unexpected={len(unexpected)}"
    )
    if len(missing_optional) > 0 or len(mismatched_optional) > 0:
        print(
            f"[INFO] Optional decoder keys initialized from current code: "
            f"missing_optional={len(missing_optional)} mismatched_optional={len(mismatched_optional)}"
        )


def build_forward_model(
    config: dict,
    checkpoint_path: str,
    device: torch.device,
) -> nn.Module:
    struct_enc = SPTStructureEncoder(config)
    rag_cfg = config.get("rag", {})
    local_cfg = config.get("physics_local", {})
    retrieval_enabled = parse_bool(rag_cfg.get("retrieval_enabled", True), default=True)
    spec_len = int(config["spectrum"]["seq_len"])

    if not retrieval_enabled:
        direct_cfg = config.get("forward_direct", {})
        model = XASForwardDirect(
            structure_encoder=struct_enc,
            encoder_embed_dim=int(config["model"]["embed_dim"]),
            spec_dim=spec_len,
            hidden_dim=int(direct_cfg.get("hidden_dim", config["model"]["embed_dim"])),
            dropout=float(direct_cfg.get("dropout", 0.0)),
            finetune_backbone=parse_bool(direct_cfg.get("finetune_backbone", True), default=True),
            split_heads=parse_bool(direct_cfg.get("split_heads", True), default=True),
            local_physics_enabled=parse_bool(local_cfg.get("enabled", False), default=False),
            local_channel_gate=parse_bool(local_cfg.get("channel_gate", False), default=False),
            local_hidden_dim=int(local_cfg.get("hidden_dim", 256)),
            local_num_layers=int(local_cfg.get("num_layers", 4)),
            local_cutoff=float(local_cfg.get("cutoff", 8.0)),
            local_max_neighbors=int(local_cfg.get("max_neighbors", 12)),
            local_max_atoms=int(local_cfg.get("max_local_atoms", 96)),
            local_num_rbf=int(local_cfg.get("num_rbf", 64)),
            local_dropout=float(local_cfg.get("dropout", 0.1)),
            local_fusion_bias=float(local_cfg.get("fusion_bias", -2.0)),
        ).to(device)
        load_state_robust(model, checkpoint_path, device)
        model.eval()
        return model

    spec_cfg = config["spectrum"]
    spec_enc = SPTSpecEncoder(
        input_dim=int(spec_cfg["input_dim"]),
        seq_len=int(spec_cfg["seq_len"]),
        embed_dim=int(config["model"]["embed_dim"]),
        d_model=int(spec_cfg["d_model"]),
        d_ff=int(spec_cfg["d_ff"]),
        num_layers=int(spec_cfg["num_layers"]),
        physics_aware=bool(spec_cfg.get("physics_aware", False)),
        edge_pool_window=int(spec_cfg.get("edge_pool_window", 9)),
    )

    proj_dim = int(config["clip"]["projection_dim"])
    struct_proj = nn.Linear(int(config["model"]["embed_dim"]), proj_dim, bias=False)
    spec_proj = nn.Linear(int(config["model"]["embed_dim"]), proj_dim, bias=False)
    model = XASForwardRAG(
        structure_encoder=struct_enc,
        spec_encoder=spec_enc,
        struct_proj=struct_proj,
        spec_proj=spec_proj,
        embed_dim=proj_dim,
        top_k=int(rag_cfg.get("top_k", 5)),
        spec_dim=spec_len,
        finetune_backbone=parse_bool(rag_cfg.get("finetune_backbone", False), default=False),
        decoder_num_layers=int(rag_cfg.get("decoder_num_layers", 4)),
        decoder_num_heads=int(rag_cfg.get("decoder_num_heads", 8)),
        decoder_dropout=float(rag_cfg.get("decoder_dropout", 0.1)),
        decoder_split_heads=parse_bool(rag_cfg.get("decoder_split_heads", True), default=True),
        decoder_decompose_intensity=parse_bool(rag_cfg.get("intensity_decompose", False), default=False),
        retrieved_intensity_prior=parse_bool(rag_cfg.get("retrieved_intensity_prior", False), default=False),
        retrieved_intensity_prior_scale=float(rag_cfg.get("retrieved_intensity_prior_scale", 1.0)),
        intensity_gain_init=float(rag_cfg.get("intensity_gain_init", 1.0)),
        decoder_raw_query_residual=parse_bool(rag_cfg.get("decoder_raw_query_residual", True), default=True),
        retrieved_score_temperature=float(rag_cfg.get("retrieved_score_temperature", 0.1)),
        absorber_guided_retrieval=parse_bool(rag_cfg.get("absorber_guided_retrieval", False), default=False),
        absorber_vocab_size=int(rag_cfg.get("absorber_vocab_size", 128)),
        absorber_query_inject=parse_bool(rag_cfg.get("absorber_query_inject", False), default=False),
        absorber_soft_bias=float(rag_cfg.get("absorber_soft_bias", 0.0)),
        local_physics_enabled=parse_bool(local_cfg.get("enabled", False), default=False),
        local_channel_gate=parse_bool(local_cfg.get("channel_gate", False), default=False),
        local_hidden_dim=int(local_cfg.get("hidden_dim", 256)),
        local_num_layers=int(local_cfg.get("num_layers", 4)),
        local_cutoff=float(local_cfg.get("cutoff", 8.0)),
        local_max_neighbors=int(local_cfg.get("max_neighbors", 12)),
        local_max_atoms=int(local_cfg.get("max_local_atoms", 96)),
        local_num_rbf=int(local_cfg.get("num_rbf", 64)),
        local_dropout=float(local_cfg.get("dropout", 0.1)),
        local_fusion_bias=float(local_cfg.get("fusion_bias", -2.0)),
    ).to(device)
    load_state_robust(model, checkpoint_path, device)
    model.eval()
    return model


def build_iterator(task, split: str, batch_size: int, num_workers: int, seed: int, shuffle: bool):
    task.load_dataset(split, combine=False)
    return task.get_batch_iterator(
        dataset=task.datasets[split],
        batch_size=batch_size,
        ignore_invalid_inputs=True,
        required_batch_size_multiple=1,
        seed=seed,
        num_workers=num_workers,
    ).next_epoch_itr(shuffle=shuffle)


@torch.no_grad()
def build_spectrum_bank(
    model: XASForwardRAG,
    task,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
    max_bank_samples: int,
) -> None:
    iterator = build_iterator(
        task=task,
        split="train",
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        shuffle=False,
    )
    bank_list = []
    bank_id_list = []
    bank_stat_list = []
    bank_abs_list = []
    consumed = 0
    for batch in iterator:
        batch = move_to_device(batch, device)
        spec_target = batch["target"]["finetune_target"]
        if spec_target.dim() == 3 and spec_target.shape[-1] == 1:
            spec_target = spec_target.squeeze(-1)
        if max_bank_samples > 0:
            rest = max_bank_samples - consumed
            if rest <= 0:
                break
            if spec_target.shape[0] > rest:
                spec_target = spec_target[:rest]
        emb = model.encode_spectrum_embedding(spec_target)
        bank_list.append(emb.detach().cpu())
        if bool(getattr(model, "use_retrieved_intensity_prior", False)):
            bank_stat_list.append(compute_intensity_stats(spec_target).detach().cpu())
        sid = batch.get("target", {}).get("sample_idx", None)
        if sid is not None and torch.is_tensor(sid):
            sid_keep = sid.detach().cpu().view(-1).long()
            if max_bank_samples > 0 and sid_keep.shape[0] > spec_target.shape[0]:
                sid_keep = sid_keep[: spec_target.shape[0]]
            bank_id_list.append(sid_keep)
        if bool(getattr(model, "absorber_guided_retrieval", False)):
            gid = batch.get("target", {}).get("absorber_group_id", None)
            if gid is None or (not torch.is_tensor(gid)):
                raise RuntimeError("Missing target.absorber_group_id while absorber_guided_retrieval is enabled.")
            gid_keep = gid.detach().cpu().view(-1).long()
            if max_bank_samples > 0 and gid_keep.shape[0] > spec_target.shape[0]:
                gid_keep = gid_keep[: spec_target.shape[0]]
            bank_abs_list.append(gid_keep)
        consumed += int(spec_target.shape[0])
        if max_bank_samples > 0 and consumed >= max_bank_samples:
            break

    if len(bank_list) == 0:
        raise RuntimeError("Empty train iterator: failed to build spectrum bank.")

    bank = torch.cat(bank_list, dim=0).to(device)
    bank_ids = torch.cat(bank_id_list, dim=0).to(device) if len(bank_id_list) > 0 else None
    bank_stats = torch.cat(bank_stat_list, dim=0).to(device) if len(bank_stat_list) > 0 else None
    bank_abs = torch.cat(bank_abs_list, dim=0).to(device) if len(bank_abs_list) > 0 else None
    model.set_bank(bank, bank_ids=bank_ids, bank_intensity_stats=bank_stats, bank_absorber_ids=bank_abs)
    print(f"[INFO] Bank built: {tuple(bank.shape)}")


@torch.no_grad()
def run_inference(
    model: nn.Module,
    task,
    split: str,
    batch_size: int,
    num_workers: int,
    seed: int,
    device: torch.device,
    max_samples: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    iterator = build_iterator(
        task=task,
        split=split,
        batch_size=batch_size,
        num_workers=num_workers,
        seed=seed,
        shuffle=False,
    )

    all_pred = []
    all_tgt = []
    all_sid = []
    fallback = 0

    for batch in iterator:
        batch = move_to_device(batch, device)
        pred = model(batch).detach().cpu().float()
        tgt = batch["target"]["finetune_target"].detach().cpu().float()
        if tgt.ndim == 3 and tgt.shape[-1] == 1:
            tgt = tgt.squeeze(-1)

        sid = batch.get("target", {}).get("sample_idx", None)
        if sid is not None and torch.is_tensor(sid):
            sid_np = sid.detach().cpu().view(-1).numpy().astype(np.int64)
        else:
            sid_np = np.arange(fallback, fallback + pred.shape[0], dtype=np.int64)
            fallback += pred.shape[0]

        all_pred.append(pred.numpy())
        all_tgt.append(tgt.numpy())
        all_sid.append(sid_np)

        current = sum(x.shape[0] for x in all_pred)
        if max_samples > 0 and current >= max_samples:
            break

    pred_np = np.concatenate(all_pred, axis=0)
    tgt_np = np.concatenate(all_tgt, axis=0)
    sid_np = np.concatenate(all_sid, axis=0)
    if max_samples > 0:
        pred_np = pred_np[:max_samples]
        tgt_np = tgt_np[:max_samples]
        sid_np = sid_np[:max_samples]
    return pred_np, tgt_np, sid_np


def compute_sample_metrics(
    pred: np.ndarray,
    tgt: np.ndarray,
    absorbers: Sequence[str],
    ele_energy_dict: Dict[str, Tuple[float, float]],
) -> Dict[str, np.ndarray]:
    pred_e0_ev = np.asarray(
        [restore_energy_from_norm(v, ele, ele_energy_dict) for v, ele in zip(pred[:, 0], absorbers)],
        dtype=np.float64,
    )
    tgt_e0_ev = np.asarray(
        [restore_energy_from_norm(v, ele, ele_energy_dict) for v, ele in zip(tgt[:, 0], absorbers)],
        dtype=np.float64,
    )
    e0_diff_ev = pred_e0_ev - tgt_e0_ev
    e0_abs_ev = np.abs(e0_diff_ev)
    e0_sq_ev = e0_diff_ev ** 2
    p_int = pred[:, 1:]
    t_int = tgt[:, 1:]
    ss_res = np.sum((p_int - t_int) ** 2, axis=1).astype(np.float64)
    t_mean = np.mean(t_int, axis=1, keepdims=True)
    ss_tot = np.sum((t_int - t_mean) ** 2, axis=1).astype(np.float64)
    r2 = np.where(
        ss_tot > 1e-12,
        1.0 - ss_res / ss_tot,
        np.where(ss_res <= 1e-12, 1.0, 0.0),
    ).astype(np.float64)
    mae_int = np.mean(np.abs(p_int - t_int), axis=1).astype(np.float64)
    mse_int = np.mean((p_int - t_int) ** 2, axis=1).astype(np.float64)
    return {
        "e0_abs_ev": e0_abs_ev,
        "e0_sq_ev": e0_sq_ev,
        "r2_int": r2,
        "mae_int": mae_int,
        "mse_int": mse_int,
    }


def compute_aggregate_metrics(metrics: Dict[str, np.ndarray]) -> Dict[str, float]:
    """Aggregate per-sample metrics into the 5 canonical forward evaluation numbers."""
    return {
        "MAE(E0)": float(np.mean(metrics["e0_abs_ev"])),
        "MSE(E0)": float(np.mean(metrics["e0_sq_ev"])),
        "MAE(I)": float(np.mean(metrics["mae_int"])),
        "MSE(I)": float(np.mean(metrics["mse_int"])),
        "R2(I)": float(np.mean(metrics["r2_int"])),
    }


def print_metrics_table(agg: Dict[str, float]) -> None:
    header = " | ".join(f"{k:>10s}" for k in agg)
    values = " | ".join(f"{v:10.4f}" for v in agg.values())
    sep = "-" * len(header)
    print(f"\n{'=' * len(header)}")
    print("  Forward Prediction Metrics")
    print(f"{'=' * len(header)}")
    print(header)
    print(sep)
    print(values)
    print(f"{'=' * len(header)}\n")


def rank_best_samples(metrics: Dict[str, np.ndarray], topn: int) -> np.ndarray:
    # Primary key: higher intensity R2. Tie-break: lower E0 abs error.
    order = np.lexsort((metrics["e0_abs_ev"], -metrics["r2_int"]))
    return order[: max(1, int(topn))]


def sample_random_rows(total_count: int, sample_size: int, exclude_rows: np.ndarray, seed: int) -> np.ndarray:
    total_count = int(total_count)
    sample_size = int(sample_size)
    if total_count <= 0 or sample_size <= 0:
        return np.zeros((0,), dtype=np.int64)

    all_rows = np.arange(total_count, dtype=np.int64)
    exclude_rows = np.asarray(exclude_rows, dtype=np.int64).reshape(-1)
    remaining = np.setdiff1d(all_rows, exclude_rows, assume_unique=False)
    pool = remaining if remaining.size > 0 else all_rows
    if pool.size == 0:
        return np.zeros((0,), dtype=np.int64)

    rng = np.random.default_rng(int(seed))
    take = min(sample_size, int(pool.size))
    chosen = rng.choice(pool, size=take, replace=False)
    return np.sort(chosen.astype(np.int64))


def open_lmdb(path: str):
    return lmdb.open(
        path,
        subdir=False,
        readonly=True,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=32,
    )


def fetch_lmdb_sample(txn, sample_id: int) -> dict:
    key = str(int(sample_id)).encode("ascii")
    value = txn.get(key)
    if value is None:
        raise KeyError(f"sample_id={sample_id} not found in LMDB.")
    return pickle.loads(value)


def load_absorbers_for_sample_ids(lmdb_path: str, sample_ids: np.ndarray) -> List[str]:
    absorbers: List[str] = []
    env = open_lmdb(lmdb_path)
    with env.begin(write=False) as txn:
        for sample_id in sample_ids.tolist():
            item = fetch_lmdb_sample(txn, int(sample_id))
            absorber = str(item.get("absorbing_atom_type", "")).strip()
            if not absorber:
                atoms = item.get("atoms", [])
                absorber = str(atoms[0]).strip() if len(atoms) > 0 else ""
            absorbers.append(absorber)
    env.close()
    return absorbers


def find_rows_by_formula(
    lmdb_path: str,
    sample_ids: np.ndarray,
    target_formula: str,
    max_hits: int,
) -> np.ndarray:
    target = str(target_formula).strip()
    if not target:
        return np.zeros((0,), dtype=np.int64)

    max_hits = max(1, int(max_hits))
    hits: List[int] = []
    env = open_lmdb(lmdb_path)
    with env.begin(write=False) as txn:
        for row_idx, sid in enumerate(sample_ids.tolist()):
            item = fetch_lmdb_sample(txn, int(sid))
            atoms = [str(s) for s in item.get("atoms", [])]
            if formula_from_symbols(atoms) == target:
                hits.append(int(row_idx))
                if len(hits) >= max_hits:
                    break
    env.close()
    return np.asarray(hits, dtype=np.int64)


def formula_from_symbols(symbols: Sequence[str]) -> str:
    counts: Dict[str, int] = {}
    for s in symbols:
        ss = str(s)
        counts[ss] = counts.get(ss, 0) + 1

    if "C" in counts:
        ordered = ["C"] + (["H"] if "H" in counts else [])
        ordered += sorted([s for s in counts.keys() if s not in {"C", "H"}], key=lambda x: atomic_numbers.get(x, 999))
    else:
        ordered = sorted(counts.keys(), key=lambda x: atomic_numbers.get(x, 999))
    return "".join(f"{s}{'' if counts[s] == 1 else counts[s]}" for s in ordered)


def canonicalize_coords(coords: np.ndarray) -> np.ndarray:
    xyz = np.asarray(coords, dtype=np.float64)
    xyz = xyz - xyz.mean(axis=0, keepdims=True)
    if xyz.shape[0] >= 3:
        try:
            _, _, vh = np.linalg.svd(xyz, full_matrices=False)
            xyz = xyz @ vh.T
        except np.linalg.LinAlgError:
            pass
    scale = float(np.max(np.linalg.norm(xyz, axis=1)))
    if scale > 1e-8:
        xyz = xyz / scale
    return xyz.astype(np.float32)


def infer_bonds(coords: np.ndarray, symbols: Sequence[str], max_neighbors: int = 6) -> np.ndarray:
    n = int(coords.shape[0])
    if n < 2:
        return np.zeros((0, 2), dtype=np.int32)

    z = np.array([atomic_numbers.get(str(s), 0) for s in symbols], dtype=np.int32)
    radii = np.array(
        [
            covalent_radii[zi] if 0 <= zi < len(covalent_radii) and covalent_radii[zi] > 0 else 0.8
            for zi in z
        ],
        dtype=np.float32,
    )
    dist = squareform(pdist(coords))
    thresh = 1.12 * (radii[:, None] + radii[None, :]) + 0.07
    pairs = np.column_stack(np.where(np.triu((dist > 0.12) & (dist <= thresh), k=1)))
    if pairs.size == 0:
        return np.zeros((0, 2), dtype=np.int32)

    lengths = dist[pairs[:, 0], pairs[:, 1]]
    order = np.argsort(lengths)
    deg = np.zeros(n, dtype=np.int32)
    selected = []
    max_neighbors = max(1, int(max_neighbors))
    for idx in order:
        i = int(pairs[idx, 0])
        j = int(pairs[idx, 1])
        if deg[i] >= max_neighbors or deg[j] >= max_neighbors:
            continue
        selected.append((i, j))
        deg[i] += 1
        deg[j] += 1
    return np.asarray(selected, dtype=np.int32) if selected else np.zeros((0, 2), dtype=np.int32)


def atom_color(symbol: str) -> Tuple[float, float, float]:
    z = atomic_numbers.get(symbol, 0)
    if 0 < z < len(jmol_colors):
        c = jmol_colors[z]
        return float(c[0]), float(c[1]), float(c[2])
    return 0.55, 0.55, 0.55


def atom_size(symbol: str) -> float:
    z = atomic_numbers.get(symbol, 0)
    r = covalent_radii[z] if 0 <= z < len(covalent_radii) and covalent_radii[z] > 0 else 0.85
    # Keep atom marker size consistent with plot_structure_spectrum_retrieval.py::symbol_size
    return 110.0 * (r / 0.75) ** 2


def draw_box_frame(ax, rad: float) -> None:
    corners = np.array(
        [
            [-rad, -rad, -rad],
            [rad, -rad, -rad],
            [rad, rad, -rad],
            [-rad, rad, -rad],
            [-rad, -rad, rad],
            [rad, -rad, rad],
            [rad, rad, rad],
            [-rad, rad, rad],
        ],
        dtype=np.float32,
    )
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for i, j in edges:
        ax.plot(
            [corners[i, 0], corners[j, 0]],
            [corners[i, 1], corners[j, 1]],
            [corners[i, 2], corners[j, 2]],
            color="#b9b9b9",
            lw=0.95,
            alpha=0.85,
            zorder=1,
        )


def draw_element_color_key(ax, atoms: Sequence[str]) -> None:
    uniq = sorted({str(s) for s in atoms}, key=lambda x: atomic_numbers.get(x, 999))
    if len(uniq) == 0:
        return

    handles = []
    for sym in uniq:
        color = atom_color(sym)
        handles.append(
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="None",
                markerfacecolor=color,
                markeredgecolor="#555555",
                markeredgewidth=0.9,
                markersize=8.8,
                label=sym,
            )
        )

    # Draw element legend on the right side of the spectrum axes.
    ax.legend(
        handles=handles,
        title="Elements",
        title_fontproperties={'weight': 'bold'},
        loc="center left",
        bbox_to_anchor=(1.03, 0.5),
        borderaxespad=0.0,
        frameon=False,
        fontsize=9.0,
        labelspacing=0.5,
        handletextpad=0.45,
        handlelength=1.0,
        ncol=1,
    )


def draw_structure(ax, atoms: Sequence[str], coords: np.ndarray, draw_bonds: bool = False) -> None:
    xyz = canonicalize_coords(coords)
    if draw_bonds:
        bonds = infer_bonds(xyz, atoms, max_neighbors=6)
        for i, j in bonds:
            ax.plot(
                [xyz[i, 0], xyz[j, 0]],
                [xyz[i, 1], xyz[j, 1]],
                [xyz[i, 2], xyz[j, 2]],
                color="#8a8a8a",
                lw=0.7,
                alpha=0.45,
                zorder=2,
            )

    colors = [atom_color(str(s)) for s in atoms]
    sizes = [atom_size(str(s)) for s in atoms]
    ax.scatter(
        xyz[:, 0], xyz[:, 1], xyz[:, 2],
        c=colors, s=sizes, edgecolors="#222222", linewidths=0.28, alpha=0.97, zorder=3
    )
    rad = max(1.05, float(np.abs(xyz).max()) * 1.15)
    draw_box_frame(ax, rad=rad)
    ax.set_xlim(-rad, rad)
    ax.set_ylim(-rad, rad)
    ax.set_zlim(-rad, rad)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=21, azim=-55)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.grid(False)
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_zlabel("")
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.xaxis.pane.set_edgecolor((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.pane.set_edgecolor((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.pane.set_edgecolor((1.0, 1.0, 1.0, 0.0))
    ax.xaxis.line.set_color((1.0, 1.0, 1.0, 0.0))
    ax.yaxis.line.set_color((1.0, 1.0, 1.0, 0.0))
    ax.zaxis.line.set_color((1.0, 1.0, 1.0, 0.0))
    # Element color key is drawn alongside the spectrum panel.


def make_vis_samples(
    selected_rows: np.ndarray,
    sample_ids: np.ndarray,
    pred: np.ndarray,
    tgt: np.ndarray,
    metrics: Dict[str, np.ndarray],
    valid_lmdb_path: str,
    ele_energy_dict: Dict[str, Tuple[float, float]],
) -> List[VisSample]:
    out = []
    env = open_lmdb(valid_lmdb_path)
    with env.begin(write=False) as txn:
        for idx in selected_rows.tolist():
            sid = int(sample_ids[idx])
            item = fetch_lmdb_sample(txn, sid)
            atoms = [str(s) for s in item.get("atoms", [])]
            coords = np.asarray(item.get("coordinates"), dtype=np.float32)
            absorber = str(item.get("absorbing_atom_type", "")).strip()
            if not absorber and len(atoms) > 0:
                absorber = atoms[0]
            try:
                e0_pred_ev = restore_energy_from_norm(float(pred[idx, 0]), absorber, ele_energy_dict)
                e0_true_ev = restore_energy_from_norm(float(tgt[idx, 0]), absorber, ele_energy_dict)
            except Exception:
                e0_pred_ev = float(pred[idx, 0])
                e0_true_ev = float(tgt[idx, 0])
            e0_abs_ev = abs(e0_pred_ev - e0_true_ev)
            out.append(
                VisSample(
                    sample_id=sid,
                    r2_intensity=float(metrics["r2_int"][idx]),
                    e0_pred_ev=float(e0_pred_ev),
                    e0_true_ev=float(e0_true_ev),
                    e0_abs_ev=float(e0_abs_ev),
                    mae_intensity=float(metrics["mae_int"][idx]),
                    mse_intensity=float(metrics["mse_int"][idx]),
                    atoms=atoms,
                    coordinates=coords,
                    pred=np.asarray(pred[idx], dtype=np.float32),
                    target=np.asarray(tgt[idx], dtype=np.float32),
                    formula=formula_from_symbols(atoms),
                    absorber=absorber,
                )
            )
    env.close()
    return out


def save_figure(fig: plt.Figure, base_path: str, dpi: int) -> None:
    fig.savefig(f"{base_path}.pdf", bbox_inches="tight")
    fig.savefig(f"{base_path}.png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def configure_spectrum_xaxis(ax, pred_e0_ev: float) -> None:
    x_min = float(pred_e0_ev) - SPECTRUM_LEFT_PAD_EV
    x_max = float(pred_e0_ev) + SPECTRUM_WINDOW_EV + SPECTRUM_RIGHT_PAD_EV
    ax.set_xlim(x_min, x_max)

    next_tick = math.ceil(float(pred_e0_ev) / SPECTRUM_TICK_STEP_EV) * SPECTRUM_TICK_STEP_EV
    if next_tick <= float(pred_e0_ev) + 1e-8:
        next_tick += SPECTRUM_TICK_STEP_EV

    ticks = [float(pred_e0_ev)]
    tick = next_tick
    while tick <= x_max + 1e-8:
        ticks.append(float(tick))
        tick += SPECTRUM_TICK_STEP_EV

    labels = [""] + [f"{tick:.0f}" for tick in ticks[1:]]
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)


def plot_single_case(
    sample: VisSample,
    rank_id: int,
    out_dir: str,
    dpi: int,
    draw_bonds: bool,
    name_prefix: str = "top",
) -> None:
    fig = plt.figure(figsize=(9.8, 3.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.35], wspace=0.22)

    ax3d = fig.add_subplot(gs[0, 0], projection="3d")
    draw_structure(ax3d, sample.atoms, sample.coordinates, draw_bonds=draw_bonds)
    ax3d.text2D(0.5, -0.08, sample.formula, transform=ax3d.transAxes, ha="center", va="top", fontsize=10)

    ax = fig.add_subplot(gs[0, 1])
    n_pts = int(sample.pred.shape[0] - 1)
    x_pred = sample.e0_pred_ev + np.arange(n_pts, dtype=np.float64) * SPECTRUM_STEP_EV
    x_true = sample.e0_true_ev + np.arange(n_pts, dtype=np.float64) * SPECTRUM_STEP_EV
    ax.plot(x_true, sample.target[1:], color="#1f1f1f", linewidth=1.8, label="GT(I)")
    ax.plot(x_pred, sample.pred[1:], color="#2f78b7", linewidth=1.7, linestyle="--", label="Pred(I)")
    ax.scatter(
        [sample.e0_pred_ev],
        [0.0],
        transform=ax.get_xaxis_transform(),
        marker="v",
        s=42,
        color="#2f78b7",
        edgecolors="none",
        clip_on=False,
        zorder=6,
    )
    ax.axvline(sample.e0_true_ev, color="#d62728", linewidth=1.2, linestyle="--", alpha=0.95, label=r"GT($E_0$)")
    ax.set_xlabel("Energy Grid (eV)")
    ax.set_ylabel("Intensity")
    ax.grid(alpha=0.25, linestyle="--", linewidth=0.6)
    configure_spectrum_xaxis(ax, sample.e0_pred_ev)
    
    pred_e0_proxy = Line2D(
        [0], [0],
        marker="v",
        linestyle="None",
        color="#2f78b7",
        markerfacecolor="#2f78b7",
        markersize=6.5,
        label=r"Pred($E_0$)",
    )
    handles, labels = ax.get_legend_handles_labels()
    handles.append(pred_e0_proxy)
    labels.append(r"Pred($E_0$)")

    # Place the curve/anchor legend as a vertical block
    # inside the right-middle area of the spectrum panel.
    leg_lines = ax.legend(
        handles,
        labels,
        loc="center right",
        bbox_to_anchor=(0.96, 0.6),
        frameon=False,
        borderaxespad=0.0,
        ncol=1,
        fontsize=9.2,
        handletextpad=0.45,
        labelspacing=0.35,
        handlelength=1.8,
    )
    ax.add_artist(leg_lines)
    
    # Add the element color key on the right of the spectrum axes.
    draw_element_color_key(ax, sample.atoms)

    ax.text(
        0.98,
        0.06,
        rf"$|\Delta E_0|$={sample.e0_abs_ev:.3f} eV" "\n"
        rf"$R^2(I)$={sample.r2_intensity:.4f}",
        transform=ax.transAxes,
        va="bottom",
        ha="right",
        fontsize=12,
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#aaaaaa", alpha=0.92),
    )

    base = os.path.join(out_dir, f"{name_prefix}{rank_id:02d}_sid{sample.sample_id}")
    save_figure(fig, base, dpi=dpi)


def plot_overview(
    samples: List[VisSample],
    out_dir: str,
    dpi: int,
    draw_bonds: bool,
    overview_name: str = "forward_top_matches_overview",
) -> None:
    if len(samples) == 0:
        return
    rows = len(samples)
    # Wider figure to accommodate the right-side legend.
    fig = plt.figure(figsize=(11.5, 3.0 * rows))
    gs = fig.add_gridspec(rows, 2, width_ratios=[1.0, 1.4], hspace=0.34, wspace=0.2)

    for r, s in enumerate(samples):
        ax3d = fig.add_subplot(gs[r, 0], projection="3d")
        draw_structure(ax3d, s.atoms, s.coordinates, draw_bonds=draw_bonds)
        ax3d.text2D(0.5, -0.08, s.formula, transform=ax3d.transAxes, ha="center", va="top", fontsize=9.8)

        ax = fig.add_subplot(gs[r, 1])
        n_pts = int(s.pred.shape[0] - 1)
        x_pred = s.e0_pred_ev + np.arange(n_pts, dtype=np.float64) * SPECTRUM_STEP_EV
        x_true = s.e0_true_ev + np.arange(n_pts, dtype=np.float64) * SPECTRUM_STEP_EV
        ax.plot(x_true, s.target[1:], color="#111111", linewidth=1.45, label="GT(I)")
        ax.plot(x_pred, s.pred[1:], color="#2f78b7", linewidth=1.4, linestyle="--", label="Pred(I)")
        ax.scatter(
            [s.e0_pred_ev],
            [0.0],
            transform=ax.get_xaxis_transform(),
            marker="v",
            s=32,
            color="#2f78b7",
            edgecolors="none",
            clip_on=False,
            zorder=6,
        )
        ax.axvline(s.e0_true_ev, color="#d62728", linewidth=1.1, linestyle="--", alpha=0.92, label=r"GT($E_0$)")
        ax.grid(alpha=0.2, linestyle="--", linewidth=0.55)
        configure_spectrum_xaxis(ax, s.e0_pred_ev)
        
        # Handle legends
        if r == 0:
            pred_e0_proxy = Line2D(
                [0], [0],
                marker="v",
                linestyle="None",
                color="#2f78b7",
                markerfacecolor="#2f78b7",
                markersize=6.0,
                label=r"Pred($E_0$)",
            )
            handles, labels = ax.get_legend_handles_labels()
            handles.append(pred_e0_proxy)
            labels.append(r"Pred($E_0$)")
            leg_lines = ax.legend(
                handles,
                labels,
                loc="center right",
                bbox_to_anchor=(0.82, 0.76),
                frameon=False,
                borderaxespad=0.0,
                ncol=1,
                fontsize=8.6,
                handletextpad=0.35,
                labelspacing=0.28,
                handlelength=1.6,
            )
            ax.add_artist(leg_lines)
            
        draw_element_color_key(ax, s.atoms)

        ax.set_ylabel("Intensity")
        ax.set_xlabel("Energy Grid (eV)")
        info_text = (
            rf"$|\Delta E_0|$={abs(s.e0_true_ev - s.e0_pred_ev):.3f} eV" "\n"
            rf"$R^2(I)$={s.r2_intensity:.4f}"
        )
        ax.text(
            0.98,
            0.03,
            info_text,
            transform=ax.transAxes,
            fontsize=8.6,
            ha="right",
            va="bottom",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#bbbbbb", alpha=0.9),
        )
    save_figure(fig, os.path.join(out_dir, overview_name), dpi=dpi)


def save_metadata(
    samples: List[VisSample],
    out_dir: str,
    metadata_name: str = "selected_top_matches.json",
) -> None:
    payload = []
    for rank, s in enumerate(samples, start=1):
        payload.append(
            {
                "rank": rank,
                "sample_id": s.sample_id,
                "formula": s.formula,
                "absorber": s.absorber,
                "r2_intensity": s.r2_intensity,
                "e0_pred_ev": s.e0_pred_ev,
                "e0_true_ev": s.e0_true_ev,
                "e0_abs_ev": s.e0_abs_ev,
                "mae_intensity": s.mae_intensity,
                "mse_intensity": s.mse_intensity,
                "num_atoms": len(s.atoms),
            }
        )
    with open(os.path.join(out_dir, metadata_name), "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)


def export_sample_group(
    samples: List[VisSample],
    out_dir: str,
    dpi: int,
    draw_bonds: bool,
    name_prefix: str,
    overview_name: str,
    metadata_name: str,
) -> None:
    os.makedirs(out_dir, exist_ok=True)
    save_metadata(samples, out_dir, metadata_name=metadata_name)
    for rank, s in enumerate(samples, start=1):
        plot_single_case(
            sample=s,
            rank_id=rank,
            out_dir=out_dir,
            dpi=dpi,
            draw_bonds=draw_bonds,
            name_prefix=name_prefix,
        )
    plot_overview(
        samples,
        out_dir=out_dir,
        dpi=dpi,
        draw_bonds=draw_bonds,
        overview_name=overview_name,
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    set_plot_style()
    os.makedirs(args.output_dir, exist_ok=True)
    ele_energy_dict = load_element_energy_dict(args.energy_csv)

    config = load_config(args.config)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Forward checkpoint: {checkpoint_path}")

    model = build_forward_model(config, checkpoint_path, device)
    task = model.structure_encoder.task

    if isinstance(model, XASForwardRAG):
        build_spectrum_bank(
            model=model,
            task=task,
            batch_size=args.bank_batch_size,
            num_workers=args.num_workers,
            seed=args.seed,
            device=device,
            max_bank_samples=args.bank_max_samples,
        )

    pred_np, tgt_np, sid_np = run_inference(
        model=model,
        task=task,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        seed=args.seed,
        device=device,
        max_samples=args.max_samples,
    )
    print(f"[INFO] Inference samples: {len(sid_np)}")

    valid_lmdb = config.get("paths", {}).get("valid_lmdb", "")
    if args.split == "train":
        lmdb_path = config.get("paths", {}).get("train_lmdb", "")
    else:
        lmdb_path = valid_lmdb
    if not lmdb_path or not os.path.exists(lmdb_path):
        raise FileNotFoundError(f"Cannot find LMDB for split={args.split}: {lmdb_path}")

    absorbers = load_absorbers_for_sample_ids(lmdb_path, sid_np)
    metrics = compute_sample_metrics(pred_np, tgt_np, absorbers, ele_energy_dict)

    agg = compute_aggregate_metrics(metrics)
    print_metrics_table(agg)

    agg_path = os.path.join(args.output_dir, "metrics.json")
    with open(agg_path, "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)
    print(f"[INFO] Aggregate metrics saved to: {agg_path}")

    per_sample_rows = []
    for i, sid in enumerate(sid_np):
        per_sample_rows.append({
            "lmdb_id": int(sid),
            "absorber": absorbers[i],
            "MAE_E0_eV": float(metrics["e0_abs_ev"][i]),
            "MAE_I": float(metrics["mae_int"][i]),
            "MSE_I": float(metrics["mse_int"][i]),
            "R2_I": float(metrics["r2_int"][i]),
        })
    per_sample_path = os.path.join(args.output_dir, "metrics_per_sample.json")
    with open(per_sample_path, "w", encoding="utf-8") as f:
        json.dump(per_sample_rows, f, indent=2)
    print(f"[INFO] Per-sample metrics saved to: {per_sample_path}")
    print("\n  lmdb_id  R2(I)     MAE(I)    MAE(E0,eV)")
    print("  " + "-" * 42)
    for r in sorted(per_sample_rows, key=lambda x: -x["R2_I"]):
        print(f"  {r['lmdb_id']:>7d}  {r['R2_I']:>+7.3f}  {r['MAE_I']:>7.4f}  {r['MAE_E0_eV']:>9.4f}")

    if args.no_vis:
        print("[DONE] Metrics-only mode. Skipping visualization.")
        return

    # Optional: export specific formula-matched cases first (auditable, non-cherry-picked by ID).
    if str(args.plot_formula).strip():
        formula_rows = find_rows_by_formula(
            lmdb_path=lmdb_path,
            sample_ids=sid_np,
            target_formula=str(args.plot_formula).strip(),
            max_hits=int(args.plot_formula_topn),
        )
        if formula_rows.size == 0:
            print(f"[WARN] No samples found for formula='{args.plot_formula}' in split='{args.split}'.")
        else:
            formula_samples = make_vis_samples(
                selected_rows=formula_rows,
                sample_ids=sid_np,
                pred=pred_np,
                tgt=tgt_np,
                metrics=metrics,
                valid_lmdb_path=lmdb_path,
                ele_energy_dict=ele_energy_dict,
            )
            safe_formula = str(args.plot_formula).strip().replace("/", "_").replace(" ", "")
            formula_out_dir = os.path.join(args.output_dir, args.plot_formula_dir_name, f"formula_{safe_formula}")
            export_sample_group(
                formula_samples,
                out_dir=formula_out_dir,
                dpi=args.dpi,
                draw_bonds=args.draw_bonds,
                name_prefix="formula",
                overview_name=f"forward_formula_{safe_formula}_overview",
                metadata_name="selected_formula_samples.json",
            )
            print(f"[INFO] Formula visualization exported to: {formula_out_dir}")

    selected_rows = rank_best_samples(metrics, topn=args.topn)
    plot_rows = selected_rows[: min(args.plot_topn, len(selected_rows))]

    top_samples = make_vis_samples(
        selected_rows=selected_rows,
        sample_ids=sid_np,
        pred=pred_np,
        tgt=tgt_np,
        metrics=metrics,
        valid_lmdb_path=lmdb_path,
        ele_energy_dict=ele_energy_dict,
    )
    vis_samples = make_vis_samples(
        selected_rows=plot_rows,
        sample_ids=sid_np,
        pred=pred_np,
        tgt=tgt_np,
        metrics=metrics,
        valid_lmdb_path=lmdb_path,
        ele_energy_dict=ele_energy_dict,
    )
    save_metadata(top_samples, args.output_dir, metadata_name="selected_top_matches.json")
    for rank, s in enumerate(vis_samples, start=1):
        plot_single_case(
            sample=s,
            rank_id=rank,
            out_dir=args.output_dir,
            dpi=args.dpi,
            draw_bonds=args.draw_bonds,
            name_prefix="top",
        )
    plot_overview(
        vis_samples,
        out_dir=args.output_dir,
        dpi=args.dpi,
        draw_bonds=args.draw_bonds,
        overview_name="forward_top_matches_overview",
    )

    random_rows = sample_random_rows(
        total_count=len(sid_np),
        sample_size=args.random_plot_topn,
        exclude_rows=selected_rows,
        seed=args.seed + 2026,
    )
    if len(random_rows) > 0:
        random_samples = make_vis_samples(
            selected_rows=random_rows,
            sample_ids=sid_np,
            pred=pred_np,
            tgt=tgt_np,
            metrics=metrics,
            valid_lmdb_path=lmdb_path,
            ele_energy_dict=ele_energy_dict,
        )
        random_out_dir = os.path.join(args.output_dir, args.random_dir_name)
        export_sample_group(
            random_samples,
            out_dir=random_out_dir,
            dpi=args.dpi,
            draw_bonds=args.draw_bonds,
            name_prefix="random",
            overview_name="forward_random_matches_overview",
            metadata_name="selected_random_samples.json",
        )
        print(f"[INFO] Random visualization subset exported to: {random_out_dir}")

    print(f"[DONE] Visualization exported to: {args.output_dir}")
    print("[DONE] Files: selected_top_matches.json + topXX_sid*.pdf/.png + overview.")


if __name__ == "__main__":
    main()