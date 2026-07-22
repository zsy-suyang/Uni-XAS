"""
XASLip:
python testing/clip_test.py --config /internfs/zsy/proj/SPT_rc2/config/ablation_unixas.yml   --checkpoint /internfs/zsy/proj/SPT_rc2/outputs/checkpoints/xaslip_20260311_0402=XASLip+PA/best_score.pth   --retrieval-modes global,within_absorber,within_absorber_same_node   --run-name diagnostic_test

# Dual-Stream Baseline 0.3161 
python testing/clip_test.py --config /internfs/zsy/proj/SPT_rc2/config/ablation_unixas.yml   --checkpoint /internfs/zsy/proj/SPT_rc2/outputs/clip_ablation/xaslip_20260302_1714=S2/best_score.pth   --retrieval-modes global,within_absorber,within_absorber_same_node   --run-name diagnostic_test
# + PA
python testing/clip_test.py --config /internfs/zsy/proj/SPT_rc2/config/ablation_unixas.yml   --checkpoint /internfs/zsy/proj/SPT_rc2/outputs/clip_ablation/xaslip_20260302_1732=S2+PA/best_score.pth   --retrieval-modes global,within_absorber,within_absorber_same_node   --run-name diagnostic_test


# Element
python testing/clip_test.py --config /internfs/zsy/proj/SPT_rc2/config/ablation_unixas.yml   --checkpoint /internfs/zsy/proj/SPT_rc2/outputs/checkpoints/xaslip_20260311_0402=XASLip+PA/best_score.pth   --retrieval-modes global,within_absorber,within_absorber_same_node   --run-name diagnostic_test_Fe --absorber-subset Fe

siglip2:
python testing/clip_test.py --config /internfs/zsy/proj/SPT_rc2/config/ablation_siglip.yml   --checkpoint /internfs/zsy/proj/SPT_rc2/outputs/clip_ablation/siglip2_20260302_1715=S2/best_score.pth   --retrieval-modes global,within_absorber,within_absorber_same_node   --run-name diagnostic_test

python testing/clip_test.py --config /internfs/zsy/proj/SPT_rc2/config/ablation_siglip.yml   --checkpoint /internfs/zsy/proj/SPT_rc2/outputs/clip_ablation/siglip2_20260302_1715=S2/best_score.pth   --retrieval-modes global,within_absorber,within_absorber_same_node   --run-name diagnostic_test_Fe --absorber-subset Fe


# 只看 Fe 子集上的三种指标
python testing/clip_test.py --absorber-subset Fe ...

# 看验证集里各中心原子数量
python testing/clip_test.py ... --list-absorbers

# 论文主表/消融：加可读标签
python testing/clip_test.py ... --run-name tab_clip_main

# 固定写同一目录（旧行为）
python testing/clip_test.py ... --flat-output --output-dir /path/to/one_folder


python testing/clip_test.py \
  --config /internfs/zsy/proj/SPT_rc2/config/ablation_unixas.yml \
  --checkpoint /internfs/zsy/proj/SPT_rc2/outputs/checkpoints/xaslip_20260311_0402=XASLip+PA/best_score.pth \
  --retrieval-modes global,within_absorber,within_absorber_same_node \
  --workflow visualize_then_metrics \
  --no-bonds \
  --num-candidates 30 \
  --run-name vis_30cases \
  --vis-gt-rank-min 1 \
  --vis-gt-rank-max 1 
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from ase.data import atomic_numbers, chemical_symbols

# Ensure repo root is on sys.path even when running as a script:
#   python testing/clip_test.py ...
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from plots.plot_clip_acmmm import (
    build_model,
    build_valid_loader,
    load_config,
    set_random_seed,
)

from plots.plot_structure_spectrum_retrieval import (
    build_absorber_labels,
    build_entries_for_query,
    export_components,
    open_lmdb_readonly,
    plot_composite_figure,
    resolve_candidate_rows,
    resolve_valid_lmdb,
    save_metadata,
    set_pub_style,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CLIP retrieval test with optional absorber-aware evaluation and visualization."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="/internfs/zsy/proj/SPT_rc2/config/ablation_unixas.yml",
        help="YAML config used for model and dataloader.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="/internfs/zsy/proj/SPT_rc2/outputs/clip_ablation/xaslip_20260302_1732=S2+PA/best_score.pth",
        help="CLIP checkpoint path (*.pth).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(_REPO_ROOT, "testing", "clip_test_outputs"),
        help=(
            "Base output directory. By default each run creates a unique subfolder under "
            "<output-dir>/runs/... (see --run-name, --flat-output)."
        ),
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help="Optional tag appended to the auto-generated run folder name (for paper runs / ablations).",
    )
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Write metrics directly into --output-dir without creating a timestamped runs/ subfolder.",
    )
    parser.add_argument(
        "--workflow",
        type=str,
        default="metrics_only",
        choices=["metrics_only", "visualize_then_metrics"],
        help="Run only metrics, or run visualization first then metrics.",
    )
    parser.add_argument(
        "--valid-lmdb",
        type=str,
        default="",
        help="Override valid LMDB path. Empty means using config paths.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=512,
        help="Batch size for embedding extraction.",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=8,
        help="Dataloader workers.",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Maximum samples for extraction (0 means full valid set).",
    )
    parser.add_argument(
        "--metric-chunk-size",
        type=int,
        default=512,
        help="Chunk size used for exact ranking metrics.",
    )
    parser.add_argument(
        "--metric-ks",
        type=str,
        default="1,5,10",
        help="Comma-separated K list for retrieval metrics.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed.",
    )

    absorber_group = parser.add_mutually_exclusive_group()
    absorber_group.add_argument(
        "--same-absorber-first",
        dest="same_absorber_first",
        action="store_true",
        help=(
            "Enable absorber-aware visualization: rank within same absorber class first "
            "(retrieval metrics are controlled by --retrieval-modes)."
        ),
    )
    absorber_group.add_argument(
        "--no-same-absorber-first",
        dest="same_absorber_first",
        action="store_false",
        help="Disable absorber-aware candidate ranking in visualization.",
    )
    parser.set_defaults(same_absorber_first=None)

    parser.add_argument(
        "--retrieval-modes",
        type=str,
        default="global,within_absorber,within_absorber_same_node",
        help=(
            "Comma-separated retrieval settings to report (default: all). "
            "global = full candidate pool; "
            "within_absorber = each query ranked only among same absorber species; "
            "within_absorber_same_node = same as within_absorber but candidates must also match "
            "structure size (#atoms in sequence, excluding BOS/EOS)."
        ),
    )
    parser.add_argument(
        "--absorber-subset",
        type=str,
        default="",
        help=(
            "Optional absorber element symbol (e.g. Fe, Cu). When set, restrict queries and "
            "gallery to this species (square submatrix). Empty = use all test samples."
        ),
    )
    parser.add_argument(
        "--list-absorbers",
        action="store_true",
        help="Print per-absorber sample counts from extracted embeddings and exit.",
    )

    # Visualization options (used when workflow=visualize_then_metrics)
    parser.add_argument(
        "--vis-output-dir",
        type=str,
        default="",
        help="Visualization output directory. Defaults to <output-dir>/retrieval_vis.",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="retrieval_candidates",
        help="Case folder prefix for visualization outputs.",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=4,
        help="Top-k retrieval columns for each visualization case.",
    )
    parser.add_argument(
        "--num-candidates",
        type=int,
        default=4,
        help="Number of query cases to visualize.",
    )
    parser.add_argument(
        "--candidate-pool-size",
        type=int,
        default=3000,
        help="Pool size used by auto candidate selection.",
    )
    parser.add_argument(
        "--vis-gt-rank-min",
        type=int,
        default=1,
        help=(
            "Minimum allowed global P2S ground-truth rank for auto-selected visualization cases. "
            "Ignored when --query-row-index or --query-sample-id is set."
        ),
    )
    parser.add_argument(
        "--vis-gt-rank-max",
        type=int,
        default=3,
        help=(
            "Maximum allowed global P2S ground-truth rank for auto-selected visualization cases. "
            "Ignored when --query-row-index or --query-sample-id is set."
        ),
    )
    prefer_group = parser.add_mutually_exclusive_group()
    prefer_group.add_argument(
        "--prefer-non-top1",
        dest="prefer_non_top1",
        action="store_true",
        help=(
            "When auto-selecting visualization cases, prefer rows whose global P2S GT rank is "
            "greater than 1 but still within --vis-gt-rank-max."
        ),
    )
    prefer_group.add_argument(
        "--no-prefer-non-top1",
        dest="prefer_non_top1",
        action="store_false",
        help="Disable the non-top1 preference and sample uniformly from the requested GT-rank range.",
    )
    parser.set_defaults(prefer_non_top1=True)
    fill_group = parser.add_mutually_exclusive_group()
    fill_group.add_argument(
        "--allow-rank1-fill",
        dest="allow_rank1_fill",
        action="store_true",
        help=(
            "If there are not enough auto-selected cases in the requested GT-rank range, "
            "allow rank1 rows to fill the remaining slots."
        ),
    )
    fill_group.add_argument(
        "--no-rank1-fill",
        dest="allow_rank1_fill",
        action="store_false",
        help="Do not use rank1 rows to fill missing auto-selected visualization cases.",
    )
    parser.set_defaults(allow_rank1_fill=True)
    parser.add_argument(
        "--query-row-index",
        type=int,
        default=-1,
        help="Manual query row index (-1 means auto).",
    )
    parser.add_argument(
        "--query-sample-id",
        type=int,
        default=-1,
        help="Manual query sample id in LMDB (-1 means auto).",
    )
    parser.add_argument(
        "--exclude-self",
        action="store_true",
        help="Exclude query itself from top-k list in visualization.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=600,
        help="Visualization export dpi.",
    )
    parser.add_argument(
        "--no-components",
        action="store_true",
        help="Disable per-component figure exports.",
    )
    parser.add_argument("--show-id", action="store_true", help="Show sample IDs in figures.")
    parser.add_argument("--show-sim", action="store_true", help="Show similarity values in figures.")
    parser.add_argument(
        "--show-spec-cos",
        action="store_true",
        help="When --show-sim is on, also show same-modal spectrum cosine.",
    )
    parser.add_argument(
        "--sim-display-mode",
        type=str,
        default="norm",
        choices=["raw", "norm"],
        help="Display mode for shown similarity text.",
    )
    parser.add_argument("--no-bonds", action="store_true", help="Disable atom-atom bond lines.")
    parser.add_argument("--max-neighbors", type=int, default=6, help="Max neighbors for bond drawing.")
    return parser.parse_args()


def parse_metric_ks(spec: str) -> List[int]:
    vals: List[int] = []
    for item in str(spec).split(","):
        item = item.strip()
        if not item:
            continue
        vals.append(int(item))
    vals = sorted(set(k for k in vals if k > 0))
    if len(vals) == 0:
        return [1, 5, 10]
    return vals


def move_to_device(obj, device: torch.device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    return obj


def _count_atoms_per_sample(batch: dict, pad_idx: int) -> torch.Tensor:
    """Atom count from token layout [BOS, atoms..., EOS, PAD...]."""
    src_tokens = batch["net_input"]["src_tokens"]
    not_pad = src_tokens.ne(int(pad_idx))
    num_atoms = not_pad.sum(dim=1) - 2
    return num_atoms.clamp(min=1)


@torch.no_grad()
def extract_embeddings_with_meta(
    model: torch.nn.Module,
    data_iter,
    device: torch.device,
    max_samples: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    all_struct, all_spec, all_raw_spec = [], [], []
    sample_ids: List[int] = []
    absorber_ids: List[int] = []
    num_atoms_list: List[int] = []
    fallback_counter = 0
    pad_idx = int(getattr(model.structure_encoder, "pad_idx", -1))

    for batch in data_iter:
        batch = move_to_device(batch, device)
        spec_target = batch["target"]["finetune_target"]

        struct_emb, spec_emb = model(batch, spec_target)
        all_struct.append(struct_emb.detach().cpu())
        all_spec.append(spec_emb.detach().cpu())

        raw = spec_target.detach().cpu().float()
        if raw.ndim == 3 and raw.shape[-1] == 1:
            raw = raw.squeeze(-1)
        all_raw_spec.append(raw)

        sid = batch.get("target", {}).get("sample_idx", None)
        if sid is not None and torch.is_tensor(sid):
            sid_list = sid.detach().cpu().view(-1).tolist()
            sample_ids.extend(sid_list)
            fallback_counter = int(sample_ids[-1]) + 1 if len(sample_ids) > 0 else fallback_counter
        else:
            bsz = struct_emb.shape[0]
            sample_ids.extend(list(range(fallback_counter, fallback_counter + bsz)))
            fallback_counter += bsz

        gid = batch.get("target", {}).get("absorber_group_id", None)
        if gid is not None and torch.is_tensor(gid):
            absorber_ids.extend(gid.detach().cpu().view(-1).tolist())
        else:
            absorber_ids.extend([-1] * int(struct_emb.shape[0]))

        if pad_idx >= 0:
            na = _count_atoms_per_sample(batch, pad_idx).detach().cpu().view(-1).tolist()
            num_atoms_list.extend(int(x) for x in na)
        else:
            num_atoms_list.extend([-1] * int(struct_emb.shape[0]))

        if max_samples > 0 and len(sample_ids) >= max_samples:
            break

    struct = F.normalize(torch.cat(all_struct, dim=0), p=2, dim=-1)
    spec = F.normalize(torch.cat(all_spec, dim=0), p=2, dim=-1)
    raw_spec = torch.cat(all_raw_spec, dim=0)
    sample_ids_np = np.asarray(sample_ids, dtype=np.int64)
    absorber_ids_np = np.asarray(absorber_ids, dtype=np.int64)
    num_atoms_np = np.asarray(num_atoms_list, dtype=np.int64)

    if max_samples > 0:
        struct = struct[:max_samples]
        spec = spec[:max_samples]
        raw_spec = raw_spec[:max_samples]
        sample_ids_np = sample_ids_np[:max_samples]
        absorber_ids_np = absorber_ids_np[:max_samples]
        num_atoms_np = num_atoms_np[:max_samples]

    return struct, spec, raw_spec, sample_ids_np, absorber_ids_np, num_atoms_np


def compute_rank_tensor(
    query_emb: torch.Tensor,
    gallery_emb: torch.Tensor,
    chunk_size: int,
    *,
    within_absorber: bool,
    query_abs: Optional[torch.Tensor],
    gallery_abs: Optional[torch.Tensor],
    same_node: bool = False,
    query_nodes: Optional[torch.Tensor] = None,
    gallery_nodes: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Paired retrieval: query i matches gallery i.

    - within_absorber=False: rank against full gallery (global retrieval).
    - within_absorber=True: count only candidates with the same absorber id as the query row.
    - same_node=True (requires within_absorber): also require matching node count (#atoms).
    """
    n = int(query_emb.size(0))
    ranks = torch.empty(n, device=query_emb.device, dtype=torch.float32)
    chunk = max(1, int(chunk_size))

    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        bsz = end - start
        local_idx = torch.arange(bsz, device=query_emb.device)
        global_idx = torch.arange(start, end, device=query_emb.device)

        logits = torch.matmul(query_emb[start:end], gallery_emb.t())
        pos = logits[local_idx, global_idx].unsqueeze(1)

        if within_absorber:
            if query_abs is None or gallery_abs is None:
                raise ValueError("within_absorber=True requires absorber id tensors.")
            same_mask = query_abs[start:end].view(-1, 1).eq(gallery_abs.view(1, -1))
            if same_node:
                if query_nodes is None or gallery_nodes is None:
                    raise ValueError("same_node=True requires node count tensors.")
                same_mask = same_mask & query_nodes[start:end].view(-1, 1).eq(gallery_nodes.view(1, -1))
            gt = ((logits > pos) & same_mask).sum(dim=1)
            eq = ((logits == pos) & same_mask).sum(dim=1) - 1
        else:
            gt = (logits > pos).sum(dim=1)
            eq = (logits == pos).sum(dim=1) - 1
        ranks[start:end] = (gt + eq + 1).float()

    return ranks


def rank_to_metrics(ranks: torch.Tensor, ks: Sequence[int]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in ks:
        out[f"r@{k}"] = float((ranks <= int(k)).float().mean().item())
    out["mrr"] = float((1.0 / ranks).mean().item())
    return out


def _abs_tensors_ok(absorber_ids_np: np.ndarray) -> bool:
    t = np.asarray(absorber_ids_np, dtype=np.int64)
    return bool(np.all(t >= 0))


def _metrics_block_for_mode(
    struct_emb: torch.Tensor,
    spec_emb: torch.Tensor,
    abs_tensor: Optional[torch.Tensor],
    nodes_tensor: Optional[torch.Tensor],
    ks: Sequence[int],
    chunk_size: int,
    *,
    mode: str,
    device: torch.device,
) -> Dict[str, float]:
    if mode == "global":
        within_absorber = False
        same_node = False
    elif mode == "within_absorber":
        within_absorber = True
        same_node = False
    elif mode == "within_absorber_same_node":
        within_absorber = True
        same_node = True
    else:
        raise ValueError(f"Unknown retrieval mode: {mode}")

    if within_absorber and abs_tensor is None:
        raise ValueError(f"Mode {mode} requires valid absorber_group_id for all samples.")
    if same_node and (nodes_tensor is None):
        raise ValueError("within_absorber_same_node requires node counts (src_tokens).")

    s2p_rank = compute_rank_tensor(
        struct_emb,
        spec_emb,
        chunk_size,
        within_absorber=within_absorber,
        query_abs=abs_tensor,
        gallery_abs=abs_tensor,
        same_node=same_node,
        query_nodes=nodes_tensor,
        gallery_nodes=nodes_tensor,
    )
    p2s_rank = compute_rank_tensor(
        spec_emb,
        struct_emb,
        chunk_size,
        within_absorber=within_absorber,
        query_abs=abs_tensor,
        gallery_abs=abs_tensor,
        same_node=same_node,
        query_nodes=nodes_tensor,
        gallery_nodes=nodes_tensor,
    )

    s2p = rank_to_metrics(s2p_rank, ks)
    p2s = rank_to_metrics(p2s_rank, ks)

    out: Dict[str, float] = {}
    for k in ks:
        out[f"s2p_r@{k}"] = float(s2p[f"r@{k}"])
        out[f"p2s_r@{k}"] = float(p2s[f"r@{k}"])
    out["s2p_mrr"] = float(s2p["mrr"])
    out["p2s_mrr"] = float(p2s["mrr"])
    out["acc"] = float(0.5 * (out.get("s2p_r@1", 0.0) + out.get("p2s_r@1", 0.0)))
    out["clip_score"] = float(0.5 * (out["s2p_mrr"] + out["p2s_mrr"]))
    return out


def parse_retrieval_modes(spec: str) -> List[str]:
    allowed = {"global", "within_absorber", "within_absorber_same_node"}
    out: List[str] = []
    for item in str(spec).split(","):
        key = item.strip().lower()
        if not key:
            continue
        if key not in allowed:
            raise ValueError(f"Unknown retrieval mode '{item.strip()}'. Choose from {sorted(allowed)}.")
        if key not in out:
            out.append(key)
    if not out:
        return ["global", "within_absorber", "within_absorber_same_node"]
    return out


def compute_all_clip_retrieval_metrics(
    struct_emb_cpu: torch.Tensor,
    spec_emb_cpu: torch.Tensor,
    absorber_ids_np: np.ndarray,
    num_atoms_np: np.ndarray,
    ks: Sequence[int],
    chunk_size: int,
    modes: Sequence[str],
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    struct_emb = struct_emb_cpu.to(device=device, dtype=torch.float32)
    spec_emb = spec_emb_cpu.to(device=device, dtype=torch.float32)

    abs_tensor: Optional[torch.Tensor] = None
    if _abs_tensors_ok(absorber_ids_np):
        abs_tensor = torch.as_tensor(absorber_ids_np, device=device, dtype=torch.long)

    nodes_tensor: Optional[torch.Tensor] = None
    if num_atoms_np.size > 0 and int(np.min(num_atoms_np)) >= 0:
        nodes_tensor = torch.as_tensor(num_atoms_np, device=device, dtype=torch.long)

    results: Dict[str, Dict[str, float]] = {}
    for mode in modes:
        if mode == "within_absorber_same_node" and nodes_tensor is None:
            print(
                f"[WARN] Skip mode '{mode}': missing node counts. "
                "Ensure structure_encoder.pad_idx is set."
            )
            continue
        results[mode] = _metrics_block_for_mode(
            struct_emb,
            spec_emb,
            abs_tensor,
            nodes_tensor,
            ks,
            chunk_size,
            mode=mode,
            device=device,
        )
    return results


def absorber_symbol_to_z(symbol: str) -> int:
    sym = str(symbol).strip()
    if not sym:
        raise ValueError("Empty absorber symbol.")
    z = int(atomic_numbers.get(sym, 0))
    if z <= 0:
        raise ValueError(f"Unknown element symbol: {symbol}")
    return z


def format_absorber_counts(absorber_ids_np: np.ndarray) -> str:
    ids = np.asarray(absorber_ids_np, dtype=np.int64).reshape(-1)
    uniq, cnt = np.unique(ids[ids >= 0], return_counts=True)
    parts = []
    for z, c in zip(uniq.tolist(), cnt.tolist()):
        sym = chemical_symbols[int(z)] if 0 <= int(z) < len(chemical_symbols) else "?"
        parts.append(f"{sym}(Z={int(z)}):{int(c)}")
    return ", ".join(parts) if parts else "(no valid absorber ids)"


def _sanitize_run_token(s: str, max_len: int = 64) -> str:
    s = "".join(ch if (ch.isalnum() or ch in "-_=.") else "_" for ch in str(s).strip())
    s = s.strip("_") or "run"
    return s[:max_len]


def resolve_run_output_dir(args: argparse.Namespace) -> Tuple[str, str]:
    """
    Each run gets a unique folder under <output-dir>/runs/... unless --flat-output.
    Returns (final_output_dir, run_id).
    """
    base = os.path.abspath(str(args.output_dir))
    if bool(args.flat_output):
        return base, "flat"

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ck_path = os.path.abspath(str(args.checkpoint))
    ck_dir = os.path.basename(os.path.dirname(ck_path))
    ck_file = os.path.splitext(os.path.basename(ck_path))[0]
    ck_tag = ck_dir if ck_dir and ck_dir not in (".", "") else ck_file
    ck_tag = _sanitize_run_token(ck_tag, 48)

    mode_raw = str(args.retrieval_modes).strip()
    mode_slug = _sanitize_run_token(mode_raw.replace(",", "+").replace(" ", ""), 40)

    parts: List[str] = [ts, ck_tag, mode_slug]
    abs_sub = str(args.absorber_subset).strip()
    if abs_sub:
        parts.append("abs" + _sanitize_run_token(abs_sub, 8))
    rn = str(args.run_name).strip()
    if rn:
        parts.append(_sanitize_run_token(rn, 40))

    run_id = "_".join(parts)
    final = os.path.join(base, "runs", run_id)
    return final, run_id


def select_visualization_rows_by_gt_rank(
    spec_emb: torch.Tensor,
    struct_emb: torch.Tensor,
    sample_ids: np.ndarray,
    num_candidates: int,
    seed: int,
    rank_min: int,
    rank_max: int,
    candidate_pool_size: int,
    prefer_non_top1: bool,
    allow_rank1_fill: bool,
    metric_chunk_size: int,
) -> Tuple[List[int], List[str]]:
    if rank_min <= 0 or rank_max <= 0:
        raise ValueError("vis_gt_rank_min and vis_gt_rank_max must be positive.")
    if rank_min > rank_max:
        raise ValueError(
            f"vis_gt_rank_min ({rank_min}) cannot exceed vis_gt_rank_max ({rank_max})."
        )

    total = int(len(sample_ids))
    if total == 0:
        raise ValueError("No samples available for visualization selection.")

    ranks = compute_rank_tensor(
        query_emb=spec_emb.float(),
        gallery_emb=struct_emb.float(),
        chunk_size=max(1, int(metric_chunk_size)),
        within_absorber=False,
        query_abs=None,
        gallery_abs=None,
        same_node=False,
        query_nodes=None,
        gallery_nodes=None,
    ).detach().cpu().numpy().astype(np.int64)

    all_rows = np.arange(total, dtype=np.int64)
    rng = np.random.default_rng(int(seed))
    num_candidates = max(1, int(num_candidates))
    pool_cap = max(num_candidates, int(candidate_pool_size))

    in_range = all_rows[(ranks >= int(rank_min)) & (ranks <= int(rank_max))]
    if in_range.size > pool_cap:
        in_range = rng.choice(in_range, size=pool_cap, replace=False)

    if bool(prefer_non_top1):
        preferred = in_range[ranks[in_range] > 1]
        secondary = in_range[ranks[in_range] == 1]
    else:
        preferred = in_range
        secondary = np.empty((0,), dtype=np.int64)

    preferred = preferred.copy()
    secondary = secondary.copy()
    rng.shuffle(preferred)
    rng.shuffle(secondary)

    chosen_rows: List[int] = []
    chosen_modes: List[str] = []
    seen = set()

    def _append_rows(rows: np.ndarray, tag: str) -> None:
        nonlocal chosen_rows, chosen_modes
        for row in rows.tolist():
            row_i = int(row)
            if row_i in seen:
                continue
            seen.add(row_i)
            chosen_rows.append(row_i)
            chosen_modes.append(f"{tag}(gt_rank={int(ranks[row_i])})")
            if len(chosen_rows) >= num_candidates:
                break

    _append_rows(preferred, "auto-rank-filter")
    if len(chosen_rows) < num_candidates:
        if bool(prefer_non_top1) and bool(allow_rank1_fill):
            _append_rows(secondary, "auto-rank1-fill")
        elif not bool(prefer_non_top1):
            _append_rows(secondary, "auto-rank-filter")

    if len(chosen_rows) < num_candidates:
        if bool(allow_rank1_fill):
            rank1_rows = all_rows[ranks == 1]
            rank1_rows = np.asarray([row for row in rank1_rows.tolist() if int(row) not in seen], dtype=np.int64)
            if rank1_rows.size > 0:
                rng.shuffle(rank1_rows)
                _append_rows(rank1_rows, "auto-rank1-fill")

    if len(chosen_rows) < num_candidates:
        fallback_rows = np.asarray([row for row in all_rows.tolist() if int(row) not in seen], dtype=np.int64)
        if fallback_rows.size > 0:
            rng.shuffle(fallback_rows)
            _append_rows(fallback_rows, "auto-random-fill")

    return chosen_rows, chosen_modes


def run_visualization(
    args: argparse.Namespace,
    config: dict,
    struct_emb: torch.Tensor,
    spec_emb: torch.Tensor,
    raw_spec: torch.Tensor,
    sample_ids: np.ndarray,
    same_absorber_first: bool,
) -> List[Dict[str, object]]:
    vis_out = args.vis_output_dir if args.vis_output_dir else os.path.join(args.output_dir, "retrieval_vis")
    os.makedirs(vis_out, exist_ok=True)
    set_pub_style()

    valid_lmdb = resolve_valid_lmdb(config, args.valid_lmdb)
    manual_query = int(args.query_row_index) >= 0 or int(args.query_sample_id) >= 0
    if manual_query:
        candidate_rows, candidate_modes = resolve_candidate_rows(
            sample_ids=sample_ids,
            query_row_index=int(args.query_row_index),
            query_sample_id=int(args.query_sample_id),
            struct_emb=struct_emb,
            spec_emb=spec_emb,
            num_candidates=int(args.num_candidates),
            seed=int(args.seed),
            candidate_pool_size=int(args.candidate_pool_size),
        )
    else:
        candidate_rows, candidate_modes = select_visualization_rows_by_gt_rank(
            spec_emb=spec_emb,
            struct_emb=struct_emb,
            sample_ids=sample_ids,
            num_candidates=int(args.num_candidates),
            seed=int(args.seed),
            rank_min=int(args.vis_gt_rank_min),
            rank_max=int(args.vis_gt_rank_max),
            candidate_pool_size=int(args.candidate_pool_size),
            prefer_non_top1=bool(args.prefer_non_top1),
            allow_rank1_fill=bool(args.allow_rank1_fill),
            metric_chunk_size=int(args.metric_chunk_size),
        )

    summary: List[Dict[str, object]] = []
    env = open_lmdb_readonly(valid_lmdb)
    with env.begin(write=False) as txn:
        absorber_labels = build_absorber_labels(sample_ids, txn) if same_absorber_first else None

        for case_idx, (query_row, query_mode) in enumerate(zip(candidate_rows, candidate_modes), start=1):
            query_entry, retrieval_entries, gt_rank = build_entries_for_query(
                query_row=int(query_row),
                topk=int(args.topk),
                struct_emb=struct_emb,
                spec_emb=spec_emb,
                raw_spec=raw_spec,
                sample_ids=sample_ids,
                absorber_labels=absorber_labels,
                lmdb_txn=txn,
                exclude_self=bool(args.exclude_self),
                same_absorber_first=bool(same_absorber_first),
            )

            case_name = f"{args.output_prefix}_{case_idx:02d}_sid{query_entry.sample_id}"
            case_dir = os.path.join(vis_out, case_name)
            os.makedirs(case_dir, exist_ok=True)

            composite_base = os.path.join(case_dir, "composite")
            plot_composite_figure(
                query_entry=query_entry,
                retrieval_entries=retrieval_entries,
                output_base=composite_base,
                dpi=int(args.dpi),
                show_id=bool(args.show_id),
                show_sim=bool(args.show_sim),
                show_spec_cos=bool(args.show_spec_cos),
                sim_display_mode=str(args.sim_display_mode),
                draw_bonds=(not bool(args.no_bonds)),
                max_neighbors=int(args.max_neighbors),
            )

            meta_path = os.path.join(case_dir, "meta.json")
            save_metadata(
                path=meta_path,
                query_entry=query_entry,
                retrieval_entries=retrieval_entries,
                gt_rank=gt_rank,
                query_select_mode=str(query_mode),
                same_absorber_first=bool(same_absorber_first),
            )

            if not bool(args.no_components):
                comp_dir = os.path.join(case_dir, "components")
                export_components(
                    query_entry=query_entry,
                    retrieval_entries=retrieval_entries,
                    out_dir=comp_dir,
                    dpi=int(args.dpi),
                    show_id=bool(args.show_id),
                    show_sim=bool(args.show_sim),
                    show_spec_cos=bool(args.show_spec_cos),
                    sim_display_mode=str(args.sim_display_mode),
                    draw_bonds=(not bool(args.no_bonds)),
                    max_neighbors=int(args.max_neighbors),
                )

            summary.append(
                {
                    "case_index": int(case_idx),
                    "case_folder": case_name,
                    "query_sample_id": int(query_entry.sample_id),
                    "query_row_index": int(query_entry.row_index),
                    "query_mode": str(query_mode),
                    "gt_rank_in_p2s": int(gt_rank),
                    "same_absorber_hits": int(sum(1 for e in retrieval_entries if e.same_absorber)),
                    "global_fallback_hits": int(sum(1 for e in retrieval_entries if e.selection_source == "global_fallback")),
                }
            )
    env.close()

    summary_path = os.path.join(vis_out, f"{args.output_prefix}_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"[INFO] Visualization summary saved: {summary_path}")
    return summary


def save_result_txt(
    path: str,
    config: dict,
    checkpoint: str,
    metrics_by_mode: Dict[str, Dict[str, float]],
    workflow: str,
    same_absorber_first: bool,
    retrieval_modes: Sequence[str],
    absorber_subset: str,
) -> None:
    now = datetime.now()
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"Start: {now}\n")
        f.write(f"Config: {config}\n")
        f.write(f"Retrieval modes: {list(retrieval_modes)}\n")
        f.write(f"Absorber subset: {absorber_subset or '(all)'}\n")
        f.write(f"Val: {json.dumps(metrics_by_mode, ensure_ascii=False)}\n")
        f.write(
            f"Clip Test | workflow={workflow} | same_absorber_first={same_absorber_first} | "
            f"checkpoint={checkpoint} | Metrics: {json.dumps(metrics_by_mode, ensure_ascii=False)}\n"
        )
        f.write(f"End: {datetime.now()}\n")


def _apply_absorber_subset(
    struct_emb: torch.Tensor,
    spec_emb: torch.Tensor,
    raw_spec: torch.Tensor,
    sample_ids: np.ndarray,
    absorber_ids: np.ndarray,
    num_atoms: np.ndarray,
    subset_symbol: str,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    sym = str(subset_symbol).strip()
    if not sym:
        return struct_emb, spec_emb, raw_spec, sample_ids, absorber_ids, num_atoms
    z = absorber_symbol_to_z(sym)
    mask_np = absorber_ids == int(z)
    if not np.any(mask_np):
        raise RuntimeError(
            f"No samples found for absorber subset '{sym}' (Z={z}). "
            f"Available: {format_absorber_counts(absorber_ids)}"
        )
    mask = torch.from_numpy(mask_np.astype(np.bool_))
    return (
        struct_emb[mask],
        spec_emb[mask],
        raw_spec[mask],
        sample_ids[mask_np],
        absorber_ids[mask_np],
        num_atoms[mask_np],
    )


def main() -> None:
    args = parse_args()
    final_out, run_id = resolve_run_output_dir(args)
    args.output_dir = final_out
    set_random_seed(int(args.seed))
    os.makedirs(args.output_dir, exist_ok=True)
    print(f"[INFO] Run id: {run_id}")
    print(f"[INFO] Output directory: {args.output_dir}")

    ks = parse_metric_ks(args.metric_ks)
    retrieval_modes = parse_retrieval_modes(args.retrieval_modes)
    config = load_config(args.config)
    config.setdefault("train", {})
    config["train"].setdefault("seed", int(args.seed))

    # Default policy: if not explicitly set by CLI, inherit from clip.absorber_enhance.
    same_abs_cfg = bool(config.get("clip", {}).get("absorber_enhance", False))
    if args.same_absorber_first is None:
        same_absorber_first = same_abs_cfg
    else:
        same_absorber_first = bool(args.same_absorber_first)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Checkpoint: {args.checkpoint}")
    print(f"[INFO] workflow={args.workflow}, same_absorber_first={same_absorber_first}")
    print(f"[INFO] retrieval_modes={retrieval_modes}")

    model = build_model(config, args.checkpoint, device)
    loader = build_valid_loader(
        config=config,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        seed=int(args.seed),
        model=model,
    )

    struct_emb, spec_emb, raw_spec, sample_ids, absorber_ids, num_atoms = extract_embeddings_with_meta(
        model=model,
        data_iter=loader,
        device=device,
        max_samples=int(args.max_samples),
    )
    print(f"[INFO] Extracted {len(sample_ids)} paired embeddings.")
    print(f"[INFO] Absorber counts (full extract): {format_absorber_counts(absorber_ids)}")

    if bool(args.list_absorbers):
        print("[INFO] --list-absorbers set; exiting after counts.")
        return

    struct_emb, spec_emb, raw_spec, sample_ids, absorber_ids, num_atoms = _apply_absorber_subset(
        struct_emb,
        spec_emb,
        raw_spec,
        sample_ids,
        absorber_ids,
        num_atoms,
        str(args.absorber_subset),
    )
    if str(args.absorber_subset).strip():
        print(
            f"[INFO] Absorber subset '{str(args.absorber_subset).strip()}': "
            f"{len(sample_ids)} samples. Counts: {format_absorber_counts(absorber_ids)}"
        )

    vis_summary: List[Dict[str, object]] = []
    if str(args.workflow) == "visualize_then_metrics":
        vis_summary = run_visualization(
            args=args,
            config=config,
            struct_emb=struct_emb,
            spec_emb=spec_emb,
            raw_spec=raw_spec,
            sample_ids=sample_ids,
            same_absorber_first=same_absorber_first,
        )

    metrics_by_mode = compute_all_clip_retrieval_metrics(
        struct_emb_cpu=struct_emb,
        spec_emb_cpu=spec_emb,
        absorber_ids_np=absorber_ids,
        num_atoms_np=num_atoms,
        ks=ks,
        chunk_size=int(args.metric_chunk_size),
        modes=retrieval_modes,
        device=device,
    )

    for mode_name, mdict in metrics_by_mode.items():
        print(f"[METRICS][{mode_name}] {json.dumps(mdict, ensure_ascii=False)}")

    payload = {
        "config": args.config,
        "checkpoint": args.checkpoint,
        "workflow": args.workflow,
        "same_absorber_first": bool(same_absorber_first),
        "retrieval_modes": list(retrieval_modes),
        "absorber_subset": str(args.absorber_subset).strip(),
        "num_samples": int(len(sample_ids)),
        "metric_ks": ks,
        "metrics": metrics_by_mode,
        "visualization_cases": vis_summary,
    }
    # Back-compat: surface primary scores from global pool when available.
    if "global" in metrics_by_mode:
        payload["metrics_global_flat"] = metrics_by_mode["global"]
    if "within_absorber" in metrics_by_mode:
        payload["metrics_within_absorber_flat"] = metrics_by_mode["within_absorber"]

    payload["run_id"] = run_id
    payload["output_dir"] = os.path.abspath(str(args.output_dir))

    manifest = {
        "run_id": run_id,
        "started_at": datetime.now().isoformat(timespec="seconds"),
        "config": args.config,
        "checkpoint": args.checkpoint,
        "output_dir": payload["output_dir"],
        "retrieval_modes": str(args.retrieval_modes),
        "absorber_subset": str(args.absorber_subset).strip(),
        "run_name": str(args.run_name).strip(),
        "flat_output": bool(args.flat_output),
        "seed": int(args.seed),
        "max_samples": int(args.max_samples),
        "workflow": str(args.workflow),
    }
    manifest_path = os.path.join(args.output_dir, "run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Run manifest saved: {manifest_path}")

    out_json = os.path.join(args.output_dir, "clip_test_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Metrics JSON saved: {out_json}")

    out_txt = os.path.join(args.output_dir, "result.txt")
    save_result_txt(
        path=out_txt,
        config=config,
        checkpoint=args.checkpoint,
        metrics_by_mode=metrics_by_mode,
        workflow=str(args.workflow),
        same_absorber_first=bool(same_absorber_first),
        retrieval_modes=retrieval_modes,
        absorber_subset=str(args.absorber_subset).strip(),
    )
    print(f"[DONE] Result text saved: {out_txt}")


if __name__ == "__main__":
    main()

