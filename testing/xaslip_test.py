"""
Bidirectional cross-modal retrieval evaluation for XASLip and alignment baselines.

Example:
    python testing/xaslip_test.py \
      --config config/xaslip.yml \
      --checkpoint weights/xaslip/best_score.pth \
      --retrieval-modes global,within_absorber,within_absorber_same_node
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from ase.data import atomic_numbers, chemical_symbols

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from testing.clip_eval_helper import (
    build_model,
    build_valid_loader,
    extract_embeddings,
    load_config,
    set_random_seed,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate XASLip cross-modal retrieval under global and intra-element diagnostics."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/xaslip.yml",
        help="Retrieval config YAML path.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="weights/xaslip/best_score.pth",
        help="XASLip checkpoint path (*.pth).",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/eval_xaslip",
        help="Directory for metrics JSON and evaluation manifest.",
    )
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--metric-chunk-size", type=int, default=512)
    parser.add_argument("--metric-ks", type=str, default="1,5,10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--retrieval-modes",
        type=str,
        default="global,within_absorber,within_absorber_same_node",
        help="Comma-separated retrieval diagnostics: global, within_absorber, within_absorber_same_node.",
    )
    parser.add_argument(
        "--absorber-subset",
        type=str,
        default="",
        help="Optional absorber element symbol (e.g., Fe or Cu) to evaluate on a single-element subset.",
    )
    parser.add_argument(
        "--list-absorbers",
        action="store_true",
        help="Print per-absorber counts after extraction and exit.",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="",
        help="Optional tag appended to the auto-generated run directory name.",
    )
    parser.add_argument(
        "--flat-output",
        action="store_true",
        help="Write directly into --output-dir instead of creating a timestamped subfolder.",
    )
    return parser.parse_args()


def parse_metric_ks(spec: str) -> List[int]:
    vals: List[int] = []
    for item in str(spec).split(","):
        item = item.strip()
        if not item:
            continue
        vals.append(int(item))
    vals = sorted(set(k for k in vals if k > 0))
    return vals if vals else [1, 5, 10]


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
    return out if out else ["global", "within_absorber", "within_absorber_same_node"]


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


def _apply_absorber_subset(
    struct_emb: torch.Tensor,
    spec_emb: torch.Tensor,
    sample_ids: np.ndarray,
    absorber_ids: np.ndarray,
    num_atoms: np.ndarray,
    subset_symbol: str,
) -> Tuple[torch.Tensor, torch.Tensor, np.ndarray, np.ndarray, np.ndarray]:
    sym = str(subset_symbol).strip()
    if not sym:
        return struct_emb, spec_emb, sample_ids, absorber_ids, num_atoms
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
        sample_ids[mask_np],
        absorber_ids[mask_np],
        num_atoms[mask_np],
    )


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
        raise ValueError(f"Mode {mode} requires valid absorber ids for all samples.")
    if same_node and nodes_tensor is None:
        raise ValueError("within_absorber_same_node requires node counts.")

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
                "Ensure structure encoder pad index is available."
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
        )
    return results


def _sanitize_run_token(s: str, max_len: int = 64) -> str:
    s = "".join(ch if (ch.isalnum() or ch in "-=_.") else "_" for ch in str(s).strip())
    s = s.strip("_") or "run"
    return s[:max_len]


def resolve_run_output_dir(args: argparse.Namespace) -> Tuple[str, str]:
    base = os.path.abspath(str(args.output_dir))
    if bool(args.flat_output):
        return base, "flat"

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    ck_path = os.path.abspath(str(args.checkpoint))
    ck_dir = os.path.basename(os.path.dirname(ck_path))
    ck_file = os.path.splitext(os.path.basename(ck_path))[0]
    ck_tag = ck_dir if ck_dir and ck_dir not in (".", "") else ck_file
    ck_tag = _sanitize_run_token(ck_tag, 48)

    mode_slug = _sanitize_run_token(str(args.retrieval_modes).replace(",", "+"), 40)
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


def save_result_txt(
    path: str,
    config: dict,
    checkpoint: str,
    metrics_by_mode: Dict[str, Dict[str, float]],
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
            "XASLip Test | "
            f"checkpoint={checkpoint} | Metrics: {json.dumps(metrics_by_mode, ensure_ascii=False)}\n"
        )
        f.write(f"End: {datetime.now()}\n")


def main() -> None:
    args = parse_args()
    final_out, run_id = resolve_run_output_dir(args)
    args.output_dir = final_out
    set_random_seed(int(args.seed))
    os.makedirs(args.output_dir, exist_ok=True)

    ks = parse_metric_ks(args.metric_ks)
    retrieval_modes = parse_retrieval_modes(args.retrieval_modes)
    config = load_config(args.config)
    config.setdefault("train", {})
    config["train"].setdefault("seed", int(args.seed))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Run id: {run_id}")
    print(f"[INFO] Output directory: {args.output_dir}")
    print(f"[INFO] Using device: {device}")
    print(f"[INFO] Checkpoint: {args.checkpoint}")
    print(f"[INFO] Retrieval modes: {retrieval_modes}")

    model = build_model(config, args.checkpoint, device)
    loader = build_valid_loader(
        config=config,
        batch_size=int(args.batch_size),
        num_workers=int(args.num_workers),
        seed=int(args.seed),
        model=model,
    )

    struct_emb, spec_emb, sample_ids, absorber_ids, num_atoms = extract_embeddings(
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

    struct_emb, spec_emb, sample_ids, absorber_ids, num_atoms = _apply_absorber_subset(
        struct_emb,
        spec_emb,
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
        "run_id": run_id,
        "output_dir": os.path.abspath(str(args.output_dir)),
        "retrieval_modes": list(retrieval_modes),
        "absorber_subset": str(args.absorber_subset).strip(),
        "num_samples": int(len(sample_ids)),
        "metric_ks": ks,
        "metrics": metrics_by_mode,
    }
    if "global" in metrics_by_mode:
        payload["metrics_global_flat"] = metrics_by_mode["global"]
    if "within_absorber" in metrics_by_mode:
        payload["metrics_within_absorber_flat"] = metrics_by_mode["within_absorber"]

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
    }

    manifest_path = os.path.join(args.output_dir, "run_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Run manifest saved: {manifest_path}")

    out_json = os.path.join(args.output_dir, "xaslip_test_metrics.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"[DONE] Metrics JSON saved: {out_json}")

    out_txt = os.path.join(args.output_dir, "result.txt")
    save_result_txt(
        path=out_txt,
        config=config,
        checkpoint=args.checkpoint,
        metrics_by_mode=metrics_by_mode,
        retrieval_modes=retrieval_modes,
        absorber_subset=str(args.absorber_subset).strip(),
    )
    print(f"[DONE] Result text saved: {out_txt}")


if __name__ == "__main__":
    main()
