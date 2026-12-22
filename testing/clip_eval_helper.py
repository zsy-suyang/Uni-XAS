"""
Shared helpers for XASLip / CLIP / SigLIP cross-modal retrieval evaluation.
"""
from __future__ import annotations

import random

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from models.spec_encoder import SPTSpecEncoder
from models.structure_encoder import SPTStructureEncoder
from models.xas_clip_vanilla import XASCLIP
from models.xas_lip_core import XASLip
from models.xas_siglip import XASSigLIPOfficial
from models.xas_siglip2 import XASSigLIP2


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def set_random_seed(seed: int) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_checkpoint_path(config: dict, override_path: str) -> str:
    if override_path:
        return override_path
    rag_cfg = config.get("rag", {})
    clip_cfg = config.get("clip", {})
    candidate = rag_cfg.get("clip_checkpoint", "") or clip_cfg.get("checkpoint", "")
    if not candidate:
        raise ValueError("Checkpoint path is empty. Pass --checkpoint explicitly.")
    return str(candidate)


def _strip_module_prefix(state_dict: dict) -> dict:
    if not isinstance(state_dict, dict) or len(state_dict) == 0:
        return state_dict
    keys = list(state_dict.keys())
    if all(k.startswith("module.") for k in keys):
        return {k[len("module."):]: v for k, v in state_dict.items()}
    return state_dict


def build_model(config: dict, checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    checkpoint_path = resolve_checkpoint_path(config, checkpoint_path)

    struct_enc = SPTStructureEncoder(config)
    spec_cfg = config["spectrum"]
    spec_enc = SPTSpecEncoder(
        input_dim=spec_cfg["input_dim"],
        seq_len=spec_cfg["seq_len"],
        embed_dim=config["model"]["embed_dim"],
        d_model=spec_cfg["d_model"],
        d_ff=spec_cfg["d_ff"],
        num_layers=spec_cfg["num_layers"],
        physics_aware=bool(spec_cfg.get("physics_aware", False)),
        edge_pool_window=int(spec_cfg.get("edge_pool_window", 9)),
    )

    clip_cfg = config.get("clip", {})
    clip_variant = str(clip_cfg.get("variant", "xaslip")).lower()
    variant_kwargs = {}
    if clip_variant in ("siglip2", "xaslip"):
        for key in (
            "map_heads",
            "map_mix",
            "locca_weight",
            "absorber_enhance",
            "absorber_weight",
        ):
            if key in clip_cfg:
                variant_kwargs[key] = clip_cfg[key]

    if clip_variant == "siglip":
        model_cls = XASSigLIPOfficial
    elif clip_variant == "siglip2":
        model_cls = XASSigLIP2
    elif clip_variant == "xaslip":
        model_cls = XASLip
    else:
        model_cls = XASCLIP

    model = model_cls(
        structure_encoder=struct_enc,
        spec_encoder=spec_enc,
        embed_dim=config["model"]["embed_dim"],
        projection_dim=clip_cfg.get("projection_dim", 256),
        init_scale=clip_cfg.get("init_scale", 10.0),
        init_bias=clip_cfg.get("init_bias", -10.0),
        logit_scale_max=float(clip_cfg.get("logit_scale_max", 100.0)),
        logit_scale_min=float(clip_cfg.get("logit_scale_min", 1e-3)),
        **variant_kwargs,
    ).to(device)

    checkpoint = torch.load(checkpoint_path, map_location=device)
    state_dict = checkpoint.get("model_state_dict") or checkpoint.get("model") or checkpoint
    state_dict = _strip_module_prefix(state_dict)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"[INFO] Checkpoint load | missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()
    return model


def build_valid_loader(
    config: dict,
    batch_size: int,
    num_workers: int,
    seed: int,
    model: torch.nn.Module,
):
    task = model.structure_encoder.task
    task.load_dataset("valid", combine=False)
    return task.get_batch_iterator(
        dataset=task.datasets["valid"],
        batch_size=int(batch_size),
        ignore_invalid_inputs=True,
        required_batch_size_multiple=1,
        seed=int(seed),
        num_workers=int(num_workers),
    ).next_epoch_itr(shuffle=False)


def move_to_device(obj, device: torch.device):
    if torch.is_tensor(obj):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return [move_to_device(v, device) for v in obj]
    return obj


@torch.no_grad()
def extract_embeddings(
    model: torch.nn.Module,
    data_iter,
    device: torch.device,
    max_samples: int = 0,
):
    """
    Extract paired embeddings and metadata for retrieval evaluation.

    Returns:
        struct_emb: [N, D] normalized structure embeddings
        spec_emb: [N, D] normalized spectrum embeddings
        sample_ids: [N] int64
        absorber_ids: [N] int64
        num_atoms: [N] int64
    """
    all_struct, all_spec = [], []
    sample_ids = []
    absorber_ids = []
    num_atoms = []
    fallback_counter = 0
    pad_idx = int(getattr(model.structure_encoder, "pad_idx", -1))

    for batch in data_iter:
        batch = move_to_device(batch, device)
        spec_target = batch["target"]["finetune_target"]
        struct_emb, spec_emb = model(batch, spec_target)
        all_struct.append(struct_emb.detach().cpu())
        all_spec.append(spec_emb.detach().cpu())

        sid = batch.get("target", {}).get("sample_idx", None)
        if sid is not None and torch.is_tensor(sid):
            sid_list = sid.detach().cpu().view(-1).tolist()
            sample_ids.extend([int(v) for v in sid_list])
            if len(sample_ids) > 0:
                fallback_counter = int(sample_ids[-1]) + 1
        else:
            bsz = int(struct_emb.shape[0])
            sample_ids.extend(list(range(fallback_counter, fallback_counter + bsz)))
            fallback_counter += bsz

        gid = batch.get("target", {}).get("absorber_group_id", None)
        if gid is not None and torch.is_tensor(gid):
            absorber_ids.extend([int(v) for v in gid.detach().cpu().view(-1).tolist()])
        else:
            absorber_ids.extend([-1] * int(struct_emb.shape[0]))

        if pad_idx >= 0:
            src_tokens = batch["net_input"]["src_tokens"]
            not_pad = src_tokens.ne(int(pad_idx))
            atom_count = (not_pad.sum(dim=1) - 2).clamp(min=1)
            num_atoms.extend([int(v) for v in atom_count.detach().cpu().view(-1).tolist()])
        else:
            num_atoms.extend([-1] * int(struct_emb.shape[0]))

        if max_samples and len(sample_ids) >= int(max_samples):
            break

    struct = F.normalize(torch.cat(all_struct, dim=0), p=2, dim=-1)
    spec = F.normalize(torch.cat(all_spec, dim=0), p=2, dim=-1)
    sample_ids_np = np.asarray(sample_ids, dtype=np.int64)
    absorber_ids_np = np.asarray(absorber_ids, dtype=np.int64)
    num_atoms_np = np.asarray(num_atoms, dtype=np.int64)

    if max_samples and int(max_samples) > 0:
        k = int(max_samples)
        struct = struct[:k]
        spec = spec[:k]
        sample_ids_np = sample_ids_np[:k]
        absorber_ids_np = absorber_ids_np[:k]
        num_atoms_np = num_atoms_np[:k]

    return struct, spec, sample_ids_np, absorber_ids_np, num_atoms_np
