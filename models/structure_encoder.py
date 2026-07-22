import argparse
import os

import torch
import torch.nn as nn
import uninmr.tasks.uninmr


class SPTStructureEncoder(nn.Module):
    def __init__(self, config):
        super().__init__()
        struct_cfg = config.get("structure", {})
        paths_cfg = config.get("paths", {})

        args_dict = {
            "data": paths_cfg["data_dir"],
            "train_lmdb": paths_cfg.get("train_lmdb", ""),
            "valid_lmdb": paths_cfg.get("valid_lmdb", ""),
            "dict_name": struct_cfg.get("dict_name", "dict.txt"),
            "seed": config["train"]["seed"],
            "arch": struct_cfg.get("arch", "unimol_large"),
            "encoder_layers": struct_cfg.get("encoder_layers", 15),
            "encoder_embed_dim": struct_cfg.get("encoder_embed_dim", 512),
            "encoder_ffn_embed_dim": struct_cfg.get("encoder_ffn_embed_dim", 2048),
            "encoder_attention_heads": struct_cfg.get("encoder_attention_heads", 64),
            "activation_fn": struct_cfg.get("activation_fn", "gelu"),
            "pooler_activation_fn": struct_cfg.get("pooler_activation_fn", "tanh"),
            "max_seq_len": struct_cfg.get("max_seq_len", 512),
            "max_atoms": struct_cfg.get("max_atoms", 512),
            "gaussian_kernel": bool(struct_cfg.get("gaussian_kernel", True)),
            "dropout": 0.1,
            "emb_dropout": 0.1,
            "attention_dropout": 0.1,
            "activation_dropout": 0.0,
            "pooler_dropout": 0.0,
        }

        self.args = argparse.Namespace(**args_dict)
        self.task = uninmr.tasks.uninmr.UniNMRTask.setup_task(self.args)
        self.model = self.task.build_model(self.args)
        self.embed_dim = self.args.encoder_embed_dim
        self.pad_idx = self.task.dictionary.pad()
        # Distance-aware local pooling radius (in angstrom-like units).
        self.local_pool_sigma = float(struct_cfg.get("local_pool_sigma", 2.5))

        frozen_unused = 0
        for n, p in self.model.named_parameters():
            if "final_head_layer_norm" in n:
                p.requires_grad = False
                frozen_unused += 1
        if frozen_unused > 0:
            print(f"[StructureEncoder] Frozen known unused params: {frozen_unused}")

        pretrained_path = struct_cfg.get("pretrained_weights", None)
        if pretrained_path:
            pretrained_path = os.path.abspath(os.path.expanduser(str(pretrained_path)))

        if pretrained_path and os.path.isfile(pretrained_path):
            print(f"[StructureEncoder] Loading weights from: {pretrained_path}")
            state = torch.load(pretrained_path, map_location="cpu")
            model_state = state["model"] if "model" in state else state
            clean_state = {}
            for k, v in model_state.items():
                if any(
                    x in k
                    for x in [
                        "lm_head",
                        "dist_head",
                        "glodist_head",
                        "pair2coord_proj",
                        "lattice_head",
                        "classification_heads",
                        "node_classification_heads",
                    ]
                ):
                    continue
                clean_state[k] = v
            missing, unexpected = self.model.load_state_dict(clean_state, strict=False)
            print(f"[StructureEncoder] Weights loaded. Missing: {len(missing)}, Unexpected: {len(unexpected)}")
        else:
            raise FileNotFoundError(
                f"[StructureEncoder] Missing pretrained_weights file: {pretrained_path}"
            )

    def forward(self, sample, return_dict: bool = False):
        net_input = sample["net_input"]
        encoder_rep = self.model(
            src_tokens=net_input["src_tokens"],
            src_coord=net_input["src_coord"],
            src_distance=net_input["src_distance"],
            src_edge_type=net_input["src_edge_type"],
        )

        src_tokens = net_input["src_tokens"]
        cls_rep = encoder_rep[:, 0, :]
        cls_rep = torch.nan_to_num(cls_rep, nan=0.0, posinf=0.0, neginf=0.0)

        if not return_dict:
            return cls_rep

        # Local structural feature: distance-aware pooling around absorber token.
        # Token layout is [CLS, absorber, neighbor_1, ...] in this pipeline.
        valid_mask = (src_tokens != self.pad_idx).to(encoder_rep.dtype)  # [B, T]
        atom_mask = valid_mask.clone()
        atom_mask[:, 0] = 0.0  # exclude CLS from local pooling

        weights = atom_mask
        src_distance = net_input.get("src_distance", None)
        if src_distance is not None and src_distance.dim() == 3:
            absorber_idx = 1 if src_distance.size(1) > 1 else 0
            d_to_abs = src_distance[:, absorber_idx, :]
            sigma = max(self.local_pool_sigma, 1e-3)
            dist_w = torch.exp(-0.5 * (d_to_abs / sigma) ** 2).to(encoder_rep.dtype)
            weights = dist_w * atom_mask

        # Robust fallback for rare degenerate batches.
        empty_rows = weights.sum(dim=1, keepdim=True) <= 0
        if empty_rows.any():
            weights = torch.where(empty_rows, valid_mask, weights)

        wsum = weights.sum(dim=1, keepdim=True).clamp_min(1e-6)
        local_rep = (encoder_rep * weights.unsqueeze(-1)).sum(dim=1) / wsum
        local_rep = torch.nan_to_num(local_rep, nan=0.0, posinf=0.0, neginf=0.0)
        token_feat = torch.nan_to_num(encoder_rep, nan=0.0, posinf=0.0, neginf=0.0)
        token_pad_mask = (src_tokens == self.pad_idx)
        return {
            "global_feat": cls_rep,
            "local_feat": local_rep,
            "token_feat_proj": token_feat,
            "token_pad_mask": token_pad_mask,
        }
