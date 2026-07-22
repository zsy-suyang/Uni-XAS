# -*- coding: utf-8 -*-
"""
flow_transformer.py

SE(3)-aware Transformer decoder for 3D coordinate generation via
Rectified Flow (straight-line ODE from noise to data).

Key design choices:
  - Pair-distance bias in self-attention (invariant, no equivariance constraint).
  - Per-atom coordinate prediction head with global context (not limited to
    neighbour-direction updates like EGNN).
  - Predicts velocity field v_t (= x1 - x0) directly.
  - Conditioning via cross-attention to latent tokens Z.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _safe_masked_softmax(attn_logits: torch.Tensor, attn_mask: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Numerically-safe masked softmax.
    - attn_mask: True means masked/invalid.
    - Handles fully-masked rows by returning zeros (instead of NaN).
    """
    logits = attn_logits.masked_fill(attn_mask, -1e4)
    weights = torch.softmax(logits, dim=dim)
    valid = (~attn_mask).to(weights.dtype)
    weights = weights * valid
    denom = weights.sum(dim=dim, keepdim=True).clamp_min(1e-12)
    weights = weights / denom
    return torch.nan_to_num(weights, nan=0.0, posinf=0.0, neginf=0.0)


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0)
            * torch.arange(0, half, device=t.device).float()
            / max(half - 1, 1)
        )
        args = t.float().unsqueeze(1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=1)
        if self.dim % 2 == 1:
            emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=1)
        return emb


# ---------------------------------------------------------------------------
# Pair-distance feature: invariant radial basis functions
# ---------------------------------------------------------------------------
class GaussianRBF(nn.Module):
    """Expand scalar distances into Gaussian RBF features."""

    def __init__(self, num_rbf: int = 64, r_max: float = 10.0):
        super().__init__()
        centers = torch.linspace(0.0, r_max, num_rbf)
        self.register_buffer("centers", centers)
        self.width = (r_max / num_rbf) * 0.5  # σ

    def forward(self, dist: torch.Tensor) -> torch.Tensor:
        """dist: [...] -> [..., num_rbf]."""
        diff = dist.unsqueeze(-1) - self.centers
        return torch.exp(-diff.pow(2) / (2 * self.width**2))


# ---------------------------------------------------------------------------
# Single Transformer block with pair-distance bias + Z cross-attention
# ---------------------------------------------------------------------------
class FlowTransformerBlock(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, d_pair: int, d_latent: int, dropout: float = 0.1
    ):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # 🟢 新增：将周围的成对几何特征 (d_pair) 聚合为当前节点的特征 (d_model)
        self.geom_proj = nn.Sequential(
            nn.Linear(d_pair, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model)
        )

        self.norm_sa = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_sa = nn.Linear(d_model, d_model)
        self.drop_sa = nn.Dropout(dropout)

        self.pair_bias = nn.Linear(d_pair, n_heads, bias=False)

        self.norm_ca = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=dropout,
            kdim=d_latent, vdim=d_latent, batch_first=True,
        )

        self.z_pool = nn.Sequential(
            nn.Linear(d_latent, d_model), nn.GELU(), nn.Linear(d_model, d_model)
        )
        self.film = nn.Linear(d_model, 2 * d_model)

        self.norm_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        h: torch.Tensor,            # [B, N, d_model]
        pair_feat: torch.Tensor,    # [B, N, N, d_pair]
        Z: torch.Tensor,            # [B, L, d_latent]
        attn_mask: torch.Tensor,    # [B, N, N] bool
    ) -> torch.Tensor:
        B, N, D = h.shape

        # 🟢 强效猛药：在做 Attention 之前，先把周围的几何距离特征感知进来
        # pair_feat 是 [B, N, N, d_pair]。我们在邻居维度 (dim=2) 上求均值，
        # 并用 attn_mask 排除 padding 原子的干扰。
        valid_neighbors = (~attn_mask).float() # [B, N, N]
        denom = valid_neighbors.sum(dim=2, keepdim=True).clamp_min(1.0)
        # 聚合成节点的局部几何特征 [B, N, d_pair]
        node_geom = (pair_feat * valid_neighbors.unsqueeze(-1)).sum(dim=2) / denom
        
        # 注入几何认知！网络瞬间睁眼！
        h = h + self.geom_proj(node_geom)

        # --- 1. Self-attention with pair bias ---
        h_n = self.norm_sa(h)
        qkv = self.qkv(h_n).reshape(B, N, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)  
        q = q.transpose(1, 2)  
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scale = self.head_dim ** -0.5
        attn_logits = torch.matmul(q, k.transpose(-2, -1)) * scale  
        bias = self.pair_bias(pair_feat).permute(0, 3, 1, 2)
        attn_logits = attn_logits + bias
        mask4 = attn_mask.unsqueeze(1)  # [B,1,N,N]
        attn_weights = _safe_masked_softmax(attn_logits, mask4, dim=-1)
        attn_weights = self.drop_sa(attn_weights)
        out = torch.matmul(attn_weights, v)  
        out = out.transpose(1, 2).reshape(B, N, D)
        h = h + self.out_sa(out)

        # --- 2. Cross-attention to Z ---
        h_n = self.norm_ca(h)
        ca_out, _ = self.cross_attn(h_n, Z, Z)
        h = h + ca_out

        # --- 2b. FiLM modulation from Z ---
        z_summary = self.z_pool(Z.mean(dim=1))
        gamma_beta = self.film(z_summary)
        gamma, beta = gamma_beta.chunk(2, dim=-1)
        h = h * (1.0 + torch.tanh(gamma).unsqueeze(1)) + beta.unsqueeze(1)

        # --- 3. FFN ---
        h = h + self.ffn(self.norm_ff(h))

        return h


# ---------------------------------------------------------------------------
# Coordinate update head (frame-free SE(3)-equivariant)
# ---------------------------------------------------------------------------
class CoordUpdateHead(nn.Module):
    """
    Strictly SE(3)-equivariant coordinate update.

    Uses a clean separation between invariant and equivariant quantities:

    Invariant path (for attention weights and h update):
      - Scalar QKV attention from h (invariant features)
      - Pair distances ||x_i - x_j||^2 as spatial attention bias
      - Aggregated scalar values + weighted-mean distance (all invariant)
      → produces h_out (rotation-invariant)

    Equivariant path (for dx):
      - Displacement vectors (x_j - x_i) — equivariant under rotation
      - Per-head attention-weighted aggregation of displacements
      - Scalar mixing weights from h_out (invariant) over H direction vectors
      → produces dx (rotation-equivariant)
    """

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads

        self.q_scalar = nn.Linear(d_model, d_model)
        self.k_scalar = nn.Linear(d_model, d_model)
        self.v_scalar = nn.Linear(d_model, d_model)

        self.out_proj = nn.Linear(d_model + n_heads, d_model)

        self.coord_proj = nn.Linear(d_model, n_heads, bias=False)
        nn.init.normal_(self.coord_proj.weight, std=1e-3)

    def forward(
        self,
        h: torch.Tensor,           # [B, N, d_model]
        x: torch.Tensor,           # [B, N, 3]
        mask: torch.Tensor,        # [B, N, 1]
        attn_mask: torch.Tensor,   # [B, N, N] bool True=masked
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (dx [B,N,3], h_out [B,N,d_model])."""
        B, N, D = h.shape
        H = self.n_heads
        hd = D // H

        q_s = self.q_scalar(h).view(B, N, H, hd).transpose(1, 2)   # [B, H, N, hd]
        k_s = self.k_scalar(h).view(B, N, H, hd).transpose(1, 2)
        v_s = self.v_scalar(h).view(B, N, H, hd).transpose(1, 2)

        scale = hd ** -0.5
        scalar_attn = torch.matmul(q_s, k_s.transpose(-2, -1)) * scale  # [B, H, N, N]

        # Spatial bias: -||x_i - x_j||^2 (rotation-invariant)
        xij = x.unsqueeze(1) - x.unsqueeze(2)       # [B, N, N, 3]
        dist2 = xij.pow(2).sum(-1)                   # [B, N, N]
        spatial_bias = -dist2.unsqueeze(1)            # [B, 1, N, N]

        attn_logits = scalar_attn + spatial_bias
        mask4 = attn_mask.unsqueeze(1)  # [B,1,N,N]
        attn_w = _safe_masked_softmax(attn_logits, mask4, dim=-1)  # [B, H, N, N]

        # --- Invariant aggregation ---
        agg_scalar = torch.matmul(attn_w, v_s)                     # [B, H, N, hd]
        agg_scalar = agg_scalar.transpose(1, 2).reshape(B, N, D)   # [B, N, D]

        safe_dist = (dist2.clamp_min(1e-10)).sqrt()                  # avoid grad(sqrt(0))
        wmean_dist = (attn_w * safe_dist.unsqueeze(1)).sum(-1)      # [B, H, N]
        wmean_dist = wmean_dist.transpose(1, 2)                     # [B, N, H]

        combined = torch.cat([agg_scalar, wmean_dist], dim=-1)      # [B, N, D+H]
        h_out = self.out_proj(combined)                             # [B, N, D]

        # --- Equivariant aggregation ---
        # xij[i,j] = x_j - x_i: equivariant displacement vectors
        # Weighted sum per head: sum_j attn_w[h,i,j] * (x_j - x_i)
        agg_disp = torch.einsum("bhnm,bnmc->bhnc", attn_w, xij)   # [B, H, N, 3]
        agg_disp = agg_disp.permute(0, 2, 1, 3)                    # [B, N, H, 3]

        mix_w = self.coord_proj(h_out).unsqueeze(-1)                # [B, N, H, 1]
        dx = (mix_w * agg_disp).sum(dim=2) * mask                  # [B, N, 3]

        return dx, h_out


# ---------------------------------------------------------------------------
# Main model: FlowTransformerDecoder
# ---------------------------------------------------------------------------
class FlowTransformerDecoder(nn.Module):
    """
    SE(3)-aware Transformer decoder for Rectified Flow coordinate generation.

    Given noisy coordinates x_t, timestep t, atom types, and latent condition Z,
    predicts the velocity field v_t ≈ x1 - x0 (pointing from noise toward data).

    Interface is a drop-in replacement for EquivariantDenoiser:
        v_pred = model(x_t, t, Z, atom_types)  -> [B, N, 3]
    """

    def __init__(
        self,
        num_atom_types: int,
        d_model: int = 256,
        d_latent: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        time_dim: int = 256,
        num_rbf: int = 64,
        rbf_r_max: float = 10.0,
        coord_update_freq: int = 2,
        dropout: float = 0.1,
        pad_idx: int = 0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.d_model = d_model
        self.n_layers = n_layers
        self.coord_update_freq = coord_update_freq

        self.atom_emb = nn.Embedding(num_atom_types, d_model, padding_idx=pad_idx)
        self.time_emb = SinusoidalTimeEmbedding(time_dim)
        self.time_proj = nn.Sequential(
            nn.Linear(time_dim, d_model), nn.SiLU(), nn.Linear(d_model, d_model)
        )

        # Pair feature: Gaussian RBF on distances
        self.rbf = GaussianRBF(num_rbf=num_rbf, r_max=rbf_r_max)
        self.pair_proj = nn.Linear(num_rbf, d_model)
        d_pair = d_model

        # Transformer blocks
        self.blocks = nn.ModuleList([
            FlowTransformerBlock(d_model, n_heads, d_pair, d_latent, dropout)
            for _ in range(n_layers)
        ])

        # Coordinate update heads (every coord_update_freq layers)
        n_coord_heads = n_layers // coord_update_freq
        self.coord_heads = nn.ModuleList([
            CoordUpdateHead(d_model, n_heads=max(n_heads // 2, 1))
            for _ in range(n_coord_heads)
        ])

    def _pair_features(self, x: torch.Tensor) -> torch.Tensor:
        """Compute pair distance features [B, N, N, d_pair]."""
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        dist = torch.cdist(x, x, p=2)  # [B, N, N]
        rbf_feat = self.rbf(dist)  # [B, N, N, num_rbf]
        return self.pair_proj(rbf_feat)  # [B, N, N, d_pair]

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
        Z: torch.Tensor,
        atom_types: torch.Tensor,
    ) -> torch.Tensor:
        """
        Predict velocity field v_t.

        Args:
            x_t:        [B, N, 3]  interpolated coordinates at time t
            t:          [B]        continuous time in [0, 1] (mapped to discrete for time_emb)
            Z:          [B, L, d_latent]
            atom_types: [B, N]

        Returns:
            v_pred:     [B, N, 3]  predicted velocity (x1 - x0 direction)
        """
        mask = (~atom_types.eq(self.pad_idx)).float().unsqueeze(-1)  # [B, N, 1]
        pad_bool = atom_types.eq(self.pad_idx)  # [B, N]
        N = atom_types.size(1)

        # Key-only mask: pad keys are masked so valid queries ignore them,
        # but pad queries can still attend (output is zeroed by * mask later).
        # This avoids softmax(all -inf) = NaN for pad query rows.
        key_mask = pad_bool.unsqueeze(1).expand(-1, N, -1)  # [B, N, N]

        # Node features
        h = self.atom_emb(atom_types) * mask
        t_feat = self.time_proj(self.time_emb(t * 999.0)).unsqueeze(1)  # [B, 1, d]
        h = h + t_feat

        x = x_t
        coord_head_idx = 0

        for layer_idx, block in enumerate(self.blocks):
            pair_feat = self._pair_features(x)
            h = block(h, pair_feat, Z, key_mask) * mask

            if (layer_idx + 1) % self.coord_update_freq == 0 and coord_head_idx < len(self.coord_heads):
                dx, dh = self.coord_heads[coord_head_idx](h, x, mask, key_mask)
                x = x + dx
                x = self._remove_mean(x, mask)
                x = self._clip_coord_norm(torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), mask, max_norm=30.0)
                h = (h + dh) * mask
                coord_head_idx += 1

        v_pred = x - x_t
        v_pred = self._remove_mean(v_pred, mask)
        v_pred = torch.nan_to_num(v_pred, nan=0.0, posinf=0.0, neginf=0.0)
        return v_pred

    @staticmethod
    def _remove_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (x * mask).sum(dim=1, keepdim=True) / denom
        return (x - mean) * mask

    @staticmethod
    def _clip_coord_norm(x: torch.Tensor, mask: torch.Tensor, max_norm: float = 30.0) -> torch.Tensor:
        if max_norm is None or float(max_norm) <= 0.0:
            return x * mask
        r = torch.norm(x, dim=-1, keepdim=True).clamp_min(1e-12)
        s = torch.clamp(float(max_norm) / r, max=1.0)
        return (x * s) * mask
