# -*- coding: utf-8 -*-
"""
latent_module.py

A standalone latent-token module (Scheme C) that builds refined latent tokens Z
from:
  - top-K molecule embeddings: e_mols [B, K, 512]
  - spectrum embedding:        e_spec [B, 512]

Output:
  - Z [B, L, d_latent]

This module is decoder-agnostic and can be plugged into an SE(3)-equivariant
diffusion decoder (see se3_diffusion_decoder.py).
"""
from __future__ import annotations

import torch
import torch.nn as nn


class LatentBlock(nn.Module):
    """One refinement step: self-attn -> cross-attn -> FFN (with residual + LayerNorm)."""

    def __init__(self, d_latent: int = 256, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            embed_dim=d_latent, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=d_latent, num_heads=n_heads, dropout=dropout, batch_first=True
        )
        self.ffn = nn.Sequential(
            nn.Linear(d_latent, 4 * d_latent),
            nn.GELU(),
            nn.Linear(4 * d_latent, d_latent),
        )
        self.norm1 = nn.LayerNorm(d_latent)
        self.norm2 = nn.LayerNorm(d_latent)
        self.norm3 = nn.LayerNorm(d_latent)

    def forward(self, Z: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """
        Args:
            Z:      [B, L, d]
            memory: [B, M, d]  (K candidates + 1 spectrum token, both projected to d)

        Returns:
            Z_refined: [B, L, d]
        """
        # 1) self-attention over latent tokens
        Z_res = Z
        Z, _ = self.self_attn(Z, Z, Z)
        Z = self.norm1(Z + Z_res)

        # 2) cross-attention: latent tokens read condition memory
        Z_res = Z
        Z, _ = self.cross_attn(Z, memory, memory)
        Z = self.norm2(Z + Z_res)

        # 3) FFN
        Z_res = Z
        Z = self.ffn(Z)
        Z = self.norm3(Z + Z_res)

        return Z


class LatentRefiner(nn.Module):
    """Stacked LatentBlocks. This is the 'for loop' refinement."""

    def __init__(self, num_layers: int = 4, d_latent: int = 256, n_heads: int = 8, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.ModuleList(
            [LatentBlock(d_latent=d_latent, n_heads=n_heads, dropout=dropout) for _ in range(num_layers)]
        )

    def forward(self, Z: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            Z = layer(Z, memory)
        return Z


class LatentModule(nn.Module):
    """
    Stage-2 latent module (Scheme C).
    Build refined latent tokens Z from Stage1 embeddings.

    Inputs:
        e_mols: [B, K, emb_dim]  (default emb_dim=512)
        e_spec: [B, emb_dim]
    Output:
        Z: [B, L, d_latent]
    """

    def __init__(
        self,
        latent_len: int = 16,
        d_latent: int = 256,
        num_layers: int = 4,
        n_heads: int = 8,
        emb_dim: int = 512,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.latent_len = latent_len
        self.d_latent = d_latent
        self.emb_dim = emb_dim

        # Learned latent tokens: [L, d]
        self.latent_tokens = nn.Parameter(torch.randn(latent_len, d_latent) * 0.02)

        # Project embeddings into latent dim
        self.proj_mol = nn.Linear(emb_dim, d_latent)
        self.proj_spec = nn.Linear(emb_dim, d_latent)

        self.refiner = LatentRefiner(num_layers=num_layers, d_latent=d_latent, n_heads=n_heads, dropout=dropout)

    def build_memory(self, e_mols: torch.Tensor, e_spec: torch.Tensor) -> torch.Tensor:
        """
        Args:
            e_mols: [B, K, 512]
            e_spec: [B, 512]
        Returns:
            memory: [B, K+1, d_latent]
        """
        if e_mols.dim() != 3:
            raise ValueError(f"e_mols must be [B,K,emb_dim], got {tuple(e_mols.shape)}")
        if e_spec.dim() != 2:
            raise ValueError(f"e_spec must be [B,emb_dim], got {tuple(e_spec.shape)}")

        e_mols_p = self.proj_mol(e_mols)                       # [B,K,d]
        e_spec_p = self.proj_spec(e_spec).unsqueeze(1)         # [B,1,d]
        memory = torch.cat([e_mols_p, e_spec_p], dim=1)        # [B,K+1,d]
        return memory

    def forward(self, e_mols: torch.Tensor, e_spec: torch.Tensor) -> torch.Tensor:
        """
        Args:
            e_mols: [B, K, 512]
            e_spec: [B, 512]
        Returns:
            Z: [B, L, d_latent]
        """
        B = e_mols.size(0)
        Z = self.latent_tokens.unsqueeze(0).expand(B, -1, -1).contiguous()  # [B,L,d]
        memory = self.build_memory(e_mols, e_spec)                           # [B,K+1,d]
        Z = self.refiner(Z, memory)                                          # [B,L,d]
        return Z
