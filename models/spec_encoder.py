import torch
import torch.nn as nn
import torch.nn.functional as F


class DataEmbedding(nn.Module):
    def __init__(self, c_in, d_model, dropout=0.1):
        super().__init__()
        self.value_embedding = nn.Linear(c_in, d_model)
        self.position_embedding = nn.Embedding(1024, d_model)
        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x):
        # x: [B, T, c_in]
        batch_size, seq_len, _ = x.shape
        position = torch.arange(seq_len, dtype=torch.long, device=x.device)
        position = position.unsqueeze(0).expand(batch_size, -1)
        return self.dropout(self.value_embedding(x) + self.position_embedding(position))


class SpecConvAttnBlock(nn.Module):
    """Spectral encoding block with local convolution + global attention.

    Designed for the two physical scales of XANES spectra:
      - Local  (~3-15 eV / 4-20 grid points): sharp peaks, edge onset, white line.
        Captured by depthwise-separable conv acting as a spectral resonance filter.
      - Global (full 50-100 eV window): overall absorption profile, multi-scattering shape.
        Captured by multi-head self-attention as a global profile integrator.

    Kernel size default=9 covers ~3.5-7 eV at typical XANES grid spacing (~0.5-0.8 eV/pt),
    spanning the width of a typical white-line or pre-edge peak.
    """

    def __init__(self, d_model: int, d_ff: int, nhead: int,
                 conv_kernel: int = 9, dropout: float = 0.1):
        super().__init__()
        self.norm_conv = nn.LayerNorm(d_model)
        self.norm_attn = nn.LayerNorm(d_model)
        self.norm_ff   = nn.LayerNorm(d_model)

        self.local_conv = nn.Sequential(
            nn.Conv1d(d_model, d_model, kernel_size=conv_kernel,
                      padding=conv_kernel // 2, groups=d_model, bias=False),
            nn.Conv1d(d_model, d_model, kernel_size=1, bias=True),
            nn.GELU(),
        )
        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm_conv(x)
        x = x + self.drop(self.local_conv(h.transpose(1, 2)).transpose(1, 2))
        h = self.norm_attn(x)
        ha, _ = self.attn(h, h, h, need_weights=False)
        x = x + self.drop(ha)
        x = x + self.drop(self.ff(self.norm_ff(x)))
        return torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


class SPTSpecEncoder(nn.Module):
    def __init__(self,
                 input_dim=1,
                 seq_len=129,
                 embed_dim=512,
                 d_model=128,
                 d_ff=128,
                 num_layers=3,
                 physics_aware=False,
                 edge_pool_window=9):
        super().__init__()
        self.physics_aware = bool(physics_aware)
        self.edge_pool_window = int(max(3, edge_pool_window))
        if self.edge_pool_window % 2 == 0:
            self.edge_pool_window += 1
        in_channels = 3 if self.physics_aware else input_dim

        nhead = max(1, d_model // 32)
        self.embedding = DataEmbedding(c_in=in_channels, d_model=d_model)
        self.layers = nn.ModuleList([
            SpecConvAttnBlock(
                d_model=d_model,
                d_ff=d_ff * 2,
                nhead=nhead,
                conv_kernel=9,
                dropout=0.1,
            ) for _ in range(num_layers)
        ])
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.output_proj = nn.Sequential(
            nn.Linear(d_model, embed_dim),
            nn.LayerNorm(embed_dim),
        )
        # Dedicated token projection for MAP/local branches to avoid
        # destabilizing the global pooled projection path.
        self.token_proj = nn.Sequential(
            nn.Linear(d_model, embed_dim),
            nn.LayerNorm(embed_dim),
        )

    def _build_derivative_channels(self, x):
        # x: [B, T, 1]  →  [B, T, 3]  (intensity, smoothed 1st deriv, smoothed 2nd deriv)
        # Gaussian pre-smoothing (sigma≈1.5, kernel=7) before differentiation suppresses
        # finite-difference noise amplification that degrades contrastive learning.
        i0 = x[..., 0]  # [B, T]

        # Fixed Gaussian kernel: sigma=1.5, truncated at ±3 pts → 7-tap
        _g = torch.tensor(
            [0.0625, 0.2441, 0.3867, 0.2441, 0.0625],
            device=x.device, dtype=x.dtype,
        )
        kernel = _g / _g.sum()
        kernel = kernel.view(1, 1, -1)  # [1, 1, 5]
        pad = kernel.shape[-1] // 2

        i0_s = F.conv1d(i0.unsqueeze(1), kernel, padding=pad).squeeze(1)  # [B, T]

        # Central differences on the smoothed signal
        d1 = torch.zeros_like(i0_s)
        d2 = torch.zeros_like(i0_s)
        d1[:, 1:-1] = (i0_s[:, 2:] - i0_s[:, :-2]) * 0.5
        d2[:, 1:-1] = i0_s[:, 2:] - 2.0 * i0_s[:, 1:-1] + i0_s[:, :-2]

        return torch.stack([i0, d1, d2], dim=-1)

    def forward(self, x, return_dict: bool = False):
        if x.dim() == 2:
            x = x.unsqueeze(-1)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)

        # Physics-aware input to the main encoder branch.
        deriv = self._build_derivative_channels(x) if self.physics_aware else None
        x_in = deriv if self.physics_aware else x
        x_enc = self.embedding(x_in)
        for layer in self.layers:
            x_enc = layer(x_enc)

        pooled = self.pool(x_enc.permute(0, 2, 1)).squeeze(-1)
        pooled = torch.nan_to_num(pooled, nan=0.0, posinf=0.0, neginf=0.0)
        out = torch.nan_to_num(self.output_proj(pooled), nan=0.0, posinf=0.0, neginf=0.0)

        if not return_dict:
            return out

        # Derivatives for edge localization used by local pooling.
        if deriv is None:
            deriv = self._build_derivative_channels(x)

        # Local spectral feature: pool a window centered at edge onset (max dI/dE).
        d1 = deriv[..., 1]  # [B, T]
        edge_idx = torch.argmax(d1, dim=1)  # [B]
        _, seq_len, _ = x_enc.shape
        pos = torch.arange(seq_len, device=x_enc.device).unsqueeze(0)  # [1, T]
        half = self.edge_pool_window // 2
        left = (edge_idx - half).unsqueeze(1)
        right = (edge_idx + half).unsqueeze(1)
        edge_mask = (pos >= left) & (pos <= right)  # [B, T]
        edge_w = edge_mask.to(x_enc.dtype)
        edge_sum = edge_w.sum(dim=1, keepdim=True).clamp_min(1.0)
        local_pooled = (x_enc * edge_w.unsqueeze(-1)).sum(dim=1) / edge_sum
        local_pooled = torch.nan_to_num(local_pooled, nan=0.0, posinf=0.0, neginf=0.0)
        local_out = torch.nan_to_num(self.output_proj(local_pooled), nan=0.0, posinf=0.0, neginf=0.0)
        token_feat = torch.nan_to_num(self.token_proj(x_enc), nan=0.0, posinf=0.0, neginf=0.0)

        return {
            "global_feat": out,
            "local_feat": local_out,
            "token_feat_proj": token_feat,
        }


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dummy_spec = torch.randn(4, 129).to(device)
    model = SPTSpecEncoder(seq_len=129, embed_dim=512, d_model=64, num_layers=2).to(device)
    output = model(dummy_spec)
    print("Output shape:", output.shape)
