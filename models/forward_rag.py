import torch
import torch.nn as nn
import torch.nn.functional as F
from unicore.modules import LayerNorm

from models.physics_local_encoder import PhysicsLocalEncoder


def compute_intensity_stats(spec_tensor):
    """Return per-spectrum bias and gain from the intensity channels only."""
    if spec_tensor.dim() != 2:
        raise ValueError(f"Expected [B, T] spectrum tensor, got shape={tuple(spec_tensor.shape)}")
    intensity = spec_tensor[:, 1:] if spec_tensor.size(-1) > 1 else spec_tensor
    bias = intensity.mean(dim=-1, keepdim=True)
    centered = intensity - bias
    gain = centered.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
    return torch.cat([bias, gain], dim=-1)


def inverse_softplus(x: float) -> float:
    x = max(float(x), 1e-6)
    return float(torch.log(torch.expm1(torch.tensor(x, dtype=torch.float32))).item())


class DecomposedIntensityHead(nn.Module):
    """Predict intensity as normalized shape scaled by gain and shifted by bias."""

    def __init__(
        self,
        embed_dim: int,
        intensity_dim: int,
        dropout: float = 0.1,
        gain_init: float = 1.0,
    ):
        super().__init__()
        self.intensity_dim = int(intensity_dim)
        self.trunk = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.shape_head = nn.Linear(embed_dim, self.intensity_dim)
        self.gain_head = nn.Linear(embed_dim, 1)
        self.bias_head = nn.Linear(embed_dim, 1)
        if self.gain_head.bias is not None:
            nn.init.constant_(self.gain_head.bias, inverse_softplus(gain_init))

    def forward(self, token_feat):
        hidden = self.trunk(token_feat)
        shape_raw = self.shape_head(hidden)
        shape_centered = shape_raw - shape_raw.mean(dim=-1, keepdim=True)
        shape_scale = shape_centered.pow(2).mean(dim=-1, keepdim=True).add(1e-6).sqrt()
        shape_norm = shape_centered / shape_scale
        gain = F.softplus(self.gain_head(hidden)) + 1e-4
        bias = self.bias_head(hidden)
        pred_i = gain * shape_norm + bias
        aux = {
            "shape_norm": shape_norm,
            "gain": gain,
            "bias": bias,
        }
        return pred_i, aux


class RAGFusionDecoder(nn.Module):
    """Cross-attention fusion decoder that injects retrieved spectral priors into the structural query."""
    def __init__(
        self,
        embed_dim=512,
        output_dim=129,
        num_layers=4,
        num_heads=8,
        dropout=0.1,
        split_heads: bool = True,
        decompose_intensity: bool = False,
        retrieved_stats_dim: int = 0,
        retrieved_stats_scale: float = 1.0,
        intensity_gain_init: float = 1.0,
        raw_query_residual: bool = True,
        retrieved_score_temperature: float = 0.1,
    ):
        super().__init__()
        if output_dim < 2:
            raise ValueError(f"output_dim must be >= 2 (E0 + intensity), got {output_dim}")
        self.output_dim = output_dim
        self.intensity_dim = output_dim - 1
        self.split_heads = bool(split_heads)
        self.decompose_intensity = bool(decompose_intensity)
        self.retrieved_stats_dim = int(retrieved_stats_dim)
        self.retrieved_stats_scale = float(retrieved_stats_scale)
        self.raw_query_residual = bool(raw_query_residual)
        self._last_aux = None

        # Project retrieved intensity statistics (bias, gain) into embedding space.
        if self.retrieved_stats_dim > 0:
            self.retrieved_stats_proj = nn.Sequential(
                nn.Linear(self.retrieved_stats_dim, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim),
            )

        # Transformer cross-attention decoder: Query = structure, Key/Value = retrieved spectra.
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=embed_dim, 
            nhead=num_heads, 
            dim_feedforward=embed_dim * 4, 
            dropout=dropout,
            activation='gelu',
            batch_first=True,
            norm_first=True
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)
        self.norm_out = nn.LayerNorm(embed_dim)

        # Zero-initialized residual gate for injecting retrieved cross-attention updates into raw_query.
        self.rag_gate = nn.Linear(embed_dim, embed_dim)
        nn.init.zeros_(self.rag_gate.weight)
        nn.init.zeros_(self.rag_gate.bias)

        # Prediction heads
        if self.decompose_intensity:
            self.head_e0 = nn.Linear(embed_dim, 1)
            self.head_intensity = DecomposedIntensityHead(
                embed_dim=embed_dim,
                intensity_dim=self.intensity_dim,
                dropout=dropout,
                gain_init=float(intensity_gain_init),
            )
        elif self.split_heads:
            self.head_e0 = nn.Linear(embed_dim, 1)
            self.head_intensity = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, self.intensity_dim),
            )
        else:
            mid_dim = max(1, embed_dim // 2)
            self.pred_head = nn.Sequential(
                nn.Linear(embed_dim, embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim, mid_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mid_dim, output_dim),
            )
        
        self.apply(self._init_weights)
        if self.decompose_intensity and isinstance(self.head_intensity, DecomposedIntensityHead):
            if self.head_intensity.gain_head.bias is not None:
                nn.init.constant_(self.head_intensity.gain_head.bias, inverse_softplus(intensity_gain_init))
        # Keep residual gate strictly zero-initialized after apply(_init_weights).
        nn.init.zeros_(self.rag_gate.weight)
        nn.init.zeros_(self.rag_gate.bias)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, (nn.LayerNorm, LayerNorm)):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def get_last_aux(self):
        return self._last_aux

    def forward(
        self,
        struct_emb_raw,
        struct_emb_norm,
        retrieved_emb,
        retrieved_scores=None,
        retrieved_stats=None,
    ):
        # Target (Query): normalized structural embedding for cross-attention stability.
        tgt = struct_emb_norm.unsqueeze(1)  # [B, 1, Dim]

        # Memory (Key/Value): retrieved spectral embeddings + optional intensity stats.
        memory = retrieved_emb  # [B, K, Dim]
        if self.retrieved_stats_dim > 0:
            if retrieved_stats is None:
                raise RuntimeError("Decoder expects retrieved intensity stats, but none were provided.")
            stats_tokens = self.retrieved_stats_proj(retrieved_stats)
            memory = memory + self.retrieved_stats_scale * stats_tokens

        # Cross-attention over top-K retrieved neighbors.
        out_token = self.transformer_decoder(tgt, memory)  # [B, 1, Dim]
        out_token = self.norm_out(out_token).squeeze(1)    # [B, Dim]

        # Zero-initialized gated residual connection to the unnormalized structural query.
        if self.raw_query_residual:
            final_feat = struct_emb_raw + self.rag_gate(out_token)
        else:
            final_feat = out_token
        
        # Predict
        if self.decompose_intensity or self.split_heads:
            pred_e0 = self.head_e0(final_feat)
            if self.decompose_intensity:
                pred_i, intensity_aux = self.head_intensity(final_feat)
                self._last_aux = {
                    "pred_shape_norm": intensity_aux["shape_norm"],
                    "pred_gain": intensity_aux["gain"],
                    "pred_bias": intensity_aux["bias"],
                }
            else:
                pred_i = self.head_intensity(final_feat)
                self._last_aux = None
            return torch.cat([pred_e0, pred_i], dim=-1)
        self._last_aux = None
        return self.pred_head(final_feat)


class XASForwardRAG(nn.Module):
    def __init__(self, structure_encoder, spec_encoder, struct_proj, spec_proj, embed_dim=512, top_k=5, spec_dim=129, finetune_backbone=False, decoder_num_layers=4, decoder_num_heads=8, decoder_dropout=0.1, decoder_split_heads=True, decoder_decompose_intensity=False, retrieved_intensity_prior=False, retrieved_intensity_prior_scale=1.0, intensity_gain_init=1.0, decoder_raw_query_residual=True, retrieved_score_temperature=0.1, absorber_guided_retrieval=False, absorber_vocab_size=128, absorber_query_inject=False, absorber_soft_bias=0.0, local_physics_enabled=False, local_channel_gate=False, local_hidden_dim=256, local_num_layers=4, local_cutoff=8.0, local_max_neighbors=12, local_max_atoms=96, local_num_rbf=64, local_dropout=0.1, local_fusion_bias=-2.0):
        super().__init__()
        self.structure_encoder = structure_encoder
        self.spec_encoder = spec_encoder 
        self.struct_proj = struct_proj
        self.spec_proj = spec_proj
        self.top_k = top_k
        self.embed_dim = embed_dim
        self.finetune_backbone = bool(finetune_backbone)
        self.finetune_structure_encoder = bool(finetune_backbone)
        self.finetune_structure_proj = bool(finetune_backbone)
        self.use_retrieved_intensity_prior = bool(retrieved_intensity_prior)
        self.local_channel_gate = bool(local_channel_gate)
        self.absorber_guided_retrieval = bool(absorber_guided_retrieval)
        self.absorber_query_inject = bool(absorber_query_inject)
        self.absorber_soft_bias = float(absorber_soft_bias)
        self._last_forward_aux = None

        for p in self.structure_encoder.parameters():
            p.requires_grad = bool(self.finetune_structure_encoder and p.requires_grad)
        for p in self.spec_encoder.parameters(): p.requires_grad = False
        for p in self.struct_proj.parameters():
            p.requires_grad = bool(self.finetune_structure_proj and p.requires_grad)
        for p in self.spec_proj.parameters(): p.requires_grad = False

        self.absorber_emb = None
        self.absorber_cond_gate = None
        if self.absorber_query_inject:
            self.absorber_emb = nn.Embedding(int(absorber_vocab_size), embed_dim)
            self.absorber_cond_gate = nn.Parameter(torch.tensor(0.0))
            nn.init.normal_(self.absorber_emb.weight, std=0.02)

        self.local_physics_enabled = bool(local_physics_enabled)
        if self.local_physics_enabled:
            self.local_encoder = PhysicsLocalEncoder(
                structure_encoder=structure_encoder, out_dim=embed_dim, hidden_dim=int(local_hidden_dim),
                num_layers=int(local_num_layers), cutoff=float(local_cutoff), max_neighbors=int(local_max_neighbors),
                max_local_atoms=int(local_max_atoms), num_rbf=int(local_num_rbf), dropout=float(local_dropout),
            )
            self.local_gate = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.GELU(),
                nn.Linear(embed_dim, embed_dim if self.local_channel_gate else 1),
            )
            nn.init.zeros_(self.local_gate[-1].weight)
            nn.init.constant_(self.local_gate[-1].bias, float(local_fusion_bias))
        
        self.decoder = RAGFusionDecoder(
            embed_dim=embed_dim, output_dim=spec_dim, num_layers=int(decoder_num_layers),
            num_heads=int(decoder_num_heads), dropout=float(decoder_dropout), split_heads=bool(decoder_split_heads),
            decompose_intensity=bool(decoder_decompose_intensity), retrieved_stats_dim=2 if self.use_retrieved_intensity_prior else 0,
            retrieved_stats_scale=float(retrieved_intensity_prior_scale), intensity_gain_init=float(intensity_gain_init),
            raw_query_residual=bool(decoder_raw_query_residual), retrieved_score_temperature=float(retrieved_score_temperature),
        )
        
        self.register_buffer("bank_emb", None, persistent=False)
        self.register_buffer("bank_ids", None, persistent=False)
        self.register_buffer("bank_intensity_stats", None, persistent=False)
        self.register_buffer("bank_absorber_ids", None, persistent=False)

    def set_bank(self, bank_emb, bank_ids=None, bank_intensity_stats=None, bank_absorber_ids=None):
        self.bank_emb = F.normalize(bank_emb.float(), p=2, dim=-1)
        if bank_ids is not None:
            self.bank_ids = bank_ids.long()
        if bank_intensity_stats is not None:
            self.bank_intensity_stats = bank_intensity_stats.float()
        if bank_absorber_ids is not None:
            self.bank_absorber_ids = bank_absorber_ids.long()

    def _fuse_local_physics(self, base_emb, batch_data):
        if not self.local_physics_enabled:
            return base_emb
        local_emb = self.local_encoder(batch_data)
        gate = torch.sigmoid(self.local_gate(torch.cat([base_emb, local_emb], dim=-1)))
        return base_emb + gate * local_emb

    def _get_absorber_cond(self, batch_data, device):
        if (not self.absorber_query_inject) or (not isinstance(batch_data, dict)):
            return None
        if self.absorber_emb is None or self.absorber_cond_gate is None:
            return None
        target = batch_data.get("target", None)
        if not isinstance(target, dict):
            return None
        absorber_group = target.get("absorber_group_id", None)
        if absorber_group is None or (not torch.is_tensor(absorber_group)):
            return None
        absorber_ids = absorber_group.view(-1).long().to(device)
        absorber_ids = absorber_ids.clamp_(0, self.absorber_emb.num_embeddings - 1)
        cond_gate = torch.tanh(self.absorber_cond_gate)
        return cond_gate * self.absorber_emb(absorber_ids)

    def encode_structure_features(self, batch_data):
        if self.finetune_backbone:
            struct_feat = self.structure_encoder(batch_data)
            struct_emb = self.struct_proj(struct_feat)
        else:
            with torch.no_grad():
                struct_feat = self.structure_encoder(batch_data)
                struct_emb = self.struct_proj(struct_feat)

        abs_cond = self._get_absorber_cond(batch_data, struct_emb.device)
        if abs_cond is not None:
            struct_emb = struct_emb + abs_cond

        retrieval_query_norm = F.normalize(struct_emb, p=2, dim=-1)
        struct_emb_raw = self._fuse_local_physics(struct_emb, batch_data)
        struct_emb_norm = F.normalize(struct_emb_raw, p=2, dim=-1)
        
        return struct_emb_raw, struct_emb_norm, retrieval_query_norm

    def encode_structure_embedding(self, batch_data):
        _, struct_emb_norm, _ = self.encode_structure_features(batch_data)
        return struct_emb_norm

    def encode_spectrum_embedding(self, spec_data):
        spec_feat = self.spec_encoder(spec_data)
        spec_emb = self.spec_proj(spec_feat)
        return F.normalize(spec_emb, p=2, dim=-1)

    def retrieve(self, query_emb, query_ids=None, query_absorber_ids=None):
        if self.bank_emb is None:
            raise RuntimeError("Retrieval bank is not initialized.")
        sim_matrix = torch.matmul(query_emb, self.bank_emb.t())
        
        if self.training and (query_ids is not None) and (self.bank_ids is not None):
            q_ids = query_ids.view(-1, 1).long()
            b_ids = self.bank_ids.view(1, -1).long()
            same_mask = q_ids.eq(b_ids)
            sim_inf = torch.finfo(sim_matrix.dtype).min
            sim_matrix = sim_matrix.masked_fill(same_mask, sim_inf)

        if (
            self.absorber_guided_retrieval
            and (query_absorber_ids is not None)
            and (self.bank_absorber_ids is not None)
        ):
            q_abs = query_absorber_ids.view(-1, 1).long().to(sim_matrix.device)
            b_abs = self.bank_absorber_ids.view(1, -1).long().to(sim_matrix.device)
            same_abs_mask = q_abs.eq(b_abs)
            if self.absorber_soft_bias != 0.0:
                sim_matrix = sim_matrix + same_abs_mask.to(sim_matrix.dtype) * self.absorber_soft_bias

        k = min(int(self.top_k), int(sim_matrix.size(1)))
        topk_scores, final_indices = torch.topk(sim_matrix, k=k, dim=1)
        retrieved_emb = F.embedding(final_indices, self.bank_emb)
        retrieved_stats = None
        if self.use_retrieved_intensity_prior:
            retrieved_stats = F.embedding(final_indices, self.bank_intensity_stats)
        return retrieved_emb, topk_scores, retrieved_stats

    def get_last_forward_aux(self):
        return self._last_forward_aux

    def forward(self, batch_data):
        query_ids = None
        query_absorber_ids = None
        if isinstance(batch_data, dict) and "target" in batch_data:
            query_ids = batch_data["target"].get("sample_idx", None)
            if self.absorber_guided_retrieval:
                query_absorber_ids = batch_data["target"].get("absorber_group_id", None)

        struct_emb_raw, struct_emb_norm, retrieval_query_norm = self.encode_structure_features(batch_data)
        
        retrieved_emb, _retrieved_scores, retrieved_stats = self.retrieve(
            retrieval_query_norm,
            query_ids=query_ids,
            query_absorber_ids=query_absorber_ids,
        )
        
        pred_spec = self.decoder(
            struct_emb_raw,
            struct_emb_norm,
            retrieved_emb,
            retrieved_scores=_retrieved_scores,
            retrieved_stats=retrieved_stats,
        )
        self._last_forward_aux = self.decoder.get_last_aux()
        return pred_spec


class XASForwardDirect(nn.Module):
    """Ablation A: Direct structure -> spectrum prediction without retrieval.

    This module supports two modes:
    1) Fine-tuning mode (recommended):
       - finetune_backbone=True
       - split_heads=True (separate E0 and intensity heads)
    2) Frozen-backbone baseline:
       - finetune_backbone=False
       - split_heads=False (single MLP head)
    """

    def __init__(
        self,
        structure_encoder,
        encoder_embed_dim: int = 512,
        spec_dim: int = 129,
        hidden_dim: int = 512,
        dropout: float = 0.1,
        finetune_backbone: bool = True,
        split_heads: bool = True,
        local_physics_enabled: bool = False,
        local_channel_gate: bool = False,
        local_hidden_dim: int = 256,
        local_num_layers: int = 4,
        local_cutoff: float = 8.0,
        local_max_neighbors: int = 12,
        local_max_atoms: int = 96,
        local_num_rbf: int = 64,
        local_dropout: float = 0.1,
        local_fusion_bias: float = -2.0,
    ):
        super().__init__()
        self.structure_encoder = structure_encoder
        self.finetune_backbone = bool(finetune_backbone)
        self.split_heads = bool(split_heads)
        self.spec_dim = int(spec_dim)
        self.intensity_dim = int(max(1, spec_dim - 1))
        self.local_channel_gate = bool(local_channel_gate)

        for p in self.structure_encoder.parameters():
            p.requires_grad = bool(self.finetune_backbone and p.requires_grad)

        self.local_physics_enabled = bool(local_physics_enabled)
        if self.local_physics_enabled:
            self.local_encoder = PhysicsLocalEncoder(
                structure_encoder=structure_encoder,
                out_dim=encoder_embed_dim,
                hidden_dim=int(local_hidden_dim),
                num_layers=int(local_num_layers),
                cutoff=float(local_cutoff),
                max_neighbors=int(local_max_neighbors),
                max_local_atoms=int(local_max_atoms),
                num_rbf=int(local_num_rbf),
                dropout=float(local_dropout),
            )
            self.local_gate = nn.Sequential(
                nn.Linear(encoder_embed_dim * 2, encoder_embed_dim),
                nn.GELU(),
                nn.Linear(encoder_embed_dim, encoder_embed_dim if self.local_channel_gate else 1),
            )
            nn.init.zeros_(self.local_gate[-1].weight)
            nn.init.constant_(self.local_gate[-1].bias, float(local_fusion_bias))

        mid_dim = max(1, hidden_dim // 2)
        if self.split_heads and self.spec_dim >= 2:
            self.pre_norm = nn.LayerNorm(encoder_embed_dim)
            self.energy_head = nn.Sequential(
                nn.Linear(encoder_embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, mid_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mid_dim, 1),
            )
            self.intensity_head = nn.Sequential(
                nn.Linear(encoder_embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, mid_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mid_dim, self.intensity_dim),
            )
        else:
            self.decoder = nn.Sequential(
                nn.LayerNorm(encoder_embed_dim),
                nn.Linear(encoder_embed_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim, mid_dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(mid_dim, spec_dim),
            )

        self._init_linear_weights()

    def _init_linear_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, batch_data):
        if self.finetune_backbone:
            struct_feat = self.structure_encoder(batch_data)
        else:
            with torch.no_grad():
                struct_feat = self.structure_encoder(batch_data)

        if self.local_physics_enabled:
            local_feat = self.local_encoder(batch_data)
            gate = torch.sigmoid(self.local_gate(torch.cat([struct_feat, local_feat], dim=-1)))
            struct_feat = struct_feat + gate * local_feat

        if self.split_heads and self.spec_dim >= 2:
            x = self.pre_norm(struct_feat)
            pred_e0 = self.energy_head(x)
            pred_intensity = self.intensity_head(x)
            return torch.cat([pred_e0, pred_intensity], dim=-1)

        return self.decoder(struct_feat)
