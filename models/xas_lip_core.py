from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.xas_siglip import XASSigLIPOfficial


class XASLip(XASSigLIPOfficial):
    """Main XASLip retrieval model.

    The implementation stays numerically aligned with the previously used
    ``XASSigLIP2``-based path so existing configs, checkpoints, and evaluation
    scripts continue to work unchanged.
    """

    def __init__(
        self,
        structure_encoder: nn.Module,
        spec_encoder: nn.Module,
        embed_dim: int,
        projection_dim: int = 256,
        init_scale: float = 10.0,
        init_bias: float = -10.0,
        logit_scale_max: float = 100.0,
        logit_scale_min: float = 1e-3,
        map_heads: int = 8,
        map_mix: float = 0.5,
        locca_weight: float = 0.1,
        absorber_enhance: bool = False,
        absorber_weight: float = 0.0,
    ):
        super().__init__(
            structure_encoder=structure_encoder,
            spec_encoder=spec_encoder,
            embed_dim=embed_dim,
            projection_dim=projection_dim,
            init_scale=init_scale,
            init_bias=init_bias,
            logit_scale_max=logit_scale_max,
            logit_scale_min=logit_scale_min,
        )
        self.map_mix = float(map_mix)
        self.distill_weight = float(locca_weight)
        self.absorber_enhance = bool(absorber_enhance)
        self.absorber_weight = float(absorber_weight)

        self.struct_map_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=max(1, int(map_heads)),
            dropout=0.1,
            batch_first=True,
        )
        self.spec_map_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=max(1, int(map_heads)),
            dropout=0.1,
            batch_first=True,
        )
        self.struct_map_query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.spec_map_query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)

        self.struct_map_proj = nn.Linear(embed_dim, projection_dim, bias=False)
        self.spec_map_proj = nn.Linear(embed_dim, projection_dim, bias=False)

        self.struct_distill_predictor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.spec_distill_predictor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )

        self.map_logit_scale = nn.Parameter(torch.ones([]) * np.log(init_scale))
        self.map_logit_bias = nn.Parameter(torch.ones([]) * init_bias)

    def _map_pool(
        self,
        token_feat: Optional[torch.Tensor],
        global_feat: torch.Tensor,
        query: torch.Tensor,
        attn: nn.MultiheadAttention,
        token_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if token_feat is None:
            return global_feat
        batch_size = token_feat.shape[0]
        pooled, _ = attn(
            query.expand(batch_size, -1, -1),
            token_feat,
            token_feat,
            key_padding_mask=token_pad_mask,
            need_weights=False,
        )
        return pooled.squeeze(1)

    def _encode_dual_streams(self, structure_batch, spec_input):
        struct_out = self.structure_encoder(structure_batch, return_dict=True)
        spec_out = self.spec_encoder(spec_input, return_dict=True)

        if isinstance(struct_out, dict):
            s_global = struct_out.get("global_feat")
            s_token = struct_out.get("token_feat_proj", None)
            s_pad = struct_out.get("token_pad_mask", None)
        else:
            s_global = struct_out
            s_token = None
            s_pad = None

        if isinstance(spec_out, dict):
            p_global = spec_out.get("global_feat")
            p_token = spec_out.get("token_feat_proj", None)
        else:
            p_global = spec_out
            p_token = None

        s_map = self._map_pool(
            s_token,
            s_global,
            self.struct_map_query,
            self.struct_map_attn,
            token_pad_mask=s_pad,
        )
        p_map = self._map_pool(
            p_token,
            p_global,
            self.spec_map_query,
            self.spec_map_attn,
        )

        sg_proj = F.normalize(self.struct_proj(s_global), p=2, dim=-1)
        pg_proj = F.normalize(self.spec_proj(p_global), p=2, dim=-1)
        sm_proj = F.normalize(self.struct_map_proj(s_map), p=2, dim=-1)
        pm_proj = F.normalize(self.spec_map_proj(p_map), p=2, dim=-1)

        return {
            "sg": sg_proj,
            "pg": pg_proj,
            "sm": sm_proj,
            "pm": pm_proj,
            "s_map_raw": s_map,
            "s_global_raw": s_global,
            "p_map_raw": p_map,
            "p_global_raw": p_global,
        }

    @torch.no_grad()
    def clamp_logit_scale_(self):
        super().clamp_logit_scale_()
        self.map_logit_scale.clamp_(
            min=self.logit_scale_min_log,
            max=self.logit_scale_max_log,
        )
        self.map_logit_bias.clamp_(min=-50.0, max=50.0)

    def get_map_loss(self, sm_all, pm_all):
        sm_all = torch.nan_to_num(sm_all.float(), nan=0.0, posinf=0.0, neginf=0.0)
        pm_all = torch.nan_to_num(pm_all.float(), nan=0.0, posinf=0.0, neginf=0.0)

        scale = self.map_logit_scale.exp().float().clamp(
            min=self.logit_scale_min,
            max=self.logit_scale_max,
        )
        bias = self.map_logit_bias.float()
        logits = torch.matmul(sm_all, pm_all.t()) * scale + bias

        batch_size = logits.shape[0]
        pos_mask = torch.eye(batch_size, device=logits.device, dtype=torch.bool)
        labels = pos_mask.to(logits.dtype) * 2.0 - 1.0
        pair_loss = -F.logsigmoid(labels * logits)
        return pair_loss.mean()

    def _concat_all_gather_no_grad(self, x: torch.Tensor) -> torch.Tensor:
        if not self._is_distributed():
            return x
        x = x.contiguous()
        world_size = torch.distributed.get_world_size()
        local_b = torch.tensor([x.size(0)], device=x.device, dtype=torch.long)
        size_list = [torch.zeros_like(local_b) for _ in range(world_size)]
        torch.distributed.all_gather(size_list, local_b)
        sizes = [int(s.item()) for s in size_list]
        max_b = max(sizes)
        if x.size(0) < max_b:
            pad_shape = (max_b - x.size(0),) + x.shape[1:]
            pad = torch.zeros(pad_shape, device=x.device, dtype=x.dtype)
            x_pad = torch.cat([x, pad], dim=0)
        else:
            x_pad = x
        gathered = [torch.zeros_like(x_pad).contiguous() for _ in range(world_size)]
        torch.distributed.all_gather(gathered, x_pad.detach().contiguous())
        parts = [gathered[r][: sizes[r]] for r in range(world_size)]
        return torch.cat(parts, dim=0)

    def _absorber_aux_loss(
        self,
        logits: torch.Tensor,
        absorber_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if absorber_ids is None:
            return logits.new_zeros(())
        if absorber_ids.numel() != logits.size(0):
            return logits.new_zeros(())
        same_mask = absorber_ids.view(-1, 1).eq(absorber_ids.view(1, -1))
        eye = torch.eye(logits.size(0), device=logits.device, dtype=torch.bool)
        pos_mask = same_mask & (~eye)
        if not bool(pos_mask.any()):
            return logits.new_zeros(())
        return -F.logsigmoid(logits[pos_mask]).mean()

    def forward(self, structure_batch, spec_input, return_loss: bool = False):
        feats = self._encode_dual_streams(structure_batch, spec_input)
        sg, pg = feats["sg"], feats["pg"]
        sm, pm = feats["sm"], feats["pm"]

        if not return_loss:
            return sg, pg

        sg_all = self._concat_all_gather_with_local_grad(sg)
        pg_all = self._concat_all_gather_with_local_grad(pg)
        loss_global = self.get_loss(sg_all, pg_all, use_learnable_temp_bias=True)

        sm_all = self._concat_all_gather_with_local_grad(sm)
        pm_all = self._concat_all_gather_with_local_grad(pm)
        loss_map = self.get_map_loss(sm_all, pm_all)

        s_pred = self.struct_distill_predictor(feats["s_map_raw"])
        p_pred = self.spec_distill_predictor(feats["p_map_raw"])
        distill_s = 1.0 - F.cosine_similarity(
            s_pred,
            feats["s_global_raw"].detach(),
            dim=-1,
        ).mean()
        distill_p = 1.0 - F.cosine_similarity(
            p_pred,
            feats["p_global_raw"].detach(),
            dim=-1,
        ).mean()
        loss_distill = (distill_s + distill_p) * 0.5

        loss_absorber = loss_global.new_zeros(())
        if self.absorber_enhance and self.absorber_weight > 0.0:
            absorber_ids = None
            if isinstance(structure_batch, dict):
                target = structure_batch.get("target", None)
                if isinstance(target, dict):
                    absorber_ids = target.get("absorber_group_id", None)
            if absorber_ids is not None and torch.is_tensor(absorber_ids):
                absorber_ids = absorber_ids.view(-1).long().to(sg.device)
                absorber_all = self._concat_all_gather_no_grad(absorber_ids)
                logits_global = self.get_logits(
                    sg_all,
                    pg_all,
                    use_learnable_temp_bias=True,
                )
                loss_absorber = self._absorber_aux_loss(logits_global, absorber_all)

        return (
            loss_global
            + self.map_mix * loss_map
            + self.distill_weight * loss_distill
            + self.absorber_weight * loss_absorber
        )

from typing import Optional
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.xas_siglip import XASSigLIPOfficial


class XASSigLIP2(XASSigLIPOfficial):
    """SigLIP2-style baseline for XAS (Dual-Stream Self-Distillation).

    Practical adaptation for fine-tuning on small XAS datasets:
    - Main Stream (Teacher): Uses pretrained CLS/GAP features (stable baseline).
    - MAP Stream (Student): Uses Multi-head Attention Pooling (fine-grained).
    - Self-Distillation: MAP learns to match Global features while refining local details.
    
    Improvements based on feedback:
    1. Added non-linear Predictor for distillation to prevent feature collapse.
    2. Decoupled temperature/bias for MAP stream.
    3. Removed dangerous nan_to_num masking.
    4. Optional absorber-aware auxiliary contrastive term.
    """

    def __init__(
        self,
        structure_encoder: nn.Module,
        spec_encoder: nn.Module,
        embed_dim: int,
        projection_dim: int = 256,
        init_scale: float = 10.0,
        init_bias: float = -10.0,
        logit_scale_max: float = 100.0,
        logit_scale_min: float = 1e-3,
        map_heads: int = 8,
        map_mix: float = 0.5,      # Weight of MAP contrastive loss
        locca_weight: float = 0.1, # Weight of MAP->Global distillation (was 1.0, too aggressive)
        absorber_enhance: bool = False,
        absorber_weight: float = 0.0,
    ):
        super().__init__(
            structure_encoder=structure_encoder,
            spec_encoder=spec_encoder,
            embed_dim=embed_dim,
            projection_dim=projection_dim,
            init_scale=init_scale,
            init_bias=init_bias,
            logit_scale_max=logit_scale_max,
            logit_scale_min=logit_scale_min,
        )
        self.map_mix = float(map_mix)
        self.distill_weight = float(locca_weight) 
        self.absorber_enhance = bool(absorber_enhance)
        self.absorber_weight = float(absorber_weight)

        # MAP pooling heads in encoder feature space (embed_dim).
        self.struct_map_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=max(1, int(map_heads)),
            dropout=0.1, batch_first=True
        )
        self.spec_map_attn = nn.MultiheadAttention(
            embed_dim=embed_dim, num_heads=max(1, int(map_heads)),
            dropout=0.1, batch_first=True
        )
        # Learnable queries for MAP
        self.struct_map_query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.spec_map_query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        
        # Independent projections for MAP branch to avoid interference
        self.struct_map_proj = nn.Linear(embed_dim, projection_dim, bias=False)
        self.spec_map_proj = nn.Linear(embed_dim, projection_dim, bias=False)

        # 1. Predictors for Distillation (Student -> Teacher)
        # Prevents collapse by adding capacity between MAP and Global
        self.struct_distill_predictor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )
        self.spec_distill_predictor = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim)
        )

        # 2. Independent Temperature/Bias for MAP Stream
        self.map_logit_scale = nn.Parameter(torch.ones([]) * np.log(init_scale))
        self.map_logit_bias = nn.Parameter(torch.ones([]) * init_bias)

    def _map_pool(
        self,
        token_feat: Optional[torch.Tensor],
        global_feat: torch.Tensor,
        query: torch.Tensor,
        attn: nn.MultiheadAttention,
        token_pad_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # Fallback to global if token-level features are unavailable.
        if token_feat is None:
            return global_feat
        bsz = token_feat.shape[0]
        q = query.expand(bsz, -1, -1)  # [B,1,D]
        pooled, _ = attn(
            q, token_feat, token_feat,
            key_padding_mask=token_pad_mask,
            need_weights=False,
        )
        return pooled.squeeze(1)

    def _encode_dual_streams(self, structure_batch, spec_input):
        struct_out = self.structure_encoder(structure_batch, return_dict=True)
        spec_out = self.spec_encoder(spec_input, return_dict=True)

        # 1. Unpack Structure Features
        if isinstance(struct_out, dict):
            s_global = struct_out.get("global_feat") # [B, D] - CLS
            s_token = struct_out.get("token_feat_proj", None)
            s_pad = struct_out.get("token_pad_mask", None)
        else:
            s_global = struct_out
            s_token = None
            s_pad = None

        # 2. Unpack Spectrum Features
        if isinstance(spec_out, dict):
            p_global = spec_out.get("global_feat") # [B, D] - GAP
            p_token = spec_out.get("token_feat_proj", None)
        else:
            p_global = spec_out
            p_token = None

        # 3. Compute MAP Features (Student Stream)
        s_map = self._map_pool(
            s_token, s_global, self.struct_map_query, self.struct_map_attn,
            token_pad_mask=s_pad
        )
        p_map = self._map_pool(p_token, p_global, self.spec_map_query, self.spec_map_attn)

        # 4. Project each stream through its OWN projection head (clean gradient paths).
        # Global Stream: struct_proj / spec_proj  (← only touched by loss_global)
        sg_proj = F.normalize(self.struct_proj(s_global), p=2, dim=-1)
        pg_proj = F.normalize(self.spec_proj(p_global), p=2, dim=-1)

        # MAP Stream: struct_map_proj / spec_map_proj  (← only touched by loss_map)
        sm_proj = F.normalize(self.struct_map_proj(s_map), p=2, dim=-1)
        pm_proj = F.normalize(self.spec_map_proj(p_map), p=2, dim=-1)

        return {
            "sg": sg_proj, "pg": pg_proj,           # Global/Teacher
            "sm": sm_proj, "pm": pm_proj,           # MAP/Student
            "s_map_raw": s_map,   "s_global_raw": s_global,   # For distillation
            "p_map_raw": p_map,   "p_global_raw": p_global,
        }
    
    @torch.no_grad()
    def clamp_logit_scale_(self):
        """Clamp both global and MAP temperature parameters."""
        # base class clamps self.logit_scale
        super().clamp_logit_scale_()
        # also clamp MAP-branch temperature (not clamped by base class)
        self.map_logit_scale.clamp_(
            min=self.logit_scale_min_log, max=self.logit_scale_max_log
        )
        self.map_logit_bias.clamp_(min=-50.0, max=50.0)

    def get_map_loss(self, sm_all, pm_all):
        """Compute SigLIP loss for MAP stream with independent temp/bias."""
        # Manually compute logits with MAP-specific parameters
        sm_all = torch.nan_to_num(sm_all.float(), nan=0.0, posinf=0.0, neginf=0.0)
        pm_all = torch.nan_to_num(pm_all.float(), nan=0.0, posinf=0.0, neginf=0.0)
        
        scale = self.map_logit_scale.exp().float().clamp(min=self.logit_scale_min, max=self.logit_scale_max)
        bias = self.map_logit_bias.float()
        
        logits = torch.matmul(sm_all, pm_all.t()) * scale + bias
        # logits = torch.nan_to_num(logits, nan=0.0, posinf=self.logit_scale_max, neginf=-self.logit_scale_max)
        
        batch_size = logits.shape[0]
        pos_mask = torch.eye(batch_size, device=logits.device, dtype=torch.bool)
        labels = pos_mask.to(logits.dtype) * 2.0 - 1.0
        pair_loss = -F.logsigmoid(labels * logits)
        return pair_loss.mean()

    def _concat_all_gather_no_grad(self, x: torch.Tensor) -> torch.Tensor:
        if not self._is_distributed():
            return x
        x = x.contiguous()
        world_size = torch.distributed.get_world_size()
        local_b = torch.tensor([x.size(0)], device=x.device, dtype=torch.long)
        size_list = [torch.zeros_like(local_b) for _ in range(world_size)]
        torch.distributed.all_gather(size_list, local_b)
        sizes = [int(s.item()) for s in size_list]
        max_b = max(sizes)
        if x.size(0) < max_b:
            pad_shape = (max_b - x.size(0),) + x.shape[1:]
            pad = torch.zeros(pad_shape, device=x.device, dtype=x.dtype)
            x_pad = torch.cat([x, pad], dim=0)
        else:
            x_pad = x
        gathered = [torch.zeros_like(x_pad).contiguous() for _ in range(world_size)]
        torch.distributed.all_gather(gathered, x_pad.detach().contiguous())
        parts = [gathered[r][: sizes[r]] for r in range(world_size)]
        return torch.cat(parts, dim=0)

    def _absorber_aux_loss(self, logits: torch.Tensor, absorber_ids: Optional[torch.Tensor]) -> torch.Tensor:
        if absorber_ids is None:
            return logits.new_zeros(())
        if absorber_ids.numel() != logits.size(0):
            return logits.new_zeros(())
        same_mask = absorber_ids.view(-1, 1).eq(absorber_ids.view(1, -1))
        eye = torch.eye(logits.size(0), device=logits.device, dtype=torch.bool)
        pos_mask = same_mask & (~eye)
        if not bool(pos_mask.any()):
            return logits.new_zeros(())
        pos_logits = logits[pos_mask]
        # Encourage high cross-modal similarity among the same absorber class.
        return -F.logsigmoid(pos_logits).mean()

    def forward(self, structure_batch, spec_input, return_loss: bool = False):
        feats = self._encode_dual_streams(structure_batch, spec_input)
        sg, pg = feats["sg"], feats["pg"]
        sm, pm = feats["sm"], feats["pm"]

        # Inference: use ONLY the global (teacher) stream.
        # MAP is an auxiliary training branch that regularises the encoder.
        # Averaging with a not-yet-converged MAP head hurts retrieval metrics.
        if not return_loss:
            return sg, pg

        # Training: Dual-Stream Loss + Distillation
        
        # 1. Main Global Loss (ensures baseline performance)
        sg_all = self._concat_all_gather_with_local_grad(sg)
        pg_all = self._concat_all_gather_with_local_grad(pg)
        # Use shared (base) temp/bias for global stream
        loss_global = self.get_loss(sg_all, pg_all, use_learnable_temp_bias=True)

        # 2. MAP Stream Loss (learns fine-grained alignment)
        sm_all = self._concat_all_gather_with_local_grad(sm)
        pm_all = self._concat_all_gather_with_local_grad(pm)
        # Use INDEPENDENT temp/bias for MAP stream
        loss_map = self.get_map_loss(sm_all, pm_all)
        
        # 3. Self-Distillation with Predictor (Student MAP -> Teacher Global)
        # Stop-gradient on Teacher (Global)
        s_pred = self.struct_distill_predictor(feats["s_map_raw"])
        p_pred = self.spec_distill_predictor(feats["p_map_raw"])
        
        distill_s = 1.0 - F.cosine_similarity(s_pred, feats["s_global_raw"].detach(), dim=-1).mean()
        distill_p = 1.0 - F.cosine_similarity(p_pred, feats["p_global_raw"].detach(), dim=-1).mean()
        loss_distill = (distill_s + distill_p) * 0.5

        loss_absorber = loss_global.new_zeros(())
        if self.absorber_enhance and self.absorber_weight > 0.0:
            absorber_ids = None
            if isinstance(structure_batch, dict):
                target = structure_batch.get("target", None)
                if isinstance(target, dict):
                    absorber_ids = target.get("absorber_group_id", None)
            if absorber_ids is not None and torch.is_tensor(absorber_ids):
                absorber_ids = absorber_ids.view(-1).long().to(sg.device)
                absorber_all = self._concat_all_gather_no_grad(absorber_ids)
                logits_global = self.get_logits(sg_all, pg_all, use_learnable_temp_bias=True)
                loss_absorber = self._absorber_aux_loss(logits_global, absorber_all)

        # Combined Loss
        total_loss = (
            loss_global
            + self.map_mix * loss_map
            + self.distill_weight * loss_distill
            + self.absorber_weight * loss_absorber
        )
        
        # Removed dangerous nan_to_num masking on final loss!
        return total_loss

