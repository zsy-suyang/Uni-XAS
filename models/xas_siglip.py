import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np


class XASSigLIPOfficial(nn.Module):
    """
    Official-style SigLIP baseline:
    - dual encoder + projection
    - global sigmoid pairwise loss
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
    ):
        super().__init__()
        self.structure_encoder = structure_encoder
        self.spec_encoder = spec_encoder

        self.struct_proj = nn.Linear(embed_dim, projection_dim, bias=False)
        self.spec_proj = nn.Linear(embed_dim, projection_dim, bias=False)

        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(init_scale))
        self.logit_bias = nn.Parameter(torch.ones([]) * init_bias)
        self.logit_scale_max = float(logit_scale_max)
        self.logit_scale_min = float(max(1e-6, logit_scale_min))
        self.logit_scale_min_log = float(np.log(self.logit_scale_min))
        self.logit_scale_max_log = float(np.log(max(self.logit_scale_max, 1e-6)))

    def _is_distributed(self):
        return dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

    def _concat_all_gather_with_local_grad(self, x):
        if not self._is_distributed():
            return x
        x = x.contiguous()
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        local_b = torch.tensor([x.size(0)], device=x.device, dtype=torch.long)
        size_list = [torch.zeros_like(local_b) for _ in range(world_size)]
        dist.all_gather(size_list, local_b)
        sizes = [int(s.item()) for s in size_list]
        max_b = max(sizes)
        if x.size(0) < max_b:
            pad_shape = (max_b - x.size(0),) + x.shape[1:]
            pad = torch.zeros(pad_shape, device=x.device, dtype=x.dtype)
            x_pad = torch.cat([x, pad], dim=0)
        else:
            x_pad = x
        gathered = [torch.zeros_like(x_pad).contiguous() for _ in range(world_size)]
        dist.all_gather(gathered, x_pad.detach().contiguous())
        gathered[rank][: x.size(0)] = x
        parts = [gathered[r][: sizes[r]] for r in range(world_size)]
        return torch.cat(parts, dim=0)

    def encode_structure(self, structure_batch):
        struct_feat = self.structure_encoder(structure_batch)
        return F.normalize(self.struct_proj(struct_feat), p=2, dim=-1)

    def encode_spectrum(self, spec_input):
        spec_feat = self.spec_encoder(spec_input)
        return F.normalize(self.spec_proj(spec_feat), p=2, dim=-1)

    def get_logits(self, struct_embed, spec_embed, use_learnable_temp_bias: bool = True):
        struct_embed = torch.nan_to_num(struct_embed.float(), nan=0.0, posinf=0.0, neginf=0.0)
        spec_embed = torch.nan_to_num(spec_embed.float(), nan=0.0, posinf=0.0, neginf=0.0)
        if use_learnable_temp_bias:
            scale = self.logit_scale.exp().float().clamp(min=self.logit_scale_min, max=self.logit_scale_max)
            bias = self.logit_bias.float()
        else:
            scale = self.logit_scale.detach().exp().float().clamp(min=self.logit_scale_min, max=self.logit_scale_max)
            bias = self.logit_bias.detach().float()
        logits = torch.matmul(struct_embed, spec_embed.t()) * scale + bias
        return torch.nan_to_num(logits, nan=0.0, posinf=self.logit_scale_max, neginf=-self.logit_scale_max)

    @torch.no_grad()
    def clamp_logit_scale_(self):
        self.logit_scale.clamp_(min=self.logit_scale_min_log, max=self.logit_scale_max_log)

    def get_loss(
        self,
        struct_embed,
        spec_embed,
        use_learnable_temp_bias: bool = True,
    ):
        logits = self.get_logits(
            struct_embed,
            spec_embed,
            use_learnable_temp_bias=use_learnable_temp_bias,
        )
        batch_size = logits.shape[0]
        pos_mask = torch.eye(batch_size, device=logits.device, dtype=torch.bool)
        labels = pos_mask.to(logits.dtype) * 2.0 - 1.0
        pair_loss = -F.logsigmoid(labels * logits)
        return pair_loss.mean()

    def forward(
        self,
        structure_batch,
        spec_input,
        return_loss: bool = False,
    ):
        struct_embed = self.encode_structure(structure_batch)
        spec_embed = self.encode_spectrum(spec_input)
        if not return_loss:
            return struct_embed, spec_embed

        struct_all = self._concat_all_gather_with_local_grad(struct_embed)
        spec_all = self._concat_all_gather_with_local_grad(spec_embed)
        return self.get_loss(
            struct_all,
            spec_all,
            use_learnable_temp_bias=True,
        )

