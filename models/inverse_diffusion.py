import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from models.latent_module import LatentModule
from models.flow_transformer import FlowTransformerDecoder


class XASInverseDiffusion(nn.Module):
    """
    Inverse task: spectrum -> 3D structure coordinates.

    Generation method: OT-Rectified Flow (straight-line ODE with Optimal Transport).
      - Before constructing the interpolation trajectory, atoms of the same type
        are re-permuted via Hungarian matching so that each noise atom is paired
        with its nearest ground-truth counterpart.  This eliminates permutation
        ambiguity and the resulting centroid-collapse pathology.
      - For ablations, PR-Flow rectification can be disabled so optimization uses
        the raw target ordering instead of the type-wise rectified target.
      - Forward process: x_t = (1-t)*x0 + t*x1  where x1=data, x0=noise, t in [0,1]
      - Target velocity: v_t = x1 - x0  (constant along the straight line)
      - Sampling: Euler ODE integration from t=0 (noise) to t=1 (data)

    Architecture: IPA-style Transformer decoder with pair-distance bias.
    """

    def __init__(
        self,
        structure_encoder,
        spec_encoder,
        struct_proj,
        spec_proj,
        embed_dim=256,
        top_k=8,
        retrieval_enabled=True,
        direct_cond_k=1,
        spec_dim=129,
        num_atom_types=1024,
        pad_idx=0,
        latent_len=16,
        d_latent=256,
        latent_layers=4,
        decoder_layers=8,
        decoder_heads=8,
        num_rbf=64,
        rbf_r_max=10.0,
        coord_update_freq=2,
        sigma_min=1e-4,
        x1_weight=0.0,
        radial_weight=0.0,
        pr_flow_enabled=True,
        retrieval_conf_threshold=-1.0,
        retrieval_softmax_temp=1.0,
        # Legacy parameters kept only for backward config compatibility.
        cycle_weight=0.0,
        retrieval_same_element=False,
        retrieval_gate="mean",
        retrieval_focus_neighbors=0,
        cond_drop_prob=0.0,
        cfg_scale=1.0,
        sample_max_coord_norm=10.0,
        sample_noise_scale=0.0,
        cfg_ramp=True,
        # Legacy parameters kept for config compatibility
        diffusion_steps=1000,
        beta_start=1e-4,
        beta_end=2e-2,
        pred_target="v",
        aux_loss_snr_weight=False,
        x0_weight=0.0,
        denoise_layers=6,
    ):
        super().__init__()
        self.structure_encoder = structure_encoder
        self.spec_encoder = spec_encoder
        self.struct_proj = struct_proj
        self.spec_proj = spec_proj
        self.embed_dim = embed_dim
        self.spec_dim = spec_dim
        self.top_k = top_k
        self.retrieval_enabled = bool(retrieval_enabled)
        self.direct_cond_k = max(1, int(direct_cond_k))
        self.pad_idx = pad_idx
        self.sigma_min = float(sigma_min)
        self.x1_weight = float(x1_weight)
        self.radial_weight = float(radial_weight)
        self.pr_flow_enabled = bool(pr_flow_enabled)
        self.retrieval_conf_threshold = float(retrieval_conf_threshold)
        self.retrieval_softmax_temp = float(retrieval_softmax_temp)
        self.cond_drop_prob = float(cond_drop_prob)
        self.cfg_scale = float(cfg_scale)
        self.sample_max_coord_norm = float(sample_max_coord_norm)
        self.sample_noise_scale = max(0.0, float(sample_noise_scale))
        self.cfg_ramp = bool(cfg_ramp)

        if self.retrieval_enabled:
            if int(self.top_k) <= 0:
                raise ValueError("top_k must be >= 1 when retrieval_enabled=True.")
        elif int(self.direct_cond_k) <= 0:
            raise ValueError("direct_cond_k must be >= 1 when retrieval_enabled=False.")

        for p in self.structure_encoder.parameters():
            p.requires_grad = False
        for p in self.spec_encoder.parameters():
            p.requires_grad = False
        for p in self.struct_proj.parameters():
            p.requires_grad = False
        for p in self.spec_proj.parameters():
            p.requires_grad = False

        self.latent = LatentModule(
            latent_len=latent_len,
            d_latent=d_latent,
            num_layers=latent_layers,
            n_heads=8,
            emb_dim=embed_dim,
            dropout=0.1,
        )

        self.decoder = FlowTransformerDecoder(
            num_atom_types=num_atom_types,
            d_model=d_latent,
            d_latent=d_latent,
            n_layers=decoder_layers,
            n_heads=decoder_heads,
            time_dim=d_latent,
            num_rbf=num_rbf,
            rbf_r_max=rbf_r_max,
            coord_update_freq=coord_update_freq,
            dropout=0.1,
            pad_idx=pad_idx,
        )

        self.register_buffer("bank_struct", None)
        self.register_buffer("bank_ids", None)

    # ------------------------------------------------------------------
    # Bank / retrieval / extraction logic (unchanged)
    # ------------------------------------------------------------------
    def set_bank(self, bank_struct, bank_ids=None, bank_absorber_ids=None):
        self.bank_struct = F.normalize(bank_struct, p=2, dim=-1)
        if bank_ids is not None:
            self.bank_ids = bank_ids.long()
        else:
            self.bank_ids = None

    def encode_structure_embedding(self, batch_data):
        struct_feat = self.structure_encoder(batch_data)
        struct_emb = self.struct_proj(struct_feat)
        return F.normalize(struct_emb, p=2, dim=-1)

    def encode_spectrum_embedding(self, spec_data):
        spec_feat = self.spec_encoder(spec_data)
        spec_emb = self.spec_proj(spec_feat)
        return F.normalize(spec_emb, p=2, dim=-1)

    def retrieve(self, query_spec_emb, query_ids=None, query_absorber_ids=None):
        if self.bank_struct is None:
            raise RuntimeError(
                "Inverse retrieval bank is empty. Build bank first via trainer._build_bank()."
            )
        sim_matrix = torch.matmul(query_spec_emb, self.bank_struct.t())
        if self.training and (query_ids is not None) and (self.bank_ids is not None):
            q_ids = query_ids.view(-1, 1).long()
            b_ids = self.bank_ids.view(1, -1).long()
            sim_inf = torch.finfo(sim_matrix.dtype).min
            sim_matrix = sim_matrix.masked_fill(q_ids.eq(b_ids), sim_inf)

        topk = torch.topk(sim_matrix, k=self.top_k, dim=1)
        return F.embedding(topk.indices, self.bank_struct).detach(), topk.values.detach()

    def _extract_structure_tensors(self, batch_data):
        atom_types = batch_data["net_input"]["src_tokens"].long()
        x1 = batch_data["net_input"]["src_coord"].float()
        valid_mask = (~atom_types.eq(self.pad_idx)).float().unsqueeze(-1)
        denom = valid_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        center = (x1 * valid_mask).sum(dim=1, keepdim=True) / denom
        x1 = (x1 - center) * valid_mask
        return x1, atom_types, valid_mask

    def _get_absorber_index(self, atom_types):
        valid = ~atom_types.eq(self.pad_idx)
        fallback = valid.float().argmax(dim=1)
        if atom_types.size(1) <= 1:
            return fallback
        idx1 = torch.full_like(fallback, 1)
        return torch.where(valid[:, 1], idx1, fallback)

    @staticmethod
    def _remove_mean(x, valid_mask):
        denom = valid_mask.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (x * valid_mask).sum(dim=1, keepdim=True) / denom
        return (x - mean) * valid_mask

    def _clip_coord_norm(self, x, valid_mask, max_norm):
        if max_norm is None or float(max_norm) <= 0.0:
            return x * valid_mask
        max_norm = float(max_norm)

        radius = torch.norm(x, dim=-1, keepdim=True)
        radius = torch.clamp(radius, min=1e-5) 
        
        scale = torch.clamp(max_norm / radius, max=1.0)
        return (x * scale) * valid_mask

    def _build_condition(self, batch_data):
        spec_target = batch_data["target"]["finetune_target"]
        with torch.no_grad():
            spec_emb = self.encode_spectrum_embedding(spec_target)
            if self.retrieval_enabled:
                query_ids = batch_data["target"].get("sample_idx", None)
                e_mols, sim_scores = self.retrieve(spec_emb, query_ids=query_ids)

                if self.retrieval_conf_threshold >= 0.0:
                    conf = sim_scores.mean(dim=1)
                    fallback_mask = conf < self.retrieval_conf_threshold
                    if fallback_mask.any():
                        direct_memory = spec_emb.unsqueeze(1).expand(-1, e_mols.size(1), -1)
                        e_mols = torch.where(
                            fallback_mask.view(-1, 1, 1),
                            direct_memory,
                            e_mols,
                        )

                if self.retrieval_softmax_temp > 0.0:
                    temp = max(self.retrieval_softmax_temp, 1e-6)
                    logits = sim_scores / temp
                    weights = torch.softmax(logits, dim=1).unsqueeze(-1)
                    e_mols = e_mols * weights
            else:
                e_mols = spec_emb.unsqueeze(1).expand(-1, self.direct_cond_k, -1).contiguous()

        if self.training and self.cond_drop_prob > 0.0:
            drop_mask = torch.rand(spec_emb.size(0), device=spec_emb.device) < self.cond_drop_prob
            if drop_mask.any():
                spec_emb = spec_emb.clone()
                e_mols = e_mols.clone()
                spec_emb[drop_mask] = 0.0
                e_mols[drop_mask] = 0.0
        Z = self.latent(e_mols, spec_emb)
        return spec_emb, Z

    def _build_unconditional_latent(self, batch_size, device):
        cond_k = self.top_k if self.retrieval_enabled else self.direct_cond_k
        cond_k = max(1, int(cond_k))
        zero_spec = torch.zeros(batch_size, self.embed_dim, device=device)
        zero_mols = torch.zeros(batch_size, cond_k, self.embed_dim, device=device)
        return self.latent(zero_mols, zero_spec)

    def _encode_structure_from_coord(self, batch_data, coord):
        net_input = batch_data["net_input"]
        sample = {
            "net_input": {
                "src_tokens": net_input["src_tokens"],
                "src_coord": coord,
                "src_distance": torch.cdist(coord, coord, p=2),
                "src_edge_type": net_input["src_edge_type"],
            }
        }
        struct_feat = self.structure_encoder(sample)
        struct_emb = self.struct_proj(struct_feat)
        return F.normalize(struct_emb, p=2, dim=-1)

    @staticmethod
    @torch.no_grad()
    def _ot_permute(x0: torch.Tensor, x1: torch.Tensor,
                    atom_types: torch.Tensor, valid_mask: torch.Tensor,
                    pad_idx: int) -> torch.Tensor:
        """Per-type Hungarian matching: re-order x1 so each noise atom flies
        to its nearest same-type ground-truth atom (minimum-cost assignment).

        Only runs on groups with >= 2 atoms of the same type; singletons are
        skipped, and absorber anchor (index 1 when valid) is kept fixed.

        Returns x1_aligned [B, N, 3] with same content as x1 but permuted
        within each same-type group per sample.
        """
        B, N, _ = x1.shape
        x1_aligned = x1.clone()
        mask_bool = valid_mask.squeeze(-1) > 0.5          # [B, N]

        x0_cpu = x0.detach().cpu()
        x1_cpu = x1.detach().cpu()
        types_cpu = atom_types.detach().cpu()
        mask_cpu = mask_bool.detach().cpu()

        for b in range(B):
            mb = mask_cpu[b]
            tb = types_cpu[b]
            unique_types = tb[mb].unique()

            for atype in unique_types:
                if atype.item() == pad_idx:
                    continue
                idx = torch.nonzero((tb == atype) & mb, as_tuple=False).squeeze(-1)
                if idx.numel() <= 1:
                    continue

                # Keep absorber anchor fixed when present at index 1.
                # This preserves the physical center used by radial losses.
                if (tb.numel() > 1) and bool(mb[1].item()) and int(tb[1].item()) == int(atype.item()):
                    idx_free = idx[idx != 1]
                else:
                    idx_free = idx
                if idx_free.numel() <= 1:
                    continue

                p0 = x0_cpu[b, idx_free]                  # [k, 3]
                p1 = x1_cpu[b, idx_free]                  # [k, 3]
                cost = torch.cdist(p0, p1, p=2).pow(2).numpy()
                _, col = linear_sum_assignment(cost)
                idx_dev = idx_free.to(device=x1.device, dtype=torch.long)
                col_dev = torch.as_tensor(col, device=x1.device, dtype=torch.long)
                x1_aligned[b, idx_dev] = x1[b, idx_dev[col_dev]]

        return x1_aligned

    def _flow_loss(self, x1, atom_types, Z):
        B = x1.size(0)
        valid_mask = (~atom_types.eq(self.pad_idx)).float().unsqueeze(-1)

        t = torch.rand(B, device=x1.device) * (0.999 - self.sigma_min) + self.sigma_min
        t_expand = t.view(-1, 1, 1)

        x0 = torch.randn_like(x1)
        x0 = self._remove_mean(x0, valid_mask)

        # PR-Flow ablation knob:
        # - enabled: type-wise Hungarian rectification before flow supervision
        # - disabled: use the raw target order, leaving permutation ambiguity intact
        if self.pr_flow_enabled:
            x1_aligned = self._ot_permute(x0, x1, atom_types, valid_mask, self.pad_idx)
        else:
            x1_aligned = x1

        x_t = (1.0 - t_expand) * x0 + t_expand * x1_aligned
        x_t = self._remove_mean(x_t, valid_mask)

        v_pred = self.decoder(x_t, t, Z, atom_types)
        v_pred = self._remove_mean(v_pred, valid_mask)
        v_pred = torch.nan_to_num(v_pred, nan=0.0, posinf=0.0, neginf=0.0)
        v_pred = torch.clamp(v_pred, min=-50.0, max=50.0)

        v_target = x1_aligned - x0
        v_target = self._remove_mean(v_target, valid_mask)

        x1_pred = x_t + (1.0 - t_expand) * v_pred
        x1_pred = self._remove_mean(x1_pred, valid_mask)
        x1_pred = torch.nan_to_num(x1_pred, nan=0.0, posinf=0.0, neginf=0.0)
        x1_pred = self._clip_coord_norm(x1_pred, valid_mask, self.sample_max_coord_norm)

        return v_pred, v_target, t, x1_pred, x1_aligned

    # ------------------------------------------------------------------
    # Euler ODE sampling with optional classifier-free guidance
    # ------------------------------------------------------------------
    @torch.no_grad()
    def sample_structure(self, batch_data, steps=None):
        _, atom_types, valid_mask = self._extract_structure_tensors(batch_data)
        B, N = atom_types.shape
        _, Z = self._build_condition(batch_data)
        
        Z_uncond = None
        if self.cfg_scale > 1.0:
            Z_uncond = self._build_unconditional_latent(B, atom_types.device)

        x = torch.randn(B, N, 3, device=atom_types.device)
        x = self._remove_mean(x, valid_mask)

        n_steps = 20 if steps is None else int(steps)
        dt = 1.0 / n_steps

        for i in range(n_steps):
            t_val = i * dt + dt * 0.5  
            t = torch.full((B,), t_val, device=x.device)

            # Decoder predicts velocity field v_t directly.
            v_cond = self.decoder(x, t, Z, atom_types)
            if Z_uncond is not None:
                v_uncond = self.decoder(x, t, Z_uncond, atom_types)
                guide = self.cfg_scale
                if self.cfg_ramp:
                    # Stronger guidance at early noisy stages for global scaffold,
                    # then relax to protect local geometry near t -> 1.
                    guide = 1.0 + (self.cfg_scale - 1.0) * (1.0 - float(t_val))
                v_pred = v_uncond + guide * (v_cond - v_uncond)
            else:
                v_pred = v_cond

            v_pred = self._remove_mean(v_pred, valid_mask)
            v_pred = torch.nan_to_num(v_pred, nan=0.0, posinf=0.0, neginf=0.0)
            v_pred = torch.clamp(v_pred, min=-50.0, max=50.0)

            x = x + v_pred * dt
            if self.sample_noise_scale > 0.0 and (i + 1) < n_steps:
                # Stochastic exploration term (annealed): helps escape deterministic mode collapse.
                noise = torch.randn_like(x)
                noise = self._remove_mean(noise, valid_mask)
                noise_scale = self.sample_noise_scale * ((1.0 - float(t_val)) ** 0.5) * (dt ** 0.5)
                x = x + noise * noise_scale
            x = self._remove_mean(x, valid_mask)

        x = self._clip_coord_norm(x, valid_mask, self.sample_max_coord_norm)
        return x


    def forward(self, batch_data):
        spec_emb, Z = self._build_condition(batch_data)
        x1, atom_types, valid_mask = self._extract_structure_tensors(batch_data)

        v_pred, v_target, t, x1_pred, x1_aligned = self._flow_loss(x1, atom_types, Z)

        # All downstream coordinate losses must compare against x1_aligned
        # (the OT-permuted target), NOT the original x1.
        v_pred_f = v_pred.float()
        v_target_f = v_target.float()
        valid_mask_f = valid_mask.float()
        x1_f = x1_aligned.float()
        x1_pred_f = x1_pred.float()

        denom = valid_mask_f.sum() * 3.0
        denoise_loss = (((v_pred_f - v_target_f) ** 2) * valid_mask_f).sum() / denom.clamp_min(1.0)

        atom_valid = valid_mask_f.squeeze(-1)
        coord_den_per_item = (atom_valid.sum(dim=1) * 3.0).clamp_min(1.0)
        aux_weight = t.detach()
        aux_weight_sum = aux_weight.sum().clamp_min(1e-6)

        if self.x1_weight > 0.0:
            x1_loss_item = (((x1_pred_f - x1_f) ** 2) * valid_mask_f).sum(dim=(1, 2)) / coord_den_per_item
            x1_loss = x1_loss_item.mean()
            x1_loss_weighted = (x1_loss_item * aux_weight).sum() / aux_weight_sum
        else:
            x1_loss = denoise_loss.new_zeros(())
            x1_loss_weighted = x1_loss

        if self.radial_weight > 0.0:
            absorber_idx = self._get_absorber_index(atom_types)
            b_idx = torch.arange(x1_aligned.size(0), device=x1_aligned.device)
            pred_abs = x1_pred_f[b_idx, absorber_idx].unsqueeze(1)
            tgt_abs = x1_f[b_idx, absorber_idx].unsqueeze(1)
            pred_r = torch.norm(x1_pred_f - pred_abs, dim=-1)
            tgt_r = torch.norm(x1_f - tgt_abs, dim=-1)
            radial_den = atom_valid.sum(dim=1).clamp_min(1.0)
            radial_loss_item = (((pred_r - tgt_r) ** 2) * atom_valid).sum(dim=1) / radial_den
            radial_loss = radial_loss_item.mean()
            radial_loss_weighted = (radial_loss_item * aux_weight).sum() / aux_weight_sum
        else:
            radial_loss = denoise_loss.new_zeros(())
            radial_loss_weighted = radial_loss

        cycle_loss = denoise_loss.new_zeros(())

        total = (
            denoise_loss
            + self.x1_weight * x1_loss_weighted
            + self.radial_weight * radial_loss_weighted
        )

        return {
            "loss": total,
            "denoise_loss": denoise_loss.detach(),
            "x0_loss": x1_loss.detach(),
            "radial_loss": radial_loss.detach(),
            "cycle_loss": cycle_loss.detach(),
        }