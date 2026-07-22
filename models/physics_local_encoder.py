import math
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from ase.data import atomic_numbers as ASE_ATOMIC_NUMBERS
except Exception:  
    ASE_ATOMIC_NUMBERS = {}


MAX_ATOMIC_NUMBER = 100

_ELEMENTS = [
    "",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
]
_FALLBACK_SYMBOL_TO_Z: Dict[str, int] = {s: i for i, s in enumerate(_ELEMENTS) if s}


def _symbol_to_atomic_number(symbol: str) -> int:
    if not symbol:
        return 0
    sym = str(symbol).strip()
    if not sym:
        return 0
    if sym in ASE_ATOMIC_NUMBERS:
        return int(ASE_ATOMIC_NUMBERS[sym])
    sym_norm = sym[0].upper() + sym[1:].lower() if len(sym) > 1 else sym.upper()
    return int(_FALLBACK_SYMBOL_TO_Z.get(sym_norm, 0))


def _period_of_z(z: int) -> int:
    if z <= 0:
        return 0
    if z <= 2:
        return 1
    if z <= 10:
        return 2
    if z <= 18:
        return 3
    if z <= 36:
        return 4
    if z <= 54:
        return 5
    if z <= 86:
        return 6
    return 7


def _valence_config(z: int) -> Tuple[int, int, int, int]:
    # Simplified valence lookup used by the local physics branch.
    if z <= 0 or z > MAX_ATOMIC_NUMBER:
        return (0, 0, 0, 0)
    configs = {
        1: (1, 0, 0, 0),
        2: (2, 0, 0, 0),
        3: (1, 0, 0, 0),
        4: (2, 0, 0, 0),
        5: (2, 1, 0, 0),
        6: (2, 2, 0, 0),
        7: (2, 3, 0, 0),
        8: (2, 4, 0, 0),
        9: (2, 5, 0, 0),
        10: (2, 6, 0, 0),
        11: (1, 0, 0, 0),
        12: (2, 0, 0, 0),
        13: (2, 1, 0, 0),
        14: (2, 2, 0, 0),
        15: (2, 3, 0, 0),
        16: (2, 4, 0, 0),
        17: (2, 5, 0, 0),
        18: (2, 6, 0, 0),
        19: (1, 0, 0, 0),
        20: (2, 0, 0, 0),
        21: (2, 0, 1, 0),
        22: (2, 0, 2, 0),
        23: (2, 0, 3, 0),
        24: (1, 0, 5, 0),
        25: (2, 0, 5, 0),
        26: (2, 0, 6, 0),
        27: (2, 0, 7, 0),
        28: (2, 0, 8, 0),
        29: (1, 0, 10, 0),
        30: (2, 0, 10, 0),
        31: (2, 1, 10, 0),
        32: (2, 2, 10, 0),
        33: (2, 3, 10, 0),
        34: (2, 4, 10, 0),
        35: (2, 5, 10, 0),
        36: (2, 6, 10, 0),
    }
    if z in configs:
        return configs[z]
    if z <= 54:
        offset = z - 36
        if offset <= 2:
            return (offset, 0, 0, 0)
        if offset <= 12:
            return (2, 0, offset - 2, 0)
        return (2, offset - 12, 10, 0)
    return (2, 6, 10, min(14, max(0, z - 56)))


class _GatedMessageLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float):
        super().__init__()
        self.msg_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Sigmoid(),
        )
        self.update_net = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.dropout = nn.Dropout(dropout)

    @staticmethod
    def _batch_gather(h: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        bsz = h.size(0)
        b_idx = torch.arange(bsz, device=h.device).view(bsz, 1, 1)
        return h[b_idx, idx]

    def forward(
        self,
        h: torch.Tensor,            # [B, N, H]
        e: torch.Tensor,            # [B, N, K, H]
        nbr_idx: torch.Tensor,      # [B, N, K]
        nbr_valid: torch.Tensor,    # [B, N, K]
        atom_valid: torch.Tensor,   # [B, N]
    ) -> torch.Tensor:
        h_nei = self._batch_gather(h, nbr_idx)  # [B, N, K, H]
        msg_in = torch.cat([h_nei, e], dim=-1)
        msg = self.msg_net(msg_in)
        gate = self.gate_net(msg_in)
        gated = msg * gate * nbr_valid.unsqueeze(-1).to(msg.dtype)

        denom = nbr_valid.sum(dim=2, keepdim=True).clamp_min(1).to(msg.dtype)
        agg = gated.sum(dim=2) / denom
        upd = self.update_net(torch.cat([h, agg], dim=-1))
        out = self.norm(h + self.dropout(upd))
        return out * atom_valid.unsqueeze(-1).to(out.dtype)


class PhysicsLocalEncoder(nn.Module):
    """Local structure encoder with hand-crafted atomic and radial features."""

    NODE_FEAT_DIM = 146

    def __init__(
        self,
        structure_encoder,
        out_dim: int,
        hidden_dim: int = 256,
        num_layers: int = 4,
        cutoff: float = 8.0,
        max_neighbors: int = 12,
        max_local_atoms: int = 96,
        num_rbf: int = 64,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.out_dim = int(out_dim)
        self.hidden_dim = int(hidden_dim)
        self.num_layers = int(num_layers)
        self.cutoff = float(cutoff)
        self.max_neighbors = int(max_neighbors)
        self.max_local_atoms = int(max_local_atoms)
        self.num_rbf = int(num_rbf)

        self.register_buffer(
            "token_to_atomic_number",
            self._build_token_lookup(structure_encoder),
            persistent=False,
        )
        period_lut, vs_lut, vp_lut, vd_lut, vf_lut = self._build_atomic_luts()
        self.register_buffer("period_lut", period_lut, persistent=False)
        self.register_buffer("valence_s_lut", vs_lut, persistent=False)
        self.register_buffer("valence_p_lut", vp_lut, persistent=False)
        self.register_buffer("valence_d_lut", vd_lut, persistent=False)
        self.register_buffer("valence_f_lut", vf_lut, persistent=False)

        centers = torch.linspace(0.0, self.cutoff, self.num_rbf)
        gamma = 1.0
        if self.num_rbf > 1:
            delta = float(centers[1] - centers[0])
            gamma = 1.0 / max((0.5 * delta) ** 2, 1e-8)
        self.register_buffer("rbf_centers", centers, persistent=False)
        self.register_buffer("rbf_gamma", torch.tensor(gamma), persistent=False)

        self.node_embed = nn.Sequential(
            nn.Linear(self.NODE_FEAT_DIM, self.hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(self.hidden_dim),
        )
        self.edge_embed = nn.Sequential(
            nn.Linear(self.num_rbf, self.hidden_dim),
            nn.SiLU(),
        )
        self.layers = nn.ModuleList(
            [_GatedMessageLayer(self.hidden_dim, dropout=dropout) for _ in range(self.num_layers)]
        )
        factorial_weights = [1.0 / math.factorial(i) for i in range(self.num_layers + 1)]
        self.register_buffer(
            "factorial_weights",
            torch.tensor(factorial_weights, dtype=torch.float32),
            persistent=False,
        )
        self.out_proj = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, self.out_dim),
            nn.LayerNorm(self.out_dim),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    @staticmethod
    def _build_token_lookup(structure_encoder) -> torch.Tensor:
        dictionary = getattr(getattr(structure_encoder, "task", None), "dictionary", None)
        if dictionary is None:
            return torch.zeros(1, dtype=torch.long)
        symbols = getattr(dictionary, "symbols", None)
        if symbols is None:
            symbols = [str(dictionary[i]) for i in range(len(dictionary))]
        lut = torch.zeros(len(symbols), dtype=torch.long)
        for idx, sym in enumerate(symbols):
            lut[idx] = _symbol_to_atomic_number(str(sym))
        return lut

    @staticmethod
    def _build_atomic_luts():
        period = torch.zeros(MAX_ATOMIC_NUMBER + 1, dtype=torch.long)
        vs = torch.zeros(MAX_ATOMIC_NUMBER + 1, dtype=torch.long)
        vp = torch.zeros(MAX_ATOMIC_NUMBER + 1, dtype=torch.long)
        vd = torch.zeros(MAX_ATOMIC_NUMBER + 1, dtype=torch.long)
        vf = torch.zeros(MAX_ATOMIC_NUMBER + 1, dtype=torch.long)
        for z in range(MAX_ATOMIC_NUMBER + 1):
            period[z] = _period_of_z(z)
            s, p, d, f = _valence_config(z)
            vs[z] = max(0, min(2, s))
            vp[z] = max(0, min(6, p))
            vd[z] = max(0, min(10, d))
            vf[z] = max(0, min(14, f))
        return period, vs, vp, vd, vf

    @staticmethod
    def _pick_absorber_index(atom_valid: torch.Tensor) -> torch.Tensor:
        # Uni-Mol token layout is [CLS, absorber, neighbors...].
        fallback = atom_valid.float().argmax(dim=1)
        if atom_valid.size(1) <= 1:
            return fallback
        idx1 = torch.full_like(fallback, 1)
        use_idx1 = atom_valid[:, 1]
        return torch.where(use_idx1, idx1, fallback)

    def _node_features(self, z: torch.Tensor, absorber_idx: torch.Tensor) -> torch.Tensor:
        # z: [B, N] atomic numbers.
        bsz, n_atoms = z.shape
        z_clamped = z.clamp(0, MAX_ATOMIC_NUMBER)
        atom_valid = z_clamped > 0

        z_oh = F.one_hot(z_clamped, num_classes=MAX_ATOMIC_NUMBER + 1).float()

        period = self.period_lut[z_clamped]
        period_idx = (period.clamp_min(1) - 1).clamp_max(6)
        period_oh = F.one_hot(period_idx, num_classes=7).float()
        period_oh = period_oh * atom_valid.unsqueeze(-1).float()

        vs = self.valence_s_lut[z_clamped]
        vp = self.valence_p_lut[z_clamped]
        vd = self.valence_d_lut[z_clamped]
        vf = self.valence_f_lut[z_clamped]
        vs_oh = F.one_hot(vs, num_classes=3).float() * atom_valid.unsqueeze(-1).float()
        vp_oh = F.one_hot(vp, num_classes=7).float() * atom_valid.unsqueeze(-1).float()
        vd_oh = F.one_hot(vd, num_classes=11).float() * atom_valid.unsqueeze(-1).float()
        vf_oh = F.one_hot(vf, num_classes=15).float() * atom_valid.unsqueeze(-1).float()

        z_norm = (z_clamped.float() / float(MAX_ATOMIC_NUMBER)).unsqueeze(-1)
        z_norm = z_norm * atom_valid.unsqueeze(-1).float()

        absorber_flag = torch.zeros(bsz, n_atoms, 1, device=z.device, dtype=torch.float32)
        b_idx = torch.arange(bsz, device=z.device)
        absorber_flag[b_idx, absorber_idx, 0] = 1.0
        absorber_flag = absorber_flag * atom_valid.unsqueeze(-1).float()

        feat = torch.cat(
            [z_oh, period_oh, vs_oh, vp_oh, vd_oh, vf_oh, z_norm, absorber_flag],
            dim=-1,
        )
        return feat * atom_valid.unsqueeze(-1).float()

    def _build_neighborhood(self, dist: torch.Tensor, atom_valid: torch.Tensor):
        bsz, n_atoms, _ = dist.shape
        k = min(max(1, self.max_neighbors), n_atoms)
        eye = torch.eye(n_atoms, device=dist.device, dtype=torch.bool).unsqueeze(0)
        pair_valid = atom_valid.unsqueeze(1) & atom_valid.unsqueeze(2) & (~eye)
        edge_valid = pair_valid & (dist > 1e-6) & (dist < self.cutoff)

        inf = torch.full_like(dist, float("inf"))
        masked_dist = torch.where(edge_valid, dist, inf)
        knn_dist, knn_idx = torch.topk(masked_dist, k=k, dim=-1, largest=False, sorted=False)
        knn_valid = torch.isfinite(knn_dist) & atom_valid.unsqueeze(-1)
        knn_dist = torch.where(knn_valid, knn_dist, torch.zeros_like(knn_dist))
        return knn_idx, knn_dist, knn_valid

    def _select_local_subgraph(
        self,
        z: torch.Tensor,
        atom_valid: torch.Tensor,
        dist: torch.Tensor,
        absorber_idx: torch.Tensor,
    ):
        bsz, n_atoms = z.shape
        m = min(max(1, self.max_local_atoms), n_atoms)
        if m >= n_atoms:
            return z, atom_valid, dist, absorber_idx

        b_idx = torch.arange(bsz, device=z.device)
        dist_to_abs = dist[b_idx, absorber_idx, :]  # [B, N]
        inf = torch.full_like(dist_to_abs, float("inf"))
        rank_dist = torch.where(atom_valid, dist_to_abs, inf)
        local_idx = torch.topk(rank_dist, k=m, dim=1, largest=False, sorted=False).indices

        z_sub = z[b_idx.unsqueeze(-1), local_idx]
        atom_valid_sub = atom_valid[b_idx.unsqueeze(-1), local_idx]

        row_gather = local_idx.unsqueeze(-1).expand(-1, -1, n_atoms)
        dist_rows = torch.gather(dist, dim=1, index=row_gather)
        col_gather = local_idx.unsqueeze(1).expand(-1, m, -1)
        dist_sub = torch.gather(dist_rows, dim=2, index=col_gather)

        rank_sub = rank_dist[b_idx.unsqueeze(-1), local_idx]
        absorber_sub_idx = torch.argmin(rank_sub, dim=1)
        return z_sub, atom_valid_sub, dist_sub, absorber_sub_idx

    def _edge_features(self, edge_dist: torch.Tensor) -> torch.Tensor:
        d = edge_dist.unsqueeze(-1)  # [B, N, K, 1]
        centers = self.rbf_centers.view(1, 1, 1, -1)
        rbf = torch.exp(-self.rbf_gamma * (d - centers) ** 2)
        cutoff = 0.5 * (torch.cos(math.pi * d / self.cutoff) + 1.0)
        cutoff = torch.where(d < self.cutoff, cutoff, torch.zeros_like(cutoff))
        return rbf * cutoff

    def forward(self, batch_data) -> torch.Tensor:
        net_input = batch_data["net_input"]
        src_tokens = net_input["src_tokens"].long()
        lut = self.token_to_atomic_number.to(src_tokens.device)
        token_ids = src_tokens.clamp(0, lut.numel() - 1)
        z = lut[token_ids]
        atom_valid = z > 0

        src_distance = net_input.get("src_distance", None)
        if src_distance is None:
            src_coord = net_input["src_coord"].float()
            dist = torch.cdist(src_coord, src_coord, p=2)
        else:
            dist = src_distance.float()

        absorber_idx = self._pick_absorber_index(atom_valid)
        z, atom_valid, dist, absorber_idx = self._select_local_subgraph(
            z, atom_valid, dist, absorber_idx
        )

        node_feat = self._node_features(z, absorber_idx).to(dist.dtype)
        nbr_idx, nbr_dist, nbr_valid = self._build_neighborhood(dist, atom_valid)
        edge_feat = self._edge_features(nbr_dist).to(node_feat.dtype)

        h = self.node_embed(node_feat) * atom_valid.unsqueeze(-1).to(node_feat.dtype)
        e = self.edge_embed(edge_feat) * nbr_valid.unsqueeze(-1).to(node_feat.dtype)

        site_vec = h * self.factorial_weights[0].to(h.dtype)
        for layer_idx, layer in enumerate(self.layers):
            h = layer(h, e, nbr_idx, nbr_valid, atom_valid)
            site_vec = site_vec + h * self.factorial_weights[layer_idx + 1].to(h.dtype)

        b_idx = torch.arange(h.size(0), device=h.device)
        absorber_vec = site_vec[b_idx, absorber_idx]
        out = self.out_proj(absorber_vec)

        has_atom = atom_valid.any(dim=1, keepdim=True).to(out.dtype)
        return out * has_atom
