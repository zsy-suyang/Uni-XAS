import torch
import torch.nn as nn
import numpy as np
from unicore.modules import LayerNorm, init_bert_params
from unicore import utils

@torch.jit.script
def gaussian(x, mean, std):
    pi = 3.14159
    a = (2*pi) ** 0.5
    return torch.exp(-0.5 * (((x - mean) / std) ** 2)) / (a * std)

class NonLinearHead(nn.Module):
    def __init__(
        self,
        input_dim,
        out_dim,
        activation_fn,
        hidden=None,
    ):
        super().__init__()
        hidden = input_dim if not hidden else hidden
        self.linear1 = nn.Linear(input_dim, hidden)
        self.linear2 = nn.Linear(hidden, out_dim)
        self.activation_fn = utils.get_activation_fn(activation_fn)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation_fn(x)
        x = self.linear2(x)
        return x


class GaussianLayer(nn.Module):
    def __init__(self, K=128, edge_types=1024):
        super().__init__()
        self.K = K
        self.means = nn.Embedding(1, K)
        self.stds = nn.Embedding(1, K)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)
        nn.init.uniform_(self.means.weight, 0, 3)
        nn.init.uniform_(self.stds.weight, 0, 3)
        nn.init.constant_(self.bias.weight, 0)
        nn.init.constant_(self.mul.weight, 1)

    def forward(self, x, edge_type):  # x: (atoms, hidden),  edge_type: atoms, atoms
        mul = self.mul(edge_type).type_as(x)
        bias = self.bias(edge_type).type_as(x)
        x = mul * x.unsqueeze(-1) + bias
        x = x.expand(-1, -1, -1, self.K)
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        return gaussian(x.float(), mean, std).type_as(self.means.weight)

class GlobalGaussianLayer(nn.Module):
    def __init__(self, K=128, edge_types=1024):
        super().__init__()
        self.K = K
        self.means = nn.Embedding(1, K)
        self.stds = nn.Embedding(1, K)
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)
        nn.init.uniform_(self.means.weight, 0, 3)
        nn.init.uniform_(self.stds.weight, 0, 3)
        nn.init.constant_(self.bias.weight, 0)
        nn.init.constant_(self.mul.weight, 1)

    def forward(self, x, edge_type):  # x: (atoms, hidden),  edge_type: atoms, atoms
        mul = self.mul(edge_type).type_as(x)
        bias = self.bias(edge_type).type_as(x)
        x = mul * x + bias     # (bsz, n, n, 16)
        # x = x.repeat(1, 1, 1, int(self.K/x.shape[-1]))
        # replication_rules = [18, 14, 12, 12, 12, 12, 8, 8, 8, 8, 3, 3, 3, 3, 2, 2]
        # replication_rules = [66, 8, 8, 8, 8, 4, 4, 4, 4, 2, 2, 2, 2, 2, 2, 2]
        # replication_rules = [30, 17, 17, 17, 17, 4, 4, 4, 4, 2, 2, 2, 2, 2, 2, 2]
        # replication_rules = [80, 32, 10, 6]
        replication_rules = [128, 0, 0, 0]
        # replication_rules = [88, 40, 0, 0]
        x = torch.repeat_interleave(x, torch.tensor(replication_rules).to(x.device), dim=-1)  # (bsz, n, n, 128)
        mean = self.means.weight.float().view(-1)
        std = self.stds.weight.float().view(-1).abs() + 1e-5
        return gaussian(x.float(), mean, std).type_as(self.means.weight)

class NumericalEmbed(nn.Module):
    def __init__(self, K=128, edge_types=1024, activation_fn='gelu'):
        super().__init__()
        self.K = K 
        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)
        self.w_edge = nn.Embedding(edge_types, K)

        self.proj = NonLinearHead(1, K, activation_fn, hidden=2*K)
        self.ln = LayerNorm(K)

        nn.init.constant_(self.bias.weight, 0)
        nn.init.constant_(self.mul.weight, 1)
        nn.init.kaiming_normal_(self.w_edge.weight)


    def forward(self, x, edge_type):    # edge_type, atoms
        x = x[:,:,:,0].squeeze(-1)
        mul = self.mul(edge_type).type_as(x)
        bias = self.bias(edge_type).type_as(x)
        w_edge = self.w_edge(edge_type).type_as(x)
        edge_emb = w_edge * torch.sigmoid(mul * x.unsqueeze(-1) + bias)
        
        edge_proj = x.unsqueeze(-1).type_as(self.mul.weight)
        edge_proj = self.proj(edge_proj)
        edge_proj = self.ln(edge_proj)

        h = edge_proj + edge_emb
        h = h.type_as(self.mul.weight)
        return h
    

class KAN_linear(nn.Module):
    def __init__(self, inputdim, outdim, gridsize, addbias=True):
        super(KAN_linear, self).__init__()
        self.gridsize = gridsize
        self.addbias = addbias
        self.inputdim = inputdim
        self.outdim = outdim
        self.fouriercoeffs = nn.Parameter(
            torch.randn(2, outdim, inputdim, gridsize) / (np.sqrt(inputdim) * np.sqrt(self.gridsize))
        )
        if self.addbias:
            self.bias = nn.Parameter(torch.zeros(1, outdim))

    def forward(self, x):
        xshp = x.shape
        outshape = xshp[0:-1] + (self.outdim,)
        x = x.view(-1, self.inputdim)  # (B, in)

        # k: (1, 1, 1, gridsize)
        k = torch.arange(1, self.gridsize + 1, device=x.device).view(1, 1, 1, self.gridsize)
        xrshp = x.view(x.shape[0], 1, self.inputdim, 1)  # (B, 1, in, 1)

        c = torch.cos(k * xrshp)  # (B, 1, in, gridsize)
        s = torch.sin(k * xrshp)  # (B, 1, in, gridsize)

        trig = torch.cat([c, s], dim=1).permute(1, 0, 2, 3)
        y = torch.einsum("dbik,doik->bo", trig, self.fouriercoeffs)

        if self.addbias:
            y = y + self.bias  # (B, outdim)

        y = y.view(outshape)
        return y

class GKLayer(nn.Module):
    def __init__(self, K=128, edge_types=1024, grid_feat=16, mode="kan", kan_addbias=True):
        super().__init__()
        self.K = K
        self.mode = mode
        self.grid_feat = grid_feat
        self.kan_addbias = kan_addbias

        self.mul = nn.Embedding(edge_types, 1)
        self.bias = nn.Embedding(edge_types, 1)
        nn.init.constant_(self.bias.weight, 0)
        nn.init.constant_(self.mul.weight, 1)

        if self.mode == "gaussian":
            self.means = nn.Embedding(1, K)
            self.stds = nn.Embedding(1, K)
            nn.init.uniform_(self.means.weight, 0, 3)
            nn.init.uniform_(self.stds.weight, 0, 3)
        elif self.mode == "kan":
            self.kan_layer = None
            self._kan_in_dim = None
        else:
            raise ValueError(f"Unknown mode: {self.mode}")

    def _ensure_4d(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(0)  # (1, N, N)
        if x.dim() == 3:
            x = x.unsqueeze(-1)  # (B, N, N, 1)
        return x

    def forward(self, x, edge_type):
        """
        输入:
            x: 形如 (B, N, N) 或 (N, N) 的距离矩阵
            edge_type: 形如 (B, N, N) 或 (N, N) 的边类型(整型)
        输出:
            (B, N, N, K)
        """
        x = self._ensure_4d(x)                  # (B, N, N, 1) 或 (B, N, N, H)
        if edge_type.dim() == 2:
            edge_type = edge_type.unsqueeze(0)  # (1, N, N)

        mul = self.mul(edge_type).type_as(x)    # (B, N, N, 1)
        bias = self.bias(edge_type).type_as(x)  # (B, N, N, 1)
        x = mul * x + bias                      # (B, N, N, H)

        if self.mode == "gaussian":
            xk = x.expand(-1, -1, -1, self.K)  # (B, N, N, K)
            mean = self.means.weight.float().view(-1)           # (K,)
            std  = self.stds.weight.float().view(-1).abs() + 1e-5
            out = gaussian(xk.float(), mean, std).to(x.dtype)   # 保持与输入 dtype 一致
            return out

        H = x.size(-1)
        if self.kan_layer is None:
            self._kan_in_dim = H
            self.kan_layer = KAN_linear(self._kan_in_dim, self.K, self.grid_feat, addbias=self.kan_addbias).to(x.device)
            
        out = self.kan_layer(x)         # (B, N, N, K)
        out = out.to(x.dtype)           
        return out


        
