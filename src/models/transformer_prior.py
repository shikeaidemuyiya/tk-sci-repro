"""轻量 Transformer 先验（2 层、d=64、4 头，~? 参数）。输入 [B,L,m] -> (log s_q, log s_r)。"""
import torch
import torch.nn as nn


class TransformerPrior(nn.Module):
    def __init__(self, L=20, m=2, d=64, heads=4, layers=2, dropout=0.0):
        super().__init__()
        self.proj = nn.Linear(m, d)
        self.pos = nn.Parameter(torch.zeros(1, L, d))
        enc = nn.TransformerEncoderLayer(d_model=d, nhead=heads, dim_feedforward=2 * d,
                                         dropout=dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, 2))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, hist):
        h = self.proj(hist) + self.pos[:, :hist.shape[1]]
        h = self.enc(h).mean(dim=1)
        out = self.head(h).clamp(-3.0, 3.0)
        return out[:, 0], out[:, 1]
