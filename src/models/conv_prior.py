"""1D-CNN 先验（T5）：输入 [B,L,m] -> (log s_q, log s_r[m])。"""
import torch
import torch.nn as nn


class ConvPrior(nn.Module):
    def __init__(self, L=20, m=2, ch=16, hid=64):
        super().__init__()
        self.m = m
        self.conv = nn.Sequential(
            nn.Conv1d(m, ch, kernel_size=3, padding=1), nn.GELU(),
            nn.Conv1d(ch, ch, kernel_size=3, padding=1), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(ch, hid), nn.GELU(),
            nn.Linear(hid, 1 + m),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, hist):
        h = hist.transpose(1, 2)                     # [B,m,L]
        h = self.conv(h).mean(dim=-1)                # GAP
        out = self.head(h).clamp(-3.0, 3.0)
        return out[:, 0], out[:, 1:]
