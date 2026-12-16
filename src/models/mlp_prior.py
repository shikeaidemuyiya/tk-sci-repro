"""轻量先验网络：MLP 族（标量 R / 逐维 R / 相关 R）。"""
import numpy as np
import torch
import torch.nn as nn


class MLPPrior(nn.Module):
    """输入 hist [B,L,m]（归一化新息历史），输出 (log s_q, log s_r) ∈ [-3,3]。"""

    def __init__(self, L=20, m=2, hid=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(L * m, hid), nn.GELU(),
            nn.Linear(hid, hid), nn.GELU(),
            nn.Linear(hid, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, hist):
        out = self.net(hist.reshape(hist.shape[0], -1)).clamp(-3.0, 3.0)
        return out[:, 0], out[:, 1]


class MLPPriorDim(nn.Module):
    """逐维 R 尺度版：输出 log s_q(标量), log s_r[0..m-1]。"""

    def __init__(self, L=20, m=2, hid=64):
        super().__init__()
        self.m = m
        self.net = nn.Sequential(
            nn.Linear(L * m, hid), nn.GELU(),
            nn.Linear(hid, hid), nn.GELU(),
            nn.Linear(hid, 1 + m),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, hist):
        out = self.net(hist.reshape(hist.shape[0], -1)).clamp(-3.0, 3.0)
        return out[:, 0], out[:, 1:]


class MLPPriorCorr(nn.Module):
    """相关 R 版（A-E4）：输出 log s_q(标量), log s_r[0..m-1], rho（|rho|<=0.95）。"""

    def __init__(self, L=20, m=2, hid=64):
        super().__init__()
        self.m = m
        self.net = nn.Sequential(
            nn.Linear(L * m, hid), nn.GELU(),
            nn.Linear(hid, hid), nn.GELU(),
            nn.Linear(hid, 1 + m + 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, hist):
        out = self.net(hist.reshape(hist.shape[0], -1)).clamp(-3.0, 3.0)
        lq = out[:, 0]
        lr = out[:, 1:1 + self.m]
        a = out[:, 1 + self.m]
        rho = 0.95 * torch.tanh(a)
        return lq, lr, rho


class NetWrap:
    """numpy 侧调用封装：hist [L,m] -> (log_sq: float, log_sr: np.ndarray[M], rho|None)。"""

    def __init__(self, net, m=2):
        self.net = net
        self.net.eval()
        self.m = m

    @torch.no_grad()
    def __call__(self, hist_np):
        t = torch.tensor(np_as_tensor(hist_np), dtype=torch.float64)[None]
        out = self.net(t)
        lq, lr = out[0], out[1]
        rho = None
        if len(out) == 3:
            rho = float(out[2][0])
        lq = float(lq[0])
        lr0 = lr[0]
        if lr0.dim() == 0:
            return lq, np.full(self.m, float(lr0)), rho
        return lq, lr0.detach().cpu().numpy().astype(float), rho


def np_as_tensor(a):
    return a.detach().cpu().numpy() if hasattr(a, "detach") else a
