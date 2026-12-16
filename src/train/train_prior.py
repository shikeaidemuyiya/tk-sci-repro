"""闭环可微训练：truncated BPTT 穿过滤波递推（Q 滞后、白化用上一拍 S）。"""
import time
import torch
import numpy as np
from src.config import F, H, Q0, R0, P0, X0, NX, M, L_HIST


def rollout_loss_batch(net, Z, X, lam=(1.0, 0.0, 1.0), L=L_HIST):
    """Z [B,T,m]、X [B,T,nx] (torch.float64)，返回 (loss, nll, mse)。"""
    L1, L2, L3 = lam
    B, T, _ = Z.shape
    nx, m = NX, M
    F_t = torch.tensor(F, dtype=torch.float64)
    H_t = torch.tensor(H, dtype=torch.float64)
    Q0_t = torch.tensor(Q0, dtype=torch.float64)
    R0_t = torch.tensor(R0, dtype=torch.float64)
    eye_nx = torch.eye(nx, dtype=torch.float64)
    eye_m = torch.eye(m, dtype=torch.float64)

    x = torch.zeros(B, nx, dtype=torch.float64) + torch.tensor(X0, dtype=torch.float64)
    P = torch.tensor(P0, dtype=torch.float64)[None].repeat(B, 1, 1)

    lq_prev = torch.zeros(B, dtype=torch.float64)
    lr_prev = torch.zeros(B, m, dtype=torch.float64)
    hist = torch.zeros(B, L, m, dtype=torch.float64)

    nlls, nees_dev, mses = [], [], []
    for k in range(T):
        Q = torch.exp(lq_prev)[:, None, None] * Q0_t
        x_pred = x @ F_t.T                                   # [B,nx]
        P_pred = F_t @ P @ F_t.T + Q
        P_pred = 0.5 * (P_pred + P_pred.transpose(1, 2))
        nu = Z[:, k, :] - x_pred @ H_t.T                     # [B,m]

        # 输入归一：用固定 R0 尺度（不能用含 R̂ 的 S，否则绝对尺度不可辨识）
        L_r0 = torch.linalg.cholesky(R0_t + 1e-12 * eye_m)
        ew = torch.linalg.solve_triangular(L_r0, nu.unsqueeze(-1), upper=False).squeeze(-1)

        # 网络输入 = 过去 L 步归一化新息（不含当前 ew，因果）
        out_net = net(hist)
        if len(out_net) == 2:
            lq, lr = out_net
            rho = None
        else:
            lq, lr, rho = out_net
        if lr.dim() == 1:                                # 标量版网络 -> 逐维展开
            lr = lr.unsqueeze(-1).expand(B, m)
        lq_prev, lr_prev, rho_prev = lq, lr, rho

        if rho_prev is None:
            R = torch.diag_embed(torch.exp(lr_prev) * torch.diagonal(R0_t))   # 逐维 R
        else:
            # 相关 R：R = D sqrt(R0) C(rho) sqrt(R0) D, D=diag(exp(lr/2)) (m=2)
            D = torch.exp(0.5 * lr_prev)
            r0d = torch.diagonal(R0_t)
            r00 = D[:, 0] ** 2 * r0d[0]
            r11 = D[:, 1] ** 2 * r0d[1]
            r01 = D[:, 0] * D[:, 1] * torch.sqrt(r0d[0] * r0d[1]) * rho_prev
            R = torch.stack([torch.stack([r00, r01], -1),
                             torch.stack([r01, r11], -1)], -2)
        S = H_t @ P_pred @ H_t.T + R
        S = 0.5 * (S + S.transpose(1, 2)) + 1e-9 * eye_m
        Ls = torch.linalg.cholesky(S)
        PHt = P_pred @ H_t.T                                  # [B,nx,m]
        K = torch.cholesky_solve(PHt.transpose(1, 2), Ls).transpose(1, 2)  # [B,nx,m]
        x = x_pred + (K @ nu.unsqueeze(-1)).squeeze(-1)       # [B,nx]
        IKH = eye_nx - K @ H_t
        P = IKH @ P_pred @ IKH.transpose(1, 2) + K @ R @ K.transpose(1, 2)
        P = 0.5 * (P + P.transpose(1, 2)) + 1e-9 * eye_nx

        # ---- 损失 ----
        logdet = 2.0 * torch.log(torch.diagonal(Ls, dim1=-2, dim2=-1)).sum(-1)  # [B]
        v = torch.cholesky_solve(nu.unsqueeze(-1), Ls).squeeze(-1)             # S^{-1} nu
        nll = 0.5 * (logdet + (nu * v).sum(-1))                                # [B]
        err = x - X[:, k, :]                                                   # [B,nx]
        Lp = torch.linalg.cholesky(P)
        y = torch.cholesky_solve(err.unsqueeze(-1), Lp).squeeze(-1)            # P^{-1} err
        nees = (err * y).sum(-1) / nx                                          # [B]
        nlls.append(nll.mean())
        nees_dev.append((nees - 1.0).abs().mean())
        mses.append((err ** 2).mean())

        # 更新历史（因果：本拍 ew 只给后续）
        hist = torch.cat([hist[:, 1:, :], ew.detach().unsqueeze(1)], dim=1)

    L1v = torch.stack(nlls).mean()
    L2v = torch.stack(nees_dev).mean()
    L3v = torch.stack(mses).mean()
    total = L1 * L1v + L2 * L2v + L3 * L3v
    return total, float(L1v.detach()), float(L3v.detach())


def train_prior(net, Z, X, epochs=120, lr=1e-3, wd=1e-4, seed=0, log_every=20):
    return train_prior_with_val(net, Z, X, None, None, epochs=epochs, lr=lr, wd=wd,
                                seed=seed, log_every=log_every, select_best=False)


def train_prior_with_val(net, Z, X, Zv, Xv, epochs=120, lr=1e-3, wd=1e-4, seed=0,
                         log_every=20, eval_every=10, select_best=True):
    """带正则化与验证集 best-checkpoint 的训练（P0-2：防过拟合的 T8 重训用）。"""
    import copy
    torch.manual_seed(seed)
    np.random.seed(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    Zt = torch.tensor(Z, dtype=torch.float64)
    Xt = torch.tensor(X, dtype=torch.float64)
    has_val = Zv is not None and Xv is not None
    Zv_t = torch.tensor(Zv, dtype=torch.float64) if has_val else None
    Xv_t = torch.tensor(Xv, dtype=torch.float64) if has_val else None
    history = []
    best = {"loss": float("inf"), "ep": -1, "state": None}
    t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        opt.zero_grad()
        loss, nll, mse = rollout_loss_batch(net, Zt, Xt)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        history.append((ep, float(loss.detach()), nll, mse))
        if has_val and select_best and (ep % eval_every == 0 or ep == epochs):
            net.eval()
            with torch.no_grad():
                vloss = float(rollout_loss_batch(net, Zv_t, Xv_t)[0])
            if vloss < best["loss"]:
                best = {"loss": vloss, "ep": ep, "state": copy.deepcopy(net.state_dict())}
            if ep % log_every == 0:
                print(f"[train] ep {ep:3d} loss={float(loss.detach()):.4f} nll={nll:.4f} "
                      f"mse={mse:.4f} val={vloss:.4f}")
        elif ep % log_every == 0 or ep == 1:
            print(f"[train] ep {ep:3d} loss={float(loss.detach()):.4f} nll={nll:.4f} mse={mse:.4f}")
    if best["state"] is not None:
        net.load_state_dict(best["state"])
        print(f"[train] restored best checkpoint ep={best['ep']} val={best['loss']:.4f}")
    return net, history, time.time() - t0
