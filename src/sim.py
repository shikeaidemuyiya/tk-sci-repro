"""单条轨迹的滤波仿真（统一给 5 条线用；lr 支持逐维向量）。"""
import numpy as np
from collections import deque
from src.config import F, H, Q0, R0, P0, X0, NX, M, L_HIST, W, ETA
from src.gate.conformal import correct_gain

_R0_DIAG = np.diag(R0)


def _as_vec(v, default):
    """把标量或长度 M 的序列统一成 np.ndarray[M]。"""
    if v is None:
        return np.full(M, float(default))
    a = np.asarray(v, float)
    if a.ndim == 0:
        return np.full(M, float(a))
    return np.broadcast_to(a, (M,)).copy()


def simulate(z, x_true, net=None, gate=None, fixed_log_scale=None,
             fixed_log_q=None, fixed_log_r=None,
             bootstrap_gate_only=False, c0=float(M), eta=ETA,
             record_blocks=False, gate_init_mult=None):
    T = z.shape[0]
    x = X0.copy()
    P = P0.copy()
    if fixed_log_q is not None or fixed_log_r is not None:
        lq_prev = 0.0 if fixed_log_q is None else float(fixed_log_q)
        lr_prev = _as_vec(fixed_log_r, 0.0)
    elif fixed_log_scale is not None:
        lq_prev = float(fixed_log_scale)
        lr_prev = np.full(M, float(fixed_log_scale))
    else:
        lq_prev = 0.0
        lr_prev = np.zeros(M)

    hist = deque([np.zeros(M) for _ in range(L_HIST)], maxlen=L_HIST)
    source, mult = "network", 1.0
    if bootstrap_gate_only:
        source = "bypass"
    if gate is not None:
        gate.reset()
        if getattr(gate, "gate_only", False):     # 无网络档：直接以标称尺度起步
            init_s = float(gate.s_init) if gate_init_mult is None else float(gate_init_mult)
            source, mult = "bypass", init_s

    xhat = np.empty((T, NX))
    Ps = np.empty((T, NX, NX))
    ds = np.empty(T)
    blocks = []

    for k in range(T):
        Q = np.exp(lq_prev) * Q0
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        P_pred = 0.5 * (P_pred + P_pred.T)
        nu = z[k] - H @ x_pred

        # 输入归一：固定 R0 尺度（与训练一致；绝对尺度可辨识）
        L_r0 = getattr(simulate, "_Lr0", None)
        if L_r0 is None:
            L_r0 = np.linalg.cholesky(R0 + 1e-12 * np.eye(M))
            simulate._Lr0 = L_r0
        ew = np.linalg.solve(L_r0, nu)

        rho_net = None
        if net is not None:
            out_net = net(np.stack(list(hist), axis=0))
            lq_net = out_net[0]
            lr_net = np.asarray(out_net[1], float).reshape(M)
            rho_net = None if len(out_net) < 3 else out_net[2]
        else:
            lq_net, lr_net = 0.0, np.zeros(M)

        rho_use = None
        if fixed_log_q is not None or fixed_log_r is not None:
            lq_use = 0.0 if fixed_log_q is None else float(fixed_log_q)
            lr_use = _as_vec(fixed_log_r, 0.0)      # 支持逐维 oracle
        elif fixed_log_scale is not None:
            lq_use = float(fixed_log_scale)
            lr_use = np.full(M, float(fixed_log_scale))
        elif source == "bypass":
            lq_use = lq_net
            lr_use = np.full(M, float(np.log(mult)))      # 门控乘子只作用于 R（标量，对角）
        elif source == "network_x_gate":
            lq_use = lq_net
            lr_use = lr_net + float(np.log(mult))
            rho_use = rho_net
        else:
            lq_use, lr_use = lq_net, lr_net
            rho_use = rho_net

        if rho_use is None:
            R = np.diag(np.exp(lr_use) * _R0_DIAG)
        else:
            D = np.exp(0.5 * lr_use)
            c01 = float(D[0] * D[1] * np.sqrt(_R0_DIAG[0] * _R0_DIAG[1]) * rho_use)
            R = np.array([[D[0] ** 2 * _R0_DIAG[0], c01],
                          [c01, D[1] ** 2 * _R0_DIAG[1]]])
        S = H @ P_pred @ H.T + R
        S = 0.5 * (S + S.T)
        K = P_pred @ H.T @ np.linalg.inv(S)
        x = x_pred + K @ nu
        IKH = np.eye(NX) - K @ H
        P = IKH @ P_pred @ IKH.T + K @ R @ K.T
        P = 0.5 * (P + P.T)
        d = float(nu @ np.linalg.solve(S, nu))

        xhat[k] = x
        Ps[k] = P
        ds[k] = d
        hist.append(ew)

        if gate is not None:
            ns = float(np.exp(np.mean(lr_net)))            # 冻结的是 R 尺度
            dec = gate.step(d, net_scale=ns)
            if dec is not None:
                blocks.append(dec)
                source, mult = dec["prior_source"], float(dec["scale_mult"])
        elif bootstrap_gate_only and (k + 1) % W == 0:
            blk = ds[k - W + 1:k + 1]
            Tb = float(np.mean(blk))
            blocks.append({"T": Tb, "block_d": list(blk), "action": "correct",
                           "state": "ok", "mild_flag": False, "severe_flag": False})
            mult = float(np.clip(mult * correct_gain(Tb, c0, eta), 0.25, 8.0))
        elif record_blocks and gate is None and (k + 1) % W == 0:
            blk = ds[k - W + 1:k + 1]
            blocks.append({"T": float(np.mean(blk)), "block_d": list(blk),
                           "action": "ok", "state": "ok",
                           "mild_flag": False, "severe_flag": False})

        lq_prev, lr_prev = float(lq_use), np.asarray(lr_use, float)

    return {"xhat": xhat, "P": Ps, "d": ds, "blocks": blocks,
            "final_mult": float(mult)}
