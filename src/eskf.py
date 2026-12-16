"""EuRoC 半实测 ESKF（15 维误差状态：[δp, δv, δθ, δbg, δba]）。

- 名义状态：p(3), v(3), q(w,x,y,z; world<-body), bg(3), ba(3)
- 传播：真实 IMU（gyro/acc）200Hz 或降采样；量测：位置（m=3）
- 与合成轮同口径：Q 尺度 lq（标量，滞后一拍）、R 尺度 lr（3 维，当拍），
  可接 MLP 先验（net）与分块 conformal 门控（gate，只乘 R）。
"""
import numpy as np
from collections import deque

GRAV = np.array([0.0, 0.0, -9.81])
I3 = np.eye(3)
I15 = np.eye(15)

# EuRoC / VINS-Mono 常用噪声参数（连续密度，离散化见 _qd）
NOISE = dict(acc_n=2.0e-3, gyr_n=1.6968e-4, acc_w=3.0e-3, gyr_w=1.9393e-5)


def skew(v):
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def quat_exp(phi):
    phi = np.asarray(phi, float)
    th = float(np.linalg.norm(phi))
    if th < 1e-10:
        return np.array([1.0, 0.5 * phi[0], 0.5 * phi[1], 0.5 * phi[2]])
    s = np.sin(0.5 * th) / th
    return np.array([np.cos(0.5 * th), s * phi[0], s * phi[1], s * phi[2]])


def quat_to_R(q):
    w, x, y, z = q
    n = w * w + x * x + y * y + z * z
    if n < 1e-12:
        return I3.copy()
    s = 2.0 / n
    wx, wy, wz = s * w * x, s * w * y, s * w * z
    xx, xy, xz = s * x * x, s * x * y, s * x * z
    yy, yz, zz = s * y * y, s * y * z, s * z * z
    return np.array([
        [1.0 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1.0 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1.0 - (xx + yy)],
    ])


def R_to_quat(R):
    """旋转矩阵 -> 四元数 [w,x,y,z]（Shepperd 法）。"""
    R = np.asarray(R, float)
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        S = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S
    q = np.array([w, x, y, z], float)
    return q / max(np.linalg.norm(q), 1e-12)


def _qd_diag(dt, q_scale=1.0, noise=None):
    """每步过程噪声对角（15）：[p, v, theta, bg, ba]。"""
    n = noise or NOISE
    d = np.zeros(15)
    d[3:6] = (n["acc_n"] ** 2) * dt
    d[6:9] = (n["gyr_n"] ** 2) * dt
    d[9:12] = (n["gyr_w"] ** 2) * dt
    d[12:15] = (n["acc_w"] ** 2) * dt
    return d * q_scale


def make_P0(p_sig=0.05, v_sig=0.1, th_sig=0.02, bg_sig=0.02, ba_sig=0.2):
    d = np.concatenate([np.full(3, p_sig ** 2), np.full(3, v_sig ** 2),
                        np.full(3, th_sig ** 2), np.full(3, bg_sig ** 2),
                        np.full(3, ba_sig ** 2)])
    return np.diag(d)


def _as_lr3(v):
    a = np.asarray(v, float)
    if a.ndim == 0:
        return np.full(3, float(a))
    return np.broadcast_to(a, (3,)).copy()


# ---------------------------------------------------------------------------
def simulate_eskf(trial, R0_diag, net=None, gate=None, gate_only=False,
                  fixed_log_q=None, fixed_log_r=None, q_noise_scale=1.0,
                  L=20, noise=None, record_blocks=True):
    """单条 EuRoC trial 的 ESKF 仿真。

    trial: dict(t, gyro, acc, idx_meas, z, z_true, p0, v0, q0)
    R0_diag: 名义量测噪声方差基（3,），R_eff = diag(exp(lr_use))*R0_diag
    """
    t = trial["t"]
    gyro = trial["gyro"]
    acc = trial["acc"]
    idx_meas = trial["idx_meas"]
    z = trial["z"]
    N = len(idx_meas)
    K = len(t)
    R0_diag = np.asarray(R0_diag, float)
    Lr0 = np.linalg.cholesky(np.diag(R0_diag) + 1e-12 * I3)
    Lr0_inv = np.linalg.inv(Lr0)

    p = np.asarray(trial["p0"], float).copy()
    v = np.asarray(trial["v0"], float).copy()
    q = np.asarray(trial["q0"], float).copy()
    q = q / np.linalg.norm(q)
    bg = np.asarray(trial.get("bg0", np.zeros(3)), float).copy()
    ba = np.asarray(trial.get("ba0", np.zeros(3)), float).copy()
    P = make_P0()

    # 尺度：fixed_* 优先
    if fixed_log_q is not None or fixed_log_r is not None:
        lq_fix = 0.0 if fixed_log_q is None else float(fixed_log_q)
        lr_fix = _as_lr3(0.0 if fixed_log_r is None else fixed_log_r)
        lq_prev = lq_fix
        lr_prev = lr_fix
    else:
        lq_prev = 0.0
        lr_prev = np.zeros(3)

    hist = deque([np.zeros(3) for _ in range(L)], maxlen=L)
    source, mult = "network", 1.0
    if gate_only:
        source = "bypass"
    if gate is not None:
        gate.reset()
        if gate_only:
            source, mult = "bypass", float(gate.s_init)

    pos_est = np.empty((N, 3))
    P_pos = np.empty((N, 3, 3))
    ds = np.empty(N)
    feat = np.empty((N, L * 3), dtype=np.float32)
    ew_arr = np.empty((N, 3))
    actions = []
    blocks = []
    m_ptr = 0
    step_since_meas = 0

    def do_update(j, m_idx, lq_prev, lr_prev):
        """在量测时刻做一次更新；返回 (new_lq_prev, new_lr_prev, gate_decision)。"""
        nonlocal p, v, q, bg, ba, P, source, mult
        # 1) 网络输出（因果：用 hist，不含当前 ew）
        rho_net = None
        if net is not None:
            out_net = net(np.stack(list(hist), axis=0))
            lq_net = float(out_net[0])
            lr_net = np.asarray(out_net[1], float).reshape(3)
        else:
            lq_net, lr_net = 0.0, np.zeros(3)

        # 2) 新息与 NIS（用 R_eff(lr_use)）
        nu = z[m_idx] - p
        if fixed_log_q is not None or fixed_log_r is not None:
            lq_use = 0.0 if fixed_log_q is None else float(fixed_log_q)
            lr_use = _as_lr3(0.0 if fixed_log_r is None else fixed_log_r)
        elif source == "bypass":
            lq_use = lq_net
            lr_use = np.full(3, float(np.log(mult)))
        elif source == "network_x_gate":
            lq_use = lq_net
            lr_use = lr_net + float(np.log(mult))
        else:
            lq_use, lr_use = lq_net, lr_net

        R = np.diag(np.exp(lr_use) * R0_diag)
        S = P[:3, :3] + R
        S = 0.5 * (S + S.T)
        Si = np.linalg.inv(S)
        d = float(nu @ Si @ nu)
        K = P[:, :3] @ Si                     # 15x3
        dx = K @ nu
        # 3) 注入与协方差更新
        p = p + dx[0:3]
        v = v + dx[3:6]
        q = quat_mul(q, quat_exp(dx[6:9]))
        q = q / np.linalg.norm(q)
        bg = bg + dx[9:12]
        ba = ba + dx[12:15]
        IKH = I15 - K @ np.hstack([I3, np.zeros((3, 12))])
        P = IKH @ P @ IKH.T + K @ R @ K.T
        G = I15.copy()
        G[6:9, 6:9] = I3 - 0.5 * skew(dx[6:9])
        P = G @ P @ G.T
        P = 0.5 * (P + P.T)

        ew = Lr0_inv @ nu
        feat[m_idx] = np.stack(list(hist), axis=0).reshape(-1)
        ew_arr[m_idx] = ew
        hist.append(ew)

        dec = None
        if gate is not None:
            ns = float(np.exp(np.mean(lr_net)))
            dec = gate.step(d, net_scale=ns)
            if dec is not None:
                blocks.append(dec)
                source, mult = dec["prior_source"], float(dec["scale_mult"])

        pos_est[m_idx] = p
        P_pos[m_idx] = P[:3, :3]
        ds[m_idx] = d
        actions.append((source, lq_use, lr_use.copy()))
        return lq_use, lr_use, dec

    for j in range(K - 1):
        dt = t[j + 1] - t[j]
        if dt <= 0:
            continue
        w = gyro[j] - bg
        a = acc[j] - ba
        Rq = quat_to_R(q)
        a_w = Rq @ a + GRAV
        p = p + v * dt + 0.5 * a_w * dt * dt
        v = v + a_w * dt
        q = quat_mul(q, quat_exp(w * dt))
        q = q / np.linalg.norm(q)

        qd = _qd_diag(dt, q_scale=float(np.exp(lq_prev)) * q_noise_scale, noise=noise)
        F = I15.copy()
        F[0:3, 3:6] = I3 * dt
        F[3:6, 6:9] = -Rq @ skew(a) * dt
        F[3:6, 12:15] = -Rq * dt
        F[6:9, 6:9] = I3 - skew(w) * dt
        F[6:9, 9:12] = -I3 * dt
        P = F @ P @ F.T
        P[np.diag_indices(15)] += qd
        P = 0.5 * (P + P.T)

        step_since_meas += 1
        if m_ptr < N and (j + 1) == idx_meas[m_ptr]:
            lq_prev, lr_prev, dec = do_update(j + 1, m_ptr, lq_prev, lr_prev)
            m_ptr += 1

    return {"pos_est": pos_est, "P_pos": P_pos, "d": ds, "blocks": blocks,
            "actions": actions, "m_ptr": m_ptr, "feat": feat, "ew": ew_arr}
