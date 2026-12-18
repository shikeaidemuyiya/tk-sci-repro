"""EuRoC MH_01 预处理：对齐/切窗/初值/场景噪声（半实测：真实 IMU + 合成位置量测）。"""
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as Rot

from src.eskf import GRAV, quat_exp, quat_mul, quat_to_R, R_to_quat

DATA_DIR = Path(r"D:\trae-workspace\data\euroc\processed")

# ---- 半实测协议常量（与合成轮同口径） ----
MEAS_HZ = 20.0                 # 位置量测频率
MEAS_DT = 1.0 / MEAS_HZ
W = 20                         # 块长（样本）= 1 s
WIN_S = 30.0                   # 单 trial 时长
T0_S = 15.0                    # 漂移注入时刻（=15 块）
N_WIN = 6                      # 6 个 30s 窗口：0-90s 标定/训练，90-180s 测试
CAL_WINS = (0, 1, 2)
TEST_WINS = (3, 4, 5)
SEEDS_CAL = 6
SEEDS_TEST = 6
SIGMA_MEAS = 0.05              # 合成位置量测噪声 std（m）
R_NOM_FRAC = 0.5               # 名义 R0 = 0.5 * 真值基准（与合成轮 R0=0.5R_true 一致）


def _interp_quat_nearest(t_imu, qs, t_query):
    idx = np.clip(np.searchsorted(t_imu, t_query), 0, len(t_imu) - 1)
    return qs[idx]


def gyro_integrate_rel(t_imu, gyro, bg=None):
    """从起点积分相对姿态 q_rel(t)（world<-body, 起点为 I），可扣零偏。"""
    K = len(t_imu)
    qs = np.empty((K, 4))
    q = np.array([1.0, 0.0, 0.0, 0.0])
    qs[0] = q
    bg = np.zeros(3) if bg is None else np.asarray(bg, float)
    for j in range(K - 1):
        dt = t_imu[j + 1] - t_imu[j]
        w = 0.5 * (gyro[j] + gyro[j + 1]) - bg
        q = quat_mul(q, quat_exp(w * dt))
        q = q / np.linalg.norm(q)
        qs[j + 1] = q
    return qs


def _vel_increments(t_imu, gyro, acc, t_gt, v_gt, bg, sub_dt=0.5):
    """返回 (A_i, dv_i, dt_i): ∫ Rrel(t) f(t) dt 与真值速度增量。"""
    q = gyro_integrate_rel(t_imu, gyro, bg)
    Rrel = np.stack([quat_to_R(q[j]) for j in range(len(t_imu))])
    F = np.einsum("nij,nj->ni", Rrel, acc)
    ts = np.arange(t_imu[0], t_imu[-1] - sub_dt, sub_dt)
    A, dv, dts = [], [], []
    for j in range(len(ts) - 1):
        a0, a1 = ts[j], ts[j + 1]
        sa = (t_imu >= a0) & (t_imu <= a1)
        if sa.sum() < 5:
            continue
        A.append(np.trapezoid(F[sa], t_imu[sa], axis=0))
        v0 = np.array([np.interp(a0, t_gt, v_gt[:, d]) for d in range(3)])
        v1 = np.array([np.interp(a1, t_gt, v_gt[:, d]) for d in range(3)])
        dv.append(v1 - v0)
        dts.append(a1 - a0)
    return np.array(A), np.array(dv), np.array(dts)


def fit_window_vi(t_imu, gyro, acc, t_gt, pos_gt, w0, w1, bg, sub_dt=0.5):
    """速度增量法：拟合 R0 与有效重力 c（含加计零偏合并项）。返回残差诊断。"""
    s = (t_gt >= w0) & (t_gt <= w1)
    tg, pg = t_gt[s], pos_gt[s]
    dtg = float(np.median(np.diff(tg)))
    n = int(round(0.7 / dtg))
    if n % 2 == 0:
        n += 1
    vg = savgol_filter(pg, n, 3, deriv=1, delta=dtg, axis=0)
    si = (t_imu >= w0) & (t_imu <= w1)
    ti, gi, ai = t_imu[si], gyro[si], acc[si]
    A, dv, dts = _vel_increments(ti, gi, ai, tg, vg, bg, sub_dt)
    Am, Ym = A - A.mean(0), dv - dv.mean(0)
    U, _, Vt = np.linalg.svd(Ym.T @ Am)
    R0 = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    rv0 = Rot.from_matrix(R0).as_rotvec()
    c0 = np.sum((dv - A @ R0.T) * dts[:, None], axis=0) / np.sum(dts ** 2)

    def resid(x):
        R = Rot.from_rotvec(x[:3]).as_matrix()
        c = x[3:6]
        return (A @ R.T + dts[:, None] * c - dv).ravel()

    sol = least_squares(resid, np.concatenate([rv0, c0]), method="lm", max_nfev=400)
    R0 = Rot.from_rotvec(sol.x[:3]).as_matrix()
    c = sol.x[3:6]
    r = resid(sol.x).reshape(-1, 3)
    return {"R0": R0, "c": c, "res_rms": float(np.sqrt(np.mean(np.sum(r ** 2, 1)))),
            "dv_rms": float(np.sqrt(np.mean(np.sum(dv ** 2, 1))))}


def fit_window_r0_fixed_g(t_imu, gyro, acc, t_gt, pos_gt, w0, w1, bg,
                          g_world=GRAV, sub_dt=0.5, R0_init=None):
    """已知 bg 与重力方向，用速度增量拟合窗口起始 R0（未知仅 3 维）。"""
    s = (t_gt >= w0) & (t_gt <= w1)
    tg, pg = t_gt[s], pos_gt[s]
    dtg = float(np.median(np.diff(tg)))
    n = int(round(0.7 / dtg))
    if n % 2 == 0:
        n += 1
    vg = savgol_filter(pg, n, 3, deriv=1, delta=dtg, axis=0)
    si = (t_imu >= w0) & (t_imu <= w1)
    ti, gi, ai = t_imu[si], gyro[si], acc[si]
    A, dv, dts = _vel_increments(ti, gi, ai, tg, vg, bg, sub_dt)
    y = dv - dts[:, None] * np.asarray(g_world, float)[None, :]

    if R0_init is None:
        Am, Ym = A - A.mean(0), y - y.mean(0)
        U, _, Vt = np.linalg.svd(Ym.T @ Am)
        R0_init = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt

    def resid(x):
        R = Rot.from_rotvec(x).as_matrix()
        return (A @ R.T - y).ravel()

    sol = least_squares(resid, Rot.from_matrix(R0_init).as_rotvec(), method="lm", max_nfev=300)
    R0 = Rot.from_rotvec(sol.x).as_matrix()
    r = resid(sol.x).reshape(-1, 3)
    return {"R0": R0, "res_rms": float(np.sqrt(np.mean(np.sum(r ** 2, 1)))),
            "dv_rms": float(np.sqrt(np.mean(np.sum(dv ** 2, 1))))}


def _smoothed_gt(t_gt, pos_gt, win_s=0.7, poly=3):
    dt = float(np.median(np.diff(t_gt)))
    n = int(round(win_s / dt))
    if n % 2 == 0:
        n += 1
    vel = savgol_filter(pos_gt, n, poly, deriv=1, delta=dt, axis=0)
    acc = savgol_filter(pos_gt, n, poly, deriv=2, delta=dt, axis=0)
    return vel, acc


def _kabsch(src, dst):
    """R @ src_i ≈ dst_i 的最小二乘旋转。src,dst: [N,3]."""
    H = dst.T @ src
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    return R


def fit_window_alignment(t_imu, gyro, acc, t_gt, pos_gt, w0, w1, fit_gravity=False):
    """在窗口 [w0,w1] 内拟合初始姿态 R0（world<-body）与可选重力方向。

    模型: p_ddot(t) ≈ R0 @ dR(t) @ f(t) + g_world
    返回 dict(R0, g_fit, resid_rms, acc_rms, n)。
    """
    sel = (t_gt >= w0) & (t_gt <= w1)
    tg = t_gt[sel]
    pg = pos_gt[sel]
    if len(tg) < 30:
        raise RuntimeError("too few gt samples for alignment")
    vel, acc_gt = _smoothed_gt(tg, pg)
    sel_imu = (t_imu >= tg[0]) & (t_imu <= tg[-1])
    ti = t_imu[sel_imu]
    gi = gyro[sel_imu]
    ai = acc[sel_imu]
    qrel = gyro_integrate_rel(ti, gi)
    idx = np.clip(np.searchsorted(ti, tg), 0, len(ti) - 1)
    q_gt = _interp_quat_nearest(ti, qrel, tg)
    Rrel = np.stack([quat_to_R(q_gt[k]) for k in range(len(tg))])
    f_body = np.stack([ai[idx[k]] for k in range(len(tg))])
    # 目标向量 a_w - g
    target = acc_gt - GRAV[None, :]
    # Kabsch 初值: R0 (Rrel @ f) ≈ target
    src = np.stack([Rrel[k] @ f_body[k] for k in range(len(tg))])
    R0_init = _kabsch(src, target)
    rv0 = Rot.from_matrix(R0_init).as_rotvec()

    n_par = 6 if fit_gravity else 3

    def unpack(x):
        R0 = Rot.from_rotvec(x[:3]).as_matrix()
        g = x[3:6] if fit_gravity else GRAV
        return R0, g

    def resid(x):
        R0, g = unpack(x)
        pred = np.einsum("ij,njk,nk->ni", R0, Rrel, f_body) + g
        return (acc_gt - pred).ravel()

    x0 = np.concatenate([rv0, GRAV]) if fit_gravity else rv0
    sol = least_squares(resid, x0, method="lm", max_nfev=200)
    R0, g = unpack(sol.x)
    r = resid(sol.x).reshape(-1, 3)
    # 若拟合了重力，把世界系旋转到 g=GRAV 重力对齐系
    R_align = np.eye(3)
    if fit_gravity:
        gn = g / np.linalg.norm(g)
        gn_t = GRAV / np.linalg.norm(GRAV)
        axis = np.cross(gn, gn_t)
        s_ = np.linalg.norm(axis)
        c_ = float(np.dot(gn, gn_t))
        if s_ > 1e-9:
            R_align = Rot.from_rotvec(axis / s_ * np.arctan2(s_, c_)).as_matrix()
        R0 = R_align @ R0
        g = R_align @ g
    return {"R0": R0, "g_fit": g, "R_align": R_align,
            "resid_rms": float(np.sqrt(np.mean(np.sum(r ** 2, axis=1)))),
            "acc_rms": float(np.sqrt(np.mean(np.sum(acc_gt ** 2, axis=1))))}


def load_raw(seq="MH01"):
    imu = np.load(DATA_DIR / f"{seq}_imu.npz")
    gt = np.load(DATA_DIR / f"{seq}_gt.npz")
    return (imu["t"].astype(float), np.asarray(imu["gyro"], float),
            np.asarray(imu["acc"], float), gt["t"].astype(float),
            np.asarray(gt["pos"], float))


def estimate_acc_noise(t_imu, gyro, acc, w0=5.0, w1=15.0):
    """估计真实 IMU 每样本白噪声 std：二阶差分 MAD / sqrt(6)。w0/w1 为相对序列起点的秒。"""
    t0_abs = float(t_imu[0])
    sel = (t_imu >= t0_abs + w0) & (t_imu <= t0_abs + w1)
    a = acc[sel]
    g = gyro[sel]
    d2a = np.diff(a, n=2, axis=0)
    d2g = np.diff(g, n=2, axis=0)
    sa = np.median(np.abs(d2a - np.median(d2a, axis=0)), axis=0) / (0.6745 * np.sqrt(6.0))
    sg = np.median(np.abs(d2g - np.median(d2g, axis=0)), axis=0) / (0.6745 * np.sqrt(6.0))
    return sa, sg


def subset_imu(t_imu, gyro, acc, w0, w1, decim=2):
    sel = (t_imu >= w0) & (t_imu <= w1)
    idx = np.where(sel)[0][::decim]
    return t_imu[idx].copy(), gyro[idx].copy(), acc[idx].copy()


def build_trial_base(t_imu, gyro, acc, t_gt, pos_gt, align, w0, w1,
                     decim=2, meas_every=5, t0_s=T0_S, bg0=None):
    """构建 trial 骨架（含真值量测与 IMU 切片），返回不含噪声的 trial。"""
    tg, gg, ag = subset_imu(t_imu, gyro, acc, w0, w1, decim)
    K = len(tg)
    # 量测时刻 = 网格上每 meas_every 步（从 meas_every 开始，保证首量测有传播）
    idx_meas = np.arange(meas_every, K, meas_every)
    N = len(idx_meas)
    tm = tg[idx_meas]
    z_true = np.stack([np.interp(tm, t_gt, pos_gt[:, d]) for d in range(3)], axis=1)
    # 初值：位置/速度/姿态取真值
    p0 = np.array([np.interp(tg[0], t_gt, pos_gt[:, d]) for d in range(3)])
    vel_gt, _ = _smoothed_gt(t_gt, pos_gt, win_s=0.7)
    v0 = np.array([np.interp(tg[0], t_gt, vel_gt[:, d]) for d in range(3)])
    q0 = R_to_quat(align["R0"])
    t0_idx = int(round(t0_s / MEAS_DT))
    out = {"t": tg, "gyro": gg, "acc": ag, "idx_meas": idx_meas,
           "z_true": z_true, "N": N, "p0": p0, "v0": v0, "q0": q0,
           "bg0": np.zeros(3) if bg0 is None else np.asarray(bg0, float).copy(),
           "ba0": np.zeros(3),
           "t0_idx": t0_idx, "t0_time": float(tm[t0_idx]) if t0_idx < N else float(w0 + t0_s),
           "win": (w0, w1), "imu_noise": estimate_acc_noise(t_imu, gyro, acc)}
    return out


def _inject_q_noise(trial_base, rng, t_start, q_var_mult, sigma_acc_ref=None):
    """向真实加计通道注入额外白噪声，使 t>=t_start 后过程噪声方差 × q_var_mult。

    sigma_acc_ref: 名义过程噪声在每 IMU 网格样本上的等效 std（缺省用实测传感器白噪声）。
    """
    if q_var_mult is None or q_var_mult <= 1.0:
        return None
    if sigma_acc_ref is None:
        sigma_acc_ref = trial_base["imu_noise"][0]
    std = np.sqrt(q_var_mult - 1.0) * np.asarray(sigma_acc_ref, float)
    tgrid = trial_base["t"]
    sel = tgrid >= t_start
    extra = rng.standard_normal((int(sel.sum()), 3)) * std
    acc_new = trial_base["acc"].copy()
    acc_new[sel] += extra
    return acc_new


def add_measurement_noise(trial_base, seed, kind="nom", sigma=SIGMA_MEAS, sigma_acc_ref=None):
    """生成带场景漂移的 trial（z + Q 注入）。

    kind: nom | r{S}x（R 方差 S 倍）| q{S}x（Q 方差 S 倍）| qr（Q、R 各 3 倍）
          | rheavy | hstep
    """
    rng = np.random.default_rng(seed)
    N = trial_base["N"]
    t0 = trial_base["t0_idx"]
    zt = trial_base["z_true"]
    n = rng.standard_normal((N, 3)) * sigma
    s = np.ones((N, 3))
    q_mult = None
    if kind == "rheavy":
        df = 3.0
        tn = rng.standard_t(df, size=(N, 3)) * np.sqrt((df - 2.0) / df)
        n[t0:] = tn[t0:] * sigma
    elif kind == "hstep":
        s[t0:] = np.sqrt(np.array([4.0, 1.0, 1.0]))
    elif kind == "qr":
        s[t0:] = np.sqrt(3.0)
        q_mult = 3.0
    elif kind.startswith("r") and kind.endswith("x"):
        s[t0:] = np.sqrt(float(kind[1:-1]))
    elif kind.startswith("q") and kind.endswith("x"):
        q_mult = float(kind[1:-1])
    z = zt + n * s
    trial = dict(trial_base)
    trial["z"] = z
    # Q 漂移：t>=t0 时向加计通道注入额外白噪声（过程噪声方差相对标定后名义 Q 放大）
    if q_mult is not None and q_mult > 1.0:
        acc_new = _inject_q_noise(trial_base, rng, trial_base["t0_time"], q_mult,
                                  sigma_acc_ref=sigma_acc_ref)
        if acc_new is not None:
            trial["acc"] = acc_new
    return trial


def add_random_drift(trial_base, seed, sigma=SIGMA_MEAS, k_r=(0.5, 3.0), k_q=(0.5, 3.0),
                     sigma_acc_ref=None):
    """训练集随机漂移（对齐合成 random_step）：随机起点块 2..12、逐轴 R 方差缩放、50% 概率 Q 缩放。

    返回 (trial, lq_label[N], lr_label[N,3])，标签为相对名义 R0（=0.5*sigma^2）的对数尺度。
    """
    rng = np.random.default_rng(seed)
    N = trial_base["N"]
    t_s = int(rng.integers(2, 13)) * W
    sc_vec = np.exp(rng.uniform(np.log(k_r[0]), np.log(k_r[1]), size=3))
    sc_q = float(np.exp(rng.uniform(np.log(k_q[0]), np.log(k_q[1])))) if rng.random() < 0.5 else 1.0
    n = rng.standard_normal((N, 3)) * sigma
    s = np.ones((N, 3))
    s[t_s:] = np.sqrt(sc_vec)
    trial = dict(trial_base)
    trial["z"] = trial_base["z_true"] + n * s
    t_s_time = float(trial_base["t"][trial_base["idx_meas"][t_s]]) if t_s < N else 1e9
    if sc_q > 1.0:
        acc_new = _inject_q_noise(trial_base, rng, t_s_time, sc_q, sigma_acc_ref=sigma_acc_ref)
        if acc_new is not None:
            trial["acc"] = acc_new
    lq_lab = np.zeros(N)
    lq_lab[t_s:] = np.log(sc_q)
    lr_lab = np.full((N, 3), np.log(2.0))
    lr_lab[t_s:] = np.log(2.0 * sc_vec)
    return trial, lq_lab, lr_lab
