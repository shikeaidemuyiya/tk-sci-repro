"""D1 合成数据生成：线性 CV（2D 位置+速度）。支持 R 阶跃 / 逐维异质 / 相关(non-diagonal) R / Q 漂移 / 重尾 / 偏置。"""
import numpy as np
from src.config import (F, H, G, SIGMA_A, R_TRUE, M, NX, W, T0)

_LQ_GEN = G * SIGMA_A              # 4x2，Q = _LQ_GEN _LQ_GEN^T
_LR = np.linalg.cholesky(R_TRUE)   # R_true 对角


def corr_cov(r_vec, rho):
    """R = D_s @ R_true^{1/2} @ C(rho) @ R_true^{1/2} @ D_s ; C 对角 1、非对角 rho."""
    s = np.sqrt(np.asarray(r_vec, float))
    C = np.array([[1.0, rho], [rho, 1.0]]) if rho != 0 else np.eye(M)
    return (s[:, None] * (_LR @ C @ _LR.T)) * s[None, :]


def _draw_traj(rng, T, kind="nominal", step_scale=None, t0=T0,
               heavy_df=None, random_step=False, per_dim_random=False,
               q_scale=None, r_vec=None, bias_std=None,
               corr=None, random_corr=False):
    x = rng.multivariate_normal(np.zeros(NX), np.diag([4.0, 4.0, 1.0, 1.0]))
    z = np.empty((T, M))
    xs = np.empty((T, NX))

    sc_vec = np.ones(M)
    sc_q, ts = 1.0, T + 1
    if random_step:
        ts = int(rng.integers(1, 8)) * W
        if per_dim_random:
            sc_vec = np.exp(rng.uniform(np.log(0.5), np.log(3.0), size=M))
        else:
            sc_vec = np.full(M, float(np.exp(rng.uniform(np.log(0.5), np.log(3.0)))))
        if rng.random() < 0.5:
            sc_q = float(np.exp(rng.uniform(np.log(0.5), np.log(3.0))))

    rv_c, rho_c, ts_c, q_c = None, 0.0, T + 1, 1.0
    if random_corr:
        ts_c = int(rng.integers(1, 8)) * W
        rv_c = np.exp(rng.uniform(np.log(0.5), np.log(3.0), size=M))
        rho_c = float(rng.uniform(-0.8, 0.8))
        if rng.random() < 0.5:
            q_c = float(np.exp(rng.uniform(np.log(0.5), np.log(3.0))))

    for k in range(T):
        qs = 1.0
        if random_step and k >= ts:
            qs = sc_q
        if random_corr and k >= ts_c:
            qs = q_c
        if kind == "qstep" and k >= t0 and q_scale is not None:
            qs = q_scale
        x = F @ x + (qs ** 0.5) * (_LQ_GEN @ rng.standard_normal(2))

        s_vec = np.ones(M)
        if kind == "step" and step_scale is not None and k >= t0:
            s_vec = np.full(M, step_scale)
        if kind == "qstep" and k >= t0 and r_vec is not None:
            s_vec = np.asarray(r_vec, float)
        if kind == "hstep" and k >= t0 and r_vec is not None:
            s_vec = np.asarray(r_vec, float)
        if random_step and k >= ts:
            s_vec = sc_vec

        if kind == "corr" and k >= t0 and corr is not None and r_vec is not None:
            v = np.linalg.cholesky(corr_cov(r_vec, corr)) @ rng.standard_normal(M)
        elif random_corr and k >= ts_c:
            v = np.linalg.cholesky(corr_cov(rv_c, rho_c)) @ rng.standard_normal(M)
        elif kind == "heavy" and k >= t0:
            tv = rng.standard_t(heavy_df, size=M) * np.sqrt((heavy_df - 2.0) / heavy_df)
            v = _LR @ tv
        else:
            v = (_LR @ rng.standard_normal(M)) * np.sqrt(s_vec)
            if kind == "bias" and k >= t0 and bias_std is not None:
                v = v + bias_std * np.ones(M)

        z[k] = H @ x + v
        xs[k] = x
    return z, xs


def make_dataset(n, T, seed, **kw):
    rng = np.random.default_rng(seed)
    Z = np.empty((n, T, M))
    X = np.empty((n, T, NX))
    for i in range(n):
        z, x = _draw_traj(rng, T, **kw)
        Z[i], X[i] = z, x
    return Z, X


def make_train_set(seed, n=48, T=200, per_dim=False):
    Z0, X0 = make_dataset(12, T, seed, kind="nominal")
    Z1, X1 = make_dataset(n - 12, T, seed + 1, kind="random",
                          random_step=True, per_dim_random=per_dim)
    return np.concatenate([Z0, Z1]), np.concatenate([X0, X1])


def make_train_set_corr(seed, T=200):
    """12 nominal + 24 逐维对角随机 + 24 相关随机（rho ∈[-0.8,0.8]、逐维尺度 ∈[0.5,3]）。"""
    Z0, X0 = make_dataset(12, T, seed, kind="nominal")
    Z1, X1 = make_dataset(24, T, seed + 1, kind="random",
                          random_step=True, per_dim_random=True)
    Z2, X2 = make_dataset(24, T, seed + 2, kind="random", random_corr=True)
    return np.concatenate([Z0, Z1, Z2]), np.concatenate([X0, X1, X2])
