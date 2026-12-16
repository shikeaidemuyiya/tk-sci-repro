"""指标（与 v5 协议一致）。"""
import numpy as np
from scipy.stats import chi2


def rmse_segment(errs):
    """errs [n,nx] -> 位置+速度全维 RMSE。"""
    errs = np.asarray(errs, float)
    return float(np.sqrt(np.mean(np.sum(errs ** 2, axis=1))))


def anees_band(N, nx, conf=0.95):
    """N: 步数, nx: 状态维; 返回 [lo, hi]。"""
    a = (1.0 - conf) / 2.0
    return float(chi2.ppf(a, N * nx) / (N * nx)), float(chi2.ppf(1 - a, N * nx) / (N * nx))


def anees_series(xhat, xtrue, P, nx):
    """逐步 (errᵀP⁻¹err)/nx。"""
    v = np.empty(len(xhat))
    for i in range(len(xhat)):
        e = xhat[i] - xtrue[i]
        v[i] = float(e @ np.linalg.solve(P[i], e)) / nx
    return v


def nees_summary(v):
    v = np.asarray(v, float)
    return {"anees_mean": float(np.mean(v)),
            "anees_median": float(np.median(v)),
            "anees_iqr": float(np.percentile(v, 75) - np.percentile(v, 25))}


def in_band_ratio(v_list_per_traj, N, nx, conf=0.95):
    """每条轨迹一个 ANEES 均值 -> 落在带内的比例。"""
    lo, hi = anees_band(N, nx, conf)
    vals = np.asarray(v_list_per_traj, float)
    return float(np.mean((vals >= lo) & (vals <= hi))), lo, hi


def detection_delay(actions, t0_step, W=20, block_offset=1):
    """t0 对齐块边界；返回 t0 到首次 fallback 块末的步数(>=0)。
    块末 <= t0 的早期 fallback（提前误报）不计入延迟。"""
    for b, a in enumerate(actions):
        end = (b + block_offset + 1) * W
        if a == "fallback" and end > t0_step:
            return end - t0_step
    return float("inf")


def fallback_time_fraction(states):
    return float(sum(s in ("severe", "recovery") for s in states) / max(1, len(states)))


def rank_biserial_paired(d):
    d = np.asarray(d, float)
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = np.argsort(np.argsort(np.abs(d))) + 1
    pos, neg = r[d > 0].sum(), r[d < 0].sum()
    return float((pos - neg) / (pos + neg))
