"""数值验证 Q/R 不可辨识小命题（qr-unidentifiability-note-v1.md 的配套证据）。

V1 联合缩放不变性：线性高斯 KF 在 (Q,R,P0)→α(Q,R,P0) 下 K、新息 ν、NIS d 完全不变（机器精度）。
V2 标量稳态：真 Q 变大与真 R 变大都会抬高稳态 NIS；但 R-only 门控"放大 R"在 Q 漂移上方向相反
   → 存在主动劣化区（qs>1, rs=1 时 c=1 最优，c>1 严格变差）；联合缩放 (qs=rs) 时 c=1 仍最优。
V3 迭代数值校验：用仓库 CV 模型 (F,H,Q0,R0,P0) 直接跑缩放，验证 K 与 d 序列一致。

用法：python pilot/verify_qr_invariance.py
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import F, H, Q0, R0, P0, X0, NX, M, BASE_SEED
from src.data.synth import make_dataset


# ---------------------------------------------------------------- V1: 缩放不变性（解析/数值递推）
def kf_rollout(z, x_true, q_scale=1.0, r_scale=1.0, p0_scale=1.0):
    """确定性 KF 递推（无门控、无网络），返回 K 序列与 NIS d 序列。"""
    Q = q_scale * Q0
    R = r_scale * R0
    P = p0_scale * P0
    x = X0.copy()
    Tn = z.shape[0]
    Ks = np.empty((Tn, NX, M))
    ds = np.empty(Tn)
    nus = np.empty((Tn, M))
    for k in range(Tn):
        x_pred = F @ x
        P_pred = F @ P @ F.T + Q
        P_pred = 0.5 * (P_pred + P_pred.T)
        nu = z[k] - H @ x_pred
        S = H @ P_pred @ H.T + R
        S = 0.5 * (S + S.T)
        K = P_pred @ H.T @ np.linalg.inv(S)
        x = x_pred + K @ nu
        IKH = np.eye(NX) - K @ H
        P = IKH @ P_pred @ IKH.T + K @ R @ K.T
        P = 0.5 * (P + P.T)
        Ks[k] = K
        ds[k] = float(nu @ np.linalg.solve(S, nu))
        nus[k] = nu
    return Ks, ds, nus


def verify_scale_invariance():
    Z, X = make_dataset(3, 200, BASE_SEED + 300, kind="nominal")
    rows = []
    base_K, base_d, base_nu = kf_rollout(Z[0], X[0], 1.0, 1.0, 1.0)
    for a in (0.25, 0.5, 2.0, 4.0, 16.0):
        Ks, ds, nus = kf_rollout(Z[0], X[0], a, a, a)
        rows.append({
            "alpha": a,
            "max_abs_diff_K": float(np.max(np.abs(Ks - base_K))),
            "max_abs_diff_nu": float(np.max(np.abs(nus - base_nu))),
            # S_k -> alpha*S_k，ν 不变 → d_k -> d_k / alpha
            "max_rel_err_d_scaled_by_alpha": float(np.max(np.abs(ds * a - base_d) /
                                                              np.maximum(base_d, 1e-12))),
        })
    return rows


def equivalence_check():
    """标量稳态：Q 漂移 (q_t, r) 与某个纯 R 漂移 (q, r_t') 在块平均 NIS 上完全等价。"""
    q_f, r_f = 1.0, 1.0
    Pf = 0.5 * (q_f + np.sqrt(q_f ** 2 + 4.0 * q_f * r_f))
    Kf = Pf / (Pf + r_f)

    def opt_gain(q, r):
        P = 0.5 * (q + np.sqrt(q ** 2 + 4.0 * q * r))
        return float(P / (P + r))

    out = {"K_nominal": float(Kf)}
    for s in (3.0, 10.0):
        q_t = s * q_f
        r_equiv = r_f + (q_t - q_f) / (2.0 * Kf)          # 由 v=(q_t+2K r_t)/[K(2-K)] 相等解出
        nis_q = scalar_steady_state(q_f=q_f, r_f=r_f, q_true=q_t, r_true=r_f)["nis_exp"]
        nis_r = scalar_steady_state(q_f=q_f, r_f=r_f, q_true=q_f, r_true=r_equiv)["nis_exp"]
        out[f"q{s:g}x"] = {
            "q_true": q_t, "r_true": r_f,
            "r_equiv_pure_R_drift": float(r_equiv),
            "nis_Q_drift": nis_q, "nis_equiv_R_drift": nis_r,
            "K_optimal_if_Q_drift": opt_gain(q_t, r_f),
            "K_nominal": float(Kf),
            "K_optimal_if_equiv_R_drift": opt_gain(q_f, r_equiv),
        }
    return out


# ---------------------------------------------------------------- V2: 标量稳态解析
def scalar_steady_state(q_f=1.0, r_f=1.0, q_true=1.0, r_true=1.0, r_mult=1.0):
    """x_{k+1}=x_k+w, y=x+v；滤波器假设 (q_f, r_f) 并乘 R 乘子 r_mult。
    返回稳态 S_f, K, NIS 期望, 后验真实误差方差。"""
    # 滤波器稳态 Riccati：P = P*r_f/(P+r_f) + q_f  (P = P_pred)
    rf = r_f * r_mult
    Pf = 0.5 * (q_f + np.sqrt(q_f ** 2 + 4.0 * q_f * rf))
    Sf = Pf + rf
    K = Pf / Sf
    # 真实误差稳态（在滤波器固定 K 下）：Ptrue_pred = (K² r_true + q_true)/(1-(1-K)²)
    Ptrue_pred = (K ** 2 * r_true + q_true) / (1.0 - (1.0 - K) ** 2)
    nis_exp = (Ptrue_pred + r_true) / Sf
    Ptrue_post = (1.0 - K) ** 2 * Ptrue_pred + K ** 2 * r_true
    return {"K": float(K), "S_f": float(Sf), "nis_exp": float(nis_exp),
            "rmse_post": float(np.sqrt(Ptrue_post))}


def verify_scalar_grid():
    qs_list = [1.0, 3.0, 10.0]
    rs_list = [1.0, 3.0, 10.0]
    cmult = [0.25, 0.5, 1.0, 2.0, 4.0]
    grid = {}
    for qs in qs_list:
        for rs in rs_list:
            row = {}
            for c in cmult:
                st = scalar_steady_state(q_true=qs, r_true=rs, r_mult=c)
                row[str(c)] = st
            # 最优 R 乘子（网格内 RMSE 最小）
            best_c = min(cmult, key=lambda c: row[str(c)]["rmse_post"])
            row["_best_c"] = best_c
            row["_nis_at_c1"] = row["1.0"]["nis_exp"]
            grid[f"q{qs:g}_r{rs:g}"] = row
    return grid


# ---------------------------------------------------------------- V3: 标量蒙特卡洛校验
def scalar_mc(q_true=10.0, r_true=1.0, r_mult=1.0, n=4000, Tn=400, seed=0):
    rng = np.random.default_rng(seed)
    q_f, r_f = 1.0, 1.0
    rf = r_f * r_mult
    Pf = 0.5 * (q_f + np.sqrt(q_f ** 2 + 4.0 * q_f * rf))
    K = Pf / (Pf + rf)
    Ptrue_pred = (K ** 2 * r_true + q_true) / (1.0 - (1.0 - K) ** 2)
    e = rng.normal(0, np.sqrt(Ptrue_pred), size=n)
    ds2 = []
    for k in range(Tn):
        v = rng.normal(0, np.sqrt(r_true), size=n)
        nu = e + v
        ds2.append(float(np.mean(nu ** 2) / (Pf + rf)))
        # 误差更新：e_post=(1-K)e - K v; 再预测加 w
        e = (1 - K) * e - K * v + rng.normal(0, np.sqrt(q_true), size=n)
    return {"nis_mc": float(np.mean(ds2)), "nis_analytic": scalar_steady_state(
        q_true=q_true, r_true=r_true, r_mult=r_mult)["nis_exp"]}


def main():
    out = {"V1_scale_invariance": verify_scale_invariance(),
           "V1b_equivalence": equivalence_check(),
           "V2_scalar_grid": verify_scalar_grid(),
           "V3_mc_check": {
               "q10_r1": scalar_mc(10.0, 1.0, 1.0),
               "q1_r10": scalar_mc(1.0, 10.0, 1.0),
               "q10_r10": scalar_mc(10.0, 10.0, 1.0),
               "q3_r1": scalar_mc(3.0, 1.0, 1.0),
           }}
    od = ROOT / "results" / "hardening"
    od.mkdir(parents=True, exist_ok=True)
    with open(od / "qr_invariance.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print("== V1 联合缩放不变性（CV 模型，T=200） ==")
    for r in out["V1_scale_invariance"]:
        print(f"  alpha={r['alpha']:5g}  max|dK|={r['max_abs_diff_K']:.2e}  "
              f"max|dnu|={r['max_abs_diff_nu']:.2e}  "
              f"max rel err(alpha*d - d0)={r['max_rel_err_d_scaled_by_alpha']:.2e}")
    print("\n== V1b Q 漂移 ↔ 纯 R 漂移 在块平均 NIS 上的等价 ==")
    for k, v in out["V1b_equivalence"].items():
        if k == "K_nominal":
            print(f"  K_nominal={v:.4f}")
            continue
        print(f"  {k}: r_equiv={v['r_equiv_pure_R_drift']:.3f}  "
              f"NIS(Q漂移)={v['nis_Q_drift']:.3f} vs NIS(等价R漂移)={v['nis_equiv_R_drift']:.3f}  "
              f"K*_Qdrift={v['K_optimal_if_Q_drift']:.3f} > K_nom={v['K_nominal']:.3f} "
              f"> K*_equivR={v['K_optimal_if_equiv_R_drift']:.3f}")

    print("\n== V2 标量稳态：NIS 期望（滤波器 f 名义 q=r=1，R 乘子 c） ==")
    hdr = "  q_true/r_true  " + "".join(f"{('c='+str(c)):>10s}" for c in (0.25, 0.5, 1.0, 2.0, 4.0))
    print(hdr)
    for key, row in out["V2_scalar_grid"].items():
        print(f"  {key:14s} " + "".join(f"{row[str(c)]['nis_exp']:10.3f}"
                                        for c in (0.25, 0.5, 1.0, 2.0, 4.0)))

    print("\n== V2 标量稳态：后验 RMSE（* = 网格内最优 R 乘子） ==")
    print(hdr)
    for key, row in out["V2_scalar_grid"].items():
        best = row["_best_c"]
        cells = []
        for c in (0.25, 0.5, 1.0, 2.0, 4.0):
            s = f"{row[str(c)]['rmse_post']:.3f}"
            cells.append(f"{s:>10s}{'*' if c == best else ' '}")
        print(f"  {key:14s} " + "".join(cells))
    print("  best_c:", {k: row["_best_c"] for k, row in out["V2_scalar_grid"].items()})

    print("\n== V3 MC 校验 ==")
    for k, v in out["V3_mc_check"].items():
        print(f"  {k}: mc={v['nis_mc']:.3f} analytic={v['nis_analytic']:.3f}")
    print("saved ->", od / "qr_invariance.json")


if __name__ == "__main__":
    main()
