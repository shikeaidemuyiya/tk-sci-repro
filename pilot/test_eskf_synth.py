"""ESKF 实现自检：合成 3D 运动（已知真值）上验证一致性（NIS≈3、ANEES≈3）。"""
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.eskf import (GRAV, NOISE, quat_exp, quat_mul, quat_to_R, R_to_quat,
                      simulate_eskf, make_P0)


def build_synth(seed=0, T=10.0, dt=0.005, decim=2, meas_every=5,
                a_sig=0.05, noise_scale=1.0, q_scale=1.0):
    rng = np.random.default_rng(seed)
    K = int(T / dt) + 1
    t = np.arange(K) * dt
    # 真值运动
    w_b = np.array([0.05, -0.03, 0.2])
    q = np.array([1.0, 0, 0, 0.0])
    p = np.array([0.0, 0.0, 0.0])
    v = np.array([0.2, 0.0, 0.1])
    P_true = np.empty((K, 3)); V_true = np.empty((K, 3)); Q_true = np.empty((K, 4))
    G_true = np.empty((K, 3)); F_true = np.empty((K, 3))
    sa = NOISE["acc_n"] / np.sqrt(dt) * noise_scale
    sg = NOISE["gyr_n"] / np.sqrt(dt) * noise_scale
    for j in range(K):
        P_true[j], V_true[j], Q_true[j] = p, v, q
        R = quat_to_R(q)
        a_w = np.array([0.5 * np.sin(0.5 * t[j]), 0.3 * np.cos(0.7 * t[j]),
                        0.2 * np.sin(0.9 * t[j])])
        f_b = R.T @ (a_w - GRAV)
        F_true[j] = f_b
        G_true[j] = w_b
        if j < K - 1:
            p = p + v * dt + 0.5 * a_w * dt * dt
            v = v + a_w * dt
            q = quat_mul(q, quat_exp(w_b * dt))
            q /= np.linalg.norm(q)
    gyro = G_true + rng.standard_normal(G_true.shape) * sg
    acc = F_true + rng.standard_normal(F_true.shape) * sa
    # 降采样网格
    gi = np.arange(0, K, decim)
    tg, gg, ag = t[gi], gyro[gi], acc[gi]
    idx_meas = np.arange(meas_every, len(tg), meas_every)
    tm = tg[idx_meas]
    # 真值位置插值到量测时刻
    jj = gi[idx_meas]
    z_true = P_true[jj]
    z = z_true + rng.standard_normal(z_true.shape) * a_sig
    return {"t": tg, "gyro": gg, "acc": ag, "idx_meas": idx_meas, "z": z,
            "z_true": z_true, "p0": P_true[0], "v0": V_true[0],
            "q0": Q_true[0], "t0_idx": len(idx_meas) // 2,
            "t0_time": float(tm[len(idx_meas) // 2])}


if __name__ == "__main__":
    tr = build_synth(seed=1)
    out = simulate_eskf(tr, R0_diag=np.full(3, 0.05 ** 2),
                        fixed_log_q=0.0, fixed_log_r=0.0)
    err = out["pos_est"] - tr["z_true"]
    n = len(err)
    rmse = np.sqrt(np.mean(np.sum(err ** 2, axis=1)))
    print(f"n_meas={n} rmse={rmse:.4f} m  maxerr={np.linalg.norm(err, axis=1).max():.4f}")
    d = out["d"][5:]
    print(f"NIS mean={d.mean():.3f} (expect ~3)  median={np.median(d):.3f}  frac>chi2_3_95={np.mean(d > 7.815):.3f}")
    # ANEES position
    nees = []
    for k in range(5, n):
        e = err[k]
        nees.append(float(e @ np.linalg.solve(out["P_pos"][k], e)) / 3.0)
    print(f"ANEES pos mean={np.mean(nees):.3f} (expect ~1)")
    # 尺度/轴检查：不同噪声水平下 NIS 应随真实噪声放大
    for ns in (1.0, 2.0, 3.0):
        tr2 = build_synth(seed=2, noise_scale=ns)
        o2 = simulate_eskf(tr2, R0_diag=np.full(3, 0.05 ** 2),
                           fixed_log_q=0.0, fixed_log_r=0.0)
        print(f"noise_scale={ns}: NIS mean={o2['d'][5:].mean():.2f} "
              f"rmse={np.sqrt(np.mean(np.sum((o2['pos_est']-tr2['z_true'])**2,1))):.4f}")
    # 门控接入冒烟测试
    from src.gate.conformal import BlockConformalGate
    g = BlockConformalGate(m=3, W=20, burn_in=1, gate_only=True)
    g.s_init = 1.0
    g.calibrate([np.full(10, 3.0)], c0_fixed=3.0)
    o3 = simulate_eskf(tr, R0_diag=np.full(3, 0.05 ** 2), gate=g, gate_only=True)
    print(f"gate smoke: pos0={o3['pos_est'][0]} blocks={len(o3['blocks'])} "
          f"last_state={o3['blocks'][-1]['state'] if o3['blocks'] else None}")
