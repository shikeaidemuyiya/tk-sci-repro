# -*- coding: utf-8 -*-
"""EuRoC 多序列数据质检与对齐（复用 MH_01 的流程；新增逐序列陀螺零偏估计）。

每个序列划为若干个 30 s 不重叠窗口：前 2 窗用于标定，其余窗口用于测试（独立 cluster）。
用法：python pilot/euroc_prep_multiseq.py --seq MH02 --force
输出：D:\\trae-workspace\\data\\euroc\\processed\\{seq}_prep.npz
      results/euroc/multiseq/{seq}/prep_info.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.euroc_data import (load_raw, fit_window_vi, fit_window_r0_fixed_g,
                            estimate_acc_noise, DATA_DIR, SIGMA_MEAS)
from src.eskf import GRAV

WIN_S = 30.0
N_CAL = 2


def estimate_bg(t_imu, gyro, acc, t_gt, pos_gt, t_start, n_cal=N_CAL, win_s=WIN_S):
    t0 = time.time()
    sel = (t_imu >= t_start) & (t_imu <= t_start + 1.0)
    gm = np.median(gyro[sel], axis=0)
    bg0 = gm if np.linalg.norm(gm) < 0.3 else np.zeros(3)
    print(f"[bg] init guess (first 1 s median) = {bg0.round(5)} norm={np.linalg.norm(bg0):.4f}")
    cnt = {"n": 0}

    def obj(bg):
        cnt["n"] += 1
        tot = 0.0
        for i in range(n_cal):
            w0, w1 = t_start + i * win_s, t_start + (i + 1) * win_s
            o = fit_window_vi(t_imu, gyro, acc, t_gt, pos_gt, w0, w1, bg)
            tot += o["res_rms"] ** 2
        if cnt["n"] % 10 == 0:
            print(f"[bg] eval {cnt['n']:3d} bg={np.round(bg,5)} obj={tot:.5f} "
                  f"({time.time()-t0:.1f}s)", flush=True)
        return tot

    simplex = np.vstack([bg0, bg0 + [0.02, 0, 0], bg0 + [0, 0.02, 0], bg0 + [0, 0, 0.02]])
    sol = minimize(obj, bg0, method="Nelder-Mead",
                   options={"initial_simplex": simplex, "xatol": 2e-4, "fatol": 1e-5,
                            "maxiter": 100})
    bg = np.asarray(sol.x, float)
    print(f"[bg] optimize done: bg={bg.round(5)} obj={sol.fun:.5f} nit={sol.nit} "
          f"nfev={sol.nfev} ({time.time()-t0:.1f}s)", flush=True)
    return bg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True, help="短名，如 MH02 / MH03 / V101")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    seq = args.seq
    od = ROOT / "results" / "euroc" / "multiseq" / seq
    od.mkdir(parents=True, exist_ok=True)
    info_path = od / "prep_info.json"
    prep_path = DATA_DIR / f"{seq}_prep.npz"
    if info_path.exists() and prep_path.exists() and not args.force:
        print("[prep] exists -> skip", info_path)
        return

    t_imu, gyro, acc, t_gt, pos_gt = load_raw(seq)
    gap_info = None
    dt_gt = np.diff(t_gt)
    gap_idx = np.where(dt_gt > 0.2)[0]
    if len(gap_idx) > 0:
        from scipy.interpolate import PchipInterpolator
        dt_med = float(np.median(dt_gt))
        t_u = np.arange(t_gt[0], t_gt[-1], dt_med)
        p_u = PchipInterpolator(t_gt, pos_gt, axis=0)(t_u)
        gap_info = {"method": "pchip",
                    "n_gaps_gt_0.2s": int(len(gap_idx)),
                    "missing_s_gt_0.2s": float(dt_gt[gap_idx].sum()),
                    "orig_n": int(len(t_gt)), "filled_n": int(len(t_u)),
                    "filled_dt_ms": float(dt_med * 1e3)}
        print(f"[prep] WARNING: gt has {len(gap_idx)} gaps >0.2s "
              f"(missing {dt_gt[gap_idx].sum():.1f}s); PCHIP gap-filling to uniform "
              f"{dt_med*1e3:.1f} ms grid (n={len(t_u)})", flush=True)
        t_gt, pos_gt = t_u, p_u
    t_start = float(t_imu[0])
    dur = float(t_imu[-1] - t_imu[0])
    n_win = int(np.floor(dur / WIN_S))
    if n_win < 4:
        raise SystemExit(f"sequence too short for 2 cal + >=2 test windows: dur={dur:.1f}s n_win={n_win}")
    cal_wins = list(range(N_CAL))
    test_wins = list(range(N_CAL, n_win))
    print(f"[prep] {seq}: dur={dur:.2f}s n_win={n_win} cal={cal_wins} test={test_wins}")

    dt_i = np.diff(t_imu)
    dt_g = np.diff(t_gt)
    stats = {
        "seq": seq,
        "n_win": n_win, "cal_wins": cal_wins, "test_wins": test_wins,
        "imu": {"n": int(len(t_imu)), "t0": float(t_imu[0]), "t1": float(t_imu[-1]),
                "dur_s": dur, "dt_med_ms": float(np.median(dt_i) * 1e3),
                "dt_std_ms": float(np.std(dt_i) * 1e3),
                "gyro_abs_med": float(np.median(np.linalg.norm(gyro, axis=1))),
                "gyro_abs_max": float(np.max(np.linalg.norm(gyro, axis=1))),
                "acc_norm_med": float(np.median(np.linalg.norm(acc, axis=1))),
                "acc_norm_std": float(np.std(np.linalg.norm(acc, axis=1)))},
        "gt": {"n": int(len(t_gt)), "t0": float(t_gt[0]), "t1": float(t_gt[-1]),
               "dt_med_ms": float(np.median(dt_g) * 1e3),
               "pos_range": np.ptp(pos_gt, axis=0).tolist(),
               "pos_std": np.std(pos_gt, axis=0).tolist()},
    }
    sa, sg = estimate_acc_noise(t_imu, gyro, acc)
    stats["noise_est_per_sample"] = {"acc_std": sa.tolist(), "gyro_std": sg.tolist()}
    print("[prep] noise per-sample acc:", sa.round(5), " gyro:", sg.round(6))

    # 1) 陀螺零偏（前 2 个标定窗联合拟合）
    bg = estimate_bg(t_imu, gyro, acc, t_gt, pos_gt, t_start, n_cal=len(cal_wins))

    # 2) 各窗速度增量拟合 R0 与有效重力 c（Leica 系）
    fits, cs = {}, []
    for i in range(n_win):
        w0, w1 = t_start + i * WIN_S, t_start + (i + 1) * WIN_S
        o = fit_window_vi(t_imu, gyro, acc, t_gt, pos_gt, w0, w1, bg)
        fits[i] = o
        cs.append(o["c"] / np.linalg.norm(o["c"]))
        print(f"[prep] W{i} VI-fit: res_v={o['res_rms']:.4f} m/s |c|={np.linalg.norm(o['c']):.3f} "
              f"c={o['c'].round(3)}", flush=True)
    c_dir = np.mean(cs, axis=0)
    c_dir /= np.linalg.norm(c_dir)
    g_est = c_dir * 9.81
    gn = g_est / np.linalg.norm(g_est)
    gt_vec = GRAV / np.linalg.norm(GRAV)
    axis = np.cross(gn, gt_vec)
    s_ = np.linalg.norm(axis)
    c_ = float(np.clip(np.dot(gn, gt_vec), -1.0, 1.0))
    R_align = Rot.from_rotvec(axis / s_ * np.arctan2(s_, c_)).as_matrix() if s_ > 1e-9 else np.eye(3)
    tilt_deg = float(np.degrees(np.arccos(c_)))
    pos_al = pos_gt @ R_align.T
    print(f"[prep] g_est(Leica)={g_est.round(3)} |g|={np.linalg.norm(g_est):.3f} "
          f"tilt_from_z={tilt_deg:.2f} deg")

    # 3) 对齐后各窗固定 g 重拟 R0
    wins = {}
    for i in range(n_win):
        w0, w1 = t_start + i * WIN_S, t_start + (i + 1) * WIN_S
        o = fit_window_r0_fixed_g(t_imu, gyro, acc, t_gt, pos_al, w0, w1, bg, g_world=GRAV)
        wins[f"W{i}"] = {"w0": w0, "w1": w1,
                         "R0_rotvec": Rot.from_matrix(o["R0"]).as_rotvec().tolist(),
                         "res_v": o["res_rms"], "dv_rms": o["dv_rms"],
                         "res_acc": o["res_rms"] / 0.5}
        print(f"[prep] W{i} aligned-fit: res_v={o['res_rms']:.4f} ({o['res_rms']/0.5:.2f} m/s^2) "
              f"dv_rms={o['dv_rms']:.3f}", flush=True)

    if gap_info is not None:
        stats["gt"]["gap_fill"] = gap_info
    stats["gravity"] = {"g_est_leica": g_est.tolist(), "tilt_deg": tilt_deg,
                        "R_align_rotvec": Rot.from_matrix(R_align).as_rotvec().tolist()}
    stats["bg_global"] = bg.tolist()
    stats["windows"] = wins
    stats["t_start"] = t_start
    stats["sigma_meas_m"] = SIGMA_MEAS
    np.savez_compressed(prep_path, t_imu=t_imu, gyro=gyro, acc=acc,
                        t_gt=t_gt, pos_al=pos_al, R_align=R_align, bg=bg)
    with open(info_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("[prep] saved ->", info_path, prep_path)


if __name__ == "__main__":
    main()
