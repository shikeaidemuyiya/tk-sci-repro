"""EuRoC MH_01 数据质检与对齐（速度增量法，含陀螺零偏/重力对齐）。

输出：results/euroc/prep_info.json, D:\\trae-workspace\\data\\euroc\\processed\\MH01_prep.npz
"""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.euroc_data import (load_raw, fit_window_vi, fit_window_r0_fixed_g,
                            estimate_acc_noise, N_WIN, WIN_S, DATA_DIR, SIGMA_MEAS)
from src.eskf import GRAV

# 由 diag_euroc_align5 的联合拟合（R0+bg+ba，6 窗平均）得到的陀螺零偏先验
BG_GLOBAL = np.array([-0.006, 0.021, 0.080])


def main():
    od = ROOT / "results" / "euroc"
    od.mkdir(parents=True, exist_ok=True)
    t_imu, gyro, acc, t_gt, pos_gt = load_raw()
    dt_i = np.diff(t_imu)
    dt_g = np.diff(t_gt)
    stats = {
        "imu": {"n": int(len(t_imu)), "t0": float(t_imu[0]), "t1": float(t_imu[-1]),
                "dur_s": float(t_imu[-1] - t_imu[0]),
                "dt_med_ms": float(np.median(dt_i) * 1e3),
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
    print("[prep] imu:", json.dumps(stats["imu"], ensure_ascii=False))
    print("[prep] gt:", json.dumps(stats["gt"], ensure_ascii=False))
    print("[prep] noise per-sample acc:", sa.round(5), " gyro:", sg.round(6))

    t_start = float(t_imu[0])
    bg = BG_GLOBAL.copy()
    # 1) 各窗速度增量拟合 R0 与有效重力 c（Leica 系）
    fits = {}
    cs = []
    for i in range(N_WIN):
        w0, w1 = t_start + i * WIN_S, t_start + (i + 1) * WIN_S
        o = fit_window_vi(t_imu, gyro, acc, t_gt, pos_gt, w0, w1, bg)
        fits[i] = o
        cs.append(o["c"] / np.linalg.norm(o["c"]))
        print(f"[prep] W{i} VI-fit: res_v={o['res_rms']:.4f} m/s ({o['res_rms']/0.5:.2f} m/s^2) "
              f"dv_rms={o['dv_rms']:.3f} |c|={np.linalg.norm(o['c']):.3f} "
              f"c={o['c'].round(3)} rv={Rot.from_matrix(o['R0']).as_rotvec().round(3)}")
    c_dir = np.mean(cs, axis=0)
    c_dir /= np.linalg.norm(c_dir)
    g_est = c_dir * 9.81
    # 2) 将 Leica 系旋转到重力对齐系（g -> [0,0,-9.81]）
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
    for i in range(N_WIN):
        w0, w1 = t_start + i * WIN_S, t_start + (i + 1) * WIN_S
        o = fit_window_r0_fixed_g(t_imu, gyro, acc, t_gt, pos_al, w0, w1, bg, g_world=GRAV)
        wins[f"W{i}"] = {"w0": w0, "w1": w1,
                         "R0_rotvec": Rot.from_matrix(o["R0"]).as_rotvec().tolist(),
                         "res_v": o["res_rms"], "dv_rms": o["dv_rms"],
                         "res_acc": o["res_rms"] / 0.5}
        print(f"[prep] W{i} aligned-fit: res_v={o['res_rms']:.4f} ({o['res_rms']/0.5:.2f} m/s^2) "
              f"dv_rms={o['dv_rms']:.3f} rv={Rot.from_matrix(o['R0']).as_rotvec().round(3)}")
    stats["gravity"] = {"g_est_leica": g_est.tolist(), "tilt_deg": tilt_deg,
                        "R_align_rotvec": Rot.from_matrix(R_align).as_rotvec().tolist()}
    stats["bg_global"] = bg.tolist()
    stats["windows"] = wins
    stats["t_start"] = t_start
    stats["sigma_meas_m"] = SIGMA_MEAS

    np.savez_compressed(DATA_DIR / "MH01_prep.npz",
                        t_imu=t_imu, gyro=gyro, acc=acc,
                        t_gt=t_gt, pos_al=pos_al,
                        R_align=R_align, bg=bg)
    with open(od / "prep_info.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print("[prep] saved ->", od / "prep_info.json")


if __name__ == "__main__":
    main()
