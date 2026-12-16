"""EuRoC 真实 IMU 上 ESKF 冒烟测试：一致性/耗时/位置误差。"""
import sys, json, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))

from src.euroc_data import (build_trial_base, add_measurement_noise, N_WIN, WIN_S,
                            CAL_WINS, TEST_WINS, DATA_DIR, R_NOM_FRAC, SIGMA_MEAS, W)
from src.eskf import simulate_eskf
import run_euroc_audit as RA


def main():
    bases = RA.get_bases()
    print("bases N:", {k: v["N"] for k, v in bases.items()},
          "t0_idx:", {k: v["t0_idx"] for k, v in bases.items()})
    tr = add_measurement_noise(bases[4], 12345, kind="nom")
    t0 = time.time()
    out = simulate_eskf(tr, RA.R0_DIAG, fixed_log_q=0.0,
                        fixed_log_r=float(np.log(2.0)), q_noise_scale=1.0)
    dt = time.time() - t0
    err = out["pos_est"] - tr["z_true"]
    nrm = np.linalg.norm(err, axis=1)
    d = out["d"]
    print(f"runtime={dt*1000:.0f} ms  N={len(d)}")
    print(f"pos err: rmse={np.sqrt(np.mean(nrm**2)):.4f} max={nrm.max():.4f} "
          f"err[start]={nrm[0]:.3f} err[20]={nrm[20]:.3f} err[100]={nrm[100]:.4f} err[end]={nrm[-1]:.4f}")
    print(f"NIS: mean={d.mean():.2f} median={np.median(d):.2f} p95={np.percentile(d,95):.2f} "
          f"frac>7.81={np.mean(d>7.815):.3f}")
    print("d first 12:", d[:12].round(2))
    # 窗口统计
    m = RA.traj_metrics(out, tr)
    print("metrics:", {k: round(v, 4) for k, v in m.items()})
    # 不同 q_noise_scale
    for qc in (0.25, 1.0, 4.0, 16.0):
        o = simulate_eskf(tr, RA.R0_DIAG, fixed_log_q=0.0,
                          fixed_log_r=float(np.log(2.0)), q_noise_scale=qc)
        dd = o["d"]
        e = np.linalg.norm(o["pos_est"] - tr["z_true"], axis=1)
        print(f"qc={qc:5.2f}: NIS med={np.median(dd):.2f} mean={dd.mean():.2f} "
              f"rmse={np.sqrt(np.mean(e**2)):.4f}")


if __name__ == "__main__":
    main()
