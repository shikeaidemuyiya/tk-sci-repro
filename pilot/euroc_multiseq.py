# -*- coding: utf-8 -*-
"""EuRoC 多序列稳健性补测：逐序列标定 + 核心场景/剂量曲线评估（断点续跑）。

对每个新序列（MH02 / MH03 / V101）：
  1) 用标定窗（前 2 个 30 s 窗 × 6 种子）标定 q_scale（块中位 NIS≈m=3）与 gate_only；
  2) 测试窗（其余 30 s 窗 × 6 种子）评估 nom / qr 与 R/Q 剂量曲线
     {r2x,r3x,r5x,r8x,q2x,q3x,q5x,q10x}，方法 = kf_bias / t0_gateonly / oracle_drift。

用法：python pilot/euroc_multiseq.py --seq MH02 [--force]
输出：results/euroc/multiseq/{seq}/calib.json 与 eval_{scenario}.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))

from src.euroc_data import (DATA_DIR, W, WIN_S, SEEDS_CAL, SEEDS_TEST,
                            build_trial_base, add_measurement_noise)
from src.gate.conformal import BlockConformalGate
import run_euroc_audit as RA

MULTI_OUT = ROOT / "results" / "euroc" / "multiseq"
SCEN = ["nom", "qr", "r2x", "r3x", "r5x", "r8x", "q2x", "q3x", "q5x", "q10x"]
SEQ_OFF = {"MH02": 31000, "MH03": 62000, "V101": 93000}


def get_bases(seq):
    info = json.load(open(MULTI_OUT / seq / "prep_info.json", encoding="utf-8"))
    p = np.load(DATA_DIR / f"{seq}_prep.npz")
    t_imu, gyro, acc, t_gt, pos_al = p["t_imu"], p["gyro"], p["acc"], p["t_gt"], p["pos_al"]
    bases = {}
    t_start = float(info["t_start"])
    bg0 = np.asarray(info["bg_global"], float)
    for i in range(int(info["n_win"])):
        w0, w1 = t_start + i * WIN_S, t_start + (i + 1) * WIN_S
        R0 = Rot.from_rotvec(info["windows"][f"W{i}"]["R0_rotvec"]).as_matrix()
        bases[i] = build_trial_base(t_imu, gyro, acc, t_gt, pos_al, {"R0": R0}, w0, w1, bg0=bg0)
    return bases, info


def trial_seed(seq, kind_i, win, s):
    return RA.BASE_SEED + SEQ_OFF[seq] + 1000 * kind_i + 100 * win + s


def make_cal_trials(bases, cal_wins, seq):
    out = []
    for i in range(len(cal_wins) * SEEDS_CAL):
        w = cal_wins[i % len(cal_wins)]
        s = i // len(cal_wins)
        out.append(add_measurement_noise(bases[w], trial_seed(seq, 0, w, s), kind="nom"))
    return out


def make_trials(bases, kind, test_wins, qc, seq):
    ki = SCEN.index(kind)
    out = []
    for w in test_wins:
        sr = RA.sigma_acc_ref(bases[w], qc)
        for s in range(SEEDS_TEST):
            seed = trial_seed(seq, ki, w, s)
            out.append(add_measurement_noise(bases[w], seed, kind=kind, sigma_acc_ref=sr))
    return out


def oracle_for(kind):
    if kind == "nom":
        return (0.0, float(np.log(2.0)))
    if kind == "qr":
        return (float(np.log(3.0)), float(np.log(6.0)))
    if kind.startswith("r") and kind.endswith("x"):
        return (0.0, float(np.log(2.0 * float(kind[1:-1]))))
    if kind.startswith("q") and kind.endswith("x"):
        return (float(np.log(float(kind[1:-1]))), float(np.log(2.0)))
    raise ValueError(kind)


def make_t0(calib):
    go = calib["gate_only"]
    g = BlockConformalGate(RA.M_EU, W=W, alpha1=RA.ALPHA1, alpha2=RA.ALPHA2,
                           k_persist=RA.K_PERSIST, h_recover=RA.H_RECOVER, eta=RA.ETA,
                           gate_only=True, burn_in=RA.BURN_IN)
    g.s_init = float(go["s_init"])
    g.c0 = float(go["c0"])
    g.q_hi1, g.q_hi2, g.q_lo1, g.q_lo2 = [float(x) for x in go["q"]]
    g.reset()
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq", required=True)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--scen", default="", help="comma separated subset (debug)")
    args = ap.parse_args()
    seq = args.seq
    sd = MULTI_OUT / seq
    sd.mkdir(parents=True, exist_ok=True)
    bases, info = get_bases(seq)
    n_win = int(info["n_win"])
    cal_wins = [int(x) for x in info["cal_wins"]]
    test_wins = [int(x) for x in info["test_wins"]]
    print(f"[ms] {seq}: n_win={n_win} cal={cal_wins} test={test_wins} N={ {k: v['N'] for k, v in bases.items()} }", flush=True)

    ck = sd / "calib.json"
    if ck.exists() and not args.force:
        calib = json.load(open(ck, encoding="utf-8"))
        print("[ms] loaded calib", ck, flush=True)
    else:
        t0 = time.time()
        cal_trials = make_cal_trials(bases, cal_wins, seq)
        qc, rows_q = RA.calibrate_q_scale(cal_trials)
        gate_only, hist_only, rows_s = RA.calibrate_gate_only_fair(cal_trials, qc)
        calib = {"seq": seq, "n_win": n_win, "cal_wins": cal_wins, "test_wins": test_wins,
                 "q_scale": qc, "q_search": rows_q,
                 "gate_only": {"s_init": gate_only.s_init, "c0": gate_only.c0,
                               "q": gate_only.thresholds().tolist(), "hist": hist_only,
                               "s_search": rows_s}}
        with open(ck, "w", encoding="utf-8") as f:
            json.dump(RA.sanitize(calib), f, ensure_ascii=False, indent=2)
        print(f"[ms] calibration saved ({time.time()-t0:.1f}s) q_scale={qc} "
              f"s_init={gate_only.s_init} c0={gate_only.c0:.3f} q={[round(x,3) for x in gate_only.thresholds()]}", flush=True)

    qc = float(calib["q_scale"])
    scen = SCEN if not args.scen else args.scen.split(",")
    for kind in scen:
        ek = sd / f"eval_{kind}.json"
        if ek.exists() and not args.force:
            print(f"[ms] {kind} exists -> skip", flush=True)
            continue
        t1 = time.time()
        trials = make_trials(bases, kind, test_wins, qc, seq)
        res = {
            "kf_bias": RA.collect_method(trials, q_noise_scale=qc, fixed_log_q=0.0, fixed_log_r=0.0),
            "t0_gateonly": RA.collect_method(trials, q_noise_scale=qc, gate=make_t0(calib), gate_only=True),
        }
        oq, orv = oracle_for(kind)
        res["oracle_drift"] = RA.collect_method(trials, q_noise_scale=qc, fixed_log_q=oq, fixed_log_r=orv)
        with open(ek, "w", encoding="utf-8") as f:
            json.dump(RA.sanitize(res), f, ensure_ascii=False, indent=2)
        a = res["kf_bias"]["rmse_win"]; b = res["t0_gateonly"]["rmse_win"]; c = res["oracle_drift"]["rmse_win"]
        print(f"[ms] {seq}/{kind} {time.time()-t1:.1f}s | kf={a:.4f} T0={b:.4f} oracle={c:.4f} | "
              f"T0-kf={(b/a-1)*100:+.2f}% hr={(a-c)/a*100:.2f}% fb={res['t0_gateonly'].get('fb', float('nan')):.3f}",
              flush=True)


if __name__ == "__main__":
    main()
