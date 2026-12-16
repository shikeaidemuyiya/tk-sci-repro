"""EuRoC MH_01 半实测 ESKF 审计（阶段化/断点续跑）。

阶段：cal（q 标定 + gate_only 公平标定 + 各档网络训练与门控标定）→ eval（7 场景 × 方法）。
用法：
  python pilot/run_euroc_audit.py --stage all [--quick]
  python pilot/run_euroc_audit.py --stage eval [--force]
"""
import sys
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))

from src.euroc_data import (DATA_DIR, MEAS_DT, W, WIN_S, T0_S, N_WIN, CAL_WINS, TEST_WINS,
                            SEEDS_CAL, SEEDS_TEST, SIGMA_MEAS, R_NOM_FRAC,
                            build_trial_base, add_measurement_noise, add_random_drift)
from src.eskf import simulate_eskf, NOISE
from src.models.mlp_prior import MLPPriorDim, NetWrap
from src.gate.conformal import BlockConformalGate
from run_hardening import tost_block, holm

OUT = ROOT / "results" / "euroc"
OUT.mkdir(parents=True, exist_ok=True)
MODEL_DIR = OUT / "models"
MODEL_DIR.mkdir(exist_ok=True)

M_EU = 3
L_PRIOR = 20
BASE_SEED = 20261216
R0_DIAG = np.full(M_EU, R_NOM_FRAC * SIGMA_MEAS ** 2)      # 0.5 * sigma_true^2
SCEN = ["nom", "r3x", "r5x", "rheavy", "hstep", "q3x", "qr"]
ORACLE = {
    "nom": (0.0, float(np.log(2.0))),
    "r3x": (0.0, float(np.log(6.0))),
    "r5x": (0.0, float(np.log(10.0))),
    "rheavy": (0.0, float(np.log(2.0))),
    "hstep": (0.0, [float(np.log(8.0)), float(np.log(2.0)), float(np.log(2.0))]),
    "q3x": (float(np.log(3.0)), float(np.log(2.0))),
    "qr": (float(np.log(3.0)), float(np.log(6.0))),
}
TIERS = [("T1", 8), ("T3", 32), ("T4", 64), ("T8", 256)]
ALPHA1, ALPHA2, K_PERSIST, H_RECOVER, ETA, BURN_IN = 0.10, 0.02, 2, 2, 0.5, 1


# ------------------------------------------------------------------ 数据
def get_bases():
    info = json.load(open(OUT / "prep_info.json", encoding="utf-8"))
    p = np.load(DATA_DIR / "MH01_prep.npz")
    t_imu, gyro, acc, t_gt, pos_al = p["t_imu"], p["gyro"], p["acc"], p["t_gt"], p["pos_al"]
    bases = {}
    t_start = float(info["t_start"])
    bg0 = np.asarray(info["bg_global"], float)
    for i in range(N_WIN):
        w0, w1 = t_start + i * WIN_S, t_start + (i + 1) * WIN_S
        R0 = Rot.from_rotvec(info["windows"][f"W{i}"]["R0_rotvec"]).as_matrix()
        bases[i] = build_trial_base(t_imu, gyro, acc, t_gt, pos_al, {"R0": R0}, w0, w1, bg0=bg0)
    return bases


def trial_seed(kind_i, win, s):
    return BASE_SEED + 1000 * kind_i + 100 * win + s


def sigma_acc_ref(base, qc):
    """标定后名义 Q 在每 IMU 网格样本上的等效加速度 std。"""
    dt_grid = float(np.median(np.diff(base["t"])))
    return float(np.sqrt(qc) * NOISE["acc_n"] / np.sqrt(dt_grid))


def make_scenario_trials(bases, kind, wins, seeds, qc):
    ki = SCEN.index(kind)
    out = []
    for w in wins:
        sr = sigma_acc_ref(bases[w], qc)
        for s in seeds:
            out.append(add_measurement_noise(bases[w], trial_seed(ki, w, s),
                                             kind=kind, sigma_acc_ref=sr))
    return out


# ------------------------------------------------------------------ 标定工具
def block_series(d, burn=BURN_IN):
    """把 NIS 序列切成 W 长块，去掉 burn_in 预热块（与门控判决口径一致）。"""
    nb = len(d) // W
    Ts = np.array([float(np.mean(d[b * W:(b + 1) * W])) for b in range(nb)], float)
    return Ts[burn:]


def calibrate_q_scale(cal_trials, cand=(1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0)):
    """选 q_noise_scale 使名义（R 已校正到真值 log2）monitor-only 的块均值中位数 ≈ m=3。"""
    rows = []
    for qc in cand:
        Ts = []
        for tr in cal_trials:
            out = simulate_eskf(tr, R0_DIAG, fixed_log_q=0.0,
                                fixed_log_r=float(np.log(2.0)), q_noise_scale=qc)
            Ts.append(block_series(out["d"]))
        v = float(np.median(np.concatenate(Ts)))
        rows.append({"q_scale": qc, "median_blockNIS": v})
        print(f"[cal] q_scale={qc:6.2f} median_blockNIS={v:.3f}")
    best = min(rows, key=lambda r: abs(r["median_blockNIS"] - M_EU))
    print(f"[cal] -> q_scale={best['q_scale']} (median={best['median_blockNIS']:.3f})")
    return float(best["q_scale"]), rows


def calibrate_gate_only_fair(cal_trials, qc, search=(1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5),
                             n_passes=3):
    rows = []
    for s in search:
        Ts = []
        for tr in cal_trials:
            out = simulate_eskf(tr, R0_DIAG, fixed_log_q=0.0, fixed_log_r=float(np.log(s)),
                                q_noise_scale=qc)
            Ts.append(block_series(out["d"]))
        v = float(np.median(np.concatenate(Ts)))
        rows.append({"s": s, "median_blockNIS": v})
        print(f"[cal] s_init={s:.2f} median_blockNIS={v:.3f}")
    best = min(rows, key=lambda r: abs(r["median_blockNIS"] - M_EU))
    s_init = float(best["s"])
    print(f"[cal] -> s_init={s_init} (median={best['median_blockNIS']:.3f})")

    gate = BlockConformalGate(M_EU, W=W, alpha1=ALPHA1, alpha2=ALPHA2,
                              k_persist=K_PERSIST, h_recover=H_RECOVER, eta=ETA,
                              gate_only=True, burn_in=BURN_IN)
    gate.s_init = s_init
    gate.reset()
    blocks = []
    for tr in cal_trials:
        out = simulate_eskf(tr, R0_DIAG, fixed_log_q=0.0, fixed_log_r=float(np.log(s_init)),
                            q_noise_scale=qc)
        blocks.append(block_series(out["d"]))
    gate.calibrate(blocks)
    hist = [{"pass": 0, "c0": gate.c0, "s_init": s_init,
             "q": gate.thresholds().tolist()}]
    for p in range(1, n_passes + 1):
        gate.reset()
        blocks = []
        for tr in cal_trials:
            out = simulate_eskf(tr, R0_DIAG, gate=gate, gate_only=True, q_noise_scale=qc)
            blocks.append(np.array([b["T"] for b in out["blocks"]], float))
        c0_fix = gate.c0
        gate.calibrate(blocks, c0_fixed=c0_fix)
        hist.append({"pass": p, "c0": gate.c0, "q": gate.thresholds().tolist()})
        print(f"[cal] gate_only pass {p} c0={gate.c0:.3f} q={[round(x,3) for x in gate.thresholds()]}")
    gate.reset()
    return gate, hist, rows


def calibrate_net_gate(cal_trials, qc, nw, n_passes=3):
    gate = BlockConformalGate(M_EU, W=W, alpha1=ALPHA1, alpha2=ALPHA2,
                              k_persist=K_PERSIST, h_recover=H_RECOVER, eta=ETA,
                              gate_only=False, burn_in=BURN_IN)
    blocks = []
    for tr in cal_trials:
        out = simulate_eskf(tr, R0_DIAG, net=nw, q_noise_scale=qc)
        blocks.append(block_series(out["d"]))
    gate.calibrate(blocks)
    c0_fix = gate.c0
    hist = [{"pass": 1, "c0": c0_fix, "q": gate.thresholds().tolist()}]
    for p in range(2, n_passes + 1):
        gate.reset()
        blocks = []
        for tr in cal_trials:
            out = simulate_eskf(tr, R0_DIAG, net=nw, gate=gate, q_noise_scale=qc)
            blocks.append(np.array([b["T"] for b in out["blocks"]], float))
        gate.calibrate(blocks, c0_fixed=c0_fix)
        hist.append({"pass": p, "c0": c0_fix, "q": gate.thresholds().tolist()})
    gate.reset()
    return gate, hist


# ------------------------------------------------------------------ 学习先验（监督式）
def collect_train_data(bases, qc, seed0=7000, n_nom=12, n_rand=36):
    cal_wins = list(CAL_WINS)
    trials, lqs, lrs = [], [], []
    for i in range(n_nom):
        w = cal_wins[i % len(cal_wins)]
        sr = sigma_acc_ref(bases[w], qc)
        tr = add_measurement_noise(bases[w], seed0 + i, kind="nom", sigma_acc_ref=sr)
        N = tr["N"]
        trials.append(tr)
        lqs.append(np.zeros(N))
        lrs.append(np.full((N, M_EU), np.log(2.0)))
    for i in range(n_rand):
        w = cal_wins[i % len(cal_wins)]
        sr = sigma_acc_ref(bases[w], qc)
        tr, lq, lr = add_random_drift(bases[w], seed0 + 100 + i, sigma_acc_ref=sr)
        trials.append(tr)
        lqs.append(lq)
        lrs.append(lr)
    Xs, Ys = [], []
    for tr, lq, lr in zip(trials, lqs, lrs):
        out = simulate_eskf(tr, R0_DIAG, fixed_log_q=0.0,
                            fixed_log_r=float(np.log(2.0)), q_noise_scale=qc)
        n = len(tr["idx_meas"])
        mask = np.zeros(n, bool)
        mask[L_PRIOR:] = True
        Xs.append(out["feat"][mask])
        Ys.append(np.column_stack([lq[mask], lr[mask]]))
    X = np.concatenate(Xs).astype(np.float64)
    Y = np.concatenate(Ys).astype(np.float64)
    return X, Y


def train_supervised(net, X, Y, epochs=120, lr=1e-3, wd=1e-4, seed=0, bs=512):
    torch.manual_seed(seed)
    Xt = torch.tensor(X, dtype=torch.float64)
    Yt = torch.tensor(Y, dtype=torch.float64)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    n = len(Xt)
    t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n)
        tot = 0.0
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            opt.zero_grad()
            lq, lr = net(Xt[idx].reshape(-1, L_PRIOR, M_EU))
            pred = torch.cat([lq[:, None], lr], dim=1)
            loss = ((pred - Yt[idx]) ** 2).mean()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        if ep % 30 == 0 or ep == 1:
            print(f"[train] ep {ep:3d} mse={tot/n:.4f}")
    net.eval()
    return net, time.time() - t0


# ------------------------------------------------------------------ 评估
def rmse_seg(err):
    return float(np.sqrt(np.mean(np.sum(err ** 2, axis=1)))) if len(err) else float("nan")


def anees_seg(err, P):
    v = [float(err[k] @ np.linalg.solve(P[k], err[k])) / M_EU for k in range(len(err))]
    return float(np.mean(v))


def traj_metrics(out, tr):
    err = out["pos_est"] - tr["z_true"]
    N = len(err)
    t0 = tr["t0_idx"]
    wins = {"trans": (t0, t0 + 2 * W), "drift": (t0, N),
            "win": (t0 + 2 * W, t0 + 3 * W), "full": (W, N)}
    m = {}
    for k, (a, b) in wins.items():
        b = min(b, N)
        m[f"rmse_{k}"] = rmse_seg(err[a:b])
        m[f"anees_{k}"] = anees_seg(err[a:b], out["P_pos"][a:b])
    nrm = np.linalg.norm(err, axis=1)
    m["peak"] = float(nrm[t0:].max())
    return m


def collect_method(trials, **kw):
    rows = []
    blocks_all = []
    for tr in trials:
        out = simulate_eskf(tr, R0_DIAG, **kw)
        rows.append(traj_metrics(out, tr))
        blocks_all.append(out["blocks"])
    keys = list(rows[0].keys())
    agg = {k: float(np.mean([r[k] for r in rows])) for k in keys}
    agg.update({k + "_per_traj": [r[k] for r in rows] for k in keys})
    states = [b["state"] for bl in blocks_all for b in bl]
    if states:
        acts = [b["action"] for bl in blocks_all for b in bl]
        agg["mild"] = float(np.mean([bool(b.get("mild_flag", False)) for bl in blocks_all for b in bl]))
        agg["sev"] = float(np.mean([bool(b.get("severe_flag", False)) for bl in blocks_all for b in bl]))
        agg["fb"] = float(np.mean([s in ("severe", "recovery") for s in states]))
        agg["n_blocks"] = len(states)
        agg["act_ok"] = float(np.mean([a == "ok" for a in acts]))
        agg["act_correct"] = float(np.mean([a == "correct" for a in acts]))
        agg["act_fallback"] = float(np.mean([a == "fallback" for a in acts]))
        agg["scale_mean"] = float(np.mean([b.get("scale_mult", 1.0) for bl in blocks_all for b in bl]))
    return agg


def sanitize(o):
    if isinstance(o, dict):
        return {k: sanitize(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [sanitize(v) for v in o]
    if isinstance(o, (np.floating,)):
        o = float(o)
    if isinstance(o, float):
        return o if np.isfinite(o) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "cal", "eval"])
    ap.add_argument("--quick", action="store_true", help="少量 tier/场景冒烟")
    ap.add_argument("--force", action="store_true", help="重算已存在的 eval checkpoint")
    args = ap.parse_args()
    torch.set_num_threads(4)

    bases = get_bases()
    print("[main] bases built:", {k: v["N"] for k, v in bases.items()})
    cal_bases = [bases[w] for w in CAL_WINS]
    cal_trials = [add_measurement_noise(cal_bases[i % len(cal_bases)],
                                        trial_seed(0, CAL_WINS[i % len(cal_bases)], i // len(cal_bases)),
                                        kind="nom")
                  for i in range(len(CAL_WINS) * SEEDS_CAL)]
    print(f"[main] cal trials={len(cal_trials)} N={cal_trials[0]['N']}")

    ckpt_cal = OUT / "ckpt_calib.json"
    tiers = TIERS if not args.quick else [("T1", 8), ("T4", 64)]
    calib = None
    if ckpt_cal.exists() and args.stage != "cal":
        calib = json.load(open(ckpt_cal, encoding="utf-8"))
        print("[main] loaded calib ckpt")

    # ---------------- 标定 + 训练 ----------------
    if calib is None:
        qc, rows_q = calibrate_q_scale(cal_trials)
        gate_only, hist_only, rows_s = calibrate_gate_only_fair(cal_trials, qc)
        print(f"[main] gate_only s_init={gate_only.s_init} c0={gate_only.c0:.3f} q={gate_only.thresholds()}")
        Xtr, Ytr = collect_train_data(bases, qc)
        print(f"[main] train data X={Xtr.shape} Y={Ytr.shape}")
        calib = {"q_scale": qc, "q_search": rows_q,
                 "gate_only": {"s_init": gate_only.s_init, "c0": gate_only.c0,
                               "q": gate_only.thresholds().tolist(), "hist": hist_only,
                               "s_search": rows_s},
                 "tiers": {}}
        for tag, hid in tiers:
            net = MLPPriorDim(L=L_PRIOR, m=M_EU, hid=hid).double()
            net, sec = train_supervised(net, Xtr, Ytr, epochs=120, seed=BASE_SEED)
            torch.save(net.state_dict(), MODEL_DIR / f"{tag}_mlp_h{hid}.pt")
            nw = NetWrap(net, m=M_EU)
            g, qh = calibrate_net_gate(cal_trials, qc, nw)
            calib["tiers"][tag] = {"hid": hid, "train_sec": sec,
                                   "c0": g.c0, "q": g.thresholds().tolist(), "hist": qh}
            print(f"[main] {tag} trained {sec:.1f}s c0={g.c0:.3f} q={[round(x,3) for x in g.thresholds()]}")
        with open(ckpt_cal, "w", encoding="utf-8") as f:
            json.dump(sanitize(calib), f, ensure_ascii=False, indent=2)
        print("[main] saved", ckpt_cal)
    if args.stage == "cal":
        return

    # ---------------- 评估 ----------------
    qc = float(calib["q_scale"])
    # 重建 gate_only 对象（阈值/c0/s_init 从 ckpt 恢复）
    gate_only = BlockConformalGate(M_EU, W=W, alpha1=ALPHA1, alpha2=ALPHA2,
                                   k_persist=K_PERSIST, h_recover=H_RECOVER, eta=ETA,
                                   gate_only=True, burn_in=BURN_IN)
    go = calib["gate_only"]
    gate_only.s_init = float(go["s_init"])
    gate_only.c0 = float(go["c0"])
    gate_only.q_hi1, gate_only.q_hi2, gate_only.q_lo1, gate_only.q_lo2 = [float(x) for x in go["q"]]
    gate_only.reset()

    methods = {"kf_bias": dict(fixed_log_q=0.0, fixed_log_r=0.0),
               "t0_gateonly": dict(gate=gate_only, gate_only=True)}
    net_gates = {}
    for tag, hid in TIERS:
        if tag not in calib["tiers"]:
            continue
        net = MLPPriorDim(L=L_PRIOR, m=M_EU, hid=hid).double()
        net.load_state_dict(torch.load(MODEL_DIR / f"{tag}_mlp_h{hid}.pt"))
        net.eval()
        nw = NetWrap(net, m=M_EU)
        g = BlockConformalGate(M_EU, W=W, alpha1=ALPHA1, alpha2=ALPHA2,
                               k_persist=K_PERSIST, h_recover=H_RECOVER, eta=ETA,
                               gate_only=False, burn_in=BURN_IN)
        tc = calib["tiers"][tag]
        g.c0 = float(tc["c0"])
        g.q_hi1, g.q_hi2, g.q_lo1, g.q_lo2 = [float(x) for x in tc["q"]]
        g.reset()
        methods[f"{tag}_gate"] = dict(net=nw, gate=g)
        methods[f"{tag}_nogate"] = dict(net=nw)
        net_gates[tag] = g

    seeds = tuple(range(SEEDS_TEST))
    scenarios = SCEN if not args.quick else ["nom", "r3x", "q3x"]
    for kind in scenarios:
        ck = OUT / f"ckpt_eval_{kind}.json"
        if ck.exists() and not args.force:
            print(f"[eval] {kind} exists -> skip")
            continue
        t_start = time.time()
        trials = make_scenario_trials(bases, kind, TEST_WINS, seeds, qc)
        res_k = {}
        for mname, kw in methods.items():
            res_k[mname] = collect_method(trials, q_noise_scale=qc, **kw)
        oq, orv = ORACLE[kind]
        res_k["oracle_drift"] = collect_method(trials, q_noise_scale=qc,
                                               fixed_log_q=oq, fixed_log_r=orv)
        with open(ck, "w", encoding="utf-8") as f:
            json.dump(sanitize(res_k), f, ensure_ascii=False, indent=2)
        print(f"[eval] {kind} done {time.time()-t_start:.1f}s | "
              f"win RMSE: kf_bias={res_k['kf_bias']['rmse_win']:.4f} "
              f"T0={res_k['t0_gateonly']['rmse_win']:.4f} "
              f"oracle={res_k['oracle_drift']['rmse_win']:.4f}")

    # ---------------- 汇总统计 ----------------
    res = {}
    for kind in scenarios:
        ck = OUT / f"ckpt_eval_{kind}.json"
        if ck.exists():
            res[kind] = json.load(open(ck, encoding="utf-8"))
    if not res:
        return

    drift_ds = [k for k in scenarios if k in res and k != "nom"]
    report = {}
    for tag, _ in TIERS:
        if f"{tag}_gate" not in res[scenarios[0]]:
            continue
        per_win = {}
        for wname in ("trans", "drift", "win"):
            key = f"rmse_{wname}"
            rows = {}
            pv = []
            for ds in drift_ds:
                st = tost_block(res[ds][f"{tag}_gate"][key + "_per_traj"],
                                res[ds]["t0_gateonly"][key + "_per_traj"])
                rows[ds] = st
                pv.append(st["p_wilcoxon"])
            adj = holm([p if np.isfinite(p) else 1.0 for p in pv])
            for ds, pa in zip(drift_ds, adj):
                rows[ds]["p_holm"] = float(pa)
            per_win[wname] = rows
        gn = {}
        for wname in ("trans", "drift", "win"):
            key = f"rmse_{wname}"
            gn[wname] = {ds: tost_block(res[ds][f"{tag}_gate"][key + "_per_traj"],
                                        res[ds][f"{tag}_nogate"][key + "_per_traj"])
                         for ds in drift_ds}
        report[tag] = {"vs_t0": per_win, "gate_vs_nogate": gn}

    # 失效区：gate_only vs kf_bias 相对 RMSE + oracle headroom
    failure = {}
    for ds in scenarios:
        if ds not in res:
            continue
        st = {wname: tost_block(res[ds]["t0_gateonly"][f"rmse_{wname}_per_traj"],
                                res[ds]["kf_bias"][f"rmse_{wname}_per_traj"])
              for wname in ("trans", "drift", "win")}
        sens = {}
        for wname in ("trans", "drift", "win"):
            a = res[ds]["kf_bias"][f"rmse_{wname}_per_traj"]
            b = res[ds]["oracle_drift"][f"rmse_{wname}_per_traj"]
            sens[wname] = {"kf_bias": float(np.mean(a)), "oracle": float(np.mean(b)),
                           "reduction": float((np.mean(a) - np.mean(b)) / np.mean(a))}
        failure[ds] = {"t0_vs_kf_bias": st, "oracle_sensitivity": sens}

    payload = {"settings": {"q_scale": qc, "R0_diag": R0_DIAG.tolist(),
                            "sigma_meas": SIGMA_MEAS, "W": W, "t0_s": T0_S,
                            "meas_hz": 1.0 / MEAS_DT, "n_trials": len(TEST_WINS) * SEEDS_TEST,
                            "seed": BASE_SEED},
               "calib": calib, "report": report, "failure": failure,
               "tables": {ds: {m: {k: v for k, v in a.items() if not k.endswith("_per_traj")}
                               for m, a in res[ds].items()} for ds in res}}
    with open(OUT / "euroc_results.json", "w", encoding="utf-8") as f:
        json.dump(sanitize(payload), f, ensure_ascii=False, indent=2)
    print("[main] saved", OUT / "euroc_results.json")


if __name__ == "__main__":
    main()
