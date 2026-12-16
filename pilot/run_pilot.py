"""Stage 1 pilot：S1 线性 CV + KF 最小闭环（5 条线 + 两遍标定 + 3 个场景）。

用法：
  python pilot/run_pilot.py [--epochs 120]
"""
import sys
import json
import argparse
from pathlib import Path
import numpy as np
import torch
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import (M, NX, W, T, T0, ALPHA1, ALPHA2, K_PERSIST, H_RECOVER,
                        ETA, L_HIST, N_TRAIN, N_CAL, CAL_T, N_HELDOUT, HELDOUT_T,
                        N_TEST, BASE_SEED)
from src.data.synth import make_dataset, make_train_set
from src.gate.conformal import BlockConformalGate
from src.models.mlp_prior import MLPPrior, NetWrap
from src.models.transformer_prior import TransformerPrior
from src.train.train_prior import train_prior
from src.sim import simulate
from src.eval import metrics as MT


# ----------------------------------------------------------------------------
def collect_blocks(Z, X, net=None, gate=None, bootstrap_gate_only=False,
                   c0=float(M), drop=1):
    out, finals = [], []
    for i in range(Z.shape[0]):
        r = simulate(Z[i], X[i], net=net, gate=gate,
                     bootstrap_gate_only=bootstrap_gate_only, c0=c0,
                     record_blocks=(gate is None))
        out.append(np.array([b["T"] for b in r["blocks"][drop:]], float))
        finals.append(r["final_mult"])
    return out, finals


def calibrate_net_gate(Zc, Xc, net_wrap, n_passes=6, tol=0.01):
    """c0 只在 pass1(monitor-only) 估一次并固定；后续 pass 只重算 q(半 B)。
    修 pilot-1 问题 5：带门控动作的 pass 里不重估 c0，避免阈值/动作自指不收敛。"""
    gate = BlockConformalGate(M, W=W, alpha1=ALPHA1, alpha2=ALPHA2,
                              k_persist=K_PERSIST, h_recover=H_RECOVER, eta=ETA)
    blocks, _ = collect_blocks(Zc, Xc, net=net_wrap, gate=None)          # pass1 monitor-only
    gate.calibrate(blocks)
    c0_fix = gate.c0
    hist = [{"pass": 1, "q": gate.thresholds().tolist(), "c0": c0_fix}]
    for p in range(2, n_passes + 1):
        blocks, _ = collect_blocks(Zc, Xc, net=net_wrap, gate=gate)
        gate.calibrate(blocks, c0_fixed=c0_fix)
        hist.append({"pass": p, "q": gate.thresholds().tolist(), "c0": c0_fix})
        old = np.array(hist[-2]["q"], float)
        new = np.array(hist[-1]["q"], float)
        rel = float(np.max(np.abs(new - old) / np.maximum(np.abs(old), 1e-9)))
        if p >= 3 and rel < tol:
            break
    gate.reset()
    return gate, hist


def calibrate_gate_only(Zc, Xc, n_passes=3):
    # pass 0：无条件相对修正（bootstrap），估计标量先验 s_init
    blocks, finals = collect_blocks(Zc, Xc, bootstrap_gate_only=True, c0=float(M))
    s_init = float(np.median(finals))
    gate = BlockConformalGate(M, W=W, alpha1=ALPHA1, alpha2=ALPHA2,
                              k_persist=K_PERSIST, h_recover=H_RECOVER, eta=ETA,
                              gate_only=True)
    gate.s_init = s_init
    gate.reset()
    gate.calibrate(blocks, c0_fixed=float(M))
    hist = [{"pass": 0, "q": gate.thresholds().tolist(), "c0": gate.c0, "s_init": s_init}]
    for p in range(1, n_passes + 1):
        blocks, _ = collect_blocks(Zc, Xc, gate=gate, c0=float(M))
        gate.calibrate(blocks, c0_fixed=float(M))
        hist.append({"pass": p, "q": gate.thresholds().tolist(), "c0": gate.c0})
    gate.reset()
    return gate, hist


# ----------------------------------------------------------------------------
def traj_metrics(res, xtrue, segs):
    err = res["xhat"] - xtrue
    out = {}
    for name, (a, b) in segs.items():
        out[f"rmse_{name}"] = MT.rmse_segment(err[a:b])
        v = MT.anees_series(res["xhat"][a:b], xtrue[a:b], res["P"][a:b], NX)
        out[f"anees_{name}"] = float(np.mean(v))
    return out


def eval_dataset(Z, X, methods, segs, t0_for_delay=None):
    out = {}
    for mname, kw in methods.items():
        rows, all_blocks = [], []
        for i in range(Z.shape[0]):
            r = simulate(Z[i], X[i], **kw)
            rows.append(traj_metrics(r, X[i], segs))
            all_blocks.append(r["blocks"])
        agg = {}
        for key in rows[0]:
            vals = np.array([row[key] for row in rows], float)
            agg[key] = float(np.mean(vals))
            agg[key + "_per_traj"] = vals.tolist()
        states, mild, severe = [], [], []
        delays = []
        for blks in all_blocks:
            for b in blks[1:]:                      # 丢首块（初始瞬态）
                states.append(b["state"])
                mild.append(bool(b.get("mild_flag", False)))
                severe.append(bool(b.get("severe_flag", False)))
            if t0_for_delay is not None:
                acts = [b["action"] for b in blks]
                delays.append(MT.detection_delay(acts, t0_for_delay, W, block_offset=1))
        if states:
            agg["gate_block_mild_rate"] = float(np.mean(mild))
            agg["gate_block_severe_rate"] = float(np.mean(severe))
            agg["gate_fallback_time_fraction"] = MT.fallback_time_fraction(states)
            agg["gate_traj_severe_rate"] = float(
                np.mean([any(bool(b.get("severe_flag", False)) for b in bl[1:]) for bl in all_blocks]))
        if delays:
            agg["delay_median"] = float(np.median(delays))
            agg["delay_iqr"] = float(np.percentile(delays, 75) - np.percentile(delays, 25))
            agg["delay_inf_rate"] = float(np.mean(~np.isfinite(delays)))
            agg["delay_per_traj"] = delays
        out[mname] = agg
    return out


def band_ratio(per_traj, N):
    lo, hi = MT.anees_band(N, NX)
    v = np.asarray(per_traj, float)
    return float(np.mean((v >= lo) & (v <= hi))), lo, hi


def paired_stats(gate_vals, base_vals):
    a = np.asarray(gate_vals, float)
    b = np.asarray(base_vals, float)
    d = a - b
    red = float(np.mean((b - a) / np.maximum(b, 1e-12)))
    try:
        p = float(wilcoxon(a, b).pvalue)
    except Exception:
        p = float("nan")
    return {"rel_reduction_mean": red, "p_wilcoxon": p,
            "rb_effect": MT.rank_biserial_paired(-d)}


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


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--model", type=str, default="transformer", choices=["mlp", "transformer"])
    args = ap.parse_args()
    torch.set_num_threads(4)

    outdir = ROOT / "results" / "pilot"
    outdir.mkdir(parents=True, exist_ok=True)

    print("=== data ===")
    Ztr, Xtr = make_train_set(BASE_SEED, n=N_TRAIN, T=T)
    Zcal, Xcal = make_dataset(N_CAL, CAL_T, BASE_SEED + 100, kind="nominal")
    Zho, Xho = make_dataset(N_HELDOUT, HELDOUT_T, BASE_SEED + 200, kind="nominal")
    Znom, Xnom = make_dataset(N_TEST, T, BASE_SEED + 300, kind="nominal")
    Zs1, Xs1 = make_dataset(N_TEST, T, BASE_SEED + 400, kind="step", step_scale=3.0, t0=T0)
    Zs9, Xs9 = make_dataset(N_TEST, T, BASE_SEED + 500, kind="step", step_scale=5.0, t0=T0)
    Zs4, Xs4 = make_dataset(N_TEST, T, BASE_SEED + 600, kind="heavy", heavy_df=3.0, t0=T0)
    Zs7, Xs7 = make_dataset(N_TEST, T, BASE_SEED + 700, kind="bias", bias_std=0.6, t0=T0)
    Zs10, Xs10 = make_dataset(N_TEST, T, BASE_SEED + 800, kind="qstep",
                              q_scale=3.0, r_scale=3.0, t0=T0)
    Zs11, Xs11 = make_dataset(N_TEST, T, BASE_SEED + 900, kind="qstep",
                              q_scale=3.0, r_scale=1.0, t0=T0)
    print("data ok", Ztr.shape, Zcal.shape, Zho.shape)

    print("=== train ===")
    torch.manual_seed(BASE_SEED)
    if args.model == "transformer":
        net = TransformerPrior(L=L_HIST, m=M, d=64, heads=4, layers=2).double()
        ckpt_name = "transformer_prior.pt"
    else:
        net = MLPPrior(L=L_HIST, m=M, hid=64).double()
        ckpt_name = "mlp_prior.pt"
    net, loss_hist, sec = train_prior(net, Ztr, Xtr, epochs=args.epochs, lr=1e-3, seed=BASE_SEED)
    torch.save(net.state_dict(), outdir / ckpt_name)
    net_wrap = NetWrap(net)
    print(f"model={args.model} train time {sec:.1f}s  final loss {loss_hist[-1][1]:.4f}")

    print("=== calibrate ===")
    gate_net, hist_net = calibrate_net_gate(Zcal, Xcal, net_wrap)
    print("net_gate q hist:", json.dumps(hist_net, ensure_ascii=False))
    gate_only_obj, hist_only = calibrate_gate_only(Zcal, Xcal)
    print("gate_only q hist:", json.dumps(hist_only, ensure_ascii=False))

    methods = {
        "kf_bias": dict(fixed_log_q=0.0, fixed_log_r=0.0),
        "oracle": dict(fixed_log_q=0.0, fixed_log_r=float(np.log(2.0))),
        "net_nogate": dict(net=net_wrap),
        "net_gate": dict(net=net_wrap, gate=gate_net),
        "gate_only": dict(gate=gate_only_obj),
    }

    segs_step = {"nom": (20, 60), "drift": (60, 200), "win": (100, 120)}
    segs_nom200 = {"nom": (20, 200)}
    segs_ho = {"nom": (20, HELDOUT_T)}

    print("=== eval ===")
    results = {
        "heldout": eval_dataset(Zho, Xho, methods, segs_ho),
        "nom200": eval_dataset(Znom, Xnom, methods, segs_nom200),
        "s1": eval_dataset(Zs1, Xs1, methods, segs_step, t0_for_delay=T0),
        "s9": eval_dataset(Zs9, Xs9, methods, segs_step, t0_for_delay=T0),
        "s4": eval_dataset(Zs4, Xs4, methods, segs_step, t0_for_delay=T0),
        "s7": eval_dataset(Zs7, Xs7, methods, segs_step, t0_for_delay=T0),
        "s10": eval_dataset(Zs10, Xs10, methods, segs_step, t0_for_delay=T0),
        "s11": eval_dataset(Zs11, Xs11, methods, segs_step, t0_for_delay=T0),
    }

    # ---- 打印关键数 ----
    print("\n=== key numbers ===")
    for dsname in ("nom200", "s1", "s9", "s4", "s7", "s10", "s11", "heldout"):
        print(f"\n-- {dsname} --")
        for mname in methods:
            a = results[dsname][mname]
            keys = [k for k in ("rmse_nom", "rmse_drift", "rmse_win", "anees_nom", "anees_drift")
                    if k in a]
            s = "  ".join(f"{k}={a[k]:.4f}" for k in keys)
            extra = ""
            if "gate_fallback_time_fraction" in a:
                extra = (f" | mild={a['gate_block_mild_rate']:.3f} "
                         f"sev={a['gate_block_severe_rate']:.3f} "
                         f"fb={a['gate_fallback_time_fraction']:.3f}")
            if "delay_median" in a:
                extra += f" | delay_med={a['delay_median']:.0f} inf={a['delay_inf_rate']:.2f}"
            print(f"  {mname:11s} {s}{extra}")

    # ---- Go/No-Go 汇总 ----
    gng = {}
    N_ho = HELDOUT_T - 20
    for mname in methods:
        r, lo, hi = band_ratio(results["heldout"][mname]["anees_nom_per_traj"], N_ho)
        gng[f"anees_in_band_ratio_heldout_{mname}"] = {"ratio": r, "band": [lo, hi]}
        r2, lo2, hi2 = band_ratio(results["s1"][mname]["anees_nom_per_traj"], 40)
        gng[f"anees_in_band_ratio_s1_nom_{mname}"] = {"ratio": r2, "band": [lo2, hi2]}
        r3, lo3, hi3 = band_ratio(results["nom200"][mname]["anees_nom_per_traj"], 180)
        gng[f"anees_in_band_ratio_nom200_{mname}"] = {"ratio": r3, "band": [lo3, hi3]}

    for ds in ("s1", "s9", "s4", "s7", "s10", "s11"):
        gng[f"{ds}_win_net_gate_vs_nogate"] = paired_stats(
            results[ds]["net_gate"]["rmse_win_per_traj"],
            results[ds]["net_nogate"]["rmse_win_per_traj"])
        gng[f"{ds}_win_gateonly_vs_netgate"] = paired_stats(
            results[ds]["gate_only"]["rmse_win_per_traj"],
            results[ds]["net_gate"]["rmse_win_per_traj"])
    gng["nom200_nom_net_gate_vs_nogate"] = paired_stats(
        results["nom200"]["net_gate"]["rmse_nom_per_traj"],
        results["nom200"]["net_nogate"]["rmse_nom_per_traj"])
    # OOD 聚合（S9=5x, S4=重尾, S7=偏置）：逐轨迹先取 3 场景均值再配对
    ood_ds = ("s9", "s4", "s7")
    for pair, a_name, b_name in (("net_gate_vs_nogate", "net_gate", "net_nogate"),
                                 ("gateonly_vs_netgate", "gate_only", "net_gate")):
        a = np.mean([results[ds][a_name]["rmse_win_per_traj"] for ds in ood_ds], axis=0)
        b = np.mean([results[ds][b_name]["rmse_win_per_traj"] for ds in ood_ds], axis=0)
        gng[f"ood_mean_win_{pair}"] = paired_stats(a, b)

    print("\n=== Go/No-Go ===")
    print(json.dumps(sanitize(gng), indent=2, ensure_ascii=False))

    payload = {
        "settings": {"alpha1": ALPHA1, "alpha2": ALPHA2, "W": W, "T0": T0,
                     "k_persist": K_PERSIST, "h_recover": H_RECOVER, "eta": ETA,
                     "model": args.model, "epochs": args.epochs, "train_sec": sec},
        "calib_net_gate": hist_net,
        "calib_gate_only": hist_only,
        "results": results,
        "gonogo": gng,
    }
    with open(outdir / "pilot_results.json", "w", encoding="utf-8") as f:
        json.dump(sanitize(payload), f, ensure_ascii=False, indent=2)
    print(f"\nsaved -> {outdir / 'pilot_results.json'}")


if __name__ == "__main__":
    main()
