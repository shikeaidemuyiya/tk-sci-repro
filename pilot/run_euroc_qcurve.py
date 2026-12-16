"""EuRoC 补充：R/Q 漂移剂量曲线（应对审读 v2 的 Q/R 不可辨识升格项）。

对 r{2,3,5,8}x 与 q{2,3,5,10}x 场景评估 {kf_bias, t0_gateonly, T4_gate, oracle_drift}，
输出 gate_only 相对 kf_bias 的 win 窗 RMSE 变化与 oracle headroom -> results/euroc/euroc_qcurve.json
"""
import sys, json, time
from pathlib import Path
import numpy as np
import torch
from scipy.spatial.transform import Rotation as Rot

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))

from src.eskf import simulate_eskf
from src.models.mlp_prior import MLPPriorDim, NetWrap
from src.gate.conformal import BlockConformalGate
from src.euroc_data import W, TEST_WINS, SEEDS_TEST, SIGMA_MEAS, add_measurement_noise
from run_hardening import tost_block, holm
import run_euroc_audit as RA

OUT = ROOT / "results" / "euroc"
Q_SCEN = ["r2x", "r3x", "r5x", "r8x", "q2x", "q3x", "q5x", "q10x"]


def make_trials(bases, kind, qc):
    ki = Q_SCEN.index(kind) + 50
    out = []
    for w in TEST_WINS:
        sr = RA.sigma_acc_ref(bases[w], qc)
        for s in range(SEEDS_TEST):
            seed = RA.BASE_SEED + 1000 * ki + 100 * w + s
            out.append(add_measurement_noise(bases[w], seed, kind=kind, sigma_acc_ref=sr))
    return out


def oracle_for(kind):
    """相对 R0（=0.5*sigma^2）的对数尺度：nominal 真值尺度为 log2。"""
    if kind.startswith("r") and kind.endswith("x"):
        return (0.0, float(np.log(2.0 * float(kind[1:-1]))))
    if kind.startswith("q") and kind.endswith("x"):
        return (float(np.log(float(kind[1:-1]))), float(np.log(2.0)))
    raise ValueError(kind)


def main():
    torch.set_num_threads(4)
    bases = RA.get_bases()
    calib = json.load(open(OUT / "ckpt_calib.json", encoding="utf-8"))
    qc = float(calib["q_scale"])

    gate_only = BlockConformalGate(RA.M_EU, W=W, alpha1=RA.ALPHA1, alpha2=RA.ALPHA2,
                                   k_persist=RA.K_PERSIST, h_recover=RA.H_RECOVER, eta=RA.ETA,
                                   gate_only=True, burn_in=RA.BURN_IN)
    go = calib["gate_only"]
    gate_only.s_init = float(go["s_init"])
    gate_only.c0 = float(go["c0"])
    gate_only.q_hi1, gate_only.q_hi2, gate_only.q_lo1, gate_only.q_lo2 = [float(x) for x in go["q"]]
    gate_only.reset()

    # T4 gate
    hid = calib["tiers"]["T4"]["hid"]
    net = MLPPriorDim(L=RA.L_PRIOR, m=RA.M_EU, hid=hid).double()
    net.load_state_dict(torch.load(RA.MODEL_DIR / f"T4_mlp_h{hid}.pt"))
    net.eval()
    nw = NetWrap(net, m=RA.M_EU)
    g4 = BlockConformalGate(RA.M_EU, W=W, alpha1=RA.ALPHA1, alpha2=RA.ALPHA2,
                            k_persist=RA.K_PERSIST, h_recover=RA.H_RECOVER, eta=RA.ETA,
                            gate_only=False, burn_in=RA.BURN_IN)
    g4.c0 = float(calib["tiers"]["T4"]["c0"])
    g4.q_hi1, g4.q_hi2, g4.q_lo1, g4.q_lo2 = [float(x) for x in calib["tiers"]["T4"]["q"]]
    g4.reset()

    seeds = tuple(range(SEEDS_TEST))
    res = {}
    for kind in Q_SCEN:
        t0 = time.time()
        trials = make_trials(bases, kind, qc)
        oq, orv = oracle_for(kind)
        r = {
            "kf_bias": RA.collect_method(trials, q_noise_scale=qc, fixed_log_q=0.0, fixed_log_r=0.0),
            "t0_gateonly": RA.collect_method(trials, q_noise_scale=qc, gate=gate_only, gate_only=True),
            "T4_gate": RA.collect_method(trials, q_noise_scale=qc, net=nw, gate=g4),
            "oracle_drift": RA.collect_method(trials, q_noise_scale=qc, fixed_log_q=oq, fixed_log_r=orv),
        }
        res[kind] = r
        a = r["kf_bias"]["rmse_win"]; b = r["t0_gateonly"]["rmse_win"]; c = r["oracle_drift"]["rmse_win"]
        print(f"[qcurve] {kind:5s} {time.time()-t0:5.1f}s | kf_bias={a:.4f} T0={b:.4f} "
              f"T4={r['T4_gate']['rmse_win']:.4f} oracle={c:.4f} | "
              f"T0-kf={(b/a-1)*100:+.2f}% oracle_hr={(a-c)/a*100:.2f}%", flush=True)

    out = {}
    for kind, r in res.items():
        kb = np.array(r["kf_bias"]["rmse_win_per_traj"]); t0v = np.array(r["t0_gateonly"]["rmse_win_per_traj"])
        orc = np.array(r["oracle_drift"]["rmse_win_per_traj"]); t4 = np.array(r["T4_gate"]["rmse_win_per_traj"])
        st = tost_block(r["t0_gateonly"]["rmse_win_per_traj"], r["kf_bias"]["rmse_win_per_traj"])
        st4 = tost_block(r["T4_gate"]["rmse_win_per_traj"], r["t0_gateonly"]["rmse_win_per_traj"])
        out[kind] = {
            "rmse_win": {m: r[m]["rmse_win"] for m in r},
            "t0_vs_kf": st,
            "t4_vs_t0": st4,
            "oracle_headroom": float((kb.mean() - orc.mean()) / kb.mean()),
            "t0_fb": r["t0_gateonly"].get("fb", None),
            "t0_mild": r["t0_gateonly"].get("mild", None),
            "t0_scale_mean": r["t0_gateonly"].get("scale_mean", None),
            # 保存逐 trial win 窗 RMSE（顺序：window-major，每窗 6 种子），供 cluster-robust 重分析
            "rmse_win_per_traj": {m: r[m]["rmse_win_per_traj"] for m in r},
        }
    # Holm within R family and Q family separately for T0 vs kf_bias
    for fam in (["r2x", "r3x", "r5x", "r8x"], ["q2x", "q3x", "q5x", "q10x"]):
        ps = [out[k]["t0_vs_kf"]["p_wilcoxon"] for k in fam]
        for k, pa in zip(fam, holm(ps)):
            out[k]["t0_vs_kf"]["p_holm_family"] = float(pa)
    with open(OUT / "euroc_qcurve.json", "w", encoding="utf-8") as f:
        json.dump(RA.sanitize(out), f, ensure_ascii=False, indent=2)
    print("[qcurve] saved", OUT / "euroc_qcurve.json")


if __name__ == "__main__":
    main()
