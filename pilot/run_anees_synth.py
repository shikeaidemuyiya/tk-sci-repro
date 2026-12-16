"""ANEES 口径拍板（审读 v2 checklist #8）在合成名义场景（nom200）上的回填计算。

口径（v3 定死）：
  ANEES_k = e_k^T P_k^{-1} e_k / NX，主报 win 窗 [100,120) 的均值；
  判据：名义 ANEES 均值 ∈ [0.8, 1.2] 且"落带率"（0.8 ≤ ANEES_k ≤ 1.2 的样本比例）≥ 0.80；
  中位数与落带率同表给出，避免只看均值。

标定参数直接从 results/hardening/hardening_results.json 的 calib 日志重建（q / c0 / s_init），
评估数据与 v2 的 nom200 相同（make_dataset(20, T, BASE_SEED+300, kind="nominal")）。

用法：python pilot/run_anees_synth.py
输出：results/hardening/anees_synth.json
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))

from src.config import M, W, T, BASE_SEED, N_TEST, NX, L_HIST
from src.data.synth import make_dataset
from src.gate.conformal import BlockConformalGate
from src.models.mlp_prior import MLPPriorDim, NetWrap
from src.models.conv_prior import ConvPrior
from src.sim import simulate

WIN = (100, 120)


def build_gate(hist, gate_only=False, s_init=None):
    q = hist[-1]["q"]
    g = BlockConformalGate(M, W=W, alpha1=0.10, alpha2=0.02, k_persist=2,
                           h_recover=2, eta=0.5, gate_only=gate_only, burn_in=1)
    g.q_hi1, g.q_hi2, g.q_lo1, g.q_lo2 = [float(x) for x in q]
    g.c0 = float(hist[-1]["c0"])
    if s_init is not None:
        g.s_init = float(s_init)
    return g


def anees_stats(r, x_true):
    P = r["P"]
    err = r["xhat"] - x_true
    vals = np.empty(len(err))
    for k in range(len(err)):
        Pi = np.linalg.solve(P[k], err[k])
        vals[k] = float(err[k] @ Pi) / NX
    seg = vals[WIN[0]:WIN[1]]
    # 轨迹级口径：每条轨迹 win 窗 ANEES 均值 → 跨轨迹的均值 / 中位 / 落带率（|·−1|≤0.2）
    traj_mean = float(seg.mean())
    return {"anees_traj_mean": traj_mean,
            "anees_sample_mean": float(seg.mean()),
            "anees_sample_median": float(np.median(seg)),
            "sample_band_rate": float(np.mean((seg >= 0.8) & (seg <= 1.2))),
            "anees_full_mean": float(vals.mean())}


def main():
    torch.set_num_threads(4)
    hd = json.load(open(ROOT / "results/hardening/hardening_results.json", encoding="utf-8"))
    calib = hd["calib"]
    Z, X = make_dataset(N_TEST, T, BASE_SEED + 300, kind="nominal")

    methods = {"kf_bias": dict()}
    g0_hist = calib["gate_only"]
    methods["t0_gateonly"] = dict(gate=build_gate(g0_hist, gate_only=True,
                                                  s_init=g0_hist[0]["s_init"]))
    tier_paths = {"T1": ROOT / "results/gate_day1/T1_mlp_h8.pt",
                  "T2": ROOT / "results/gate_day1/T2_mlp_h16.pt",
                  "T3": ROOT / "results/gate_day1/T3_mlp_h32.pt",
                  "T4": ROOT / "results/gate_day1/T4_mlp_h64.pt",
                  "T8": ROOT / "results/hardening/T8_mlp_h256_reg.pt"}
    hids = {"T1": 8, "T2": 16, "T3": 32, "T4": 64, "T8": 256}
    for tag, path in tier_paths.items():
        net = MLPPriorDim(L=L_HIST, m=M, hid=hids[tag]).double()
        net.load_state_dict(torch.load(path))
        net = net.eval()
        nw = NetWrap(net, m=M)
        if tag == "T5":
            pass
        methods[f"{tag}_gate"] = dict(net=nw, gate=build_gate(calib[tag]))
    cnn = ConvPrior(L=L_HIST, m=M, ch=16, hid=64).double()
    cnn.load_state_dict(torch.load(ROOT / "results/audit/T5_cnn.pt"))
    methods["T5_gate"] = dict(net=NetWrap(cnn.eval(), m=M), gate=build_gate(calib["T5"]))

    out = {}
    for name, kw in methods.items():
        rows = []
        for i in range(Z.shape[0]):
            r = simulate(Z[i], X[i], **kw)
            rows.append(anees_stats(r, X[i]))
        tm = np.array([row["anees_traj_mean"] for row in rows])
        agg = {k: float(np.mean([row[k] for row in rows])) for k in rows[0]}
        agg["traj_median"] = float(np.median(tm))
        agg["traj_band_rate"] = float(np.mean((tm >= 0.8) & (tm <= 1.2)))
        out[name] = agg
        print(f"[anees] {name:12s} traj_mean={agg['anees_traj_mean']:.3f} "
              f"traj_median={agg['traj_median']:.3f} traj_band={agg['traj_band_rate']:.2f} "
              f"sample_band={agg['sample_band_rate']:.2f} full={agg['anees_full_mean']:.3f}")

    with open(ROOT / "results/hardening/anees_synth.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("saved ->", ROOT / "results/hardening/anees_synth.json")


if __name__ == "__main__":
    main()
