"""C·诊断版：逐维异质 R 漂移场景 —— 逐维网络先验 + 标量门控 vs 标量 gate_only。

用法：python pilot/run_diag_het.py [--epochs 120]
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))

from src.config import (M, NX, W, T, T0, L_HIST, BASE_SEED, N_TEST)
from src.data.synth import make_dataset, make_train_set
from src.models.mlp_prior import MLPPriorDim, NetWrap
from src.train.train_prior import train_prior
from src.eval import metrics as MT
import run_pilot as RP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args()
    torch.set_num_threads(4)
    outdir = ROOT / "results" / "pilot"
    outdir.mkdir(parents=True, exist_ok=True)

    # 训练集：逐维 R 尺度随机 ∈[0.5,3] + 半数 Q 漂移
    Ztr, Xtr = make_train_set(BASE_SEED, per_dim=True)
    Zcal, Xcal = make_dataset(20, 1000, BASE_SEED + 100, kind="nominal")
    Znom, Xnom = make_dataset(N_TEST, T, BASE_SEED + 300, kind="nominal")
    # H1: dim0 方差 ×4（std ×2），dim1 不变；H2 反之；S9 标量 5× 作参照
    ZH1, XH1 = make_dataset(N_TEST, T, BASE_SEED + 1000, kind="hstep", r_vec=(4.0, 1.0), t0=T0)
    ZH2, XH2 = make_dataset(N_TEST, T, BASE_SEED + 1100, kind="hstep", r_vec=(1.0, 4.0), t0=T0)
    Zs9, Xs9 = make_dataset(N_TEST, T, BASE_SEED + 500, kind="step", step_scale=5.0, t0=T0)

    torch.manual_seed(BASE_SEED)
    net = MLPPriorDim(L=L_HIST, m=M, hid=64).double()
    net, loss_hist, sec = train_prior(net, Ztr, Xtr, epochs=args.epochs, lr=1e-3, seed=BASE_SEED)
    torch.save(net.state_dict(), outdir / "mlp_prior_dim.pt")
    nw = NetWrap(net, m=M)
    print(f"[diag_het] model=MLPPriorDim params={sum(p.numel() for p in net.parameters())} "
          f"train={sec:.1f}s final_loss={loss_hist[-1][1]:.4f}")

    gate_net, hist_net = RP.calibrate_net_gate(Zcal, Xcal, nw)
    print("[diag_het] net_gate q hist:", json.dumps(hist_net, ensure_ascii=False))
    gate_only_obj, hist_only = RP.calibrate_gate_only(Zcal, Xcal)
    print("[diag_het] gate_only q hist:", json.dumps(hist_only, ensure_ascii=False))

    methods = {
        "kf_bias": dict(fixed_log_q=0.0, fixed_log_r=0.0),
        "oracle": dict(fixed_log_q=0.0, fixed_log_r=float(np.log(2.0))),
        "net_nogate": dict(net=nw),
        "net_gate": dict(net=nw, gate=gate_net),
        "gate_only": dict(gate=gate_only_obj),
    }
    segs_step = {"nom": (20, 60), "drift": (60, 200), "win": (100, 120)}
    segs_nom = {"nom": (20, 200)}

    results = {
        "nom200": RP.eval_dataset(Znom, Xnom, methods, segs_nom),
        "h1": RP.eval_dataset(ZH1, XH1, methods, segs_step, t0_for_delay=T0),
        "h2": RP.eval_dataset(ZH2, XH2, methods, segs_step, t0_for_delay=T0),
        "s9": RP.eval_dataset(Zs9, Xs9, methods, segs_step, t0_for_delay=T0),
    }

    print("\n=== key numbers ===")
    for ds in ("nom200", "h1", "h2", "s9"):
        print(f"-- {ds} --")
        for mname in methods:
            a = results[ds][mname]
            keys = [k for k in ("rmse_nom", "rmse_drift", "rmse_win", "anees_nom", "anees_drift") if k in a]
            s = "  ".join(f"{k}={a[k]:.4f}" for k in keys)
            extra = ""
            if "gate_fallback_time_fraction" in a:
                extra = (f" | mild={a['gate_block_mild_rate']:.3f} sev={a['gate_block_severe_rate']:.3f} "
                         f"fb={a['gate_fallback_time_fraction']:.3f}")
            if "delay_median" in a:
                extra += f" | delay_med={a['delay_median']:.0f}"
            print(f"  {mname:11s} {s}{extra}")

    gng = {}
    for ds in ("h1", "h2", "s9"):
        gng[f"{ds}_win_net_gate_vs_nogate"] = RP.paired_stats(
            results[ds]["net_gate"]["rmse_win_per_traj"],
            results[ds]["net_nogate"]["rmse_win_per_traj"])
        gng[f"{ds}_win_gateonly_vs_netgate"] = RP.paired_stats(
            results[ds]["gate_only"]["rmse_win_per_traj"],
            results[ds]["net_gate"]["rmse_win_per_traj"])
    gng["nom200_nom_net_gate_vs_nogate"] = RP.paired_stats(
        results["nom200"]["net_gate"]["rmse_nom_per_traj"],
        results["nom200"]["net_nogate"]["rmse_nom_per_traj"])
    gng["nom200_anees_band"] = {
        m: RP.band_ratio(results["nom200"][m]["anees_nom_per_traj"], 180) for m in methods}
    print("\n=== paired stats ===")
    print(json.dumps(RP.sanitize(gng), indent=2, ensure_ascii=False))

    payload = {"settings": {"epochs": args.epochs, "train_sec": sec},
               "calib_net_gate": hist_net, "calib_gate_only": hist_only,
               "results": results, "diag": gng}
    with open(outdir / "diag_het_results.json", "w", encoding="utf-8") as f:
        json.dump(RP.sanitize(payload), f, ensure_ascii=False, indent=2)
    print("saved ->", outdir / "diag_het_results.json")


if __name__ == "__main__":
    main()
