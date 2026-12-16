"""A-E4 边界试探：非对角/相关 R 漂移。

对比：T0 gate_only（标量 R）、diag MLP（逐维对角 R）、corr MLP（逐维 + 相关系数 rho）。
测试场景：C1 rho=+0.8 同方差；C2 rho=+0.8 且方差 ×2；C3 rho=-0.8 同方差；S9(标量5×) 参照。

用法：python pilot/run_probe_corr.py [--epochs 120]
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
import torch
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))

from src.config import M, W, T, T0, L_HIST, BASE_SEED, N_TEST
from src.data.synth import make_dataset, make_train_set_corr
from src.models.mlp_prior import MLPPriorDim, MLPPriorCorr, NetWrap
from src.train.train_prior import train_prior
import run_pilot as RP


class LoggedNet:
    """记录网络输出（用于确认 corr 网络是否真的学到了 rho）。"""

    def __init__(self, nw, m=M):
        self.nw = nw
        self.rec = []

    def __call__(self, hist_np):
        out = self.nw(hist_np)
        self.rec.append(out)
        return out


def holm(pvals):
    p = np.asarray(pvals, float)
    idx = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    prev = 0.0
    for r, i in enumerate(idx):
        prev = max(prev, min(1.0, (m - r) * p[i]))
        adj[i] = prev
    return adj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    args = ap.parse_args()
    torch.set_num_threads(4)
    od = ROOT / "results" / "probe_corr"
    od.mkdir(parents=True, exist_ok=True)

    Ztr, Xtr = make_train_set_corr(BASE_SEED)
    Zcal, Xcal = make_dataset(20, 1000, BASE_SEED + 100, kind="nominal")
    data = {
        "nom200": (make_dataset(N_TEST, T, BASE_SEED + 300, kind="nominal"), {"nom": (20, 200)}),
        "c1": (make_dataset(N_TEST, T, BASE_SEED + 1200, kind="corr", corr=0.8, r_vec=(1.0, 1.0), t0=T0),
               {"nom": (20, 60), "drift": (60, 200), "win": (100, 120)}),
        "c2": (make_dataset(N_TEST, T, BASE_SEED + 1300, kind="corr", corr=0.8, r_vec=(2.0, 2.0), t0=T0),
               {"nom": (20, 60), "drift": (60, 200), "win": (100, 120)}),
        "c3": (make_dataset(N_TEST, T, BASE_SEED + 1400, kind="corr", corr=-0.8, r_vec=(1.0, 1.0), t0=T0),
               {"nom": (20, 60), "drift": (60, 200), "win": (100, 120)}),
        "s9": (make_dataset(N_TEST, T, BASE_SEED + 500, kind="step", step_scale=5.0, t0=T0),
               {"nom": (20, 60), "drift": (60, 200), "win": (100, 120)}),
    }

    gate_only_obj, hist_only = RP.calibrate_gate_only(Zcal, Xcal)

    models = {}
    for tag, cls in (("diag", MLPPriorDim), ("corr", MLPPriorCorr)):
        torch.manual_seed(BASE_SEED)
        net = cls(L=L_HIST, m=M, hid=64).double()
        net, lh, sec = train_prior(net, Ztr, Xtr, epochs=args.epochs, lr=1e-3, seed=BASE_SEED,
                                   log_every=200)
        torch.save(net.state_dict(), od / f"{tag}_prior.pt")
        nw = NetWrap(net, m=M)
        g, qh = RP.calibrate_net_gate(Zcal, Xcal, nw)
        models[tag] = dict(nw=nw, gate=g, qh=qh, sec=sec, loss=lh[-1][1],
                           params=sum(p.numel() for p in net.parameters()))
        print(f"[corr] {tag}: params={models[tag]['params']} train={sec:.1f}s loss={lh[-1][1]:.4f}")

    methods = {
        "kf_bias": dict(fixed_log_q=0.0, fixed_log_r=0.0),
        "t0_gateonly": dict(gate=gate_only_obj),
        "diag_nogate": dict(net=models["diag"]["nw"]),
        "diag_gate": dict(net=models["diag"]["nw"], gate=models["diag"]["gate"]),
        "corr_nogate": dict(net=models["corr"]["nw"]),
        "corr_gate": dict(net=models["corr"]["nw"], gate=models["corr"]["gate"]),
    }

    results = {}
    for ds in data:
        (Z, X), segs = data[ds]
        results[ds] = RP.eval_dataset(Z, X, methods, segs,
                                      t0_for_delay=(T0 if ds != "nom200" else None))
        print(f"[corr] eval {ds} done")

    # 诊断：corr 网络在 C1 上的平均输出（看是否学到 rho≈0.8、s≈√2）
    nw_log = LoggedNet(models["corr"]["nw"])
    (Zc1, Xc1), _ = data["c1"]
    r = RP.simulate(Zc1[0], Xc1[0], net=nw_log)
    recs = nw_log.rec

    def seg_stats(a, b):
        sub = recs[a:b]
        lr = np.array([np.exp(np.asarray(o[1], float)) for o in sub])
        rho = np.array([o[2] for o in sub])
        return {"s_mean": lr.mean(axis=0).round(3).tolist(),
                "s_std": lr.std(axis=0).round(3).tolist(),
                "rho_mean": float(rho.mean()), "rho_std": float(rho.std())}
    diag_st = {"nominal[20:60]": seg_stats(20, 60), "drift[120:200]": seg_stats(120, 200)}
    print("[corr] learned outputs on C1:", json.dumps(diag_st, ensure_ascii=False))

    # 配对检验
    def pair(a_mode, b_mode, ds):
        return RP.paired_stats(results[ds][a_mode]["rmse_win_per_traj"],
                               results[ds][b_mode]["rmse_win_per_traj"])

    cmp_cg_t0, cmp_cg_dg = {}, {}
    for ds in ("c1", "c2", "c3", "s9"):
        cmp_cg_t0[ds] = pair("corr_gate", "t0_gateonly", ds)
        cmp_cg_dg[ds] = pair("corr_gate", "diag_gate", ds)
    for ds in ("c1", "c2", "c3"):
        pass
    for tag, dic, dslist in (("corr_gate_vs_t0", cmp_cg_t0, ("c1", "c2", "c3")),
                             ("corr_gate_vs_diag_gate", cmp_cg_dg, ("c1", "c2", "c3"))):
        adj = holm([dic[d]["p_wilcoxon"] for d in dslist])
        for d, pa in zip(dslist, adj):
            dic[d]["p_holm"] = float(pa)

    print("\n=== corr_gate vs t0_gateonly ===")
    print(json.dumps(RP.sanitize(cmp_cg_t0), ensure_ascii=False, indent=2))
    print("=== corr_gate vs diag_gate ===")
    print(json.dumps(RP.sanitize(cmp_cg_dg), ensure_ascii=False, indent=2))

    summary = {}
    for ds in results:
        summary[ds] = {}
        for m in methods:
            a = results[ds][m]
            summary[ds][m] = {"rmse_win": a.get("rmse_win"), "rmse_drift": a.get("rmse_drift"),
                              "anees_drift": a.get("anees_drift"), "anees_nom": a.get("anees_nom"),
                              "gate_mild": a.get("gate_block_mild_rate"),
                              "gate_sev": a.get("gate_block_severe_rate"),
                              "gate_fb": a.get("gate_fallback_time_fraction")}
    print("\n=== summary ===")
    for ds, s in summary.items():
        print("--", ds)
        for m, a in s.items():
            print(f"  {m:12s} win={a['rmse_win']} drift={a['rmse_drift']} "
                  f"anees_drift={a['anees_drift']} mild={a['gate_mild']} sev={a['gate_sev']} fb={a['gate_fb']}")

    payload = {"settings": {"epochs": args.epochs},
               "models": {k: {"params": v["params"], "sec": v["sec"], "loss": v["loss"]
                              } for k, v in models.items()},
               "calib": {"gate_only": hist_only,
                         "diag": models["diag"]["qh"], "corr": models["corr"]["qh"]},
               "learned_on_c1": diag_st,
               "results": results, "cmp_corr_gate_vs_t0": cmp_cg_t0,
               "cmp_corr_gate_vs_diag_gate": cmp_cg_dg, "summary": summary}
    with open(od / "probe_corr_results.json", "w", encoding="utf-8") as f:
        json.dump(RP.sanitize(payload), f, ensure_ascii=False, indent=2)
    print("saved ->", od / "probe_corr_results.json")


if __name__ == "__main__":
    main()
