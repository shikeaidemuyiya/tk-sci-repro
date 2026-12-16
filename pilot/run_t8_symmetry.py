"""审读 v2 checklist #4：T8 协议对称稳健性核对。
把 T1–T4 也用与 T8 相同的正则化 + 验证集 best-checkpoint 协议重训（wd=2e-2, eval_every=10），
再用与 v2 相同的统一标定口径重标门控并在 7 个漂移场景上评估，与 T0（复用 hardening_results.json
中的逐轨迹 T0 值）做三窗口 TOST，验证"学习先验无稳态增益"不依赖"末 epoch、无 wd"的训练协议。

用法：python pilot/run_t8_symmetry.py
输出：results/hardening/symmetry_t1t4.json
"""
import sys, json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))

from src.config import M, W, T, T0, L_HIST, BASE_SEED, N_TEST
from src.data.synth import make_dataset, make_train_set
from src.models.mlp_prior import MLPPriorDim, NetWrap
from src.train.train_prior import train_prior_with_val
import run_hardening as RH

DRIFT_DS = ["s1", "s9", "s4", "s10", "s11", "h1", "h2"]


def main():
    torch.set_num_threads(4)
    od = ROOT / "results" / "hardening"
    old = json.load(open(od / "hardening_results.json", encoding="utf-8"))
    t0_pt = {ds: old["per_traj"][ds]["t0_gateonly"] for ds in DRIFT_DS}

    Ztr, Xtr = make_train_set(BASE_SEED, per_dim=True)
    Zval, Xval = make_dataset(10, T, BASE_SEED + 150, kind="nominal")
    Zval2, Xval2 = make_dataset(10, T, BASE_SEED + 150, kind="step", step_scale=2.0, t0=T0)
    Zval_all = np.concatenate([Zval, Zval2])
    Xval_all = np.concatenate([Xval, Xval2])
    Zcal, Xcal = make_dataset(20, 1000, BASE_SEED + 100, kind="nominal")

    scen = {
        "s1": make_dataset(N_TEST, T, BASE_SEED + 400, kind="step", step_scale=3.0, t0=T0),
        "s9": make_dataset(N_TEST, T, BASE_SEED + 500, kind="step", step_scale=5.0, t0=T0),
        "s4": make_dataset(N_TEST, T, BASE_SEED + 600, kind="heavy", heavy_df=3.0, t0=T0),
        "s10": make_dataset(N_TEST, T, BASE_SEED + 800, kind="qstep", q_scale=3.0,
                            r_vec=(3.0, 3.0), t0=T0),
        "s11": make_dataset(N_TEST, T, BASE_SEED + 900, kind="qstep", q_scale=3.0,
                            r_vec=(1.0, 1.0), t0=T0),
        "h1": make_dataset(N_TEST, T, BASE_SEED + 1000, kind="hstep", r_vec=(4.0, 1.0), t0=T0),
        "h2": make_dataset(N_TEST, T, BASE_SEED + 1100, kind="hstep", r_vec=(1.0, 4.0), t0=T0),
    }

    out = {}
    for tag, hid in (("T1", 8), ("T2", 16), ("T3", 32), ("T4", 64)):
        ck = od / f"{tag}_mlp_h{hid}_reg.pt"
        net = MLPPriorDim(L=L_HIST, m=M, hid=hid).double()
        if ck.exists():
            net.load_state_dict(torch.load(ck))
            sec, lh = 0.0, None
            print(f"[sym] reused {tag} reg ckpt")
        else:
            net, lh, sec = train_prior_with_val(net, Ztr, Xtr, Zval_all, Xval_all, epochs=120,
                                                lr=1e-3, wd=2e-2, seed=BASE_SEED,
                                                log_every=40, eval_every=10, select_best=True)
            torch.save(net.state_dict(), ck)
            print(f"[sym] trained {tag} reg sec={sec:.1f}")
        net = net.eval()
        nw = NetWrap(net, m=M)
        g, qh = RH.calibrate_net_gate_unified(Zcal, Xcal, nw)
        print(f"[sym] {tag} calib c0={qh[-1]['c0']:.3f} q={[round(x, 3) for x in qh[-1]['q']]}")

        per_ds = {}
        for ds in DRIFT_DS:
            Z, X = scen[ds]
            agg = RH.collect(Z, X, net=nw, gate=g)
            per_ds[ds] = agg

        rep = {}
        for wn in ("trans", "drift", "win"):
            key = f"rmse_{wn}"
            rows, pv = {}, []
            for ds in DRIFT_DS:
                st = RH.tost_block(per_ds[ds]["_per_traj"][key], t0_pt[ds][key])
                rows[ds] = st
                pv.append(st["p_wilcoxon"])
            adj = RH.holm(pv)
            for ds, pa in zip(DRIFT_DS, adj):
                rows[ds]["p_holm"] = float(pa)
            rep[wn] = rows

        summ = {}
        for wn in ("trans", "drift", "win"):
            rows = rep[wn]
            mr = float(np.mean([rows[ds]["mean_rel"] for ds in DRIFT_DS]))
            mx = float(max(abs(rows[ds]["mean_rel"]) for ds in DRIFT_DS))
            eq5 = float(np.mean([rows[ds]["equiv_5"] for ds in DRIFT_DS]))
            eq3 = float(np.mean([rows[ds]["equiv_3"] for ds in DRIFT_DS]))
            summ[wn] = {"mean_rel": mr, "max_abs_rel": mx, "eq5": eq5, "eq3": eq3}
            print(f"[sym] {tag} {wn}: mean_rel={mr*100:+.2f}% max|rel|={mx*100:.2f}% "
                  f"eq5={eq5:.2f} eq3={eq3:.2f}")

        out[tag] = {"hid": hid, "train_sec": sec, "calib": qh,
                    "nom": {k: v for k, v in per_ds.get("nom", {}).items()},
                    "report": rep, "summary": summ,
                    "per_traj": {ds: per_ds[ds]["_per_traj"] for ds in DRIFT_DS}}
        with open(od / "symmetry_t1t4.json", "w", encoding="utf-8") as f:
            json.dump(RH.RP.sanitize(out), f, ensure_ascii=False, indent=2)
        print(f"[sym] saved partial -> {od / 'symmetry_t1t4.json'}")
    print("done")


if __name__ == "__main__":
    main()
