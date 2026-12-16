"""A-E1 跨家族审计表 + A-E2 TOST 等效性检验（audit-first 主线实验）。

档位（统一训练分布 make_train_set(per_dim=True)）：
  T0 gate_only(0 参) / T1 h8 / T2 h16 / T3 h32 / T4 h64 / T5 1D-CNN / T8 MLP h256
场景：nom200, S1(3x), S9(5x), S4(重尾), S10(Q+R 3x), S11(Q 3x), H1(4,1), H2(1,4)
主指标：win 窗 RMSE（20 条配对）；TOST 等效界 ±5%。
用法：python pilot/run_audit_ae1_ae2.py
"""
import sys, json
from pathlib import Path
import numpy as np
import torch
from scipy.stats import wilcoxon, ttest_1samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))

from src.config import M, W, T, T0, L_HIST, BASE_SEED, N_TEST
from src.data.synth import make_dataset, make_train_set
from src.models.mlp_prior import MLPPriorDim, NetWrap
from src.models.conv_prior import ConvPrior
from src.train.train_prior import train_prior
import run_pilot as RP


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


def tost_paired(rel, bound=0.05):
    """配对等效性检验：H0 |mean(rel)| >= bound。返回 TOST p（<0.05 判等效）。"""
    try:
        _, p1 = ttest_1samp(rel, -bound, alternative="greater")
        _, p2 = ttest_1samp(rel, bound, alternative="less")
        return float(max(p1, p2))
    except Exception:
        return float("nan")


def main():
    torch.set_num_threads(4)
    od = ROOT / "results" / "audit"
    od.mkdir(parents=True, exist_ok=True)

    Ztr, Xtr = make_train_set(BASE_SEED, per_dim=True)
    Zcal, Xcal = make_dataset(20, 1000, BASE_SEED + 100, kind="nominal")
    drift = {"nom": (20, 60), "drift": (60, 200), "win": (100, 120)}
    data = {
        "nom200": (make_dataset(N_TEST, T, BASE_SEED + 300, kind="nominal"), {"nom": (20, 200)}),
        "s1": (make_dataset(N_TEST, T, BASE_SEED + 400, kind="step", step_scale=3.0, t0=T0), drift),
        "s9": (make_dataset(N_TEST, T, BASE_SEED + 500, kind="step", step_scale=5.0, t0=T0), drift),
        "s4": (make_dataset(N_TEST, T, BASE_SEED + 600, kind="heavy", heavy_df=3.0, t0=T0), drift),
        "s10": (make_dataset(N_TEST, T, BASE_SEED + 800, kind="qstep", q_scale=3.0,
                             r_vec=(3.0, 3.0), t0=T0), drift),
        "s11": (make_dataset(N_TEST, T, BASE_SEED + 900, kind="qstep", q_scale=3.0,
                             r_vec=(1.0, 1.0), t0=T0), drift),
        "h1": (make_dataset(N_TEST, T, BASE_SEED + 1000, kind="hstep", r_vec=(4.0, 1.0), t0=T0), drift),
        "h2": (make_dataset(N_TEST, T, BASE_SEED + 1100, kind="hstep", r_vec=(1.0, 4.0), t0=T0), drift),
    }

    # ---------- 模型：复用 T1-T4 权重；新训 T5(CNN) 与 T8(h256) ----------
    tiers = {}
    specs = [("T1", "mlp", 8, ROOT / "results/gate_day1/T1_mlp_h8.pt"),
             ("T2", "mlp", 16, ROOT / "results/gate_day1/T2_mlp_h16.pt"),
             ("T3", "mlp", 32, ROOT / "results/gate_day1/T3_mlp_h32.pt"),
             ("T4", "mlp", 64, ROOT / "results/gate_day1/T4_mlp_h64.pt")]
    for tag, kind, hid, path in specs:
        net = MLPPriorDim(L=L_HIST, m=M, hid=hid).double()
        net.load_state_dict(torch.load(path))
        net.eval()
        tiers[tag] = net
        print(f"[audit] loaded {tag} params={sum(p.numel() for p in net.parameters())}")

    torch.manual_seed(BASE_SEED)
    cnn = ConvPrior(L=L_HIST, m=M, ch=16, hid=64).double()
    cnn, lh, sec = train_prior(cnn, Ztr, Xtr, epochs=120, lr=1e-3, seed=BASE_SEED, log_every=200)
    torch.save(cnn.state_dict(), od / "T5_cnn.pt")
    tiers["T5"] = cnn.eval()
    print(f"[audit] trained T5 cnn params={sum(p.numel() for p in cnn.parameters())} "
          f"sec={sec:.1f} loss={lh[-1][1]:.4f}")

    torch.manual_seed(BASE_SEED)
    big = MLPPriorDim(L=L_HIST, m=M, hid=256).double()
    big, lh, sec = train_prior(big, Ztr, Xtr, epochs=120, lr=1e-3, seed=BASE_SEED, log_every=200)
    torch.save(big.state_dict(), od / "T8_mlp_h256.pt")
    tiers["T8"] = big.eval()
    print(f"[audit] trained T8 mlp256 params={sum(p.numel() for p in big.parameters())} "
          f"sec={sec:.1f} loss={lh[-1][1]:.4f}")

    # ---------- 标定（每档独立） ----------
    gate_only_obj, _ = RP.calibrate_gate_only(Zcal, Xcal)
    methods = {"t0_gateonly": dict(gate=gate_only_obj)}
    gates = {}
    for tag, net in tiers.items():
        nw = NetWrap(net, m=M)
        g, qh = RP.calibrate_net_gate(Zcal, Xcal, nw)
        gates[tag] = g
        methods[f"{tag}_gate"] = dict(net=nw, gate=g)
        methods[f"{tag}_nogate"] = dict(net=nw)
        print(f"[audit] calibrated {tag}: q={[round(x,3) for x in qh[-1]['q']]}")

    # ---------- 评估 ----------
    results = {}
    for ds in data:
        (Z, X), segs = data[ds]
        results[ds] = RP.eval_dataset(Z, X, methods, segs,
                                      t0_for_delay=(T0 if ds != "nom200" else None))
        print(f"[audit] eval {ds} done")

    # ---------- A-E1/A-E2 汇总 ----------
    drift_ds = ["s1", "s9", "s4", "s10", "s11", "h1", "h2"]
    audit = {}
    for tag in tiers:
        rows = {}
        pv, rels = [], []
        for ds in drift_ds:
            a = np.asarray(results[ds][f"{tag}_gate"]["rmse_win_per_traj"], float)
            b = np.asarray(results[ds]["t0_gateonly"]["rmse_win_per_traj"], float)
            rel = (a - b) / b                      # >0 = tier 比 T0 差；<0 = tier 更好
            try:
                p = float(wilcoxon(a, b).pvalue)
            except Exception:
                p = float("nan")
            tp = tost_paired(rel, 0.05)
            rows[ds] = {"rel_diff_mean": float(rel.mean()),
                        "p_wilcoxon": p, "tost_p": tp,
                        "equivalent_pm5": bool(tp < 0.05)}
            pv.append(p)
            rels.append(float(rel.mean()))
        adj = holm(pv)
        for ds, pa in zip(drift_ds, adj):
            rows[ds]["p_holm"] = float(pa)
        sig_better = [ds for ds in drift_ds
                      if rows[ds]["p_holm"] < 0.05 and rows[ds]["rel_diff_mean"] <= -0.05]
        equiv_rate = float(np.mean([rows[ds]["equivalent_pm5"] for ds in drift_ds]))
        audit[tag] = {"rows": rows, "sig_better_5pct": sig_better,
                      "equivalent_rate": equiv_rate}
        print(f"[audit] {tag}: equivalent_rate={equiv_rate:.2f} sig_better_5pct={sig_better}")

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

    print("\n=== win RMSE (gate methods) ===")
    for ds in data:
        row = " ".join(f"{m}={summary[ds][m]['rmse_win']:.3f}"
                       for m in ("t0_gateonly", "T1_gate", "T2_gate", "T3_gate",
                                 "T4_gate", "T5_gate", "T8_gate")
                       if summary[ds][m]["rmse_win"] is not None)
        print(f"{ds:7s} {row}")

    payload = {"tiers_params": {k: int(sum(p.numel() for p in v.parameters())) for k, v in tiers.items()},
               "results": results, "audit": audit, "summary": summary}
    with open(od / "ae1_ae2_results.json", "w", encoding="utf-8") as f:
        json.dump(RP.sanitize(payload), f, ensure_ascii=False, indent=2)
    print("saved ->", od / "ae1_ae2_results.json")


if __name__ == "__main__":
    main()
