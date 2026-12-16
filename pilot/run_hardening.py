"""加固轮（按 audit-exp-report-review-v1 的 P0/P1/P2）：多窗口 TOST + CI + 界值灵敏度
+ T8 正则化重训 + gate_only 公平标定 + gate vs nogate 对照 + 漂移感知 oracle。

用法：python pilot/run_hardening.py [--skip-train]
"""
import sys, json, argparse
from pathlib import Path
import numpy as np
import torch
from scipy.stats import wilcoxon, ttest_1samp, t as tdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))

from src.config import M, W, T, T0, L_HIST, BASE_SEED, N_TEST
from src.data.synth import make_dataset, make_train_set
from src.models.mlp_prior import MLPPriorDim, NetWrap
from src.models.conv_prior import ConvPrior
from src.train.train_prior import train_prior, train_prior_with_val
from src.gate.conformal import BlockConformalGate
from src.sim import simulate
import run_pilot as RP

WIN = {"trans": (60, 100), "drift": (60, 200), "win": (100, 120), "full": (20, 200)}
BOUNDS = (0.03, 0.05, 0.10)


# ---------------------------------------------------------------- 指标
def _rmse(e):
    return float(np.sqrt(np.mean(np.sum(e ** 2, axis=1)))) if len(e) else float("nan")


def traj_metrics(r, xtrue):
    err = r["xhat"] - xtrue
    nrm = np.linalg.norm(err, axis=1)
    out = {f"rmse_{k}": _rmse(err[a:b]) for k, (a, b) in WIN.items()}
    out["peak"] = float(nrm[60:].max())
    base = float(np.median(nrm[20:60]))
    rec = float("inf")
    for k in range(60, T - 20 + 1):
        if float(np.mean(nrm[k:k + 20])) <= 1.2 * base:
            rec = float(k - 60)
            break
    out["recov"] = rec
    return out


def collect(Z, X, idx=None, **kw):
    n = Z.shape[0] if idx is None else len(idx)
    keys = None
    rows = []
    blocks_acc = []
    for i in (range(n) if idx is None else idx):
        r = simulate(Z[i], X[i], **kw)
        m = traj_metrics(r, X[i])
        keys = list(m.keys())
        rows.append(m)
        blocks_acc.append(r["blocks"])
    agg = {k: float(np.mean([row[k] for row in rows])) for k in keys}
    agg["_per_traj"] = {k: [row[k] for row in rows] for k in keys}
    # 门控自带 burn_in=1 预热块，初始瞬态已剔除；此处统计全部已判决块
    states = [b["state"] for bl in blocks_acc for b in bl]
    fl = [bool(b.get("mild_flag", False)) for bl in blocks_acc for b in bl]
    sv = [bool(b.get("severe_flag", False)) for bl in blocks_acc for b in bl]
    if states:
        agg["mild"] = float(np.mean(fl))
        agg["sev"] = float(np.mean(sv))
        agg["fb"] = float(sum(s in ("severe", "recovery") for s in states) / len(states))
    return agg


# ---------------------------------------------------------------- 统计
def tost_block(a, b, bounds=BOUNDS, n_boot=2000, rng=None):
    """a,b: 每轨迹指标（越大越差）。rel=(a-b)/b，正=更差。"""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b) & (b != 0)
    a, b = a[ok], b[ok]
    n = len(a)
    rel = (a - b) / b
    mean_rel = float(rel.mean())
    se = float(rel.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    tq = float(tdist.ppf(0.95, n - 1)) if n > 1 else float("nan")
    ci_lo, ci_hi = mean_rel - tq * se, mean_rel + tq * se
    rng = rng or np.random.default_rng(0)
    bs = np.array([rel[rng.integers(0, n, n)].mean() for _ in range(n_boot)]) if n > 1 else np.array([mean_rel])
    bci_lo, bci_hi = float(np.percentile(bs, 5)), float(np.percentile(bs, 95))
    out = {"n": n, "mean_rel": mean_rel,
           "ratio_of_means": float((np.mean(a) - np.mean(b)) / np.mean(b)),
           "mean_a": float(np.mean(a)), "mean_b": float(np.mean(b)),
           "ci90_analytic": [ci_lo, ci_hi], "ci90_boot": [bci_lo, bci_hi]}
    try:
        out["p_wilcoxon"] = float(wilcoxon(a, b).pvalue)
    except Exception:
        out["p_wilcoxon"] = float("nan")
    for bd in bounds:
        p1 = float(ttest_1samp(rel, -bd, alternative="greater").pvalue) if n > 1 else float("nan")
        p2 = float(ttest_1samp(rel, bd, alternative="less").pvalue) if n > 1 else float("nan")
        out[f"tost_p_{int(bd*100)}"] = float(max(p1, p2)) if np.isfinite(p1) and np.isfinite(p2) else float("nan")
        out[f"equiv_{int(bd*100)}"] = bool(out[f"tost_p_{int(bd*100)}"] < 0.05)
    return out


def holm(p):
    p = np.asarray(p, float)
    n = len(p)
    idx = np.argsort(p)
    adj = np.empty(n)
    prev = 0.0
    for r, i in enumerate(idx):
        prev = max(prev, min(1.0, (n - r) * p[i]))
        adj[i] = prev
    return adj


# ---------------------------------------------------------------- gate_only 公平标定
def calibrate_gate_only_fair(Zc, Xc, search=(1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5),
                             n_search=5, n_passes=3, m=M):
    """1) 一维搜索 s_init 使 monitor-only 的中位 NIS ≈ m；
       2) monitor-only(at s_init) 估 c0（半 A 中位）与阈值（半 B）；
       3) 带门控重算阈值（c0 固定）。与网络档同口径。"""
    best_s, best_err = 1.0, float("inf")
    for s in search:
        tb = []
        for i in range(n_search):
            r = simulate(Zc[i], Xc[i], fixed_log_q=0.0, fixed_log_r=float(np.log(s)),
                         record_blocks=True)
            tb += [b["T"] for b in r["blocks"]]
        e = abs(float(np.median(tb)) - m)
        if e < best_err:
            best_s, best_err = float(s), e
    s_init = best_s

    gate = BlockConformalGate(m, W=W, alpha1=RP.ALPHA1, alpha2=RP.ALPHA2,
                              k_persist=RP.K_PERSIST, h_recover=RP.H_RECOVER,
                              eta=RP.ETA, gate_only=True)
    gate.s_init = s_init
    gate.reset()
    blocks = []
    for i in range(Zc.shape[0]):
        r = simulate(Zc[i], Xc[i], fixed_log_q=0.0, fixed_log_r=float(np.log(s_init)),
                     record_blocks=True)
        blocks.append(np.array([b["T"] for b in r["blocks"]], float))
    gate.calibrate(blocks)                      # c0 = 半 A 中位（与网络档一致）
    hist = [{"pass": 0, "q": gate.thresholds().tolist(), "c0": gate.c0, "s_init": s_init}]
    for p in range(1, n_passes + 1):
        gate.reset()
        blocks = []
        for i in range(Zc.shape[0]):
            r = simulate(Zc[i], Xc[i], gate=gate)
            blocks.append(np.array([b["T"] for b in r["blocks"]], float))
        c0_fix = gate.c0
        gate.calibrate(blocks, c0_fixed=c0_fix)
        hist.append({"pass": p, "q": gate.thresholds().tolist(), "c0": gate.c0})
    gate.reset()
    return gate, hist


def calibrate_net_gate_unified(Zc, Xc, nw, n_passes=3):
    """与 run_pilot.calibrate_net_gate 同逻辑（c0 只在 pass1 估一次并固定）。"""
    gate = BlockConformalGate(M, W=W, alpha1=RP.ALPHA1, alpha2=RP.ALPHA2,
                              k_persist=RP.K_PERSIST, h_recover=RP.H_RECOVER, eta=RP.ETA)
    blocks, _ = RP.collect_blocks(Zc, Xc, net=nw, gate=None)
    gate.calibrate(blocks)
    c0_fix = gate.c0
    hist = [{"pass": 1, "q": gate.thresholds().tolist(), "c0": c0_fix}]
    for p in range(2, n_passes + 1):
        blocks, _ = RP.collect_blocks(Zc, Xc, net=nw, gate=gate)
        gate.calibrate(blocks, c0_fixed=c0_fix)
        hist.append({"pass": p, "q": gate.thresholds().tolist(), "c0": c0_fix})
    gate.reset()
    return gate, hist


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-train", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    od = ROOT / "results" / "hardening"
    od.mkdir(parents=True, exist_ok=True)

    Ztr, Xtr = make_train_set(BASE_SEED, per_dim=True)
    Zval, Xval = make_dataset(10, T, BASE_SEED + 150, kind="nominal")
    Zval2, Xval2 = make_dataset(10, T, BASE_SEED + 150, kind="step", step_scale=2.0, t0=T0)
    Zval_all = np.concatenate([Zval, Zval2]); Xval_all = np.concatenate([Xval, Xval2])
    Zcal, Xcal = make_dataset(20, 1000, BASE_SEED + 100, kind="nominal")

    scen = {
        "nom200": (make_dataset(N_TEST, T, BASE_SEED + 300, kind="nominal"), None),
        "s1": (make_dataset(N_TEST, T, BASE_SEED + 400, kind="step", step_scale=3.0, t0=T0),
               (0.0, float(np.log(6.0)))),
        "s9": (make_dataset(N_TEST, T, BASE_SEED + 500, kind="step", step_scale=5.0, t0=T0),
               (0.0, float(np.log(10.0)))),
        "s4": (make_dataset(N_TEST, T, BASE_SEED + 600, kind="heavy", heavy_df=3.0, t0=T0),
               (0.0, float(np.log(2.0)))),
        "s10": (make_dataset(N_TEST, T, BASE_SEED + 800, kind="qstep", q_scale=3.0,
                             r_vec=(3.0, 3.0), t0=T0), (float(np.log(3.0)), float(np.log(6.0)))),
        "s11": (make_dataset(N_TEST, T, BASE_SEED + 900, kind="qstep", q_scale=3.0,
                             r_vec=(1.0, 1.0), t0=T0), (float(np.log(3.0)), float(np.log(2.0)))),
        "h1": (make_dataset(N_TEST, T, BASE_SEED + 1000, kind="hstep", r_vec=(4.0, 1.0), t0=T0),
               (0.0, [float(np.log(8.0)), float(np.log(2.0))])),
        "h2": (make_dataset(N_TEST, T, BASE_SEED + 1100, kind="hstep", r_vec=(1.0, 4.0), t0=T0),
               (0.0, [float(np.log(2.0)), float(np.log(8.0))])),
    }

    # ---------- 模型 ----------
    tiers = {}
    for tag, hid in (("T1", 8), ("T2", 16), ("T3", 32), ("T4", 64)):
        net = MLPPriorDim(L=L_HIST, m=M, hid=hid).double()
        net.load_state_dict(torch.load(ROOT / f"results/gate_day1/{tag}_mlp_h{hid}.pt"))
        tiers[tag] = net.eval()
    cnn = ConvPrior(L=L_HIST, m=M, ch=16, hid=64).double()
    cnn.load_state_dict(torch.load(ROOT / "results/audit/T5_cnn.pt"))
    tiers["T5"] = cnn.eval()
    print("[hard] loaded T1-T5")

    # T8：正则化 + best-checkpoint（P0-2）
    t8_path = od / "T8_mlp_h256_reg.pt"
    t8 = MLPPriorDim(L=L_HIST, m=M, hid=256).double()
    if t8_path.exists() and args.skip_train:
        t8.load_state_dict(torch.load(t8_path))
        t8_sec, t8_loss = 0.0, float("nan")
        print("[hard] reused T8 reg checkpoint")
    else:
        t8, lh, t8_sec = train_prior_with_val(t8, Ztr, Xtr, Zval_all, Xval_all, epochs=120,
                                              lr=1e-3, wd=2e-2, seed=BASE_SEED,
                                              log_every=20, eval_every=10, select_best=True)
        torch.save(t8.state_dict(), t8_path)
        t8_loss = lh[-1][1]
        print(f"[hard] T8 reg trained sec={t8_sec:.1f} loss={t8_loss:.4f}")
    tiers["T8"] = t8.eval()

    # ---------- 标定（统一口径） ----------
    gate_only_obj, hist_only = calibrate_gate_only_fair(Zcal, Xcal)
    print("[hard] gate_only fair calib:", json.dumps(hist_only[-1], ensure_ascii=False))

    methods = {
        "kf_bias": dict(fixed_log_q=0.0, fixed_log_r=0.0),
        "t0_gateonly": dict(gate=gate_only_obj),
    }
    calib_log = {"gate_only": hist_only}
    for tag, net in tiers.items():
        nw = NetWrap(net, m=M)
        g, qh = calibrate_net_gate_unified(Zcal, Xcal, nw)
        calib_log[tag] = qh
        methods[f"{tag}_gate"] = dict(net=nw, gate=g)
        methods[f"{tag}_nogate"] = dict(net=nw)
        print(f"[hard] {tag} calib q={[round(x,3) for x in qh[-1]['q']]} c0={qh[-1]['c0']:.3f}")

    # ---------- 评估 ----------
    res = {}
    for ds, ((Z, X), orc) in scen.items():
        res[ds] = {}
        for mname, kw in methods.items():
            res[ds][mname] = collect(Z, X, **kw)
        if orc is not None:                        # 漂移感知 oracle（P1-2 口径修复）
            oq, orv = orc
            res[ds]["oracle_drift"] = collect(Z, X, fixed_log_q=oq, fixed_log_r=orv)
        print(f"[hard] eval {ds} done")

    # ---------- A-E1/A-E2 多窗口 TOST ----------
    drift_ds = ["s1", "s9", "s4", "s10", "s11", "h1", "h2"]
    report = {}
    for tag in tiers:
        per_win = {}
        for wname in ("trans", "drift", "win"):
            key = f"rmse_{wname}"
            rows, pv = {}, []
            for ds in drift_ds:
                st = tost_block(res[ds][f"{tag}_gate"]["_per_traj"][key],
                                res[ds]["t0_gateonly"]["_per_traj"][key])
                rows[ds] = st
                pv.append(st["p_wilcoxon"])
            adj = holm(pv)
            for ds, pa in zip(drift_ds, adj):
                rows[ds]["p_holm"] = float(pa)
            per_win[wname] = rows
        # gate vs nogate（P1-4）
        gn = {}
        for wname in ("trans", "drift", "win"):
            key = f"rmse_{wname}"
            gn[wname] = {ds: tost_block(res[ds][f"{tag}_gate"]["_per_traj"][key],
                                        res[ds][f"{tag}_nogate"]["_per_traj"][key])
                         for ds in drift_ds}
        report[tag] = {"vs_t0": per_win, "gate_vs_nogate": gn}

    # ---------- 控制量：窗口对先验的敏感度（P0-1 佐证） ----------
    sens = {}
    for ds in drift_ds:
        sens[ds] = {}
        for wname in ("trans", "drift", "win"):
            key = f"rmse_{wname}"
            a = res[ds]["kf_bias"]["_per_traj"][key]
            b = res[ds]["oracle_drift"]["_per_traj"][key]
            sens[ds][wname] = {"kf_bias": float(np.mean(a)), "oracle": float(np.mean(b)),
                               "reduction": float((np.mean(a) - np.mean(b)) / np.mean(a))}

    # ---------- 汇总打印 ----------
    print("\n=== 窗口敏感度：kf_bias → drift-aware oracle 的 RMSE 降幅 ===")
    print(f"{'场景':6s} {'trans[60,100)':>14s} {'drift[60,200)':>14s} {'win[100,120)':>14s}")
    for ds in drift_ds:
        s = sens[ds]
        print(f"{ds:6s} {s['trans']['reduction']*100:13.1f}% "
              f"{s['drift']['reduction']*100:13.1f}% {s['win']['reduction']*100:13.1f}%")

    print("\n=== T0 vs tiers：各窗口 mean_rel（负=tier 更好）与 TOST±5% 等效率 ===")
    for tag in tiers:
        for wname in ("trans", "drift", "win"):
            rows = report[tag]["vs_t0"][wname]
            mr = np.mean([rows[ds]["mean_rel"] for ds in drift_ds])
            eq = np.mean([rows[ds]["equiv_5"] for ds in drift_ds])
            eq3 = np.mean([rows[ds]["equiv_3"] for ds in drift_ds])
            mx = max(abs(rows[ds]["mean_rel"]) for ds in drift_ds)
            print(f"  {tag} {wname:6s} mean_rel={mr*100:+6.2f}% max|rel|={mx*100:5.2f}% "
                  f"eq@5%={eq:.2f} eq@3%={eq3:.2f}")

    print("\n=== gate vs nogate：mean_rel（正=门控更差） ===")
    for tag in tiers:
        for wname in ("trans", "drift", "win"):
            rows = report[tag]["gate_vs_nogate"][wname]
            mr = np.mean([rows[ds]["mean_rel"] for ds in drift_ds])
            print(f"  {tag} {wname:6s} mean_rel={mr*100:+7.2f}%")

    print("\n=== 名义门控统计（nom200） ===")
    for mname in ("t0_gateonly", "T4_gate", "T5_gate", "T8_gate"):
        a = res["nom200"][mname]
        print(f"  {mname:12s} mild={a.get('mild',float('nan')):.3f} sev={a.get('sev',float('nan')):.3f} "
              f"fb={a.get('fb',float('nan')):.3f} rmse_full={a['rmse_full']:.4f}")

    payload = {"settings": {"t8_sec": t8_sec, "t8_loss": t8_loss},
               "calib": calib_log, "window_sensitivity": sens,
               "report": report, "nom_stats": {k: {kk: vv for kk, vv in v.items()
                                                   if not kk.startswith("_")}
                                               for k, v in res["nom200"].items()},
               "tables": {ds: {m: {k: v for k, v in a.items() if not k.startswith("_")}
                               for m, a in res[ds].items()} for ds in res},
               "per_traj": {ds: {m: a["_per_traj"] for m, a in res[ds].items()} for ds in res}}
    with open(od / "hardening_results.json", "w", encoding="utf-8") as f:
        json.dump(RP.sanitize(payload), f, ensure_ascii=False, indent=2)
    print("saved ->", od / "hardening_results.json")


if __name__ == "__main__":
    main()
