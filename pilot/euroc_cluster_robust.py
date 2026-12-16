"""EuRoC 半实测：cluster-robust 重分析（审读 paper-draft-v1 P0-3）。

EuRoC 测试集为 3 个真值窗 × 6 噪声种子 = 18 trials；6 个种子共享同一段真值轨迹，
有效独立单元是 3 个窗口（cluster）。本脚本对关键端点同时给出：
  - trial 口径（n=18，论文原口径，t 检验/Wilcoxon 仅作对照）
  - cluster 口径：3 个窗口各自的 mean_rel、cluster 均值、cluster t 区间（df=2, t=2.92）、
    cluster t 双侧 p、按窗口重抽样的 cluster bootstrap CI90（B=5000）、
    精确 sign-flip 置换 p（3 个 cluster 的最小可能值=0.25）。
数据：results/euroc/ckpt_eval_*.json（主表）与 results/euroc/euroc_qcurve.json（剂量曲线，含逐 trial）。

用法：python pilot/euroc_cluster_robust.py
输出：results/euroc/euroc_cluster_robust.json、euroc-cluster-robust-v1.md
"""
import sys, json
from pathlib import Path
import numpy as np
from scipy.stats import ttest_1samp, wilcoxon, t as tdist

ROOT = Path(__file__).resolve().parents[1]
EU = ROOT / "results" / "euroc"
PER = 6                      # 每个真值窗 6 个噪声种子
N_CL = 3                     # 3 个测试窗（W3,W4,W5）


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


def cluster_stats(a, b, B=5000, seed=0):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    rel = (a - b) / b
    n = len(rel)
    mean_rel = float(rel.mean())
    se = float(rel.std(ddof=1) / np.sqrt(n))
    tq = float(tdist.ppf(0.95, n - 1))
    # cluster = 每 6 个连续 trial 一个真值窗
    cl = np.array([rel[i * PER:(i + 1) * PER].mean() for i in range(N_CL)])
    cl_mean = float(cl.mean())
    cl_se = float(cl.std(ddof=1) / np.sqrt(N_CL))
    tq2 = float(tdist.ppf(0.95, N_CL - 1))
    t_stat = cl_mean / cl_se if cl_se > 0 else float("inf")
    p_cluster_t = float(2 * tdist.sf(abs(t_stat), N_CL - 1)) if np.isfinite(t_stat) else 0.0
    # cluster bootstrap：对 3 个窗口重抽样
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(B):
        idx = rng.integers(0, N_CL, N_CL)
        boots.append(cl[idx].mean())
    bs = np.array(boots)
    ci_boot = [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]
    # 精确 sign-flip（3 个 cluster，所有 2^3 符号组合）
    signs = np.array([[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1],
                      [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]], float)
    perm = np.abs(signs @ cl) / N_CL
    p_signflip = float(np.mean(perm >= abs(cl_mean) - 1e-15))
    # trial 口径对照
    p_trial = float(ttest_1samp(rel, 0.0).pvalue)
    try:
        p_wil = float(wilcoxon(a, b).pvalue)
    except Exception:
        p_wil = float("nan")
    return {"n": n, "mean_rel": mean_rel,
            "trial_ci90": [float(mean_rel - tq * se), float(mean_rel + tq * se)],
            "p_trial_t": p_trial, "p_wilcoxon": p_wil,
            "cluster_rel": [float(x) for x in cl],
            "cluster_mean_rel": cl_mean, "cluster_se": cl_se,
            "cluster_ci90_t_df2": [float(cl_mean - tq2 * cl_se),
                                   float(cl_mean + tq2 * cl_se)],
            "p_cluster_t_df2": p_cluster_t,
            "cluster_boot_ci90": ci_boot,
            "p_signflip_exact": p_signflip,
            "windows_same_sign": int(np.sum(np.sign(cl) == np.sign(cl_mean)))}


def main():
    out = {"main": {}, "qcurve": {}}

    # ---------- 主表场景（ckpt_eval_*.json） ----------
    comps = [("t0_vs_kf", "t0_gateonly", "kf_bias"),
             ("T4_vs_T0", "T4_gate", "t0_gateonly"),
             ("T8_vs_T0", "T8_gate", "t0_gateonly"),
             ("T4_gate_vs_nogate", "T4_gate", "T4_nogate")]
    for ds in ["nom", "r3x", "r5x", "rheavy", "hstep", "q3x", "qr"]:
        d = json.load(open(EU / f"ckpt_eval_{ds}.json", encoding="utf-8"))
        out["main"][ds] = {}
        for name, ma, mb in comps:
            if ma not in d or mb not in d:
                continue
            out["main"][ds][name] = cluster_stats(d[ma]["rmse_win_per_traj"],
                                                  d[mb]["rmse_win_per_traj"])
        print(f"[main] {ds} done", flush=True)

    # ---------- 剂量曲线（euroc_qcurve.json，需含 rmse_win_per_traj） ----------
    qc = json.load(open(EU / "euroc_qcurve.json", encoding="utf-8"))
    have = all("rmse_win_per_traj" in qc[k] for k in qc)
    if not have:
        raise SystemExit("euroc_qcurve.json 尚无 rmse_win_per_traj，请先重跑 pilot/run_euroc_qcurve.py")
    for kind, d in qc.items():
        pt = d["rmse_win_per_traj"]
        out["qcurve"][kind] = {
            "t0_vs_kf": cluster_stats(pt["t0_gateonly"], pt["kf_bias"]),
            "T4_vs_T0": cluster_stats(pt["T4_gate"], pt["t0_gateonly"]),
        }
        print(f"[qcurve] {kind} done", flush=True)
    # 族内 Holm（按 cluster t p 与 trial p 各一套）
    for fam in (["r2x", "r3x", "r5x", "r8x"], ["q2x", "q3x", "q5x", "q10x"]):
        pc = [out["qcurve"][k]["t0_vs_kf"]["p_cluster_t_df2"] for k in fam]
        pt = [out["qcurve"][k]["t0_vs_kf"]["p_wilcoxon"] for k in fam]
        for k, a, b in zip(fam, holm(pc), holm(pt)):
            out["qcurve"][k]["t0_vs_kf"]["p_holm_cluster_family"] = float(a)
            out["qcurve"][k]["t0_vs_kf"]["p_holm_trial_family"] = float(b)

    with open(EU / "euroc_cluster_robust.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # ---------- markdown 摘要 ----------
    L = []
    A = L.append
    A("# EuRoC 半实测 cluster-robust 重分析（3 真值窗 cluster）")
    A("")
    A("> 生成：`pilot/euroc_cluster_robust.py` ← `results/euroc/ckpt_eval_*.json`、`euroc_qcurve.json`")
    A("> 口径：18 trials = 3 真值窗（cluster）× 6 噪声种子（cluster 内共享真值轨迹）。")
    A("> `mean_rel` = 逐 trial 相对差的均值；`cluster_rel` = 3 个窗口各自的 mean_rel；")
    A("> `CI90(trial)` 为 n=18 t 区间（原口径）；`cluster CI90` 为 df=2 的 t 区间；")
    A("> `boot CI90` 为按窗口重抽样的 cluster bootstrap（B=5000）；`p_signflip` 为 3 cluster 精确符号置换 p（下限 0.25）。")
    A("")

    A("## 1. 剂量曲线（T0 vs kf_bias，win 窗）")
    A("")
    A("| 场景 | mean_rel | trial CI90 | p_wil(n=18) | cluster 3 窗 mean_rel | cluster CI90(df=2) | boot CI90 | p_cluster_t | p_signflip | 窗同号 | Holm(cluster) |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for fam in (["r2x", "r3x", "r5x", "r8x"], ["q2x", "q3x", "q5x", "q10x"]):
        for k in fam:
            s = out["qcurve"][k]["t0_vs_kf"]
            cl = ", ".join(f"{x * 100:+.2f}%" for x in s["cluster_rel"])
            A(f"| {k} | {s['mean_rel'] * 100:+.2f}% | [{s['trial_ci90'][0] * 100:+.2f}, {s['trial_ci90'][1] * 100:+.2f}] | "
              f"{s['p_wilcoxon']:.4f} | {cl} | [{s['cluster_ci90_t_df2'][0] * 100:+.2f}, {s['cluster_ci90_t_df2'][1] * 100:+.2f}] | "
              f"[{s['cluster_boot_ci90'][0] * 100:+.2f}, {s['cluster_boot_ci90'][1] * 100:+.2f}] | "
              f"{s['p_cluster_t_df2']:.4f} | {s['p_signflip_exact']:.2f} | {s['windows_same_sign']}/3 | "
              f"{s['p_holm_cluster_family']:.4f} |")
    A("")
    A("## 2. 主表关键端点（ckpt_eval_*.json，win 窗）")
    A("")
    A("| 场景 | 比较 | mean_rel | p_wil(n=18) | cluster 3 窗 mean_rel | cluster CI90(df=2) | boot CI90 | p_cluster_t | p_signflip | 窗同号 |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for ds, comps_ in out["main"].items():
        for name, s in comps_.items():
            if name not in ("t0_vs_kf", "T4_vs_T0", "T8_vs_T0"):
                continue
            cl = ", ".join(f"{x * 100:+.2f}%" for x in s["cluster_rel"])
            A(f"| {ds} | {name} | {s['mean_rel'] * 100:+.2f}% | {s['p_wilcoxon']:.4f} | {cl} | "
              f"[{s['cluster_ci90_t_df2'][0] * 100:+.2f}, {s['cluster_ci90_t_df2'][1] * 100:+.2f}] | "
              f"[{s['cluster_boot_ci90'][0] * 100:+.2f}, {s['cluster_boot_ci90'][1] * 100:+.2f}] | "
              f"{s['p_cluster_t_df2']:.4f} | {s['p_signflip_exact']:.2f} | {s['windows_same_sign']}/3 |")
    A("")
    md = EU / ".." / ".." / "euroc-cluster-robust-v1.md"
    md.write_text("\n".join(L), encoding="utf-8")
    print("wrote", md.resolve())


if __name__ == "__main__":
    main()
