# -*- coding: utf-8 -*-
"""EuRoC 多序列 pooled cluster 分析 + 报告（euroc-audit-report-v2）。

cluster 单元 = 每个测试真值窗（窗内 6 个噪声种子聚合为 1 个 cluster 均值）。
MH_01 复用 results/euroc/euroc_qcurve.json（3 个测试窗）与 ckpt_eval_{nom,qr}.json；
新序列读取 results/euroc/multiseq/{seq}/eval_*.json（2-3 个测试窗）。

输出：results/euroc/euroc_multiseq.json、euroc-audit-report-v2.md
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as tdist

ROOT = Path(__file__).resolve().parents[1]
EU = ROOT / "results" / "euroc"
MS = EU / "multiseq"
PER = 6
NEW_SEQS = ["MH02", "MH03", "V101"]
R_FAM = ["r2x", "r3x", "r5x", "r8x"]
Q_FAM = ["q2x", "q3x", "q5x", "q10x"]
DOSE = R_FAM + Q_FAM
ALL_SCEN = ["nom", "qr"] + DOSE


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


def cluster_vec(a, b, n_clusters):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    rel = (a - b) / b
    cl = np.array([rel[i * PER:(i + 1) * PER].mean() for i in range(n_clusters)], float)
    return cl


def pooled_stats(cl, B=5000, seed=0):
    cl = np.asarray(cl, float)
    n = len(cl)
    mean = float(cl.mean())
    se = float(cl.std(ddof=1) / np.sqrt(n))
    tq = float(tdist.ppf(0.95, n - 1))
    ci = [mean - tq * se, mean + tq * se]
    tstat = mean / se if se > 0 else float("inf")
    p_t = float(2 * tdist.sf(abs(tstat), n - 1)) if np.isfinite(tstat) else 0.0
    # exact sign-flip permutation (two-sided), floor 2/2^n
    signs = np.array(list(itertools.product([1.0, -1.0], repeat=n)))
    perm = np.abs(signs @ cl) / n
    p_sf = float(np.mean(perm >= abs(mean) - 1e-15))
    # cluster bootstrap over clusters
    rng = np.random.default_rng(seed)
    boots = cl[rng.integers(0, n, size=(B, n))].mean(axis=1)
    ci_boot = [float(np.percentile(boots, 5)), float(np.percentile(boots, 95))]
    return {"n_clusters": n, "cluster_values": [float(x) for x in cl],
            "mean_rel": mean, "se": se, "ci90_t": [float(x) for x in ci],
            "p_cluster_t": p_t, "p_signflip_exact": p_sf,
            "signflip_floor": float(2.0 / (2 ** n)),
            "boot_ci90": ci_boot,
            "same_sign": int(np.sum(np.sign(cl) == np.sign(mean)))}


def load_seq_data():
    """return {seq: {"clusters": {scen: {"t0_vs_kf": cl, "oracle_hr": cl, "kf": cl(mean rmse)}},
                     "calib": {...}, "nom_gate": {...}, "test_wins": [...]}}"""
    data = {}
    # --- MH_01 from existing JSONs ---
    qc = json.load(open(EU / "euroc_qcurve.json", encoding="utf-8"))
    cl = {}
    for kind in DOSE:
        pt = qc[kind]["rmse_win_per_traj"]
        t0 = np.array(pt["t0_gateonly"], float)
        kb = np.array(pt["kf_bias"], float)
        orc = np.array(pt["oracle_drift"], float)
        cl[kind] = {"t0_vs_kf": cluster_vec(t0, kb, 3),
                    "oracle_hr": [float((kb[i * PER:(i + 1) * PER].mean() - orc[i * PER:(i + 1) * PER].mean())
                                        / kb[i * PER:(i + 1) * PER].mean()) for i in range(3)],
                    "kf": [float(kb[i * PER:(i + 1) * PER].mean()) for i in range(3)],
                    "t0": [float(t0[i * PER:(i + 1) * PER].mean()) for i in range(3)]}
    for kind in ["nom", "qr"]:
        d = json.load(open(EU / f"ckpt_eval_{kind}.json", encoding="utf-8"))
        t0 = np.array(d["t0_gateonly"]["rmse_win_per_traj"], float)
        kb = np.array(d["kf_bias"]["rmse_win_per_traj"], float)
        orc = np.array(d["oracle_drift"]["rmse_win_per_traj"], float)
        cl[kind] = {"t0_vs_kf": cluster_vec(t0, kb, 3),
                    "oracle_hr": [float((kb[i * PER:(i + 1) * PER].mean() - orc[i * PER:(i + 1) * PER].mean())
                                        / kb[i * PER:(i + 1) * PER].mean()) for i in range(3)],
                    "kf": [float(kb[i * PER:(i + 1) * PER].mean()) for i in range(3)],
                    "t0": [float(t0[i * PER:(i + 1) * PER].mean()) for i in range(3)]}
    res = json.load(open(EU / "euroc_results.json", encoding="utf-8"))
    ng = {m: res["tables"]["nom"]["t0_gateonly"].get(m) for m in
          ["rmse_win", "anees_win", "mild", "sev", "fb", "scale_mean", "n_blocks"]}
    data["MH01"] = {"clusters": cl, "test_wins": [3, 4, 5],
                    "calib": {"q_scale": res["settings"]["q_scale"],
                              "s_init": res["calib"]["gate_only"]["s_init"],
                              "c0": res["calib"]["gate_only"]["c0"],
                              "q": res["calib"]["gate_only"]["q"]},
                    "nom_gate": ng}

    # --- new sequences ---
    for seq in NEW_SEQS:
        sd = MS / seq
        if not (sd / "calib.json").exists():
            print("[warn] missing", seq)
            continue
        calib = json.load(open(sd / "calib.json", encoding="utf-8"))
        n_test = len(calib["test_wins"])
        cl = {}
        for kind in ALL_SCEN:
            ek = sd / f"eval_{kind}.json"
            if not ek.exists():
                continue
            d = json.load(open(ek, encoding="utf-8"))
            t0 = np.array(d["t0_gateonly"]["rmse_win_per_traj"], float)
            kb = np.array(d["kf_bias"]["rmse_win_per_traj"], float)
            orc = np.array(d["oracle_drift"]["rmse_win_per_traj"], float)
            cl[kind] = {"t0_vs_kf": cluster_vec(t0, kb, n_test),
                        "oracle_hr": [float((kb[i * PER:(i + 1) * PER].mean() - orc[i * PER:(i + 1) * PER].mean())
                                            / kb[i * PER:(i + 1) * PER].mean()) for i in range(n_test)],
                        "kf": [float(kb[i * PER:(i + 1) * PER].mean()) for i in range(n_test)],
                        "t0": [float(t0[i * PER:(i + 1) * PER].mean()) for i in range(n_test)]}
        nom = cl.get("nom", {})
        ng = {}
        if (sd / "eval_nom.json").exists():
            d = json.load(open(sd / "eval_nom.json", encoding="utf-8"))
            ng = {m: d["t0_gateonly"].get(m) for m in
                  ["rmse_win", "anees_win", "mild", "sev", "fb", "scale_mean", "n_blocks"]}
        data[seq] = {"clusters": cl, "test_wins": calib["test_wins"],
                     "calib": {"q_scale": calib["q_scale"],
                               "s_init": calib["gate_only"]["s_init"],
                               "c0": calib["gate_only"]["c0"],
                               "q": calib["gate_only"]["q"]},
                     "nom_gate": ng}
    return data


def main():
    data = load_seq_data()
    seqs = [s for s in ["MH01"] + NEW_SEQS if s in data]
    out = {"seqs": seqs, "per_seq": {}, "pooled": {}}

    # per-sequence summary
    for seq in seqs:
        dd = data[seq]
        out["per_seq"][seq] = {
            "test_windows": dd["test_wins"],
            "n_clusters": len(dd["test_wins"]),
            "calib": dd["calib"],
            "nom_gate": dd["nom_gate"],
            "dose": {k: {"cluster_rel": dd["clusters"][k]["t0_vs_kf"].tolist(),
                         "mean_rel": float(np.mean(dd["clusters"][k]["t0_vs_kf"])),
                         "oracle_hr": dd["clusters"][k]["oracle_hr"],
                         "kf_cluster_mean": dd["clusters"][k]["kf"]}
                     for k in ALL_SCEN if k in dd["clusters"]},
        }

    # pooled cluster analysis
    for kind in ALL_SCEN:
        cl, src = [], []
        for seq in seqs:
            if kind in data[seq]["clusters"]:
                v = data[seq]["clusters"][kind]["t0_vs_kf"]
                cl.extend(v.tolist() if hasattr(v, "tolist") else list(v))
                src.extend([seq] * len(v))
        if not cl:
            continue
        st = pooled_stats(cl)
        hr = []
        for seq in seqs:
            if kind in data[seq]["clusters"]:
                hr.extend(data[seq]["clusters"][kind]["oracle_hr"])
        st["oracle_hr_mean"] = float(np.mean(hr)) if hr else None
        st["cluster_sources"] = src
        st["per_seq_mean_rel"] = {seq: float(np.mean(data[seq]["clusters"][kind]["t0_vs_kf"]))
                                  for seq in seqs if kind in data[seq]["clusters"]}
        out["pooled"][kind] = st

    # Holm within R/Q family on pooled exact sign-flip and cluster-t p
    for fam in (R_FAM, Q_FAM):
        fam = [k for k in fam if k in out["pooled"]]
        if not fam:
            continue
        psf = [out["pooled"][k]["p_signflip_exact"] for k in fam]
        pct = [out["pooled"][k]["p_cluster_t"] for k in fam]
        for k, a, b in zip(fam, holm(psf), holm(pct)):
            out["pooled"][k]["p_holm_signflip_family"] = float(a)
            out["pooled"][k]["p_holm_cluster_t_family"] = float(b)

    with open(EU / "euroc_multiseq.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("[ms-cluster] saved", EU / "euroc_multiseq.json")

    # ---------------- report ----------------
    L = []
    A = L.append
    A("# EuRoC 多序列稳健性补测报告 v2（4 条序列 / 10 个独立真值窗 cluster）")
    A("")
    A("> 生成：`pilot/euroc_multiseq_cluster.py` ← `results/euroc/euroc_multiseq.json`")
    A("> 口径：每条序列划 30 s 不重叠窗口；前 2 窗标定、其余窗测试；每测试窗 × 6 噪声种子，")
    A("> 以**测试窗为 cluster**（窗内 6 种子聚合为 1 个值），不再用 n=18 假独立。")
    A("> 效应 = `T0 gate_only` 相对 `kf_bias` 的 win 窗 RMSE 相对变化（正 = 门控更差）。")
    A("> 总体推断：cluster 层级 t 区间（df=N−1）、精确符号置换 p（下限 2/2^N）、cluster bootstrap CI90（描述性）。")
    A("")
    A("## 1. 每条序列：标定与名义门控（G1）")
    A("")
    A("| 序列 | 测试窗（cluster） | q_scale | s_init | c0 | nom fb | nom mild | nom sev | nom ANEES_win |")
    A("|---|---|---|---|---|---|---|---|---|")
    for seq in seqs:
        dd = data[seq]
        c = dd["calib"]; ng = dd["nom_gate"]
        def f(x, fmt="{:.3f}"):
            return "–" if x is None else fmt.format(x)
        A(f"| {seq} | {dd['test_wins']} ({len(dd['test_wins'])}) | {c['q_scale']:.0f} | {c['s_init']:.2f} | "
          f"{c['c0']:.3f} | {f(ng.get('fb'))} | {f(ng.get('mild'))} | {f(ng.get('sev'))} | {f(ng.get('anees_win'),'{:.2f}')} |")
    A("")
    A("## 2. 跨序列 pooled 剂量曲线（T0 vs kf_bias，win 窗，cluster 口径）")
    A("")
    A("| 场景 | cluster N | cluster mean_rel | cluster CI90 (df=N−1) | boot CI90 | p_cluster_t | p_signflip | 同号 | Holm(signflip) | oracle headroom | 逐序列均值 |")
    A("|---|---|---|---|---|---|---|---|---|---|---|")
    for fam in (R_FAM, Q_FAM):
        for k in fam:
            if k not in out["pooled"]:
                continue
            s = out["pooled"][k]
            hrs = [data[seq]["clusters"][k]["oracle_hr"] for seq in seqs if k in data[seq]["clusters"]]
            hr_mean = float(np.mean([x for v in hrs for x in v]))
            ps = ", ".join(f"{seq}: {100*v:+.2f}%" for seq, v in s["per_seq_mean_rel"].items())
            A(f"| {k} | {s['n_clusters']} | {100*s['mean_rel']:+.2f}% | "
              f"[{100*s['ci90_t'][0]:+.2f}, {100*s['ci90_t'][1]:+.2f}]% | "
              f"[{100*s['boot_ci90'][0]:+.2f}, {100*s['boot_ci90'][1]:+.2f}]% | "
              f"{s['p_cluster_t']:.4f} | {s['p_signflip_exact']:.4f} | {s['same_sign']}/{s['n_clusters']} | "
              f"{s.get('p_holm_signflip_family', float('nan')):.4f} | {100*hr_mean:.2f}% | {ps} |")
    A("")
    A("## 3. 其他场景（nom / qr，pooled cluster）")
    A("")
    A("| 场景 | cluster N | cluster mean_rel | cluster CI90 | p_cluster_t | p_signflip | 同号 | 逐序列均值 |")
    A("|---|---|---|---|---|---|---|---|")
    for k in ["nom", "qr"]:
        if k in out["pooled"]:
            s = out["pooled"][k]
            ps = ", ".join(f"{seq}: {100*v:+.2f}%" for seq, v in s["per_seq_mean_rel"].items())
            A(f"| {k} | {s['n_clusters']} | {100*s['mean_rel']:+.2f}% | "
              f"[{100*s['ci90_t'][0]:+.2f}, {100*s['ci90_t'][1]:+.2f}]% | "
              f"{s['p_cluster_t']:.4f} | {s['p_signflip_exact']:.4f} | {s['same_sign']}/{s['n_clusters']} | {ps} |")
    A("")
    md = ROOT / "euroc-audit-report-v2.md"
    md.write_text("\n".join(L), encoding="utf-8")
    print("[ms-cluster] wrote", md)


if __name__ == "__main__":
    main()
