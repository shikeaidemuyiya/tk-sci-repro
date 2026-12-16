"""从 results/hardening/hardening_results.json 导出 v3 附录全表（审读 v2 checklist #7）：
  A1 主表（win 窗 RMSE 绝对值，含 oracle_drift）
  A2 peak 表（drift/post 起点 t≥60 的峰值范数）
  A3–A8 每档 7 场景 × 3 窗口完整 TOST 统计：mean_rel / CI90(analytic) / CI90(boot) /
        tost_p@3,5,10 / eq@3,5,10 / p_wilcoxon / p_holm
  A9 gate vs nogate 汇总（三窗口逐场景 mean_rel）
输出：audit-exp-report-v3-appendix.md

用法：python pilot/make_appendix_table.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "results" / "hardening" / "hardening_results.json"
OUT = ROOT / "audit-exp-report-v3-appendix.md"

DS = ["s1", "s9", "s4", "s10", "s11", "h1", "h2"]
DS_LABEL = {"nom200": "nom200", "s1": "S1 3×", "s9": "S9 5×", "s4": "S4 重尾",
            "s10": "S10 Q+R", "s11": "S11 Q", "h1": "H1", "h2": "H2"}
TIERS = ["T1", "T2", "T3", "T4", "T5", "T8"]
WINS = ["trans", "drift", "win"]


def pct(x, nd=2):
    if x is None:
        return "—"
    return f"{x * 100:+.{nd}f}%"


def ci(c, nd=2):
    if not c or c[0] is None:
        return "—"
    return f"[{c[0] * 100:+.{nd}f}, {c[1] * 100:+.{nd}f}]"


def pfmt(p):
    if p is None:
        return "—"
    if p < 1e-4:
        return "<1e-4"
    return f"{p:.4f}"


def main():
    d = json.load(open(SRC, encoding="utf-8"))
    tab = d["tables"]
    rep = d["report"]
    lines = []
    L = lines.append

    L("# 附录全表（v3）：合成加固轮 7 档 × 7 场景 × 3 窗口完整统计")
    L("")
    L("> 自动生成：`pilot/make_appendix_table.py` ← `results/hardening/hardening_results.json`")
    L("> 口径：`mean_rel = mean((tier − T0)/T0)`（逐轨迹配对后取均值，正 = tier 比 T0 差）；")
    L("> CI90 为 t 分布解析区间（n=20）与 2000 次 bootstrap 区间；TOST p 为两单侧 t 检验取大者（<0.05 判等价）；")
    L("> `p_holm` 为 7 场景 Wilcoxon 的 Holm 校正。T0 = `gate_only`（0 参），所有档位同加门控（`_gate`）。")
    L("")

    # ---------------- A1
    L("## A1 主表：win 窗 RMSE（20 条均值，合成 CV）")
    L("")
    methods = ["kf_bias", "t0_gateonly"] + [f"{t}_gate" for t in TIERS] + ["oracle_drift"]
    hdr = "| 场景 | " + " | ".join(
        {"kf_bias": "kf_bias", "t0_gateonly": "T0 gate_only", "oracle_drift": "drift-oracle"}.get(m, m + "（gate）")
        for m in methods) + " |"
    L(hdr)
    L("|" + "---|" * (len(methods) + 1))
    for ds in ["nom200"] + DS:
        cells = []
        for m in methods:
            v = tab[ds].get(m, {}).get("rmse_win")
            cells.append(f"{v:.3f}" if v is not None else "—")
        L(f"| {DS_LABEL[ds]} | " + " | ".join(cells) + " |")
    L("")

    # ---------------- A2 peak
    L("## A2 peak 指标（t≥60 轨迹误差范数最大值，20 条均值）")
    L("")
    L("> `peak = max_{k≥60} ||xhat_k − x_k||`（由 `run_hardening.traj_metrics` 计算）。")
    L("> 同时附 `recov`（恢复时间）说明：本 battery 全部为持续型漂移，误差不回到名义带，")
    L("> 因此 7 个漂移场景中除 S4 外 `recov` 均为无定义（inf → JSON null）；仅 nom200 与 S4 有有限值，列于表下。")
    L("")
    m2 = ["kf_bias", "t0_gateonly"] + [f"{t}_gate" for t in TIERS] + ["oracle_drift"]
    L("| 场景 | " + " | ".join(
        {"kf_bias": "kf_bias", "t0_gateonly": "T0 gate_only", "oracle_drift": "drift-oracle"}.get(m, m + "（gate）")
        for m in m2) + " |")
    L("|" + "---|" * (len(m2) + 1))
    for ds in ["nom200"] + DS:
        cells = []
        for m in m2:
            v = tab[ds].get(m, {}).get("peak")
            cells.append(f"{v:.3f}" if v is not None else "—")
        L(f"| {DS_LABEL[ds]} | " + " | ".join(cells) + " |")
    L("")
    rec_vals = {(ds, m): tab[ds].get(m, {}).get("recov") for ds in ["nom200", "s4"]
                for m in m2 if m in tab[ds]}
    L("有限 `recov`（步数，块=20 步）：" + "；".join(
        f"{DS_LABEL[ds]}/{m}={rec_vals[(ds, m)]:.2f}" if isinstance(rec_vals[(ds, m)], (int, float))
        else f"{DS_LABEL[ds]}/{m}=无定义" for (ds, m) in rec_vals))
    L("")

    # ---------------- A3–A8 per-tier TOST full tables
    L("## A3–A8 每档完整 TOST 统计（7 场景 × 3 窗口）")
    L("")
    for tag in TIERS:
        L(f"### {tag} vs T0（同门控、只差网络）")
        L("")
        L("| 场景 | 窗口 | mean_rel | CI90 解析 | CI90 boot | TOST p@3% | p@5% | p@10% | eq@3% | eq@5% | eq@10% | p_wil | p_holm |")
        L("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for ds in DS:
            for wn in WINS:
                r = rep[tag]["vs_t0"][wn][ds]
                L(f"| {DS_LABEL[ds]} | {wn} | {pct(r['mean_rel'])} | {ci(r['ci90_analytic'])} | "
                  f"{ci(r['ci90_boot'])} | {pfmt(r['tost_p_3'])} | {pfmt(r['tost_p_5'])} | "
                  f"{pfmt(r['tost_p_10'])} | {'1' if r['equiv_3'] else '0'} | "
                  f"{'1' if r['equiv_5'] else '0'} | {'1' if r['equiv_10'] else '0'} | "
                  f"{pfmt(r['p_wilcoxon'])} | {pfmt(r.get('p_holm'))} |")
        L("")

    # ---------------- A9 gate vs nogate
    L("## A9 gate vs nogate（正 = 门控更差；负 = 门控更好）")
    L("")
    L("| 档位 | 窗口 | " + " | ".join(DS_LABEL[ds] for ds in DS) + " | 均值 |")
    L("|---|---|" + "---|" * (len(DS) + 1))
    for tag in TIERS:
        for wn in WINS:
            rows = rep[tag]["gate_vs_nogate"][wn]
            cells = [pct(rows[ds]["mean_rel"]) for ds in DS]
            mean = sum(rows[ds]["mean_rel"] for ds in DS) / len(DS)
            L(f"| {tag} | {wn} | " + " | ".join(cells) + f" | {pct(mean)} |")
    L("")

    # ---------------- A10 窗口敏感度
    L("## A10 窗口敏感度（kf_bias → 漂移感知 oracle 的 RMSE 降幅）")
    L("")
    L("| 场景 | trans[60,100) | drift[60,200) | win[100,120) |")
    L("|---|---|---|---|")
    for ds in DS:
        s = d["window_sensitivity"][ds]
        L(f"| {DS_LABEL[ds]} | {s['trans']['reduction'] * 100:.1f}% | "
          f"{s['drift']['reduction'] * 100:.1f}% | {s['win']['reduction'] * 100:.1f}% |")
    L("")

    # ---------------- A11 名义门控统计
    L("## A11 名义场景（nom200）门控统计逐档")
    L("")
    L("| 方法 | mild | sev | fb | rmse_full | rmse_win |")
    L("|---|---|---|---|---|---|")
    for m in ["t0_gateonly"] + [f"{t}_gate" for t in TIERS]:
        a = d["nom_stats"].get(m, {})
        if not a:
            continue
        L(f"| {m} | {a.get('mild', float('nan')):.3f} | {a.get('sev', float('nan')):.3f} | "
          f"{a.get('fb', float('nan')):.3f} | {a.get('rmse_full', float('nan')):.4f} | "
          f"{a.get('rmse_win', float('nan')):.4f} |")
    L("")
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print("wrote", OUT, len(lines), "lines")


if __name__ == "__main__":
    main()
