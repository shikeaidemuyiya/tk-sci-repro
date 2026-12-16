"""汇总 EuRoC 审计结果：打印主表/TOST/失效区，供写报告。"""
import json
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "euroc"
TIERS = ["T1", "T3", "T4", "T8"]
SCEN = ["nom", "r3x", "r5x", "rheavy", "hstep", "q3x", "qr"]


def main():
    payload = json.load(open(OUT / "euroc_results.json", encoding="utf-8"))
    tables = payload["tables"]
    calib = payload["calib"]
    print("=" * 80)
    print("q_scale =", calib["q_scale"], " | gate_only s_init =", calib["gate_only"]["s_init"],
          "c0 =", round(calib["gate_only"]["c0"], 3), "q =", [round(x, 3) for x in calib["gate_only"]["q"]])
    for t in TIERS:
        if t in calib["tiers"]:
            tc = calib["tiers"][t]
            print(f"  {t}: hid={tc['hid']} c0={tc['c0']:.3f} q={[round(x,3) for x in tc['q']]}")
    print("\n=== nom 门控统计 ===")
    for m in ("kf_bias", "t0_gateonly") + tuple(f"{t}_gate" for t in TIERS):
        if m not in tables.get("nom", {}):
            continue
        a = tables["nom"][m]
        print(f"{m:12s} rmse_win={a['rmse_win']:.4f} anees_win={a['anees_win']:.2f} "
              f"mild={a.get('mild', float('nan')):.3f} sev={a.get('sev', float('nan')):.3f} "
              f"fb={a.get('fb', float('nan')):.3f} nblk={a.get('n_blocks', 0)}")

    print("\n=== 主表 win 窗 RMSE（18 trial 均值）===")
    methods = ["kf_bias", "t0_gateonly"]
    for t in TIERS:
        methods += [f"{t}_gate", f"{t}_nogate"]
    methods.append("oracle_drift")
    hdr = "scen      " + " ".join(f"{m:>11s}" for m in methods)
    print(hdr)
    for s in SCEN:
        if s not in tables:
            continue
        row = f"{s:9s} " + " ".join(f"{tables[s][m]['rmse_win']:11.4f}" for m in methods if m in tables[s])
        print(row)

    print("\n=== T4 vs T0（三窗口 TOST）===")
    rep = payload["report"].get("T4")
    if rep:
        for w in ("trans", "drift", "win"):
            print(f"-- {w} --")
            for s, st in rep["vs_t0"][w].items():
                ci = st["ci90_analytic"]
                print(f"  {s:7s} mean_rel={st['mean_rel']*100:+6.2f}% "
                      f"CI90=[{ci[0]*100:+6.2f},{ci[1]*100:+6.2f}] "
                      f"p_wil={st['p_wilcoxon']:.4f} p_holm={st.get('p_holm', float('nan')):.3f} "
                      f"eq3={st['equiv_3']} eq5={st['equiv_5']}")

    print("\n=== 跨档聚合（vs T0）：mean_rel / eq@5 / eq@3 ===")
    for t in TIERS:
        rep = payload["report"].get(t)
        if not rep:
            continue
        for w in ("trans", "drift", "win"):
            rows = rep["vs_t0"][w]
            mr = np.mean([rows[s]["mean_rel"] for s in rows])
            mx = max(abs(rows[s]["mean_rel"]) for s in rows)
            eq5 = np.mean([rows[s]["equiv_5"] for s in rows])
            eq3 = np.mean([rows[s]["equiv_3"] for s in rows])
            print(f"  {t} {w:5s} mean_rel={mr*100:+6.2f}% max|rel|={mx*100:5.2f}% "
                  f"eq5={eq5:.2f} eq3={eq3:.2f}")

    print("\n=== gate vs nogate（正=门控更差）===")
    for t in TIERS:
        rep = payload["report"].get(t)
        if not rep:
            continue
        for w in ("trans", "drift", "win"):
            rows = rep["gate_vs_nogate"][w]
            mr = np.mean([rows[s]["mean_rel"] for s in rows])
            print(f"  {t} {w:5s} mean_rel={mr*100:+6.2f}%")

    print("\n=== 失效区：T0 gate_only vs kf_bias 与 oracle 敏感度 ===")
    fail = payload["failure"]
    for s in SCEN:
        if s not in fail:
            continue
        st = fail[s]["t0_vs_kf_bias"]["win"]
        sens = fail[s]["oracle_sensitivity"]["win"]
        ci = st["ci90_analytic"]
        print(f"{s:7s} T0-kf_bias win mean_rel={st['mean_rel']*100:+6.2f}% "
              f"CI90=[{ci[0]*100:+6.2f},{ci[1]*100:+6.2f}] p_wil={st['p_wilcoxon']:.4f} | "
              f"oracle headroom win={sens['reduction']*100:5.2f}% "
              f"(kf_bias={sens['kf_bias']:.4f}, oracle={sens['oracle']:.4f})")
    print("\n=== T0 vs T3/T4 gate 在 q3x/qr 的动作统计 ===")
    for s in ("q3x", "qr"):
        for m in ("kf_bias", "t0_gateonly", "T4_gate", "oracle_drift"):
            if s in tables and m in tables[s]:
                a = tables[s][m]
                print(f"  {s} {m:12s} rmse_win={a['rmse_win']:.4f} "
                      f"fb={a.get('fb', float('nan')):.3f} "
                      f"act(correct/fallback)={a.get('act_correct', float('nan')):.3f}/"
                      f"{a.get('act_fallback', float('nan')):.3f} scale_mean={a.get('scale_mean', float('nan')):.2f}")


if __name__ == "__main__":
    main()
