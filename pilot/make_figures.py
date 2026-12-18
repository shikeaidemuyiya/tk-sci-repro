"""Generate the four manuscript figures (PNG + PDF) from the saved JSON results.

Outputs (paper-v3-figures/):
  fig1_protocol.png/pdf      conceptual audit-protocol diagram (cited in Section 3)
  fig2_theory.png/pdf        Q/R observational equivalence and wrong-direction gain argument (Section 4)
  fig3_audit.png/pdf         (a) win-window mean_rel vs T0, tiers x scenarios; (b) gate vs nogate benefit (Section 6.2)
  fig4_euroc_dose.png/pdf    EuRoC dose-response with df=2 cluster CI90 + oracle headroom (Section 6.3)

Usage: python pilot/make_figures.py
"""
import json
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper-v3-figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                     "legend.fontsize": 7.5, "figure.dpi": 150, "savefig.dpi": 300})


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", bbox_inches="tight", dpi=300)
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    print("wrote", OUT / f"{name}.png")


# ------------------------------------------------------------------ Figure 1
def fig1():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3fb", ec="#2f5d9e"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.08",
                           fc=fc, ec=ec, lw=1.2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.5)

    def arrow(x1, y1, x2, y2, text=None, style="-|>", color="#333333", rad=0.0, fs=7.5):
        a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style, mutation_scale=11,
                            lw=1.1, color=color,
                            connectionstyle=f"arc3,rad={rad}")
        ax.add_patch(a)
        if text:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.14, text, ha="center", fontsize=fs)

    box(0.25, 2.3, 1.9, 1.0, "Measurements $y_k$\n(IMU / position)")
    box(2.9, 2.15, 2.2, 1.3, "Kalman filter / ESKF\n$\\hat x_k$, $P_k$")
    box(6.0, 4.15, 2.25, 0.95, "Block NIS  $T_b$\n$W=20$ measurements")
    box(8.65, 4.15, 2.1, 0.95, "Split-conformal\ncalibration: $c_0$, $q$", fc="#f3f7ee", ec="#4b7a2f")
    box(8.65, 2.15, 2.1, 1.1, "Persistence / recovery\ngate: ok / correct /\nfallback", fc="#fff5e8", ec="#b06a12")
    box(6.0, 2.15, 2.25, 1.1, "Scalar $R$ multiplier\n$R_k = c_k R_{0}$", fc="#f3f7ee", ec="#4b7a2f")
    box(0.25, 0.35, 4.85, 1.05, "Drift-aware oracle (true $Q^*, R^*$)\nEvaluation: trans / drift / win windows, TOST (±5%), CI90, Holm",
        fc="#f7f7f7", ec="#666666")
    box(6.0, 0.35, 4.75, 1.05, "Priors compared under identical protocol\nT0 gate_only (0 params) vs T1–T5, T8 noise-scale priors",
        fc="#f7f7f7", ec="#666666")

    arrow(2.15, 2.8, 2.9, 2.8, "predict / update")
    arrow(5.1, 2.95, 6.0, 4.5, "innovation $\\nu_k$", rad=-0.15)
    arrow(8.25, 4.62, 8.65, 4.62)
    arrow(9.7, 4.15, 9.7, 3.25, "thresholds")
    arrow(8.65, 2.7, 8.25, 2.7)
    arrow(6.0, 2.7, 5.1, 2.55, "$R$ used by filter", rad=0.12)
    arrow(4.0, 2.15, 2.9, 1.4, style="-", color="#888888")
    arrow(4.0, 1.4, 6.0, 1.4, style="-", color="#888888")
    ax.text(5.5, 5.15, "Audit protocol E0", ha="center", fontsize=11, weight="bold")

    fig.tight_layout()
    save(fig, "fig1_protocol")
    plt.close(fig)


# ------------------------------------------------------------------ Figure 2
def fig2():
    d = json.load(open(ROOT / "results/hardening/hardening_results.json", encoding="utf-8"))
    rep = d["report"]
    tiers = ["T1", "T2", "T3", "T4", "T5", "T8"]
    dss = ["s1", "s9", "s4", "s10", "s11", "h1", "h2"]
    labels = ["S1\nR3×", "S9\nR5×", "S4\nheavy", "S10\nQ+R3×", "S11\nQ3×", "H1", "H2"]
    colors = plt.cm.viridis(np.linspace(0.05, 0.9, len(tiers)))

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), gridspec_kw={"width_ratios": [2.2, 1]})
    ax = axes[0]
    x = np.arange(len(dss))
    w = 0.115
    ax.axhspan(-5, 5, color="#2e8b57", alpha=0.10, lw=0, label="±5% equivalence margin")
    ax.axhline(0, color="k", lw=0.7)
    for i, t in enumerate(tiers):
        vals = [rep[t]["vs_t0"]["win"][ds]["mean_rel"] * 100 for ds in dss]
        ax.bar(x + (i - (len(tiers) - 1) / 2) * w, vals, width=w, color=colors[i], label=t)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("win-window RMSE change vs. T0 (%)")
    ax.set_title("(a) Steady-window effect of learned tiers relative to T0")
    ax.legend(ncol=3, loc="upper left", frameon=False)
    ax.grid(axis="y", alpha=0.25)

    ax2 = axes[1]
    gains = []
    for t in tiers:
        vals = [rep[t]["gate_vs_nogate"]["win"][ds]["mean_rel"] for ds in dss]
        gains.append(np.mean(vals) * 100)
    ax2.axhline(0, color="k", lw=0.7)
    ax2.bar(tiers, gains, color="#4472c4")
    for i, g in enumerate(gains):
        ax2.text(i, g - 0.15 if g < 0 else g + 0.1, f"{g:.2f}", ha="center", va="top" if g < 0 else "bottom", fontsize=7)
    ax2.set_ylabel("gate vs. nogate RMSE change (%)")
    ax2.set_title("(b) Gate benefit (negative = gate better)")
    ax2.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    save(fig, "fig3_audit")
    plt.close(fig)


# ------------------------------------------------------------------ Figure 3
def fig3():
    um = json.load(open(ROOT / "results/euroc/euroc_multiseq.json", encoding="utf-8"))
    pooled = um["pooled"]
    seqs = um["seqs"]
    fams = [("R drift (applicability region)", ["r2x", "r3x", "r5x", "r8x"], [2, 3, 5, 8], "#1f4e9c"),
            ("Q drift (failure region)", ["q2x", "q3x", "q5x", "q10x"], [2, 3, 5, 10], "#b22222")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, (title, keys, doses, col) in zip(axes, fams):
        mean = np.array([pooled[k]["mean_rel"] * 100 for k in keys])
        ci = np.array([pooled[k]["ci90_t"] for k in keys]) * 100
        yerr = np.vstack([mean - ci[:, 0], ci[:, 1] - mean])
        hr = np.array([pooled[k]["oracle_hr_mean"] * 100 for k in keys])
        p = np.array([pooled[k]["p_signflip_exact"] for k in keys])
        # per-sequence cluster means (thin lines)
        for j, s in enumerate(seqs):
            y = [pooled[k]["per_seq_mean_rel"].get(s, np.nan) * 100 for k in keys]
            ax.plot(doses, y, color=col, lw=0.7, alpha=0.35, marker=".",
                    label="per-sequence cluster mean" if j == 0 else None)
        ax.axhline(0, color="k", lw=0.7)
        ax.errorbar(doses, mean, yerr=yerr, color=col, marker="o", capsize=4, lw=1.8,
                    label="pooled clusters (mean; df=9 CI90)")
        for xv, yv, pv in zip(doses, mean, p):
            yo = -15 if (title.startswith("Q") and xv == 2) else 8
            ax.annotate(f"p={pv:.3f}", (xv, yv), textcoords="offset points", xytext=(0, yo),
                        ha="center", fontsize=7, color=col)
        ax.set_xlabel("drift dose S (× nominal variance)")
        ax.set_ylabel("relative RMSE change (%)")
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(loc="upper left" if "R drift" in title else "lower right", frameon=False)
        ax2 = ax.twinx()
        ax2.plot(doses, hr, color="#606060", marker="^", ls=":", lw=1.1, label="oracle headroom")
        ax2.set_ylabel("oracle headroom (%)", color="#606060")
        ax2.tick_params(axis="y", colors="#606060")
        ax2.legend(loc="lower right" if "R drift" in title else "upper left", frameon=False)
    fig.tight_layout()
    save(fig, "fig4_euroc_dose")
    plt.close(fig)


# ------------------------------------------------------------------ Figure 4
def fig4():
    q_f, r_f = 1.0, 1.0
    P_f = 0.5 * (q_f + np.sqrt(q_f ** 2 + 4 * q_f * r_f))
    S_f = P_f + r_f
    K = P_f / S_f

    def opt_gain(q, r):
        P = 0.5 * (q + np.sqrt(q ** 2 + 4 * q * r))
        return P / (P + r)

    s = np.linspace(1, 10, 200)
    ET = (s + 2 * K) / (K * (2 - K) * S_f)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    ax.plot(s, ET, color="#1f4e9c", lw=2, label="expected block NIS $E[T_b]$")
    ss = np.linspace(1, 10, 10)
    ax.plot(ss, (ss + 2 * K) / (K * (2 - K) * S_f), "o", color="#b22222", ms=4.5,
            label="pure Q drift $(s q_f, r_f)$")
    ax.plot(ss, (ss + 2 * K) / (K * (2 - K) * S_f), "x", color="k", ms=6,
            label="equiv. pure R drift $(q_f, r_f+(s-1)q_f/2K)$")
    ax.set_xlabel("drift dose $s$")
    ax.set_ylabel("$E[T_b]$ (identical for both)")
    ax.set_title("(a) Observational equivalence at the gate")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5)

    ax = axes[1]
    Kq = np.array([opt_gain(x, r_f) for x in s])
    Kr = np.array([opt_gain(q_f, r_f + (x - 1) / (2 * K)) for x in s])
    ax.plot(s, Kq, color="#b22222", lw=2, label="optimal gain under Q drift $K^*(s q_f, r_f)$")
    ax.plot(s, Kr, color="#1f4e9c", lw=1.8, ls="--", label="optimal gain under equiv. R drift")
    ax.axhline(K, color="k", lw=1, ls=":", label="nominal $K_f$")
    ax.annotate("true Q drift requires $K\\uparrow$", xy=(5.5, opt_gain(5.5, 1)), xytext=(5.6, 0.86),
                color="#b22222", fontsize=8, arrowprops=dict(arrowstyle="->", color="#b22222"))
    ax.annotate("equiv. R drift requires $K\\downarrow$", xy=(5.5, opt_gain(1, 1 + 4.5 / (2 * K))),
                xytext=(2.0, 0.30), color="#1f4e9c", fontsize=8,
                arrowprops=dict(arrowstyle="->", color="#1f4e9c"))
    ax.text(6.8, 0.60, "gate inflates $R$ ($c>1$)\n→ moves $K$ downward", fontsize=8,
            bbox=dict(boxstyle="round", fc="#fff5e8", ec="#b06a12"))
    ax.set_xlabel("drift dose $s$")
    ax.set_ylabel("steady-state gain $K$")
    ax.set_title("(b) R-only updates move the gain in the wrong direction")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, fontsize=7.5, loc="center right")
    fig.tight_layout()
    save(fig, "fig2_theory")
    plt.close(fig)


if __name__ == "__main__":
    fig1()
    fig2()
    fig3()
    fig4()
