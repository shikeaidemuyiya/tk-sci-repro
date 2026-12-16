"""T0 gate_only 三态消融（审读 v2 checklist #2）：澄清 0.156 → 0.211 → 0.061。

历史汇点（归档数字，来自日志/JSON，不可直接重跑复现）：
  v1 归档（ae1_ae2_results.json）：T0 mild 0.094 / sev 0.022 / fb 0.156
  v2 修前（hardening_log.txt 第 1 次）：T0 mild 0.133 / sev 0.011 / fb 0.211
  v2 修后（hardening_log2.txt / hardening_results.json）：T0 mild 0.094 / sev 0.017 / fb 0.061

用当前代码做因子消融（统一口径：每条轨迹剔除起始块后统计 20×9=180 个判决块）：
  A 旧标定路径（bootstrap s_init、c0=m）+ 起点 s=s_init
  B 公平标定（s_init 搜索 + c0=半 A 中位）+ 旧起点 s=1.0 + 无 burn-in   ← 对应"修前"机制
  C 公平标定 + 旧起点 s=1.0 + burn-in=1
  D 公平标定 + 新起点 s=s_init + 无 burn-in
  E 公平标定 + 新起点 s=s_init + burn-in=1（= v2 正式口径，0.061）

用法：python pilot/run_t0_ablation.py
输出：results/hardening/t0_ablation.json
"""
import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "pilot"))

from src.config import M, W, T, BASE_SEED, N_TEST, ALPHA1, ALPHA2, K_PERSIST, H_RECOVER, ETA
from src.data.synth import make_dataset
from src.gate.conformal import BlockConformalGate
from src.sim import simulate
import run_pilot as RP


def _run_blocks(gate, Z, X, init_mult=None):
    out = []
    for i in range(Z.shape[0]):
        r = simulate(Z[i], X[i], gate=gate, gate_init_mult=init_mult)
        out.append(np.array([b["T"] for b in r["blocks"]], float))
    return out


def _gate_old_calib(Zc, Xc, init_mult=None, n_passes=3):
    blocks, finals = RP.collect_blocks(Zc, Xc, bootstrap_gate_only=True, c0=float(M))
    s_init = float(np.median(finals))
    gate = BlockConformalGate(M, W=W, alpha1=ALPHA1, alpha2=ALPHA2,
                              k_persist=K_PERSIST, h_recover=H_RECOVER, eta=ETA,
                              gate_only=True, burn_in=0)
    gate.s_init = s_init
    gate.reset()
    gate.calibrate(blocks, c0_fixed=float(M))
    hist = [{"pass": 0, "q": gate.thresholds().tolist(), "c0": gate.c0, "s_init": s_init}]
    for p in range(1, n_passes + 1):
        blocks2, _ = RP.collect_blocks(Zc, Xc, gate=gate, c0=float(M))
        gate.calibrate(blocks2, c0_fixed=float(M))
        hist.append({"pass": p, "q": gate.thresholds().tolist(), "c0": gate.c0})
    gate.reset()
    return gate, hist


def _gate_fair_calib(Zc, Xc, burn_in, init_mult=None, search=(1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5),
                     n_search=5, n_passes=3):
    best_s, best_err = 1.0, float("inf")
    for s in search:
        tb = []
        for i in range(n_search):
            r = simulate(Zc[i], Xc[i], fixed_log_q=0.0, fixed_log_r=float(np.log(s)),
                         record_blocks=True)
            tb += [b["T"] for b in r["blocks"]]
        e = abs(float(np.median(tb)) - M)
        if e < best_err:
            best_s, best_err = float(s), e
    s_init = best_s

    gate = BlockConformalGate(M, W=W, alpha1=ALPHA1, alpha2=ALPHA2,
                              k_persist=K_PERSIST, h_recover=H_RECOVER, eta=ETA,
                              gate_only=True, burn_in=burn_in)
    gate.s_init = s_init
    gate.reset()
    blocks = []
    for i in range(Zc.shape[0]):
        r = simulate(Zc[i], Xc[i], fixed_log_q=0.0, fixed_log_r=float(np.log(s_init)),
                     record_blocks=True)
        arr = np.array([b["T"] for b in r["blocks"]], float)
        blocks.append(arr[burn_in:] if burn_in > 0 else arr)
    gate.calibrate(blocks)
    hist = [{"pass": 0, "q": gate.thresholds().tolist(), "c0": gate.c0, "s_init": s_init}]
    for p in range(1, n_passes + 1):
        gate.reset()
        blocks = _run_blocks(gate, Zc, Xc, init_mult=init_mult)
        gate.calibrate(blocks, c0_fixed=gate.c0)
        hist.append({"pass": p, "q": gate.thresholds().tolist(), "c0": gate.c0})
    gate.reset()
    return gate, hist


def _eval(gate, Zt, Xt, init_mult=None, drop_initial=True):
    """统一口径：drop_initial=True 时剔除每条轨迹的首个块（burn_in=1 时首块已由 gate 跳过，
    这里对 gate 输出不再二次剔除，直接由调用方传 drop=False）。"""
    fl, sv, st, rm = [], [], [], []
    for i in range(Zt.shape[0]):
        r = simulate(Zt[i], Xt[i], gate=gate, gate_init_mult=init_mult)
        bl = r["blocks"]
        if drop_initial:
            bl = bl[1:]
        for b in bl:
            fl.append(bool(b.get("mild_flag", False)))
            sv.append(bool(b.get("severe_flag", False)))
            st.append(b["state"])
        e = r["xhat"][100:120] - Xt[i][100:120]
        rm.append(float(np.sqrt(np.mean(np.sum(e ** 2, axis=1)))))
    return {"mild": float(np.mean(fl)), "sev": float(np.mean(sv)),
            "fb": float(sum(s in ("severe", "recovery") for s in st) / len(st)),
            "rmse_win": float(np.mean(rm)), "n_blocks": len(st)}


def main():
    Zcal, Xcal = make_dataset(20, 1000, BASE_SEED + 100, kind="nominal")
    Z, X = make_dataset(N_TEST, T, BASE_SEED + 300, kind="nominal")

    # (name, kind, burn_in, init_mult, drop_initial_extra)
    specs = [
        ("A_oldpath_currentcode", "old", 0, None, True),
        ("B_fair_oldinit_noburn", "fair", 0, 1.0, True),
        ("C_fair_oldinit_burn", "fair", 1, 1.0, False),
        ("D_fair_newinit_noburn", "fair", 0, None, True),
        ("E_final_v2", "fair", 1, None, False),
    ]
    out = {}
    for name, kind, burn, init, drop in specs:
        if kind == "old":
            g, h = _gate_old_calib(Zcal, Xcal, init_mult=init)
        else:
            g, h = _gate_fair_calib(Zcal, Xcal, burn_in=burn, init_mult=init)
        ev = _eval(g, Z, X, init_mult=init, drop_initial=drop)
        out[name] = {"calib": {"s_init": h[0]["s_init"], "c0": h[-1]["c0"],
                               "q": h[-1]["q"], "burn_in": burn, "init_mult": init},
                     "eval": ev}
        print(f"[{name:24s}] s_init={h[0]['s_init']:.3f} c0={h[-1]['c0']:.3f} "
              f"mild={ev['mild']:.3f} sev={ev['sev']:.3f} fb={ev['fb']:.3f} "
              f"rmse_win={ev['rmse_win']:.4f} n={ev['n_blocks']}")

    od = ROOT / "results" / "hardening"
    od.mkdir(parents=True, exist_ok=True)
    with open(od / "t0_ablation.json", "w", encoding="utf-8") as f:
        json.dump(RP.sanitize(out), f, ensure_ascii=False, indent=2)
    print("saved ->", od / "t0_ablation.json")


if __name__ == "__main__":
    main()
