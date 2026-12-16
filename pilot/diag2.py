import sys, json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.config import *
from src.data.synth import make_dataset
from src.gate.conformal import BlockConformalGate
from src.models.mlp_prior import MLPPrior, NetWrap
from src.sim import simulate
from src.eval import metrics as MT

torch.set_num_threads(4)
pr = json.loads((ROOT / "results/pilot/pilot_results.json").read_text(encoding="utf-8"))
net = MLPPrior(L=L_HIST, m=M, hid=64).double()
net.load_state_dict(torch.load(ROOT / "results/pilot/mlp_prior.pt"))
net.eval()
nw = NetWrap(net)
hist = pr["calib_net_gate"][-1]
gate = BlockConformalGate(M, W=W, alpha1=ALPHA1, alpha2=ALPHA2,
                          k_persist=K_PERSIST, h_recover=H_RECOVER, eta=ETA)
gate.c0 = hist["c0"]; gate.q_hi1, gate.q_hi2, gate.q_lo1, gate.q_lo2 = hist["q"]

for name, seed, kw in (("s9", BASE_SEED + 500, dict(kind="step", step_scale=5.0, t0=T0)),
                        ("s4", BASE_SEED + 600, dict(kind="heavy", heavy_df=3.0, t0=T0))):
    Z, X = make_dataset(N_TEST, T, seed, **kw)
    wins = [(80, 100), (100, 120), (120, 140), (140, 160), (160, 180)]
    out = {}
    for mname, k in (("net_nogate", dict(net=nw)), ("net_gate", dict(net=nw, gate=gate))):
        per = {w: [] for w in wins}
        for i in range(N_TEST):
            r = simulate(Z[i], X[i], **k)
            e = r["xhat"] - X[i]
            for w in wins:
                per[w].append(MT.rmse_segment(e[w[0]:w[1]]))
        out[mname] = {w: float(np.mean(per[w])) for w in wins}
    print(f"\n{name} window RMSE (mean over 20 traj)")
    for w in wins:
        a, b = out["net_gate"][w], out["net_nogate"][w]
        print(f"  [{w[0]:3d},{w[1]:3d}) nogate={b:.3f} gate={a:.3f} red={(b-a)/b*100:+.1f}%")
