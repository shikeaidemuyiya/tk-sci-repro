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

# ---- 1) fixed_log_scale 是否真的改变了 xhat ----
Zs1, Xs1 = make_dataset(1, T, BASE_SEED + 400, kind="step", step_scale=3.0, t0=T0)
r0 = simulate(Zs1[0], Xs1[0], fixed_log_scale=0.0)
r2 = simulate(Zs1[0], Xs1[0], fixed_log_scale=float(np.log(2.0)))
print("max|xhat(kf)-xhat(oracle)| =", float(np.abs(r0["xhat"] - r2["xhat"]).max()))
print("rmse kf:", MT.rmse_segment(r0["xhat"] - Xs1[0]), "oracle:", MT.rmse_segment(r2["xhat"] - Xs1[0]))
print("d mean kf:", r0["d"].mean(), "oracle:", r2["d"].mean())

# ---- 2) 载入训练好的网络，重建 net_gate 门控，逐块 trace ----
pr = json.loads((ROOT / "results/pilot/pilot_results.json").read_text(encoding="utf-8"))
net = MLPPrior(L=L_HIST, m=M, hid=64).double()
net.load_state_dict(torch.load(ROOT / "results/pilot/mlp_prior.pt"))
net.eval()
nw = NetWrap(net)

hist = pr["calib_net_gate"][-1]
gate = BlockConformalGate(M, W=W, alpha1=ALPHA1, alpha2=ALPHA2,
                          k_persist=K_PERSIST, h_recover=H_RECOVER, eta=ETA)
gate.c0 = hist["c0"]
gate.q_hi1, gate.q_hi2, gate.q_lo1, gate.q_lo2 = hist["q"]
gate.reset()

r = simulate(Zs1[0], Xs1[0], net=nw, gate=gate)
print("\nS1 trace (block, T_b, hi, lo, state, action, first_entry, source, mult)")
for i, b in enumerate(r["blocks"]):
    print(f"  b{i:2d} T={b['T']:.3f} hi={b['hi']:.3f} lo={b['lo']:.3f} "
          f"{b['state']:8s} {b['action']:8s} fe={int(b['first_entry'])} "
          f"{b['prior_source']:14s} mult={b['scale_mult']:.2f}")

# net outputs on nominal vs drift
err = r["xhat"] - Xs1[0]
print("\nnet_gate S1 rmse nom/drift/win:",
      MT.rmse_segment(err[20:60]), MT.rmse_segment(err[60:200]), MT.rmse_segment(err[100:120]))
r_ng = simulate(Zs1[0], Xs1[0], net=nw)
err2 = r_ng["xhat"] - Xs1[0]
print("net_nogate S1 rmse nom/drift/win:",
      MT.rmse_segment(err2[20:60]), MT.rmse_segment(err2[60:200]), MT.rmse_segment(err2[100:120]))

# 看网络输出尺度
h = []
lq_list, lr_list = [], []
for k in range(T):
    pass
print("\nnet output at nominal (hist zeros-ish):",
      nw(np.zeros((L_HIST, M))))
