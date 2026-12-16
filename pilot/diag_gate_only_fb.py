import sys, json
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import *
from src.data.synth import make_dataset
from src.sim import simulate
from src.gate.conformal import BlockConformalGate

d = json.load(open(Path(__file__).resolve().parents[1] / "results/hardening/hardening_results.json",
                  encoding="utf-8"))
q = [x for x in d["calib"]["gate_only"]][-1]
print("gate_only calib:", q)

g = BlockConformalGate(M, W=W, alpha1=ALPHA1, alpha2=ALPHA2, k_persist=K_PERSIST,
                       h_recover=H_RECOVER, eta=ETA, gate_only=True)
s_init = d["calib"]["gate_only"][0].get("s_init", 2.0)
print("s_init =", s_init)
g.c0 = q["c0"]; g.s_init = s_init
g.q_hi1, g.q_hi2, g.q_lo1, g.q_lo2 = q["q"]

Z, X = make_dataset(3, T, BASE_SEED + 300, kind="nominal")
for i in range(2):
    g.reset()
    r = simulate(Z[i], X[i], gate=g)
    print(f"\n--- traj {i} ---")
    print(" blk  T_b    hi     lo    state    action   s")
    for b in r["blocks"]:
        print(f"  {b['T']:6.3f} {b['hi']:+7.3f} {b['lo']:+7.3f} {b['state']:9s} {b['action']:9s} {b['scale_mult']:.3f}")
