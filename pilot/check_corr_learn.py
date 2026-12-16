"""A-E4 补充：corr 网络长训 400 epochs，检查是否学会 rho 及能否逼近 oracle 上界。"""
import sys, json
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import M, T, T0, L_HIST, BASE_SEED, N_TEST
from src.data.synth import make_dataset, make_train_set_corr
from src.models.mlp_prior import MLPPriorCorr, NetWrap
from src.train.train_prior import train_prior
from src.sim import simulate
from src.eval import metrics as MT

torch.set_num_threads(4)
Ztr, Xtr = make_train_set_corr(BASE_SEED)
torch.manual_seed(BASE_SEED)
net = MLPPriorCorr(L=L_HIST, m=M, hid=64).double()
net, lh, sec = train_prior(net, Ztr, Xtr, epochs=400, lr=1e-3, seed=BASE_SEED, log_every=100)
od = ROOT / "results" / "probe_corr"
torch.save(net.state_dict(), od / "corr_prior_400.pt")
nw = NetWrap(net, m=M)

out = {"train_sec": sec, "final_loss": lh[-1][1]}

for name, seed, rv in (("c1", BASE_SEED + 1200, (1.0, 1.0)),
                       ("c2", BASE_SEED + 1300, (2.0, 2.0)),
                       ("c3", BASE_SEED + 1400, (1.0, 1.0))):
    Z, X = make_dataset(N_TEST, T, seed, kind="corr", corr=(0.8 if name != "c3" else -0.8),
                        r_vec=rv, t0=T0)
    # 记录第一条轨迹的网络输出
    rec = []
    class Logged:
        def __call__(self, h):
            o = nw(h)
            rec.append(o)
            return o
    r = simulate(Z[0], X[0], net=Logged())
    rr = rec[100:200]
    s = np.array([np.exp(np.asarray(o[1], float)) for o in rr])
    rho = np.array([o[2] for o in rr])
    # RMSE_win（无门控）
    wins = []
    for i in range(N_TEST):
        res = simulate(Z[i], X[i], net=nw)
        e = res["xhat"] - X[i]
        wins.append(MT.rmse_segment(e[100:120]))
    out[name] = {"s_mean": s.mean(axis=0).round(3).tolist(),
                 "rho_mean": float(rho.mean()), "rho_std": float(rho.std()),
                 "rmse_win": float(np.mean(wins))}
    print(f"[long] {name}: s={s.mean(axis=0).round(2)} rho={rho.mean():.3f}±{rho.std():.3f} "
          f"rmse_win={np.mean(wins):.4f}")

with open(od / "corr_long_train.json", "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=2)
print(json.dumps(out, ensure_ascii=False))
