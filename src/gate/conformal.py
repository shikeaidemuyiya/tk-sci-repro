"""分块门控：split-half c0 + 每侧 alpha/2 + 非重叠分块 + 状态机 + prior glue。"""
import numpy as np
from collections import deque
from scipy.stats import chi2


def _fsq(x, alpha):
    """有限样本分位：第 ceil((n+1)(1-alpha)) 个次序统计量；k>n -> +inf。"""
    x = np.sort(np.asarray(x, float))
    n = len(x)
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float(x[k - 1]) if k <= n else float("inf")


def correct_gain(T, c0, eta=0.5):
    """方向感知闭式尺度：c = T/c0（基准 c0 不是 m），阻尼幂 eta。"""
    return float(np.clip(T / c0, 0.5, 4.0)) ** eta


def fallback_gain(block_d, m, eta=0.5, first_entry=False, k2_min=1.0):
    """相对更新：k2 = median(d_k)/chi2_m(0.5)；首次进入 severe 只放大且 eta=1。"""
    k2 = float(np.median(block_d)) / chi2.ppf(0.5, m)
    if first_entry:
        k2 = max(k2_min, k2)
        e = 1.0
    else:
        k2 = float(np.clip(k2, 0.5, 4.0))
        e = eta
    return k2 ** e


def apply_scale(s_prev, g, smin=0.25, smax=8.0):
    return float(np.clip(s_prev * g, smin, smax))


class BlockConformalGate:
    """gate_only=False: 网络先验 + 门控；gate_only=True: 无网络，s 为唯一先验尺度。"""

    def __init__(self, m, W=20, alpha1=0.10, alpha2=0.02,
                 k_persist=2, h_recover=2, eta=0.5, gate_only=False, burn_in=1):
        self.m, self.W, self.eta = m, W, eta
        self.alpha1, self.alpha2 = alpha1, alpha2
        self.a1s, self.a2s = alpha1 / 2.0, alpha2 / 2.0      # 每侧水平（双侧合计 = alpha）
        self.k_persist, self.h_recover = k_persist, h_recover
        self.gate_only = gate_only
        self.burn_in = int(burn_in)         # 首块只做预热、不判决（滤除初始瞬态误报）
        self.q_hi1 = self.q_hi2 = self.q_lo1 = self.q_lo2 = None
        self.c0 = float(m)
        self.ci = {}
        self.s_init = 1.0
        self.reset()

    # ---------------- 状态复位（保留阈值 / c0 / s_init） ----------------
    def reset(self):
        self.state = "ok"
        self._mild_cnt = 0
        self._rec_cnt = 0
        self.m_g = 1.0
        self.s = float(self.s_init)
        self.first_entry = False
        self._net_scale = 1.0
        self._buf = deque(maxlen=self.W)
        self._n_blocks = 0

    # ---------------- 标定：split-half by trajectory ----------------
    def calibrate(self, blocks_by_traj, c0_fixed=None, n_boot=0, rng=None):
        """blocks_by_traj: list[array]，每条为该轨迹非重叠块 T_b（已丢首块）。
        c0_fixed=None -> 半 A 估 c0；否则 c0 固定（gate_only 用 m）。"""
        T = [np.asarray(b, float) for b in blocks_by_traj if len(b) > 0]
        n_tr = len(T)
        half = max(1, n_tr // 2)
        if c0_fixed is None:
            self.c0 = float(np.median(np.concatenate(T[:half])))
        else:
            self.c0 = float(c0_fixed)
        B = T[half:] if n_tr > 1 else T
        hi = [b - self.c0 for b in B]
        lo = [self.c0 - b for b in B]
        all_hi, all_lo = np.concatenate(hi), np.concatenate(lo)
        self.q_hi1 = _fsq(all_hi, self.a1s)
        self.q_hi2 = _fsq(all_hi, self.a2s)
        self.q_lo1 = _fsq(all_lo, self.a1s)
        self.q_lo2 = _fsq(all_lo, self.a2s)
        if n_boot > 0:
            rng = rng or np.random.default_rng(0)
            nB = len(hi)
            for name, by_traj, a in (("hi1", hi, self.a1s), ("hi2", hi, self.a2s),
                                     ("lo1", lo, self.a1s), ("lo2", lo, self.a2s)):
                boots = []
                for _ in range(n_boot):
                    idx = rng.integers(0, nB, nB)
                    v = _fsq(np.concatenate([by_traj[j] for j in idx]), a)
                    if np.isfinite(v):
                        boots.append(v)
                self.ci[name] = ((float(np.percentile(boots, 2.5)),
                                  float(np.percentile(boots, 97.5)))
                                 if boots else (None, None))
        return self

    def thresholds(self):
        return np.array([self.q_hi1, self.q_hi2, self.q_lo1, self.q_lo2], float)

    # ---------------- 每步喂 d_k；块末返回一次判决 ----------------
    def step(self, d, net_scale=1.0):
        self._net_scale = float(net_scale)
        self._buf.append(float(d))
        if len(self._buf) < self.W:
            return None
        block = list(self._buf)
        self._buf.clear()
        T = float(np.mean(block))
        self._n_blocks += 1
        if self._n_blocks <= self.burn_in:      # burn-in：预热块不判决
            return None
        return self._decide(T, block)

    def _decide(self, T, block):
        hi, lo = T - self.c0, self.c0 - T
        mild = (hi > self.q_hi1) or (lo > self.q_lo1)
        severe = (hi > self.q_hi2) or (lo > self.q_lo2)
        prev = self.state
        action = "ok"
        if prev in ("severe", "recovery"):
            if mild:
                self.state, action, self._rec_cnt = "severe", "fallback", 0
            else:
                self._rec_cnt += 1
                if self._rec_cnt >= self.h_recover:
                    self.state, action = "ok", "ok"
                else:
                    self.state, action = "recovery", "fallback"
        else:
            if severe:
                self.state, action, self._mild_cnt = "severe", "fallback", 0
            elif mild:
                self._mild_cnt += 1
                if self._mild_cnt >= self.k_persist:
                    self.state, action, self._mild_cnt = "severe", "fallback", 0
                else:
                    self.state, action = "mild", "correct"
            else:
                self.state, action, self._mild_cnt = "ok", "ok", 0

        self.first_entry = (action == "fallback") and (prev not in ("severe", "recovery"))
        direction = "inflate" if hi >= lo else "shrink"

        if self.gate_only:
            # s 为唯一先验尺度；ok 态回到标称基线 s_init（与网络档"ok 用网络标称尺度"对称）
            if action == "ok":
                self.s = float(self.s_init)
            elif action == "correct":
                self.s = float(np.clip(self.s * correct_gain(T, self.c0, self.eta), 0.25, 8.0))
            else:
                g = fallback_gain(block, self.m, self.eta, first_entry=self.first_entry)
                self.s = apply_scale(self.s, g)
            prior_source, mult = "bypass", self.s
        else:
            if action == "ok":
                self.m_g, self.s = 1.0, 1.0
                prior_source, mult = "network", 1.0
            elif action == "correct":
                self.m_g = float(np.clip(self.m_g * correct_gain(T, self.c0, self.eta), 0.25, 8.0))
                prior_source, mult = "network_x_gate", self.m_g
            else:
                if self.first_entry:
                    self.s = self.m_g * self._net_scale
                    self.m_g = 1.0
                g = fallback_gain(block, self.m, self.eta, first_entry=self.first_entry)
                self.s = apply_scale(self.s, g)
                prior_source, mult = "bypass", self.s

        return {"T": T, "block_d": block, "action": action, "state": self.state,
                "direction": direction, "first_entry": self.first_entry,
                "prior_source": prior_source, "scale_mult": mult,
                "hi": hi, "lo": lo, "mild_flag": bool(mild), "severe_flag": bool(severe)}
