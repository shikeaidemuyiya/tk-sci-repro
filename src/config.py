"""CCG-TKF pilot 配置（Stage 1：S1 线性 CV + KF 最小闭环）"""
import numpy as np

# ---- 线性 CV 模型 ----
DT = 1.0
NX = 4
M = 2
F = np.array([[1, 0, DT, 0],
              [0, 1, 0, DT],
              [0, 0, 1, 0],
              [0, 0, 0, 1]], dtype=float)
H = np.array([[1, 0, 0, 0],
              [0, 1, 0, 0]], dtype=float)

SIGMA_A = 0.1                                     # 加速度噪声标准差
G = np.array([[0.5 * DT ** 2, 0],
              [0, 0.5 * DT ** 2],
              [DT, 0],
              [0, DT]], dtype=float)
Q_TRUE = (SIGMA_A ** 2) * (G @ G.T)
R_TRUE = 4.0 * np.eye(M)                          # 量测噪声 std=2
R0 = 0.5 * R_TRUE                                 # 故意给偏的先验：R0 = 0.5 R_true
Q0 = Q_TRUE.copy()

P0 = np.diag([16.0, 16.0, 4.0, 4.0])
X0 = np.zeros(NX)

# ---- 协议默认参数 ----
T = 200
T0 = 60                                           # 与块边界对齐（3*W）
W = 20
ALPHA1 = 0.10                                     # 双侧合计
ALPHA2 = 0.02
K_PERSIST = 2
H_RECOVER = 2
ETA = 0.5
L_HIST = 20

# ---- 数据规模 ----
N_TRAIN = 48
N_CAL = 20
CAL_T = 1000
N_HELDOUT = 20
HELDOUT_T = 1000
N_TEST = 20

BASE_SEED = 20261216
