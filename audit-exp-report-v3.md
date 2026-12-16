# 审计稿实验报告 v3（定稿）：合成加固轮 + EuRoC 半实测 + Q/R 不可辨识命题 + 审读清理

> 日期：2026-12-16　|　性质：**投稿组稿用终稿**（取代 v2，但 v2 留档对照；v1/v2/v3 数值表不可直接跨版对比，见 §3.8 脚注）
> 构成：合成加固轮（v2 数据 + 清理）＋ EuRoC 半实测 ESKF（v1）＋ Q/R 不可辨识小命题 ＋ 审读 v2 清单 8/8 落地
> 前置文件：[audit-exp-report-v2.md](computer:///D:/trae-workspace/projects/tk-sci/audit-exp-report-v2.md)　[euroc-audit-report-v1.md](computer:///D:/trae-workspace/projects/tk-sci/euroc-audit-report-v1.md)　[audit-exp-report-v2-review-v1.md](computer:///D:/trae-workspace/projects/tk-sci/audit-exp-report-v2-review-v1.md)　[qr-unidentifiability-note-v1.md](computer:///D:/trae-workspace/projects/tk-sci/qr-unidentifiability-note-v1.md)
> 附录全表：[audit-exp-report-v3-appendix.md](computer:///D:/trae-workspace/projects/tk-sci/audit-exp-report-v3-appendix.md)　|　论文稿（v3，4 区投稿版）：[paper-draft-v3.md](computer:///D:/trae-workspace/projects/tk-sci/paper-draft-v3.md)　|　cluster 重分析：[euroc-cluster-robust-v1.md](computer:///D:/trae-workspace/projects/tk-sci/euroc-cluster-robust-v1.md)
> 口径声明：EuRoC 部分是**半实测（semi-real）**——真实 MH_01 IMU + 真实 Leica 轨迹真值 + 合成位置噪声/漂移；全文不得写成"全实测/在线部署"。

---

## 0. 结论先行

**本轮把审读 v2 的全部 8 条写稿前项清零，把"门控在 Q 漂移上帮倒忙"升格为可证命题（§2），并已具备"合成 + 真实 IMU 半实测 + 理论 + 完整统计附表"的四件套。结论：3 区可冲（推荐按 C1–C4 组稿），4 区材料（v2）保持完整可直接保底。**

| 维度 | 一句话结论 | 关键数字 |
|---|---|---|
| C1 可审计门控协议 | 0 参块 conformal 门控 + burn-in + 公平标定，跨合成/EuRoC 均可标定 | 合成 T0 fb 0.061、全档 ≤0.089；EuRoC T0 fb 0.033、T1–T4 0.052–0.065、T8 0.100 |
| C2 跨家族负结果 | 7 档学习先验在稳态全无增益，TOST 等价；瞬态有方向相反的真实差异；协议对称核对（T1–T4 同 T8 协议重训）负结论不变 | 合成主协议 win 全档 eq@5%=1.00、max\|rel\|≤2.90；对称协议 T1–T3 仍等价、T4 在 S11 +8.66%/S10 +5.18% 显著退化（无改进）；S9 瞬态 −3.82% vs S4 瞬态 +5.45%；EuRoC win 无一 ≥5% 改进 |
| C3 Q/R 不可辨识与失效机理 | 命题 1–3（受限设定可证；Mehra 1970 经典限制的特化 + 方向/主动劣化新证）+ 剂量曲线互证：R 漂移是适用区、Q 漂移是失效区；EuRoC 剂量为方向一致复现（cluster 校正后不显著） | 合成 S11（Q 3×）门控 +8.8% 劣化（kf_bias 1.694→T0 1.843）；EuRoC Q 剂量 2→10×：+0.72→+6.67%（trial 级 10× Holm 0.0034；cluster 级 3/3 窗同号但 p=0.169、Holm 0.506）；R 剂量 2→8×：−0.23→−12.15%（trial 级 8× Holm 0.0077；cluster 级 3/3 同号、p=0.032、Holm 0.127） |
| C4 EuRoC 半实测 | 真实 IMU + 15 维 ESKF 上 G1–G4 复现（分层；G1 拆分：误报达标、ANEES 改善但未落带） | G1a 通过；G1b 部分（1.38→1.23–1.35，高于 [0.8,1.2]）；G2 通过；G3 剂量方向复现（cluster 后弱）；G4 复现（r5x cluster 2/3 窗） |
| 统计完整性 | 7 档×7 场景×3 窗口完整 TOST 附表 + peak + 功效 + 界值灵敏度 | 附录 A1–A11；n=20 的 80% 功效最小可检效应 ≈1.3–3.2% |
| 理论 | 命题在"线性高斯、稳态、块平均 NIS、标量 R 乘子"受限设定下严格成立，并有数值验证 | 联合缩放 K 不变（误差 0）；Q 3×/10× 与等价纯 R 漂移 NIS 完全一致（1.894/5.025）；Q 漂移下 R-only RMSE 在 c>1 严格变差 |

**核心判断**：审读 v2 指出"冲 3 区最优杠杆是理论化 Q/R 不可辨识而非 EuRoC"；本轮两者都做了。EuRoC 半实测证明该机理不是线性 CV 的玩具（真实 IMU、15 维 ESKF、剂量曲线同构），命题给出可引用的受限定理。**3 区"可冲"，但写作时必须把 EuRoC 写成半实测、把命题限定条件写全、把 3× 不稳定如实写成剂量分层。**

---

## 1. 协议 E0（方法学口径，写稿直接引用）

### 1.1 合成主实验（线性 CV + KF）

- 模型：4 维状态 `[p_x,p_y,v_x,v_y]`、2 维位置量测；加速度噪声 σ_a=0.1；R_true=4I（σ=2）；名义先验故意偏置 R0=0.5·R_true（NIS 名义中位≈3）。
- 数据划界：训练 48 条（12 名义 + 36 随机漂移，seed 固定）；标定 20 条×1000 步（seed+100，名义）；测试每场景 20 条×200 步（独立 seed，见附录 A1 场景表）；漂移在 t0=60（对齐块边界）。
- 场景（7 漂移 + 名义）：S1（R 3×）、S9（R 5×）、S4（重尾 t₃）、S10（Q 3× + R 3×）、S11（Q 3×）、H1/H2（逐维 R (4,1)/(1,4)）；每个漂移场景配**漂移感知 oracle**（真实 log q、log r，逐维 `[log8,log2]`）。
- 门控：`BlockConformalGate(m=2, W=20, α1=0.10, α2=0.02, k_persist=2, h_recover=2, η=0.5, burn_in=1)`；split-half c0（半 A 中位）、阈值半 B、3 遍迭代；gate_only 用公平标定（一维搜索 s_init∈{1.0…2.5} 使 monitor-only 中位 NIS≈m=2，选中 **s_init=2.0**；c0=半 A 中位 1.976；带门控重算阈值 3 遍）。
- 指标：`rmse_trans[60,100)`、`rmse_drift[60,200)`、`rmse_win[100,120)`、`rmse_full[20,200)`、`peak=max_{k≥60}||e_k||`、`recov`；门控统计 mild/sev/fb。主判定用 win 窗（唯一对齐"同一检测延迟假设"的口径；§3.1 证明它对先验的 headroom 与 trans 同量级）。

### 1.2 档位与训练协议

| 档位 | 结构 | 参数量 | 训练协议 |
|---|---|---|---|
| T0 | `gate_only`（无网络，s 为唯一先验尺度） | 0 | 公平标定（§1.1） |
| T1–T4 | MLP（hid = 8/16/32/64） | 427 / 979 / 2,467 / 6,979 | 闭环 NLL 120 epoch、lr 1e-3、无 wd、取末 epoch、seed=BASE_SEED |
| T5 | 1D-CNN（ch=16, hid=64） | 2,179 | 同 T1–T4 |
| T8 | MLP（hid=256） | 77,059 | **wd=2e-2 + 每 10 epoch 验证（10 名义 + 10 阶跃）取 best-checkpoint（ep=30）**；其余同协议（§3.6 做 T1–T4 的协议对称稳健性核对） |

### 1.3 统计口径

- `mean_rel = mean_i((tier_i − T0_i)/T0_i)`（逐轨迹配对，正=更差）；同时给 `ratio_of_means` 作描述。
- 每场景 CI90：t 分布解析区间 + 2000 次 bootstrap；TOST 两单侧 t 检验取大者（界值 3%/5%/10%，<0.05 判等价）；7 场景 Wilcoxon + Holm。
- 界值依据：n=20、rel 组内 sd≈2–5% → 80% 功效最小可检效应≈0.63×sd≈1.3–3.2%，说明"等价"非样本不足；5% 同时作为工程"值得动手"门槛与否定判据，避免两头松。
- 窗口敏感度控制：漂移感知 oracle（按真 Q\*/R\*）相对 `kf_bias` 的 RMSE 降幅（§3.1），证明 win 窗不是"永远打平"的平窗。
- **ANEES 口径定死**（见 §4）：轨迹级 win 窗 ANEES 均值为主判据，判据带 [0.8,1.2]（±10%），中位数与落带率同表辅助。

---

## 2. Q/R 不可辨识与门控失效区（C3，新增独立小节）

> 完整命题、证明与数值验证见 [qr-unidentifiability-note-v1.md](computer:///D:/trae-workspace/projects/tk-sci/qr-unidentifiability-note-v1.md)；验证脚本 `pilot/verify_qr_invariance.py` → `results/hardening/qr_invariance.json`。

### 2.1 命题（受限设定：线性高斯 / 稳态 / 门控只看块平均 NIS / 动作只乘 R）

> **Novelty 定位（审读 vs Mehra 1970）**："新息统计无法同时辨识 Q 与 R"是自适应滤波的经典限制（Mehra 1970; Sage & Husa 1969）。本工作的增量不是发现不可辨识，而是：① 在 conformal 块门控 + 标量 R 乘子这一具体架构下写出**显式观测等价式**（命题 2）；② 证明**错误方向与严格主动劣化**（命题 3）；③ 给出剂量曲线实证边界。另注意区分两种共同缩放：**命题 1 = 滤波器假设参数共同缩放**（$d\to d/\alpha$）；**命题 3(iii) = 真实模型共同缩放而滤波器用名义**（NIS 抬高 $\alpha$ 倍）。

- **命题 1（共同尺度不变性）**：$(Q,R,P_0)\to\alpha(Q,R,P_0)$ 时 $P_{\text{pred}},S$ 同比例缩放、增益 $K$ 与新息 $\nu$ 不变、$d_k\to d_k/\alpha$。估计器只"看见" $Q/R$ 之比；而 NIS 把"共同尺度"与"比例失配"混在同一标量里。编号验证：CV 模型 α=0.25…16，`max|ΔK|=0`、`max|Δν|=0`、`|α·d−d₀|/d₀=0`（机器精度）。
- **命题 2（块平均 NIS 不可辨识，标量稳态）**：滤波器固定增益 $K$，真实 $(q_t,r_t)$ 下稳态新息方差 $v=(q_t+2K r_t)/(K(2-K))$，故 $\mathbb E[T_b]=v/S_f$ 只依赖线性组合 $L=q_t+2K r_t$。对任意 $s>1$，纯 Q 漂移 $(s q_f, r_f)$ 与纯 R 漂移 $(q_f,\, r_f+\frac{(s-1)q_f}{2K})$ 给出完全相同的 $\mathbb E[T_b]$。数值：Q 3× ↔ R 2.618×（E[T]=1.894），Q 10× ↔ R 8.281×（E[T]=5.025），解析与 MC（n=4000）一致。**注**：新息自相关含可分离信息（理论上雅可比非零），但标准 NIS 块门控只用块均值，不做该检验——不可辨识是对**门控观测**而言，不是数据里绝对无信息。
- **命题 3（失效方向与主动劣化）**：最优增益 $K^\*(q_t,r_t)$ 对 $q_t$ 递增、对 $r_t$ 递减。Q 漂移时最优方向是 $K\uparrow$，而门控见 NIS 升高就放大 R（$K\downarrow$），方向相反；且名义 $r_f=r_t$ 时任何 $c>1$ 严格变差（标量稳态：$q=10q_0\Rightarrow c=1/2/4$ 的 RMSE 1.468/1.915/2.481）。等价 R 解释下的最优增益 $K^\*=0.292<K_{\text{nom}}=0.618$，门控"按正确规则执行了错误的修正"。共同放大 $(10q,10r)$ 时最优动作是 $c=1$（RMSE 2.486），但 NIS 被抬高 10 倍、门控仍会误动（$c=2$ 变差到 2.582）。R 漂移时放大 R 方向正确（$q1\_r3$：$c=1\to2\to4$ RMSE 1.230→1.155→1.148）。

### 2.2 合成证据（CV；`hardening_results.json`；win 窗 RMSE）

| 场景 | kf_bias | T0 gate_only | 门控相对不动作 | 漂移感知 oracle | oracle headroom（win / trans） | 归类 |
|---|---|---|---|---|---|---|
| S11（Q 3×） | 1.694 | 1.843 | **+8.8%**（主动劣化） | 1.679 | 0.9% / 1.4% | 失效区 |
| S10（Q+R 3×） | 2.581 | 2.642 | **+2.4%**（被动劣化） | 2.511 | 2.7% / 2.8% | 失效区 |
| S1（R 3×） | 2.501 | 2.210 | **−11.6%**（改善） | 2.201 | 12.0% / 10.2% | 适用区 |
| S9（R 5×） | 3.404 | 2.859 | **−16.0%**（改善） | 2.823 | 17.1% / 18.9% | 适用区 |
| S4（重尾） | 1.403 | 1.397 | −0.4% | 1.393 | 0.7% / 2.7% | 无信息（方差没变） |
| H1 / H2（逐轴） | 2.295 / 2.194 | 2.005 / 2.070 | −12.6% / −5.7% | 1.988 / 1.983 | 13.4/11.0%; 9.6/13.1% | 标量门控已逼近 oracle，逐轴余量留给逐轴方法 |

**定义（写稿必带）**：**主动劣化（active degradation）** = 门控修正方向与最优增益方向相反，使 RMSE 相对不动作严格变差（纯 Q 漂移，命题 3）；**被动劣化（passive degradation）** = 漂移含 R 分量使门控局部有正收益，但 Q 分量被误配为 R 修正，净效应仍变差（S10 Q+R 3×）。

- 关键不对称：Q 漂移上"正确 Q"只能帮 ~1%（oracle headroom 0.9–2.7%），但"错误的 R 修正"能害 8.8%。
- 网络档不改变失效方向：S11 上 T1–T8 gate 为 1.857/1.844/1.845/1.825/1.859/1.819（与 T0 1.843 差 ≤±1.5%，T4 1.825 最低），说明失效来自门控统计与动作结构，不是先验不够好。
- 门控自身 vs 裸网络（附录 A9）：S10/S11 的 win 窗 `tier_gate − tier_nogate` 为 +0.4~+3.4%（门控在 Q 漂移上同样拖累网络档）。

### 2.3 EuRoC 半实测剂量曲线（win 窗；`euroc_qcurve.json`，同一 calib/模型，新种子）

| 剂量 S | R 漂移族 T0−kf_bias [CI90] | p_holm(4) | oracle headroom | Q 漂移族 T0−kf_bias [CI90] | p_holm(4) | oracle headroom |
|---|---|---|---|---|---|---|
| 2× | −0.23% [−3.25,+2.80] | 1.000 | 0.15% | +0.72% [−1.54,+2.98] | 1.000 | 0.17% |
| 3× | −4.35% [−8.49,−0.21] | 0.424 | 6.52% | −0.10% [−2.15,+1.96] | 1.000 | −0.86% |
| 5× | **−9.48% [−14.56,−4.39]** | 0.012 | 11.34% | +2.41% [−0.19,+5.00] | 0.425 | −0.07% |
| 8× / 10× | **−12.15% [−17.72,−6.57]**（8×） | 0.0077 | 15.93% | **+6.67% [+3.62,+9.72]**（10×） | **0.0034** | 2.39% |

- R 族单调改善并逼近 oracle；Q 族单调变差且 oracle headroom 始终 ≤2.4%；T4_gate 与 T0 在两条曲线上差都 ≤±0.75%（网络先验改变不了失效区）。
- 主表 q3x 的 T0−kf_bias = +2.36% [+0.43,+4.30]（n=18，p_wil 0.0304，7 场景 Holm 0.182）与新种子 qcurve 3× 的 −0.10% 说明 **3× 在效应阈值附近、跨种子不稳**。
- **Cluster-robust 校正（3 真值窗 × 6 共享真值种子，见 §5.4 与 [euroc-cluster-robust-v1.md](computer:///D:/trae-workspace/projects/tk-sci/euroc-cluster-robust-v1.md)）**：18 trials 的有效独立单元只有 3 个窗口，trial 级 p/Holm 偏乐观。剂量曲线的 cluster 结果为：R 5×/8× 三窗全负（cluster p=0.042/0.032，族内 Holm 0.127/0.127）；Q 5×/10× 三窗全正（10×：+1.12/+6.85/+12.05%，cluster CI90 [−2.54,+15.88]%，p=0.169，Holm 0.506；bootstrap CI90 [+3.03,+10.31]%）；3 cluster 的精确符号置换 p 下限为 0.25。**因此写作口径改为：EuRoC 剂量曲线是"方向跨 3 窗一致的半实测复现"，不是统计显著的定量证据；定量失效证据以合成 S11（+8.8%，20 条独立轨迹）+ 命题 3 为主。**

### 2.4 图数据（建议 Fig. 3）

- 横轴：漂移剂量 S（2/3/5/8 或 10）；纵轴：`(T0 − kf_bias)/kf_bias` RMSE 相对变化（%）；两条曲线：R 族（负=门控更好，适用区）与 Q 族（正=门控更差，失效区）；实线 T0、虚线 T4_gate 与之几乎重合；右轴/灰色标记 oracle headroom。数据即 §2.3 两表（可直接用 `results/euroc/euroc_qcurve.json` 作图）。

### 2.5 结论口径

**"仅依据块平均新息统计、且只对 R 做标量乘子修正的门控，在 Q 漂移族上存在结构性的主动劣化区；这不是学习先验能修好的，因为观测端 Q/R 不可辨识、动作端方向相反。"** 该结论同时解释 C1 的适用边界：审计协议对 R 型失配有效、对 Q 型失配失效，且失效方向可预测。

---

## 3. 合成加固轮结果（C2 + C1）

### 3.1 窗口敏感度（win 不是平窗）

漂移感知 oracle 相对 `kf_bias` 的 RMSE 降幅（=该窗口对正确先验的敏感度；完整表见附录 A10）：

| 场景 | trans[60,100) | drift[60,200) | win[100,120) |
|---|---|---|---|
| S1 3× | 10.2% | 11.9% | **12.0%** |
| S9 5× | 18.9% | 17.1% | **17.1%** |
| H1 | 11.0% | 12.0% | **13.4%** |
| H2 | 13.1% | 10.6% | **9.6%** |
| S4 重尾 | 2.7% | 2.0% | 0.7% |
| S10 Q+R | 2.7% | 1.9% | 2.7% |
| S11 Q | 1.4% | 1.4% | 0.9% |

→ 可修场景 win 窗 headroom（9.6–17.1%）与 trans（10.2–18.9%）同量级；审读 v2 P0-1 引用的"S9 上 oracle 只快 6%"来自名义 oracle，换漂移感知 oracle 后 17.1%。win 作为主判据成立；trans/drift 照样报。

### 3.2 三窗口 TOST（T4 vs T0；逐场景；负=T4 更好）

| 场景 | trans mean_rel [CI90] | drift | win |
|---|---|---|---|
| S1 | −0.15% [−2.05,+1.74] | +0.03% [−1.28,+1.35] | −0.82% [−1.90,+0.27] |
| S9 | **−3.82% [−6.52,−1.12]** | −2.56% [−4.26,−0.85] | +0.60% [−0.20,+1.40] |
| S4 | **+5.45% [+1.22,+9.67]** | +3.20% [+1.25,+5.15] | +0.58% [−1.47,+2.62] |
| S10 | +1.74% [−0.89,+4.37] | +3.44% [+1.22,+5.66] | +1.47% [+0.22,+2.73] |
| S11 | +1.43% [−0.26,+3.13] | +1.48% [+0.49,+2.46] | −0.92% [−2.86,+1.02] |
| H1 | +1.09% [−1.31,+3.49] | −0.95% [−2.42,+0.52] | −0.78% [−1.69,+0.14] |
| H2 | +0.22% [−3.00,+3.43] | −0.31% [−1.82,+1.19] | −0.89% [−2.16,+0.37] |

**写稿措辞（按审读 v2 #3 修正，已消除自相矛盾）**：

> "在 7 个漂移场景上，T1–T8 相对 T0 **都没有 ≥5% 的显著改进**；S4 上 T4 反而是 **5.45% 的显著变差**（CI [+1.22,+9.67]，trans 窗）；S9 上 T4 瞬态有 **3.82% 的显著改进**（CI [−6.52,−1.12]，同 trans 窗）。稳态 win 窗全部 ≤±1.5%、无一显著。"

两条真话必须写进论文：① 瞬态存在真实差异且方向相反（R 阶跃更快、重尾更差）；② 稳态全部收敛到 ±5% 内（±3% 下 T3/T4/T5 仍 100% 等价，见 §3.3）。

### 3.3 逐档聚合与界值灵敏度（对 T0；三窗口）

| 档位 | 窗口 | mean_rel | max\|rel\| | eq@5% | eq@3% |
|---|---|---|---|---|---|
| T1 | trans / drift / win | +1.28 / +1.26 / +0.16% | 2.87 / 2.90 / 1.57% | 0.86 / 0.86 / 1.00 | 0.29 / 0.57 / 0.71 |
| T2 | 同上 | +0.37 / +0.27 / −0.07% | 3.51 / 3.15 / 1.27% | 0.86 / 1.00 / 1.00 | 0.71 / 0.43 / 0.86 |
| T3 | 同上 | +0.15 / +0.27 / −0.02% | 4.23 / 2.62 / 1.06% | 0.71 / 1.00 / 1.00 | 0.57 / 0.57 / **1.00** |
| T4 | 同上 | +0.85 / +0.62 / −0.11% | 5.45 / 3.44 / 1.47% | 0.71 / 0.71 / 1.00 | 0.14 / 0.57 / **1.00** |
| T5 | 同上 | −0.96 / −0.46 / −0.03% | 4.28 / 3.49 / 0.88% | 0.86 / 1.00 / 1.00 | 0.86 / 0.86 / **1.00** |
| T8 | 同上 | +0.08 / +0.33 / +0.63% | 5.59 / 3.22 / 2.90% | 0.71 / 0.86 / 1.00 | 0.43 / 0.57 / 0.57 |

**摘要措辞注意（审读 v2 P2）**：不写"±3% 下全等价"；写"win 窗 ±5% 下 6 档全部 100% 等价；±3% 下中等档 MLP（T3–T5）仍 100% 等价，小档 T1/T2 与大档 T8 非全通过（T1 0.71、T2 0.86、T8 0.57）"。

### 3.4 门控自身 vs 裸网络（gate vs nogate）

win 窗 `tier_gate − tier_nogate` 的 7 场景均值（负=门控更好）：T1 −3.81%、T2 −1.69%、T3 −1.70%、T4 −1.98%、T5 −0.44%、T8 −1.52%；trans/drift 多数为负（T1–T4 trans −0.70~−0.01%，drift −2.09~−1.38%）。→ **门控自身是正收益（C1），学到的先验没有额外贡献（C2）**，两者不冲突。逐场景完整表见附录 A9；在失效区（S11）门控对网络档也是 +0.9~+2.3%，与 C3 一致。

### 3.5 名义门控统计与 peak

名义场景（nom200）门控统计（附录 A11 全表）：

| 方法 | mild | sev | fb | rmse_full | rmse_win |
|---|---|---|---|---|---|
| T0 gate_only | 0.094 | 0.017 | **0.061** | 1.4979 | 1.4851 |
| T1_gate / T2_gate / T3_gate | 0.072 / 0.100 / 0.089 | 0.011 / 0.028 / 0.011 | 0.044 / 0.089 / 0.078 | 1.5066 / 1.4999 / 1.5020 | 1.5028 / 1.4848 / 1.4786 |
| T4_gate / T5_gate / T8_gate | 0.094 / 0.089 / 0.061 | 0.017 / 0.039 / 0.006 | 0.078 / 0.089 / 0.033 | 1.5146 / 1.4974 / 1.5001 | 1.4987 / 1.4855 / 1.4884 |

- 全档 fb ∈ [0.033, 0.089] 均 ≤0.10；mild/sev 在标称 0.10/0.02 附近（T8 偏保守 0.061/0.006）。
- **peak 已补数据**（审读 #5）：`peak = max_{k≥60}||e_k||`；完整表见附录 A2。摘录 nom200：kf_bias 3.398、T0 3.237、T1–T8 gate 3.242–3.326；S1：kf_bias 5.828、T0 5.182、T1 4.972（最低）；S11：kf_bias 3.906、T0 4.285（**门控在 Q 漂移上峰值也更差**）、T1–T8 4.275–4.331。`recov`：持续型漂移下 7 场景中除 S4 外均无定义（误差不回名义带）；仅 nom200（~10–14 步）与 S4（~3.5–6.0 步）有有限值，列于附录 A2 表下，不据此下结论。

### 3.6 T8 协议对称（审读 #4）

**做法**：把 T1–T4 按 T8 的同一协议重训（wd=2e-2 + 每 10 epoch 验证集 10 名义+10 阶跃选 best-checkpoint；T1/T2 best ep=120、T3 ep=50、T4 ep=30），再用同一统一标定口径重标门控，在 7 个漂移场景上与 v2 的 T0 逐轨迹值做三窗口 TOST。脚本 `pilot/run_t8_symmetry.py` → `results/hardening/symmetry_t1t4.json`。

| 档位 | 主协议 win：mean_rel / max\|rel\| / eq@5 / eq@3 | 对称协议 win：mean_rel / max\|rel\| / eq@5 / eq@3 | 对称协议 trans / drift eq@5 |
|---|---|---|---|
| T1 | +0.16% / 1.57% / 1.00 / 0.71 | +0.60% / 2.47% / 1.00 / 0.71 | 1.00 / 0.86 |
| T2 | −0.07% / 1.27% / 1.00 / 0.86 | −0.07% / 1.27% / 1.00 / 0.86 | 0.86 / 1.00 |
| T3 | −0.02% / 1.06% / 1.00 / 1.00 | +0.60% / 1.73% / 1.00 / 0.71 | 0.86 / 0.86 |
| T4 | −0.11% / 1.47% / 1.00 / 1.00 | +1.67% / 8.66% / **0.43** / 0.00 | 0.43 / 0.43 |

**结论**：
1. **负结果结论不变且更强**：对称协议下 T1–T3 仍 100% 等价（win，max\|rel\|≤2.47%）；T4 不但无任何稳态改进，还在 **Q 漂移/混合场景显著变差**——win 窗 S11 +8.66% [+5.60,+11.72]（p_holm<0.001）、S10 +5.18% [+2.34,+8.02]（p_holm 0.022）、S4 +3.86% [+0.65,+7.07]（p_holm 0.068）；改进侧最大是 S1 −1.50%、S9 −1.42%（win，均不显著），trans 窗 S9 −4.73%（p_holm 0.044）但 win 收敛回 −1.42%。
2. **"等价性"只在主协议（T1–T5 末 epoch、无 wd）下成立**：对称协议下 T4 不满足 ±5% 等价（它显著更差），因此论文不能说"任何训练协议下所有档都与 T0 等价"；准确表述是"主协议下 6 档在 win 100% 等价（max\|rel\|≤2.90%）；换成 T8 的强正则协议重训 T1–T4 后，T1–T3 仍等价，T4 在 Q 漂移族显著退化——两种协议下都没有稳态改进"。
3. **机理一致**：T4(reg) 的退化集中在 S10/S11（Q 漂移与 Q+R），与 C3 的失效区完全重合（网络先验在该区域输出错误方向的尺度修正，比 0 参门控更糟）；提示"正则化/早停只解决过拟合，不解决 Q/R 不可辨识"。

### 3.7 主表（win 窗 RMSE，20 条均值；全文数值以此表与附录 A1 为准）

| 场景 | kf_bias | T0 gate_only | T1 | T2 | T3 | T4 | T5 | T8 | drift-oracle |
|---|---|---|---|---|---|---|---|---|---|
| nom200 | 1.504 | **1.485** | 1.503 | 1.485 | 1.479 | 1.499 | 1.486 | 1.488 | — |
| S1 3× | 2.501 | 2.210 | 2.170 | 2.181 | 2.204 | 2.191 | 2.195 | 2.206 | 2.201 |
| S9 5× | 3.404 | 2.859 | 2.857 | 2.863 | 2.872 | 2.873 | 2.875 | 2.927 | 2.823 |
| S4 重尾 | 1.403 | 1.397 | 1.407 | 1.404 | 1.400 | 1.405 | 1.397 | 1.423 | 1.393 |
| S10 Q+R | 2.581 | 2.642 | 2.684 | 2.665 | 2.651 | 2.682 | 2.640 | 2.629 | 2.511 |
| S11 Q | 1.694 | 1.843 | 1.857 | 1.844 | 1.845 | 1.825 | 1.859 | 1.819 | 1.679 |
| H1 | 2.295 | 2.005 | 1.992 | 1.990 | 2.001 | 1.989 | 1.992 | 2.002 | 1.988 |
| H2 | 2.194 | 2.070 | 2.069 | 2.059 | 2.050 | 2.054 | 2.061 | 2.080 | 1.983 |

> **Note（互引 C3）**：S10/S11 上 `kf_bias`（不门控、不网络）反而最低、所有 gate 档都更差，这不是偶然——它们是门控的**失效区**，机理见 §2（Q/R 不可辨识 + 只改 R 的方向相反），oracle headroom 仅 0.9–2.7% 也说明"正确先验也修不动"。

### 3.8 T0 重标定与三态/因子消融（审读 #1、P2）

**历史汇点（归档数字，保留原样）**：

| 版本 | 归档来源 | mild | sev | fb | 状态说明 |
|---|---|---|---|---|---|
| v1 | `results/audit/ae1_ae2_results.json`（nom200 t0_gateonly） | 0.094 | 0.022 | **0.156** | 旧路径：bootstrap s_init、c0=m、无 burn-in、旧 gate_only 状态机 |
| v2 修前 | `results/hardening/hardening_log.txt`（首次运行） | 0.133 | 0.011 | **0.211** | 公平标定已加，但模拟/门控仍从 s=1 起步（首块 NIS≈4.7 触发 severe，拖 2 块 recovery） |
| v2 修后 | `results/hardening/hardening_results.json`（log2 同名覆盖） | 0.094 | 0.017 | **0.061** | 公平标定 + 起点 s=s_init + burn-in=1 |

**当前代码因子消融**（`pilot/run_t0_ablation.py` → `results/hardening/t0_ablation.json`；统一 180 块口径=每条轨迹剔除起始块后 20×9）：

| 态 | 标定 | 模拟起点 s | burn-in | c0 | mild | sev | fb | rmse_win |
|---|---|---|---|---|---|---|---|---|
| A 旧路径（当前代码） | bootstrap，c0=m | s_init=1.839 | 0 | 2.000 | 0.094 | 0.017 | 0.050 | 1.4852 |
| B 修前机制 | 公平标定（s_init=2.0） | **1.0** | 0 | 1.976 | 0.156 | 0.011 | **0.200** | 1.4862 |
| C 只加 burn-in | 公平标定 | 1.0 | 1 | 1.982 | 0.233 | 0.089 | **0.233** | 1.4861 |
| D 只修起点 | 公平标定 | **s_init=2.0** | 0 | 1.976 | 0.094 | 0.017 | **0.061** | 1.4851 |
| E 最终 v2 口径 | 公平标定 | s_init=2.0 | 1 | 1.982 | 0.094 | 0.017 | **0.061** | 1.4851 |

**结论（修正 v2 的过简归因）**：
1. 三态历史差异不是"数字改了"，而是三个代码态的差：**v1 的 0.156 主要来自旧 gate_only 状态机**（当前代码按 v1 旧标定路径得 0.050，mild 恰好同为 0.094）；**v2 修前的 0.211 由"公平标定后 s_init 提到 2.0，但模拟/门控仍从 s=1 起步"造成**（当前代码复现机制：B 得 0.200、sev 同为 0.011，差 0.01–0.03 来自阈值细小差异）；**修复的关键是"公平标定 + 起点一致 s=s_init"**（D=0.061），burn-in 在正确起点下对 nom200 统计中性（D=E=0.061），但在错误起点下会让首块无动作、反而放大初始超阈（C=0.233）。
2. v3 口径：保留 burn-in=1 作为协议卫生（与标定统计剔除预热块一致）**并强制 gate_only 从 s_init 起步**；论文里写"公平标定使 gate_only 与网络档同口径；烧入块只预热不判决"。
3. **脚注（写稿必带）**：v1、v2、v3 三版 T0 数值随重标定/实现迭代变化（如 S1 的 T0：v1 2.218 → v2 2.210；H1：1.978 → 2.005；nom 新增 1.485），**v1/v2 两表不可直接对比**；正文与附录统一以 v3（=v2 数据）为准。

---

## 4. ANEES 口径拍板与回填（审读 #8）

**口径（写稿定死）**：
- 定义：$\text{ANEES}_k=e_k^\top P_k^{-1} e_k/N_X$；**轨迹级 win 窗均值**（每条轨迹先取 win 窗 [100,120) 的样本均值，再跨轨迹平均）为主报值；同时报轨迹中位数与**落带率**（轨迹级均值落入 [0.8,1.2] 的比例）。
- **主判据**：名义场景 ANEES 均值 ∈ [0.8,1.2]（±10%）。
- 为什么不用"落带率 ≥80%"作硬判据：$\chi^2_m$ 单样本分布重尾，且 n=20、20 样本窗下轨迹级均值本身有 ~0.16 的抽样标准差；名义正确的滤波器落带率也只有 0.3–0.4，把它当 ≥80% 硬门槛会误伤正确滤波器。落带率保留为辅助描述。

**合成 nominal 回填**（`pilot/run_anees_synth.py` → `results/hardening/anees_synth.json`）：

| 方法 | traj_mean | traj_median | 落带率 | 全窗均值 | 判定（±10%） |
|---|---|---|---|---|---|
| kf_bias | 1.511 | 1.355 | 0.30 | 1.513 | 失败（R0 偏置导致过自信） |
| T0 gate_only | 1.023 | 0.964 | 0.40 | 0.974 | 通过 |
| T1_gate | 1.036 | 0.934 | 0.25 | 1.008 | 通过 |
| T2_gate | 0.976 | 0.928 | 0.30 | 0.949 | 通过 |
| T3_gate | 0.956 | 0.916 | 0.35 | 0.935 | 通过 |
| T4_gate | 0.981 | 0.923 | 0.30 | 0.955 | 通过 |
| T5_gate | 0.934 | 0.894 | 0.30 | 0.901 | 通过 |
| T8_gate | 0.928 | 0.907 | 0.35 | 0.910 | 通过 |

- 门控把 ANEES 从 1.511 拉回 1 附近（0.93–1.04）；网络档与 T0 同量级，作为"先验没有额外信息"的旁证。
- **与 v2 的衔接**：v2 §0 曾报"T8 正则化后名义 ANEES 1.676→0.892"（当时一次性全窗/未落脚本口径）；v3 统一脚本口径重算 T8_gate win 轨迹均值 0.928、全窗 0.910——方向与量级一致（正则化把过自信拉回 ~0.93），**以 v3 口径为准**，论文只引用 v3 表（及 1.676 作为 v1 旧数字仅作历史脚注，不进入结果表）。
- EuRoC 侧同口径（轨迹级 win 均值，n=18）：`kf_bias` 2.51 → `T0` 1.38 → 网络档 1.23–1.35。T0 1.38 略高于 ±10% 目标带，属真实 ESKF 残余未建模误差，论文如实写为"接近目标带、门控大幅拉回但未完全落带"，并列为局限。

---

## 5. EuRoC 半实测 ESKF（C4，摘录；全文见[euroc-audit-report-v1.md](computer:///D:/trae-workspace/projects/tk-sci/euroc-audit-report-v1.md)）

### 5.1 半实测边界（必须照抄进论文）

> **q_scale=1024 语义前置**：为让名义 NIS 落 m=3，名义过程噪声被等效放大 ~1000× 吸收未建模动力学/对准残差；因此 Q 漂移注入基准是"标定后名义 Q 的等效样本噪声"（σ_ref≈0.64 m/s²），10× 注入≈额外 1.8 m/s²/样本（≈18% g），远超真实飞行噪声。**EuRoC 证明的是"在真实 IMU 轨迹上受控注入 Q/R 漂移时，失效不对称仍出现"，不是"真实飞行条件下会发生"。**

- **真实**：MH_01_easy 的 `/imu0`（200 Hz，36,820 条，184.10 s，实测 acc 白噪声 std≈0.025–0.030 m/s²、gyro≈1.7–2.1×10⁻³ rad/s，大陀螺零偏 [−0.006,0.021,0.080] rad/s，重力倾斜 2.79°）；Leica 真值位置（19.6 Hz，3,099 条）。
- **合成**：位置量测 = 真值 + 高斯噪声（σ=0.05 m，20 Hz）；全部漂移场景（R 步进 3/5×、重尾 t₃、逐轴 (4,1,1)、Q 注入 3×、Q+R）；试验初值（p/v/q/bg 取真值/离线对齐）与 30 s 窗口划分；Q 注入基准 = 标定后名义 Q 等效样本噪声（σ_ref≈0.64 m/s²/样本）。
- 划分：MH_01 切 6 个 30 s 不重叠窗，W0–W2 标定/训练（18 条）、W3–W5 测试（每场景 3 窗×6 种子=18 条）；漂移在 t=15 s（块边界）；n=18 配对。
- 方法差异披露：ESKF 15 维；q_scale=1024（共享、标定）；R0=0.5σ²；门控 burn-in=1 且预热块同剔标定统计；gate_only s_init=2.0、c0=3.104；学习先验为**监督式离线回归**（标签=注入真实 log 尺度，非闭环 NLL）——与合成轮不同，论文必须写明。

### 5.2 判据汇总（G1–G4）

| 判据 | 结果 | 判定 |
|---|---|---|
| G1a 误报可标定 | nom：T0 mild 0.079 / sev 0.013 / fb **0.033**；T1–T4 fb 0.052–0.065；T8 0.100（边界） | 通过 |
| G1b 协方差标定 | ANEES_win 2.51→1.38（T0）→1.23–1.35（网络档）；T0 的 1.38 略高于 [0.8,1.2] 目标带，未落带（列为局限，不与误报达标混为一谈） | 部分（接近） |
| G2 学习先验无稳态增益 | win 相对 T0：T1 +0.07%（eq@5 1.00）、T3 +1.09%（0.83）、T4 +1.23%（0.83）、T8 +2.64%（0.33）；无一场景 ≥5% 显著改进；rheavy T4 +4.78%（Holm 0.125）、T8 +7.00%（Holm 0.054）——写作口径为"方向一致趋势、未显著"（cluster 级 T4 rheavy 3/3 窗正 +4.73/+1.99/+7.62%、p_cluster=0.099；T8 p=0.241）；drift 窗 r5x −5.64%、rheavy +10.17%（均 Holm<0.001，方向相反） | 通过 |
| G3 Q 漂移失效区 | 主表 q3x：T0−kf_bias +2.36% [+0.43,+4.30]，p_wil 0.0304（Holm 0.182，弱），oracle hr 0.60%；cluster：3/3 窗同号（+1.20/+2.09/+3.80%）、CI90 [+0.14,+4.59]%、p_cluster=0.090；剂量：Q 2/3/5/10× → +0.72/−0.10/+2.41/**+6.67%**（trial 级 10× Holm 0.0034；cluster 级 10× 3/3 同号、p=0.169、Holm 0.506），oracle hr ≤2.39%；T4_gate 与 T0 差 ≤±0.75% | 通过（分层；cluster 后为方向复现） |
| G4 边角复现 | R 剂量 2/3/5/8×：−0.23/−4.35/−9.48/**−12.15%**（trial 级 8× Holm 0.0077；cluster 8× 3/3 同号、p=0.032、Holm 0.127），oracle hr 0.15→15.93%；hstep T0 −1.31%（n.s.），oracle hr 5.87%；rheavy T0 −0.46%（n.s.），oracle hr 0.85%；门控自身 win −0.95~−3.24%；r5x 主表 cluster 2/3 窗同号（−12.95/−13.63/+1.29%）、p=0.225 | 复现（cluster 后弱于 trial 级） |

### 5.3 主表（win 窗 RMSE，18 条均值，单位 m；`euroc_results.json`）

| 场景 | kf_bias | T0 gate_only | T1_gate | T1_nogate | T3_gate | T3_nogate | T4_gate | T4_nogate | T8_gate | T8_nogate | oracle_drift |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nom | 0.0468 | **0.0461** | 0.0460 | 0.0461 | 0.0463 | 0.0463 | 0.0463 | 0.0461 | 0.0467 | 0.0467 | 0.0461 |
| r3x | 0.0647 | 0.0608 | 0.0613 | 0.0638 | 0.0619 | 0.0636 | **0.0606** | 0.0613 | 0.0616 | 0.0660 | 0.0606 |
| r5x | 0.0902 | 0.0825 | **0.0814** | 0.0860 | 0.0818 | 0.0863 | 0.0835 | 0.0881 | 0.0824 | 0.0887 | 0.0813 |
| rheavy | 0.0424 | 0.0423 | 0.0425 | 0.0422 | 0.0440 | 0.0440 | 0.0449 | 0.0452 | 0.0465 | 0.0475 | 0.0420 |
| hstep | 0.0546 | 0.0540 | 0.0537 | 0.0537 | 0.0543 | 0.0542 | **0.0529** | 0.0527 | 0.0543 | 0.0568 | 0.0514 |
| q3x | 0.0433 | 0.0443 | 0.0444 | 0.0444 | 0.0446 | 0.0445 | 0.0446 | 0.0445 | 0.0447 | 0.0448 | 0.0430 |
| qr | 0.0734 | 0.0709 | 0.0715 | 0.0719 | 0.0716 | 0.0714 | 0.0720 | 0.0723 | 0.0735 | 0.0773 | 0.0712 |

- 与合成同构的三条：门控自身正收益（T1 −1.60%、T3 −1.19%、T4 −0.95%、T8 −3.24%）；学习先验无稳态增益且重尾变差倾向（rheavy T4 +4.78%、T8 +7.00%）；瞬态方向相反（r5x drift −5.64% vs rheavy +10.17%，均 Holm 显著）。
- EuRoC 局限 9 条见原报告 §8（单序列 MH_01、半实测、3 窗共享真值、q_scale=1024、监督式先验、对齐残差、ESKF 简化、多重性、Q 注入幅度物理偏激进）；论文逐条入 Limitations。

### 5.4 EuRoC cluster-robust 重分析（审读 paper-draft-v1 P0-3）

> 全文表与 JSON：[euroc-cluster-robust-v1.md](computer:///D:/trae-workspace/projects/tk-sci/euroc-cluster-robust-v1.md)、`results/euroc/euroc_cluster_robust.json`；脚本 `pilot/euroc_cluster_robust.py`（`run_euroc_qcurve.py` 已补存逐 trial win RMSE，重跑结果与 8 个剂量 mean_rel 完全一致）。

- **为什么必须做**：18 trials = 3 个真值窗（W3/W4/W5）× 6 共享真值的噪声种子；有效独立单元只有 3 个。trial 级（n=18）检验把 6 个种子当独立，p 值偏乐观。
- **cluster 口径**：每个窗口先求 6 种子 mean_rel → 得 3 个窗级效应；报 cluster t 区间（df=2，t=2.92）、按窗口重抽样的 bootstrap CI90（B=5000）、精确符号置换 p（3 cluster 下限 0.25）。
- **剂量曲线（T0 vs kf_bias，win）**：
  - R 族：5× 三窗 −9.03/−13.17/−6.23%（3/3 负，cluster CI90 [−15.36,−3.59]%，p_cluster=0.042，族内 Holm 0.127）；8× −14.70/−14.01/−7.73%（3/3 负，p=0.032，Holm 0.127）。
  - Q 族：5× +1.44/+4.06/+1.72%（3/3 正，p=0.101，Holm 0.405）；10× +1.12/+6.85/+12.05%（3/3 正，cluster CI90 [−2.54,+15.88]%，p=0.169，Holm 0.506，bootstrap CI90 [+3.03,+10.31]%）。
  - 2×/3× 三窗不同号（2/3 同号），符合"低剂量在阈值附近"。
- **主表端点（win）**：q3x T0 vs kf_bias 3/3 窗同号（+1.20/+2.09/+3.80%），cluster CI90 [+0.14,+4.59]%，p_cluster=0.090；T4 vs T0 rheavy 3/3 正（+4.73/+1.99/+7.62%），p=0.099；T8 vs T0 rheavy 3/3 正（+3.09/+2.43/+15.48%），p=0.241；r3x T0 vs kf_bias 3/3 负（−12.36/−2.48/−1.41%），p=0.261；r5x 2/3 负（−12.95/−13.63/+1.29%），p=0.225。
- **写作口径**：EuRoC 的关键方向（R 族改善、Q 族变差、T4/T8 在 rheavy 变差）在 3 个测试窗上全部同号，但 **cluster 级 p 均未 <0.05（Holm 后更宽）**；因此 EuRoC 定位为"真实 IMU 轨迹上的方向一致半实测复现"，定量证据仍用合成 S11 + 命题 3；不要把 trial 级 Holm 0.0034/0.0077 写成最终显著性结论。

---

## 6. 审读 v2 清单逐条对账（8/8 + P2）

| # | 审读要求 | v3 处置 | 位置/证据 |
|---|---|---|---|
| 1 | Q/R 不可辨识升格：失效机理小节 + 图数据 + 小命题 | 独立 §2 + 命题 1–3 与证明（[note](computer:///D:/trae-workspace/projects/tk-sci/qr-unidentifiability-note-v1.md)）+ 数值验证 `qr_invariance.json` + 合成/EuRoC 剂量表 + 图数据说明 + 主表 note 互引 | §2、§3.7、`pilot/verify_qr_invariance.py` |
| 2 | 三态消融澄清 0.156→0.211→0.061 | 历史归档三汇点 + 当前代码 5 态因子消融表；修正归因为"公平标定 + 起点 s_init 一致"，burn-in 为卫生项 | §3.8、`pilot/run_t0_ablation.py`、`t0_ablation.json` |
| 3 | §3.2 措辞修正 | 改为"都没有 ≥5% 的显著改进（S4 为 5.45% 显著变差；S9 瞬态 3.82% 显著改进）"；摘要禁止写"±3% 全等价" | §3.2、§3.3 |
| 4 | T8 协议对称 | 方法节注明 T8 的 wd + best-checkpoint + 其余同协议（§1.2）；并用同协议重训 T1–T4 做稳健性核对（T1–T3 仍等价；T4 在 S11/S10 显著退化，负结论不变） | §1.2、§3.6、`pilot/run_t8_symmetry.py`、`symmetry_t1t4.json` |
| 5 | peak 指标补数据或删 | 补数据：附录 A2 全表 + §3.5 摘录；`recov` 说明同步给出 | 附录 A2、§3.5 |
| 6 | T0 重标定说明 + v1/v2 不可直接对比脚注 | §3.8 全节 + §3.7 脚注 | §3.8、§3.7 |
| 7 | 附录全表 7 档×7 场景×3 窗口完整统计 | 自动生成 A1–A11 共 244 行（mean_rel、CI90 解析/boot、TOST p@3/5/10、eq、p_wil、p_holm、peak、gate vs nogate、窗口敏感度） | [audit-exp-report-v3-appendix.md](computer:///D:/trae-workspace/projects/tk-sci/audit-exp-report-v3-appendix.md)、`pilot/make_appendix_table.py` |
| 8 | ANEES 口径拍板并回填 | 定死"轨迹级 win 均值、判据 [0.8,1.2]、中位/落带率同表"；给出合成全档回填与 EuRoC 数值；说明与 v2 0.892 的衔接 | §4、`pilot/run_anees_synth.py` |

---

## 7. 局限与适用边界（写稿必须带）

1. **EuRoC 半实测**：仅 MH_01 单序列；位置量测与漂移为合成；初值离线对齐非在线；n=18 共享 3 段真值轨迹，有效独立单元仅 3；3× 剂量跨种子不稳；q_scale=1024 吸收未建模动力学，Q 注入物理偏激进；学习先验为监督式离线回归而非闭环训练。
2. **合成数据**：线性 CV + 2D 位置，非真实传感器动力学；TOST 等价只在 ±3/5/10% 界值意义下成立；7 档均为小样本（n=20）；Holm 校正后 G3 主表 q3x 不显著；EuRoC 剂量曲线在 cluster 校正后为方向一致复现而非显著，定量失效证据以合成 S11 + 命题 3 为主。
3. **命题范围**：仅对线性高斯稳态、块平均 NIS、标量 R 乘子严格成立；ESKF 上属方向性外推 + 经验剂量验证；新息自相关理论上可分离 Q/R，标准块门控未利用。
4. **门控只能是"偏离审计器"**：标定把 c0 吸收到自身名义统计（c0≈1.9≠m=2），门控检测"偏离标定基线"而非"基线本身错"；要它有用，必须先用独立数据把基线 ANEES 拉到 ~1（T8 正则化即此动作）。
5. **网络先验的边界**：本工作结论是"在当前小样本闭环协议下的学习先验无稳态增益"，不是"所有学习式卡尔曼方法无效"；监督式更拟合标签反而闭环更差（T8 rheavy）提示训练目标与闭环不一致是重要变量。

---

## 8. 期刊定位与写作框架

- **定位拍板（2026-12-16）：直接投 4 区**。审读 paper-draft-v2 结论：EuRoC 主动降级为方向性复现后，"真实数据"撑不起 3 区测量学深度主张，C3 归位 Mehra 后属延伸而非新定理；强项是"严谨方法论 + 诚实负结果"，在 4 区是优点。**目标刊：Transactions of the Institute of Measurement and Control（TIMC, SAGE, 4 区）**；备选：IET Signal Processing / SIVP / Asian Journal of Control。按 4 区标准成稿见 [paper-draft-v3.md](computer:///D:/trae-workspace/projects/tk-sci/paper-draft-v3.md)（摘要 244 词 ≤250、SAGE Harvard 引用、Declarations/Data availability、图注 4 幅、投稿 notes）。**不再做新实验**，剩余为作者信息填写、图件制作与模板转换。
- **贡献-证据映射**：
  - C1 可审计门控协议（E0 + burn-in + 公平标定 + 误报可标定 + 适用边界）→ §1、§3.5、§3.8、§5.2 G1；
  - C2 跨家族负结果（TOST 等价 + 瞬态方向相反 + 撤回"越大越差"）→ §3.2–3.4、§5.2 G2；
  - C3 Q/R 不可辨识命题与失效机理（+剂量曲线）→ §2、命题 note、附录 A9/A10、EuRoC G3/G4；
  - C4 EuRoC 半实测案例（真实 IMU、15 维 ESKF、剂量分层、效应量缩水如实写）→ §5、EuroC report。
- **写作红线**：① EuRoC 一律写"半实测（semi-real）/受控合成量测"，不写"实测验证/在线部署"；② 命题限定条件必须出现在命题句里，并写明 Mehra 1970 经典定位；③ 3× 效应写"方向性/跨种子不稳"；EuRoC 剂量写"方向跨 3 窗一致复现（cluster 后不显著）"，定量失效证据用合成 S11 + 命题 3，不拿 trial 级 Holm 0.0034 当最终显著性；④ 摘要不写"±3% 全等价"，也不写"任意训练协议下所有档都等价"（对称核对中 T4-正则档不满足等价且在 Q 漂移族显著变差）；⑤ q_scale=1024 语义与受控注入边界必须前置到摘要/引言；G1 拆成误报达标（通过）与 ANEES（EuRoC 1.38 未落带，列局限），不混写；⑥ v1/v2/v3 数字不混用，只用 v3 表与附录。
- 论文稿：**v3（4 区投稿版，TIMC）**[paper-draft-v3.md](computer:///D:/trae-workspace/projects/tk-sci/paper-draft-v3.md)（v2 留档 [paper-draft-v2.md](computer:///D:/trae-workspace/projects/tk-sci/paper-draft-v2.md)，v1 留档 [paper-draft-v1.md](computer:///D:/trae-workspace/projects/tk-sci/paper-draft-v1.md)；v3 按审读 v2 收尾：摘要压至 244 词、cluster 逐窗数字移出摘要、bootstrap 明确为描述性（3³=27 种重采样，不作置信区间/显著性依据）、文献逐条核对并转 SAGE Harvard、措辞统一 noise-scale-prior tiers、12 词短标题、补 Nomenclature/Declarations/Data availability/Figure captions/4 区投稿 notes）。

---

## 9. 产物与复现

```powershell
# 理论验证（秒级）
python pilot/verify_qr_invariance.py          # -> results/hardening/qr_invariance.json
# T0 三态/因子消融（~2 min）
python pilot/run_t0_ablation.py               # -> results/hardening/t0_ablation.json
# 附录全表（秒级）
python pilot/make_appendix_table.py           # -> audit-exp-report-v3-appendix.md
# ANEES 回填（~10 s）
python pilot/run_anees_synth.py               # -> results/hardening/anees_synth.json
# T8 协议对称稳健性（T1–T4 同协议重训+重标定+评估，~15 min；断点续跑）
python pilot/run_t8_symmetry.py               # -> results/hardening/symmetry_t1t4.json
# EuRoC 剂量曲线重跑（保存逐 trial，~3 min）→ cluster-robust 重分析（秒级）
python pilot/run_euroc_qcurve.py              # -> results/euroc/euroc_qcurve.json（含 rmse_win_per_traj）
python pilot/euroc_cluster_robust.py          # -> results/euroc/euroc_cluster_robust.json、euroc-cluster-robust-v1.md
```

| 产物 | 路径 |
|---|---|
| 本报告 | [audit-exp-report-v3.md](computer:///D:/trae-workspace/projects/tk-sci/audit-exp-report-v3.md) |
| 附录全表 | [audit-exp-report-v3-appendix.md](computer:///D:/trae-workspace/projects/tk-sci/audit-exp-report-v3-appendix.md) |
| 命题 note | [qr-unidentifiability-note-v1.md](computer:///D:/trae-workspace/projects/tk-sci/qr-unidentifiability-note-v1.md) |
| 论文稿（4 区投稿版） | [paper-draft-v3.md](computer:///D:/trae-workspace/projects/tk-sci/paper-draft-v3.md)（v2 留档 [paper-draft-v2.md](computer:///D:/trae-workspace/projects/tk-sci/paper-draft-v2.md)，v1 留档 [paper-draft-v1.md](computer:///D:/trae-workspace/projects/tk-sci/paper-draft-v1.md)） |
| EuRoC cluster 重分析 | [euroc-cluster-robust-v1.md](computer:///D:/trae-workspace/projects/tk-sci/euroc-cluster-robust-v1.md)（脚本 `pilot/euroc_cluster_robust.py`、JSON `results/euroc/euroc_cluster_robust.json`） |
| 合成主结果 | [hardening_results.json](computer:///D:/trae-workspace/projects/tk-sci/results/hardening/hardening_results.json) |
| 命题验证 | [qr_invariance.json](computer:///D:/trae-workspace/projects/tk-sci/results/hardening/qr_invariance.json) |
| T0 消融 | [t0_ablation.json](computer:///D:/trae-workspace/projects/tk-sci/results/hardening/t0_ablation.json) |
| ANEES 回填 | [anees_synth.json](computer:///D:/trae-workspace/projects/tk-sci/results/hardening/anees_synth.json) |
| T8 对称核对 | [symmetry_t1t4.json](computer:///D:/trae-workspace/projects/tk-sci/results/hardening/symmetry_t1t4.json) |
| EuRoC 结果 | [euroc_results.json](computer:///D:/trae-workspace/projects/tk-sci/results/euroc/euroc_results.json)、[euroc_qcurve.json](computer:///D:/trae-workspace/projects/tk-sci/results/euroc/euroc_qcurve.json) |
| 脚本 | `pilot/verify_qr_invariance.py`、`pilot/run_t0_ablation.py`、`pilot/make_appendix_table.py`、`pilot/run_anees_synth.py`、`pilot/run_t8_symmetry.py`、`pilot/run_hardening.py`、`pilot/run_euroc_audit.py`、`pilot/run_euroc_qcurve.py`、`pilot/euroc_cluster_robust.py` |
