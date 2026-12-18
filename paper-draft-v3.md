# Noise-Scale Regression Priors in Kalman Filtering: A Block-Gate Audit and the Q/R Boundary

> Draft v3 — **4-zone submission version**, prepared for the *Transactions of the Institute of Measurement and Control* (TIMC, SAGE; 4-zone). Backups: *IET Signal Processing*, *Signal, Image and Video Processing*, *Asian Journal of Control*. Format follows the TIMC/SAGE author guidelines: unstructured abstract ≤250 words; **Sage Vancouver** numbered citations and reference list; body text ≤6,000 words; ≤10 illustrations; separate "Statements and Declarations" section.
> Revision history: Draft v1 → v2 → v3 (scientific content per reviews v1/v2); post peer-review v1 fixes (four figures, official HIIT English name/address, p_cluster columns, ±5% margin justification, reproducibility bundle); final TIMC compliance pass per `timc-venue-benchmark-v1.md` (Vancouver conversion, body trimmed to ≤6,000 words, main-text tables reduced 8 → 5, two tables moved to Supplementary Material S2, three SAGE declaration subheadings added, references 18 → 25).
> All numbers are taken from `audit-exp-report-v3.md`, `audit-exp-report-v3-appendix.md`, `euroc-audit-report-v1.md`, `euroc-cluster-robust-v1.md` and the underlying JSON files. EuRoC results are **semi-real** (real IMU + synthetic position noise/drifts) and are described as such everywhere.
> **Authors:** Peng Wei¹*, Hao Jiang¹, Jiaqi Li¹, Yunjie Gao¹, Shiqi Huang¹, He Wang¹
> ¹ Harbin Institute of Information Technology (HIIT), No. 9 Xueyuan Road, Limin Development Zone, Harbin 150025, China
> \* Corresponding author: Peng Wei, Harbin Institute of Information Technology (HIIT), No. 9 Xueyuan Road, Limin Development Zone, Harbin 150025, China. Email: weipeng@hrbiit.edu.cn. ORCID: 0009-0007-7094-6466.
> Emails: weipeng@hrbiit.edu.cn; jianghao@hrbiit.edu.cn; lijiaqihxc@163.com; hxcgaoyunjie@163.com; chuyunmu1124@163.com; wh059872@163.com

---

## Abstract

Noise-scale regression priors — neural networks that regress process and measurement noise scalings from innovation histories — are increasingly proposed for Kalman filtering, yet they are usually evaluated against a fixed nominal filter. We ask whether such noise-scale priors add steady-state information beyond a well-calibrated zero-parameter adaptive gate, and where innovation-driven gates fail. An audit protocol combines a split-conformal block gate on normalized innovation statistics, fairness-matched calibration, burn-in, paired three-window TOST equivalence tests, and a drift-aware oracle. On a controlled linear-Gaussian benchmark with seven drift scenarios, six noise-scale-prior tiers across MLP and CNN architectures (427–77,059 parameters) are statistically equivalent to the zero-parameter gate at the ±5% margin in the steady window (equivalence rate 1.00, max relative difference 2.90%), with no ≥5% significant improvement; transient differences have opposite signs (3.82% better on a 5× R step, 5.45% worse on heavy-tailed noise). The gate alone improves steady-state RMSE by 0.44–3.81% over ungated networks. Building on classical non-identifiability results for innovation statistics, we prove for scalar steady-state block gates that block-averaged statistics identify only one combination of Q and R, and that scalar R-only updates move the gain in the wrong direction under Q drift, causing active degradation. Synthetic experiments (S11 +8.8%) and a semi-real 15-state ESKF study on EuRoC MH_01 — real IMU, synthetic position noise, controlled drift injections — confirm the predicted asymmetry; EuRoC dose effects are direction-consistent across all three test windows, but cluster-robust tests are underpowered and EuRoC is reported as a directional replication.

**Keywords:** Kalman filtering; noise-scale priors; adaptive covariance estimation; conformal prediction; equivalence testing; innovation statistics; unidentifiability; error-state Kalman filter; EuRoC.

**Nomenclature**

| Symbol | Definition |
|---|---|
| $x_k, y_k, w_k, v_k$ | state, measurement, process noise, measurement noise |
| $Q_k, R_k$ | process- and measurement-noise covariance |
| $\nu_k, S_k, d_k$ | innovation, innovation covariance, normalized innovation squared (NIS) |
| $T_b, W$ | block mean of NIS, block length (20 measurements) |
| $c_0, \alpha_1, \alpha_2$ | gate centre and mild/severe alarm levels |
| T0 | zero-parameter `gate_only` gate (reference tier) |
| $\text{mean\_rel}$ | paired mean relative RMSE difference to T0 (%) |
| ANEES | average normalized estimation error squared |
| $q_t, r_t, q_f, r_f$ | true and filter-assumed scalar process/measurement noise variances |

---

## 1. Introduction

Modelling process and measurement noise covariance ($Q, R$) is the main tuning burden of Kalman filtering [1–4]. Classical adaptive filters estimate covariances from innovation statistics [5–7], while a recent line of work replaces hand-designed adaptation with neural networks that map innovation histories to time-varying noise models, e.g., KalmanNet [8], change-aware learned filters [9] and low-resolution-sensor hybrids [10]. **Scope of this paper.** We study one widely used class of learned components: *innovation-to-noise-scale regression priors* — networks that output scalar or per-axis $\log q$/$\log r$ multipliers fed to an otherwise conventional Kalman filter. We do not test gain-learning or fully learned filters, and our claims are limited to noise-scale regression priors (Section 8). Claims of improvement for this class are usually supported by average RMSE against a fixed nominal filter, which leaves open three questions:

- **RQ1 (Calibration).** Can an innovation-driven gate be made auditable — with false-alarm behaviour calibrated on held-out nominal data — and how does this relate to covariance consistency (ANEES)?
- **RQ2 (Information).** Do noise-scale regression priors add *steady-state* information beyond a zero-parameter, calibrated gate of the same family under a fair protocol?
- **RQ3 (Boundary).** Where can an innovation-only, R-only gate fail, and is the failure provable rather than a tuning artefact?

The protocol deliberately favours the learned prior: the zero-parameter gate receives the same calibration freedom (initial scale and thresholds), assessment uses paired equivalence tests, three post-change windows are reported, a drift-aware oracle bounds any possible gain, and transient differences are reported even when they contradict the steady-state summary.

**Contributions.**

- **C1 — An auditable gate protocol.** A split-conformal block gate on block-averaged normalized innovation statistics (NIS) with fairness-matched calibration of the zero-parameter reference (`gate_only`), burn-in, and an explicit covariance-calibration criterion (ANEES mean ∈ [0.8, 1.2]). Nominal fallback fractions are 0.061 (T0) and [0.033, 0.089] (all six learned tiers) on synthetic data, and 0.033 (T0) and 0.052–0.065 (T1–T4; T8 0.100 borderline) on EuRoC. Covariance calibration is a separate statement: synthetic ANEES moves from 1.511 to 0.93–1.04 (in band), whereas EuRoC ANEES moves from 2.51 to 1.38 (T0) and 1.23–1.35 (tiers), i.e., strongly improved but still above the band — reported as a limitation.
- **C2 — A cross-tier null result.** Six noise-scale-prior tiers across MLP and 1D-CNN architectures (427–77,059 parameters) are statistically equivalent to the zero-parameter gate in the steady window on all seven drift scenarios at a ±5% margin (equivalence rate 1.00; max |rel| ≤ 2.90%), with no ≥5% significant improvement. Transient differences are real but opposite-signed: −3.82% on a 5× R step vs. +5.45% on heavy-tailed noise. Regularizing the largest network removes a previously observed artificial degradation; the "larger is worse" claim is withdrawn. A protocol-symmetry check (T1–T4 retrained under the T8 protocol) leaves T1–T3 equivalent (win eq@5 = 1.00) while regularized T4 degrades in the Q-drift scenarios (S11 +8.66%, p_holm < 0.001; S10 +5.18%, p_holm 0.022); equivalence is a property of the main protocol, not of all training protocols. The gate alone improves steady-state RMSE by 0.44–3.81% over ungated networks.
- **C3 — Unidentifiability and the failure boundary of innovation-only R-type gates.** The non-identifiability of Q and R from innovation statistics is classical [5,7]; our contribution is its explicit specialization to the block-mean-NIS conformal gate with a scalar R multiplier. We prove that (i) common scaling of the filter-assumed parameters $(Q,R,P_0)$ leaves the gain and innovations unchanged; (ii) in scalar steady state, block-averaged NIS depends on $(q_t,r_t)$ only through the linear combination $q_t+2Kr_t$, so pure Q drift is indistinguishable at the gate from a suitably scaled pure R drift; (iii) the optimal gain increases with $q_t$ and decreases with $r_t$, so an R-inflating gate moves the gain in the wrong direction under Q drift and strictly degrades performance relative to no action (active degradation); (iv) under true-model common scaling the optimal gain is unchanged yet NIS rises and the gate misfires. Synthetic experiments (S11 +8.8% active; S10 +2.4% passive) and EuRoC dose curves (Q family +0.72 → +6.67%; R family −0.23 → −12.15%, trial-level; cluster-robust direction consistent but below 0.05 after correction) confirm the asymmetry (Q-drift oracle headroom ≤2.4%).
- **C4 — A semi-real ESKF case study.** A 15-state error-state Kalman filter on real EuRoC MH_01 IMU data with synthetic position measurements and controlled drift injections (all initial states from ground truth/offline fitting; nominal process noise scaled by a shared calibrated factor `q_scale=1024`; semi-real, not online deployment) reproduces the three conclusions: false-alarm calibration passes, noise-scale priors give no steady-state gain, and the Q/R failure asymmetry is monotone in dose. Cluster-robust inference over the three ground-truth windows is reported alongside trial-level tests; the direction is consistent across windows but cluster-level significance is weaker.

---

## 2. Related Work

**Adaptive Kalman filtering.** Innovation-based covariance matching and correlation tests date to [5–7], and adaptive covariance estimation remains a standard part of navigation practice [11,12]. NIS-based chi-square consistency tests are standard in tracking [3]. Our block gate is a distribution-free, finite-sample variant: thresholds are order statistics of held-out block statistics (split-conformal style [13–15]), calibrated separately for mild/severe alarms and for inflation/shrinkage directions.

**Learned filtering and learned noise priors.** KalmanNet [8] and follow-up neural-aided filters learn gain corrections or noise scaling from data. The question "does a learned component add information over a strong adaptive baseline?" is standard in machine-learning benchmarking but rarely answered with equivalence tests and oracles; this paper asks that question rather than proposing a new architecture.

**Equivalence testing.** TOST [16] tests whether the paired difference lies within a pre-specified margin; unlike a non-significant Wilcoxon test, it distinguishes "equivalent" from "underpowered". We report analytic and bootstrap 90% CIs, two one-sided p-values at 3%, 5% and 10% margins, and an a priori power argument for the ±5% margin.

**Recent neighbours (2025–2026), verified against arXiv abstract pages.** A conformal line calibrates the *confidence regions* of Kalman-type filters with finite-sample coverage [17]; our gate instead calibrates a *decision rule on the innovation stream* with nominal false-alarm control and no distribution-free coverage guarantee under drift. Conformal test martingales have been used for change-point detection [18]; our block thresholds are fixed order-statistic bounds, not martingales. Anytime-valid conformal gating can fire persistently on non-exchangeable forecast streams, and a self-monitored Kalman adapter can amplify the transient it guards against [19,20]; these results delimit C1, and our failure analysis (C3) likewise shows that a gate's response can degrade the error it reacts to. A recent analysis [21] shows that validation gating *selects* innovations and contracts their statistics — a filter-level setting different from our post-hoc audit gate. CASA-KalmanNet [9] adds neural change-point detection to adaptive AI-aided Kalman filters; we study the complement — whether a zero-parameter gate already captures the scale information a regressor can provide. Learned hybrids have been combined with Kalman filters for edge-device point tracking [22] and 1-bit sensing [10]. We claim no novelty in gating, conformal prediction or neural Kalman filtering; the contribution is the audit protocol, the null result for noise-scale regression priors, and the provable Q/R failure boundary.

**Real-IMU benchmarks.** EuRoC [23] provides synchronized IMU and Leica ground truth for MAVs; we use it in a *semi-real* fashion (real inertial signals, synthetic position channel and drifts) to test whether the synthetic findings survive realistic dynamics and a 15-state ESKF [24].

---

## 3. Audit Protocol (E0)

Figure 1 summarizes the protocol; we specify the filter and gate (§3.1), scenarios and tiers (§3.2), metrics and statistics (§3.3), and covariance calibration (§3.4).

![Audit protocol E0](paper-v3-figures/fig1_protocol.png)

### 3.1 Filter and gate

We consider a linear Gaussian model $x_{k+1}=Fx_k+w_k$, $w_k\sim\mathcal N(0,Q_k)$, $y_k=Hx_k+v_k$, $v_k\sim\mathcal N(0,R_k)$, and a Kalman filter with predicted covariance $P_{\text{pred},k}$, innovation $\nu_k=y_k-H\hat x_{k|k-1}$, innovation covariance $S_k=HP_{\text{pred},k}H^\top+R_k$, and NIS $d_k=\nu_k^\top S_k^{-1}\nu_k$.

A block gate accumulates $d_k$ over non-overlapping blocks of length $W$ ($W=20$ measurements) and computes $T_b=W^{-1}\sum_{k\in b}d_k$. Calibration uses split halves of nominal calibration trajectories: the centre $c_0$ (median of half A) and one-sided order-statistic thresholds for inflation ($T_b-c_0$) and shrinkage ($c_0-T_b$) at per-side levels $\alpha_1/2=0.05$ and $\alpha_2/2=0.01$ are taken from half B. A two-step persistence/recovery state machine (`k_persist=2`, `h_recover=2`) maps deviations to actions `ok`, `correct` (damped multiplicative update, exponent $\eta=0.5$) and `fallback`. The first (burn-in) block only warms the buffer and is excluded from calibration and decisions. When a network provides a nominal scale, the gate acts as a multiplier on $R$; the zero-parameter tier (`gate_only`) uses the gate scale $s$ itself as the prior, starts from $s_{\text{init}}$, and returns to $s_{\text{init}}$ in the `ok` state.

**Fair calibration of the zero-parameter reference.** $s_{\text{init}}$ is selected by a one-dimensional search over $\{1.0,1.25,\dots,2.5\}$ so that the monitor-only median block NIS matches the measurement dimension $m$; with $s_{\text{init}}$ fixed, $c_0$ (median of half A) and thresholds (half B) are computed, and thresholds are recomputed for three passes with the gate active while keeping $c_0$ fixed.

### 3.2 Scenarios and tiers

**Synthetic benchmark.** A 4-state constant-velocity model with 2D position measurements: $\sigma_a=0.1$, $R_{\text{true}}=4I$, nominal prior deliberately biased at $R_0=0.5R_{\text{true}}$ (nominal median NIS ≈ 3 before calibration). Seven drift scenarios (20 test trajectories × 200 steps each, drift onset $t_0=60$ aligned to block boundaries): S1 (R ×3), S9 (R ×5), S4 (heavy-tailed, $t_3$ unit variance), S10 (Q ×3 + R ×3), S11 (Q ×3), H1/H2 (per-axis R factors (4,1) and (1,4)), plus a nominal scenario. Each drift scenario is paired with a **drift-aware oracle** that uses the true $\log q$ and per-axis $\log r$ in the same simulator — a sensitivity control for how much any prior choice could gain.

**Tiers.** T0 is the zero-parameter gate. T1–T4 are MLPs with hidden widths 8/16/32/64 (427/979/2,467/6,979 parameters), T5 is a 1D-CNN (2,179), T8 is an MLP with width 256 (77,059). T1–T5 are trained for 120 epochs with the closed-loop negative log-likelihood objective (Adam, lr $10^{-3}$, no weight decay, final epoch); T8 is trained with weight decay $2\times10^{-2}$ and validation-based best-checkpoint selection (best at epoch 30). Section 6.2 retrains T1–T4 under the T8 protocol.

### 3.3 Metrics, windows, and statistics

Reported windows: `trans` $[60,100)$, `drift` $[60,200)$, `win` $[100,120)$ and `full` $[20,200)$, all in RMSE. The primary decision window is `win`, the second block after action onset $t=80$: it aligns the detection-delay assumption across methods and, as the oracle analysis shows (oracle headroom 9.6–17.1% on repairable scenarios, comparable to `trans`), it is sensitive to prior correctness. We also report `peak` $=\max_{k\ge60}\|e_k\|$ and `recov`; recovery time is undefined for persistent drifts except on the heavy-tailed scenario and is not used for conclusions.

For every tier–scenario–window cell we report the paired relative difference $\text{mean\_rel}=\text{mean}_i((r_{\text{tier},i}-r_{\text{T0},i})/r_{\text{T0},i})$ (positive = worse), t-based and bootstrap 90% CIs, two one-sided TOST p-values at margins 3%, 5%, 10% (equivalence when $\max(p_1,p_2)<0.05$), a Wilcoxon p-value, and a Holm adjustment across the seven scenarios. With $n=20$ and within-scenario standard deviation of relative differences ≈2–5%, the minimum detectable effect at 80% power is ≈0.63·sd ≈ 1.3–3.2%, so equivalence is not an artefact of low power. The ±5% margin is both the engineering "worth acting on" threshold and the equivalence bound. In estimation and navigation practice, a 5% relative steady-state RMSE change is approximately the scale at which replacing or retraining a filter component is justified: changes ≲3% are comparable to variations from tuning, horizon and scenario mix, whereas operational gains of 10–15% usually require additional sensing or structural model changes. Using the same 5% keeps acceptance and negation criteria symmetric.

### 3.4 Covariance calibration (ANEES)

$\text{ANEES}_k=e_k^\top P_k^{-1}e_k/N_x$. Our fixed definition: first average over the steady window $[100,120)$ within each trajectory, then average over trajectories; report the trajectory median and the band rate (fraction of trajectories whose window mean lies in $[0.8,1.2]$) alongside. The primary criterion is the trajectory-level mean in $[0.8,1.2]$ (±10%). We do not use a hard ≥80% band-rate criterion because for $\chi^2_m$-like sample ANEES even a perfectly consistent filter yields a low band rate (0.22–0.40 across our nominal synthetic methods) under $n=20$ and a 20-sample window; the band rate is descriptive.

## 4. Theory: What Innovation-Only, R-Only Gates Can and Cannot Identify

The fact that innovation statistics alone cannot separately identify process and measurement noise is a classical limitation [5,7]. Our contribution is its explicit specialization to the block-mean-NIS split-conformal gate with a scalar $R$ multiplier: we derive the observational equivalence (Proposition 2), prove the wrong-direction/active-degradation consequence (Proposition 3), and quantify the boundary with dose–response experiments. The propositions are restricted to linear-Gaussian models, steady state where noted, block-mean NIS observations, and scalar multipliers on $R$; proofs and numerical validation are in Supplementary Material S1 (see also Figure 4).

**Proposition 1 (filter-parameter common-scale invariance).** Under a common scaling of the *filter's assumed* parameters $(Q,R,P_0)\to(\alpha Q,\alpha R,\alpha P_0)$, $\alpha>0$, with fixed measurements, for all $k$: $P_{\text{pred},k}\to\alpha P_{\text{pred},k}$, $S_k\to\alpha S_k$, $K_k$ and $\nu_k$ are invariant, and $d_k\to d_k/\alpha$. *Proof:* induction on the Kalman recursion; $\alpha$ cancels in $K=P_{\text{pred}}H^\top S^{-1}$ and in the Joseph update. ∎

Hence the estimator depends on $(Q,R)$ only through their ratio, whereas NIS normalizes by the filter's own $S$ and therefore confounds common scale with imbalance: an elevated NIS does not imply $Q/R$ imbalance. Numerical check on the CV model with $\alpha\in\{0.25,0.5,2,4,16\}$ gives $\max|\Delta K|=0$, $\max|\Delta\nu|=0$ and relative error $|\alpha d-d_0|/d_0=0$ to machine precision.

**Proposition 2 (non-identifiability of Q vs R drift from block-mean NIS, scalar steady state).** Consider $x_{k+1}=x_k+w_k$, $y_k=x_k+v_k$ with true $(q_t,r_t)$ and a filter running at fixed steady-state gain $K$ calibrated to nominal $(q_f,r_f)$. The stationary innovation variance is
$$v=\mathbb E[\nu_k^2]=P_{\text{true,pred}}+r_t=\frac{q_t+2K\,r_t}{K(2-K)},$$
so $\mathbb E[T_b]=v/S_f$ depends on $(q_t,r_t)$ only through the linear combination $L=q_t+2Kr_t$. For any $s>1$, the pure Q drift $(s q_f, r_f)$ and the pure R drift $(q_f,\, r_f+(s-1)q_f/(2K))$ produce the same $\mathbb E[T_b]$. *Proof:* with fixed gain, $P_{\text{true,pred}}=(1-K)^2P_{\text{true,pred}}+K^2r_t+q_t$, which yields $P_{\text{true,pred}}=(K^2r_t+q_t)/(K(2-K))$; adding $r_t$ gives the expression, and equating $L$ yields the equivalent R drift. ∎

Numerical values with $q_f=r_f=1$, $K=0.618$: Q ×3 (E[T]=1.894) equals R ×2.618; Q ×10 (5.025) equals R ×8.281; analytic and Monte Carlo values agree (e.g., 5.025 vs. 5.024). *Remark:* the temporal autocorrelation of innovations contains additional information that can separate $(q_t,r_t)$ (exploited, e.g., by autocovariance least-squares methods [25]); standard block-NIS gates do not test it. The non-identifiability statement is therefore about the gate's observation, not about the data being information-theoretically empty.

**Proposition 3 (wrong direction and active degradation).** The optimal steady-state gain $K^*(q_t,r_t)=P^*/(P^*+r_t)$, $P^*=\tfrac12(q_t+\sqrt{q_t^2+4q_t r_t})$, is strictly increasing in $q_t$ and decreasing in $r_t$. Consequently: (i) under Q drift the optimal direction is $K\uparrow$, whereas a gate that inflates $R$ when NIS rises yields $K\downarrow$; since $r_f=r_t$ in the pure Q-drift case and any $c>1$ moves away from the optimum, RMSE increases strictly with $c$ (e.g., $q_t=10q_f$: RMSE 1.468 at $c=1$, 1.915 at $c=2$, 2.481 at $c=4$); (ii) the observationally equivalent pure R drift requires the opposite direction ($K^*=0.292<K_f=0.618$), so the gate executes the right rule under the wrong interpretation; (iii) under *true-model* common scaling $(q_t,r_t)=(10q_f,10r_f)$ with a nominal filter the optimal gain is unchanged ($c=1$ is optimal: RMSE 2.486 vs. 2.582 at $c=2$), yet NIS is elevated tenfold (opposite to the $1/\alpha$ direction of Proposition 1) and the gate still fires; (iv) under R drift, inflating $R$ is the correct direction ($q_f,r=3r_f$: RMSE 1.230 → 1.155 → 1.148 for $c=1,2,4$). ∎

**Corollary (failure boundary).** An innovation-only, R-only scalar gate has an applicability region (R-type mismatch), a failure region with *active degradation* (Q-type mismatch), and a blind spot for common scaling. The failure is structural and cannot be repaired by a better prior inside the same gate: the action itself has the wrong sign for the observed statistics under Q drift.

![Q/R unidentifiability and failure direction](paper-v3-figures/fig4_theory.png)

---

## 5. Experimental Setup

### 5.1 Synthetic benchmark

Described in Section 3.2. Training set: 48 trajectories (12 nominal + 36 random drift/per-axis/Q-scaled). Calibration: 20 nominal trajectories of 1,000 steps. Test: 20 trajectories of 200 steps per scenario with scenario-specific seeds. All tiers share the same training set, seeds and evaluation code.

### 5.2 EuRoC semi-real ESKF

**Data.** We use `MH_01_easy` from the EuRoC MAV dataset [23]: `/imu0` at 200 Hz (36,820 samples, 184.10 s) and `/leica/position` ground-truth positions at ≈19.6 Hz (3,099 samples). Measured white-noise standard deviations (second-difference MAD) are ≈0.025–0.030 m/s² for accelerometer and ≈1.7–2.1×10⁻³ rad/s for gyroscope; the fitted gyro bias is large ([−0.006, 0.021, 0.080] rad/s) and fitted gravity is tilted by 2.79° from −z. These facts are modelled (accelerometer/gyro biases are ESKF states; gravity direction fitted).

**Semi-real boundary (explicit disclosure).** *Real:* all IMU gyroscope and accelerometer samples; the Leica reference trajectory. *Synthetic:* position measurements = reference positions + Gaussian noise ($\sigma=0.05$ m at 20 Hz); all drift injections (R step 3×/5×, heavy-tailed $t_3$, per-axis (4,1,1), Q injection 3×, Q+R); trial initial conditions (position/velocity from reference interpolation, attitude from a velocity-increment fit per window, gyro bias from a global fit, accelerometer bias zero), given as common known information to all methods (not online initialization); the 30-s window partitioning. Q injections use the post-calibration nominal process-noise equivalent sample noise ($\sigma_{\text{ref}}\approx0.64$ m/s² per sample). Results are therefore described as *semi-real* throughout and we do not claim online or fully real validation.

**Filter and protocols.** A 15-state ESKF $[\delta p,\delta v,\delta\theta,\delta b_g,\delta b_a]$ with quaternion nominal state, Euler discretization, position measurement $H=[I_3\ 0\dots]$, Joseph covariance update and error reset. Process noise multiplies standard EuRoC/VINS densities by a shared calibrated scale `q_scale=1024`, chosen so the monitor-only median block NIS matches $m=3$; the large factor absorbs unmodelled dynamics/alignment residual and is necessary preprocessing. **Semantics of `q_scale=1024` and of Q injections:** the nominal $Q$ used by every method is ≈1000× the nominal EuRoC/VINS density, and all Q-drift injections are defined *relative to this calibrated nominal Q* (equivalent per-sample noise $\sigma_{\text{ref}}\approx0.64$ m/s²; 10× injects ≈1.8 m/s² per sample, ≈18% g, far above flight noise). EuRoC therefore shows that the failure asymmetry occurs for controlled Q/R perturbations on real inertial trajectories — it does **not** establish that such Q drifts occur in nominal flight. Because this calibration is applied identically to every method (same `q_scale`, windows and initial states), its magnitude reflects unmodelled ESKF dynamics and alignment residuals rather than any method-specific advantage and leaves relative comparisons unchanged. Nominal measurement covariance is $R_0=0.5\sigma^2$. The block gate uses $m=3$, $W=20$ measurements (1-s blocks), $\alpha_1=0.10$, $\alpha_2=0.02$, $k_{\text{persist}}=2$, $h_{\text{recover}}=2$, $\eta=0.5$, burn-in 1 with burn-in blocks also removed from calibration statistics; zero-parameter calibration selects $s_{\text{init}}=2.0$, $c_0=3.104$, thresholds [1.156, 1.561, 0.953, 1.409].

**Split, trials, and clustering.** MH_01 is split into six non-overlapping 30-s windows: W0–W2 (0–90 s) for calibration/training (3 windows × 6 noise seeds = 18 trajectories) and W3–W5 (90–180 s) for test (3 × 6 = 18 per scenario); drift onset is at $t=15$ s. Metric windows are trans [15,17) s, drift [15,30) s, win [17,18) s, full [1,30) s; ANEES uses the position block of $P$ divided by 3. Within a window the six noise seeds share one ground-truth trajectory, so the 18 test trials contain only **three effective independent units (clusters)**; trial-level paired tests ($n=18$) treat seeds as independent and are optimistic. We report trial-level tests as the pre-specified primary summary but supplement every key EuRoC endpoint with a cluster-robust analysis over the three windows (per-window effects, cluster $t$ intervals with df=2, descriptive cluster bootstrap with only 3³=27 resamples, and exact sign-flip permutation with minimum p=0.25; Section 6.4).

**Learned prior and deviation from the synthetic protocol.** The EuRoC learned prior is an MLP (`MLPPriorDim`, $L=20$, $m=3$) outputting $\log q$ and per-axis $\log r$ from whitened innovation history, trained by supervised offline regression on 48 calibration-window trials (27,840 samples; labels = injected true log scales relative to $R_0$), AdamW, 120 epochs. This differs from synthetic closed-loop NLL training (a limitation); T1/T3/T4/T8 keep their hidden sizes (8/32/64/256).

**Oracle and dose–response supplement.** Scenario oracles use true $\log q$/per-axis $\log r$ (nom: $(0,\log2)$; rS×: $(0,\log(2S))$; qS×: $(\log S,\log2)$; qr: $(\log3,\log6)$; rheavy: $t_3$; hstep: $(0,[\log8,\log2,\log2])$). Because the main-table 3× Q effect was seed-dependent, a separate dose–response experiment (new noise seeds, same calibration and models) covers R 2/3/5/8× and Q 2/3/5/10×, with Holm correction within each four-point family.

---

## 6. Results

### 6.1 RQ1: The gate is auditable on both synthetic and semi-real data

**Synthetic nominal (`nom200`).** After fair calibration the zero-parameter tier has mild 0.094, severe 0.017 and fallback fraction 0.061; all learned tiers lie in [0.033, 0.089] (T1 0.044, T2 0.089, T3 0.078, T4 0.078, T5 0.089, T8 0.033), close to the nominal targets 0.10/0.02 (Supplementary Material S2, Table A11). Fallback is therefore calibratable at or below 0.10 for all tiers.

**Covariance calibration (synthetic nominal).** Using the fixed ANEES definition (§3.4), the win-window trajectory-level mean falls from 1.511 (kf_bias; median 1.355, band rate 0.30) to 1.023 (T0; median 0.964, band rate 0.40) and 0.93–1.04 across tiers (T1 1.036, T2 0.976, T3 0.956, T4 0.981, T5 0.934, T8 0.928; medians 0.894–0.934; band rates 0.25–0.40), with full-window means 0.90–1.01 for gated methods — learned tiers are indistinguishable from T0. An unregularized T8 variant had nominal ANEES 1.676; after weight decay and best-checkpoint selection it returns near 1 (0.928), and the earlier "larger networks are worse" claim is withdrawn.

**EuRoC nominal (semi-real): two separate statements.** (i) *False-alarm calibration passes:* T0 mild 0.079, severe 0.013, fallback 0.033; T1/T3/T4 fallback 0.065/0.052/0.063; T8 0.100 (borderline). (ii) *Covariance consistency is only partially restored:* ANEES falls from 2.51 (kf_bias, over-confident) to 1.38 (T0) and 1.23–1.35 (learned tiers), all above the [0.8, 1.2] band. T0 improves substantially but does **not** fall in band; the residual reflects unmodelled ESKF error under `q_scale=1024` and is listed as a limitation. G1 is thus split: false-alarm calibration passes, whereas ANEES approaches but does not reach the band on EuRoC (synthetic ANEES passes, 1.511 → 0.93–1.04).

### 6.2 RQ2: Noise-scale regression priors add no steady-state information over the zero-parameter gate

Figure 2 summarizes the steady-window results and the gate-vs-nogate benefit.

![Audit results](paper-v3-figures/fig2_audit.png)

**Synthetic main result (T0 vs. tiers, window-wise aggregation over seven drift scenarios).**

| Tier | Window | mean_rel | max\|rel\| | eq@5% | eq@3% |
|---|---|---|---|---|---|
| T1 | trans / drift / win | +1.28 / +1.26 / +0.16% | 2.87 / 2.90 / 1.57% | 0.86 / 0.86 / 1.00 | 0.29 / 0.57 / 0.71 |
| T2 | trans / drift / win | +0.37 / +0.27 / −0.07% | 3.51 / 3.15 / 1.27% | 0.86 / 1.00 / 1.00 | 0.71 / 0.43 / 0.86 |
| T3 | trans / drift / win | +0.15 / +0.27 / −0.02% | 4.23 / 2.62 / 1.06% | 0.71 / 1.00 / 1.00 | 0.57 / 0.57 / 1.00 |
| T4 | trans / drift / win | +0.85 / +0.62 / −0.11% | 5.45 / 3.44 / 1.47% | 0.71 / 0.71 / 1.00 | 0.14 / 0.57 / 1.00 |
| T5 | trans / drift / win | −0.96 / −0.46 / −0.03% | 4.28 / 3.49 / 0.88% | 0.86 / 1.00 / 1.00 | 0.86 / 0.86 / 1.00 |
| T8 | trans / drift / win | +0.08 / +0.33 / +0.63% | 5.59 / 3.22 / 2.90% | 0.71 / 0.86 / 1.00 | 0.43 / 0.57 / 0.57 |

In the steady window (`win`), all six tiers are 100% equivalent at ±5%, with max |rel| ≤ 2.90%; at ±3%, the medium MLP tiers T3–T5 remain 100% equivalent while T1 (0.71), T2 (0.86) and T8 (0.57) are not fully equivalent. We do not claim "±3% equivalence for all tiers".

**Transient differences are real and opposite-signed.** For T4 vs. T0 (representative tier), the `trans` window shows S9 (R ×5) at −3.82% [−6.52, −1.12] (learned prior better) and S4 (heavy tail) at +5.45% [+1.22, +9.67] (learned prior worse); S9 `drift` is −2.56% [−4.26, −0.85], S4 `drift` +3.20% [+1.25, +5.15]. The steady window is within ±1.5% everywhere and none significant. **No ≥5% significant improvement exists anywhere; S4 degrades by 5.45% and S9 improves by 3.82%, both in the transient window.**

**Gate versus no gate.** The gate improves win-window RMSE over the same network without a gate (`tier_nogate`) by −3.81% (T1), −1.69% (T2), −1.70% (T3), −1.98% (T4), −0.44% (T5), −1.52% (T8) averaged over scenarios (per-scenario table in Supplementary Material S2, Table A9). The gate itself is beneficial (C1) while the learned prior adds nothing over the gate (C2).

**Protocol symmetry check (T8 vs. T1–T4).** Retraining T1–T4 under the T8 protocol (weight decay $2\times10^{-2}$, validation best-checkpoint every 10 epochs; best epochs 120, 120, 50, 30) with the same recalibration gives, in the win window: T1 mean_rel +0.60%, max|rel| 2.47%, eq@5 1.00; T2 −0.07%, 1.27%, 1.00; T3 +0.60%, 1.73%, 1.00; T4 +1.67%, 8.66%, **eq@5 0.43**. Regularized T4 shows no improvement and is significantly worse in the failure region (win: S11 +8.66% [+5.60,+11.72], p_holm < 0.001; S10 +5.18% [+2.34,+8.02], p_holm 0.022; S4 +3.86% [+0.65,+7.07], p_holm 0.068), with no significant win-window gain anywhere (best win values: S1 −1.50%, S9 −1.42%, n.s.). Thus the negative result is robust across both protocols (no learned tier achieves a steady-state improvement in either); equivalence at ±5% is a property of the main protocol's tiers (T1–T5 and regularized T8), not a universal statement; and the degradation of regularized T4 again concentrates in Q-drift scenarios, consistent with C3. Main tables keep the original protocol; the symmetry check is a robustness result (reproducibility bundle).

**Peak errors** (Supplementary Material S2, Table A2) are consistent: on `nom200` peak error is 3.237–3.398 across methods, and on S11 the gate worsens it from 3.906 (kf_bias) to 4.285 (T0) and 4.275–4.331 (tiers).

### 6.3 RQ3: Q/R unidentifiability creates a two-sided failure boundary

**Synthetic evidence (win RMSE).**

| Scenario | kf_bias | T0 gate_only | Gate vs. no action | drift-aware oracle | Oracle headroom (win / trans) | Regime |
|---|---|---|---|---|---|---|
| S11 (Q ×3) | 1.694 | 1.843 | **+8.8%** (degrades) | 1.679 | 0.9% / 1.4% | failure |
| S10 (Q+R ×3) | 2.581 | 2.642 | **+2.4%** (degrades) | 2.511 | 2.7% / 2.8% | failure |
| S1 (R ×3) | 2.501 | 2.210 | **−11.6%** (improves) | 2.201 | 12.0% / 10.2% | applicability |
| S9 (R ×5) | 3.404 | 2.859 | **−16.0%** (improves) | 2.823 | 17.1% / 18.9% | applicability |
| S4 (heavy tail) | 1.403 | 1.397 | −0.4% | 1.393 | 0.7% / 2.7% | no signal (variance unchanged) |
| H1 / H2 (per-axis) | 2.295 / 2.194 | 2.005 / 2.070 | −12.6% / −5.7% | 1.988 / 1.983 | 13.4/11.0%; 9.6/13.1% | scalar gate near oracle |

The key asymmetry is that under Q drift the *correct* Q (oracle) has only ~1% headroom while the *wrong* R correction costs 8.8%. **Active degradation** (S11, pure Q drift): the gate's update direction is opposite to the optimal gain direction, so RMSE strictly worsens relative to no action; **passive degradation** (S10, Q+R): part of the drift is R-like so the gate's local action helps that component, but the Q component is misattributed to R and the net effect worsens. Learned tiers do not change the failure (S11 win RMSE: T1 1.857, T2 1.844, T3 1.845, T4 1.825, T5 1.859, T8 1.819 vs. T0 1.843), and gate-vs-nogate on S11 is positive (+0.9% to +2.3%) for every tier: the mechanism is the gate's observation/action structure, not prior quality.

**EuRoC semi-real dose–response (win RMSE, new seeds).** R-drift family (true R variance ×S, Q fixed) and Q-drift family (true Q variance ×S, R fixed):

| Family | S | kf_bias | T0 | T4 | Oracle | T0−kf [CI90] | p_holm(4)† | p_cluster (df=2) | Oracle headroom |
|---|---|---|---|---|---|---|---|---|---|
| R | 2 | 0.0572 | 0.0572 | 0.0570 | 0.0571 | −0.23% [−3.25,+2.80] | 1.000 | 0.898 | 0.15% |
| R | 3 | 0.0691 | 0.0661 | 0.0658 | 0.0646 | −4.35% [−8.49,−0.21] | 0.424 | 0.358 | 6.52% |
| R | 5 | 0.0887 | 0.0802 | 0.0799 | 0.0787 | **−9.48% [−14.56,−4.39]** | 0.012 | 0.042 | 11.34% |
| R | 8 | 0.1159 | 0.1012 | 0.1010 | 0.0974 | **−12.15% [−17.72,−6.57]** | 0.0077 | 0.032 | 15.93% |
| Q | 2 | 0.0443 | 0.0447 | 0.0443 | 0.0442 | +0.72% [−1.54,+2.98] | 1.000 | 0.807 | 0.17% |
| Q | 3 | 0.0449 | 0.0449 | 0.0451 | 0.0453 | −0.10% [−2.15,+1.96] | 1.000 | 0.970 | −0.86% |
| Q | 5 | 0.0460 | 0.0472 | 0.0476 | 0.0461 | +2.41% [−0.19,+5.00] | 0.425 | 0.101 | −0.07% |
| Q | 10 | 0.0466 | 0.0501 | 0.0500 | 0.0455 | **+6.67% [+3.62,+9.72]** | 0.0034 | 0.169 | 2.39% |

† Trial-level values ($n=18$, seeds treated as independent) are optimistic because the 18 trials share three ground-truth windows. `p_cluster (df=2)` is the cluster-robust t-test over the three windows; within-family Holm-adjusted cluster values are R: 0.898, 0.717, 0.127, 0.127 and Q: 1.000, 1.000, 0.405, 0.506 for doses 2/3/5/8 and 2/3/5/10, respectively. The cluster-robust values, not the trial-level column, are the inferential reference.

The R family improves monotonically with dose, approaching the oracle (headroom 0.15% → 15.93%); the Q family degrades monotonically while the oracle headroom remains ≤2.4%. T4_gate and T0 differ by ≤±0.75% on both curves. The main-table 3× Q effect (T0−kf = +2.36% [+0.43,+4.30], n=18, Wilcoxon 0.0304, Holm 0.182) was seed-sensitive (new-seed qcurve at 3× gives −0.10%), so 3× is directional only.

**Cluster-robust view of the dose curves (3 ground-truth windows).** Directions are consistent: R 5× per-window −9.03/−13.17/−6.23% (3/3 negative; cluster CI90 [−15.36,−3.59]%, p=0.042, Holm 0.127) and R 8× −14.70/−14.01/−7.73% (3/3; p=0.032, Holm 0.127); Q 5× +1.44/+4.06/+1.72% (3/3 positive; p=0.101, Holm 0.405) and Q 10× +1.12/+6.85/+12.05% (3/3 positive; cluster CI90 [−2.54,+15.88]%, p=0.169, Holm 0.506). With three clusters the exact sign-flip floor is p=0.25 and the 3³=27-resample bootstrap is descriptive only. The trial-level 10× result (+6.67%, Holm 0.0034) therefore overstates the evidence: cluster-robustly, the EuRoC Q-dose curve is a **consistent-direction replication that does not reach 0.05**, and the quantitative failure evidence rests on synthetic S11 (+8.8% with 20 independent trajectories) and Proposition 3 rather than on EuRoC significance. The same qualification applies to the R family and main-table endpoints.

**Interpretation.** Both the synthetic S11 (+8.8%) and the EuRoC Q family (+0.72% → +6.67%) match theory: the gate observes elevated NIS, cannot tell Q from R, inflates R, and lowers the gain when the optimal gain should rise. The R family and synthetic S1/S9 are the applicability region where the same rule is directionally correct. Figure 3 follows this conservative inference (df=2 cluster t interval and 3-cluster sign-flip p; no bootstrap-based significance; no per-window cluster numbers in the Abstract).

![EuRoC semi-real dose-response](paper-v3-figures/fig3_euroc_dose.png)

### 6.4 RQ2/RQ3 on EuRoC semi-real ESKF

Main win-window RMSE table (mean of 18 trials, in metres; gate variants and ungated counterparts):

| Scenario | kf_bias | T0 | T1 | T1n | T3 | T3n | T4 | T4n | T8 | T8n | Oracle |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nom | 0.0468 | **0.0461** | 0.0460 | 0.0461 | 0.0463 | 0.0463 | 0.0463 | 0.0461 | 0.0467 | 0.0467 | 0.0461 |
| r3x | 0.0647 | 0.0608 | 0.0613 | 0.0638 | 0.0619 | 0.0636 | **0.0606** | 0.0613 | 0.0616 | 0.0660 | 0.0606 |
| r5x | 0.0902 | 0.0825 | **0.0814** | 0.0860 | 0.0818 | 0.0863 | 0.0835 | 0.0881 | 0.0824 | 0.0887 | 0.0813 |
| rheavy | 0.0424 | 0.0423 | 0.0425 | 0.0422 | 0.0440 | 0.0440 | 0.0449 | 0.0452 | 0.0465 | 0.0475 | 0.0420 |
| hstep | 0.0546 | 0.0540 | 0.0537 | 0.0537 | 0.0543 | 0.0542 | **0.0529** | 0.0527 | 0.0543 | 0.0568 | 0.0514 |
| q3x | 0.0433 | 0.0443 | 0.0444 | 0.0444 | 0.0446 | 0.0445 | 0.0446 | 0.0445 | 0.0447 | 0.0448 | 0.0430 |
| qr | 0.0734 | 0.0709 | 0.0715 | 0.0719 | 0.0716 | 0.0714 | 0.0720 | 0.0723 | 0.0735 | 0.0773 | 0.0712 |

*Note.* T0 = `gate_only`; T1/T3/T4/T8 = gate-augmented tiers; suffix `n` = the same network without the gate (`tier_nogate`); Oracle = drift-aware oracle. Values are win-window RMSE in metres (mean of 18 trials); bold marks the lowest gated entry per scenario.

Findings (all semi-real):

- **G1a false-alarm calibration passes**: fallback 0.033 (T0) and 0.052–0.065 (T1–T4); T8 0.100 borderline. **G1b ANEES does not reach the band** (2.51 → 1.38 T0, 1.23–1.35 tiers; all above 1.2): reported as partial / limitation, not as calibration pass.
- **G2 no steady-state gain**: win-window mean_rel vs. T0 for T1 +0.07% (eq@5 1.00), T3 +1.09% (0.83), T4 +1.23% (0.83), T8 +2.64% (0.33); no scenario has a ≥5% significant improvement. Heavy-tailed degradation is a **trend, not significant at 0.05 after family-wise correction**: T4 on rheavy +4.78% [+1.46,+8.09] (Holm 0.125), T8 +7.00% [+0.42,+13.57] (Holm 0.054); it is directionally consistent with the synthetic heavy-tail loss, not a confirmed effect. Transient/drift differences are opposite-signed: T4 vs. T0 on r5x drift −5.64% [−7.52,−3.76] (Holm <0.001) and on rheavy drift +10.17% [+4.92,+15.42] (Holm <0.001) — as in synthetic S9/S4.
- **Gate vs. no gate**: win-window gate gain is −1.60% (T1), −1.19% (T3), −0.95% (T4), −3.24% (T8); all trans/drift also negative. C1 and C2 coexist.
- **G4 corners**: R step r3x/r5x T0 vs. kf_bias −5.42% [−11.12,+0.28] and −8.43% [−14.86,−2.00]; ANEES 4.75/9.34 → 1.18/1.90; heavy-tail T0 −0.46%, oracle headroom 0.85% (variance unchanged, no false alarm); per-axis hstep T0 −1.31% (n.s.) vs. oracle headroom 5.87% (scalar gate cannot exploit per-axis information).

**Cluster-robust endpoints (main table, win window).** With the three ground-truth windows as clusters: (i) q3x T0 vs. kf_bias: mean +2.36%, per-window +1.20/+2.09/+3.80% (3/3 same sign), cluster CI90 [+0.14,+4.59]%, p=0.090, exact sign-flip p=0.25 — very weak evidence; (ii) T4 vs. T0 on rheavy: +4.78%, per-window +4.73/+1.99/+7.62% (3/3 positive), cluster CI90 [+0.04,+9.52]%, p=0.099 — a direction-consistent trend, not a confirmed effect; (iii) T8 vs. T0 on rheavy: +7.00%, per-window +3.09/+2.43/+15.48% (3/3 positive), p=0.241; (iv) r3x/r5x T0 vs. kf_bias: r3x −12.36/−2.48/−1.41% (3/3 negative, p=0.261), r5x −12.95/−13.63/+1.29% (2/3 negative, p=0.225). EuRoC "significance" language is therefore downgraded: trial-level tests are optimistic, and cluster-consistent direction (3/3 same sign) is the defensible statement for q3x, rheavy T4/T8 and the Q-5×/10×, R-5×/8× dose points.

### 6.5 T0 calibration note and complete synthetic main table

The complete synthetic win-RMSE table (7 tiers × 7 scenarios, including kf_bias and the drift oracle) and its full statistics (CI90, TOST at 3/5/10%, Wilcoxon, Holm) are in Supplementary Material S2 (Tables A1–A12); the complete EuRoC main table is given above.

**T0 calibration note.** Fair calibration of $s_{\text{init}}$ must be paired with a consistent start at $s=s_{\text{init}}$: starting from $s=1$ produces a first-block NIS of ≈4.7, triggering a severe fallback and two recovery blocks (fallback 0.200; 0.233 with burn-in). The final protocol gives 0.061 with or without burn-in; burn-in is retained as protocol hygiene.

---

## 7. Discussion

### 7.1 Why do noise-scale regression priors add nothing in steady state?

Three observations explain the null result without claiming that learned filters in general are useless. First, **the information a scalar gain/scale prior can exploit is already captured by the calibrated gate**: the gate responds to the same innovation-statistic deviations that a learned prior sees in its input history, and its calibration is distribution-free and explicit. Second, **the learned prior is a scalar (or per-axis) noise-scale regressor**; among seven drift scenarios the only one where a per-axis oracle has large extra headroom is H1/H2, where a scalar R gate already approaches it (headroom 9.6–13.4%, most captured by T0). Third, **training-objective mismatch**: closed-loop NLL on 48 trajectories is a small-sample problem; regularization prevents over-fitting (T8 ANEES 1.676 → ~0.93) but also removes the only differences a network might have exploited; on EuRoC, the supervised regressor fitted its labels best for T8 (train MSE 0.0146 vs. 0.1167 for T1) yet was worst in closed-loop rheavy (+7.00%, a cluster-level trend: per-window +3.09/+2.43/+15.48%, p_cluster=0.241). A learned component that could beat a calibrated gate would need structural capabilities the gate lacks — per-axis R adaptation, cross-covariance estimation, Q adaptation, or non-stationary dynamics identification — rather than scalar scale regression from lagged innovations. This is a claim about noise-scale regression priors, not about gain-learning architectures such as KalmanNet, which we did not evaluate.

### 7.2 The gate audits deviation from its own baseline, not absolute correctness

Calibration absorbs the filter's own nominal statistics into $c_0$ ($c_0\approx1.9\neq m=2$ on synthetic data; $c_0=3.104\neq3$ on EuRoC), so the gate detects *deviation from the calibrated baseline*, not whether the baseline itself is wrong. An unregularized T8 variant had nominal ANEES 1.68 (severely over-confident) yet the gate was nearly silent (mild 0.044, fallback 0.028). Before connecting such a gate to a learned filter, one must first make the baseline consistent (ANEES ≈ 1) using independent data; otherwise the gate will not repair systematic over-confidence. This "deviation-only audit" property is a named limitation of C1.

### 7.3 When should an innovation-only scalar R gate be used?

The propositions and dose curves give a practical boundary: (i) if the dominant uncertainty is *measurement* noise (R-type change: sensor degradation, step changes, heteroscedastic measurements), an innovation-only scalar gate is appropriate and approaches the oracle; (ii) if the dominant uncertainty is *process* noise/model mismatch (Q-type), the gate is structurally counter-productive when it fires; diagnostics should look beyond block-mean NIS (innovation autocorrelation, multiple sensors, or explicit Q-adaptation with state augmentation) or avoid R-only actions; (iii) under true-model common scaling, elevated NIS does not imply that an R correction is needed.

### 7.4 Implications for benchmarking noise-scale priors

Four reporting practices follow: (a) compare against a *fairly calibrated* zero-parameter adaptive baseline, not only a fixed nominal filter; (b) use equivalence tests (TOST) with a justified margin, not only "non-significant" tests; (c) report transient and steady windows separately and include oracle headroom to bound what any prior could achieve; (d) for real-data claims, report the exact real/synthetic boundary and do not extrapolate from semi-real pipelines to deployment.

---

## 8. Limitations and Threats to Validity

0. **Scope and exchangeability.** This paper audits *innovation-to-noise-scale regression priors* — networks outputting scalar/per-axis $\log q$/$\log r$ multipliers for an otherwise conventional Kalman filter. We did not test gain-learning architectures (e.g., KalmanNet) or task-specific hybrids; our negative result and failure-boundary claims apply to the noise-scale regression class and to innovation-only scalar R gates, not to learned Kalman filtering in general. The gate uses split-conformal order-statistic thresholds calibrated on nominal data; it inherits the exchangeability assumption and has no formal coverage guarantee under drift or self-monitoring feedback (cf. [19,20]); we use it as a nominal-false-alarm-calibrated audit rule and validate empirically.
1. **EuRoC is semi-real.** Only `MH_01_easy` (single sequence); position measurements and all drift injections are synthetic; initial states are derived from ground truth/offline alignment and shared by all methods; **18 trials share 3 ground-truth windows (effective independent units = 3)**. Trial-level tests ($n=18$) are optimistic; cluster-robust reanalysis gives consistent directions across windows but no cluster-level p<0.05 after correction (Q 10× p=0.169, Holm 0.506; sign-flip floor 0.25; q3x 0.090; rheavy T4 0.099). EuRoC is therefore a directional semi-real replication; the quantitative failure claim rests on synthetic S11 and Proposition 3. In addition, the 3× Q effect is seed-dependent; **`q_scale=1024`** absorbs unmodelled dynamics and makes the Q-injection benchmark relative to the calibrated nominal Q; the Q=10× injection is physically aggressive (≈1.8 m/s² per-sample white noise, ≈18% g) and is a controlled perturbation limit, not EuRoC flight noise. The EuRoC learned prior uses supervised offline regression rather than closed-loop training.
2. **Synthetic benchmark and multiplicity.** Linear constant-velocity model with 2D measurements; TOST equivalence only at the stated margins; small $n=20$ per scenario; comparisons are Holm-adjusted where stated, and the main-table 3× Q effect does not pass Holm across seven scenarios (supported instead by the dose–response curve and S11).
3. **Theory scope and deviation-only gate.** Propositions 1–3 hold for linear-Gaussian, scalar steady-state, block-mean NIS statistics and scalar R multipliers; the extension to the 15-state nonlinear ESKF is directional and empirically supported, not proven. Non-identifiability from innovation statistics is classical [5]; we specialize it to the block-gate architecture and add the wrong-direction/active-degradation consequence. The gate is also deviation-only (Section 7.2): systematic baseline inconsistency is invisible to it.
4. **Protocol dependencies.** Burn-in, $s_{\text{init}}$ search and `q_scale` are disclosed implementation choices; `q_scale=1024` changes the semantics of "nominal Q" in EuRoC dose experiments, and EuRoC ANEES stays above the [0.8, 1.2] band (1.23–1.38).

---

## 9. Conclusion

We proposed an auditable block-conformal gate protocol and asked whether noise-scale regression priors add information to Kalman filtering. Across six learned tiers spanning MLP and 1D-CNN architectures, seven synthetic drift scenarios and a semi-real 15-state ESKF on real EuRoC IMU data, the answer is negative in steady state: a fairly calibrated zero-parameter gate is statistically equivalent at the ±5% margin (win-window equivalence rate 1.00; max relative difference 2.90%), transient differences are small and directionally inconsistent, and the gate itself provides 0.44–3.81% steady-state gains; under the protocol-symmetry retraining the null result persists (equal or significantly worse, never better). We further proved and verified a structural boundary: innovation-only scalar R gates cannot distinguish Q drift from R drift and actively degrade under Q drift (synthetic S11 +8.8%; EuRoC Q dose +0.72% → +6.67% trial-level, direction-consistent across all three windows but below 0.05 cluster-robustly), while approaching the oracle under R drift (EuRoC R dose −0.23% → −12.15% trial-level; cluster-robust Holm 0.127). EuRoC is semi-real (real IMU, synthetic position measurements and controlled drift injections, shared `q_scale=1024`), so it is a directional replication rather than in-flight validation. The audit protocol and the failure boundary are reusable regardless of whether the prior is learned or classical; for learned-filter research, the results argue for calibrated adaptive baselines and structural targets (per-axis noise, cross-covariances, Q adaptation) rather than scalar scale regression, leaving gain-learning architectures open.

---

## Data, Code, and Reproducibility

All synthetic and EuRoC numbers are reproducible from the accompanying reproducibility bundle (`submission-repro-v1.zip`), which contains the analysis scripts (`run_hardening.py`, `run_euroc_audit.py`, `run_euroc_qcurve.py`, `euroc_cluster_robust.py`, `verify_qr_invariance.py`, `run_t0_ablation.py`, `run_anees_synth.py`, `make_appendix_table.py`, `make_figures.py`), simulator and model code (`src/`), derived JSON results (`results/hardening/`, `results/euroc/`) and the figure files (`paper-v3-figures/`). Supplementary materials: **S1** theory note and numerical validation; **S2** complete appendix tables (Tables A1–A12); **S3** EuRoC semi-real protocol and cluster-robust analysis. EuRoC MH_01_easy is publicly available [23]; our preprocessing and the semi-real boundary are documented in S3.

---

## Acknowledgements

None.

---

## Statements and Declarations

### Ethical considerations

Not applicable. This study did not involve human participants, human data or human tissue.

### Consent to participate

Not applicable.

### Consent for publication

Not applicable.

### Declaration of conflicting interests

The authors declared no potential conflicts of interest with respect to the research, authorship, and/or publication of this article.

### Funding

The authors received no financial support for the research, authorship, and/or publication of this article.

### AI-use disclosure

Generative AI tools were used only for language polishing and to assist in generating/formatting figures and tables. All experimental data are authentic, real results generated by the authors' experiments and scripts; no data were fabricated or generated by AI. The authors take full responsibility for the accuracy, integrity, and originality of the manuscript.

### Author contributions

Peng Wei: Conceptualization, Methodology, Formal analysis, Supervision, Project administration, Writing – original draft. Hao Jiang: Conceptualization, Methodology, Validation, Writing – original draft. Jiaqi Li: Software, Investigation, Data curation, Formal analysis. Yunjie Gao: Software, Validation, Investigation. Shiqi Huang: Software, Data curation, Visualization. He Wang: Investigation, Resources, Visualization. All authors reviewed and edited the manuscript and approved the final version.

### ORCID iDs

Peng Wei: 0009-0007-7094-6466.

### Data availability

Code, derived data, and figure-generation scripts are available from the corresponding author on reasonable request and will be deposited in a public repository (e.g., GitHub/Zenodo) upon acceptance; the reproducible bundle (`submission-repro-v1.zip`, containing scripts, `src/`, derived JSON results, and `paper-v3-figures/`) accompanies this submission. A repository URL/DOI will be inserted here before final publication. The EuRoC MH_01_easy dataset is publicly available [23]; our preprocessing and the semi-real boundary are documented in Supplementary Material S3.

---

## Figure captions

- **Figure 1.** Audit protocol (E0). Block diagram of the pipeline: innovation sequence → block-averaged NIS → split-conformal calibration (centre $c_0$, thresholds $q$ from held-out half) → persistence/recovery gate → scalar $R$-scale multiplier on a Kalman filter → three-window evaluation with TOST equivalence bounds and a drift-aware oracle. Conceptual diagram; no numerical data.
- **Figure 2.** Main audit results. (a) Win-window RMSE relative differences (mean_rel, %) versus the zero-parameter gate T0 for the six noise-scale-prior tiers over the seven drift scenarios, with ±5% equivalence bounds (data: Supplementary Material S2, Tables A1 and A3–A8). (b) Steady-window gate benefit (`tier_gate` vs `tier_nogate`) by tier (data: Table A9).
- **Figure 3.** Dose–response on the EuRoC semi-real ESKF. x-axis: drift dose $S$; y-axis: relative RMSE change of T0 vs. kf_bias (%) for the R-drift family (solid) and Q-drift family (dashed), with T4_gate vs. T0 overlaid and oracle-headroom markers on a secondary axis. **Caption must state:** trial-level intervals are optimistic because the 18 trials are 3 ground-truth windows × 6 shared-truth noise seeds; the 3-cluster bootstrap has only 27 distinct resamples and is not shown as a confidence interval and is not used for significance; inference references the df=2 cluster $t$ interval and exact sign-flip $p$ (floor 0.25); no cluster-level significance (≤0.05) is claimed for the Q 5–10× doses. Data: §6.3 table and Supplementary Material S3.
- **Figure 4.** Q/R unidentifiability and failure direction (conceptual). (a) Scalar steady-state observational equivalence: pure Q drift $(s q_f, r_f)$ and pure R drift $(q_f,\,r_f+(s-1)q_f/(2K))$ produce the same expected block NIS. (b) Optimal steady-state gain $K^*(q_t,r_t)$ increases with $q_t$ and decreases with $r_t$, whereas an $R$-inflating gate ($c>1$) always decreases the gain, which is the wrong direction under Q drift. Data: numerical validation in Supplementary Material S1.

---

---

## References

1. Kalman RE. A new approach to linear filtering and prediction problems. J Basic Eng. 1960;82(1):35–45.
2. Anderson BDO, Moore JB. Optimal Filtering. Englewood Cliffs, NJ: Prentice-Hall; 1979.
3. Bar-Shalom Y, Li XR, Kirubarajan T. Estimation with Applications to Tracking and Navigation. New York, NY: Wiley; 2001.
4. Särkkä S. Bayesian Filtering and Smoothing. Cambridge: Cambridge University Press; 2013.
5. Mehra RK. On the identification of variances and adaptive Kalman filtering. IEEE Trans Automat Contr. 1970;15(2):175–184.
6. Mehra RK. Approaches to adaptive filtering. IEEE Trans Automat Contr. 1972;17(5):693–698.
7. Sage AP, Husa GW. Adaptive filtering with unknown prior statistics. In: Proceedings of the Joint Automatic Control Conference; 1969. p. 760–769.
8. Revach G, Shlezinger N, Ni X, Escoriza AL, van Sloun RJG, Eldar YC. KalmanNet: neural network aided Kalman filtering for partially known dynamics. IEEE Trans Signal Process. 2022;70:1532–1547.
9. Zhang W, Ni X, Shlezinger N, Wang Z. Change-aware self-adaptive AI-aided Kalman filters with neural change point detection. arXiv:2607.13387 [Preprint]. 2026.
10. Jung C, Ha T, Kim H, Park J. Energy-efficient state estimation with 1-bit sensing: a Bussgang–Kalman framework for Internet of Things. arXiv:2507.17284 [Preprint]. 2026.
11. Maybeck PS. Stochastic Models, Estimation, and Control, Volume 1. New York, NY: Academic Press; 1979.
12. Mohamed AH, Schwarz KP. Adaptive Kalman filtering for INS/GPS. J Geod. 1999;73(4):193–203.
13. Vovk V, Gammerman A, Shafer G. Algorithmic Learning in a Random World. New York, NY: Springer; 2005.
14. Lei J, G'Sell M, Rinaldo A, Tibshirani RJ, Wasserman L. Distribution-free predictive inference for regression. J Am Stat Assoc. 2018;113(523):1094–1111.
15. Angelopoulos AN, Bates S. A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv:2107.07511 [Preprint]. 2021.
16. Schuirmann DJ. A comparison of the two one-sided tests procedure and the power approach for assessing the equivalence of average bioavailability. J Pharmacokinet Biopharm. 1987;15(6):657–680.
17. Weisman O, Shlezinger N, Laufer-Goldshtein B. Conformalized Kalman filters for state estimation with trustworthy confidence regions. arXiv:2609.27506 [Preprint]. 2026.
18. Volkhonskiy D, Nouretdinov I, Gammerman A, Vovk V, Burnaev E. Inductive conformal martingales for change-point detection. arXiv:1706.03415 [Preprint]. 2017.
19. Han W, Qu L. When the martingale never stops firing: anytime-valid gating on real forecast streams. arXiv:2608.30502 [Preprint]. 2026.
20. Han W, Qu L, Li Z, Liang L. The premise is the problem: exchangeability failure in self-monitored test-time adaptation. arXiv:2610.07038 [Preprint]. 2026.
21. Or B. Selection-induced contraction of innovation statistics in gated Kalman filters. arXiv:2512.18508 [Preprint]. 2026.
22. Galoaa B, Closas P, Ostadabbas S. K-Track: Kalman-enhanced tracking for accelerating deep point trackers on edge devices. arXiv:2512.10628 [Preprint]. 2025.
23. Burri M, Nikolic J, Gohl P, et al. The EuRoC micro aerial vehicle datasets. Int J Robot Res. 2016;35(10):1157–1163.
24. Sola D. Quaternion kinematics for the error-state Kalman filter. arXiv:1711.02508 [Preprint]. 2017.
25. Odelson BJ, Rajamani MR, Rawlings JB. A new autocovariance least-squares method for estimating noise covariances. Automatica. 2006;42(2):303–308.

---

## Notes for 4-zone submission (not part of the manuscript)

- **Decision:** direct 4-zone submission; primary target **Transactions of the Institute of Measurement and Control (TIMC, SAGE, 4-zone)**; backups **IET Signal Processing**, **Signal, Image and Video Processing**, **Asian Journal of Control**.
- **Positioning for 4-zone reviewers:** the contribution is methodological and measurement-oriented — an auditable calibration protocol (C1), an equivalence-tested negative result (C2), a provable boundary with a practical message (C3), and a semi-real ESKF case study with honest disclosure (C4). Do not raise claims to "new theorem" (C3 specializes Mehra's classical non-identifiability) or to "full real-flight validation" (EuRoC is semi-real; dose curves are directional replications).
- **TIMC compliance pass (per `timc-venue-benchmark-v1.md`):** body text (Introduction→Conclusion, excluding tables/headings) is 5,966 words on the strict token count (5,760 alphanumeric words), under the 6,000 limit; all five tables are three-line tables; figures and full captions flow continuously at the end (2 pages, no forced per-figure page breaks); the independent "Figure captions" block is removed (captions appear below each figure only); title page carries no submission-management lines; 4 figures + 5 tables = 9 illustrations (limit 10); references are **Sage Vancouver** numbered (25 entries, numbered in order of first citation; in-text citations rendered as superscript numerals in the Word version); abstract 245 words (≤250); 9 keywords (≥5); "Statements and Declarations" now contains Ethical considerations / Consent to participate / Consent for publication (each "Not applicable"), plus Declaration of conflicting interests, Funding, AI-use disclosure, Author contributions, ORCID iDs and Data availability.
- **Tables moved to Supplementary Material S2:** the synthetic ANEES table (§6.1; key values now stated inline) and the complete synthetic win-RMSE table (§6.5; appendix Tables A1–A12). Main text keeps 5 tables: nomenclature, cross-tier equivalence summary, synthetic failure boundary, EuRoC dose–response (merged R+Q families), EuRoC main win-RMSE table.
- **Authors / corresponding / affiliations:** Peng Wei (corresponding; weipeng@hrbiit.edu.cn; ORCID 0009-0007-7094-6466), Hao Jiang, Jiaqi Li, Yunjie Gao, Shiqi Huang, He Wang; all at Harbin Institute of Information Technology (HIIT), No. 9 Xueyuan Road, Limin Development Zone, Harbin 150025, China. **Suggested reviewers: none** (enter "None" in the submission system if required).
- **Still to do by the authors before upload:** (i) create a public repository (GitHub or Zenodo) and replace the "on reasonable request / upon acceptance" Data availability sentence with the repository URL/DOI — a local git repository with commit and tag `v1.0` is prepared in `submission-repro-v1/`, ready to push/upload; (ii) none for layout — TIMC/SAGE-formatted Word manuscript `paper-draft-v3-TIMC.docx` (Times New Roman 12 pt, double-spaced, title page, tables, figure pages) is regenerated from this file; (iii) no co-author ORCID iDs; (iv) in the submission system enter "Suggested reviewers: None"; (v) upload S1–S3 as supplemental files.
- **No further experiments are required**; remaining work is editorial.
