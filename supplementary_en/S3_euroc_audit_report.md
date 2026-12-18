# EuRoC semi-real ESKF audit report

> Date: 2026-12-16
> Scope statement: **semi-real** — the IMU stream is the real EuRoC MH_01_easy recording; the position measurements are the real Leica ground-truth trajectory plus controlled synthetic noise/drifts. This material must not be described as "real-world validation" or "online deployment".
> Products: `results/euroc/euroc_results.json`, `results/euroc/euroc_qcurve.json`, `results/euroc/prep_info.json`, `results/euroc/ckpt_calib.json`, `results/euroc/models/T*_mlp_h*.pt`
> Scripts: `pilot/euroc_extract.py` → `pilot/euroc_prep.py` → `pilot/run_euroc_audit.py` → `pilot/run_euroc_qcurve.py` → `pilot/euroc_summary.py`

---

## 0. Summary of findings

**On real EuRoC IMU data with a 15-state ESKF, the three-part negative result of the synthetic round is largely replicated: the gate remains calibratable (G1 passed), learned priors give no steady-state gain (G2 passed), the gate hurts under Q drift (G3 passed, stratified by dose), and the corner-case behaviour under R steps / heterogeneous / heavy-tailed noise is consistent (G4).**

| Criterion | Result | Verdict |
|---|---|---|
| G1 Gate calibratable | nom: T0 mild 0.079 / sev 0.013 / fb **0.033**; T1–T4 fb 0.052–0.065; T8 0.100 (borderline); ANEES_win from kf_bias 2.51 → T0 1.38 → network tiers 1.23–1.35 | **Passed** |
| G2 No steady-state gain from learned priors | win window vs T0: T1 +0.07% (eq@5% 1.00), T3 +1.09% (0.83), T4 +1.23% (0.83), T8 +2.64% (0.33); no scenario shows a ≥5% significant improvement; T4 is even +4.78% [+1.46,+8.09] on rheavy; transient/drift windows have opposite signs (r5x −5.6%, rheavy +10.2%, both Holm-significant) | **Passed** |
| G3 Q-drift failure region | main table q3x (3×): T0 vs kf_bias **+2.36%** [+0.43,+4.30], nominal p=0.030 (0.182 after 7-scenario Holm, weak); oracle headroom only 0.60%. Dose curve: Q 2/3/5/10× → T0−kf = +0.72 / −0.10 / +2.41 / **+6.67%** (10× Holm p=0.0034, CI [+3.62,+9.72]), oracle headroom always ≤2.4% | **Passed (stratified)** |
| G4 Corner-case replication | R 2/3/5/8× dose curve T0−kf = −0.23 / −4.35 / −9.48 / **−12.15%** (8× Holm p=0.0077), oracle headroom 0.15→15.93%; hstep T0 −1.31% (n.s.) but oracle headroom 5.87%; rheavy T0 −0.46% (n.s.), oracle 0.85% | **Replicated** |

**Assessment.**
- The EuRoC semi-real case is valid and reportable: G1/G2 are solid, G3 has a dose curve (10× significant) together with evidence that the oracle cannot help, and G4 is consistent with the synthetic corner-case rules; the "Q/R drift ratio → gate increment" curve now has a real-IMU version (§5.2).
- However, G3 at 3× is **unstable across seeds** (main table +2.36%, new-seed dose curve −0.10%); the robust failure region is Q≥5× (10× is +6.67%, Holm-significant). The manuscript therefore stratifies by dose and does not rely on 3× alone.
- The quantitative failure evidence rests primarily on synthetic S11 (+8.8%, 20 independent trajectories) and Proposition 3 of Supplementary Material S1, with the EuRoC dose curve as a directional replication.

---

## 1. Data and semi-real boundary (mandatory disclosure)

### 1.1 Data source and checks

- The official ETH Research Collection mirror was unreachable from our network (robotics.ethz.ch timed out). We used the Hugging Face mirror (`hf-mirror.com`) dataset `kavehsgh/EuRoC_MAV_Dataset_Machine_Hall_Easy_01`, file `MH_01_easy.bag` (2,673,818,914 B, downloaded with `curl -C -`).
- Extraction (`rosbags` 0.11.11): `/imu0` (sensor_msgs/Imu, 200 Hz) and `/leica/position` (geometry_msgs/PointStamped, ground-truth position).

| Item | Value |
|---|---|
| IMU samples / duration | 36,820 / 184.10 s, dt = 5.000 ms (std 0.0001 ms) |
| Ground-truth samples / rate | 3,099 / 51.0 ms (≈19.6 Hz), covering 187.8 s |
| Position range (Leica frame) | 7.77 × 11.11 × 2.45 m |
| Median acceleration norm (std) | 9.799 (1.294) m/s² |
| Angular-rate norm median / max | 0.170 / 4.064 rad/s |
| Empirical per-sample white-noise std (MAD of 2nd differences) | acc [0.0297, 0.0297, 0.0247] m/s²; gyro [1.69, 2.11, 2.11]×10⁻³ rad/s |
| Fitted gravity (Leica frame) | [−0.468, −0.097, −9.798], tilted **2.79°** from −z |
| Gyro bias prior (joint fit, average over 6 windows) | **[−0.006, 0.021, 0.080] rad/s** (large sensor bias in this dataset) |
| Per-window alignment residual (velocity-increment method) | 0.18–0.68 m/s per 0.5 s (W0 max 0.68) |

### 1.2 Real/synthetic boundary (must be reproduced verbatim in the paper)

- **Real**: raw three-axis gyro + accelerometer stream (200 Hz, entirely from EuRoC); ground-truth trajectory positions (Leica).
- **Synthetic**: position measurement = ground-truth position + Gaussian noise (σ = 0.05 m, sampled at 20 Hz, one update per five 100 Hz IMU grid points); all drift scenarios (R step / heavy-tail / per-axis, Q injection); trial initial conditions and the 30 s window partition.
- **Initial conditions**: p and v from ground-truth interpolation/smoothing; q from the window-start attitude R0 fitted by the velocity-increment method; gyro bias from the global-fitted prior; accelerometer bias 0. All are given to every method as "common known information" (a semi-real setting, not online initialization). **Must not be described as "online initialization / real deployment".**

### 1.3 Trial partition (to avoid leakage)

- MH_01 is divided into six **non-overlapping 30 s windows**: W0–W2 (0–90 s) for calibration/training (3 windows × 6 noise seeds = 18 trials); W3–W5 (90–180 s) for testing (3 windows × 6 seeds = 18 trials per scenario); calibration and test windows do not overlap.
- Each trial: IMU 200→100 Hz (decim = 2), measurements at 20 Hz, 600 measurements = 30 blocks (W = 20 measurements = 1 s block); drift begins at t0 = 15 s (the 300th measurement, aligned to a block boundary).
- Statistics: n = 18 paired trials; windows `trans=[15,17) s`, `drift=[15,30) s`, `win=[17,18) s`, `full=[1,30) s`; ANEES = position error / 3×3 position block of P / 3.

---

## 2. Protocol and deviations from the original plan (recorded honestly)

| Item | Implementation |
|---|---|
| ESKF | 15-state error state [δp, δv, δθ, δbg, δba]; nominal quaternion integration; Euler discretization; position measurement H = [I3 0 …]; Joseph covariance update + error-injection reset. Synthetic 3D self-test: NIS mean ≈ 2.8, ANEES ≈ 0.94 (`pilot/test_eskf_synth.py`) |
| Base Q noise | Common EuRoC/VINS densities (acc 2.0e-3 m/s²/√Hz, gyr 1.6968e-4, acc_w 3.0e-3, gyr_w 1.9393e-5); the **calibrated multiplier `q_scale`** multiplies the entire Qd |
| q_scale calibration | Nominal (R corrected to the true log2) + monitor-only; sweep {1,4,16,64,256,1024,4096}; choose the value whose median block-mean NIS is closest to m = 3 → **q_scale = 1024** (median 3.057; 1→4.49, 256→3.20, 4096→2.92). Reason: real data contain unmodelled dynamics/alignment residuals, so the ESKF needs an equivalent process-noise inflation; **all methods share the same q_scale** — it is a necessary preprocessing step and is disclosed in the Methods |
| Nominal R base | `R0_diag = 0.5·σ² = 0.00125 m²` (symmetric with R0 = 0.5 R_true in the synthetic round; true nominal R = σ² = 2R0) |
| Gate | `BlockConformalGate(m=3, W=20, α1=0.10, α2=0.02, k_persist=2, h_recover=2, η=0.5, burn_in=1)`; split-half c0 (half-A trajectories), thresholds on half B, 3 iterations; **burn-in blocks are also removed from the calibration statistics** (stricter than the synthetic implementation and consistent with the burn-in decision rule) |
| Fair gate_only calibration | s_init search over {1.0…2.5}: median block NIS → **s_init = 2.0** (3.057); half-A c0 = **3.104**; thresholds [hi1,hi2,lo1,lo2] = [1.156,1.561,0.953,1.409] |
| Learned prior | `MLPPriorDim(L=20, m=3)` outputs log q (1) + log r (3); inputs are normalized innovation history (whitened by inverse of L_VINS R0); **supervised offline regression**: 48 trials (12 nominal + 36 random drift/per-axis/Q scaling) → 27,840 samples, labels = injected true log scales (relative to R0, nominal log2); AdamW 120 epochs. **Different from the closed-loop NLL training of the synthetic round; a simplification of the EuRoC round that must be disclosed** |
| Q-drift injection | White noise added to accelerometer channels with std = √(S−1)·σ_ref, where σ_ref = √q_scale·acc_n/√dt ≈ **0.64 m/s²/sample** (the equivalent per-sample noise of the calibrated nominal Q), so that the process-noise variance is S× nominal for t≥t0 (same convention as "true Q = 3 Q0" in synthetic S11) |
| Scenarios and oracle (log q / log r relative to R0) | nom: (0, log2); r{S}x: (0, log(2S)); q{S}x: (log S, log2); qr: (log3, log6); rheavy: t₃ unit-variance noise (0, log2); hstep: per-axis R ×(4,1,1) (0, [log8,log2,log2]) |
| Deviations from plan | ① Only MH_01 was obtained (the mirror held only this sequence; MH_03/V1_01 were unavailable); ② q_scale calibration was added; ③ the Q-injection baseline was changed from "raw sensor white noise" to "calibrated nominal-Q equivalent noise" (otherwise Q drift would be negligible relative to Q_eff); ④ learned priors use supervised rather than closed-loop training; ⑤ the R/Q dose-curve experiment was added |

---

## 3. Main results (win-window RMSE, mean of 18 trials, metres)

| Scenario | kf_bias | T0 gate_only | T1_gate | T1_nogate | T3_gate | T3_nogate | T4_gate | T4_nogate | T8_gate | T8_nogate | oracle_drift |
|---|---|---|---|---|---|---|---|---|---|---|---|
| nom | 0.0468 | **0.0461** | 0.0460 | 0.0461 | 0.0463 | 0.0463 | 0.0463 | 0.0461 | 0.0467 | 0.0467 | 0.0461 |
| r3x | 0.0647 | 0.0608 | 0.0613 | 0.0638 | 0.0619 | 0.0636 | **0.0606** | 0.0613 | 0.0616 | 0.0660 | 0.0606 |
| r5x | 0.0902 | 0.0825 | **0.0814** | 0.0860 | 0.0818 | 0.0863 | 0.0835 | 0.0881 | 0.0824 | 0.0887 | 0.0813 |
| rheavy | 0.0424 | 0.0423 | 0.0425 | 0.0422 | 0.0440 | 0.0440 | 0.0449 | 0.0452 | 0.0465 | 0.0475 | 0.0420 |
| hstep | 0.0546 | 0.0540 | 0.0537 | 0.0537 | 0.0543 | 0.0542 | **0.0529** | 0.0527 | 0.0543 | 0.0568 | 0.0514 |
| q3x | 0.0433 | 0.0443 | 0.0444 | 0.0444 | 0.0446 | 0.0445 | 0.0446 | 0.0445 | 0.0447 | 0.0448 | 0.0430 |
| qr | 0.0734 | 0.0709 | 0.0715 | 0.0719 | 0.0716 | 0.0714 | 0.0720 | 0.0723 | 0.0735 | 0.0773 | 0.0712 |

(The nominal scale 4.6 cm ≈ the 5 cm measurement noise; r5x 9.0 cm; q3x 4.3 cm. Differences between `_gate` and `_nogate` are given in §4.3.)

### 3.1 G1: nominal-scenario gate calibration (522 decision blocks = 18×29)

| Method | RMSE_win | ANEES_win | mild | sev | fb (severe+recovery) |
|---|---|---|---|---|---|
| kf_bias | 0.0468 | 2.51 | – | – | – |
| T0 gate_only | 0.0461 | 1.38 | 0.079 | 0.013 | **0.033** |
| T1_gate | 0.0460 | 1.23 | 0.105 | 0.025 | 0.065 |
| T3_gate | 0.0463 | 1.30 | 0.094 | 0.015 | 0.052 |
| T4_gate | 0.0463 | 1.34 | 0.096 | 0.019 | 0.063 |
| T8_gate | 0.0467 | 1.35 | 0.128 | 0.046 | 0.100 |

- Criterion fb ≤ 0.10: T0/T1/T3/T4 all pass; T8 = 0.100 is borderline; mild/sev are near their nominal 0.10/0.02 (T8 is slightly over-sensitive).
- At the same time the gate reduces ANEES_win from 2.51 (kf_bias is over-confident because of the R bias) to 1.38 (T0) / 1.23–1.35 (network tiers): the audit also improves covariance calibration.
- **G1 passed**: the zero-parameter block conformal gate remains calibratable on a real-motion ESKF.

---

## 4. G2: learned priors vs T0 (no steady-state gain; transient effects of mixed sign)

### 4.1 Win-window aggregation per tier (relative to T0; negative = network better)

| Tier | mean_rel | max\|rel\| | eq@5% | eq@3% |
|---|---|---|---|---|
| T1 (h=8) | +0.07% | 1.15% | **1.00** | 0.83 |
| T3 (h=32) | +1.09% | 2.52% | 0.83 | 0.50 |
| T4 (h=64) | +1.23% | 4.78% | 0.83 | 0.33 |
| T8 (h=256) | +2.64% | 7.00% | 0.33 | 0.17 |

(eq@5% = 0.83 means 5 of 6 scenarios pass TOST equivalence; rheavy is the only failure — see below.)

### 4.2 T4 vs T0 per scenario (win window)

| Scenario | mean_rel [CI90] | p_wil | p_holm | eq@5% |
|---|---|---|---|---|
| r3x | −0.27% [−2.01,+1.46] | 0.609 | 0.915 | ✓ |
| r5x | +1.82% [−0.85,+4.49] | 0.417 | 0.915 | ✓ |
| rheavy | **+4.78% [+1.46,+8.09]** | 0.021 | 0.125 | ✗ |
| hstep | −1.35% [−3.71,+1.02] | 0.154 | 0.770 | ✓ |
| q3x | +0.59% [−0.41,+1.58] | 0.229 | 0.915 | ✓ |
| qr | +1.79% [−0.12,+3.70] | 0.265 | 0.915 | ✓ |

**No scenario shows a ≥5% significant improvement; rheavy shows a +4.8% tendency to worsen (CI excludes 0, not significant after Holm). T8 is clearer: rheavy +7.00% [+0.42,+13.57] (p_wil 0.009, p_holm 0.054), qr +4.42% [+0.34,+8.50], with the lowest training MSE as well (0.0146 vs 0.1167 for T1) — the better the supervised regression fits the labels, the more aggressive and worse it is in closed loop (consistent with the over-fitting direction "larger is worse" of the synthetic round, though only weak evidence here).**

### 4.3 Transient/drift windows: real differences between networks and T0 with opposite signs

T4 vs T0 (drift window, all 7 scenarios Holm-corrected):

| Scenario | mean_rel [CI90] | p_holm | Direction |
|---|---|---|---|
| r3x | **−3.63% [−4.93,−2.33]** | <0.001 | network faster |
| r5x | **−5.64% [−7.52,−3.76]** | <0.001 | network faster |
| rheavy | **+10.17% [+4.92,+15.42]** | <0.001 | network worse |
| hstep | +1.01% [−0.26,+2.27] | 0.325 | ≈ |
| q3x | +0.43% [+0.19,+0.67] | 0.055 | slightly worse |
| qr | −1.82% [−3.17,−0.46] | 0.055 | slightly better |

The trans window has the same signs with decreasing magnitude: r3x −2.20%, r5x −4.97%, rheavy +9.94% (this CI crosses 0). → **Isomorphic to the synthetic round (S9 transient: T4 better by 3.8%; S4 transient: worse by 5.45%): the network reacts faster to R steps and is more aggressive/worse on heavy-tailed noise; in steady state (win window) all tiers fall back within ±5%.** This is an honest and informative paragraph for a negative-result paper.

### 4.4 Gate vs nogate (the gate itself is a net benefit)

Win-window `tier_gate` relative to `tier_nogate` (negative = gate better): T1 −1.60%, T3 −1.19%, T4 −0.95%, T8 −3.24% (trans/drift are all negative as well). → Consistent with the synthetic conclusions: **the gate is useful (C1), but the learned prior adds no further contribution (C2).**

**G2 conclusion: passed.**

---

## 5. G3: Q/R non-identifiability and the gate failure region (stratification + dose curves)

### 5.1 Main table q3x (Q variance 3×) and qr

- **q3x**: T0 vs kf_bias win **+2.36% [+0.43,+4.30]**, p_wil 0.0304 (p = 0.182 after 7-scenario Holm, **not significant after family-wise correction**); oracle headroom only **0.60%** (kf_bias 0.0433 → oracle 0.0430).
  - Relative to kf_bias: T0 +2.28%, T1_gate +2.59%, T3_gate +2.93%, T4_gate +2.92%, T8_gate +3.13%, oracle −0.60% — **all gate tiers (including the network tiers) are worse, and even the oracle cannot recover (Q information cannot be fixed by moving R)**.
  - On q3x the gate barely fires (fb 0.069 vs nom 0.033, act_correct 0.048, mean scale 2.01) yet already incurs a +2.4% cost → exactly the "few false triggers in the wrong direction" harmful effect.
- **qr (Q and R both 3×)**: T0 vs kf_bias win −3.38% [−8.24,+1.47] (n.s.), T0 ≈ oracle (0.0709 vs 0.0712, headroom 2.95%); gate fb 0.375, scale 3.32 → when R drift dominates the gate helps, but the Q component is mis-attributed to R.

> The +2.36% of the main-table q3x comes from one seed set; redoing the dose curve with new seeds gives −0.10% at q3x (see below). **3× is near the effect threshold and unstable across seeds; it cannot serve as the sole quantitative evidence in the paper.**

### 5.2 Dose curves (supplementary experiment `pilot/run_euroc_qcurve.py`: new seeds, same calibration/models; win window)

**R-drift family (r{S}x: true R variance ×S, Q unchanged)**

| S | kf_bias | T0 | T4 | oracle | T0−kf [CI90] | p_holm(4) | oracle headroom |
|---|---|---|---|---|---|---|---|
| 2 | 0.0572 | 0.0572 | 0.0570 | 0.0571 | −0.23% [−3.25,+2.80] | 1.000 | 0.15% |
| 3 | 0.0691 | 0.0661 | 0.0658 | 0.0646 | −4.35% [−8.49,−0.21] | 0.424 | 6.52% |
| 5 | 0.0887 | 0.0802 | 0.0799 | 0.0787 | **−9.48% [−14.56,−4.39]** | 0.012 | 11.34% |
| 8 | 0.1159 | 0.1012 | 0.1010 | 0.0974 | **−12.15% [−17.72,−6.57]** | 0.0077 | 15.93% |

**Q-drift family (q{S}x: true Q variance ×S, R unchanged)**

| S | kf_bias | T0 | T4 | oracle | T0−kf [CI90] | p_holm(4) | oracle headroom | T0 fb |
|---|---|---|---|---|---|---|---|---|
| 2 | 0.0443 | 0.0447 | 0.0443 | 0.0442 | +0.72% [−1.54,+2.98] | 1.000 | 0.17% | 0.017 |
| 3 | 0.0449 | 0.0449 | 0.0451 | 0.0453 | −0.10% [−2.15,+1.96] | 1.000 | −0.86% | 0.067 |
| 5 | 0.0460 | 0.0472 | 0.0476 | 0.0461 | +2.41% [−0.19,+5.00] | 0.425 | −0.07% | 0.088 |
| 10 | 0.0466 | 0.0501 | 0.0500 | 0.0455 | **+6.67% [+3.62,+9.72]** | **0.0034** | 2.39% | 0.080 |

**Reading (this is the data behind the dose–response analysis)**:
- As the "R drift multiplier" increases, the gate improves monotonically relative to kf_bias (0→−4.4→−9.5→−12.2%), and oracle headroom grows from 0.15% to 15.93% — R drift is the gate's **applicable region**, where the gate approaches the oracle.
- As the "Q drift multiplier" increases, the gate worsens monotonically relative to kf_bias (+0.7→−0.1→+2.4→**+6.7%**), while oracle headroom stays ≤2.4% (even negative) — Q drift is the **failure region**: "even the correct Q cannot help, while a wrong R correction hurts".
- T4_gate differs from T0 by ≤±0.75% on both curves: **network priors cannot change the failure region**.

**Mechanism**: the gate uses only second-order innovation (NIS) statistics and cannot distinguish "Q increased" from "R increased"; the corrective action only multiplies R. Q drift raises NIS → the gate amplifies R → the gain drops, whereas under larger Q the optimal gain should **increase** → wrong direction, hence active degradation. Effects below 5× are near the noise floor; at 10× the effect is +6.67% (Holm-significant) with only 2.39% oracle headroom — the observable signature of "non-identifiability + failure region".

**G3 conclusion: passed (stratified)** — the direction agrees with synthetic S11 at any resolvable dose; the 3× point is weak and relies on the dose curve together with the synthetic result.

---

## 6. G4: corner-case controls

- **R steps**: main-table r3x/r5x T0 vs kf_bias win −5.42% [−11.12,+0.28] (n.s.) / −8.43% [−14.86,−2.00] (p=0.018); ANEES_win drops from kf_bias 4.75 / 9.34 to T0 1.18 / 1.90; T0 fb 0.370 / 0.425 (detection acts). The dose curve (§5.2) gives a cleaner monotone conclusion.
- **Heavy tails (rheavy, t₃ unit variance, same variance as nominal)**: T0 −0.46%; oracle headroom 0.85% — the variance is unchanged and the gate "does no harm"; network tiers are instead +4.8–7.0% (more aggressive, worse), replicating "learned priors are harmful on heavy tails" from S4.
- **Per-axis heterogeneity (hstep, R variance (4,1,1))**: T0 −1.31% (n.s.), oracle (per-axis log r) headroom 5.87% — the scalar gate cannot use per-axis information; the oracle margin is left to per-axis methods; qualitatively consistent with synthetic H1/H2.

---

## 7. Side-by-side comparison with the synthetic round

| Phenomenon | Synthetic CV (n=20, 7 scenarios) | EuRoC ESKF (n=18, 7 scenarios + dose curves) | Agreement |
|---|---|---|---|
| Nominal gate fb | T0 0.061; all tiers ≤0.10 | T0 0.033; T1–T4 0.052–0.065; T8 0.100 | ✅ |
| Learned prior vs T0 (win) | all tiers TOST-equivalent at ±5%, no improvement | T1 +0.07% eq 1.00; T4 +1.23%; T8 +2.64% tendency to worsen | ✅ |
| Real transient differences | S9 −3.82%, S4 +5.45% | r5x drift −5.64%, rheavy drift +10.17% (Holm-significant, opposite signs) | ✅ (isomorphic, larger) |
| Gate's own benefit | steady state −1.0 to −3.8% | −0.95 to −3.24% (gate vs nogate) | ✅ |
| Gate hurts under Q drift | S11 (3×) +8.8%, oracle hr 1.4% | 3× +2.36% (weak, seed-unstable); dose 10× +6.67% (Holm-significant), oracle hr 2.39% | ✅ direction; magnitude depends on dose |
| Gain under R steps | S1/S9 improve, oracle hr 10–17% | 8× −12.15%, oracle hr 15.93% | ✅ |
| Heavy-tailed / per-axis | S4 networks worse in transient; H1/H2 parity | rheavy networks +4.8–7.0%; hstep T0 −1.3%, oracle hr 5.9% | ✅ |

---

## 8. Limitations (must be stated one by one in the paper)

1. **Single sequence MH_01**: only this sequence was available from the mirror; MH_03/V1_01 were not downloaded (official site blocked). Cross-sequence robustness is untested.
2. **Semi-real**: position measurements and all drifts are synthetic; initial conditions (p/v/q/bg) come from ground truth / offline alignment, not online initialization; "real deployment / online experiment" must not be claimed.
3. **Sample sharing**: the test set is 3 windows × 6 noise seeds with shared ground-truth trajectories, so there are only 3 effectively independent units (trajectory windows); n = 18 paired tests have limited power (the non-significant 3× point is an example; cluster-robust reanalysis is given in Supplementary Material S3b).
4. **q_scale = 1024**: to bring the nominal NIS to m = 3, the process noise is effectively inflated by ~1000× (absorbing unmodelled dynamics/alignment residuals); therefore the Q-drift injection baseline must be defined relative to the "calibrated nominal Q" (§2), which differs in meaning from the "true sensor Q" of the synthetic round and is made explicit in the Methods.
5. **Learned priors are supervised offline regressors** (labels = injected scales), unlike the closed-loop NLL training of the synthetic round; T8 over-fits the labels (training MSE 0.0146) and tends to worsen in closed loop — a property of this training scheme, not a claim about closed-loop training.
6. **Alignment/initialization residuals**: velocity-increment fit residuals 0.18–0.68 m/s per 0.5 s; the large gyro bias [−0.006, 0.021, 0.080] rad/s and the 2.79° gravity tilt are modelled, but unmodelled errors remain (the large q_scale is indirect evidence).
7. **ESKF simplifications**: no lever arm, no magnetometer/Earth rotation, first-order Euler discretization; W = 20 measurements (1 s block) matches the synthetic 1 Hz / 20 s block only in block count, not in physical duration.
8. **Statistical multiplicity**: the main-table T4 vs T0 used 7-scenario Holm; the G3 main-table q3x does not pass Holm; dose curves use within-family Holm (4 scenarios), and 10× passes (0.0034); the cluster-robust reanalysis is reported separately in Supplementary Material S3b.
9. **Q-injection amplitude**: the 10× injection corresponds to an additional 3·σ_ref ≈ 1.8 m/s²/sample of white noise (≈18% g), physically aggressive; it must be read as a "controlled perturbation limit", not as the EuRoC flight itself.

---

## 9. What this case supports

- **Supported**: the EuRoC semi-real case moves the synthetic negative result from a "linear CV toy" to "real IMU + 15-state ESKF"; G1/G2 are solid, G3 has a dose curve, G4 is consistent; the theoretical propositions in Supplementary Material S1 (with the §5.2 numerical validation) have a real-data counterpart in the dose curves of §5.2.
- **Quantitative claims** remain anchored on synthetic S11 (+8.8%, independent trajectories) and Proposition 3; the EuRoC dose curve is reported as a direction-consistent semi-real replication, not as statistically significant quantitative evidence (cluster-robust tests are underpowered with 3 clusters; see S3b).

---

## 10. Reproduction and products

```powershell
# 1) Download (already on disk: D:\trae-workspace\data\euroc\raw\MH_01_easy.bag, 2,673,818,914 B)
#    https://hf-mirror.com/datasets/kavehsgh/EuRoC_MAV_Dataset_Machine_Hall_Easy_01/resolve/main/MH_01_easy.bag
# 2) Extract IMU / Leica positions
python pilot/euroc_extract.py
# 3) Alignment and data checks (gravity tilt 2.79 deg, gyro bias, per-window R0/residuals)
python pilot/euroc_prep.py
# 4) Calibration + training + 7-scenario evaluation (staged, resumable)
python pilot/run_euroc_audit.py --stage cal
python pilot/run_euroc_audit.py --stage eval
# 5) Supplementary dose curves (R 2/3/5/8x, Q 2/3/5/10x)
python pilot/run_euroc_qcurve.py
# 6) Summary
python pilot/euroc_summary.py
```

| Product | Path |
|---|---|
| Raw/derived data | `D:\trae-workspace\data\euroc\raw\MH_01_easy.bag`; `processed\MH01_imu.npz`, `MH01_gt.npz`, `MH01_prep.npz` |
| Data checks | `results/euroc/prep_info.json` |
| Calibration/models | `results/euroc/ckpt_calib.json`; `models\T*_mlp_h*.pt` |
| Main results | `results/euroc/euroc_results.json`; `ckpt_eval_*.json` |
| Dose curves | `results/euroc/euroc_qcurve.json` |
| Code | `src/eskf.py`, `src/euroc_data.py`, `pilot/run_euroc_audit.py`, `pilot/run_euroc_qcurve.py` |

All paths are mirrored in the public repository https://github.com/shikeaidemuyiya/tk-sci-repro.

---

## 11. Multi-sequence extension (v2, 2026-12-18): four sequences, ten independent ground-truth-window clusters

To remove the single-sequence limitation of Sections 1–10, MH_02_easy, MH_03_medium and V1_01_easy were added to MH_01_easy, using the same semi-real ESKF protocol with two calibration windows and all remaining full 30-s windows as test clusters (six noise seeds per window; the test window, not the trial, is the analysis unit).

### 11.1 Data, windows and per-sequence calibration

| Sequence | Duration | Reference positions | Windows (cal / test) | Test clusters | q_scale | s_init | c0 | Nominal T0 fallback | Nominal ANEES_win |
|---|---|---|---|---|---|---|---|---|---|
| MH_01 | 184.1 s | Leica 19.6 Hz | 6 (W0–W2 / W3–W5) | 3 | 1024 | 2.00 | 3.104 | 0.033 | 1.38 |
| MH_02 | 152.0 s | Leica 19.6 Hz | 5 (W0–W1 / W2–W4) | 3 | 4096 | 2.00 | 3.027 | 0.008 | 1.04 |
| MH_03 | 135.0 s | Leica 19.6 Hz (gap-filled) | 4 (W0–W1 / W2–W3) | 2 | 4096 | 2.25 | 2.846 | 0.014 | 0.97 |
| V1_01 | 143.0 s | Vicon 100 Hz | 4 (W0–W1 / W2–W3) | 2 | 1024 | 2.00 | 3.015 | 0.052 | 0.93 |

- **MH_03 reference gaps.** Its Leica `/leica/position` stream has 46 gaps >0.2 s (23.8 s missing of 133 s). Positions were PCHIP-interpolated onto a uniform 51-ms grid before alignment (alignment residual 0.24–0.42 m/s per 0.5-s velocity increment); this is a disclosed preprocessing step.
- **Calibration.** `q_scale` was swept over {1, 4, 16, 64, 256, 1024, 4096} to match the monitor-only median block NIS to m = 3 (selected medians 3.02 for MH_02 at 4096 and 3.18 for MH_03 at the sweep boundary). `s_init`, split-half c0 and three threshold passes were re-estimated per sequence with the identical gate parameters.
- **Scenario scope.** New sequences evaluate `kf_bias`, T0 `gate_only`, and the drift-aware oracle for nom, qr, and the R/Q dose families (R 2/3/5/8×, Q 2/3/5/10×). The learned MLP tiers T1–T8 (and the G2 null test) remain MH_01-only and are disclosed as such.
- **Fetching.** The three additional bags were extracted selectively from the `GlowBond/EuRoC_MAV_Dataset` mirror zips over HTTP Range requests (`pilot/euroc_fetch_multiseq.py`); V1_01 ground truth uses `/vicon/firefly_sbx/firefly_sbx` (geometry_msgs/TransformStamped).

### 11.2 Pooled cluster-robust dose–response

Effect = cluster-level relative RMSE change of T0 vs. `kf_bias` in the win window (positive = gate worse); N = 10 clusters; two-sided exact sign-flip p (floor 2/2¹⁰ ≈ 0.002); Holm within each four-point family.

| Scenario | Cluster mean_rel | CI90 (df=9) | p_signflip | Holm | Same sign | Oracle headroom | Per-sequence means (MH01/MH02/MH03/V101) |
|---|---|---|---|---|---|---|---|
| R 2× | −3.16% | [−4.99, −1.33] | 0.0117 | 0.0117 | 9/10 | 4.74% | −0.2/−5.6/−4.8/−2.3 |
| R 3× | −6.14% | [−8.75, −3.53] | 0.0059 | 0.0117 | 9/10 | 8.95% | −4.4/−9.3/−7.2/−3.0 |
| R 5× | −12.76% | [−15.23, −10.30] | 0.0020 | 0.0078 | 10/10 | 14.79% | −9.5/−13.8/−14.9/−14.0 |
| R 8× | −14.26% | [−16.40, −12.11] | 0.0020 | 0.0078 | 10/10 | 18.18% | −12.2/−13.9/−16.6/−15.7 |
| Q 2× | −0.68% | [−2.43, +1.06] | 0.4844 | 0.8281 | 6/10 | 0.05% | +0.7/−2.8/+0.1/−0.5 |
| Q 3× | −0.63% | [−1.96, +0.71] | 0.4141 | 0.8281 | 7/10 | −0.84% | −0.1/−0.9/−0.3/−1.4 |
| Q 5× | +3.08% | [+1.70, +4.46] | 0.0059 | 0.0176 | 9/10 | 0.37% | +2.4/+2.7/+6.1/+1.7 |
| Q 10× | +5.28% | [+3.16, +7.39] | 0.0020 | 0.0078 | 10/10 | 0.98% | +6.7/+5.9/+4.6/+2.8 |

Other pooled endpoints: nom −2.77% [−4.13, −1.41] (p_signflip 0.0078, 8/10), qr −4.52% [−7.50, −1.54] (p 0.0195, 9/10).

**Interpretation.** The R family improves monotonically on all four sequences and approaches the oracle (headroom 4.74% → 18.18%); the Q family is null at 2–3× and degrades at 5× and 10×, with oracle headroom ≤1.0% at every dose. All four per-sequence cluster means have the same sign at Q 5–10× and R 2–8×. On MH_01, T4_gate and T0 differ by ≤±0.75% on the same dose experiments, so learned priors alter neither regime. This confirms Proposition 3 and synthetic S11 (+8.8%) with cluster-robust evidence on real IMU data; the earlier MH_01-only cluster reanalysis (3 clusters, Q 10× p = 0.169) was underpowered by construction.

### 11.3 Updated limitations and reproduction

The single-sequence limitation (Section 8 item 1) is superseded by the four-sequence study; remaining limitations are: semi-real position measurements and drifts; MH_03 reference gaps filled by PCHIP; per-sequence `q_scale` values up to the sweep boundary (4096) and Q injections relative to the calibrated nominal Q; learned tiers and G2 evaluated on MH_01 only; MH_01 ANEES still above [0.8, 1.2] while MH_02/MH_03/V1_01 are in band (1.04/0.97/0.93). Full cluster values are tabulated in Supplementary Material S3b.

```powershell
python pilot/euroc_fetch_multiseq.py      # selective download of MH_02 / MH_03 / V1_01 bags
python pilot/euroc_extract.py --bag ... --name MH02   # likewise MH03, V101
python pilot/euroc_prep_multiseq.py --seq MH02        # gap-filling, alignment, per-sequence windows
python pilot/euroc_multiseq.py --seq MH02             # calibration + evaluation (resumable)
python pilot/euroc_multiseq_cluster.py                # pooled cluster analysis -> euroc_multiseq.json / report
```

All new results are in `results/euroc/euroc_multiseq.json`, `results/euroc/multiseq/{SEQ}/`, and the plots read them via `pilot/make_figures.py`.
