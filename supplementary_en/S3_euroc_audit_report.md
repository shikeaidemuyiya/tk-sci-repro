# EuRoC semi-real ESKF audit report (four sequences: MH_01, MH_02, MH_03, V1_01)

> Version: v2 (four-sequence update) | Date: 2026-12-18 | Supersedes the single-sequence version of 2026-12-16.
> Nature: **semi-real** — the IMU streams are the real EuRoC recordings; the position measurements are reference positions plus controlled synthetic noise/drifts. This material must not be described as "real-world validation" or "online deployment".
> Data/results: `results/euroc/multiseq/{MH02,MH03,V101}/`, `results/euroc/euroc_multiseq.json`; MH_01 from `results/euroc/euroc_results.json`, `euroc_qcurve.json`, `ckpt_eval_*.json`.
> Scripts: `pilot/euroc_fetch_multiseq.py`, `euroc_extract.py`, `euroc_prep_multiseq.py`, `euroc_multiseq.py`, `euroc_multiseq_cluster.py`, `pilot/run_euroc_audit.py`, `run_euroc_qcurve.py`.
> Cluster-level details are tabulated in Supplementary Material S3b; the main manuscript Table 4 reports the MH_01 learned-tier main table.

---

## 0. Summary of findings

**Across four EuRoC sequences (MH_01_easy, MH_02_easy, MH_03_medium, V1_01_easy) and 10 independent ground-truth-window clusters, the semi-real 15-state ESKF study confirms the synthetic/theoretical conclusions cluster-robustly:**

| Criterion | Result | Verdict |
|---|---|---|
| G1 nominal gate calibration | Per-sequence nominal T0 fallback 0.033 / 0.008 / 0.014 / 0.052 (MH_01/MH_02/MH_03/V1_01; all ≤0.10); mild 0.031–0.092, severe 0.002–0.020. ANEES_win 1.38 / 1.04 / 0.97 / 0.93 (three new sequences inside [0.8, 1.2]; MH_01 remains above). Learned tiers on MH_01: T1/T3/T4 fallback 0.052–0.065, T8 0.100 borderline; ANEES 1.23–1.35 | **Passed** (false-alarm calibration everywhere; covariance band on 3/4 sequences) |
| G2 learned prior vs. T0 (MH_01 only) | Win window vs. T0: T1 +0.07% (eq@5% 1.00), T3 +1.09% (0.83), T4 +1.23% (0.83), T8 +2.64% (0.33); no scenario shows a ≥5% significant improvement; transient/drift differences have opposite signs (r5x drift T4 −5.64%, rheavy drift +10.17%, both Holm-significant); gate vs. nogate −0.95 to −3.24% | **Passed** |
| G3 Q/R dose–response (pooled 10 clusters) | R 2/3/5/8×: −3.16% / −6.14% / **−12.76%** / **−14.26%** (Holm 0.0117 / 0.0117 / 0.0078 / 0.0078); Q 2/3/5/10×: −0.68% / −0.63% / **+3.08%** / **+5.28%** (Holm 0.8281 / 0.8281 / 0.0176 / 0.0078; 10/10 clusters same sign at 10×); Q-drift oracle headroom ≤1.0% at every dose; all four sequences share the same sign at Q 5–10× and R 2–8× | **Passed (cluster-robust)** |
| G4 corners (MH_01 only) | R step r3x/r5x T0 vs. kf_bias negative; heavy-tail T0 −0.46%, oracle headroom 0.85%; per-axis hstep T0 −1.31% (n.s.), oracle headroom 5.87% | **Replicated (MH_01)** |

**Key change from v1.** In v1, MH_01 contributed only 3 clusters: Q 10× was positive at trial level ($n=18$) but non-significant cluster-robustly (p=0.169; exact sign-flip floor 0.25). Adding MH_02 (3 test clusters), MH_03 (2) and V1_01 (2) raises the number of independent clusters to **N=10**, lowers the sign-flip floor to $2/2^{10}\approx0.002$, and resolves the Q-dose question: Q 5× and Q 10× are now significant after family-wise Holm correction, while the 2–3× Q region is null, exactly as the dose-stratified synthetic result predicts.

---

## 1. Data, sequences and semi-real boundary

### 1.1 Sources and preprocessing

- **EuRoC sequences [23]**: MH_01_easy (IMU duration 184.1 s), MH_02_easy (152.0 s), MH_03_medium (135.0 s), V1_01_easy (145.6 s). Each has `/imu0` at 200 Hz (sensor_msgs/Imu).
- **Reference positions**: `/leica/position` (geometry_msgs/PointStamped, ≈19.6 Hz) for MH_01/MH_02/MH_03; `/vicon/firefly_sbx/firefly_sbx` (geometry_msgs/TransformStamped, 100 Hz) for V1_01. Both are real reference trajectories from the dataset.
- **Download**: the official ETH site was unreachable from our network. MH_01 came from the `hf-mirror.com` dataset `kavehsgh/EuRoC_MAV_Dataset_Machine_Hall_Easy_01`; MH_02, MH_03 and V1_01 were extracted selectively from the zips of `GlowBond/EuRoC_MAV_Dataset` over HTTP Range requests (`pilot/euroc_fetch_multiseq.py`).
- **MH_03 reference gaps**: the Leica ground truth of MH_03 has **46 gaps >0.2 s, missing 23.8 s** of its 133.4-s reference span. Its positions were PCHIP-interpolated onto a uniform 51-ms grid before alignment; alignment residuals after filling are 0.24–0.42 m/s per 0.5-s velocity increment (comparable to MH_02/V1_01, 0.07–0.26 m/s).

| Sequence | IMU duration | Reference stream | Fitted gyro bias (rad/s) | Gravity tilt from −z | Alignment residual (0.5-s VI, m/s) |
|---|---|---|---|---|---|
| MH_01 | 184.1 s | Leica 19.6 Hz | [−0.006, 0.021, 0.080] | 2.79° | 0.18–0.68 |
| MH_02 | 152.0 s | Leica 19.6 Hz | [−0.004, 0.021, 0.078] | 4.85° | 0.18–0.43 |
| MH_03 | 135.0 s | Leica 19.6 Hz (PCHIP gap-filled) | [0.007, 0.021, 0.074] | 1.02° | 0.24–0.42 |
| V1_01 | 145.6 s | Vicon 100 Hz | [−0.007, 0.022, 0.079] | 1.14° | 0.08–0.11 |

### 1.2 Semi-real boundary (must be reproduced in any derivative description)

- **Real**: raw three-axis gyroscope + accelerometer streams (200 Hz) and the reference positions (Leica/Vicon).
- **Synthetic**: position measurement = reference position + Gaussian noise ($\sigma=0.05$ m at 20 Hz, one update per five 100-Hz IMU grid points); all drift scenarios (R step/dose, heavy-tail, per-axis, Q injection); trial initial conditions; the 30-s window partitioning.
- **Initial conditions** (common known information to every method): position/velocity from reference interpolation/smoothing; attitude from a per-window velocity-increment fit; gyro bias from a global fit; accelerometer bias zero. This is an offline semi-real setup, **not online initialization**.

---

## 2. Filter, gate, calibration and split protocol

### 2.1 ESKF and noise calibration

- **ESKF**: 15-state error state $[\delta p,\delta v,\delta\theta,\delta b_g,\delta b_a]$, quaternion nominal state, Euler discretization, position measurement $H=[I_3\ 0\dots]$, Joseph covariance update and error reset. A synthetic 3D self-test gives NIS mean ≈2.8 and ANEES ≈0.94.
- **Base Q**: standard EuRoC/VINS densities (acc 2.0e-3 m/s²/√Hz, gyr 1.6968e-4, acc_w 3.0e-3, gyr_w 1.9393e-5), multiplied by a **per-sequence calibrated `q_scale`**. The sweep {1, 4, 16, 64, 256, 1024, 4096} selected the value whose monitor-only median block NIS is closest to $m=3$:

| Sequence | q_scale | Median block NIS at selection | s_init | c0 | Gate thresholds [hi1, hi2, lo1, lo2] |
|---|---|---|---|---|---|
| MH_01 | 1024 | 3.057 | 2.00 | 3.104 | [1.156, 1.561, 0.953, 1.409] |
| MH_02 | 4096 | 3.016 | 2.00 | 3.027 | [1.331, 2.230, 1.089, 1.604] |
| MH_03 | 4096 (sweep boundary) | 3.177 | 2.25 | 2.846 | [2.660, 6.419, 0.993, 1.283] |
| V1_01 | 1024 | 2.986 | 2.00 | 3.015 | [1.216, 1.842, 0.999, 1.347] |

- **Semantics of `q_scale`**: the nominal Q used by every method is ≈1,000–4,000× the nominal VINS density; the large factor absorbs unmodelled dynamics/alignment residuals and is shared preprocessing. All Q injections are defined **relative to this calibrated nominal Q**: $\sigma_{\text{ref}}=\sqrt{q_{\text{scale}}}\,\sigma_{\text{acc}}/\sqrt{dt}$ is ≈0.64 m/s² per sample at `q_scale=1024` and ≈1.28 m/s² at 4096; a 10× Q injection adds ≈1.8–3.8 m/s² per-sample white noise (≈18–39% g), a controlled perturbation limit, not nominal flight noise. The calibration is applied identically to every method and leaves relative comparisons unchanged.
- **Nominal measurement covariance**: $R_0 = 0.5\,\sigma^2 = 0.00125$ m² (symmetric with the synthetic R0 = 0.5 R_true).

### 2.2 Gate and calibration

- **Gate**: `BlockConformalGate(m=3, W=20, α₁=0.10, α₂=0.02, k_persist=2, h_recover=2, η=0.5, burn_in=1)`; split-half $c_0$ (half-A calibration trials), thresholds on half B, three passes; burn-in blocks are also removed from calibration statistics.
- **Fair zero-parameter calibration**: for each sequence, search $s_{\text{init}}\in\{1.0,\dots,2.5\}$ so monitor-only median block NIS ≈ m=3, then refit c0 and thresholds; results in the calibration table above.
- **Learned prior (MH_01 only)**: `MLPPriorDim(L=20, m=3)` outputs log q (1) + log r (3) from whitened innovation history; supervised offline regression on 48 MH_01 calibration-window trials (12 nominal + 36 random drift/per-axis/Q), 27,840 samples, labels = injected true log scales relative to R0, AdamW 120 epochs. Hidden sizes T1/T3/T4/T8 = 8/32/64/256. This differs from synthetic closed-loop NLL training (disclosed limitation). New sequences evaluate `kf_bias`, T0 `gate_only`, and the drift-aware oracle only.

### 2.3 Windows, trials and cluster inference

- **Windows**: 30-s non-overlapping windows. MH_01: six windows, W0–W2 calibration/training and W3–W5 test (3 clusters). New sequences: two calibration windows then all remaining full windows for test: MH_02 W0–W1 cal, W2–W4 test (3 clusters); MH_03 and V1_01 W0–W1 cal, W2–W3 test (2 clusters each). Total **10 independent ground-truth-window clusters**.
- **Trials**: six noise seeds per test window (60 pooled trials per scenario); seeds within a window share one reference trajectory, so the window is the independent unit. Drift onset $t=15$ s; metric windows trans [15,17) s, drift [15,30) s, win [17,18) s, full [1,30) s; ANEES = position error / 3×3 position block of P / 3.
- **Inference**: per-window mean over six seeds; exact two-sided sign-flip p over N clusters (floor $2/2^N$; 0.002 for N=10); cluster t interval with df=N−1 (9 pooled); cluster bootstrap CI90 descriptive only; Holm correction within each four-point dose family. Trial-level n=18 tests are not used for inference.

### 2.4 Scenarios and oracles

- **Main-table scenarios (MH_01 learned tiers)**: nom, r3x, r5x, rheavy ($t_3$ unit variance), hstep (per-axis R ×(4,1,1)), q3x, qr; oracles use true log q / log r: nom (0, log 2); r{S}× (0, log(2S)); q{S}× (log S, log 2); qr (log 3, log 6); rheavy (0, log 2); hstep (0, [log 8, log 2, log 2]).
- **Dose–response (all sequences)**: R family S∈{2,3,5,8}, Q family S∈{2,3,5,10}; independent deterministic seeds per sequence; new sequences evaluate kf_bias, T0 and oracle. MH_01 dose experiments use new noise seeds relative to its main table (`euroc_qcurve.json`).

---

## 3. Results

### 3.1 G1: nominal gate calibration across four sequences

Per-sequence nominal statistics (522 MH_01 blocks = 18 trials × 29 decision blocks; analogous for other sequences):

| Sequence | T0 fallback (severe+recovery) | T0 mild | T0 severe | T0 ANEES_win | Learned-tier fallback (MH_01 only) |
|---|---|---|---|---|---|
| MH_01 | 0.033 | 0.079 | 0.013 | 1.38 | T1 0.065, T3 0.052, T4 0.063, T8 0.100 |
| MH_02 | 0.008 | 0.031 | 0.002 | 1.04 | – |
| MH_03 | 0.014 | 0.052 | 0.009 | 0.97 | – |
| V1_01 | 0.052 | 0.092 | 0.020 | 0.93 | – |

False-alarm calibration passes on every sequence (fallback ≤ 0.10), with mild/severe close to the nominal 0.10/0.02. Covariance consistency is separate: ANEES_win drops sharply from the over-confident kf_bias baseline (2.51 on MH_01; analogous large values on the new sequences) to 0.93–1.38; MH_02/MH_03/V1_01 fall inside [0.8, 1.2], whereas MH_01 remains above (learned tiers 1.23–1.35). G1 is therefore passed for false-alarm calibration everywhere and for covariance calibration on three of four sequences.

### 3.2 G2: learned priors add no steady-state gain (MH_01)

The MH_01 learned-tier main table is reported in the main manuscript (Table 4); the complete per-trial statistics are in `euroc_results.json`. Summary: win-window equivalence at ±5% holds for T1 (mean +0.07%), T3 (+1.09%) and T4 (+1.23%), and fails only for T8 (+2.64%) because T8 shows a tendency to worsen (rheavy +7.00%, qr +4.42% trial-level; not Holm-significant or borderline). No scenario shows a ≥5% significant improvement by any tier. Transient/drift windows show real opposite-signed differences: T4 vs. T0 on r5x drift −5.64% [−7.52,−3.76] and on rheavy drift +10.17% [+4.92,+15.42] (both Holm < 0.001), mirroring synthetic S9/S4. The gate itself improves RMSE relative to the same ungated network by −0.95% to −3.24% (win window, gate vs. nogate). Conclusion G2 is unchanged: the gate is useful, the learned prior adds no steady-state information.

### 3.3 G3: Q/R dose–response on four sequences (pooled 10 clusters)

**Table S3-2.** Pooled cluster-level dose–response (win window, T0 vs. kf_bias; positive = gate worse; N = 10 clusters; six seeds per cluster):

| Family | S | Cluster mean_rel | Cluster CI90 (df=9) | p_signflip | Holm(4) | Same sign | Oracle headroom | Per-sequence means (MH01/MH02/MH03/V101) |
|---|---|---|---|---|---|---|---|---|
| R | 2 | −3.16% | [−4.99, −1.33] | 0.0117 | 0.0117 | 9/10 | 4.74% | −0.2/−5.6/−4.8/−2.3 |
| R | 3 | −6.14% | [−8.75, −3.53] | 0.0059 | 0.0117 | 9/10 | 8.95% | −4.4/−9.3/−7.2/−3.0 |
| R | 5 | −12.76% | [−15.23, −10.30] | 0.0020 | 0.0078 | 10/10 | 14.79% | −9.5/−13.8/−14.9/−14.0 |
| R | 8 | −14.26% | [−16.40, −12.11] | 0.0020 | 0.0078 | 10/10 | 18.18% | −12.2/−13.9/−16.6/−15.7 |
| Q | 2 | −0.68% | [−2.43, +1.06] | 0.4844 | 0.8281 | 6/10 | 0.05% | +0.7/−2.8/+0.1/−0.5 |
| Q | 3 | −0.63% | [−1.96, +0.71] | 0.4141 | 0.8281 | 7/10 | −0.84% | −0.1/−0.9/−0.3/−1.4 |
| Q | 5 | +3.08% | [+1.70, +4.46] | 0.0059 | 0.0176 | 9/10 | 0.37% | +2.4/+2.7/+6.1/+1.7 |
| Q | 10 | +5.28% | [+3.16, +7.39] | 0.0020 | 0.0078 | 10/10 | 0.98% | +6.7/+5.9/+4.6/+2.8 |

Other pooled endpoints: nom −2.77% [−4.13, −1.41] (p_signflip 0.0078; 8/10 clusters); qr −4.52% [−7.50, −1.54] (p_signflip 0.0195; 9/10 clusters). All per-sequence cluster means share the same sign at Q 5–10× and R 2–8×. On MH_01, T4_gate vs. T0 differs by ≤±0.75% on the same dose curves, so learned priors alter neither regime.

**Interpretation.** The R family improves monotonically on every sequence and approaches the oracle (headroom 4.74% → 18.18%); the Q family is null at 2–3× and degrades at 5× and 10× (Holm-significant, 9/10 and 10/10 clusters), while the oracle headroom remains ≤1.0% at every dose. This is the exact signature predicted by Proposition 3 (Supplementary Material S1): the gate sees elevated NIS, cannot distinguish Q from R, amplifies R and lowers the gain when the optimal gain should rise; even the correct Q prior cannot recover a scalar R-only filter. The Q 2–3× null point matches synthetic S11's 3× instability in the main table, which is why the manuscript stratifies by dose.

### 3.4 G4: corner cases (MH_01 main table)

- **R steps**: T0 vs. kf_bias on r3x/r5x is negative cluster-robustly (r5x cluster mean −12.95/−13.63/+1.29% per window, 2/3 negative; p=0.225 at 3 clusters) and strongly negative in the 4-sequence dose curve (−12.76% and −14.26%, 10/10 clusters at 5×/8×). ANEES_win drops from 4.75/9.34 (kf_bias) to 1.18/1.90 (T0).
- **Heavy tails (rheavy)**: T0 −0.46%, oracle headroom 0.85% (variance unchanged; gate does no harm); learned tiers are +4.8–7.0% (trial-level trend, Holm 0.054–0.125), directionally consistent with synthetic S4.
- **Per-axis hstep**: T0 −1.31% (n.s.), oracle headroom 5.87%; a scalar gate cannot exploit per-axis information, consistent with synthetic H1/H2.

---

## 4. Limitations

1. **Semi-real**: real IMU and reference positions are used, but position measurements and all drift injections are synthetic; initial states come from reference data and offline alignment, and are shared by all methods. This is not online or fully real validation.
2. **MH_03 reference gaps**: 46 gaps >0.2 s totaling 23.8 s of the 133.4-s reference span, filled by PCHIP interpolation to 51 ms; true motion inside long gaps may be smoothed.
3. **`q_scale` sweep boundary**: MH_02 and MH_03 select 4096, the upper end of the sweep, with medians 3.016 and 3.177; nominal Q is ≈1,000–4,000× the VINS density, and all Q injections are relative to this calibrated nominal Q. The 10× Q injection (≈1.8–3.8 m/s² per-sample noise, ≈18–39% g) is a controlled perturbation limit, not flight noise.
4. **Learned tiers and G2 on MH_01 only**: new sequences evaluate `kf_bias`, T0 and oracle only; the learned prior uses supervised offline regression rather than closed-loop NLL training. Upward of this, the main-table MH_01 endpoints have only 3 clusters and remain directional; the 4-sequence dose analysis is the confirmatory cluster-robust evidence.
5. **Covariance band**: MH_01 ANEES_win remains above [0.8, 1.2] (1.23–1.38); the three new sequences are inside the band (0.93–1.04).
6. **Q injection semantics**: EuRoC shows that the failure asymmetry occurs for controlled Q/R perturbations on real inertial trajectories; it does not establish that such Q drifts occur in nominal flight.

---

## 5. Reproduction and relation to other supplementary files

```powershell
# 1) Selective download of the three additional bags (HTTP Range from GlowBond mirror zips)
python pilot/euroc_fetch_multiseq.py
# 2) Extract IMU + reference positions (example MH02; likewise MH03, V101)
python pilot/euroc_extract.py --bag D:\trae-workspace\data\euroc\raw\MH_02_easy.bag --name MH02
# 3) Preparation: gyro-bias fit, alignment, windows, MH03 PCHIP gap filling
python pilot/euroc_prep_multiseq.py --seq MH02
# 4) Calibration + evaluation (resumable per sequence/scenario)
python pilot/euroc_multiseq.py --seq MH02
# 5) Pooled cluster analysis -> euroc_multiseq.json / euroc-audit-report-v2.md
python pilot/euroc_multiseq_cluster.py
```

- **S3b** (`S3b_euroc_multiseq_cluster`) gives the complete cluster-level tables: per-sequence calibration (Table B1), pooled dose–response including cluster bootstrap and cluster t p-values (B2), per-sequence means (B2b), other scenarios (B3), and all 10 raw cluster values per dose (B4).
- **S1** provides the theoretical propositions and numerical validation; **S2** provides the complete synthetic appendix tables (A1–A12).
- The main manuscript reports the MH_01 learned-tier main table (Table 4), the pooled four-sequence dose table (Table 3), and Figure 4 (pooled cluster dose–response with df=9 CI90 and per-sequence lines).
- All data and code are mirrored in https://github.com/shikeaidemuyiya/tk-sci-repro.
