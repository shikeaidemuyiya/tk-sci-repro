# Theoretical note: non-identifiability of Q/R drift from block-averaged innovation statistics and the failure direction of scalar R-only gates

> Date: 2026-12-16 | Nature: propositions under restricted assumptions + numerical validation (not a general theorem)
> Verification script: `pilot/verify_qr_invariance.py`
> Verification results: `results/hardening/qr_invariance.json`
> Cross-checks: synthetic hardening scenarios S10/S11 (synthetic main table, Table 1), EuRoC semi-real dose–response (Supplementary Material S3, §5.2)
> Positioning: provides a provable restricted version of contribution C3 ("Q/R non-identifiability and the gate failure mechanism"); explains why a gate that observes only block-mean innovation statistics and acts only on R **actively degrades** performance under Q drift (rather than merely "failing to help").

---

## 1. Setting (deliberately modest)

- **Model**: linear-Gaussian filtering. Scalar results are stated for the minimal model
  $$x_{k+1}=x_k+w_k,\quad w_k\sim\mathcal N(0,q_t),\qquad y_k=x_k+v_k,\quad v_k\sim\mathcal N(0,r_t);$$
  the multivariate formulation of Proposition 1 is given in matrix form.
- **Filter**: runs in steady state with nominal parameters $(q_f,r_f)$ (scalar constant gain $K$). The true parameters $(q_t,r_t)$ may differ from nominal.
- **Gate observation**: block-averaged normalized innovation squared (NIS)
  $$T_b=\frac{1}{W}\sum_{k\in b} d_k,\qquad d_k=\nu_k^\top S_f^{-1}\nu_k,$$
  where $\nu_k=y_k-H\hat x_{k|k-1}$ and $S_f=HP_{\text{pred}}H^\top+R_f$ is the predicted innovation covariance used by the filter itself. The gate decision (ok / mild / severe / recovery) **depends only** on $\{d_k\}$, its block mean $T_b$, the calibrated $c_0$ and the quantile thresholds.
- **Gate action**: a scalar multiplier applied only to $R$, $R\leftarrow cR$ ($c>0$); **$Q$ is not changed**. Here $c$ is `scale_mult` in the code (`lr_use = log(mult)`, R is multiplied by `mult`).

> Limitations. A real ESKF is 15-dimensional, non-linear, non-stationary and uses finite blocks (W = 20 measurements). The propositions below hold strictly only under the restricted setting above; extrapolating them to an ESKF is a **directional hypothesis** tested empirically on the EuRoC dose–response curves (§5), not a general theorem.
>
> **Relation to classical results (novelty positioning)**: that innovation statistics alone cannot identify Q and R simultaneously is a classical limitation of adaptive filtering (Mehra 1970; Sage & Husa 1969). The increment of this note is not the discovery of non-identifiability, but: (a) an explicit observational equivalence under the specific architecture "conformal block gate on block-averaged NIS + scalar R multiplier" (Proposition 2); (b) a proof that under Q drift the action direction of this architecture is opposite to the optimal gain direction and yields a strictly actively degrading region (Proposition 3); (c) dose–response evidence delineating the applicable and failing regions. Note two distinct "common scalings": **Proposition 1 = common scaling of the filter-assumed parameters** ($(Q_f,R_f,P_0)\to\alpha(\cdot)$, $d\to d/\alpha$); **Proposition 3(iii) = common scaling of the true model** ($(q_t,r_t)=\alpha(q_f,r_f)$ with the filter still using nominal parameters, NIS inflated by $\alpha$). These go in opposite directions and must not share the same symbol.

---

## 2. Proposition 1: common-scale invariance of the filter parameters (filter behaviour depends only on Q/R)

**Proposition 1 (filter-parameter common scaling).** If the **filter-assumed** parameters are scaled as $(Q,R,P_0)\to(\alpha Q,\alpha R,\alpha P_0)$ ($\alpha>0$) while the measurement sequence is unchanged, then for all $k$:
$$P_{\text{pred},k}\to \alpha P_{\text{pred},k},\quad S_k\to \alpha S_k,\quad K_k\ \text{unchanged},\quad \nu_k\ \text{unchanged},\quad d_k\to d_k/\alpha .$$

*Proof.* By induction on $k$. At $k=0$, $P_{\text{pred}}=FP_0F^\top+Q$ scales by $\alpha$, hence $S=HP_{\text{pred}}H^\top+R$ scales by $\alpha$, and $\alpha$ cancels in $K=P_{\text{pred}}H^\top S^{-1}$; $\hat x_{\text{pred}}$ and $K$ are unchanged, so $\nu$ is unchanged. Update: $P=(I-KH)P_{\text{pred}}(I-KH)^\top+KRK^\top$ also scales by $\alpha$, completing the induction. $\square$

**Implications**:
1. The estimator (gain $K$ and state trajectory) "sees" only the relative proportion of $Q$ and $R$; jointly scaling $(Q,R)$ leaves the gain unchanged.
2. But NIS is normalized by the filter's own $S$, so a common scaling by $\alpha$ scales $d_k$ by $1/\alpha$. That is: **innovation statistics mix "common scale" and "ratio mismatch" into one scalar**; an elevated NIS does not imply a mis-calibrated $Q/R$ ratio.

**Numerical validation (V1, repository CV model, T=200, α=0.25…16)**: `max|ΔK| = 0`, `max|Δν| = 0`, `max|α·d − d₀|/d₀ = 0` (all 0.00e+00 in the V1 table; see `qr_invariance.json`).

---

## 3. Proposition 2: block-averaged NIS cannot distinguish Q drift from R drift (scalar steady state)

**Proposition 2.** In the scalar steady-state setting, with filter gain fixed at $K$ (nominal parameters $q_f,r_f$) and true parameters $(q_t,r_t)$, the steady-state innovation variance is
$$v \;=\; \mathbb E[\nu_k^2]\;=\; P_{\text{true,pred}}+r_t \;=\; \frac{q_t+2K\,r_t}{K(2-K)},$$
so the expected block-averaged NIS is
$$\mathbb E[T_b]\;=\;\frac{v}{S_f}\;=\;\frac{q_t+2K\,r_t}{K(2-K)\,S_f},$$
which **depends only on the linear combination $L=q_t+2K r_t$**. Hence, for any $s>1$, the pure Q drift $(q_t,r_t)=(s q_f,r_f)$ and the pure R drift
$$(q_t',r_t')=\Big(q_f,\; r_f+\frac{(s-1)q_f}{2K}\Big)$$
produce **exactly the same** $\mathbb E[T_b]$ (both sit at the same mean level of $\{T_b\}$); on the observation side the gate cannot tell whether Q or R changed.

*Derivation.* Under fixed gain $K$, the true prior error variance satisfies $P_{\text{true,pred}}=(1-K)^2P_{\text{true,pred}}+K^2 r_t+q_t$, giving $P_{\text{true,pred}}=\dfrac{K^2 r_t+q_t}{1-(1-K)^2}=\dfrac{K^2 r_t+q_t}{K(2-K)}$; adding $r_t$ yields $v=\dfrac{q_t+K^2 r_t+K(2-K)r_t}{K(2-K)}=\dfrac{q_t+2K r_t}{K(2-K)}$. Equating $L$ gives the equivalent pure R drift ($r_t'>r_f>0$, admissible). $\square$

**Numerical validation (V1b, q_f=r_f=1, K=0.618)**:

| Actual drift | Equivalent pure-R drift r_t′ | E[T] (Q drift) | E[T] (equiv. R drift) | Optimal gain K\* (Q drift) | Nominal K | Optimal gain K\* (equiv. R drift) |
|---|---|---|---|---|---|---|
| Q 3× | 2.618 | 1.894 | 1.894 | 0.791 | 0.618 | 0.456 |
| Q 10× | 8.281 | 5.025 | 5.025 | 0.916 | 0.618 | 0.292 |

**Two necessary caveats**:
- The non-identifiability above concerns **block-averaged NIS (first-order/variance-level statistics)**, which is all the observation this gate uses. A stronger detector exploiting innovation **autocorrelation** (lagged covariance) could in principle separate $(q_t,r_t)$ in the scalar steady state (the Jacobian of $\mathbb E[\nu^2]$ and $\operatorname{Cov}(\nu_{k+1},\nu_k)$ w.r.t. $(q_t,r_t)$ is non-zero); the standard NIS block gate does not perform this test, so "non-identifiable" is restricted to this gate observation, not "the data contain no information at all".
- We claim only the scalar/steady-state/fixed-gain form. The multivariate structure differs, but the two design constraints — the gate sees only block-mean NIS, and the correction only moves R — are identical.

---

## 4. Proposition 3: failure direction — under Q drift, "amplify R" is opposite to the optimal direction and actively degrades

**Proposition 3.** In the scalar steady state, the optimal gain for true parameters $(q_t,r_t)$ is $K^\*(q_t,r_t)=\dfrac{P^\*}{P^\*+r_t}$, where $P^\*=\frac12\big(q_t+\sqrt{q_t^2+4q_t r_t}\big)$. Then $K^\*$ is strictly increasing in $q_t$ and strictly decreasing in $r_t$. Consequently:

1. **Q drift** ($q_t>q_f$, $r_t=r_f$): the optimal direction is $K$ **increasing**; but the gate, upon observing $T_b>c_0$, always amplifies $R$ ($c>1$), so $K$ **decreases** — the opposite direction. Moreover, since with nominal $r_f=r_t$ the gain $K_f$ is already optimal for this $r$ under an unbiased structure, increasing $c$ moves the filter **strictly away** from the optimum: for any $c>1$ the steady-state posterior error variance becomes strictly worse (numerical table: $q_t=10q_f$, $c=1\to2\to4$ gives RMSE $1.468\to1.915\to2.481$). This is the **actively degrading region**.
2. **Opposite direction under the equivalent interpretation**: the same observation, interpreted as an "equivalent pure R drift", has optimal gain $K^\*(q_f,r_t')=0.292<K_f=0.618$; amplifying $R$ is exactly the right direction there. The gate cannot tell which interpretation holds, so under Q drift it "applies the wrong correction by the right rule".
3. **Common scaling of the true model does not mean "should move R" either** (true-model common scaling; opposite to Proposition 1 and must be kept distinct): when $(q_t,r_t)=(\alpha q_f,\alpha r_f)$ while the filter still uses nominal parameters, $K^\*(\alpha q_f,\alpha r_f)=K_f$, so the optimal action is $c=1$ (do nothing); yet NIS is inflated by a factor $\alpha$ (not $1/\alpha$ as in Proposition 1), the gate still triggers and amplifies $R$ — table row $q10\_r10$: $c=1$ gives the optimal RMSE 2.486, $c=2$ worsens it to 2.582.
4. **R drift** ($q_t=q_f$, $r_t>r_f$): the optimal direction is precisely $K$ decreasing = amplifying $R$, the gate moves in the right direction → applicable region (table row $q1\_r3$: $c=1\to2\to4$ gives RMSE $1.230\to1.155\to1.148$).

**Numerical validation (V2, scalar steady-state posterior RMSE; `*` = best c on that row's grid)**:

| True (q/r) | c=0.25 | c=0.5 | c=1 | c=2 | c=4 | Best c | Meaning |
|---|---|---|---|---|---|---|---|
| q1_r1 (nominal) | 0.859 | 0.809 | **0.786\*** | 0.816 | 0.913 | 1 | No action is right |
| q1_r3 (R drift) | 1.467 | 1.345 | 1.230 | 1.155 | **1.148\*** | >1 | Amplifying R is right (applicable region) |
| q1_r10 (R drift) | 2.665 | 2.419 | 2.155 | 1.915 | **1.737\*** | >1 | Amplifying R is right |
| q3_r1 (Q drift) | **0.893\*** | 0.900 | 0.980 | 1.155 | 1.420 | <1 | Gate moves opposite (c>1 strictly worse) |
| q10_r1 (Q drift) | **1.005\*** | 1.162 | 1.468 | 1.915 | 2.481 | <1 | Same, amplified |
| q10_r10 (common inflation) | 2.716 | 2.559 | **2.486\*** | 2.582 | 2.888 | 1 | NIS rises but optimally R should not move |

Additional remark: for $q10\_r1$, even tuning the R-only multiplier to the grid-best $c=0.25$ (RMSE 1.005) remains worse than the full oracle (the optimal filter with true $q=10q_0,r=r_0$ has RMSE $=\sqrt{K^\* r}=0.957$) — "only changing R" alone cannot recover the Q information; yet the gate moves in the opposite direction ($c>1$).

**NIS expectation table (V2, same grid, verifying that both Q↑ and R↑ raise NIS)**:

| True (q/r) | E[T] at c=1 |
|---|---|
| q1_r1 | 1.000 |
| q1_r10 | 5.975 |
| q10_r1 | 5.025 |
| q10_r10 | 10.000 |

**V3 Monte Carlo check** (n=4000, T=400): q10_r1 MC 5.024 vs analytic 5.025; q1_r10 MC 5.964 vs 5.975; q10_r10 MC 9.989 vs 10.000; q3_r1 MC 1.893 vs 1.894 → analytic formulas agree with simulation.

---

## 5. Correspondence with the experiments (synthetic + EuRoC semi-real)

**Theoretical expectation**: the gate is in its applicable region under R drift (amplifying R is correct) and in its failing region under Q drift (amplifying R goes the wrong way and strictly worsens RMSE); moreover the headroom of the "correct prior / Q-aware oracle" should be far larger than what the gate can gain by moving R.

### 5.1 Synthetic hardening round (CV, 20 trajectories per scenario; `results/hardening/hardening_results.json`)

- **S11 (Q 3×)**: `kf_bias` 1.694 → `T0 gate_only` 1.843, i.e. the gate is **+8.8%** worse than no action (active degradation); the drift-aware oracle has only **0.9%** headroom in the win window (trans 1.4% / drift 1.4%).
- **S10 (Q+R 3×)**: `kf_bias` 2.581 → `T0 gate_only` 2.642, **+2.4%** degradation; oracle headroom in win **2.7%** (trans 2.8% / drift 2.0%).
- **Control (R steps S1/S9)**: the gate reduces RMSE from 2.501→2.210 (S1, −11.6%) and 3.404→2.859 (S9, −16.0%), with win oracle headroom 12.0% / 17.1% — the R-drift family is the applicable region.
- Network tiers (T1–T8) differ from T0 on S11 by ≤±1.5% (T4 at 1.825 is even the lowest), showing that the "learned prior" cannot change the failure direction (the failure comes from the gate statistic and action structure, not from an insufficiently good prior).

### 5.2 EuRoC semi-real ESKF dose–response (win window; `results/euroc/euroc_qcurve.json`)

| Dose | R-drift family T0−kf_bias | Oracle headroom (same family) | Q-drift family T0−kf_bias | Oracle headroom (same family) |
|---|---|---|---|---|
| 2× | −0.23% | 0.15% | +0.72% | 0.17% |
| 3× | −4.35% | 6.52% | −0.10% (weak across seeds) | −0.86% |
| 5× | −9.48% | 11.34% | +2.41% | −0.07% |
| 8× / 10× | **−12.15%** (8×, Holm 0.0077) | 15.93% | **+6.67%** (10×, Holm 0.0034, CI [+3.62,+9.72]) | 2.39% |

- The two curves go in exactly opposite directions, consistent with Proposition 3: the R family improves monotonically with dose and approaches the oracle; the Q family worsens monotonically, while the oracle headroom never exceeds 2.4%.
- The main-table q3x value of +2.36% (n=18, p_wil 0.03, Holm 0.18) versus the −0.10% at 3× on the new seed of the dose curve shows that 3× lies near the effect threshold and is unstable across seeds; **in the manuscript the dose is stratified: 10× is the quantitative evidence and 3× only directional support**.

---

## 6. Conclusions and writing caveats

1. **Statable propositions (restricted)**: under "linear-Gaussian, steady state, gate observes only block-averaged NIS, action multiplies R only", Q drift and R drift are non-identifiable from the gate observation (Proposition 2), and under Q drift the direction of R-type amplification is opposite to the optimal gain direction, with a strictly actively degrading region (Proposition 3).
2. **Do not overclaim**: never write "no gate / no data can ever distinguish Q and R"; the qualifiers (scalar steady state, block-mean statistics, scalar R multiplier) must appear in the proposition statements. The autocorrelation-separability remark belongs in a footnote/limitations paragraph.
3. **Experimental correspondence**: synthetic S11 +8.8% and S10 +2.4% corroborate the EuRoC Q-family dose curve +0.72→+6.67%; the R family −0.23→−12.15% is the applicable-region control; on both sides the oracle headroom supports "even a correct prior cannot fix Q drift".
4. **Contribution positioning**: C3 = propositions + dose curves + the mechanism "the gate audits deviation, not absolute correctness" linked together; the applicability boundary of C1 (auditable gate protocol) is thereby made explicit, and C2 (cross-family negative result) is the empirical output of this audit protocol.
5. **Reproducibility**: `python pilot/verify_qr_invariance.py` (seconds in the foreground) generates `results/hardening/qr_invariance.json`; all synthetic/EuRoC numbers are quoted directly from the corresponding JSON files.
