# RET-D1-F: Temporal Evidence Decay — Technical Report

## 1. Formulations (`F0`, `F1`, `F2`)

Implemented in [`d1f_temporal_decay_engine.py`](file:///wsl.localhost/Ubuntu/home/aababc/stereo_cor2_ret/experiments/ret_tracking/d1f_temporal_decay_engine.py) preserving D1-E2 trajectory-range best static competition and exact matched support:

- **F0 (Frozen D1-E2)**: $w_i = 1$ over 6h trailing window ($T = 6.0\text{ h}$).
- **F1 (Finite-Window Exponential)**: $w_i = \exp(-(t - t_i)/\tau)$ over the same 6h finite window.
- **F2 (Extended-History Exponential)**: $w_i = \exp(-(t - t_i)/\tau)$ over all prior observations in the contiguous segment (truncated at $w_i \ge 10^{-3}$, retaining $6.9\tau$ hours).
- **Normalization**: Effective sample size $N_{\mathrm{eff}}(I) = (\sum_{i\in I} w_i)^2 / \sum_{i\in I} w_i^2$ gives $D_\tau = \frac{1}{\sqrt{N_{\mathrm{eff}}(I)}}(\sum w_i E_i(\theta, r_i) - \max_{\rho \in R_{\mathrm{path}}} \sum w_i E_i(\theta, \rho))$, reducing identically to `D1-E2` when $w_i = 1$. The weighted-mean diagnostic $\bar{D}_\tau$ ($\sum w_i$ denominator) is also computed.

---

## 2. Mathematical Invariants & Recursive Update Analysis

- **Stationary-Field & Single-Frame Invariants (`test_d1f_stationary_and_artifact_invariants`)**: Validated $D_\tau \le 0$ and $\bar{D}_\tau \le 0$ across $\tau \in \{1.5, 3.0, 6.0, 12.0\}\text{ h}$ for both `F1` and `F2` on stationary fields and current/historical single-frame artifacts.
- **Online Recursive Consideration**: While $S_{\mathrm{out},\tau}$ admits a recursive grid update, the matched-support trajectory-range competitor $S_{\mathrm{static},\tau}^*$ depends on the exact support subset $I$ and interval $R_{\mathrm{path}}(I)$. Therefore, exact causal direct evaluation is retained.

---

## 3. Decay Parameter Sweep on `20101212` ($\tau \in \{T/4, T/2, T, 2T\}$)

Table: [d1f_decay_sweep_20101212.csv](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/d1f_decay_sweep_20101212.csv)

| Family | $\tau$ (h) | $t_{1/2}$ (h) | Total Tracks | Tracks $\ge 2$ obs | T40 `PA 107°` $D_\tau$ | T40 $\max N_{\mathrm{eff}}$ |
|---|---:|---:|---:|---:|---:|---:|
| `F1` | 1.5 | 1.04 | 11 | 8 | 3.678 | 3.53 |
| `F1` | 3.0 | 2.08 | 17 | 11 | 4.926 | 3.87 |
| `F1` | 6.0 | 4.16 | 16 | 13 | 5.808 | 3.97 |
| `F1` | 12.0 | 8.32 | 15 | 13 | 6.313 | 3.99 |
| `F2` | 1.5 | 1.04 | 11 | 8 | 3.678 | 3.53 |
| `F2` | 3.0 | 2.08 | 17 | 11 | 4.926 | 3.87 |
| `F2` | 6.0 | 4.16 | 16 | 13 | 5.808 | 3.97 |
| `F2` | 12.0 | 8.32 | 16 | 13 | 6.313 | 3.99 |

`F1` and `F2` are nearly identical on `20101212` because cadence gaps reset the contiguous segment; $\tau = 3.0\text{ h}$ ($T/2$) provides strong recency weighting ($N_{\mathrm{eff}} = 3.87$) while preserving CME tracks.

---

## 4. Animations (`D1-F1_tau3h` & `D1-F2_tau3h`)

- `F1`: [20101212](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20101212_D1-F1_tau3h_tracking_6panel.gif), [20240503](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20240503_D1-F1_tau3h_tracking_6panel.gif), [20240510](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20240510_D1-F1_tau3h_tracking_6panel.gif)
- `F2`: [20101212](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20101212_D1-F2_tau3h_tracking_6panel.gif), [20240503](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20240503_D1-F2_tau3h_tracking_6panel.gif), [20240510](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20240510_D1-F2_tau3h_tracking_6panel.gif)
