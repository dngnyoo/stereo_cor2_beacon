# RET-D1-E: Best Static Hypothesis Competition — Technical Report

## 1. Existing D1-D Limitation

RET-D1-D compares an outward-moving trajectory $r_i = r - v(t - t_i)$ against an **endpoint-constrained** static hypothesis fixed at the current radius $\rho = r$:

$$D_{\mathrm{D1D}}(\theta, r, v) = S_{\mathrm{out}}(\theta, r, v \mid I_{\mathrm{common}}) - S_{\mathrm{static}}(\theta, r \mid I_{\mathrm{common}})$$

While this eliminates current-frame single-frame artifacts ($\delta_{\mathrm{cur}} = 0$), a stationary or quasi-stationary streamer centered at $\rho_{\mathrm{core}} < r$ still generates large positive D1-D scores when $r$ sits on the **faint outer flank** of the streamer (`20240503` PA `110°`, `D1-D = 17.8411`). At earlier timestamps $t_i < t$, the outward trajectory samples the bright streamer core while the endpoint-constrained static hypothesis remains on the faint outer edge.

---

## 2. Actual Implemented Mathematical Formulations

Implemented in [`experiments/ret_tracking/d1e_best_static_engine.py`](file:///home/aababc/stereo_cor2_ret/experiments/ret_tracking/d1e_best_static_engine.py) using the D1-C $\sqrt{N}$ normalization, linear radial interpolation on `r_bins_px` (`22.0` to `122.5 px`, 101 bins), and `vol_val >= 0.5` validity:

- **D1-C Baseline**:
  $$S_{\mathrm{out}}(\theta, r, v) = \frac{1}{\sqrt{|I|}} \sum_{i \in I} E_i(\theta, r_i)$$
  where $I = \{ i \in W(t) : r_i \in [r_0, r_1] \land V_i(\theta, r_i) \ge 0.5 \}$.
- **D1-E1 (Global Best Static)**:
  $$S_{\mathrm{static,global}}^*(\theta \mid I) = \max_{\rho \in R_{\mathrm{valid}}(I)} \frac{1}{\sqrt{|I|}} \sum_{i \in I} E_i(\theta, \rho), \qquad D_{\mathrm{E1}} = S_{\mathrm{out}} - S_{\mathrm{static,global}}^*$$
- **D1-E2 (Trajectory-Range Best Static)**:
  $$R_{\mathrm{path}}(I) = [\min_{i \in I} r_i,\, \max_{i \in I} r_i], \qquad S_{\mathrm{static,path}}^*(\theta, r, v \mid I) = \max_{\rho \in R_{\mathrm{path}}(I)} \frac{1}{\sqrt{|I|}} \sum_{i \in I} E_i(\theta, \rho), \qquad D_{\mathrm{E2}} = S_{\mathrm{out}} - S_{\mathrm{static,path}}^*$$
- **D1-E3 (Historical-Only Trajectory-Range Best Static)**:
  With $I^- = I \setminus \{t\}$ (keeping the trajectory anchored at $(t, r)$) and $R_{\mathrm{path,hist}} = [\min_{i \in I^-} r_i,\, \max_{i \in I^-} r_i]$:
  $$S_{\mathrm{out,hist}} = \frac{1}{\sqrt{|I^-|}} \sum_{i \in I^-} E_i(\theta, r_i), \qquad D_{\mathrm{E3}} = S_{\mathrm{out,hist}} - \max_{\rho \in R_{\mathrm{path,hist}}} \frac{1}{\sqrt{|I^-|}} \sum_{i \in I^-} E_i(\theta, \rho)$$
  plus the historical-only `D1-D_hist` diagnostic evaluated on $I^- \cap I_{\mathrm{static}}(r)$.

---

## 3. Matched-Support Strategy

For a given outward hypothesis $(\theta, r, v)$ with valid temporal support $I$ (or $I^-$ for E3):
1. A candidate static radius $\rho$ is **eligible** only if $V_i(\theta, \rho) \ge 0.5$ for **every** $i \in I$ (or $i \in I^-$).
2. Both $S_{\mathrm{out}}$ and $S_{\mathrm{static}}^*$ use the **exact same timestamp subset** and the **exact same denominator** ($\sqrt{|I|}$ or $\sqrt{|I^-|}$).
3. If no eligible static radius exists in the search domain, the differential score is marked **invalid (`NaN`)** rather than substituting zero.
4. For piecewise-linear radial interpolation, the continuous supremum over $R_{\mathrm{path}}$ is attained at either an interior grid knot `r_bins_px[k]` $\in R_{\mathrm{path}}$ or at the interval endpoints $\min r_i, \max r_i$. Exact `O(1)` range-max tables (`_build_range_max_tables`) plus endpoint evaluation compute the exact analytical supremum with zero approximation.

---

## 4. Validation of the Stationary-Field Inequality

For any stationary field $E_i(\theta, r) = f(\theta, r)$, because $r_i \in R_{\mathrm{path}}(I) \subseteq R_{\mathrm{valid}}$ for all $i \in I$:

$$S_{\mathrm{out}} = \frac{1}{\sqrt{|I|}} \sum_{i \in I} f(\theta, r_i) \le \frac{1}{\sqrt{|I|}} \sum_{i \in I} \max_{\rho \in R_{\mathrm{path}}} f(\theta, \rho) = S_{\mathrm{static}}^* \implies D_{\mathrm{E1}}, D_{\mathrm{E2}}, D_{\mathrm{E3}} \le 0$$

- **Unit Test (`test_stationary_field_inequality`)**: Verified $D_{\mathrm{E1}}, D_{\mathrm{E2}}, D_{\mathrm{E3}} \le 10^{-4}$ across an asymmetric multi-peak + gradient stationary profile.
- **Synthetic Cases `E-S01`–`E-S04`**: All four stationary cases (narrow Gaussian, broad Gaussian, asymmetric profile, monotonic radial gradient) yielded `max_signed <= 0.0` (`0.0` or `-0.7612`) across all three variants (`stationary_ineq_ok = True`), whereas `D1-D` scored `13.22`, `13.59`, and `11.91` on `E-S01`–`E-S03`.

---

## 5. Synthetic Results (17 Cases)

Full table: `synthetic_validation/d1e_synthetic_17_cases.csv`. Key highlights:

| Case | `D1-C` | `D1-D` | `D1-E1` | `D1-E2` | `D1-E3` | Key Observation |
|---|---:|---:|---:|---:|---:|---|
| `E-S01_stat_narrow` | 18.30 | 13.22 | **0.00** | **0.00** | **0.00** | Stationary inequality satisfied |
| `E-S02_stat_broad` | 24.86 | 13.59 | **0.00** | **0.00** | **0.00** | Broad stationary streamer suppressed |
| `E-S03_stat_asymmetric` | 23.89 | 11.91 | **0.00** | **0.00** | **0.00** | Asymmetric stationary profile suppressed |
| `E-S04_stat_gradient` | 28.23 | 0.00 | **-0.76** | **0.00** | **0.00** | Gradient suppressed |
| `E-S05_cme_const` (`350 km/s`) | 12.86 | 11.01 | 10.93 | 10.93 | 9.86 | `r_err = -0.74 px`, `v_err = -10 km/s` |
| `E-S06_cme_slow` (`120 km/s`) | 17.76 | 15.50 | 14.47 | 14.47 | 13.62 | `r_err = 0.17 px`, `v_err = 0 km/s` |
| `E-S07_cme_broad` (`sigma=10 px`) | 14.22 | 11.01 | 8.80 | 8.80 | 7.64 | Broad CME attenuated ~20% vs D1-D |
| `E-S08_cme_accel` | 12.72 | 11.60 | 10.85 | 10.85 | 10.47 | Accelerating CME preserved |
| `E-S09_streamer_sep_cme` | 37.75 | 23.40 | **-0.00** | **0.40** | **0.91** | GT coord (`95 px, 380 km/s`): `-21.90` in E1/E2! |
| `E-S10_streamer_overlap_cme` | 33.40 | 19.22 | **0.00** | **0.56** | **0.83** | GT coord (`85 px, 350 km/s`): `-14.66` in E1/E2! |
| `E-S11_cur_artifact` | 18.00 | 0.00 | **0.00** | **0.00** | **0.00** | Current-frame artifact eliminated |
| `E-S12_hist_artifact` | 8.03 | 8.03 | **0.00** | **0.00** | **0.00** | Historical single-frame artifact eliminated! |
| `E-S13_stat_time_varying` | 18.34 | 10.57 | **0.00** | **0.00** | **0.00** | Time-varying stationary structure eliminated |
| `E-S14_irregular_missing` | 10.90 | 8.86 | 8.83 | 8.83 | 7.45 | Robust under missing frames |
| `E-S15_fov_boundary` | 15.09 | 13.18 | 13.14 | 13.14 | 12.01 | Robust at outer FOV (`118.48 px, 600 km/s`) |
| `E-S16_two_cmes_same_pa` | 14.55 | 12.68 | 10.45 | 10.45 | 9.31 | Faster outer CME preserved (`0.36 px, 0 km/s`) |
| `E-S17_inward_structure` | 5.49 | 3.83 | **0.00** | **0.00** | **0.00** | Inward motion yields `<= 0` for outward D1-E |

---

## 6. Real-Data Results (`20101212`, `20240503`, `20240510`)

### 6.1 Global Score Distributions (`tables/d1e_quantitative_summary.csv`)

| Dataset | Method | p10 | median | p90 | p99 | max | min | Invalid Frac |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `20101212` | `D1-C` | 0.198 | 1.062 | 4.152 | 11.984 | 33.830 | 0.000 | 0.0009 |
| `20101212` | `D1-D` | 0.000 | 0.503 | 3.025 | 10.376 | 30.535 | -1.309 | 0.0009 |
| `20101212` | `D1-E1` | -1.678 | -0.142 | 0.320 | 4.765 | 25.920 | -18.050 | 0.0009 |
| `20101212` | `D1-E2` | -0.001 | 0.031 | 0.423 | 4.789 | 25.920 | -2.030 | 0.0009 |
| `20101212` | `D1-E3` | 0.000 | 0.070 | 0.510 | 5.169 | 25.749 | -0.696 | 0.3018 |
| `20240503` | `D1-C` | 0.149 | 0.476 | 2.414 | 7.815 | 35.276 | 0.000 | 0.0057 |
| `20240503` | `D1-D` | 0.043 | 0.277 | 1.846 | 6.799 | 19.833 | -10.187 | 0.0057 |
| `20240503` | `D1-E1` | -0.812 | -0.038 | 0.089 | 1.792 | 9.227 | -27.835 | 0.0057 |
| `20240503` | `D1-E2` | -0.002 | 0.010 | 0.132 | 1.848 | 9.227 | -11.579 | 0.0057 |
| `20240503` | `D1-E3` | 0.000 | 0.016 | 0.156 | 1.932 | 8.325 | -0.202 | 0.2376 |
| `20240510` | `D1-C` | 0.196 | 0.726 | 3.091 | 9.761 | 57.202 | 0.000 | 0.0056 |
| `20240510` | `D1-D` | 0.045 | 0.397 | 2.172 | 7.318 | 41.645 | -6.146 | 0.0056 |
| `20240510` | `D1-E1` | -0.741 | -0.009 | 0.518 | 3.082 | 15.980 | -27.766 | 0.0056 |
| `20240510` | `D1-E2` | -0.000 | 0.025 | 0.562 | 3.103 | 15.980 | -7.524 | 0.0056 |
| `20240510` | `D1-E3` | 0.000 | 0.036 | 0.597 | 3.160 | 15.656 | -0.255 | 0.2376 |

### 6.2 Focused Targets & Failure Cases (`tables/d1e_target_summary.csv`)

| Case ID | `D1-C` | `D1-D` | `D1-E1` | `D1-E2` | `D1-E3` | `D1-D_hist` |
|---|---:|---:|---:|---:|---:|---:|
| `20101212_t40_pa107` (T40 CME) | 17.767 | 15.911 | 6.869 | 6.869 | 6.150 | 18.373 |
| `20240503_streamer_pa110` (Streamer) | 29.344 | 17.841 | **-7.942** | **0.045** | **0.050** | 18.570 |
| `20240503_broad_pa240` (Broad CME) | 6.929 | 5.420 | 2.479 | 2.479 | 1.895 | 6.060 |
| `20240510_necme_pa026` (Slow NE CME) | 20.757 | 16.448 | **14.096** | **14.096** | **13.271** | 17.120 |
| `20101212_pair29_pa145` (Artifact) | 19.100 | 0.636 | **0.115** | **0.248** | **0.326** | 0.744 |
| `20101212_pair29_pa260` (Flank) | 11.786 | 8.936 | 3.737 | 3.737 | 3.247 | 9.333 |
| `20101212_t51_pa163` (T51) | 3.157 | 2.117 | 1.643 | 1.643 | 1.416 | 2.287 |

---

## 7. CME Preservation vs. Streamer Suppression Trade-offs

Best-static competition dramatically improves streamer rejection (`20240503 PA 110°` drops from `D1-D = 17.841` to `D1-E2 = 0.045`, `D1-E1 = -7.942`) while preserving isolated CMEs (`20240510 NE CME`: `14.096`). However, when a bright stationary or inner structure lies within the same PA (`20101212 T40`, `20240503 Broad CME`, `E-S09`, `E-S10`), the CME's trailing trajectory passes through or competes against that bright static radius, reducing `T40` from `15.911` to `6.869` and `20240503 Broad CME` from `5.420` to `2.479`.

---

## 8. Slow and Broad CME Failure Analysis

Sensitivity Sweep 1 (`sweep_speed_vs_width.csv`) quantifies the **displacement-to-width ratio** $\Delta r / \sigma_r$ over the 6-hour trailing window:
- At $v = 40\text{ km/s}$ and $\sigma_r = 16.0\text{ px}$ ($\Delta r / \sigma_r = 0.66$), `D1-D = 10.71` whereas `D1-E1 = D1-E2 = 0.37` (96.5% suppression).
- At $v = 120\text{ km/s}$ and $\sigma_r = 2.5\text{ px}$ (`E-S06`, $\Delta r / \sigma_r \approx 8.4$), `D1-E1 = D1-E2 = 14.47` (93.4% of `D1-D`).
- Thus, **slow + broad** CMEs whose total displacement $\Delta r \lesssim 2\sigma_r$ remain compatible with a fixed-radius static hypothesis inside $R_{\mathrm{path}}$ and are heavily penalized by best-static competition.

---

## 9. Current and Historical Artifact Analysis

- **Current-frame artifacts (`E-S11`, `20101212 Pair 29 PA 145°`)**: All D1-E variants suppress `E-S11` to `0.00` and `Pair 29 PA 145°` to `0.115–0.326`.
- **Historical-frame artifacts (`E-S12`)**: `D1-D` leaked `8.03`, whereas **all three D1-E variants** (`E1`, `E2`, `E3`) yield **`0.00`** because a static radius at the historical artifact's position $\rho = 50\text{ px}$ matches the single-frame spike over the same support $I$.

---

## 10. Estimated Velocity and Localization Changes

- On isolated synthetic CMEs (`E-S05`, `E-S06`, `E-S14`, `E-S15`, `E-S16`), `D1-E1/E2/E3` match `D1-D` within `1 px` and `10 km/s`.
- On `20101212 T40`, `D1-E1/E2` shift the selected peak from `(65.21 px, 570 km/s)` (`D1-D`) to `(43.10 px, 210 km/s)` (`D1-C`'s peak), because the faster `570 km/s` trajectory traverses a wider `R_path` down to `r = 32 px` where strong inner static evidence competes. `D1-E3` retains `(63.21 px, 540 km/s)`.

---

## 11. Computational Performance

| Dataset | Frames | Total Elapsed (s) | Sec / Frame | Peak RSS (MB) |
|---|---:|---:|---:|---:|
| `20101212` | 63 | 235.49 | 3.738 | 1403.64 |
| `20240503` | 138 | 812.91 | 5.891 | 2125.92 |
| `20240510` | 138 | 865.43 | 6.271 | 2371.53 |

Exact `O(1)` range-max tables + `v_pa` bitmask-group caching + 1D endpoint evaluation matched the naive single-hypothesis reference to `< 1e-4` (`test_reference_equivalence`).

---

## 12. Remaining Limitations

1. **Same-PA Bright Streamer Masking (`E-S09`, `E-S10`)**: When a bright stationary streamer sits along or inside a CME's radial trajectory, both `E1` and `E2` compare the moving CME against the stationary streamer's core and suppress the CME (`-21.90` at GT coordinates).
2. **Slow + Broad CME Suppression**: Structures with $\Delta r / \sigma_r < 2$ over the trailing window are strongly penalized without a minimum-speed threshold.
3. **E3 Invalid Fraction (`23.8%–30.2%`)**: Excluding $t_{\mathrm{cur}}$ increases `mean_invalid_frac` when trajectories only have current-frame support, and can yield small positive historical scores (`0.326` at `Pair 29 PA 145°`) where `E_cur = 0.104`.

---

## 13. Recommended Next Experiment

Investigate **per-timestamp background/static subtraction** or **local temporal-baseline subtraction** (e.g., subtracting the per-radius trailing median/minimum or local static baseline before trajectory integration, rather than taking a global/path-wide `max_rho` across all radii), so that a bright streamer at `r = 42 px` cannot mask a weaker CME propagating at `r = 95 px` along the same PA.

---

## Explicit Answers to Section 14 Questions

1. **Does optimizing the static radius eliminate positive differential evidence for perfectly stationary structures?**
   Yes. Verified mathematically and empirically across `E-S01`–`E-S04` (`max_signed <= 0.0`) and `20240503 PA 110°` (`D1-E1 = -7.942`, `D1-E2 = 0.045` vs `D1-D = 17.841`).
2. **Does global static competition suppress unrelated genuine CMEs?**
   Yes. In `E-S09` (streamer at `42 px`, CME at `95 px`), `D1-E1` at the CME's GT coordinate is `-21.90` and `max_signed = 0.00`. Globally, `D1-E1` also pushes `p10` and `median` negative across all three real datasets.
3. **Does trajectory-range restriction reduce that problem?**
   Partially, when the CME's trajectory $[r_{\min}, r_{\max}]$ does **not** cross the streamer's radius. However, over a 6-hour trailing window, fast CMEs traverse a wide radial span (`~60–80 px`), so `R_path` often still overlaps an inner streamer (`E-S09`: `D1-E2 = -21.90` at GT coord, `max_signed = 0.40`).
4. **Does trajectory-range restriction remain effective when a streamer overlaps a CME trajectory?**
   No. In `E-S10` (overlapping streamer), `D1-E2 = -14.66` at GT coord and `max_signed = 0.56`.
5. **Are slow and broad CMEs excessively penalized?**
   Yes, when total displacement $\Delta r \lesssim 2\sigma_r$ (e.g., `40 km/s, sigma_r = 16 px` drops from `D1-D = 10.71` to `D1-E2 = 0.37`).
6. **Does historical-only scoring suppress current-frame artifacts?**
   Yes (`E-S11 = 0.00`, `20101212 Pair 29 PA 145° = 0.326`).
7. **Does historical-only scoring create persistent evidence at locations where no current CME is observed?**
   Mildly in trailing edges (`20101212 Pair 29 PA 145°`: `E3 = 0.326` at `r = 89.33 px` where `E_cur = 0.104`; `20240503 Broad CME`: `E3` peaks at `r = 54.16 px` with `E_cur = 0.720`), though `max_rho` competition keeps these much smaller than `D1-D_hist`.
8. **Are there systematic changes in estimated propagation velocity?**
   No systematic bias on isolated synthetic CMEs (`|v_err| <= 10 km/s`), but in multi-structure PAs (`20101212 T40`), `E1/E2` shift toward slower/inner trajectories whose shorter `R_path` avoids inner static peaks.
9. **Which variant best balances motion selectivity and CME preservation?**
   **D1-E2 (Trajectory-range Best Static)** best balances selectivity and preservation: it achieves the same stationary-field and artifact elimination as `D1-E1` without `D1-E1`'s global negative bias (`median = +0.010 to +0.031` vs `-0.142`) and without `D1-E3`'s `24%–30%` invalid fraction.

---

## Output Paths & WSL Explorer Commands

```bash
# Open animations folder in Windows Explorer from WSL:
explorer.exe "$(wslpath -w /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_best_static/animations)"

# Open individual 6-panel Cartesian animations:
explorer.exe "$(wslpath -w /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_best_static/animations/20101212_d1e_6panel_cartesian.gif)"
explorer.exe "$(wslpath -w /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_best_static/animations/20240503_d1e_6panel_cartesian.gif)"
explorer.exe "$(wslpath -w /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_best_static/animations/20240510_d1e_6panel_cartesian.gif)"

# Open individual 6-panel PA-Radius animations:
explorer.exe "$(wslpath -w /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_best_static/animations/20101212_d1e_6panel_pa_radius.gif)"
explorer.exe "$(wslpath -w /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_best_static/animations/20240503_d1e_6panel_pa_radius.gif)"
explorer.exe "$(wslpath -w /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_best_static/animations/20240510_d1e_6panel_pa_radius.gif)"
```
