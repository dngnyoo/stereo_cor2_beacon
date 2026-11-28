# RET-D1-D — Differential Motion Evidence Against Stationary Hypotheses

## 1. Executive Summary

RET-D1-D evaluates whether **matched-support differential evidence** between an outward-moving trajectory hypothesis and a stationary hypothesis at the same current radius suppresses stationary streamers and isolated single-frame artifacts without introducing heuristic detection thresholds.

For each `(t_current, PA, r_current, v)` hypothesis over a 6-hour trailing window:

$$\delta_i = E(t_i, \text{PA}, r_{\rm move}(t_i)) - E(t_i, \text{PA}, r_{\rm current}), \qquad r_{\rm move}(t_i) = r_{\rm current} - v (t_{\rm current} - t_i)$$

evaluated only on **common valid timestamps** $t_i \in \mathcal{V}_{\rm move} \cap \mathcal{V}_{\rm static}$ ($N_{\rm common} = |\mathcal{V}_{\rm common}|$).

**Key Findings:**
1. **Current-Frame Single-Frame Artifacts Are Exactly Eliminated (`0.000`):** At $t_i = t_{\rm current}$, $r_{\rm move}(t_{\rm current}) = r_{\rm current}$, so $\delta_{\rm current} \equiv 0$. In synthetic test `S05_cur_frame_artifact_inner`, `D0-C` scored `18.000` and unmatched `D1-C` scored `13.007`, whereas matched-support `D2-C` scored **`0.000`**.
2. **True Outward CMEs Retain Strong Differential Signal:** Fast and moderate CMEs (`20101212 T40`: `D2-C = 15.911` vs `D0-C = 17.767`; `20240510 NE CME`: `D2-C = 16.448` vs `D0-C = 20.757`; `20240503 Broad CME`: `D2-C = 5.420` vs `D0-C = 6.929`) remain strongly positive because $r_{\rm static} = r_{\rm current}$ lies ahead of the CME front in earlier frames.
3. **Stationary Streamers Are Reduced (~39%) But Not Eliminated Due to Outer-Flank Drift:** In `20240503` PA `110°` (`r_current = 101.39 px`, `v = 30 km/s`), `D2-C` dropped from `29.344` (`D0-C`) to `17.841`, and in synthetic `S01_stationary_streamer`, `D2-C` dropped from `20.265` to `12.543`. However, a slow moving trajectory starting on the **outer flank** of a wide stationary streamer drifts inward into the bright streamer core at earlier times while $r_{\rm current}$ remains on the faint outer edge, producing positive $\delta_i$.
4. **Historical Single-Frame Artifacts Can Still Leak:** In synthetic `S06_historical_artifact`, `D2-C` scored `8.030` because a moving trajectory intersected a historical bright frame where $r_{\rm current}$ saw zero evidence.
5. **Outward-vs-Inward Asymmetry Strongly Separates Streamers from True CMEs:** On synthetic tests, stationary streamers show symmetric outward/inward differential scores (`S01`: `12.543` outward vs `12.561` inward), whereas coherent outward CMEs show strong outward dominance (`S03`: `11.007` vs `0.702`; `S04`: `14.098` vs `1.180`). On real data, `20240503` exhibits a large `D2-C_Inward` max (`39.861`, p99 `22.062`) driven by streamer/inward-edge flanks, whereas `20101212` (`11.263` vs `30.535`) and `20240510` (`20.166` vs `41.645`) are strongly outward-dominated.

---

## 2. Implementation & Verification

- **Engine**: `experiments/ret_tracking/d1d_differential_engine.py`
  - `compute_d1d_volumes_at_t`: Vectorized computation of `D0` (`d0_a/b/c/nv`), `D1` (`d1_a/b/c`), and `D2` (`d2_a/b/c/nc`) across all native PAs, radial bins, and velocities (`0..2000 km/s` in `10 km/s` steps, plus inward `-v` mirror).
  - `compute_d1d_projections`: Preserves signed differences in the full signed diagnostic maps and computes `max(0, ...)` non-negative projections (`P_D`, `P_DV`, `A_D`, `A_D_inward`) while keeping `NaN` where $N_{\rm common} = 0$.
  - `evaluate_hypothesis_trace`: Extracts exact per-observation $E_{\rm move}(t_i)$, $E_{\rm static}(t_i)$, $\delta_i$, validity flags, and cumulative $D_A$ for diagnostic plotting.
- **Unit Tests**: `tests/test_d1d_differential.py` (4 deterministic tests verifying exact `0.0` at $v=0$, exact cancellation of current-frame single-frame artifacts, matched-validity `NaN` handling and negative signed preservation, and trace-to-volume consistency).
- **Synthetic Validation**: `experiments/ret_tracking/run_d1d_synthetic_validation.py` (12 synthetic cases `S01`–`S12`).
- **Real-Data Evaluation**: `experiments/ret_tracking/run_d1d_real_data_evaluation.py` (all 63 frames of `20101212`, 138 frames of `20240503`, and 138 frames of `20240510`).

---

## 3. Synthetic Validation (12 Cases)

| Case ID | Probe PA | `D0-C` max | `D1-C` max | `D2-A` max | `D2-B` max | `D2-C` max | `D2-C` Inward | `D2-C` $r$ (px) | `D2-C` $v$ (km/s) | $N_{\rm common}$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `S01_stationary_streamer` | 112 | 20.265 | 12.543 | 45.224 | 3.493 | 12.543 | 12.561 | 57.17 | 40.0 | 13 |
| `S02_quasi_stat_10kms` | 112 | 23.609 | 14.981 | 54.013 | 4.155 | 14.981 | 10.438 | 55.17 | 40.0 | 13 |
| `S03_coherent_outward` | 55 | 12.855 | 11.499 | 30.755 | 4.160 | 11.007 | 0.702 | 74.26 | 340.0 | 7 |
| `S04_slow_outward` | 25 | 16.314 | 14.275 | 47.426 | 4.251 | 14.098 | 1.180 | 55.17 | 140.0 | 11 |
| `S05_cur_frame_artifact_inner` | 145 | 18.000 | 13.007 | **0.000** | **0.000** | **0.000** | 0.000 | 27.02 | 240.0 | 1 |
| `S06_historical_artifact` | 145 | 8.030 | 8.030 | 17.964 | 3.591 | 8.030 | 5.287 | 92.35 | 640.0 | 5 |
| `S07_two_outward_pas` | 115 | 12.221 | 11.111 | 28.332 | 4.072 | 10.709 | 1.433 | 88.33 | 500.0 | 7 |
| `S08_outer_inner_same_pa` | 105 | 14.433 | 13.061 | 33.238 | 4.748 | 12.563 | 1.558 | 95.36 | 540.0 | 7 |
| `S09_irregular_gaps` | 55 | 10.903 | 9.394 | 21.703 | 3.858 | 8.860 | 1.708 | 75.26 | 340.0 | 6 |
| `S10_unequal_counts` | 55 | 14.403 | 12.869 | 31.325 | 3.995 | 10.442 | 1.516 | 81.29 | 320.0 | 9 |
| `S11_background_only` | 180 | 1.663 | 1.122 | 3.400 | 0.484 | 1.075 | 1.018 | 59.19 | 180.0 | 10 |
| `S12_leaving_fov` | 92 | 15.086 | 13.588 | 37.269 | 4.659 | 13.177 | 2.567 | 118.48 | 600.0 | 8 |

---

## 4. Real-Data Quantitative Summary (`20101212`, `20240503`, `20240510`)

### 4.1 Global Score Distributions

| Dataset | Method | p10 | median | p90 | p99 | max | min |
|---|---|---:|---:|---:|---:|---:|---:|
| `20101212` | `D0-C` | 0.642 | 1.754 | 7.568 | 17.481 | 33.830 | 0.031 |
| `20101212` | `D1-C` | 0.000 | 0.981 | 5.085 | 14.731 | 30.625 | 0.000 |
| `20101212` | `D2-A` | 0.000 | 2.255 | 12.351 | 41.783 | 108.531 | 0.000 |
| `20101212` | `D2-B` | 0.000 | 0.509 | 2.525 | 6.776 | 12.841 | 0.000 |
| `20101212` | `D2-C` | 0.000 | 0.997 | 5.040 | 14.647 | 30.535 | 0.000 |
| `20101212` | `D2-C_Inward` | 0.000 | 0.516 | 1.729 | 5.680 | 11.263 | 0.000 |
| `20240503` | `D0-C` | 0.233 | 0.790 | 4.415 | 21.510 | 35.276 | 0.021 |
| `20240503` | `D1-C` | 0.111 | 0.448 | 3.384 | 12.332 | 19.833 | 0.000 |
| `20240503` | `D2-A` | 0.339 | 1.305 | 8.929 | 40.309 | 70.788 | 0.000 |
| `20240503` | `D2-B` | 0.056 | 0.219 | 1.358 | 5.241 | 8.716 | 0.000 |
| `20240503` | `D2-C` | 0.123 | 0.470 | 3.262 | 12.209 | 19.833 | 0.000 |
| `20240503` | `D2-C_Inward` | 0.049 | 0.113 | 0.714 | 22.062 | 39.861 | 0.000 |
| `20240510` | `D0-C` | 0.344 | 1.272 | 5.724 | 18.795 | 57.202 | 0.035 |
| `20240510` | `D1-C` | 0.179 | 0.907 | 4.286 | 13.202 | 41.645 | 0.000 |
| `20240510` | `D2-A` | 0.511 | 2.229 | 11.056 | 43.833 | 150.151 | 0.000 |
| `20240510` | `D2-B` | 0.075 | 0.359 | 1.715 | 5.141 | 12.188 | 0.000 |
| `20240510` | `D2-C` | 0.181 | 0.869 | 4.050 | 13.126 | 41.645 | 0.000 |
| `20240510` | `D2-C_Inward` | 0.057 | 0.213 | 1.019 | 5.719 | 20.166 | 0.000 |

### 4.2 Focused Case Studies (Cases A–E)

| Case ID | PA (°) | Pair | $r_{\rm current}$ (px) | $v$ (km/s) | $N_{\rm win}$ | $N_{\rm common}$ | `D0-C` | `D2-A` | `D2-B` | `D2-C` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `20101212_pair29_pa145` | 145 | 29 | 107.43 | 430.0 | 12 | 10 | 19.100 | 2.012 | 0.201 | **0.636** |
| `20101212_pair29_pa260` | 260 | 29 | 103.40 | 40.0 | 12 | 12 | 11.786 | 30.955 | 2.580 | 8.936 |
| `20101212_t40_pa107` | 107 | 36 | 65.21 | 570.0 | 4 | 4 | 17.767 | 31.822 | 7.956 | **15.911** |
| `20101212_t41_pa047` | 47 | 38 | 48.13 | 310.0 | 6 | 4 | 16.639 | 18.766 | 4.692 | **9.383** |
| `20101212_t51_pa163` | 163 | 46 | 47.12 | 180.0 | 13 | 7 | 3.157 | 5.601 | 0.800 | 2.117 |
| `20240503_streamer_pa110` | 110 | 17 | 101.39 | 30.0 | 13 | 13 | 29.344 | 64.327 | 4.948 | 17.841 |
| `20240503_broad_pa240` | 240 | 17 | 60.19 | 400.0 | 13 | 5 | 6.929 | 12.119 | 2.424 | **5.420** |
| `20240510_necme_pa026` | 26 | 134 | 68.23 | 140.0 | 13 | 13 | 20.757 | 59.305 | 4.562 | **16.448** |

- **Case A (`20101212` Pair 29)**: At PA `145°` (`v = 430 km/s`), `D2-C` drops to `0.636` (from `D0-C = 19.100`) because the moving trajectory only weakly exceeds the stationary background at `r = 107.43 px`. At PA `260°` (`v = 40 km/s`), `D2-C` drops from `11.786` to `8.936` (slow-drift flank leakage).
- **Case B (`20101212` T40 / T41 / T51)**: T40 (`PA 107°, v = 570 km/s`) maintains `D2-C = 15.911` (`89.6%` of `D0-C`). T41 (`PA 47°, v = 310 km/s`) scores `D2-C = 9.383`. T51 (`PA 163°, v = 180 km/s`) remains weak (`D2-C = 2.117`).
- **Case C (`20240503` Streamer vs Broad CME)**: The bright stationary streamer (`PA 110°, v = 30 km/s`) is attenuated by `39.2%` (`29.344 -> 17.841`), yet still outscores the fainter broad CME (`PA 240°, v = 400 km/s`, `D2-C = 5.420`) due to outer-flank sampling of the bright streamer core.
- **Case D (`20240510` NE CME)**: At `PA 26°, Pair 134` (`v = 140 km/s, r = 68.23 px`), the NE CME retains `D2-C = 16.448` (`79.2%` of `D0-C`).
- **Case E (`D2-A`, `D2-B`, `D2-C` Normalization)**: `D2-B` ($\sum \delta_i / N_{\rm common}$) reduces $N_{\rm common}$ dependence (`max = 8.7–12.8`) while `D2-C` ($\sum \delta_i / \sqrt{N_{\rm common}}$) balances single-point noise against short-lived fast CMEs (`N_common = 4` for T40/T41).

### 4.3 Runtime and Memory

| Dataset | Frames | Total Elapsed (s) | Sec / Observation | Peak Memory (MB) |
|---|---:|---:|---:|---:|
| `20101212` | 63 | 96.26 | 1.528 | 1483.31 |
| `20240503` | 138 | 289.76 | 2.100 | 1619.22 |
| `20240510` | 138 | 289.24 | 2.096 | 1619.21 |

---

## 5. Failure Modes & Limitations Identified

1. **Streamer Outer-Flank Drift (`S01`, `S02`, `20240503 PA 110°`)**: Subtracting $E(t_i, r_{\rm current})$ does not cancel a wide stationary streamer when $r_{\rm current}$ sits on its faint outer flank and $v \approx 20\text{–}40\text{ km/s}$ drifts inward into the bright streamer core.
2. **Historical Single-Frame Artifacts (`S06`)**: Subtracting $E(t_i, r_{\rm current})$ cancels current-frame artifacts (`S05 = 0.000`), but a moving trajectory intersecting a past single-frame artifact still scores positively if $E(t_i, r_{\rm current}) \approx 0$ at that past frame.
3. **Symmetric Outward/Inward Differential Response**: Because flank drift occurs symmetrically for $+v$ and $-v$ across a stationary band, comparing `D2-C` against `D2-C_Inward` cleanly exposes stationary streamers (`S01`: `12.543` vs `12.561`) while preserving true outward CMEs (`S03`: `11.007` vs `0.702`).

---

## 6. Output Locations (WSL)

- **Primary 6-Panel Animations**:
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_differential_motion/animations/20101212_d1d_6panel.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_differential_motion/animations/20240503_d1d_6panel.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_differential_motion/animations/20240510_d1d_6panel.gif`
- **Signed Differential Diagnostic Animations**:
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_differential_motion/animations/20101212_d1d_signed_diagnostic.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_differential_motion/animations/20240503_d1d_signed_diagnostic.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_differential_motion/animations/20240510_d1d_signed_diagnostic.gif`
- **Focused Hypothesis Comparison PNGs**: `experiments/ret_tracking/results/ret_d1_differential_motion/diagnostics/*.png`
- **Summary Tables**: `experiments/ret_tracking/results/ret_d1_differential_motion/tables/*.csv`
- **Score Projections**: `experiments/ret_tracking/results/ret_d1_differential_motion/score_projections/*.npz`
