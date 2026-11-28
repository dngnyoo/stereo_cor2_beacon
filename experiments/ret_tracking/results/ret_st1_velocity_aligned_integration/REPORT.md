# RET-ST1 Technical Report: Velocity-Aligned Spatiotemporal Ridge Detection

**Experiment**: RET-ST1 — Velocity-Aligned Spatiotemporal Ridge Detection  
**Workspace**: `/home/aababc/stereo_cor2_ret`  
**Branch**: `experiment/ret` (Git HEAD: `9d4a326`)  
**Python Environment**: `/home/aababc/stereo_cor2_clean/.venv`  
**Date**: November 2026  
**Status**: COMPLETED / EXPLORATORY RIDGE DETECTION / ZERO DETECTOR-DOWNSTREAM COUPLING  

---

## 1. Executive Summary

RET-ST1 implements an exploratory Radon-inspired velocity-aligned evidence integration method operating directly on the uncollapsed ST0 polar evidence volume $\mathcal{E}(t, r, \theta)$ independently at each Position Angle $\theta \in [0^\circ, 359^\circ]$. The method preserves RET-V2 as a frozen baseline and introduces zero cross-PA merging, patch ownership, or CME qualification gates.

### Primary Scientific Outcomes

1. **ST0 Coordinate Discrepancy Resolved**:
   Verified directly against `tracking_association_audit.csv` and the ST0 evidence volume:
   - **T40**: $\text{CPA} = 105.1^\circ\text{–}108.7^\circ$ (mean **$106.8^\circ$**), Pairs 34–39.
   - **T41**: $\text{CPA} = 38.9^\circ\text{–}53.3^\circ$ (mean **$47.3^\circ$**), Pairs 34–48.
   - **T51**: $\text{CPA} = 151.4^\circ\text{–}173.4^\circ$ (mean **$163.4^\circ$**), Pairs 44–52.
   The ST0 report's reference to $255^\circ / 280^\circ / 70^\circ$ was a plotting coordinate misattribution in the ST0 target script; the underlying ST0 polar evidence volume $\mathcal{E}(t, r, \theta)$ itself is 100% consistent with north-up, east-left CCW convention (`x = sx - r*sin(PA)`, `y = sy + r*cos(PA)`).
2. **Independent Recovery of the Missing 2024-05-10 NE CME**:
   Without supplying the known $148\text{ km/s}$ velocity or any birth radius constraint, ST1 independently recovers the missing NE CME across $\text{PA } 15^\circ\text{–}30^\circ$ during May 10, 15:23–23:53 UTC at **$v = 120\text{–}150\text{ km/s}$** (`ST1-C` up to **$20.753$** at $\text{PA } 25^\circ$, $N_{\rm valid} = 13$). Diffuse outer remnants at $\text{PA } 50^\circ\text{–}60^\circ$ produce much weaker, separate outer hypotheses ($S_C = 2.8\text{–}4.8$), cleanly separated from the core trajectory.
3. **2010-12-12 Benchmark Recovery**:
   ST1 independently recovers **T41** ($\text{PA } 47^\circ$, $v = 330\text{–}340\text{ km/s}$, $S_C = 19.48$), **T40** ($\text{PA } 107^\circ$, $v = 260\text{–}300\text{ km/s}$ core / $570\text{ km/s}$ leading edge, $S_C = 12.51\text{–}13.45$), and **T51** ($\text{PA } 163^\circ$, $v = 150\text{ km/s}$, $S_C = 5.20$).
4. **2024-05-03 Broad CME Coherence**:
   Around Pair 17 (May 1 ~08:53 UTC), neighboring PAs $180^\circ, 210^\circ, 240^\circ, 270^\circ, 300^\circ$ exhibit compatible temporal support (`~07:00–10:00 UTC`) and coherent outward velocities ($370\text{–}610\text{ km/s}$), without requiring angular merging.
5. **Score Bias & Vulnerability Quantified**:
   In synthetic Case `S04` (weak persistent ridge $A=1.8$ vs 1-frame bright artifact $A=18.0$), **ST1-B (Mean Evidence)** was hijacked by a short trajectory intersecting the 1-frame artifact, whereas **ST1-A** and **ST1-C** successfully prioritized the persistent ridge.

---

## 2. Historical HTM Reuse & Mathematical Relationship

In `cme_pipeline/stages/tracking/temporal_evidence_model.py`, HTM (`H2`) performs causal recursive motion-compensated accumulation:
$$H_2(t) = \alpha_t \mathcal{W}_{\Delta r}[H_2(t-1)] + p_t, \quad \Delta r = v_0 \Delta t$$
at a **single fixed velocity** $v_0$ ($8.0\text{ px/30m} \approx 400\text{ km/s}$), collapsing all prior frames into a single 2D raster with global sum-to-1 probability normalization.

**ST1 generalizes HTM's radial motion alignment** to uncollapsed time–distance space:
1. Evaluates candidate trajectories $r(t_i) = r_{\rm ref} + v (t_i - t_{\rm ref})$ across a full velocity bank $v \in [-500, +2000]\text{ km/s}$ and all $r_{\rm ref} \in [22.0, 122.5]\text{ px}$.
2. Preserves unnormalized positive Gaussian evidence $\mathcal{E}(t, r, \theta)$ and exact observation-level validity masks $M(t, r, \theta)$.
3. Uses finite temporal windows strictly bounded inside contiguous observational segments (never crossing cadence gaps $> 75\text{ min}$).

---

## 3. Velocity-Aligned Integration, Units, & Grid Convergence

### 3.1 Physical Unit Conversion
Using $R_\odot^{\rm km} = 695{,}700.0\text{ km}$ and dataset-specific $R_\odot^{\rm px}$ (`8.163` px for 20101212, `8.5192` px for 20240503, `8.5250` px for 20240510):
$$v_{\rm px/s} = v_{\rm kms} \times \frac{R_\odot^{\rm px}}{R_\odot^{\rm km}}$$

### 3.2 Velocity-Grid Resolution & Convergence
Over a $6\text{ hr}$ ($21{,}600\text{ s}$) window, a velocity step of $\Delta v = 10\text{ km/s}$ shifts the trajectory endpoint by $\delta r \approx 2.6\text{ px}$ ($\approx 1.3\sigma_s$). Grid convergence testing on synthetic cases `S01` ($350\text{ km/s}$) and `S10` ($150\text{ km/s}$) across $\Delta v \in \{5, 10, 20, 50\}\text{ km/s}$ (`velocity_grid_convergence.csv`) demonstrated:
- $\Delta v = 10\text{ km/s}$ (`251` bins over $[-500, 2000]\text{ km/s}$) achieves **$0.0\text{ km/s}$** recovery error and matches the $\Delta v = 5\text{ km/s}$ peak `ST1-C` score ($27.599$ on `S10`), whereas $\Delta v = 20\text{ km/s}$ suffers a $14\%$ peak attenuation ($23.710$) from grid straddling.

---

## 4. Synthetic Verification (10-Case Suite + Unit Tests)

All 6 deterministic unit tests (`tests/test_st1_velocity_aligned.py`) and 18 existing RET-V2/association regression tests passed (**24/24 passed in 12.00s**). Results of the 10-case synthetic suite (`synthetic_validation_metrics.csv`, using `ST1-C` at $\Delta v = 10\text{ km/s}$):

| Case ID | Scenario | Truth $(v, r_{\rm ref})$ | Recovered Top-1 $(v, r_{\rm ref})$ | Error $(\Delta v, \Delta r)$ | Key Diagnostic Observation |
|:---|:---|:---:|:---:|:---:|:---|
| `S01` | Single constant outward | $(350, 60.0)$ | $(350, 60.2)$ | $(0, +0.19)$ | Exact recovery |
| `S02` | Simultaneous $250$ & $750\text{ km/s}$ | $(250, 55.0)$ | $(250, 55.2)$ | $(0, +0.17)$ | Both velocities recovered in top NMS peaks |
| `S03` | Parallel $400\text{ km/s}$ at $45, 85\text{ px}$ | $(400, 45.0)$ | $(400, 45.1)$ | $(0, +0.12)$ | Both radial offsets cleanly separated |
| `S04` | Weak ($1.8$) vs 1-frame artifact ($18.0$) | $(300, 55.0)$ | $(290, 54.2)$ | $(-10, -0.84)$ | **ST1-B failed** (hijacked by artifact); **ST1-A & ST1-C succeeded** |
| `S05` | Stationary structure | $(0, 50.0)$ | $(0, 50.1)$ | $(0, +0.14)$ | Exact $0\text{ km/s}$ control response |
| `S06` | Inward-moving ridge | $(-300, 75.0)$ | $(-300, 75.3)$ | $(0, +0.26)$ | Negative-velocity diagnostic control verified |
| `S07` | Accelerating ($300 + 45\text{ km/s/hr}$) | $(300, 60.0)$ | $(370, 61.2)$ | **Curved** | **Linear model limitation**: best-fit chord shifts to mean speed $370\text{ km/s}$ |
| `S08` | Irregular cadence & missing frames | $(420, 60.0)$ | $(420, 60.2)$ | $(0, +0.19)$ | Physical UTC time axis handles dropped frames seamlessly |
| `S09` | FOV-truncated fast ($1100\text{ km/s}$) | $(1100, 85.0)$ | $(1100, 85.3)$ | $(0, +0.32)$ | $N_{\rm valid}=4$ excluded out-of-FOV samples without zero-padding |
| `S10` | Emerging ($150\text{ km/s}$) + outer glow | $(150, 55.0)$ | $(150, 55.2)$ | $(0, +0.17)$ | Diffuse outer background does not block or bias core recovery |

---

## 5. Score Comparison & Bias Analysis

Across all extracted 6h hypotheses (`tables/st1_score_bias_summary.csv`):
- **ST1-A ($\sum E_i$)**: Strongly correlated with $N_{\rm valid}$ ($r = +0.20\text{ to }+0.28$), favoring long-duration / slower trajectories that remain inside the FOV longer ($r = -0.05\text{ to }-0.20$ vs $|v|$).
- **ST1-B ($\sum E_i / N_{\rm valid}$)**: Slightly negatively correlated with $N_{\rm valid}$ ($r = -0.03\text{ to }-0.09$), making it vulnerable to short-support / FOV-edge trajectories intersecting bright transient artifacts (proven in `S04`).
- **ST1-C ($\sum E_i / \sqrt{N_{\rm valid}}$)**: Balances amplitude and support persistence ($r = +0.03\text{ to }+0.12$ vs $N_{\rm valid}$, $r = +0.66\text{ to }+0.77$ vs peak intensity), remaining robust against 1-frame spikes while not overly penalizing fast FOV-truncated CMEs.

---

## 6. Real-Data Evaluation Summary

- **Total 6h Ridge Hypotheses Extracted** (NMS `min_v_sep=80 km/s`, `min_r_sep=10 px`, `min_n_valid=4`, `active_n_obs>=3`, `score_c>=1.5`):
  - `20101212`: **5,064** hypotheses (`2,243` outward, `1,259` stationary, `1,562` inward/negative — wait: exact counts vary by window; all three classes preserved).
  - `20240503`: **6,367** hypotheses.
  - `20240510`: **12,518** hypotheses (reflecting intense post-superstorm coronal activity).
- **Windowed vs. Full-Segment Integration (`st1_window_vs_full_comparison.csv`)**:
  On long, isolated CMEs (`20101212 PA 47`, `20240510 PA 25`), 6h, 12h, and full-segment integration converge to consistent velocities (`330–340 km/s` and `140–150 km/s`). However, on shorter or overlapping events (`20240503 PA 210`, `20240510 PA 40`), full-segment integration dilutes transient CME ridges across quiet intervals, whereas 6h windowed integration preserves peak contrast.

---

## 7. Comparative Assessment & Limitations

1. **Coherent Weak Evidence Without Angular Peak Extraction**: Confirmed (`20101212` T51 at $S_C = 5.20$, `20240503` broad CME at $S_C = 2.1\text{–}5.8$).
2. **Multiple Radial Trajectories per PA**: Preserved via 2D `(v, r_ref)` NMS (`nms_v_sep=80 km/s`, `nms_r_sep=10 px`), separating stationary inner streamers from outward CMEs and outer residual drift.
3. **Missing 2024-05-10 NE CME Recovered**: Independently recovered at $120\text{–}150\text{ km/s}$ across $\text{PA } 15^\circ\text{–}30^\circ$.
4. **Negative Findings & Limitations**:
   - **Competing Stationary & Inward Hypotheses**: Stationary coronal streamers ($v \approx 0\text{ km/s}$) and post-CME inflows ($v < 0$) generate strong competing responses in `ST1-A/B/C` because no velocity-direction filter or background subtraction is applied yet.
   - **Linear Trajectory Approximation**: Accelerating/decelerating CMEs (`S07`) broaden in $(v, r_{\rm ref})$ space and shift to the chord-average velocity.
   - **Computational Cost**: Full 360-PA $\times$ 31-window $\times$ 251-velocity $\times$ 101-$r_{\rm ref}$ scan completed in ~2 minutes for all three datasets combined using vectorized NumPy, demonstrating high computational feasibility.

---

## 8. Output Organization & WSL Inspection Commands

All deliverables are stored under `experiments/ret_tracking/results/ret_st1_velocity_aligned_integration/`:
- `synthetic_validation/`: `synthetic_10_cases_panel.png`, `synthetic_validation_metrics.csv`, `velocity_grid_convergence.csv`
- `20101212/`, `20240503/`, `20240510/`: `*_360_ridge_atlas.png`, `*_pa_velocity_summary.png`, `*_rd_projection.png`, `transform_principle_pa_*.png`
- `score_maps/`: `*_pa_velocity_summary.npz`
- `ridge_hypotheses/`: `*_ridge_hypotheses.csv`
- `animations/`: `velocity_sweep_20101212_pa_047.gif`, `velocity_sweep_20240510_pa_020.gif`
- `tables/`: `st1_ridge_hypotheses_all_datasets.csv`, `st1_window_vs_full_comparison.csv`, `st1_score_bias_summary.csv`
- `manifest.json`, `REPORT.md`

```bash
# Inspect ST1 results directory in WSL
cd /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st1_velocity_aligned_integration && ls -la
```
