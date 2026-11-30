# RET Research Handover — STEREO-A COR2 Beacon CME Tracking

**Repository:** `dngnyoo/stereo_cor2_beacon` | **Branch:** `experiment/ret` | **Protected Main:** `main` (`c3de6e32`)
**Primary Evaluation Dates:** `2010-12-12` (63 frames), `2024-05-03` (138 frames), `2024-05-10` (138 frames)

---

## 1. Research Objective & Current Paradigm

The goal is robust causal CME detection, localization, front geometry, and kinematic estimation (CPA, PA start/end, width, leading-front radius, height-time evolution, velocity) from STEREO-A COR2 Beacon running-difference (RD) observations, supporting multiple simultaneous CMEs and irregular cadence.

The research pivoted from **frame-by-frame angular-lobe extraction + tracking** (`RET-V1/V2`, `RET-I1/I2`), through **discrete spatiotemporal ridge/surface/family association** (`ST0–ST3`), to **continuous PA–Radius–Velocity motion-evidence volumes** (`D1 → D1-D → D1-E2 → D1-F → D2 → D2-G`).

---

## 2. Complete Research Trajectory

### Stage 1: Frame-Level Radial Evidence & Integration (`RET-0..3`, `RET-V1/V2`, `RET-I1/I2`) — *Superseded*
- **Motivation & Design:** Accumulate radial evidence per PA on each frame, extract angular lobes (prominence or valley-symmetric half-width), and associate across frames with Kalman/Hungarian tracking (`ret_tracker.py`). `RET-V2` added `track_specific` elapsed time; `RET-I1/I2` integrated downstream recovery/segmentation and tested cross-date generalization on `20101212`, `20240503`, `20240510`.
- **Key Findings & Failure Modes:** `RET-I2-Audit` (`run_upstream_failure_audit.py`) localized missed 2024 CMEs (e.g., `20240510` NE CME frames `120–137`) to frame-level lobe fragmentation, local angular valleys, unstable candidate geometry, and birth/association gates.
- **Reports:** `experiments/ret_tracking/RET_GATE_COMPATIBILITY_AUDIT.md`, `experiments/ret_tracking/results/ret_i2_upstream_failure_audit/`, `ret_i2_cross_date_generalization/`.

### Stage 2: Signed Evidence (`S1–S4`) & Spatiotemporal Ridge/Surface/Family (`ST0–ST3`) — *Exploratory / Superseded*
- **Motivation & Design:** `ST0` built the continuous polar evidence volume $E(t, r, \mathrm{PA})$ (`ret_st0_spatiotemporal_evidence/`). `ST1` (`st1_velocity_aligned_engine.py`) ran Radon-inspired velocity-aligned integration per PA. `ST2` (`st2_cross_pa_engine.py`) linked ridges into propagation surfaces (identifying `20101212 T40` outer `529.4 km/s` vs inner `238.0 km/s`). `ST3` (`st3_family_engine.py`) performed temporal surface linking and component grouping.
- **Reason for Next Method:** `ST2/ST3` introduced numerous heuristic thresholds and yielded excessively fragmented CME families.

### Stage 3: `D1` Continuous Score Volume (`d1_score_volume_engine.py`) — *Superseded by D1-E2*
- **Formulation:** Trailing-window velocity-aligned score $S_t(\theta, r, v) = \frac{1}{\sqrt{N_{\mathrm{valid}}}} \sum_{i \in I} E_i(\theta, r_i)$ with $r_i = r - v(t - t_i)$ over a 6h trailing window ($v \in [0, 2000]\text{ km/s}$).
- **Failure Mode:** Bright stationary streamers (`20240503 PA 110°`: `29.34`) and single-frame artifacts (`S05`: `18.00`) scored highly.

### Stage 4: `D1-D` Differential Motion Evidence (`d1d_differential_engine.py`) — *Superseded by D1-E2*
- **Formulation:** Matched-support difference against endpoint-constrained static $\rho = r$: $\delta_i = E_i(\theta, r_i) - E_i(\theta, r)$ over common valid timestamps.
- **Findings:** Eliminated current-frame 1-frame artifacts (`0.000`), preserved `T40` (`15.91`) and `20240510 NE CME` (`16.45`), but failed to suppress wide stationary streamers when $r$ sat on the faint outer flank (`20240503 PA 110°`: `17.84`, `S01`: `12.54`) and leaked historical 1-frame artifacts (`S06`: `8.03`).

### Stage 5: `D1-E` Best Static Hypothesis Competition (`d1e_best_static_engine.py`) — **`D1-E2` Retained Primary Baseline**
- **Formulation:** Replaces $\rho = r$ with matched-support optimal fixed-radius static competitor:
  $$D_{\mathrm{E2}}(\theta, r, v) = S_{\mathrm{out}}(\theta, r, v \mid I) - \max_{\rho \in [\min_{i\in I} r_i,\, \max_{i\in I} r_i]} S_{\mathrm{static}}(\theta, \rho \mid I)$$
  Exact analytical supremum via `O(1)` range-max tables + continuous endpoints (`test_reference_equivalence` $< 10^{-4}$).
- **Results:** Validated $D \le 0$ for all stationary fields (`E-S01`–`E-S04 <= 0.0`). Suppressed `20240503 PA 110°` streamer (`17.84 -> 0.045` in `E2`, `-7.94` in `E1`) and both current/historical 1-frame artifacts (`0.00`). Preserved `20240510 NE CME` (`14.10`).
- **Limitations:** Same-PA bright streamers can mask weaker CMEs (`E-S09/S10`); slow + broad CMEs ($\Delta r \lesssim 2\sigma_r$) are penalized. `D1-E2` was selected over `D1-E1` (global negative bias) and `D1-E3` (`24–30%` invalid fraction).
- **Report:** `experiments/ret_tracking/results/ret_d1_best_static/RET_D1_E_BEST_STATIC_REPORT.md`.

### Stage 6: `D1-F` Temporal Evidence Decay (`d1f_temporal_decay_engine.py`) — *Retained Comparison Variant (`F1`)*
- **Formulation:** $w_i = \exp(-(t - t_i)/\tau)$ with $\tau \in \{1.5, 3.0, 6.0, 12.0\}\text{ h}$ and $N_{\mathrm{eff}} = (\sum w_i)^2 / \sum w_i^2$ normalization (`F1`: 6h window; `F2`: extended contiguous history truncated at $w_i \ge 10^{-3}$).
- **Results:** Satisfies stationary & 1-frame invariants ($D_\tau \le 0$). On `20101212 T40`, `F1` ($\tau=3\text{ h}$) terminated 3h earlier than `F0` (reducing ghost persistence) and improved `v_score` vs `v_fit` agreement (`480–498` vs `436–496 km/s`). On `20240510`, `F1` reduced track count by `52%` (`46 -> 22`) but over-widened the NE CME to `149.6°`. `F1` and `F2` produced nearly identical tracks while `F2` doubled runtime.
- **Report:** `experiments/ret_tracking/results/ret_d1f_d2_comparison/RET_D1F_TEMPORAL_DECAY_REPORT.md`.

### Stage 7: `D2` Continuous CME Localization, Tracking & Kinematics (`d2_*.py`) — *Retained Baseline Tracker (Unresolved Fragmentation)*
- **Design & Verified Defaults (`d2_continuous_localization.py`, `d2_continuous_tracker.py`, `d2_front_kinematics.py`):**
  - Positive projection $P_r(\theta, r) = \max_{v>0} \max(D_t, 0)$, circularly smoothed ($\sigma_\theta = 4.0^\circ, \sigma_r = 1.8\text{ px}$).
  - Local maxima with `min_peak_score = 1.5`, suppressed within `min_pa_sep_deg = 20.0°` and `min_r_sep_px = 15.0 px`.
  - Soft Gaussian responsibilities ($\sigma_{\mathrm{PA}} = 22.0^\circ, \sigma_r = 14.0\text{ px}$) — *note: does not perform watershed/valley boundary extraction, and a single candidate can absorb distant positive evidence via normalization*.
  - Hungarian association (`max_pa_dist_deg = 45.0°`, `max_r_resid_px = 22.0 px`, `max_v_diff_kms = 550.0 km/s`, `max_missed_frames = 2`), causal `1.27–2.13 s/obs` latency (`F0/F1`).
  - Front extraction (`extract_cme_front`) computes `r_peak`, `r_centroid`, `r_q90`, and `r_front` (`q90` at supported PAs; receives `current_ev` without currently gating on it).
- **Results:** `18/20` synthetic tracking cases exact (`0.00°` CPA error); `0` false tracks on `20240503 PA 110°` streamer. Known failures: `T11_broad_multipeak` (split into 3 tracks), `T20_disappearance` (7-frame persistence).

### Stage 8: `D2` Fragmentation Diagnostic (`run_d2_fragmentation_diagnostic.py`) — *Confirmed Root Cause*
- **`20101212` F1 T7 & T8:** Born `05:54 UTC` (Pair 34) at `PA 97°` & `117°`, `r = 39 px`, `v = 380 km/s`, smoothed peaks `5.4` & `6.4`, shallow valley `5.1`, `pa_bhat = 0.908`. Retained separately because `|117° - 97°| = 20.0°` is not `< 20.0°`. Throughout `05:54–09:54 UTC`, `|d_r_rep| < 0.94 px`, `|d_r_front| <= 0.36 px`, `|d_v| <= 20 km/s` -> **one continuous outer front**.
- **`20101212` F1 T9:** Born `06:54 UTC` (Pair 36) at `PA 108°, r = 43 px, v = 240 km/s` behind outer `500–520 km/s` front -> **genuinely distinct slower inner component**.
- **Late-stage F0 T7 ID switch:** At `12:54 UTC` (Pair 48), `F0 T7` jumped from `70.75°` to `38.93°` onto `T41`.

### Stage 9: `D2-G` Adaptive Gaussian Fitting (`d2g_*.py`) — *Completed Diagnostic*
- **Design:** Axis-aligned & Cholesky full-covariance 2D Gaussians (`C0/C1/C2`), common domain $\Omega$, Loss A (independent), Loss B (additive), Loss C (max-envelope), $L_{\mathrm{under}} + L_{\mathrm{over}}$, $L_{\mathrm{norm}}$.
- **Results:** T7/T8 consolidation favored in all 9 shared frames (`delta_L_ind = +150.4 to +3161.0`, `L_norm = 0.116–0.193`, `v_bhat = 0.858–0.997`). Pair 36 `Partition B: (T7, T8) | T9` has lowest 2-group additive loss (`add_l_norm = 0.829`). **Limitations:** $\Delta L_{\mathrm{ind}}$ alone produces false positives on asymmetric/distant peaks (`G-S08`, `G-S14`), `C2` centers can degenerate, and flat-radius Gaussians incur ~11% residual along curved CME flanks (`G-S09`, Pair 34).
- **Report:** `experiments/ret_tracking/results/ret_d2g_gaussian_fitting/RET_D2G_GAUSSIAN_FITTING_REPORT.md`.

## D2-H, D2-I, and D2-J checkpoint

- **D2-H** compared nested 5/6/7-parameter axis-aligned, tilted, and curved Gaussian fits. On 20101212 Pair 36, the two-component fit with a distinct trailing component improved T9-local coverage, while competing joint partitions could achieve lower global SSE. Keep common fitting domains, blocked-PA validation, and peak-specific underestimation in view. [Report](../../../D2H_REPORT.md)
- **D2-I** replayed the existing D2-F1 candidates and track IDs and assigned original 4×4 Cartesian detected patches. I3 clipped absolute explained evidence and allowed residual to win. At 20240510 Pair 134, T18 width fell from 270.27° (I0) to 49.32° (I3). Spatial coherence improved, but temporal IoU did not improve consistently. Corrected visualization uses main-compatible signed RD, fixed ±600 DN/s, original masks and patch coordinates. [Report](../../../D2I_REPORT.md)
- **D2-J** used the manual reference hypothesis that T7/T8 and T9 belong to the same selected CME. J1 (outer and trailing H2 under one ID) and J2 (single H2) both maintained the reference ID across Pairs 34–44. J2 kept fewer archived trailing patches than J1 under residual-aware ownership. Patch-derived front fits deteriorated once outer patch support weakened. The grouping is a controlled input and the archived ownership masks are diagnostic references. [Report](../../../D2J_REPORT.md)
- D2-J's run ended before D3. The source, reports and selected measurements are checkpointed. Arrays, visual exports and input datasets remain local. Use the artifact manifest to distinguish the two. D1-F score-amplitude sensitivity, D2 current-frame evidence gating and unweighted velocity fits remain open issues.

## D3 checkpoint

D3 verified that ST0 uses global frame z-scoring, positive clipping and masked smoothing without annular scaling. Past-calibrated P95 and signed MAD gains reduced absolute outer-front scores in the selected 20101212 event. At Pair 38–42, regional P95 medians were 4.148 (R0), 3.175 (R1), 3.311 (R2). Both gains strengthened outer-FOV scores on the 2024 controls. R0 matched archived projections and validity on all 339 frames. Retain R0 for E1. [D3 report](../../../D3_REPORT.md)

## D7 preservation checkpoint

The local commit titled **Preserve RET D4–D7 experiments and E1 research** preserves reproducible source, tests and reports after parent `fdebb6719693cdcd7d5ebabe8d4c53ff3cfac46a`. Protected main was `a56e40cf1257cc1b9405b6afaa928c0196bd449f`. See `RET_D7_REPRODUCIBILITY_MANIFEST.md` and its companion hash inventory for the archive paths and commands.

D7 `v03` retained both height 10 and 30, T0, T1, T2 at weights 0.1 and 1, and T3 radial diagnostics. T1 and T2(0.1) are the most promising temporal Gaussian research configurations to preserve. They remain experimental. The representative ID originated in warm-up and lacked assigned patches in 17 of 28 observed-state frames. The synthetic similar-PA and similar-motion independent events collided. D8 is a visualization-first review of saved PA–radius–time evidence.
