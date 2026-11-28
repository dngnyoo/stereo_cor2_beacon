# RET-D2-G: Adaptive Gaussian Fitting and Loss-Based CME Mode Consolidation — Technical Report

## 1. Executive Summary

RET-D2-G evaluates whether fitting adaptive 2D Gaussians over a common spatial domain $\Omega$ can distinguish artificial angular mode splits (`20101212` T7 & T8) from genuinely distinct propagation structures (`20101212` T9, distant CMEs, and `20240510` overlapping lobes) **without** AIC/BIC, complexity penalties, or new fixed merge thresholds.

**Core Finding:** Independent whole-region loss ($\Delta L_{\mathrm{ind}} = L_{\mathrm{ind}} - L_{\mathrm{merged}}$) strongly favors consolidating `20101212` T7 & T8 across the entire `05:54–09:54 UTC` sequence (`delta_l_ind = +150.4 to +3161.0`, `L_norm = 0.116–0.193`, velocity Bhattacharyya overlap `0.858–0.997`). **However**, $\Delta L_{\mathrm{ind}}$ alone is **not** a safe standalone consolidation rule: in asymmetric or distant pairs (`G-S08`, `G-S10`, `G-S14`), `L_ind` penalizes the weaker individual Gaussian for missing the stronger peak, producing false-positive $\Delta L_{\mathrm{ind}} > 0$ even when the structures should remain separate. Reliable consolidation requires combining **normalized reconstruction error ($L_{\mathrm{norm}}$)**, **overestimation loss ($L_{\mathrm{over}}$)**, and **velocity-distribution consistency**.

---

## 2. Synthetic Validation (`G-S01`–`G-S15`) & Sensitivity

Tables: [d2g_synthetic_15_cases.csv](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/d2g_synthetic_15_cases.csv), [sweep_pa_sep_vs_width.csv](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/sweep_pa_sep_vs_width.csv), [sweep_r_sep_vs_amp_ratio.csv](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/sweep_r_sep_vs_amp_ratio.csv), [sweep_domain_margin_sensitivity.csv](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/sweep_domain_margin_sensitivity.csv)

![PA Separation vs Width Heatmap](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/heatmap_pa_sep_vs_width.png)

- **Shallow-valley consolidation (`G-S02`, `G-S04`, `G-S12`)**: $\Delta L_{\mathrm{ind}} = +2211\text{ to }+2315$, $L_{\mathrm{norm}} = 0.0002\text{ to }0.0015$, $L_{\mathrm{over}} = 2.2\text{ to }17.1$.
- **Deep-valley & radial separation (`G-S06`, `G-S07`)**: $\Delta L_{\mathrm{ind}} = -523.4, -283.5$ (negative), $L_{\mathrm{norm}} = 0.5633, 0.5224$, $L_{\mathrm{over}} = 1599.7, 2621.5$.
- **False-positive $\Delta L_{\mathrm{ind}}$ (`G-S08`, `G-S10`, `G-S14`)**: $\Delta L_{\mathrm{ind}} = +1850\text{ to }+3367$ because `L_ind` averages a weak-peak fit over the whole domain $\Omega$. In `G-S10` (outer + trailing), $L_{\mathrm{norm}} = 0.2645$ and $L_{\mathrm{over}} = 2193.6$ clearly expose the mismatch.

---

## 3. Real-Data Diagnostics (`2010-12-12` & `2024` Controls)

Tables: [20101212_d2g_timeseries.csv](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20101212_d2g_timeseries.csv), [20101212_pair36_3peak_partitions.csv](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20101212_pair36_3peak_partitions.csv), [2024_d2g_controls.csv](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/2024_d2g_controls.csv)

````carousel
![Pair 34 9-Panel Diagnostic](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20101212_pair34_9panel.png)
<!-- slide -->
![Pair 34 1D Profiles](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20101212_pair34_1d_profiles.png)
<!-- slide -->
![Pair 36 9-Panel Diagnostic](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20101212_pair36_9panel.png)
<!-- slide -->
![Pair 36 1D Profiles](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20101212_pair36_1d_profiles.png)
````

Animation: [20101212_d2g_fitting_6panel.gif](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/20101212_d2g_fitting_6panel.gif)

---

## 4. Explicit Answers to Section 24 Questions

1. **Does independent whole-region loss favor combining T7 and T8?** Yes, across all 9 shared frames (`05:54–09:54 UTC`), $\Delta L_{\mathrm{ind}} = +150.4\text{ to }+3161.0 > 0$.
2. **Can a single adaptive Gaussian explain their shallow-valley distribution?** Mostly yes ($L_{\mathrm{norm}} = 0.1161$ at Pair 34), with residual error dominated by the **curved arc** of the flanks rather than the `104°` valley.
3. **How does independent loss compare with additive and max-envelope losses?** At Pair 34, `L_add_joint = 793.25` and `L_max_joint = 859.02` vs `L_merged = 1492.43`: additive/max-envelope have lower raw MSE due to 2x parameters, so they cannot select fewer components without complexity control, whereas `L_merged` is directly informative when normalized ($L_{\mathrm{norm}}$).
4. **Does independent loss also favor incorrect consolidation of distant structures?** Yes (`G-S08`: `+2429`, `G-S14`: `+3367`) when one peak is much stronger than the other.
5. **Can overestimation loss identify inappropriate filling of empty valleys?** Yes for comparable-amplitude separated peaks (`G-S06`: $L_{\mathrm{over}} = 1599.7$, `G-S07`: $2621.5$, `G-S10`: $2193.6$), though not when `G_AB` ignores a weak distant peak (`G-S14`: $L_{\mathrm{over}} = 0.00$).
6. **Is the outcome sensitive to evaluation-region size?** In `sweep_domain_margin_sensitivity.csv`, `G-S02` remains positive across all margins (`+1662` to `+2322`, `L_norm = 0.0015`), while `G-S06` stays negative (`-393` to `-543`, `L_norm = 0.563`).
7. **Does allowing Gaussian centers to move create degenerate solutions?** Yes: under `C2`, both `f2_a` and `f2_b` converge to the single strongest peak (`test_fixed_vs_unrestricted_degeneracy`), and `max(G_A, G_B)` duplicates a single Gaussian.
8. **Does full covariance improve representation of continuous CME structures?** Marginally on `20101212`: `L_full_cov_norm = 0.1147` vs `0.1161` at Pair 34, `0.1369` vs `0.1445` at Pair 40 (tilt `-25.8°`), and `0.1313` vs `0.1792` at Pair 43 (tilt `+67.8°` when mixing outer + inner!).
9. **Can T7/T8 be consolidated while preserving T9 as distinct?** Yes, when combining `Partition B: (T7, T8) | T9` (lowest 2-group additive loss `add_l_norm = 0.829` vs `0.882` and `0.954`) with velocity consistency (`v_bhat_ab = 0.986–0.997` for T7–T8 vs `0.006` when mixing inner T9 at Pair 43).
10. **Does the preferred representation remain stable over time?** Yes: `20101212` T7–T8 favors consolidation across all 9 frames (`05:54–09:54 UTC`).
11. **Can the method avoid the 2024-05-10 incorrect merge?** On `20240510` Pair 134, `extract_peaks` found only 1 dominant post-suppression mode in `PA 10–80°`, confirming that the `20240510` F1 wide track (`149.6°`) was caused by `F1`'s broad responsibility basin (`sigma_pa = 22°`) rather than 2-peak loss consolidation.
12. **How well does Gaussian fitting represent non-Gaussian curved fronts?** `G-S09` (`L_norm = 0.1135`) and `20101212` Pair 34 (`L_norm = 0.1161`) show ~11% residual error from flank curvature (`r_arc` dropping inward at the flanks).
13. **Is a simple loss-based consolidation rule justified?** Not $\Delta L_{\mathrm{ind}}$ alone (due to `G-S08/G-S14` bias), but a **joint** check of low `L_merged_norm` + low `L_over` + high velocity overlap `v_bhat` is physically sound.
14. **What additional information is required?** Velocity-distribution consistency (`PA-r-v` joint overlap) and non-Gaussian curved-arc front geometry.

---

## 5. Runtime, Memory & Output Paths

- Runtime: `43.04 s` total (`0.8–1.9 s/frame` for full multi-model fitting), peak RSS `498.38 MB`.
- Output directory: `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d2g_gaussian_fitting/`
