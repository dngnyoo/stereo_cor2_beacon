# RET Qualification — Physical Reliability Diagnostic Comparison

## Executive Summary

Under the reference configuration (**RET-V2 tracking**, **patch footprint eligibility**, **O1 Hybrid A5b ownership**, **1:1 Identity association**, **strict Family Size Gate** [$p \ge 10, n \ge 3$ consecutive pairs], and **birth radius $\le 30.0$ px**), exactly three families are admitted across the 63-frame sequence:
- **FAM_T40** (Track 40, East-Southeast CME lobe, CPA $107^\circ$)
- **FAM_T41** (Track 41, Northeast CME lobe, CPA $47^\circ$)
- **FAM_T51** (Track 51, South-Southeast structure, CPA $163^\circ$)

While visual inspection confirms T40 and T41 as prominent, outward-expanding coronal mass ejections, T51 appears ambiguous. This investigation quantified physical, spatial, and population-level metrics across all 75 initiated tracks to determine which objective criteria separate genuine CME dynamics from ambiguous or marginal tracks without manual threshold tuning.

### Key Scientific Findings

1. **Kinematic Decoupling & Propagation Speed**:
   - **T40** and **T41** exhibit substantial net radial displacement ($\Delta r_{\text{net}} = 59.3$ px and $88.4$ px) and high expansion velocities ($v_{\text{instant,max}} = 26.1$ px/hr and $20.1$ px/hr; T41 terminates by reaching the $122.5$ px coronagraph FOV ceiling).
   - **T51** exhibits slow, shallow propagation ($\Delta r_{\text{net}} = 36.2$ px, $v_{\text{instant,max}} = 12.1$ px/hr, mean $v_{\text{instant}} = 7.3$ px/hr).
   - While all three tracks maintain monotonic front advancement ($1.0$ outward consistency), T51 moves at less than half the expansion rate of T40.

2. **Directional Coherence vs Wandering Central Position Angle (CPA)**:
   - **T40** displays tight directional stability: $\text{CPA} = 106.9^\circ \pm 1.35^\circ$ (CPA jitter = $1.35^\circ$).
   - **T41** displays stable Northeast propagation: $\text{CPA} = 46.9^\circ \pm 4.09^\circ$.
   - **T51** undergoes substantial directional drift: $\text{CPA} = 162.8^\circ \pm 7.12^\circ$, drifting across $22.0^\circ$ (from $151.4^\circ$ to $173.4^\circ$), indicative of shifting diffuse local peaks rather than a coherent collimated CME core.

3. **Spatial Patch Density, Continuity, and Monolithicity**:
   - **Patch Volume**: T40 accumulated $454$ patches (mean $64.9$/frame, peak $118$); T41 accumulated $1057$ patches (mean $66.1$/frame, peak $122$). T51 accumulated only $107$ patches (mean $11.9$/frame, peak $39$).
   - **Temporal Continuity**: T40 maintained $\ge 10$ patches in $7/7$ frames ($100\%$). T41 maintained $\ge 10$ patches in $15/16$ frames ($93.8\%$). T51 had **zero** or near-zero patches in its first 5 frames (Pairs 43–47: $0, 0, 0, 4, 8$ patches) and only qualified at the very end of its life (Pairs 49–52: $14, 24, 39, 18$ patches).
   - **Lobe Area Coverage**: T40 covered $52.8\%$ of its valid lobe area (peak $81.4\%$); T41 covered $59.3\%$ (peak $84.6\%$). T51 covered only $23.8\%$ (peak $54.9\%$).
   - **Cluster Monolithicity**: T40 ($90.6\%$) and T41 ($94.5\%$) patches formed monolithic single connected components. T51 ($57.2\%$) was highly fragmented across multiple disconnected components.

4. **Signed Radial Evidence & Front-Relative Window Breakdown**:
   - In full radial support ($R_0$, $22.0$ to $122.5$ px), T51 exhibits positive radial lag ($+14.1$ px) due to column-wide evidence aggregation.
   - However, when evaluated within a localized front-relative window ($R_1$, $\pm 25$ px around the detected front), T51's radial ordering **breaks down into negative lag** ($-2.51$ px), indicating that its local front does not systematically lead negative trailing depletion. In contrast, T40 ($+13.8$ px) and T41 ($+7.16$ px) remain consistently positive across both full and localized support modes.

5. **Metric Independence & Non-Redundancy**:
   - Statistical correlation analysis reveals that **Net Radial Displacement** is decoupled from **Patch Count** ($r = 0.122$) and **Signed Evidence Lag** ($r = 0.051$).
   - The current Family Size Gate measures patch volume and short-term persistence, but is blind to net physical propagation distance and directional stability.

---

## 1. Reference Configuration & Exact Admitted Families

- **Dataset**: STEREO COR2-A, 2010-12-12 63-pair running-difference sequence.
- **Tracker**: RET-V2 (symmetric valley-based angular lobes + track-specific elapsed time).
- **Patch Association**: Footprint-based patch eligibility + Hybrid A5b ownership (`O1_Hybrid_A5b_Footprint`).
- **Family Mapping**: 1:1 Identity Association Stage (75 candidate families).
- **Strict Size Gate Thresholds**:
  - `birth_radius_px` $\le 30.0$ px
  - `min_detected_patches` $\ge 10$
  - `min_observed_pairs` $\ge 3$
  - `consecutive_required` = True
- **Admitted Families**:
  1. `FAM_T40` (Track 40)
  2. `FAM_T41` (Track 41)
  3. `FAM_T51` (Track 51)
  *(72 families rejected: 16 by birth radius $> 30.0$ px, 56 by size/persistence criteria).*

---

## 2. Detailed Physical Comparison: T40, T41, and T51

The quantitative metrics for the three admitted families, extracted from `three_family_comparison.csv`, are summarized below:

| Physical Domain | Metric Description | Unit | FAM_T40 | FAM_T41 | FAM_T51 | T40/T51 Ratio |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Kinematics** | Total Observations ($N_{\text{hits}}$) | count | 7 | 16 | 9 | $0.78\times$ |
| | Observed Duration | hours | 3.00 | 7.50 | 4.50 | $0.67\times$ |
| | Active Pairs Span | pair range | 33–39 | 33–48 | 43–52 | — |
| | Initial Observed Front ($r_{\text{start}}$) | px | 36.07 | 34.06 | 39.08 | $0.92\times$ |
| | Final Observed Front ($r_{\text{end}}$) | px | 95.36 | 122.50 | 75.26 | $1.27\times$ |
| | **Net Radial Displacement** ($\Delta r_{\text{net}}$) | px | **59.29** | **88.44** | **36.18** | **$1.64\times$ / $2.44\times$** |
| | Mean Instantaneous Velocity ($\bar{v}_{\text{inst}}$) | px/hr | **16.94** | **11.06** | **7.26** | **$2.33\times$** |
| | Peak Instantaneous Velocity ($v_{\text{inst,max}}$) | px/hr | **26.13** | **20.10** | **12.06** | **$2.17\times$** |
| | Outward Consistency Fraction | fraction | 1.00 | 1.00 | 1.00 | $1.00\times$ |
| | FOV-Censored Frames ($r \ge 122.5$ px) | count | 0 | 3 | 0 | — |
| **Geometry** | Mean CPA | deg | $106.94^\circ$ | $46.89^\circ$ | $162.83^\circ$ | — |
| | **CPA Jitter (Std Dev)** | deg | **$1.35^\circ$** | **$4.09^\circ$** | **$7.12^\circ$** | **$0.19\times$ (5.3x more stable)** |
| | Mean Angular Lobe Width | deg | $79.43^\circ$ | $42.62^\circ$ | $34.44^\circ$ | $2.31\times$ |
| | Maximum Angular Lobe Width | deg | $102.00^\circ$ | $62.00^\circ$ | $56.00^\circ$ | $1.82\times$ |
| **Signed Evidence** | S1 Peak Separation ($r_{\text{pos}} - r_{\text{neg}}$) | px | +23.12 | +9.55 | +12.06 | $1.92\times$ |
| | S1 Centroid Separation | px | +11.26 | +17.92 | +7.24 | $1.56\times$ |
| | S2 Optimal Lag ($R_0$ Full Support) | px | +16.08 | +9.04 | +14.07 | $1.14\times$ |
| | S2 Mean Max Correlation | corr | 0.894 | 0.780 | 0.771 | $1.16\times$ |
| | S2 Contiguous Outward Arc (Mean) | deg | **$54.86^\circ$** | **$30.81^\circ$** | **$21.89^\circ$** | **$2.51\times$** |
| | S2 Contiguous Outward Arc (Peak) | deg | **$87.00^\circ$** | **$58.00^\circ$** | **$36.00^\circ$** | **$2.42\times$** |
| | S2 Contiguous Coverage Fraction | fraction | 0.706 | 0.685 | 0.660 | $1.07\times$ |
| | **R1 Window Optimal Lag ($\pm 25$ px)** | px | **+13.78** | **+7.16** | **-2.51** | **Qualitative Inversion** |
| **Patch Support** | **Total Assigned Patches** | patches | **454** | **1057** | **107** | **$4.24\times$ / $9.88\times$** |
| | Mean Assigned Patches / Frame | patches | **64.86** | **66.06** | **11.89** | **$5.45\times$ / $5.56\times$** |
| | Peak Assigned Patches / Frame | patches | 118 | 122 | 39 | $3.03\times$ |
| | Frames with $\ge 10$ Patches | count | **7 / 7 (100%)** | **15 / 16 (94%)** | **4 / 9 (44%)** | **$2.27\times$** |
| | Patch Count Coeff. of Variation (CV) | ratio | 0.544 | 0.535 | 1.058 | $0.51\times$ |
| | Mean Valid Lobe Area | patch units | 166.29 | 122.00 | 40.89 | $4.07\times$ |
| | **Mean Lobe Patch Coverage** | fraction | **52.8%** | **59.3%** | **23.8%** | **$2.22\times$ / $2.49\times$** |
| | Peak Lobe Patch Coverage | fraction | 81.4% | 84.6% | 54.9% | $1.48\times$ |
| | Mean Largest Connected Cluster | patches | **57.14** | **61.19** | **10.44** | **$5.47\times$** |
| | **Primary Cluster Fraction** | fraction | **90.6%** | **94.5%** | **57.2%** | **$1.58\times$ / $1.65\times$** |
| | Mean Connected Components | count | 2.00 | 2.38 | 1.44 | $1.39\times$ |

---

## 3. Visual Diagnostic Analysis

### 3.1 Kinematics: Trajectories and Velocities
- **Figure 01 (`01_radial_front_trajectories.png`)**:
  - T40 exhibits rapid, steady outward expansion from $36.1$ px to $95.4$ px over 3.0 hours.
  - T41 demonstrates persistent expansion across 16 frames, reaching the coronagraph outer limit at $122.5$ px where it stalls for 3 consecutive frames.
  - T51 exhibits a flat trajectory slope, advancing only $36.2$ px over 4.5 hours.
- **Figure 02 (`02_radial_velocity_comparison.png`)**:
  - Instantaneous velocities for T40 peak at $26.1$ px/hr and average $16.9$ px/hr.
  - T41 advances at $18$–$20$ px/hr prior to FOV censoring.
  - T51 hovers between $6.0$ and $12.1$ px/hr (mean $7.3$ px/hr), typical of quiescent background solar wind expansion or slow coronal streamers rather than impulsive CME eruptions.

### 3.2 Directional Stability & Lobe Geometry
- **Figure 05 (`05_angular_coherence_comparison.png`)**:
  - T40 remains centered at $106.9^\circ$ with negligible jitter ($\sigma_{\text{CPA}} = 1.35^\circ$).
  - T41 maintains its course at $46.9^\circ \pm 4.09^\circ$.
  - T51 exhibits non-physical directional drift: beginning at $158.0^\circ$, swinging southward to $173.4^\circ$, and dipping to $151.4^\circ$ ($\sigma_{\text{CPA}} = 7.12^\circ$).

### 3.3 Spatial Patch Support & Cluster Morphology
- **Figure 06 (`06_patch_support_density_comparison.png`)**:
  - T40 and T41 maintain substantial patch volumes ($> 60$ patches/frame), with $\ge 10$ patches in $> 93\%$ of their active frames.
  - T51 exhibits an initial 5-frame "dormancy" period (Pairs 43–47) where patch counts are negligible ($0, 0, 0, 4, 8$), qualifying only during its final 4 frames (Pairs 49–52).
  - Cluster monolithicity (primary component fraction) is $> 90\%$ for T40 and T41, but drops to $57.2\%$ for T51.

### 3.4 Signed Evidence Local Window Breakdown
- **Figure 03 (`03_signed_evidence_trajectories.png`)** & **Figure 04 (`04_pa_wise_outward_ordering.png`)**:
  - In full radial support ($R_0$), all three tracks show positive optimal lag.
  - However, in the local front-relative window ($R_1$, $\pm 25$ px around the front), T51's optimal lag inverts to negative values ($-2.51$ px), indicating that the apparent outward ordering in $R_0$ was an artifact of integrating distant background coronal features across the entire FOV column.

---

## 4. Population-Level Evaluation (All 75 Initiated Tracks)

To avoid selection bias, the metrics were computed for all 75 initiated tracks across four distinct cohorts:
1. **Strict Admitted** ($N=3$: T40, T41, T51)
2. **Standard Admitted Only** ($N=19$: T45, T50, T52, T53, T54, T56, T57, T58, T59, T60, T61, T64, T65, T67, T68, T69, T71, T73, T74)
3. **Strict Rejected Confirmed** ($N=26$: confirmed tracks with $N_{\text{hits}} \ge 2$ that failed size/persistence or birth gates)
4. **Unconfirmed Tentative** ($N=27$: tracks with $N_{\text{hits}} = 1$)

### 4.1 Cohort Metric Distributions

| Metric | Strict Admitted ($N=3$) | Standard Admitted Only ($N=19$) | Strict Rejected Confirmed ($N=26$) | Unconfirmed Tentative ($N=27$) |
| :--- | :---: | :---: | :---: | :---: |
| **Hits (Observations)** | $10.7 \pm 4.7$ (range 7–16) | $3.5 \pm 2.8$ (range 1–14) | $2.7 \pm 1.2$ (range 2–6) | $1.0 \pm 0.0$ |
| **Net Radial Displacement (px)** | $61.3 \pm 26.2$ (range 36–88) | $32.0 \pm 35.4$ (range 0–98) | $17.6 \pm 29.8$ (range 0–99) | $0.0 \pm 0.0$ |
| **Mean Instant. Velocity (px/hr)** | $11.8 \pm 4.9$ (range 7.3–16.9) | $23.2 \pm 17.5$ (range 0–50) | $17.5 \pm 15.6$ (range 0–45) | $0.0 \pm 0.0$ |
| **CPA Jitter ($\sigma_{\text{CPA}}$, deg)** | $4.19 \pm 2.88$ (range 1.4–7.1) | $17.3 \pm 42.1$ (range 0–169) | $8.7 \pm 32.5$ (range 0–168) | $0.0 \pm 0.0$ |
| **Total Assigned Patches** | $539 \pm 481$ (range 107–1057) | $24.7 \pm 21.0$ (range 5–79) | $0.9 \pm 1.8$ (range 0–6) | $0.0 \pm 0.0$ |
| **Mean Patches / Frame** | $47.6 \pm 30.9$ (range 11.9–66.1) | $7.8 \pm 6.8$ (range 1.7–31.0) | $0.4 \pm 0.8$ (range 0–3.0) | $0.0 \pm 0.0$ |
| **Mean Lobe Patch Coverage** | $45.3\% \pm 18.9\%$ (23.8–59.3%) | $49.7\% \pm 44.5\%$ (1.1–160%) | $4.3\% \pm 11.3\%$ (0–43%) | $0.0 \pm 0.0$ |
| **Primary Cluster Fraction** | $80.8\% \pm 20.5\%$ (57.2–94.5%) | $70.8\% \pm 31.9\%$ (9.3–100%) | $7.2\% \pm 16.9\%$ (0–50%) | $0.0 \pm 0.0$ |
| **S2 Contiguous Arc (deg)** | $35.9^\circ \pm 17.0^\circ$ (21.9–54.9°) | $9.8^\circ \pm 5.1^\circ$ (2.0–19.7°) | $6.9^\circ \pm 4.2^\circ$ (1.5–18.0°) | $4.0 \pm 2.5$ |

### 4.2 Critical Population Counterexamples

1. **Track 45 (Long-Lived, Fast, but Patch-Depleted)**:
   - $N_{\text{hits}} = 14$ observations, duration $6.5$ hours, net displacement $= 80.4$ px, $v_{\text{instant}} = 12.4$ px/hr.
   - S2 Contiguous Arc $= 14.8^\circ$, Outward consistency $= 1.0$.
   - **Patch Support Failure**: Total assigned patches $= 5$ (mean $0.36$ patches/frame). Max patches in any single frame $= 5$.
   - **Rejection Reason**: Failed Size Gate (never reached 10 patches). T45 tracks a faint radial streamer or rarefaction wave that RET-V2 kinematics readily follows, but which lacks dense C0 detection patches.

2. **Track 50 (Transient Moderate Patch Cluster, Temporal Gap Failure)**:
   - $N_{\text{hits}} = 9$ observations, duration $4.0$ hours, net displacement $= 62.2$ px.
   - Total patches $= 28$ (pairs 49–50 had 11 and 17 patches).
   - **Rejection Reason**: Achieved only $2$ consecutive size-qualified pairs ($< 3$ required).

3. **Track 54 (High Patch Count, Short Lifespan)**:
   - Total patches $= 59$ in Pair 51 (highest single-frame count outside T40/T41).
   - $N_{\text{hits}} = 2$ observations, duration $0.5$ hours.
   - **Rejection Reason**: Achieved only $1$ size-qualified pair ($< 3$ required).

4. **Track 49 (Strong Physical CME Signal, Birth Gate Failure)**:
   - Initial front radius $r_{\text{start}} = 45.1$ px ($> 30.0$ px strict threshold).
   - Rejected by the Family Birth Radius Gate prior to Size Gate evaluation.

---

## 5. Metric Correlation Structure & Redundancy

Pairwise Pearson linear correlations ($r$) and Spearman rank correlations ($\rho$) across confirmed tracks ($N=48$), from `metric_correlations.csv`, reveal distinct orthogonal physical axes:

```
                          [Kinematics]             [Signed Evidence]            [Spatial Patch Support]
                      Net Disp   Mean Vinst     S2 OptLag   Contig Arc       Tot Patches   Coverage   Cluster Frac
Net Radial Disp         1.000      0.576          0.051       -0.008            0.122       -0.331       -0.143
Mean V_inst             0.576      1.000         -0.198       -0.243           -0.198       -0.321       -0.089
S2 Optimal Lag          0.051     -0.198          1.000        0.589            0.092       -0.298        0.184
S2 Contiguous Arc      -0.008     -0.243          0.589        1.000            0.664       -0.021        0.287
Total Patches           0.122     -0.198          0.092        0.664            1.000        0.270        0.466
Lobe Coverage          -0.331     -0.321         -0.298       -0.021            0.270        1.000        0.811
Primary Cluster Frac   -0.143     -0.089          0.184        0.287            0.466        0.811        1.000
```

### Interpretation of Correlation Structure
1. **Kinematics vs Patch Support are Decoupled ($r \approx 0.12$)**:
   Net radial displacement does not correlate with patch count. A track can achieve many patches with negligible displacement, or travel across the entire FOV with sparse patches. Adding a kinematic criterion evaluates an independent physical dimension.
2. **Cluster Monolithicity vs Patch Coverage are Strongly Coupled ($r = 0.811, \rho = 0.966$)**:
   Primary cluster fraction and patch coverage measure the same underlying geometric compactness: when patch coverage is high, patches coalesce into a single monolithic component.
3. **Signed Outward Arc vs Patch Support are Moderately Coupled ($r = 0.664$)**:
   Larger CME lobes that produce many detection patches also produce broader contiguous outward radial evidence arcs.

---

## 6. Candidate Gate Assessment & Recommendations

| Candidate Metric | Physical Property | Strengths | Limitations / Failure Modes | Non-Redundancy vs Size Gate |
| :--- | :--- | :--- | :--- | :---: |
| **1. Net Radial Displacement ($\Delta r_{\text{net}}$)** | Propagation distance across FOV | Decoupled from patch count ($r=0.12$). Rejects stationary noise/features. | Censored by outer FOV boundary for fast CMEs. | **High** (completely orthogonal to patch count) |
| **2. CPA Stability (Jitter $\sigma_{\text{CPA}}$)** | Trajectory collimation & directional persistence | Identifies wandering local noise peaks (T51 has $\sigma_{\text{CPA}} = 7.1^\circ$ vs $1.4^\circ$ for T40). | Polar tracks or expanding wide-angle CMEs can have legitimate CPA shifts. | **High** ($r = -0.088$ with total patches) |
| **3. Lobe Patch Coverage Fraction** | Mass density within the predicted lobe envelope | Normalizes patch count by lobe area; separates dense cores from diffuse noise. | Sensitive to small lobe area fluctuations at birth. | **Moderate** ($r = 0.270$ with patch count) |
| **4. Primary Cluster Fraction (Monolithicity)** | Spatial connectivity of the detection patches | Identifies coherent monolithic structures ($> 90\%$ for T40/T41 vs $57\%$ for T51). | Highly correlated with coverage fraction ($r = 0.811$). | **Moderate** ($r = 0.466$ with patch count) |
| **5. Front-Relative Window Signed Lag ($R_1$)** | Local physical leading-edge ordering | Inverts to negative for diffuse tracks (T51: $-2.51$ px) while remaining positive for CMEs. | Requires cross-correlation computation in localized window. | **High** ($r = 0.200$ with patch count) |

### Synthesis and Scientific Recommendations

1. **Why T51 is Ambiguous**:
   - T51 satisfies the current Family Size Gate only because it accumulated patches in 4 consecutive frames near the end of its life (Pairs 49–52).
   - However, T51 displays **shallow radial propagation** ($\Delta r_{\text{net}} = 36.2$ px, $\bar{v} = 7.3$ px/hr), **high CPA jitter** ($\sigma = 7.12^\circ$), **low lobe coverage** ($23.8\%$), **low cluster monolithicity** ($57.2\%$), and **inverted signed evidence in local front windows** ($-2.51$ px).
   - T51 represents a slow, diffuse coronal outflow or streamer enhancement rather than an impulsive CME front.

2. **Minimal Complementary Qualification Criterion**:
   - To augment the Family Size Gate without adding excessive complexity, the two most promising, non-redundant physical criteria are:
     1. **Minimum Net Radial Displacement**: e.g., requiring $\Delta r_{\text{net}} \ge 45.0$ px across the track lifetime. This ensures genuine solar propagation across coronal scales and is completely orthogonal to patch volume ($r = 0.12$).
     2. **Directional Stability (CPA Jitter)**: e.g., requiring $\sigma_{\text{CPA}} \le 5.0^\circ$. This filters wandering background noise peaks.
   - *Note*: As mandated by research protocol, no thresholds have been implemented, no gates modified, and no tracks rejected. These metrics are presented for diagnostic evaluation.

---

## 7. Deliverables & Provenance Manifest

All diagnostic artifacts are preserved under `experiments/ret_tracking/results/ret_physical_qualification_diagnostics/`:
- `three_family_comparison.csv`: Exhaustive side-by-side metric comparison table for T40, T41, T51.
- `per_observation_metrics.csv`: Frame-by-frame kinematic, signed evidence, and patch support metrics for all 225 observations.
- `all_family_metrics.csv`: Comprehensive summary table for all 75 initiated tracks across all cohorts.
- `metric_correlations.csv`: Full Pearson and Spearman correlation matrices across confirmed tracks.
- `diagnostics/`:
  - `01_radial_front_trajectories.png`
  - `02_radial_velocity_comparison.png`
  - `03_signed_evidence_trajectories.png`
  - `04_pa_wise_outward_ordering.png`
  - `05_angular_coherence_comparison.png`
  - `06_patch_support_density_comparison.png`
  - `07_population_distributions_and_scatter.png`
  - `08_candidate_metric_correlations.png`
- `animations/`:
  - `ret_t40_t41_t51_synchronized_evolution.gif`: 20-frame synchronized evolution of T40, T41, and T51 in North-up WCS orientation.
- `manifest.json`: Verification manifest detailing configuration parameters, population counts, and file locations.
