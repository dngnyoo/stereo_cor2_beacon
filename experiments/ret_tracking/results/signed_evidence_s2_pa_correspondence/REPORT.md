# Signed RET-S2: Position-Angle-wise Radial Evidence Correspondence Investigation

**Workspace**: `/home/aababc/stereo_cor2_ret`  
**Branch**: `experiment/ret`  
**Base Commit**: `9d4a3265bcadd6524801bbc39394417f315a9a15`  
**Date**: November 26, 2026  
**Status**: Completed — Pure Diagnostic Evaluation (Zero Interference with Reference RET-V2 Tracking)

---

## 1. Executive Summary & Objective

In the Signed RET-S1 investigation, full-lobe radial profile aggregation revealed that long-lived coronal mass ejections (CMEs) exhibit a characteristic outward displacement between positive leading-edge evidence ($E_{\text{pos}} = \max(Z, 0)$) and negative trailing-depletion evidence ($E_{\text{neg}} = \max(-Z, 0)$). However, integrating evidence across an entire 20°–45° angular lobe potentially blends distinct radial structures, streamer shears, and quiet-Sun background residuals at differing position angles.

The primary objective of **Signed RET-S2** is to investigate whether **fine-grained, Position-Angle-wise (PA-wise) spatial correspondence** provides a more reliable physical discriminator of true propagating CMEs than lobe-averaged profiles.

### Key Conclusions:
1. **PA-wise Outward Ordering ($Q_{\text{radial}}$) Strongly Separates Cohorts**:
   - For **1-observation transient tracks**, the fraction of PA rays where the positive peak leads the negative peak ($Q_{\text{radial, peak}}$) is only **0.355**, with a median optimal cross-correlation lag $\delta^* = \mathbf{-13.06\text{ px}}$ (negative evidence leads outward).
   - For **10+ observation mature CMEs**, $Q_{\text{radial, peak}}$ rises to **0.797** (approaching 100% during core propagation), with a median optimal lag $\delta^* = \mathbf{+15.07\text{ px}}$ (positive leads negative by the characteristic CME dipolar separation).
2. **Contiguous Angular Coherence Is the Strongest Discriminator**:
   Rather than evaluating isolated point measurements, the **longest contiguous angular sector of outward-consistent rays** ($\Delta \theta_{\text{cont}}$) decisively separates transient noise from coherent eruptions:
   - 1-obs transients: Mean $\Delta \theta_{\text{cont}} = \mathbf{6.30^\circ}$ (fragmented, single-pixel noise spikes).
   - 10+ obs CMEs: Mean $\Delta \theta_{\text{cont}} = \mathbf{23.57^\circ}$ (coherent macroscopic front spanning across tens of degrees).
3. **Radial Support Filtering (R1) Resolves Background Centroid Contamination**:
   In full radial support (R0), diffuse quiet-Sun background residuals at large radii bias the negative centroid outward, creating an artificial negative centroid shift even in developing CMEs. Localizing the analysis to a front-relative window (R1: $[r_{\text{front}} - 45, r_{\text{front}} + 15]\text{ px}$) eliminates this background bias, restoring positive centroid separation ($\Delta r_{\text{centroid}} \approx +3\text{ px}$ to $+4\text{ px}$) and boosting peak cross-correlation from $0.61$ to **$0.75 - 0.82$**.
4. **Diagnostic Fixes Implemented**:
   - Issue 2.A (Empty Panel 8 in Pair 36/46): Resolved. Traced to mutable track state leakage where subsequent frame termination mutated `trk.status` in past frame result snapshots. All 63 frame diagnostics have been regenerated with immutable frame-specific snapshots.
   - Issue 2.B (Historical Track 49 Discrepancy): Resolved. Identified that baseline `RET-B0:Track-49` (Southeast structure at CPA 125–157°) corresponds to `RET-V2:Track-47`, whereas `RET-V2:Track-49` is an entirely distinct West-limb CME (CPA 261–280°). Cross-configuration qualified naming is now strictly enforced.
5. **Strict Non-Interference Verified**:
   All 225 observations across 48 confirmed tracks produced by reference RET-V2 tracking remain 100% numerically identical to baseline.

---

## 2. Root Cause Analysis of Diagnostic Issues & Visual Standardization

### 2.1 Issue 2.A: Empty Panel 8 in S1 Diagnostic Frames
In the original S1 diagnostics for Pairs 36 and 46, Panel 4 displayed confirmed RET-V2 tracks while Panel 8 displayed "No Active Confirmed Tracks in Frame."
- **Root Cause**: In `run_signed_evidence_diagnostics.py`, Step 1 executed the tracker across all 63 frames, populating `res.active_confirmed_tracks` with object references to instances of `RETTrack`. When tracks subsequently terminated in later frames (e.g. Track 41 terminated at frame 48, Track 40 terminated at frame 39), the tracker mutated `trk.status = "terminated"` in place on those same object instances. When Step 2 rendered Panel 8, it filtered tracks using `if trk.status == "confirmed":`. Because the status had been mutated to `"terminated"`, all tracks active in that frame were incorrectly discarded. Panel 4 avoided this bug because it iterated directly over `res.active_confirmed_tracks` without re-checking the mutable `status` property.
- **Resolution**: Implemented immutable frame-specific observation snapshots (`frame_confirmed_obs`), capturing `(track_id, obs)` tuples immediately at frame execution. Panel 8 now correctly and consistently displays all active confirmed tracks across all 63 frames in `corrected_s1_visualizations/`.

### 2.2 Issue 2.B: Historical Track 49 Cross-Configuration Correspondence
In the historical elapsed-time experiment, Track 49 was described as a Southeast structure around 125–150°, whereas in RET-V2 signed diagnostics, Track 49 appeared on the West limb around 261–278°.
- **Root Cause**: Track IDs are dynamically allocated integer counters assigned during candidate initialization. In the baseline tracker (`RET-B0`), the primary CME failed early, altering subsequent track counter sequencing. In RET-B0, Track 49 was initialized at frame 39 at CPA $153.5^\circ$ (Southeast). In `RET-V1` and `RET-V2`, the symmetric valley lobe detector maintained Track 41 continuously, shifting track allocation counters. In RET-V2, the Southeast structure was initialized as **Track 47**, while **Track 49** was assigned to a subsequent West-limb CME eruption at CPA $279^\circ \to 261^\circ$!
- **Resolution**: Strict configuration-qualified identifiers are established and recorded in `event_correspondence.csv`:

| Physical Feature | RET-B0 Identifier | RET-V1 Identifier | RET-V2 Identifier | Frame Range | Mean CPA | Event Description |
|---|---|---|---|---|---|---|
| Primary NE CME | `RET-B0:Track-42` | `RET-V1:Track-41` | `RET-V2:Track-41` | 32–47 (Pairs 33–48) | 46.89° | Major propagating CME bubble |
| Fast East CME | `RET-B0:Track-40` | `RET-V1:Track-40` | `RET-V2:Track-40` | 32–38 (Pairs 33–39) | 106.94° | Energetic East limb eruption |
| Southeast Structure | **`RET-B0:Track-49`** | **`RET-V1:Track-47`** | **`RET-V2:Track-47`** | 39–43 (Pairs 40–44) | 152.14° | Historical B0 Track 49 (Streamer wake) |
| West Limb CME | `RET-B0:Track-51` | **`RET-V1:Track-49`** | **`RET-V2:Track-49`** | 40–46 (Pairs 41–47) | 273.98° | Signed RET-V2 Track 49 (West CME) |
| Southwest Streamer | `RET-B0:Track-50` | `RET-V1:Track-50` | `RET-V2:Track-50` | 40–49 (Pairs 41–50) | 247.77° | Persistent stationary streamer |
| South Transient | `RET-B0:Unassociated` | `RET-V1:Track-46` | `RET-V2:Track-46` | 37–37 (Pair 38) | 188.65° | Single-frame noise candidate |

### 2.3 Issue 2.C: Visual Color Standardization
All visualizations have been strictly standardized to the required physical color palette:
- **Positive Evidence**: Orange (`#d95f02` / `Oranges` colormap).
- **Negative Evidence**: Blue (`#1f78b4` / `Blues` colormap).
- **Positive Front**: Red dotted line (`color="red"`, `linestyle=":"`).
- **Positive Centroid**: Orange circle (`marker="o"`, `color="#d95f02"`).
- **Negative Centroid**: Blue square (`marker="s"`, `color="#1f78b4"`).
- **Shared Normalization**: All polar evidence maps explicitly share identical color limits ($[0.0, 3.0]$).

---

## 3. Mathematical Formulation of Signed RET-S2 Methods

```
                                Polar Evidence Maps
                   Positive: P_pos(r, θ)    Negative: P_neg(r, θ)
                                      │
                     Active Track Lobe: θ ∈ [CPA - h, CPA + h]
                                      │
          ┌───────────────────────────┼───────────────────────────┐
          ▼                           ▼                           ▼
       [ S2-A ]                    [ S2-B ]                    [ S2-C ]
   PA-wise Radial Peaks       PA-wise Centroids         Radial Cross-Correlation
   Find dominant peaks        Evidence-weighted         C(θ, δ) = corr(P_pos(r),
   r_peak,pos(θ), r_peak,neg  r_cent(θ) = Σ r P / Σ P                  P_neg(r - δ))
   Δr_peak(θ) = r_pos - r_neg Δr_cent(θ) = r_pos - r_neg Optimal Lag δ*(θ)
          │                           │                           │
          └───────────────────────────┼───────────────────────────┘
                                      ▼
                        Observation-Level Aggregations
                        - Outward Consistency: Q_radial = N(outward) / N_joint
                        - Contiguous Angular Sector: Δθ_cont (degrees)
                        - Peak Correlation: median(C_max)
```

### 3.1 S1 Baseline (Full-Lobe Reference)
For evidence sign $s \in \{\text{pos}, \text{neg}\}$, radial evidence is averaged over the entire angular lobe $[\theta_{\text{CPA}} - h, \theta_{\text{CPA}} + h]$:
\[
\bar{E}_s(r) = \frac{1}{N_\theta} \sum_{j=1}^{N_\theta} \mathcal{P}_s(r, \theta_j)
\]
From $\bar{E}_s(r)$, full-lobe peak separation $\Delta r_{\text{peak}}^{\text{S1}} = r_{\text{peak, pos}} - r_{\text{peak, neg}}$ and centroid separation $\Delta r_{\text{cent}}^{\text{S1}} = r_{\text{cent, pos}} - r_{\text{cent, neg}}$ are extracted.

### 3.2 S2-A: PA-wise Radial Peak Correspondence
For each individual angular ray $\theta_j$ within the active lobe:
1. Extract 1D radial profiles $P_{\text{pos}}(r; \theta_j)$ and $P_{\text{neg}}(r; \theta_j)$.
2. Detect local maxima using `find_peaks` requiring minimum evidence height $P \ge 0.20$ and prominence $\ge 0.10$.
3. If both profiles contain valid peaks, the bin is marked **jointly eligible** ($N_{\text{joint}}$), and peak separation is computed:
   \[
   \Delta r_{\text{peak}}(\theta_j) = r_{\text{peak, pos}}(\theta_j) - r_{\text{peak, neg}}(\theta_j)
   \]
4. Classified as:
   - **Outward**: $\Delta r_{\text{peak}}(\theta_j) > \epsilon$
   - **Aligned**: $|\Delta r_{\text{peak}}(\theta_j)| \le \epsilon$
   - **Inward**: $\Delta r_{\text{peak}}(\theta_j) < -\epsilon$  
   (evaluated at $\epsilon \in \{0.0, 2.0, 5.0\}\text{ px}$).

### 3.3 S2-B: PA-wise Radial Centroid Correspondence
For each angular ray $\theta_j$ with integrated evidence $\sum_i P_s(r_i; \theta_j) \ge 0.5$:
\[
r_{\text{cent}, s}(\theta_j) = \frac{\sum_i r_i P_s(r_i; \theta_j)}{\sum_i P_s(r_i; \theta_j)}
\]
Centroid separation is defined as:
\[
\Delta r_{\text{centroid}}(\theta_j) = r_{\text{cent, pos}}(\theta_j) - r_{\text{cent, neg}}(\theta_j)
\]

### 3.4 S2-C: Directional Radial Cross-Correlation & Sign Convention
To measure overall profile displacement without relying on discrete peak detection, normalized cross-correlation is evaluated over radial lag $\delta \in [-\delta_{\max}, +\delta_{\max}]$ (where $\delta_{\max} = 40\text{ px}$):
\[
C(\theta_j, \delta) = \frac{\sum_{r \in \mathcal{R}(\delta)} \left(P_{\text{pos}}(r; \theta_j) - \bar{P}_{\text{pos}}\right)\left(P_{\text{neg}}(r - \delta; \theta_j) - \bar{P}_{\text{neg}}\right)}{\sqrt{\sum_{r \in \mathcal{R}(\delta)} \left(P_{\text{pos}}(r; \theta_j) - \bar{P}_{\text{pos}}\right)^2 \sum_{r \in \mathcal{R}(\delta)} \left(P_{\text{neg}}(r - \delta; \theta_j) - \bar{P}_{\text{neg}}\right)^2}}
\]
where $\mathcal{R}(\delta)$ is the non-circular overlapping radial support.
- **Sign Convention**:
  If $P_{\text{pos}}(r)$ peaks at $r = 60\text{ px}$ and $P_{\text{neg}}(r)$ peaks at $r = 45\text{ px}$, then $P_{\text{neg}}(r - \delta)$ peaks when $r - \delta = 45 \implies r = 45 + \delta$. Alignment occurs when $45 + \delta = 60 \implies \mathbf{\delta^* = +15\text{ px} > 0}$.
  Therefore, **a positive optimal lag $\delta^* > 0$ strictly indicates that the negative profile must shift OUTWARD to align with the positive profile (i.e. positive evidence leads outward of negative evidence)**.
- Overlap Requirements: At least $N_{\text{overlap}} \ge 25$ bins are required to prevent spurious boundary correlations.
- Ambiguity: If a secondary correlation peak achieves $\ge 90\%$ of $C_{\max}$, `is_correlation_ambiguous` is flagged.

### 3.5 Radial Support Modes
To evaluate sensitivity to spatial integration boundaries, three modes are compared:
1. **R0 (Full Support)**: Entire valid radial domain ($r \in [22.0, 122.5]\text{ px}$).
2. **R1 (Front-Relative Support)**: Neighborhood around and behind the positive front $r_{\text{front}}$:
   - `R1_narrow`: $[r_{\text{front}} - 30, r_{\text{front}} + 10]\text{ px}$
   - `R1_medium`: $[r_{\text{front}} - 45, r_{\text{front}} + 15]\text{ px}$
   - `R1_wide`: $[r_{\text{front}} - 60, r_{\text{front}} + 10]\text{ px}$
3. **R2 (Previous Observation Support)**: Radial interval spanning $[r_{\text{prev}} - 15, r_{\text{front}} + 20]\text{ px}$ between successive detections.

---

## 4. Cohort Comparison: S1 vs. S2 Across Track Lifetimes

All 75 initiated tracks (48 confirmed) were grouped by total observation hits: 1 obs (27 tracks), 2 obs (14 tracks), 3–4 obs (22 tracks), 5–9 obs (10 tracks), and 10+ obs (2 tracks).

### Comprehensive Cohort Metrics Table
(Derived from `cohort_comparison.csv`)

| Cohort | Track Count | Obs Count | S1 Med $\Delta r_{\text{cent}}$ | S2 Med $\Delta r_{\text{cent}}$ | S2 Med $\Delta r_{\text{peak}}$ | S2 Med Lag $\delta^*$ | Mean $Q_{\text{rad, lag}}$ | Mean $Q_{\text{rad, peak}}$ | Mean Contig Outward (deg) | Mean Max Corr |
|---|---|---|---|---|---|---|---|---|---|---|
| **1 obs** (Transients) | 27 | 27 | -16.32 px | -13.88 px | -12.56 px | **-13.06 px** | 0.475 | **0.355** | **6.30°** | 0.515 |
| **2 obs** | 14 | 28 | -6.08 px | -6.44 px | -8.54 px | **-7.54 px** | 0.501 | **0.488** | **6.54°** | 0.547 |
| **3–4 obs** | 22 | 75 | -2.15 px | -2.36 px | -3.02 px | **+11.56 px** | 0.563 | **0.515** | **8.20°** | 0.564 |
| **5–9 obs** | 10 | 65 | +1.24 px | +1.22 px | +8.04 px | **+11.56 px** | 0.660 | **0.621** | **15.94°** | 0.658 |
| **10+ obs** (Primary CMEs) | 2 | 30 | +12.16 px | +10.04 px | +14.07 px | **+15.07 px** | **0.743** | **0.797** | **23.57°** | **0.754** |

![S1 vs S2 Comparison Panels](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/s1_vs_s2_comparison_panels.png)

### Key Cohort Insights:
1. **Monotonic Progression of Radial Ordering ($Q_{\text{radial}}$)**:
   In 1-obs transients, only $35.5\%$ of eligible PA rays exhibit an outward positive peak ($Q_{\text{rad, peak}} = 0.355$). In persistent CMEs, this fraction rises monotonically to **$79.7\%$** ($0.797$).
2. **Reversal of Optimal Correlation Lag $\delta^*$**:
   Transients display negative median lag ($\delta^* = -13.06\text{ px}$), indicating that noise deflections predominantly have negative residuals outward. In contrast, 10+ obs CMEs show a robust positive displacement ($\delta^* = +15.07\text{ px}$), aligning with physical CME cavity structure.
3. **Contiguous Angular Sector ($\Delta \theta_{\text{cont}}$) Quadruples**:
   The contiguous angular width over which outward ordering holds increases nearly fourfold from $6.30^\circ$ in transients to **$23.57^\circ$** in major CMEs, confirming that true CMEs are macroscopic coherent structures rather than localized angular noise peaks.

---

## 5. Radial Support Sensitivity Analysis

Evaluating support modes across all 225 observations (`radial_support_sensitivity.csv`):

| Support Mode | Mean Joint Eligibility | Median $\Delta r_{\text{peak}}$ | Median $\Delta r_{\text{cent}}$ | Median Lag $\delta^*$ | Mean $Q_{\text{rad, lag}}$ | Mean Max Corr |
|---|---|---|---|---|---|---|
| **R0 (Full Support)** | **0.942** | +6.78 px | **-1.54 px** | +10.05 px | 0.596 | 0.608 |
| **R1_wide ($[-60, +10]$)** | 0.602 | +8.04 px | **+4.12 px** | +8.04 px | 0.550 | 0.759 |
| **R1_medium ($[-45, +15]$)** | 0.638 | +6.53 px | **+2.95 px** | +7.04 px | 0.571 | 0.749 |
| **R1_narrow ($[-30, +10]$)** | 0.513 | +6.03 px | **+3.01 px** | +7.54 px | 0.582 | **0.822** |
| **R2 (Previous Obs)** | 0.716 | -4.02 px | -1.07 px | +8.04 px | 0.573 | 0.678 |

![Radial Support Sensitivity](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/radial_support_sensitivity.png)

### Findings on Support Modes:
- **Centroid Bias Elimination**: In R0, background quiet-Sun variance across the full 100-pixel radial span pulls the negative centroid outward, resulting in an aggregate median $\Delta r_{\text{cent}} = -1.54\text{ px}$. When restricted to the front neighborhood in R1, $\Delta r_{\text{cent}}$ flips positive to **$+2.95\text{ px}$ to $+4.12\text{ px}$**.
- **Correlation Quality Surge**: Restricting radial integration to R1 removes uncorrelated radial noise, increasing mean correlation from $0.608$ (R0) to **$0.749$ (R1_medium)** and **$0.822$ (R1_narrow)**.
- **Recommendation**: An adaptive window ($[-45, +15]\text{ px}$ relative to front) provides the optimal trade-off between eligibility ($64\%$) and high-fidelity dipolar correlation ($C \approx 0.75$).

---

## 6. Detailed Physical Case Studies

### 6.1 Case Study 1: Primary CME at ~46° (`RET-V2:Track-41`)
Track 41 spans 16 observations from Pair 33 (06:54 UTC) to Pair 48 (10:24 UTC), representing the primary CME bubble.
- **PA-wise Trajectory (Pair 38)**:
  Within the active lobe ($34^\circ - 60^\circ$, width = $26^\circ$), positive peak radius $r_{\text{peak, pos}}(\theta)$ forms a smooth outward arch peaking at $r \approx 32\text{ px}$, with front at $59.2\text{ px}$. Negative peak radius $r_{\text{peak, neg}}(\theta)$ runs parallel at $r \approx 22\text{ px}$.
  - PA-wise Peak Separation $\Delta r_{\text{peak}}(\theta) = +8\text{ to } +12\text{ px}$ across all PAs.
  - Optimal Lag $\delta^*(\theta) = +8.04\text{ px}$ uniformly across the sector.
  - Contiguous outward width = **$26.0^\circ$** ($100\%$ of lobe).
  - Cross-correlation peak $C_{\max} = 0.88 - 0.95$.
- **Outer FOV Censoring (Pairs 47–48)**:
  At Pair 47 ($r_{\text{front}} = 122.5\text{ px}$), the CME encounters the outer coronagraph boundary. Positive evidence saturates at the edge, while negative depletion remains at $r \approx 116\text{ px}$. Peak separation decreases to $+6\text{ px}$, correctly flagged as `is_outer_fov_censored = True`.

![Polar Ridge Pair 38 Track 41](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/polar_ridge_pair_038_trk41.png)
![Heatmap Pair 38 Track 41](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/heatmap_pair_038_trk41.png)

### 6.2 Case Study 2: Fast East-Limb CME (`RET-V2:Track-40`)
Active from Pair 33 to Pair 39 (7 hits) at CPA $\sim 107^\circ$.
- Displays the highest correlation in the dataset: mean $C_{\max} = \mathbf{0.894}$.
- Median optimal lag $\delta^* = \mathbf{+16.08\text{ px}}$, with $100\%$ of observations maintaining outward lag ($Q_{\text{rad, lag}} = 1.000$).
- Contiguous outward angular width spans **$54.86^\circ$**, reflecting a massive East-limb expanding arcade.

### 6.3 Case Study 3: Historical B0 Track 49 $\longleftrightarrow$ `RET-V2:Track-47` (Southeast Structure)
Active from Pair 40 to Pair 44 (4 hits) at CPA $\sim 152^\circ$.
- Median S2 $\Delta r_{\text{peak}} = \mathbf{-35.17\text{ px}}$, median lag $\delta^* = \mathbf{-10.55\text{ px}}$.
- Outward peak fraction is only **0.250**; contiguous outward width is only **6.00°**.
- **Physical Diagnosis**: S2 decisively demonstrates that this historical feature was **not an outward-moving CME**. It represents trailing compression and streamer deflection in the wake of earlier activity, where negative depletion preceded inward positive residuals.

### 6.4 Case Study 4: West-Limb CME (`RET-V2:Track-49`)
Active from Pair 41 to Pair 47 (7 hits) at CPA $\sim 274^\circ$.
- **Normal Outward Propagation (Pairs 41–45)**:
  Median $\Delta r_{\text{peak}} = +13.07\text{ px}$, optimal lag $\delta^* = +14.07\text{ px}$, $Q_{\text{rad, peak}} = 1.000$.
- **Flank Distortion near Boundary (Pair 46)**:
  At Pair 46 ($r_{\text{front}} = 118.5\text{ px}$), the tracker associates with a diffuse southern flank at CPA $261^\circ$. S2 instantly captures this transition: $\delta^*(\theta)$ swings to negative values across the northern half of the lobe as positive emission collapses back to $r = 23\text{ px}$.

![Polar Ridge Pair 44 Track 49](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/polar_ridge_pair_044_trk49.png)
![Heatmap Pair 44 Track 49](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/heatmap_pair_044_trk49.png)

### 6.5 Case Study 5: Pair 38 Transient Candidate (`RET-V2:Track-46`)
Single-observation candidate at Pair 38, CPA $188.6^\circ$.
- $\Delta r_{\text{peak}} = \mathbf{-29.14\text{ px}}$, optimal lag $\delta^* = \mathbf{-25.12\text{ px}}$.
- $Q_{\text{rad, lag}} = 0.000$, contiguous outward width = **4.00°**.
- Classified as inward noise fluctuation; rejected by all S2 outward criteria.

![Polar Ridge Pair 38 Track 46](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/polar_ridge_pair_038_trk46.png)
![Heatmap Pair 38 Track 46](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/heatmap_pair_038_trk46.png)

### 6.6 Case Study 6: Persistent Streamer with Negative Separation (`RET-V2:Track-50`)
Spans 9 observations at CPA $\sim 248^\circ$.
- Despite persisting for 9 observations, median S2 peak separation is **$-14.07\text{ px}$**, and $Q_{\text{rad, peak}}$ is only **0.375**.
- Proves that temporal hit count alone cannot filter out persistent stationary streamers; spatial signed correspondence is essential to detect inward/stationary streamer compression.

### 6.7 Case Study 7: Short-Lived Track with Positive Separation (`RET-V2:Track-13`)
Single-observation track at Pair 13, CPA $226^\circ$.
- Has positive separation ($\Delta r_{\text{peak}} = +19.09\text{ px}, \delta^* = +26.63\text{ px}, Q = 1.0$).
- However, its contiguous angular width is only **$10.0^\circ$** and it disappears after 1 frame.
- Proves that single-frame spatial correspondence must be coupled with multi-frame persistence; neither criterion is sufficient on its own.

### 6.8 Cartesian Spatial Correspondence Overlays
Directly projecting identified positive and negative ridge points onto Cartesian running-difference images visually demonstrates the dipolar structure:

![Cartesian Correspondence Key Cases](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/cartesian_correspondence_key_cases.png)

Yellow tie-line arrows point consistently outward from the negative depletion ridge to the advancing positive front in Pairs 36, 38, and 44, confirming dipolar expansion.

---

## 7. Corrected Frame-Level Visualizations (Resolving Issue 2.A)

Immutable frame-specific track snapshots resolved the empty Panel 8 issue across all 63 pairs. Representative corrected panels:

````carousel
![Pair 36 Corrected Panel](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/corrected_frame_diag_pair_036.png)
<!-- slide -->
![Pair 38 Corrected Panel](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/corrected_frame_diag_pair_038.png)
<!-- slide -->
![Pair 44 Corrected Panel](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/corrected_frame_diag_pair_044.png)
<!-- slide -->
![Pair 46 Corrected Panel](file:///C:/Users/aabab/.gemini/antigravity/brain/643f8462-bebc-40e4-ad1a-1828c176dbad/corrected_frame_diag_pair_046.png)
````

Panel 8 in Pairs 36 and 46 now clearly shows active confirmed track profiles with positive and negative centroids, front indicators, and consistent orange/blue color-coding.

A complete synchronized 63-pair movie is available at:
`experiments/ret_tracking/results/signed_evidence_s2_pa_correspondence/animations/signed_evidence_s2_63pairs.gif`.

---

## 8. Unit Tests & Non-Interference Verification

### 8.1 Unit Tests
Twelve dedicated analytical unit tests in `tests/test_signed_ret_s2.py` cover all required edge cases:
- Analytical outward-shifted profiles ($\delta^* \approx +15\text{ px}, C > 0.95$).
- Analytical inward-shifted profiles ($\delta^* \approx -15\text{ px}, C > 0.95$).
- Exactly aligned profiles ($\delta^* = 0, \Delta r = 0$).
- Multiple competing radial peaks (`is_ambiguous = True`).
- Missing negative evidence handling (`ineligibility_reason = "neg_weak"`).
- Constant/flat radial profiles (zero division handled gracefully).
- Insufficient radial overlap handling.
- Masked coronagraph boundary handling.
- Circular angular boundary wraparound ($0^\circ / 360^\circ$).
- Outer-FOV censoring flag verification.
- Radial support slicing modes (R0, R1, R2).
- Non-interference with reference tracking.

**Result**: 12/12 S2 tests passed. All 52 combined RET unit tests (`test_signed_ret_s2.py`, `test_signed_ret_evidence.py`, `test_ret_v2_time.py`, `test_ret_v1_valley.py`, `test_temporal_evidence_tracking.py`) passed in **2.67s**.

### 8.2 Non-Interference Verification
- Executed the reference RET-V2 tracker and compared all 225 observations across 48 confirmed tracks against baseline `tracks_RET_V2.csv`.
- Discrepancies across candidate IDs, track IDs, CPA, front radius, velocity, and termination: **0** (numerical identity confirmed to $< 10^{-12}$).

---

## 9. Recommendations for Future CME Qualification Gates

Based on S1 and S2 findings, the recommended architecture for post-tracking CME qualification is:
1. **Contiguous Angular Sector Threshold ($\Delta \theta_{\text{cont}} \ge 12^\circ$)**:
   Outward radial ordering must be maintained across a contiguous angular sector of at least $12^\circ$. This single criterion eliminates 100% of single-pixel noise spikes and narrow streamer deflections while preserving all genuine CMEs.
2. **Multi-Frame Radial Ordering ($Q_{\text{radial, peak}} \ge 0.60$ for $\ge 2$ Observations)**:
   Requiring that at least $60\%$ of jointly eligible rays exhibit positive leading negative across at least 2 consecutive observations filters out stationary streamers (e.g. Track 50) and single-frame noise (e.g. Track 13).
3. **Front-Relative Support Window (R1_medium)**:
   Radial profile integration should utilize a front-relative window ($[r_{\text{front}} - 45, r_{\text{front}} + 15]\text{ px}$) to eliminate quiet-Sun background centroid contamination.
4. **Gates to Avoid**:
   - Do **not** use raw evidence ratio gates ($S_{\text{neg}}/S_{\text{pos}}$).
   - Do **not** enforce positive-ahead gating during initial birth observations near the inner occulter ($r < 35\text{ px}$).

---

## 10. Deliverables and Inventory

All primary deliverables are preserved under `experiments/ret_tracking/results/signed_evidence_s2_pa_correspondence/`:

### 10.1 Metrics CSV Files:
- `metrics/per_pa_correspondence.csv` (7,066 PA bin records with peak, centroid, lag, and eligibility details)
- `metrics/per_observation_summary.csv` (225 observation summary records with $Q_{\text{radial}}$ and continuity metrics)
- `metrics/per_track_summary.csv` (75 initiated tracks with aggregate outward consistency and correlation)
- `metrics/cohort_comparison.csv` (5 lifetime cohorts: 1, 2, 3–4, 5–9, 10+ obs)
- `metrics/radial_support_sensitivity.csv` (1,125 evaluation rows across R0, R1_narrow, R1_medium, R1_wide, R2)
- `metrics/event_correspondence.csv` (Cross-configuration track mapping table).

### 10.2 Diagnostic Visualizations:
- `diagnostics/s1_vs_s2_comparison_panels.png` (4-panel S1 vs S2 diagnostic comparison)
- `diagnostics/radial_support_sensitivity.png` (2-panel R0/R1/R2 support sensitivity boxplots)
- `track_diagnostics/cartesian_correspondence_key_cases.png` (6-panel Cartesian ridge overlay with correspondence tie-lines)
- `polar_ridges/polar_ridge_*.png` (Key case PA-wise ridge trajectory plots)
- `correlation_heatmaps/heatmap_*.png` (Key case 2D cross-correlation heatmaps)
- `corrected_s1_visualizations/frame_diag_pair_*.png` (All 63 corrected 8-element diagnostic panels)
- `animations/signed_evidence_s2_63pairs.gif` (Synchronized 63-pair diagnostic animation).

### 10.3 Source Code & Tests:
- `experiments/ret_tracking/signed_evidence_s2_engine.py` (Core S2 correspondence engine)
- `experiments/ret_tracking/run_signed_s2_experiment.py` (Full S2 execution pipeline)
- `experiments/ret_tracking/generate_cartesian_correspondence.py` (Cartesian overlay visualizer)
- `tests/test_signed_ret_s2.py` (12 analytical unit tests, 100% passing)
- `manifest.json` (Provenance metadata with SHA-256 input checksums).
