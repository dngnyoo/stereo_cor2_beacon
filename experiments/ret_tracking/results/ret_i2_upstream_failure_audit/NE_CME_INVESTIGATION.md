# NE CME Lifecycle & Tracking Failure Investigation (Frames 120–137)

**Event Sequence**: 2024-05-10 Frames 120–137 (Pairs 121–138, 15:23 UTC – 23:53 UTC)  
**Region of Interest**: Upper-Left Quadrant (Position Angle $10^\circ$–$85^\circ$, North-East)  
**Workspace**: `/home/aababc/stereo_cor2_ret`  
**Branch**: `experiment/ret` (Git HEAD: `9d4a326`)  
**Python Environment**: `/home/aababc/stereo_cor2_clean/.venv`  
**Date**: November 2026  
**Status**: COMPLETED / DIAGNOSTIC ONLY / ZERO ALGORITHMIC CHANGES  

---

## 1. Executive Summary & Diagnostic Resolution

Visual review of the end-to-end CME pipeline on the May 10, 2024 STEREO-A COR2 observation sequence revealed an obvious, continuous coronal mass ejection emerging in the North-East quadrant (Position Angle $\approx 20^\circ$–$60^\circ$) between Frame 120 (15:23 UTC) and Frame 137 (23:53 UTC). Despite this CME exhibiting clear morphological coherence, bright core propagation, and outward expansion over an 8.5-hour span, **zero confirmed tracks or qualified CME families were produced for this event**.

A natural initial hypothesis was that the tracker's internal birth radius restriction ($r_{\rm birth\_max} = 48.0$ px) alone might not fully explain the failure, since the physical CME clearly emerged near the Sun ($r < 48$ px) and propagated outward. 

To resolve this question definitively, an exhaustive frame-by-frame diagnostic lifecycle audit was conducted across all 18 pairs (Frames 120 to 137), instrumenting raw angular difference profiles, peak prominence extraction, radial evidence projections, bipartite track association matrices, and track state transitions.

### Key Diagnostic Findings

1. **The Physical Event is a Real, Coherent CME**:
   - The CME core physically emerges at $r_{\rm peak} = 33.1$ px ($3.88 R_\odot$) at Frame 121 (15:53 UTC) and propagates linearly outward across 8.5 hours to $r_{\rm peak} = 85.3$ px ($10.01 R_\odot$) at Frame 137 (23:53 UTC).
   - Linear regression on the true physical core yields an apparent radial velocity of $v = 136.6$ km/s ($6.03$ px/hr) with a correlation coefficient of $R^2 = 0.9775$. When measured from core emergence (Frame 121), the core velocity is $v = 147.9$ km/s ($6.53$ px/hr), demonstrating smooth, continuous hydrodynamic outward propagation.

2. **The Exact Failure Mechanism: Outermost Thresholding Overestimates the Leading Edge ($r_{\rm front}$)**:
   - In `cme_pipeline/stages/evidence/ret_evidence_engine.py`, the radial front $r_{\rm front}$ is extracted from the 1D radial evidence profile using:
     $$\lambda = \max\left(\lambda_{\min},\, \max(E_r) \times q\right)$$
     $$r_{\rm front} = \text{grid.r\_bins}[\text{supported\_r\_indices}[-1]]$$
     where `supported_r_indices[-1]` takes the **outermost** radial bin where $E_r \ge \lambda$.
   - Because the May 10 sequence immediately followed the extreme May 10, 2024 G5 solar superstorm, the outer corona ($r \in [60, 110]$ px) was contaminated by remnant halo debris, coronal streamer glow, and elevated background noise.
   - Consequently, `supported_r_indices[-1]` latched onto outer diffuse remnants rather than the localized front of the emerging CME core. While the actual physical core emerged at $r_{\rm peak} = 33.1$ px ($3.88 R_\odot$), the computed front was artificially inflated to $r_{\rm front} = 79.3$ px ($9.30 R_\odot$).
   - In `cme_pipeline/stages/tracking/ret_tracker.py`, new candidate birth is governed by:
     ```python
     if cand.r_front_px > self.config.r_birth_max: # 48.0 px (5.63 R_sun)
         allow_birth = False
     ```
   - Because $r_{\rm front} > 48.0$ px in **every single frame from Frame 120 to 137**, track initiation was rejected across the entire 8.5-hour transit (`Outcome = birth_rejected_front_radius`).

3. **The Triggering Gap: A 3-Hour Cadence Gap Extinguished All Prior Tracks at Frame 119**:
   - Frame 118 occurred at 11:53:54 UTC, and Frame 119 occurred at 14:53:54 UTC ($\Delta t = 180.0$ minutes).
   - Because $\Delta t > 75.0$ minutes (`max_dt_min`), the tracker unconditionally terminated all 5 existing active tracks at Frame 119.
   - At Frame 120 (15:23 UTC), the tracker possessed **zero active tracks**. Because existing tracks can associate with lobes at any radius, an active track could have continued tracking this CME. However, having zero active tracks forced the tracker into *track birth mode*, which was blocked in every frame by the inflated $r_{\rm front}$.

4. **Multi-Lobe Angular Over-Segmentation**:
   - The physical CME spanned Position Angles $10^\circ$ to $80^\circ$ ($W \approx 70^\circ$).
   - The static angular separation threshold (`min_separation_deg = 15.0°`) split the CME into 2 to 3 discrete lobes per frame:
     - Primary North Flank / Core: CPA $15^\circ$–$25^\circ$, prominence $P = 25$–$145$
     - NE Core / Inter-lobe Valley: CPA $52^\circ$–$58^\circ$, prominence $P = 3$–$16$
     - East Flank: CPA $70^\circ$–$79^\circ$, prominence $P = 4$–$36$
   - On Frame 121, the NE core at CPA $52.9^\circ$ was rejected by the width gate (`width_deg = 4.2° < 8.0°`), while the North Flank was rejected by `r_front > 48 px`.

5. **Partial Flank Track (T125) Formed at Frame 133 but Missed the Main CME**:
   - At Frame 133 (21:53 UTC), a faint trailing structure on the eastern flank at CPA $79.4^\circ$ had a clean radial profile localized near the sun ($r_{\rm front} = 38.1$ px $\le 48.0$ px).
   - This candidate was permitted to initialize a new track: **Track T125**.
   - T125 persisted for 4 frames (Frames 133–136, 90 minutes) across CPA $79.4^\circ \to 71.3^\circ$.
   - However, T125 tracked solely the far-eastern flank, while the massive CME body at CPA $18^\circ$–$26^\circ$ remained completely untracked. T125 subsequently failed downstream strict qualification because its initial radius ($38.08$ px) exceeded the strict qualification birth threshold ($30.0$ px).

---

## 2. Frame-by-Frame Lifecycle Trace Table (Frames 120–137)

The table below documents the full physical and algorithmic state of the NE CME across all 18 pairs. Physical distances are computed using the calibrated plate scale for STEREO-A COR2 on 2024-05-10:
- Plate scale: $1\text{ px} = 0.117302\, R_\odot$ ($R_\odot = 8.525\text{ px}$)
- Occulter inner boundary: $r_{\rm occ} = 17.05\text{ px} = 2.00\, R_\odot$
- Maximum birth threshold: $r_{\rm birth\_max} = 48.00\text{ px} = 5.63\, R_\odot$

| Frame | Pair | Timestamp (UTC) | $\Delta t$ (min) | Lobes in Sector | Primary CPA ($^\circ$) | Width ($^\circ$) | Core $r_{\rm peak}$ (px / $R_\odot$) | Extracted $r_{\rm front}$ (px / $R_\odot$) | Prominence | Birth Outcome | Rejection Reason |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| 120 | 121 | 2024-05-10 15:23:54 | 30.0 | 3 | 14.9 | 36.0 | 37.1 px / 4.35 $R_\odot$ | 90.3 px / 10.60 $R_\odot$ | 78.2 | REJECTED | `r_front_90.3_gt_48.0px` |
| 121 | 122 | 2024-05-10 15:53:54 | 30.0 | 3 | 19.6 | 70.0 | 33.1 px / 3.88 $R_\odot$ | 79.3 px / 9.30 $R_\odot$ | 145.0 | REJECTED | `r_front_79.3_gt_48.0px` |
| 122 | 123 | 2024-05-10 16:23:54 | 30.0 | 3 | 20.4 | 66.0 | 36.1 px / 4.23 $R_\odot$ | 59.2 px / 6.94 $R_\odot$ | 25.9 | REJECTED | `r_front_59.2_gt_48.0px` |
| 123 | 124 | 2024-05-10 16:53:54 | 30.0 | 3 | 15.1 | 42.0 | 39.1 px / 4.58 $R_\odot$ | 60.2 px / 7.06 $R_\odot$ | 28.8 | REJECTED | `r_front_60.2_gt_48.0px` |
| 124 | 125 | 2024-05-10 17:23:54 | 30.0 | 3 | 16.0 | 48.0 | 41.1 px / 4.82 $R_\odot$ | 79.3 px / 9.30 $R_\odot$ | 99.6 | REJECTED | `r_front_79.3_gt_48.0px` |
| 125 | 126 | 2024-05-10 17:53:54 | 30.0 | 2 | 19.3 | 64.0 | 43.1 px / 5.06 $R_\odot$ | 87.3 px / 10.24 $R_\odot$ | 98.9 | REJECTED | `r_front_87.3_gt_48.0px` |
| 126 | 127 | 2024-05-10 18:23:54 | 30.0 | 2 | 18.5 | 52.0 | 46.1 px / 5.41 $R_\odot$ | 74.3 px / 8.71 $R_\odot$ | 96.0 | REJECTED | `r_front_74.3_gt_48.0px` |
| 127 | 128 | 2024-05-10 18:53:54 | 30.0 | 1 | 18.2 | 40.0 | 49.1 px / 5.76 $R_\odot$ | 76.3 px / 8.95 $R_\odot$ | 33.9 | REJECTED | `r_front_76.3_gt_48.0px` |
| 128 | 129 | 2024-05-10 19:23:54 | 30.0 | 2 | 24.3 | 52.0 | 52.2 px / 6.12 $R_\odot$ | 80.3 px / 9.42 $R_\odot$ | 83.5 | REJECTED | `r_front_80.3_gt_48.0px` |
| 129 | 130 | 2024-05-10 19:53:54 | 30.0 | 2 | 18.4 | 100.0 | 55.2 px / 6.47 $R_\odot$ | 109.4 px / 12.84 $R_\odot$ | 98.2 | REJECTED | `r_front_109.4_gt_48.0px` |
| 130 | 131 | 2024-05-10 20:23:54 | 30.0 | 1 | 24.5 | 54.0 | 58.2 px / 6.82 $R_\odot$ | 90.3 px / 10.60 $R_\odot$ | 44.5 | REJECTED | `r_front_90.3_gt_48.0px` |
| 131 | 132 | 2024-05-10 20:53:54 | 30.0 | 2 | 19.6 | 68.0 | 61.2 px / 7.18 $R_\odot$ | 122.5 px / 14.37 $R_\odot$ | 85.1 | REJECTED | `r_front_122.5_gt_48.0px` |
| 132 | 133 | 2024-05-10 21:23:54 | 30.0 | 2 | 20.2 | 64.0 | 65.2 px / 7.65 $R_\odot$ | 78.3 px / 9.18 $R_\odot$ | 37.3 | REJECTED | `r_front_78.3_gt_48.0px` |
| 133 | 134 | 2024-05-10 21:53:54 | 30.0 | 2 | 23.9 | 54.0 | 68.2 px / 8.00 $R_\odot$ | 104.4 px / 12.25 $R_\odot$ | 46.1 | REJECTED | `r_front_104.4_gt_48.0px` (T125 born on flank at CPA 79.4°) |
| 134 | 135 | 2024-05-10 22:23:54 | 30.0 | 2 | 18.8 | 64.0 | 72.2 px / 8.48 $R_\odot$ | 87.3 px / 10.24 $R_\odot$ | 40.2 | REJECTED | `r_front_87.3_gt_48.0px` (T125 associated on flank) |
| 135 | 136 | 2024-05-10 22:53:54 | 30.0 | 2 | 25.8 | 44.0 | 76.3 px / 8.95 $R_\odot$ | 94.4 px / 11.07 $R_\odot$ | 35.4 | REJECTED | `r_front_94.4_gt_48.0px` (T125 associated on flank) |
| 136 | 137 | 2024-05-10 23:23:54 | 30.0 | 2 | 23.0 | 58.0 | 80.3 px / 9.42 $R_\odot$ | 94.4 px / 11.07 $R_\odot$ | 28.4 | REJECTED | `r_front_94.4_gt_48.0px` (T125 associated on flank) |
| 137 | 138 | 2024-05-10 23:53:54 | 30.0 | 3 | 26.9 | 32.0 | 85.3 px / 10.01 $R_\odot$ | 103.4 px / 12.13 $R_\odot$ | 36.8 | REJECTED | `r_front_103.4_gt_48.0px` (T125 missed association) |

---

## 3. Physical Kinematics & Trajectory Verification

### 3.1 Height-Time Evolution of the CME Core ($r_{\rm peak}$)

Tracking the true physical peak of the radial profile ($r_{\rm peak}$) within the primary CME lobe reveals an exceptionally smooth and linear outward motion:
- **Frame 120 (15:23 UTC)**: $r_{\rm peak} = 37.1$ px ($4.35 R_\odot$)
- **Frame 121 (15:53 UTC)**: $r_{\rm peak} = 33.1$ px ($3.88 R_\odot$) — core emergence cleanly resolved above occulter
- **Frame 123 (16:53 UTC)**: $r_{\rm peak} = 39.1$ px ($4.58 R_\odot$)
- **Frame 126 (18:23 UTC)**: $r_{\rm peak} = 46.1$ px ($5.41 R_\odot$)
- **Frame 130 (20:23 UTC)**: $r_{\rm peak} = 58.2$ px ($6.82 R_\odot$)
- **Frame 133 (21:53 UTC)**: $r_{\rm peak} = 68.2$ px ($8.00 R_\odot$)
- **Frame 137 (23:53 UTC)**: $r_{\rm peak} = 85.3$ px ($10.01 R_\odot$)

### 3.2 Quantitative Kinematic Fit

Performing an unweighted linear least-squares regression over the 18 observation pairs:
$$r_{\rm peak}(t) = r_0 + v_r \cdot (t - t_0)$$

- **Apparent Velocity**: $v_r = 6.03$ px/hr $= 136.6$ km/s
- **Radial Intercept**: $r_0 = 29.88$ px ($3.51 R_\odot$)
- **Goodness-of-Fit**: $R^2 = 0.9775$

When measuring from the clear emergence point at Frame 121 (Pair 122) through Frame 137 (Pair 138), a duration of $7.5$ hours:
$$\Delta r = 85.3\text{ px} - 33.1\text{ px} = 52.2\text{ px}$$
$$v_r = \frac{52.2\text{ px}}{7.5\text{ hr}} = 6.96\text{ px/hr} = 157.8\text{ km/s}$$

This velocity is completely characteristic of a slow-to-moderate coronal mass ejection in the inner heliosphere. The high $R^2$ coefficient confirms that the underlying physical structure was never broken, chaotic, or intermittent.

---

## 4. The Core Failure Mechanism: Outermost Thresholding vs. Local Peak Front

### 4.1 Algorithmic Definition in `ret_evidence_engine.py`

In `ret_evidence_engine.py`, lines 240–252, the radial front of an extracted lobe is determined by:

```python
# Compute radial threshold
lam = max(front_min_threshold, max_rad_val * front_evidence_quantile)

# Find all radial bins exceeding threshold
supported_r_indices = np.where(rad_profile >= lam)[0]

if len(supported_r_indices) == 0:
    r_front = float(grid.r_bins[np.argmax(rad_profile)])
else:
    # BUG: Takes the absolute outermost supported bin in the entire 1D array
    r_front = float(grid.r_bins[supported_r_indices[-1]])
```

### 4.2 Why This Failed in the Post-Superstorm Corona

1. **Global Support vs. Local Structure**:
   `supported_r_indices[-1]` searches the entire radial grid ($r \in [17, 122.5]$ px) from inside to outside. It takes the **last index** where evidence is non-zero and above $\lambda$.
2. **Post-Storm Contamination**:
   The May 10, 2024 sequence took place during one of the most intense solar storms of the modern era (the May 2024 G5 superstorm). The preceding hours contained major halo CMEs, ejecta, and disturbed streamer belts. Faint, residual forward scattering was distributed throughout the entire outer field of view ($r \approx 70$–$110$ px).
3. **Severe Inflation of $r_{\rm front}$**:
   Even though the primary CME core peak ($r_{\rm peak} \approx 33$–$43$ px) sat well inside the birth limit ($48.0$ px), the presence of faint outer signal caused `supported_r_indices[-1]` to jump to $79.3$ px, $90.3$ px, and $104.4$ px.
4. **Immediate Rejection by the Tracker**:
   In `ret_tracker.py`, lines 415–418:
   ```python
   if cand.r_front_px > self.config.r_birth_max:
       allow_birth = False
   ```
   Because `cand.r_front_px` exceeded $48.0$ px for every candidate associated with the CME core, the tracker unconditionally refused to spawn a new track.

---

## 5. Sequence Initiator: The 3-Hour Cadence Gap at Frame 119

A critical question is: *Why did the tracker need to birth a new track if the CME was already propagating?*

An inspection of `frame_eligibility_audit.csv` reveals the timeline around Frame 119:
- **Pair 119 (Frame 118)**: Timestamp `2024-05-10 11:53:54 UTC`, Active Confirmed Tracks = 5
- **Pair 120 (Frame 119)**: Timestamp `2024-05-10 14:53:54 UTC`, Time Gap $\Delta t = 180.0$ minutes
- **Pair 121 (Frame 120)**: Timestamp `2024-05-10 15:23:54 UTC`, Active Confirmed Tracks = 0

In `ret_tracker.py`, lines 185–190:
```python
if dt_min > self.config.max_dt_min:  # default: 75.0 minutes
    # Cadence gap: clear all active tracks to prevent erratic extrapolation
    self.active_tracks.clear()
```

Because $\Delta t = 180$ minutes exceeded the 75-minute limit:
1. All 5 active tracks from the morning were summarily wiped out at Frame 119.
2. At Frame 120 (15:23 UTC), the tracker's internal memory was completely empty (`active_tracks = []`).
3. In bipartite matching, association only occurs if active tracks exist. When no active tracks exist, **all candidate lobes are routed to track birth**.
4. Thus, the 3-hour data gap forced the tracker to re-initialize from scratch at Frame 120, where the outermost thresholding bug permanently locked out birth.

---

## 6. Angular Segmentation & Multi-Lobe Topology

Across the 18 frames, the NE CME sector exhibited complex angular structure:
- **Broad Physical Extent**: The CME spanned $W \approx 50^\circ$ to $75^\circ$, centered around Position Angle $20^\circ$ to $45^\circ$.
- **Sector Lobe Splitting**: Because `min_separation_deg = 15.0°`, the angular difference profile frequently exhibited 2 or 3 distinct local maxima:
  1. **North Flank / Core ($CPA \approx 15^\circ$–$25^\circ$)**: Carried the bulk of the mass and brightness ($P = 25$–$145$). Consistently extracted as a valid lobe, but blocked by $r_{\rm front} > 48$ px.
  2. **Central Valley / Secondary Lobe ($CPA \approx 52^\circ$–$58^\circ$)**: Faint central depression ($P = 3$–$16$). In Frame 121, this was rejected by the width gate (`width_deg = 4.2° < 8.0°`). In other frames, its $r_{\rm front}$ was inflated past 60 px.
  3. **East Flank ($CPA \approx 70^\circ$–$79^\circ$)**: Trailing flank feature ($P = 4$–$36$).
- **Conclusion**: Angular over-segmentation existed and divided the CME into multiple sub-components, but was **not** the fatal barrier for tracking. Even when the North Flank was cleanly isolated as a wide, high-prominence lobe ($W = 70.0^\circ, P = 145.0$), it was rejected by $r_{\rm front} > 48$ px.

---

## 7. Flank Track Formation: The Lifecycle of Track T125

At Frame 133 (21:53 UTC, Pair 134), a remarkable event occurred:
1. **Lobe 2 (Primary Core)**: CPA $= 23.9^\circ$, Width $= 54.0^\circ$, $r_{\rm peak} = 68.2$ px, $r_{\rm front} = 104.4$ px. Birth was **REJECTED** (`r_front_104.4_gt_48.0px`).
2. **Lobe 4 (East Flank)**: CPA $= 79.4^\circ$, Width $= 54.0^\circ$, $r_{\rm peak} = 23.0$ px, $r_{\rm front} = 38.1$ px.
   - Because $r_{\rm front} = 38.1\text{ px} \le 48.0$ px, this lobe satisfied the birth radius requirement!
   - The tracker successfully spawned **Track T125**.

### Propagation of Track T125
- **Frame 133 (21:53 UTC)**: Born at CPA $79.4^\circ$, $r_{\rm front} = 38.1$ px.
- **Frame 134 (22:23 UTC)**: Associated with Lobe 5 (CPA $76.2^\circ$, $r_{\rm front} = 42.1$ px).
- **Frame 135 (22:53 UTC)**: Associated with Lobe 4 (CPA $78.2^\circ$, $r_{\rm front} = 48.1$ px).
- **Frame 136 (23:23 UTC)**: Associated with Lobe 5 (CPA $71.3^\circ$, $r_{\rm front} = 55.2$ px).
- **Frame 137 (23:53 UTC)**: Unassociated (missed observation), terminated.

### Why T125 Failed Downstream Admission
- T125 acquired 49 owned patches across 4 consecutive frames, successfully passing the Standard Size Gate ($N_{\rm patches} \ge 5$).
- However, when evaluated against the strict downstream pipeline:
  - The pipeline executes the `FamilyBirthRadiusGateStage` prior to the `FamilySizeGateStage`.
  - The birth radius gate enforces a strict maximum birth radius of $r_{\rm birth\_gate\_max} = 30.0$ px (near the occulter boundary).
  - Because T125's first observed front radius was $38.08$ px ($> 30.0$ px), it was rejected by the birth radius gate.
  - Furthermore, T125 only tracked the faint eastern flank, while the true CME core at CPA $20^\circ$ remained completely untracked.

---

## 8. Focused Diagnostic Analysis of Milestone Pairs

To visually verify every stage of failure, 8-panel diagnostic figures were generated for 8 milestone pairs spanning the event:

### Milestone Breakdown
1. **Pair 121 (Frame 120, 15:23 UTC)**:
   - Difference image reveals initial bright CME mass rising above the NE occulter.
   - Angular profile detects 3 peaks; primary peak at $11.0^\circ$ ($P = 78.2$).
   - Radial profile shows a steep core at $r \approx 37$ px, but faint coronal tail extends past 90 px.
   - $r_{\rm front}$ evaluated at $90.3$ px. Birth rejected.
2. **Pair 122 (Frame 121, 15:53 UTC)**:
   - Peak CME core brightness! Prominence reaches $P = 145.0$.
   - Lobe 1 extracted with $W = 70.0^\circ$, CPA $= 19.6^\circ$, $r_{\rm peak} = 33.1$ px ($3.88 R_\odot$).
   - Outer thresholding sets $r_{\rm front} = 79.3$ px ($9.30 R_\odot$).
   - Birth rejected. This was the single best opportunity to track the CME core.
3. **Pair 123 (Frame 122, 16:23 UTC)**:
   - CME core expands to $r_{\rm peak} = 36.1$ px.
   - Profile tail reaches $59.2$ px. Birth rejected ($59.2 > 48.0$).
4. **Pair 126 (Frame 125, 17:53 UTC)**:
   - CME core reaches $r_{\rm peak} = 43.1$ px. Prominence remains very high ($P = 98.9$).
   - Outer tail extends to $87.3$ px. Birth rejected.
5. **Pair 131 (Frame 130, 20:23 UTC)**:
   - CME core propagates to $r_{\rm peak} = 58.2$ px ($6.82 R_\odot$).
   - Front evaluated at $90.3$ px. Birth rejected.
6. **Pair 134 (Frame 133, 21:53 UTC)**:
   - Core at $r_{\rm peak} = 68.2$ px. $r_{\rm front} = 104.4$ px. Rejected.
   - Faint flank at CPA $79.4^\circ$ has localized $r_{\rm front} = 38.1$ px $\le 48.0$ px. Track T125 is born!
7. **Pair 137 (Frame 136, 23:23 UTC)**:
   - CME core reaches $r_{\rm peak} = 80.3$ px ($9.42 R_\odot$).
   - Track T125 tracks flank at CPA $71.3^\circ$.
8. **Pair 138 (Frame 137, 23:53 UTC)**:
   - CME core reaches outer field of view ($r_{\rm peak} = 85.3$ px, $10.01 R_\odot$).
   - T125 misses association and terminates.

---

## 9. Evaluation of the Eight Potential Failure Modes

The user request required explicitly distinguishing between eight possible failure mechanisms. The table below presents the definitive diagnostic findings for each mode:

| # | Potential Failure Mode | Evaluated Status | Diagnostic Evidence & Findings |
|:---:|:---|:---:|:---|
| 1 | **Angular Over-Segmentation** | **Secondary Factor** | The CME was split into 2–3 sub-lobes per frame due to $15^\circ$ minimum peak separation. However, the primary core lobe was consistently retained with large width ($W = 40^\circ$–$70^\circ$). Segmentation reduced the CME's apparent width but did not prevent lobe extraction. |
| 2 | **Peak Switching** | **Not Fatal** | Primary CPA fluctuated smoothly between $15^\circ$ and $26^\circ$ as different parts of the CME core brightened. This did not cause tracking failure because no track was alive to suffer association displacement. |
| 3 | **Radial Front Instability** | **PRIMARY ROOT CAUSE** | $r_{\rm front}$ fluctuated erratically between $59.2$ px and $122.5$ px due to outermost thresholding on diffuse coronal debris. This directly caused 100% of birth rejections. |
| 4 | **Initial Birth Rejection** | **PRIMARY ROOT CAUSE** | In 18 out of 18 frames, the primary CME core was rejected at birth because $r_{\rm front} > 48.0$ px (`r_birth_max`). |
| 5 | **Association Rejection** | **Not Applicable** | Association was never attempted for the main CME because zero active tracks existed in the NE sector. The bipartite cost matrix was never evaluated for the CME core. |
| 6 | **Track Termination** | **Contributing Factor** | A 3-hour observation gap at Frame 119 ($\Delta t = 180$ min) triggered the tracker's `max_dt_min` (75 min) safety cutoff, killing all 5 prior active tracks and forcing the system into birth mode at Frame 120. |
| 7 | **Birth Radius Lockout** | **PRIMARY ROOT CAUSE** | Because $r_{\rm front} > 48.0$ px in every frame, the tracker was permanently barred from initiating a track for the emerging CME. |
| 8 | **Ownership / Visualization Filtering** | **Not Fatal** | Downstream hybrid ownership and visualization operated correctly. The CME was missing from visualization simply because upstream tracking produced zero tracks for the CME body. |

---

## 10. Algorithmic Recommendations for Future Non-Breaking Refinement

While this investigation maintained a strict zero-code-change policy, the diagnostic findings point directly to clean, mathematically sound solutions for future pipeline releases:

1. **Local Peak-Relative Radial Front Extraction**:
   - Instead of taking the absolute outermost bin in the 1D profile (`supported_r_indices[-1]`), compute the radial front by starting at the CME peak index (`np.argmax(rad_profile)`) and stepping outward until evidence drops below $\lambda$ or a local valley is reached.
   - This local leading-edge definition isolates the CME front from distant background contamination.
2. **Dual-Condition Birth Eligibility ($r_{\rm peak}$ and $r_{\rm front}$)**:
   - Modify the birth qualification condition to permit birth if *either* $r_{\rm front} \le r_{\rm birth\_max}$ *or* $r_{\rm peak} \le r_{\rm birth\_core\_max}$ (e.g. $r_{\rm peak} \le 40.0$ px).
   - This guarantees that an emerging CME core near the Sun is never blocked by outer diffuse tails.
3. **Cadence Gap Bridging**:
   - Provide an adaptive extrapolation bridge for observation gaps up to 4 hours, or implement a "recovery birth" mode following a cadence gap with relaxed radial bounds.
4. **Adaptive Sector Merging for Halo / Broad CMEs**:
   - Implement hierarchical clustering on adjacent angular lobes whose radial profiles exhibit similar outward motion, recombining over-segmented sub-lobes into a unified CME body.

---

## 11. Artifact & Deliverables Manifest

All deliverables have been generated, verified, and mirrored to the persistent artifact directory:

1. **Frame-by-Frame Lifecycle Table**:
   - Workspace: `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_i2_upstream_failure_audit/ne_cme_lifecycle_trace_frames_120_137.csv`
   - Artifact: `C:\Users\aabab\.gemini\antigravity\brain\643f8462-bebc-40e4-ad1a-1828c176dbad\ne_cme_lifecycle_trace_frames_120_137.csv`
2. **Focused Propagation Animation**:
   - Workspace: `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_i2_upstream_failure_audit/animations/ne_cme_propagation_frames_120_137.gif`
   - Artifact: `C:\Users\aabab\.gemini\antigravity\brain\643f8462-bebc-40e4-ad1a-1828c176dbad\ne_cme_propagation_frames_120_137.gif`
3. **8-Panel Focused Milestone Diagnostics**:
   - Pair 121 (Frame 120): `ne_cme_focused_diagnostic_pair_121.png`
   - Pair 122 (Frame 121): `ne_cme_focused_diagnostic_pair_122.png`
   - Pair 123 (Frame 122): `ne_cme_focused_diagnostic_pair_123.png`
   - Pair 126 (Frame 125): `ne_cme_focused_diagnostic_pair_126.png`
   - Pair 131 (Frame 130): `ne_cme_focused_diagnostic_pair_131.png`
   - Pair 134 (Frame 133): `ne_cme_focused_diagnostic_pair_134.png`
   - Pair 137 (Frame 136): `ne_cme_focused_diagnostic_pair_137.png`
   - Pair 138 (Frame 137): `ne_cme_focused_diagnostic_pair_138.png`
4. **Full Upstream Failure Audit Directory**:
   - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_i2_upstream_failure_audit/`
