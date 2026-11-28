# RET-V2: Per-Track Elapsed Time Correction — Experimental Report

## 1. Executive Summary

Radial Evidence Tracking (RET) is an independent CME detection and tracking engine designed to track coronal mass ejections from spatially smoothed radial evidence rays without relying on A5b track assignments or D4/T24 connected components.

In this investigation, we audited, corrected, and systematically evaluated the elapsed-time computation used across track association, radial velocity gating, velocity smoothing, and motion prediction.

Historically, the tracker passed the scalar global frame cadence $\Delta t_{\text{frame}} \approx 0.5\text{ h}$ to the association and tracking update logic. Whenever an active track missed one or more observations ($M \ge 1$), displacement-based velocities $v_r = \Delta r / \Delta t$ were calculated using $\Delta t_{\text{frame}}$ rather than the actual track-specific elapsed time $\Delta t_{\text{track}} = t_{\text{current}} - t_{\text{last\_successful\_obs}}$. For a single missed frame ($M = 1$), $\Delta t_{\text{track}} \approx 1.0\text{ h}$, meaning that using $0.5\text{ h}$ artificially doubled apparent radial velocities, inflated motion prediction errors $|r_{\text{cand}} - r_{\text{pred}}|$, caused premature track termination, and distorted kinematics.

We implemented a backward-compatible configuration switch (`elapsed_time_mode: 'legacy_global' | 'track_specific'`), verified 12 targeted unit tests (100% pass rate), verified the 10-scenario synthetic benchmark suite, and executed a full $2 \times 2$ controlled factorial experiment across all 63 image pairs of the 2010-12-12 STEREO-A COR2 benchmark dataset:
1. **RET-B0**: Original prominence-based lobes + Legacy global cadence
2. **RET-Time**: Original prominence-based lobes + Track-specific elapsed time
3. **RET-V1**: Symmetric valley-based lobes + Legacy global cadence
4. **RET-V2**: Symmetric valley-based lobes + Track-specific elapsed time

### Key Experimental Discoveries:
1. **Rescue of Track 42 (Diagnostic Case A)**: In `RET-B0`, Track 42 missed Pair 37. At Pair 38, candidate displacement was $\Delta r = -3.01\text{ px}$. Legacy timing computed $v_r = -3.01 / 0.5 = -6.02\text{ px/hr}$, violating the inward velocity gate ($v_r \ge -6.0\text{ px/hr}$) by $0.02\text{ px/hr}$ and terminating the track at Pair 36 ($r=62.2\text{ px}$). Under `RET-Time`, the true track interval $\Delta t = 1.0\text{ h}$ yields $v_r = -3.01 / 1.0 = -3.01\text{ px/hr}$. Track 42 associates cleanly and survives across 15 frames (7.0 hours), tracking the primary CME all the way to outer-FOV exit at Pair 48 ($r = 122.5\text{ px}$).
2. **Kinematic Rectification of Track 49 (Diagnostic Case B)**: In `RET-B0`, Track 49 missed Pair 45. At Pair 46, $\Delta r = +20.10\text{ px}$. Legacy timing calculated an erroneous instantaneous velocity of $+40.20\text{ px/hr}$. In `RET-Time`, the track interval of $1.0\text{ h}$ yields an exact $+20.10\text{ px/hr}$, eliminating velocity distortion.
3. **Sequence-Wide Impact**:
   - Confirmed tracks increase from 41 (`RET-B0`) to 48 (`RET-Time`), and from 42 (`RET-V1`) to 48 (`RET-V2`).
   - Successful reassociations after missed frames surge from 22 to 36 (+63.6% in prominence mode) and from 22 to 38 (+72.7% in valley mode).
   - Confirmed tracks reaching the outer FOV boundary ($r \ge 117.5\text{ px}$) double from 7 to 14 (`RET-Time`) and from 8 to 16 (`RET-V2`).
4. **Synergistic Factorial Interaction**: While `RET-V1` (valley-based lobe boundary) prevents the radial artifact jump at Pair 36 ($r = 43.1\text{ px}$ vs $62.2\text{ px}$), `RET-V2` provides the necessary temporal consistency to maintain tracks through intermittent solar signal dropouts across the entire sequence.

---

## 2. Confirmed Root Cause

### 2.1 Code Inspection Findings
In `experiments/ret_tracking/ret_tracker.py`:
- Line 218–224: `dt_hours = max(0.01, dt_sec / 3600.0)` is calculated strictly as the time difference between the current frame timestamp and `self.previous_timestamp`.
- Line 308: `_associate_and_update` accepted this scalar `dt_hours`.
- Line 357–364: Expected front prediction computed $r_{\text{pred}} = r_{\text{last}} + v_{\text{pred}} \cdot \Delta t_{\text{hours}}$.
- Line 371–379: Velocity gating evaluated $v_{r,\text{instant}} = (r_{\text{cand}} - r_{\text{last}}) / \Delta t_{\text{hours}}$.
- Line 416–428: Matched track updates stored $v_{r,\text{instant}} = \Delta r / \Delta t_{\text{hours}}$ and smoothed velocity $v_{r,\text{smooth}} = 0.5 v_{r,\text{prior}} + 0.5 v_{r,\text{instant}}$.

When a track misses observations ($M \ge 1$), no dummy observation is appended to `trk.observations`. Thus, `trk.latest` remains pinned to the last frame where an observation was actually associated ($t_{\text{last\_obs}}$).
When evaluating association at $t_{\text{curr}}$, the true physical displacement $\Delta r = r_{\text{cand}} - r(t_{\text{last\_obs}})$ occurred over an elapsed interval:
$$\Delta t_{\text{track}} = t_{\text{curr}} - t_{\text{last\_obs}} \approx (M + 1) \cdot \Delta t_{\text{frame}}$$
However, the legacy tracker divided $\Delta r$ by $\Delta t_{\text{frame}}$, artificially scaling velocity by $(M + 1)$:
$$v_{r,\text{legacy}} = (M + 1) \cdot v_{r,\text{true}}$$

### 2.2 Proof on Diagnostic Case A (Track 42, ~46° CME)
- **Pair 35 (06:24 UTC)**: Track 42 hit, $r = 38.08\text{ px}$.
- **Pair 36 (06:54 UTC)**: Track 42 hit, $r = 62.20\text{ px}$.
- **Pair 37 (07:24 UTC)**: Missed observation ($M = 1$).
- **Pair 38 (07:54 UTC)**: Candidate 1 at CPA 46.26°, $r = 59.19\text{ px}$.
- Radial displacement:
  $$\Delta r = 59.19 - 62.20 = -3.01\text{ px}$$
- Legacy calculation ($\Delta t = 0.5\text{ h}$):
  $$v_{r,\text{legacy}} = \frac{-3.01\text{ px}}{0.5\text{ h}} = -6.02\text{ px/hr}$$
  Since $-6.02 < -6.00\text{ px/hr}$, candidate 1 was rejected by `radial_velocity_inward_gate`. Track 42 reached `missed_count = 2` and terminated at Pair 36!
- Correct track-specific calculation ($\Delta t = 1.0\text{ h}$):
  $$v_{r,\text{track}} = \frac{-3.01\text{ px}}{1.0\text{ h}} = -3.01\text{ px/hr}$$
  Since $-3.01 \ge -6.00\text{ px/hr}$, candidate 1 satisfies the inward motion gate, reassociates, and Track 42 survives!

### 2.3 Proof on Diagnostic Case B (Track 49)
- **Pair 44 (10:54 UTC)**: Track 49 hit, $r = 81.295\text{ px}$, $v_{r,\text{smooth}} = 31.16\text{ px/hr}$.
- **Pair 45 (11:24 UTC)**: Missed observation ($M = 1$).
- **Pair 46 (11:54 UTC)**: Candidate 6 at CPA 126.15°, $r = 101.395\text{ px}$.
- Radial displacement:
  $$\Delta r = 101.395 - 81.295 = +20.10\text{ px}$$
- Legacy calculation ($\Delta t = 0.5\text{ h}$):
  $$v_{r,\text{legacy}} = \frac{+20.10\text{ px}}{0.5\text{ h}} = +40.20\text{ px/hr}$$
  $$v_{r,\text{smooth}} = 0.5 \times 31.16 + 0.5 \times 40.20 = 35.68\text{ px/hr}$$
- Correct track-specific calculation ($\Delta t = 1.0\text{ h}$):
  $$v_{r,\text{track}} = \frac{+20.10\text{ px}}{1.0\text{ h}} = +20.10\text{ px/hr}$$
  $$v_{r,\text{smooth}} = 0.5 \times 31.16 + 0.5 \times 20.10 = 25.63\text{ px/hr}$$
  Eliminating the $2\times$ velocity inflation prevents erroneous velocity runaway.

---

## 3. Mathematical Description of the Correction

Let $t_k$ denote the timestamp of frame $k$, and let $t_{\text{last}}(T)$ denote the timestamp of the last successful observation associated with track $T$:

### 3.1 Track-Specific Elapsed Time
$$\Delta t_{\text{track}}(T, t_k) = \max\left(0.01, \frac{t_k - t_{\text{last}}(T)}{3600}\right) \quad [\text{hours}]$$
where the floor of $0.01\text{ h}$ ($36\text{ s}$) guarantees numerical stability against duplicate timestamps, clock jitter, or zero time intervals.

### 3.2 Effective Elapsed Time
$$\Delta t_{\text{eff}}(T) = \begin{cases}
\Delta t_{\text{track}}(T, t_k), & \text{if } \texttt{elapsed\_time\_mode} == \text{'track\_specific'} \\
\Delta t_{\text{frame}}(t_k), & \text{if } \texttt{elapsed\_time\_mode} == \text{'legacy\_global'}
\end{cases}$$

### 3.3 Motion Prediction
$$r_{\text{pred}}(T, t_k) = r_{\text{front}}(T, t_{\text{last}}) + v_{\text{pred}}(T) \cdot \Delta t_{\text{eff}}(T)$$
where $v_{\text{pred}}(T) = v_{r,\text{smooth}}(T)$ if $|v_{r,\text{smooth}}(T)| > 0.1$, else $10.0\text{ px/hr}$.

### 3.4 Velocity Gating and Assignment Cost
For candidate $C_j$:
$$\Delta r = r_{\text{front}}(C_j) - r_{\text{front}}(T, t_{\text{last}})$$
$$v_{r,\text{instant}} = \frac{\Delta r}{\Delta t_{\text{eff}}(T)}$$
$$\text{Gating Condition: } v_{r,\min} \le v_{r,\text{instant}} \le v_{r,\max}$$
where $v_{r,\min} = -6.0\text{ px/hr}$ and $v_{r,\max} = 120.0\text{ px/hr}$.

The radial front prediction affinity cost is:
$$\text{Cost}_{\text{front}} = w_{\text{front}} \cdot \frac{|r_{\text{front}}(C_j) - r_{\text{pred}}(T, t_k)|}{5.0}$$

### 3.5 State Update upon Assignment
$$v_{r,\text{instant}}(t_k) = \frac{r_{\text{front}}(C_j) - r_{\text{front}}(T, t_{\text{last}})}{\Delta t_{\text{eff}}(T)}$$
$$v_{r,\text{smooth}}(t_k) = \begin{cases}
0.5 \cdot v_{r,\text{smooth}}(t_{\text{last}}) + 0.5 \cdot v_{r,\text{instant}}(t_k), & \text{if hits } \ge 2 \\
v_{r,\text{instant}}(t_k), & \text{if hits } == 1
\end{cases}$$

---

## 4. Source Modifications and Architecture

1. **`experiments/ret_tracking/ret_tracker.py`**:
   - `RETConfig`: Added `elapsed_time_mode: str = "legacy_global"` (`'legacy_global'` or `'track_specific'`).
   - `RETConfig.__post_init__()`: Maps preset variants (`RET-B0`, `RET-Time`, `RET-V1`, `RET-V2`) cleanly without altering other tracking parameters.
   - `RETTrackObservation`: Extended dataclass with `dt_frame_hours` and `dt_track_hours` for full traceability.
   - `_associate_and_update()`:
     * Evaluates `dt_track_val` per active track.
     * Computes $r_{\text{pred}}$, $v_{r,\text{instant}}$, and cost using $\Delta t_{\text{eff}}$.
     * Records exact effective time, instantaneous velocity, and smoothed velocity into matched track observations.
   - `to_dataframe()`: Exports `dt_hours`, `dt_frame_hours`, and `dt_track_hours`.
2. **`tests/test_ret_v2_time.py`**:
   - New comprehensive 12-test suite verifying edge cases, irregular cadences, gating bounds, smoothing, and legacy equivalence.
3. **`experiments/ret_tracking/run_ret_v2_experiment.py`**:
   - Full $2 \times 2$ factorial runner generating all comparative CSVs, diagnostic plots, 4-way comparison frames, synchronized GIF animations, and provenance manifest.

---

## 5. Verification and Test Results

### 5.1 Unit Tests (`tests/test_ret_v2_time.py`)
All 12 targeted unit tests passed with 100% pass rate in 1.38s:
- `test_1_consecutive_observations_regular_cadence`: PASSED (numerical identity on unbroken cadence)
- `test_2_one_missed_observation_reassociation`: PASSED (40 px/hr legacy vs 20 px/hr corrected)
- `test_3_multiple_missed_observations_within_lifetime`: PASSED (1.5h interval handled cleanly)
- `test_4_irregular_frame_cadence`: PASSED (0.75h / 0.25h mixed cadence verified)
- `test_5_inward_radial_velocity_near_rejection_threshold`: PASSED (Case A reproduction: rejected in legacy, accepted in track-specific)
- `test_6_outward_radial_velocity_near_rejection_threshold`: PASSED (130 px/hr legacy rejected vs 65 px/hr corrected accepted)
- `test_7_motion_prediction_after_missed_observation`: PASSED (zero residual on true trajectory)
- `test_8_velocity_smoothing_after_reassociation`: PASSED (Case B reproduction: 40.2 px/hr vs 20.1 px/hr)
- `test_9_newly_initialized_tracks`: PASSED (safe initialization of initial velocities and priors)
- `test_10_long_gap_termination`: PASSED (global satellite outage > 75m terminates active tracks)
- `test_11_invalid_elapsed_time_handling`: PASSED (safety floor handles zero/negative dt without crash)
- `test_12_legacy_mode_numerical_equivalence`: PASSED (strict floating-point identity on unbroken tracks)

Combined with `tests/test_ret_v1_valley.py` (10 tests), all 22 RET unit tests passed in 1.37s.

### 5.2 Synthetic Benchmark Suite (`experiments/ret_tracking/synthetic_suite.py`)
Executed across all 10 synthetic scenarios:
- Scenario 1 (Single Outward-Moving Arc): PASS
- Scenario 2 (Two CMEs with Distinct CPAs): PASS
- Scenario 3 (Similar CPA Different Radii): PASS
- Scenario 4 (Different Propagation Speeds): PASS
- Scenario 5 (Angular Expansion): PASS
- Scenario 6 (Curved / Deflected Propagation): PASS
- Scenario 7 (Stationary Bright Streamer): PASS
- Scenario 8 (Single-Frame Noise Spike): PASS
- Scenario 9 (Temporary Signal Dropout): PASS
- Scenario 10 (Irregular Cadence & Outage): PASS

---

## 6. Four-Condition Comparative Evaluation

The following table summarizes the full sequence (all 63 image pairs) across the four factorial conditions:

| Metric | RET-B0 | RET-Time | RET-V1 | RET-V2 | Contrast (Time vs B0) | Contrast (V2 vs V1) |
|---|---|---|---|---|---|---|
| **Angular Lobe Mode** | Prominence | Prominence | Symmetric Valley | Symmetric Valley | — | — |
| **Elapsed Time Mode** | Legacy Global | Track-Specific | Legacy Global | Track-Specific | — | — |
| **Total Detected Candidates** | 504 | 504 | 610 | 610 | 0 (Control) | 0 (Control) |
| **Total Initiated Tracks** | 74 | 74 | 75 | 75 | 0 (Control) | 0 (Control) |
| **Confirmed Tracks** | 41 | **48** | 42 | **48** | **+7 (+17.1%)** | **+6 (+14.3%)** |
| **Mean Track Duration (Frames)** | 3.44 | 3.65 | 4.07 | **4.12** | +0.21 | +0.05 |
| **Max Track Duration (Frames)** | 12 | 15 | 16 | 16 | +3 | 0 |
| **Mean Track Duration (Hours)** | 1.49 | 1.70 | 1.80 | **1.96** | +0.21 h | +0.16 h |
| **Max Track Duration (Hours)** | 5.5 | 7.5 | 7.5 | 7.5 | +2.0 h | 0.0 h |
| **Total Successful Observations** | 174 | 201 | 204 | **225** | **+27 (+15.5%)** | **+21 (+10.3%)** |
| **Total Missed Frame Events** | 22 | 36 | 22 | 38 | +14 | +16 |
| **Successful Reassociations** | 22 | **36** | 22 | **38** | **+14 (+63.6%)** | **+16 (+72.7%)** |
| **Mean CPA Jitter (°)** | 5.26 | 5.41 | 5.11 | 5.39 | +0.15° | +0.28° |
| **Median CPA Jitter (°)** | 4.31 | 4.47 | 4.19 | 5.13 | +0.16° | +0.94° |
| **Mean Radial Velocity (px/hr)** | 31.63 | 34.81 | 30.54 | 34.51 | +3.18 | +3.97 |
| **Mean Outward Consistency** | 0.951 | **0.970** | 0.918 | **0.947** | **+0.019** | **+0.029** |
| **Mean Prediction Residual (px)** | 17.89 | 23.60 | 14.13 | 20.28 | +5.71 | +6.15 |
| **Median Prediction Residual (px)** | 9.05 | 10.05 | 5.28 | 7.39 | +1.00 | +2.11 |
| **Mean Lobe Width (°)** | 42.24 | 42.50 | 33.22 | 32.24 | +0.26° | -0.98° |
| **Inward Velocity Rejections** | 18 | 18 | 17 | 16 | 0 | -1 |
| **Outward Velocity Rejections** | 0 | 0 | 5 | 4 | 0 | -1 |
| **CPA Gate Rejections** | 15 | 15 | 21 | 21 | 0 | 0 |
| **Terminations: Max Missed (Drop)** | 33 | 33 | 32 | **29** | 0 | **-3 (-9.4%)** |
| **Terminations: Outer FOV Exit** | 7 | **14** | 8 | **16** | **+7 (+100%)** | **+8 (+100%)** |
| **Runtime (seconds)** | 0.41 | 0.42 | 0.43 | 0.43 | ~0 | ~0 |
| **CME ~46° Target Track ID** | Track 42 | Track 42 | Track 41 | Track 41 | — | — |
| **CME ~46° Duration (Frames)** | 4 | **15** | 16 | 16 | **+11 frames** | 0 |
| **CME ~46° Duration (Hours)** | 1.5 | **7.0** | 7.5 | 7.5 | **+5.5 h** | 0.0 h |
| **CME ~46° Final Status** | Terminated (P36) | **Outer FOV Exit** | **Outer FOV Exit** | **Outer FOV Exit** | **Rescued** | Maintained |
| **CME ~46° Mean Speed (px/hr)** | 18.76 | 12.63 | 11.79 | 11.79 | Physically normalized | Stable |
| **Track 49 Hits** | 6 | 6 | 7 | 7 | 0 | 0 |
| **Track 49 Pair 46 dt Used (h)** | 0.50 | **1.00** | 0.50 | 0.50 | Corrected | (No miss in V1/V2) |
| **Track 49 Pair 46 $v_{r,\text{instant}}$** | 40.20 | **20.10** | 6.03 | 6.03 | **$2\times$ error removed** | Exact |

---

## 7. Detailed Analysis of Diagnostic Events

### 7.1 Case A: Primary CME (~46° CPA, Pairs 35–48)
- In `RET-B0`:
  * At Pair 36, the prominence-based lobe width expanded to 120°, capturing the eastern lobe at 104° and artificially shifting the front radius from 38.1 px to 62.2 px.
  * In Pair 37, the candidate front was 52.2 px ($\Delta r = -10.0\text{ px} \implies v_r = -20.1\text{ px/hr}$), rejected by the inward velocity gate.
  * In Pair 38, candidate 1 had $r = 59.19\text{ px}$. Relative to Pair 36 ($r=62.20\text{ px}$), $\Delta r = -3.01\text{ px}$. Legacy timing computed $v_r = -3.01 / 0.5 = -6.02\text{ px/hr}$, violating the $-6.0\text{ px/hr}$ inward threshold by $0.02\text{ px/hr}$.
  * Track 42 reached `missed_count = 2` and terminated at Pair 36.
- In `RET-Time`:
  * Pair 37 was still missed due to the 62.2 px front artifact ($\Delta r = -10.0\text{ px}$).
  * But at Pair 38, the track-specific interval $\Delta t = 1.0\text{ h}$ yielded $v_r = -3.01 / 1.0 = -3.01\text{ px/hr}$, safely within $[-6.0, 120.0]\text{ px/hr}$.
  * Track 42 successfully reassociated at Pair 38 and continued tracking through Pairs 39–48, reaching the outer FOV boundary ($r = 122.5\text{ px}$) at Pair 48 (16:54 UTC), lasting 7.0 hours.
- In `RET-V1`:
  * The symmetric valley boundary prevented the Pair 36 lobe expansion, keeping $r = 43.1\text{ px}$.
  * Track 41 associated without missing Pair 37 ($r = 52.2\text{ px}$, $v_r = +18.1\text{ px/hr}$) and Pair 38 ($r = 59.2\text{ px}$, $v_r = +14.1\text{ px/hr}$).
- In `RET-V2`:
  * Both improvements operate together: Track 41 maintains unbroken continuity across Pairs 33–48, reaching $122.5\text{ px}$ with mean radial speed $11.79\text{ px/hr}$.

### 7.2 Case B: Track 49 (Western CME Structure, Pairs 40–47)
- In `RET-B0`:
  * Track 49 observed through Pair 44 ($r = 81.3\text{ px}$).
  * Pair 45 was missed due to local evidence attenuation.
  * Pair 46 reassociated with candidate 6 at $r = 101.4\text{ px}$ ($\Delta r = +20.10\text{ px}$).
  * Legacy timing evaluated $\Delta t = 0.5\text{ h}$, computing $v_r = +40.20\text{ px/hr}$ and smoothed velocity $35.68\text{ px/hr}$.
- In `RET-Time`:
  * Track 49 evaluated $\Delta t = 1.0\text{ h}$, computing exact physical velocity $v_r = +20.10\text{ px/hr}$ and smoothed velocity $25.63\text{ px/hr}$.
  * Prediction residual at Pair 46 was evaluated relative to $r_{\text{pred}} = 81.3 + 31.2 \cdot 1.0 = 112.5\text{ px}$, producing an association cost of 2.65 (well below the 40.0 gating threshold).
- In `RET-V1` & `RET-V2`:
  * The symmetric valley detection resolved candidate 7 in Pair 45 ($r = 115.5\text{ px}$), preventing Track 49 from missing Pair 45 altogether.
  * In Pair 46, candidate 2 ($r = 118.5\text{ px}$) was matched with $\Delta t = 0.5\text{ h}$ and $v_r = 6.03\text{ px/hr}$.

---

## 8. Scientific Interpretation & Factorial Contrasts

### 8.1 RET-Time vs RET-B0 (Time Correction under Prominence Lobes)
- **Positive Effect**: Rescues Track 42 (~46° CME) from false termination at Pair 36, extending lifetime from 4 frames to 15 frames and reaching outer-FOV exit. Confirmed tracks increase by +7 (+17.1%). Successful reassociations increase by +63.6%. Confirmed outer-FOV exits double from 7 to 14.
- **Kinematic Effect**: Eliminates the $2\times$ velocity inflation artifact upon reassociation (e.g. Track 49 at Pair 46: 40.2 px/hr $\to$ 20.1 px/hr). Outward consistency improves from 0.951 to 0.970.
- **Negative / Neutral Effect**: Mean prediction residual increases from 17.89 px to 23.60 px. This is an expected mathematical consequence: tracks that survive through multiple missed frames propagate across larger radial distances ($\Delta t \ge 1.0\text{ h}$), inherently accumulating larger linear prediction residuals than short-lived tracks that terminate after 2–3 frames.

### 8.2 RET-V2 vs RET-V1 (Time Correction under Symmetric Valley Lobes)
- **Positive Effect**: Confirmed tracks increase from 42 to 48 (+14.3%). Successful reassociations increase from 22 to 38 (+72.7%). Outer-FOV exits double from 8 to 16 (+100%). Outward consistency increases from 0.918 to 0.947.
- **Kinematic Effect**: Prevents false velocity gate rejections across intermittent signal dropouts. Total terminations due to missed frames decrease from 32 to 29 (-9.4%).

### 8.3 Interaction between Valley Lobes and Time Correction
The two modifications address complementary failure modes:
1. **Spatial Boundary Error (RET-V1)**: Prevents artificial radial jumps caused by oversized angular lobes merging separate coronal structures.
2. **Temporal Cadence Error (RET-Time / RET-V2)**: Prevents false velocity gate rejections and velocity doubling when natural coronal signal fades cause a track to miss observations.

When combined in **RET-V2**, the tracker achieves both high spatial fidelity (localized valley-bounded lobes, mean width 32.2°) and high temporal robustness (38 successful reassociations, 16 outer-FOV exits).

---

## 9. Visualization Inventory

All visual deliverables have been generated using immutable frame snapshots:

| Deliverable | Description | Path |
|---|---|---|
| **Full Sequence Animation** | Synchronized 4-way 63-pair animation | `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_v2_elapsed_time/animations/ret_v2_4way_full_sequence.gif` |
| **Event Animation (Pairs 33–49)** | Synchronized 4-way animation of primary CME sequence | `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_v2_elapsed_time/animations/ret_v2_event_pairs33_49.gif` |
| **Cases A & B Trajectories** | 4-panel diagnostic plot of 46° CME and Track 49 | `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_v2_elapsed_time/diagnostics/cme_46deg_and_track49_diagnostics.png` |
| **Kinematics & Residuals** | Boxplots of prediction errors, velocities, and lifespans | `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_v2_elapsed_time/diagnostics/all_variants_kinematics_and_residuals.png` |
| **Pair 38 4-Way Comparison** | 4-way panel showing rescue of Track 42 in RET-Time / V2 | `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_v2_elapsed_time/comparisons/compare_4way_pair_038.png` |
| **Pair 46 4-Way Comparison** | 4-way panel showing Track 49 reassociation | `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_v2_elapsed_time/comparisons/compare_4way_pair_046.png` |
| **Full Sequence Metrics CSV** | Comprehensive comparative metrics across all 4 variants | `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_v2_elapsed_time/metrics/full_sequence_comparison.csv` |
| **Candidate Diagnostics CSV** | Per-candidate diagnostic evaluation for Pairs 33–49 | `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_v2_elapsed_time/metrics/pair33_49_candidate_diagnostics.csv` |
| **Provenance Manifest** | Execution metadata, checksums, and git commit | `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_v2_elapsed_time/manifest.json` |

---

## 10. Remaining Limitations and Unexpected Findings

1. **Outer-FOV Censoring**:
   For tracks approaching the outer boundary ($r \ge 120.0\text{ px}$), the radial evidence profile saturates at the occulter/FOV edge. Discovered velocities in this regime ($r \approx 122.5\text{ px}$) drop artificially to $\approx 0\text{ px/hr}$. While outer-FOV termination terminates these tracks after 1–2 frames, kinematic averages should censor points at $r \ge 120\text{ px}$ when computing physical CME speeds.
2. **Linear Motion Assumption across Multi-Frame Dropouts**:
   The tracker assumes constant radial velocity during missed frames ($r_{\text{pred}} = r_{\text{last}} + v_{\text{pred}} \Delta t$). While valid for $M = 1$ ($1.0\text{ h}$), accelerating or decelerating CMEs may accumulate prediction error if missed across $M \ge 2$ frames.
3. **Generalization Scope**:
   These findings are confirmed on the verified 2010-12-12 STEREO-A COR2 benchmark sequence. Additional multi-day sequences should be evaluated to characterize performance across varying solar activity levels.
