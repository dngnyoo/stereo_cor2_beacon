# Historical Implementation Audit: HTM, RET-V2, and Spatiotemporal RET (ST0)

**Experiment**: RET-ST0 — Spatiotemporal Radial Evidence Exploration  
**Workspace**: `/home/aababc/stereo_cor2_ret`  
**Branch**: `experiment/ret`  
**Date**: November 2026  
**Status**: Read-Only Historical Implementation Audit  

---

## 1. Executive Overview

This audit documents the historical evolution of temporal evidence modeling in the STEREO-A COR2 CME pipeline, tracing the algorithmic lineage from the early Hierarchical Temporal Memory (HTM)-inspired recursive temporal models, through the approved single-frame Radial Evidence Tracking (RET-V2) framework, to the proposed uncollapsed spatiotemporal radial evidence approach (RET-ST0).

The objective is to establish exact component compatibility, identify reusable modules, prevent redundant reimplementation, and mathematically ground the transition from frame-level candidate association to continuous time–distance ridge analysis.

```mermaid
flowchart TD
    subgraph Phase1 ["1. HTM-Inspired Temporal Accumulation (Historical)"]
        H1A["Raw z-scores on (256, 256)"] --> H1B["Spatial Probability Normalization<br>(softmax_z, linear_zpos, sum=1.0)"]
        H1B --> H1C["Causal Recursive Accumulation<br>H0: Memoryless<br>H1: Static Decay α = exp(-Δt/τ)<br>H2: Backward Radial Warp Δr = v_r Δt"]
        H1C --> H1D["Collapse to 2D Raster State<br>Single Global Radial Speed (8 px/30m)"]
    end

    subgraph Phase2 ["2. RET-V2 Polar Evidence (Approved Reference)"]
        R2A["Global Standardized z-score Map"] --> R2B["Nonnegative Pixel Evidence<br>E = max(0, z)"]
        R2B --> R2C["Mask-Aware 2D Gaussian Spreading<br>E_tilde = (G_σ * (E · M)) / (G_σ * M)"]
        R2C --> R2D["Sub-Pixel Polar Sampling<br>E(r, θ) on (101, 360) Grid"]
        R2D --> R2E["Frame-Level Radial Collapse<br>A(θ) = ∫ E(r, θ) dr"]
        R2E --> R2F["Lobe Splitting & Peak Detection<br>Frame-by-Frame Bipartite Tracking"]
    end

    subgraph Phase3 ["3. RET-ST0 Spatiotemporal Evidence (Proposed)"]
        ST0A["Exact RET-V2 Polar Evidence Engine<br>(E = max(0, z), Mask-Aware Gaussian, Polar Grid)"] --> ST0B["Preserve Full 3D Volume Uncollapsed<br>E(t, r, θ) for all t, r, θ"]
        ST0B --> ST0C["Time-Distance Slices<br>H_θ(t, r) = E(t, r, θ)<br>Sector Aggregation (mean / max)"]
        ST0C --> ST0D["Physical Coherent Ridges in (t, r)<br>Linear/Curved Trajectories (slope = dr/dt)<br>No Frame-Level Peaks, No Birth Gates"]
    end

    Phase1 -.->|"Informed Motion Concept"| Phase3
    Phase2 ==>|"Reuses Exact Polar Engine"| Phase3
```

---

## 2. Component Capability & Reusability Matrix

The table below audits all existing repository components relevant to temporal accumulation, polar geometry, motion compensation, and time–distance representations:

| Component / File | Original Purpose | Current Capabilities | Reusability in ST0 | Required Adaptations |
|:---|:---|:---|:---:|:---|
| **`PixelTemporalEvidenceModel`**<br>`cme_pipeline/stages/tracking/temporal_evidence_model.py` | Causal pixel-level temporal accumulation (HTM pilot) | • Causal recursive $H_0, H_1, H_2$<br>• Radial coordinate warping `_compute_warp_coords`<br>• Timestamp-aware exponential decay $\alpha$<br>• PA binning on $S^1$ | **Conceptual Only** | Do not reuse directly for evidence generation because it enforces global probability normalization ($\sum p = 1$) and collapses history into a recursive 2D state rather than preserving the 2D time–distance plane $(t, r)$. |
| **`htm_pixel_temporal_pilot.py`**<br>`experiments/htm_pixel_temporal/` | Standalone pilot evaluating $H_0, H_1, H_2$ on 2010 benchmark | • Bilinear interpolation radial warping<br>• PA-radial polar transformation<br>• Outward motion compensation | **Conceptual / Reference** | Serves as validation baseline for velocity compensation ideas. |
| **`PolarGridGeometry`**<br>`experiments/ret_tracking/ret_evidence_engine.py` | Precomputed coordinate transformation grids for RET | • $r \in [22.0, 122.5]$ px (101 bins)<br>• $\theta \in [0^\circ, 360^\circ)$ (360 bins)<br>• Sub-pixel `map_coordinates` mapping $(y, x) \to (r, \theta)$<br>• Exact STEREO-A COR2 north-up convention | **100% DIRECT REUSE** | Fully compatible. Zero modifications required. |
| **`compute_pixel_evidence`**<br>`experiments/ret_tracking/ret_evidence_engine.py` | Nonnegative standardized pixel evidence calculation | • Positive formulation: $E = \max(0, z)$<br>• Compressed formulation: $E = \log(1 + \max(0, z))$<br>• Unocculted validity mask filtering | **100% DIRECT REUSE** | Approved RET-V2 reference standard. |
| **`apply_spatial_gaussian_spreading`**<br>`experiments/ret_tracking/ret_evidence_engine.py` | Mask-aware 2D spatial Gaussian convolution | • Normalizes by valid kernel weight sum:<br>  $\tilde{E} = (G_\sigma * (E \cdot M)) / (G_\sigma * M)$<br>• Prevents occulter edge leakage & border dimming<br>• Default $\sigma_s = 2.0$ px | **100% DIRECT REUSE** | Approved RET-V2 reference standard. |
| **`sample_polar_evidence`**<br>`experiments/ret_tracking/ret_evidence_engine.py` | Sub-pixel polar evidence sampling on $(r, \theta)$ grid | • Samples $\tilde{E}(r, \theta)$ on $(101, 360)$ mesh<br>• Samples valid mask `polar_val` on $(101, 360)$ mesh<br>• Strict zeroing of invalid/occulted pixels | **100% DIRECT REUSE** | Produces the exact spatial slice $E_t(r, \theta)$ required for the ST0 volume. |
| **`load_live_tracking_input`**<br>`cme_pipeline/live_tracking_input.py` | End-to-end pipeline input loader | • Loads running-difference images `rd`<br>• Loads validity masks `val`<br>• Loads standardized z-score maps `z_global`<br>• Loads exact UTC timestamps and pair indices | **100% DIRECT REUSE** | Directly supplies frame-level arrays across all three datasets (20101212, 20240503, 20240510). |

---

## 3. Mathematical & Algorithmic Comparison

### 3.1 The Original HTM Approach (Historical Baseline)

In the HTM-inspired experiments (`PixelTemporalEvidenceModel`), pixel-level evidence was treated as a spatial relative-probability distribution on the Cartesian grid:
$$p_t(x, y) = \frac{\max(0, z_t(x, y))}{\sum_{(x', y') \in \mathcal{M}} \max(0, z_t(x', y'))}$$

Temporal accumulation advanced causally via exponential decay:
$$\alpha_t = \exp\left(-\frac{\Delta t}{\tau_{\rm decay}}\right), \quad \tau_{\rm decay} = \frac{t_{1/2}}{\ln 2}$$

Three temporal evidence modes were evaluated:
- **$H_0$ (Memoryless)**: $H_0(t) = p_t$
- **$H_1$ (Static Accumulation)**: $H_1(t) = \alpha_t H_1(t-1) + p_t$
- **$H_2$ (Motion-Compensated Accumulation)**:
  $$H_2(t) = \alpha_t \mathcal{W}_{\Delta r}[H_2(t-1)] + p_t$$
  where $\mathcal{W}_{\Delta r}$ is a backward radial warp operator shifting prior pixels outward by $\Delta r = v_r \Delta t$.

#### Critical Limitations of HTM
1. **Global Probability Normalization**: Forcing evidence to sum to $1.0$ over the analysis mask meant that a massive, bright CME suppressed the relative probability of concurrent secondary CMEs or faint leading edges.
2. **Monolithic Radial Speed**: The motion warp operator $\mathcal{W}_{\Delta r}$ assumed a single fixed radial velocity scalar (nominally $v_r = 8.0$ px / 30 min $\approx 400$ km/s). CMEs traveling at $150$ km/s or $900$ km/s were progressively blurred and attenuated by the mismatched coordinate warp.
3. **Temporal State Collapse**: By recursively accumulating into a 2D spatial raster $(256, 256)$, the explicit time coordinate $t$ was lost. One could not inspect the full height–time history or detect multiple crossing trajectories.

---

### 3.2 The Approved RET-V2 Framework (Single-Frame Reference)

RET-V2 replaced global probability normalization with physical, unnormalized standardized evidence and introduced validity-mask-normalized Gaussian spreading:
$$E_t(x, y) = \max(0, z_t(x, y))$$
$$\tilde{E}_t(x, y) = \frac{G_\sigma * (E_t \cdot M)}{G_\sigma * M}, \quad \sigma_s = 2.0\text{ px}$$

The spread evidence was then mapped into polar coordinates:
$$\tilde{E}_t(r, \theta) = \text{sample\_polar\_evidence}(\tilde{E}_t(x, y), \text{Grid})$$

#### Where RET-V2 Diverged: Frame-Level Radial Collapse
At this stage, RET-V2 immediately integrated over the radial coordinate:
$$A_t(\theta) = \int_{r_{\min}}^{r_{\max}} \tilde{E}_t(r, \theta)\, dr$$
This 1D angular profile $A_t(\theta)$ was then used for:
1. Continuous circular peak finding on $S^1$.
2. Lobe boundary extraction via valley detection.
3. Frame-level candidate generation.
4. Bipartite Hungarian frame-to-frame association.

#### Critical Limitations of Frame-Level RET-V2
1. **Angular Over-Segmentation**: Broad CMEs ($W > 60^\circ$) often exhibit multiple sub-peaks or shallow internal dips, splitting a single physical CME into 2 to 4 separate candidate lobes.
2. **Local Valley Instability**: Fluctuations in background intensity cause lobe boundaries to jump between frames, destabilizing track widths.
3. **Leading-Edge Thresholding Artifacts**: As demonstrated in the May 10 audit, taking the outermost radial bin ($r_{\rm front} = \text{grid.r\_bins}[\text{supported\_r\_indices}[-1]]$) in the presence of diffuse post-storm coronal debris inflated $r_{\rm front}$ past 48 px, causing **100% birth lockout**.
4. **Brittleness Across Cadence Gaps**: A single gap $> 75$ min terminates active tracks, forcing the system back into birth mode where thresholding bugs prevent re-initiation.

---

### 3.3 The Proposed Spatiotemporal RET Approach (RET-ST0)

RET-ST0 returns to the core physical insight: **coronal mass ejections are continuous spatiotemporal features whose natural representation is an uncollapsed 3D volume**:
$$\mathcal{E}(t, r, \theta) = \tilde{E}_t(r, \theta)$$
sampled across all observation times $t \in \{t_1, t_2, \dots, t_N\}$, radial distances $r \in [22.0, 122.5]$ px, and Position Angles $\theta \in [0^\circ, 360^\circ)$.

#### The Time–Distance Evidence Map
For any fixed Position Angle $\theta$, slicing the 3D volume yields a 2D time–distance map:
$$H_\theta(t, r) = \mathcal{E}(t, r, \theta)$$

For a sector of width $\Delta\theta = [\theta_1, \theta_2]$, sector aggregation provides:
$$\bar{H}_{\Delta\theta}(t, r) = \frac{1}{|\Delta\theta|} \sum_{\theta \in \Delta\theta} \mathcal{E}(t, r, \theta) \quad (\text{Sector Mean})$$
$$H^{\max}_{\Delta\theta}(t, r) = \max_{\theta \in \Delta\theta} \mathcal{E}(t, r, \theta) \quad (\text{Sector Maximum})$$

#### Key Physical Advantages of RET-ST0
1. **Direct Trajectory Visualization**: Outward propagating CMEs appear as upward-sloping continuous ridges in $(t, r)$ space. The slope of the ridge is the apparent radial propagation speed:
   $$v_r(t) = \frac{dr}{dt}$$
2. **Invariance to Angular Valley Splitting**: A broad CME that is split into multiple lobes by 1D angular peak finding remains a unified, coherent propagation ridge across its entire angular span in the time–distance plane.
3. **Immunity to Outermost Front Thresholding**: Even if faint coronal debris exists at $r \sim 90$ px, the human observer (and subsequent ridge detectors) can directly see the bright core ridge emerging from the occulter boundary ($r \sim 25\text{--}35$ px) and ascending through the corona, bypassing the single-frame $r_{\rm front} > 48$ px birth lockout.
4. **Cadence Gap Continuity**: In $(t, r)$ space with an actual physical UTC time axis, a 3-hour observation gap is simply an empty column. A coherent ridge before and after the gap can be visually and geometrically connected along its trajectory slope, without artificial track termination.

---

## 4. Implementation Strategy & Compatibility Commitment

To guarantee absolute scientific integrity and avoid reimplementing existing functionality:

1. **Exact Component Reuse**:
   The script `run_st0_spatiotemporal_exploration.py` imports `PolarGridGeometry`, `compute_pixel_evidence`, `apply_spatial_gaussian_spreading`, and `sample_polar_evidence` directly from `experiments.ret_tracking.ret_evidence_engine`.
2. **Numerical Equivalence Guarantee**:
   For any given frame $t$, the slice $\mathcal{E}(t, :, :)$ is numerically bitwise-identical to the polar evidence map generated during existing RET-V2 runs.
3. **Preservation of Existing Outputs**:
   Zero files in `experiments/ret_tracking/results/ret_v2_*`, `signed_evidence_*`, `ret_i1_*`, or `ret_i2_*` are modified or overwritten.
4. **Strictly Exploratory Scope**:
   In strict compliance with section 10 of the research directive, this experiment implements **zero** automated ridge trackers, Hough/Radon transforms, dynamic programming algorithms, or new detection thresholds. It focuses solely on uncollapsed spatiotemporal evidence construction, physical visualization, and diagnostic measurement.
