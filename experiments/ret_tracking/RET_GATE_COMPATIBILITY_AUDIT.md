# RET Integration — Existing Gate Compatibility Audit
**Repository**: `dngnyoo/stereo_cor2_beacon`  
**Workspace**: `/home/aababc/stereo_cor2_ret`  
**Branch**: `experiment/ret` (HEAD: `9d4a3265bcadd6524801bbc39394417f315a9a15`)  
**Date**: November 2026  
**Status**: Completed Read-Only Architectural Audit  

---

## 1. Executive Summary & Compatibility Verdict

### 1.1 Core Audit Question
Can the existing downstream qualification gates (Stages 4, 5A, 5B, 6, 7, 8, 9) of the standard STEREO COR2 pipeline be directly reused for **Radial Evidence Tracking (RET-V2)** tracks, or does RET require engineering a separate, specialized qualification pipeline?

### 1.2 The Verdict: Direct Reuse via a Non-Invasive Spatial Adapter
The audit concludes with a definitive **YES: All downstream pipeline stages can and should be reused as-is**, without modifying any existing gate algorithms, class contracts, or downstream schemas.

```
+-------------------------------------------------------------------------------------------------------+
|                                    CME PIPELINE INTEGRATION ARCHITECTURE                              |
|                                                                                                       |
|  [Stage 1: Preprocessing]                                                                             |
|            |                                                                                          |
|  [Stage 2: Detection]  ---- (z-scores, patch_activation_grid4, raw_components, geometry)             |
|            |                                                                                          |
|  [Stage 3: RET-V2 Tracking] ----> Produces continuous polar lobes (CPA, dPA, r_front, r_peak)        |
|            |                                                                                          |
|  ===================================================================================================  |
|  [Stage 3B: RET Tracking Adapter]  <-- THE ONLY NEW COMPONENT REQUIRED                                |
|  - Projects continuous polar lobes onto the 64x64 patch grid using GeometryContext                    |
|  - Maps detection patch activations to mutually exclusive track_ownership_masks                       |
|  - Populates standard track_states_df with birth_r_min_px, is_solar_root_anchor, etc.                 |
|  - Packages outputs into standard TrackingOutput dataclass                                            |
|  ===================================================================================================  |
|            |                                                                                          |
|  [Stage 4: Identity Association]  (IdentityAssociationStage: 1:1 track-to-family FAM_T{id:02d})       |
|            |                                                                                          |
|  [Stage 5A: Family Birth Gate]    (FamilyBirthRadiusGateStage: max_birth_radius_px <= 48.0 px)        |
|            |                                                                                          |
|  [Stage 5B: Family Size Gate]     (FamilySizeGateStage: min_patches >= 5, min_pairs >= 1 or 3)        |
|            |                                                                                          |
|  [Stage 6: Dynamic PA Recovery]   (ApplyRecoveryAfterGatesStage: signed dynamic corridor recovery)    |
|            |                                                                                          |
|  [Stage 7: Pixel Segmentation]    (IslandFirstSegmentationStage: 256x256 binary pixel masks)          |
|            |                                                                                          |
|  [Stage 8: CME Catalog]           (build_cme_catalog: kinematics, POS velocity, CPA, angular width)   |
|            |                                                                                          |
|  [Stage 9: External Validation]   (ExternalValidationStage: SEEDS/CACTus cross-matching)              |
+-------------------------------------------------------------------------------------------------------+
```

### 1.3 Key Architectural Findings
1. **The Core Representation Mismatch**: RET-V2 operates in continuous polar coordinate space $(CPA, \Delta\theta, r_{\text{front}}, r_{\text{peak}})$, whereas the standard pipeline evaluates size and spatial support on a discrete $64 \times 64$ patch grid (`track_ownership_masks`, where 1 patch = $4 \times 4$ pixels). If raw RET-V2 tracks are passed directly into `FamilySizeGateStage`, the missing ownership masks cause `det_cnt = 0`, rejecting all tracks with `SIZE_BELOW_5_PATCHES`.
2. **The Bridging Mechanism**: A lightweight **RET Tracking Adapter** can perform polar-to-Cartesian spatial intersection between RET lobes and active detection patches (`patch_activation_grid4`). This generates the required `track_ownership_masks` $(N, 64, 64)$ and standard `track_states_df` without modifying `ret_tracker.py` or any gate code.
3. **Threshold Harmonization Required**:
   - In baseline A5b, `birth_gate.max_birth_radius_px = 30.0 px`.
   - In RET-V2, candidates are initiated within `r_birth_max = 48.0 px` ($\sim 5.8 R_\odot$).
   - For tracks like Track 49 (West-limb CME, born with $r_{\text{min}} = 39.1\text{ px}$), evaluating against the old $30.0\text{ px}$ threshold would cause rejection with `NO_SOLAR_ROOT_ANCHOR`. Adjusting `birth_gate.max_birth_radius_px` to `48.0 px` aligns the gate with RET-V2's birth domain.
4. **Redundancies Eliminated**:
   - `outward_split` (the post-tracking tool designed to split jumping/retreating A5b tracks) is **completely redundant** because RET-V2 already enforces physical outward velocity bounds ($v \in [-6, 120]\text{ px/hr}$) during bipartite association.
   - Pre-tracking component filtering (`pre_tracking_component_size.py`) is **inapplicable to evidence generation** because RET integrates continuous Gaussian-spread evidence rather than tracking discrete 8-connected components.

---

## 2. Inventory of Existing Pipeline Gates & Decision Rules

### 2.1 Gate 0: Pre-Tracking Component Size Gate
- **Source File**: `cme_pipeline/stages/gates/pre_tracking_component_size.py`
- **Class / Function**: `filter_small_components(detected: DetectionOutput, min_component_patches: int = 2)`
- **Pipeline Location**: Between Stage 2 (Detection) and Stage 3 (Tracking).
- **Mathematical Definition**:
  For each usable frame $i \in \{0, \dots, N-1\}$ and each 8-connected component $C_k \subset \{1, \dots, 64\}^2$ in `patch_activation_grid4[i]`:
  $$\text{Area}(C_k) = \sum_{(r, c) \in C_k} 1$$
  $$\text{Keep}(C_k) = \begin{cases} \text{True} & \text{if } \text{Area}(C_k) \ge \text{min\_component\_patches} \\ \text{False} & \text{otherwise} \end{cases}$$
  Components with $\text{Area}(C_k) < \text{min\_component\_patches}$ are zeroed out in `patch_activation_grid4`, and remaining components are re-indexed contiguously.
- **Config & Thresholds**:
  - `pre_size_gate.enabled: bool = False` (default)
  - `pre_size_gate.connectivity: int = 8`
  - `pre_size_gate.min_component_patches: int = 2` (standard baseline: 8 patches)
- **Inputs**: `DetectionOutput` (`patch_activation_grid4`, `raw_component_labels`, `manifest_df`).
- **Outputs**: Replaced `DetectionOutput` with cleaned arrays and metadata audit.
- **Relevance to RET-V2**: RET does not track components; it samples continuous Gaussian evidence. However, this filter can still be optionally applied to detection patches before patch association to eliminate isolated 1-patch noise.

---

### 2.2 Gate 1: In-Tracking Constraints

#### 2.2.1 Standard A5b In-Tracking Gates
- **Source File**: `cme_pipeline/stages/tracking/v07_pa_width_weighted_cpa.py`
- **Rules**:
  1. **Birth Radius Limit**: Components must have minimum radius $r_{\text{min}} \le 30.0\text{ px}$ to initialize a track. Components $>30.0\text{ px}$ cannot start new tracks.
  2. **Max Missed Frames**: Track terminates if missed consecutive frames $> 1$.
  3. **Outward Displacement Gate**: $\Delta r_{\text{front}} = r_{\text{front}}(t) - r_{\text{front}}(t-1) \ge -4.0\text{ px}$ (retreat tolerance).

#### 2.2.2 RET-V2 In-Tracking Gates
- **Source File**: `experiments/ret_tracking/ret_tracker.py`
- **Rules**:
  1. **Near-Sun Birth Gate**: Candidate lobes must have $r_{\text{front}} \le 48.0\text{ px}$ (`r_birth_max`) to initiate a tentative track (`birth_mode == "near_sun"`).
  2. **Bipartite Association Gating**:
     - Angular distance: $|\Delta\theta(CPA_{\text{cand}}, CPA_{\text{pred}})| \le 20.0^\circ$ (`max_pa_diff_deg`).
     - Radial velocity gate:
       $$v_r = \frac{r_{\text{front, cand}} - r_{\text{front, trk}}}{\Delta t_{\text{track}}} \in [-6.0, +120.0]\text{ px/hr}$$
     - Inward retreat tolerance: $-6.0\text{ px/hr}$ ($\approx -3.0\text{ px}$ over 30 min).
  3. **Confirmation Persistence**: Tentative tracks require $\ge 2$ successful observations before reaching `confirmed` status.
  4. **Max Missed Frames**: Track terminates if missed consecutive frames $> 2$ (`max_missed_frames = 2`) or observation gap $\Delta t > 75\text{ min}$ (`max_dt_gap_min = 75.0`).

---

### 2.3 Gate 2: Family Birth Radius Gate (Stage 5A)
- **Source File**: `cme_pipeline/stages/gates/v01_birth_radius_gate.py`
- **Class**: `FamilyBirthRadiusGateStage(PipelineStage)`
- **Pipeline Location**: Post-Association (Stage 5A), preceding the Size Gate.
- **Mathematical Definition**:
  For each family $F_j$ with member tracks $M(F_j) = \{T_{j, 1}, T_{j, 2}, \dots\}$:
  $$r_{\text{birth, min}}(T) = \min_{(r, c) \in \text{Observed}(T, t_{\text{birth}})} r_{\text{patch}}(r, c)$$
  $$\text{IsAnchor}(T) = \left( r_{\text{birth, min}}(T) \le \text{max\_birth\_radius\_px} \right)$$
  $$\text{Anchors}(F_j) = \{ T \in M(F_j) \mid \text{IsAnchor}(T) = \text{True} \}$$
  $$\text{Decision}(F_j) = \begin{cases}
  \text{ADMITTED} & \text{if } |\text{Anchors}(F_j)| > 0 \text{ and } \neg F_j.\text{startswith}("UNRESOLVED") \\
  \text{REJECTED} & \text{otherwise}
  \end{cases}$$
- **Rejection Reasons**:
  - `NO_SOLAR_ROOT_ANCHOR`: No member track initiated within $r \le \text{max\_birth\_radius\_px}$.
  - `UNRESOLVED_COMPETING`: Family identifier starts with `"UNRESOLVED"` (competing parent branches).
- **Config & Thresholds**:
  - `birth_gate.max_birth_radius_px: float = 30.0` (in standard baseline).
- **Inputs**: `AssociationOutput` (`family_members`, `family_anchors`, `candidate_family_count`).
- **Outputs**: `BirthGateOutput` (`birth_gated_family_ids`, `rejected_family_reasons`, `max_birth_radius_px`).

---

### 2.4 Gate 3: Family Size and Persistence Gate (Stage 5B)
- **Source File**: `cme_pipeline/stages/gates/v01_family_size_gate.py`
- **Class**: `FamilySizeGateStage(PipelineStage)`
- **Pipeline Location**: Stage 5B, directly evaluating families passing the Birth Gate.
- **Mathematical Definition**:
  For each family $F_j \in \text{birth\_gated\_family\_ids}$:
  For each frame $f \in \{0, \dots, N-1\}$, the family observed mask is:
  $$M_j(f) = \bigcup_{T \in M(F_j)} (\text{track\_ownership\_masks}[f] == T)$$
  $$N_{\text{patches}}(F_j, f) = \sum_{(r, c)} M_j(f)[r, c]$$
  $$\text{MaxArea}(F_j) = \max_{f \in \{0, \dots, N-1\}} N_{\text{patches}}(F_j, f)$$
  $$N_{\text{active\_pairs}}(F_j) = |\{ f \mid N_{\text{patches}}(F_j, f) > 0 \}|$$
  $$N_{\text{qualified\_pairs}}(F_j) = |\{ f \mid N_{\text{patches}}(F_j, f) \ge \text{min\_detected\_patches} \}|$$

  Depending on configuration mode, the family is admitted if:
  1. **Standard Mode** (`size_qualified_persistence = False`):
     $$\text{Admit} \iff (\text{MaxArea}(F_j) \ge \text{min\_detected\_patches}) \land (N_{\text{active\_pairs}}(F_j) \ge \text{min\_observed\_pairs})$$
  2. **Size-Qualified Persistence Mode** (`size_qualified_persistence = True`, `consecutive = False`):
     $$\text{Admit} \iff N_{\text{qualified\_pairs}}(F_j) \ge \text{min\_observed\_pairs}$$
  3. **Consecutive Size-Qualified Mode** (`consecutive_size_qualified = True`):
     $$\text{Admit} \iff \text{LongestConsecutiveRun}(\{f \mid N_{\text{patches}}(F_j, f) \ge \text{min\_detected\_patches}\}) \ge \text{min\_observed\_pairs}$$
- **Rejection Reasons**:
  - `SIZE_BELOW_{X}_PATCHES (max={Y})`
  - `DURATION_BELOW_{X}_OBSERVED_PAIRS (n={Y})`
  - `SIZE_QUALIFIED_DURATION_BELOW_{X}_PAIRS (size>={Y}, n={Z})`
  - `CONSECUTIVE_SIZE_QUALIFIED_BELOW_{X} (max_run={Y}, total_qualified={Z})`
- **Config & Default Thresholds**:
  - `size_gate.min_detected_patches: int = 5` (standard baseline) or `10` (strict)
  - `size_gate.min_observed_pairs: int = 1` (standard baseline) or `3` (strict persistence)
  - `size_gate.size_qualified_persistence: bool = False` (standard) or `True`
  - `size_gate.consecutive_size_qualified: bool = False` (standard) or `True`
- **Inputs**: `BirthGateOutput`.
- **Outputs**: `SizeGateOutput` (`admitted_family_ids`, `admitted_track_ids`, `family_summary_df`, `size_gate_decisions_df`).

---

### 2.5 Gate 4: Outward Split Tool (Post-Tracking)
- **Source File**: `cme_pipeline/outward_split.py`
- **Function**: `split_saved_a5b_on_retreat(tracking_run, run_name, retreat_tolerance_px = 4.0)`
- **Pipeline Location**: Optional post-tracking transformation tool.
- **Mathematical Definition**:
  Scans observed track positions over time. For frame $t$ with observed front radius $r_{\text{front}}(t)$:
  $$\Delta r_{\text{front}} = r_{\text{front}}(t) - r_{\text{front}}(t-1)$$
  A track is split into a new `track_id` if:
  1. $\Delta r_{\text{front}} < -\text{retreat\_tolerance\_px}$ (`RADIAL_RETREAT`), OR
  2. $f_t \ne f_{t-1} + 1$ (`OBSERVATION_GAP`).
  Each split segment becomes an independent track and must pass its own Birth Gate.
- **Relevance to RET-V2**: Completely redundant. RET-V2 enforces inward velocity gating ($v \ge -6.0\text{ px/hr}$) at the point of candidate matching. RET-V2 tracks do not exhibit discontinuous radial retreats.

---

### 2.6 Canonical 9-Stage Pipeline Sequence & I/O Contracts

From `cme_pipeline/core/standard_stages.py` and `cme_pipeline/core/stage.py`:

| Ordinal | Stage Name | Folder | Requires Inputs | Produces Outputs | Gate Interaction |
|---|---|---|---|---|---|
| **1** | `preprocessing` | `01_preprocessing` | `fits_sources` | `rd`, `valid_mask`, `manifest`, `geometry` | Upstream data provider |
| **2** | `detection` | `02_detection` | `rd`, `valid_mask`, `manifest`, `geometry` | `patch_activation`, `component_labels`, `frame_qc` | Gate 0 (`pre_size_gate`) |
| **3** | `tracking` | `03_tracking` | `patch_activation`, `component_labels`, `geometry` | `track_states`, `track_ownership` | Gate 1 (In-tracking velocity/birth) |
| **4** | `association` | `04_association` | `track_states`, `track_ownership` | `family_membership`, `association_decisions` | Prepares candidate families |
| **5** | `gates` | `05_gates` | `family_membership`, `track_states`, `track_ownership` | `gate_decisions`, `admitted_family_ids` | **Gates 2 & 3 (Birth & Size Gates)** |
| **6** | `recovery` | `06_recovery` | `admitted_family_ids`, `track_ownership`, `rd` | `recovered_patch_masks`, `recovery_metrics` | Post-gate patch expansion |
| **7** | `segmentation` | `07_segmentation` | `recovered_patch_masks`, `rd`, `valid_mask` | `pixel_masks` $(256 \times 256)$, metrics | Sub-patch segmentation |
| **8** | `catalog` | `08_catalog` | `pixel_masks`, `manifest`, `geometry` | `events`, `height_time`, `kinematics` | Generates final CME measurements |
| **9** | `validation` | `09_validation` | `events`, `kinematics`, `external_catalogs` | `catalog_matches`, `evaluation_metrics` | SEEDS / CACTus validation |

---

## 3. Comparison: RET-V2 Outputs vs. Pipeline Gate Requirements

### 3.1 Native RET-V2 Output Representation
In `experiments/ret_tracking/ret_tracker.py`, RET-V2 outputs a collection of `RETTrack` objects containing `RETTrackObservation` records:
- `track_id: int` — Unique integer identifier.
- `frame_idx: int` — 0-indexed frame sequence number.
- `timestamp: datetime` — Observation acquisition timestamp.
- `cpa_deg: float` — Weighted central position angle $[0, 360)^\circ$.
- `pa_width_deg: float` — Angular lobe width $\Delta\theta = \theta_{\text{end}} - \theta_{\text{start}}$.
- `pa_start_deg`, `pa_end_deg: float` — Angular sector boundaries.
- `r_front_px: float` — Outermost supported radial front in pixels.
- `r_peak_px: float` — Radial distance of maximum accumulated evidence.
- `r_min_px: float` — Innermost supported radial extent of evidence.
- `total_lobe_evidence: float` — Integrated Gaussian evidence within lobe.
- `v_r_instant: float` — Instantaneous radial propagation speed in px/hr.
- `status: str` — `'tentative'`, `'confirmed'`, or `'terminated'`.

### 3.2 Gate Schema Compatibility Matrix

| Downstream Gate Requirement | Required By | Status in RET-V2 | Derivation / Mapping Strategy |
|---|---|---|---|
| `track_id` | All stages | **Directly available** | Direct pass-through of `RETTrack.track_id`. |
| `pair_index` | TrackingOutput, Manifest | **Directly available** | `pair_index = frame_idx + 1` (1-indexed). |
| `timestamp` | TrackingOutput, Catalog | **Directly available** | Native `obs.timestamp` datetime. |
| `state` (`"OBSERVED"`) | Association, Gates | **Directly available** | All active RET hits map to `"OBSERVED"`. |
| `central_pa` / `tracked_cpa` | Association, Recovery, Catalog | **Directly available** | Map `obs.cpa_deg` $\to$ `central_pa`. |
| `front_radius` / `radial_front`| Recovery, Catalog | **Directly available** | Map `obs.r_front_px` $\to$ `front_radius`. |
| `birth_r_min_px` | Family Birth Gate | **Directly derivable** | Track's first observation `first.r_min_px`. |
| `is_solar_root_anchor` | Family Birth Gate | **Directly derivable** | `first.r_min_px <= birth_gate.max_birth_radius_px`. |
| `pa_min`, `pa_max` | Signed Dynamic PA Recovery | **Directly derivable** | Derived from owned patch arc or `obs.pa_start_deg`, `obs.pa_end_deg`. |
| `patch_component_labels` | TrackingOutput schema | **Directly available** | Pass raw detection `raw_component_labels` unmodified. |
| `track_ownership_masks` $(N, 64, 64)$ | Family Size Gate, Recovery | **Requires Patch Association** | Populated by projecting RET lobes onto $64 \times 64$ grid. |
| `family_members` | Gates, Recovery, Catalog | **Requires Association** | 1:1 Identity mapping (`FAM_T{id:02d}`) via `IdentityAssociationStage`. |

---

## 4. Detection Patch Association Engine Specification

### 4.1 The Geometry of Patch Association
To evaluate the Size Gate (`min_detected_patches >= 5`), the continuous spatial lobe of each RET observation must be projected onto the discrete $64 \times 64$ patch grid.

From `GeometryContext`, every patch $(r_p, c_p) \in \{0, \dots, 63\}^2$ has precomputed polar coordinates:
- `patch_pa[r_p, c_p]`: Position angle in $[0, 360)^\circ$.
- `patch_rad[r_p, c_p]`: Radial distance from solar center in pixels.
- `patch_activation_grid4[f, r_p, c_p]`: Boolean detection status ($Z \ge Z_{\text{threshold}}$).

### 4.2 Spatial Lobe Footprint
For an observation of track $k$ in frame $f$:
- Central Position Angle: $\text{CPA}_k$
- Angular Half-Width: $W_{\theta, k} = \Delta\theta_k / 2$
- Radial Support Range: $[r_{\text{min}, k}, r_{\text{front}, k}]$

A patch $(r_p, c_p)$ falls within the geometric lobe footprint of track $k$ if:
$$\text{InAngularSector}_k(r_p, c_p) = \left( |\text{circular\_diff}(\text{patch\_pa}[r_p, c_p], \text{CPA}_k)| \le W_{\theta, k} \right)$$
$$\text{InRadialSpan}_k(r_p, c_p) = \left( r_{\text{min}, k} \le \text{patch\_rad}[r_p, c_p] \le r_{\text{front}, k} \right)$$
$$\text{LobeFootprint}_k(r_p, c_p) = \text{InAngularSector}_k(r_p, c_p) \land \text{InRadialSpan}_k(r_p, c_p)$$

### 4.3 Detection-Conditioned Patch Assignment
A patch is considered for ownership only if it was activated by the upstream detection stage:
$$\text{CandidatePatch}_k(r_p, c_p) = \text{LobeFootprint}_k(r_p, c_p) \land \text{patch\_activation\_grid4}[f, r_p, c_p]$$

### 4.4 Competitive Multi-Track Arbitration
When two active tracks $k_1$ and $k_2$ have overlapping angular or radial boundaries, a single detection patch could satisfy the candidate condition for both tracks. To preserve the downstream pipeline guarantee that **ownership masks are strictly mutually exclusive**, shared patches are arbitrated by normalized distance to the track's evidence ridge:

$$D_k(r_p, c_p) = \left( \frac{|\text{circular\_diff}(\text{patch\_pa}[r_p, c_p], \text{CPA}_k)|}{W_{\theta, k}} \right)^2 + \left( \frac{|\text{patch\_rad}[r_p, c_p] - r_{\text{peak}, k}|}{\max(5.0, (r_{\text{front}, k} - r_{\text{min}, k}) / 2.0)} \right)^2$$

For each active detection patch $(r_p, c_p)$ with $\ge 1$ eligible candidate track:
$$\text{track\_ownership\_masks}[f, r_p, c_p] = \arg\min_k D_k(r_p, c_p)$$

Unassigned or inactive patches are set to $0$.

### 4.5 Architectural Isolation: Non-Invasive Adapter
This patch association logic does **not** require modifying `ret_tracker.py` or altering RET tracking states. It runs as a post-tracking adapter function:
$$\text{RETTrackingAdapter}: (\text{RETTracks}, \text{DetectionOutput}) \longrightarrow \text{TrackingOutput}$$
The resulting `TrackingOutput` contains standard `track_states_df` and `track_ownership_masks`, fully satisfying the input contract of Stage 4 (`IdentityAssociationStage`) and Stage 5 (`FamilySizeGateStage`).

---

## 5. Identification of Redundant or Inapplicable Constraints

### 5.1 Redundant: Post-Tracking Radial Outward Split (`outward_split.py`)
- **Historical Purpose**: In A5b, tracks could hop across spatial gaps between unrelated connected components, occasionally creating macroscopic inward retreats ($\Delta r_{\text{front}} < -10\text{ px}$). The `outward_split.py` script was added to split retreating tracks into distinct identities.
- **RET-V2 Reality**: RET-V2 already enforces an in-tracking radial velocity gate:
  $$v_r = \frac{r_{\text{front, cand}} - r_{\text{front, trk}}}{\Delta t} \in [-6.0, +120.0]\text{ px/hr}$$
  Any candidate exhibiting significant inward retreat ($<-6\text{ px/hr} \approx -3\text{ px}$ over 30 min) is rejected during Hungarian matching.
- **Audit Conclusion**: `outward_split` is **100% redundant** for RET-V2 and must be skipped.

### 5.2 Inapplicable: Pre-Tracking Component Size Gate (`pre_tracking_component_size.py`)
- **Historical Purpose**: Filtered out small 8-connected components ($<2$ or $<8$ patches) to prevent A5b from creating hundreds of noise tracks.
- **RET-V2 Reality**: RET accumulates continuous Gaussian evidence across radial rays, naturally smoothing away isolated single-patch fluctuations without needing hard component pre-filtering.
- **Audit Conclusion**: Pre-tracking component size filtering is **inapplicable to evidence generation**. However, applying it to detection patches before patch association remains optional as a patch denoiser.

### 5.3 Threshold Harmonization: Birth Radius Gate ($30.0\text{ px}$ vs. $48.0\text{ px}$)
- **Audit Finding**: In A5b, tracks could only be born if $r_{\text{min}} \le 30.0\text{ px}$. Accordingly, `birth_gate.max_birth_radius_px = 30.0 px`.
- In RET-V2, `r_birth_max` was expanded to `48.0 px` ($\sim 5.8 R_\odot$) to account for Gaussian lobe radial front positions.
- **Empirical Check on 2010-12-12 Sequence**:
  - Track 41 (East CME): Birth $r_{\text{min}} = 22.0\text{ px} \le 30.0\text{ px}$ $\implies$ **PASSED** under both.
  - Track 45 (South CME): Birth $r_{\text{min}} = 22.0\text{ px} \le 30.0\text{ px}$ $\implies$ **PASSED** under both.
  - Track 47 (Southeast CME): Birth $r_{\text{min}} = 22.0\text{ px} \le 30.0\text{ px}$ $\implies$ **PASSED** under both.
  - Track 50 (Southwest CME): Birth $r_{\text{min}} = 23.0\text{ px} \le 30.0\text{ px}$ $\implies$ **PASSED** under both.
  - Track 49 (West CME): Birth $r_{\text{min}} = 39.1\text{ px} > 30.0\text{ px}$ $\implies$ **FAILS** under $30.0\text{ px}$, but **PASSES** under $48.0\text{ px}$!
- **Audit Conclusion**: To prevent erroneously rejecting legitimate CMEs born slightly further out in the FOV (such as Track 49), `birth_gate.max_birth_radius_px` must be set to `48.0 px` for RET runs.

---

## 6. Recommended Minimal Integration Architecture

### 6.1 Execution Flow

```mermaid
flowchart TD
    subgraph Stage1_2["Stages 1 & 2: Preprocessing & Detection"]
        S1["Stage 1: Preprocessing<br/>(FITS -> RD, Valid Mask, Geometry)"] --> S2["Stage 2: Hierarchical Detection<br/>(patch_activation_grid4, raw_components, z-scores)"]
    end

    subgraph Stage3["Stage 3: Tracking"]
        S2 --> S3A["RET-V2 Tracking Engine<br/>(Gaussian evidence accumulation, ray-casting,<br/>valley lobe detection, elapsed-time association)"]
        S3A -->|"RETTrack Objects<br/>(continuous polar lobes)"| S3B["RET Tracking Adapter<br/>(Spatial patch association onto 64x64 grid,<br/>competitive arbitration, standard TrackingOutput)"]
    end

    subgraph Stage4_5["Stages 4 & 5: Qualification Gates"]
        S3B -->|"TrackingOutput"| S4["Stage 4: Identity Association<br/>(IdentityAssociationStage: 1:1 FAM_T{id:02d})"]
        S4 -->|"AssociationOutput"| S5A["Stage 5A: Birth Radius Gate<br/>(FamilyBirthRadiusGateStage: max_birth_r <= 48.0 px)"]
        S5A -->|"BirthGateOutput"| S5B["Stage 5B: Family Size & Persistence Gate<br/>(FamilySizeGateStage: min_patches >= 5, min_pairs >= 1 or 3)"]
    end

    subgraph Stage6_9["Stages 6 - 9: Products & Validation"]
        S5B -->|"SizeGateOutput"| S6["Stage 6: Dynamic PA Recovery<br/>(ApplyRecoveryAfterGatesStage: signed dynamic corridor)"]
        S6 -->|"SizeGateOutput + Rec Masks"| S7["Stage 7: Pixel Segmentation<br/>(IslandFirstSegmentationStage: 256x256 binary masks)"]
        S7 -->|"SegmentationOutput"| S8["Stage 8: CME Catalog<br/>(build_cme_catalog: kinematics, POS speed, CPA, width)"]
        S8 -->|"CMEProductsOutput"| S9["Stage 9: Validation<br/>(ExternalValidationStage: SEEDS/CACTus benchmark)"]
    end
```

### 6.2 Component Reuse Matrix

| Pipeline Component | Class / Function | Reused As-Is? | Configuration / Threshold Modification Required |
|---|---|---|---|
| **Stage 4: Association** | `IdentityAssociationStage` | **YES (100%)** | None. Maps each RET track 1:1 to `FAM_T{id:02d}`. |
| **Stage 5A: Birth Gate** | `FamilyBirthRadiusGateStage` | **YES (100%)** | Set `birth_gate.max_birth_radius_px = 48.0` (matching RET birth zone). |
| **Stage 5B: Size Gate** | `FamilySizeGateStage` | **YES (100%)** | Standard baseline: `min_detected_patches = 5`, `min_observed_pairs = 1`. Strict mode: `min_detected_patches = 10`, `min_observed_pairs = 3`. |
| **Stage 6: Recovery** | `ApplyRecoveryAfterGatesStage` | **YES (100%)** | None. Recovers weak boundary patches within dynamic PA corridor. |
| **Stage 7: Segmentation** | `IslandFirstSegmentationStage` | **YES (100%)** | None. Generates $256 \times 256$ sub-patch pixel masks from recovered patches. |
| **Stage 8: Catalog** | `build_cme_catalog` | **YES (100%)** | None. Derives plane-of-sky velocity, CPA, and angular width. |
| **Stage 9: Validation** | `ExternalValidationStage` | **YES (100%)** | None. Evaluates against SEEDS and CACTus catalogs. |
| **New Bridge Component**| `RETTrackingAdapter` | **NEW** | Translates RET continuous lobes into standard `TrackingOutput` & `track_ownership_masks`. |

---

## 7. Concrete Next Implementation Steps (Future Work)

1. **Implement `RETTrackingAdapter`**:
   - Location: `cme_pipeline/stages/tracking/ret_adapter.py`.
   - Function: `adapt_ret_to_tracking_output(ret_tracks, detection_output, config) -> TrackingOutput`.
2. **Implement Unit Tests for the Adapter**:
   - Verify `track_ownership_masks` shape $(N, 64, 64)$, mutual exclusivity, and alignment with `patch_activation_grid4`.
   - Verify that `track_states_df` contains all required columns (`birth_r_min_px`, `is_solar_root_anchor`, `pa_min`, `pa_max`, etc.).
3. **Execute Full End-to-End Pipeline on 2010-12-12 Sequence**:
   - Run Stages 3 $\to$ 9 using the RET adapter.
   - Verify admitted families (Tracks 41, 45, 47, 49, 50).
   - Verify that the resulting CME catalog matches or exceeds SEEDS detection performance without manual tuning.
