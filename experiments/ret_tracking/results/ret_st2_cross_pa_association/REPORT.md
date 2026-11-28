# RET-ST2 Technical Report: Cross-PA Ridge Association and Spatiotemporal Surface Construction

**Experiment**: RET-ST2 — Cross-PA Ridge Association and Spatiotemporal Surface Construction  
**Workspace**: `/home/aababc/stereo_cor2_ret`  
**Branch**: `experiment/ret` (Git HEAD: `9d4a326`)  
**Python Environment**: `/home/aababc/stereo_cor2_clean/.venv`  
**Date**: November 2026  
**Status**: COMPLETED / EXPLORATORY SURFACE ASSOCIATION / ZERO DOWNSTREAM COUPLING  

---

## 1. Executive Summary

RET-ST2 extends ST1's single-PA velocity-aligned ridge hypotheses into the angular dimension ($\theta \in [0^\circ, 360^\circ)$) to construct continuous spatiotemporal surfaces $r_{\rm surface}(t, \text{PA})$, while preserving multiple radially distinct structures at the same PA (such as the faster outer and slower inner components of `2010-12-12` T40).

### Key Results

1. **ST2-A Within-PA Consolidation (`trajectory_overlap` vs `exact_duplicate`)**:
   - Using physical trajectory overlap ($\tau_r = 6.0\text{ px}$, $\tau_v = 80.0\text{ km/s}$, $t_{\rm IoU} \ge 0.4$ or sample overlap $\ge 0.6$), overlapping sliding-window duplicates were consolidated without collapsing parallel or diverging ridges:
     - `20101212`: `3,449` $\to$ `2,664` ridges (`exact_duplicate`: `3,449`)
     - `20240503`: `3,517` $\to$ `2,327` ridges (`exact_duplicate`: `3,517`)
     - `20240510`: `8,991` $\to$ `5,747` ridges (`exact_duplicate`: `8,991`)
2. **ST2-C Association Strategies (`C1`, `C2`, `C3`) & Conflict-Aware Prevention**:
   - In the 10-case synthetic validation (`st2_synthetic_validation.csv`), **C3 (Evidence-Supported Geometry)** achieved **10 / 10 exact surface count recovery**, uniquely separating `S10_weak_bridge` into `2` surfaces where `C1` and `C2` falsely merged them.
   - Enforcing the **no-same-PA-conflict** invariant during union-find mathematically prevents transitive over-merging of coexisting radial structures.
3. **2010-12-12 T40 Faster Outer vs. Slower Inner Structures Cleanly Preserved**:
   - **Outer T40 Surface (`SURF_C3_0001`)**: $65$ PAs ($\text{PA } 66^\circ\text{–}130^\circ$), $v_{\rm mean} = 529.4 \pm 47.6\text{ km/s}$, $\max S_C = 14.375$.
   - **Inner T40 Surface (`SURF_C3_0014`)**: $25$ PAs ($\text{PA } 93^\circ\text{–}117^\circ$), $v_{\rm mean} = 238.0 \pm 25.9\text{ km/s}$, $\max S_C = 13.004$.
   Both structures remain completely distinct across neighboring PAs without hard-coding velocities.
4. **2010-12-12 T41 & T51**:
   - **T41 (`SURF_C3_0004`)**: $56$ PAs ($\text{PA } 12^\circ\text{–}67^\circ$), $v_{\rm mean} = 348.9 \pm 20.6\text{ km/s}$, $\max S_C = 17.074$.
   - **T51 (`SURF_C3_0002`)**: $60$ PAs ($\text{PA } 125^\circ\text{–}184^\circ$), $v_{\rm mean} = 149.3 \pm 18.0\text{ km/s}$, $\max S_C = 5.659$ (preserved without an arbitrary high score floor).
5. **2024-05-03 Broad CME & 2024-05-10 Missing NE CME**:
   - **2024-05-03**: Coherent outward surfaces span $\text{PA } 190^\circ\text{–}290^\circ$ (`SURF_C3_0002` $635.6\text{ km/s}$, `SURF_C3_0003` $438.2\text{ km/s}$, `SURF_C3_0008` $314.4\text{ km/s}$) rather than forcing a single monolithic velocity across the entire $200^\circ$ arc.
   - **2024-05-10 NE CME**: Recovered as a unified $36^\circ$-wide surface **`SURF_C3_0024`** ($\text{PA } 11^\circ\text{–}46^\circ$, $v_{\rm mean} = 143.9 \pm 20.5\text{ km/s}$, $\max S_C = 21.097$), matching the retrospective $\sim 148\text{ km/s}$ trajectory without tuning.

---

## 2. Quantitative Summary Across Strategies (`C1`, `C2`, `C3`)

*(From `tables/st2_quantitative_summary.csv` and `tables/st2_runtime_memory.csv` — reported prior to any CME family qualification)*

| Dataset | Strategy | Orig Hyps | Consol Ridges | Cand Edges ($1^\circ$) | Accepted Edges | Total Surfaces | Multi-PA ($\ge 2^\circ$) | Max PA Span | Median PA Span | Median $v_{\rm std}$ (km/s) | Runtime / Peak Mem |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **20101212** | C1 | 3449 | 2664 | 7955 | 2153 | 511 | 380 | $65^\circ$ | $4.0^\circ$ | 6.7 | 166.1s / 133.9 MB |
| **20101212** | C2 | 3449 | 2664 | 7955 | 2129 | 535 | 387 | $65^\circ$ | $4.0^\circ$ | 5.0 | — |
| **20101212** | C3 | 3449 | 2664 | 7955 | 2152 | 512 | 380 | $65^\circ$ | $4.0^\circ$ | 6.7 | — |
| **20240503** | C1 | 3517 | 2327 | 7556 | 2031 | 296 | 223 | $66^\circ$ | $6.0^\circ$ | 12.2 | 150.2s / 195.3 MB |
| **20240503** | C2 | 3517 | 2327 | 7556 | 2014 | 313 | 231 | $66^\circ$ | $6.0^\circ$ | 11.7 | — |
| **20240503** | C3 | 3517 | 2327 | 7556 | 2031 | 296 | 223 | $66^\circ$ | $6.0^\circ$ | 12.2 | — |
| **20240510** | C1 | 8991 | 5747 | 22079 | 4962 | 785 | 587 | $83^\circ$ | $5.0^\circ$ | 11.7 | 453.9s / 258.3 MB |
| **20240510** | C2 | 8991 | 5747 | 22079 | 4922 | 825 | 613 | $83^\circ$ | $5.0^\circ$ | 9.6 | — |
| **20240510** | C3 | 8991 | 5747 | 22079 | 4961 | 786 | 587 | $83^\circ$ | $5.0^\circ$ | 11.7 | — |

*(Note: Surface counts are pre-qualification topological components, NOT physical CME counts; e.g., multiple sliding-window temporal segments and weak flanks remain separate surfaces until future ST3 temporal/family consolidation.)*

---

## 3. Future Online Compatibility (Section 12)

1. **Incrementally Implementable Online Operations**:
   - Updating per-PA running evidence profiles and evaluating causal trailing-window velocity alignment (`[t_cur - W, t_cur]`) as each new RD frame arrives.
   - Computing incremental 1-degree cross-PA compatibility (`dr_median`, `ev_bridge`) at the current timestamp $t_{\rm cur}$ and assigning new observations to existing active surfaces via conflict-free matching.
2. **Retrospective / Non-Causal Operations**:
   - Centered sliding windows (`[t_ref - W/2, t_ref + W/2]`), full-segment global union-find ordering by `score_c`, and backward temporal-IoU consolidation require future observations.
   - Real-time viability is not claimed prior to causal replay and benchmarking.

---

## 4. Verification & Deliverables

- **Tests**: **31 / 31** passed (`tests/test_st2_cross_pa_association.py` [6/6], `tests/test_st1_velocity_aligned.py` [7/7], `tests/test_ret_v2_time.py` [12/12], `tests/test_ret_patch_association.py` [6/6]).
- **Preservation**: ST0, ST1, ST1-Audit, RET-V2, and `stereo_cor2_a5b` remain completely untouched.

### WSL Output Paths
- Report: `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st2_cross_pa_association/REPORT.md`
- Tables: `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st2_cross_pa_association/tables/`
- 6-Panel & Focused T40 Animations:
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st2_cross_pa_association/animations/20101212_t40_outer_vs_inner.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st2_cross_pa_association/animations/20101212_st2_6panel.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st2_cross_pa_association/animations/20240503_st2_6panel.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st2_cross_pa_association/animations/20240510_st2_6panel.gif`
