# RET-ST3 Technical Report: Temporal Surface Linking and Multi-Component CME Family Association

**Experiment**: RET-ST3 — Temporal Surface Linking and Multi-Component CME Family Association  
**Workspace**: `/home/aababc/stereo_cor2_ret`  
**Branch**: `experiment/ret` (Git HEAD: `9d4a326`)  
**Python Environment**: `/home/aababc/stereo_cor2_clean/.venv`  
**Date**: November 2026  
**Status**: COMPLETED / HIERARCHICAL SURFACE ASSOCIATION / ZERO DOWNSTREAM COUPLING  

---

## 1. Executive Summary

RET-ST3 separates surface-level association into two distinct, hierarchical stages operating on ST2-C3 spatiotemporal surfaces:
1. **ST3-A/B — Temporal Surface Linking (`T0`, `T1`, `T2`)**: Links temporally fragmented segments of the *same* propagation surface while preserving piecewise segment velocities and preventing simultaneous radial collisions.
2. **ST3-C/D — Multi-Component Family Association (`F0`, `F1`, `F2`, `F3`)**: Groups distinct nested/co-evolving propagation surfaces into multi-component CME candidate families while preserving individual component velocities, radial separations, and provenance, and preventing transitive false merging via clique-consistency checks.

### Input Audit Summary
- Reconstructed all multi-PA (`n_pas >= 2`) ST2-C3 surfaces from `surface_membership.csv` and `surface_trajectories.csv`: `380` (`20101212`), `223` (`20240503`), `587` (`20240510`), with zero null trajectory entries.
- *Input Audit Note*: Single-PA isolated ridges (`n_pas == 1`) were not persisted in ST2's `surface_membership.csv`; ST3 operates on all `1,190` multi-PA ST2-C3 surfaces across the three datasets.

---

## 2. Quantitative Results Across `T0/T1/T2` and `F0/F1/F2/F3`

### 2.1 Temporal Surface Linking (`T0`, `T1`, `T2`)

| Dataset | Mode | Orig ST2 Surfaces | Linked Surfaces | Accepted Links | Ambiguous Links |
|:---|:---:|:---:|:---:|:---:|:---:|
| **20101212** | T0 | 380 | 380 | 0 | 0 |
| **20101212** | T1 | 380 | 359 | 21 | 0 |
| **20101212** | **T2** | 380 | **364** | **16** | 0 |
| **20240503** | T0 | 223 | 223 | 0 | 0 |
| **20240503** | T1 | 223 | 209 | 14 | 2 |
| **20240503** | **T2** | 223 | **210** | **13** | 2 |
| **20240510** | T0 | 587 | 587 | 0 | 0 |
| **20240510** | T1 | 587 | 538 | 49 | 4 |
| **20240510** | **T2** | 587 | **548** | **39** | 4 |

### 2.2 Multi-Component Family Association (`F0`, `F1`, `F2`, `F3` on `T2` Linked Surfaces)

| Dataset | Strategy | Linked Surfaces | Total Families | Single-Comp | Multi-Comp ($\ge 2$) | Accepted Edges | Ambiguous Edges | Max Comps | Runtime / Peak Mem |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **20101212** | F0 | 364 | 364 | 364 | 0 | 0 | 0 | 1 | 49.7s / 121.5 MB |
| **20101212** | F1 | 364 | 225 | 129 | 96 | 139 | 469 | 5 | — |
| **20101212** | F2 | 364 | 310 | 260 | 50 | 54 | 91 | 3 | — |
| **20101212** | **F3** | 364 | **314** | **267** | **47** | **50** | **81** | **3** | — |
| **20240503** | F0 | 210 | 210 | 210 | 0 | 0 | 0 | 1 | 35.7s / 181.9 MB |
| **20240503** | F1 | 210 | 117 | 59 | 58 | 93 | 330 | 5 | — |
| **20240503** | F2 | 210 | 187 | 165 | 22 | 23 | 27 | 3 | — |
| **20240503** | **F3** | 210 | **187** | **165** | **22** | **23** | **27** | **3** | — |
| **20240510** | F0 | 548 | 548 | 548 | 0 | 0 | 0 | 1 | 49.7s / 185.8 MB |
| **20240510** | F1 | 548 | 280 | 126 | 154 | 268 | 1216 | 7 | — |
| **20240510** | F2 | 548 | 439 | 339 | 100 | 109 | 294 | 3 | — |
| **20240510** | **F3** | 548 | **440** | **341** | **99** | **108** | **272** | **3** | — |

*(Note: Candidate family counts are pre-qualification topological groups, NOT validated CME event counts.)*

---

## 3. Target Case Evaluation

1. **Case A & B — `20101212` T40 and T41 Separation**:
   - **T41 (`FAM_F3_0001`)**: $\text{PA } 12^\circ\text{–}67^\circ$ ($56^\circ$ span), $3$ components with preserved velocities `[348.9, 329.0, 247.5] km/s`, $\max S_C = 33.700$.
   - **T40 (`FAM_F3_0005`)**: $\text{PA } 66^\circ\text{–}130^\circ$ ($65^\circ$ span), $2$ components with preserved velocities `[529.4, 325.0] km/s`, $\max S_C = 14.375$, observed radial separation $d_{\min} = 35.2$, $d_{\rm med} = 42.4$, $d_{\max} = 49.2\text{ px}$.
   - **No Transitive Merge at $\text{PA } 66^\circ\text{–}67^\circ$**: Clique-consistency checking prevented `FAM_F3_0001` (T41) and `FAM_F3_0005` (T40) from merging despite overlapping at $\text{PA } 66^\circ\text{–}67^\circ$.
   - *Diagnostic Finding*: The slowest inner T40 surface (`SURF_C3_0014`, $v = 238.0\text{ km/s}$) remained separate from `FAM_F3_0005` under `F3` because `dt_launch_2rsun_hr` exceeded $4.5\text{ hr}$ relative to the fast outer surface ($529.4\text{ km/s}$), highlighting the physical trade-off in linear backward-extrapolation origin checks.
2. **Case C — `20101212` T51**:
   - Remains identifiable as a coherent weaker surface (`SURF_C3_0002`, $\text{PA } 125^\circ\text{–}184^\circ$, $v = 149.3\text{ km/s}$, $\max S_C = 5.659$) without arbitrary score thresholding.
3. **Case D — `20240503` Broad CME ($\text{PA } 190^\circ\text{–}290^\circ$)**:
   - Forms nested multi-component families across overlapping sectors (`FAM_F3_0001` $\text{PA } 244^\circ\text{–}296^\circ$, $3$ components `[419.5, 314.4, 271.4] km/s`; `FAM_F3_0007` $\text{PA } 231^\circ\text{–}281^\circ$, `[438.2, 150.0] km/s`; `FAM_F3_0018` $\text{PA } 186^\circ\text{–}206^\circ$, `[604.0, 420.6] km/s`), preserving velocity variation across the broad eruption.
4. **Case E — `20240510` Missing NE CME ($\text{PA } 10^\circ\text{–}46^\circ$)**:
   - Recovered as a coherent 2-component family **`FAM_F3_0010`** ($\text{PA } 11^\circ\text{–}46^\circ$, $36^\circ$ span, velocities `[143.9, 136.7] km/s`, $\max S_C = 21.097$).

---

## 4. Synthetic Validation, Unit Tests, & Online Compatibility

- **12-Case Synthetic Validation (`st3_synthetic_validation.csv`)**: **12 / 12** exact linked surface recovery (`T2`) and **12 / 12** exact family count recovery (`F3`).
- **Unit & Regression Tests**: **36 / 36** passed (`test_st3_multi_surface_family.py` [5/5], `test_st2_cross_pa_association.py` [6/6], `test_st1_velocity_aligned.py` [7/7], `test_ret_v2_time.py` [12/12], `test_ret_patch_association.py` [6/6]).
- **Future Online Compatibility**: Backward trajectory extrapolation, global `F3` clique sorting, and centered sliding-window linking depend on future observations and would require causal trailing-window replay before online deployment.

### WSL Output Paths
- Report: `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st3_multi_surface_family/REPORT.md`
- 6-Panel & Focused T40 Animations:
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st3_multi_surface_family/animations/20101212_t40_family.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st3_multi_surface_family/animations/20101212_st3_6panel.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st3_multi_surface_family/animations/20240503_st3_6panel.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st3_multi_surface_family/animations/20240510_st3_6panel.gif`
