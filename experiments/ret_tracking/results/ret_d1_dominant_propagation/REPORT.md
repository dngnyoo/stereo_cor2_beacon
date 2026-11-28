# RET-D1 Technical Report: Dominant Propagation Detection Using Continuous Score Volumes

**Experiment**: RET-D1 — Dominant Propagation Detection Using Continuous Score Volumes  
**Workspace**: `/home/aababc/stereo_cor2_ret`  
**Branch**: `experiment/ret` (Git HEAD: `9d4a326`)  
**Python Environment**: `/home/aababc/stereo_cor2_clean/.venv`  
**Date**: November 2026  
**Status**: COMPLETED / CONTINUOUS SCORE EXPLORATION / ZERO CANDIDATE EXTRACTION RULES  

---

## 1. Executive Summary

RET-D1 bypasses all discrete ST1 peak extraction, NMS, ST2 surface association, and ST3 temporal/family grouping to evaluate whether dominant CME propagation structures emerge naturally from the continuous trailing-window velocity-aligned score volume:
$$S_t(\text{PA}, r_{\rm current}, v) \quad \text{evaluated along } r(t_i) = r_{\rm current} - v \cdot (t_{\rm current} - t_i)$$

### Input & Parameter Audit (Section 4)
- **ST0 Polar Evidence**: Positive Gaussian-spread evidence ($\sigma_s = 2.0\text{ px}$), $360$ native PA bins ($d\text{PA} = 1.0^\circ$, north-up east-left CCW), $101$ radial bins ($[22.0, 122.5]\text{ px}$, $dr = 1.005\text{ px}$).
- **ST1 Velocity Grid**: $v \in [-500, +2000]\text{ km/s}$ at $\Delta v = 10\text{ km/s}$ ($251$ bins).
- **Support Floor Audit**: Verified directly in `st1_velocity_aligned_engine.py` that `support_floor = 0.5` was **only** used during post-scoring discrete active-boundary extraction (`extract_local_temporal_support`), and was **never** applied inside `compute_velocity_rref_score_maps`. Thus, D1's continuous accumulation over all geometrically valid samples (`in_fov & val_interp >= 0.5`) is 100% threshold-free and preserves exact mathematical equivalence with ST1 scoring.
- **Cadence Gaps & Future Exclusion**: Trailing windows (`2h`, `4h`, `6h`, `full_seg`) are strictly bounded inside contiguous observational segments (split at $> 75.0\text{ min}$ gaps) and exclude all future frames ($i > t_{\rm current}$).

---

## 2. Quantitative Summary (`D1-A`, `D1-B`, `D1-C`) & Runtime

*(From `tables/d1_quantitative_summary.csv` and `tables/d1_runtime_memory.csv`)*

| Dataset | Frames | Method | Median $A_t$ | 90th % $A_t$ | 99th % $A_t$ | Max $A_t$ | Stat 99th % | Inward 99th % | Runtime / Observation | Peak Mem |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **20101212** | 63 | D1-A | 4.287 | 18.943 | 47.163 | 116.182 | — | — | — | — |
| **20101212** | 63 | D1-B | 1.074 | 4.468 | 11.051 | 25.721 | — | — | — | — |
| **20101212** | 63 | **D1-C** | **1.754** | **7.568** | **17.481** | **33.830** | 10.401 | 10.114 | 1.248 s/frame | 1461.5 MB |
| **20240503** | 138 | D1-A | 2.528 | 12.778 | 73.459 | 117.398 | — | — | — | — |
| **20240503** | 138 | D1-B | 0.401 | 2.246 | 9.640 | 17.880 | — | — | — | — |
| **20240503** | 138 | **D1-C** | **0.790** | **4.415** | **21.510** | **35.276** | 25.899 | 31.485 | 1.703 s/frame | 1554.8 MB |
| **20240510** | 138 | D1-A | 3.505 | 15.325 | 64.407 | 206.246 | — | — | — | — |
| **20240510** | 138 | D1-B | 0.589 | 2.903 | 8.792 | 24.399 | — | — | — | — |
| **20240510** | 138 | **D1-C** | **1.272** | **5.724** | **18.795** | **57.202** | 15.053 | 13.966 | 1.724 s/frame | 1730.7 MB |

---

## 3. Real-Data & Synthetic Key Findings (Including Unresolved Ambiguities)

1. **2024-05-10 Missing NE CME Dominates the Global Corona**:
   At Pair 134 (`21:53 UTC`), the global maximum of $A_t(\text{PA})$ across all 360° is **`PA = 26°`**, **`D1-C = 20.76`** (`6.1×` above median `3.40`, `3.1×` above stationary `6.55`, $v = 130\text{–}150\text{ km/s}$, $N_{\rm valid} = 13$), while the faint flank (`PA 75°`, T125) is only `5.33`.
2. **2010-12-12 T40, T41, & T51**:
   - **T41 (`Pair 46`, `PA 52°`)**: Emerges as the dominant peak ($A_t = 33.69$, $r = 87.3\text{ px}$, $v = 340\text{ km/s}$).
   - **T40 (`Pair 36`, `PA 107°`)**: Cleanly visible ($A_t = 17.77$, $r = 43.1\text{ px}$, $v = 210\text{ km/s}$), with both outer and inner radial concentrations preserved in `diagnostics/20101212_t40_focused.png`.
   - **T51 (`Pair 46`, `PA 163°`)**: Weak outward concentration ($A_t = 3.16$ vs stationary $1.70$, $v = 130\text{ km/s}$), ~10× weaker than T41.
3. **2024-05-03 Broad CME & Stationary Streamer Ambiguity**:
   Because D1 searches all $v > 0$ without an arbitrary $50\text{ km/s}$ floor, a bright stationary/quasi-stationary streamer at **`PA 110°–111°`** (`v = 10.0 km/s`) dominates the global `A_t` peak (`29.34` at Pair 17), while the genuine broad outward CME at **`PA 180°–270°`** (`v = 390–550 km/s`) has `A_t = 2.89–6.93` (`2.4×–3.8×` above its stationary control).
4. **Isolated 1-Frame Artifact Vulnerability (`D06_isolated_artifact`)**:
   In synthetic Case `D06` (1-frame spike, `amp = 18.0`), an extreme-velocity trajectory (`v = 1980 km/s`) with **`n_valid = 1`** achieved `D1-C = 17.934` (`18 / sqrt(1)`). This proves that `n_valid` (or minimum temporal support) must be inspected alongside $S_t$ to distinguish persistent CMEs from 1-frame artifacts!

---

## 4. Verification & WSL Deliverables

- **Tests**: **42 / 42** passed (`test_d1_score_volume.py` [6/6] + `test_st3_multi_surface_family.py` [5/5] + `test_st2_cross_pa_association.py` [6/6] + `test_st1_velocity_aligned.py` [7/7] + `test_ret_v2_time.py` [12/12] + `test_ret_patch_association.py` [6/6]).
- **WSL Paths to Primary Animations**:
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_dominant_propagation/animations/20101212_d1c_6panel.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_dominant_propagation/animations/20101212_d1_abc_comparison.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_dominant_propagation/animations/20240503_d1c_6panel.gif`
  - `/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_d1_dominant_propagation/animations/20240510_d1c_6panel.gif`
