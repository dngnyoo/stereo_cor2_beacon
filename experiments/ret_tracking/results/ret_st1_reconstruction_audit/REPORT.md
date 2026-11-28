# RET-ST1-Audit Technical Report: Ridge Reconstruction and Visualization Verification

**Experiment**: RET-ST1-Audit — Ridge Reconstruction and Visualization Verification  
**Workspace**: `/home/aababc/stereo_cor2_ret`  
**Branch**: `experiment/ret` (Git HEAD: `9d4a326`)  
**Python Environment**: `/home/aababc/stereo_cor2_clean/.venv`  
**Date**: November 2026  
**Status**: COMPLETED / BUGS ISOLATED IN PLOTTING & ATLAS SELECTION ONLY / ZERO DETECTOR CHANGES  

---

## 1. Executive Summary & Root-Cause Resolution

Visual inspection of the ST1 360-degree ridge atlases identified two anomalies:
1. Displayed cyan trajectories appeared displaced toward the lower-right relative to the bright outward ridges.
2. Many visually prominent ridges had no corresponding displayed trajectory.

**Independent verification establishes that the ST1 detection, velocity-aligned integration, score computation (`ST1-A/B/C`), and candidate serialization are 100% accurate.** Both visual anomalies originated strictly in the **visualization layer** (`run_st1_real_data_evaluation.py`):

### Root Cause 1 — Lower-Right Displacement: Naive Local Time (`EST`) vs. Forced `UTC` Plotting Mismatch
In `run_st1_real_data_evaluation.py` (lines 371–376 and 414–419), trajectory plotting computed:
- `t0_u = datetime.fromisoformat(hr["t_ref_utc"]).timestamp()` — because `t_ref_utc` is a naive timestamp string, Python's `.timestamp()` interpreted it in **local system time (`US/Eastern`, UTC-5)**.
- `t_s_u = datetime.strptime(hr["active_start_utc"], ...).replace(tzinfo=timezone.utc).timestamp()` — interpreted `active_start_utc` and `active_end_utc` as **UTC**.

This introduced a **$-5.00\text{ hour}$ ($-18{,}000\text{ s}$) offset** in `(t_seg_u - t0_u)` inside $r(t) = r_{\rm ref} + v (t - t_{\rm ref})$, shifting every outward trajectory **downward** in radius by $5\text{ hr} \times v$:
- **2010-12-12 PA $45^\circ$ ($v = 300\text{ km/s}$)**: shifted by **$-63.36\text{ px}$** ($-7.76\, R_\odot$).
- **2010-12-12 PA $105^\circ$ ($v = 580\text{ km/s}$)**: shifted by **$-122.50\text{ px}$** ($-15.01\, R_\odot$, completely off-plot).
- **2024-05-03 PA $210^\circ$ ($v = 610\text{ km/s}$)**: shifted by **$-107.56\text{ px}$** ($-12.63\, R_\odot$).
- **2024-05-10 PA $25^\circ$ ($v = 140\text{ km/s}$)**: shifted by **$-24.70\text{ px}$** ($-2.90\, R_\odot$).
- **2024-05-10 PA $30^\circ$ ($v = 150\text{ km/s}$)**: shifted by **$-26.47\text{ px}$** ($-3.10\, R_\odot$).

*(Detection and scoring in `compute_velocity_rref_score_maps` and `evaluate_single_trajectory` were unaffected because all frame timestamps in `timestamps_unix` used the same consistent `.timestamp()` reference.)*

### Root Cause 2 — Omitted Prominent Ridges: Global `head(3)` Slot Saturation Across Sliding Windows
In `run_st1_real_data_evaluation.py` (line 411), the 360° atlas plotted:
```python
pa_hyps = hyp_df[hyp_df["pa_deg"] == pa].sort_values("score_c", ascending=False).head(3)
```
Over 47–71 hour sequences with 2-hour sliding 6h windows, a single bright CME or stationary streamer generates 3–5 overlapping high-scoring hypotheses across adjacent windows. Taking `.head(3)` globally spent all 3 visual slots on that single event, omitting **4** distinct strong outward events ($S_C \ge 5.0$) in `20101212`, **12** in `20240503`, and **14** in `20240510` across the 24 atlas PAs.

---

## 2. Numerical Verification Table (Stored vs. Independently Recomputed)

For all 5 focused cases (`20101212` PA 45°, `20101212` PA 105°, `20240503` PA 210°, `20240510` PA 25°, `20240510` PA 30°), trajectories $r(t) = r_{\rm ref} + v (t - t_{\rm ref})$ were independently reconstructed from the original ST0 `.npz` volume using strict UTC timestamps (`tables/trajectory_reconstruction_verification.csv`):

| Candidate ID | Mode | $v$ (km/s) | $r_{\rm ref}$ (px) | Active Interval (UTC) | $N_{\rm valid}$ | Stored $S_C$ | Recomp $S_C$ | $\Delta S_C$ | Old Plot Shift |
|:---|:---:|:---:|:---:|:---|:---:|:---:|:---:|:---:|:---:|
| `20101212_PA045_6h_top` | 6h | 300 | 49.14 | `06:24:24` – `11:24:24` | 10 | 15.715 | 15.713 | $-0.0016$ | $-63.36\text{ px}$ |
| `20101212_PA045_full_seg_top` | full | 350 | 64.21 | `05:54:24` – `13:24:24` | 13 | 14.595 | 14.595 | $0.0000$ | $0.00\text{ px}$ |
| `20101212_PA105_6h_top` | 6h | 580 | 102.40 | `05:24:24` – `08:24:24` | 8 | 13.397 | 13.397 | $+0.0004$ | $-122.50\text{ px}$ |
| `20101212_PA105_full_seg_top` | full | 300 | 91.35 | `05:24:24` – `12:54:24` | 15 | 10.798 | 10.798 | $0.0000$ | $0.00\text{ px}$ |
| `20240503_PA210_6h_top` | 6h | 610 | 96.37 | `07:23:54` – `09:53:54` | 7 | 4.514 | 4.514 | $+0.0002$ | $-107.56\text{ px}$ |
| `20240503_PA210_full_seg_top` | full | 70 | 22.00 | `00:53:54` – `09:53:54` | 65 | 0.971 | 0.971 | $0.0000$ | $0.00\text{ px}$ |
| `20240510_PA025_6h_top` | 6h | 140 | 55.17 | `16:53:54` – `22:53:54` | 13 | 20.753 | 20.755 | $+0.0016$ | $-24.70\text{ px}$ |
| `20240510_PA025_full_seg_top` | full | 150 | 52.15 | `15:23:54` – `23:53:54` | 18 | 20.172 | 20.172 | $0.0000$ | $0.00\text{ px}$ |
| `20240510_PA030_6h_top` | 6h | 150 | 55.17 | `16:53:54` – `22:53:54` | 13 | 17.868 | 17.867 | $-0.0015$ | $-26.47\text{ px}$ |
| `20240510_PA030_full_seg_top` | full | 140 | 52.15 | `14:53:54` – `23:53:54` | 19 | 17.111 | 17.111 | $0.0000$ | $0.00\text{ px}$ |

All score differences are within $\pm 0.002$ (attributable solely to 2-decimal CSV rounding of `r_ref_px`). Full sampled radial positions and evidence arrays are stored in `tables/trajectory_reconstruction_verification.csv`.

---

## 3. Candidate Selection Audit

Across the 24 atlas PAs ($0^\circ, 15^\circ, \dots, 345^\circ$, stored in `tables/candidate_selection_audit.csv`):
- **Ranking Score**: `score_c` (`ST1-C`).
- **Window Mode in Atlas**: 6h sliding windows only (`nms_v_sep = 80 km/s`, `nms_r_sep = 10 px`, `top_k = 4` per window, `score_c >= 1.5`, `n_valid >= 4`, `active_n_obs >= 3`).
- **Omission Totals**:
  - `20101212`: `226` outward candidates available; `55` displayed; `4` of `18` distinct strong outward events ($S_C \ge 5.0$) omitted.
  - `20240503`: `221` outward candidates available; `41` displayed; `12` of `21` distinct strong outward events omitted.
  - `20240510`: `586` outward candidates available; `54` displayed; `14` of `33` distinct strong outward events omitted.

---

## 4. Synthetic Round-Trip Verification

Added `test_nonzero_window_roundtrip_peak_to_reconstruction` to `tests/test_st1_velocity_aligned.py` with `win_start = 15`, `r_ref = 52.5 px`, and `v = 280 km/s`. All **7/7** ST1 unit tests pass, confirming exact round-trip agreement from accumulation to parameter-space peak extraction to independent trajectory reconstruction.

---

## 5. Corrected Comparison & Deliverables

All audit outputs are saved under `experiments/ret_tracking/results/ret_st1_reconstruction_audit/`:
- `tables/candidate_selection_audit.csv`
- `tables/trajectory_reconstruction_verification.csv`
- `focused_diagnostics/audit_20101212_pa_045.png`, `audit_20101212_pa_105.png`, `audit_20240503_pa_210.png`, `audit_20240510_pa_025.png`, `audit_20240510_pa_030.png`
- `corrected_atlases/20101212_360_ridge_atlas_corrected.png`, `20240503_360_ridge_atlas_corrected.png`, `20240510_360_ridge_atlas_corrected.png`
- `REPORT.md`

```bash
cd /home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st1_reconstruction_audit && ls -la
```
