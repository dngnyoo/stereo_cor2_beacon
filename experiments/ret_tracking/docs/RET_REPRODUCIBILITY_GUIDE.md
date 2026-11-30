# RET Reproducibility & Portability Guide

## 1. Environment Setup
- **Python**: `3.12.3` (tested in `/home/aababc/stereo_cor2_clean/.venv`).
- **Core Dependencies**: `numpy`, `scipy`, `pandas`, `matplotlib`, `pillow`, `astropy`, `pytest`.
- **Running from Repository Root**: Always run with `PYTHONPATH=.` from the worktree root.

## 2. What Runs Using GitHub Contents Alone vs. Local-Only Data
### Runs with GitHub Contents Alone (No External Data Needed)
1. **All 60 Unit & Regression Tests**:
   ```bash
   PYTHONPATH=. pytest tests/test_d2g_gaussian_fitting.py tests/test_d1f_and_d2.py tests/test_d1e_best_static.py tests/test_d1d_differential.py tests/test_d1_score_volume.py tests/test_st3_multi_surface_family.py tests/test_st2_cross_pa_association.py tests/test_st1_velocity_aligned.py tests/test_ret_v2_time.py tests/test_ret_patch_association.py -v
   ```
2. **All Synthetic Validation & Sensitivity Suites**:
   - `PYTHONPATH=. python experiments/ret_tracking/run_d1e_synthetic_and_sensitivity.py`
   - `PYTHONPATH=. python experiments/ret_tracking/run_d2_synthetic_tracking_validation.py`
   - `PYTHONPATH=. python experiments/ret_tracking/run_d2g_synthetic_validation.py`

### Requires Local-Only Observation & Precomputed Volume Data
Real-data runners (`20101212`, `20240503`, `20240510`) require two local-only directory trees excluded from GitHub:
1. **Baseline Detection & RD Runs** (`runs/`):
   - `runs/integrated_general_63_detection/` (`20101212`)
   - `runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc/` (`20240503`)
   - `runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc/` (`20240510`)
   Each must contain `detection_metadata.json` pointing to its `01_rd_manifest.csv`, `north_up_RD_DNs_per_second.npy`, `north_up_pair_valid_masks.npy`, and `target_wcs_header.txt`.
2. **ST0 Polar Evidence Volumes** (`experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence/evidence_volumes/`):
   - `20101212_polar_evidence_volume.npz`
   - `20240503_polar_evidence_volume.npz`
   - `20240510_polar_evidence_volume.npz`
   These can be regenerated from `runs/` via `PYTHONPATH=. python experiments/ret_tracking/run_st0_spatiotemporal_exploration.py`.

## 3. Portability Audit Notes
- **Hardcoded `/home/aababc/stereo_cor2_ret`**: Existing experimental scripts (`run_d1e_*.py`, `run_d1f_d2_*.py`, `run_d2g_*.py`, etc.) define `REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")`. On a new machine or ChatGPT Work container, update `REPO_ROOT = Path(__file__).resolve().parents[2]` (or symlink `/home/aababc/stereo_cor2_ret` to the cloned repo) if running real-data scripts.
- **Historical `file:///` & `C:/Users/aabab/` Links**: Some earlier `REPORT.md` files inside `results/` contain historical provenance links to the original Windows/WSL workspace. They are preserved unmodified for provenance; all GitHub-committed files use repo-relative paths.

## 4. D2-H/I/J preservation checkpoint

Use the experiment reports for case definitions, runtime, tables, and WSL review paths. The baseline real-data and ST0 dependencies above still apply. Use a fresh experiment workspace or archive the existing D2-J date directories before regenerating. D2-J rejects pre-existing date output directories.

~~~bash
cd /home/aababc/stereo_cor2_ret
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 MPLCONFIGDIR=/tmp/ret-mpl
PY=/home/aababc/stereo_cor2_clean/.venv/bin/python
"$PY" -m experiments.ret_tracking.run_d2h_synthetic_validation
"$PY" -m experiments.ret_tracking.run_d2h_real_data_diagnostic
"$PY" -m experiments.ret_tracking.run_d2i_patch_ownership 20101212 20240503 20240510
"$PY" -m experiments.ret_tracking.summarize_d2i_patch_ownership
"$PY" -m experiments.ret_tracking.render_d2i_visualization_v2 validate 20101212 20240503 20240510
"$PY" -m experiments.ret_tracking.render_d2i_visualization_v2 export 20101212 20240503 20240510
"$PY" -m experiments.ret_tracking.run_d2j_whole_cme_h2 20101212
"$PY" -m experiments.ret_tracking.run_d2j_whole_cme_h2 20240503 20240510
"$PY" -m experiments.ret_tracking.run_d2j_synthetic
"$PY" -m experiments.ret_tracking.summarize_d2j_whole_cme_h2 20101212 20240503 20240510
"$PY" -m experiments.ret_tracking.render_d2j_whole_cme_h2 20101212 20240503 20240510
"$PY" -m pytest -v tests/{test_d2j_whole_cme_h2,test_d2i_patch_ownership,test_d2h_curved_gaussian,test_d2g_gaussian_fitting,test_d1f_and_d2,test_d1e_best_static,test_d1d_differential,test_d1_score_volume,test_st3_multi_surface_family,test_st2_cross_pa_association,test_st1_velocity_aligned,test_ret_v2_time,test_ret_patch_association}.py
~~~

The recorded suite finished with 81 passes and one pre-existing filesystem failure. The downstream adapter test attempts to write pipeline.log through the local runs symlink into protected main. Keep protected main read-only for reproducibility.

The repository includes three root reports, the corrected-visualization audit, and selected quantitative tables. Some report links point to local-only diagnostics. The artifact manifest records which files are checkpointed and provides SHA-256 for the retained local artifacts. The corrected D2-I static reference validation needs the sibling protected main source tree. D2-J uses the D2-I fitted seeds, masks and track data, so regenerate D2-I first when those local arrays are unavailable.

## 5. D3 evidence-only replay

Follow the commands in [D3_REPORT.md](../../../D3_REPORT.md) from the repository root. The runner uses a fixed pre-target profile per date and preserves R0 over the full sequence. The summary checks archived D2-I projections and D2-J Q where available. For interrupted runs, use history, early, and late chunks and verify their calibration manifests through the merge command. Projection arrays and visualization exports remain local. E1 uses original R0 evidence.

## D7 checkpoint

Use `RET_D7_REPRODUCIBILITY_MANIFEST.md` for the saved-input replay and SHA-256 inventory. Production-dependent experimental scripts may require the protected main checkout first in PYTHONPATH as documented in their own reports. The archived D7 numerical results live outside Git.
