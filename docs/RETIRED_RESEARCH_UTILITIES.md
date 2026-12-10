# Retired research utilities

The following standalone research drivers are preserved in Git history at commit `5f8b5a8` (before their removal from the E12 distribution).

- `scripts/monthly_baseline_audit.py`: historical d7-only daily runs, two-day warmup, three external catalogs, per-stage completion timing and process resource measurements. `scripts/run_e12_annual.py` is the supported E12 annual evaluation driver, not a numerically or operationally equivalent replacement for this historical daily timing experiment.
- `scripts/compare_a5b_post_birth_gate.py`: comparison of legacy/revised A5b ownership after the birth gate, using historical saved C3/A5b artifacts. The separate `scripts/compare_a5b_birth_regression.py` remains available and tested; it is not a replacement for the post-gate comparison.

To recover a retired source file, use `git show 5f8b5a8:scripts/<filename>.py`. Historical execution may require a compatible earlier pipeline revision and original input/output artifacts. Existing research results are not modified by this cleanup.

## Diagnostic and experiment drivers

The following modules are available under `cme_pipeline/` at `1589fc3`. Replay requires the original saved detection, tracking, or gate artifacts used by each driver. Consult the module CLI and historical reports at that revision for the required inputs.

- `detection_comparison.py`
- `gate_comparison.py`
- `inner_outer_diagnostics.py`
- `p16_count_adjusted_concentration.py`
- `p16_normalized_qc_review.py`
- `p16_spatial_qc_review.py`
- `p16_spatial_review.py`
- `p16_three_variances.py`
- `outward_split.py`
- `gate_visualization.py`
- `gates_only_experiment.py`

## Historical documentation

Read the following documents from `1589fc3` using `git show 1589fc3:<path>`. Their examples target historical workflows and require the original inputs and a compatible pipeline revision.

- `docs/LEGACY_C0_E1_QUICK_START.md`
- `docs/LEGACY_C0_E1_README.md`
- `docs/INTEGRATED_C0_E1_PIPELINE.md`
- `docs/CONFIG_DRIVEN_RUN_DATA.md`
- `docs/C3_OUTER_FLOOR_20240510.md`
- `cme_pipeline/ADAPTIVE_PA_ROI_LINEAGE_DIAGNOSTIC_REPORT.md`
- `cme_pipeline/OUTWARD_GATE_A0_A2_EXPERIMENT_REPORT.md`
- `cme_pipeline/FINAL_MODULAR_PIPELINE_REFACTORING_REPORT.md`
- `cme_pipeline/FINAL_BIRTH_ANCHORED_STUDY_REPORT.md`
- `cme_pipeline/NUMERICAL_REGRESSION_REPORT.md`
- `cme_pipeline/ADAPTIVE_PA_ROI_PILOT_REPORT.md`
