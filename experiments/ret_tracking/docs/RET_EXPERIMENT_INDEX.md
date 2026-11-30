# RET Experiment Index

| Experiment | Status | Engine(s) | Runner(s) | Tests | Report | Output Dir (`experiments/ret_tracking/results/`) | Required Inputs |
|---|---|---|---|---|---|---|---|
| **RET-0..3 / V1 / V2** | Superseded | `ret_evidence_engine.py`, `ret_tracker.py` | `run_ret_v1_experiment.py`, `run_ret_v2_experiment.py` | `test_ret_v2_time.py`, `test_ret_patch_association.py` | — | `ret_v1_valley/`, `ret_v2_elapsed_time/` | `runs/` detection + RD |
| **RET-I1 / I2 / Audit** | Superseded | `ret_patch_association.py` | `run_downstream_integration_experiment.py`, `run_cross_date_generalization_experiment.py`, `run_upstream_failure_audit.py` | — | `RET_GATE_COMPATIBILITY_AUDIT.md` | `ret_i1_downstream_integration/`, `ret_i2_cross_date_generalization/`, `ret_i2_upstream_failure_audit/` | `runs/` detection + RD |
| **Signed S1–S4** | Exploratory | `signed_evidence*_engine.py` | `run_signed_*_experiment.py` | — | — | `signed_evidence_*/` | `runs/` detection + RD |
| **ST0** | Retained Input | — | `run_st0_spatiotemporal_exploration.py` | — | — | `ret_st0_spatiotemporal_evidence/` | `runs/` RD + valid masks + WCS |
| **ST1 / ST1-Audit** | Superseded | `st1_velocity_aligned_engine.py` | `run_st1_synthetic_validation.py`, `run_st1_real_data_evaluation.py`, `run_st1_reconstruction_audit.py` | `test_st1_velocity_aligned.py` | — | `ret_st1_velocity_aligned_integration/`, `ret_st1_reconstruction_audit/` | ST0 volume |
| **ST2** | Superseded | `st2_cross_pa_engine.py` | `run_st2_synthetic_validation.py`, `run_st2_real_data_evaluation.py` | `test_st2_cross_pa_association.py` | — | `ret_st2_cross_pa_association/` | ST1 + ST0 volume |
| **ST3** | Superseded | `st3_family_engine.py` | `run_st3_synthetic_validation.py`, `run_st3_real_data_evaluation.py` | `test_st3_multi_surface_family.py` | — | `ret_st3_multi_surface_family/` | ST2 + ST0 volume |
| **D1** | Superseded | `d1_score_volume_engine.py` | `run_d1_synthetic_validation.py`, `run_d1_real_data_evaluation.py` | `test_d1_score_volume.py` | `ret_d1_dominant_propagation/REPORT.md` | `ret_d1_dominant_propagation/` | ST0 volume + `runs/` RD |
| **D1-D** | Superseded | `d1d_differential_engine.py` | `run_d1d_synthetic_validation.py`, `run_d1d_real_data_evaluation.py` | `test_d1d_differential.py` | `ret_d1_differential_motion/REPORT.md` | `ret_d1_differential_motion/` | ST0 volume + `runs/` RD |
| **D1-E (E2)** | **Retained Baseline** | `d1e_best_static_engine.py` | `run_d1e_synthetic_and_sensitivity.py`, `run_d1e_real_data_evaluation.py` | `test_d1e_best_static.py` | `ret_d1_best_static/RET_D1_E_BEST_STATIC_REPORT.md` | `ret_d1_best_static/` | ST0 volume + `runs/` RD |
| **D1-F (F1/F2)** | Retained Comparison | `d1f_temporal_decay_engine.py` | `run_d1f_d2_real_data_pipeline.py` | `test_d1f_and_d2.py` | `ret_d1f_d2_comparison/RET_D1F_TEMPORAL_DECAY_REPORT.md` | `ret_d1f_temporal_decay/` | ST0 volume + `runs/` RD |
| **D2** | Retained Baseline Tracker | `d2_continuous_localization.py`, `d2_continuous_tracker.py`, `d2_front_kinematics.py` | `run_d2_synthetic_tracking_validation.py`, `run_d1f_d2_real_data_pipeline.py` | `test_d1f_and_d2.py` | `ret_d1f_d2_comparison/RET_D2_CONTINUOUS_TRACKING_REPORT.md` | `ret_d2_continuous_tracking/`, `ret_d1f_d2_comparison/` | ST0 volume + `runs/` RD |
| **D2 Frag Diag** | Diagnostic | — | `run_d2_fragmentation_diagnostic.py` | — | `ret_d2_fragmentation_diagnostic/D2_20101212_FRAGMENTATION_DIAGNOSTIC_REPORT.md` | `ret_d2_fragmentation_diagnostic/` | ST0 `20101212` + `runs/` RD |
| **D2-G** | Diagnostic | `d2g_adaptive_gaussian_engine.py`, `d2g_gaussian_loss_metrics.py` | `run_d2g_synthetic_validation.py`, `run_d2g_real_data_diagnostic.py` | `test_d2g_gaussian_fitting.py` | `ret_d2g_gaussian_fitting/RET_D2G_GAUSSIAN_FITTING_REPORT.md` | `ret_d2g_gaussian_fitting/` | ST0 volume + `runs/` RD |
| **D2-H** | Completed diagnostic | `d2h_curved_gaussian.py`, `d2h_diagnostics.py` | `run_d2h_synthetic_validation.py`, `run_d2h_real_data_diagnostic.py` | `test_d2h_curved_gaussian.py` | [D2H_REPORT.md](../../../D2H_REPORT.md) | `ret_d2h_curved_gaussian/` | ST0 + RD and detection |
| **D2-I** | Completed controlled ownership experiment | `d2i_absolute_evidence_ownership.py`, `d2i_patch_assignment.py` | `run_d2i_patch_ownership.py`, `summarize_d2i_patch_ownership.py`, `render_d2i_patch_ownership.py`, `render_d2i_visualization_v2.py` | `test_d2i_patch_ownership.py` | [D2I_REPORT.md](../../../D2I_REPORT.md) | `ret_d2i_patch_ownership/` | ST0 + RD and detection |
| **D2-J** | Completed manually grouped whole-CME experiment | `d2j_whole_cme_h2.py` | `run_d2j_whole_cme_h2.py`, `run_d2j_synthetic.py`, `summarize_d2j_whole_cme_h2.py`, `render_d2j_whole_cme_h2.py` | `test_d2j_whole_cme_h2.py` | [D2J_REPORT.md](../../../D2J_REPORT.md) | `ret_d2j_whole_cme_h2/` | ST0 + RD/detection + D2-I saved fits and arrays |
| **D3** | Completed evidence-only diagnostic | `run_d3_radial_normalization.py`, `merge_d3_radial_normalization.py` | `summarize_d3_radial_normalization.py`, `render_d3_radial_normalization.py` | Exact archived projection and validity checks | [D3_REPORT.md](../../../D3_REPORT.md) | `ret_d3_radial_normalization/` | RD/detection, ST0, D2-I projections, D2-J Q controls |

### Following D3

| Experiment | Status | Runner | Report | Local results |
| --- | --- | --- | --- | --- |
| E1 | Completed diagnostic | `run_e1_pipeline_catalog_validation.py` | `E1_REPORT.md` | `ret_e1_pipeline_catalog_validation/` |
| D4-O/A/F | Completed diagnostics | `run_d4o_overlap_grouping.py`, `run_d4a_area_grouping.py`, `run_d4f_direct_area_fitting.py` | `D4O_REPORT.md`, `D4A_REPORT.md`, `D4F_REPORT.md` | `ret_d4_* /` |
| D5 | Completed diagnostic | `run_d5_angular_profile_fitting.py` | `D5_REPORT.md` | `ret_d5_angular_profile_fitting/v04/` |
| D6 | Completed diagnostic | `run_d6_angular_gaussian_tracking.py` | `D6_REPORT.md` | `ret_d6_angular_gaussian_tracking/v01/` |
| D6-M/N/H | Completed diagnostics | `run_d6m_angular_model_selection.py`, `run_d6n_raw_angular_peak_detection.py`, `run_d6h_height_gaussian.py` | `D6M_REPORT.md`, `D6N_REPORT.md`, `D6H_REPORT.md` | `ret_d6m_*/v02`, `ret_d6n_*/v02`, `ret_d6h_*/v01` |
| D7 | Preserved research | `run_d7_motion_aware_gaussian.py` | `D7_REPORT.md` | `ret_d7_motion_aware_gaussian_fitting/v03/` |
