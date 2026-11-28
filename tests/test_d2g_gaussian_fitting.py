#!/usr/bin/env python3
"""Unit tests for RET-D2-G Adaptive Gaussian Fitting & Loss Metrics (Section 22)."""

import numpy as np

from experiments.ret_tracking.d2g_adaptive_gaussian_engine import (
    cholesky_to_cov_stats,
    evaluate_axis_aligned_gaussian,
    evaluate_full_cov_gaussian,
    fit_joint_two_gaussians,
    fit_single_adaptive_gaussian,
)
from experiments.ret_tracking.d2g_gaussian_loss_metrics import (
    build_common_domain_mask,
    compute_loss_a_independent,
    compute_reconstruction_losses,
)


def _grid():
    r_px = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    pa_g = np.arange(360, dtype=np.float64)[:, None]
    r_g = r_px[None, :].astype(np.float64)
    val = np.ones((360, 101), dtype=bool)
    return r_px, pa_g, r_g, val


def test_exact_single_gaussian_recovery_and_multi_init():
    r_px, pa_g, r_g, val = _grid()
    obs = evaluate_axis_aligned_gaussian(pa_g, r_g, 8.5, 110.0, 55.0, 14.0, 6.5).astype(np.float32)
    omega = build_common_domain_mask([110.0], [55.0], r_px, val)
    fit = fit_single_adaptive_gaussian(
        obs, omega, r_px, 113.0, 58.0, center_mode="C1",
        extra_inits=[(107.0, 52.0), (110.0, 55.0)],
    )
    assert fit["success"]
    assert abs(fit["amp"] - 8.5) < 1e-2
    assert abs(fit["mu_pa"] - 110.0) < 1e-2
    assert abs(fit["mu_r"] - 55.0) < 1e-2
    assert abs(fit["sigma_pa"] - 14.0) < 1e-2
    assert abs(fit["sigma_r"] - 6.5) < 1e-2


def test_circular_pa_wraparound_fitting():
    r_px, pa_g, r_g, val = _grid()
    obs = evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 358.0, 60.0, 18.0, 5.0).astype(np.float32)
    omega = build_common_domain_mask([355.0, 3.0], [60.0, 60.0], r_px, val)
    fit = fit_single_adaptive_gaussian(obs, omega, r_px, 2.0, 60.0, center_mode="C1")
    loss = compute_reconstruction_losses(obs, fit["grid"], omega)
    assert loss["l_norm"] < 1e-4


def test_full_covariance_positive_definite_and_tilt():
    r_px, pa_g, r_g, val = _grid()
    obs = evaluate_full_cov_gaussian(pa_g, r_g, 6.0, 100.0, 65.0, 15.0, 4.0, 5.0).astype(np.float32)
    omega = build_common_domain_mask([100.0], [65.0], r_px, val)
    fit = fit_single_adaptive_gaussian(obs, omega, r_px, 100.0, 65.0, center_mode="C0", cov_type="full")
    st = cholesky_to_cov_stats(15.0, 4.0, 5.0)
    assert abs(fit["tilt_deg"] - st["tilt_deg"]) < 1.0
    assert compute_reconstruction_losses(obs, fit["grid"], omega)["l_norm"] < 1e-4


def test_invalid_pixel_exclusion_and_valid_zero_inclusion():
    r_px, pa_g, r_g, val = _grid()
    obs = evaluate_axis_aligned_gaussian(pa_g, r_g, 6.0, 100.0, 60.0, 10.0, 5.0).astype(np.float32)
    # Place huge garbage in invalid pixel & ensure valid zero pixels are included
    obs[100, 60] = 999.0
    val[100, 60] = False
    omega = build_common_domain_mask([100.0], [60.0], r_px, val, margin_pa_deg=20.0, margin_r_px=15.0)
    assert not omega[100, 60]
    assert omega[85, 45]  # valid zero-evidence cell included
    fit = fit_single_adaptive_gaussian(obs, omega, r_px, 100.0, 60.0, center_mode="C0")
    assert fit["amp"] < 10.0  # Garbage invalid pixel did not corrupt fit


def test_loss_decomposition_normalized_and_common_domain():
    r_px, pa_g, r_g, val = _grid()
    obs = np.zeros((360, 101), dtype=np.float32)
    obs[100:110, 40:50] = 4.0
    pred = np.zeros((360, 101), dtype=np.float32)
    pred[100:110, 40:50] = 2.0  # under by 2 (100*4 = 400)
    pred[120:125, 40:50] = 3.0  # over by 3 (50*9 = 450)
    omega = np.zeros((360, 101), dtype=bool)
    omega[95:130, 35:55] = True
    res = compute_reconstruction_losses(obs, pred, omega)
    assert abs(res["l_under"] - 400.0) < 1e-3
    assert abs(res["l_over"] - 450.0) < 1e-3
    assert abs(res["l_total"] - 850.0) < 1e-3
    assert abs(res["l_norm"] - (850.0 / 1600.0)) < 1e-5
    # Zero-energy region handling
    zero_obs = np.zeros((360, 101), dtype=np.float32)
    zres = compute_reconstruction_losses(zero_obs, zero_obs, omega)
    assert zres["l_norm"] == 0.0


def test_fixed_vs_unrestricted_degeneracy_and_additive_and_max_envelope():
    r_px, pa_g, r_g, val = _grid()
    # Two well-separated peaks (PA 80 and PA 140)
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 80.0, 60.0, 6.0, 4.0)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 5.0, 140.0, 60.0, 6.0, 4.0)
    ).astype(np.float32)
    omega = build_common_domain_mask([80.0, 140.0], [60.0, 60.0], r_px, val)

    # C0 stays at 80 and 140
    f0_a = fit_single_adaptive_gaussian(obs, omega, r_px, 80.0, 60.0, center_mode="C0")
    f0_b = fit_single_adaptive_gaussian(obs, omega, r_px, 140.0, 60.0, center_mode="C0")
    assert abs(f0_a["mu_pa"] - 80.0) < 1e-4 and abs(f0_b["mu_pa"] - 140.0) < 1e-4

    # C2 unrestricted with multi-start: both converge to stronger peak (80 deg) -> degeneracy!
    f2_a = fit_single_adaptive_gaussian(obs, omega, r_px, 80.0, 60.0, center_mode="C2", extra_inits=[(140.0, 60.0)])
    f2_b = fit_single_adaptive_gaussian(obs, omega, r_px, 140.0, 60.0, center_mode="C2", extra_inits=[(80.0, 60.0)])
    assert abs(f2_b["mu_pa"] - 80.0) < 2.0

    # Joint additive vs combined single Gaussian
    j_add = fit_joint_two_gaussians(obs, omega, r_px, 80.0, 60.0, 140.0, 60.0, combine_mode="add", center_mode="C1")
    merged = fit_single_adaptive_gaussian(obs, omega, r_px, 110.0, 60.0, center_mode="C2")
    l_add = compute_reconstruction_losses(obs, j_add["grid"], omega)["l_total"]
    la = compute_loss_a_independent(obs, [f0_a["grid"], f0_b["grid"]], merged["grid"], omega)
    assert l_add < 1.0 and l_add < la["l_merged"]

    # Max-envelope duplication degeneracy on a single Gaussian
    single = evaluate_axis_aligned_gaussian(pa_g, r_g, 8.0, 110.0, 60.0, 10.0, 5.0).astype(np.float32)
    om_s = build_common_domain_mask([110.0], [60.0], r_px, val)
    j_max = fit_joint_two_gaussians(single, om_s, r_px, 106.0, 60.0, 114.0, 60.0, combine_mode="max", center_mode="C2")
    assert compute_reconstruction_losses(single, j_max["grid"], om_s)["l_norm"] < 1e-3
