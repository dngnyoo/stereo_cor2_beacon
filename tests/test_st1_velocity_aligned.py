"""Deterministic unit and synthetic verification tests for RET-ST1."""

import numpy as np
import pytest

from experiments.ret_tracking.st1_velocity_aligned_engine import (
    R_SUN_KM,
    compute_velocity_aligned_map,
    compute_velocity_rref_score_maps,
    evaluate_single_trajectory,
    extract_local_temporal_support,
    extract_parameter_space_peaks,
    kms_to_px_per_sec,
    px_per_sec_to_kms,
    split_contiguous_segments,
)


def make_synthetic_map(
    n_t: int = 25,
    dt_min: float = 30.0,
    r_min: float = 22.0,
    r_max: float = 122.5,
    n_r: int = 101,
    rsun_px: float = 8.5,
):
    timestamps_unix = np.arange(n_t, dtype=np.float64) * (dt_min * 60.0)
    r_bins_px = np.linspace(r_min, r_max, n_r, dtype=np.float32)
    h_map = np.zeros((n_t, n_r), dtype=np.float32)
    val_map = np.ones((n_t, n_r), dtype=bool)
    return timestamps_unix, r_bins_px, h_map, val_map, rsun_px


def add_gaussian_ridge(
    h_map: np.ndarray,
    timestamps_unix: np.ndarray,
    r_bins_px: np.ndarray,
    t_ref_unix: float,
    r_ref_px: float,
    v_kms: float,
    rsun_px: float,
    amplitude: float = 5.0,
    sigma_r: float = 2.0,
    t_start_unix: float = -1e12,
    t_end_unix: float = 1e12,
    accel_kms_per_hr: float = 0.0,
):
    v0_px_s = kms_to_px_per_sec(v_kms, rsun_px)
    a_px_s2 = kms_to_px_per_sec(accel_kms_per_hr, rsun_px) / 3600.0
    for i, t in enumerate(timestamps_unix):
        if t < t_start_unix or t > t_end_unix:
            continue
        dt = t - t_ref_unix
        r_center = r_ref_px + v0_px_s * dt + 0.5 * a_px_s2 * (dt ** 2)
        h_map[i] += amplitude * np.exp(-0.5 * ((r_bins_px - r_center) / sigma_r) ** 2)


def test_velocity_unit_conversion_roundtrip():
    rsun_px = 8.525
    v_in = np.array([-300.0, 0.0, 148.0, 500.0, 2000.0])
    v_px_s = kms_to_px_per_sec(v_in, rsun_px)
    v_out = px_per_sec_to_kms(v_px_s, rsun_px)
    np.testing.assert_allclose(v_out, v_in, atol=1e-10)
    # Check 148 km/s -> ~6.53 px/hr
    v_px_hr = kms_to_px_per_sec(148.0, rsun_px) * 3600.0
    assert abs(v_px_hr - 6.529) < 0.01


def test_vectorized_matches_scalar_interpolation():
    ts, r_bins, h_map, val_map, rsun_px = make_synthetic_map(n_t=21)
    t_ref = ts[10]
    add_gaussian_ridge(h_map, ts, r_bins, t_ref, 60.0, 350.0, rsun_px, amplitude=6.0)
    # Mask out a couple of frames/regions
    val_map[5, :] = False
    val_map[12, 40:50] = False

    v_grid = np.array([-200.0, 0.0, 350.0, 800.0])
    r_grid = np.array([30.0, 60.0, 100.0])
    win_idx = np.arange(len(ts))

    maps = compute_velocity_rref_score_maps(
        h_map, val_map, r_bins, ts, win_idx, t_ref, v_grid, r_grid, rsun_px
    )

    for vi, v in enumerate(v_grid):
        for ri, r_ref in enumerate(r_grid):
            res = evaluate_single_trajectory(
                h_map, val_map, r_bins, ts, win_idx, t_ref, r_ref, v, rsun_px
            )
            assert maps["n_valid"][vi, ri] == res.n_valid
            assert maps["score_a"][vi, ri] == pytest.approx(res.score_a, abs=1e-4)
            assert maps["score_b"][vi, ri] == pytest.approx(res.score_b, abs=1e-4)
            assert maps["score_c"][vi, ri] == pytest.approx(res.score_c, abs=1e-4)


def test_out_of_fov_excluded_from_n_valid():
    ts, r_bins, h_map, val_map, rsun_px = make_synthetic_map(n_t=15)
    t_ref = ts[7]
    # Fast ridge that leaves FOV before end of window
    add_gaussian_ridge(h_map, ts, r_bins, t_ref, 95.0, 1200.0, rsun_px, amplitude=4.0)
    res = evaluate_single_trajectory(
        h_map, val_map, r_bins, ts, np.arange(15), t_ref, 95.0, 1200.0, rsun_px
    )
    assert res.fov_censored_outer is True
    assert res.n_valid < 15
    assert res.score_b == pytest.approx(res.score_a / res.n_valid, rel=1e-5)


def test_cadence_gap_splitting():
    ts = np.array([0, 30, 60, 240, 270, 300], dtype=np.float64) * 60.0
    segs = split_contiguous_segments(ts, max_gap_min=75.0)
    assert segs == [(0, 3), (3, 6)]


def test_velocity_aligned_map_flattens_ridge():
    ts, r_bins, h_map, val_map, rsun_px = make_synthetic_map(n_t=21)
    t_ref = ts[10]
    add_gaussian_ridge(h_map, ts, r_bins, t_ref, 65.0, 400.0, rsun_px, amplitude=5.0)
    aligned_ev, aligned_val = compute_velocity_aligned_map(
        h_map, val_map, r_bins, ts, t_ref, 400.0, rsun_px
    )
    # Peak radius at each valid time should stay near r_ref = 65.0 px
    for i in range(5, 16):
        row = np.nan_to_num(aligned_ev[i], nan=0.0)
        r_pk = r_bins[np.argmax(row)]
        assert abs(r_pk - 65.0) <= 1.5


def test_recovers_outward_stationary_inward_and_dual_ridges():
    ts, r_bins, h_map, val_map, rsun_px = make_synthetic_map(n_t=25)
    t_ref = ts[12]
    # Simultaneous: outward 350 km/s at r_ref=60, stationary at r_ref=35
    add_gaussian_ridge(h_map, ts, r_bins, t_ref, 60.0, 350.0, rsun_px, amplitude=5.0)
    add_gaussian_ridge(h_map, ts, r_bins, t_ref, 35.0, 0.0, rsun_px, amplitude=4.0)
    # Inward -250 km/s at r_ref=95
    add_gaussian_ridge(h_map, ts, r_bins, t_ref, 95.0, -250.0, rsun_px, amplitude=4.5)

    v_grid = np.arange(-500.0, 2001.0, 25.0)
    r_grid = r_bins.copy()
    maps = compute_velocity_rref_score_maps(
        h_map, val_map, r_bins, ts, np.arange(25), t_ref, v_grid, r_grid, rsun_px
    )
    _, peaks = extract_parameter_space_peaks(
        maps["score_c"], maps["n_valid"], v_grid, r_grid,
        min_n_valid=5, nms_v_sep_kms=100.0, nms_r_sep_px=12.0, top_k=6
    )
    # Verify all three distinct trajectories appear in top peaks
    assert any(abs(p["v_kms"] - 350.0) <= 30.0 and abs(p["r_ref_px"] - 60.0) <= 3.0 for p in peaks)
    assert any(abs(p["v_kms"] - 0.0) <= 30.0 and abs(p["r_ref_px"] - 35.0) <= 3.0 for p in peaks)
    assert any(abs(p["v_kms"] + 250.0) <= 30.0 and abs(p["r_ref_px"] - 95.0) <= 3.0 for p in peaks)


def test_nonzero_window_roundtrip_peak_to_reconstruction():
    """Deterministic round-trip test with nonzero window start, nonzero r_ref, and known velocity."""
    ts, r_bins, h_map, val_map, rsun_px = make_synthetic_map(n_t=40, dt_min=30.0, rsun_px=8.525)
    win_indices = np.arange(15, 28, dtype=np.int32)  # Nonzero window start index = 15
    t_ref_idx = 21
    t_ref = float(ts[t_ref_idx])
    true_r_ref = 52.5
    true_v = 280.0

    # Place ridge only in the nonzero window
    add_gaussian_ridge(
        h_map, ts, r_bins, t_ref, true_r_ref, true_v, rsun_px,
        amplitude=6.0, sigma_r=2.0, t_start_unix=ts[15], t_end_unix=ts[27]
    )

    v_grid = np.arange(-200.0, 801.0, 10.0)
    maps = compute_velocity_rref_score_maps(
        h_map, val_map, r_bins, ts, win_indices, t_ref, v_grid, r_bins, rsun_px
    )
    _, peaks = extract_parameter_space_peaks(
        maps["score_c"], maps["n_valid"], v_grid, r_bins,
        min_n_valid=5, nms_v_sep_kms=60.0, nms_r_sep_px=8.0, top_k=3
    )
    assert len(peaks) >= 1
    top = peaks[0]
    assert abs(top["v_kms"] - true_v) <= 10.0
    assert abs(top["r_ref_px"] - true_r_ref) <= 1.5

    # Reconstruct using global window indices (win_indices) and verify exact score match
    traj = evaluate_single_trajectory(
        h_map, val_map, r_bins, ts[win_indices], win_indices,
        t_ref, top["r_ref_px"], top["v_kms"], rsun_px
    )
    assert traj.n_valid == top["n_valid"]
    vi, ri = top["v_idx"], top["r_idx"]
    assert traj.score_a == pytest.approx(float(maps["score_a"][vi, ri]), abs=1e-4)
    assert traj.score_b == pytest.approx(float(maps["score_b"][vi, ri]), abs=1e-4)
    assert traj.score_c == pytest.approx(float(maps["score_c"][vi, ri]), abs=1e-4)

    # Independent trajectory reconstruction r(t) = r_ref + v * (t - t_ref)
    v_px_s = kms_to_px_per_sec(top["v_kms"], rsun_px)
    r_reconstructed = top["r_ref_px"] + v_px_s * (ts[win_indices] - t_ref)
    np.testing.assert_allclose(traj.r_traj_px, r_reconstructed, atol=1e-4)
    ev_reconstructed = np.array([
        float(np.interp(r_reconstructed[k], r_bins, h_map[fi]))
        if (r_bins[0] <= r_reconstructed[k] <= r_bins[-1]) else np.nan
        for k, fi in enumerate(win_indices)
    ], dtype=np.float32)
    np.testing.assert_allclose(traj.ev_samples, ev_reconstructed, atol=1e-5, equal_nan=True)

