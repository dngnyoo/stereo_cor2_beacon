"""Deterministic unit tests for RET-D1-D differential motion evidence."""

from datetime import datetime, timezone
import numpy as np
import pytest

from experiments.ret_tracking.d1_score_volume_engine import backproject_polar_to_rd, get_trailing_window_indices
from experiments.ret_tracking.d1d_differential_engine import (
    compute_d1d_projections,
    compute_d1d_volumes_at_t,
    evaluate_hypothesis_trace,
)
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix


def make_vol(n_t=15, dt_min=30.0, rsun_px=8.5):
    t0 = datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc)
    ts_str = [
        datetime.fromtimestamp(t0.timestamp() + i * dt_min * 60.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n_t)
    ]
    ts_unix = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    r_px = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    vol_ev = np.zeros((n_t, 101, 360), dtype=np.float32)
    vol_val = np.ones((n_t, 101, 360), dtype=bool)
    return ts_str, ts_unix, r_px, vol_ev, vol_val, rsun_px


def test_stationary_self_comparison_is_exact_zero():
    _, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol()
    vol_ev[:, 20:30, 50] = 6.0  # Bright stationary feature
    v_grid = np.array([-200.0, 0.0, 300.0])
    win_idx, _ = get_trailing_window_indices(ts_unix, 12, 6.0)
    res = compute_d1d_volumes_at_t(vol_ev, vol_val, r_px, ts_unix, 12, win_idx, v_grid, rsun_px)
    # v = 0 is index 1
    np.testing.assert_allclose(res["d1_c"][50, :, 1], 0.0, atol=1e-4)
    np.testing.assert_allclose(res["d2_c"][50, :, 1], 0.0, atol=1e-4)
    np.testing.assert_allclose(res["d2_a"][50, :, 1], 0.0, atol=1e-4)


def test_current_frame_cancellation_and_single_frame_artifact():
    _, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol()
    # Single bright artifact ONLY at current frame 12 near inner FOV (r=25 px, idx 3)
    vol_ev[12, 3, 145] = 18.0
    v_grid = np.array([0.0, 400.0, 1980.0])
    # Single-frame window (start of segment) or where r_move exits FOV in earlier frames -> N_common = 1
    win_idx = np.array([12], dtype=np.int32)
    res = compute_d1d_volumes_at_t(vol_ev, vol_val, r_px, ts_unix, 12, win_idx, v_grid, rsun_px)
    # At current frame only, r_move == r_current -> delta = 0.0!
    assert abs(float(res["d2_c"][145, 3, 1])) < 1e-4
    assert abs(float(res["d2_c"][145, 3, 2])) < 1e-4
    assert int(res["d2_nc"][145, 3, 2]) == 1

    # Also test 6h window at r=25, v=1980 km/s: earlier frames are < 22 px (out of FOV), so N_common = 1 -> D2 = 0.0!
    win_6h, _ = get_trailing_window_indices(ts_unix, 12, 6.0)
    res_6h = compute_d1d_volumes_at_t(vol_ev, vol_val, r_px, ts_unix, 12, win_6h, v_grid, rsun_px)
    assert int(res_6h["d2_nc"][145, 3, 2]) == 1
    assert abs(float(res_6h["d2_c"][145, 3, 2])) < 1e-4


def test_matched_validity_and_negative_signed_preservation():
    _, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol()
    # Bright stationary streamer at r=50 (idx 28); moving trajectory passes through 0-evidence regions
    vol_ev[:, 28, 110] = 8.0
    vol_val[8, :, 110] = False  # Masked frame 8
    v_grid = np.array([0.0, 300.0])
    win_idx, _ = get_trailing_window_indices(ts_unix, 12, 6.0)
    res = compute_d1d_volumes_at_t(vol_ev, vol_val, r_px, ts_unix, 12, win_idx, v_grid, rsun_px)
    # Frame 8 excluded from common valid count
    assert int(res["d2_nc"][110, 28, 1]) < len(win_idx)
    # Signed difference must be strictly negative (moving sees 0, static sees 8)
    assert float(res["d2_c"][110, 28, 1]) < -5.0
    proj = compute_d1d_projections(res["d2_c"], res["d2_nc"], res["current_val"], v_grid, r_px)
    assert float(proj["p_d"][110, 28]) < -5.0


def test_trace_matches_volume_and_future_exclusion():
    _, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol()
    vol_ev[13:, :, 25] = 25.0  # Future frames
    v_px_s = float(kms_to_px_per_sec(150.0, rsun_px))
    for ti in range(5, 13):
        rc = 65.0 + v_px_s * (ts_unix[ti] - ts_unix[12])
        vol_ev[ti, :, 25] = 5.0 * np.exp(-0.5 * ((r_px - rc) / 2.0) ** 2)

    win_idx, _ = get_trailing_window_indices(ts_unix, 12, 6.0)
    assert np.all(win_idx <= 12)
    v_grid = np.array([0.0, 150.0])
    res = compute_d1d_volumes_at_t(vol_ev, vol_val, r_px, ts_unix, 12, win_idx, v_grid, rsun_px)
    tr = evaluate_hypothesis_trace(vol_ev, vol_val, r_px, ts_unix, 12, win_idx, 25, 65.0, 150.0, rsun_px)

    r_idx = int(np.argmin(np.abs(r_px - 65.0)))
    assert tr["n_common"] == int(res["d2_nc"][25, r_idx, 1])
    assert tr["d_c"] == pytest.approx(float(res["d2_c"][25, r_idx, 1]), abs=0.2)
