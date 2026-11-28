"""Deterministic unit tests for RET-D1 continuous score volumes & projections."""

from datetime import datetime, timezone
import numpy as np
import pytest

from experiments.ret_tracking.d1_score_volume_engine import (
    backproject_polar_to_rd,
    compute_d1_projections,
    compute_d1_score_volume_at_t,
    get_trailing_window_indices,
)
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix


def make_vol(n_t=20, n_r=101, n_pa=360, dt_min=30.0, rsun_px=8.5):
    t0 = datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc)
    ts_str = [
        datetime.fromtimestamp(t0.timestamp() + i * dt_min * 60.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n_t)
    ]
    ts_unix = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    r_px = np.linspace(22.0, 122.5, n_r, dtype=np.float32)
    vol_ev = np.zeros((n_t, n_r, n_pa), dtype=np.float32)
    vol_val = np.ones((n_t, n_r, n_pa), dtype=bool)
    return ts_str, ts_unix, r_px, vol_ev, vol_val, rsun_px


def test_score_volume_dimensions_and_axis_ordering():
    _, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol(n_t=15)
    v_grid = np.arange(-200.0, 801.0, 50.0)
    win_idx, seg_id = get_trailing_window_indices(ts_unix, t_idx=12, win_hours=6.0)
    res = compute_d1_score_volume_at_t(vol_ev, vol_val, r_px, ts_unix, 12, win_idx, v_grid, rsun_px)
    assert res["score_c"].shape == (360, 101, len(v_grid))
    assert res["n_valid"].shape == (360, 101, len(v_grid))
    assert res["current_ev"].shape == (360, 101)
    assert res["current_val"].shape == (360, 101)


def test_future_observation_exclusion_in_trailing_window():
    _, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol(n_t=25)
    # Put bright fake signal ONLY in future frames (> 12)
    vol_ev[13:, :, 45] = 20.0
    win_idx, _ = get_trailing_window_indices(ts_unix, t_idx=12, win_hours=6.0)
    assert np.all(win_idx <= 12)
    v_grid = np.arange(-200.0, 801.0, 50.0)
    res = compute_d1_score_volume_at_t(vol_ev, vol_val, r_px, ts_unix, 12, win_idx, v_grid, rsun_px)
    assert float(res["score_c"][45].max()) == 0.0


def test_reference_timestamp_consistency_for_identical_observations():
    _, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol(n_t=20)
    v_kms = 350.0
    v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))
    r_at_10 = 60.0
    for ti in range(5, 16):
        rc = r_at_10 + v_px_s * (ts_unix[ti] - ts_unix[10])
        vol_ev[ti, :, 90] = 5.0 * np.exp(-0.5 * ((r_px - rc) / 2.0) ** 2)

    r_at_15 = r_at_10 + v_px_s * (ts_unix[15] - ts_unix[10])
    v_grid = np.array([350.0])
    win_idx = np.arange(5, 16, dtype=np.int32)
    # Evaluate with t_idx = 15 (trailing) vs t_idx = 10 over identical win_idx
    res_15 = compute_d1_score_volume_at_t(vol_ev, vol_val, r_px, ts_unix, 15, win_idx, v_grid, rsun_px)
    res_10 = compute_d1_score_volume_at_t(vol_ev, vol_val, r_px, ts_unix, 10, win_idx, v_grid, rsun_px)
    s_at_15 = float(np.interp(r_at_15, r_px, res_15["score_c"][90, :, 0]))
    s_at_10 = float(np.interp(r_at_10, r_px, res_10["score_c"][90, :, 0]))
    assert s_at_15 == pytest.approx(s_at_10, rel=0.02)


def test_zero_evidence_vs_invalid_observation_handling():
    _, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol(n_t=10)
    # Frame 5 has valid=False at PA 10, while Frame 4 has valid=True and ev=0.0
    vol_val[5, :, 10] = False
    vol_ev[0:10, :, 20] = 0.0
    win_idx = np.arange(0, 10, dtype=np.int32)
    v_grid = np.array([0.0])
    res = compute_d1_score_volume_at_t(vol_ev, vol_val, r_px, ts_unix, 9, win_idx, v_grid, rsun_px)
    assert int(res["n_valid"][10, 40, 0]) == 9   # Frame 5 excluded!
    assert int(res["n_valid"][20, 40, 0]) == 10  # Zero-evidence valid frame included!
    assert float(res["score_b"][20, 40, 0]) == 0.0


def test_projection_correctness_and_argmax_consistency():
    _, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol(n_t=15)
    v_px_s = float(kms_to_px_per_sec(400.0, rsun_px))
    for ti in range(4, 15):
        rc = 80.0 + v_px_s * (ts_unix[ti] - ts_unix[14])
        vol_ev[ti, :, 120] = 6.0 * np.exp(-0.5 * ((r_px - rc) / 2.0) ** 2)

    v_grid = np.arange(-200.0, 801.0, 20.0)
    win_idx = np.arange(4, 15, dtype=np.int32)
    res = compute_d1_score_volume_at_t(vol_ev, vol_val, r_px, ts_unix, 14, win_idx, v_grid, rsun_px)
    proj = compute_d1_projections(res["score_c"], res["n_valid"], res["current_val"], v_grid, r_px)

    assert proj["p_r"].shape == (360, 101)
    assert proj["p_v"].shape == (360, len(v_grid))
    assert proj["p_vr"].shape == (len(v_grid), 101)
    assert proj["a_t"].shape == (360,)

    # Verify argmax consistency at PA 120
    assert abs(float(proj["a_t_r_px"][120]) - 80.0) <= 1.5
    assert abs(float(proj["a_t_v_kms"][120]) - 400.0) <= 20.0
    v_i = int(np.argmin(np.abs(v_grid - float(proj["a_t_v_kms"][120]))))
    r_i = int(np.argmin(np.abs(r_px - float(proj["a_t_r_px"][120]))))
    assert float(proj["a_t"][120]) == pytest.approx(float(res["score_c"][120, r_i, v_i]), abs=1e-4)


def test_circular_pa_and_cartesian_backprojection():
    r_px = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    p_r = np.zeros((360, 101), dtype=np.float32)
    # Put bright concentration at PA 359/0 (North, +y) at r = 50 px
    p_r[359, 28] = 10.0
    p_r[0, 28] = 10.0
    # And at PA 90 (East, -x) at r = 60 px
    p_r[90, 38] = 12.0

    sx, sy = 126.6, 127.5
    cart = backproject_polar_to_rd(p_r, r_px, sx, sy)
    # PA 0 at r=50 -> (x=126.6, y=177.5)
    assert cart[177, 127] > 3.0
    # PA 90 at r=60 -> (x=66.6, y=127.5)
    assert cart[127, 67] > 2.0
    # Center occulter (r < 22) must be NaN
    assert np.isnan(cart[127, 127])
