#!/usr/bin/env python3
"""Unit tests for RET-D1-E Best Static Hypothesis Competition Engine."""

from datetime import datetime, timezone
import numpy as np

from experiments.ret_tracking.d1e_best_static_engine import (
    compute_d1e_projections,
    compute_d1e_reference_single,
    compute_d1e_volumes_at_t,
)
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix


def _make_grid(n_t=10, dt_min=30.0, rsun_px=8.5):
    t0 = datetime(2024, 5, 10, 0, 0, 0, tzinfo=timezone.utc)
    ts_str = [
        datetime.fromtimestamp(t0.timestamp() + i * dt_min * 60.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n_t)
    ]
    ts_unix = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    r_px = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    return ts_unix, r_px, rsun_px


def test_stationary_field_inequality():
    """For any perfectly stationary field E_i(theta, r) = f(theta, r), D_E1, D_E2, D_E3 <= 0."""
    ts_unix, r_px, rsun_px = _make_grid(n_t=10)
    # Asymmetric multi-peak + gradient stationary profile
    prof = (
        6.0 * np.exp(-0.5 * ((r_px - 45.0) / 3.0) ** 2)
        + 4.0 * np.exp(-0.5 * ((r_px - 80.0) / 7.0) ** 2)
        + 0.03 * (r_px - 22.0)
    ).astype(np.float32)
    vol_ev = np.broadcast_to(prof[None, :, None], (10, 101, 4)).copy()
    vol_val = np.ones((10, 101, 4), dtype=bool)
    win = np.arange(0, 10, dtype=np.int32)
    v_grid = np.arange(0.0, 1001.0, 20.0)

    res = compute_d1e_volumes_at_t(vol_ev, vol_val, r_px, ts_unix, 9, win, v_grid, rsun_px)
    tol = 1e-4
    for key in ["e1", "e2", "e3"]:
        arr = res[key]
        finite = arr[np.isfinite(arr)]
        assert len(finite) > 0
        assert float(np.max(finite)) <= tol, f"{key} violated <= 0: max={np.max(finite)}"


def test_reference_equivalence():
    """Vectorized range-max engine must match naive single-hypothesis reference."""
    ts_unix, r_px, rsun_px = _make_grid(n_t=10)
    rng = np.random.default_rng(7)
    vol_ev = rng.uniform(0.0, 5.0, size=(10, 101, 3)).astype(np.float32)
    vol_val = np.ones((10, 101, 3), dtype=bool)
    vol_val[2, 10:25, 1] = False  # Add a missing-data hole
    vol_val[5, 60:70, 1] = False
    win = np.arange(0, 10, dtype=np.int32)
    v_grid = np.array([0.0, 120.0, 340.0, 600.0], dtype=np.float64)

    res = compute_d1e_volumes_at_t(vol_ev, vol_val, r_px, ts_unix, 9, win, v_grid, rsun_px)

    for r_idx in [5, 35, 70]:
        for v_idx, v_kms in enumerate(v_grid):
            ref = compute_d1e_reference_single(
                vol_ev, vol_val, r_px, ts_unix, 9, win, 1, float(r_px[r_idx]), float(v_kms), rsun_px
            )
            for key in ["e1", "e2", "e3"]:
                v_vec = float(res[key][1, r_idx, v_idx])
                v_ref = float(ref[key])
                if np.isnan(v_ref):
                    assert np.isnan(v_vec), f"Expected NaN for {key} at r={r_idx}, v={v_kms}"
                else:
                    assert abs(v_vec - v_ref) < 1e-4, f"Mismatch {key}: vec={v_vec} vs ref={v_ref}"


def test_matched_support_invalid_when_no_eligible_static():
    """If no static radius is valid across all I, D_E1/D_E2 must be NaN (never silently 0)."""
    ts_unix, r_px, rsun_px = _make_grid(n_t=5)
    vol_ev = np.ones((5, 101, 2), dtype=np.float32) * 3.0
    vol_val = np.zeros((5, 101, 2), dtype=bool)
    # Only the moving trajectory points at r=50..60 are valid; no single fixed rho is valid across all 5 frames
    for fi in range(5):
        vol_val[fi, 30 + fi * 5, 0] = True
    win = np.arange(0, 5, dtype=np.int32)
    v_grid = np.array([0.0, 200.0, 400.0])

    res = compute_d1e_volumes_at_t(vol_ev, vol_val, r_px, ts_unix, 4, win, v_grid, rsun_px)
    # At r_idx=50 (r=72 px), moving trajectory hits valid points or invalid; specifically where n_valid >= 2, no fixed rho is valid across >=2 frames
    for v_idx in [1, 2]:
        nv = res["n_valid"][0, :, v_idx]
        multi = nv >= 2
        if np.any(multi):
            assert np.all(np.isnan(res["e1"][0, multi, v_idx]))
            assert np.all(np.isnan(res["e2"][0, multi, v_idx]))


def test_e3_eliminates_current_frame_artifact_and_preserves_signed_projections():
    """Current-frame-only artifact yields NaN/<=0 in E3 and signed negative values are preserved."""
    ts_unix, r_px, rsun_px = _make_grid(n_t=6)
    vol_ev = np.zeros((6, 101, 2), dtype=np.float32)
    # Current frame artifact at t=5, r=30 px
    vol_ev[5, :, 0] = 15.0 * np.exp(-0.5 * ((r_px - 30.0) / 2.0) ** 2)
    # Stationary streamer at PA 1 so projections are negative
    vol_ev[:, :, 1] = 8.0 * np.exp(-0.5 * ((r_px - 60.0) / 3.0) ** 2)
    vol_val = np.ones((6, 101, 2), dtype=bool)
    win = np.arange(0, 6, dtype=np.int32)
    v_grid = np.array([0.0, 100.0, 300.0])

    res = compute_d1e_volumes_at_t(vol_ev, vol_val, r_px, ts_unix, 5, win, v_grid, rsun_px)
    e3_pa0 = res["e3"][0, :, 1:]
    assert np.nanmax(e3_pa0) <= 1e-5

    proj = compute_d1e_projections(
        res["e1"], res["n_valid"], res["current_val"], v_grid, r_px,
        s_static_vol=res["e1_s_static"], rho_opt_vol=res["e1_rho_opt"], d1d_vol=res["d1d"]
    )
    # At PA 1 (stationary), p_d should be <= 0 (signed preserved, not clipped to 0)
    assert float(np.nanmin(proj["p_d"][1])) < -0.5
    assert float(np.nanmin(proj["p_d_pos"][1])) >= 0.0
