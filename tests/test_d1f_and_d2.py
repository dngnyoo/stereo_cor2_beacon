#!/usr/bin/env python3
"""Unit tests for RET-D1-F temporal decay and RET-D2 localization, tracking, and kinematics."""

from datetime import datetime, timezone
import numpy as np

from experiments.ret_tracking.d1e_best_static_engine import compute_d1e_volumes_at_t
from experiments.ret_tracking.d1f_temporal_decay_engine import (
    compute_d1f_volumes_at_t,
    get_extended_history_indices,
)
from experiments.ret_tracking.d2_continuous_localization import (
    circular_pa_boundaries,
    circular_pa_stats,
    extract_cme_candidates_at_t,
)
from experiments.ret_tracking.d2_continuous_tracker import D2ContinuousTracker
from experiments.ret_tracking.d2_front_kinematics import compute_track_kinematics, pa_r_to_xy
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix


def _make_grid(n_t=10, dt_min=30.0, rsun_px=8.5):
    t0 = datetime(2024, 5, 10, 0, 0, 0, tzinfo=timezone.utc)
    ts_str = [
        datetime.fromtimestamp(t0.timestamp() + i * dt_min * 60.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n_t)
    ]
    ts_unix = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    r_px = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    return ts_str, ts_unix, r_px, rsun_px


def test_d1f_f0_matches_d1e2():
    """F0 (tau=None) in d1f_temporal_decay_engine must match D1-E2 identically."""
    _, ts_unix, r_px, rsun_px = _make_grid(n_t=8)
    rng = np.random.default_rng(11)
    ev = rng.uniform(0.0, 4.0, size=(8, 101, 4)).astype(np.float32)
    val = np.ones((8, 101, 4), dtype=bool)
    win = np.arange(0, 8, dtype=np.int32)
    v_grid = np.array([0.0, 150.0, 400.0])

    e2_res = compute_d1e_volumes_at_t(ev, val, r_px, ts_unix, 7, win, v_grid, rsun_px)
    f0_res = compute_d1f_volumes_at_t(ev, val, r_px, ts_unix, 7, win, v_grid, rsun_px, tau_hours=None)
    np.testing.assert_allclose(f0_res["d_neff"], e2_res["e2"], rtol=1e-5, atol=1e-5)


def test_d1f_stationary_and_artifact_invariants():
    """Under exponential decay (F1 & F2), stationary fields and 1-frame artifacts satisfy D_tau <= 0."""
    _, ts_unix, r_px, rsun_px = _make_grid(n_t=10)
    ev = np.zeros((10, 101, 3), dtype=np.float32)
    # PA 0: stationary multi-peak
    ev[:, :, 0] = (7.0 * np.exp(-0.5 * ((r_px - 50.0) / 3.0) ** 2) + 0.04 * r_px)[None, :]
    # PA 1: current-frame-only artifact
    ev[9, :, 1] = 15.0 * np.exp(-0.5 * ((r_px - 40.0) / 2.5) ** 2)
    # PA 2: historical-frame-only artifact
    ev[4, :, 2] = 15.0 * np.exp(-0.5 * ((r_px - 60.0) / 2.5) ** 2)
    val = np.ones((10, 101, 3), dtype=bool)
    win_f1 = np.arange(2, 10, dtype=np.int32)
    win_f2, _ = get_extended_history_indices(ts_unix, 9)
    v_grid = np.arange(0.0, 1001.0, 50.0)

    for tau in [1.5, 3.0, 6.0, 12.0]:
        for win in [win_f1, win_f2]:
            res = compute_d1f_volumes_at_t(ev, val, r_px, ts_unix, 9, win, v_grid, rsun_px, tau_hours=tau)
            for key in ["d_neff", "d_wsum"]:
                arr = res[key]
                assert float(np.nanmax(arr)) <= 1e-4, f"{key} violated <= 0 for tau={tau}"


def test_pa_cardinal_directions_and_circular_wraparound():
    """Verify north-up, east-left PA-to-XY convention and 0/360 circular CPA/boundaries."""
    sx, sy = 128.0, 128.0
    x0, y0 = pa_r_to_xy(0.0, 20.0, sx, sy)
    x90, y90 = pa_r_to_xy(90.0, 20.0, sx, sy)
    x180, y180 = pa_r_to_xy(180.0, 20.0, sx, sy)
    x270, y270 = pa_r_to_xy(270.0, 20.0, sx, sy)
    assert abs(x0 - 128.0) < 1e-6 and abs(y0 - 148.0) < 1e-6
    assert abs(x90 - 108.0) < 1e-6 and abs(y90 - 128.0) < 1e-6
    assert abs(x180 - 128.0) < 1e-6 and abs(y180 - 108.0) < 1e-6
    assert abs(x270 - 148.0) < 1e-6 and abs(y270 - 128.0) < 1e-6

    # Circular distribution straddling 350..10 deg -> CPA ~ 0 deg
    w = np.zeros(360, dtype=np.float64)
    for p in list(range(345, 360)) + list(range(0, 16)):
        w[p] = 1.0
    cpa, r_len = circular_pa_stats(np.arange(360, dtype=np.float64), w)
    assert cpa < 2.0 or cpa > 358.0
    assert r_len > 0.9
    ps, pe, width = circular_pa_boundaries(w, cpa)
    assert 20.0 < width < 32.0


def test_d2_localization_tracking_and_kinematics():
    """Broad CME stays 1 track across frames; predicted frames do not yield v_front."""
    ts_str, ts_unix, r_px, rsun_px = _make_grid(n_t=10)
    ev = np.zeros((10, 101, 360), dtype=np.float32)
    val = np.ones((10, 101, 360), dtype=bool)
    v_px_s = float(kms_to_px_per_sec(360.0, rsun_px))
    for ti in range(10):
        rc = 45.0 + v_px_s * (ts_unix[ti] - ts_unix[3])
        prof = 6.0 * np.exp(-0.5 * ((r_px - rc) / 3.0) ** 2)
        for p in range(85, 125):  # 40-deg broad CME
            ev[ti, :, p] = prof

    v_grid = np.arange(0.0, 1001.0, 20.0)
    tracker = D2ContinuousTracker(rsun_px=rsun_px)
    for ti in range(4, 9):
        win = np.arange(0, ti + 1, dtype=np.int32)
        vols = compute_d1e_volumes_at_t(ev, val, r_px, ts_unix, ti, win, v_grid, rsun_px)
        cands, _ = extract_cme_candidates_at_t(
            vols["e2"], vols["n_valid"], vols["current_ev"], vols["current_val"],
            v_grid, r_px, ti, ts_str[ti],
        )
        assert len(cands) == 1, f"Expected 1 broad CME candidate, got {len(cands)}"
        tracker.step(ti, ti + 1, ts_str[ti], float(ts_unix[ti]), cands, vols["current_ev"], vols["current_val"], r_px)

    # Step 1 frame with empty candidates -> PREDICTED, then check kinematics
    tracker.step(9, 10, ts_str[9], float(ts_unix[9]), [], ev[9].T, val[9].T, r_px)
    summaries = tracker.summarize_tracks()
    assert len(summaries) == 1
    assert summaries[0]["n_obs"] == 5
    assert summaries[0]["n_pred_only"] == 1

    trk = tracker.all_tracks[summaries[0]["track_id"]]
    kin = compute_track_kinematics(
        [r.ts_unix for r in trk.history],
        [r.r_front_rep_px for r in trk.history],
        [r.is_observed for r in trk.history],
        rsun_px,
    )
    assert np.isnan(kin["v_front_kms_series"][-1])
    assert abs(summaries[0]["mean_v_score_kms"] - 360.0) <= 20.0
    assert 300.0 <= kin["v_fit_kms"] <= 500.0
