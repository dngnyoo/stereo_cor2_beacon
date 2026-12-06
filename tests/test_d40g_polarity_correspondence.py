"""Unit and physical mechanism tests for RET-D40-G polarity, correspondence, and J0-J2 verification."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking import render_raw_evidence_projections as raw
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d22_online_evidence import PolarGridGeometry
from experiments.ret_tracking.d40b_pipeline import RESULTS_DIR, load_inputs
from experiments.ret_tracking.d40g_polarity import (
    PRIMARY_MODES,
    compute_correspondence_sequence,
    compute_d40g_at_t,
    compute_joint_diagnostics_at_t,
    preprocess_symmetric_polarities,
    sample_utclag_correspondence_trajectory,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

D40E_OUT = RESULTS_DIR / "ret_d40e_signal_participation_onset/v01"


def test_real_pair038_preprocessing_sign_symmetry_and_g0_parity() -> None:
    """Verify exact D22 preprocessing parity, sign-flip symmetry, P+N==|z|, and G0==E0 on Pair 038."""
    inp = load_inputs("20101212")
    det = load_live_tracking_input(raw.ROOT / raw.DETECTION["20101212"])
    grid = PolarGridGeometry(det.geometry.sx, det.geometry.sy)
    i38 = int(np.flatnonzero(inp["pair"] == 38)[0])
    fr = det.frame_cache[i38]

    sym_pos = preprocess_symmetric_polarities(fr["rd"], fr["val"], grid)
    sym_neg = preprocess_symmetric_polarities(-fr["rd"], fr["val"], grid)

    np.testing.assert_array_equal(sym_pos["polar_valid"], inp["polar_valid"][i38])
    np.testing.assert_array_equal(sym_pos["polar"], inp["polar"][:, i38])
    np.testing.assert_array_equal(sym_neg["polar"][0], sym_pos["polar"][1])
    np.testing.assert_array_equal(sym_neg["polar"][1], sym_pos["polar"][0])
    np.testing.assert_array_equal(sym_neg["polar"][2], sym_pos["polar"][2])
    vm = sym_pos["polar_valid"]
    np.testing.assert_allclose(sym_pos["polar"][0][vm] + sym_pos["polar"][1][vm], sym_pos["polar"][2][vm], atol=1e-5, rtol=1e-6)

    # G0 == E0 bit-exact on Pair 038, and G0(-z) == G1(+z) bit-exact on full polar window
    p_pos, p_neg, p_abs, p_val = inp["polar"][0], inp["polar"][1], inp["polar"][2], inp["polar_valid"]
    rad, ts = inp["radius_px"], inp["ts"]
    rsun = float(inp["rsun"])
    chain_ok = np.ones(len(ts), dtype=bool)
    chain_ok[0] = False
    c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)

    g_res = compute_d40g_at_t(p_pos, p_neg, p_abs, p_val, c_fld, c_val, rad, ts, i38, win38, VELOCITY, rsun, False, keep_volumes=True)
    with np.load(D40E_OUT / "20101212/E0/evidence.npz") as e0:
        ok = g_res["G0"]["valid"]
        assert float(np.nanmax(np.abs(g_res["G0"]["evidence"][ok] - e0["evidence"][i38][ok]))) == 0.0
        assert np.array_equal(g_res["G0"]["vel_idx"][ok], e0["vel_idx"][i38][ok])

    # Sign inversion on polar inputs swaps G0<->G1 and G3<->G4 identically
    g_swapped = compute_d40g_at_t(p_neg, p_pos, p_abs, p_val, c_fld, c_val, rad, ts, i38, win38, VELOCITY, rsun, False)
    for k in ("valid", "evidence", "signed", "velocity", "outward", "static"):
        np.testing.assert_array_equal(g_res["G1"][k], g_swapped["G0"][k])
        np.testing.assert_array_equal(g_res["G0"][k], g_swapped["G1"][k])
        np.testing.assert_array_equal(g_res["G4"][k], g_swapped["G3"][k])


def test_correspondence_broken_chain_missing_negative_and_no_future_leakage() -> None:
    """Verify broken RD chains produce NaN/False (never 0), missing inner negative is unpenalized fallback, and causality is strict."""
    rad = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    ts = np.arange(6, dtype=np.float64) * 1800.0
    p_pos = np.zeros((6, 101, 6), dtype=np.float32)
    p_neg = np.zeros((6, 101, 6), dtype=np.float32)
    p_val = np.ones((6, 101, 6), dtype=bool)
    vp = float(kms_to_px_per_sec(500.0, 8.163))  # ~10.55 px per 1800s frame

    # PA=1: Translating bright CME starting at r0=24 -> at t=1 r_lag is < 22 (inner occulter missing), later t>=2 valid
    # At PA=2: broken chain at t=4
    for ti in range(6):
        r_p = 24.0 + vp * float(ti * 1800.0)
        p_pos[ti, :, 1] = (10.0 * np.exp(-0.5 * ((rad - r_p) / 2.2) ** 2)).astype(np.float32)
        if ti >= 1:
            r_n = 24.0 + vp * float((ti - 1) * 1800.0)
            p_neg[ti, :, 1] = (9.5 * np.exp(-0.5 * ((rad - r_n) / 2.2) ** 2)).astype(np.float32)
    p_pos[:, :, 2] = p_pos[:, :, 1]
    p_neg[:, :, 2] = p_neg[:, :, 1]
    p_abs = p_pos + p_neg

    chain_ok = np.array([False, True, True, True, False, True], dtype=bool)
    c_fld, c_val, inter, _, iou = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)

    # Frame 0 and broken chain Frame 4 MUST be marked invalid / NaN (never zero!)
    assert not bool(c_val[0].any()) and np.all(np.isnan(c_fld[0]))
    assert not bool(c_val[4].any()) and np.all(np.isnan(c_fld[4]))
    assert inter[4] == 0.0 and np.isnan(iou[4])
    assert iou[2] > 0.8 and iou[3] > 0.8

    # Evaluate Frame 3 (PA=1 moving CME at r ~ 55.6 px, N trail at ~45.1 px)
    win3, _ = get_trailing_window_indices(ts, 3, 6.0)
    g3 = compute_d40g_at_t(p_pos, p_neg, p_abs, p_val, c_fld, c_val, rad, ts, 3, win3, VELOCITY, 8.163, False, keep_volumes=True)
    j3 = compute_joint_diagnostics_at_t(g3, rad, VELOCITY, 8.163, 1800.0, bool(chain_ok[3]))

    r_end_idx = int(np.argmin(np.abs(rad - (24.0 + vp * 3 * 1800.0))))
    # G0, G1, G6 all detect moving CME, and lag-aligned J1/J2 align BOTH P and N at ~500 km/s while zero-lag D24 F5 misses thin front!
    assert float(g3["G0"]["evidence"][1, r_end_idx]) > 8.0
    assert float(g3["G6"]["evidence"][1, int(np.argmin(np.abs(rad - (24.0 + vp * 2 * 1800.0))))]) > 7.0
    assert float(j3["J1"]["score_mean"][1, r_end_idx]) > 7.0
    assert float(j3["J2"]["score_mean"][1, r_end_idx]) > 7.0
    assert float(j3["J1"]["score_mean"][1, r_end_idx]) > float(j3["J_zerolag_D24F5"]["score_mean"][1, r_end_idx]) + 3.0

    # Inner-edge radius r=23 with v=500 -> r_lag = 23 - 10.55 < 22 -> aux unavailable fallback without penalizing P
    r23 = int(np.argmin(np.abs(rad - 23.0)))
    if not bool(j3["J1"]["valid_joint"][1, r23]) and bool(j3["J1"]["valid_p"][1, r23]):
        assert bool(j3["J1"]["unavail_aux_mask"][1, r23])
        assert float(j3["J1"]["score_mean_with_unavail_fallback"][1, r23]) == float(g3["G0"]["evidence"][1, r23])

    # Causality check: mutate frame 4 & 5 with huge negative spikes -> frame 3 G0..G7 and J0..J2 must be BIT-IDENTICAL!
    p_neg_mut = p_neg.copy()
    p_neg_mut[4:, :, :] = 999.0
    p_pos_mut = p_pos.copy()
    p_pos_mut[4:, :, :] = 500.0
    c_m, cv_m, _, _, _ = compute_correspondence_sequence(p_pos_mut, p_neg_mut, p_val, chain_ok)
    g3_m = compute_d40g_at_t(p_pos_mut, p_neg_mut, p_pos_mut + p_neg_mut, p_val, c_m, cv_m, rad, ts, 3, win3, VELOCITY, 8.163, False, keep_volumes=True)
    j3_m = compute_joint_diagnostics_at_t(g3_m, rad, VELOCITY, 8.163, 1800.0, bool(chain_ok[3]))
    for m in PRIMARY_MODES:
        np.testing.assert_array_equal(g3["G0"]["evidence"] if m == "G0" else g3[m]["evidence"], g3_m[m]["evidence"])
    np.testing.assert_array_equal(j3["J1"]["score_mean"], j3_m["J1"]["score_mean"])
    np.testing.assert_array_equal(j3["J2"]["score_mean"], j3_m["J2"]["score_mean"])


def test_single_frame_artifact_and_stationary_oscillation_correspondence() -> None:
    """Single-frame spike creates stationary C_{t+1}>0 overlap at fixed r, yet Max Static (G0,G1,G6,J1,J2) must suppress outward leakage; same for stationary oscillation."""
    rad = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    # Use intensity image sequence I_t -> exact RD_t = I_t - I_{t-1}
    n_t = 8
    ts = np.arange(n_t, dtype=np.float64) * 1800.0
    imgs = np.zeros((n_t + 1, len(rad), 4), dtype=np.float32)
    # PA=1: Single-frame bright artifact at image frame k=5 (so RD[4] positive spike, RD[5] negative spike at r=60 px!)
    imgs[5, :, 1] = 20.0 * np.exp(-0.5 * ((rad - 60.0) / 2.4) ** 2)
    # PA=2: Stationary brightness oscillation at r=55 px (+12, -12, +12, ...)
    for k in range(n_t + 1):
        amp = 12.0 if (k % 2 == 1) else 0.0
        imgs[k, :, 2] = amp * np.exp(-0.5 * ((rad - 55.0) / 2.5) ** 2)

    rd = np.diff(imgs, axis=0)  # (n_t, n_r, 4)
    p_pos = np.maximum(rd, 0.0).astype(np.float32)
    p_neg = np.maximum(-rd, 0.0).astype(np.float32)
    p_abs = np.abs(rd).astype(np.float32)
    p_val = np.ones(rd.shape, dtype=bool)
    chain_ok = np.ones(n_t, dtype=bool)
    chain_ok[0] = False

    c_fld, c_val, inter, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)
    # Single-frame bright spike at RD[4] followed by RD[5] creates strong direct stationary C[5] overlap!
    assert float(c_fld[5, int(np.argmin(np.abs(rad - 60.0))), 1]) > 15.0

    win5, _ = get_trailing_window_indices(ts, 5, 6.0)
    g5 = compute_d40g_at_t(p_pos, p_neg, p_abs, p_val, c_fld, c_val, rad, ts, 5, win5, VELOCITY, 8.163, False, keep_volumes=True)
    j5 = compute_joint_diagnostics_at_t(g5, rad, VELOCITY, 8.163, 1800.0, True)

    # Max Static must suppress fixed-location P, N, A, C & J1/J2 outward scores at both PA=1 (artifact) and PA=2 (oscillation)!
    for m in ("G0", "G1", "G2", "G6"):
        assert float(np.nanmax(g5[m]["evidence"][1])) <= 1e-4, f"1-frame artifact leaked in {m}"
        assert float(np.nanmax(g5[m]["evidence"][2])) <= 1e-4, f"stationary oscillation leaked in {m}"
    assert float(np.nanmax(j5["J1"]["score_mean"][1])) <= 1e-4
    assert float(np.nanmax(j5["J2"]["score_mean"][1])) <= 1e-4
    assert float(np.nanmax(j5["J1"]["score_mean"][2])) <= 1e-4


def test_unequal_cadence_utc_lag_sampling() -> None:
    """Verify unequal cadence shifts r_lag accurately via actual UTC rather than uniform step assumption."""
    rad = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    ts = np.array([0.0, 900.0, 3600.0, 4500.0, 7200.0], dtype=np.float64)  # alternating 15m, 45m, 15m, 45m
    vp = float(kms_to_px_per_sec(600.0, 8.163))
    imgs = np.zeros((6, len(rad), 2), dtype=np.float32)
    t_img = np.r_[-900.0, ts]
    for k, tk in enumerate(t_img):
        rc = 35.0 + vp * tk
        imgs[k, :, 0] = (15.0 * np.exp(-0.5 * ((rad - rc) / 2.2) ** 2)).astype(np.float32)
    rd = np.diff(imgs, axis=0)
    p_pos = np.maximum(rd, 0.0).astype(np.float32)
    p_neg = np.maximum(-rd, 0.0).astype(np.float32)
    p_val = np.ones(rd.shape, dtype=bool)
    chain_ok = np.array([False, True, True, True, True], dtype=bool)
    c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)

    r_end = 35.0 + vp * float(ts[4])
    r_idx = int(np.argmin(np.abs(rad - r_end)))
    win4, _ = get_trailing_window_indices(ts, 4, 6.0)
    prev_idx = np.array([-1, 0, 1, 2, 3], dtype=np.int32)
    tr = sample_utclag_correspondence_trajectory(p_pos, p_neg, p_val, c_fld, c_val, prev_idx, rad, ts, 4, win4, 0, r_idx, 600.0, 8.163)
    assert len(tr["samples"]) == 5
    # Verify actual UTC lag sampling captures nonzero P_cur, N_cur_at_lag, and C_cur_at_lag at frames 1..4
    for srow in tr["samples"][1:]:
        assert srow["p_cur"] > 5.0 and srow["n_cur_at_lag"] > 5.0 and srow["c_cur_at_lag"] > 5.0
