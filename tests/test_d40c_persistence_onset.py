"""Unit and integration tests for RET-D40-C Temporal Persistence Static and Local Onset Preservation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d40b_pipeline import D23, OUT as D40B_OUT, load_inputs
from experiments.ret_tracking.d40c_pipeline import OUT
from experiments.ret_tracking.d40c_static import (
    _persistence_and_scores_vec,
    _unweighted_median_ready,
    _weighted_median_sorted_ready,
    compute_d40c_volumes_at_t,
    compute_detailed_static_profile,
    compute_local_onset_at_t,
    compute_matched_leave_one_out,
    select_mode_velocity_map,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY


def test_weighted_median_and_persistence_invariants() -> None:
    ib = np.empty(16, dtype=np.int64)
    vb = np.empty(16, dtype=np.float64)
    wb = np.empty(16, dtype=np.float64)

    # Permuted order must yield identical weighted median
    vals = np.array([10.0, 2.0, 6.0, 4.0], dtype=np.float64)
    wts = np.array([1.0, 3.0, 2.0, 4.0], dtype=np.float64)
    m1 = _weighted_median_sorted_ready(vals, wts, 4, ib, vb, wb)
    perm = np.array([2, 0, 3, 1])
    m2 = _weighted_median_sorted_ready(vals[perm], wts[perm], 4, ib, vb, wb)
    assert np.isclose(m1, 4.0)
    assert np.isclose(m1, m2)

    # Zero-weight item does not alter weighted median; unweighted median is distinct
    vals_z = np.array([2.0, 4.0, 100.0], dtype=np.float64)
    wts_z = np.array([1.0, 2.0, 0.0], dtype=np.float64)
    assert np.isclose(_weighted_median_sorted_ready(vals_z, wts_z, 3, ib, vb, wb), 4.0)
    assert np.isclose(_unweighted_median_ready(vals_z, 3, vb), 4.0)

    # Spike vs persistent feature: single-epoch spike gets attenuated Bpersist << B0; steady gets Bpersist == B0
    w_eq = np.array([0.5, 0.7, 0.9, 1.0], dtype=np.float64)
    h_scale = float(np.sum(w_eq) / np.sqrt(np.sum(w_eq * w_eq)))
    denom = float(np.sqrt(np.sum(w_eq * w_eq)))

    steady = np.array([5.0, 5.0, 5.0, 5.0], dtype=np.float64)
    b0_s, btm_s, bp_s, bu_s, pf_s, *_ = _persistence_and_scores_vec(steady, w_eq, 4, denom, h_scale, ib, vb, wb)
    assert np.isclose(pf_s, 1.0)
    assert np.isclose(bp_s, b0_s)
    assert np.isclose(btm_s, b0_s)
    assert np.isclose(bu_s, 5.0 * h_scale)

    spike = np.array([0.0, 0.0, 0.0, 16.0], dtype=np.float64)
    b0_k, btm_k, bp_k, bu_k, pf_k, *_ = _persistence_and_scores_vec(spike, w_eq, 4, denom, h_scale, ib, vb, wb)
    assert 0.0 < pf_k < 0.65
    assert np.isclose(bp_k, pf_k * b0_k)
    assert bp_k < b0_k
    assert btm_k == 0.0
    assert bu_k == 0.0


def test_local_onset_bounds_and_causality() -> None:
    rng = np.random.default_rng(7)
    n_t, n_r, n_pa = 8, 25, 36
    p = np.maximum(0.0, rng.normal(1.0, 0.5, (n_t, n_r, n_pa))).astype(np.float32)
    val = np.ones((n_t, n_r, n_pa), dtype=bool)
    ts = np.arange(n_t, dtype=np.float64) * 1800.0

    # Zero out history at pixel (r=10, pa=5) -> novelty available, d_onset == 1.0, eta == 1.0, coeff == 0.5
    p[:-1, 10, 5] = 0.0
    p[-1, 10, 5] = 10.0
    # History exceeds current at pixel (r=12, pa=5) -> eta == 0.0, coeff == 1.0
    p[-2, 12, 5] = 15.0
    p[-1, 12, 5] = 5.0

    t_idx = 7
    win, _ = get_trailing_window_indices(ts, t_idx, 6.0)
    ons = compute_local_onset_at_t(p, val, ts, t_idx, win, is_first=False, tau_hours=3.0)
    assert np.isclose(ons["eta"][5, 10], 1.0)
    assert np.isclose(ons["coeff_c2s"][5, 10], 0.5)
    assert np.isclose(ons["eta"][5, 12], 0.0)
    assert np.isclose(ons["coeff_c2s"][5, 12], 1.0)
    assert float(np.nanmin(ons["coeff_c2s"])) >= 0.5
    assert float(np.nanmax(ons["coeff_c2s"])) <= 1.0

    # Causal invariance under future mutations
    p_mut = p.copy()
    p_mut[t_idx:] = 999.0  # t_idx is last, try cut = 5 instead
    cut = 5
    win_c, _ = get_trailing_window_indices(ts, cut, 6.0)
    p_mut2 = p.copy()
    val_mut2 = val.copy()
    ts_mut2 = ts.copy()
    p_mut2[cut + 1 :] = 123.0
    val_mut2[cut + 1 :] = False
    ts_mut2[cut + 1 :] += 7200.0
    win_m, _ = get_trailing_window_indices(ts_mut2, cut, 6.0)
    ons1 = compute_local_onset_at_t(p, val, ts, cut, win_c, is_first=False, tau_hours=3.0)
    ons2 = compute_local_onset_at_t(p_mut2, val_mut2, ts_mut2, cut, win_m, is_first=False, tau_hours=3.0)
    np.testing.assert_array_equal(ons1["coeff_c2s"], ons2["coeff_c2s"])

    # Volume causality check too
    rad = np.linspace(22.0, 70.0, n_r)
    v1 = compute_d40c_volumes_at_t(p, val, rad, ts, cut, win_c, VELOCITY, 8.163, 3.0)
    v2 = compute_d40c_volumes_at_t(p_mut2, val_mut2, rad, ts_mut2, cut, win_m, VELOCITY, 8.163, 3.0)
    for k in ("outward", "B0", "Btm", "Bpersist", "rho_B0"):
        np.testing.assert_array_equal(v1[k], v2[k])


def test_real_20101212_pair038_parity_and_motivating_cell() -> None:
    inp = load_inputs("20101212")
    p = inp["polar"][0]
    val = inp["polar_valid"]
    rad = inp["radius_px"]
    ts = inp["ts"]
    rsun = float(inp["rsun"])
    pairs = inp["pair"]
    i38 = int(np.flatnonzero(pairs == 38)[0])
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)

    vol = compute_d40c_volumes_at_t(p, val, rad, ts, i38, win38, VELOCITY, rsun, 3.0)
    ons = compute_local_onset_at_t(p, val, ts, i38, win38, bool(inp["first"][i38]), 3.0)
    c0 = select_mode_velocity_map(vol, "C0", val[i38].T, VELOCITY, 1.0)

    # Exact D23 & D40-B S0 parity at Pair 038
    with np.load(D23 / "20101212/S0-P/evidence.npz") as ref, np.load(D40B_OUT / "v01/20101212/S0/evidence.npz") as d40b_s0:
        ok = c0["valid"]
        np.testing.assert_array_equal(ok, ref["valid"][i38])
        assert float(np.nanmax(np.abs(c0["evidence"][ok] - ref["evidence"][i38][ok]))) == 0.0
        assert float(np.nanmax(np.abs(c0["evidence"][ok] - d40b_s0["evidence"][i38][ok]))) == 0.0
        assert int(np.sum(c0["velocity"][ok] != ref["velocity"][i38][ok])) == 0

    # Batch vs detailed profile exact agreement at motivating cell PA 51, R=47.125, v=300 km/s
    r_idx = int(np.argmin(np.abs(rad - 47.125)))
    v_idx = int(np.flatnonzero(VELOCITY == 300.0)[0])
    prof = compute_detailed_static_profile(p, val, rad, ts, i38, win38, 51, r_idx, 300.0, rsun, 3.0)
    assert prof["valid"]
    assert np.isclose(vol["B0"][51, r_idx, v_idx], prof["b0_max"], atol=1e-12)
    assert np.isclose(vol["Btm"][51, r_idx, v_idx], prof["btm_max"], atol=1e-12)
    assert np.isclose(vol["Bpersist"][51, r_idx, v_idx], prof["bp_max"], atol=1e-12)
    assert np.isclose(vol["outward"][51, r_idx, v_idx], prof["outward"], atol=1e-5)

    # Section 6 factual mechanism checks on motivating cell
    assert prof["btm_max"] > prof["b0_max"]  # C1-A fails at motivating cell because Btm > B0
    assert prof["bp_max"] < prof["outward"] < prof["b0_max"]  # C1-B flips it positive
    assert ons["coeff_c2s"][51, r_idx] < 1.0  # C2-S locally relaxes coeff < 1

    # Matched leave-one-out check: dropping Pair 35 or Pair 38 flips O - B0 positive
    i35 = int(np.flatnonzero(pairs == 35)[0])
    loo = {r["dropped_idx"]: r for r in compute_matched_leave_one_out(p, val, rad, ts, i38, win38, 51, r_idx, 300.0, rsun, 3.0)}
    assert loo[-1]["signed_b0"] < 0.0
    assert loo[i35]["signed_b0"] > 0.0
    assert loo[i38]["signed_b0"] > 0.0


def test_completed_v01_separation_identities() -> None:
    root = OUT / "v01"
    if not (root / "20101212/C2-S/evidence.npz").is_file():
        return
    for m, base_m in (("C2-S", "C0"), ("C3-A", "C1-A"), ("C3-B", "C1-B")):
        with np.load(root / "20101212" / m / "evidence.npz") as f, np.load(root / "20101212" / base_m / "evidence.npz") as fb:
            pub = f["publication_valid"]
            ev = np.where(pub, np.nan_to_num(f["evidence"], nan=0.0), 0.0)
            evb = np.where(fb["publication_valid"], np.nan_to_num(fb["evidence"], nan=0.0), 0.0)
            np.testing.assert_allclose(f["v_relaxed"], ev, rtol=0, atol=1e-6)
            np.testing.assert_allclose(f["v_motion"], evb, rtol=0, atol=1e-6)
            np.testing.assert_allclose(f["v_onset_increment"], np.maximum(0.0, ev - evb), rtol=0, atol=1e-6)
