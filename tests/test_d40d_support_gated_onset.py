"""Unit and parity tests for RET-D40-D Support-Gated Local Onset Preservation."""
from __future__ import annotations

import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d40b_pipeline import load_inputs
from experiments.ret_tracking.d40c_pipeline import OUT as D40C_OUT
from experiments.ret_tracking.d40c_static import compute_local_onset_at_t
from experiments.ret_tracking.d40d_pipeline import OUT as D40D_OUT
from experiments.ret_tracking.d40d_static import (
    compute_d4_onset_field,
    compute_d40d_volumes_at_t,
    select_d40d_velocity_map,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY


def test_support_gating_switches_winner_and_preserves_segment_start() -> None:
    """Verify gating is applied BEFORE max_v so a suppressed n_valid=1 winner yields to an n_valid>=2 path."""
    # Construct synthetic volume with 1 pixel and 2 velocities: v[0] has n_valid=1, v[1] has n_valid=3.
    # O = [9.0, 8.0], B0 = [10.0, 9.0], eta = 0.8 => c_rel = 0.6.
    # D0: [-1.0, -1.0] -> RET=0
    # D1: v[0] gives 9.0 - 6.0 = +3.0 > v[1] 8.0 - 5.4 = +2.6 -> D1 picks v[0] (single-sample)!
    # D2: v[0] reverts to c=1.0 -> -1.0; v[1] keeps c=0.6 -> +2.6! D2 picks v[1] (multi-sample)!
    vol = dict(
        outward=np.array([[[9.0, 8.0]]], dtype=np.float64),
        B0=np.array([[[10.0, 9.0]]], dtype=np.float64),
        rho_B0=np.array([[[30.0, 30.0]]], dtype=np.float32),
        n_valid=np.array([[[1, 3]]], dtype=np.int16),
        n_eff=np.array([[[1.0, 2.8]]], dtype=np.float32),
        n_pos=np.array([[[1, 3]]], dtype=np.int16),
        n_signal=np.array([[[1.0, 2.7]]], dtype=np.float32),
        largest_contrib_frac=np.array([[[1.0, 0.4]]], dtype=np.float32),
        cur_contrib_frac=np.array([[[1.0, 0.35]]], dtype=np.float32),
    )
    valid = np.array([[True]], dtype=bool)
    vels = np.array([200.0, 400.0], dtype=np.float64)
    c_rel = np.array([[0.6]], dtype=np.float64)

    d0 = select_d40d_velocity_map(vol, "D0", valid, vels, c_rel, is_first=False)
    d1 = select_d40d_velocity_map(vol, "D1", valid, vels, c_rel, is_first=False)
    d2 = select_d40d_velocity_map(vol, "D2", valid, vels, c_rel, is_first=False)
    d3 = select_d40d_velocity_map(vol, "D3", valid, vels, c_rel, is_first=False)

    assert float(d0["evidence"][0, 0]) == 0.0
    assert float(d1["evidence"][0, 0]) == 3.0 and float(d1["velocity"][0, 0]) == 200.0 and int(d1["n_valid"][0, 0]) == 1
    assert np.isclose(float(d2["evidence"][0, 0]), 2.6) and float(d2["velocity"][0, 0]) == 400.0 and int(d2["n_valid"][0, 0]) == 3
    assert np.isclose(float(d3["evidence"][0, 0]), 2.6) and float(d3["velocity"][0, 0]) == 400.0
    assert 0.0 <= float(d0["evidence"][0, 0]) <= float(d3["evidence"][0, 0]) <= float(d2["evidence"][0, 0]) <= float(d1["evidence"][0, 0])

    # D4 separate onset field captures v[0] (n_valid==1) = 3.0 - 0.0 = 3.0 and marks motion unidentifiable
    d4o = compute_d4_onset_field(vol, valid, vels, c_rel, is_first=False)
    assert np.isclose(float(d4o["e_onset"][0, 0]), 3.0)
    assert bool(d4o["motion_unidentifiable"][0, 0]) is True

    # Original B2 segment-start exception: is_first=True uses c=0.5 even for n_valid==1 across D0..D3, and E_onset==0
    for m in ("D0", "D1", "D2", "D3"):
        dm = select_d40d_velocity_map(vol, m, valid, vels, c_rel, is_first=True)
        assert float(dm["coeff_used"][0, 0]) == 0.5
        assert float(dm["evidence"][0, 0]) == 4.0  # 9.0 - 0.5 * 10.0
    d4_first = compute_d4_onset_field(vol, valid, vels, c_rel, is_first=True)
    assert float(d4_first["e_onset"][0, 0]) == 0.0


def test_nsignal_vs_nvalid_and_zero_contrib_handling() -> None:
    """Distinguish N_valid from N_pos and N_signal, including zero-contribution and single-sample-dominated cases."""
    n_t, n_r, n_pa = 6, 30, 4
    p = np.zeros((n_t, n_r, n_pa), dtype=np.float32)
    val = np.ones((n_t, n_r, n_pa), dtype=bool)
    ts = np.arange(n_t, dtype=np.float64) * 1800.0
    rad = np.linspace(22.0, 80.0, n_r)

    # Pixel (pa=0, r_idx=15 -> 52.0 px): only current frame t=5 has bright value 10.0 -> n_valid>=3, n_pos=1, n_signal=1.0
    p[5, 15, 0] = 10.0
    # Pixel (pa=1, r_idx=15): zero everywhere -> n_signal = NaN
    # Pixel (pa=2, r_idx=15): uniform bright along grid-stationary or outward? Place 1.0 everywhere at pa=2 -> n_signal > 2.5
    p[:, :, 2] = 2.0

    win, _ = get_trailing_window_indices(ts, 5, 6.0)
    vol = compute_d40d_volumes_at_t(p, val, rad, ts, 5, win, np.array([20.0, 200.0]), 8.163, 3.0)

    # All-zero pa=1
    assert np.isnan(vol["n_signal"][1, 15, 0])
    assert int(vol["n_pos"][1, 15, 0]) == 0
    assert int(vol["n_valid"][1, 15, 0]) >= 3

    # Single-nonzero-sample pa=0 (at v=20, current frame is at r_idx=15, earlier frames at < 15 are 0)
    assert int(vol["n_valid"][0, 15, 0]) >= 3
    assert int(vol["n_pos"][0, 15, 0]) == 1
    assert np.isclose(float(vol["n_signal"][0, 15, 0]), 1.0, atol=1e-5)
    assert np.isclose(float(vol["largest_contrib_frac"][0, 15, 0]), 1.0, atol=1e-5)

    # Uniform pa=2: 1 < N_signal <= N_pos <= N_valid
    nv2 = int(vol["n_valid"][2, 15, 0])
    np2 = int(vol["n_pos"][2, 15, 0])
    ns2 = float(vol["n_signal"][2, 15, 0])
    assert 1.0 < ns2 <= float(np2) <= float(nv2)


def test_causality_and_invalid_sample_exclusion() -> None:
    rng = np.random.default_rng(19)
    n_t, n_r, n_pa = 8, 25, 10
    p = np.maximum(0.0, rng.normal(1.2, 0.6, (n_t, n_r, n_pa))).astype(np.float32)
    val = np.ones((n_t, n_r, n_pa), dtype=bool)
    val[2, :, :] = False
    ts = np.arange(n_t, dtype=np.float64) * 1800.0
    rad = np.linspace(22.0, 70.0, n_r)

    cut = 5
    p_mut = p.copy()
    v_mut = val.copy()
    ts_mut = ts.copy()
    p_mut[cut + 1 :] = 99.0
    v_mut[cut + 1 :] = False
    ts_mut[cut + 1 :] += 5000.0

    w1, _ = get_trailing_window_indices(ts, cut, 6.0)
    w2, _ = get_trailing_window_indices(ts_mut, cut, 6.0)
    v1 = compute_d40d_volumes_at_t(p, val, rad, ts, cut, w1, VELOCITY, 8.163, 3.0)
    v2 = compute_d40d_volumes_at_t(p_mut, v_mut, rad, ts_mut, cut, w2, VELOCITY, 8.163, 3.0)
    o1 = compute_local_onset_at_t(p, val, ts, cut, w1, False, 3.0)
    o2 = compute_local_onset_at_t(p_mut, v_mut, ts_mut, cut, w2, False, 3.0)
    for k in ("outward", "B0", "n_valid", "n_signal"):
        np.testing.assert_array_equal(v1[k], v2[k])
    d4_1 = compute_d4_onset_field(v1, val[cut].T, VELOCITY, o1["coeff_c2s"], False)
    d4_2 = compute_d4_onset_field(v2, v_mut[cut].T, VELOCITY, o2["coeff_c2s"], False)
    np.testing.assert_array_equal(d4_1["e_onset"], d4_2["e_onset"])

    # Invalid current pixel must remain invalid and excluded across D0..D4
    val_curr_inv = val[cut].T.copy()
    val_curr_inv[0, 5] = False
    for m in ("D0", "D1", "D2", "D3"):
        dm = select_d40d_velocity_map(v1, m, val_curr_inv, VELOCITY, o1["coeff_c2s"], False)
        assert not bool(dm["valid"][0, 5])
        assert np.isnan(dm["evidence"][0, 5])


def test_real_20101212_pair038_exact_parity_and_motivating_preservation() -> None:
    inp = load_inputs("20101212")
    p, val, rad, ts, pairs = inp["polar"][0], inp["polar_valid"], inp["radius_px"], inp["ts"], inp["pair"]
    rsun = float(inp["rsun"])
    i38 = int(np.flatnonzero(pairs == 38)[0])
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)

    vol = compute_d40d_volumes_at_t(p, val, rad, ts, i38, win38, VELOCITY, rsun, 3.0)
    ons = compute_local_onset_at_t(p, val, ts, i38, win38, bool(inp["first"][i38]), 3.0)
    d0 = select_d40d_velocity_map(vol, "D0", val[i38].T, VELOCITY, ons["coeff_c2s"], bool(inp["first"][i38]))
    d1 = select_d40d_velocity_map(vol, "D1", val[i38].T, VELOCITY, ons["coeff_c2s"], bool(inp["first"][i38]))
    d2 = select_d40d_velocity_map(vol, "D2", val[i38].T, VELOCITY, ons["coeff_c2s"], bool(inp["first"][i38]))
    d3 = select_d40d_velocity_map(vol, "D3", val[i38].T, VELOCITY, ons["coeff_c2s"], bool(inp["first"][i38]))

    with np.load(D40C_OUT / "v01/20101212/C0/evidence.npz") as c0, np.load(D40C_OUT / "v01/20101212/C2-S/evidence.npz") as c2s:
        ok = d0["valid"]
        assert float(np.nanmax(np.abs(d0["evidence"][ok] - c0["evidence"][i38][ok]))) == 0.0
        assert float(np.nanmax(np.abs(d1["evidence"][ok] - c2s["evidence"][i38][ok]))) == 0.0

    # Motivating cell PA=51, R=47.125: D2 & D3 both preserve v=300 km/s, n_valid=4, RET=4.0801
    r_idx = int(np.argmin(np.abs(rad - 47.125)))
    for dm in (d1, d2, d3):
        assert float(dm["velocity"][51, r_idx]) == 300.0
        assert int(dm["n_valid"][51, r_idx]) == 4
        assert np.isclose(float(dm["evidence"][51, r_idx]), 4.0801115, atol=1e-5)

    # Exact score ordering across all valid pixels
    assert np.all(d0["evidence"][ok] <= d3["evidence"][ok] + 1e-6)
    assert np.all(d3["evidence"][ok] <= d2["evidence"][ok] + 1e-6)
    assert np.all(d2["evidence"][ok] <= d1["evidence"][ok] + 1e-6)


def test_completed_d4_equals_d2_isolation() -> None:
    root = D40D_OUT / "v01"
    if not (root / "20101212/D2/track_lifecycle.csv").is_file():
        return
    assert (root / "20101212/D4/fits.jsonl.gz").read_bytes() == (root / "20101212/D2/fits.jsonl.gz").read_bytes()
    assert (root / "20101212/D4/decisions.jsonl.gz").read_bytes() == (root / "20101212/D2/decisions.jsonl.gz").read_bytes()
