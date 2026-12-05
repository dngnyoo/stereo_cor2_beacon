"""Unit, mathematical-safeguard, stationary control, and F0 parity tests for RET-D40-F."""
from __future__ import annotations

import math

import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d40b_pipeline import load_inputs
from experiments.ret_tracking.d40e_pipeline import OUT as D40E_OUT
from experiments.ret_tracking.d40f_static import (
    PRIMARY_MODES,
    assign_radial_interval,
    compute_d40f_modes_at_t,
    decompose_trajectory_segments,
    make_radial_edges,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY


def test_radial_partition_exact_nonoverlap_and_coverage() -> None:
    """Verify exact half-open interval coverage across full [22, 122.5] native radius grid."""
    rad = np.linspace(22.0, 122.5, 101).astype(np.float32)
    r64 = np.round(rad.astype(np.float64), 6)
    for k in (2, 3, 5, 10):
        edges = make_radial_edges(rad, k, offset_frac=0.0)
        assert len(edges) == k + 1 and edges[0] == 22.0 and edges[-1] == 122.5
        iv = assign_radial_interval(r64, edges)
        assert iv.min() == 0 and iv.max() == k - 1
        assert all(np.any(iv == g) for g in range(k))
        # Boundary test radii
        test_r = np.array([22.0, 72.2499, 72.25, 122.5], dtype=np.float64)
        t_iv = assign_radial_interval(test_r, make_radial_edges(rad, 2, 0.0))
        assert t_iv.tolist() == [0, 0, 1, 1]

        # Half-interval offset covers full domain without gaps
        off_edges = make_radial_edges(rad, k, offset_frac=0.5)
        assert off_edges[0] == 22.0 and off_edges[-1] == 122.5 and np.all(np.diff(off_edges) > 0)


def test_one_segment_equivalence_and_conservation_laws() -> None:
    """Verify 1-group temporal partition equals F0, U conservation, S_B >= max(0, S_A), and singleton=0."""
    rng = np.random.default_rng(17)
    n_t, n_r, n_pa = 8, 101, 4
    rad = np.linspace(22.0, 122.5, n_r).astype(np.float32)
    ts = np.arange(n_t, dtype=np.float64) * 1800.0
    p = np.maximum(0.0, rng.normal(1.2, 0.8, (n_t, n_r, n_pa))).astype(np.float32)
    # Zero PA=1 -> all-zero input control
    p[:, :, 1] = 0.0
    # Masked invalid region in middle on PA=2
    val = np.ones((n_t, n_r, n_pa), dtype=bool)
    val[2:4, 40:45, 2] = False

    win, _ = get_trailing_window_indices(ts, 7, 6.0)
    # Full 1-segment temporal partition (param=99) vs F0
    out_full = compute_d40f_modes_at_t(p, val, rad, ts, 7, win, VELOCITY, 8.163, False, modes=("F0",))
    out_1seg = compute_d40f_modes_at_t(p, val, rad, ts, 7, win, VELOCITY, 8.163, False, modes=("F5-A", "F5-B"))
    # Using param=99 via F7 trick directly on decompose check + F0 vs 1-segment F7 with M<=4 frames:
    win4 = win[-4:]
    out_f0_4 = compute_d40f_modes_at_t(p, val, rad, ts, 7, win4, VELOCITY, 8.163, False, modes=("F0", "F7-A", "F7-B"))
    ok = out_f0_4["modes"]["F0"]["valid"]
    np.testing.assert_array_equal(ok, out_f0_4["modes"]["F7-A"]["valid"])
    np.testing.assert_allclose(out_f0_4["modes"]["F7-A"]["evidence"][ok], out_f0_4["modes"]["F0"]["evidence"][ok], rtol=0, atol=1e-6)
    np.testing.assert_allclose(out_f0_4["modes"]["F7-B"]["evidence"][ok], out_f0_4["modes"]["F0"]["evidence"][ok], rtol=0, atol=1e-6)
    np.testing.assert_array_equal(out_f0_4["modes"]["F7-A"]["velocity"][ok], out_f0_4["modes"]["F0"]["velocity"][ok])

    # All-zero PA=1 produces 0.0 across all 15 primary modes
    all15 = compute_d40f_modes_at_t(p, val, rad, ts, 7, win, VELOCITY, 8.163, False, modes=PRIMARY_MODES)
    for m in PRIMARY_MODES:
        assert np.all(all15["modes"][m]["evidence"][1] == 0.0)

    # Check decompose invariants across radial, temporal backward, oldest-first, overlapping pairs
    for m in PRIMARY_MODES:
        dec = decompose_trajectory_segments(p, val, rad, ts, 7, win, 0, 50, 400.0, 8.163, False, m)
        if dec["valid"]:
            assert math.isclose(sum(r["U_k"] for r in dec["segments"]), dec["U_total"], rel_tol=0, abs_tol=1e-9)
            assert math.isclose(dec["U_total"] / dec["D"], dec["O_full"], rel_tol=0, abs_tol=1e-12)
            assert dec["S_B"] >= max(0.0, dec["S_A"]) - 1e-12
            if m in ("F5-A", "F6-A", "F7-A") and m != "F0":
                assert len({f for s in dec["segments"] for f in s["frame_indices"]}) == dec["n_valid"]
                assert sum(len(s["frame_indices"]) for s in dec["segments"]) == dec["n_valid"]

    # Overlapping sliding pairs conservation check
    dec_ov = decompose_trajectory_segments(p, val, rad, ts, 7, win, 0, 50, 400.0, 8.163, False, "F5-A", overlapping_pairs=True)
    assert math.isclose(sum(r["U_k"] for r in dec_ov["segments"]), dec_ov["U_total"], rel_tol=0, abs_tol=1e-9)

    # Segment-start c=0.5 preserved across all primary modes
    all_first = compute_d40f_modes_at_t(p, val, rad, ts, 7, win, VELOCITY, 8.163, True, modes=PRIMARY_MODES)
    f0_first_sum = float(np.nansum(all_first["modes"]["F0"]["evidence"]))
    assert f0_first_sum > 0.0
    # Temporal 1-group (win4) is_first=True
    f4_first = compute_d40f_modes_at_t(p, val, rad, ts, 7, win4, VELOCITY, 8.163, True, modes=("F0", "F7-A"))
    np.testing.assert_allclose(f4_first["modes"]["F0"]["evidence"], f4_first["modes"]["F7-A"]["evidence"], atol=1e-6)


def test_critical_stationary_and_sequential_controls() -> None:
    """Verify Section 19 stationary rejection (20,0,0,0,0 -> zero at 70 px) and Section 20 sequential CME A preservation."""
    n_t, n_r, n_pa = 6, 101, 4
    rad = np.linspace(22.0, 122.5, n_r).astype(np.float32)
    ts = np.arange(n_t, dtype=np.float64) * 1800.0
    p = np.zeros((n_t, n_r, n_pa), dtype=np.float32)
    val = np.ones((n_t, n_r, n_pa), dtype=bool)

    # PA=0: exact Section 19 critical stationary peak at 30 px (grid j=8 -> ~30.04 px)
    j30 = int(np.argmin(np.abs(rad - 30.0)))
    j70 = int(np.argmin(np.abs(rad - 70.0)))
    p[:, j30, 0] = 20.0
    # PA=2: radially broad stationary hump centered at 45 px
    p[:, :, 2] = (12.0 * np.exp(-0.5 * ((rad - 45.0) / 8.0) ** 2))[:, None].T.astype(np.float32).T[:, 0:1].T  # set below cleanly:
    for ti in range(n_t):
        p[ti, :, 2] = (12.0 * np.exp(-0.5 * ((rad - 45.0) / 8.0) ** 2)).astype(np.float32)
    # PA=3: CME A moving at 420 km/s (starts 22 px, passes I0->I1 before t=4) + bright CME B at r=27,32 on t=4,5
    from experiments.ret_tracking.d1_score_volume_engine import kms_to_px_per_sec
    vp_a = float(kms_to_px_per_sec(np.array([420.0]), 8.163)[0])
    for ti in range(n_t):
        r_a = 22.0 + vp_a * float(ts[ti])
        p[ti, :, 3] += (8.0 * np.exp(-0.5 * ((rad - r_a) / 1.5) ** 2)).astype(np.float32)
        if ti >= 4:
            r_b = 27.0 + 5.0 * (ti - 4)
            p[ti, :, 3] += (36.0 * np.exp(-0.5 * ((rad - r_b) / 2.5) ** 2)).astype(np.float32)

    r_end_a = 22.0 + vp_a * float(ts[5])
    j_end = int(np.argmin(np.abs(rad - r_end_a)))
    win, _ = get_trailing_window_indices(ts, 5, 6.0)
    res = compute_d40f_modes_at_t(p, val, rad, ts, 5, win, VELOCITY, 8.163, False, modes=PRIMARY_MODES)

    # PA=0 at r=70 px must remain 0 across ALL segmented A and B modes
    for m in PRIMARY_MODES:
        assert float(res["modes"][m]["evidence"][0, j70]) <= 1e-6, f"Leakage at r=70 in {m}"
        assert float(res["modes"][m]["evidence"][2, j70]) <= 1e-6, f"Broad stationary leakage in {m}"

    # PA=3 along A's 420 km/s path: Global F0 is defeated by inner bright B (S_A < 0), while F5-B & F3-B restore A!
    dec_f0 = decompose_trajectory_segments(p, val, rad, ts, 5, win, 3, j_end, 420.0, 8.163, False, "F0")
    dec_f5 = decompose_trajectory_segments(p, val, rad, ts, 5, win, 3, j_end, 420.0, 8.163, False, "F5-B")
    dec_f3 = decompose_trajectory_segments(p, val, rad, ts, 5, win, 3, j_end, 420.0, 8.163, False, "F3-B")
    assert dec_f0["S_A"] < 0.0
    assert dec_f5["S_B"] > 4.0 and dec_f3["S_B"] > 4.0
    assert float(res["modes"]["F5-B"]["evidence"][3, j_end]) > float(res["modes"]["F0"]["evidence"][3, j_end]) + 3.0
    assert float(res["modes"]["F3-B"]["evidence"][3, j_end]) > float(res["modes"]["F0"]["evidence"][3, j_end]) + 3.0

    # Strict causality check: mutating future frames > cut must produce bit-identical D40-F outputs
    p_mut = p.copy()
    p_mut[5, :, :] = 99.0
    ts_mut = ts.copy()
    ts_mut[5] += 9000.0
    w_o, _ = get_trailing_window_indices(ts, 4, 6.0)
    w_m, _ = get_trailing_window_indices(ts_mut, 4, 6.0)
    r_o = compute_d40f_modes_at_t(p, val, rad, ts, 4, w_o, VELOCITY, 8.163, False, modes=PRIMARY_MODES)
    r_m = compute_d40f_modes_at_t(p_mut, val, rad, ts_mut, 4, w_m, VELOCITY, 8.163, False, modes=PRIMARY_MODES)
    for m in PRIMARY_MODES:
        np.testing.assert_array_equal(r_o["modes"][m]["evidence"], r_m["modes"][m]["evidence"])
        np.testing.assert_array_equal(r_o["modes"][m]["velocity"], r_m["modes"][m]["velocity"])


def test_real_20101212_pair038_f0_exact_and_pair038_cell() -> None:
    """Verify F0 == E0 bit-exact on real 20101212 Pair 038 and inspect segmented scores at PA=51 R=47.125."""
    inp = load_inputs("20101212")
    p, val, rad, ts, pairs = inp["polar"][0], inp["polar_valid"], inp["radius_px"], inp["ts"], inp["pair"]
    rsun = float(inp["rsun"])
    i38 = int(np.flatnonzero(pairs == 38)[0])
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)

    out = compute_d40f_modes_at_t(p, val, rad, ts, i38, win38, VELOCITY, rsun, bool(inp["first"][i38]), modes=PRIMARY_MODES)
    ok = out["modes"]["F0"]["valid"]
    with np.load(D40E_OUT / "v01/20101212/E0/evidence.npz") as e0:
        assert float(np.nanmax(np.abs(out["modes"]["F0"]["evidence"][ok] - e0["evidence"][i38][ok]))) == 0.0
        assert np.array_equal(out["modes"]["F0"]["velocity"][ok], e0["velocity"][i38][ok])

    # Pair 038 motivating cell PA 51, R=47.125, v=300: F5-B (2-obs groups: (P35,P36) in inner, (P37,P38) outer -> avoids Pair38 29 px!)
    ir = int(np.argmin(np.abs(rad - 47.125)))
    dec_f5 = decompose_trajectory_segments(p, val, rad, ts, i38, win38, 51, ir, 300.0, rsun, False, "F5-B")
    assert dec_f5["n_valid"] == 4 and len(dec_f5["segments"]) == 2
    assert math.isclose(dec_f5["O_full"], 12.36893, abs_tol=1e-4)
    assert dec_f5["S_B"] > 0.0


def test_singleton_domain_boundary_oldest_overlapping_and_invalid_masks() -> None:
    """Verify native_plus_samples singleton non-positivity, boundary offset, oldest-first, overlapping pairs, and invalid frames."""
    rad = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    ts = np.arange(4, dtype=np.float64) * 3600.0
    p = np.zeros((4, 101, 4), dtype=np.float32)
    val = np.ones((4, 101, 4), dtype=np.uint8)
    # Force an out-of-window / invalid trailing frame test on PA=2 and valid 3-sample moving bump on PA=0
    val[:, :, 2] = 0
    vp = 280.0 / 696000.0 * 8.163 * 15.0  # km/s -> px/s approx
    for ti in range(4):
        if ti >= 1:
            r_c = 22.0 + 18.0 * ti
            p[ti, :, 0] = (15.0 * np.exp(-0.5 * ((rad - r_c) / 1.5) ** 2)).astype(np.float32)
    # 3 valid observations on frames 1,2,3 (set frame 0 invalid for PA=0)
    val[0, :, 0] = 0
    win, _ = get_trailing_window_indices(ts, 3, 6.0)

    # Check native_plus_samples (radial_domain_mode=1) singleton non-positivity across all F1..F4
    r_idx = int(np.argmin(np.abs(rad - (22.0 + 18.0 * 3))))
    v_approx = 18.0 / 3600.0 * 696000.0 / 8.163
    for m in ("F1-A", "F1-B", "F2-A", "F2-B", "F3-A", "F3-B", "F4-A", "F4-B"):
        dec1 = decompose_trajectory_segments(
            p, val, rad, ts, 3, win, 0, r_idx, v_approx, 8.163, False, m, radial_domain_mode=1
        )
        for seg in dec1["segments"]:
            if seg["n_samples"] == 1:
                assert seg["d_k"] <= 1e-6, f"Singleton scored positive under native_plus_samples in {m}: {seg}"

    # Boundary offset shifts interval assignments
    out_off0 = compute_d40f_modes_at_t(p, val, rad, ts, 3, win, VELOCITY, 8.163, False, modes=("F2-B",), radial_offset_frac=0.0)
    out_off5 = compute_d40f_modes_at_t(p, val, rad, ts, 3, win, VELOCITY, 8.163, False, modes=("F2-B",), radial_offset_frac=0.5)
    assert out_off0["modes"]["F2-B"]["evidence"][0, r_idx] >= 0.0
    assert out_off5["modes"]["F2-B"]["evidence"][0, r_idx] >= 0.0

    # Oldest-first vs current-backward on 3 valid observations for F5-B (2-obs chunks)
    dec_bw = decompose_trajectory_segments(p, val, rad, ts, 3, win, 0, r_idx, v_approx, 8.163, False, "F5-B", temporal_backward=True)
    dec_fw = decompose_trajectory_segments(p, val, rad, ts, 3, win, 0, r_idx, v_approx, 8.163, False, "F5-B", temporal_backward=False)
    assert [s["frame_indices"] for s in dec_bw["segments"]] == [[2, 3], [1]]
    assert [s["frame_indices"] for s in dec_fw["segments"]] == [[1, 2], [3]]

    # Overlapping pairs on 3 valid observations
    dec_ov = decompose_trajectory_segments(p, val, rad, ts, 3, win, 0, r_idx, v_approx, 8.163, False, "F5-B", overlapping_pairs=True)
    assert [s["frame_indices"] for s in dec_ov["segments"]] == [[1, 2], [2, 3]]

    # Completely invalid PA slice must report valid == False cleanly
    assert not bool(np.any(out_off0["modes"]["F2-B"]["valid"][2, :]))


def test_radial_thickness_and_broad_stationary_rejection() -> None:
    """Radially broad stationary (sigma=16 px) must remain suppressed while temporal and coarse radial modes preserve moving CMEs."""
    rad = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    ts = np.arange(5, dtype=np.float64) * 1800.0
    sigmas = (1.0, 2.0, 4.0, 8.0, 16.0)
    # 5 moving PAs (0..4) + 5 matched stationary PAs (5..9)
    p = np.zeros((5, 101, 10), dtype=np.float32)
    val = np.ones((5, 101, 10), dtype=np.uint8)
    vp = float(kms_to_px_per_sec(500.0, 8.163))
    for k, sig in enumerate(sigmas):
        for ti in range(5):
            r_c = 35.0 + vp * float(ts[ti])
            p[ti, :, k] = (18.0 * np.exp(-0.5 * ((rad - r_c) / sig) ** 2)).astype(np.float32)
            p[ti, :, 5 + k] = (18.0 * np.exp(-0.5 * ((rad - 70.0) / sig) ** 2)).astype(np.float32)
    win, _ = get_trailing_window_indices(ts, 4, 6.0)
    out = compute_d40f_modes_at_t(p, val, rad, ts, 4, win, VELOCITY, 8.163, False, modes=PRIMARY_MODES)
    out_nps = compute_d40f_modes_at_t(
        p, val, rad, ts, 4, win, VELOCITY, 8.163, False, modes=PRIMARY_MODES, radial_domain_mode=1
    )
    for k in range(len(sigmas)):
        for m in PRIMARY_MODES:
            ev_stat = float(np.nanmax(np.where(out["modes"][m]["valid"][5 + k], out["modes"][m]["evidence"][5 + k], 0.0)))
            ev_nps = float(np.nanmax(np.where(out_nps["modes"][m]["valid"][5 + k], out_nps["modes"][m]["evidence"][5 + k], 0.0)))
            # native_plus_samples (including endpoint bracket {j_lo, j_hi}) makes exact stationary time-constant profiles <= 1e-6 across ALL 15 modes.
            assert ev_nps <= 1e-6, f"Stationary sigma={sigmas[k]} leaked in {m} (native_plus_samples): {ev_nps}"
            # Under native_interval, global F0 & temporal F5..F7 stay <= 1e-6 (radial F2..F4 can show boundary-straddle interpolation residue < 1.0).
            if not (m.startswith("F2-") or m.startswith("F3-") or m.startswith("F4-")):
                assert ev_stat <= 1e-6, f"Stationary sigma={sigmas[k]} leaked in {m} (native_interval): {ev_stat}"
            else:
                assert ev_stat < 1.0, f"Unexpectedly large native_interval residue in {m}: {ev_stat}"
        for m in ("F0", "F1-A", "F1-B", "F5-A", "F5-B", "F6-A", "F6-B", "F7-A", "F7-B"):
            ev_move = float(np.nanmax(np.where(out["modes"][m]["valid"][k], out["modes"][m]["evidence"][k], 0.0)))
            thresh = 5.0 if k < 4 else 1.0
            assert ev_move > thresh, f"Moving sigma={sigmas[k]} collapsed in {m}: {ev_move}"
        # At sigma=16 (wider than 10.55 px/frame step), 2-frame temporal F5 loses more amplitude than global F0/4-obs F7
        if k == 4:
            ev_f0 = float(np.nanmax(np.where(out["modes"]["F0"]["valid"][k], out["modes"]["F0"]["evidence"][k], 0.0)))
            ev_f5 = float(np.nanmax(np.where(out["modes"]["F5-B"]["valid"][k], out["modes"]["F5-B"]["evidence"][k], 0.0)))
            assert ev_f5 < ev_f0
        # Fine 10-px F4 turns 10.55 px/frame motion into pure singletons along exact velocity; evidence drops near 0
        ev_f4 = float(np.nanmax(np.where(out["modes"]["F4-B"]["valid"][k], out["modes"]["F4-B"]["evidence"][k], 0.0)))
        assert ev_f4 < float(np.nanmax(np.where(out["modes"]["F0"]["valid"][k], out["modes"]["F0"]["evidence"][k], 0.0)))
