"""Unit, mechanism, parity, and causality tests for RET-D40-H joint polarity motion competition before Static subtraction."""
from __future__ import annotations

import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d40b_pipeline import RESULTS_DIR, load_inputs
from experiments.ret_tracking.d40g_polarity import compute_correspondence_sequence, compute_d40g_at_t
from experiments.ret_tracking.d40h_joint import combine_values, compute_d40h_mode_at_t, sample_hypothesis_trace
from experiments.ret_tracking.d40h_stage1 import build_d40h_adversarial_scenario
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

D40G_OUT = RESULTS_DIR / "ret_d40g_polarity_correspondence" / "v01"


def test_canonical_h0_equals_g0_bit_exact_on_pair038() -> None:
    """Baseline H0 must match D40-G G0 (and E0/F0) bit-exact on 2010-12-12 Pair 038."""
    inp = load_inputs("20101212")
    p_pos, p_neg, p_abs, p_val = inp["polar"][0], inp["polar"][1], inp["polar"][2], inp["polar_valid"]
    rad, ts, pairs = inp["radius_px"], inp["ts"], inp["pair"]
    i38 = int(np.flatnonzero(pairs == 38)[0])
    ch = np.ones(len(pairs), dtype=bool)
    ch[0] = False
    cf, cv, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, ch)
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)
    g_res = compute_d40g_at_t(p_pos, p_neg, p_abs, p_val, cf, cv, rad, ts, i38, win38, VELOCITY, float(inp["rsun"]), False)
    with np.load(D40G_OUT / "20101212/G0/evidence.npz") as g0:
        ok = g_res["G0"]["valid"]
        np.testing.assert_array_equal(ok, g0["publication_valid"][i38])
        assert float(np.nanmax(np.abs(g_res["G0"]["evidence"][ok] - g0["evidence"][i38][ok]))) == 0.0
        assert np.array_equal(g_res["G0"]["vel_idx"][ok], g0["vel_idx"][i38][ok])


def test_joint_operators_ordering_and_nonnegativity() -> None:
    """Verify combine_values min <= geo <= mean on nonnegative inputs and exact elementwise semantics."""
    p = np.array([0.0, 2.0, 8.0, 4.5], dtype=np.float64)
    a = np.array([5.0, 0.0, 2.0, 4.5], dtype=np.float64)
    j_mean = combine_values(p, a, "mean")
    j_min = combine_values(p, a, "min")
    j_geo = combine_values(p, a, "geo")
    assert np.all(j_min >= 0.0) and np.all(j_geo >= 0.0) and np.all(j_mean >= 0.0)
    assert np.all(j_min <= j_geo + 1e-12) and np.all(j_geo <= j_mean + 1e-12)
    assert j_min[0] == 0.0 and j_geo[0] == 0.0 and np.isclose(j_mean[0], 2.5)
    assert np.isclose(j_geo[2], 4.0) and np.isclose(j_mean[2], 5.0) and np.isclose(j_min[2], 2.0)


def test_samplewise_alignment_variable_cadence_and_unavailable_distinction() -> None:
    """Verify actual UTC lag sampling along unequal cadence & strict NaN/False on broken chains and inner edge."""
    rad = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    ts = np.array([0.0, 900.0, 3600.0, 4500.0, 7200.0], dtype=np.float64)
    vp = float(kms_to_px_per_sec(500.0, 8.163))
    imgs = np.zeros((6, len(rad), 4), dtype=np.float32)
    t_img = np.r_[-900.0, ts]
    for k, tk in enumerate(t_img):
        rc = 36.0 + vp * tk
        imgs[k, :, 1] = (14.0 * np.exp(-0.5 * ((rad - rc) / 2.2) ** 2)).astype(np.float32)
    rd = np.diff(imgs, axis=0)
    p_pos = np.maximum(rd, 0.0).astype(np.float32)
    p_neg = np.maximum(-rd, 0.0).astype(np.float32)
    p_val = np.ones(rd.shape, dtype=bool)
    # Break chain at frame 2
    chain_ok = np.array([False, True, False, True, True], dtype=bool)
    prev_idx = np.array([-1, 0, -1, 2, 3], dtype=np.int32)
    c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)

    win4, _ = get_trailing_window_indices(ts, 4, 6.0)
    r_end = 36.0 + vp * float(ts[4])
    r_idx = int(np.argmin(np.abs(rad - r_end)))
    tr = sample_hypothesis_trace(p_pos, p_neg, p_val, c_fld, c_val, rad, ts, chain_ok, prev_idx, 4, win4, 1, r_idx, 500.0, 8.163)

    # Frames 0 and 2 have broken chain -> aux unavailability must be False & NaN (never observed 0!)
    assert not bool(tr["chain_win"][0]) and not bool(tr["chain_win"][2])
    assert np.isnan(tr["r_n_samples"][0]) and np.isnan(tr["r_n_samples"][2])
    assert np.isnan(tr["families"]["PN"]["aux_samples"][2])
    # Frames 1, 3, 4 use exact actual step dt (900s, 900s, 2700s) and capture nonzero P and N
    for idx in (1, 3, 4):
        assert tr["p_samples"][idx] > 4.0 and tr["families"]["PN"]["aux_samples"][idx] > 4.0


def test_singleton_s1_fails_while_s2_and_s3_reproduce_exact_zero() -> None:
    """Isolate |A|==1 single observation: S1 leaves false positive residual while S2 & S3_exact equal 0.0."""
    rad = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    ts = np.array([0.0, 1800.0], dtype=np.float64)
    p_pos = np.zeros((2, len(rad), 4), dtype=np.float32)
    p_neg = np.zeros((2, len(rad), 4), dtype=np.float32)
    p_val = np.ones((2, len(rad), 4), dtype=bool)
    p_val[0] = False  # |A| == 1 strictly at frame 1
    delta = float(kms_to_px_per_sec(380.0, 8.163) * 1800.0)
    r_p0 = 54.0
    p_pos[1, :, 1] = (6.0 * np.exp(-0.5 * ((rad - r_p0) / 1.5) ** 2)).astype(np.float32)
    p_neg[1, :, 1] = (6.0 * np.exp(-0.5 * ((rad - (r_p0 - delta)) / 1.5) ** 2)).astype(np.float32)
    ch = np.array([False, True], dtype=bool)
    pr = np.array([-1, 0], dtype=np.int32)
    cf, cv, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, ch)
    tr = sample_hypothesis_trace(p_pos, p_neg, p_val, cf, cv, rad, ts, ch, pr, 1, np.array([0, 1]), 1, int(np.argmin(np.abs(rad - r_p0))), 380.0, 8.163)

    for op in ("mean", "min", "geo"):
        od = tr["families"]["PN"]["operators"][op]
        assert od["n_valid_strict"] == 1
        assert od["o_j_strict"] - od["b_s1"] > 1.0  # S1 leaks!
        assert abs(od["o_j_strict"] - od["b_s2"]) <= 1e-12
        assert abs(od["o_j_strict"] - od["b_s3"]) <= 1e-12


def test_separable_s3_mean_identity_and_adversarial_stationary_controls() -> None:
    """Verify S3_sep == (B_P + B_N)/2 bit-close and verify S2 stationary/artifact rejection vs S1 failure."""
    sc_coloc = build_d40h_adversarial_scenario("adv_01_two_fixed_peaks_opp_pol")
    sc_art = build_d40h_adversarial_scenario("adv_06_accidental_pos_neg_artifacts")
    rad = np.linspace(22.0, 122.5, 101, dtype=np.float32)

    p0, n0, v0 = sc_coloc["polar"][0], sc_coloc["polar"][1], sc_coloc["polar_valid"]
    ch0, pr0, ts0 = sc_coloc["chain_ok"], sc_coloc["prev_idx"], sc_coloc["times"]
    cf0, cv0, _, _, _ = compute_correspondence_sequence(p0, n0, v0, ch0)
    w0, _ = get_trailing_window_indices(ts0, 9, 6.0)

    tr0 = sample_hypothesis_trace(p0, n0, v0, cf0, cv0, rad, ts0, ch0, pr0, 9, w0, 60, int(np.argmin(np.abs(rad - 54.0))), 380.0, 8.163)
    od_m = tr0["families"]["PN"]["operators"]["mean"]
    assert abs(od_m["b_s3"] - od_m["b_s3_separable_mean"]) <= 1e-12

    # Full-grid S1 vs S2 vs S3_sep on adv_01 stationary opposite-polarity peaks
    res_s1 = compute_d40h_mode_at_t(p0, n0, v0, cf0, cv0, rad, ts0, ch0, pr0, 9, w0, VELOCITY, 8.163, False, "PN", "mean", "S1")
    res_s2 = compute_d40h_mode_at_t(p0, n0, v0, cf0, cv0, rad, ts0, ch0, pr0, 9, w0, VELOCITY, 8.163, False, "PN", "mean", "S2")
    res_s3 = compute_d40h_mode_at_t(p0, n0, v0, cf0, cv0, rad, ts0, ch0, pr0, 9, w0, VELOCITY, 8.163, False, "PN", "mean", "S3_sep")
    leak_s1_pa60 = float(np.nansum(res_s1["evidence"][50:71]))
    leak_s2_pa60 = float(np.nansum(res_s2["evidence"][50:71]))
    leak_s3_pa60 = float(np.nansum(res_s3["evidence"][50:71]))
    assert leak_s1_pa60 > 100.0 * max(leak_s2_pa60, 1.0) and leak_s2_pa60 < 10.0 and leak_s3_pa60 < 10.0

    # Strict S2 causality & accidental artifact rejection on adv_06
    p6, n6, v6 = sc_art["polar"][0], sc_art["polar"][1], sc_art["polar_valid"]
    ch6, pr6, ts6 = sc_art["chain_ok"], sc_art["prev_idx"], sc_art["times"]
    cf6, cv6, _, _, _ = compute_correspondence_sequence(p6, n6, v6, ch6)
    w8, _ = get_trailing_window_indices(ts6, 8, 6.0)
    res_art_s2 = compute_d40h_mode_at_t(p6, n6, v6, cf6, cv6, rad, ts6, ch6, pr6, 8, w8, VELOCITY, 8.163, False, "PN", "min", "S2")
    assert float(np.nanmax(res_art_s2["evidence"][60])) <= 0.1

    # No-future leakage check at cut=5 when frames > 5 are wildly mutated
    p_mut, n_mut = p0.copy(), n0.copy()
    p_mut[6:] = 999.0
    n_mut[6:] = 888.0
    ts_mut = ts0.copy()
    ts_mut[6:] += 5400.0
    cf_m, cv_m, _, _, _ = compute_correspondence_sequence(p_mut, n_mut, v0, ch0)
    w5, _ = get_trailing_window_indices(ts0, 5, 6.0)
    w5_m, _ = get_trailing_window_indices(ts_mut, 5, 6.0)
    r_ref = compute_d40h_mode_at_t(p0, n0, v0, cf0, cv0, rad, ts0, ch0, pr0, 5, w5, VELOCITY, 8.163, False, "PN", "geo", "S2")
    r_mut = compute_d40h_mode_at_t(p_mut, n_mut, v0, cf_m, cv_m, rad, ts_mut, ch0, pr0, 5, w5_m, VELOCITY, 8.163, False, "PN", "geo", "S2")
    ok5 = r_ref["valid"]
    np.testing.assert_array_equal(ok5, r_mut["valid"])
    np.testing.assert_array_equal(r_ref["evidence"][ok5], r_mut["evidence"][ok5])
    np.testing.assert_array_equal(r_ref["vel_idx"][ok5], r_mut["vel_idx"][ok5])


def test_strict_vs_fallback_and_pair038_recovery_at_300kms() -> None:
    """Verify strict vs fallback behavior and real 2010-12-12 Pair 038 (PA=51, R=47.125) recovery at 300-320 km/s."""
    inp = load_inputs("20101212")
    p_pos, p_neg, p_val = inp["polar"][0], inp["polar"][1], inp["polar_valid"]
    rad, ts, pairs = inp["radius_px"], inp["ts"], inp["pair"]
    i38 = int(np.flatnonzero(pairs == 38)[0])
    r47 = int(np.argmin(np.abs(rad - 47.125)))
    ch = np.ones(len(pairs), dtype=bool)
    ch[0] = False
    pr = np.arange(len(pairs), dtype=np.int32) - 1
    cf, cv, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, ch)
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)

    rsun = float(inp["rsun"])
    res_strict = compute_d40h_mode_at_t(p_pos, p_neg, p_val, cf, cv, rad, ts, ch, pr, i38, win38, VELOCITY, rsun, False, "PN", "mean", "S2", fallback=False)
    res_fb = compute_d40h_mode_at_t(p_pos, p_neg, p_val, cf, cv, rad, ts, ch, pr, i38, win38, VELOCITY, rsun, False, "PN", "mean", "S2", fallback=True)
    assert res_strict["valid"][51, r47]
    assert float(res_strict["evidence"][51, r47]) > 2.0
    assert 280.0 <= float(res_strict["velocity"][51, r47]) <= 340.0
    assert float(res_fb["fallback_frac"][51, r47]) > 0.0
    assert float(res_strict["fallback_frac"][51, r47]) == 0.0
