import numpy as np
import pytest

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d23_static_synthetic import RADIUS, RSUN, UTC, V, sample
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d32_initial import fit_row, segments
from experiments.ret_tracking.d40_overlay import Overlay
from experiments.ret_tracking.d40b_static import (
    ESTIMATORS,
    compute_candidate_profile,
    compute_d40b_volumes_at_t,
    select_velocity_map,
)
from experiments.ret_tracking.d40b_synthetic import build_scenario


def _vol(p, mask, t=UTC):
    return compute_d40b_volumes_at_t(p, mask, RADIUS, t, len(t) - 1, np.arange(len(t)), V, RSUN, 3.0)


def test_maximum_static_exact_parity_with_holes():
    p, m = sample("mixed_pair", 500, UTC, 104.0, 2.0, 2.0, "mixed_pair")[:2]
    m[3:9, 55:65] = False
    pos = np.maximum(p, 0.0)
    ref = compute_d1f_volumes_at_t(pos, m, RADIUS, UTC, len(UTC) - 1, np.arange(len(UTC)), V, RSUN, 3.0)
    new = _vol(pos, m)
    np.testing.assert_array_equal(new["outward"].astype(np.float32), ref["s_out_neff"])
    np.testing.assert_array_equal(new["S0"].astype(np.float32), ref["s_stat_neff"])
    np.testing.assert_array_equal(new["rho_opt"], ref["rho_opt"])
    sel = select_velocity_map(new, "S0", m[-1].T, V, 1.0)
    ok = sel["valid"]
    ref_ok = np.isfinite(ref["d_neff"]) & (ref["n_valid"] > 0) & m[-1].T[..., None]
    idx = np.argmax(np.where(ref_ok, ref["d_neff"], -1e9), axis=-1)
    ref_ev = np.maximum(np.take_along_axis(ref["d_neff"], idx[..., None], axis=-1)[..., 0], 0.0)
    np.testing.assert_array_equal(sel["evidence"][ok], ref_ev[ok])


def test_percentile_ordering_and_p100_equals_s0():
    p, m = sample("mixed_pair", 500, UTC, 104.0, 2.0, 2.0, "mixed_pair")[:2]
    pos = np.maximum(p, 0.0)
    v = _vol(pos, m)
    fin = np.isfinite(v["S0"]) & np.isfinite(v["S4"])
    assert fin.any()
    assert np.all(v["S4"][fin] <= v["S3"][fin] + 1e-12)
    assert np.all(v["S3"][fin] <= v["S2"][fin] + 1e-12)
    assert np.all(v["S2"][fin] <= v["S1"][fin] + 1e-12)
    assert np.all(v["S1"][fin] <= v["S0"][fin] + 1e-12)


def test_median_across_radius_not_time_and_invalid_exclusion():
    # Static values constant in radius except one invalid hole and monotonic spatial trend
    t = np.arange(6) * 1800.0
    p = np.zeros((6, len(RADIUS), 1), dtype=np.float32)
    m = np.ones((6, len(RADIUS), 1), dtype=bool)
    # Ramp in radius, constant in time -> temporal median would equal local value, radial median differs!
    p[:, :, 0] = np.linspace(1.0, 10.0, len(RADIUS))[None, :]
    m[2, 40:50, 0] = False  # Invalid hole in historical frame
    v = compute_d40b_volumes_at_t(p, m, RADIUS, t, 5, np.arange(6), np.array([500.0]), RSUN, 3.0)
    prof = compute_candidate_profile(p, m, RADIUS, t, 5, np.arange(6), 0, 60, 500.0, RSUN, 3.0)
    # Invalid radii (indices 40..49) must be excluded from candidate profile, not zero-padded
    assert np.all((prof["candidate_radii"] < RADIUS[40] - 1e-6) | (prof["candidate_radii"] > RADIUS[49] + 1e-6))
    expected_med = float(np.percentile(prof["candidate_scores"], 50.0, method="linear"))
    assert v["S4"][0, 60, 0] == pytest.approx(expected_med, abs=1e-12)
    # Verify radial median differs from time-only local value at r_idx=60
    assert abs(v["S4"][0, 60, 0] - prof["local_static"]) > 0.5


def test_equal_single_and_zero_candidate_profiles():
    t = np.arange(4) * 1800.0
    p = np.full((4, len(RADIUS), 1), 3.5, dtype=np.float32)
    m = np.ones((4, len(RADIUS), 1), dtype=bool)
    v = compute_d40b_volumes_at_t(p, m, RADIUS, t, 3, np.arange(4), np.array([400.0]), RSUN, 3.0)
    # Equal-value profile -> P50..P100 all equal 3.5 * sqrt(n_eff)
    for k in ("S0", "S1", "S2", "S3", "S4", "S5", "S6"):
        assert v[k][0, 50, 0] == pytest.approx(v["S0"][0, 50, 0], abs=1e-12)

    # Single valid candidate: r=22.0 (idx=0) with fast speed so all earlier frames < 22 -> n_valid=1, cand_count=1
    v1 = compute_d40b_volumes_at_t(p, m, RADIUS, t, 3, np.arange(4), np.array([1500.0]), RSUN, 3.0)
    assert int(v1["candidate_count"][0, 0, 0]) == 1
    for k in ("S0", "S1", "S2", "S3", "S4", "S5", "S6"):
        assert v1[k][0, 0, 0] == pytest.approx(v1["outward"][0, 0, 0], abs=1e-12)

    # Zero valid candidates: all invalid
    m_empty = np.zeros_like(m)
    v0 = compute_d40b_volumes_at_t(p, m_empty, RADIUS, t, 3, np.arange(4), np.array([400.0]), RSUN, 3.0)
    for k in ("S0", "S1", "S2", "S3", "S4", "S5", "S6"):
        assert np.isnan(v0[k]).all()
    assert not select_velocity_map(v0, "S4", m_empty[-1].T, np.array([400.0]), 1.0)["valid"].any()


def test_local_static_unavailable_and_s6_fallback():
    t = np.arange(5) * 1800.0
    p = np.ones((5, len(RADIUS), 1), dtype=np.float32) * 2.0
    m = np.ones((5, len(RADIUS), 1), dtype=bool)
    r_idx = 50
    m[2, r_idx, 0] = False  # Current radius invalid in frame 2 (unavailable for matched support)
    v = compute_d40b_volumes_at_t(p, m, RADIUS, t, 4, np.arange(5), np.array([500.0]), RSUN, 3.0)
    assert not bool(v["local_available"][0, r_idx, 0])
    assert np.isnan(v["S5"][0, r_idx, 0])
    assert not select_velocity_map(v, "S5", m[-1].T, np.array([500.0]), 1.0)["valid"][0, r_idx]
    # S6 falls back explicitly to S4 when S5 unavailable and S4 valid
    assert bool(v["s6_fallback"][0, r_idx, 0])
    assert v["S6"][0, r_idx, 0] == pytest.approx(v["S4"][0, r_idx, 0], abs=1e-12)


def test_b2_first_observation_and_single_sample_ambiguity():
    t = np.arange(3) * 1800.0
    p = np.zeros((3, len(RADIUS), 1), dtype=np.float32)
    p[2, 2, 0] = 5.0  # r = 24 px only at final frame
    m = np.ones((3, len(RADIUS), 1), dtype=bool)
    v = compute_d40b_volumes_at_t(p, m, RADIUS, t, 2, np.arange(3), np.array([1500.0]), RSUN, 3.0)
    # Single-sample hypothesis -> O == B_m for S0..S6 -> full subtraction gives 0, B2 half gives 0.5*O, S7 gives O
    sel_full = select_velocity_map(v, "S4", m[-1].T, np.array([1500.0]), 1.0)
    sel_half = select_velocity_map(v, "S4", m[-1].T, np.array([1500.0]), 0.5)
    sel_s7 = select_velocity_map(v, "S7", m[-1].T, np.array([1500.0]), 1.0)
    assert sel_full["evidence"][0, 2] == 0.0
    assert sel_half["evidence"][0, 2] == pytest.approx(0.5 * v["outward"][0, 2, 0], rel=1e-6)
    assert sel_s7["evidence"][0, 2] == pytest.approx(v["outward"][0, 2, 0], rel=1e-6)


def test_source_radius_frozen_vs_reoptimized_and_normalization():
    t = np.arange(6) * 1800.0
    p = np.zeros((6, len(RADIUS), 1), dtype=np.float32)
    # Moving front at 400 km/s ending at r=75 (all 6 frames in FOV), plus bright static peak at r=45
    from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
    vp = float(kms_to_px_per_sec(400.0, RSUN))
    for i in range(6):
        rc = 75.0 + vp * (t[i] - t[-1])
        p[i, :, 0] += 3.0 * np.exp(-0.5 * ((RADIUS - rc) / 2.0) ** 2)
    obs_idx = int(np.argmin(np.abs(RADIUS - 45.0)))
    p[:, obs_idx, 0] += 6.0  # r = 45 px bright static obstacle
    m = np.ones((6, len(RADIUS), 1), dtype=bool)
    v_grid = np.array([200.0, 400.0, 1200.0])
    v = compute_d40b_volumes_at_t(p, m, RADIUS, t, 5, np.arange(6), v_grid, RSUN, 3.0)
    r_idx = int(np.argmin(np.abs(RADIUS - 75.0)))
    prof = compute_candidate_profile(p, m, RADIUS, t, 5, np.arange(6), 0, r_idx, 400.0, RSUN, 3.0)
    assert abs(prof["rho_opt"] - RADIUS[obs_idx]) <= 1.1
    # Verify exact N_eff normalization over valid samples
    w_exp = np.exp((t[prof["valid_indices"]] - t[-1]) / 10800.0)
    neff_expected = (w_exp.sum() ** 2) / (w_exp ** 2).sum()
    assert prof["n_eff"] == pytest.approx(neff_expected, rel=1e-6)
    # Frozen vs reoptimized: S0 may jump to 1200 km/s while S4 recovers 400 km/s
    s0 = select_velocity_map(v, "S0", m[-1].T, v_grid, 1.0)
    s4_reopt = select_velocity_map(v, "S4", m[-1].T, v_grid, 1.0)
    s4_frozen = select_velocity_map(v, "S4", m[-1].T, v_grid, 1.0, frozen_vel_idx=s0["vel_idx"])
    assert s4_reopt["evidence"][0, r_idx] >= s4_frozen["evidence"][0, r_idx] - 1e-6


def test_gaussian_ownership_conservation_and_overlay_causality():
    pa = np.arange(360.0)
    y = 40.0 * np.exp(-0.5 * ((pa - 45.0 + 180) % 360 - 180) ** 2 / 10.0 ** 2) + 2.0
    fit = fit_row(y, pa, cut=100)
    pk = np.asarray(fit["parameters"], dtype=float).reshape(-1, 3)[np.asarray(fit["keep"], bool)]
    w, bg, un = partition(pk, float(fit["background"]), y, pa)
    np.testing.assert_allclose(w.sum(0) + bg + un, 1.0, rtol=0, atol=1e-12)

    a = [dict(expired=[], objects=[]), dict(expired=[], objects=[dict(track=1, component=0, state="confirm", fit={"members": [[0, 0], [1, 0]]})]), dict(expired=[], objects=[])]
    assert Overlay(a, [0, 1, 2]).rows(1) == Overlay(a[:2], [0, 1]).rows(1)


def test_synthetic_stationary_vs_outward_controls():
    sc_stat = build_scenario("narrow_stationary_bright", "end_to_end")
    assert sc_stat["stationary"].any() and not sc_stat["true_cme"].any()
    sc_move = build_scenario("genuine_narrow_outward_cme", "end_to_end")
    assert sc_move["true_cme"].any()


def test_non_finite_candidate_exclusion():
    t = np.arange(5) * 1800.0
    p = np.linspace(1.0, 5.0, len(RADIUS))[None, :, None].repeat(5, axis=0).astype(np.float32)
    m = np.ones((5, len(RADIUS), 1), dtype=bool)
    p[2, 30, 0] = np.nan
    m[2, 30, 0] = True  # Even if mask wasn't cleared, non-finite sample must be excluded
    p[1, 35, 0] = np.inf
    v = compute_d40b_volumes_at_t(p, m, RADIUS, t, 4, np.arange(5), np.array([400.0]), RSUN, 3.0)
    assert np.isfinite(v["S0"][0, 60, 0])
    assert np.isfinite(v["S4"][0, 60, 0])
    assert v["S4"][0, 60, 0] <= v["S0"][0, 60, 0] + 1e-12


def test_focused_roi_inclusive_boundaries():
    from experiments.ret_tracking.d40b_audit import build_rois
    pa = np.arange(360.0)
    rois_syn = build_rois(pa, RADIUS)
    fb_syn = rois_syn["focused_box"]
    pa_sel = np.flatnonzero(fb_syn.any(axis=1))
    assert int(pa_sel[0]) == 40 and int(pa_sel[-1]) == 60
    assert int(fb_syn.sum()) == 21 * 21  # d23 synthetic RADIUS is 22..122 step 1.0

    rad_real = np.linspace(22.0, 122.5, 101)
    rois_real = build_rois(pa, rad_real)
    fb_real = rois_real["focused_box"]
    rad_sel = rad_real[fb_real.any(axis=0)]
    assert float(rad_sel.min()) >= 40.0 and float(rad_sel.max()) <= 60.0
    assert int(fb_real.sum()) == 21 * 20  # Real grid step 1.005: 40.09..59.185 px (20 bins)
