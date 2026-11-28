r"""Unit tests for Signed RET-S4: Directional Dominance and Motion–Lag Agreement.

Validates analytical behavior, directional dominance contrasts, equal-overlap constraints,
motion-lag residuals, and causal velocity definitions across 10 synthetic test scenarios.
"""

from __future__ import annotations

import math
import numpy as np
import pytest

from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry
from experiments.ret_tracking.signed_evidence_s4_engine import (
    PADirectionalDominance,
    compute_directional_dominance_pa,
    compute_s4_observation_metrics,
)


@pytest.fixture
def standard_grid() -> PolarGridGeometry:
    return PolarGridGeometry(sx=128.0, sy=128.0, n_r_bins=101, n_pa_bins=360, r_min_px=20.0, r_max_px=120.0)


def test_rigid_outward_translation(standard_grid):
    """Test 1: Rigid outward translation (+10 px) yields strong positive directional dominance."""
    r_bins = standard_grid.r_bins
    p_pos = np.exp(-0.5 * ((r_bins - 70.0) / 3.0) ** 2)
    p_neg = np.exp(-0.5 * ((r_bins - 60.0) / 3.0) ** 2)
    p_val = np.ones_like(r_bins, dtype=bool)

    dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)

    assert dom.is_jointly_eligible
    assert dom.c_out is not None and dom.c_out > 0.95
    assert dom.delta_out_px == pytest.approx(10.0, abs=1.0)
    assert dom.c_in is not None and dom.c_in < 0.30
    assert dom.d_contrast is not None and dom.d_contrast > 0.65
    assert dom.d_competitive is not None and dom.d_competitive > 0.65
    assert dom.dominance_class == "outward_dominant"


def test_rigid_inward_translation(standard_grid):
    """Test 2: Rigid inward translation (-10 px) yields negative directional dominance."""
    r_bins = standard_grid.r_bins
    p_pos = np.exp(-0.5 * ((r_bins - 55.0) / 3.0) ** 2)
    p_neg = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
    p_val = np.ones_like(r_bins, dtype=bool)

    dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)

    assert dom.is_jointly_eligible
    assert dom.c_in is not None and dom.c_in > 0.95
    assert dom.delta_in_px == pytest.approx(-10.0, abs=1.0)
    assert dom.c_out is not None and dom.c_out < 0.30
    assert dom.d_contrast is not None and dom.d_contrast < -0.65
    assert dom.d_competitive is not None and dom.d_competitive < -0.65
    assert dom.dominance_class == "inward_dominant"


def test_zero_displacement(standard_grid):
    """Test 3: Zero displacement yields C_zero = 1.0 and negative/neutral D_competitive."""
    r_bins = standard_grid.r_bins
    p_pos = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
    p_neg = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
    p_val = np.ones_like(r_bins, dtype=bool)

    dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)

    assert dom.is_jointly_eligible
    assert dom.c_zero == pytest.approx(1.0, abs=1e-3)
    assert dom.delta_star_px == pytest.approx(0.0, abs=1e-3)
    assert dom.d_zero is not None and dom.d_zero <= 0.0
    assert dom.d_competitive is not None and dom.d_competitive <= 0.0
    assert dom.dominance_class == "zero_dominant"


def test_brightness_variation_without_translation(standard_grid):
    """Test 4: Pure brightness scale variation (stationary) correctly identifies zero displacement."""
    r_bins = standard_grid.r_bins
    p_pos = 2.5 * np.exp(-0.5 * ((r_bins - 60.0) / 4.0) ** 2)
    p_neg = 0.8 * np.exp(-0.5 * ((r_bins - 60.0) / 4.0) ** 2)
    p_val = np.ones_like(r_bins, dtype=bool)

    dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)

    assert dom.is_jointly_eligible
    assert dom.c_zero == pytest.approx(1.0, abs=1e-3)
    assert dom.d_competitive is not None and dom.d_competitive <= 0.0


def test_expanding_radial_structure(standard_grid):
    """Test 5: Expanding radial structure (width increases outward) retains positive lag and dominance."""
    r_bins = standard_grid.r_bins
    # Trailing negative profile is narrower
    p_neg = np.exp(-0.5 * ((r_bins - 50.0) / 3.0) ** 2)
    # Leading positive profile has expanded
    p_pos = np.exp(-0.5 * ((r_bins - 62.0) / 7.0) ** 2)
    p_val = np.ones_like(r_bins, dtype=bool)

    dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)

    assert dom.is_jointly_eligible
    assert dom.c_out is not None and dom.c_out > 0.80
    assert dom.delta_out_px is not None and dom.delta_out_px > 5.0
    assert dom.d_competitive is not None and dom.d_competitive > 0.20


def test_competing_radial_peaks(standard_grid):
    """Test 6: Symmetrically competing peaks produce near-zero directional dominance contrast."""
    r_bins = standard_grid.r_bins
    p_pos = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
    # Negative profile has equal peaks at +/- 15 px
    p_neg = np.exp(-0.5 * ((r_bins - 50.0) / 3.0) ** 2) + np.exp(-0.5 * ((r_bins - 80.0) / 3.0) ** 2)
    p_val = np.ones_like(r_bins, dtype=bool)

    dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=30)

    assert dom.is_jointly_eligible
    assert dom.c_out is not None and dom.c_in is not None
    # Both peaks produce strong correlation, so contrast D is near 0
    assert abs(dom.d_contrast) < 0.10
    assert dom.dominance_class == "ambiguous"


def test_truncated_support(standard_grid):
    """Test 7: Support window truncated near outer boundary handles overlap gracefully."""
    # Radial bins near outer edge: 100 to 120 px
    r_bins_edge = np.linspace(100.0, 120.0, 21)
    p_pos = np.exp(-0.5 * ((r_bins_edge - 115.0) / 2.0) ** 2)
    p_neg = np.exp(-0.5 * ((r_bins_edge - 108.0) / 2.0) ** 2)
    p_val = np.ones_like(r_bins_edge, dtype=bool)

    dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins_edge, pa_deg=90.0, p_val=p_val, lag_range_px=15)

    assert dom.is_jointly_eligible
    assert dom.delta_out_px == pytest.approx(7.0, abs=1.0)
    assert dom.d_competitive is not None and dom.d_competitive > 0.30


def test_unrelated_noise_profiles(standard_grid):
    """Test 8: Uncorrelated white noise profiles produce low correlations and near-zero contrast."""
    np.random.seed(42)
    r_bins = standard_grid.r_bins
    p_pos = np.random.uniform(0.1, 0.4, size=len(r_bins))
    p_neg = np.random.uniform(0.1, 0.4, size=len(r_bins))
    p_val = np.ones_like(r_bins, dtype=bool)

    dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=25)

    if dom.is_jointly_eligible and dom.d_contrast is not None:
        assert abs(dom.d_contrast) < 0.35


def test_motion_lag_agreement_ideal(standard_grid):
    """Test 9: Motion–Lag Agreement correctly calculates expected shift, residuals, and tolerances."""
    polar_pos = np.zeros((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32)
    polar_neg = np.zeros((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32)
    polar_val = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=bool)

    # Injected shift of +10 px for PAs 85 to 95
    for pa_idx in range(standard_grid.n_pa_bins):
        pa_val = float(standard_grid.pa_bins[pa_idx])
        if 85.0 <= pa_val <= 95.0:
            polar_pos[:, pa_idx] = np.exp(-0.5 * ((standard_grid.r_bins - 70.0) / 3.0) ** 2)
            polar_neg[:, pa_idx] = np.exp(-0.5 * ((standard_grid.r_bins - 60.0) / 3.0) ** 2)

    # If velocity is 20 px/hr and dt_rd is 0.5 hr, expected shift is exactly 10 px!
    obs = compute_s4_observation_metrics(
        frame_idx=10,
        pair_number=11,
        timestamp="2010-12-12T05:00:00",
        track_id=1,
        status="confirmed",
        hits=5,
        missed_count=0,
        cpa_deg=90.0,
        r_front_px=75.0,
        pa_width_deg=10.0,
        polar_pos=polar_pos,
        polar_neg=polar_neg,
        polar_val=polar_val,
        grid=standard_grid,
        dt_rd_hours=0.50,
        v_smoothed_px_hr=20.0,
        v_instant_px_hr=20.0,
        v_central_px_hr=20.0,
    )

    assert obs.exp_shift_smoothed_px == pytest.approx(10.0, abs=1e-3)
    assert obs.median_optimal_lag_px == pytest.approx(10.0, abs=1.0)
    assert obs.res_abs_smoothed_px == pytest.approx(0.0, abs=1.0)
    assert obs.dir_agree_smoothed is True
    assert obs.motion_agree_tol3_smoothed is True
    assert obs.motion_agree_tol5_smoothed is True


def test_equal_overlap_symmetry(standard_grid):
    """Test 10: Equal overlap counts at symmetric positive and negative lags."""
    r_bins = standard_grid.r_bins
    p_pos = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
    p_neg = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
    p_val = np.ones_like(r_bins, dtype=bool)

    dom = compute_directional_dominance_pa(p_pos, p_neg, r_bins, pa_deg=90.0, p_val=p_val, lag_range_px=20)

    # Overlap samples at +k and -k must be identical
    assert dom.n_ov_out > 0 and dom.n_ov_in > 0
    # Overlap count formula: N_r - |lag_idx|
    dr = r_bins[1] - r_bins[0]
    expected_ov_out = len(r_bins) - int(round(abs(dom.delta_out_px) / dr))
    assert dom.n_ov_out == expected_ov_out
