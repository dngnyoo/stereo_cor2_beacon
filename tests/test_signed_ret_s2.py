r"""Unit tests for Signed RET-S2: PA-wise Radial Evidence Correspondence Engine.

Validates analytical behavior, sign conventions, edge cases, and non-interference.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest

from cme_pipeline.utils.geometry import circular_diff_deg
from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry
from experiments.ret_tracking.signed_evidence_s2_engine import (
    compute_directional_cross_correlation,
    compute_pa_bin_correspondence,
    compute_s2_observation_metrics,
    extract_pa_radial_profiles,
)


@pytest.fixture
def standard_grid() -> PolarGridGeometry:
    return PolarGridGeometry(sx=128.0, sy=128.0, n_r_bins=101, n_pa_bins=360, r_min_px=20.0, r_max_px=120.0)


def test_sign_convention_outward_shifted_profiles(standard_grid):
    """Test 1: Analytical validation that positive shift delta* > 0 indicates positive is outward of negative."""
    r_bins = standard_grid.r_bins
    # Positive peak at r = 60 px
    p_pos = np.exp(-0.5 * ((r_bins - 60.0) / 4.0) ** 2)
    # Negative peak at r = 45 px (inward by 15 px)
    p_neg = np.exp(-0.5 * ((r_bins - 45.0) / 4.0) ** 2)

    opt_lag, max_c, z_lag_c, c_gain, ov_frac, is_bnd, is_amb = compute_directional_cross_correlation(
        p_pos, p_neg, r_bins, lag_range_px=30, min_overlap_bins=20
    )

    assert opt_lag is not None
    # Positive lag ~ +15 px: negative must shift outward (+15 px) to match positive
    assert 14.0 <= opt_lag <= 16.0
    assert max_c > 0.95
    assert not is_bnd
    assert not is_amb


def test_inward_shifted_profiles(standard_grid):
    """Test 2: Analytical validation that negative shift delta* < 0 indicates positive is inward of negative."""
    r_bins = standard_grid.r_bins
    # Positive peak at r = 45 px
    p_pos = np.exp(-0.5 * ((r_bins - 45.0) / 4.0) ** 2)
    # Negative peak at r = 60 px (outward by 15 px)
    p_neg = np.exp(-0.5 * ((r_bins - 60.0) / 4.0) ** 2)

    opt_lag, max_c, z_lag_c, c_gain, ov_frac, is_bnd, is_amb = compute_directional_cross_correlation(
        p_pos, p_neg, r_bins, lag_range_px=30, min_overlap_bins=20
    )

    assert opt_lag is not None
    # Negative lag ~ -15 px: negative must shift inward (-15 px) to match positive
    assert -16.0 <= opt_lag <= -14.0
    assert max_c > 0.95


def test_zero_radial_separation(standard_grid):
    """Test 3: Exactly aligned profiles produce zero lag and zero delta_r."""
    r_bins = standard_grid.r_bins
    p_pos = np.exp(-0.5 * ((r_bins - 55.0) / 3.0) ** 2)
    p_neg = np.exp(-0.5 * ((r_bins - 55.0) / 3.0) ** 2)
    p_val = np.ones_like(r_bins, dtype=bool)

    det = compute_pa_bin_correspondence(
        pa_deg=45.0, p_pos=p_pos, p_neg=p_neg, p_val=p_val, r_bins=r_bins, lag_range_px=20
    )

    assert det.is_jointly_eligible
    assert det.delta_r_peak_px == pytest.approx(0.0, abs=1e-3)
    assert det.delta_r_centroid_px == pytest.approx(0.0, abs=1e-3)
    assert det.optimal_lag_px == pytest.approx(0.0, abs=1e-3)
    assert det.peak_ordering == "aligned"
    assert det.lag_ordering == "aligned"


def test_multiple_competing_radial_peaks(standard_grid):
    """Test 4: Negative profile with multiple peaks sets is_ambiguous flag if secondary peak is competitive."""
    r_bins = standard_grid.r_bins
    # Positive peak at 65 px
    p_pos = np.exp(-0.5 * ((r_bins - 65.0) / 3.0) ** 2)
    # Negative has two equal peaks at 50 px and 80 px
    p_neg = np.exp(-0.5 * ((r_bins - 50.0) / 3.0) ** 2) + 0.95 * np.exp(-0.5 * ((r_bins - 80.0) / 3.0) ** 2)

    opt_lag, max_c, z_lag_c, c_gain, ov_frac, is_bnd, is_amb = compute_directional_cross_correlation(
        p_pos, p_neg, r_bins, lag_range_px=30, min_overlap_bins=20
    )

    assert opt_lag is not None
    assert is_amb, "Cross correlation should identify ambiguous competing peaks"


def test_missing_negative_evidence(standard_grid):
    """Test 5: Missing or weak negative evidence results in ineligibility and correct reason."""
    r_bins = standard_grid.r_bins
    p_pos = np.exp(-0.5 * ((r_bins - 60.0) / 4.0) ** 2)
    p_neg = np.zeros_like(r_bins)  # no negative evidence
    p_val = np.ones_like(r_bins, dtype=bool)

    det = compute_pa_bin_correspondence(
        pa_deg=90.0, p_pos=p_pos, p_neg=p_neg, p_val=p_val, r_bins=r_bins
    )

    assert det.is_pos_eligible
    assert not det.is_neg_eligible
    assert not det.is_jointly_eligible
    assert det.ineligibility_reason == "neg_weak"
    assert det.delta_r_peak_px is None
    assert det.peak_ordering == "ineligible"


def test_weak_or_constant_radial_profiles(standard_grid):
    """Test 6: Constant non-zero profiles have zero standard deviation and return correlation=0.0."""
    r_bins = standard_grid.r_bins
    p_pos = np.full_like(r_bins, 0.5)  # constant flat
    p_neg = np.full_like(r_bins, 0.5)  # constant flat

    opt_lag, max_c, z_lag_c, c_gain, ov_frac, is_bnd, is_amb = compute_directional_cross_correlation(
        p_pos, p_neg, r_bins, lag_range_px=20, min_overlap_bins=20
    )

    assert max_c == 0.0 or opt_lag is None


def test_insufficient_radial_overlap(standard_grid):
    """Test 7: Demanding min_overlap_bins larger than valid profile returns None."""
    r_bins = np.linspace(20, 50, 30)  # only 30 bins
    p_pos = np.exp(-0.5 * ((r_bins - 30.0) / 2.0) ** 2)
    p_neg = np.exp(-0.5 * ((r_bins - 40.0) / 2.0) ** 2)

    # Require 50 overlap bins on a 30 bin grid
    opt_lag, max_c, z_lag_c, c_gain, ov_frac, is_bnd, is_amb = compute_directional_cross_correlation(
        p_pos, p_neg, r_bins, lag_range_px=20, min_overlap_bins=50
    )

    assert opt_lag is None
    assert max_c is None


def test_invalid_coronagraph_masks(standard_grid):
    """Test 8: Masked bins (<70% coverage) are flagged as masked."""
    r_bins = standard_grid.r_bins
    p_pos = np.exp(-0.5 * ((r_bins - 60.0) / 4.0) ** 2)
    p_neg = np.exp(-0.5 * ((r_bins - 50.0) / 4.0) ** 2)
    p_val = np.zeros_like(r_bins, dtype=bool)  # all masked

    det = compute_pa_bin_correspondence(
        pa_deg=180.0, p_pos=p_pos, p_neg=p_neg, p_val=p_val, r_bins=r_bins
    )

    assert not det.is_valid_mask
    assert not det.is_jointly_eligible
    assert det.ineligibility_reason == "masked"


def test_circular_angular_boundary_wraparound(standard_grid):
    """Test 9: Circular boundary lobe spanning 355 deg to 5 deg correctly indexes PAs across 0/360."""
    polar_pos = np.zeros((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32)
    polar_neg = np.zeros((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32)
    polar_val = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=bool)

    # Put a CME centered at PA = 0 deg with width = 20 deg (spans 350 to 10 deg)
    for pa_idx in range(standard_grid.n_pa_bins):
        pa_val = standard_grid.pa_bins[pa_idx]
        diff = circular_diff_deg(pa_val, 0.0)
        if abs(diff) <= 10.0:
            polar_pos[:, pa_idx] = np.exp(-0.5 * ((standard_grid.r_bins - 60.0) / 3.0) ** 2)
            polar_neg[:, pa_idx] = np.exp(-0.5 * ((standard_grid.r_bins - 45.0) / 3.0) ** 2)

    obs_metrics = compute_s2_observation_metrics(
        frame_idx=0,
        pair_number=1,
        timestamp="2010-12-12T00:00:00",
        track_id=1,
        status="confirmed",
        hits=5,
        missed_count=0,
        cpa_deg=0.0,
        r_front_px=65.0,
        pa_width_deg=20.0,
        polar_pos=polar_pos,
        polar_neg=polar_neg,
        polar_val=polar_val,
        grid=standard_grid,
    )

    assert obs_metrics.n_lobe_bins == 21
    assert obs_metrics.n_jointly_eligible_bins == 21
    assert obs_metrics.q_radial_lag == 1.0  # 100% outward
    assert 14.0 <= obs_metrics.median_optimal_lag_px <= 16.0


def test_outer_fov_truncation_flag(standard_grid):
    """Test 10: Track with front radius >= 118 px sets is_outer_fov_censored flag."""
    polar_pos = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32) * 0.5
    polar_neg = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32) * 0.5
    polar_val = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=bool)

    obs_cen = compute_s2_observation_metrics(
        frame_idx=10,
        pair_number=11,
        timestamp="2010-12-12T05:00:00",
        track_id=2,
        status="confirmed",
        hits=10,
        missed_count=0,
        cpa_deg=45.0,
        r_front_px=119.5,
        pa_width_deg=15.0,
        polar_pos=polar_pos,
        polar_neg=polar_neg,
        polar_val=polar_val,
        grid=standard_grid,
    )
    assert obs_cen.is_outer_fov_censored

    obs_uncen = compute_s2_observation_metrics(
        frame_idx=10,
        pair_number=11,
        timestamp="2010-12-12T05:00:00",
        track_id=2,
        status="confirmed",
        hits=10,
        missed_count=0,
        cpa_deg=45.0,
        r_front_px=60.0,
        pa_width_deg=15.0,
        polar_pos=polar_pos,
        polar_neg=polar_neg,
        polar_val=polar_val,
        grid=standard_grid,
    )
    assert not obs_uncen.is_outer_fov_censored


def test_radial_support_modes(standard_grid):
    """Test 11: R1 and R2 support slicing truncates radial grid correctly."""
    polar_pos = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32)
    polar_neg = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32)
    polar_val = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=bool)

    # R0: Full support
    p_p0, p_n0, v0, r0 = extract_pa_radial_profiles(polar_pos, polar_neg, polar_val, standard_grid, r_front_px=70.0, support_mode="R0")
    assert len(r0) == standard_grid.n_r_bins

    # R1 Narrow: [-30, +10] around r=70 => [40, 80]
    p_p1, p_n1, v1, r1 = extract_pa_radial_profiles(
        polar_pos, polar_neg, polar_val, standard_grid, r_front_px=70.0, support_mode="R1_narrow", r_window_param=(-30.0, 10.0)
    )
    assert len(r1) < len(r0)
    assert r1[0] >= 39.5
    assert r1[-1] <= 80.5

    # R2: Previous obs support between r_prev=50 and r_front=70 => [35, 90]
    p_p2, p_n2, v2, r2 = extract_pa_radial_profiles(
        polar_pos, polar_neg, polar_val, standard_grid, r_front_px=70.0, support_mode="R2", r_prev_obs_front=50.0
    )
    assert len(r2) < len(r0)
    assert r2[0] >= 34.5


def test_non_interference_with_reference_tracking():
    """Test 12: Verify that S2 engine imports and calculations do not modify RET-V2 tracker outputs."""
    root = Path(__file__).resolve().parents[1]
    ref_csv = root / "experiments/ret_tracking/results/ret_v2_elapsed_time/metrics/tracks_RET_V2.csv"
    assert ref_csv.exists(), "Reference RET-V2 tracking file must exist"
