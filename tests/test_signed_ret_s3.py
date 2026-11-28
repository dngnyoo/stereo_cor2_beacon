r"""Unit tests for Signed RET-S3: Radial Cross-Correlation Lag Reliability and Sensitivity Analysis Engine.

Validates analytical behavior, directional sign conventions, dynamic window scaling,
edge cases, spatial coherence, and non-interference.
"""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest

from cme_pipeline.utils.geometry import circular_diff_deg
from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry
from experiments.ret_tracking.signed_evidence_s3_engine import (
    SUPPORT_WINDOW_DEFS,
    compute_directional_cross_correlation_s3,
    compute_pa_bin_correspondence_s3,
    compute_s3_observation_metrics,
    compute_s3_track_metrics,
    extract_s3_radial_profiles,
)


@pytest.fixture
def standard_grid() -> PolarGridGeometry:
    return PolarGridGeometry(sx=128.0, sy=128.0, n_r_bins=101, n_pa_bins=360, r_min_px=20.0, r_max_px=120.0)


def test_sign_convention_known_positive_shifts(standard_grid):
    """Test 1: Mathematical verification that delta* > 0 strictly denotes positive outward of negative."""
    r_bins = standard_grid.r_bins

    for shift in [5.0, 10.0, 20.0]:
        r_pos_center = 70.0
        r_neg_center = r_pos_center - shift  # negative is inward

        p_pos = np.exp(-0.5 * ((r_bins - r_pos_center) / 3.0) ** 2)
        p_neg = np.exp(-0.5 * ((r_bins - r_neg_center) / 3.0) ** 2)

        opt_lag, max_c, z_lag_c, c_gain, ov_frac, n_ov, is_bnd, is_amb, alt_lag = compute_directional_cross_correlation_s3(
            p_pos, p_neg, r_bins, lag_range_px=30
        )

        assert opt_lag is not None
        assert opt_lag == pytest.approx(shift, abs=1.0)
        assert max_c > 0.95
        assert c_gain > 0.0
        assert not is_bnd
        assert not is_amb


def test_sign_convention_known_negative_shifts(standard_grid):
    """Test 2: Mathematical verification that delta* < 0 strictly denotes positive inward of negative."""
    r_bins = standard_grid.r_bins

    for shift in [5.0, 10.0, 20.0]:
        r_pos_center = 50.0
        r_neg_center = r_pos_center + shift  # negative is outward

        p_pos = np.exp(-0.5 * ((r_bins - r_pos_center) / 3.0) ** 2)
        p_neg = np.exp(-0.5 * ((r_bins - r_neg_center) / 3.0) ** 2)

        opt_lag, max_c, z_lag_c, c_gain, ov_frac, n_ov, is_bnd, is_amb, alt_lag = compute_directional_cross_correlation_s3(
            p_pos, p_neg, r_bins, lag_range_px=30
        )

        assert opt_lag is not None
        assert opt_lag == pytest.approx(-shift, abs=1.0)
        assert max_c > 0.95
        assert not is_bnd


def test_zero_radial_separation(standard_grid):
    """Test 3: Exactly aligned profiles produce zero optimal lag and correlation 1.0."""
    r_bins = standard_grid.r_bins
    p_pos = np.exp(-0.5 * ((r_bins - 65.0) / 4.0) ** 2)
    p_neg = np.exp(-0.5 * ((r_bins - 65.0) / 4.0) ** 2)
    p_val = np.ones_like(r_bins, dtype=bool)

    metric = compute_pa_bin_correspondence_s3(
        pa_deg=90.0, p_pos=p_pos, p_neg=p_neg, p_val=p_val, r_bins=r_bins
    )

    assert metric.is_jointly_eligible
    assert metric.optimal_lag_px == pytest.approx(0.0, abs=1e-3)
    assert metric.max_correlation == pytest.approx(1.0, abs=1e-3)
    assert metric.zero_lag_correlation == pytest.approx(1.0, abs=1e-3)
    assert metric.correlation_gain == pytest.approx(0.0, abs=1e-3)
    assert metric.lag_ordering == "aligned"
    assert metric.peak_ordering == "aligned"


def test_unrelated_noise_profiles(standard_grid):
    """Test 4: Uncorrelated noise profiles yield low correlation."""
    np.random.seed(42)
    r_bins = standard_grid.r_bins
    p_pos = np.random.uniform(0.1, 0.4, size=len(r_bins))
    p_neg = np.random.uniform(0.1, 0.4, size=len(r_bins))

    opt_lag, max_c, z_lag_c, c_gain, ov_frac, n_ov, is_bnd, is_amb, alt_lag = compute_directional_cross_correlation_s3(
        p_pos, p_neg, r_bins, lag_range_px=25
    )

    if opt_lag is not None:
        # Cross-correlation of random uniform noise over ~60 bins should be low
        assert max_c < 0.60


def test_multiple_competing_radial_peaks(standard_grid):
    """Test 5: Competing peaks correctly trigger is_ambiguous flag."""
    r_bins = standard_grid.r_bins
    p_pos = np.exp(-0.5 * ((r_bins - 70.0) / 3.0) ** 2)
    # Two negative peaks: at 55 px (shift +15) and at 85 px (shift -15)
    p_neg = np.exp(-0.5 * ((r_bins - 55.0) / 3.0) ** 2) + 0.95 * np.exp(-0.5 * ((r_bins - 85.0) / 3.0) ** 2)

    opt_lag, max_c, z_lag_c, c_gain, ov_frac, n_ov, is_bnd, is_amb, alt_lag = compute_directional_cross_correlation_s3(
        p_pos, p_neg, r_bins, lag_range_px=30
    )

    assert opt_lag is not None
    assert is_amb, "Competing peaks must trigger is_ambiguous=True"
    assert alt_lag is not None


def test_radial_support_window_extraction(standard_grid):
    """Test 6: Slicing radial grid across W0, W10, W20, W25, W30, W40, and R1/R2 windows."""
    polar_pos = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32)
    polar_neg = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32)
    polar_val = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=bool)

    r_front = 70.0

    # W0: Full
    _, _, _, r_w0, b_w0 = extract_s3_radial_profiles(polar_pos, polar_neg, polar_val, standard_grid, r_front, "W0")
    assert len(r_w0) == standard_grid.n_r_bins

    # W10: Front +/- 10 px => [60, 80] px
    _, _, _, r_w10, b_w10 = extract_s3_radial_profiles(polar_pos, polar_neg, polar_val, standard_grid, r_front, "W10")
    assert b_w10[0] >= 59.5 and b_w10[1] <= 80.5
    assert len(r_w10) < len(r_w0)

    # W25: Front +/- 25 px => [45, 95] px
    _, _, _, r_w25, b_w25 = extract_s3_radial_profiles(polar_pos, polar_neg, polar_val, standard_grid, r_front, "W25")
    assert b_w25[0] >= 44.5 and b_w25[1] <= 95.5

    # R1_medium: [-45, +15] px => [25, 85] px
    _, _, _, r_r1m, b_r1m = extract_s3_radial_profiles(polar_pos, polar_neg, polar_val, standard_grid, r_front, "R1_medium")
    assert b_r1m[0] >= 24.5 and b_r1m[1] <= 85.5

    # Boundary clipping at outer FOV (e.g. r_front = 115 px)
    _, _, _, r_w40_clip, b_w40_clip = extract_s3_radial_profiles(polar_pos, polar_neg, polar_val, standard_grid, 115.0, "W40")
    assert b_w40_clip[1] <= standard_grid.r_max_px


def test_narrow_support_dynamic_overlap(standard_grid):
    """Test 7: Symmetric narrow window (W10, ~20 px total width) successfully computes cross correlation dynamically."""
    # Radial bins for W10: 21 bins (e.g. 60 to 80 px)
    r_bins_narrow = np.linspace(60.0, 80.0, 21)
    # Positive peak at 72 px, negative peak at 67 px (shift = +5 px)
    p_pos = np.exp(-0.5 * ((r_bins_narrow - 72.0) / 2.0) ** 2)
    p_neg = np.exp(-0.5 * ((r_bins_narrow - 67.0) / 2.0) ** 2)

    # With dynamic min_overlap_bins=None, it should adapt to narrow window instead of failing
    opt_lag, max_c, z_lag_c, c_gain, ov_frac, n_ov, is_bnd, is_amb, alt_lag = compute_directional_cross_correlation_s3(
        p_pos, p_neg, r_bins_narrow, lag_range_px=10, min_overlap_bins=None
    )

    assert opt_lag is not None
    assert opt_lag == pytest.approx(5.0, abs=1.0)
    assert max_c > 0.90


def test_spatial_continuity_and_longest_contiguous_run(standard_grid):
    """Test 8: Longest contiguous outward lag segment calculation along lobe."""
    polar_pos = np.zeros((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32)
    polar_neg = np.zeros((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32)
    polar_val = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=bool)

    # Lobe centered at CPA = 90 deg, width = 30 deg (PAs 75 to 105 deg)
    # Put outward shift (pos at 70, neg at 60) for PAs 80 to 95 (16 bins)
    for pa_idx in range(standard_grid.n_pa_bins):
        pa_val = float(standard_grid.pa_bins[pa_idx])
        if 80.0 <= pa_val <= 95.0:
            polar_pos[:, pa_idx] = np.exp(-0.5 * ((standard_grid.r_bins - 70.0) / 3.0) ** 2)
            polar_neg[:, pa_idx] = np.exp(-0.5 * ((standard_grid.r_bins - 60.0) / 3.0) ** 2)
        elif 75.0 <= pa_val < 80.0:
            # Negative shift (pos at 60, neg at 70)
            polar_pos[:, pa_idx] = np.exp(-0.5 * ((standard_grid.r_bins - 60.0) / 3.0) ** 2)
            polar_neg[:, pa_idx] = np.exp(-0.5 * ((standard_grid.r_bins - 70.0) / 3.0) ** 2)

    obs = compute_s3_observation_metrics(
        frame_idx=5,
        pair_number=6,
        timestamp="2010-12-12T02:00:00",
        track_id=10,
        status="confirmed",
        hits=5,
        missed_count=0,
        cpa_deg=90.0,
        r_front_px=75.0,
        pa_width_deg=30.0,
        polar_pos=polar_pos,
        polar_neg=polar_neg,
        polar_val=polar_val,
        grid=standard_grid,
        support_mode="W0",
    )

    assert obs.longest_contiguous_outward_bins == 16
    assert obs.longest_contiguous_outward_deg == pytest.approx(16.0, abs=1.0)
    assert obs.contiguous_outward_coverage_fraction > 0.50
    assert obs.spatial_lag_std_px == pytest.approx(0.0, abs=1e-2)


def test_fov_and_proximate_flags(standard_grid):
    """Test 9: Verify boundary flags for outer FOV and inner occulter proximity."""
    polar_pos = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32) * 0.5
    polar_neg = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=np.float32) * 0.5
    polar_val = np.ones((standard_grid.n_r_bins, standard_grid.n_pa_bins), dtype=bool)

    # Outer censored
    obs_out = compute_s3_observation_metrics(
        frame_idx=10, pair_number=11, timestamp="2010-12-12T05:00:00", track_id=1,
        status="confirmed", hits=10, missed_count=0, cpa_deg=45.0, r_front_px=118.5,
        pa_width_deg=15.0, polar_pos=polar_pos, polar_neg=polar_neg, polar_val=polar_val, grid=standard_grid
    )
    assert obs_out.is_outer_fov_censored
    assert not obs_out.is_inner_boundary_proximate

    # Inner proximate
    obs_in = compute_s3_observation_metrics(
        frame_idx=1, pair_number=2, timestamp="2010-12-12T00:30:00", track_id=2,
        status="tentative", hits=1, missed_count=0, cpa_deg=45.0, r_front_px=25.0,
        pa_width_deg=15.0, polar_pos=polar_pos, polar_neg=polar_neg, polar_val=polar_val, grid=standard_grid
    )
    assert not obs_in.is_outer_fov_censored
    assert obs_in.is_inner_boundary_proximate


def test_non_interference_with_reference():
    """Test 10: Non-interference check that RET-V2 and A5b reference paths remain intact."""
    root = Path(__file__).resolve().parents[1]
    v2_csv = root / "experiments/ret_tracking/results/ret_v2_elapsed_time/metrics/tracks_RET_V2.csv"
    assert v2_csv.exists(), "Reference RET-V2 tracking results must exist"

    a5b_path = Path("/home/aababc/stereo_cor2_a5b")
    assert a5b_path.exists(), "A5b reference directory must exist"
