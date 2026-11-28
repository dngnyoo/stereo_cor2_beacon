r"""Unit and Diagnostic Validation Suite for Signed Radial Evidence Extraction.

Tests:
1. Positive/negative evidence separation from standardized signed maps.
2. Validity mask preservation across spatial spreading and polar sampling.
3. Algebraic symmetry between positive and negative evidence pipelines.
4. Polar grid sampling alignment for signed evidence.
5. Radial accumulation and ray support normalization.
6. Track-conditioned signed diagnostics (radial separation, centroid, peaks).
7. Graceful handling of weak or absent negative evidence.
8. Multimodal negative radial evidence detection.
9. Circular angular peak difference across coordinate wraps.
10. Non-interference verification with RET-V2 tracking engine.
"""

from datetime import datetime, timedelta
import numpy as np
import pytest

from experiments.ret_tracking.ret_evidence_engine import (
    PolarGridGeometry,
    compute_pixel_evidence,
    apply_spatial_gaussian_spreading,
)
from experiments.ret_tracking.ret_tracker import (
    RETConfig,
    RadialEvidenceTracker,
)
from experiments.ret_tracking.signed_evidence_engine import (
    compute_signed_pixel_evidence,
    sample_signed_polar_evidence,
    accumulate_signed_radial_evidence,
    extract_track_signed_diagnostics,
)


@pytest.fixture
def test_grid():
    return PolarGridGeometry(sx=128.0, sy=128.0)


# Test 1: Positive/negative evidence separation
def test_1_positive_negative_evidence_separation():
    z_map = np.array([
        [ 3.0, -2.5,  0.0],
        [-1.0,  4.5, -3.0],
        [ 0.5,  0.0, -0.5],
    ], dtype=np.float32)
    mask = np.ones_like(z_map, dtype=bool)

    ev_pos, ev_neg, spread_pos, spread_neg = compute_signed_pixel_evidence(z_map, mask, sigma_s=0.0)

    # Check positive evidence
    np.testing.assert_allclose(ev_pos, np.maximum(0.0, z_map))
    assert np.all(ev_pos >= 0.0)
    assert ev_pos[0, 1] == 0.0  # -2.5 clamped to 0
    assert ev_pos[1, 0] == 0.0  # -1.0 clamped to 0

    # Check negative evidence
    np.testing.assert_allclose(ev_neg, np.maximum(0.0, -z_map))
    assert np.all(ev_neg >= 0.0)
    assert ev_neg[0, 0] == 0.0  # +3.0 clamped to 0
    assert ev_neg[0, 1] == 2.5  # -2.5 becomes +2.5
    assert ev_neg[1, 1] == 0.0  # +4.5 clamped to 0


# Test 2: Validity mask preservation
def test_2_valid_mask_preservation():
    z_map = np.random.normal(0.0, 2.0, (64, 64)).astype(np.float32)
    mask = np.zeros((64, 64), dtype=bool)
    mask[16:48, 16:48] = True  # valid center only

    ev_pos, ev_neg, spread_pos, spread_neg = compute_signed_pixel_evidence(z_map, mask, sigma_s=2.0)

    # Outside mask must be strictly 0.0
    assert np.all(ev_pos[~mask] == 0.0)
    assert np.all(ev_neg[~mask] == 0.0)
    assert np.all(spread_pos[~mask] == 0.0)
    assert np.all(spread_neg[~mask] == 0.0)

    # Inside mask must be nonnegative
    assert np.all(spread_pos[mask] >= 0.0)
    assert np.all(spread_neg[mask] >= 0.0)


# Test 3: Algebraic symmetry between positive and negative pipelines
def test_3_symmetry_negation_inversion():
    z_map = np.random.normal(0.0, 2.0, (64, 64)).astype(np.float32)
    mask = np.ones((64, 64), dtype=bool)

    # For any Z, ev_neg(Z) == ev_pos(-Z)
    ev_pos_z, ev_neg_z, sp_pos_z, sp_neg_z = compute_signed_pixel_evidence(z_map, mask, sigma_s=2.0)
    ev_pos_negz, ev_neg_negz, sp_pos_negz, sp_neg_negz = compute_signed_pixel_evidence(-z_map, mask, sigma_s=2.0)

    np.testing.assert_allclose(ev_neg_z, ev_pos_negz, atol=1e-6)
    np.testing.assert_allclose(ev_pos_z, ev_neg_negz, atol=1e-6)
    np.testing.assert_allclose(sp_neg_z, sp_pos_negz, atol=1e-6)
    np.testing.assert_allclose(sp_pos_z, sp_neg_negz, atol=1e-6)


# Test 4: Polar grid sampling alignment
def test_4_signed_polar_sampling_geometry(test_grid):
    z_map = np.zeros((256, 256), dtype=np.float32)
    mask = np.ones((256, 256), dtype=bool)
    # Put positive blob at (sx, sy + 50) -> r=50, PA=0 deg (y = sy + r*cos(0))
    z_map[int(round(test_grid.sy + 50)), int(round(test_grid.sx))] = 5.0
    # Put negative blob at (sx + 50, sy) -> r=50, PA=270 deg (x = sx - r*sin(270) = sx + r)
    z_map[int(round(test_grid.sy)), int(round(test_grid.sx + 50))] = -5.0

    _, _, sp_pos, sp_neg = compute_signed_pixel_evidence(z_map, mask, sigma_s=2.0)
    polar_pos, polar_neg, polar_val = sample_signed_polar_evidence(sp_pos, sp_neg, mask, test_grid)

    assert polar_pos.shape == (test_grid.n_r_bins, test_grid.n_pa_bins)
    assert polar_neg.shape == (test_grid.n_r_bins, test_grid.n_pa_bins)
    assert np.all(polar_pos >= 0.0)
    assert np.all(polar_neg >= 0.0)

    # Positive peak should be near PA ~ 0 deg
    a_pos = np.sum(polar_pos, axis=0)
    assert abs(int(np.argmax(a_pos)) - 0) < 5 or abs(int(np.argmax(a_pos)) - 360) < 5

    # Negative peak should be near PA ~ 270 deg
    a_neg = np.sum(polar_neg, axis=0)
    assert abs(int(np.argmax(a_neg)) - 270) < 5


# Test 5: Signed radial accumulation and length normalization
def test_5_signed_radial_accumulation_length_normalization(test_grid):
    n_r, n_pa = test_grid.n_r_bins, test_grid.n_pa_bins
    polar_pos = np.full((n_r, n_pa), 1.0, dtype=np.float32)
    polar_neg = np.full((n_r, n_pa), 0.5, dtype=np.float32)
    polar_val = np.ones((n_r, n_pa), dtype=bool)

    a_pos_r, a_pos_s, a_neg_r, a_neg_s, val_len = accumulate_signed_radial_evidence(
        polar_pos, polar_neg, polar_val, test_grid, angular_smooth_sigma_deg=0.0, normalize_by_length=True
    )

    # Positive accumulation should be approx 2x negative accumulation everywhere
    np.testing.assert_allclose(a_pos_s, 2.0 * a_neg_s, rtol=1e-4)


# Test 6: Track-conditioned signed diagnostics (radial separation, centroid, peaks)
def test_6_track_signed_diagnostics_radial_peak_and_centroid(test_grid):
    n_r, n_pa = test_grid.n_r_bins, test_grid.n_pa_bins
    polar_pos = np.full((n_r, n_pa), 0.05, dtype=np.float32)
    polar_neg = np.full((n_r, n_pa), 0.05, dtype=np.float32)
    polar_val = np.ones((n_r, n_pa), dtype=bool)

    # Lobe centered at PA 45 deg, width 30 deg (bins 30 to 60)
    # Positive peak at r_idx 50 (r ~ 72 px)
    polar_pos[50, 35:55] = 3.0
    # Negative peak behind it at r_idx 30 (r ~ 52 px)
    polar_neg[30, 35:55] = 2.0

    a_pos_s = np.sum(polar_pos, axis=0)
    a_neg_s = np.sum(polar_neg, axis=0)

    diag = extract_track_signed_diagnostics(
        frame_idx=35,
        pair_number=36,
        timestamp="2010-12-12T06:54:24",
        track_id=41,
        status="confirmed",
        hits=5,
        missed_count=0,
        cpa_deg=45.0,
        r_front_px=80.0,
        pa_width_deg=30.0,
        polar_pos=polar_pos,
        polar_neg=polar_neg,
        polar_val=polar_val,
        a_pos_smooth=a_pos_s,
        a_neg_smooth=a_neg_s,
        grid=test_grid,
    )

    assert diag.neg_evidence_status == "coherent"
    assert diag.r_peak_pos_px > diag.r_peak_neg_px
    assert diag.delta_r_peak_px == pytest.approx(diag.r_peak_pos_px - diag.r_peak_neg_px)
    assert diag.delta_r_peak_px > 15.0  # positive in front of negative
    assert diag.delta_r_centroid_px > 0.0
    assert diag.neg_to_pos_ratio > 0.1
    assert abs(diag.delta_pa_peak_deg) < 5.0  # angularly aligned


# Test 7: Handling of missing or weak negative evidence
def test_7_missing_or_weak_negative_evidence(test_grid):
    n_r, n_pa = test_grid.n_r_bins, test_grid.n_pa_bins
    polar_pos = np.full((n_r, n_pa), 0.1, dtype=np.float32)
    polar_pos[40, 40:50] = 3.0
    # Negative evidence is completely absent / noise
    polar_neg = np.full((n_r, n_pa), 0.01, dtype=np.float32)
    polar_val = np.ones((n_r, n_pa), dtype=bool)

    a_pos_s = np.sum(polar_pos, axis=0)
    a_neg_s = np.sum(polar_neg, axis=0)

    diag = extract_track_signed_diagnostics(
        frame_idx=10,
        pair_number=11,
        timestamp="2010-12-12T02:00:00",
        track_id=5,
        status="tentative",
        hits=1,
        missed_count=0,
        cpa_deg=45.0,
        r_front_px=40.0,
        pa_width_deg=20.0,
        polar_pos=polar_pos,
        polar_neg=polar_neg,
        polar_val=polar_val,
        a_pos_smooth=a_pos_s,
        a_neg_smooth=a_neg_s,
        grid=test_grid,
    )

    assert diag.neg_evidence_status == "weak_or_absent"
    assert diag.r_peak_neg_px is None
    assert diag.delta_r_peak_px is None
    assert diag.delta_r_centroid_px is None
    assert diag.neg_to_pos_ratio < 0.1


# Test 8: Multimodal negative evidence detection
def test_8_multimodal_negative_evidence(test_grid):
    n_r, n_pa = test_grid.n_r_bins, test_grid.n_pa_bins
    polar_pos = np.full((n_r, n_pa), 0.1, dtype=np.float32)
    polar_pos[50, 40:50] = 2.0
    # Negative evidence has 3 distinct strong peaks
    polar_neg = np.full((n_r, n_pa), 0.1, dtype=np.float32)
    polar_neg[20, 40:50] = 2.0
    polar_neg[40, 40:50] = 2.0
    polar_neg[70, 40:50] = 2.0
    polar_val = np.ones((n_r, n_pa), dtype=bool)

    a_pos_s = np.sum(polar_pos, axis=0)
    a_neg_s = np.sum(polar_neg, axis=0)

    diag = extract_track_signed_diagnostics(
        frame_idx=15,
        pair_number=16,
        timestamp="2010-12-12T03:00:00",
        track_id=12,
        status="confirmed",
        hits=3,
        missed_count=0,
        cpa_deg=45.0,
        r_front_px=60.0,
        pa_width_deg=20.0,
        polar_pos=polar_pos,
        polar_neg=polar_neg,
        polar_val=polar_val,
        a_pos_smooth=a_pos_s,
        a_neg_smooth=a_neg_s,
        grid=test_grid,
        min_neg_peak_prominence=0.5,
    )

    assert diag.neg_evidence_status == "multimodal"
    assert diag.r_peak_neg_px is not None  # dominant peak still identified


# Test 9: Circular angular peak difference across coordinate wraps
def test_9_angular_peak_circular_difference(test_grid):
    n_r, n_pa = test_grid.n_r_bins, test_grid.n_pa_bins
    polar_pos = np.full((n_r, n_pa), 0.1, dtype=np.float32)
    polar_neg = np.full((n_r, n_pa), 0.1, dtype=np.float32)
    polar_val = np.ones((n_r, n_pa), dtype=bool)

    # Pos peak at PA = 5 deg, Neg peak at PA = 355 deg across lobe [-15, +15]
    polar_pos[50, 2:8] = 4.0
    polar_neg[30, 352:358] = 3.0

    a_pos_s = np.sum(polar_pos, axis=0)
    a_neg_s = np.sum(polar_neg, axis=0)

    diag = extract_track_signed_diagnostics(
        frame_idx=20,
        pair_number=21,
        timestamp="2010-12-12T04:00:00",
        track_id=18,
        status="confirmed",
        hits=4,
        missed_count=0,
        cpa_deg=0.0,
        r_front_px=65.0,
        pa_width_deg=30.0,
        polar_pos=polar_pos,
        polar_neg=polar_neg,
        polar_val=polar_val,
        a_pos_smooth=a_pos_s,
        a_neg_smooth=a_neg_s,
        grid=test_grid,
    )

    assert abs(abs(diag.delta_pa_peak_deg) - 10.0) < 2.0


# Test 10: Non-interference verification with RET-V2 tracker
def test_10_non_interference_with_ret_v2_tracker(test_grid):
    cfg = RETConfig(variant="RET-V2")
    tracker_clean = RadialEvidenceTracker(cfg, test_grid)
    tracker_diag = RadialEvidenceTracker(cfg, test_grid)

    z_dummy = np.random.normal(0.0, 1.0, (256, 256)).astype(np.float32)
    z_dummy[100:120, 100:120] = 5.0
    mask_dummy = np.ones((256, 256), dtype=bool)
    t0 = datetime(2010, 12, 12, 0, 0, 0)

    # Step clean tracker
    res_clean = tracker_clean.step(0, t0, z_dummy, mask_dummy)

    # Step diagnostic tracker alongside signed evidence extraction
    ev_pos, ev_neg, sp_pos, sp_neg = compute_signed_pixel_evidence(z_dummy, mask_dummy, sigma_s=2.0)
    res_diag = tracker_diag.step(0, t0, z_dummy, mask_dummy)

    # Verify 100% equivalence of tracks and candidates
    assert len(res_clean.evidence_result.candidates) == len(res_diag.evidence_result.candidates)
    assert len(tracker_clean.tracks) == len(tracker_diag.tracks)
    for tid in tracker_clean.tracks:
        trk_c = tracker_clean.tracks[tid]
        trk_d = tracker_diag.tracks[tid]
        assert trk_c.status == trk_d.status
        assert trk_c.hits == trk_d.hits
        np.testing.assert_allclose(trk_c.latest.r_front_px, trk_d.latest.r_front_px)
        np.testing.assert_allclose(trk_c.latest.cpa_deg, trk_d.latest.cpa_deg)
