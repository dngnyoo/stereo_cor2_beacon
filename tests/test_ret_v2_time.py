r"""Unit and Synthetic Validation Suite for RET-V2 Per-Track Elapsed Time Correction.

Tests 12 targeted conditions:
1. Consecutive observations with regular cadence.
2. One missed observation followed by reassociation.
3. Multiple missed observations within the allowed lifetime.
4. Irregular frame cadence.
5. Inward radial velocity near the rejection threshold (Case A reproduction).
6. Outward radial velocity near the rejection threshold.
7. Motion prediction after a missed observation.
8. Correct velocity smoothing after reassociation (Case B reproduction).
9. Correct handling of newly initialized tracks.
10. Long-gap termination.
11. Invalid elapsed-time handling (zero/negative dt).
12. Legacy-mode numerical equivalence on unbroken sequences.
"""

from datetime import datetime, timedelta
import numpy as np
import pytest

from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry, RadialCandidate
from experiments.ret_tracking.ret_tracker import (
    RETConfig,
    RadialEvidenceTracker,
    RETTrack,
    RETTrackObservation,
)


@pytest.fixture
def test_grid():
    return PolarGridGeometry(sx=128.0, sy=128.0)


def make_candidate(
    candidate_id: int,
    cpa_deg: float,
    r_front_px: float,
    pa_width_deg: float = 30.0,
    r_peak_px: float = 30.0,
    r_min_px: float = 22.0,
    total_lobe_evidence: float = 1000.0,
    peak_evidence: float = 100.0,
    prominence: float = 20.0,
) -> RadialCandidate:
    """Helper to synthesize a clean RadialCandidate."""
    return RadialCandidate(
        candidate_id=candidate_id,
        peak_pa_deg=cpa_deg,
        weighted_cpa_deg=cpa_deg,
        pa_width_deg=pa_width_deg,
        pa_start_deg=(cpa_deg - pa_width_deg / 2) % 360.0,
        pa_end_deg=(cpa_deg + pa_width_deg / 2) % 360.0,
        total_lobe_evidence=total_lobe_evidence,
        peak_evidence=peak_evidence,
        prominence=prominence,
        r_peak_px=r_peak_px,
        r_front_px=r_front_px,
        r_min_px=r_min_px,
        radial_profile=np.zeros(101, dtype=np.float32),
        front_profile=np.zeros(30, dtype=np.float32),
        lobe_pa_indices=np.arange(30),
    )


# Test 1: Consecutive observations with regular cadence
def test_1_consecutive_observations_regular_cadence(test_grid):
    t0 = datetime(2010, 12, 12, 0, 0, 0)
    t1 = t0 + timedelta(minutes=30)

    for mode in ["legacy_global", "track_specific"]:
        cfg = RETConfig(variant="RET-2", elapsed_time_mode=mode)
        tracker = RadialEvidenceTracker(cfg, test_grid)

        # Frame 0: birth at r=30.0
        c0 = [make_candidate(1, 45.0, 30.0)]
        tracker._associate_and_update(0, t0, 0.5, [], c0)
        assert len(tracker.tracks) == 1
        trk = tracker.tracks[1]
        assert trk.hits == 1

        # Frame 1: consecutive hit at r=40.0
        c1 = [make_candidate(1, 45.0, 40.0)]
        tracker._associate_and_update(1, t1, 0.5, [1], c1)
        assert trk.hits == 2
        obs1 = trk.latest
        assert obs1.dt_hours == pytest.approx(0.5, rel=1e-5)
        # vr = (40.0 - 30.0) / 0.5 = 20.0 px/hr in both modes
        assert obs1.v_r_instant == pytest.approx(20.0, rel=1e-4)


# Test 2: One missed observation followed by reassociation
def test_2_one_missed_observation_reassociation(test_grid):
    t0 = datetime(2010, 12, 12, 0, 0, 0)
    t1 = t0 + timedelta(minutes=30)
    t2 = t0 + timedelta(minutes=60)
    t3 = t0 + timedelta(minutes=90)

    # Legacy mode: divides displacement by global frame dt (0.5h)
    cfg_legacy = RETConfig(variant="RET-2", elapsed_time_mode="legacy_global")
    trk_legacy = RadialEvidenceTracker(cfg_legacy, test_grid)
    trk_legacy._associate_and_update(0, t0, 0.5, [], [make_candidate(1, 45.0, 30.0)])
    trk_legacy._associate_and_update(1, t1, 0.5, [1], [make_candidate(1, 45.0, 40.0)])
    # Miss frame 2
    trk_legacy._associate_and_update(2, t2, 0.5, [1], [])
    assert trk_legacy.tracks[1].missed_count == 1
    # Frame 3: candidate at r=60.0 (displacement +20px over 1.0h)
    trk_legacy._associate_and_update(3, t3, 0.5, [1], [make_candidate(1, 45.0, 60.0)])
    obs_legacy = trk_legacy.tracks[1].latest
    # Legacy erroneously uses 0.5h -> vr = 20 / 0.5 = 40 px/hr
    assert obs_legacy.dt_hours == pytest.approx(0.5, rel=1e-5)
    assert obs_legacy.v_r_instant == pytest.approx(40.0, rel=1e-4)

    # Track-specific mode: divides displacement by track dt (1.0h)
    cfg_track = RETConfig(variant="RET-2", elapsed_time_mode="track_specific")
    trk_track = RadialEvidenceTracker(cfg_track, test_grid)
    trk_track._associate_and_update(0, t0, 0.5, [], [make_candidate(1, 45.0, 30.0)])
    trk_track._associate_and_update(1, t1, 0.5, [1], [make_candidate(1, 45.0, 40.0)])
    trk_track._associate_and_update(2, t2, 0.5, [1], [])
    trk_track._associate_and_update(3, t3, 0.5, [1], [make_candidate(1, 45.0, 60.0)])
    obs_track = trk_track.tracks[1].latest
    # Track-specific correctly uses 1.0h -> vr = 20 / 1.0 = 20 px/hr
    assert obs_track.dt_hours == pytest.approx(1.0, rel=1e-5)
    assert obs_track.v_r_instant == pytest.approx(20.0, rel=1e-4)


# Test 3: Multiple missed observations within the allowed lifetime
def test_3_multiple_missed_observations_within_lifetime(test_grid):
    t0 = datetime(2010, 12, 12, 0, 0, 0)
    t1 = t0 + timedelta(minutes=30)
    t2 = t0 + timedelta(minutes=60)
    t3 = t0 + timedelta(minutes=90)
    t4 = t0 + timedelta(minutes=120)

    cfg = RETConfig(variant="RET-2", elapsed_time_mode="track_specific", max_missed_frames=3)
    tracker = RadialEvidenceTracker(cfg, test_grid)
    tracker._associate_and_update(0, t0, 0.5, [], [make_candidate(1, 45.0, 30.0)])
    tracker._associate_and_update(1, t1, 0.5, [1], [make_candidate(1, 45.0, 40.0)])
    # Miss frame 2 and frame 3 (missed_count reaches 2)
    tracker._associate_and_update(2, t2, 0.5, [1], [])
    tracker._associate_and_update(3, t3, 0.5, [1], [])
    assert tracker.tracks[1].missed_count == 2
    assert tracker.tracks[1].status == "confirmed"

    # Reassociate at frame 4 (elapsed time = 1.5h, displacement = +30.0px)
    tracker._associate_and_update(4, t4, 0.5, [1], [make_candidate(1, 45.0, 70.0)])
    trk = tracker.tracks[1]
    assert trk.missed_count == 0
    obs = trk.latest
    assert obs.dt_hours == pytest.approx(1.5, rel=1e-5)
    assert obs.v_r_instant == pytest.approx(20.0, rel=1e-4)


# Test 4: Irregular frame cadence
def test_4_irregular_frame_cadence(test_grid):
    t0 = datetime(2010, 12, 12, 0, 0, 0)
    t1 = t0 + timedelta(minutes=45)  # 0.75h gap
    t2 = t1 + timedelta(minutes=15)  # 0.25h gap (missed)
    t3 = t2 + timedelta(minutes=30)  # 0.50h gap -> total elapsed since t1 = 0.75h

    cfg = RETConfig(variant="RET-2", elapsed_time_mode="track_specific")
    tracker = RadialEvidenceTracker(cfg, test_grid)
    # Frame 0: birth
    tracker._associate_and_update(0, t0, 0.5, [], [make_candidate(1, 45.0, 30.0)])
    # Frame 1 at t1 (dt=0.75h, dr=15px -> vr=20 px/hr)
    tracker._associate_and_update(1, t1, 0.75, [1], [make_candidate(1, 45.0, 45.0)])
    assert tracker.tracks[1].latest.v_r_instant == pytest.approx(20.0, rel=1e-4)

    # Frame 2 at t2 (missed)
    tracker._associate_and_update(2, t2, 0.25, [1], [])

    # Frame 3 at t3 (candidate at r=60.0px -> dr=15px over 0.75h)
    tracker._associate_and_update(3, t3, 0.5, [1], [make_candidate(1, 45.0, 60.0)])
    obs = tracker.tracks[1].latest
    assert obs.dt_hours == pytest.approx(0.75, rel=1e-5)
    assert obs.v_r_instant == pytest.approx(20.0, rel=1e-4)


# Test 5: Inward radial velocity near rejection threshold (Case A Reproduction)
def test_5_inward_radial_velocity_near_rejection_threshold(test_grid):
    t0 = datetime(2010, 12, 12, 6, 24, 24)
    t1 = datetime(2010, 12, 12, 6, 54, 24)  # Pair 36: r=62.2px
    t2 = datetime(2010, 12, 12, 7, 24, 24)  # Pair 37: missed
    t3 = datetime(2010, 12, 12, 7, 54, 24)  # Pair 38: candidate r=59.19px (dr = -3.01px)

    cand_p38 = make_candidate(1, 46.26, 59.19)

    # Legacy mode: vr = -3.01 / 0.5 = -6.02 px/hr -> below -6.0 px/hr -> REJECTED
    cfg_legacy = RETConfig(variant="RET-B0", elapsed_time_mode="legacy_global")
    trk_legacy = RadialEvidenceTracker(cfg_legacy, test_grid)
    trk_legacy._associate_and_update(34, t0, 0.5, [], [make_candidate(1, 37.3, 38.08)])
    trk_legacy._associate_and_update(35, t1, 0.5, [1], [make_candidate(1, 53.96, 62.20)])
    trk_legacy._associate_and_update(36, t2, 0.5, [1], [])  # miss
    assert trk_legacy.tracks[1].missed_count == 1

    matched_leg, born_leg, term_leg = trk_legacy._associate_and_update(37, t3, 0.5, [1], [cand_p38])
    assert len(matched_leg) == 0  # REJECTED!
    assert 1 in term_leg  # Track 42 terminated!

    # Track-specific mode: vr = -3.01 / 1.0 = -3.01 px/hr -> within [-6.0, 120.0] -> ACCEPTED
    cfg_time = RETConfig(variant="RET-Time", elapsed_time_mode="track_specific")
    trk_time = RadialEvidenceTracker(cfg_time, test_grid)
    trk_time._associate_and_update(34, t0, 0.5, [], [make_candidate(1, 37.3, 38.08)])
    trk_time._associate_and_update(35, t1, 0.5, [1], [make_candidate(1, 53.96, 62.20)])
    trk_time._associate_and_update(36, t2, 0.5, [1], [])

    matched_time, born_time, term_time = trk_time._associate_and_update(37, t3, 0.5, [1], [cand_p38])
    assert len(matched_time) == 1  # ACCEPTED!
    assert matched_time[0] == (1, 1)
    assert trk_time.tracks[1].status == "confirmed"
    assert trk_time.tracks[1].latest.v_r_instant == pytest.approx(-3.01, abs=0.02)


# Test 6: Outward radial velocity near rejection threshold
def test_6_outward_radial_velocity_near_rejection_threshold(test_grid):
    t0 = datetime(2010, 12, 12, 0, 0, 0)
    t1 = t0 + timedelta(minutes=30)  # r=35.0
    t2 = t0 + timedelta(minutes=60)  # missed
    t3 = t0 + timedelta(minutes=90)  # candidate at r=100.0 (dr = +65.0px)

    cand = make_candidate(1, 45.0, 100.0)

    # Legacy: vr = 65.0 / 0.5 = 130.0 px/hr > 120.0 px/hr -> REJECTED
    cfg_legacy = RETConfig(variant="RET-2", elapsed_time_mode="legacy_global")
    trk_legacy = RadialEvidenceTracker(cfg_legacy, test_grid)
    trk_legacy._associate_and_update(0, t0, 0.5, [], [make_candidate(1, 45.0, 25.0)])
    trk_legacy._associate_and_update(1, t1, 0.5, [1], [make_candidate(1, 45.0, 35.0)])
    trk_legacy._associate_and_update(2, t2, 0.5, [1], [])
    matched_leg, _, _ = trk_legacy._associate_and_update(3, t3, 0.5, [1], [cand])
    assert len(matched_leg) == 0

    # Track-specific: vr = 65.0 / 1.0 = 65.0 px/hr <= 120.0 px/hr -> ACCEPTED
    cfg_track = RETConfig(variant="RET-2", elapsed_time_mode="track_specific")
    trk_track = RadialEvidenceTracker(cfg_track, test_grid)
    trk_track._associate_and_update(0, t0, 0.5, [], [make_candidate(1, 45.0, 25.0)])
    trk_track._associate_and_update(1, t1, 0.5, [1], [make_candidate(1, 45.0, 35.0)])
    trk_track._associate_and_update(2, t2, 0.5, [1], [])
    matched_trk, _, _ = trk_track._associate_and_update(3, t3, 0.5, [1], [cand])
    assert len(matched_trk) == 1
    assert trk_track.tracks[1].latest.v_r_instant == pytest.approx(65.0, rel=1e-4)


# Test 7: Motion prediction after a missed observation
def test_7_motion_prediction_after_missed_observation(test_grid):
    t0 = datetime(2010, 12, 12, 0, 0, 0)
    t1 = t0 + timedelta(minutes=30)  # r=40.0, vr=20.0
    t2 = t0 + timedelta(minutes=60)  # missed
    t3 = t0 + timedelta(minutes=90)  # candidate at r=60.0

    cand = make_candidate(1, 45.0, 60.0)

    # Legacy: r_pred = 40.0 + 20.0 * 0.5 = 50.0 px (error = 10.0 px)
    cfg_legacy = RETConfig(variant="RET-2", elapsed_time_mode="legacy_global")
    trk_legacy = RadialEvidenceTracker(cfg_legacy, test_grid)
    trk_legacy._associate_and_update(0, t0, 0.5, [], [make_candidate(1, 45.0, 30.0)])
    trk_legacy._associate_and_update(1, t1, 0.5, [1], [make_candidate(1, 45.0, 40.0)])
    trk_legacy._associate_and_update(2, t2, 0.5, [1], [])
    trk_legacy._associate_and_update(3, t3, 0.5, [1], [cand])
    obs_leg = trk_legacy.tracks[1].latest
    assert obs_leg.predicted_r == pytest.approx(50.0, rel=1e-4)
    pred_err_leg = abs(cand.r_front_px - obs_leg.predicted_r)
    assert pred_err_leg == pytest.approx(10.0, rel=1e-4)

    # Track-specific: r_pred = 40.0 + 20.0 * 1.0 = 60.0 px (error = 0.0 px)
    cfg_track = RETConfig(variant="RET-2", elapsed_time_mode="track_specific")
    trk_track = RadialEvidenceTracker(cfg_track, test_grid)
    trk_track._associate_and_update(0, t0, 0.5, [], [make_candidate(1, 45.0, 30.0)])
    trk_track._associate_and_update(1, t1, 0.5, [1], [make_candidate(1, 45.0, 40.0)])
    trk_track._associate_and_update(2, t2, 0.5, [1], [])
    trk_track._associate_and_update(3, t3, 0.5, [1], [cand])
    obs_trk = trk_track.tracks[1].latest
    assert obs_trk.predicted_r == pytest.approx(60.0, rel=1e-4)
    pred_err_trk = abs(cand.r_front_px - obs_trk.predicted_r)
    assert pred_err_trk == pytest.approx(0.0, abs=1e-4)


# Test 8: Correct velocity smoothing after reassociation (Case B Reproduction)
def test_8_velocity_smoothing_after_reassociation(test_grid):
    t0 = datetime(2010, 12, 12, 10, 24, 24)
    t1 = datetime(2010, 12, 12, 10, 54, 24)  # Pair 44: r=81.295
    t2 = datetime(2010, 12, 12, 11, 24, 24)  # Pair 45: missed
    t3 = datetime(2010, 12, 12, 11, 54, 24)  # Pair 46: r=101.395 (dr = +20.10px)

    cand_p46 = make_candidate(1, 126.15, 101.395)

    # Track-specific mode
    cfg_track = RETConfig(variant="RET-Time", elapsed_time_mode="track_specific", birth_mode="unrestricted")
    trk_track = RadialEvidenceTracker(cfg_track, test_grid)
    trk_track._associate_and_update(42, t0, 0.5, [], [make_candidate(1, 127.17, 61.19)])
    trk_track._associate_and_update(43, t1, 0.5, [1], [make_candidate(1, 125.04, 81.295)])
    trk_track._associate_and_update(44, t2, 0.5, [1], [])
    trk_track._associate_and_update(45, t3, 0.5, [1], [cand_p46])

    obs_trk = trk_track.tracks[1].latest
    # instantaneous velocity is 20.1 px/hr (dr / 1.0h)
    assert obs_trk.v_r_instant == pytest.approx(20.10, rel=1e-2)

    # Legacy mode
    cfg_legacy = RETConfig(variant="RET-B0", elapsed_time_mode="legacy_global", birth_mode="unrestricted")
    trk_legacy = RadialEvidenceTracker(cfg_legacy, test_grid)
    trk_legacy._associate_and_update(42, t0, 0.5, [], [make_candidate(1, 127.17, 61.19)])
    trk_legacy._associate_and_update(43, t1, 0.5, [1], [make_candidate(1, 125.04, 81.295)])
    trk_legacy._associate_and_update(44, t2, 0.5, [1], [])
    trk_legacy._associate_and_update(45, t3, 0.5, [1], [cand_p46])

    obs_leg = trk_legacy.tracks[1].latest
    # legacy erroneously computes 40.2 px/hr (dr / 0.5h)
    assert obs_leg.v_r_instant == pytest.approx(40.20, rel=1e-2)


# Test 9: Correct handling of newly initialized tracks
def test_9_newly_initialized_tracks(test_grid):
    t0 = datetime(2010, 12, 12, 0, 0, 0)
    for mode in ["legacy_global", "track_specific"]:
        cfg = RETConfig(variant="RET-2", elapsed_time_mode=mode)
        tracker = RadialEvidenceTracker(cfg, test_grid)
        cand = make_candidate(1, 45.0, 30.0)
        tracker._associate_and_update(0, t0, 0.5, [], [cand])

        assert len(tracker.tracks) == 1
        trk = tracker.tracks[1]
        assert trk.status == "tentative"
        obs = trk.latest
        assert obs.v_r_instant == 0.0
        assert obs.v_r_smoothed == 0.0
        assert obs.predicted_r is None
        assert obs.dt_frame_hours == 0.5
        assert obs.dt_track_hours == 0.5


# Test 10: Long-gap termination
def test_10_long_gap_termination(test_grid):
    t0 = datetime(2010, 12, 12, 0, 0, 0)
    # 90 minutes gap > max_dt_gap_min (75.0 min)
    t1 = t0 + timedelta(minutes=90)

    for mode in ["legacy_global", "track_specific"]:
        cfg = RETConfig(variant="RET-2", elapsed_time_mode=mode, max_dt_gap_min=75.0)
        tracker = RadialEvidenceTracker(cfg, test_grid)

        z_dummy = np.zeros((256, 256), dtype=np.float32)
        mask_dummy = np.ones((256, 256), dtype=bool)

        tracker.step(0, t0, z_dummy, mask_dummy)
        # Manually create confirmed track
        cand = make_candidate(1, 45.0, 30.0)
        tracker._associate_and_update(0, t0, 0.5, [], [cand])
        tracker.tracks[1].status = "confirmed"

        # Next step has 90 min outage
        res = tracker.step(1, t1, z_dummy, mask_dummy)
        assert tracker.tracks[1].status == "terminated"


# Test 11: Invalid elapsed-time handling
def test_11_invalid_elapsed_time_handling(test_grid):
    t0 = datetime(2010, 12, 12, 0, 0, 0)
    # Same timestamp (zero dt)
    t_dup = t0
    # Earlier timestamp (negative dt)
    t_neg = t0 - timedelta(minutes=10)

    cfg = RETConfig(variant="RET-2", elapsed_time_mode="track_specific")
    tracker = RadialEvidenceTracker(cfg, test_grid)
    tracker._associate_and_update(0, t0, 0.5, [], [make_candidate(1, 45.0, 30.0)])

    # Zero dt frame: safety floor max(0.01, ...) prevents division by zero
    tracker._associate_and_update(1, t_dup, 0.5, [1], [make_candidate(1, 45.0, 35.0)])
    obs_dup = tracker.tracks[1].latest
    assert obs_dup.dt_hours >= 0.01
    assert not np.isnan(obs_dup.v_r_instant)
    assert not np.isinf(obs_dup.v_r_instant)

    # Negative dt frame: clamped to safety floor without crash
    tracker._associate_and_update(2, t_neg, 0.5, [1], [make_candidate(1, 45.0, 40.0)])
    obs_neg = tracker.tracks[1].latest
    assert obs_neg.dt_hours >= 0.01
    assert not np.isnan(obs_neg.v_r_instant)


# Test 12: Legacy-mode numerical equivalence on unbroken sequences
def test_12_legacy_mode_numerical_equivalence(test_grid):
    t0 = datetime(2010, 12, 12, 0, 0, 0)
    timestamps = [t0 + timedelta(minutes=30 * i) for i in range(5)]
    radii = [25.0, 35.0, 45.0, 55.0, 65.0]

    cfg_leg = RETConfig(variant="RET-2", elapsed_time_mode="legacy_global")
    trk_leg = RadialEvidenceTracker(cfg_leg, test_grid)

    cfg_trk = RETConfig(variant="RET-2", elapsed_time_mode="track_specific")
    trk_trk = RadialEvidenceTracker(cfg_trk, test_grid)

    for i, (ts, r) in enumerate(zip(timestamps, radii)):
        active_leg = [tid for tid, t in trk_leg.tracks.items() if t.status in ("tentative", "confirmed")]
        active_trk = [tid for tid, t in trk_trk.tracks.items() if t.status in ("tentative", "confirmed")]

        trk_leg._associate_and_update(i, ts, 0.5, active_leg, [make_candidate(1, 45.0, r)])
        trk_trk._associate_and_update(i, ts, 0.5, active_trk, [make_candidate(1, 45.0, r)])

    df_leg = trk_leg.to_dataframe()
    df_trk = trk_trk.to_dataframe()

    assert len(df_leg) == len(df_trk) == 5
    # For unbroken sequences with dt=0.5, velocities, costs and predictions must be strictly identical
    np.testing.assert_allclose(df_leg["v_r_instant_px_hr"].values, df_trk["v_r_instant_px_hr"].values, rtol=1e-5)
    np.testing.assert_allclose(df_leg["v_r_smoothed_px_hr"].values, df_trk["v_r_smoothed_px_hr"].values, rtol=1e-5)
    np.testing.assert_allclose(df_leg["association_cost"].values, df_trk["association_cost"].values, rtol=1e-5)
    np.testing.assert_allclose(df_leg["dt_hours"].values, df_trk["dt_hours"].values, rtol=1e-5)
