"""Unit tests for L7-F3 v3 case finalization and L7-G kinematic recomputation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.run_l7f3_finalize_cases import count_nearby_sec
from scripts.run_l7g_kinematic_audit import (
    SOLAR_RADIUS_KM,
    recompute_event_speed,
    run_synthetic_tests,
)


def test_count_nearby_sec_exact_bounds():
    arr = np.array([0.0, 100.0, 200.0, 500.0])
    assert count_nearby_sec(100.0, arr, 100.0) == 3  # 0, 100, 200
    assert count_nearby_sec(100.0, arr, 0.0) == 1
    assert count_nearby_sec(400.0, arr, 50.0) == 0


def test_recompute_synthetic_trajectories():
    synth = run_synthetic_tests()
    assert synth["zero_motion"]["got_km_s"] == 0.0
    assert synth["zero_motion"]["r2_is_nan"] is True
    assert synth["constant_500kms"]["err_km_s"] < 1e-6
    assert synth["irregular_cadence_350kms"]["err_km_s"] < 1e-6
    assert synth["missing_obs_350kms"]["n_frames_used"] == 4
    assert synth["missing_obs_350kms"]["err_km_s"] < 1e-6


def test_recompute_insufficient_and_duplicate():
    base = pd.Timestamp("2015-01-01T00:00:00+00:00")
    t2 = pd.Series([base, base + pd.Timedelta(minutes=30)])
    r2 = recompute_event_speed(t2, np.array([4.0, 4.5]), SOLAR_RADIUS_KM)
    assert r2["recomp_quality_note"] == "INSUFFICIENT_FRAMES"
    assert np.isnan(r2["recomp_speed_km_s"])

    t_dup = pd.Series([base, base, base + pd.Timedelta(minutes=30)])
    r_dup = recompute_event_speed(t_dup, np.array([4.0, 4.2, 4.5]), SOLAR_RADIUS_KM)
    assert r_dup["recomp_quality_note"] == "DUPLICATE_TIMESTAMPS"
    assert np.isnan(r_dup["recomp_speed_km_s"])


def test_v3_preserves_all_v2_identifiers():
    v2 = pd.read_csv("results/l7_qualitative_event_investigation_001/lasco_case_selection_frozen_v2.csv")
    v3 = pd.read_csv("results/l7_qualitative_event_investigation_001/lasco_case_selection_frozen_v3.csv")
    assert set(v2["case_id"]).issubset(set(v3["case_id"]))
    assert len(v3) >= len(v2)


def test_v3_s1_and_s10_replacements_and_faint_status():
    v3 = pd.read_csv("results/l7_qualitative_event_investigation_001/lasco_case_selection_frozen_v3.csv")
    s1_ok = v3[
        (v3["primary_category"] == "S1_SIMPLE_ISOLATED")
        & (v3["revalidation_status"].isin(["RETAINED_VERIFIED", "REPLACEMENT_VERIFIED_ISOLATED"]))
    ]
    s10_ok = v3[
        (v3["primary_category"] == "S10_QUIET_PERIOD")
        & (v3["revalidation_status"].isin(["RETAINED_VERIFIED", "REPLACEMENT_VERIFIED_CATALOG_QUIET"]))
    ]
    assert len(s1_ok) >= 8
    assert (s1_ok["nearby_lasco_pm6h"] == 0).all()
    assert len(s10_ok) >= 6
    faint = pd.read_csv("results/l7_qualitative_event_investigation_001/lasco_faint_visual_screening_candidates.csv")
    assert 12 <= len(faint) <= 20
    assert (faint["verification_status"] == "PENDING_FAINTNESS_VERIFICATION").all()
