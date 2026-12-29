"""Unit tests for Phase L4 full-archive validation helpers."""
import numpy as np
import pandas as pd

from scripts.run_l4_full_archive_validation import (
    bipartite_match_fast,
    fast_inclusive_match_flags,
    wilson_ci,
    year_stratified_circular_shift_chance,
)


def test_wilson_ci_bounds():
    lo, hi = wilson_ci(80, 100)
    assert 0.70 < lo < 0.80 < hi < 0.88
    lo0, hi0 = wilson_ci(0, 10)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.4


def test_fast_inclusive_match_flags():
    ref = np.array([1000, 5000, 10000], dtype=np.int64)
    pipe = np.array([1100, 9900], dtype=np.int64)
    flags = fast_inclusive_match_flags(ref, pipe, window_sec=300.0)
    assert flags.tolist() == [True, False, True]


def test_circular_shift_chance_reproducible():
    ref = pd.DataFrame({
        "event_year": [2011, 2011, 2011],
        "event_dt": pd.to_datetime([
            "2011-02-01T00:00:00Z", "2011-06-01T00:00:00Z", "2011-10-01T00:00:00Z"
        ], utc=True),
    })
    pipe = pd.DataFrame({
        "t0": pd.to_datetime([
            "2011-02-01T01:00:00Z", "2011-04-15T00:00:00Z", "2011-06-01T02:00:00Z",
            "2011-08-20T00:00:00Z", "2011-10-01T00:30:00Z",
        ], utc=True),
    })
    c1 = year_stratified_circular_shift_chance(ref, pipe, window_min=180.0, n_perm=25, seed=7)
    c2 = year_stratified_circular_shift_chance(ref, pipe, window_min=180.0, n_perm=25, seed=7)
    assert c1 == c2
    assert 0.0 <= c1["chance_mean"] <= 1.0


def test_bipartite_match_fast_matches_expected():
    ref = pd.DataFrame({
        "reference_event_id": ["R1", "R2"],
        "event_dt": pd.to_datetime(["2011-05-01T00:00:00Z", "2011-05-01T00:40:00Z"], utc=True),
        "last_obs_dt": pd.to_datetime(["2011-05-01T01:00:00Z", "2011-05-01T01:40:00Z"], utc=True),
    })
    pipe = pd.DataFrame({
        "global_event_id": ["P1"],
        "t0": pd.to_datetime(["2011-05-01T00:10:00Z"], utc=True),
        "t1": pd.to_datetime(["2011-05-01T02:00:00Z"], utc=True),
    })
    adf, mdf, st = bipartite_match_fast(ref, pipe, window_min=60.0, use_interval=False)
    assert st["groups_many_to_1"] == 1
    assert st["matched_ref_inclusive"] == 2
    assert st["matched_ref_conservative_1to1"] == 1
    assert adf.iloc[0]["reference_event_id"] == "R1"
