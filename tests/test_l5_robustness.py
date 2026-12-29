"""Unit tests for Phase L5 methodology and chance agreement robustness."""
import numpy as np
import pandas as pd

from scripts.run_l5_robustness import (
    chance_adjusted,
    check_eligibility,
    fast_match_flags,
    to_unix_sec,
)


def test_to_unix_sec_unit_independent():
    s_ns = pd.Series(pd.to_datetime(["2012-07-01T00:00:00Z", "2012-07-01T01:00:00Z"], utc=True))
    s_us = s_ns.dt.as_unit("us")
    s_s = s_ns.dt.as_unit("s")
    a = to_unix_sec(s_ns)
    b = to_unix_sec(s_us)
    c = to_unix_sec(s_s)
    assert np.allclose(a, b)
    assert np.allclose(a, c)
    assert a[1] - a[0] == 3600.0


def test_chance_adjusted_edge_cases():
    assert np.isclose(chance_adjusted(0.8, 0.6), 0.5)
    # Must NOT clip negative values to zero
    assert chance_adjusted(0.4, 0.6) < 0.0
    assert np.isclose(chance_adjusted(0.4, 0.6), -0.5)
    # Must handle chance == 1.0 explicitly
    assert np.isnan(chance_adjusted(1.0, 1.0))


def test_check_eligibility_gap_and_both_sides():
    rd = np.arange(0, 24 * 3600, 1800, dtype=np.float64)  # 48 half-hour pairs in day 0
    ref = np.array([6 * 3600.0, 0.0, 30 * 3600.0])  # middle, edge (left empty), gap
    el, n6, nh, _, _ = check_eligibility(ref, rd, min_n_pm6h=12, max_nearest_h=2.0, require_both_sides=False)
    assert el.tolist() == [True, True, False]
    el_b, _, _, _, _ = check_eligibility(ref, rd, min_n_pm6h=12, max_nearest_h=2.0, require_both_sides=True)
    assert el_b.tolist() == [True, False, False]


def test_fast_match_flags_reproducible():
    ref = np.array([0.0, 3600.0, 10000.0])
    pipe = np.array([1000.0, 5000.0])
    assert fast_match_flags(ref, pipe, 1800.0).tolist() == [True, True, False]
