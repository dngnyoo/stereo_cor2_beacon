"""Unit tests for Phase L7 qualitative event investigation helpers."""
import numpy as np

from scripts.run_l7_investigation import classify_quiet_day, nearest_offset_hours


def test_classify_quiet_day():
    assert classify_quiet_day(0) == "EXTERNALLY_QUIET_0"
    assert classify_quiet_day(2) == "LOW_ACTIVITY_1_2"
    assert classify_quiet_day(4) == "MODERATE_ACTIVITY_3_4"
    assert classify_quiet_day(7) == "HIGH_ACTIVITY_GE5"


def test_nearest_offset_hours_signed():
    q = np.array([10000.0, 20000.0])
    t = np.array([6400.0, 27200.0])  # -1h from 10000, +2h from 20000
    res = nearest_offset_hours(q, t)
    assert np.allclose(res, [-1.0, 2.0])
