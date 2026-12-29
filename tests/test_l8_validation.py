"""Unit tests for Phase L8 meeting-requested LASCO validation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.fetch_cdaw_c2_downtime import parse_downtime_text
from scripts.run_l8_meeting_validation import (
    SPEED_BINS_COARSE,
    SPEED_BINS_FINE,
    assign_speed_bin,
    exact_1d_one_to_one_match,
)


def test_assign_speed_bin_boundaries():
    assert assign_speed_bin(299.9, SPEED_BINS_FINE) == "SLOW_LT300"
    assert assign_speed_bin(300.0, SPEED_BINS_FINE) == "MOD_LOW_300_500"
    assert assign_speed_bin(500.0, SPEED_BINS_FINE) == "MOD_HIGH_500_750"
    assert assign_speed_bin(750.0, SPEED_BINS_FINE) == "FAST_750_1000"
    assert assign_speed_bin(1000.0, SPEED_BINS_FINE) == "VERY_FAST_GE1000"
    assert assign_speed_bin(np.nan, SPEED_BINS_FINE) == "MISSING_OR_INVALID"
    assert assign_speed_bin(0.0, SPEED_BINS_FINE) == "MISSING_OR_INVALID"
    assert assign_speed_bin(750.0, SPEED_BINS_COARSE) == "COARSE_GE750"


def test_exact_1d_one_to_one_match():
    q = np.array([100.0, 200.0, 500.0])
    t = np.array([110.0, 120.0, 490.0])
    assert exact_1d_one_to_one_match(q, t, 50.0) == 2
    assert exact_1d_one_to_one_match(q, t, 5.0) == 0


def test_parse_downtime_text():
    sample = "# LASCO C2 downtimes\n2011/01/17 04:48 - 2011/01/17 16:00\n2011/01/19 09:36 - 2011/01/19 15:24\n"
    gaps = parse_downtime_text(sample, "2011_01")
    assert len(gaps) == 2
    assert abs(gaps[0]["duration_hours"] - 11.2) < 0.01


def test_l8_outputs_present():
    root = "results/l8_meeting_validation_completion_001"
    an = pd.read_csv(f"{root}/adaptive_normalization_benchmark.csv")
    assert 20 <= len(an) <= 30
    e12o = pd.read_csv(f"{root}/e12_only_lasco_crosscheck.csv")
    assert len(e12o) == 17
    mult = pd.read_csv(f"{root}/multiple_cme_visual_evidence_inventory.csv")
    assert len(mult) == 13
