"""Unit tests for L8-Final coverage validation, Population B audit, and AN benchmark v2."""
from __future__ import annotations

import pandas as pd

from scripts.fetch_cdaw_c2_downtime import is_valid_downtime_text
from scripts.run_l8_final import overlaps_any_gap


def test_is_valid_downtime_text():
    assert is_valid_downtime_text("# LASCO C2 downtimes\n2011/01/17 04:48 - 2011/01/17 16:00\n") is True
    assert is_valid_downtime_text("") is True
    assert is_valid_downtime_text("<!DOCTYPE HTML><html><body>404</body></html>") is False
    assert is_valid_downtime_text("<html>error</html>") is False


def test_overlaps_any_gap():
    gaps = [(1000.0, 2000.0), (5000.0, 6000.0)]
    assert overlaps_any_gap(900.0, 150.0, gaps) is True
    assert overlaps_any_gap(3000.0, 500.0, gaps) is False
    assert overlaps_any_gap(5500.0, 0.0, gaps) is True


def test_an_benchmark_v2_preserves_v1():
    root = "results/l8_meeting_validation_completion_001"
    v1 = pd.read_csv(f"{root}/adaptive_normalization_benchmark.csv")
    v2 = pd.read_csv(f"{root}/adaptive_normalization_benchmark_v2.csv")
    assert set(v1["case_id"]).issubset(set(v2["case_id"]))
    assert len(v2) == len(v1) + 10
    assert (v2["category"] == "S4_FAINT_SCREENING_CANDIDATE").sum() == 6
