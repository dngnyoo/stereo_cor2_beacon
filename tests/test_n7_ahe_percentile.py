"""Unit tests for Phase N7-AHE-T causal percentile T24 threshold."""
from __future__ import annotations

import numpy as np
import pytest

from cme_pipeline.stages.detection.detection import _threshold
from cme_pipeline.stages.detection.temporal_threshold import compute_temporal_threshold


def test_median_mad_matches_production_threshold():
    vals = np.array([0.1, 0.2, 0.3, 0.5, 1.2, 2.0, 3.5])
    prod = _threshold(vals, mad_multiplier=3.0)
    got = compute_temporal_threshold(vals, method="median_mad", mad_multiplier=3.0)
    assert np.isclose(prod, got, rtol=1e-12, atol=1e-12)


def test_percentile_threshold_bounded_and_ties():
    bounded = np.linspace(0.0, 1.0, 101)
    assert np.isclose(compute_temporal_threshold(bounded, method="percentile", quantile_q=0.95), 0.95)
    assert np.isclose(compute_temporal_threshold(bounded, method="percentile", quantile_q=0.99), 0.99)
    tied = np.full(50, 0.75)
    assert compute_temporal_threshold(tied, method="percentile", quantile_q=0.95) == 0.75


def test_invalid_and_insufficient_history():
    assert np.isnan(compute_temporal_threshold(np.array([]), method="percentile", quantile_q=0.95))
    assert np.isnan(compute_temporal_threshold(np.array([np.nan, np.inf]), method="percentile", quantile_q=0.95))
    with pytest.raises(ValueError):
        compute_temporal_threshold(np.array([0.1, 0.2]), method="unknown")
    with pytest.raises(ValueError):
        compute_temporal_threshold(np.array([0.1, 0.2]), method="percentile", quantile_q=1.0)
