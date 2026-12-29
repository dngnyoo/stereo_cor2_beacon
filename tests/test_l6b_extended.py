"""Unit tests for Phase L6b temporal clustering diagnostics."""
import numpy as np

from scripts.run_l6b_extended_comparison import compute_clustering_diagnostics


def test_clustering_diagnostics_distinguishes_uniform_vs_bursty():
    obs_days = {f"2011-01-{d:02d}" for d in range(1, 11)}
    # Uniform: 2 events/day on every single day (VMR == 0, zero_frac == 0)
    uni = np.concatenate([
        np.array([(d - 1) * 86400 + 3600, (d - 1) * 86400 + 43200], dtype=float)
        for d in range(1, 11)
    ])
    # Bursty: all 20 events on 2 storm days (VMR >> 1, zero_frac == 0.8)
    burst = np.concatenate([
        np.arange(0, 10) * 600.0,
        86400.0 + np.arange(0, 10) * 600.0,
    ])
    # Shift epoch to 2011-01-01 UTC
    t0 = 1293840000.0
    cu = compute_clustering_diagnostics(t0 + uni, obs_days, "UNIFORM", "TEST")
    cb = compute_clustering_diagnostics(t0 + burst, obs_days, "BURSTY", "TEST")
    assert cu["total_events"] == cb["total_events"] == 20
    assert cu["zero_event_day_fraction"] == 0.0
    assert cb["zero_event_day_fraction"] == 0.8
    assert cb["variance_to_mean_ratio"] > cu["variance_to_mean_ratio"]
    assert cb["frac_events_on_days_ge10"] == 1.0
    assert cu["frac_events_on_days_ge10"] == 0.0
