"""Unit tests for Phase L6 multi-year external catalog comparison."""
import numpy as np
import pandas as pd

from scripts.run_l6_external_catalog_comparison import (
    exact_assignment_and_ambiguity,
    paired_bootstrap,
)


def test_exact_assignment_matches_bruteforce_2x2():
    # Two ref events, two pipe events: R0->P1 (10m) + R1->P0 (15m) vs R0->P0 (20m) + R1->P1 (20m)
    ref = np.array([1000.0, 2000.0])
    pipe = np.array([1000.0 + 1200.0, 1000.0 + 600.0])
    met, aud = exact_assignment_and_ambiguity(ref, pipe, window_min=60.0)
    assert aud["is_fully_exact"] is True
    assert met["n_cons_1to1"] == 2
    assert met["groups_many_to_many"] == 1


def test_paired_bootstrap_reproducible():
    rng = np.random.default_rng(0)
    fa = rng.random(40) > 0.2
    fb = rng.random(40) > 0.3
    blocks = np.repeat(np.arange(4), 10)
    r1 = paired_bootstrap(fa, fb, 0.5, 0.4, blocks, n_boot=50, seed=123)
    r2 = paired_bootstrap(fa, fb, 0.5, 0.4, blocks, n_boot=50, seed=123)
    assert r1 == r2
    assert r1["diff_obs_lo"] <= r1["diff_obs_hi"]
