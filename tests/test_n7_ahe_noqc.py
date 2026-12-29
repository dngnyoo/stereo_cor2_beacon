"""Unit tests for Phase N7-AHE-Q QC-free AHE pilot."""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def test_n7_ahe_q_outputs():
    root = Path("results/n7_simple_ahe_noqc_001")
    comp = pd.read_csv(root / "pilot_variant_comparison.csv")
    assert set(comp["variant"]) == {"V0", "V4", "V5", "V6", "V7"}
    assert len(comp) == 25
    assert (root / "review/index.html").is_file()
    assert (root / "figures/fig_n7_ahe_q_comparison.png").is_file()
