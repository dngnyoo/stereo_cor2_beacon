"""Unit tests for LASCO validation closeout (Pop B C1 null & AN v2 handoff)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def test_population_b_chance_agreement_artifact():
    p = Path("results/l8_meeting_validation_completion_001/population_b_chance_agreement.csv")
    df = pd.read_csv(p)
    assert set(df["window_h"]) == {2, 6, 12, 24}
    assert (df["n_perm"] == 1000).all()
    assert (df["obs_agreement"] >= 0.0).all() and (df["obs_agreement"] <= 1.0).all()
    assert (df["chance_agreement_c1"] >= 0.0).all() and (df["chance_agreement_c1"] <= 1.0).all()


def test_an_handoff_audit_and_manifest():
    root = Path("results/l8_meeting_validation_completion_001")
    audit = json.loads((root / "adaptive_normalization_handoff_audit.json").read_text(encoding="utf-8"))
    assert audit["n_cases"] == 38
    assert audit["visualization_only_rd_sufficient_for_rerun"] is False
    assert audit["c2_downtime_invalid_negative_intervals"] == 0
    man = pd.read_csv(root / "adaptive_normalization_handoff_manifest.csv")
    assert len(man) == 38
    assert man["baseline_family_masks_local"].all()
