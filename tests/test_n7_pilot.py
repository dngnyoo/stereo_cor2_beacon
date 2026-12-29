"""Unit tests for Phase N7 pilot normalization benchmark."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def test_n7_pilot_selection_and_warmup():
    root = Path("results/n7_meeting_benchmark_pilot_001")
    sel = pd.read_csv(root / "pilot_case_selection.csv")
    assert len(sel) == 9
    assert sel["category"].nunique() == 9

    warm = pd.read_csv(root / "warmup_context_audit.csv")
    assert len(warm) == 9
    assert warm["t24_satisfied_ge24_frames"].all()


def test_n7_pilot_outputs_and_decision_gate():
    root = Path("results/n7_meeting_benchmark_pilot_001")
    summ = json.loads((root / "pilot_summary.json").read_text(encoding="utf-8"))
    assert summ["n_pilot_cases"] == 9
    assert summ["n_variants"] == 3
    assert summ["total_runs_completed"] == 27
    assert summ["human_visual_review_completed"] is False

    comp = pd.read_csv(root / "pilot_variant_comparison.csv")
    assert len(comp) == 27
    assert set(comp["variant"]) == {"N0", "N1", "N3R6"}
    assert (comp.loc[comp["variant"] == "N0", "iou_vs_n0"] == 1.0).all()

    base = pd.read_csv(root / "baseline_reproduction_audit.csv")
    assert len(base) == 9
    assert (~base["exact_annual_equivalence_claimed"]).all()
