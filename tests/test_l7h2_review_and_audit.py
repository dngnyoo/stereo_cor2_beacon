"""Unit tests for L7-H2 full extraction audit and blinded HTML review interface."""
from __future__ import annotations

import json
from pathlib import Path

from scripts.build_l7h2_review_html import GROUP_ORDER, assign_group


def test_assign_group_covers_all_ten_groups():
    groups = {
        assign_group("L7F3_V3", "S1_SIMPLE_ISOLATED"),
        assign_group("L7F3_V3", "S2_FAST_GE1000"),
        assign_group("L7F3_V3", "S3_SLOW_LE300"),
        assign_group("FAINT_SCREENING", "S4_FAINT_SCREENING"),
        assign_group("L7F3_V3", "S5_FULL_HALO"),
        assign_group("L7F3_V3", "S7_NARROW_LE30"),
        assign_group("L7F3_V3", "S8_MULTIPLE_WITHIN_2H"),
        assign_group("L7F3_V3", "S10_QUIET_PERIOD"),
        assign_group("L7_DIAGNOSTIC_60", "ONLY_E12"),
        assign_group("HISTORICAL_REGRESSION", "HIST_MULTIPLE_CME"),
    }
    assert groups == {k for k, _ in GROUP_ORDER}


def test_l7h2_final_audit_and_html_exist():
    root = Path("results/l7_case_visualization_001")
    audit = json.loads((root / "l7h2_final_audit.json").read_text(encoding="utf-8"))
    assert audit["rendered_cases"] == 135
    assert audit["missing_cases_count"] == 0
    assert audit["timestamp_mismatches"] == 0
    assert audit["pair_index_mismatches"] == 0
    assert audit["total_unique_npz_frames"] == 3142

    html_p = root / "review/index.html"
    assert html_p.is_file()
    html_txt = html_p.read_text(encoding="utf-8")
    assert "Reveal Context / Catalog Details" in html_txt
    assert "Export CSV" in html_txt
    assert "Export JSON" in html_txt
