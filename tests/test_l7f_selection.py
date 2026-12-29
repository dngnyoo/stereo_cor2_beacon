"""Unit tests for L7-F LASCO-driven physical category assignment."""
import pandas as pd

from scripts.run_l7f_lasco_case_selection import assign_physical_categories


def test_assign_physical_categories():
    r_simple = pd.Series({
        "category": "Limb CME", "quality_index": "4 (Good)",
        "angular_width_deg": 65.0, "cdaw_linear_speed_kms": 450.0, "quality_remarks": "",
    })
    assert "S1_SIMPLE_ISOLATED" in assign_physical_categories(r_simple, nearby_pm6h=0, nearby_pm2h=0)

    r_fast_halo = pd.Series({
        "category": "Full Halo CME", "quality_index": "5 (Excellent)",
        "angular_width_deg": 360.0, "cdaw_linear_speed_kms": 1400.0, "quality_remarks": "",
    })
    cats = assign_physical_categories(r_fast_halo, nearby_pm6h=2, nearby_pm2h=1)
    assert "S2_FAST_GE1000" in cats and "S5_FULL_HALO" in cats and "S8_MULTIPLE_WITHIN_2H" in cats

    r_narrow_slow = pd.Series({
        "category": "Narrow CME", "quality_index": "3 (Typical)",
        "angular_width_deg": 18.0, "cdaw_linear_speed_kms": 210.0, "quality_remarks": "faint jet",
    })
    cats2 = assign_physical_categories(r_narrow_slow, nearby_pm6h=0, nearby_pm2h=0)
    assert "S3_SLOW_LE300" in cats2 and "S7_NARROW_LE30" in cats2 and "S4_FAINT_EXPLICIT_REMARK" in cats2
