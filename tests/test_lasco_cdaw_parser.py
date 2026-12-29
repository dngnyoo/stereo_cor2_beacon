"""Unit tests for the SOHO/LASCO CDAW v2 monthly text catalog parser."""
from __future__ import annotations

import math

from scripts.fetch_and_parse_lasco_cdaw import parse_cdaw_text

SAMPLE = """\
# SOHO LASCO CME CATALOG
Date       Time      Angle  Width  Linear  2nd_order_Speed Accel  Mass    KE      MPA   Remarks
2009/12/16 04:30:05  101    45     280     250   310   330    2.1*  1.2e14  4.7e28  104  Poor Event
2010/12/12 06:12:00  Halo   360    650    ----  ----  ----  -----  ------  ------   88  Partial Halo; Very Poor Event
2024/05/10 08:24:05  Halo   360   1200    1100  1300  1350   10.5  -------  ------  215  Only C2
"""


def test_parse_cdaw_text_fields_and_missing_values():
    df = parse_cdaw_text(SAMPLE, source_file="sample.txt", source_url="https://example.org/sample.txt")
    assert len(df) == 3

    r0 = df.iloc[0]
    assert r0["event_id"] == "LASCO_CDAW_20091216_043005_PA101"
    assert r0["first_appearance_utc"] == "2009-12-16T04:30:05Z"
    assert r0["cpa_deg"] == 101.0
    assert r0["angular_width_deg"] == 45.0
    assert r0["linear_speed_km_s"] == 280.0
    assert r0["acceleration_m_s2"] == 2.1
    assert r0["is_poor_event"] is True or bool(r0["is_poor_event"]) is True
    assert bool(r0["is_very_poor_event"]) is False
    assert bool(r0["measurement_uncertain"]) is True

    r1 = df.iloc[1]
    assert r1["event_id"] == "LASCO_CDAW_20101212_061200_HALO"
    assert math.isnan(r1["cpa_deg"])
    assert bool(r1["is_halo"]) is True
    assert bool(r1["is_partial_halo"]) is True
    assert bool(r1["is_very_poor_event"]) is True
    assert bool(r1["is_poor_event"]) is False
    assert math.isnan(r1["acceleration_m_s2"])
    assert math.isnan(r1["mass_g"])

    r2 = df.iloc[2]
    assert bool(r2["is_only_c2"]) is True
    assert math.isnan(r2["mass_g"])
    assert r2["mpa_deg"] == 215.0
