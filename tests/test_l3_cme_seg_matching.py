"""Unit tests for Phase L3 CME-Seg-LASCO aggregation and bipartite temporal matching."""
import pandas as pd

from scripts.build_cme_seg_lasco_catalog import aggregate_cme_seg_events
from scripts.run_l3_validation import build_bipartite_matching


def test_aggregate_cme_seg_events_consistent():
    df = pd.DataFrame([
        {
            "Event": "2010-12-12T06:00:07", "Frames": 2, "Central_PA": 93, "MPA": 113,
            "Width": 78, "Category": "Limb CME", "QUALITY_INDEX": "4 (Good)",
            "Observation_Time": "2010-12-12T06:24:00", "Mask_File": "a.png",
        },
        {
            "Event": "2010-12-12T06:00:07", "Frames": 2, "Central_PA": 93, "MPA": 113,
            "Width": 78, "Category": "Limb CME", "QUALITY_INDEX": "4 (Good)",
            "Observation_Time": "2010-12-12T06:48:00", "Mask_File": "b.png",
        },
        {
            "Event": "2009-12-16T04:30:03", "Frames": 1, "Central_PA": 0, "MPA": 47,
            "Width": 360, "Category": "Full Halo CME", "QUALITY_INDEX": "5 (Excellent)",
            "Observation_Time": "2009-12-16T04:54:00", "Mask_File": "c.png",
        },
    ])
    events, audit = aggregate_cme_seg_events(df)
    assert len(events) == 2
    assert audit["frame_count_mismatches"] == 0
    assert audit["duplicate_event_obs_rows"] == 0
    e2 = events.iloc[1]
    assert e2["annotated_duration_minutes"] == 24.0
    assert e2["annotated_frame_count"] == 2
    assert not bool(e2["has_metadata_discrepancy"])
    assert bool(events.iloc[0]["is_full_halo"])


def test_bipartite_matching_1to1_and_ambiguity():
    ref = pd.DataFrame([
        {
            "reference_event_id": "R1",
            "event_dt": pd.Timestamp("2012-07-02T05:00:00Z"),
            "last_obs_dt": pd.Timestamp("2012-07-02T06:00:00Z"),
        },
        {
            "reference_event_id": "R2",
            "event_dt": pd.Timestamp("2012-07-02T12:00:00Z"),
            "last_obs_dt": pd.Timestamp("2012-07-02T13:00:00Z"),
        },
    ])
    pipe = pd.DataFrame([
        {
            "global_event_id": "P1",
            "first_mask_utc": pd.Timestamp("2012-07-02T05:30:00Z"),
            "last_mask_utc": pd.Timestamp("2012-07-02T07:00:00Z"),
        },
        {
            "global_event_id": "P2a",
            "first_mask_utc": pd.Timestamp("2012-07-02T12:20:00Z"),
            "last_mask_utc": pd.Timestamp("2012-07-02T14:00:00Z"),
        },
        {
            "global_event_id": "P2b",
            "first_mask_utc": pd.Timestamp("2012-07-02T12:50:00Z"),
            "last_mask_utc": pd.Timestamp("2012-07-02T14:30:00Z"),
        },
    ])
    cand, assign, st = build_bipartite_matching(ref, pipe, window_min=60.0, use_interval=False)
    assert len(cand) == 3
    assert st["groups_1_to_1"] == 1
    assert st["groups_1_to_many"] == 1
    assert st["matched_ref_inclusive"] == 2
    assert st["matched_ref_conservative_1to1"] == 2
    # Conservative assignment picks P2a (+20m) over P2b (+50m) for R2
    r2_match = assign[assign["reference_event_id"] == "R2"].iloc[0]
    assert r2_match["global_event_id"] == "P2a"
    assert r2_match["delta_t_min"] == 20.0
