"""Unit tests for RET-ST2 cross-PA ridge association & surface construction."""

from datetime import datetime, timezone
import numpy as np
import pytest

from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.st2_cross_pa_engine import (
    ConsolidatedRidge,
    associate_surfaces,
    circular_pa_arc,
    circular_pa_diff_deg,
    compute_cross_pa_compatibility,
    compute_within_pa_pair_metrics,
    consolidate_within_pa_ridges,
    parse_utc_unix,
    reconstruct_hypothesis,
)


def make_vol(n_t=20, n_r=101, n_pa=360, dt_min=30.0, rsun_px=8.5):
    t0 = datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc)
    ts_str = [
        datetime.fromtimestamp(t0.timestamp() + i * dt_min * 60.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n_t)
    ]
    ts_unix = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    r_px = np.linspace(22.0, 122.5, n_r, dtype=np.float32)
    vol_ev = np.zeros((n_t, n_r, n_pa), dtype=np.float32)
    vol_val = np.ones((n_t, n_r, n_pa), dtype=bool)
    return ts_str, ts_unix, r_px, vol_ev, vol_val, rsun_px


def test_circular_pa_adjacency():
    assert circular_pa_diff_deg(0, 359) == 1.0
    assert circular_pa_diff_deg(359, 0) == 1.0
    assert circular_pa_diff_deg(358, 2) == 4.0
    assert circular_pa_arc(359, 1) == [359, 0, 1]
    assert circular_pa_arc(1, 359) == [1, 0, 359]


def test_utc_trajectory_reconstruction():
    ts_str, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol()
    row = {
        "dataset_id": "test",
        "pa_deg": 45,
        "v_kms": 300.0,
        "t_ref_utc": ts_str[10],
        "r_ref_px": 60.0,
        "active_start_utc": ts_str[5],
        "active_end_utc": ts_str[15],
        "score_a": 10.0,
        "score_b": 1.0,
        "score_c": 3.0,
        "direction_class": "outward",
    }
    h = reconstruct_hypothesis(1, row, ts_unix, vol_ev, vol_val, r_px, rsun_px)
    assert h.obs_indices == tuple(range(5, 16))
    assert h.r_by_obs[10] == pytest.approx(60.0, abs=1e-4)
    v_px_s = kms_to_px_per_sec(300.0, rsun_px)
    assert h.r_by_obs[15] == pytest.approx(60.0 + v_px_s * (ts_unix[15] - ts_unix[10]), abs=1e-4)


def test_missing_observations_excluded():
    ts_str, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol()
    vol_val[8, :, 45] = False  # Frame 8 masked at PA 45
    row = {
        "dataset_id": "test", "pa_deg": 45, "v_kms": 200.0,
        "t_ref_utc": ts_str[10], "r_ref_px": 50.0,
        "active_start_utc": ts_str[5], "active_end_utc": ts_str[15],
        "score_a": 10.0, "score_b": 1.0, "score_c": 3.0, "direction_class": "outward",
    }
    h = reconstruct_hypothesis(1, row, ts_unix, vol_ev, vol_val, r_px, rsun_px)
    assert 8 not in h.obs_indices
    assert len(h.obs_indices) == 10


def test_within_pa_duplicate_vs_parallel_and_diverging():
    ts_str, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol()
    # Anchor at PA 107, 250 km/s, r_ref=60 at t10
    h_anchor = reconstruct_hypothesis(1, {
        "dataset_id": "test", "pa_deg": 107, "v_kms": 250.0,
        "t_ref_utc": ts_str[10], "r_ref_px": 60.0,
        "active_start_utc": ts_str[5], "active_end_utc": ts_str[15],
        "score_a": 30.0, "score_b": 3.0, "score_c": 10.0, "direction_class": "outward",
    }, ts_unix, vol_ev, vol_val, r_px, rsun_px)

    # Overlapping window duplicate: shifted t_ref = t12, r_ref = 60 + v*1h
    r_at_12 = 60.0 + kms_to_px_per_sec(250.0, rsun_px) * 3600.0
    h_dup = reconstruct_hypothesis(2, {
        "dataset_id": "test", "pa_deg": 107, "v_kms": 260.0,
        "t_ref_utc": ts_str[12], "r_ref_px": r_at_12,
        "active_start_utc": ts_str[6], "active_end_utc": ts_str[16],
        "score_a": 28.0, "score_b": 2.8, "score_c": 9.5, "direction_class": "outward",
    }, ts_unix, vol_ev, vol_val, r_px, rsun_px)

    # Parallel slower/faster outer ridge at r_ref=105
    h_outer = reconstruct_hypothesis(3, {
        "dataset_id": "test", "pa_deg": 107, "v_kms": 580.0,
        "t_ref_utc": ts_str[10], "r_ref_px": 105.0,
        "active_start_utc": ts_str[5], "active_end_utc": ts_str[15],
        "score_a": 35.0, "score_b": 3.5, "score_c": 11.0, "direction_class": "outward",
    }, ts_unix, vol_ev, vol_val, r_px, rsun_px)

    pm_dup = compute_within_pa_pair_metrics(h_anchor, h_dup, ts_unix, rsun_px)
    assert pm_dup["relation_class"] == "nearly_identical_duplicate"

    pm_out = compute_within_pa_pair_metrics(h_anchor, h_outer, ts_unix, rsun_px)
    assert pm_out["relation_class"] == "diverging"

    ridges, mapping, _ = consolidate_within_pa_ridges(
        [h_anchor, h_dup, h_outer], ts_unix, rsun_px, mode="trajectory_overlap"
    )
    assert len(ridges) == 2  # Duplicate merged with anchor; outer preserved!


def test_prevent_transitive_over_merging_across_weak_bridge():
    ts_str, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol()
    # Build two parallel surfaces across PA 100, 101: inner at 50 px, outer at 80 px
    # Plus a fake bridge node at PA 102 at 65 px that is within 15 px? No, use 55 and 60:
    # Inner at PA 100 (r=50), PA 101 (r=50); Outer at PA 100 (r=60), PA 101 (r=55)
    # Edge (100_inner <-> 101_outer) has dr=5 px, edge (101_outer <-> 100_outer) has dr=5 px -> transitive conflict!
    obs = tuple(range(5, 15))
    r_100_in = ConsolidatedRidge(1, "t", 100, 250.0, 50.0, ts_str[10], ts_unix[10], 10, 1, 5, "outward", [1], obs, {i: 50.0 for i in obs}, {i: 2.0 for i in obs})
    r_100_out = ConsolidatedRidge(2, "t", 100, 250.0, 60.0, ts_str[10], ts_unix[10], 10, 1, 5, "outward", [2], obs, {i: 60.0 for i in obs}, {i: 2.0 for i in obs})
    r_101_out = ConsolidatedRidge(3, "t", 101, 250.0, 55.0, ts_str[10], ts_unix[10], 10, 1, 5, "outward", [3], obs, {i: 55.0 for i in obs}, {i: 2.0 for i in obs})

    edges = [
        {"ridge_id_1": 1, "ridge_id_2": 3, "n_common": 10, "t_iou": 1.0, "dr_median_px": 5.0, "dr_p90_px": 5.0, "dv_kms": 0.0, "valid_bridge_frac": 1.0, "ev_bridge_median": 2.0},
        {"ridge_id_1": 2, "ridge_id_2": 3, "n_common": 10, "t_iou": 1.0, "dr_median_px": 5.0, "dr_p90_px": 5.0, "dv_kms": 0.0, "valid_bridge_frac": 1.0, "ev_bridge_median": 2.0},
    ]
    surfs, _ = associate_surfaces([r_100_in, r_100_out, r_101_out], edges, strategy="C1", prevent_same_pa_conflict=True)
    # Conflict prevention guarantees ridge 1 and ridge 2 (both at PA 100) NEVER merge into the same surface
    for s in surfs:
        assert not ({1, 2}.issubset(set(s["member_ridge_ids"])))


def test_rd_backprojection_north_up_east_left():
    sx, sy, r = 126.6, 127.5, 50.0
    # PA 0 = North (+y)
    assert (sx - r * np.sin(0.0), sy + r * np.cos(0.0)) == pytest.approx((126.6, 177.5))
    # PA 90 = East (-x in north-up east-left COR2)
    assert (sx - r * np.sin(np.pi / 2), sy + r * np.cos(np.pi / 2)) == pytest.approx((76.6, 127.5))
