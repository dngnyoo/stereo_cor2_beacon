"""Deterministic unit tests for RET-ST3 temporal surface linking & family association."""

from datetime import datetime, timezone
import numpy as np
import pytest

from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix
from experiments.ret_tracking.st3_family_engine import (
    LinkedSurface,
    ST3Surface,
    associate_families,
    compute_family_compatibility,
    compute_temporal_surface_compatibility,
    link_temporal_surfaces,
)


def make_vol(n_t=25, n_r=101, n_pa=360, dt_min=30.0, rsun_px=8.5):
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


def make_surface(sid, pas, t_indices, r_ref_px, t_ref_idx, v_kms, ts_unix, rsun_px, score_c=10.0, vol_ev=None, amp=4.0):
    v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))
    r_by_t_pa, ev_by_t_pa = {}, {}
    for ti in t_indices:
        rk = r_ref_px + v_px_s * (ts_unix[ti] - ts_unix[t_ref_idx])
        if 22.0 <= rk <= 122.5:
            for p in pas:
                r_by_t_pa[(ti, p % 360)] = float(rk)
                ev_by_t_pa[(ti, p % 360)] = float(amp)
                if vol_ev is not None:
                    ri = int(np.clip(round(rk - 22.0), 0, 100))
                    vol_ev[ti, max(0, ri - 1):min(101, ri + 2), p % 360] = amp
    obs = {ti for (ti, _) in r_by_t_pa}
    return ST3Surface(
        surface_id=sid, dataset_id="test", member_ridge_ids=[1], orig_hyp_ids=[1],
        pa_support={p % 360 for p in pas}, obs_indices=obs,
        r_by_t_pa=r_by_t_pa, ev_by_t_pa=ev_by_t_pa,
        v_by_pa={p % 360: v_kms for p in pas},
        v_mean_kms=v_kms, v_std_kms=0.0, max_score_c=score_c,
        t_start_idx=min(obs), t_end_idx=max(obs),
        t_start_unix=float(ts_unix[min(obs)]), t_end_unix=float(ts_unix[max(obs)]),
        fov_exit_outer=False, fov_entry_inner=False,
    )


def test_temporal_fragmentation_linking_and_gap_handling():
    ts_str, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol(n_t=25)
    # Surface fragmented across frames [2..8] and [11..18] (1.5h gap at frames 9,10)
    s1 = make_surface("S1", range(40, 50), range(2, 9), 40.0, 5, 300.0, ts_unix, rsun_px, vol_ev=vol_ev)
    s2 = make_surface("S2", range(40, 50), range(11, 19), 40.0, 5, 300.0, ts_unix, rsun_px, vol_ev=vol_ev)
    # Fill boundary frames 9,10 in vol_ev so T2 has evidence support
    v_px_s = float(kms_to_px_per_sec(300.0, rsun_px))
    for ti in (9, 10):
        rk = 40.0 + v_px_s * (ts_unix[ti] - ts_unix[5])
        ri = int(round(rk - 22.0))
        vol_ev[ti, ri - 1:ri + 2, 40:50] = 3.5

    e = compute_temporal_surface_compatibility(s1, s2, vol_ev, vol_val, r_px, ts_unix, rsun_px)
    assert e is not None
    assert e["frag_class"] == "temporally_separated_same_surface"
    assert e["mean_pred_res_px"] < 1.0

    linked, acc, _ = link_temporal_surfaces([s1, s2], [e], mode="T2")
    assert len(linked) == 1
    assert linked[0].member_surface_ids == ["S1", "S2"]
    assert len(acc) == 1


def test_fov_exit_classification():
    ts_str, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol(n_t=25)
    s1 = make_surface("S1", range(40, 50), range(2, 10), 110.0, 9, 120.0, ts_unix, rsun_px, vol_ev=vol_ev)
    s1.fov_exit_outer = True
    s2 = make_surface("S2", range(40, 50), range(11, 13), 110.0, 9, 120.0, ts_unix, rsun_px, vol_ev=vol_ev)
    e = compute_temporal_surface_compatibility(s1, s2, vol_ev, vol_val, r_px, ts_unix, rsun_px)
    assert e["frag_class"] == "fov_limited_exit"


def test_radial_ordering_expansion_and_multi_velocity_preservation():
    ts_str, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol(n_t=25)
    s_out = make_surface("S_OUT", range(80, 120), range(4, 14), 80.0, 8, 530.0, ts_unix, rsun_px, vol_ev=vol_ev)
    s_in = make_surface("S_IN", range(95, 115), range(4, 18), 45.0, 8, 240.0, ts_unix, rsun_px, vol_ev=vol_ev)

    linked, _, _ = link_temporal_surfaces([s_out, s_in], [], mode="T0")
    fc = compute_family_compatibility(linked[0], linked[1], ts_unix, rsun_px, vol_ev, vol_val, r_px)
    assert fc is not None
    assert fc["ordering_consistency"] == 1.0
    assert fc["n_reversals"] == 0
    assert fc["dv_expansion_kms"] == pytest.approx(290.0, abs=1.0)
    assert fc["dd_dt_px_hr"] > 0.0

    fams, acc, _ = associate_families(linked, [fc], strategy="F3")
    assert len(fams) == 1
    assert fams[0]["n_components"] == 2
    # Individual component velocities must be preserved, not averaged!
    assert sorted(fams[0]["v_list_kms"]) == [240.0, 530.0]


def test_prevent_transitive_false_family_merging():
    ts_str, ts_unix, r_px, vol_ev, vol_val, rsun_px = make_vol(n_t=25)
    # A (PA 20-50, T41 analog), B (PA 45-100, bridge), C (PA 95-120, T40 analog)
    # A & B overlap, B & C overlap, A & C have ZERO PA overlap -> clique check prevents A+B+C merge!
    sA = make_surface("A", range(20, 51), range(4, 15), 50.0, 8, 350.0, ts_unix, rsun_px, score_c=15.0, vol_ev=vol_ev)
    sB = make_surface("B", range(45, 101), range(4, 15), 85.0, 8, 530.0, ts_unix, rsun_px, score_c=14.0, vol_ev=vol_ev)
    sC = make_surface("C", range(95, 121), range(4, 15), 50.0, 8, 240.0, ts_unix, rsun_px, score_c=13.0, vol_ev=vol_ev)
    linked, _, _ = link_temporal_surfaces([sA, sB, sC], [], mode="T0")

    edges = []
    for i in range(3):
        for j in range(i + 1, 3):
            e = compute_family_compatibility(linked[i], linked[j], ts_unix, rsun_px, vol_ev, vol_val, r_px)
            if e is not None:
                edges.append(e)

    fams, _, _ = associate_families(linked, edges, strategy="F2", prevent_transitive=True)
    # A and C must never be in the same family
    for f in fams:
        m_ids = {l.member_surface_ids[0] for l in f["member_surfaces"]}
        assert not ({"A", "C"}.issubset(m_ids))


def test_circular_pa_family_backprojection():
    sx, sy = 126.6, 127.5
    r_px = 50.0
    # PA 359 and PA 0 are adjacent across North (+y)
    x359 = sx - r_px * np.sin(np.radians(359.0))
    y359 = sy + r_px * np.cos(np.radians(359.0))
    x0 = sx - r_px * np.sin(np.radians(0.0))
    y0 = sy + r_px * np.cos(np.radians(0.0))
    assert abs(x359 - x0) < 1.0
    assert abs(y359 - y0) < 0.1
