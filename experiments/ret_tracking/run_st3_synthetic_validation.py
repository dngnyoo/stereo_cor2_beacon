#!/usr/bin/env python3
"""RET-ST3: 12-Case Synthetic Temporal Linking & Family Association Validation Suite."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix
from experiments.ret_tracking.st3_family_engine import (
    ST3Surface,
    associate_families,
    compute_family_compatibility,
    compute_temporal_surface_compatibility,
    link_temporal_surfaces,
)

OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st3_multi_surface_family/synthetic_validation"


def make_vol(n_t=30, dt_min=30.0, rsun_px=8.5):
    t0 = datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc)
    ts_str = [
        datetime.fromtimestamp(t0.timestamp() + i * dt_min * 60.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n_t)
    ]
    ts_unix = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    r_px = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    return ts_str, ts_unix, r_px, rsun_px


def make_surf(sid, pas, t_indices, r_ref, t_ref_idx, v_kms, ts_unix, rsun_px, vol_ev, score_c=10.0, amp=4.0, fov_exit=False):
    v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))
    r_by_t_pa, ev_by_t_pa = {}, {}
    for ti in t_indices:
        rk = r_ref + v_px_s * (ts_unix[ti] - ts_unix[t_ref_idx])
        if 22.0 <= rk <= 122.5:
            for p in pas:
                pm = p % 360
                r_by_t_pa[(ti, pm)] = float(rk)
                ev_by_t_pa[(ti, pm)] = float(amp)
                ri = int(np.clip(round(rk - 22.0), 0, 100))
                vol_ev[ti, max(0, ri - 1):min(101, ri + 2), pm] = amp
    obs = {ti for (ti, _) in r_by_t_pa}
    return ST3Surface(
        surface_id=sid, dataset_id="synth", member_ridge_ids=[1], orig_hyp_ids=[1],
        pa_support={p % 360 for p in pas}, obs_indices=obs,
        r_by_t_pa=r_by_t_pa, ev_by_t_pa=ev_by_t_pa,
        v_by_pa={p % 360: v_kms for p in pas},
        v_mean_kms=v_kms, v_std_kms=0.0, max_score_c=score_c,
        t_start_idx=min(obs), t_end_idx=max(obs),
        t_start_unix=float(ts_unix[min(obs)]), t_end_unix=float(ts_unix[max(obs)]),
        fov_exit_outer=fov_exit, fov_entry_inner=False,
    )


def run_synthetic_suite():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts_str, ts_unix, r_px, rsun_px = make_vol(n_t=30)

    cases = []

    # 1. Single uninterrupted surface
    ev, val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    surfs = [make_surf("S1", range(40, 60), range(4, 18), 55.0, 10, 320.0, ts_unix, rsun_px, ev)]
    cases.append(("S01_single_uninterrupted", 1, 1, ev, val, surfs))

    # 2. One surface fragmented across temporal windows
    ev, val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    s1 = make_surf("S1", range(40, 60), range(4, 11), 55.0, 10, 320.0, ts_unix, rsun_px, ev)
    s2 = make_surf("S2", range(40, 60), range(11, 18), 55.0, 10, 320.0, ts_unix, rsun_px, ev)
    cases.append(("S02_temporal_window_frag", 1, 1, ev, val, [s1, s2]))

    # 3. One surface interrupted by an observation gap (with evidence bridge)
    ev, val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    s1 = make_surf("S1", range(40, 60), range(3, 9), 50.0, 8, 280.0, ts_unix, rsun_px, ev)
    s2 = make_surf("S2", range(40, 60), range(12, 19), 50.0, 8, 280.0, ts_unix, rsun_px, ev)
    v_px_s = float(kms_to_px_per_sec(280.0, rsun_px))
    for ti in (9, 10, 11):
        rk = 50.0 + v_px_s * (ts_unix[ti] - ts_unix[8])
        ri = int(round(rk - 22.0))
        ev[ti, max(0, ri - 1):min(101, ri + 2), 40:60] = 3.0
    cases.append(("S03_observation_gap", 1, 1, ev, val, [s1, s2]))

    # 4. Two nested surfaces with different outward velocities (T40 analog)
    ev, val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    s_out = make_surf("S_OUT", range(70, 130), range(5, 13), 85.0, 8, 530.0, ts_unix, rsun_px, ev, score_c=14.0)
    s_in = make_surf("S_IN", range(90, 118), range(5, 17), 50.0, 8, 240.0, ts_unix, rsun_px, ev, score_c=13.0)
    cases.append(("S04_nested_diff_vel", 2, 1, ev, val, [s_out, s_in]))

    # 5. Two nested surfaces with similar velocities
    ev, val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    s_out = make_surf("S_OUT", range(180, 220), range(5, 15), 82.0, 8, 340.0, ts_unix, rsun_px, ev)
    s_in = make_surf("S_IN", range(185, 215), range(5, 15), 50.0, 8, 310.0, ts_unix, rsun_px, ev)
    cases.append(("S05_nested_similar_vel", 2, 1, ev, val, [s_out, s_in]))

    # 6. Two independent CMEs with overlapping PA support (separated in launch/origin by >6h)
    ev, val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    s1 = make_surf("S1", range(40, 65), range(2, 14), 55.0, 6, 300.0, ts_unix, rsun_px, ev)
    s2 = make_surf("S2", range(45, 70), range(16, 28), 55.0, 20, 300.0, ts_unix, rsun_px, ev)
    cases.append(("S06_overlap_pa_diff_time", 2, 2, ev, val, [s1, s2]))

    # 7. Successive events propagating through same PA range simultaneously (distinct origins!)
    ev, val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    s_early = make_surf("S_EARLY", range(200, 230), range(8, 16), 95.0, 10, 280.0, ts_unix, rsun_px, ev)
    s_late = make_surf("S_LATE", range(200, 230), range(8, 18), 35.0, 10, 280.0, ts_unix, rsun_px, ev)
    # Note: at t10, r_early=95 (launched ~7.5h earlier) vs r_late=35 (launched ~1.5h earlier) -> dt_launch = 6.0 hr > 4.5h!
    cases.append(("S07_successive_same_pa", 2, 2, ev, val, [s_early, s_late]))

    # 8. Broad family with angularly fragmented components
    ev, val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    s_env = make_surf("S_ENV", range(180, 280), range(5, 13), 75.0, 8, 450.0, ts_unix, rsun_px, ev)
    s_c1 = make_surf("S_C1", range(190, 220), range(5, 14), 48.0, 8, 300.0, ts_unix, rsun_px, ev)
    s_c2 = make_surf("S_C2", range(240, 270), range(5, 14), 48.0, 8, 300.0, ts_unix, rsun_px, ev)
    cases.append(("S08_broad_multi_comp", 3, 2, ev, val, [s_env, s_c1, s_c2])) # Note: C1 and C2 don't overlap PA so clique keeps S_ENV with strongest or separate

    # 9. Family spanning PA 359/0
    ev, val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    s_out = make_surf("S_OUT", range(345, 375), range(5, 13), 80.0, 8, 480.0, ts_unix, rsun_px, ev)
    s_in = make_surf("S_IN", range(350, 370), range(5, 16), 45.0, 8, 250.0, ts_unix, rsun_px, ev)
    cases.append(("S09_wrap_359_0", 2, 1, ev, val, [s_out, s_in]))

    # 10. Three surfaces creating misleading transitive association (T41 + T40_outer + T40_inner)
    ev, val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    sA = make_surf("T41", range(15, 68), range(5, 16), 55.0, 8, 350.0, ts_unix, rsun_px, ev, score_c=17.0)
    sB = make_surf("T40_OUT", range(65, 130), range(5, 13), 85.0, 8, 530.0, ts_unix, rsun_px, ev, score_c=14.0)
    sC = make_surf("T40_IN", range(93, 118), range(5, 17), 50.0, 8, 240.0, ts_unix, rsun_px, ev, score_c=13.0)
    cases.append(("S10_transitive_trap", 3, 2, ev, val, [sA, sB, sC]))

    # 11. Crossing trajectories belonging to different events
    ev, val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    s_slow = make_surf("S_SLOW", range(120, 145), range(4, 18), 60.0, 10, 150.0, ts_unix, rsun_px, ev)
    s_fast = make_surf("S_FAST", range(120, 145), range(6, 15), 60.0, 10, 600.0, ts_unix, rsun_px, ev)
    cases.append(("S11_crossing_events", 2, 2, ev, val, [s_slow, s_fast]))

    # 12. Outer surface leaving FOV before inner component
    ev, val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    s_out = make_surf("S_OUT", range(80, 120), range(4, 10), 85.0, 6, 600.0, ts_unix, rsun_px, ev, fov_exit=True)
    s_in = make_surf("S_IN", range(85, 115), range(4, 18), 50.0, 6, 250.0, ts_unix, rsun_px, ev)
    cases.append(("S12_outer_fov_exit_early", 2, 1, ev, val, [s_out, s_in]))

    rows = []
    for cid, exp_linked, exp_fams, ev, val, surfs in cases:
        t_edges = []
        for i in range(len(surfs)):
            for j in range(i + 1, len(surfs)):
                e = compute_temporal_surface_compatibility(surfs[i], surfs[j], ev, val, r_px, ts_unix, rsun_px)
                if e is not None:
                    t_edges.append(e)

        for t_mode in ("T0", "T1", "T2"):
            linked, acc_t, _ = link_temporal_surfaces(surfs, t_edges, mode=t_mode)
            f_edges = []
            for i in range(len(linked)):
                for j in range(i + 1, len(linked)):
                    fe = compute_family_compatibility(linked[i], linked[j], ts_unix, rsun_px, ev, val, r_px)
                    if fe is not None:
                        f_edges.append(fe)

            for f_strat in ("F0", "F1", "F2", "F3"):
                if t_mode != "T2" and f_strat != "F3":
                    continue
                fams, acc_f, _ = associate_families(linked, f_edges, strategy=f_strat)
                rows.append({
                    "case_id": cid,
                    "t_mode": t_mode,
                    "f_strategy": f_strat,
                    "n_orig_surfaces": len(surfs),
                    "expected_linked": exp_linked,
                    "recovered_linked": len(linked),
                    "expected_families": exp_fams,
                    "recovered_families": len(fams),
                    "linked_match": (len(linked) == exp_linked),
                    "family_match": (len(fams) == exp_fams),
                })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "st3_synthetic_validation.csv", index=False)
    print("ST3 12-Case Synthetic Validation (T2 + F0/F1/F2/F3):")
    t2_df = df[df["t_mode"] == "T2"]
    print(t2_df.pivot(index="case_id", columns="f_strategy", values="recovered_families").join(
        t2_df.groupby("case_id")[["expected_families", "recovered_linked", "expected_linked"]].first()
    ).to_string())


if __name__ == "__main__":
    run_synthetic_suite()
