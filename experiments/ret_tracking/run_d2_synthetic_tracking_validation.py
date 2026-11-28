#!/usr/bin/env python3
"""RET-D1-F & D2: 20-Case Synthetic Tracking Validation (T01-T20)."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d1f_temporal_decay_engine import (
    compute_d1f_volumes_at_t,
    get_extended_history_indices,
)
from experiments.ret_tracking.d2_continuous_localization import (
    circular_pa_diff_deg,
    extract_cme_candidates_at_t,
)
from experiments.ret_tracking.d2_continuous_tracker import D2ContinuousTracker
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix

OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_d2_continuous_tracking/synthetic_validation"
V_GRID = np.arange(0.0, 1501.0, 25.0)


def make_seq(n_t=16, dt_min=30.0, rsun_px=8.5):
    t0 = datetime(2024, 5, 10, 0, 0, 0, tzinfo=timezone.utc)
    ts_str = [
        datetime.fromtimestamp(t0.timestamp() + i * dt_min * 60.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n_t)
    ]
    ts_unix = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    r_px = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    return ts_str, ts_unix, r_px, rsun_px


def add_cme(
    ev, ts_unix, r_px, rsun_px, cpa_deg, width_deg, t_ref, r_ref, v_kms,
    amp=6.0, sigma_r=3.0, t_s=0, t_e=None, accel_kms_hr=0.0,
    multi_peak=False, width_growth_deg_per_frame=0.0,
):
    if t_e is None:
        t_e = len(ts_unix) - 1
    v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))
    a_px_s2 = float(kms_to_px_per_sec(accel_kms_hr, rsun_px)) / 3600.0
    pa_all = np.arange(360, dtype=np.float64)
    dpa = circular_pa_diff_deg(pa_all, cpa_deg)
    for ti in range(t_s, t_e + 1):
        dt = float(ts_unix[ti] - ts_unix[t_ref])
        rc = r_ref + v_px_s * dt + 0.5 * a_px_s2 * (dt ** 2)
        w_cur = width_deg + width_growth_deg_per_frame * (ti - t_s)
        sigma_pa = max(w_cur / 2.35, 3.0)
        ang_prof = np.exp(-0.5 * (dpa / sigma_pa) ** 2)
        if multi_peak:
            ang_prof *= (0.7 + 0.3 * np.cos(2.0 * np.pi * dpa / max(w_cur / 2.0, 10.0)))
        rad_prof = amp * np.exp(-0.5 * ((r_px - rc) / sigma_r) ** 2)
        ev[ti] += rad_prof[:, None] * ang_prof[None, :]


def build_20_cases() -> List[Dict[str, Any]]:
    ts_str, ts_unix, r_px, rsun_px = make_seq(n_t=16)
    cases = []

    def empty():
        return np.zeros((16, 101, 360), dtype=np.float32), np.ones((16, 101, 360), dtype=bool)

    # T01: Single constant-speed CME
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 100.0, 30.0, 4, 40.0, 350.0, t_s=2, t_e=13)
    cases.append({"id": "T01_const_cme", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(100.0, 30.0, 350.0, 2, 13)]})

    # T02: Slow outward CME
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 40.0, 28.0, 2, 35.0, 120.0, t_s=1, t_e=14)
    cases.append({"id": "T02_slow_cme", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(40.0, 28.0, 120.0, 1, 14)]})

    # T03: Broad outward CME
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 220.0, 75.0, 4, 40.0, 350.0, sigma_r=7.0, t_s=2, t_e=13)
    cases.append({"id": "T03_broad_cme", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(220.0, 75.0, 350.0, 2, 13)]})

    # T04: Accelerating CME
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 120.0, 30.0, 4, 35.0, 250.0, accel_kms_hr=45.0, t_s=2, t_e=12)
    cases.append({"id": "T04_accel_cme", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(120.0, 30.0, 350.0, 2, 12)]})

    # T05: Decelerating CME
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 120.0, 30.0, 4, 42.0, 500.0, accel_kms_hr=-40.0, t_s=2, t_e=13)
    cases.append({"id": "T05_decel_cme", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(120.0, 30.0, 400.0, 2, 13)]})

    # T06: Entering inner FOV boundary
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 75.0, 26.0, 5, 24.0, 350.0, t_s=5, t_e=14)
    cases.append({"id": "T06_enter_inner_fov", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(75.0, 26.0, 350.0, 5, 14)]})

    # T07: Exiting outer FOV boundary
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 75.0, 26.0, 2, 70.0, 500.0, t_s=1, t_e=9)
    cases.append({"id": "T07_exit_outer_fov", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(75.0, 26.0, 500.0, 1, 9)]})

    # T08: Two simultaneous CMEs at different PAs
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 60.0, 28.0, 4, 40.0, 350.0, t_s=2, t_e=13)
    add_cme(ev, ts_unix, r_px, rsun_px, 240.0, 28.0, 4, 42.0, 450.0, t_s=2, t_e=12)
    cases.append({"id": "T08_two_pas", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(60.0, 28.0, 350.0, 2, 13), (240.0, 28.0, 450.0, 2, 12)]})

    # T09: Two CMEs with overlapping angular ranges
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 95.0, 35.0, 4, 38.0, 320.0, t_s=2, t_e=13)
    add_cme(ev, ts_unix, r_px, rsun_px, 130.0, 35.0, 4, 65.0, 480.0, t_s=2, t_e=10)
    cases.append({"id": "T09_overlapping_pas", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(95.0, 35.0, 320.0, 2, 13), (130.0, 35.0, 480.0, 2, 10)]})

    # T10: Two CMEs at same PA, different radii/velocities
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 105.0, 26.0, 4, 72.0, 520.0, t_s=2, t_e=10)
    add_cme(ev, ts_unix, r_px, rsun_px, 105.0, 26.0, 4, 35.0, 220.0, t_s=2, t_e=14)
    cases.append({"id": "T10_same_pa_two_cmes", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(105.0, 26.0, 520.0, 2, 10), (105.0, 26.0, 220.0, 2, 14)]})

    # T11: Broad CME with multiple evidence peaks
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 180.0, 70.0, 4, 40.0, 350.0, multi_peak=True, t_s=2, t_e=13)
    cases.append({"id": "T11_broad_multipeak", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(180.0, 70.0, 350.0, 2, 13)]})

    # T12: Temporarily fragmented CME (weak frame 7)
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 100.0, 30.0, 4, 40.0, 350.0, t_s=2, t_e=13)
    ev[7] *= 0.1
    cases.append({"id": "T12_temp_fragmented", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(100.0, 30.0, 350.0, 2, 13)]})

    # T13: CME with changing angular width
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 140.0, 20.0, 4, 40.0, 350.0, width_growth_deg_per_frame=3.0, t_s=2, t_e=13)
    cases.append({"id": "T13_growing_width", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(140.0, 35.0, 350.0, 2, 13)]})

    # T14: CME near 0/360 PA boundary
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 358.0, 36.0, 4, 40.0, 350.0, t_s=2, t_e=13)
    cases.append({"id": "T14_pa_wraparound", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(358.0, 36.0, 350.0, 2, 13)]})

    # T15: Irregular observation cadence
    ts_str_irr = []
    t0 = datetime(2024, 5, 10, 0, 0, 0, tzinfo=timezone.utc)
    cum_min = 0.0
    dts = [20, 45, 25, 50, 30, 20, 55, 25, 35, 45, 20, 30, 50, 25, 30, 30]
    for i in range(16):
        ts_str_irr.append(datetime.fromtimestamp(t0.timestamp() + cum_min * 60.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S"))
        cum_min += dts[i]
    ts_irr = np.array([parse_utc_unix(s) for s in ts_str_irr], dtype=np.float64)
    ev, val = empty()
    add_cme(ev, ts_irr, r_px, rsun_px, 100.0, 30.0, 4, 40.0, 350.0, t_s=2, t_e=13)
    cases.append({"id": "T15_irregular_cadence", "ev": ev, "val": val, "ts_str": ts_str_irr, "ts": ts_irr, "gt": [(100.0, 30.0, 350.0, 2, 13)]})

    # T16: Missing observation (frame 8 masked)
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 100.0, 30.0, 4, 40.0, 350.0, t_s=2, t_e=13)
    val[8, :, :] = False
    cases.append({"id": "T16_missing_frame", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(100.0, 30.0, 350.0, 2, 13)]})

    # T17: Strong stationary streamer & weak CME (separate PA)
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 110.0, 20.0, 4, 55.0, 0.0, amp=12.0, t_s=0, t_e=15)
    add_cme(ev, ts_unix, r_px, rsun_px, 240.0, 26.0, 4, 45.0, 350.0, amp=4.0, t_s=2, t_e=13)
    cases.append({"id": "T17_streamer_and_weak_cme", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(240.0, 26.0, 350.0, 2, 13)]})

    # T18: Current-frame artifact (frame 10)
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 145.0, 15.0, 10, 35.0, 0.0, amp=18.0, t_s=10, t_e=10)
    cases.append({"id": "T18_cur_artifact", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": []})

    # T19: Historical-frame artifact (frame 6)
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 145.0, 15.0, 6, 55.0, 0.0, amp=18.0, t_s=6, t_e=6)
    cases.append({"id": "T19_hist_artifact", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": []})

    # T20: CME disappearance with residual historical evidence (stops at frame 8)
    ev, val = empty()
    add_cme(ev, ts_unix, r_px, rsun_px, 100.0, 28.0, 4, 42.0, 350.0, t_s=2, t_e=8)
    cases.append({"id": "T20_disappearance", "ev": ev, "val": val, "ts_str": ts_str, "ts": ts_unix, "gt": [(100.0, 28.0, 350.0, 2, 8)]})

    return cases


def run_synthetic_tracking():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, _, r_px, rsun_px = make_seq(n_t=16)
    cases = build_20_cases()
    methods = [
        ("D1-E2_F0", None, False),
        ("D1-F1_tau3h", 3.0, False),
        ("D1-F2_tau3h", 3.0, True),
    ]

    rows = []
    for c in cases:
        for mname, tau, ext_hist in methods:
            tracker = D2ContinuousTracker(rsun_px=rsun_px)
            for ti in range(len(c["ts"])):
                if ext_hist:
                    win, _ = get_extended_history_indices(c["ts"], ti)
                else:
                    win, _ = get_trailing_window_indices(c["ts"], ti, win_hours=6.0)
                vols = compute_d1f_volumes_at_t(
                    c["ev"], c["val"], r_px, c["ts"], ti, win, V_GRID, rsun_px, tau_hours=tau
                )
                cands, _ = extract_cme_candidates_at_t(
                    vols["d_neff"], vols["n_valid"], vols["current_ev"], vols["current_val"],
                    V_GRID, r_px, ti, c["ts_str"][ti], n_eff_vol=vols["n_eff"],
                )
                tracker.step(ti, ti + 1, c["ts_str"][ti], float(c["ts"][ti]), cands, vols["current_ev"], vols["current_val"], r_px)

            summaries = tracker.summarize_tracks()
            active_trks = [s for s in summaries if s["n_obs"] >= 2]
            n_gt = len(c["gt"])
            cpa_errs, w_errs, v_errs, false_pers = [], [], [], []
            for gt_cpa, gt_w, gt_v, gt_ts, gt_te in c["gt"]:
                # Best matching track by circular CPA
                if active_trks:
                    best_s = min(active_trks, key=lambda s: abs(float(circular_pa_diff_deg(s["mean_cpa_deg"], gt_cpa))))
                    cpa_errs.append(abs(float(circular_pa_diff_deg(best_s["mean_cpa_deg"], gt_cpa))))
                    w_errs.append(abs(best_s["mean_width_deg"] - gt_w))
                    v_errs.append(abs(best_s["mean_v_score_kms"] - gt_v))
                    trk_obj = tracker.all_tracks[best_s["track_id"]]
                    last_obs_t = max(r.t_idx for r in trk_obj.history if r.is_observed)
                    false_pers.append(max(0, last_obs_t - gt_te))

            rows.append({
                "case_id": c["id"],
                "method": mname,
                "n_gt_events": n_gt,
                "n_tracks_total": len(summaries),
                "n_tracks_ge2obs": len(active_trks),
                "mean_cpa_err_deg": round(float(np.mean(cpa_errs)), 2) if cpa_errs else np.nan,
                "mean_width_err_deg": round(float(np.mean(w_errs)), 2) if w_errs else np.nan,
                "mean_v_err_kms": round(float(np.mean(v_errs)), 1) if v_errs else np.nan,
                "max_false_persist_frames": int(max(false_pers)) if false_pers else 0,
            })

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "d2_synthetic_20_cases.csv", index=False)
    print("Saved 20-case synthetic tracking validation:", OUT_DIR / "d2_synthetic_20_cases.csv")
    print(df.to_string(index=False))


if __name__ == "__main__":
    run_synthetic_tracking()
