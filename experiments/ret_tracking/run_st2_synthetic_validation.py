#!/usr/bin/env python3
"""RET-ST2: 10-Case Synthetic Surface Association Validation Suite."""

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

from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.st2_cross_pa_engine import (
    associate_surfaces,
    circular_pa_diff_deg,
    compute_cross_pa_compatibility,
    consolidate_within_pa_ridges,
    parse_utc_unix,
    reconstruct_hypothesis,
)

OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st2_cross_pa_association/synthetic_validation"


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


def add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, t_ref_idx, r_ref_fn, v_fn, amp=5.0, sigma_r=2.0, t_start_idx=0, t_end_idx=None):
    if t_end_idx is None:
        t_end_idx = len(ts_unix) - 1
    t_ref = ts_unix[t_ref_idx]
    for pa in pas:
        pa_i = int(pa) % 360
        r_ref = float(r_ref_fn(pa))
        v_kms = float(v_fn(pa))
        v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))
        for ti in range(t_start_idx, t_end_idx + 1):
            rc = r_ref + v_px_s * (ts_unix[ti] - t_ref)
            vol_ev[ti, :, pa_i] += amp * np.exp(-0.5 * ((r_px - rc) / sigma_r) ** 2)


def make_hyps(ts_str, ts_unix, vol_ev, vol_val, r_px, rsun_px, specs):
    hyps = []
    hid = 1
    for sp in specs:
        for pa in sp["pas"]:
            row = {
                "dataset_id": "synth",
                "pa_deg": int(pa) % 360,
                "v_kms": float(sp["v_fn"](pa)),
                "t_ref_utc": ts_str[sp["t_ref_idx"]],
                "r_ref_px": float(sp["r_ref_fn"](pa)),
                "active_start_utc": ts_str[sp["t_s_idx"]],
                "active_end_utc": ts_str[sp["t_e_idx"]],
                "score_a": 30.0,
                "score_b": 3.0,
                "score_c": float(sp.get("score_c", 10.0)),
                "direction_class": "outward",
            }
            hyps.append(reconstruct_hypothesis(hid, row, ts_unix, vol_ev, vol_val, r_px, rsun_px))
            hid += 1
    return hyps


def run_synthetic_validation():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts_str, ts_unix, r_px, _, _, rsun_px = make_vol(n_t=30)

    cases = []

    # 1. One coherent outward surface
    vol_ev, vol_val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    pas = list(range(40, 61))
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 10, lambda p: 60.0, lambda p: 320.0, t_start_idx=4, t_end_idx=16)
    hyps = make_hyps(ts_str, ts_unix, vol_ev, vol_val, r_px, rsun_px, [{"pas": pas, "t_ref_idx": 10, "r_ref_fn": lambda p: 60.0, "v_fn": lambda p: 320.0, "t_s_idx": 4, "t_e_idx": 16}])
    cases.append(("S01_coherent_surface", "1. Single Coherent Surface", 1, vol_ev, vol_val, hyps, 1))

    # 2. Smoothly varying velocity across PA
    vol_ev, vol_val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    pas = list(range(180, 221))
    v_var = lambda p: 260.0 + 180.0 * np.sin(np.pi * (p - 180) / 40.0)
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 10, lambda p: 60.0, v_var, t_start_idx=5, t_end_idx=15)
    hyps = make_hyps(ts_str, ts_unix, vol_ev, vol_val, r_px, rsun_px, [{"pas": pas, "t_ref_idx": 10, "r_ref_fn": lambda p: 60.0, "v_fn": v_var, "t_s_idx": 5, "t_e_idx": 15}])
    cases.append(("S02_varying_velocity", "2. Smoothly Varying Velocity Across PA", 1, vol_ev, vol_val, hyps, 1))

    # 3. Two parallel surfaces with similar velocities but different radii
    vol_ev, vol_val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    pas = list(range(95, 116))
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 10, lambda p: 50.0, lambda p: 280.0, t_start_idx=5, t_end_idx=15)
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 10, lambda p: 88.0, lambda p: 300.0, t_start_idx=5, t_end_idx=15)
    hyps = make_hyps(ts_str, ts_unix, vol_ev, vol_val, r_px, rsun_px, [
        {"pas": pas, "t_ref_idx": 10, "r_ref_fn": lambda p: 50.0, "v_fn": lambda p: 280.0, "t_s_idx": 5, "t_e_idx": 15},
        {"pas": pas, "t_ref_idx": 10, "r_ref_fn": lambda p: 88.0, "v_fn": lambda p: 300.0, "t_s_idx": 5, "t_e_idx": 15},
    ])
    cases.append(("S03_two_parallel", "3. Two Parallel Surfaces (50 vs 88 px)", 2, vol_ev, vol_val, hyps, 1))

    # 4. Two diverging surfaces (T40 inner/outer analog)
    vol_ev, vol_val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    pas = list(range(100, 116))
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 10, lambda p: 60.0, lambda p: 250.0, t_start_idx=5, t_end_idx=16)
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 10, lambda p: 98.0, lambda p: 580.0, t_start_idx=5, t_end_idx=12)
    hyps = make_hyps(ts_str, ts_unix, vol_ev, vol_val, r_px, rsun_px, [
        {"pas": pas, "t_ref_idx": 10, "r_ref_fn": lambda p: 60.0, "v_fn": lambda p: 250.0, "t_s_idx": 5, "t_e_idx": 16},
        {"pas": pas, "t_ref_idx": 10, "r_ref_fn": lambda p: 98.0, "v_fn": lambda p: 580.0, "t_s_idx": 5, "t_e_idx": 12},
    ])
    cases.append(("S04_two_diverging", "4. Two Diverging Surfaces (250 vs 580 km/s)", 2, vol_ev, vol_val, hyps, 1))

    # 5. Two unrelated events with overlapping PA ranges (separated in time)
    vol_ev, vol_val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    pas = list(range(20, 36))
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 5, lambda p: 55.0, lambda p: 300.0, t_start_idx=1, t_end_idx=10)
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 22, lambda p: 55.0, lambda p: 300.0, t_start_idx=18, t_end_idx=28)
    hyps = make_hyps(ts_str, ts_unix, vol_ev, vol_val, r_px, rsun_px, [
        {"pas": pas, "t_ref_idx": 5, "r_ref_fn": lambda p: 55.0, "v_fn": lambda p: 300.0, "t_s_idx": 1, "t_e_idx": 10},
        {"pas": pas, "t_ref_idx": 22, "r_ref_fn": lambda p: 55.0, "v_fn": lambda p: 300.0, "t_s_idx": 18, "t_e_idx": 28},
    ])
    cases.append(("S05_unrelated_time", "5. Two Time-Separated Events (Same PA)", 2, vol_ev, vol_val, hyps, 1))

    # 6. Surface crossing PA 359/0
    vol_ev, vol_val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    pas = list(range(350, 371))  # 350..359, 0..10
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 10, lambda p: 60.0, lambda p: 350.0, t_start_idx=5, t_end_idx=15)
    hyps = make_hyps(ts_str, ts_unix, vol_ev, vol_val, r_px, rsun_px, [{"pas": pas, "t_ref_idx": 10, "r_ref_fn": lambda p: 60.0, "v_fn": lambda p: 350.0, "t_s_idx": 5, "t_e_idx": 15}])
    cases.append(("S06_wrap_359_0", "6. Surface Crossing PA 359/0", 1, vol_ev, vol_val, hyps, 1))

    # 7. Surface with missing angular support (gap at PA 50, 51 -> max_dpa=1 splits into 2, max_dpa=3 bridges)
    vol_ev, vol_val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    pas = [p for p in range(40, 61) if p not in (50, 51)]
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 10, lambda p: 60.0, lambda p: 320.0, t_start_idx=5, t_end_idx=15)
    hyps = make_hyps(ts_str, ts_unix, vol_ev, vol_val, r_px, rsun_px, [{"pas": pas, "t_ref_idx": 10, "r_ref_fn": lambda p: 60.0, "v_fn": lambda p: 320.0, "t_s_idx": 5, "t_e_idx": 15}])
    cases.append(("S07_missing_pa_gap", "7. Missing Angular Support (2-deg Gap)", 1, vol_ev, vol_val, hyps, 3))

    # 8. Overlapping sliding-window duplicates
    vol_ev, vol_val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    pas = list(range(70, 86))
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 10, lambda p: 60.0, lambda p: 300.0, t_start_idx=4, t_end_idx=18)
    r_at_12 = 60.0 + kms_to_px_per_sec(300.0, rsun_px) * (ts_unix[12] - ts_unix[10])
    hyps = make_hyps(ts_str, ts_unix, vol_ev, vol_val, r_px, rsun_px, [
        {"pas": pas, "t_ref_idx": 10, "r_ref_fn": lambda p: 60.0, "v_fn": lambda p: 300.0, "t_s_idx": 4, "t_e_idx": 16, "score_c": 12.0},
        {"pas": pas, "t_ref_idx": 12, "r_ref_fn": lambda p: r_at_12, "v_fn": lambda p: 310.0, "t_s_idx": 6, "t_e_idx": 18, "score_c": 11.5},
    ])
    cases.append(("S08_window_duplicates", "8. Overlapping Window Duplicates", 1, vol_ev, vol_val, hyps, 1))

    # 9. Crossing trajectories
    vol_ev, vol_val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    pas = list(range(130, 146))
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 10, lambda p: 65.0, lambda p: 150.0, t_start_idx=4, t_end_idx=16)
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas, 10, lambda p: 65.0, lambda p: 600.0, t_start_idx=6, t_end_idx=14)
    hyps = make_hyps(ts_str, ts_unix, vol_ev, vol_val, r_px, rsun_px, [
        {"pas": pas, "t_ref_idx": 10, "r_ref_fn": lambda p: 65.0, "v_fn": lambda p: 150.0, "t_s_idx": 4, "t_e_idx": 16},
        {"pas": pas, "t_ref_idx": 10, "r_ref_fn": lambda p: 65.0, "v_fn": lambda p: 600.0, "t_s_idx": 6, "t_e_idx": 14},
    ])
    cases.append(("S09_crossing", "9. Crossing Surfaces (150 vs 600 km/s)", 2, vol_ev, vol_val, hyps, 1))

    # 10. Weak bridge that could falsely merge two distinct surfaces
    vol_ev, vol_val = np.zeros((30, 101, 360), dtype=np.float32), np.ones((30, 101, 360), dtype=bool)
    pas_a = list(range(240, 251))
    pas_b = list(range(251, 261))
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas_a, 10, lambda p: 55.0, lambda p: 300.0, t_start_idx=5, t_end_idx=15)
    add_surface_to_vol(vol_ev, ts_unix, r_px, rsun_px, pas_b, 10, lambda p: 60.0, lambda p: 300.0, t_start_idx=5, t_end_idx=15)
    # Zero out bridge evidence at PA 250-251 boundary? Actually dr=5 px is within C1=6.0, but if vol_ev at PA 250-251 midpoint has low evidence (say 0.1) -> C3 separates them!
    vol_ev[:, :, 250] *= 0.05
    hyps = make_hyps(ts_str, ts_unix, vol_ev, vol_val, r_px, rsun_px, [
        {"pas": pas_a, "t_ref_idx": 10, "r_ref_fn": lambda p: 55.0, "v_fn": lambda p: 300.0, "t_s_idx": 5, "t_e_idx": 15},
        {"pas": pas_b, "t_ref_idx": 10, "r_ref_fn": lambda p: 60.0, "v_fn": lambda p: 300.0, "t_s_idx": 5, "t_e_idx": 15},
    ])
    cases.append(("S10_weak_bridge", "10. Weak Evidence Bridge Between Two Surfaces", 2, vol_ev, vol_val, hyps, 1))

    rows = []
    for cid, title, expected_surfs, vol_ev, vol_val, hyps, max_dpa in cases:
        ridges, _, _ = consolidate_within_pa_ridges(hyps, ts_unix, rsun_px, mode="trajectory_overlap")
        # Build candidate edges up to max_dpa
        edges = []
        for i in range(len(ridges)):
            for j in range(i + 1, len(ridges)):
                if 1 <= circular_pa_diff_deg(ridges[i].pa_deg, ridges[j].pa_deg) <= max_dpa:
                    e = compute_cross_pa_compatibility(ridges[i], ridges[j], vol_ev, vol_val, r_px, ts_unix)
                    if e is not None:
                        edges.append(e)

        for strat in ("C1", "C2", "C3"):
            surfs, acc_edges = associate_surfaces(ridges, edges, strategy=strat, prevent_same_pa_conflict=True)
            rows.append({
                "case_id": cid,
                "strategy": strat,
                "expected_surfaces": expected_surfs,
                "recovered_surfaces": len(surfs),
                "n_orig_hyps": len(hyps),
                "n_consolidated_ridges": len(ridges),
                "n_accepted_edges": len(acc_edges),
                "exact_surface_count_match": (len(surfs) == expected_surfs),
            })

    df_res = pd.DataFrame(rows)
    df_res.to_csv(OUT_DIR / "st2_synthetic_validation.csv", index=False)
    print("ST2 10-Case Synthetic Validation Summary:")
    print(df_res.pivot(index="case_id", columns="strategy", values="recovered_surfaces").join(
        df_res.groupby("case_id")["expected_surfaces"].first()
    ).to_string())


if __name__ == "__main__":
    run_synthetic_validation()
