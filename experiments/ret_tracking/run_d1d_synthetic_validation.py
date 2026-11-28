#!/usr/bin/env python3
"""RET-D1-D: 12-Case Synthetic Differential Evidence Validation Suite."""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.ret_tracking.d1_score_volume_engine import compute_d1_projections, get_trailing_window_indices
from experiments.ret_tracking.d1d_differential_engine import compute_d1d_projections, compute_d1d_volumes_at_t
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix

OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_d1_differential_motion/synthetic_validation"
V_GRID = np.arange(-500.0, 2001.0, 20.0)


def make_vol(n_t=20, dt_min=30.0, rsun_px=8.5):
    t0 = datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc)
    ts_str = [
        datetime.fromtimestamp(t0.timestamp() + i * dt_min * 60.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n_t)
    ]
    ts_unix = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    r_px = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    return ts_str, ts_unix, r_px, rsun_px


def add_struct(ev, ts_unix, r_px, rsun_px, pas, t_ref_idx, r_ref, v_kms, amp=5.0, sigma_r=2.5, t_s=0, t_e=None):
    if t_e is None:
        t_e = len(ts_unix) - 1
    v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))
    for ti in range(t_s, t_e + 1):
        rc = r_ref + v_px_s * (ts_unix[ti] - ts_unix[t_ref_idx])
        prof = amp * np.exp(-0.5 * ((r_px - rc) / sigma_r) ** 2)
        for p in pas:
            ev[ti, :, p % 360] += prof


def run_synthetic_suite():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts_str, ts_unix, r_px, rsun_px = make_vol(n_t=20)
    t_eval = 15

    cases = []
    # 1. Persistent stationary streamer
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_struct(ev, ts_unix, r_px, rsun_px, range(105, 120), t_eval, 50.0, 0.0, amp=7.0)
    cases.append(("S01_stationary_streamer", ev, val, 112))

    # 2. Slowly varying stationary streamer (10 km/s)
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_struct(ev, ts_unix, r_px, rsun_px, range(105, 120), t_eval, 50.0, 10.0, amp=7.0)
    cases.append(("S02_quasi_stat_10kms", ev, val, 112))

    # 3. Coherent outward-moving structure (350 km/s)
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_struct(ev, ts_unix, r_px, rsun_px, range(40, 70), t_eval, 75.0, 350.0, amp=5.0)
    cases.append(("S03_coherent_outward", ev, val, 55))

    # 4. Slow outward-moving structure (140 km/s)
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_struct(ev, ts_unix, r_px, rsun_px, range(15, 40), t_eval, 55.0, 140.0, amp=5.0)
    cases.append(("S04_slow_outward", ev, val, 25))

    # 5. Isolated current-frame artifact near inner FOV (r=25 px, frame 15)
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_struct(ev, ts_unix, r_px, rsun_px, range(140, 150), t_eval, 25.0, 0.0, amp=18.0, t_s=t_eval, t_e=t_eval)
    cases.append(("S05_cur_frame_artifact_inner", ev, val, 145))

    # 6. Isolated historical artifact (frame 12, r=50 px)
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_struct(ev, ts_unix, r_px, rsun_px, range(140, 150), 12, 50.0, 0.0, amp=18.0, t_s=12, t_e=12)
    cases.append(("S06_historical_artifact", ev, val, 145))

    # 7. Two outward-moving structures at different PAs
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_struct(ev, ts_unix, r_px, rsun_px, range(35, 65), t_eval, 70.0, 350.0, amp=5.0)
    add_struct(ev, ts_unix, r_px, rsun_px, range(100, 130), t_eval, 90.0, 520.0, amp=5.0)
    cases.append(("S07_two_outward_pas", ev, val, 115))

    # 8. Faster outer (530) and slower inner (240) at same PA
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_struct(ev, ts_unix, r_px, rsun_px, range(90, 120), t_eval, 95.0, 530.0, amp=5.0)
    add_struct(ev, ts_unix, r_px, rsun_px, range(95, 115), t_eval, 55.0, 240.0, amp=4.5)
    cases.append(("S08_outer_inner_same_pa", ev, val, 105))

    # 9. Irregular observation gaps (frames 11, 12 masked)
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_struct(ev, ts_unix, r_px, rsun_px, range(40, 70), t_eval, 75.0, 350.0, amp=5.0)
    val[11:13, :, :] = False
    cases.append(("S09_irregular_gaps", ev, val, 55))

    # 10. Unequal moving vs stationary valid observation counts (stationary masked at earlier frames)
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_struct(ev, ts_unix, r_px, rsun_px, range(40, 70), t_eval, 85.0, 350.0, amp=5.0)
    val[8:11, 60:70, 55] = False  # Masks stationary r=85 in frames 8-10 while moving r < 60 is valid
    cases.append(("S10_unequal_counts", ev, val, 55))

    # 11. Background-only noise
    rng = np.random.default_rng(42)
    ev = np.maximum(0.0, rng.normal(0.0, 0.4, size=(20, 101, 360))).astype(np.float32)
    val = np.ones((20, 101, 360), dtype=bool)
    cases.append(("S11_background_only", ev, val, 180))

    # 12. Moving structure leaving FOV
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_struct(ev, ts_unix, r_px, rsun_px, range(80, 105), t_eval, 118.0, 600.0, amp=5.5)
    cases.append(("S12_leaving_fov", ev, val, 92))

    rows = []
    fig, axes = plt.subplots(6, 2, figsize=(18, 22))
    axes = axes.flatten()

    for idx, (cid, ev, val, probe_pa) in enumerate(cases):
        win_idx, _ = get_trailing_window_indices(ts_unix, t_eval, win_hours=6.0)
        res = compute_d1d_volumes_at_t(ev, val, r_px, ts_unix, t_eval, win_idx, V_GRID, rsun_px)

        p_d0_c = compute_d1_projections(res["d0_c"], res["d0_nv"], res["current_val"], V_GRID, r_px)
        p_d1_c = compute_d1d_projections(res["d1_c"], res["d0_nv"], res["current_val"], V_GRID, r_px)
        p_d2_c = compute_d1d_projections(res["d2_c"], res["d2_nc"], res["current_val"], V_GRID, r_px)
        p_d2_a = compute_d1d_projections(res["d2_a"], res["d2_nc"], res["current_val"], V_GRID, r_px)
        p_d2_b = compute_d1d_projections(res["d2_b"], res["d2_nc"], res["current_val"], V_GRID, r_px)

        rows.append({
            "case_id": cid, "probe_pa": probe_pa,
            "d0_c_max": round(float(p_d0_c["a_t"][probe_pa]), 3),
            "d0_c_v": float(p_d0_c["a_t_v_kms"][probe_pa]),
            "d1_c_max": round(float(p_d1_c["a_d"][probe_pa]), 3),
            "d2_a_max": round(float(p_d2_a["a_d"][probe_pa]), 3),
            "d2_b_max": round(float(p_d2_b["a_d"][probe_pa]), 3),
            "d2_c_max": round(float(p_d2_c["a_d"][probe_pa]), 3),
            "d2_c_inward": round(float(p_d2_c["a_d_inward"][probe_pa]), 3),
            "d2_c_r_px": round(float(p_d2_c["a_d_r"][probe_pa]), 2),
            "d2_c_v_kms": float(p_d2_c["a_d_v"][probe_pa]),
            "d2_c_n_common": int(p_d2_c["a_d_nc"][probe_pa]),
        })

        ax = axes[idx]
        pas = np.arange(360)
        ax.plot(pas, p_d0_c["a_t"], color="gray", linestyle="--", linewidth=1.2, label="D0 (Orig D1-C)")
        ax.plot(pas, p_d2_c["a_d"], color="navy", linewidth=1.8, label="D2-C (Matched Diff)")
        ax.axhline(0, color="red", linestyle=":", linewidth=0.9)
        ax.set_title(cid, fontsize=10, fontweight="bold")
        ax.set_xlim(0, 360); ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("RET-D1-D: 12-Case Synthetic Differential Comparison (Original D1-C vs Matched-Support D2-C)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "d1d_synthetic_12_cases.png", dpi=150)
    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "d1d_synthetic_validation.csv", index=False)
    print("D1-D 12-Case Synthetic Validation:")
    print(df[["case_id", "d0_c_max", "d1_c_max", "d2_c_max", "d2_c_inward", "d2_c_r_px", "d2_c_v_kms", "d2_c_n_common"]].to_string(index=False))


if __name__ == "__main__":
    run_synthetic_suite()
