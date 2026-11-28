#!/usr/bin/env python3
"""RET-D1: 10-Case Synthetic Score Distribution Validation Suite."""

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

from experiments.ret_tracking.d1_score_volume_engine import (
    backproject_polar_to_rd,
    compute_d1_projections,
    compute_d1_score_volume_at_t,
    get_trailing_window_indices,
)
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix

OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_d1_dominant_propagation/synthetic_validation"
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


def add_structure(vol_ev, ts_unix, r_px, rsun_px, pas, t_ref_idx, r_ref, v_kms, amp=5.0, sigma_r=2.5, t_s=0, t_e=None):
    if t_e is None:
        t_e = len(ts_unix) - 1
    v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))
    for ti in range(t_s, t_e + 1):
        rc = r_ref + v_px_s * (ts_unix[ti] - ts_unix[t_ref_idx])
        prof = amp * np.exp(-0.5 * ((r_px - rc) / sigma_r) ** 2)
        for p in pas:
            vol_ev[ti, :, p % 360] += prof


def run_synthetic_suite():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ts_str, ts_unix, r_px, rsun_px = make_vol(n_t=20)
    t_eval = 15

    cases = []

    # 1. One coherent outward-moving structure
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_structure(ev, ts_unix, r_px, rsun_px, range(40, 70), t_eval, 75.0, 350.0, amp=5.0)
    cases.append(("D01_single_outward", "1. Single Outward (PA 40-70, 350 km/s)", ev, val, 55))

    # 2. Two simultaneous structures at different PAs
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_structure(ev, ts_unix, r_px, rsun_px, range(35, 65), t_eval, 70.0, 350.0, amp=5.0)
    add_structure(ev, ts_unix, r_px, rsun_px, range(100, 130), t_eval, 90.0, 520.0, amp=5.0)
    cases.append(("D02_two_pas", "2. Two Simultaneous PAs (40-65 & 100-130)", ev, val, 115))

    # 3. Two radial components propagating at different velocities within same PA
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_structure(ev, ts_unix, r_px, rsun_px, range(90, 120), t_eval, 95.0, 530.0, amp=5.0)
    add_structure(ev, ts_unix, r_px, rsun_px, range(95, 115), t_eval, 55.0, 240.0, amp=4.5)
    cases.append(("D03_two_radial_same_pa", "3. Outer (530) + Inner (240) Same PA", ev, val, 105))

    # 4. Broad asymmetric propagation structure
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    for p in range(180, 280):
        amp_p = 2.0 + 4.0 * np.exp(-0.5 * ((p - 220) / 25.0) ** 2)
        v_p = 300.0 + 200.0 * np.exp(-0.5 * ((p - 230) / 30.0) ** 2)
        add_structure(ev, ts_unix, r_px, rsun_px, [p], t_eval, 75.0, v_p, amp=amp_p)
    cases.append(("D04_broad_asymmetric", "4. Broad Asymmetric (PA 180-280)", ev, val, 220))

    # 5. Stationary bright streamer
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_structure(ev, ts_unix, r_px, rsun_px, range(250, 265), t_eval, 45.0, 0.0, amp=6.0)
    cases.append(("D05_stationary_streamer", "5. Stationary Streamer (0 km/s)", ev, val, 257))

    # 6. Isolated bright artifact (1 frame)
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_structure(ev, ts_unix, r_px, rsun_px, range(140, 150), t_eval, 65.0, 0.0, amp=18.0, t_s=t_eval, t_e=t_eval)
    cases.append(("D06_isolated_artifact", "6. Isolated 1-Frame Artifact (amp=18)", ev, val, 145))

    # 7. Slow outward-moving structure (140 km/s)
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_structure(ev, ts_unix, r_px, rsun_px, range(15, 40), t_eval, 50.0, 140.0, amp=5.0)
    cases.append(("D07_slow_outward", "7. Slow Outward (140 km/s)", ev, val, 25))

    # 8. Observation gap (frames 11, 12 masked out -> valid=False)
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_structure(ev, ts_unix, r_px, rsun_px, range(40, 70), t_eval, 75.0, 350.0, amp=5.0)
    val[11:13, :, :] = False
    cases.append(("D08_observation_gap", "8. Observation Gap (Frames 11-12 Masked)", ev, val, 55))

    # 9. Structure leaving FOV (outer edge at t_eval)
    ev, val = np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)
    add_structure(ev, ts_unix, r_px, rsun_px, range(80, 105), t_eval, 118.0, 600.0, amp=5.5)
    cases.append(("D09_leaving_fov", "9. Leaving FOV (r=118 px, 600 km/s)", ev, val, 92))

    # 10. Background-only noise evidence
    rng = np.random.default_rng(42)
    ev = np.maximum(0.0, rng.normal(0.0, 0.4, size=(20, 101, 360))).astype(np.float32)
    val = np.ones((20, 101, 360), dtype=bool)
    cases.append(("D10_background_only", "10. Background-Only Noise", ev, val, 180))

    rows = []
    fig, axes = plt.subplots(5, 2, figsize=(18, 20))
    axes = axes.flatten()

    for idx, (cid, title, ev, val, probe_pa) in enumerate(cases):
        win_idx, _ = get_trailing_window_indices(ts_unix, t_eval, win_hours=6.0)
        res = compute_d1_score_volume_at_t(ev, val, r_px, ts_unix, t_eval, win_idx, V_GRID, rsun_px)
        for sc_name in ("score_a", "score_b", "score_c"):
            proj = compute_d1_projections(res[sc_name], res["n_valid"], res["current_val"], V_GRID, r_px)
            peak_pa = int(np.argmax(proj["a_t"]))
            rows.append({
                "case_id": cid,
                "score_method": sc_name,
                "probe_pa": probe_pa,
                "probe_a_t": round(float(proj["a_t"][probe_pa]), 3),
                "probe_a_t_stat": round(float(proj["a_t_stationary"][probe_pa]), 3),
                "probe_r_px": round(float(proj["a_t_r_px"][probe_pa]), 2),
                "probe_v_kms": float(proj["a_t_v_kms"][probe_pa]),
                "probe_n_valid": int(proj["a_t_n_valid"][probe_pa]),
                "global_max_a_t": round(float(proj["a_t"].max()), 3),
                "global_peak_pa": peak_pa,
            })

        proj_c = compute_d1_projections(res["score_c"], res["n_valid"], res["current_val"], V_GRID, r_px)
        ax = axes[idx]
        ax.plot(np.arange(360), proj_c["a_t"], color="navy", linewidth=1.8, label="Outward (v > 0)")
        ax.plot(np.arange(360), proj_c["a_t_stationary"], color="orange", linestyle="--", linewidth=1.2, label="Stationary (v = 0)")
        ax.plot(np.arange(360), proj_c["a_t_inward"], color="magenta", linestyle=":", linewidth=1.2, label="Inward (v < 0)")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlim(0, 360)
        ax.set_ylabel("D1-C Score")
        ax.grid(True, alpha=0.3)
        if idx == 0:
            ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("RET-D1: 10-Case Synthetic Angular Score Profiles A_t(PA) (Outward vs Stationary vs Inward)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_DIR / "d1_synthetic_10_cases_profiles.png", dpi=150)
    plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "d1_synthetic_validation.csv", index=False)
    print("D1 10-Case Synthetic Validation (D1-C):")
    print(df[df["score_method"] == "score_c"][["case_id", "probe_pa", "probe_a_t", "probe_a_t_stat", "probe_r_px", "probe_v_kms", "probe_n_valid"]].to_string(index=False))


if __name__ == "__main__":
    run_synthetic_suite()
