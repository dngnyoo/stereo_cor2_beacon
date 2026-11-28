#!/usr/bin/env python3
"""RET-ST1: 10-Case Synthetic Verification & Grid Convergence Suite."""

from __future__ import annotations

import json
import sys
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

from experiments.ret_tracking.st1_velocity_aligned_engine import (
    compute_velocity_aligned_map,
    compute_velocity_rref_score_maps,
    evaluate_single_trajectory,
    extract_local_temporal_support,
    extract_parameter_space_peaks,
    kms_to_px_per_sec,
)

OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st1_velocity_aligned_integration/synthetic_validation"


def make_grid(n_t: int = 25, dt_min: float = 30.0, rsun_px: float = 8.5):
    ts = np.arange(n_t, dtype=np.float64) * (dt_min * 60.0)
    r_bins = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    h = np.zeros((n_t, 101), dtype=np.float32)
    val = np.ones((n_t, 101), dtype=bool)
    return ts, r_bins, h, val, rsun_px


def add_ridge(
    h: np.ndarray,
    ts: np.ndarray,
    r_bins: np.ndarray,
    t_ref: float,
    r_ref: float,
    v_kms: float,
    rsun_px: float,
    amp: float = 5.0,
    sigma_r: float = 2.0,
    t_start: float = -1e12,
    t_end: float = 1e12,
    accel_kms_hr: float = 0.0,
):
    v0 = kms_to_px_per_sec(v_kms, rsun_px)
    a = kms_to_px_per_sec(accel_kms_hr, rsun_px) / 3600.0
    for i, t in enumerate(ts):
        if t < t_start or t > t_end:
            continue
        dt = t - t_ref
        rc = r_ref + v0 * dt + 0.5 * a * (dt ** 2)
        h[i] += amp * np.exp(-0.5 * ((r_bins - rc) / sigma_r) ** 2)


def run_synthetic_suite():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    v_grid = np.arange(-500.0, 2001.0, 10.0)  # 10 km/s resolution

    cases: List[Dict[str, Any]] = []

    # 1. Single constant-velocity outward ridge
    ts, r_bins, h, val, rsun = make_grid(25, 30.0)
    t_ref = ts[12]
    add_ridge(h, ts, r_bins, t_ref, 60.0, 350.0, rsun, amp=5.0)
    cases.append({"id": "S01_single_outward", "title": "1. Single Constant-Velocity Outward (350 km/s)",
                  "ts": ts, "r_bins": r_bins, "h": h, "val": val, "rsun": rsun, "t_ref": t_ref,
                  "truth": [(350.0, 60.0)]})

    # 2. Two simultaneous ridges with different velocities
    ts, r_bins, h, val, rsun = make_grid(25, 30.0)
    t_ref = ts[12]
    add_ridge(h, ts, r_bins, t_ref, 55.0, 250.0, rsun, amp=5.0)
    add_ridge(h, ts, r_bins, t_ref, 70.0, 750.0, rsun, amp=5.0)
    cases.append({"id": "S02_two_velocities", "title": "2. Two Simultaneous Different Velocities (250 & 750 km/s)",
                  "ts": ts, "r_bins": r_bins, "h": h, "val": val, "rsun": rsun, "t_ref": t_ref,
                  "truth": [(250.0, 55.0), (750.0, 70.0)]})

    # 3. Two parallel ridges with different radial offsets
    ts, r_bins, h, val, rsun = make_grid(25, 30.0)
    t_ref = ts[12]
    add_ridge(h, ts, r_bins, t_ref, 45.0, 400.0, rsun, amp=5.0)
    add_ridge(h, ts, r_bins, t_ref, 85.0, 400.0, rsun, amp=4.5)
    cases.append({"id": "S03_two_parallel", "title": "3. Two Parallel Ridges (400 km/s at 45 & 85 px)",
                  "ts": ts, "r_bins": r_bins, "h": h, "val": val, "rsun": rsun, "t_ref": t_ref,
                  "truth": [(400.0, 45.0), (400.0, 85.0)]})

    # 4. Weak persistent ridge vs bright isolated artifact
    ts, r_bins, h, val, rsun = make_grid(25, 30.0)
    t_ref = ts[12]
    add_ridge(h, ts, r_bins, t_ref, 55.0, 300.0, rsun, amp=1.8)
    # 1-frame bright artifact at frame 18, r=90 px
    h[18] += 18.0 * np.exp(-0.5 * ((r_bins - 90.0) / 2.5) ** 2)
    cases.append({"id": "S04_weak_vs_artifact", "title": "4. Weak Persistent (1.8) vs Bright 1-Frame Artifact (18.0)",
                  "ts": ts, "r_bins": r_bins, "h": h, "val": val, "rsun": rsun, "t_ref": t_ref,
                  "truth": [(300.0, 55.0)]})

    # 5. Stationary bright structure
    ts, r_bins, h, val, rsun = make_grid(25, 30.0)
    t_ref = ts[12]
    add_ridge(h, ts, r_bins, t_ref, 50.0, 0.0, rsun, amp=6.0)
    cases.append({"id": "S05_stationary", "title": "5. Stationary Bright Structure (0 km/s)",
                  "ts": ts, "r_bins": r_bins, "h": h, "val": val, "rsun": rsun, "t_ref": t_ref,
                  "truth": [(0.0, 50.0)]})

    # 6. Inward-moving ridge
    ts, r_bins, h, val, rsun = make_grid(25, 30.0)
    t_ref = ts[12]
    add_ridge(h, ts, r_bins, t_ref, 75.0, -300.0, rsun, amp=5.0)
    cases.append({"id": "S06_inward", "title": "6. Inward-Moving Ridge (-300 km/s)",
                  "ts": ts, "r_bins": r_bins, "h": h, "val": val, "rsun": rsun, "t_ref": t_ref,
                  "truth": [(-300.0, 75.0)]})

    # 7. Curved accelerating ridge
    ts, r_bins, h, val, rsun = make_grid(25, 30.0)
    t_ref = ts[12]
    add_ridge(h, ts, r_bins, t_ref, 60.0, 300.0, rsun, amp=5.0, accel_kms_hr=45.0)
    cases.append({"id": "S07_accelerating", "title": "7. Accelerating Curved Ridge (300 km/s + 45 km/s/hr)",
                  "ts": ts, "r_bins": r_bins, "h": h, "val": val, "rsun": rsun, "t_ref": t_ref,
                  "truth": [(300.0, 60.0)]})

    # 8. Missing observations & irregular cadence
    ts, r_bins, h, val, rsun = make_grid(25, 30.0)
    keep = np.array([i for i in range(25) if i not in (4, 5, 14, 15, 16)])
    ts_irreg = ts[keep]
    h_irreg = np.zeros((len(keep), 101), dtype=np.float32)
    val_irreg = np.ones((len(keep), 101), dtype=bool)
    t_ref = ts_irreg[len(keep) // 2]
    add_ridge(h_irreg, ts_irreg, r_bins, t_ref, 60.0, 420.0, rsun, amp=5.0)
    cases.append({"id": "S08_irregular_cadence", "title": "8. Irregular Cadence & Missing Observations (420 km/s)",
                  "ts": ts_irreg, "r_bins": r_bins, "h": h_irreg, "val": val_irreg, "rsun": rsun, "t_ref": t_ref,
                  "truth": [(420.0, 60.0)]})

    # 9. FOV-truncated fast ridge
    ts, r_bins, h, val, rsun = make_grid(25, 30.0)
    t_ref = ts[12]
    add_ridge(h, ts, r_bins, t_ref, 85.0, 1100.0, rsun, amp=5.5)
    cases.append({"id": "S09_fov_truncated", "title": "9. FOV-Truncated Fast Ridge (1100 km/s at r_ref=85 px)",
                  "ts": ts, "r_bins": r_bins, "h": h, "val": val, "rsun": rsun, "t_ref": t_ref,
                  "truth": [(1100.0, 85.0)]})

    # 10. Diffuse outer evidence overlapping newly emerging ridge (2024-05-10 analog)
    ts, r_bins, h, val, rsun = make_grid(25, 30.0)
    t_ref = ts[12]
    add_ridge(h, ts, r_bins, t_ref, 55.0, 150.0, rsun, amp=5.5, sigma_r=2.5)
    # Diffuse outer blob 75-110 px with weak stationary/slow drift
    add_ridge(h, ts, r_bins, t_ref, 92.0, 20.0, rsun, amp=1.6, sigma_r=12.0)
    cases.append({"id": "S10_diffuse_outer_overlap", "title": "10. Emerging Core (150 km/s) + Diffuse Outer Glow",
                  "ts": ts, "r_bins": r_bins, "h": h, "val": val, "rsun": rsun, "t_ref": t_ref,
                  "truth": [(150.0, 55.0)]})

    records = []
    fig, axes = plt.subplots(5, 4, figsize=(22, 22))

    for idx, c in enumerate(cases):
        row = idx // 2
        col_td = (idx % 2) * 2
        col_sc = col_td + 1

        win_idx = np.arange(len(c["ts"]))
        maps = compute_velocity_rref_score_maps(
            c["h"], c["val"], c["r_bins"], c["ts"], win_idx, c["t_ref"], v_grid, c["r_bins"], c["rsun"]
        )

        # Evaluate all three scoring methods
        for sc_name in ("score_a", "score_b", "score_c"):
            raw_pks, nms_pks = extract_parameter_space_peaks(
                maps[sc_name], maps["n_valid"], v_grid, c["r_bins"],
                min_n_valid=4, nms_v_sep_kms=80.0, nms_r_sep_px=10.0, top_k=5
            )
            top = nms_pks[0] if nms_pks else {"v_kms": np.nan, "r_ref_px": np.nan, "score": 0.0, "n_valid": 0}

            # Check best match to first truth trajectory
            tv, tr = c["truth"][0]
            best_match = min(nms_pks, key=lambda p: abs(p["v_kms"] - tv) + 10.0 * abs(p["r_ref_px"] - tr)) if nms_pks else top
            records.append({
                "case_id": c["id"],
                "score_method": sc_name,
                "truth_v_kms": tv,
                "truth_r_ref_px": tr,
                "top1_v_kms": top["v_kms"],
                "top1_r_ref_px": top["r_ref_px"],
                "top1_score": round(top["score"], 3),
                "top1_n_valid": top["n_valid"],
                "matched_v_kms": best_match["v_kms"],
                "matched_r_ref_px": best_match["r_ref_px"],
                "v_err_kms": round(best_match["v_kms"] - tv, 2),
                "r_err_px": round(best_match["r_ref_px"] - tr, 2),
                "n_raw_peaks": len(raw_pks),
                "n_nms_peaks": len(nms_pks),
            })

        # Plot Time-Distance + Top ST1-C NMS peaks
        _, nms_c = extract_parameter_space_peaks(
            maps["score_c"], maps["n_valid"], v_grid, c["r_bins"],
            min_n_valid=4, nms_v_sep_kms=80.0, nms_r_sep_px=10.0, top_k=3
        )
        t_hr = c["ts"] / 3600.0
        ax_td = axes[row, col_td]
        ax_td.pcolormesh(t_hr, c["r_bins"], c["h"].T, shading="nearest", cmap="inferno")
        colors = ["cyan", "lime", "magenta"]
        for k, pk in enumerate(nms_c[:len(c["truth"])]):
            v_px_hr = kms_to_px_per_sec(pk["v_kms"], c["rsun"]) * 3600.0
            r_line = pk["r_ref_px"] + v_px_hr * ((c["ts"] - c["t_ref"]) / 3600.0)
            in_fov = (r_line >= 22.0) & (r_line <= 122.5)
            ax_td.plot(t_hr[in_fov], r_line[in_fov], "--", color=colors[k], linewidth=1.8,
                       label=f"v={pk['v_kms']:.0f} km/s, r0={pk['r_ref_px']:.0f}")
        ax_td.set_title(c["title"], fontsize=9, fontweight="bold")
        ax_td.set_ylabel("r (px)", fontsize=8)
        ax_td.legend(loc="upper left", fontsize=7, framealpha=0.8)

        # Plot ST1-C Parameter Space (v, r_ref)
        ax_sc = axes[row, col_sc]
        ax_sc.imshow(
            maps["score_c"].T, origin="lower", aspect="auto", cmap="viridis",
            extent=[v_grid[0], v_grid[-1], c["r_bins"][0], c["r_bins"][-1]]
        )
        for tv, tr in c["truth"]:
            ax_sc.plot(tv, tr, "wx", markersize=8, markeredgewidth=2, label="Truth")
        for k, pk in enumerate(nms_c[:2]):
            ax_sc.plot(pk["v_kms"], pk["r_ref_px"], "o", color=colors[k], markersize=6, fillstyle="none", markeredgewidth=1.5)
        ax_sc.set_title(f"{c['id']} — ST1-C (v, r_ref) Score Space", fontsize=9, fontweight="bold")
        ax_sc.set_xlabel("v (km/s)", fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "synthetic_10_cases_panel.png", dpi=150)
    plt.close(fig)

    df_res = pd.DataFrame(records)
    df_res.to_csv(OUT_DIR / "synthetic_validation_metrics.csv", index=False)

    # Grid Convergence Check on S01 (350 km/s) and S10 (150 km/s + diffuse outer)
    conv_records = []
    for c_idx in [0, 9]:
        c = cases[c_idx]
        win_idx = np.arange(len(c["ts"]))
        for dv in [5.0, 10.0, 20.0, 50.0]:
            vg = np.arange(-500.0, 2001.0, dv)
            maps = compute_velocity_rref_score_maps(
                c["h"], c["val"], c["r_bins"], c["ts"], win_idx, c["t_ref"], vg, c["r_bins"], c["rsun"]
            )
            _, pks = extract_parameter_space_peaks(maps["score_c"], maps["n_valid"], vg, c["r_bins"], min_n_valid=4, top_k=3)
            top = pks[0]
            conv_records.append({
                "case_id": c["id"],
                "dv_kms": dv,
                "n_v_bins": len(vg),
                "truth_v_kms": c["truth"][0][0],
                "recovered_v_kms": top["v_kms"],
                "v_err_kms": round(top["v_kms"] - c["truth"][0][0], 2),
                "recovered_r_ref_px": top["r_ref_px"],
                "top_score_c": round(top["score"], 4),
            })
    pd.DataFrame(conv_records).to_csv(OUT_DIR / "velocity_grid_convergence.csv", index=False)
    print("Synthetic 10-case validation & grid convergence completed successfully.")
    print(df_res[df_res["score_method"] == "score_c"][["case_id", "truth_v_kms", "top1_v_kms", "v_err_kms", "r_err_px"]].to_string(index=False))


if __name__ == "__main__":
    run_synthetic_suite()
