#!/usr/bin/env python3
"""RET-D1-E: 17-Case Synthetic Validation & Controlled Sensitivity Sweeps."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.ret_tracking.d1e_best_static_engine import (
    compute_d1e_projections,
    compute_d1e_reference_single,
    compute_d1e_volumes_at_t,
)
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix

OUT_BASE = REPO_ROOT / "experiments/ret_tracking/results/ret_d1_best_static"
SYN_DIR = OUT_BASE / "synthetic_validation"
SEN_DIR = OUT_BASE / "sensitivity_analysis"
V_GRID = np.arange(0.0, 2001.0, 20.0)


def make_vol(n_t=20, dt_min=30.0, rsun_px=8.5, n_pa=360):
    t0 = datetime(2024, 5, 10, 12, 0, 0, tzinfo=timezone.utc)
    ts_str = [
        datetime.fromtimestamp(t0.timestamp() + i * dt_min * 60.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(n_t)
    ]
    ts_unix = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    r_px = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    return ts_str, ts_unix, r_px, rsun_px


def add_struct(
    ev, ts_unix, r_px, rsun_px, pas, t_ref_idx, r_ref, v_kms,
    amp=5.0, sigma_r=2.5, t_s=0, t_e=None, accel_kms_hr=0.0,
):
    if t_e is None:
        t_e = len(ts_unix) - 1
    v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))
    a_px_s2 = float(kms_to_px_per_sec(accel_kms_hr, rsun_px)) / 3600.0
    for ti in range(t_s, t_e + 1):
        dt = float(ts_unix[ti] - ts_unix[t_ref_idx])
        rc = r_ref + v_px_s * dt + 0.5 * a_px_s2 * (dt ** 2)
        prof = amp * np.exp(-0.5 * ((r_px - rc) / sigma_r) ** 2)
        for p in pas:
            ev[ti, :, p % ev.shape[2]] += prof


def build_17_cases() -> List[Dict[str, Any]]:
    _, ts_unix, r_px, rsun_px = make_vol(n_t=20)
    t_eval = 15
    win = np.arange(3, 16, dtype=np.int32)  # 6h trailing window (13 frames, 30 min cadence)
    cases: List[Dict[str, Any]] = []

    def empty():
        return np.zeros((20, 101, 360), dtype=np.float32), np.ones((20, 101, 360), dtype=bool)

    # E-S01: Perfectly stationary narrow Gaussian
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(105, 120), t_eval, 50.0, 0.0, amp=7.0, sigma_r=2.0)
    cases.append({"id": "E-S01_stat_narrow", "ev": ev, "val": val, "pa": 112, "ts": ts_unix, "win": win, "gt": None, "stat": True})

    # E-S02: Perfectly stationary broad Gaussian
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(105, 120), t_eval, 60.0, 0.0, amp=7.0, sigma_r=10.0)
    cases.append({"id": "E-S02_stat_broad", "ev": ev, "val": val, "pa": 112, "ts": ts_unix, "win": win, "gt": None, "stat": True})

    # E-S03: Asymmetric stationary radial profile
    ev, val = empty()
    asym = np.where(r_px < 55.0, np.exp(-0.5 * ((r_px - 55.0) / 1.8) ** 2), np.exp(-0.5 * ((r_px - 55.0) / 9.0) ** 2))
    for p in range(105, 120):
        ev[:, :, p] += (7.0 * asym)[None, :]
    cases.append({"id": "E-S03_stat_asymmetric", "ev": ev, "val": val, "pa": 112, "ts": ts_unix, "win": win, "gt": None, "stat": True})

    # E-S04: Stationary structure with monotonic radial gradient
    ev, val = empty()
    grad = 0.08 * (r_px - 22.0)
    for p in range(105, 120):
        ev[:, :, p] += grad[None, :]
    cases.append({"id": "E-S04_stat_gradient", "ev": ev, "val": val, "pa": 112, "ts": ts_unix, "win": win, "gt": None, "stat": True})

    # E-S05: Constant-speed outward CME
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(45, 66), t_eval, 75.0, 350.0, amp=5.0, sigma_r=2.5)
    cases.append({"id": "E-S05_cme_const", "ev": ev, "val": val, "pa": 55, "ts": ts_unix, "win": win, "gt": (55, 75.0, 350.0), "stat": False})

    # E-S06: Slow outward CME
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(15, 36), t_eval, 55.0, 120.0, amp=5.0, sigma_r=2.5)
    cases.append({"id": "E-S06_cme_slow", "ev": ev, "val": val, "pa": 25, "ts": ts_unix, "win": win, "gt": (25, 55.0, 120.0), "stat": False})

    # E-S07: Broad outward CME
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(45, 66), t_eval, 78.0, 350.0, amp=5.0, sigma_r=10.0)
    cases.append({"id": "E-S07_cme_broad", "ev": ev, "val": val, "pa": 55, "ts": ts_unix, "win": win, "gt": (55, 78.0, 350.0), "stat": False})

    # E-S08: Accelerating outward CME
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(45, 66), t_eval, 82.0, 420.0, amp=5.0, sigma_r=2.5, accel_kms_hr=40.0)
    cases.append({"id": "E-S08_cme_accel", "ev": ev, "val": val, "pa": 55, "ts": ts_unix, "win": win, "gt": (55, 82.0, 420.0), "stat": False})

    # E-S09: Strong stationary streamer & weak CME at separate radii within same PA
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(95, 115), t_eval, 42.0, 0.0, amp=12.0, sigma_r=3.0)
    add_struct(ev, ts_unix, r_px, rsun_px, range(95, 115), t_eval, 95.0, 380.0, amp=4.0, sigma_r=2.5)
    cases.append({"id": "E-S09_streamer_sep_cme", "ev": ev, "val": val, "pa": 105, "ts": ts_unix, "win": win, "gt": (105, 95.0, 380.0), "stat": False})

    # E-S10: Strong stationary streamer overlapping CME trajectory
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(95, 115), t_eval, 62.0, 0.0, amp=10.0, sigma_r=3.5)
    add_struct(ev, ts_unix, r_px, rsun_px, range(95, 115), t_eval, 85.0, 350.0, amp=5.0, sigma_r=2.5)
    cases.append({"id": "E-S10_streamer_overlap_cme", "ev": ev, "val": val, "pa": 105, "ts": ts_unix, "win": win, "gt": (105, 85.0, 350.0), "stat": False})

    # E-S11: Current-frame-only artifact
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(140, 151), t_eval, 30.0, 0.0, amp=18.0, sigma_r=2.5, t_s=t_eval, t_e=t_eval)
    cases.append({"id": "E-S11_cur_artifact", "ev": ev, "val": val, "pa": 145, "ts": ts_unix, "win": win, "gt": None, "stat": False})

    # E-S12: Historical-frame-only artifact
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(140, 151), 12, 50.0, 0.0, amp=18.0, sigma_r=2.5, t_s=12, t_e=12)
    cases.append({"id": "E-S12_hist_artifact", "ev": ev, "val": val, "pa": 145, "ts": ts_unix, "win": win, "gt": None, "stat": False})

    # E-S13: Stationary structure with temporally varying amplitude
    ev, val = empty()
    for ti in range(20):
        amp_t = 4.0 + 4.0 * (ti / 19.0)
        add_struct(ev, ts_unix, r_px, rsun_px, range(105, 120), t_eval, 55.0, 0.0, amp=amp_t, sigma_r=3.0, t_s=ti, t_e=ti)
    cases.append({"id": "E-S13_stat_time_varying", "ev": ev, "val": val, "pa": 112, "ts": ts_unix, "win": win, "gt": None, "stat": False})

    # E-S14: Irregular observation cadence and missing frames
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(45, 66), t_eval, 75.0, 350.0, amp=5.0, sigma_r=2.5)
    val[7, :, :] = False
    val[11:13, :, :] = False
    cases.append({"id": "E-S14_irregular_missing", "ev": ev, "val": val, "pa": 55, "ts": ts_unix, "win": win, "gt": (55, 75.0, 350.0), "stat": False})

    # E-S15: Trajectory near inner/outer FOV boundary
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(80, 101), t_eval, 118.0, 600.0, amp=5.5, sigma_r=2.5)
    cases.append({"id": "E-S15_fov_boundary", "ev": ev, "val": val, "pa": 90, "ts": ts_unix, "win": win, "gt": (90, 118.0, 600.0), "stat": False})

    # E-S16: Two outward CMEs at same PA
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(95, 115), t_eval, 95.0, 520.0, amp=5.0, sigma_r=2.5)
    add_struct(ev, ts_unix, r_px, rsun_px, range(95, 115), t_eval, 55.0, 220.0, amp=4.5, sigma_r=2.5)
    cases.append({"id": "E-S16_two_cmes_same_pa", "ev": ev, "val": val, "pa": 105, "ts": ts_unix, "win": win, "gt": (105, 95.0, 520.0), "stat": False})

    # E-S17: Inward-moving synthetic structure
    ev, val = empty()
    add_struct(ev, ts_unix, r_px, rsun_px, range(195, 216), t_eval, 50.0, -300.0, amp=5.5, sigma_r=2.5)
    cases.append({"id": "E-S17_inward_structure", "ev": ev, "val": val, "pa": 205, "ts": ts_unix, "win": win, "gt": None, "stat": False})

    return cases


def plot_synthetic_diagnostic(case: Dict[str, Any], r_px: np.ndarray, rsun_px: float, out_png: Path):
    pa = case["pa"]
    win = case["win"]
    t_eval = int(win[-1])
    ts_unix = case["ts"]
    v_test = case["gt"][2] if case["gt"] is not None else 340.0
    r_test = case["gt"][1] if case["gt"] is not None else 65.0
    ref = compute_d1e_reference_single(case["ev"], case["val"], r_px, ts_unix, t_eval, win, pa, r_test, v_test, rsun_px)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    t_hrs = (ts_unix[win] - ts_unix[win[0]]) / 3600.0

    # Panel 1: Time-distance + trajectories
    axes[0].imshow(
        case["ev"][win, :, pa].T, aspect="auto", origin="lower",
        extent=[t_hrs[0], t_hrs[-1], float(r_px[0]), float(r_px[-1])], cmap="magma"
    )
    axes[0].plot(t_hrs, ref["r_traj"], "c-o", lw=2, ms=4, label=f"Outward (r={r_test:.1f}, v={v_test:.0f})")
    axes[0].axhline(r_test, color="lime", ls="--", lw=1.5, label=f"D1-D static ({r_test:.1f})")
    if np.isfinite(ref["e1_rho_opt"]):
        axes[0].axhline(ref["e1_rho_opt"], color="orange", ls=":", lw=2, label=f"E1 best ({ref['e1_rho_opt']:.1f})")
    if np.isfinite(ref["e2_rho_opt"]):
        axes[0].axhline(ref["e2_rho_opt"], color="yellow", ls="-.", lw=1.8, label=f"E2 best ({ref['e2_rho_opt']:.1f})")
    if np.isfinite(ref["e3_rho_opt"]):
        axes[0].axhline(ref["e3_rho_opt"], color="magenta", ls=":", lw=1.8, label=f"E3 best ({ref['e3_rho_opt']:.1f})")
    rlo, rhi = ref["r_path"]
    if np.isfinite(rlo) and np.isfinite(rhi):
        axes[0].axhspan(rlo, rhi, color="cyan", alpha=0.12, label="E2 search interval")
    axes[0].set_title(f"{case['id']} (PA={pa}°) — Height-Time", fontweight="bold")
    axes[0].set_xlabel("Trailing Window Time (hr)")
    axes[0].set_ylabel("Radius (px)")
    axes[0].legend(loc="upper left", fontsize=7.5)

    # Panel 2: Static score curve across radius
    axes[1].plot(r_px, ref["static_curve_full"], "k-", lw=2, label="Static Score Curve S_static(rho | I)")
    axes[1].axhline(ref["s_out"], color="cyan", ls="--", lw=2, label=f"Outward S_out={ref['s_out']:.2f}")
    if np.isfinite(rlo) and np.isfinite(rhi):
        axes[1].axvspan(rlo, rhi, color="cyan", alpha=0.12, label="R_path")
    axes[1].set_title(
        f"E1={ref['e1']:.2f} | E2={ref['e2']:.2f} | E3={ref['e3']:.2f}",
        fontweight="bold",
    )
    axes[1].set_xlabel("Candidate Static Radius rho (px)")
    axes[1].set_ylabel("Matched-Support Score")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def run_synthetic_17():
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    _, ts_unix, r_px, rsun_px = make_vol(n_t=20)
    cases = build_17_cases()

    rows = []
    diag_ids = {
        "E-S01_stat_narrow", "E-S05_cme_const", "E-S06_cme_slow",
        "E-S09_streamer_sep_cme", "E-S10_streamer_overlap_cme",
        "E-S11_cur_artifact", "E-S12_hist_artifact",
    }

    for c in cases:
        t_eval = int(c["win"][-1])
        vol = compute_d1e_volumes_at_t(c["ev"], c["val"], r_px, c["ts"], t_eval, c["win"], V_GRID, rsun_px)
        pa = c["pa"]

        methods = [
            ("D1-C", vol["d1c"], vol["n_valid"], None, None),
            ("D1-D", vol["d1d"], vol["d1d_nc"], None, None),
            ("D1-E1", vol["e1"], vol["n_valid"], vol["e1_s_static"], vol["e1_rho_opt"]),
            ("D1-E2", vol["e2"], vol["n_valid"], vol["e2_s_static"], vol["e2_rho_opt"]),
            ("D1-E3", vol["e3"], vol["e3_n_hist"], vol["e3_s_static"], vol["e3_rho_opt"]),
        ]

        for mname, dvol, nvol, sstat, r_opt in methods:
            proj = compute_d1e_projections(
                dvol, nvol, vol["current_val"], V_GRID, r_px,
                s_static_vol=sstat, rho_opt_vol=r_opt, d1d_vol=vol["d1d"]
            )
            max_signed = float(proj["a_d"][pa])
            max_pos = float(np.nanmax(np.maximum(0.0, dvol[pa, :, 1:])))
            est_r = float(proj["a_d_r"][pa])
            est_v = float(proj["a_d_v"][pa])
            est_nc = int(proj["a_d_nc"][pa])
            est_rho = float(proj["a_d_rho_opt"][pa]) if r_opt is not None else (est_r if mname == "D1-D" else np.nan)
            est_s_stat = float(proj["a_d_s_static"][pa]) if sstat is not None else np.nan
            pos_extent_r = int(np.sum(np.nan_to_num(proj["p_d"][pa], nan=-1.0) > 0.0))

            # Evaluate at identical ground-truth coordinates if available
            gt_score, dr_err, dv_err = np.nan, np.nan, np.nan
            if c["gt"] is not None:
                _, gt_r, gt_v = c["gt"]
                ri = int(np.argmin(np.abs(r_px - gt_r)))
                vi = int(np.argmin(np.abs(V_GRID - gt_v)))
                gt_score = float(dvol[pa, ri, vi])
                dr_err = est_r - gt_r
                dv_err = est_v - gt_v

            rows.append({
                "case_id": c["id"],
                "method": mname,
                "probe_pa": pa,
                "max_signed": round(max_signed, 4) if np.isfinite(max_signed) else np.nan,
                "max_pos": round(max_pos, 4) if np.isfinite(max_pos) else np.nan,
                "gt_coord_score": round(gt_score, 4) if np.isfinite(gt_score) else np.nan,
                "est_r_px": round(est_r, 2) if np.isfinite(est_r) else np.nan,
                "est_v_kms": round(est_v, 1) if np.isfinite(est_v) else np.nan,
                "opt_rho_px": round(est_rho, 2) if np.isfinite(est_rho) else np.nan,
                "s_static_at_peak": round(est_s_stat, 4) if np.isfinite(est_s_stat) else np.nan,
                "n_valid": est_nc,
                "pos_r_bins": pos_extent_r,
                "r_err_px": round(dr_err, 2) if np.isfinite(dr_err) else np.nan,
                "v_err_kms": round(dv_err, 1) if np.isfinite(dv_err) else np.nan,
                "stationary_ineq_ok": (max_signed <= 1e-4) if (c["stat"] and mname.startswith("D1-E")) else None,
            })

        if c["id"] in diag_ids:
            plot_synthetic_diagnostic(c, r_px, rsun_px, SYN_DIR / f"{c['id']}_diagnostic.png")

    df = pd.DataFrame(rows)
    df.to_csv(SYN_DIR / "d1e_synthetic_17_cases.csv", index=False)
    print("Saved 17-case synthetic validation:", SYN_DIR / "d1e_synthetic_17_cases.csv")
    stat_chk = df[df["stationary_ineq_ok"].notna()]
    print("Stationary inequality check (all must be True):", stat_chk["stationary_ineq_ok"].all())


def _eval_single_pa(ev_1pa: np.ndarray, val_1pa: np.ndarray, ts_unix, r_px, rsun_px, win):
    t_eval = int(win[-1])
    vol = compute_d1e_volumes_at_t(ev_1pa, val_1pa, r_px, ts_unix, t_eval, win, V_GRID, rsun_px)
    return {
        "D1-C": float(np.nanmax(vol["d1c"][0, :, 1:])),
        "D1-D": float(np.nanmax(vol["d1d"][0, :, 1:])),
        "D1-E1": float(np.nanmax(vol["e1"][0, :, 1:])),
        "D1-E2": float(np.nanmax(vol["e2"][0, :, 1:])),
        "D1-E3": float(np.nanmax(vol["e3"][0, :, 1:])),
    }


def run_sensitivity_sweeps():
    SEN_DIR.mkdir(parents=True, exist_ok=True)
    _, ts_unix, r_px, rsun_px = make_vol(n_t=20)
    win = np.arange(3, 16, dtype=np.int32)
    t_eval = int(win[-1])

    # Sweep 1: Speed vs Radial Width
    speeds = [40, 80, 120, 180, 260, 360, 500, 700]
    widths = [1.5, 3.0, 5.0, 8.0, 12.0, 16.0]
    s1_rows = []
    for sp in speeds:
        for wd in widths:
            ev = np.zeros((20, 101, 1), dtype=np.float32)
            val = np.ones((20, 101, 1), dtype=bool)
            add_struct(ev, ts_unix, r_px, rsun_px, [0], t_eval, 80.0, float(sp), amp=5.0, sigma_r=float(wd))
            sc = _eval_single_pa(ev, val, ts_unix, r_px, rsun_px, win)
            disp_px = float(kms_to_px_per_sec(sp, rsun_px)) * 6.0 * 3600.0
            s1_rows.append({"speed_kms": sp, "sigma_r_px": wd, "disp_over_width": disp_px / wd, **sc})
    df1 = pd.DataFrame(s1_rows)
    df1.to_csv(SEN_DIR / "sweep_speed_vs_width.csv", index=False)

    # Sweep 2: CME-to-Streamer Amplitude Ratio vs Radial Separation
    ratios = [0.2, 0.35, 0.5, 0.75, 1.0, 1.5]
    seps = [0.0, 10.0, 20.0, 35.0, 50.0]
    s2_rows = []
    for rat in ratios:
        for sep in seps:
            ev = np.zeros((20, 101, 1), dtype=np.float32)
            val = np.ones((20, 101, 1), dtype=bool)
            add_struct(ev, ts_unix, r_px, rsun_px, [0], t_eval, 45.0, 0.0, amp=10.0, sigma_r=3.0)
            add_struct(ev, ts_unix, r_px, rsun_px, [0], t_eval, 45.0 + sep, 350.0, amp=10.0 * rat, sigma_r=2.5)
            sc = _eval_single_pa(ev, val, ts_unix, r_px, rsun_px, win)
            s2_rows.append({"cme_streamer_ratio": rat, "sep_px": sep, **sc})
    df2 = pd.DataFrame(s2_rows)
    df2.to_csv(SEN_DIR / "sweep_ratio_vs_separation.csv", index=False)

    # Sweep 3: Temporal Persistence vs Artifact Amplitude
    pers = [1, 2, 3, 5, 8, 13]
    amps = [3.0, 6.0, 10.0, 15.0, 22.0]
    s3_rows = []
    for p_cnt in pers:
        for amp in amps:
            ev = np.zeros((20, 101, 1), dtype=np.float32)
            val = np.ones((20, 101, 1), dtype=bool)
            t_s = t_eval - p_cnt + 1
            add_struct(ev, ts_unix, r_px, rsun_px, [0], t_eval, 75.0, 350.0, amp=amp, sigma_r=2.5, t_s=t_s, t_e=t_eval)
            sc = _eval_single_pa(ev, val, ts_unix, r_px, rsun_px, win)
            s3_rows.append({"persistence_frames": p_cnt, "amplitude": amp, **sc})
    df3 = pd.DataFrame(s3_rows)
    df3.to_csv(SEN_DIR / "sweep_persistence_vs_amplitude.csv", index=False)

    # Plot heatmaps for all 3 sweeps
    for df, xcol, ycol, title, fname in [
        (df1, "sigma_r_px", "speed_kms", "CME Speed vs Radial Width", "heatmap_speed_vs_width.png"),
        (df2, "sep_px", "cme_streamer_ratio", "CME/Streamer Ratio vs Radial Separation", "heatmap_ratio_vs_separation.png"),
        (df3, "persistence_frames", "amplitude", "Persistence vs Amplitude", "heatmap_persistence_vs_amplitude.png"),
    ]:
        fig, axes = plt.subplots(1, 4, figsize=(20, 4.5), sharey=True)
        for ax, m in zip(axes, ["D1-D", "D1-E1", "D1-E2", "D1-E3"]):
            piv = df.pivot(index=ycol, columns=xcol, values=m)
            im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-10.0, vmax=15.0)
            ax.set_xticks(range(len(piv.columns)))
            ax.set_xticklabels([str(c) for c in piv.columns], fontsize=8)
            ax.set_yticks(range(len(piv.index)))
            ax.set_yticklabels([str(i) for i in piv.index], fontsize=8)
            ax.set_xlabel(xcol)
            ax.set_title(m, fontweight="bold")
            for yi in range(piv.shape[0]):
                for xi in range(piv.shape[1]):
                    ax.text(xi, yi, f"{piv.values[yi, xi]:.1f}", ha="center", va="center", fontsize=7, color="black")
        axes[0].set_ylabel(ycol)
        fig.suptitle(title, fontsize=13, fontweight="bold")
        fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
        fig.savefig(SEN_DIR / fname, dpi=130, bbox_inches="tight")
        plt.close(fig)
    print("Saved sensitivity sweeps to", SEN_DIR)


if __name__ == "__main__":
    run_synthetic_17()
    run_sensitivity_sweeps()
