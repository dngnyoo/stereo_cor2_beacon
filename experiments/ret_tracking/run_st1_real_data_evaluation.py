#!/usr/bin/env python3
"""RET-ST1: Full Real-Data Velocity-Aligned Spatiotemporal Ridge Detection & Visualization.

Evaluates all three ST0 polar evidence volumes (20101212, 20240503, 20240510) at
native 1-deg angular resolution (360 PAs) without cross-PA merging, birth radius
restrictions, or qualification gates.
"""

from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.st1_velocity_aligned_engine import (
    compute_velocity_aligned_map,
    compute_velocity_rref_score_maps,
    evaluate_single_trajectory,
    extract_local_temporal_support,
    extract_parameter_space_peaks,
    kms_to_px_per_sec,
    split_contiguous_segments,
)

ST0_VOL_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence/evidence_volumes"
AUDIT_CSV = REPO_ROOT / "experiments/ret_tracking/results/ret_i2_upstream_failure_audit/tracking_association_audit.csv"
BASE_OUT = REPO_ROOT / "experiments/ret_tracking/results/ret_st1_velocity_aligned_integration"

DATASETS = [
    {
        "dataset_id": "20101212",
        "display_name": "2010-12-12 (Reference Benchmark)",
        "detection_dir": REPO_ROOT / "runs/integrated_general_63_detection",
        "target_pas": [47, 107, 163],
        "rd_milestone_frames": [35, 45],  # Pair 36 (T40/T41), Pair 46 (T51)
    },
    {
        "dataset_id": "20240503",
        "display_name": "2024-05-03 (Solar Max Precursor)",
        "detection_dir": REPO_ROOT / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "target_pas": [150, 210, 240, 270],
        "rd_milestone_frames": [16, 20],  # Pair 17, Pair 21
    },
    {
        "dataset_id": "20240510",
        "display_name": "2024-05-10 (Solar Max Superstorm)",
        "detection_dir": REPO_ROOT / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "target_pas": [20, 25, 40, 75],
        "rd_milestone_frames": [121, 125, 133],  # Pairs 122, 126, 134
    },
]

V_GRID_KMS = np.arange(-500.0, 2001.0, 10.0)  # 251 bins, dv = 10 km/s


def classify_direction(v_kms: float) -> str:
    if v_kms >= 50.0:
        return "outward"
    elif v_kms <= -50.0:
        return "inward"
    return "stationary"


def build_sliding_windows(
    timestamps_unix: np.ndarray,
    segments: List[Tuple[int, int]],
    win_hours: float,
    step_hours: float,
) -> List[Dict[str, Any]]:
    """Constructs finite temporal windows strictly within contiguous segments."""
    win_sec = win_hours * 3600.0
    step_sec = step_hours * 3600.0
    windows = []
    for seg_id, (s_idx, e_idx) in enumerate(segments):
        t_seg = timestamps_unix[s_idx:e_idx]
        if len(t_seg) < 4:
            continue
        t_start = float(t_seg[0])
        t_end = float(t_seg[-1])
        t_center = t_start + win_sec / 2.0
        if t_end - t_start <= win_sec:
            # Single window covering the segment
            mid_idx = s_idx + len(t_seg) // 2
            windows.append({
                "seg_id": seg_id,
                "win_hours": win_hours,
                "t_ref_unix": float(timestamps_unix[mid_idx]),
                "t_ref_idx": int(mid_idx),
                "indices": np.arange(s_idx, e_idx, dtype=np.int32),
            })
            continue

        while t_center - win_sec / 2.0 < t_end - 1800.0:
            w_lo = t_center - win_sec / 2.0
            w_hi = t_center + win_sec / 2.0
            in_win = np.where((t_seg >= w_lo) & (t_seg <= w_hi))[0] + s_idx
            if len(in_win) >= 4:
                # Choose actual nearest frame timestamp inside window as t_ref
                ref_i = int(in_win[np.argmin(np.abs(timestamps_unix[in_win] - t_center))])
                windows.append({
                    "seg_id": seg_id,
                    "win_hours": win_hours,
                    "t_ref_unix": float(timestamps_unix[ref_i]),
                    "t_ref_idx": ref_i,
                    "indices": in_win.astype(np.int32),
                })
            t_center += step_sec
            if w_hi >= t_end:
                break
    return windows


def evaluate_dataset(dspec: Dict[str, Any], audit_df: pd.DataFrame) -> Dict[str, Any]:
    did = dspec["dataset_id"]
    print(f"\n{'='*75}\n[ST1] Evaluating Dataset: {did} ({dspec['display_name']})\n{'='*75}")

    npz = np.load(ST0_VOL_DIR / f"{did}_polar_evidence_volume.npz")
    meta = json.loads(str(npz["metadata_json"]))
    vol_ev = npz["volume_ev"]       # (T, 101, 360)
    vol_val = npz["volume_val"]     # (T, 101, 360)
    ts_str = npz["timestamps_str"]
    ts_unix = npz["timestamps_unix"]
    r_px = npz["r_bins_px"]
    r_rs = npz["r_bins_rsun"]
    pa_deg = npz["pa_bins_deg"]
    rsun_px = float(meta["rsun_px"])
    ts_dt = [datetime.fromisoformat(s) for s in ts_str]

    segments = split_contiguous_segments(ts_unix, max_gap_min=75.0)
    print(f"[{did}] Contiguous segments (gap <= 75m): {segments}")

    # Build 6h and 12h sliding windows within contiguous segments
    wins_6h = build_sliding_windows(ts_unix, segments, win_hours=6.0, step_hours=2.0)
    wins_12h = build_sliding_windows(ts_unix, segments, win_hours=12.0, step_hours=3.0)
    # Full-segment windows for comparison
    wins_full = []
    for seg_id, (s_i, e_i) in enumerate(segments):
        mid_i = s_i + (e_i - s_i) // 2
        wins_full.append({
            "seg_id": seg_id,
            "win_hours": round((ts_unix[e_i - 1] - ts_unix[s_i]) / 3600.0, 2),
            "t_ref_unix": float(ts_unix[mid_i]),
            "t_ref_idx": int(mid_i),
            "indices": np.arange(s_i, e_i, dtype=np.int32),
            "is_full_segment": True,
        })

    print(f"[{did}] Windows: {len(wins_6h)} (6h), {len(wins_12h)} (12h), {len(wins_full)} (full-segment)")

    # Store PA-Velocity max-score summary for heatmap (360, V)
    pa_vel_summary_c = np.zeros((360, len(V_GRID_KMS)), dtype=np.float32)
    pa_vel_summary_a = np.zeros((360, len(V_GRID_KMS)), dtype=np.float32)
    pa_vel_summary_b = np.zeros((360, len(V_GRID_KMS)), dtype=np.float32)

    all_hypotheses = []
    window_comp_records = []

    # Run 6h windowed search across all 360 PAs (primary fine-resolution scan)
    print(f"[{did}] Scanning all 360 PAs across {len(wins_6h)} 6h windows (251 velocities x 101 r_ref)...")
    for pa in range(360):
        h_pa = vol_ev[:, :, pa]
        v_pa = vol_val[:, :, pa]

        for win in wins_6h:
            maps = compute_velocity_rref_score_maps(
                h_pa, v_pa, r_px, ts_unix, win["indices"],
                win["t_ref_unix"], V_GRID_KMS, r_px, rsun_px
            )
            # Update PA-Velocity summary (max over r_ref and windows, requiring n_valid >= 4)
            valid_nv = maps["n_valid"] >= 4
            sc_c_masked = np.where(valid_nv, maps["score_c"], 0.0)
            sc_a_masked = np.where(valid_nv, maps["score_a"], 0.0)
            sc_b_masked = np.where(valid_nv, maps["score_b"], 0.0)
            pa_vel_summary_c[pa] = np.maximum(pa_vel_summary_c[pa], sc_c_masked.max(axis=1))
            pa_vel_summary_a[pa] = np.maximum(pa_vel_summary_a[pa], sc_a_masked.max(axis=1))
            pa_vel_summary_b[pa] = np.maximum(pa_vel_summary_b[pa], sc_b_masked.max(axis=1))

            # Extract top-4 NMS peaks per (PA, window) using ST1-C ranking
            _, nms_c = extract_parameter_space_peaks(
                maps["score_c"], maps["n_valid"], V_GRID_KMS, r_px,
                min_n_valid=4, nms_v_sep_kms=80.0, nms_r_sep_px=10.0, top_k=4
            )
            for rank_idx, pk in enumerate(nms_c):
                if pk["score"] < 1.5:
                    continue
                vi, ri = pk["v_idx"], pk["r_idx"]
                # Evaluate exact samples on this window
                traj = evaluate_single_trajectory(
                    h_pa, v_pa, r_px, ts_unix[win["indices"]], win["indices"],
                    win["t_ref_unix"], pk["r_ref_px"], pk["v_kms"], rsun_px
                )
                loc_sup = extract_local_temporal_support(
                    traj.ev_samples, traj.valid_mask, ts_unix[win["indices"]], support_floor=0.5
                )
                if loc_sup.active_n_obs < 3:
                    continue

                t_act_s = ts_str[win["indices"][loc_sup.active_start_idx]][:19]
                t_act_e = ts_str[win["indices"][loc_sup.active_end_idx]][:19]

                all_hypotheses.append({
                    "dataset_id": did,
                    "pa_deg": pa,
                    "window_type": "6h",
                    "seg_id": win["seg_id"],
                    "t_ref_utc": ts_str[win["t_ref_idx"]],
                    "v_kms": pk["v_kms"],
                    "r_ref_px": round(pk["r_ref_px"], 2),
                    "r_ref_rsun": round(pk["r_ref_px"] / rsun_px, 2),
                    "active_start_utc": t_act_s,
                    "active_end_utc": t_act_e,
                    "active_duration_hr": round(loc_sup.active_duration_hr, 2),
                    "active_n_obs": loc_sup.active_n_obs,
                    "n_valid": traj.n_valid,
                    "n_window": traj.n_window,
                    "missing_obs_count": traj.n_window - traj.n_valid,
                    "continuity_fraction": round(loc_sup.continuity_fraction, 3),
                    "score_a": round(traj.score_a, 3),
                    "score_b": round(traj.score_b, 3),
                    "score_c": round(traj.score_c, 3),
                    "fov_censored_inner": traj.fov_censored_inner,
                    "fov_censored_outer": traj.fov_censored_outer,
                    "direction_class": classify_direction(pk["v_kms"]),
                    "peak_sample_ev": round(loc_sup.peak_sample_ev, 3),
                    "mean_active_ev": round(loc_sup.mean_active_ev, 3),
                    "ev_samples_json": json.dumps([round(float(x), 3) if np.isfinite(x) else None for x in traj.ev_samples]),
                })

    hyp_df = pd.DataFrame(all_hypotheses)
    print(f"[{did}] Extracted {len(hyp_df)} active 6h ridge hypotheses across 360 PAs.")

    # Compare 6h vs 12h vs Full-segment on target PAs
    for pa in dspec["target_pas"]:
        h_pa = vol_ev[:, :, pa]
        v_pa = vol_val[:, :, pa]
        for w_label, w_list in [("6h", wins_6h), ("12h", wins_12h), ("full_seg", wins_full)]:
            best_sc = 0.0
            best_rec = None
            for win in w_list:
                maps = compute_velocity_rref_score_maps(
                    h_pa, v_pa, r_px, ts_unix, win["indices"],
                    win["t_ref_unix"], V_GRID_KMS, r_px, rsun_px
                )
                _, nms_c = extract_parameter_space_peaks(
                    maps["score_c"], maps["n_valid"], V_GRID_KMS, r_px, min_n_valid=4, top_k=3
                )
                for pk in nms_c:
                    if pk["v_kms"] >= 50.0 and pk["score"] > best_sc:
                        best_sc = pk["score"]
                        vi, ri = pk["v_idx"], pk["r_idx"]
                        best_rec = {
                            "dataset_id": did,
                            "pa_deg": pa,
                            "window_mode": w_label,
                            "t_ref_utc": ts_str[win["t_ref_idx"]],
                            "best_outward_v_kms": pk["v_kms"],
                            "r_ref_px": round(pk["r_ref_px"], 2),
                            "n_valid": pk["n_valid"],
                            "score_a": round(float(maps["score_a"][vi, ri]), 3),
                            "score_b": round(float(maps["score_b"][vi, ri]), 3),
                            "score_c": round(float(maps["score_c"][vi, ri]), 3),
                        }
            if best_rec:
                window_comp_records.append(best_rec)

    # Save compressed score summary arrays
    np.savez_compressed(
        BASE_OUT / f"score_maps/{did}_pa_velocity_summary.npz",
        pa_vel_score_a=pa_vel_summary_a,
        pa_vel_score_b=pa_vel_summary_b,
        pa_vel_score_c=pa_vel_summary_c,
        v_grid_kms=V_GRID_KMS,
        pa_deg=pa_deg,
    )

    # Save per-dataset hypotheses
    hyp_df.to_csv(BASE_OUT / f"ridge_hypotheses/{did}_ridge_hypotheses.csv", index=False)

    # ------------------------------------------------------------------
    # VISUALIZATION A: Transform Principle (5-panel for primary target PA)
    # ------------------------------------------------------------------
    d_out = BASE_OUT / did
    d_out.mkdir(parents=True, exist_ok=True)
    for pa in dspec["target_pas"]:
        # Find top outward 6h hypothesis at this PA
        sub_h = hyp_df[(hyp_df["pa_deg"] == pa) & (hyp_df["direction_class"] == "outward")].sort_values("score_c", ascending=False)
        if len(sub_h) == 0:
            continue
        top_row = sub_h.iloc[0]
        # Locate corresponding 6h window
        win_match = [w for w in wins_6h if ts_str[w["t_ref_idx"]] == top_row["t_ref_utc"]][0]
        h_pa = vol_ev[:, :, pa]
        v_pa = vol_val[:, :, pa]

        maps = compute_velocity_rref_score_maps(
            h_pa, v_pa, r_px, ts_unix, win_match["indices"],
            win_match["t_ref_unix"], V_GRID_KMS, r_px, rsun_px
        )
        _, nms_c = extract_parameter_space_peaks(
            maps["score_c"], maps["n_valid"], V_GRID_KMS, r_px, min_n_valid=4, top_k=4
        )
        aligned_ev, _ = compute_velocity_aligned_map(
            h_pa[win_match["indices"]], v_pa[win_match["indices"]], r_px,
            ts_unix[win_match["indices"]], win_match["t_ref_unix"], top_row["v_kms"], rsun_px
        )

        fig = plt.figure(figsize=(22, 10))
        gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.25)

        t_win_dt = [ts_dt[i] for i in win_match["indices"]]
        t_win_num = mdates.date2num(t_win_dt)
        T_w, R_w = np.meshgrid(t_win_num, r_rs)

        # 1. Original Time-Distance
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.pcolormesh(T_w, R_w, h_pa[win_match["indices"]].T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)
        ax1.xaxis_date()
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax1.set_title(f"1. Original Time–Distance $H_{{{pa}^\\circ}}(t, r)$", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Radius ($R_\\odot$)")

        # 2. Velocity-Aligned Map
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.pcolormesh(T_w, R_w, np.nan_to_num(aligned_ev, nan=0.0).T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)
        ax2.axhline(top_row["r_ref_rsun"], color="cyan", linestyle="--", linewidth=1.8, label=f"Aligned $r_{{ref}}$={top_row['r_ref_rsun']} $R_\\odot$")
        ax2.xaxis_date()
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax2.set_title(f"2. Velocity-Aligned ($v={top_row['v_kms']:.0f}$ km/s)", fontsize=11, fontweight="bold")
        ax2.legend(loc="upper right", fontsize=8)

        # 3. Parameter-Space Score Map (v, r_ref)
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(
            maps["score_c"].T, origin="lower", aspect="auto", cmap="viridis",
            extent=[V_GRID_KMS[0], V_GRID_KMS[-1], r_rs[0], r_rs[-1]]
        )
        for k, pk in enumerate(nms_c[:3]):
            ax3.plot(pk["v_kms"], pk["r_ref_px"] / rsun_px, "o", color="cyan" if k == 0 else "lime",
                     markersize=8, fillstyle="none", markeredgewidth=2, label=f"#{k+1}: {pk['v_kms']:.0f} km/s")
        ax3.axvline(0, color="white", linestyle=":", alpha=0.6)
        ax3.set_title("3. ST1-C Score Space $(v, r_{\\rm ref})$", fontsize=11, fontweight="bold")
        ax3.set_xlabel("Velocity $v$ (km/s)")
        ax3.set_ylabel("$r_{\\rm ref}$ ($R_\\odot$)")
        ax3.legend(loc="upper right", fontsize=8)

        # 4. Detected Ridges Overlaid on Full-Sequence Time-Distance
        ax4 = fig.add_subplot(gs[1, 0:2])
        t_all_num = mdates.date2num(ts_dt)
        T_all, R_all = np.meshgrid(t_all_num, r_rs)
        ax4.pcolormesh(T_all, R_all, h_pa.T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)
        # Overlay top hypotheses at this PA across windows
        pa_hyps = hyp_df[hyp_df["pa_deg"] == pa].sort_values("score_c", ascending=False).head(6)
        for _, hr in pa_hyps.iterrows():
            col = "cyan" if hr["direction_class"] == "outward" else ("yellow" if hr["direction_class"] == "stationary" else "magenta")
            t0_u = datetime.fromisoformat(hr["t_ref_utc"]).timestamp()
            t_s_u = datetime.strptime(hr["active_start_utc"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            t_e_u = datetime.strptime(hr["active_end_utc"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            t_seg_u = np.linspace(t_s_u, t_e_u, 20)
            r_seg_rs = (hr["r_ref_px"] + kms_to_px_per_sec(hr["v_kms"], rsun_px) * (t_seg_u - t0_u)) / rsun_px
            t_seg_dt = [datetime.fromtimestamp(u, tz=timezone.utc).replace(tzinfo=None) for u in t_seg_u]
            ax4.plot(mdates.date2num(t_seg_dt), r_seg_rs, "-", color=col, linewidth=2.2, alpha=0.9)
        ax4.xaxis_date()
        ax4.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax4.set_title(f"4. Full Sequence $H_{{{pa}^\\circ}}(t, r)$ with Detected Hypotheses (Cyan=Out, Yel=Stat, Mag=In)", fontsize=11, fontweight="bold")
        ax4.set_ylabel("Radius ($R_\\odot$)")
        ax4.set_xlabel("Observation Time (UTC)")

        # 5. Observation-Level Evidence Samples along Top Ridge
        ax5 = fig.add_subplot(gs[1, 2])
        evs = [x for x in json.loads(top_row["ev_samples_json"]) if x is not None]
        ax5.bar(range(len(evs)), evs, color="teal", alpha=0.85)
        ax5.axhline(0.5, color="red", linestyle="--", linewidth=1.2, label="Support floor (0.5)")
        ax5.set_title(f"5. Samples $E_i$ along Top Ridge ($N_{{valid}}$={len(evs)}, $S_C$={top_row['score_c']})", fontsize=11, fontweight="bold")
        ax5.set_xlabel("Valid Observation Index in Window")
        ax5.set_ylabel("Spread Evidence $E_i$")
        ax5.legend(fontsize=8)

        fig.suptitle(f"RET-ST1 Transform Principle — {did} PA = {pa}° (Top Outward: v={top_row['v_kms']:.0f} km/s)", fontsize=14, fontweight="bold")
        fig.savefig(d_out / f"transform_principle_pa_{pa:03d}.png", dpi=150)
        plt.close(fig)

    # ------------------------------------------------------------------
    # VISUALIZATION C: Full 360-Degree Ridge Atlas (24 panels, every 15 deg)
    # ------------------------------------------------------------------
    pas_24 = np.arange(0, 360, 15)
    fig, axes = plt.subplots(6, 4, figsize=(24, 20), sharex=True, sharey=True)
    axes = axes.flatten()
    t_all_num = mdates.date2num(ts_dt)
    T_all, R_all = np.meshgrid(t_all_num, r_rs)

    for i, pa in enumerate(pas_24):
        ax = axes[i]
        im = ax.pcolormesh(T_all, R_all, vol_ev[:, :, pa].T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)
        # Overlay top-3 hypotheses at this PA
        pa_hyps = hyp_df[hyp_df["pa_deg"] == pa].sort_values("score_c", ascending=False).head(3)
        for _, hr in pa_hyps.iterrows():
            col = "cyan" if hr["direction_class"] == "outward" else ("yellow" if hr["direction_class"] == "stationary" else "magenta")
            t0_u = datetime.fromisoformat(hr["t_ref_utc"]).timestamp()
            t_s_u = datetime.strptime(hr["active_start_utc"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            t_e_u = datetime.strptime(hr["active_end_utc"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
            t_seg_u = np.linspace(t_s_u, t_e_u, 15)
            r_seg_rs = (hr["r_ref_px"] + kms_to_px_per_sec(hr["v_kms"], rsun_px) * (t_seg_u - t0_u)) / rsun_px
            t_seg_dt = [datetime.fromtimestamp(u, tz=timezone.utc).replace(tzinfo=None) for u in t_seg_u]
            ax.plot(mdates.date2num(t_seg_dt), r_seg_rs, "-", color=col, linewidth=1.8, alpha=0.95)
        ax.set_title(f"PA = {pa}°", fontsize=11, fontweight="bold")
        ax.set_ylim(r_rs[0], r_rs[-1])
        if i % 4 == 0:
            ax.set_ylabel("Radius ($R_\\odot$)", fontsize=9)
        if i >= 20:
            ax.xaxis_date()
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            plt.setp(ax.get_xticklabels(), rotation=25, ha="right")

    fig.subplots_adjust(right=0.92, hspace=0.28, wspace=0.14, top=0.93, bottom=0.06, left=0.06)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Spread Evidence Intensity")
    fig.suptitle(f"RET-ST1 Full 360° Ridge Atlas — {dspec['display_name']}\nCyan = Outward (v≥50 km/s), Yellow = Stationary, Magenta = Inward", fontsize=16, fontweight="bold")
    fig.savefig(d_out / f"{did}_360_ridge_atlas.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # VISUALIZATION D: PA-Velocity Summary Heatmap
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(22, 7), sharey=True)
    for ax, sc_arr, title in [
        (axes[0], pa_vel_summary_a, "ST1-A: Raw Sum $\\sum E_i$"),
        (axes[1], pa_vel_summary_b, "ST1-B: Mean $\\sum E_i / N_{\\rm valid}$"),
        (axes[2], pa_vel_summary_c, "ST1-C: Sqrt Norm $\\sum E_i / \\sqrt{N_{\\rm valid}}$"),
    ]:
        im_pv = ax.imshow(
            sc_arr.T, origin="lower", aspect="auto", cmap="magma",
            extent=[0, 360, V_GRID_KMS[0], V_GRID_KMS[-1]]
        )
        ax.axhline(0, color="cyan", linestyle="--", linewidth=1.2, alpha=0.8)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xlabel("Position Angle (deg)")
        fig.colorbar(im_pv, ax=ax, fraction=0.046, pad=0.04)
    axes[0].set_ylabel("Velocity $v$ (km/s)")
    fig.suptitle(f"RET-ST1 Exploratory PA–Velocity Summary — {dspec['display_name']}", fontsize=14, fontweight="bold")
    fig.savefig(d_out / f"{did}_pa_velocity_summary.png", dpi=150)
    plt.close(fig)

    # ------------------------------------------------------------------
    # VISUALIZATION E: Original North-Up RD Projection
    # ------------------------------------------------------------------
    det = load_live_tracking_input(dspec["detection_dir"])
    m_frames = dspec["rd_milestone_frames"]
    fig, axes = plt.subplots(1, len(m_frames), figsize=(7 * len(m_frames), 6.5))
    if len(m_frames) == 1:
        axes = [axes]
    sx, sy = det.geometry.sx, det.geometry.sy

    for ax, f_idx in zip(axes, m_frames):
        fc = det.frame_cache[f_idx]
        t_cur_u = fc["timestamp"].timestamp()
        ax.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        # Project all outward ridge hypotheses active at t_cur_u
        cur_t_str = fc["timestamp"].strftime("%Y-%m-%d %H:%M:%S")
        active_hyps = hyp_df[
            (hyp_df["direction_class"] == "outward")
            & (hyp_df["active_start_utc"] <= cur_t_str)
            & (hyp_df["active_end_utc"] >= cur_t_str)
        ]
        # Keep top per PA to avoid clutter
        if len(active_hyps) > 0:
            best_per_pa = active_hyps.sort_values("score_c", ascending=False).groupby("pa_deg").first().reset_index()
            xs, ys, scs = [], [], []
            for _, hr in best_per_pa.iterrows():
                t0_u = datetime.fromisoformat(hr["t_ref_utc"]).timestamp()
                r_px_proj = hr["r_ref_px"] + kms_to_px_per_sec(hr["v_kms"], rsun_px) * (t_cur_u - t0_u)
                if 22.0 <= r_px_proj <= 122.5:
                    pa_rad = np.radians(hr["pa_deg"])
                    xs.append(sx - r_px_proj * np.sin(pa_rad))
                    ys.append(sy + r_px_proj * np.cos(pa_rad))
                    scs.append(hr["score_c"])
            if xs:
                sc_plot = ax.scatter(xs, ys, c=scs, cmap="cool", s=28, edgecolors="black", linewidths=0.5, label="ST1 Outward Ridges")
                fig.colorbar(sc_plot, ax=ax, fraction=0.046, pad=0.04, label="ST1-C Score")
        ax.plot(sx, sy, "y+", markersize=10, markeredgewidth=2)
        ax.set_title(f"Pair {fc['pair_idx']} ({fc['timestamp'].strftime('%m-%d %H:%M')})\nNorth-Up RD + ST1 Projected Fronts", fontsize=11, fontweight="bold")
        ax.set_xlim(0, 256)
        ax.set_ylim(0, 256)

    fig.suptitle(f"RET-ST1 Projection onto Original North-Up RD Images — {dspec['display_name']}", fontsize=14, fontweight="bold")
    fig.savefig(d_out / f"{did}_rd_projection.png", dpi=150)
    plt.close(fig)

    print(f"[{did}] Completed visualizations under {d_out}")
    return {
        "dataset_id": did,
        "hyp_df": hyp_df,
        "window_comp": pd.DataFrame(window_comp_records),
    }


def generate_velocity_sweep_animation(dataset_id: str, pa_deg: int, t_ref_idx: int, win_hours: float = 6.0):
    """Generates Visualization B: Velocity Sweep Animation for a representative PA."""
    print(f"[{dataset_id}] Generating Velocity Sweep Animation at PA={pa_deg}°...")
    npz = np.load(ST0_VOL_DIR / f"{dataset_id}_polar_evidence_volume.npz")
    meta = json.loads(str(npz["metadata_json"]))
    vol_ev = npz["volume_ev"]
    vol_val = npz["volume_val"]
    ts_str = npz["timestamps_str"]
    ts_unix = npz["timestamps_unix"]
    r_px = npz["r_bins_px"]
    r_rs = npz["r_bins_rsun"]
    rsun_px = float(meta["rsun_px"])
    ts_dt = [datetime.fromisoformat(s) for s in ts_str]

    t_ref_u = float(ts_unix[t_ref_idx])
    win_idx = np.where(np.abs(ts_unix - t_ref_u) <= (win_hours * 1800.0))[0]
    h_pa = vol_ev[win_idx, :, pa_deg]
    v_pa = vol_val[win_idx, :, pa_deg]
    t_win_dt = [ts_dt[i] for i in win_idx]
    t_win_num = mdates.date2num(t_win_dt)
    T_w, R_w = np.meshgrid(t_win_num, r_rs)

    maps = compute_velocity_rref_score_maps(
        vol_ev[:, :, pa_deg], vol_val[:, :, pa_deg], r_px, ts_unix, win_idx,
        t_ref_u, V_GRID_KMS, r_px, rsun_px
    )
    max_c_vs_v = np.where(maps["n_valid"] >= 4, maps["score_c"], 0.0).max(axis=1)

    sweep_vs = np.arange(-400.0, 1201.0, 50.0)
    frames = []
    for v_cur in sweep_vs:
        aligned_ev, _ = compute_velocity_aligned_map(
            h_pa, v_pa, r_px, ts_unix[win_idx], t_ref_u, v_cur, rsun_px
        )
        fig = plt.figure(figsize=(15, 6))
        gs = fig.add_gridspec(1, 2, wspace=0.25)

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.pcolormesh(T_w, R_w, np.nan_to_num(aligned_ev, nan=0.0).T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)
        ax1.xaxis_date()
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax1.set_title(f"Radially Aligned Evidence at v = {v_cur:.0f} km/s\n({dataset_id}, PA = {pa_deg}°)", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Aligned Radius $r_{\\rm aligned}$ ($R_\\odot$)")
        ax1.set_xlabel("UTC Time")

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.plot(V_GRID_KMS, max_c_vs_v, color="navy", linewidth=2.0)
        ax2.axvline(v_cur, color="red", linestyle="--", linewidth=2.0, label=f"Current v = {v_cur:.0f} km/s")
        ax2.set_xlim(-450, 1250)
        ax2.set_title("Peak ST1-C Accumulation Response vs. Velocity", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Candidate Velocity $v$ (km/s)")
        ax2.set_ylabel("Max ST1-C Score")
        ax2.grid(True, alpha=0.3)
        ax2.legend(loc="upper right")

        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(fig)

    out_gif = BASE_OUT / f"animations/velocity_sweep_{dataset_id}_pa_{pa_deg:03d}.gif"
    frames[0].save(out_gif, save_all=True, append_images=frames[1:], duration=200, loop=0, optimize=True)
    print(f"[{dataset_id}] Saved velocity sweep animation to {out_gif}")


def main():
    for sub in ("synthetic_validation", "score_maps", "ridge_hypotheses", "animations", "diagnostics", "tables"):
        (BASE_OUT / sub).mkdir(parents=True, exist_ok=True)

    audit_df = pd.read_csv(AUDIT_CSV, dtype={"dataset_id": str})

    all_hyps = []
    all_win_comps = []
    for dspec in DATASETS:
        res = evaluate_dataset(dspec, audit_df)
        all_hyps.append(res["hyp_df"])
        all_win_comps.append(res["window_comp"])

    full_hyp_df = pd.concat(all_hyps, ignore_index=True)
    full_hyp_df.to_csv(BASE_OUT / "tables/st1_ridge_hypotheses_all_datasets.csv", index=False)

    win_comp_df = pd.concat(all_win_comps, ignore_index=True)
    win_comp_df.to_csv(BASE_OUT / "tables/st1_window_vs_full_comparison.csv", index=False)

    # Compute score bias summary across all extracted hypotheses
    bias_rows = []
    for did, grp in full_hyp_df.groupby("dataset_id"):
        for sc_col in ("score_a", "score_b", "score_c"):
            bias_rows.append({
                "dataset_id": did,
                "score_method": sc_col,
                "corr_with_n_valid": round(float(grp[sc_col].corr(grp["n_valid"])), 4),
                "corr_with_v_abs": round(float(grp[sc_col].corr(grp["v_kms"].abs())), 4),
                "corr_with_r_ref": round(float(grp[sc_col].corr(grp["r_ref_px"])), 4),
                "corr_with_peak_ev": round(float(grp[sc_col].corr(grp["peak_sample_ev"])), 4),
            })
    pd.DataFrame(bias_rows).to_csv(BASE_OUT / "tables/st1_score_bias_summary.csv", index=False)

    # Generate Velocity Sweep Animations for 20101212 PA 47 (T41) and 20240510 PA 20 (NE CME)
    generate_velocity_sweep_animation("20101212", pa_deg=47, t_ref_idx=37, win_hours=6.0)
    generate_velocity_sweep_animation("20240510", pa_deg=20, t_ref_idx=127, win_hours=8.0)

    # Save manifest.json
    manifest = {
        "experiment": "RET-ST1",
        "description": "Velocity-Aligned Spatiotemporal Ridge Detection",
        "timestamp": datetime.now().isoformat(),
        "velocity_grid_kms": {"min": -500.0, "max": 2000.0, "step": 10.0, "n_bins": len(V_GRID_KMS)},
        "datasets": [d["dataset_id"] for d in DATASETS],
        "total_6h_hypotheses": int(len(full_hyp_df)),
    }
    with open(BASE_OUT / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\nRET-ST1 REAL-DATA EVALUATION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
