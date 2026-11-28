#!/usr/bin/env python3
"""RET-ST1-Audit: Ridge Reconstruction, Coordinate Audit, & Visualization Verification.

Audits the ST1 pipeline outputs without modifying ST0, ST1, or RET-V2:
1. Quantifies candidate selection & omission in the original ST1 360° atlases.
2. Independently reconstructs r(t) = r_ref + v*(t - t_ref) using strict UTC
   timestamps and verifies score equivalence against stored ST1 tables.
3. Quantifies the exact 5-hour local-vs-UTC plotting bug in the original ST1 atlases.
4. Generates focused multi-panel diagnostics (including ST1-A/B/C panels and zoomed
   CME interval views) for the 5 specified target cases.
5. Generates corrected 360° ridge atlases with fixed UTC plotting and temporal
   deduplication for side-by-side comparison.
"""

from __future__ import annotations

import json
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
    split_contiguous_segments,
)

ST0_VOL_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence/evidence_volumes"
ST1_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st1_velocity_aligned_integration"
OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st1_reconstruction_audit"

V_GRID_KMS = np.arange(-500.0, 2001.0, 10.0)

FOCUSED_CASES = [
    {
        "dataset_id": "20101212",
        "pa_deg": 45,
        "label": "2010-12-12 PA 45° (T41 Core)",
        "zoom_start": "2010-12-12 04:00:00",
        "zoom_end": "2010-12-12 15:00:00",
    },
    {
        "dataset_id": "20101212",
        "pa_deg": 105,
        "label": "2010-12-12 PA 105° (T40 Core)",
        "zoom_start": "2010-12-12 04:00:00",
        "zoom_end": "2010-12-12 12:00:00",
    },
    {
        "dataset_id": "20240503",
        "pa_deg": 210,
        "label": "2024-05-03 PA 210° (Broad CME)",
        "zoom_start": "2024-05-01 04:00:00",
        "zoom_end": "2024-05-01 14:00:00",
    },
    {
        "dataset_id": "20240510",
        "pa_deg": 25,
        "label": "2024-05-10 PA 25° (Missing NE CME)",
        "zoom_start": "2024-05-10 14:30:00",
        "zoom_end": "2024-05-10 23:59:00",
    },
    {
        "dataset_id": "20240510",
        "pa_deg": 30,
        "label": "2024-05-10 PA 30° (Missing NE CME)",
        "zoom_start": "2024-05-10 14:30:00",
        "zoom_end": "2024-05-10 23:59:00",
    },
]


def parse_utc_unix(ts_str: str) -> float:
    """Parses an ISO/timestamp string strictly as UTC unix seconds."""
    dt = datetime.fromisoformat(ts_str)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def load_volume_utc(dataset_id: str) -> Dict[str, Any]:
    npz = np.load(ST0_VOL_DIR / f"{dataset_id}_polar_evidence_volume.npz")
    meta = json.loads(str(npz["metadata_json"]))
    ts_str = [str(s) for s in npz["timestamps_str"]]
    ts_dt_utc = [datetime.fromisoformat(s).replace(tzinfo=timezone.utc) for s in ts_str]
    ts_dt_naive = [datetime.fromisoformat(s) for s in ts_str]
    ts_unix_utc = np.array([d.timestamp() for d in ts_dt_utc], dtype=np.float64)
    return {
        "meta": meta,
        "vol_ev": npz["volume_ev"],
        "vol_val": npz["volume_val"],
        "ts_str": ts_str,
        "ts_dt_naive": ts_dt_naive,
        "ts_unix_utc": ts_unix_utc,
        "ts_unix_orig_local": npz["timestamps_unix"],
        "r_px": npz["r_bins_px"],
        "r_rs": npz["r_bins_rsun"],
        "rsun_px": float(meta["rsun_px"]),
    }


def run_candidate_selection_audit(hyp_df: pd.DataFrame) -> pd.DataFrame:
    """Audits which candidates were displayed vs omitted in the original ST1 360° atlases."""
    rows = []
    for did, d_grp in hyp_df.groupby("dataset_id"):
        for pa in range(0, 360, 15):  # Atlas PAs
            pa_grp = d_grp[d_grp["pa_deg"] == pa].sort_values("score_c", ascending=False)
            n_total = len(pa_grp)
            n_outward = int((pa_grp["direction_class"] == "outward").sum())
            displayed = pa_grp.head(3)
            n_disp = len(displayed)
            n_disp_out = int((displayed["direction_class"] == "outward").sum())

            # Count strong outward hypotheses (score_c >= 5.0) outside displayed windows
            strong_out = pa_grp[(pa_grp["direction_class"] == "outward") & (pa_grp["score_c"] >= 5.0)]
            disp_times = set(displayed["t_ref_utc"].tolist())
            omitted_strong = strong_out[~strong_out["t_ref_utc"].isin(disp_times)]

            # Check distinct time clusters among strong outward (separated by >= 4 hours)
            distinct_strong_times = []
            for t_s in strong_out["t_ref_utc"]:
                tu = parse_utc_unix(t_s)
                if all(abs(tu - tu0) >= 4.0 * 3600.0 for tu0 in distinct_strong_times):
                    distinct_strong_times.append(tu)

            disp_out_times = []
            for t_s in displayed[displayed["direction_class"] == "outward"]["t_ref_utc"]:
                tu = parse_utc_unix(t_s)
                if all(abs(tu - tu0) >= 4.0 * 3600.0 for tu0 in disp_out_times):
                    disp_out_times.append(tu)

            rows.append({
                "dataset_id": did,
                "pa_deg": pa,
                "ranking_score": "score_c (ST1-C)",
                "n_candidates_6h_total": n_total,
                "n_candidates_6h_outward": n_outward,
                "n_displayed_in_atlas": n_disp,
                "n_displayed_outward": n_disp_out,
                "n_strong_outward_ge5": len(strong_out),
                "n_distinct_strong_events_ge5": len(distinct_strong_times),
                "n_distinct_displayed_outward_events": len(disp_out_times),
                "n_omitted_strong_events": max(0, len(distinct_strong_times) - len(disp_out_times)),
                "top1_score_c": round(float(displayed["score_c"].iloc[0]), 3) if n_disp > 0 else 0.0,
                "top1_dir": str(displayed["direction_class"].iloc[0]) if n_disp > 0 else "none",
            })
    df_audit = pd.DataFrame(rows)
    df_audit.to_csv(OUT_DIR / "tables/candidate_selection_audit.csv", index=False)
    print(f"Saved candidate selection audit ({len(df_audit)} atlas PA rows).")
    return df_audit


def build_sliding_windows_utc(
    ts_unix_utc: np.ndarray,
    segments: List[Tuple[int, int]],
    win_hours: float,
    step_hours: float,
) -> List[Dict[str, Any]]:
    win_sec = win_hours * 3600.0
    step_sec = step_hours * 3600.0
    windows = []
    for seg_id, (s_idx, e_idx) in enumerate(segments):
        t_seg = ts_unix_utc[s_idx:e_idx]
        if len(t_seg) < 4:
            continue
        t_start, t_end = float(t_seg[0]), float(t_seg[-1])
        if t_end - t_start <= win_sec:
            mid_idx = s_idx + len(t_seg) // 2
            windows.append({
                "seg_id": seg_id,
                "t_ref_unix": float(ts_unix_utc[mid_idx]),
                "t_ref_idx": int(mid_idx),
                "indices": np.arange(s_idx, e_idx, dtype=np.int32),
            })
            continue
        t_center = t_start + win_sec / 2.0
        while t_center - win_sec / 2.0 < t_end - 1800.0:
            w_lo, w_hi = t_center - win_sec / 2.0, t_center + win_sec / 2.0
            in_win = np.where((t_seg >= w_lo) & (t_seg <= w_hi))[0] + s_idx
            if len(in_win) >= 4:
                ref_i = int(in_win[np.argmin(np.abs(ts_unix_utc[in_win] - t_center))])
                windows.append({
                    "seg_id": seg_id,
                    "t_ref_unix": float(ts_unix_utc[ref_i]),
                    "t_ref_idx": ref_i,
                    "indices": in_win.astype(np.int32),
                })
            t_center += step_sec
            if w_hi >= t_end:
                break
    return windows


def audit_focused_cases(hyp_df: pd.DataFrame) -> pd.DataFrame:
    """Runs independent reconstruction verification & generates focused diagnostic figures."""
    vols = {did: load_volume_utc(did) for did in ["20101212", "20240503", "20240510"]}
    verif_rows = []

    for case_idx, c in enumerate(FOCUSED_CASES):
        did = c["dataset_id"]
        pa = c["pa_deg"]
        vdata = vols[did]
        vol_ev, vol_val = vdata["vol_ev"], vdata["vol_val"]
        ts_str, ts_dt = vdata["ts_str"], vdata["ts_dt_naive"]
        ts_unix_utc = vdata["ts_unix_utc"]
        r_px, r_rs, rsun_px = vdata["r_px"], vdata["r_rs"], vdata["rsun_px"]
        h_pa, v_pa = vol_ev[:, :, pa], vol_val[:, :, pa]

        segments = split_contiguous_segments(ts_unix_utc, max_gap_min=75.0)
        wins_6h = build_sliding_windows_utc(ts_unix_utc, segments, 6.0, 2.0)

        # Find strongest stored 6h outward hypothesis in zoom interval (or overall at this PA)
        sub_stored = hyp_df[
            (hyp_df["dataset_id"] == did)
            & (hyp_df["pa_deg"] == pa)
            & (hyp_df["direction_class"] == "outward")
        ].copy()
        in_zoom = sub_stored[
            (sub_stored["active_end_utc"] >= c["zoom_start"])
            & (sub_stored["active_start_utc"] <= c["zoom_end"])
        ]
        target_pool = in_zoom if len(in_zoom) > 0 else sub_stored
        top_6h = target_pool.sort_values("score_c", ascending=False).iloc[0]

        # Match its 6h window
        win_6h_match = [w for w in wins_6h if ts_str[w["t_ref_idx"]] == top_6h["t_ref_utc"]][0]

        # Compute full-segment (containing zoom_start) best outward hypothesis for comparison
        zoom_mid_u = 0.5 * (parse_utc_unix(c["zoom_start"]) + parse_utc_unix(c["zoom_end"]))
        seg_match = min(
            segments,
            key=lambda s: abs(0.5 * (ts_unix_utc[s[0]] + ts_unix_utc[s[1] - 1]) - zoom_mid_u)
        )
        seg_indices = np.arange(seg_match[0], seg_match[1], dtype=np.int32)
        seg_mid_idx = int(seg_indices[len(seg_indices) // 2])
        seg_t_ref_u = float(ts_unix_utc[seg_mid_idx])

        maps_6h = compute_velocity_rref_score_maps(
            h_pa, v_pa, r_px, ts_unix_utc, win_6h_match["indices"],
            win_6h_match["t_ref_unix"], V_GRID_KMS, r_px, rsun_px
        )
        maps_full = compute_velocity_rref_score_maps(
            h_pa, v_pa, r_px, ts_unix_utc, seg_indices,
            seg_t_ref_u, V_GRID_KMS, r_px, rsun_px
        )
        _, nms_full_c = extract_parameter_space_peaks(
            maps_full["score_c"], maps_full["n_valid"], V_GRID_KMS, r_px, min_n_valid=4, top_k=5
        )
        out_full = [p for p in nms_full_c if p["v_kms"] >= 50.0]
        top_full = out_full[0] if out_full else nms_full_c[0]

        # Evaluate full-segment hypothesis cleanly
        traj_full = evaluate_single_trajectory(
            h_pa, v_pa, r_px, ts_unix_utc[seg_indices], seg_indices,
            seg_t_ref_u, top_full["r_ref_px"], top_full["v_kms"], rsun_px
        )

        # Independent trajectory reconstruction & score verification for top_6h
        t_ref_u = parse_utc_unix(top_6h["t_ref_utc"])
        t_s_u = parse_utc_unix(top_6h["active_start_utc"])
        t_e_u = parse_utc_unix(top_6h["active_end_utc"])

        # Independent sampling across win_6h_match["indices"] using strict UTC
        v_px_s = float(kms_to_px_per_sec(top_6h["v_kms"], rsun_px))
        indep_r = []
        indep_ev = []
        indep_ts = []
        for fi in win_6h_match["indices"]:
            rk = float(top_6h["r_ref_px"]) + v_px_s * (float(ts_unix_utc[fi]) - t_ref_u)
            if r_px[0] <= rk <= r_px[-1]:
                if float(np.interp(rk, r_px, v_pa[fi].astype(np.float32))) >= 0.5:
                    indep_r.append(rk)
                    indep_ev.append(float(np.interp(rk, r_px, h_pa[fi])))
                    indep_ts.append(ts_str[fi][:19])

        recomp_a = float(np.sum(indep_ev)) if indep_ev else 0.0
        recomp_b = recomp_a / len(indep_ev) if indep_ev else 0.0
        recomp_c = recomp_a / np.sqrt(len(indep_ev)) if indep_ev else 0.0

        # Quantify the plotting bug offset in the original ST1 script:
        # Original script did: datetime.fromisoformat(t_ref_utc).timestamp() (local EST!)
        orig_buggy_t0_u = datetime.fromisoformat(top_6h["t_ref_utc"]).timestamp()
        plot_tz_offset_hr = (orig_buggy_t0_u - t_ref_u) / 3600.0
        plot_radial_shift_px = v_px_s * (t_ref_u - orig_buggy_t0_u)

        verif_rows.append({
            "candidate_id": f"{did}_PA{pa:03d}_6h_top",
            "dataset_id": did,
            "pa_deg": pa,
            "window_mode": "6h",
            "v_kms": float(top_6h["v_kms"]),
            "t_ref_utc": top_6h["t_ref_utc"],
            "r_ref_px": float(top_6h["r_ref_px"]),
            "first_contrib_utc": indep_ts[0] if indep_ts else "",
            "last_contrib_utc": indep_ts[-1] if indep_ts else "",
            "n_valid_stored": int(top_6h["n_valid"]),
            "n_valid_recomp": len(indep_ev),
            "stored_score_a": float(top_6h["score_a"]),
            "recomp_score_a": round(recomp_a, 3),
            "diff_score_a": round(recomp_a - float(top_6h["score_a"]), 4),
            "stored_score_b": float(top_6h["score_b"]),
            "recomp_score_b": round(recomp_b, 3),
            "diff_score_b": round(recomp_b - float(top_6h["score_b"]), 4),
            "stored_score_c": float(top_6h["score_c"]),
            "recomp_score_c": round(recomp_c, 3),
            "diff_score_c": round(recomp_c - float(top_6h["score_c"]), 4),
            "orig_plot_tz_offset_hr": round(plot_tz_offset_hr, 2),
            "orig_plot_radial_shift_px": round(plot_radial_shift_px, 2),
            "r_samples_px_json": json.dumps([round(x, 2) for x in indep_r]),
            "ev_samples_json": json.dumps([round(x, 3) for x in indep_ev]),
        })

        # Also record the full-segment candidate
        full_valid_idx = np.where(traj_full.valid_mask)[0]
        verif_rows.append({
            "candidate_id": f"{did}_PA{pa:03d}_full_seg_top",
            "dataset_id": did,
            "pa_deg": pa,
            "window_mode": "full_seg",
            "v_kms": float(top_full["v_kms"]),
            "t_ref_utc": ts_str[seg_mid_idx],
            "r_ref_px": round(float(top_full["r_ref_px"]), 2),
            "first_contrib_utc": ts_str[seg_indices[full_valid_idx[0]]][:19] if len(full_valid_idx) else "",
            "last_contrib_utc": ts_str[seg_indices[full_valid_idx[-1]]][:19] if len(full_valid_idx) else "",
            "n_valid_stored": int(top_full["n_valid"]),
            "n_valid_recomp": int(traj_full.n_valid),
            "stored_score_a": round(float(maps_full["score_a"][top_full["v_idx"], top_full["r_idx"]]), 3),
            "recomp_score_a": round(traj_full.score_a, 3),
            "diff_score_a": round(traj_full.score_a - float(maps_full["score_a"][top_full["v_idx"], top_full["r_idx"]]), 4),
            "stored_score_b": round(float(maps_full["score_b"][top_full["v_idx"], top_full["r_idx"]]), 3),
            "recomp_score_b": round(traj_full.score_b, 3),
            "diff_score_b": round(traj_full.score_b - float(maps_full["score_b"][top_full["v_idx"], top_full["r_idx"]]), 4),
            "stored_score_c": round(float(top_full["score"]), 3),
            "recomp_score_c": round(traj_full.score_c, 3),
            "diff_score_c": round(traj_full.score_c - float(top_full["score"]), 4),
            "orig_plot_tz_offset_hr": 0.0,
            "orig_plot_radial_shift_px": 0.0,
            "r_samples_px_json": json.dumps([round(float(traj_full.r_traj_px[k]), 2) for k in full_valid_idx]),
            "ev_samples_json": json.dumps([round(float(traj_full.ev_samples[k]), 3) for k in full_valid_idx]),
        })

        # ------------------------------------------------------------------
        # FOCUSED DIAGNOSTIC FIGURE (Full + ST1-A/B/C + Zoomed CME View)
        # ------------------------------------------------------------------
        fig = plt.figure(figsize=(24, 15))
        gs = fig.add_gridspec(3, 3, hspace=0.35, wspace=0.22)

        t_win_dt = [ts_dt[i] for i in win_6h_match["indices"]]
        t_win_num = mdates.date2num(t_win_dt)
        T_w, R_w = np.meshgrid(t_win_num, r_rs)

        # Zoomed indices
        z_s_u, z_e_u = parse_utc_unix(c["zoom_start"]), parse_utc_unix(c["zoom_end"])
        z_idx = np.where((ts_unix_utc >= z_s_u) & (ts_unix_utc <= z_e_u))[0]
        t_z_dt = [ts_dt[i] for i in z_idx]
        t_z_num = mdates.date2num(t_z_dt)
        T_z, R_z = np.meshgrid(t_z_num, r_rs)

        # 1. Original Time-Distance (Zoomed CME Interval, NO overlays)
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.pcolormesh(T_z, R_z, h_pa[z_idx].T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)
        ax1.xaxis_date()
        ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax1.set_title("1. Original Evidence (Zoomed, No Overlays)", fontsize=11, fontweight="bold")
        ax1.set_ylabel("Radius ($R_\\odot$)")

        # 2. Velocity-Aligned Evidence Map (for selected 6h velocity)
        aligned_ev, _ = compute_velocity_aligned_map(
            h_pa[win_6h_match["indices"]], v_pa[win_6h_match["indices"]], r_px,
            ts_unix_utc[win_6h_match["indices"]], win_6h_match["t_ref_unix"], float(top_6h["v_kms"]), rsun_px
        )
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.pcolormesh(T_w, R_w, np.nan_to_num(aligned_ev, nan=0.0).T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)
        ax2.axhline(float(top_6h["r_ref_px"]) / rsun_px, color="cyan", linestyle="--", linewidth=1.8,
                    label=f"Aligned $r_{{ref}}$={float(top_6h['r_ref_px']):.1f} px")
        ax2.xaxis_date()
        ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax2.set_title(f"2. Velocity-Aligned Map (v={top_6h['v_kms']:.0f} km/s)", fontsize=11, fontweight="bold")
        ax2.legend(loc="upper right", fontsize=8)

        # 3. Zoomed Evidence + Exact Reconstructed 6h & Full-Seg Trajectories + Sampled Points
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.pcolormesh(T_z, R_z, h_pa[z_idx].T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)
        # Plot 6h sampled points + line
        indep_dt = [datetime.strptime(s, "%Y-%m-%d %H:%M:%S") for s in indep_ts]
        ax3.plot(mdates.date2num(indep_dt), np.array(indep_r) / rsun_px, "o-", color="cyan",
                 linewidth=2.0, markersize=5, markeredgecolor="black", markeredgewidth=0.6,
                 label=f"6h Ridge (v={top_6h['v_kms']:.0f} km/s, $S_C$={recomp_c:.2f})")
        # Plot full-seg line if it overlaps zoom
        f_dt = [ts_dt[seg_indices[k]] for k in full_valid_idx]
        f_r_rs = traj_full.r_traj_px[full_valid_idx] / rsun_px
        ax3.plot(mdates.date2num(f_dt), f_r_rs, "s--", color="lime",
                 linewidth=1.5, markersize=4, alpha=0.85,
                 label=f"Full-Seg (v={top_full['v_kms']:.0f} km/s, $S_C$={traj_full.score_c:.2f})")
        # Also show where the buggy ST1 atlas drew the line!
        buggy_r_rs = (np.array(indep_r) + plot_radial_shift_px) / rsun_px
        ax3.plot(mdates.date2num(indep_dt), buggy_r_rs, ":", color="red", linewidth=1.8,
                 label=f"Old Buggy Plot (Δr={plot_radial_shift_px:.1f} px)")
        ax3.set_ylim(r_rs[0], r_rs[-1])
        ax3.xaxis_date()
        ax3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax3.set_title("3. Corrected Reconstruction vs Old Buggy Plot (Zoomed)", fontsize=11, fontweight="bold")
        ax3.legend(loc="upper left", fontsize=7.5, framealpha=0.85)

        # Row 2: Separate Score Maps for ST1-A, ST1-B, ST1-C
        for col_i, (sc_key, sc_title) in enumerate([
            ("score_a", "4a. ST1-A: Raw Sum $\\sum E_i$"),
            ("score_b", "4b. ST1-B: Mean $\\sum E_i / N_{\\rm valid}$"),
            ("score_c", "4c. ST1-C: Sqrt Norm $\\sum E_i / \\sqrt{N_{\\rm valid}}$"),
        ]):
            ax_s = fig.add_subplot(gs[1, col_i])
            sc_map = np.where(maps_6h["n_valid"] >= 4, maps_6h[sc_key], 0.0)
            ax_s.imshow(sc_map.T, origin="lower", aspect="auto", cmap="viridis",
                        extent=[V_GRID_KMS[0], V_GRID_KMS[-1], r_rs[0], r_rs[-1]])
            _, pks_s = extract_parameter_space_peaks(
                maps_6h[sc_key], maps_6h["n_valid"], V_GRID_KMS, r_px, min_n_valid=4, top_k=3
            )
            for k, pk in enumerate(pks_s[:2]):
                ax_s.plot(pk["v_kms"], pk["r_ref_px"] / rsun_px, "o",
                          color="cyan" if k == 0 else "lime", markersize=8, fillstyle="none", markeredgewidth=2,
                          label=f"#{k+1}: v={pk['v_kms']:.0f}, r={pk['r_ref_px']:.0f}px")
            ax_s.axvline(0, color="white", linestyle=":", alpha=0.5)
            ax_s.set_title(sc_title, fontsize=11, fontweight="bold")
            ax_s.set_xlabel("Velocity $v$ (km/s)")
            if col_i == 0:
                ax_s.set_ylabel("$r_{\\rm ref}$ ($R_\\odot$)")
            ax_s.legend(loc="upper right", fontsize=8)

        # Row 3: Full Sequence Evidence + Reconstructed Trajectories (Cols 0-1) & Intensity vs Time (Col 2)
        ax_full = fig.add_subplot(gs[2, 0:2])
        t_all_num = mdates.date2num(ts_dt)
        T_all, R_all = np.meshgrid(t_all_num, r_rs)
        ax_full.pcolormesh(T_all, R_all, h_pa.T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)
        ax_full.plot(mdates.date2num(indep_dt), np.array(indep_r) / rsun_px, "o-", color="cyan",
                     linewidth=2.0, markersize=4, label="6h Top Outward (Corrected UTC)")
        ax_full.plot(mdates.date2num(f_dt), f_r_rs, "--", color="lime", linewidth=1.8, label="Full-Seg Top Outward")
        ax_full.xaxis_date()
        ax_full.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax_full.set_title("5. Full-Sequence Time–Distance with Reconstructed Trajectories", fontsize=11, fontweight="bold")
        ax_full.set_ylabel("Radius ($R_\\odot$)")
        ax_full.set_xlabel("Observation Time (UTC)")
        ax_full.legend(loc="upper left", fontsize=8)

        ax_prof = fig.add_subplot(gs[2, 2])
        ax_prof.plot(mdates.date2num(indep_dt), indep_ev, "o-", color="cyan", linewidth=2.0,
                     markeredgecolor="black", label="6h Sampled $E_i$")
        ax_prof.plot(mdates.date2num(f_dt), traj_full.ev_samples[full_valid_idx], "s--", color="green",
                     linewidth=1.4, markersize=3, alpha=0.8, label="Full-Seg Sampled $E_i$")
        ax_prof.axhline(0.5, color="red", linestyle=":", linewidth=1.2, label="Support floor (0.5)")
        ax_prof.xaxis_date()
        ax_prof.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax_prof.set_title("6. Evidence Intensity vs Time Along Trajectory", fontsize=11, fontweight="bold")
        ax_prof.set_xlabel("UTC Time")
        ax_prof.set_ylabel("Spread Evidence $E_i$")
        ax_prof.grid(True, alpha=0.3)
        ax_prof.legend(loc="upper right", fontsize=8)
        plt.setp(ax_prof.get_xticklabels(), rotation=20, ha="right")

        fig.suptitle(f"RET-ST1 Reconstruction Audit — {c['label']}", fontsize=15, fontweight="bold", y=0.98)
        fig.savefig(OUT_DIR / f"focused_diagnostics/audit_{did}_pa_{pa:03d}.png", dpi=150)
        plt.close(fig)
        print(f"Saved focused diagnostic for {c['label']}")

    df_verif = pd.DataFrame(verif_rows)
    df_verif.to_csv(OUT_DIR / "tables/trajectory_reconstruction_verification.csv", index=False)
    return df_verif


def generate_corrected_atlases(hyp_df: pd.DataFrame):
    """Generates corrected 360° ridge atlases fixing UTC plotting & deduplicating overlapping windows."""
    for did, dname in [
        ("20101212", "2010-12-12 (Reference Benchmark)"),
        ("20240503", "2024-05-03 (Solar Max Precursor)"),
        ("20240510", "2024-05-10 (Solar Max Superstorm)"),
    ]:
        vdata = load_volume_utc(did)
        vol_ev, ts_dt, r_rs, rsun_px = vdata["vol_ev"], vdata["ts_dt_naive"], vdata["r_rs"], vdata["rsun_px"]
        d_hyps = hyp_df[hyp_df["dataset_id"] == did]

        pas_24 = np.arange(0, 360, 15)
        fig, axes = plt.subplots(6, 4, figsize=(24, 20), sharex=True, sharey=True)
        axes = axes.flatten()
        t_all_num = mdates.date2num(ts_dt)
        T_all, R_all = np.meshgrid(t_all_num, r_rs)

        for i, pa in enumerate(pas_24):
            ax = axes[i]
            im = ax.pcolormesh(T_all, R_all, vol_ev[:, :, pa].T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)

            # Deduplicate overlapping windows: keep up to 8 distinct spatiotemporal hypotheses
            pa_hyps = d_hyps[d_hyps["pa_deg"] == pa].sort_values("score_c", ascending=False)
            kept: List[Dict[str, Any]] = []
            for _, hr in pa_hyps.iterrows():
                t0_u = parse_utc_unix(hr["t_ref_utc"])
                dup = False
                for kh in kept:
                    if (
                        abs(t0_u - kh["t0_u"]) < 4.0 * 3600.0
                        and abs(float(hr["v_kms"]) - kh["v_kms"]) < 100.0
                        and abs(float(hr["r_ref_px"]) - kh["r_ref_px"]) < 15.0
                    ):
                        dup = True
                        break
                if not dup:
                    kept.append({
                        "row": hr,
                        "t0_u": t0_u,
                        "v_kms": float(hr["v_kms"]),
                        "r_ref_px": float(hr["r_ref_px"]),
                    })
                if len(kept) >= 8:
                    break

            for kh in kept:
                hr = kh["row"]
                col = "cyan" if hr["direction_class"] == "outward" else ("yellow" if hr["direction_class"] == "stationary" else "magenta")
                t0_u = kh["t0_u"]
                t_s_u = parse_utc_unix(hr["active_start_utc"])
                t_e_u = parse_utc_unix(hr["active_end_utc"])
                t_seg_u = np.linspace(t_s_u, t_e_u, 15)
                r_seg_rs = (hr["r_ref_px"] + kms_to_px_per_sec(hr["v_kms"], rsun_px) * (t_seg_u - t0_u)) / rsun_px
                t_seg_dt = [datetime.fromtimestamp(u, tz=timezone.utc).replace(tzinfo=None) for u in t_seg_u]
                ax.plot(mdates.date2num(t_seg_dt), r_seg_rs, "-", color=col, linewidth=1.8, alpha=0.95)

            ax.set_title(f"PA = {pa}° (N={len(kept)})", fontsize=11, fontweight="bold")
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
        fig.suptitle(
            f"RET-ST1-Audit: CORRECTED 360° Ridge Atlas — {dname}\n"
            f"(Fixed UTC Plotting + Temporal Deduplication up to 8 Events/PA | Cyan=Outward, Yellow=Stationary, Magenta=Inward)",
            fontsize=15, fontweight="bold"
        )
        out_p = OUT_DIR / f"corrected_atlases/{did}_360_ridge_atlas_corrected.png"
        fig.savefig(out_p, dpi=150)
        plt.close(fig)
        print(f"Saved corrected atlas: {out_p}")


def main():
    for sub in ("tables", "focused_diagnostics", "corrected_atlases"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    hyp_df = pd.read_csv(ST1_DIR / "tables/st1_ridge_hypotheses_all_datasets.csv", dtype={"dataset_id": str})
    df_audit = run_candidate_selection_audit(hyp_df)
    df_verif = audit_focused_cases(hyp_df)
    generate_corrected_atlases(hyp_df)

    print("\n=== Verification Summary (Max Score Differences) ===")
    print(df_verif[["candidate_id", "v_kms", "n_valid_stored", "n_valid_recomp", "stored_score_c", "recomp_score_c", "diff_score_c", "orig_plot_radial_shift_px"]].to_string(index=False))
    print("\n=== Atlas Omission Summary ===")
    print(df_audit.groupby("dataset_id")[["n_candidates_6h_outward", "n_displayed_outward", "n_distinct_strong_events_ge5", "n_distinct_displayed_outward_events", "n_omitted_strong_events"]].sum().to_string())


if __name__ == "__main__":
    main()
