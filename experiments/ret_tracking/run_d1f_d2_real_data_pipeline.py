#!/usr/bin/env python3
"""RET-D1-F & D2: Complete Real-Data Baseline vs Temporal Decay Tracking Pipeline."""

from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.d1_score_volume_engine import (
    backproject_polar_to_rd,
    get_trailing_window_indices,
)
from experiments.ret_tracking.d1f_temporal_decay_engine import (
    compute_d1f_volumes_at_t,
    get_extended_history_indices,
)
from experiments.ret_tracking.d2_continuous_localization import (
    circular_pa_diff_deg,
    extract_cme_candidates_at_t,
)
from experiments.ret_tracking.d2_continuous_tracker import D2ContinuousTracker
from experiments.ret_tracking.d2_front_kinematics import (
    compute_track_kinematics,
    pa_r_to_xy,
)
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix

ST0_VOL_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence/evidence_volumes"
OUT_D2 = REPO_ROOT / "experiments/ret_tracking/results/ret_d2_continuous_tracking"
OUT_D1F = REPO_ROOT / "experiments/ret_tracking/results/ret_d1f_temporal_decay"
OUT_CMP = REPO_ROOT / "experiments/ret_tracking/results/ret_d1f_d2_comparison"

V_GRID_KMS = np.arange(0.0, 2001.0, 20.0)
TRACK_COLORS = ["#00e5ff", "#ffeb3b", "#ff5252", "#69f0ae", "#ff80ab", "#ea80fc", "#ffd180", "#80d8ff"]

DATASETS = [
    {
        "dataset_id": "20101212",
        "display_name": "2010-12-12",
        "detection_dir": REPO_ROOT / "runs/integrated_general_63_detection",
        "anim_frames": list(range(26, 54)),
    },
    {
        "dataset_id": "20240503",
        "display_name": "2024-05-03",
        "detection_dir": REPO_ROOT / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "anim_frames": list(range(8, 36)),
    },
    {
        "dataset_id": "20240510",
        "display_name": "2024-05-10",
        "detection_dir": REPO_ROOT / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "anim_frames": list(range(116, 138)),
    },
]

PRIMARY_METHODS = [
    ("D1-E2_F0", None, False),
    ("D1-F1_tau3h", 3.0, False),
    ("D1-F2_tau3h", 3.0, True),
]


def load_st0_volume(did: str) -> Dict[str, Any]:
    npz = np.load(ST0_VOL_DIR / f"{did}_polar_evidence_volume.npz")
    meta = json.loads(str(npz["metadata_json"]))
    ts_str = [str(s) for s in npz["timestamps_str"]]
    ts_unix_utc = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    return {
        "meta": meta,
        "vol_ev": npz["volume_ev"],
        "vol_val": npz["volume_val"],
        "ts_str": ts_str,
        "ts_unix_utc": ts_unix_utc,
        "r_px": npz["r_bins_px"],
        "r_rs": npz["r_bins_rsun"],
        "rsun_px": float(meta["rsun_px"]),
    }


def _draw_tracking_overlay(ax, fc, tracker: D2ContinuousTracker, fi: int, sx: float, sy: float):
    ax.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
    ax.plot(sx, sy, "y+", markersize=7)
    for tid, trk in sorted(tracker.all_tracks.items()):
        col = TRACK_COLORS[(tid - 1) % len(TRACK_COLORS)]
        recs_up_to = [r for r in trk.history if r.t_idx <= fi]
        if not recs_up_to:
            continue
        cur_rec = recs_up_to[-1]
        if cur_rec.t_idx != fi:
            continue
        # Past observed fronts (lighter)
        for pr in recs_up_to[:-1]:
            if pr.is_observed and len(pr.front_pas) > 0:
                px, py = pa_r_to_xy(pr.front_pas, pr.front_r_px, sx, sy)
                ax.plot(px, py, ".", color=col, ms=1.8, alpha=0.35)
        # Current front or predicted arc
        if cur_rec.is_observed and len(cur_rec.front_pas) > 0:
            fx, fy = pa_r_to_xy(cur_rec.front_pas, cur_rec.front_r_px, sx, sy)
            ax.plot(fx, fy, ".", color=col, ms=3.5, alpha=0.95)
            # CPA & boundary rays
            r_ray = cur_rec.r_front_rep_px if np.isfinite(cur_rec.r_front_rep_px) else cur_rec.rep_r_px
            cx, cy = pa_r_to_xy(cur_rec.cpa_deg, r_ray, sx, sy)
            ax.plot([sx, cx], [sy, cy], "-", color=col, lw=1.6, alpha=0.85)
            for b_pa in [cur_rec.pa_start_deg, cur_rec.pa_end_deg]:
                if np.isfinite(b_pa):
                    bx, by = pa_r_to_xy(b_pa, r_ray, sx, sy)
                    ax.plot([sx, bx], [sy, by], "--", color=col, lw=0.9, alpha=0.65)
            ax.text(
                cx, cy, f"T{tid} ({cur_rec.v_score_kms:.0f})",
                color=col, fontsize=8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55, ec="none"),
            )
        else:
            # Predicted-only: dashed circle arc at predicted rep_r_px
            d_lo = float(circular_pa_diff_deg(cur_rec.pa_start_deg, cur_rec.cpa_deg))
            d_hi = float(circular_pa_diff_deg(cur_rec.pa_end_deg, cur_rec.cpa_deg))
            if d_lo > d_hi:
                d_lo, d_hi = d_hi, d_lo
            arc_pas = (cur_rec.cpa_deg + np.linspace(d_lo, d_hi, 15)) % 360.0
            ax_x, ax_y = pa_r_to_xy(arc_pas, cur_rec.rep_r_px, sx, sy)
            ax.plot(ax_x, ax_y, "--", color=col, lw=1.3, alpha=0.75)
    ax.set_xlim(0, 256)
    ax.set_ylim(0, 256)


def render_6panel_tracking_gif(
    did: str, dname: str, mname: str, det, vdata, pr_pos: np.ndarray,
    tracker: D2ContinuousTracker, frame_list: List[int], out_gif: Path,
):
    print(f"[{did}][{mname}] Rendering 6-Panel Tracking GIF ({len(frame_list)} frames)...")
    sx, sy = det.geometry.sx, det.geometry.sy
    r_px, r_rs, rsun_px = vdata["r_px"], vdata["r_rs"], vdata["rsun_px"]
    vmax_ev = max(float(np.nanpercentile(np.nan_to_num(pr_pos, nan=0.0), 99.5)), 5.0)
    t0_unix = vdata["ts_unix_utc"][frame_list[0]]

    # Precompute kinematics series per track for Panel 6
    track_kin: Dict[int, Dict[str, Any]] = {}
    for tid, trk in tracker.all_tracks.items():
        track_kin[tid] = compute_track_kinematics(
            [r.ts_unix for r in trk.history],
            [r.r_front_rep_px for r in trk.history],
            [r.is_observed for r in trk.history],
            rsun_px,
        )

    frames_pil = []
    for fi in frame_list:
        fc = det.frame_cache[fi]
        ts, pair_idx = fc["timestamp"], fc["pair_idx"]
        fig, axes = plt.subplots(2, 3, figsize=(19.5, 11))

        # 1. Original RD
        axes[0, 0].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        axes[0, 0].plot(sx, sy, "y+", ms=7)
        axes[0, 0].set_title(f"1. North-Up RD | Pair {pair_idx}", fontsize=10, fontweight="bold")

        # 2. Continuous Motion Evidence
        cart = backproject_polar_to_rd(np.nan_to_num(pr_pos[fi], nan=0.0), r_px, sx, sy, valid_mask_2d=fc["val"])
        axes[0, 1].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        im2 = axes[0, 1].imshow(cart, cmap="inferno", origin="lower", extent=[0, 256, 0, 256], vmin=0, vmax=vmax_ev, alpha=0.65)
        axes[0, 1].set_title(f"2. {mname} Continuous Evidence", fontsize=10, fontweight="bold")
        fig.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)

        # 3. CME Tracking Overlay on RD
        _draw_tracking_overlay(axes[0, 2], fc, tracker, fi, sx, sy)
        axes[0, 2].set_title("3. CME Tracking Overlay (Solid=Obs, Dashed=Pred)", fontsize=10, fontweight="bold")

        # 4. PA-Radius Representation
        axes[1, 0].imshow(
            np.nan_to_num(pr_pos[fi], nan=0.0).T, cmap="inferno", origin="lower", aspect="auto",
            extent=[0, 360, float(r_rs[0]), float(r_rs[-1])], vmin=0, vmax=vmax_ev
        )
        for tid, trk in sorted(tracker.all_tracks.items()):
            col = TRACK_COLORS[(tid - 1) % len(TRACK_COLORS)]
            recs = [r for r in trk.history if r.t_idx == fi]
            if not recs:
                continue
            r = recs[0]
            if r.is_observed and len(r.front_pas) > 0:
                axes[1, 0].plot(r.front_pas, r.front_r_px / rsun_px, ".", color=col, ms=3)
                axes[1, 0].axvline(r.cpa_deg, color=col, ls="-", lw=1.2)
                axes[1, 0].axvline(r.pa_start_deg, color=col, ls="--", lw=0.8)
                axes[1, 0].axvline(r.pa_end_deg, color=col, ls="--", lw=0.8)
            else:
                axes[1, 0].plot(r.cpa_deg, r.rep_r_px / rsun_px, "x", color=col, ms=7)
        axes[1, 0].set_title("4. PA-Radius Evidence & Extracted Fronts", fontsize=10, fontweight="bold")
        axes[1, 0].set_xlabel("PA (deg)")
        axes[1, 0].set_ylabel("Radius (R_sun)")

        # 5. Height-Time Evolution (causal: <= fi)
        for tid, trk in sorted(tracker.all_tracks.items()):
            col = TRACK_COLORS[(tid - 1) % len(TRACK_COLORS)]
            sub = [r for r in trk.history if r.t_idx <= fi]
            if not sub:
                continue
            t_hrs = [(r.ts_unix - t0_unix) / 3600.0 for r in sub]
            obs_t = [th for th, r in zip(t_hrs, sub) if r.is_observed and np.isfinite(r.r_front_rep_px)]
            obs_r = [r.r_front_rep_px / rsun_px for r in sub if r.is_observed and np.isfinite(r.r_front_rep_px)]
            pred_t = [th for th, r in zip(t_hrs, sub) if not r.is_observed]
            pred_r = [r.rep_r_px / rsun_px for r in sub if not r.is_observed]
            if obs_t:
                axes[1, 1].plot(obs_t, obs_r, "-o", color=col, ms=4, lw=1.6, label=f"T{tid}")
            if pred_t:
                axes[1, 1].plot(pred_t, pred_r, "x--", color=col, ms=5, lw=1.0)
        axes[1, 1].set_title("5. Height-Time Evolution (<= t)", fontsize=10, fontweight="bold")
        axes[1, 1].set_xlabel("Time (hr)")
        axes[1, 1].set_ylabel("Front Height (R_sun)")
        axes[1, 1].set_ylim(float(r_rs[0]), float(r_rs[-1]))
        axes[1, 1].grid(True, alpha=0.3)
        if tracker.all_tracks:
            axes[1, 1].legend(fontsize=7, loc="upper left", ncol=2)

        # 6. Velocity-Time Evolution (causal: <= fi)
        for tid, trk in sorted(tracker.all_tracks.items()):
            col = TRACK_COLORS[(tid - 1) % len(TRACK_COLORS)]
            kin_s = track_kin[tid]["v_front_kms_series"]
            sub_idx = [idx for idx, r in enumerate(trk.history) if r.t_idx <= fi and r.is_observed]
            if not sub_idx:
                continue
            t_hrs = [(trk.history[idx].ts_unix - t0_unix) / 3600.0 for idx in sub_idx]
            v_sc = [trk.history[idx].v_score_kms for idx in sub_idx]
            v_fr = [kin_s[idx] for idx in sub_idx]
            axes[1, 2].plot(t_hrs, v_sc, "-o", color=col, ms=3.5, lw=1.5, label=f"T{tid} score")
            if any(np.isfinite(v_fr)):
                axes[1, 2].plot(t_hrs, v_fr, ":s", color=col, ms=3, lw=1.1, alpha=0.75)
        axes[1, 2].set_title("6. Velocity-Time (Solid=Score, Dotted=Front)", fontsize=10, fontweight="bold")
        axes[1, 2].set_xlabel("Time (hr)")
        axes[1, 2].set_ylabel("Velocity (km/s)")
        axes[1, 2].set_ylim(0, 1400)
        axes[1, 2].grid(True, alpha=0.3)

        fig.suptitle(f"RET-D2 Tracking ({mname}) — {dname} | {ts} (Pair {pair_idx})", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.canvas.draw()
        w_px, h_px = fig.canvas.get_width_height()
        img = Image.frombuffer("RGBA", (w_px, h_px), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("RGB")
        frames_pil.append(img)
        plt.close(fig)

    frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:], duration=300, loop=0)


def render_comparison_6panel_gif(
    did: str, dname: str, det, vdata,
    pr_e2: np.ndarray, trk_e2: D2ContinuousTracker,
    pr_f1: np.ndarray, trk_f1: D2ContinuousTracker,
    frame_list: List[int], out_gif: Path,
):
    print(f"[{did}] Rendering E2 vs F1 Comparison 6-Panel GIF ({len(frame_list)} frames)...")
    sx, sy = det.geometry.sx, det.geometry.sy
    r_px = vdata["r_px"]
    vmax = max(float(np.nanpercentile(np.nan_to_num(pr_e2, nan=0.0), 99.5)), 5.0)

    frames_pil = []
    for fi in frame_list:
        fc = det.frame_cache[fi]
        ts, pair_idx = fc["timestamp"], fc["pair_idx"]
        fig, axes = plt.subplots(2, 3, figsize=(19, 11))

        axes[0, 0].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        axes[0, 0].set_title(f"1. Original RD (Pair {pair_idx})", fontsize=10, fontweight="bold")

        c_e2 = backproject_polar_to_rd(np.nan_to_num(pr_e2[fi], nan=0.0), r_px, sx, sy, valid_mask_2d=fc["val"])
        axes[0, 1].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        im1 = axes[0, 1].imshow(c_e2, cmap="inferno", origin="lower", extent=[0, 256, 0, 256], vmin=0, vmax=vmax, alpha=0.65)
        axes[0, 1].set_title("2. D1-E2 (F0) Evidence", fontsize=10, fontweight="bold")
        fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

        _draw_tracking_overlay(axes[0, 2], fc, trk_e2, fi, sx, sy)
        axes[0, 2].set_title("3. D1-E2 + D2 Tracking", fontsize=10, fontweight="bold")

        axes[1, 0].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        axes[1, 0].set_title(f"4. Original RD Reference (Pair {pair_idx})", fontsize=10, fontweight="bold")

        c_f1 = backproject_polar_to_rd(np.nan_to_num(pr_f1[fi], nan=0.0), r_px, sx, sy, valid_mask_2d=fc["val"])
        axes[1, 1].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        im2 = axes[1, 1].imshow(c_f1, cmap="inferno", origin="lower", extent=[0, 256, 0, 256], vmin=0, vmax=vmax, alpha=0.65)
        axes[1, 1].set_title("5. D1-F1 (tau=3h) Evidence", fontsize=10, fontweight="bold")
        fig.colorbar(im2, ax=axes[1, 1], fraction=0.046, pad=0.04)

        _draw_tracking_overlay(axes[1, 2], fc, trk_f1, fi, sx, sy)
        axes[1, 2].set_title("6. D1-F1 (tau=3h) + D2 Tracking", fontsize=10, fontweight="bold")

        fig.suptitle(f"D1-E2 vs D1-F1 Tracking Comparison — {dname} | {ts} (Pair {pair_idx})", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.canvas.draw()
        w_px, h_px = fig.canvas.get_width_height()
        img = Image.frombuffer("RGBA", (w_px, h_px), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("RGB")
        frames_pil.append(img)
        plt.close(fig)

    frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:], duration=300, loop=0)


def run_all():
    for base in [OUT_D2, OUT_D1F, OUT_CMP]:
        for sub in ["tables", "animations", "fronts", "kinematics", "runtime", "score_projections"]:
            (base / sub).mkdir(parents=True, exist_ok=True)

    obs_rows, sum_rows, rt_rows = [], [], []

    for dcfg in DATASETS:
        did, dname = dcfg["dataset_id"], dcfg["display_name"]
        print(f"\n=== [D1-F & D2] Processing {did}: {dname} ===")
        det = load_live_tracking_input(dcfg["detection_dir"])
        vdata = load_st0_volume(did)
        n_t, n_r, n_pa = vdata["vol_ev"].shape
        ts_unix, r_px, rsun_px = vdata["ts_unix_utc"], vdata["r_px"], vdata["rsun_px"]

        method_results: Dict[str, Any] = {}
        for mname, tau_hr, ext_hist in PRIMARY_METHODS:
            tracker = D2ContinuousTracker(rsun_px=rsun_px)
            pr_pos = np.full((n_t, n_pa, n_r), np.nan, dtype=np.float32)

            t_score_total, t_loc_total, t_trk_total = 0.0, 0.0, 0.0
            for t_idx in range(n_t):
                if t_idx % 25 == 0:
                    print(f"[{did}][{mname}] Frame {t_idx}/{n_t}...")
                t0 = time.time()
                if ext_hist:
                    win_idx, _ = get_extended_history_indices(ts_unix, t_idx, tau_hours=tau_hr, weight_tol=1e-3)
                else:
                    win_idx, _ = get_trailing_window_indices(ts_unix, t_idx, win_hours=6.0)
                vols = compute_d1f_volumes_at_t(
                    vdata["vol_ev"], vdata["vol_val"], r_px, ts_unix, t_idx, win_idx, V_GRID_KMS, rsun_px, tau_hours=tau_hr
                )
                t_score_total += time.time() - t0

                t1 = time.time()
                cands, proj = extract_cme_candidates_at_t(
                    vols["d_neff"], vols["n_valid"], vols["current_ev"], vols["current_val"],
                    V_GRID_KMS, r_px, t_idx, vdata["ts_str"][t_idx], n_eff_vol=vols["n_eff"],
                )
                pr_pos[t_idx] = proj["p_d_pos"]
                t_loc_total += time.time() - t1

                t2 = time.time()
                pair_idx = int(det.frame_cache[t_idx]["pair_idx"])
                tracker.step(t_idx, pair_idx, vdata["ts_str"][t_idx], float(ts_unix[t_idx]), cands, vols["current_ev"], vols["current_val"], r_px)
                t_trk_total += time.time() - t2

            t_anim0 = time.time()
            out_base = OUT_D2 if mname == "D1-E2_F0" else OUT_D1F
            render_6panel_tracking_gif(
                did, dname, mname, det, vdata, pr_pos, tracker, dcfg["anim_frames"],
                out_base / "animations" / f"{did}_{mname}_tracking_6panel.gif",
            )
            t_anim = time.time() - t_anim0
            peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

            rt_rows.append({
                "dataset_id": did, "method": mname, "n_frames": n_t,
                "score_sec": round(t_score_total, 2), "loc_sec": round(t_loc_total, 2),
                "track_sec": round(t_trk_total, 2), "anim_sec": round(t_anim, 2),
                "latency_ms_per_obs": round(1000.0 * (t_score_total + t_loc_total + t_trk_total) / n_t, 1),
                "peak_memory_mb": round(peak_mb, 2),
            })

            # Collect track summaries & per-observation records
            for s in tracker.summarize_tracks():
                sum_rows.append({"dataset_id": did, "method": mname, **s})

            for tid, trk in sorted(tracker.all_tracks.items()):
                kin = compute_track_kinematics(
                    [r.ts_unix for r in trk.history],
                    [r.r_front_rep_px for r in trk.history],
                    [r.is_observed for r in trk.history],
                    rsun_px,
                )
                for idx_r, r in enumerate(trk.history):
                    obs_rows.append({
                        "dataset_id": did, "method": mname, "track_id": tid,
                        "pair_idx": r.pair_idx, "timestamp": r.timestamp, "state": r.state,
                        "is_observed": r.is_observed, "cpa_deg": round(r.cpa_deg, 2),
                        "pa_start_deg": round(r.pa_start_deg, 2) if np.isfinite(r.pa_start_deg) else np.nan,
                        "pa_end_deg": round(r.pa_end_deg, 2) if np.isfinite(r.pa_end_deg) else np.nan,
                        "width_deg": round(r.width_deg, 2), "rep_r_px": round(r.rep_r_px, 2),
                        "r_front_cpa_px": round(r.r_front_cpa_px, 2) if np.isfinite(r.r_front_cpa_px) else np.nan,
                        "r_front_rep_px": round(r.r_front_rep_px, 2) if np.isfinite(r.r_front_rep_px) else np.nan,
                        "r_front_max_px": round(r.r_front_max_px, 2) if np.isfinite(r.r_front_max_px) else np.nan,
                        "v_score_kms": round(r.v_score_kms, 1),
                        "v_front_kms": round(kin["v_front_kms_series"][idx_r], 1) if np.isfinite(kin["v_front_kms_series"][idx_r]) else np.nan,
                        "v_fit_kms": round(kin["v_fit_kms"], 1) if np.isfinite(kin["v_fit_kms"]) else np.nan,
                        "peak_score": round(r.peak_score, 3), "integrated_score": round(r.integrated_score, 2),
                        "support_count": r.support_count, "n_eff": round(r.n_eff, 2),
                        "ambiguity": round(r.ambiguity, 3),
                    })

            method_results[mname] = (pr_pos, tracker)
            # Save intermediate checkpoint tables after each dataset+method
            pd.DataFrame(obs_rows).to_csv(OUT_CMP / "tables/d2_per_observation_tracks.csv", index=False)
            pd.DataFrame(sum_rows).to_csv(OUT_CMP / "tables/d2_track_summaries.csv", index=False)
            pd.DataFrame(rt_rows).to_csv(OUT_CMP / "runtime/d1f_d2_runtime_memory.csv", index=False)

        # Direct baseline-vs-decay comparison GIF
        pr_e2, trk_e2 = method_results["D1-E2_F0"]
        pr_f1, trk_f1 = method_results["D1-F1_tau3h"]
        render_comparison_6panel_gif(
            did, dname, det, vdata, pr_e2, trk_e2, pr_f1, trk_f1,
            dcfg["anim_frames"], OUT_CMP / "animations" / f"{did}_e2_vs_f1_comparison_6panel.gif",
        )

    # Decay parameter sweep on 20101212 across tau in {1.5, 3.0, 6.0, 12.0}h for F1 and F2
    print("\n=== [D1-F] Decay Parameter Sweep on 20101212 ===")
    v10 = load_st0_volume("20101212")
    det10 = load_live_tracking_input(DATASETS[0]["detection_dir"])
    sweep_rows = []
    for ext_hist, fam in [(False, "F1"), (True, "F2")]:
        for tau in [1.5, 3.0, 6.0, 12.0]:
            trk = D2ContinuousTracker(rsun_px=v10["rsun_px"])
            neff_list, t40_scores = [], []
            for ti in range(len(v10["ts_unix_utc"])):
                win, _ = get_extended_history_indices(v10["ts_unix_utc"], ti, tau_hours=tau, weight_tol=1e-3) if ext_hist else get_trailing_window_indices(v10["ts_unix_utc"], ti, 6.0)
                vols = compute_d1f_volumes_at_t(v10["vol_ev"], v10["vol_val"], v10["r_px"], v10["ts_unix_utc"], ti, win, V_GRID_KMS, v10["rsun_px"], tau_hours=tau)
                cands, _ = extract_cme_candidates_at_t(vols["d_neff"], vols["n_valid"], vols["current_ev"], vols["current_val"], V_GRID_KMS, v10["r_px"], ti, v10["ts_str"][ti], n_eff_vol=vols["n_eff"])
                trk.step(ti, int(det10.frame_cache[ti]["pair_idx"]), v10["ts_str"][ti], float(v10["ts_unix_utc"][ti]), cands, vols["current_ev"], vols["current_val"], v10["r_px"])
                if ti == 35:
                    t40_scores.append(float(np.nanmax(vols["d_neff"][107, :, 1:])))
                    neff_list.append(float(np.nanmax(vols["n_eff"][107, :, 1:])))
            sums = trk.summarize_tracks()
            ge2 = [s for s in sums if s["n_obs"] >= 2]
            sweep_rows.append({
                "family": fam, "tau_hours": tau, "half_life_hr": round(tau * np.log(2.0), 2),
                "n_tracks_total": len(sums), "n_tracks_ge2obs": len(ge2),
                "t40_pa107_d_neff": round(t40_scores[0], 3), "t40_max_n_eff": round(neff_list[0], 2),
            })
    pd.DataFrame(sweep_rows).to_csv(OUT_D1F / "tables/d1f_decay_sweep_20101212.csv", index=False)

    git_commit = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    manifest = {"experiment": "RET-D1-F & D2", "git_commit": git_commit, "v_grid_kms": [0.0, 2000.0, 20.0]}
    (OUT_CMP / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("\nRET-D1-F & D2 REAL-DATA PIPELINE COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    run_all()
