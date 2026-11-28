#!/usr/bin/env python3
"""RET-ST2: Full Real-Data Cross-PA Ridge Association & Surface Construction."""

from __future__ import annotations

import json
import time
import tracemalloc
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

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
from experiments.ret_tracking.st2_cross_pa_engine import (
    associate_surfaces,
    circular_pa_diff_deg,
    compute_cross_pa_compatibility,
    consolidate_within_pa_ridges,
    parse_utc_unix,
    reconstruct_hypothesis,
)

ST0_VOL_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence/evidence_volumes"
ST1_HYP_CSV = REPO_ROOT / "experiments/ret_tracking/results/ret_st1_velocity_aligned_integration/tables/st1_ridge_hypotheses_all_datasets.csv"
OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st2_cross_pa_association"

DATASETS = [
    {
        "dataset_id": "20101212",
        "display_name": "2010-12-12 (Reference Benchmark)",
        "detection_dir": REPO_ROOT / "runs/integrated_general_63_detection",
        "anim_frames": list(range(28, 54)),  # Covers T40, T41, T51
    },
    {
        "dataset_id": "20240503",
        "display_name": "2024-05-03 (Solar Max Precursor)",
        "detection_dir": REPO_ROOT / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "anim_frames": list(range(8, 36)),   # Covers Broad CME around Pair 17
    },
    {
        "dataset_id": "20240510",
        "display_name": "2024-05-10 (Solar Max Superstorm)",
        "detection_dir": REPO_ROOT / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "anim_frames": list(range(116, 138)), # Covers pre-gap + NE CME Frames 120-137
    },
]

SURFACE_COLORS = [
    "#00FFFF", "#00FF00", "#FF00FF", "#FFA500", "#FFFF00",
    "#1E90FF", "#FF69B4", "#7FFF00", "#FF4500", "#DA70D6",
    "#40E0D0", "#ADFF2F", "#FF1493", "#FFD700", "#00BFFF",
]


def load_st0_volume(did: str) -> Dict[str, Any]:
    npz = np.load(ST0_VOL_DIR / f"{did}_polar_evidence_volume.npz")
    meta = json.loads(str(npz["metadata_json"]))
    ts_str = [str(s) for s in npz["timestamps_str"]]
    ts_dt = [datetime.fromisoformat(s) for s in ts_str]
    ts_unix_utc = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    return {
        "meta": meta,
        "vol_ev": npz["volume_ev"],
        "vol_val": npz["volume_val"],
        "ts_str": ts_str,
        "ts_dt": ts_dt,
        "ts_unix_utc": ts_unix_utc,
        "r_px": npz["r_bins_px"],
        "r_rs": npz["r_bins_rsun"],
        "rsun_px": float(meta["rsun_px"]),
    }


def render_3d_surfaces(did: str, dname: str, vdata: Dict[str, Any], surfaces: List[Dict[str, Any]], out_path: Path, pa_filter=None, title_extra=""):
    fig = plt.figure(figsize=(14, 10))
    ax = fig.add_subplot(111, projection="3d")
    ts_dt = vdata["ts_dt"]
    t_num = mdates.date2num(ts_dt)
    t0 = t_num[0]
    rsun_px = vdata["rsun_px"]

    plotted = 0
    for s_idx, s in enumerate(surfaces[:20]):
        col = SURFACE_COLORS[s_idx % len(SURFACE_COLORS)]
        has_pts = False
        for r in s["ridges"]:
            if pa_filter is not None and not (pa_filter[0] <= r.pa_deg <= pa_filter[1]):
                continue
            obs = list(r.obs_indices)
            if not obs:
                continue
            has_pts = True
            t_hrs = [(t_num[i] - t0) * 24.0 for i in obs]
            pas = [r.pa_deg] * len(obs)
            r_rs_vals = [r.r_by_obs[i] / rsun_px for i in obs]
            ax.plot(t_hrs, pas, r_rs_vals, color=col, linewidth=1.6, alpha=0.85)
        if has_pts:
            plotted += 1
            ax.plot([], [], [], color=col, linewidth=2.5, label=f"{s['surface_id']} (PAs={s['n_pas']}, v={s['v_mean_kms']:.0f} km/s)")

    ax.set_xlabel("Elapsed Time (hours)", fontsize=10)
    ax.set_ylabel("Position Angle (deg)", fontsize=10)
    ax.set_zlabel("Radius ($R_\\odot$)", fontsize=10)
    ax.set_title(f"RET-ST2 3D Spatiotemporal Surfaces — {dname}{title_extra}", fontsize=13, fontweight="bold")
    if plotted > 0:
        ax.legend(loc="upper left", fontsize=7.5, ncol=2)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_surface_parameter_maps(did: str, dname: str, vdata: Dict[str, Any], surfaces: List[Dict[str, Any]], out_dir: Path):
    """Generates Time x PA support, radius, velocity, score maps for top C3 surfaces."""
    n_t = len(vdata["ts_dt"])
    rsun_px = vdata["rsun_px"]
    ts_dt = vdata["ts_dt"]
    t_num = mdates.date2num(ts_dt)

    # Track top surface index at each (t, PA) for support/radius/velocity/score maps
    surf_id_map = np.full((n_t, 360), np.nan)
    rad_map = np.full((n_t, 360), np.nan)
    vel_map = np.full((n_t, 360), np.nan)
    score_map = np.full((n_t, 360), np.nan)

    # Fill in reverse order so highest-ranked surfaces take visual priority where overlapping
    for s_idx in range(min(len(surfaces), 15) - 1, -1, -1):
        s = surfaces[s_idx]
        for r in s["ridges"]:
            for ti in r.obs_indices:
                surf_id_map[ti, r.pa_deg] = s_idx + 1
                rad_map[ti, r.pa_deg] = r.r_by_obs[ti] / rsun_px
                vel_map[ti, r.pa_deg] = r.v_kms
                score_map[ti, r.pa_deg] = r.score_c

    fig, axes = plt.subplots(2, 2, figsize=(20, 12), sharex=True, sharey=True)
    T_m, PA_m = np.meshgrid(t_num, np.arange(360))

    panels = [
        (axes[0, 0], surf_id_map, "tab20", "1. Surface ID Support (Top 15 C3 Surfaces)"),
        (axes[0, 1], rad_map, "viridis", "2. Surface Radial Position ($R_\\odot$)"),
        (axes[1, 0], vel_map, "plasma", "3. Local Propagation Velocity (km/s)"),
        (axes[1, 1], score_map, "inferno", "4. Ridge ST1-C Score"),
    ]
    for ax, arr, cmap, title in panels:
        im = ax.pcolormesh(T_m, PA_m, arr.T, shading="nearest", cmap=cmap)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_ylabel("Position Angle (deg)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for ax in axes[1, :]:
        ax.xaxis_date()
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax.set_xlabel("Observation Time (UTC)")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    fig.suptitle(f"RET-ST2 Time × PA Surface Parameter Maps — {dname}", fontsize=14, fontweight="bold")
    fig.savefig(out_dir / f"{did}_surface_parameter_maps.png", dpi=150)
    plt.close(fig)


def render_6panel_animation(did: str, dname: str, det, vdata: Dict[str, Any], hyps, ridges, surfaces, frame_list: List[int], out_gif: Path):
    """Generates synchronized 6-panel RD projection animation."""
    print(f"[{did}] Rendering 6-panel animation ({len(frame_list)} frames)...")
    sx, sy = det.geometry.sx, det.geometry.sy
    rsun_px = vdata["rsun_px"]
    vol_ev = vdata["vol_ev"]
    r_rs = vdata["r_rs"]

    # Pre-index by frame
    hyps_by_t: Dict[int, List[Any]] = {}
    for h in hyps:
        for fi in h.obs_indices:
            hyps_by_t.setdefault(fi, []).append(h)

    ridges_by_t: Dict[int, List[Any]] = {}
    for r in ridges:
        for fi in r.obs_indices:
            ridges_by_t.setdefault(fi, []).append(r)

    # Surface lookup for top 15 surfaces
    surf_colors_map = {s["surface_id"]: SURFACE_COLORS[idx % len(SURFACE_COLORS)] for idx, s in enumerate(surfaces[:15])}

    frames_pil = []
    for fi in frame_list:
        fc = det.frame_cache[fi]
        ts = fc["timestamp"]
        pair_idx = fc["pair_idx"]

        fig = plt.figure(figsize=(20, 11))
        gs = fig.add_gridspec(2, 3, hspace=0.25, wspace=0.18)

        # 1. Original RD
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        ax1.plot(sx, sy, "y+", markersize=8)
        ax1.set_title(f"1. North-Up RD (Pair {pair_idx})", fontsize=10, fontweight="bold")

        # 2. Polar Evidence
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(vol_ev[fi], origin="lower", aspect="auto", cmap="inferno", extent=[0, 360, r_rs[0], r_rs[-1]], vmin=0, vmax=4.0)
        ax2.set_title("2. Polar Evidence $E(r, \\theta)$", fontsize=10, fontweight="bold")
        ax2.set_ylabel("Radius ($R_\\odot$)")

        # 3. Independent ST1 Ridge Projections on RD
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        h_list = hyps_by_t.get(fi, [])
        if h_list:
            xs = [sx - h.r_by_obs[fi] * np.sin(np.radians(h.pa_deg)) for h in h_list]
            ys = [sy + h.r_by_obs[fi] * np.cos(np.radians(h.pa_deg)) for h in h_list]
            ax3.scatter(xs, ys, c="orange", s=10, alpha=0.6)
        ax3.set_title(f"3. Independent ST1 Hypotheses (N={len(h_list)})", fontsize=10, fontweight="bold")

        # 4. Consolidated Within-PA Ridges on RD
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        r_list = ridges_by_t.get(fi, [])
        if r_list:
            xs = [sx - r.r_by_obs[fi] * np.sin(np.radians(r.pa_deg)) for r in r_list]
            ys = [sy + r.r_by_obs[fi] * np.cos(np.radians(r.pa_deg)) for r in r_list]
            ax4.scatter(xs, ys, c="yellow", s=14, alpha=0.8)
        ax4.set_title(f"4. Within-PA Consolidated Ridges (N={len(r_list)})", fontsize=10, fontweight="bold")

        # 5. Associated Surfaces in Polar Coordinates
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.imshow(vol_ev[fi], origin="lower", aspect="auto", cmap="inferno", extent=[0, 360, r_rs[0], r_rs[-1]], vmin=0, vmax=4.0)
        for s in surfaces[:15]:
            if s["n_pas"] < 2:
                continue
            col = surf_colors_map[s["surface_id"]]
            s_pas, s_rs = [], []
            for r in s["ridges"]:
                if fi in r.r_by_obs:
                    s_pas.append(r.pa_deg)
                    s_rs.append(r.r_by_obs[fi] / rsun_px)
            if s_pas:
                ax5.scatter(s_pas, s_rs, color=col, s=16, edgecolors="black", linewidths=0.4)
        ax5.set_title("5. Cross-PA Associated Surfaces (Polar)", fontsize=10, fontweight="bold")
        ax5.set_xlabel("Position Angle (deg)")
        ax5.set_ylabel("Radius ($R_\\odot$)")

        # 6. Associated Surfaces Projected onto RD
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        for s in surfaces[:15]:
            if s["n_pas"] < 2:
                continue
            col = surf_colors_map[s["surface_id"]]
            xs, ys = [], []
            for r in s["ridges"]:
                if fi in r.r_by_obs:
                    rk = r.r_by_obs[fi]
                    xs.append(sx - rk * np.sin(np.radians(r.pa_deg)))
                    ys.append(sy + rk * np.cos(np.radians(r.pa_deg)))
            if xs:
                ax6.scatter(xs, ys, color=col, s=18, edgecolors="black", linewidths=0.4, label=s["surface_id"])
        ax6.set_title("6. Associated Surfaces on North-Up RD", fontsize=10, fontweight="bold")

        fig.suptitle(f"RET-ST2 Synchronized 6-Panel Verification — {dname} | Pair {pair_idx} ({ts.strftime('%Y-%m-%d %H:%M UTC')})", fontsize=13, fontweight="bold")
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames_pil.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(fig)

    frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:], duration=300, loop=0, optimize=True)
    print(f"[{did}] Saved 6-panel animation to {out_gif}")


def render_focused_t40_animation(det, vdata: Dict[str, Any], surfaces: List[Dict[str, Any]], out_gif: Path):
    """Generates focused T40 high-resolution animation comparing faster outer & slower inner surfaces."""
    print("[20101212] Rendering Focused T40 Outer vs Inner Animation...")
    # Find surfaces in PA [90, 125] active during Pairs 34-40 (indices 33..39)
    t40_surfs = []
    for s in surfaces:
        pas_in_t40 = [p for p in s["pa_list"] if 90 <= p <= 125]
        obs_in_t40 = [i for i in s["obs_indices"] if 33 <= i <= 42]
        if len(pas_in_t40) >= 3 and len(obs_in_t40) >= 4:
            t40_surfs.append(s)

    # Sort by mean radius at frame 35 (Pair 36) without hardcoding velocity
    def mean_r_at_35(s):
        rs = [r.r_by_obs[35] for r in s["ridges"] if 35 in r.r_by_obs and 90 <= r.pa_deg <= 125]
        return float(np.mean(rs)) if rs else 0.0

    t40_surfs.sort(key=mean_r_at_35, reverse=True)
    outer_s = t40_surfs[0] if len(t40_surfs) >= 1 else None
    inner_s = t40_surfs[1] if len(t40_surfs) >= 2 else None

    sx, sy = det.geometry.sx, det.geometry.sy
    rsun_px = vdata["rsun_px"]
    vol_ev = vdata["vol_ev"]
    r_rs = vdata["r_rs"]
    ts_dt = vdata["ts_dt"]

    # Compute separation dr(t) across frames 33..41
    t40_frames = list(range(32, 43))
    sep_times, sep_drs = [], []
    if outer_s and inner_s:
        out_by_t_pa = {(ti, r.pa_deg): r.r_by_obs[ti] for r in outer_s["ridges"] for ti in r.obs_indices}
        in_by_t_pa = {(ti, r.pa_deg): r.r_by_obs[ti] for r in inner_s["ridges"] for ti in r.obs_indices}
        for fi in t40_frames:
            diffs = [out_by_t_pa[(fi, p)] - in_by_t_pa[(fi, p)] for p in range(90, 126) if (fi, p) in out_by_t_pa and (fi, p) in in_by_t_pa]
            if diffs:
                sep_times.append(ts_dt[fi])
                sep_drs.append(float(np.median(diffs)) / rsun_px)

    frames_pil = []
    t_all_num = mdates.date2num(ts_dt[30:46])
    T_m, R_m = np.meshgrid(t_all_num, r_rs)

    for fi in t40_frames:
        fc = det.frame_cache[fi]
        ts = fc["timestamp"]
        pair_idx = fc["pair_idx"]

        fig = plt.figure(figsize=(20, 11))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.22)

        # 1. Original RD without overlays
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        ax1.set_title(f"1. Original RD (No Overlays) | Pair {pair_idx}", fontsize=10, fontweight="bold")

        # 2. Original RD with Outer & Inner Surface Overlays
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        for s_obj, col, lbl in [(outer_s, "cyan", "Faster Outer"), (inner_s, "lime", "Slower Inner")]:
            if s_obj is None:
                continue
            xs = [sx - r.r_by_obs[fi] * np.sin(np.radians(r.pa_deg)) for r in s_obj["ridges"] if fi in r.r_by_obs]
            ys = [sy + r.r_by_obs[fi] * np.cos(np.radians(r.pa_deg)) for r in s_obj["ridges"] if fi in r.r_by_obs]
            if xs:
                ax2.scatter(xs, ys, color=col, s=22, edgecolors="black", linewidths=0.5, label=f"{lbl} ({s_obj['surface_id']})")
        ax2.set_title("2. RD with Outer & Inner T40 Surfaces", fontsize=10, fontweight="bold")
        ax2.legend(loc="upper right", fontsize=8)

        # 3. Polar Evidence
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(vol_ev[fi], origin="lower", aspect="auto", cmap="inferno", extent=[0, 360, r_rs[0], r_rs[-1]], vmin=0, vmax=4.0)
        ax3.set_xlim(60, 150)
        for s_obj, col in [(outer_s, "cyan"), (inner_s, "lime")]:
            if s_obj is None:
                continue
            ps = [r.pa_deg for r in s_obj["ridges"] if fi in r.r_by_obs]
            rs = [r.r_by_obs[fi] / rsun_px for r in s_obj["ridges"] if fi in r.r_by_obs]
            if ps:
                ax3.scatter(ps, rs, color=col, s=20, edgecolors="black", linewidths=0.4)
        ax3.set_title("3. Polar Evidence (PA 60°–150°)", fontsize=10, fontweight="bold")
        ax3.set_ylabel("Radius ($R_\\odot$)")

        # 4. Representative PA 107 Time-Distance Map
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.pcolormesh(T_m, R_m, vol_ev[30:46, :, 107].T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)
        ax4.axvline(mdates.date2num(ts), color="white", linestyle="--", linewidth=1.5)
        for s_obj, col in [(outer_s, "cyan"), (inner_s, "lime")]:
            if s_obj is None:
                continue
            for r in s_obj["ridges"]:
                if r.pa_deg == 107:
                    obs = list(r.obs_indices)
                    ax4.plot(mdates.date2num([ts_dt[i] for i in obs]), [r.r_by_obs[i] / rsun_px for i in obs], "o-", color=col, linewidth=2.0, markersize=4)
        ax4.xaxis_date()
        ax4.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax4.set_title("4. Time–Distance PA 107° (Outer vs Inner)", fontsize=10, fontweight="bold")
        ax4.set_ylabel("Radius ($R_\\odot$)")

        # 5. Radial Separation Over Time
        ax5 = fig.add_subplot(gs[1, 1])
        if sep_times:
            ax5.plot(mdates.date2num(sep_times), sep_drs, "o-", color="navy", linewidth=2.0)
            ax5.axvline(mdates.date2num(ts), color="red", linestyle="--", linewidth=1.5)
            ax5.xaxis_date()
            ax5.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax5.set_title("5. Radial Separation $d_r(t)$ (Outer - Inner)", fontsize=10, fontweight="bold")
        ax5.set_ylabel("Separation ($R_\\odot$)")
        ax5.grid(True, alpha=0.3)

        # 6. Local Velocity Profile Across PA
        ax6 = fig.add_subplot(gs[1, 2])
        for s_obj, col, lbl in [(outer_s, "cyan", "Outer"), (inner_s, "lime", "Inner")]:
            if s_obj is None:
                continue
            rs_sorted = sorted(s_obj["ridges"], key=lambda x: x.pa_deg)
            ax6.plot([r.pa_deg for r in rs_sorted], [r.v_kms for r in rs_sorted], "o-", color=col, markeredgecolor="black", label=lbl)
        ax6.set_title("6. Local Velocity Profile Across PA", fontsize=10, fontweight="bold")
        ax6.set_xlabel("Position Angle (deg)")
        ax6.set_ylabel("Velocity (km/s)")
        ax6.grid(True, alpha=0.3)
        ax6.legend(fontsize=8)

        fig.suptitle(f"RET-ST2 Focused T40 Outer vs Inner Surface Animation | Pair {pair_idx} ({ts.strftime('%Y-%m-%d %H:%M UTC')})", fontsize=13, fontweight="bold")
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames_pil.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(fig)

    frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:], duration=350, loop=0, optimize=True)
    print(f"[20101212] Saved Focused T40 animation to {out_gif}")


def main():
    for sub in ("within_pa_consolidation", "cross_pa_compatibility", "surfaces", "animations", "diagnostics", "tables"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    hyp_df_all = pd.read_csv(ST1_HYP_CSV, dtype={"dataset_id": str})

    all_mapping_rows = []
    all_within_metrics = []
    all_sens_rows = []
    all_quant_summary = []
    all_surf_members = []
    all_surf_traj = []
    runtime_rows = []

    for dspec in DATASETS:
        did = dspec["dataset_id"]
        print(f"\n{'='*75}\n[ST2] Processing {did}: {dspec['display_name']}\n{'='*75}")
        d_out = OUT_DIR / did
        d_out.mkdir(parents=True, exist_ok=True)

        tracemalloc.start()
        t_start_proc = time.perf_counter()

        vdata = load_st0_volume(did)
        det = load_live_tracking_input(dspec["detection_dir"])

        # Reconstruct all outward ST1 hypotheses
        sub_df = hyp_df_all[(hyp_df_all["dataset_id"] == did) & (hyp_df_all["direction_class"] == "outward")].reset_index(drop=True)
        hyps = [
            reconstruct_hypothesis(
                idx + 1, row.to_dict(), vdata["ts_unix_utc"],
                vdata["vol_ev"], vdata["vol_val"], vdata["r_px"], vdata["rsun_px"]
            )
            for idx, row in sub_df.iterrows()
        ]
        print(f"[{did}] Reconstructed {len(hyps)} outward ST1 hypotheses.")

        # Exact duplicate comparison + sensitivity sweep
        exact_ridges, _, _ = consolidate_within_pa_ridges(hyps, vdata["ts_unix_utc"], vdata["rsun_px"], mode="exact_duplicate")
        for tau_r in (4.0, 6.0, 8.0):
            for tau_v in (60.0, 80.0, 120.0):
                r_sens, _, _ = consolidate_within_pa_ridges(hyps, vdata["ts_unix_utc"], vdata["rsun_px"], mode="trajectory_overlap", tau_r_px=tau_r, tau_v_kms=tau_v)
                all_sens_rows.append({"dataset_id": did, "tau_r_px": tau_r, "tau_v_kms": tau_v, "n_orig_hyps": len(hyps), "n_exact_dedup": len(exact_ridges), "n_consolidated_ridges": len(r_sens)})

        # Primary consolidation (tau_r=6.0 px, tau_v=80.0 km/s)
        ridges, map_rows, pair_rows = consolidate_within_pa_ridges(hyps, vdata["ts_unix_utc"], vdata["rsun_px"], mode="trajectory_overlap", tau_r_px=6.0, tau_v_kms=80.0)
        all_mapping_rows.extend(map_rows)
        for pr in pair_rows:
            pr["dataset_id"] = did
        all_within_metrics.extend(pair_rows)
        print(f"[{did}] Within-PA consolidation: {len(hyps)} -> {len(ridges)} ridges (exact dedup: {len(exact_ridges)}).")

        # ST2-B: Cross-PA compatibility at native 1-deg adjacency (and record 2-deg diagnostics)
        by_pa: Dict[int, List[Any]] = {}
        for r in ridges:
            by_pa.setdefault(r.pa_deg, []).append(r)

        cand_edges = []
        for pa in range(360):
            r_cur = by_pa.get(pa, [])
            r_nxt = by_pa.get((pa + 1) % 360, [])
            for ri in r_cur:
                for rj in r_nxt:
                    e = compute_cross_pa_compatibility(ri, rj, vdata["vol_ev"], vdata["vol_val"], vdata["r_px"], vdata["ts_unix_utc"])
                    if e is not None:
                        cand_edges.append(e)
        pd.DataFrame(cand_edges).to_csv(OUT_DIR / f"cross_pa_compatibility/{did}_cross_pa_edges.csv", index=False)
        print(f"[{did}] Evaluated {len(cand_edges)} candidate native 1-deg cross-PA edges.")

        # ST2-C: Compare C1, C2, C3
        c3_surfaces = None
        for strat in ("C1", "C2", "C3"):
            surfs, acc_edges = associate_surfaces(ridges, cand_edges, strategy=strat, prevent_same_pa_conflict=True)
            multi_pa_surfs = [s for s in surfs if s["n_pas"] >= 2]
            pa_spans = [s["n_pas"] for s in multi_pa_surfs]
            durs = [
                (vdata["ts_unix_utc"][max(s["obs_indices"])] - vdata["ts_unix_utc"][min(s["obs_indices"])]) / 3600.0
                for s in multi_pa_surfs if s["obs_indices"]
            ]
            v_stds = [s["v_std_kms"] for s in multi_pa_surfs]
            n_gaps = sum(len(s["pa_gaps"]) for s in multi_pa_surfs)
            all_quant_summary.append({
                "dataset_id": did,
                "strategy": strat,
                "n_orig_outward_hyps": len(hyps),
                "n_exact_dedup_ridges": len(exact_ridges),
                "n_consolidated_ridges": len(ridges),
                "n_cand_edges_1deg": len(cand_edges),
                "n_accepted_edges": len(acc_edges),
                "n_total_surfaces": len(surfs),
                "n_multi_pa_surfaces_ge2": len(multi_pa_surfs),
                "max_pa_span": int(max(pa_spans)) if pa_spans else 0,
                "median_pa_span": round(float(np.median(pa_spans)), 1) if pa_spans else 0.0,
                "median_duration_hr": round(float(np.median(durs)), 2) if durs else 0.0,
                "median_v_std_kms": round(float(np.median(v_stds)), 1) if v_stds else 0.0,
                "total_pa_gaps": n_gaps,
            })
            if strat == "C3":
                c3_surfaces = surfs

        # Store C3 surface membership & trajectories
        for s in c3_surfaces:
            if s["n_pas"] < 2:
                continue
            all_surf_members.append({
                "dataset_id": did,
                "surface_id": s["surface_id"],
                "n_ridges": s["n_ridges"],
                "n_pas": s["n_pas"],
                "pa_min": s["pa_min"],
                "pa_max": s["pa_max"],
                "v_mean_kms": s["v_mean_kms"],
                "v_std_kms": s["v_std_kms"],
                "max_score_c": s["max_score_c"],
                "member_ridge_ids_json": json.dumps(s["member_ridge_ids"]),
                "orig_hyp_ids_json": json.dumps(s["orig_hyp_ids"]),
            })
            for r in s["ridges"]:
                for ti in r.obs_indices:
                    all_surf_traj.append({
                        "dataset_id": did,
                        "surface_id": s["surface_id"],
                        "ridge_id": r.ridge_id,
                        "pa_deg": r.pa_deg,
                        "timestamp_utc": vdata["ts_str"][ti],
                        "r_px": round(r.r_by_obs[ti], 2),
                        "r_rsun": round(r.r_by_obs[ti] / vdata["rsun_px"], 3),
                        "v_kms": r.v_kms,
                        "ev_intensity": round(r.ev_by_obs[ti], 3),
                    })

        # Visualizations
        render_3d_surfaces(did, dspec["display_name"], vdata, c3_surfaces, d_out / f"{did}_3d_surfaces.png")
        if did == "20101212":
            render_3d_surfaces(did, dspec["display_name"], vdata, c3_surfaces, d_out / "20101212_t40_3d_surfaces.png", pa_filter=(85, 130), title_extra=" (Focused T40 PA 85°–130°)")
            render_focused_t40_animation(det, vdata, c3_surfaces, OUT_DIR / "animations/20101212_t40_outer_vs_inner.gif")

        render_surface_parameter_maps(did, dspec["display_name"], vdata, c3_surfaces, d_out)
        render_6panel_animation(did, dspec["display_name"], det, vdata, hyps, ridges, c3_surfaces, dspec["anim_frames"], OUT_DIR / f"animations/{did}_st2_6panel.gif")

        elapsed_s = time.perf_counter() - t_start_proc
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        runtime_rows.append({"dataset_id": did, "elapsed_sec": round(elapsed_s, 2), "peak_memory_mb": round(peak_mem / 1e6, 2)})

    pd.DataFrame(all_mapping_rows).to_csv(OUT_DIR / "tables/orig_hyp_to_consolidated_ridge.csv", index=False)
    pd.DataFrame(all_within_metrics).to_csv(OUT_DIR / "tables/within_pa_compatibility_metrics.csv", index=False)
    pd.DataFrame(all_sens_rows).to_csv(OUT_DIR / "tables/within_pa_consolidation_sensitivity.csv", index=False)
    pd.DataFrame(all_quant_summary).to_csv(OUT_DIR / "tables/st2_quantitative_summary.csv", index=False)
    pd.DataFrame(all_surf_members).to_csv(OUT_DIR / "tables/surface_membership.csv", index=False)
    pd.DataFrame(all_surf_traj).to_csv(OUT_DIR / "tables/surface_trajectories.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(OUT_DIR / "tables/st2_runtime_memory.csv", index=False)

    manifest = {
        "experiment": "RET-ST2",
        "description": "Cross-PA Ridge Association and Spatiotemporal Surface Construction",
        "timestamp": datetime.now().isoformat(),
        "datasets": [d["dataset_id"] for d in DATASETS],
        "strategies_evaluated": ["C1", "C2", "C3"],
    }
    with open(OUT_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== ST2 Quantitative Summary ===")
    print(pd.DataFrame(all_quant_summary).to_string(index=False))
    print("\n=== Runtime & Memory ===")
    print(pd.DataFrame(runtime_rows).to_string(index=False))
    print("\nRET-ST2 REAL-DATA EVALUATION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
