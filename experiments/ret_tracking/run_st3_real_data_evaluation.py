#!/usr/bin/env python3
"""RET-ST3: Full Real-Data Temporal Linking & Multi-Component Family Association."""

from __future__ import annotations

import json
import time
import tracemalloc
import sys
from datetime import datetime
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
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix
from experiments.ret_tracking.st3_family_engine import (
    associate_families,
    build_st3_surfaces,
    compute_family_compatibility,
    compute_temporal_surface_compatibility,
    link_temporal_surfaces,
)

ST0_VOL_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence/evidence_volumes"
ST2_TABLES = REPO_ROOT / "experiments/ret_tracking/results/ret_st2_cross_pa_association/tables"
OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st3_multi_surface_family"

DATASETS = [
    {
        "dataset_id": "20101212",
        "display_name": "2010-12-12 (Reference Benchmark)",
        "detection_dir": REPO_ROOT / "runs/integrated_general_63_detection",
        "anim_frames": list(range(28, 54)),
    },
    {
        "dataset_id": "20240503",
        "display_name": "2024-05-03 (Solar Max Precursor)",
        "detection_dir": REPO_ROOT / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "anim_frames": list(range(8, 36)),
    },
    {
        "dataset_id": "20240510",
        "display_name": "2024-05-10 (Solar Max Superstorm)",
        "detection_dir": REPO_ROOT / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "anim_frames": list(range(116, 138)),
    },
]

PALETTE = [
    "#00FFFF", "#00FF00", "#FF00FF", "#FFA500", "#FFFF00",
    "#1E90FF", "#FF69B4", "#7FFF00", "#FF4500", "#DA70D6",
    "#40E0D0", "#ADFF2F", "#FF1493", "#FFD700", "#00BFFF",
]
MARKERS = ["o", "s", "^", "D", "v", "P"]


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
        "ts_str_to_idx": {s: i for i, s in enumerate(ts_str)},
        "ts_dt": ts_dt,
        "ts_unix_utc": ts_unix_utc,
        "r_px": npz["r_bins_px"],
        "r_rs": npz["r_bins_rsun"],
        "rsun_px": float(meta["rsun_px"]),
    }


def render_3d_hierarchy(did: str, dname: str, vdata: Dict[str, Any], orig_surfs, linked_surfs, families, out_path: Path):
    fig = plt.figure(figsize=(22, 7))
    t_num = mdates.date2num(vdata["ts_dt"])
    t0 = t_num[0]
    rsun_px = vdata["rsun_px"]

    # 1. Original ST2 surfaces
    ax1 = fig.add_subplot(131, projection="3d")
    for idx, s in enumerate(orig_surfs[:20]):
        col = PALETTE[idx % len(PALETTE)]
        for p in sorted(s.pa_support):
            pts = sorted([(ti, r) for (ti, pa), r in s.r_by_t_pa.items() if pa == p])
            if pts:
                ax1.plot([(t_num[ti] - t0) * 24.0 for ti, _ in pts], [p] * len(pts), [r / rsun_px for _, r in pts], color=col, linewidth=1.2)
    ax1.set_title("1. Original ST2-C3 Surfaces (Top 20)", fontsize=11, fontweight="bold")
    ax1.set_xlabel("Time (hr)"); ax1.set_ylabel("PA (deg)"); ax1.set_zlabel("R ($R_\\odot$)")

    # 2. T2 Temporally Linked surfaces
    ax2 = fig.add_subplot(132, projection="3d")
    for idx, l in enumerate(linked_surfs[:20]):
        col = PALETTE[idx % len(PALETTE)]
        for p in sorted(l.pa_support):
            pts = sorted([(ti, r) for (ti, pa), r in l.r_by_t_pa.items() if pa == p])
            if pts:
                ax2.plot([(t_num[ti] - t0) * 24.0 for ti, _ in pts], [p] * len(pts), [r / rsun_px for _, r in pts], color=col, linewidth=1.2)
    ax2.set_title("2. T2 Temporally Linked Surfaces (Top 20)", fontsize=11, fontweight="bold")
    ax2.set_xlabel("Time (hr)"); ax2.set_ylabel("PA (deg)"); ax2.set_zlabel("R ($R_\\odot$)")

    # 3. F3 Families
    ax3 = fig.add_subplot(133, projection="3d")
    for idx, fam in enumerate(families[:15]):
        col = PALETTE[idx % len(PALETTE)]
        for c_i, l in enumerate(fam["member_surfaces"]):
            ls = "-" if c_i == 0 else "--"
            for p in sorted(l.pa_support):
                pts = sorted([(ti, r) for (ti, pa), r in l.r_by_t_pa.items() if pa == p])
                if pts:
                    ax3.plot([(t_num[ti] - t0) * 24.0 for ti, _ in pts], [p] * len(pts), [r / rsun_px for _, r in pts], color=col, linestyle=ls, linewidth=1.3)
        ax3.plot([], [], [], color=col, linewidth=2.5, label=f"{fam['family_id']} (k={fam['n_components']})")
    ax3.set_title("3. ST3-F3 Candidate Families (Top 15)", fontsize=11, fontweight="bold")
    ax3.set_xlabel("Time (hr)"); ax3.set_ylabel("PA (deg)"); ax3.set_zlabel("R ($R_\\odot$)")
    ax3.legend(loc="upper left", fontsize=7, ncol=2)

    fig.suptitle(f"RET-ST3 Hierarchical 3D Spatiotemporal Visualization — {dname}", fontsize=14, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_compatibility_diagnostics(did: str, dname: str, fam_edges: List[Dict[str, Any]], out_path: Path):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    if not fam_edges:
        fig.suptitle(f"No Family Edges for {did}")
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        return
    df_e = pd.DataFrame(fam_edges)

    # 1. Angular containment vs Temporal IoU
    sc1 = axes[0, 0].scatter(df_e["ang_containment"], df_e["t_iou"], c=df_e["ordering_consistency"], cmap="viridis", s=30, alpha=0.8)
    axes[0, 0].axvline(0.30, color="red", linestyle="--"); axes[0, 0].axhline(0.20, color="red", linestyle="--")
    axes[0, 0].set_title("1. Angular Containment vs Temporal IoU (Color=Ordering)", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlabel("Angular Containment"); axes[0, 0].set_ylabel("Temporal IoU")
    fig.colorbar(sc1, ax=axes[0, 0])

    # 2. Radial Ordering Consistency vs Median Separation
    sc2 = axes[0, 1].scatter(df_e["d_med_px"], df_e["ordering_consistency"], c=df_e["n_reversals"], cmap="coolwarm", s=30, alpha=0.8)
    axes[0, 1].axvline(6.0, color="red", linestyle="--"); axes[0, 1].axhline(0.85, color="red", linestyle="--")
    axes[0, 1].set_title("2. Radial Separation vs Ordering Consistency (Color=Reversals)", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Median Separation d_med (px)"); axes[0, 1].set_ylabel("Ordering Consistency")
    fig.colorbar(sc2, ax=axes[0, 1])

    # 3. Expansion Compatibility: dv_expansion vs observed dd/dt
    axes[1, 0].scatter(df_e["dv_expansion_kms"], df_e["dd_dt_px_hr"], c=df_e["ang_containment"], cmap="plasma", s=30, alpha=0.8)
    axes[1, 0].axvline(-50.0, color="red", linestyle="--"); axes[1, 0].axhline(0.0, color="gray", linestyle=":")
    axes[1, 0].set_title("3. Expansion Compatibility (v_outer - v_inner vs dd/dt)", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("dv_expansion (km/s)"); axes[1, 0].set_ylabel("Observed dd/dt (px/hr)")

    # 4. Origin Compatibility vs Evidence Between
    valid_o = df_e.dropna(subset=["dt_launch_2rsun_hr"])
    if len(valid_o) > 0:
        axes[1, 1].scatter(valid_o["dt_launch_2rsun_hr"], valid_o["ev_between_med"], c=valid_o["ordering_consistency"], cmap="viridis", s=30, alpha=0.8)
        axes[1, 1].axvline(4.5, color="red", linestyle="--")
    axes[1, 1].set_title("4. Inferred Launch Δt (2 R_sun) vs Evidence Between", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("|Δt_launch| at 2 R_sun (hr)"); axes[1, 1].set_ylabel("Median ST0 Evidence Between")

    fig.suptitle(f"RET-ST3 Multi-Component Compatibility Diagnostics — {dname} (N_pairs={len(df_e)})", fontsize=14, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def render_6panel_family_animation(did: str, dname: str, det, vdata: Dict[str, Any], orig_surfs, linked_surfs, families, frame_list: List[int], out_gif: Path):
    print(f"[{did}] Rendering 6-panel ST3 family animation ({len(frame_list)} frames)...")
    sx, sy = det.geometry.sx, det.geometry.sy
    rsun_px = vdata["rsun_px"]
    vol_ev = vdata["vol_ev"]
    r_rs = vdata["r_rs"]

    fam_colors = {fam["family_id"]: PALETTE[idx % len(PALETTE)] for idx, fam in enumerate(families[:15])}
    frames_pil = []

    for fi in frame_list:
        fc = det.frame_cache[fi]
        ts = fc["timestamp"]
        pair_idx = fc["pair_idx"]

        fig = plt.figure(figsize=(20, 11))
        gs = fig.add_gridspec(2, 3, hspace=0.26, wspace=0.18)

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

        # 3. Original ST2 Surfaces on RD
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        for idx, s in enumerate(orig_surfs[:15]):
            xs = [sx - r * np.sin(np.radians(p)) for (ti, p), r in s.r_by_t_pa.items() if ti == fi]
            ys = [sy + r * np.cos(np.radians(p)) for (ti, p), r in s.r_by_t_pa.items() if ti == fi]
            if xs:
                ax3.scatter(xs, ys, color=PALETTE[idx % len(PALETTE)], s=12, alpha=0.8)
        ax3.set_title("3. Original ST2-C3 Surfaces", fontsize=10, fontweight="bold")

        # 4. Temporally Linked T2 Surfaces on RD
        ax4 = fig.add_subplot(gs[1, 0])
        ax4.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        for idx, l in enumerate(linked_surfs[:15]):
            xs = [sx - r * np.sin(np.radians(p)) for (ti, p), r in l.r_by_t_pa.items() if ti == fi]
            ys = [sy + r * np.cos(np.radians(p)) for (ti, p), r in l.r_by_t_pa.items() if ti == fi]
            if xs:
                ax4.scatter(xs, ys, color=PALETTE[idx % len(PALETTE)], s=12, alpha=0.8)
        ax4.set_title("4. T2 Temporally Linked Surfaces", fontsize=10, fontweight="bold")

        # 5. ST3-F3 Family Grouping (Polar)
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.imshow(vol_ev[fi], origin="lower", aspect="auto", cmap="inferno", extent=[0, 360, r_rs[0], r_rs[-1]], vmin=0, vmax=4.0)
        for fam in families[:15]:
            col = fam_colors[fam["family_id"]]
            for c_i, l in enumerate(fam["member_surfaces"]):
                mk = MARKERS[c_i % len(MARKERS)]
                ps = [p for (ti, p) in l.r_by_t_pa if ti == fi]
                rs = [l.r_by_t_pa[(fi, p)] / rsun_px for p in ps]
                if ps:
                    ax5.scatter(ps, rs, color=col, marker=mk, s=16, edgecolors="black", linewidths=0.4)
        ax5.set_title("5. ST3-F3 Families (Polar, Shared Color / Distinct Marker)", fontsize=10, fontweight="bold")
        ax5.set_xlabel("PA (deg)"); ax5.set_ylabel("Radius ($R_\\odot$)")

        # 6. Final Family & Component Overlays on RD
        ax6 = fig.add_subplot(gs[1, 2])
        ax6.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        for fam in families[:12]:
            col = fam_colors[fam["family_id"]]
            for c_i, l in enumerate(fam["member_surfaces"]):
                mk = MARKERS[c_i % len(MARKERS)]
                pts = [(p, r) for (ti, p), r in l.r_by_t_pa.items() if ti == fi]
                if pts:
                    xs = [sx - r * np.sin(np.radians(p)) for p, r in pts]
                    ys = [sy + r * np.cos(np.radians(p)) for p, r in pts]
                    lbl = f"{fam['family_id']}(k={fam['n_components']})" if c_i == 0 else None
                    ax6.scatter(xs, ys, color=col, marker=mk, s=18, edgecolors="black", linewidths=0.4, label=lbl)
        ax6.set_title("6. ST3-F3 Family Overlays on North-Up RD", fontsize=10, fontweight="bold")
        if len(ax6.get_legend_handles_labels()[0]) > 0:
            ax6.legend(loc="upper right", fontsize=6.5, framealpha=0.75)

        fig.suptitle(f"RET-ST3 6-Panel Family Association — {dname} | Pair {pair_idx} ({ts.strftime('%Y-%m-%d %H:%M UTC')})", fontsize=13, fontweight="bold")
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames_pil.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(fig)

    frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:], duration=300, loop=0, optimize=True)
    print(f"[{did}] Saved 6-panel family animation to {out_gif}")


def render_focused_t40_family_animation(det, vdata: Dict[str, Any], families: List[Dict[str, Any]], out_gif: Path):
    print("[20101212] Rendering Focused T40 Family Animation...")
    # Locate family containing PA 105-115 during Pairs 34-40
    t40_fam = None
    for fam in families:
        pas_all = set().union(*(l.pa_support for l in fam["member_surfaces"]))
        if any(95 <= p <= 115 for p in pas_all) and fam["n_components"] >= 2:
            obs_all = set().union(*(l.obs_indices for l in fam["member_surfaces"]))
            if any(33 <= i <= 39 for i in obs_all):
                t40_fam = fam
                break
    if t40_fam is None:
        t40_fam = families[0]

    comps = t40_fam["member_surfaces"]
    outer_l = comps[0]
    inner_l = comps[1] if len(comps) > 1 else None

    sx, sy = det.geometry.sx, det.geometry.sy
    rsun_px = vdata["rsun_px"]
    vol_ev = vdata["vol_ev"]
    r_rs = vdata["r_rs"]
    ts_dt = vdata["ts_dt"]

    t40_frames = list(range(32, 43))
    sep_times, sep_drs = [], []
    if inner_l is not None:
        for fi in t40_frames:
            diffs = [
                outer_l.r_by_t_pa[(fi, p)] - inner_l.r_by_t_pa[(fi, p)]
                for p in range(90, 126)
                if (fi, p) in outer_l.r_by_t_pa and (fi, p) in inner_l.r_by_t_pa
            ]
            if diffs:
                sep_times.append(ts_dt[fi])
                sep_drs.append(float(np.median(diffs)) / rsun_px)

    t_all_num = mdates.date2num(ts_dt[30:46])
    T_m, R_m = np.meshgrid(t_all_num, r_rs)
    frames_pil = []

    for fi in t40_frames:
        fc = det.frame_cache[fi]
        ts = fc["timestamp"]
        pair_idx = fc["pair_idx"]

        fig = plt.figure(figsize=(20, 11))
        gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.22)

        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        ax1.set_title(f"1. Original RD | Pair {pair_idx}", fontsize=10, fontweight="bold")

        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        for l_obj, col, mk, lbl in [(outer_l, "cyan", "o", f"Outer ({outer_l.linked_id}, v={outer_l.v_mean_kms:.0f})"),
                                    (inner_l, "lime", "s", f"Inner ({inner_l.linked_id}, v={inner_l.v_mean_kms:.0f})" if inner_l else "")]:
            if l_obj is None:
                continue
            pts = [(p, r) for (ti, p), r in l_obj.r_by_t_pa.items() if ti == fi]
            if pts:
                ax2.scatter([sx - r * np.sin(np.radians(p)) for p, r in pts],
                            [sy + r * np.cos(np.radians(p)) for p, r in pts],
                            color=col, marker=mk, s=22, edgecolors="black", linewidths=0.5, label=lbl)
        ax2.set_title(f"2. Family {t40_fam['family_id']} Components on RD", fontsize=10, fontweight="bold")
        ax2.legend(loc="upper right", fontsize=7.5)

        ax3 = fig.add_subplot(gs[0, 2])
        ax3.pcolormesh(T_m, R_m, vol_ev[30:46, :, 107].T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)
        ax3.axvline(mdates.date2num(ts), color="white", linestyle="--", linewidth=1.5)
        for l_obj, col in [(outer_l, "cyan"), (inner_l, "lime")]:
            if l_obj is None:
                continue
            pts = sorted([(ti, r) for (ti, p), r in l_obj.r_by_t_pa.items() if p == 107])
            if pts:
                ax3.plot(mdates.date2num([ts_dt[ti] for ti, _ in pts]), [r / rsun_px for _, r in pts], "o-", color=col, linewidth=2.0, markersize=4)
        ax3.xaxis_date(); ax3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax3.set_title("3. PA 107° Time–Distance (Outer vs Inner)", fontsize=10, fontweight="bold")
        ax3.set_ylabel("Radius ($R_\\odot$)")

        ax4 = fig.add_subplot(gs[1, 0])
        if sep_times:
            ax4.plot(mdates.date2num(sep_times), sep_drs, "o-", color="navy", linewidth=2.0)
            ax4.axvline(mdates.date2num(ts), color="red", linestyle="--", linewidth=1.5)
            ax4.xaxis_date(); ax4.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax4.set_title("4. Observed Radial Separation $d(t)$", fontsize=10, fontweight="bold")
        ax4.set_ylabel("Separation ($R_\\odot$)"); ax4.grid(True, alpha=0.3)

        ax5 = fig.add_subplot(gs[1, 1])
        for l_obj, col, lbl in [(outer_l, "cyan", "Outer"), (inner_l, "lime", "Inner")]:
            if l_obj is None:
                continue
            # Local velocity across PA from member surfaces
            pa_vs = {}
            for ms in l_obj.member_surfaces:
                pa_vs.update(ms.v_by_pa)
            ps = sorted(pa_vs.keys())
            ax5.plot(ps, [pa_vs[p] for p in ps], "o-", color=col, markeredgecolor="black", label=lbl)
        ax5.set_title("5. Component Local Velocities Across PA", fontsize=10, fontweight="bold")
        ax5.set_xlabel("PA (deg)"); ax5.set_ylabel("Velocity (km/s)"); ax5.grid(True, alpha=0.3); ax5.legend(fontsize=8)

        ax6 = fig.add_subplot(gs[1, 2])
        ax6.axis("off")
        prov_txt = (
            f"Family ID: {t40_fam['family_id']}\n"
            f"Components: {t40_fam['n_components']}\n\n"
            f"Outer Linked ID: {outer_l.linked_id}\n"
            f"  ST2 Members: {', '.join(outer_l.member_surface_ids[:3])}\n"
            f"  PA Span: {min(outer_l.pa_support)}°–{max(outer_l.pa_support)}°\n"
            f"  Velocity: {outer_l.v_mean_kms:.1f} ± {outer_l.v_std_kms:.1f} km/s\n\n"
        )
        if inner_l:
            prov_txt += (
                f"Inner Linked ID: {inner_l.linked_id}\n"
                f"  ST2 Members: {', '.join(inner_l.member_surface_ids[:3])}\n"
                f"  PA Span: {min(inner_l.pa_support)}°–{max(inner_l.pa_support)}°\n"
                f"  Velocity: {inner_l.v_mean_kms:.1f} ± {inner_l.v_std_kms:.1f} km/s"
            )
        ax6.text(0.05, 0.9, prov_txt, fontsize=10, va="top", family="monospace",
                 bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.3))
        ax6.set_title("6. Hierarchical Provenance", fontsize=10, fontweight="bold")

        fig.suptitle(f"RET-ST3 Focused T40 Family Animation | Pair {pair_idx} ({ts.strftime('%Y-%m-%d %H:%M UTC')})", fontsize=13, fontweight="bold")
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames_pil.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(fig)

    frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:], duration=350, loop=0, optimize=True)
    print(f"[20101212] Saved Focused T40 Family animation to {out_gif}")


def main():
    for sub in ("synthetic_validation", "temporal_linking", "family_compatibility", "families", "animations", "diagnostics", "tables"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    sm_all = pd.read_csv(ST2_TABLES / "surface_membership.csv", dtype={"dataset_id": str})
    st_all = pd.read_csv(ST2_TABLES / "surface_trajectories.csv", dtype={"dataset_id": str})

    temp_summary_rows = []
    fam_summary_rows = []
    surf_map_rows = []
    fam_member_rows = []
    comp_traj_rows = []
    rad_sep_rows = []
    ambig_all_rows = []
    sens_rows = []
    runtime_rows = []

    for dspec in DATASETS:
        did = dspec["dataset_id"]
        print(f"\n{'='*75}\n[ST3] Processing {did}: {dspec['display_name']}\n{'='*75}")
        d_out = OUT_DIR / did
        d_out.mkdir(parents=True, exist_ok=True)

        tracemalloc.start()
        t0_proc = time.perf_counter()

        vdata = load_st0_volume(did)
        det = load_live_tracking_input(dspec["detection_dir"])

        sm_d = sm_all[sm_all["dataset_id"] == did]
        st_d = st_all[st_all["dataset_id"] == did]
        surfs = build_st3_surfaces(sm_d, st_d, vdata["ts_str_to_idx"], vdata["ts_unix_utc"])
        print(f"[{did}] Reconstructed {len(surfs)} ST2-C3 surfaces.")

        # ST3-A: Temporal fragmentation analysis
        temp_edges = []
        for i in range(len(surfs)):
            for j in range(i + 1, len(surfs)):
                if not (surfs[i].pa_support & surfs[j].pa_support):
                    continue
                te = compute_temporal_surface_compatibility(
                    surfs[i], surfs[j], vdata["vol_ev"], vdata["vol_val"],
                    vdata["r_px"], vdata["ts_unix_utc"], vdata["rsun_px"]
                )
                if te is not None:
                    temp_edges.append(te)
        pd.DataFrame(temp_edges).to_csv(OUT_DIR / f"temporal_linking/{did}_temporal_edges.csv", index=False)
        print(f"[{did}] Evaluated {len(temp_edges)} temporal surface compatibility pairs.")

        # ST3-B: Compare T0, T1, T2
        t2_linked = None
        for t_mode in ("T0", "T1", "T2"):
            l_surfs, acc_t, amb_t = link_temporal_surfaces(surfs, temp_edges, mode=t_mode)
            temp_summary_rows.append({
                "dataset_id": did,
                "t_mode": t_mode,
                "n_orig_surfaces": len(surfs),
                "n_linked_surfaces": len(l_surfs),
                "n_accepted_links": len(acc_t),
                "n_ambiguous_links": len(amb_t),
            })
            if t_mode == "T2":
                t2_linked = l_surfs
                for am in amb_t:
                    ambig_all_rows.append({"dataset_id": did, "stage": "temporal_linking", **am})

        for ls in t2_linked:
            for sid in ls.member_surface_ids:
                surf_map_rows.append({"dataset_id": did, "orig_surface_id": sid, "linked_surface_id": ls.linked_id})

        # ST3-C: Family compatibility on T2 linked surfaces
        fam_edges = []
        for i in range(len(t2_linked)):
            for j in range(i + 1, len(t2_linked)):
                if not (t2_linked[i].pa_support & t2_linked[j].pa_support):
                    continue
                fe = compute_family_compatibility(
                    t2_linked[i], t2_linked[j], vdata["ts_unix_utc"], vdata["rsun_px"],
                    vdata["vol_ev"], vdata["vol_val"], vdata["r_px"]
                )
                if fe is not None:
                    fam_edges.append(fe)
        pd.DataFrame(fam_edges).to_csv(OUT_DIR / f"family_compatibility/{did}_family_edges.csv", index=False)
        print(f"[{did}] Evaluated {len(fam_edges)} family compatibility pairs.")

        # ST3-D: Compare F0, F1, F2, F3
        f3_families = None
        for f_strat in ("F0", "F1", "F2", "F3"):
            fams, acc_f, amb_f = associate_families(t2_linked, fam_edges, strategy=f_strat)
            n_multi = sum(1 for f in fams if f["n_components"] >= 2)
            n_single = sum(1 for f in fams if f["n_components"] == 1)
            fam_summary_rows.append({
                "dataset_id": did,
                "f_strategy": f_strat,
                "n_linked_surfaces": len(t2_linked),
                "n_families": len(fams),
                "n_single_comp_families": n_single,
                "n_multi_comp_families": n_multi,
                "n_accepted_family_edges": len(acc_f),
                "n_ambiguous_edges": len(amb_f),
                "max_components_per_family": max(f["n_components"] for f in fams) if fams else 0,
            })
            if f_strat == "F3":
                f3_families = fams
                for am in amb_f:
                    ambig_all_rows.append({"dataset_id": did, "stage": "family_association", **am})

        # Sensitivity sweep on F3 tolerances
        for min_ac in (0.20, 0.30, 0.45):
            for max_dtl in (3.0, 4.5, 6.0):
                fs, _, _ = associate_families(t2_linked, fam_edges, strategy="F3", min_ang_contain=min_ac, max_dt_launch_hr=max_dtl)
                sens_rows.append({
                    "dataset_id": did, "min_ang_contain": min_ac, "max_dt_launch_hr": max_dtl,
                    "n_families": len(fs), "n_multi_comp": sum(1 for f in fs if f["n_components"] >= 2),
                })

        # Persist F3 family membership, trajectories, and radial separations
        for fam in f3_families:
            fam_member_rows.append({
                "dataset_id": did,
                "family_id": fam["family_id"],
                "n_components": fam["n_components"],
                "pa_min": fam["pa_min"],
                "pa_max": fam["pa_max"],
                "n_pas": fam["n_pas"],
                "v_list_kms_json": json.dumps(fam["v_list_kms"]),
                "member_linked_ids_json": json.dumps(fam["member_linked_ids"]),
                "max_score_c": fam["max_score_c"],
            })
            for ls in fam["member_surfaces"]:
                for (ti, p), r_val in ls.r_by_t_pa.items():
                    comp_traj_rows.append({
                        "dataset_id": did, "family_id": fam["family_id"],
                        "linked_id": ls.linked_id, "pa_deg": p,
                        "timestamp_utc": vdata["ts_str"][ti], "r_px": round(r_val, 2),
                        "v_kms": ls.v_mean_kms, "ev_intensity": round(ls.ev_by_t_pa[(ti, p)], 3),
                    })
            if fam["n_components"] >= 2:
                l0, l1 = fam["member_surfaces"][0], fam["member_surfaces"][1]
                for k in (set(l0.r_by_t_pa) & set(l1.r_by_t_pa)):
                    rad_sep_rows.append({
                        "dataset_id": did, "family_id": fam["family_id"],
                        "outer_id": l0.linked_id, "inner_id": l1.linked_id,
                        "timestamp_utc": vdata["ts_str"][k[0]], "pa_deg": k[1],
                        "d_px": round(l0.r_by_t_pa[k] - l1.r_by_t_pa[k], 2),
                    })

        # Visualizations
        render_3d_hierarchy(did, dspec["display_name"], vdata, surfs, t2_linked, f3_families, d_out / f"{did}_3d_hierarchy.png")
        render_compatibility_diagnostics(did, dspec["display_name"], fam_edges, OUT_DIR / f"diagnostics/{did}_compatibility_matrices.png")
        render_6panel_family_animation(did, dspec["display_name"], det, vdata, surfs, t2_linked, f3_families, dspec["anim_frames"], OUT_DIR / f"animations/{did}_st3_6panel.gif")
        if did == "20101212":
            render_focused_t40_family_animation(det, vdata, f3_families, OUT_DIR / "animations/20101212_t40_family.gif")

        elapsed_s = time.perf_counter() - t0_proc
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        runtime_rows.append({"dataset_id": did, "elapsed_sec": round(elapsed_s, 2), "peak_memory_mb": round(peak_mem / 1e6, 2)})

    pd.DataFrame(temp_summary_rows).to_csv(OUT_DIR / "tables/st3_temporal_linking_summary.csv", index=False)
    pd.DataFrame(fam_summary_rows).to_csv(OUT_DIR / "tables/st3_family_association_summary.csv", index=False)
    pd.DataFrame(surf_map_rows).to_csv(OUT_DIR / "tables/orig_surface_to_linked_surface.csv", index=False)
    pd.DataFrame(fam_member_rows).to_csv(OUT_DIR / "tables/family_membership.csv", index=False)
    pd.DataFrame(comp_traj_rows).to_csv(OUT_DIR / "tables/component_radial_trajectories.csv", index=False)
    pd.DataFrame(rad_sep_rows).to_csv(OUT_DIR / "tables/radial_separation_measurements.csv", index=False)
    pd.DataFrame(ambig_all_rows).to_csv(OUT_DIR / "tables/ambiguous_associations.csv", index=False)
    pd.DataFrame(sens_rows).to_csv(OUT_DIR / "tables/st3_sensitivity.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(OUT_DIR / "tables/st3_runtime_memory.csv", index=False)

    manifest = {
        "experiment": "RET-ST3",
        "description": "Temporal Surface Linking and Multi-Component CME Family Association",
        "timestamp": datetime.now().isoformat(),
        "datasets": [d["dataset_id"] for d in DATASETS],
        "temporal_modes": ["T0", "T1", "T2"],
        "family_strategies": ["F0", "F1", "F2", "F3"],
    }
    with open(OUT_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== ST3 Temporal Linking Summary ===")
    print(pd.DataFrame(temp_summary_rows).to_string(index=False))
    print("\n=== ST3 Family Association Summary ===")
    print(pd.DataFrame(fam_summary_rows).to_string(index=False))
    print("\n=== Runtime & Memory ===")
    print(pd.DataFrame(runtime_rows).to_string(index=False))
    print("\nRET-ST3 REAL-DATA EVALUATION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
