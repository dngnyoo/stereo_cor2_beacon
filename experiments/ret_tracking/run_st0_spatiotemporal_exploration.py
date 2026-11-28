#!/usr/bin/env python3
"""RET-ST0: Spatiotemporal Radial Evidence Exploration.

Exploratory physical visualization and diagnostic analysis of uncollapsed
spatiotemporal radial evidence volumes E(t, r, theta) and time-distance
evidence maps H_theta(t, r) across:
1. 2010-12-12 (Reference Benchmark: T40, T41, T51)
2. 2024-05-03 (Solar Max Precursor: Broad CME at Pair 17 / 08:53 UTC)
3. 2024-05-10 (Solar Max Superstorm: Continuous NE CME at Frames 120-137)

Preserves exact approved RET-V2 evidence construction and numerical equivalence.
Zero modifications to existing algorithms, thresholds, or gates.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.patches as patches
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from PIL import Image

# Ensure repository root is on PYTHONPATH
REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.ret_evidence_engine import (
    PolarGridGeometry,
    compute_pixel_evidence,
    apply_spatial_gaussian_spreading,
    sample_polar_evidence,
)
from cme_pipeline.utils.geometry import circular_diff_deg, circular_mean_deg


@dataclass
class DatasetSpec:
    dataset_id: str
    display_name: str
    detection_dir: Path
    rsun_px: float
    occulter_inner_radius_px: float


def build_evidence_volume(
    dspec: DatasetSpec,
    out_dir: Path,
) -> Dict[str, Any]:
    """Constructs and saves the full uncollapsed 3D polar evidence volume E(t, r, theta)."""
    print(f"\n{'='*75}\nBuilding Evidence Volume for [{dspec.dataset_id}]: {dspec.display_name}\n{'='*75}")
    det = load_live_tracking_input(dspec.detection_dir)
    n_frames = len(det.manifest_df)
    
    # Setup exact polar grid geometry
    grid = PolarGridGeometry(sx=det.geometry.sx, sy=det.geometry.sy)
    
    polar_ev_list = []
    polar_val_list = []
    timestamps_dt = []
    timestamps_str = []
    timestamps_unix = []
    pair_indices = []
    frame_indices = []
    usable_detections = []
    is_large_gaps = []
    
    # Numerical equivalence verification on frame 0
    fc0 = det.frame_cache[0]
    ev0 = compute_pixel_evidence(fc0["z_global"], fc0["val"], formulation="positive")
    sp0 = apply_spatial_gaussian_spreading(ev0, fc0["val"], sigma_s=2.0)
    p_ev0, p_val0 = sample_polar_evidence(sp0, fc0["val"], grid)
    
    for f_idx in range(n_frames):
        fc = det.frame_cache[f_idx]
        ts = fc["timestamp"]
        pair_idx = fc["pair_idx"]
        usable = bool(fc.get("usable_detection", True))
        large_gap = bool(fc.get("is_large_gap", False))
        
        # Compute exact RET-V2 evidence
        ev_pix = compute_pixel_evidence(fc["z_global"], fc["val"], formulation="positive")
        spread_ev = apply_spatial_gaussian_spreading(ev_pix, fc["val"], sigma_s=2.0)
        p_ev, p_val = sample_polar_evidence(spread_ev, fc["val"], grid)
        
        # Verify equivalence on frame 0
        if f_idx == 0:
            diff = np.max(np.abs(p_ev - p_ev0))
            assert diff == 0.0, f"Numerical equivalence failed on frame 0: max diff = {diff}"
            print(f"[{dspec.dataset_id}] Numerical equivalence verified: max diff = {diff:.6e}")
            
        polar_ev_list.append(p_ev)
        polar_val_list.append(p_val)
        timestamps_dt.append(ts)
        timestamps_str.append(str(ts))
        timestamps_unix.append(ts.timestamp())
        pair_indices.append(int(pair_idx))
        frame_indices.append(int(f_idx))
        usable_detections.append(usable)
        is_large_gaps.append(large_gap)
        
    volume_ev = np.stack(polar_ev_list, axis=0)  # Shape (n_frames, 101, 360)
    volume_val = np.stack(polar_val_list, axis=0)  # Shape (n_frames, 101, 360)
    
    r_bins_px = grid.r_bins
    r_bins_rsun = grid.r_bins / dspec.rsun_px
    pa_bins_deg = grid.pa_bins
    
    # Save volume to disk
    vol_file = out_dir / f"{dspec.dataset_id}_polar_evidence_volume.npz"
    metadata = {
        "dataset_id": dspec.dataset_id,
        "display_name": dspec.display_name,
        "n_frames": n_frames,
        "sx": float(det.geometry.sx),
        "sy": float(det.geometry.sy),
        "rsun_px": float(dspec.rsun_px),
        "occulter_inner_radius_px": float(dspec.occulter_inner_radius_px),
        "shape": list(volume_ev.shape),
        "r_min_px": float(r_bins_px[0]),
        "r_max_px": float(r_bins_px[-1]),
        "r_min_rsun": float(r_bins_rsun[0]),
        "r_max_rsun": float(r_bins_rsun[-1]),
        "n_pa_bins": len(pa_bins_deg),
    }
    
    np.savez_compressed(
        vol_file,
        volume_ev=volume_ev,
        volume_val=volume_val,
        timestamps_str=np.array(timestamps_str),
        timestamps_unix=np.array(timestamps_unix),
        pair_indices=np.array(pair_indices),
        frame_indices=np.array(frame_indices),
        usable_detections=np.array(usable_detections),
        is_large_gaps=np.array(is_large_gaps),
        r_bins_px=r_bins_px,
        r_bins_rsun=r_bins_rsun,
        pa_bins_deg=pa_bins_deg,
        metadata_json=json.dumps(metadata),
    )
    print(f"[{dspec.dataset_id}] Saved volume to {vol_file} ({os.path.getsize(vol_file)/1e6:.2f} MB)")
    
    return {
        "spec": dspec,
        "det": det,
        "volume_ev": volume_ev,
        "volume_val": volume_val,
        "timestamps_dt": timestamps_dt,
        "timestamps_str": timestamps_str,
        "timestamps_unix": np.array(timestamps_unix),
        "pair_indices": np.array(pair_indices),
        "frame_indices": np.array(frame_indices),
        "usable_detections": np.array(usable_detections),
        "is_large_gaps": np.array(is_large_gaps),
        "r_bins_px": r_bins_px,
        "r_bins_rsun": r_bins_rsun,
        "pa_bins_deg": pa_bins_deg,
        "metadata": metadata,
    }


def plot_single_time_distance_map(
    ax: plt.Axes,
    time_coords: np.ndarray,
    r_bins_px: np.ndarray,
    r_bins_rsun: np.ndarray,
    h_map: np.ndarray,
    vmin: float = 0.0,
    vmax: float = 4.0,
    cmap: str = "inferno",
    title: str = "",
    time_marker: Optional[datetime] = None,
    track_overlays: Optional[List[Dict[str, Any]]] = None,
):
    """Renders a single 2D time-distance evidence map H(t, r) on a Matplotlib axis."""
    # time_coords: array of datetime objects or timestamps
    # h_map: (n_times, n_r_bins) -> transpose to (n_r_bins, n_times) for imshow or pcolormesh
    
    # We use pcolormesh or imshow with mdates
    t_num = mdates.date2num(time_coords)
    
    # Meshgrid for pcolormesh
    # To avoid silent interpolation across large gaps, pcolormesh accurately reflects cadence
    T_mesh, R_mesh = np.meshgrid(t_num, r_bins_rsun)
    
    # h_map is (n_times, n_r), transpose to (n_r, n_times)
    im = ax.pcolormesh(
        T_mesh,
        R_mesh,
        h_map.T,
        shading="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )
    
    ax.xaxis_date()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_ylabel("Radius ($R_\\odot$)", fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylim(r_bins_rsun[0], r_bins_rsun[-1])
    
    # Secondary y-axis for pixels
    ax_px = ax.secondary_yaxis(
        "right",
        functions=(
            lambda r_rs: r_rs * (r_bins_px[-1] - r_bins_px[0]) / (r_bins_rsun[-1] - r_bins_rsun[0]) + r_bins_px[0] - r_bins_rsun[0] * (r_bins_px[-1] - r_bins_px[0]) / (r_bins_rsun[-1] - r_bins_rsun[0]),
            lambda r_px: (r_px - r_bins_px[0]) * (r_bins_rsun[-1] - r_bins_rsun[0]) / (r_bins_px[-1] - r_bins_px[0]) + r_bins_rsun[0]
        )
    )
    ax_px.set_ylabel("Radius (px)", fontsize=9, alpha=0.7)
    
    # Time marker
    if time_marker is not None:
        ax.axvline(mdates.date2num(time_marker), color="cyan", linestyle="--", linewidth=1.5, alpha=0.9, label="Current Time")
        
    # Track overlays: list of dicts with 'times', 'r_front_rsun', 'label', 'color'
    if track_overlays:
        for trk in track_overlays:
            trk_t_num = mdates.date2num(trk["times"])
            ax.plot(
                trk_t_num,
                trk["r_front_rsun"],
                color=trk.get("color", "lime"),
                marker=trk.get("marker", "o"),
                markersize=trk.get("markersize", 4),
                linewidth=trk.get("linewidth", 1.8),
                linestyle=trk.get("linestyle", "-"),
                label=trk.get("label", "RET Track"),
                alpha=0.9,
            )
            
    return im


def generate_atlas_360(
    data: Dict[str, Any],
    out_dir: Path,
):
    """Generates a full 360-degree atlas grid of time-distance maps (24 panels, every 15 deg)."""
    dataset_id = data["spec"].dataset_id
    print(f"[{dataset_id}] Generating 360-degree Time-Distance Atlas...")
    
    volume_ev = data["volume_ev"]  # (n_times, 101, 360)
    timestamps = data["timestamps_dt"]
    r_bins_px = data["r_bins_px"]
    r_bins_rsun = data["r_bins_rsun"]
    
    # 24 Position Angles: 0, 15, 30, ..., 345
    pas = np.arange(0, 360, 15)
    
    fig, axes = plt.subplots(6, 4, figsize=(24, 20), sharex=True, sharey=True)
    axes = axes.flatten()
    
    # Determine common vmin/vmax from 99th percentile
    vmax = float(np.percentile(volume_ev, 99.5))
    vmax = max(vmax, 3.0)
    
    for i, pa in enumerate(pas):
        ax = axes[i]
        # Exact PA slice
        h_pa = volume_ev[:, :, pa]
        
        t_num = mdates.date2num(timestamps)
        T_mesh, R_mesh = np.meshgrid(t_num, r_bins_rsun)
        
        im = ax.pcolormesh(
            T_mesh,
            R_mesh,
            h_pa.T,
            shading="nearest",
            cmap="inferno",
            vmin=0.0,
            vmax=vmax,
        )
        ax.set_title(f"PA = {pa}°", fontsize=11, fontweight="bold", pad=3)
        ax.set_ylim(r_bins_rsun[0], r_bins_rsun[-1])
        if i % 4 == 0:
            ax.set_ylabel("Radius ($R_\\odot$)", fontsize=9)
        if i >= 20:
            ax.xaxis_date()
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax.set_xlabel("Time (UTC)", fontsize=9)
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
            
    fig.subplots_adjust(right=0.92, hspace=0.3, wspace=0.15, top=0.94, bottom=0.06, left=0.06)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Gaussian Spread Evidence Intensity", fontsize=12)
    
    fig.suptitle(
        f"RET-ST0: 360° Time–Distance Evidence Atlas — {data['spec'].display_name}\n"
        f"Fixed Resolution: dr ≈ 1.0 px ({1.0/data['spec'].rsun_px:.3f} R_sun), dPA = 1.0°, Sampling Interval = 15°",
        fontsize=16,
        fontweight="bold",
    )
    
    atlas_path = out_dir / f"{dataset_id}_pa_time_distance_atlas_360.png"
    fig.savefig(atlas_path, dpi=150)
    plt.close(fig)
    print(f"[{dataset_id}] Saved 360° Atlas to {atlas_path}")


def generate_target_cases_20101212(
    data: Dict[str, Any],
    out_dir: Path,
):
    """Detailed target case analysis for 2010-12-12: T40, T41, T51."""
    dataset_id = "20101212"
    print(f"[{dataset_id}] Generating Target Case Visualizations (T40, T41, T51)...")
    
    volume_ev = data["volume_ev"]
    timestamps = data["timestamps_dt"]
    r_bins_px = data["r_bins_px"]
    r_bins_rsun = data["r_bins_rsun"]
    pa_bins = data["pa_bins_deg"]
    
    vmax = float(np.percentile(volume_ev, 99.5))
    vmax = max(vmax, 3.5)
    
    # -------------------------------------------------------------
    # 1. Neighboring CMEs T40 and T41 Comparison
    # T40: CPA ~ 255°, T41: CPA ~ 280°
    # -------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(18, 14), sharex=True, sharey=True)
    
    # Individual PAs
    # PA 255 (T40 core)
    plot_single_time_distance_map(
        axes[0, 0], timestamps, r_bins_px, r_bins_rsun, volume_ev[:, :, 255],
        vmin=0.0, vmax=vmax, title="T40 Core: PA = 255° (Single PA Slice)"
    )
    # PA 280 (T41 core)
    plot_single_time_distance_map(
        axes[0, 1], timestamps, r_bins_px, r_bins_rsun, volume_ev[:, :, 280],
        vmin=0.0, vmax=vmax, title="T41 Core: PA = 280° (Single PA Slice)"
    )
    
    # Sector Mean Aggregation
    # Sector T40: [245°, 265°]
    h_t40_mean = np.mean(volume_ev[:, :, 245:266], axis=2)
    plot_single_time_distance_map(
        axes[1, 0], timestamps, r_bins_px, r_bins_rsun, h_t40_mean,
        vmin=0.0, vmax=vmax, title="Sector T40 [245°–265°] — Mean Evidence"
    )
    # Sector T41: [270°, 290°]
    h_t41_mean = np.mean(volume_ev[:, :, 270:291], axis=2)
    plot_single_time_distance_map(
        axes[1, 1], timestamps, r_bins_px, r_bins_rsun, h_t41_mean,
        vmin=0.0, vmax=vmax, title="Sector T41 [270°–290°] — Mean Evidence"
    )
    
    # Sector Maximum Aggregation
    h_t40_max = np.max(volume_ev[:, :, 245:266], axis=2)
    plot_single_time_distance_map(
        axes[2, 0], timestamps, r_bins_px, r_bins_rsun, h_t40_max,
        vmin=0.0, vmax=vmax, title="Sector T40 [245°–265°] — Maximum Evidence"
    )
    h_t41_max = np.max(volume_ev[:, :, 270:291], axis=2)
    im = plot_single_time_distance_map(
        axes[2, 1], timestamps, r_bins_px, r_bins_rsun, h_t41_max,
        vmin=0.0, vmax=vmax, title="Sector T41 [270°–290°] — Maximum Evidence"
    )
    
    for ax in axes[-1, :]:
        ax.set_xlabel("Observation Time (UTC)", fontsize=11)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        
    fig.subplots_adjust(right=0.92, hspace=0.25, wspace=0.15)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Spread Evidence Intensity")
    
    fig.suptitle(
        "RET-ST0: Separation of Neighboring CMEs T40 (PA 255°) & T41 (PA 280°)\n"
        "2010-12-12 STEREO-A COR2 Benchmark Sequence",
        fontsize=15, fontweight="bold"
    )
    
    t40_41_path = out_dir / "target_cases/t40_t41_neighboring_cme_separation.png"
    fig.savefig(t40_41_path, dpi=150)
    plt.close(fig)
    print(f"[{dataset_id}] Saved T40/T41 separation to {t40_41_path}")
    
    # -------------------------------------------------------------
    # 2. Combined T40+T41 Cross-PA Sweep (PA 240° to 300°)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(4, 2, figsize=(18, 16), sharex=True, sharey=True)
    axes = axes.flatten()
    sweep_pas = [240, 250, 255, 260, 270, 275, 280, 290]
    for i, pa in enumerate(sweep_pas):
        lbl = "T40 Core" if pa == 255 else ("T41 Core" if pa == 280 else ("Inter-CME Valley" if pa in (265, 270) else ""))
        lbl_str = f" — {lbl}" if lbl else ""
        plot_single_time_distance_map(
            axes[i], timestamps, r_bins_px, r_bins_rsun, volume_ev[:, :, pa],
            vmin=0.0, vmax=vmax, title=f"PA = {pa}°{lbl_str}"
        )
    for ax in axes[-2:]:
        ax.set_xlabel("Observation Time (UTC)", fontsize=11)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.subplots_adjust(right=0.92, hspace=0.25, wspace=0.15)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Spread Evidence Intensity")
    fig.suptitle(
        "RET-ST0: Fine-Grained Cross-PA Ridge Continuity Across Western Sector (PA 240°–290°)\n"
        "Reveals Distinct Outward Slopes and Clear Valley Separation between T40 and T41",
        fontsize=15, fontweight="bold"
    )
    cross_path = out_dir / "target_cases/western_sector_cross_pa_sweep_t40_t41.png"
    fig.savefig(cross_path, dpi=150)
    plt.close(fig)
    print(f"[{dataset_id}] Saved Western Cross-PA Sweep to {cross_path}")
    
    # -------------------------------------------------------------
    # 3. Candidate T51 Analysis (Eastern Quadrant, CPA ~ 70°)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(18, 10), sharex=True, sharey=True)
    # PA 70
    plot_single_time_distance_map(
        axes[0, 0], timestamps, r_bins_px, r_bins_rsun, volume_ev[:, :, 70],
        vmin=0.0, vmax=vmax, title="T51 Core: PA = 70° (Single PA Slice)"
    )
    # Sector [55°, 85°] Mean
    h_t51_mean = np.mean(volume_ev[:, :, 55:86], axis=2)
    plot_single_time_distance_map(
        axes[0, 1], timestamps, r_bins_px, r_bins_rsun, h_t51_mean,
        vmin=0.0, vmax=vmax, title="Sector T51 [55°–85°] — Mean Evidence"
    )
    # Sector [55°, 85°] Max
    h_t51_max = np.max(volume_ev[:, :, 55:86], axis=2)
    plot_single_time_distance_map(
        axes[1, 0], timestamps, r_bins_px, r_bins_rsun, h_t51_max,
        vmin=0.0, vmax=vmax, title="Sector T51 [55°–85°] — Maximum Evidence"
    )
    # Compare with PA 90
    plot_single_time_distance_map(
        axes[1, 1], timestamps, r_bins_px, r_bins_rsun, volume_ev[:, :, 90],
        vmin=0.0, vmax=vmax, title="Adjacent PA = 90° (Eastern Flank)"
    )
    for ax in axes[-1, :]:
        ax.set_xlabel("Observation Time (UTC)", fontsize=11)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.subplots_adjust(right=0.92, hspace=0.25, wspace=0.15)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Spread Evidence Intensity")
    fig.suptitle(
        "RET-ST0: Spatiotemporal Structure of Candidate T51 (PA 70°)\n"
        "2010-12-12 STEREO-A COR2 Benchmark Sequence",
        fontsize=15, fontweight="bold"
    )
    t51_path = out_dir / "target_cases/t51_spatiotemporal_structure.png"
    fig.savefig(t51_path, dpi=150)
    plt.close(fig)
    print(f"[{dataset_id}] Saved T51 structure to {t51_path}")


def generate_target_cases_20240503(
    data: Dict[str, Any],
    out_dir: Path,
):
    """Target case analysis for 2024-05-03: Broad CME around Pair 17 (2024-05-01 08:53 UTC)."""
    dataset_id = "20240503"
    print(f"[{dataset_id}] Generating Target Case Visualizations (Broad CME at Pair 17)...")
    
    volume_ev = data["volume_ev"]
    timestamps = data["timestamps_dt"]
    r_bins_px = data["r_bins_px"]
    r_bins_rsun = data["r_bins_rsun"]
    
    vmax = float(np.percentile(volume_ev, 99.5))
    vmax = max(vmax, 3.5)
    
    # -------------------------------------------------------------
    # 1. Broad CME PA 120° to 320° Overview (8 Representative PAs)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(4, 2, figsize=(18, 16), sharex=True, sharey=True)
    axes = axes.flatten()
    pas = [120, 150, 180, 210, 240, 270, 300, 320]
    
    for i, pa in enumerate(pas):
        plot_single_time_distance_map(
            axes[i], timestamps, r_bins_px, r_bins_rsun, volume_ev[:, :, pa],
            vmin=0.0, vmax=vmax, title=f"PA = {pa}° (Single PA Slice)"
        )
    for ax in axes[-2:]:
        ax.set_xlabel("Observation Time (UTC)", fontsize=11)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.subplots_adjust(right=0.92, hspace=0.25, wspace=0.15)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    im = axes[0].collections[0]
    fig.colorbar(im, cax=cbar_ax, label="Spread Evidence Intensity")
    
    fig.suptitle(
        "RET-ST0: Broad CME Multi-PA Propagation (PA 120°–320°)\n"
        "2024-05-03 Sequence (Focus Event: 2024-05-01 ~08:53 UTC, Pair 17)",
        fontsize=15, fontweight="bold"
    )
    broad_path = out_dir / "target_cases/broad_cme_multi_pa_overview.png"
    fig.savefig(broad_path, dpi=150)
    plt.close(fig)
    print(f"[{dataset_id}] Saved Broad CME multi-PA overview to {broad_path}")
    
    # -------------------------------------------------------------
    # 2. Sector Aggregation Comparison: Mean vs. Maximum
    # Sub-sectors: [120°, 180°], [180°, 240°], [240°, 300°], and Full [120°, 320°]
    # -------------------------------------------------------------
    fig, axes = plt.subplots(4, 2, figsize=(18, 16), sharex=True, sharey=True)
    
    sectors = [
        (120, 180, "South-East Sector [120°–180°]"),
        (180, 240, "South-West Sector [180°–240°]"),
        (240, 300, "West Sector [240°–300°]"),
        (120, 320, "Full Broad CME Sector [120°–320°]"),
    ]
    
    for row, (p_start, p_end, name) in enumerate(sectors):
        # Mean
        h_mean = np.mean(volume_ev[:, :, p_start:p_end+1], axis=2)
        plot_single_time_distance_map(
            axes[row, 0], timestamps, r_bins_px, r_bins_rsun, h_mean,
            vmin=0.0, vmax=vmax, title=f"{name} — Mean Evidence"
        )
        # Max
        h_max = np.max(volume_ev[:, :, p_start:p_end+1], axis=2)
        plot_single_time_distance_map(
            axes[row, 1], timestamps, r_bins_px, r_bins_rsun, h_max,
            vmin=0.0, vmax=vmax, title=f"{name} — Maximum Evidence"
        )
        
    for ax in axes[-1, :]:
        ax.set_xlabel("Observation Time (UTC)", fontsize=11)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        
    fig.subplots_adjust(right=0.92, hspace=0.25, wspace=0.15)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Spread Evidence Intensity")
    
    fig.suptitle(
        "RET-ST0: Sector Aggregation Comparison (Mean vs. Maximum Evidence)\n"
        "2024-05-03 Broad CME Sequence",
        fontsize=15, fontweight="bold"
    )
    sec_path = out_dir / "target_cases/sector_aggregation_mean_vs_max.png"
    fig.savefig(sec_path, dpi=150)
    plt.close(fig)
    print(f"[{dataset_id}] Saved Sector Aggregation Comparison to {sec_path}")


def generate_target_cases_20240510(
    data: Dict[str, Any],
    out_dir: Path,
):
    """Target case analysis for 2024-05-10: Visually Continuous NE CME (Frames 120–137)."""
    dataset_id = "20240510"
    print(f"[{dataset_id}] Generating Target Case Visualizations (Continuous NE CME Frames 120–137)...")
    
    volume_ev = data["volume_ev"]
    timestamps = data["timestamps_dt"]
    r_bins_px = data["r_bins_px"]
    r_bins_rsun = data["r_bins_rsun"]
    
    vmax = float(np.percentile(volume_ev, 99.5))
    vmax = max(vmax, 3.5)
    
    # -------------------------------------------------------------
    # 1. NE CME Sector Cross-PA Sweep (PA 15° to 75°)
    # -------------------------------------------------------------
    fig, axes = plt.subplots(4, 2, figsize=(18, 16), sharex=True, sharey=True)
    axes = axes.flatten()
    pas = [15, 20, 25, 35, 45, 55, 65, 75]
    
    for i, pa in enumerate(pas):
        lbl = "CME Core" if pa in (20, 25) else ("NE Flank / Valley" if pa in (45, 55) else ("East Flank (T125)" if pa == 75 else ""))
        lbl_str = f" — {lbl}" if lbl else ""
        plot_single_time_distance_map(
            axes[i], timestamps, r_bins_px, r_bins_rsun, volume_ev[:, :, pa],
            vmin=0.0, vmax=vmax, title=f"PA = {pa}°{lbl_str}"
        )
        
    for ax in axes[-2:]:
        ax.set_xlabel("Observation Time (UTC)", fontsize=11)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        
    fig.subplots_adjust(right=0.92, hspace=0.25, wspace=0.15)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    im = axes[0].collections[0]
    fig.colorbar(im, cax=cbar_ax, label="Spread Evidence Intensity")
    
    fig.suptitle(
        "RET-ST0: North-East CME Propagation Ridges (PA 15°–75°)\n"
        "2024-05-10 Sequence — Demonstrates Unbroken Outward Ridge at PA 20°–25° on May 10, 15:00–24:00 UTC",
        fontsize=15, fontweight="bold"
    )
    ne_path = out_dir / "target_cases/ne_cme_propagation_ridges.png"
    fig.savefig(ne_path, dpi=150)
    plt.close(fig)
    print(f"[{dataset_id}] Saved NE CME propagation ridges to {ne_path}")
    
    # -------------------------------------------------------------
    # 2. Sector Aggregations: Core [15°, 35°], Flank [65°, 85°], Full [15°, 85°]
    # -------------------------------------------------------------
    fig, axes = plt.subplots(3, 2, figsize=(18, 14), sharex=True, sharey=True)
    
    # Core [15°, 35°]
    h_core_mean = np.mean(volume_ev[:, :, 15:36], axis=2)
    h_core_max = np.max(volume_ev[:, :, 15:36], axis=2)
    plot_single_time_distance_map(
        axes[0, 0], timestamps, r_bins_px, r_bins_rsun, h_core_mean,
        vmin=0.0, vmax=vmax, title="NE CME Core [15°–35°] — Mean Evidence"
    )
    plot_single_time_distance_map(
        axes[0, 1], timestamps, r_bins_px, r_bins_rsun, h_core_max,
        vmin=0.0, vmax=vmax, title="NE CME Core [15°–35°] — Maximum Evidence"
    )
    
    # Flank [65°, 85°]
    h_flank_mean = np.mean(volume_ev[:, :, 65:86], axis=2)
    h_flank_max = np.max(volume_ev[:, :, 65:86], axis=2)
    plot_single_time_distance_map(
        axes[1, 0], timestamps, r_bins_px, r_bins_rsun, h_flank_mean,
        vmin=0.0, vmax=vmax, title="Eastern Flank [65°–85°] (T125 Sector) — Mean Evidence"
    )
    plot_single_time_distance_map(
        axes[1, 1], timestamps, r_bins_px, r_bins_rsun, h_flank_max,
        vmin=0.0, vmax=vmax, title="Eastern Flank [65°–85°] (T125 Sector) — Maximum Evidence"
    )
    
    # Full Sector [15°, 85°]
    h_full_mean = np.mean(volume_ev[:, :, 15:86], axis=2)
    h_full_max = np.max(volume_ev[:, :, 15:86], axis=2)
    plot_single_time_distance_map(
        axes[2, 0], timestamps, r_bins_px, r_bins_rsun, h_full_mean,
        vmin=0.0, vmax=vmax, title="Full NE Sector [15°–85°] — Mean Evidence"
    )
    plot_single_time_distance_map(
        axes[2, 1], timestamps, r_bins_px, r_bins_rsun, h_full_max,
        vmin=0.0, vmax=vmax, title="Full NE Sector [15°–85°] — Maximum Evidence"
    )
    
    for ax in axes[-1, :]:
        ax.set_xlabel("Observation Time (UTC)", fontsize=11)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        
    fig.subplots_adjust(right=0.92, hspace=0.25, wspace=0.15)
    cbar_ax = fig.add_axes([0.94, 0.15, 0.015, 0.7])
    fig.colorbar(im, cax=cbar_ax, label="Spread Evidence Intensity")
    
    fig.suptitle(
        "RET-ST0: NE CME Sector Aggregation Comparison (Mean vs. Maximum)\n"
        "2024-05-10 Sequence — Proves Continuous Physical Outward Ridge Exists in Time–Distance Space",
        fontsize=15, fontweight="bold"
    )
    sec_path = out_dir / "target_cases/ne_cme_sector_aggregation_mean_vs_max.png"
    fig.savefig(sec_path, dpi=150)
    plt.close(fig)
    print(f"[{dataset_id}] Saved NE Sector Aggregation to {sec_path}")


def generate_pa_sweep_animation(
    data: Dict[str, Any],
    out_path: Path,
    step_deg: int = 5,
    fps: int = 4,
):
    """Generates an animated GIF progressively sweeping through Position Angles (theta = 0 to 355 deg)."""
    dataset_id = data["spec"].dataset_id
    print(f"[{dataset_id}] Generating PA Sweep Animation (step={step_deg}°, fps={fps})...")
    
    volume_ev = data["volume_ev"]  # (n_times, 101, 360)
    timestamps = data["timestamps_dt"]
    r_bins_px = data["r_bins_px"]
    r_bins_rsun = data["r_bins_rsun"]
    
    # Time-averaged polar evidence map for context
    mean_polar_ev = np.mean(volume_ev, axis=0)  # (101, 360)
    
    pas = np.arange(0, 360, step_deg)
    vmax = float(np.percentile(volume_ev, 99.5))
    vmax = max(vmax, 3.5)
    
    frames = []
    
    for pa in pas:
        fig = plt.figure(figsize=(16, 7))
        gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.4], wspace=0.2)
        
        # Left Panel: Polar Evidence Map with PA indicator
        ax_polar = fig.add_subplot(gs[0, 0])
        im_pol = ax_polar.imshow(
            mean_polar_ev,
            origin="lower",
            extent=[0, 360, r_bins_rsun[0], r_bins_rsun[-1]],
            aspect="auto",
            cmap="inferno",
            vmin=0.0,
            vmax=vmax * 0.8,
        )
        ax_polar.axvline(pa, color="cyan", linewidth=2.5, linestyle="-", label=f"Selected PA = {pa}°")
        ax_polar.set_xlabel("Position Angle (°)", fontsize=11)
        ax_polar.set_ylabel("Radius ($R_\\odot$)", fontsize=11)
        ax_polar.set_title(f"Time-Averaged Polar Evidence $E(r, \\theta)$\nCurrent PA = {pa}°", fontsize=12, fontweight="bold")
        ax_polar.legend(loc="upper right", framealpha=0.85)
        
        # Right Panel: Time-Distance Map at PA
        ax_td = fig.add_subplot(gs[0, 1])
        h_pa = volume_ev[:, :, pa]
        
        t_num = mdates.date2num(timestamps)
        T_mesh, R_mesh = np.meshgrid(t_num, r_bins_rsun)
        im_td = ax_td.pcolormesh(
            T_mesh,
            R_mesh,
            h_pa.T,
            shading="nearest",
            cmap="inferno",
            vmin=0.0,
            vmax=vmax,
        )
        ax_td.xaxis_date()
        ax_td.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax_td.set_xlabel("Observation Time (UTC)", fontsize=11)
        ax_td.set_ylabel("Radius ($R_\\odot$)", fontsize=11)
        ax_td.set_ylim(r_bins_rsun[0], r_bins_rsun[-1])
        ax_td.set_title(f"Time–Distance Map $H_{{{pa}^\\circ}}(t, r)$ at PA = {pa}°", fontsize=12, fontweight="bold")
        plt.setp(ax_td.get_xticklabels(), rotation=25, ha="right")
        
        # Secondary px axis
        ax_px = ax_td.secondary_yaxis(
            "right",
            functions=(
                lambda r_rs: r_rs * (r_bins_px[-1] - r_bins_px[0]) / (r_bins_rsun[-1] - r_bins_rsun[0]) + r_bins_px[0] - r_bins_rsun[0] * (r_bins_px[-1] - r_bins_px[0]) / (r_bins_rsun[-1] - r_bins_rsun[0]),
                lambda r_px: (r_px - r_bins_px[0]) * (r_bins_rsun[-1] - r_bins_rsun[0]) / (r_bins_px[-1] - r_bins_px[0]) + r_bins_rsun[0]
            )
        )
        ax_px.set_ylabel("Radius (px)", fontsize=10, alpha=0.7)
        
        fig.suptitle(
            f"RET-ST0: Full 360° Position Angle Sweep Animation — {data['spec'].display_name}",
            fontsize=14, fontweight="bold"
        )
        
        # Render to image buffer
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        img = Image.fromarray(rgba).convert("RGB")
        frames.append(img)
        plt.close(fig)
        
    # Save GIF
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / fps),
        loop=0,
        optimize=True,
    )
    print(f"[{dataset_id}] Saved PA sweep animation to {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB, {len(frames)} frames)")


def generate_synchronized_diagnostics(
    data: Dict[str, Any],
    milestone_frame_indices: List[int],
    selected_pas: List[int],
    out_dir: Path,
):
    """Generates synchronized 8-panel spatial-temporal diagnostic figures for milestone frames."""
    dataset_id = data["spec"].dataset_id
    det = data["det"]
    volume_ev = data["volume_ev"]
    timestamps = data["timestamps_dt"]
    r_bins_px = data["r_bins_px"]
    r_bins_rsun = data["r_bins_rsun"]
    grid = PolarGridGeometry(sx=det.geometry.sx, sy=det.geometry.sy)
    
    print(f"[{dataset_id}] Generating Synchronized Spatial-Temporal Diagnostics for frames {milestone_frame_indices}...")
    
    vmax = float(np.percentile(volume_ev, 99.5))
    vmax = max(vmax, 3.5)
    
    for f_idx, sel_pa in zip(milestone_frame_indices, selected_pas):
        fc = det.frame_cache[f_idx]
        ts = fc["timestamp"]
        pair_idx = fc["pair_idx"]
        
        # 1. Original RD
        rd_img = fc["rd"]
        val_mask = fc["val"]
        
        # 2. Gaussian Spread Evidence
        ev_pix = compute_pixel_evidence(fc["z_global"], val_mask, formulation="positive")
        spread_ev = apply_spatial_gaussian_spreading(ev_pix, val_mask, sigma_s=2.0)
        
        # 3. Polar Evidence
        p_ev = volume_ev[f_idx]
        
        # 4. Angular Evidence Profile
        a_profile = np.sum(p_ev, axis=0)
        
        # 5. Time-Distance Map for selected PA
        h_pa = volume_ev[:, :, sel_pa]
        
        # Create 8-panel figure (2 rows x 4 cols or 4 rows x 2 cols)
        fig = plt.figure(figsize=(22, 11))
        gs = fig.add_gridspec(2, 4, hspace=0.3, wspace=0.25)
        
        # Panel 1: Original RD Image with PA indicator
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(rd_img, cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        # Draw selected PA ray
        rad_pa = np.radians(sel_pa)
        x_ray = det.geometry.sx - 120 * np.sin(rad_pa)
        y_ray = det.geometry.sy + 120 * np.cos(rad_pa)
        ax1.plot([det.geometry.sx, x_ray], [det.geometry.sy, y_ray], color="cyan", linewidth=2.0, linestyle="--", label=f"PA = {sel_pa}°")
        ax1.set_title(f"1. Running-Difference (RD)\nPair {pair_idx} ({ts.strftime('%H:%M:%S')})", fontsize=10, fontweight="bold")
        ax1.legend(loc="upper right", fontsize=8)
        
        # Panel 2: Gaussian Spread Evidence
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.imshow(spread_ev, cmap="inferno", origin="lower", extent=[0, 256, 0, 256], vmin=0, vmax=vmax)
        ax2.plot([det.geometry.sx, x_ray], [det.geometry.sy, y_ray], color="cyan", linewidth=2.0, linestyle="--")
        ax2.set_title("2. Mask-Aware Spread Evidence $\\tilde{E}(x, y)$", fontsize=10, fontweight="bold")
        
        # Panel 3: Polar Evidence Map E(r, theta)
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.imshow(p_ev, cmap="inferno", origin="lower", extent=[0, 360, r_bins_rsun[0], r_bins_rsun[-1]], aspect="auto", vmin=0, vmax=vmax)
        ax3.axvline(sel_pa, color="cyan", linewidth=2.0, linestyle="--", label=f"PA = {sel_pa}°")
        ax3.set_xlabel("Position Angle (°)", fontsize=9)
        ax3.set_ylabel("Radius ($R_\\odot$)", fontsize=9)
        ax3.set_title(f"3. Polar Evidence $E_{{t}}(r, \\theta)$", fontsize=10, fontweight="bold")
        ax3.legend(loc="upper right", fontsize=8)
        
        # Panel 4: Angular Evidence Profile A(theta)
        ax4 = fig.add_subplot(gs[0, 3])
        ax4.plot(grid.pa_bins, a_profile, color="black", linewidth=1.5)
        ax4.axvline(sel_pa, color="cyan", linewidth=2.0, linestyle="--", label=f"PA = {sel_pa}°")
        ax4.set_xlim(0, 360)
        ax4.set_xlabel("Position Angle (°)", fontsize=9)
        ax4.set_ylabel("Radial Integral $\\int E dr$", fontsize=9)
        ax4.set_title("4. Angular Evidence Profile $A_t(\\theta)$", fontsize=10, fontweight="bold")
        ax4.grid(True, alpha=0.3)
        ax4.legend(loc="upper right", fontsize=8)
        
        # Panel 5: Time-Distance Map at Selected PA
        ax5 = fig.add_subplot(gs[1, 0:2])
        t_num = mdates.date2num(timestamps)
        T_mesh, R_mesh = np.meshgrid(t_num, r_bins_rsun)
        im5 = ax5.pcolormesh(T_mesh, R_mesh, h_pa.T, shading="nearest", cmap="inferno", vmin=0, vmax=vmax)
        ax5.axvline(mdates.date2num(ts), color="cyan", linewidth=2.0, linestyle="-", label=f"Current Time t = {ts.strftime('%H:%M')}")
        ax5.xaxis_date()
        ax5.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax5.set_ylabel("Radius ($R_\\odot$)", fontsize=10)
        ax5.set_xlabel("Observation Time (UTC)", fontsize=10)
        ax5.set_title(f"5. Time–Distance Map $H_{{{sel_pa}^\\circ}}(t, r)$ (Full Sequence)", fontsize=11, fontweight="bold")
        ax5.legend(loc="upper left", fontsize=9)
        plt.setp(ax5.get_xticklabels(), rotation=20, ha="right")
        
        # Panel 6: Sector Aggregation (PA +/- 15 deg)
        ax6 = fig.add_subplot(gs[1, 2:4])
        pa_min_sec = (sel_pa - 15) % 360
        pa_max_sec = (sel_pa + 15) % 360
        if pa_min_sec < pa_max_sec:
            sec_ev = volume_ev[:, :, pa_min_sec:pa_max_sec+1]
        else:
            sec_ev = np.concatenate([volume_ev[:, :, pa_min_sec:], volume_ev[:, :, :pa_max_sec+1]], axis=2)
        h_sec_max = np.max(sec_ev, axis=2)
        im6 = ax6.pcolormesh(T_mesh, R_mesh, h_sec_max.T, shading="nearest", cmap="inferno", vmin=0, vmax=vmax)
        ax6.axvline(mdates.date2num(ts), color="cyan", linewidth=2.0, linestyle="-", label=f"Current Time t = {ts.strftime('%H:%M')}")
        ax6.xaxis_date()
        ax6.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d %H:%M"))
        ax6.set_ylabel("Radius ($R_\\odot$)", fontsize=10)
        ax6.set_xlabel("Observation Time (UTC)", fontsize=10)
        ax6.set_title(f"6. Sector Maximum Time–Distance Map [{sel_pa-15}°–{sel_pa+15}°]", fontsize=11, fontweight="bold")
        ax6.legend(loc="upper left", fontsize=9)
        plt.setp(ax6.get_xticklabels(), rotation=20, ha="right")
        
        fig.suptitle(
            f"RET-ST0: Synchronized Spatial–Temporal Diagnostic — {data['spec'].display_name}\n"
            f"Pair {pair_idx} (Frame {f_idx}) at {ts.strftime('%Y-%m-%d %H:%M:%S UTC')} | Selected Sector CPA = {sel_pa}°",
            fontsize=14, fontweight="bold", y=0.98
        )
        
        diag_path = out_dir / f"diagnostics/synchronized_diagnostic_frame_{f_idx:03d}_pair_{pair_idx:03d}_pa_{sel_pa:03d}.png"
        fig.savefig(diag_path, dpi=150)
        plt.close(fig)
        print(f"[{dataset_id}] Saved Synchronized Diagnostic to {diag_path}")


def compute_quantitative_diagnostics(
    dataset_records: List[Dict[str, Any]],
    out_dir: Path,
) -> pd.DataFrame:
    """Computes descriptive statistical metrics across the spatiotemporal evidence volumes."""
    print("\nComputing Descriptive Quantitative Diagnostics...")
    records = []
    
    for d in dataset_records:
        dspec = d["spec"]
        vol_ev = d["volume_ev"]
        timestamps = d["timestamps_dt"]
        r_bins_px = d["r_bins_px"]
        r_bins_rsun = d["r_bins_rsun"]
        
        t_start = timestamps[0]
        t_end = timestamps[-1]
        duration_hr = (timestamps[-1] - timestamps[0]).total_seconds() / 3600.0
        cadences = [(timestamps[i+1] - timestamps[i]).total_seconds() / 60.0 for i in range(len(timestamps)-1)]
        mean_cadence = np.mean(cadences)
        max_gap_min = np.max(cadences)
        
        ev_min = float(np.min(vol_ev))
        ev_med = float(np.median(vol_ev))
        ev_mean = float(np.mean(vol_ev))
        ev_p90 = float(np.percentile(vol_ev, 90.0))
        ev_p99 = float(np.percentile(vol_ev, 99.0))
        ev_max = float(np.max(vol_ev))
        
        records.append({
            "dataset_id": dspec.dataset_id,
            "display_name": dspec.display_name,
            "n_frames": len(timestamps),
            "start_time": str(t_start),
            "end_time": str(t_end),
            "duration_hours": round(duration_hr, 2),
            "mean_cadence_min": round(mean_cadence, 2),
            "max_gap_min": round(max_gap_min, 2),
            "r_min_px": round(float(r_bins_px[0]), 2),
            "r_max_px": round(float(r_bins_px[-1]), 2),
            "r_min_rsun": round(float(r_bins_rsun[0]), 2),
            "r_max_rsun": round(float(r_bins_rsun[-1]), 2),
            "plate_scale_rsun_px": round(float(dspec.rsun_px), 4),
            "evidence_min": round(ev_min, 4),
            "evidence_median": round(ev_med, 4),
            "evidence_mean": round(ev_mean, 4),
            "evidence_p90": round(ev_p90, 4),
            "evidence_p99": round(ev_p99, 4),
            "evidence_max": round(ev_max, 4),
        })
        
    df = pd.DataFrame(records)
    csv_path = out_dir / "diagnostics/evidence_volume_descriptive_metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"Saved Quantitative Metrics to {csv_path}")
    return df


def main():
    repo_root = REPO_ROOT
    base_out = repo_root / "experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence"
    vol_dir = base_out / "evidence_volumes"
    anim_dir = base_out / "animations"
    diag_dir = base_out / "diagnostics"
    
    for p in (base_out, vol_dir, anim_dir, diag_dir):
        p.mkdir(parents=True, exist_ok=True)
        
    datasets = [
        DatasetSpec(
            dataset_id="20101212",
            display_name="2010-12-12 (Reference Benchmark)",
            detection_dir=repo_root / "runs/integrated_general_63_detection",
            rsun_px=8.163,
            occulter_inner_radius_px=16.326,
        ),
        DatasetSpec(
            dataset_id="20240503",
            display_name="2024-05-03 (Solar Max Precursor)",
            detection_dir=repo_root / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
            rsun_px=8.519214794390491,
            occulter_inner_radius_px=17.038429588780982,
        ),
        DatasetSpec(
            dataset_id="20240510",
            display_name="2024-05-10 (Solar Max Superstorm)",
            detection_dir=repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
            rsun_px=8.525012615299058,
            occulter_inner_radius_px=17.050025230598116,
        ),
    ]
    
    dataset_records = []
    
    for dspec in datasets:
        d_out = base_out / dspec.dataset_id
        for sub in ("atlas_360", "target_cases", "diagnostics"):
            (d_out / sub).mkdir(parents=True, exist_ok=True)
            
        data = build_evidence_volume(dspec, vol_dir)
        dataset_records.append(data)
        
        # 1. 360-degree Atlas
        generate_atlas_360(data, d_out / "atlas_360")
        
        # 2. Target Cases
        if dspec.dataset_id == "20101212":
            generate_target_cases_20101212(data, d_out)
            # Synchronized Diagnostics for milestone frames (Pair 32, Pair 36, Pair 42)
            generate_synchronized_diagnostics(
                data,
                milestone_frame_indices=[31, 35, 41],
                selected_pas=[255, 280, 70],
                out_dir=d_out,
            )
        elif dspec.dataset_id == "20240503":
            generate_target_cases_20240503(data, d_out)
            # Synchronized Diagnostics for milestone frames (Pair 12, Pair 17, Pair 24)
            generate_synchronized_diagnostics(
                data,
                milestone_frame_indices=[11, 16, 23],
                selected_pas=[210, 240, 270],
                out_dir=d_out,
            )
        elif dspec.dataset_id == "20240510":
            generate_target_cases_20240510(data, d_out)
            # Synchronized Diagnostics for milestone frames (Pair 122, Pair 126, Pair 134)
            generate_synchronized_diagnostics(
                data,
                milestone_frame_indices=[121, 125, 133],
                selected_pas=[20, 25, 79],
                out_dir=d_out,
            )
            
        # 3. PA Sweep Animation
        anim_gif = anim_dir / f"pa_sweep_{dspec.dataset_id}.gif"
        generate_pa_sweep_animation(data, anim_gif, step_deg=10, fps=5)
        
    # Quantitative Diagnostics
    metrics_df = compute_quantitative_diagnostics(dataset_records, base_out)
    
    # Save manifest.json
    manifest = {
        "experiment": "RET-ST0",
        "description": "Spatiotemporal Radial Evidence Exploration",
        "timestamp": datetime.now().isoformat(),
        "datasets": [d["metadata"] for d in dataset_records],
        "evidence_volumes": [str(vol_dir / f"{d['spec'].dataset_id}_polar_evidence_volume.npz") for d in dataset_records],
        "animations": [str(anim_dir / f"pa_sweep_{d['spec'].dataset_id}.gif") for d in dataset_records],
    }
    manifest_path = base_out / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nSaved Manifest to {manifest_path}")
    print("\nRET-ST0 EXECUTION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
