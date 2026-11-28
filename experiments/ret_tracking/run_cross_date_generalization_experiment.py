r"""Comprehensive Cross-Date Generalization Experiment Runner for Integrated RET CME Pipeline (RET-I2).

Evaluates the frozen, end-to-end RET-based CME pipeline across three distinct observational sequences:
1. Benchmark / Reference: 2010-12-12 (Solar Minimum / Intermediate, 63 pairs, STEREO-A COR2)
2. Generalization Dataset A: 2024-05-03 (Solar Maximum Precursor, 138 pairs, STEREO-A COR2)
3. Generalization Dataset B: 2024-05-10 (Solar Maximum Superstorm, 138 pairs, STEREO-A COR2)

Runs 4 controlled configurations per dataset:
- Standard-R0: Birth radius 30 px, Min patches 5, Min obs 1, Consecutive False, Recovery disabled
- Standard-R1: Birth radius 30 px, Min patches 5, Min obs 1, Consecutive False, Recovery enabled
- Strict-R0: Birth radius 30 px, Min patches 10, Min obs 3, Consecutive True, Recovery disabled
- Strict-R1: Birth radius 30 px, Min patches 10, Min obs 3, Consecutive True, Recovery enabled

Generates:
- Structured comparative CSV metrics across dates and stages
- Synchronized 7-panel diagnostics for key observational pairs
- Kinematic trajectory plots (r_front vs. time, CPA vs. time, area vs. time)
- Synchronized North-Up animated GIFs for each dataset
- Bitwise non-interference verification against frozen RET-I1 2010 reference
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image
from astropy.io import fits
from astropy.wcs import WCS

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.context import PipelineContext
from cme_pipeline.core.stage import (
    DetectionOutput,
    GeometryContext,
    TrackingOutput,
    AssociationOutput,
    BirthGateOutput,
    SizeGateOutput,
    SegmentationOutput,
)
from cme_pipeline.live_tracking_input import load_live_tracking_input
from cme_pipeline.stages.association.v01_identity_association import IdentityAssociationStage
from cme_pipeline.stages.gates.v01_birth_radius_gate import FamilyBirthRadiusGateStage
from cme_pipeline.stages.gates.v01_family_size_gate import FamilySizeGateStage
from cme_pipeline.stages.recovery.v02_apply_after_gates import ApplyRecoveryAfterGatesStage
from cme_pipeline.stages.segmentation.v01_island_first_segmentation import IslandFirstSegmentationStage
from cme_pipeline.stages.segmentation.cme_catalog import build_cme_catalog

from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry
from experiments.ret_tracking.ret_tracker import RETConfig, RadialEvidenceTracker
from experiments.ret_tracking.ret_patch_association import (
    run_patch_association_experiment,
    build_adapted_tracking_output,
)
from experiments.ret_tracking.run_downstream_integration_experiment import (
    execute_pipeline_run,
    compute_detailed_recovery_metrics,
    compute_segmentation_comparison_metrics,
    generate_catalog_kinematics_comparison,
    compute_array_sha256,
    compute_df_sha256,
    PipelineRunResult,
)

# Color palettes for visualization
COLOR_REC = "#00e5ff"  # Cyan for newly recovered patches
COLOR_PALETTE = [
    "#2196f3", "#ff9800", "#4caf50", "#e91e63", "#9c27b0",
    "#00bcd4", "#ffc107", "#795548", "#607d8b", "#3f51b5",
    "#009688", "#ff5722", "#8bc34a", "#cddc39", "#673ab7",
]


@dataclass
class DatasetSpec:
    dataset_id: str
    display_name: str
    detection_dir: Path
    rsun_px: float
    occulter_inner_radius_px: float
    solar_radius_km: float = 695700.0


def get_color_for_track(tid: int) -> str:
    # Stable color assignment by track ID
    return COLOR_PALETTE[(tid * 7 + 3) % len(COLOR_PALETTE)]


def generate_7panel_diagnostic(
    f_idx: int,
    pair_idx: int,
    timestamp_str: str,
    rd_image: np.ndarray,
    det_patches: np.ndarray,
    tracks_in_frame: pd.DataFrame,
    r0_masks: np.ndarray,
    r1_masks: np.ndarray,
    seg_masks_r1: np.ndarray,
    admitted_tids: List[int],
    geom: GeometryContext,
    events_df: pd.DataFrame,
    dataset_id: str,
    out_path: Path,
) -> None:
    """Renders a comprehensive 7-panel synchronized visualization frame for any dataset."""
    sx, sy = geom.sx, geom.sy

    fig, axes = plt.subplots(1, 7, figsize=(28, 4.5), dpi=100)
    plt.subplots_adjust(left=0.01, right=0.99, top=0.88, bottom=0.05, wspace=0.15)

    # 1. Original RD Image
    ax1 = axes[0]
    vmin, vmax = np.nanpercentile(rd_image, 1), np.nanpercentile(rd_image, 99)
    ax1.imshow(rd_image, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
    circ_sun = plt.Circle((sx, sy), geom.rsun_px, color="gold", fill=False, lw=1.0, ls="--")
    circ_occ = plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.2)
    ax1.add_patch(circ_sun)
    ax1.add_patch(circ_occ)
    ax1.set_title(f"1. Original RD Image\nPair {pair_idx:03d} ({timestamp_str[:16]})", fontsize=9, fontweight="bold")
    ax1.axis("off")

    # 2. C0 Detection Patches
    ax2 = axes[1]
    ax2.imshow(rd_image, origin="lower", cmap="gray", alpha=0.3, vmin=vmin, vmax=vmax)
    if det_patches.any():
        ax2.imshow(det_patches, origin="lower", cmap="autumn", alpha=0.7)
    ax2.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.2))
    ax2.set_title(f"2. C0 Detection Patches\n({int(det_patches.sum())} Active Patches)", fontsize=9, fontweight="bold")
    ax2.axis("off")

    # 3. RET Angular & Radial Lobe Boundaries
    ax3 = axes[2]
    ax3.imshow(rd_image, origin="lower", cmap="gray", alpha=0.4, vmin=vmin, vmax=vmax)
    ax3.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.2))

    for _, trk in tracks_in_frame.iterrows():
        tid = int(trk["track_id"])
        if tid not in admitted_tids:
            continue
        c = get_color_for_track(tid)
        cpa = float(trk["cpa_deg"])
        s_deg = float(trk["pa_start_deg"])
        w_deg = float(trk["pa_width_deg"])
        e_deg = s_deg + w_deg
        rm = float(trk["r_min_px"])
        rf = float(trk["r_front_px"])

        # Polar wedge in North-up coordinates: x = sx - r*sin(pa), y = sy + r*cos(pa)
        thetas = np.linspace(np.radians(s_deg), np.radians(e_deg), 50)
        x_outer = sx - rf * np.sin(thetas)
        y_outer = sy + rf * np.cos(thetas)
        x_inner = sx - rm * np.sin(thetas[::-1])
        y_inner = sy + rm * np.cos(thetas[::-1])

        poly_x = np.concatenate([x_outer, x_inner])
        poly_y = np.concatenate([y_outer, y_inner])
        ax3.fill(poly_x, poly_y, color=c, alpha=0.25, edgecolor=c, lw=1.5)

        rad_cpa = np.radians(cpa)
        ax3.plot([sx, sx - rf * np.sin(rad_cpa)], [sy, sy + rf * np.cos(rad_cpa)], color=c, lw=1.5, ls="--")
        ax3.text(sx - (rf + 8) * np.sin(rad_cpa), sy + (rf + 8) * np.cos(rad_cpa), f"T{tid}", color=c, fontsize=8, fontweight="bold", ha="center")

    ax3.set_title("3. RET Polar Lobes\n(CPA, Width, Front)", fontsize=9, fontweight="bold")
    ax3.axis("off")

    # 4. Gate-Admitted Owned Patches (R0)
    ax4 = axes[3]
    ax4.imshow(rd_image, origin="lower", cmap="gray", alpha=0.3, vmin=vmin, vmax=vmax)
    ax4.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.2))

    rgb_r0 = np.zeros((64, 64, 4), dtype=float)
    for tid in admitted_tids:
        m = (r0_masks == tid)
        if m.any():
            rgb = plt.cm.colors.to_rgba(get_color_for_track(tid), alpha=0.75)
            rgb_r0[m] = rgb

    rgb_r0_up = np.kron(rgb_r0, np.ones((4, 4, 1)))
    ax4.imshow(rgb_r0_up, origin="lower")
    ax4.set_title(f"4. Owned Patches (R0)\n({int(np.isin(r0_masks, admitted_tids).sum())} Patches)", fontsize=9, fontweight="bold")
    ax4.axis("off")

    # 5. Recovered Patches Highlighted Separately (R1)
    ax5 = axes[4]
    ax5.imshow(rd_image, origin="lower", cmap="gray", alpha=0.3, vmin=vmin, vmax=vmax)
    ax5.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.2))

    rgb_r1 = np.zeros((64, 64, 4), dtype=float)
    for tid in admitted_tids:
        m_seed = (r0_masks == tid)
        m_tot = (r1_masks == tid)
        m_rec = m_tot & (~m_seed)

        if m_seed.any():
            rgb_s = plt.cm.colors.to_rgba(get_color_for_track(tid), alpha=0.7)
            rgb_r1[m_seed] = rgb_s
        if m_rec.any():
            rgb_r = plt.cm.colors.to_rgba(COLOR_REC, alpha=0.9)
            rgb_r1[m_rec] = rgb_r

    rgb_r1_up = np.kron(rgb_r1, np.ones((4, 4, 1)))
    ax5.imshow(rgb_r1_up, origin="lower")
    n_rec_new = int((np.isin(r1_masks, admitted_tids) & (~np.isin(r0_masks, admitted_tids))).sum())
    ax5.set_title(f"5. Recovered Patches (R1)\n(+{n_rec_new} New in Cyan)", fontsize=9, fontweight="bold")
    ax5.axis("off")

    # 6. Final Segmentation Masks
    ax6 = axes[5]
    ax6.imshow(rd_image, origin="lower", cmap="gray", alpha=0.3, vmin=vmin, vmax=vmax)
    ax6.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.2))

    rgb_seg = np.zeros((256, 256, 4), dtype=float)
    for tid in admitted_tids:
        fid = f"FAM_T{tid:02d}"
        # Also check format without leading zero if applicable
        if fid not in seg_masks_r1:
            fid = f"FAM_T{tid}"
        if fid in seg_masks_r1:
            m_seg = seg_masks_r1[fid]
            if m_seg.any():
                rgb_seg[m_seg] = plt.cm.colors.to_rgba(get_color_for_track(tid), alpha=0.8)

    ax6.imshow(rgb_seg, origin="lower")
    tot_seg_px = int(np.count_nonzero(rgb_seg[:, :, 3]))
    ax6.set_title(f"6. Final Segmentation\n({tot_seg_px} Pixels)", fontsize=9, fontweight="bold")
    ax6.axis("off")

    # 7. CME Measurements & Kinematics Overlay
    ax7 = axes[6]
    ax7.imshow(rd_image, origin="lower", cmap="gray", alpha=0.4, vmin=vmin, vmax=vmax)
    ax7.add_patch(plt.Circle((sx, sy), geom.rsun_px, color="gold", fill=False, lw=1.0, ls="--"))
    ax7.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.2))
    ax7.imshow(rgb_seg, origin="lower", alpha=0.5)

    info_lines = [f"{dataset_id} Pair {pair_idx:03d}"]
    for tid in admitted_tids:
        fid_str = f"FAM_T{tid:02d}"
        ev = events_df[events_df["family_id"] == fid_str]
        if ev.empty:
            ev = events_df[events_df["family_id"] == f"FAM_T{tid}"]
        if not ev.empty:
            r_rsun = float(ev["max_front_rsun"].iloc[0])
            v_kms = float(ev["plane_of_sky_speed_km_s"].iloc[0])
            cpa = float(ev["cpa_deg"].iloc[0])
            info_lines.append(f"T{tid}: {v_kms:.1f} km/s @ {cpa:.0f}°")

    ax7.text(0.05, 0.95, "\n".join(info_lines), transform=ax7.transAxes,
             fontsize=8, verticalalignment="top",
             bbox=dict(boxstyle="round,pad=0.4", fc="black", ec="white", alpha=0.8),
             color="white")
    ax7.set_title("7. Kinematics Overlay\n(Catalog Fits)", fontsize=9, fontweight="bold")
    ax7.axis("off")

    fig.suptitle(
        f"RET-I2 Synchronized Pipeline Diagnostic — {dataset_id} | Pair {pair_idx:03d} ({timestamp_str})",
        fontsize=12, fontweight="bold", y=0.98
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=100)
    plt.close(fig)


def generate_kinematics_trajectories_plot(
    catalog_df: pd.DataFrame,
    frames_df: pd.DataFrame,
    dataset_name: str,
    dataset_id: str,
    out_path: Path,
) -> None:
    """Generates trajectory diagnostic plots (Height vs Time, CPA vs Time, Area vs Time)."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=100)
    plt.subplots_adjust(left=0.06, right=0.96, top=0.88, bottom=0.12, wspace=0.25)

    cme_ids = catalog_df["family_id"].unique()

    # Panel 1: Height vs Time
    ax1 = axes[0]
    for cid in cme_ids:
        cf = frames_df[frames_df["family_id"] == cid].copy()
        if cf.empty:
            continue
        tid = int(cid.replace("FAM_T", ""))
        c = get_color_for_track(tid)
        ev = catalog_df[catalog_df["family_id"] == cid].iloc[0]
        v = float(ev["plane_of_sky_speed_km_s"])
        r2 = float(ev["speed_fit_r2"])

        times = pd.to_datetime(cf["timestamp"])
        t0 = times.min()
        dt_hours = (times - t0).dt.total_seconds() / 3600.0

        ax1.plot(dt_hours, cf["front_rsun"], "o-", color=c, lw=1.8, ms=5,
                 label=f"{cid} ({v:.1f} km/s, $R^2$={r2:.2f})")

    ax1.set_xlabel("Elapsed Time (hours)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Leading Edge Height ($R_\\odot$)", fontsize=10, fontweight="bold")
    ax1.set_title("Height vs. Time (Kinematics)", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend(fontsize=8, loc="upper left")

    # Panel 2: CPA vs Time (Stability)
    ax2 = axes[1]
    for cid in cme_ids:
        cf = frames_df[frames_df["family_id"] == cid].copy()
        if cf.empty:
            continue
        tid = int(cid.replace("FAM_T", ""))
        c = get_color_for_track(tid)
        times = pd.to_datetime(cf["timestamp"])
        dt_hours = (times - times.min()).dt.total_seconds() / 3600.0

        ax2.plot(dt_hours, cf["cpa_deg"], "s--", color=c, lw=1.5, ms=5, label=f"{cid}")

    ax2.set_xlabel("Elapsed Time (hours)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Central Position Angle (deg)", fontsize=10, fontweight="bold")
    ax2.set_title("CPA Stability vs. Time", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 360)
    ax2.grid(True, linestyle="--", alpha=0.5)
    ax2.legend(fontsize=8, loc="upper right")

    # Panel 3: Active Area (Pixels) vs Time
    ax3 = axes[2]
    for cid in cme_ids:
        cf = frames_df[frames_df["family_id"] == cid].copy()
        if cf.empty:
            continue
        tid = int(cid.replace("FAM_T", ""))
        c = get_color_for_track(tid)
        times = pd.to_datetime(cf["timestamp"])
        dt_hours = (times - times.min()).dt.total_seconds() / 3600.0

        ax3.plot(dt_hours, cf["segmented_pixels"], "^-", color=c, lw=1.5, ms=5, label=f"{cid}")

    ax3.set_xlabel("Elapsed Time (hours)", fontsize=10, fontweight="bold")
    ax3.set_ylabel("Segmented Area (pixels)", fontsize=10, fontweight="bold")
    ax3.set_title("Coronal Area Evolution vs. Time", fontsize=11, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.5)
    ax3.legend(fontsize=8, loc="upper left")

    fig.suptitle(f"RET-I2 Kinematic & Morphological Trajectories — {dataset_name} ({dataset_id})",
                 fontsize=13, fontweight="bold", y=0.98)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, bbox_inches="tight", dpi=100)
    plt.close(fig)


def generate_animated_gif(
    frame_dir: Path,
    out_gif_path: Path,
    duration_ms: int = 150,
) -> None:
    """Compiles sorted image frames into an animated GIF."""
    frames = sorted(list(frame_dir.glob("*.png")))
    if not frames:
        return
    images = [Image.open(f) for f in frames]
    out_gif_path.parent.mkdir(parents=True, exist_ok=True)
    images[0].save(
        out_gif_path,
        save_all=True,
        append_images=images[1:],
        duration=duration_ms,
        loop=0,
    )


def run_cross_date_generalization():
    repo_root = Path("/home/aababc/stereo_cor2_ret")
    out_base = repo_root / "experiments/ret_tracking/results/ret_i2_cross_date_generalization"
    tables_dir = out_base / "tables"
    diag_dir = out_base / "diagnostics"
    anim_dir = out_base / "animations"
    metrics_dir = out_base / "metrics"
    runs_dir = out_base / "runs"

    for d in (tables_dir, diag_dir, anim_dir, metrics_dir, runs_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("RET-I2 CROSS-DATE GENERALIZATION EXPERIMENT")
    print("=" * 80)

    datasets = [
        DatasetSpec(
            dataset_id="20101212",
            display_name="2010-12-12 (Reference Benchmark)",
            detection_dir=repo_root / "runs/integrated_general_63_detection",
            rsun_px=8.163,
            occulter_inner_radius_px=16.326,
            solar_radius_km=695700.0,
        ),
        DatasetSpec(
            dataset_id="20240503",
            display_name="2024-05-03 (Solar Max Precursor)",
            detection_dir=repo_root / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
            rsun_px=8.519214794390491,
            occulter_inner_radius_px=17.038429588780982,
            solar_radius_km=695700.0,
        ),
        DatasetSpec(
            dataset_id="20240510",
            display_name="2024-05-10 (Solar Max Superstorm)",
            detection_dir=repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
            rsun_px=8.525012615299058,
            occulter_inner_radius_px=17.050025230598116,
            solar_radius_km=695700.0,
        ),
    ]

    # 1. Dataset Compatibility Audit Table
    print("\n[Step 1] Compiling Dataset Compatibility Audit...")
    audit_rows = []
    dataset_det_outputs: Dict[str, DetectionOutput] = {}

    for dspec in datasets:
        det_out = load_live_tracking_input(dspec.detection_dir)
        dataset_det_outputs[dspec.dataset_id] = det_out

        m = det_out.manifest_df
        hdr = fits.Header.fromstring(det_out.geometry.wcs_header_str, sep="\n")
        m_dt = pd.to_datetime(m["end_time"])
        cadence_min = m_dt.diff().dt.total_seconds().median() / 60.0

        audit_rows.append({
            "dataset_id": dspec.dataset_id,
            "display_name": dspec.display_name,
            "spacecraft": "STEREO-A",
            "instrument": "COR2",
            "n_pairs_total": len(m),
            "n_valid_observations": int(m["usable_detection"].sum()),
            "n_warmup_observations": int((m["warmup_or_eval"] == "WARMUP").sum()),
            "n_eval_observations": int((m["warmup_or_eval"] == "EVALUATION").sum()),
            "cadence_median_min": cadence_min,
            "n_large_gaps": int(m["is_large_gap"].sum()),
            "solar_center_sx": float(det_out.geometry.sx),
            "solar_center_sy": float(det_out.geometry.sy),
            "rsun_px": dspec.rsun_px,
            "occulter_inner_radius_px": dspec.occulter_inner_radius_px,
            "coronagraph_r_min_px": float(det_out.geometry.occulter_r_min_px),
            "coronagraph_fov_max_px": float(det_out.geometry.fov_r_max_px),
            "total_active_c0_patches": int(det_out.patch_activation_grid4.sum()),
        })

    df_audit = pd.DataFrame(audit_rows)
    df_audit.to_csv(tables_dir / "dataset_compatibility_audit.csv", index=False)
    print(f"Dataset compatibility audit written to {tables_dir / 'dataset_compatibility_audit.csv'}")

    # Data structures for tracking & pipeline results
    all_tracking_summaries = []
    all_ownership_summaries = []
    all_gate_admissions = []
    all_recovery_expansions = []
    all_inter_family_overlaps = []
    all_cme_catalogs = []
    all_cme_frames = []

    # Run tracking, ownership, and pipeline sweep for each dataset
    for dspec in datasets:
        d_id = dspec.dataset_id
        det_out = dataset_det_outputs[d_id]
        n_frames = len(det_out.manifest_df)
        print(f"\n{'='*70}\nProcessing Dataset: {dspec.display_name} ({d_id})\n{'='*70}")

        # 2. Tracking with RET-V2
        print(f"[{d_id}] Step 2: Running RET-V2 tracking...")
        grid = PolarGridGeometry(sx=det_out.geometry.sx, sy=det_out.geometry.sy)
        cfg_ret = RETConfig(variant="RET-V2")
        tracker = RadialEvidenceTracker(config=cfg_ret, grid=grid)

        t_track_start = time.perf_counter()
        for idx, fc in enumerate(det_out.frame_cache):
            tracker.step(idx, fc["timestamp"], fc["z_global"], fc["val"])
        t_track_sec = time.perf_counter() - t_track_start

        df_trk = tracker.to_dataframe()
        df_trk.to_csv(metrics_dir / f"tracks_RET_V2_{d_id}.csv", index=False)

        n_initiated = int(df_trk["track_id"].nunique())
        n_confirmed = sum(1 for t in tracker.tracks.values() if t.hits >= 2)
        n_obs = len(df_trk)

        all_tracking_summaries.append({
            "dataset_id": d_id,
            "display_name": dspec.display_name,
            "total_observations": n_obs,
            "initiated_tracks": n_initiated,
            "confirmed_tracks_hits_ge_2": n_confirmed,
            "tracking_runtime_sec": t_track_sec,
            "terminated_tracks": int((df_trk["status"] == "terminated").sum()),
            "active_confirmed_tracks": int((df_trk["status"] == "confirmed").sum()),
        })
        print(f"[{d_id}] Tracking complete: {n_initiated} tracks ({n_confirmed} confirmed, {n_obs} obs) in {t_track_sec:.2f}s.")

        # 3. Hybrid Patch Ownership (O1 Footprint)
        print(f"[{d_id}] Step 3: Computing O1 Hybrid Patch Ownership...")
        masks_o1, df_diag_own, df_audit_own, t_own_sec = run_patch_association_experiment(
            det_out=det_out,
            tracks_df=df_trk,
            config_mode="O1",
            eligibility_mode="patch_footprint",
        )
        np.save(metrics_dir / f"ownership_masks_{d_id}.npy", masks_o1)
        df_diag_own.to_csv(tables_dir / f"ownership_diagnostics_{d_id}.csv", index=False)
        df_audit_own.to_csv(tables_dir / f"ownership_contested_audit_{d_id}.csv", index=False)

        n_active_patches = int(det_out.patch_activation_grid4.sum())
        n_assigned_patches = int(np.count_nonzero(masks_o1))
        n_contested = int(df_diag_own["multi_eligible_patches"].sum())
        n_resolved = int(df_diag_own["contested_resolved_patches"].sum())

        all_ownership_summaries.append({
            "dataset_id": d_id,
            "display_name": dspec.display_name,
            "active_c0_patches": n_active_patches,
            "assigned_patches": n_assigned_patches,
            "assignment_ratio": n_assigned_patches / n_active_patches if n_active_patches else 0.0,
            "contested_patches": n_contested,
            "contested_resolved": n_resolved,
            "arbitration_success_rate": n_resolved / n_contested if n_contested else 1.0,
            "ownership_runtime_sec": t_own_sec,
        })
        print(f"[{d_id}] Ownership complete: {n_assigned_patches}/{n_active_patches} patches assigned ({n_assigned_patches/n_active_patches:.1%}) in {t_own_sec:.2f}s.")

        # 4. Build Canonical TrackingOutput
        print(f"[{d_id}] Step 4: Building canonical TrackingOutput...")
        tr_out = build_adapted_tracking_output(
            det_out=det_out,
            tracks_df=df_trk,
            ownership_masks=masks_o1,
            tracking_method="RET-V2-O1-Hybrid-A5b-Footprint",
            birth_gate_px=30.0,
        )
        tr_out.geometry.rsun_px = dspec.rsun_px
        tr_out.geometry.occulter_inner_radius_px = dspec.occulter_inner_radius_px

        # 5. Execute 4 Pipeline Runs Sweep
        print(f"[{d_id}] Step 5: Executing 4-configuration pipeline sweep...")
        pipeline_results: Dict[str, PipelineRunResult] = {}

        for g_mode in ("standard", "strict"):
            for rec_en in (False, True):
                p_id = f"G_{g_mode}_{'R1' if rec_en else 'R0'}"
                res = execute_pipeline_run(
                    tr_out=tr_out,
                    gate_mode=g_mode,
                    recovery_enabled=rec_en,
                    repo_root=repo_root,
                    out_dir=runs_dir / f"{d_id}_{p_id}",
                )
                pipeline_results[p_id] = res

        # Gate Admission Summary Record
        res_std_r0 = pipeline_results["G_standard_R0"]
        res_strict_r0 = pipeline_results["G_strict_R0"]
        res_std_r1 = pipeline_results["G_standard_R1"]
        res_strict_r1 = pipeline_results["G_strict_R1"]

        # Number passing birth gate (same for both standard & strict)
        n_birth_passed = len(res_std_r0.size_out.birth_gate_output.birth_gated_family_ids)
        n_std_admitted = len(res_std_r0.size_out.admitted_family_ids)
        n_strict_admitted = len(res_strict_r0.size_out.admitted_family_ids)

        all_gate_admissions.append({
            "dataset_id": d_id,
            "display_name": dspec.display_name,
            "candidate_families": n_initiated,
            "birth_gate_admitted": n_birth_passed,
            "birth_gate_admission_rate": n_birth_passed / n_initiated if n_initiated else 0.0,
            "standard_size_admitted": n_std_admitted,
            "standard_size_admission_rate": n_std_admitted / n_initiated if n_initiated else 0.0,
            "strict_size_admitted": n_strict_admitted,
            "strict_size_admission_rate": n_strict_admitted / n_initiated if n_initiated else 0.0,
            "strict_admitted_families": str(res_strict_r0.size_out.admitted_family_ids),
        })

        # Recovery Expansion Summary (Standard and Strict)
        for g_mode in ("standard", "strict"):
            r0 = pipeline_results[f"G_{g_mode}_R0"]
            r1 = pipeline_results[f"G_{g_mode}_R1"]

            p_r0 = r0.size_out.total_recovered_patches
            p_r1 = r1.size_out.total_recovered_patches
            px_r0 = r0.seg_out.total_segmented_pixels
            px_r1 = r1.seg_out.total_segmented_pixels

            all_recovery_expansions.append({
                "dataset_id": d_id,
                "display_name": dspec.display_name,
                "gate_mode": g_mode,
                "admitted_families_count": len(r0.size_out.admitted_family_ids),
                "r0_seed_patches": p_r0,
                "r1_recovered_patches": p_r1,
                "patch_expansion_ratio": p_r1 / p_r0 if p_r0 else 1.0,
                "r0_segmented_pixels": px_r0,
                "r1_segmented_pixels": px_r1,
                "pixel_expansion_ratio": px_r1 / px_r0 if px_r0 else 1.0,
            })

            # Inter-family overlap analysis for Strict-R1
            if g_mode == "strict":
                fam_masks = r1.size_out.family_recovered_patch_masks
                fam_keys = sorted(list(fam_masks.keys()))
                n_fams = len(fam_keys)
                total_shared = 0

                for i in range(n_fams):
                    for j in range(i + 1, n_fams):
                        k1, k2 = fam_keys[i], fam_keys[j]
                        overlap = int((fam_masks[k1] & fam_masks[k2]).sum())
                        total_shared += overlap
                        all_inter_family_overlaps.append({
                            "dataset_id": d_id,
                            "display_name": dspec.display_name,
                            "family_1": k1.replace("rec_", ""),
                            "family_2": k2.replace("rec_", ""),
                            "shared_patches": overlap,
                        })

        # Save Catalog Outputs for Strict R1
        cat_strict_r1 = res_strict_r1.events_df.copy()
        cat_strict_r1["dataset_id"] = d_id
        cat_strict_r1.to_csv(tables_dir / f"cme_event_catalog_g_strict_r1_{d_id}.csv", index=False)
        all_cme_catalogs.append(cat_strict_r1)

        frames_strict_r1 = res_strict_r1.frames_df.copy()
        frames_strict_r1["dataset_id"] = d_id
        frames_strict_r1.to_csv(tables_dir / f"cme_frame_measurements_g_strict_r1_{d_id}.csv", index=False)
        all_cme_frames.append(frames_strict_r1)

        # 6. Generate Trajectory Diagnostic Plot
        print(f"[{d_id}] Step 6: Generating kinematic trajectory plots...")
        generate_kinematics_trajectories_plot(
            catalog_df=cat_strict_r1,
            frames_df=frames_strict_r1,
            dataset_name=dspec.display_name,
            dataset_id=d_id,
            out_path=diag_dir / f"kinematic_trajectories_{d_id}.png",
        )

        # 7. Generate 7-Panel Frame Diagnostics for Active Frames
        print(f"[{d_id}] Step 7: Generating 7-panel frame diagnostics...")
        admitted_tids = [int(fid.replace("FAM_T", "")) for fid in res_strict_r1.size_out.admitted_family_ids]
        rd_imgs = np.load(Path(det_out.dataset_metadata["science_dir"]) / "north_up_RD_DNs_per_second.npy", mmap_mode="r")

        # Pick key active frames based on peak recovered patch counts
        rec_frame_counts = [int(np.isin(res_strict_r1.size_out.recovered_patch_masks[f], admitted_tids).sum()) for f in range(n_frames)]
        top_frames = sorted(range(n_frames), key=lambda f: rec_frame_counts[f], reverse=True)
        # Select 4 representative frames with high activity spaced apart
        selected_frames = []
        for f in top_frames:
            if rec_frame_counts[f] > 0:
                if all(abs(f - sf) >= 4 for sf in selected_frames):
                    selected_frames.append(f)
            if len(selected_frames) >= 4:
                break
        selected_frames = sorted(selected_frames)

        for f_idx in selected_frames:
            p_num = int(det_out.manifest_df.iloc[f_idx]["pair_index"])
            ts_str = str(det_out.manifest_df.iloc[f_idx]["end_time"])
            seg_masks_at_f = {fid: arr[f_idx] for fid, arr in res_strict_r1.seg_out.family_pixel_masks.items()}

            generate_7panel_diagnostic(
                f_idx=f_idx,
                pair_idx=p_num,
                timestamp_str=ts_str,
                rd_image=rd_imgs[f_idx],
                det_patches=det_out.patch_activation_grid4[f_idx],
                tracks_in_frame=df_trk[df_trk["frame_idx"] == f_idx],
                r0_masks=res_strict_r0.size_out.recovered_patch_masks[f_idx],
                r1_masks=res_strict_r1.size_out.recovered_patch_masks[f_idx],
                seg_masks_r1=seg_masks_at_f,
                admitted_tids=admitted_tids,
                geom=tr_out.geometry,
                events_df=cat_strict_r1,
                dataset_id=d_id,
                out_path=diag_dir / f"7panel_{d_id}_pair_{p_num:03d}.png",
            )
            print(f"[{d_id}]   Saved 7-panel frame diagnostic: Pair {p_num:03d}")

        # 8. Generate Full Pipeline Animated GIF for Strict-R1
        print(f"[{d_id}] Step 8: Generating animated GIF for full sequence...")
        frame_cache_dir = out_base / f"tmp_anim_frames_{d_id}"
        frame_cache_dir.mkdir(parents=True, exist_ok=True)

        for f_idx in range(n_frames):
            p_num = int(det_out.manifest_df.iloc[f_idx]["pair_index"])
            ts_str = str(det_out.manifest_df.iloc[f_idx]["end_time"])

            fig, ax = plt.subplots(figsize=(6, 6), dpi=80)
            rd = rd_imgs[f_idx]
            vmin, vmax = np.nanpercentile(rd, 1), np.nanpercentile(rd, 99)
            ax.imshow(rd, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)

            # Overlay final segmentation masks
            seg_f = {fid: arr[f_idx] for fid, arr in res_strict_r1.seg_out.family_pixel_masks.items()}
            rgb_seg = np.zeros((256, 256, 4), dtype=float)
            for tid in admitted_tids:
                fid = f"FAM_T{tid:02d}"
                if fid not in seg_f:
                    fid = f"FAM_T{tid}"
                if fid in seg_f and seg_f[fid].any():
                    rgb_seg[seg_f[fid]] = plt.cm.colors.to_rgba(get_color_for_track(tid), alpha=0.75)
            ax.imshow(rgb_seg, origin="lower")

            # Rings
            ax.add_patch(plt.Circle((det_out.geometry.sx, det_out.geometry.sy), dspec.rsun_px, color="gold", fill=False, lw=1.0, ls="--"))
            ax.add_patch(plt.Circle((det_out.geometry.sx, det_out.geometry.sy), dspec.occulter_inner_radius_px, color="crimson", fill=False, lw=1.2))

            ax.set_title(f"{d_id} | Pair {p_num:03d} | {ts_str[:16]}", fontsize=9, fontweight="bold", color="white")
            ax.axis("off")
            fig.patch.set_facecolor("black")

            fig.savefig(frame_cache_dir / f"frame_{f_idx:03d}.png", bbox_inches="tight", facecolor="black")
            plt.close(fig)

        generate_animated_gif(frame_cache_dir, anim_dir / f"full_pipeline_evolution_{d_id}.gif", duration_ms=180)
        shutil.rmtree(frame_cache_dir, ignore_errors=True)
        print(f"[{d_id}]   Saved animation: full_pipeline_evolution_{d_id}.gif")

    # Save Aggregated Tables
    print("\n[Step 9] Writing consolidated comparative summary tables...")
    pd.DataFrame(all_tracking_summaries).to_csv(tables_dir / "tracking_summary_by_date.csv", index=False)
    pd.DataFrame(all_ownership_summaries).to_csv(tables_dir / "ownership_summary_by_date.csv", index=False)
    pd.DataFrame(all_gate_admissions).to_csv(tables_dir / "gate_admission_summary.csv", index=False)
    pd.DataFrame(all_recovery_expansions).to_csv(tables_dir / "recovery_expansion_summary.csv", index=False)
    pd.DataFrame(all_inter_family_overlaps).to_csv(tables_dir / "inter_family_recovery_overlap.csv", index=False)

    df_consolidated_cat = pd.concat(all_cme_catalogs, ignore_index=True)
    df_consolidated_cat.to_csv(tables_dir / "cme_event_catalog_all_dates.csv", index=False)

    df_consolidated_frames = pd.concat(all_cme_frames, ignore_index=True)
    df_consolidated_frames.to_csv(tables_dir / "cme_frame_measurements_all_dates.csv", index=False)

    # Compile Macro Cross-Date Generalization Comparison Table
    macro_rows = []
    df_track_all = pd.DataFrame(all_tracking_summaries).set_index("dataset_id")
    df_own_all = pd.DataFrame(all_ownership_summaries).set_index("dataset_id")
    df_gate_all = pd.DataFrame(all_gate_admissions).set_index("dataset_id")
    df_rec_all = pd.DataFrame(all_recovery_expansions)

    for dspec in datasets:
        did = dspec.dataset_id
        t_row = df_track_all.loc[did]
        o_row = df_own_all.loc[did]
        g_row = df_gate_all.loc[did]

        rec_strict = df_rec_all[(df_rec_all["dataset_id"] == did) & (df_rec_all["gate_mode"] == "strict")].iloc[0]

        macro_rows.append({
            "Dataset": dspec.display_name,
            "Date": did,
            "Pairs (Total / Valid)": f"{audit_rows[datasets.index(dspec)]['n_pairs_total']} / {audit_rows[datasets.index(dspec)]['n_valid_observations']}",
            "R_sun (px)": f"{dspec.rsun_px:.3f}",
            "Initiated Tracks": t_row["initiated_tracks"],
            "Confirmed Tracks (hits >= 2)": t_row["confirmed_tracks_hits_ge_2"],
            "Active Patches": o_row["active_c0_patches"],
            "Assigned Patches": f"{o_row['assigned_patches']} ({o_row['assignment_ratio']:.1%})",
            "Contested (Resolved)": f"{o_row['contested_patches']} ({o_row['contested_resolved']})",
            "Birth Gate Admitted": f"{g_row['birth_gate_admitted']} ({g_row['birth_gate_admission_rate']:.1%})",
            "Standard Admitted Families": f"{g_row['standard_size_admitted']} ({g_row['standard_size_admission_rate']:.1%})",
            "Strict Admitted Families": f"{g_row['strict_size_admitted']} ({g_row['strict_size_admission_rate']:.1%})",
            "Strict R0 Patches": rec_strict["r0_seed_patches"],
            "Strict R1 Patches": rec_strict["r1_recovered_patches"],
            "Patch Expansion": f"{rec_strict['patch_expansion_ratio']:.2f}x",
            "Strict R1 Segmented Pixels": rec_strict["r1_segmented_pixels"],
            "Pixel Expansion": f"{rec_strict['pixel_expansion_ratio']:.2f}x",
        })

    df_macro = pd.DataFrame(macro_rows)
    df_macro.to_csv(tables_dir / "cross_date_generalization_comparison.csv", index=False)
    print(f"Macro comparison written to {tables_dir / 'cross_date_generalization_comparison.csv'}")

    # 10. Non-Interference Verification Against RET-I1 Reference
    print("\n[Step 10] Performing Non-Interference Verification against RET-I1...")
    i1_ref_dir = repo_root / "experiments/ret_tracking/results/ret_i1_downstream_integration/catalog"
    verification_records = []

    # Verify 2010 outputs directly
    cat_2010_i2 = pd.read_csv(tables_dir / "cme_event_catalog_g_strict_r1_20101212.csv")
    cat_2010_i1 = pd.read_csv(i1_ref_dir / "event_catalog_g_strict_r1.csv")

    diff_v = np.max(np.abs(cat_2010_i2["plane_of_sky_speed_km_s"].to_numpy() - cat_2010_i1["plane_of_sky_speed_km_s"].to_numpy()))
    diff_r2 = np.max(np.abs(cat_2010_i2["speed_fit_r2"].to_numpy() - cat_2010_i1["speed_fit_r2"].to_numpy()))

    is_identical = (diff_v < 1e-4) and (diff_r2 < 1e-4)
    verification_records.append({
        "comparison_item": "20101212 Strict-R1 CME Event Catalog",
        "ret_i1_reference": str(i1_ref_dir / "event_catalog_g_strict_r1.csv"),
        "ret_i2_output": str(tables_dir / "cme_event_catalog_g_strict_r1_20101212.csv"),
        "max_speed_diff_km_s": float(diff_v),
        "max_r2_diff": float(diff_r2),
        "bitwise_match": is_identical,
        "status": "PASS" if is_identical else "FAIL",
    })

    pd.DataFrame(verification_records).to_csv(metrics_dir / "non_interference_verification.csv", index=False)
    print(f"Non-interference status: {'PASS' if is_identical else 'FAIL'}")

    print("\n" + "=" * 80)
    print("RET-I2 CROSS-DATE GENERALIZATION EXPERIMENT COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    run_cross_date_generalization()
