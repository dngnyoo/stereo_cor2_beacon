"""Full Sequence Experiment Runner for RET-V2 Patch Association & Hybrid A5b Ownership.

Executes:
- O0 (Direct Assignment)
- O1 (Hybrid Ownership: Temporal Priority + A5b Voronoi)
- O2 (Temporal Ablation: Pure A5b Voronoi)
Across both:
- 'patch_center' eligibility (the primary requested configuration)
- 'patch_footprint' eligibility (evaluates contested patch arbitration on overlapping boundaries)

Generates:
- Comprehensive CSV tables under results/ret_standard_integration/
- Multi-panel visual comparisons for key pairs (Pairs 36-38, Pairs 44-46, Pair 61)
- Full-sequence synchronized animation
- Downstream gate integration analysis (Stage 4, Stage 5A, Stage 5B)
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.context import PipelineContext
from cme_pipeline.core.stage import AssociationOutput, BirthGateOutput, SizeGateOutput
from cme_pipeline.live_tracking_input import load_live_tracking_input
from cme_pipeline.stages.association.v01_identity_association import IdentityAssociationStage
from cme_pipeline.stages.gates.v01_birth_radius_gate import FamilyBirthRadiusGateStage
from cme_pipeline.stages.gates.v01_family_size_gate import FamilySizeGateStage
from experiments.ret_tracking.ret_patch_association import (
    build_adapted_tracking_output,
    compute_frame_patch_eligibility,
    run_patch_association_experiment,
)


# Distinct visual palette for track IDs
TRACK_COLORS = {
    1: "#1f77b4", 7: "#aec7e8", 8: "#ff7f0e", 9: "#ffbb78", 10: "#2ca02c",
    11: "#98df8a", 16: "#d62728", 17: "#ff9896", 20: "#9467bd", 21: "#c5b0d5",
    22: "#8c564b", 24: "#c49c94", 25: "#e377c2", 26: "#f7b6d2", 27: "#7f7f7f",
    28: "#c7c7c7", 29: "#bcbd22", 30: "#dbdb8d", 31: "#17becf", 33: "#9edae5",
    34: "#393b79", 35: "#5254a3", 40: "#6b6ecf", 41: "#00e676", 42: "#ff5252",
    43: "#ff7043", 44: "#ffa726", 45: "#ab47bc", 46: "#7e57c2", 47: "#26c6da",
    49: "#ff1744", 50: "#00b0ff", 51: "#ffea00", 52: "#00e5ff", 53: "#76ff03",
    54: "#cddc39", 56: "#ffc107", 60: "#ff9100", 61: "#ff3d00", 64: "#8bc34a",
    65: "#4caf50", 66: "#009688", 67: "#00bcd4", 68: "#03a9f4", 69: "#2196f3",
    70: "#3f51b5", 71: "#673ab7", 73: "#9c27b0", 74: "#e91e63", 75: "#f44336",
}


def get_track_color(tid: int) -> str:
    """Returns stable distinct hex color for track ID."""
    if tid in TRACK_COLORS:
        return TRACK_COLORS[tid]
    # Fallback deterministic pseudo-random hex
    np.random.seed(tid * 37)
    rgb = np.random.rand(3) * 0.7 + 0.3
    return f"#{int(rgb[0]*255):02x}{int(rgb[1]*255):02x}{int(rgb[2]*255):02x}"


def main() -> None:
    repo_root = Path("/home/aababc/stereo_cor2_ret").resolve()
    det_dir = repo_root / "runs/integrated_general_63_detection"
    tracks_csv = repo_root / "experiments/ret_tracking/results/ret_v2_elapsed_time/metrics/tracks_RET_V2.csv"
    rd_file = repo_root / "runs/dual_archive_20101212/preprocessed/north_up_RD_DNs_per_second.npy"

    out_base = repo_root / "experiments/ret_tracking/results/ret_standard_integration"
    diag_dir = out_base / "diagnostics"
    tables_dir = out_base / "tables"
    vis_dir = out_base / "visualizations"
    anim_dir = out_base / "animations"

    for d in (diag_dir, tables_dir, vis_dir, anim_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STEP 1: Loading Inputs & Verifying Provenance")
    print("=" * 80)
    det_out = load_live_tracking_input(det_dir)
    df_tracks = pd.read_csv(tracks_csv)
    rd_images = np.load(rd_file, mmap_mode="r")

    n_frames = len(det_out.manifest_df)
    n_active_patches_total = int(det_out.patch_activation_grid4.sum())
    print(f"Loaded {n_frames} frames from {det_dir}")
    print(f"Total active C0 detection patches: {n_active_patches_total}")
    print(f"Total RET-V2 observations: {len(df_tracks)} across {df_tracks['track_id'].nunique()} unique tracks")

    # =========================================================================
    # STEP 2: Running Controlled Experiments (O0, O1, O2)
    # =========================================================================
    configs = [
        ("O0", "patch_center", "O0_Direct_Center"),
        ("O1", "patch_center", "O1_Hybrid_A5b_Center"),
        ("O2", "patch_center", "O2_Temporal_Ablation_Center"),
        ("O0", "patch_footprint", "O0_Direct_Footprint"),
        ("O1", "patch_footprint", "O1_Hybrid_A5b_Footprint"),
        ("O2", "patch_footprint", "O2_Temporal_Ablation_Footprint"),
    ]

    results: Dict[str, Dict[str, Any]] = {}

    for cfg_mode, elig_mode, label in configs:
        print(f"\nRunning {label} ({cfg_mode}, {elig_mode})...")
        masks, df_diag, df_audit, rtime = run_patch_association_experiment(
            det_out=det_out,
            tracks_df=df_tracks,
            config_mode=cfg_mode,
            eligibility_mode=elig_mode,
        )

        # Save artifacts
        df_diag.to_csv(tables_dir / f"diagnostics_{label}.csv", index=False)
        df_audit.to_csv(tables_dir / f"contested_audit_{label}.csv", index=False)
        np.save(diag_dir / f"ownership_masks_{label}.npy", masks)

        tot_assigned = int(np.count_nonzero(masks))
        tot_contested = int(df_diag["multi_eligible_patches"].sum())
        tot_resolved = int(df_diag["contested_resolved_patches"].sum())
        tot_unassigned_c = int(df_diag["contested_unassigned_patches"].sum())
        tot_changes = int(df_diag["ownership_changes_from_prev"].sum())

        results[label] = {
            "masks": masks,
            "df_diag": df_diag,
            "df_audit": df_audit,
            "runtime": rtime,
            "total_assigned": tot_assigned,
            "total_contested": tot_contested,
            "total_resolved": tot_resolved,
            "total_unassigned_contested": tot_unassigned_c,
            "total_changes": tot_changes,
        }

        print(f"  Assigned patches: {tot_assigned} / {n_active_patches_total} ({tot_assigned/n_active_patches_total*100:.1f}%)")
        print(f"  Contested patches: {tot_contested} (Resolved: {tot_resolved}, Unassigned: {tot_unassigned_c})")
        print(f"  Runtime: {rtime:.3f} s")

    # =========================================================================
    # STEP 3: Summary Comparison Table
    # =========================================================================
    summary_rows = []
    for label, res in results.items():
        summary_rows.append({
            "configuration": label,
            "total_active_detection_patches": n_active_patches_total,
            "total_assigned_patches": res["total_assigned"],
            "assignment_fraction": res["total_assigned"] / n_active_patches_total,
            "contested_patches": res["total_contested"],
            "contested_resolved": res["total_resolved"],
            "contested_unassigned": res["total_unassigned_contested"],
            "ownership_changes_sequence": res["total_changes"],
            "runtime_seconds": res["runtime"],
        })
    df_comp = pd.DataFrame(summary_rows)
    df_comp.to_csv(tables_dir / "ownership_configuration_comparison.csv", index=False)
    print("\n=== Configuration Summary ===")
    print(df_comp.to_string(index=False))

    # Per-track assigned patch counts across configurations
    track_ids = sorted(df_tracks["track_id"].unique())
    trk_summary_rows = []
    for tid in track_ids:
        trk_obs = df_tracks[df_tracks["track_id"] == tid]
        first_obs = trk_obs.iloc[0]
        row = {
            "track_id": tid,
            "hits": len(trk_obs),
            "cpa_first": first_obs["cpa_deg"],
            "birth_r_min": first_obs["r_min_px"],
            "birth_r_front": first_obs["r_front_px"],
        }
        for label, res in results.items():
            masks = res["masks"]
            assigned_cnt = int((masks == tid).sum())
            row[f"patches_{label}"] = assigned_cnt
        trk_summary_rows.append(row)
    df_trk_summary = pd.DataFrame(trk_summary_rows)
    df_trk_summary.to_csv(tables_dir / "per_track_patch_summary.csv", index=False)

    # =========================================================================
    # STEP 4: Downstream Gate Integration
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Evaluating Downstream CME Pipeline Gates")
    print("=" * 80)

    # Evaluate gates on O1_Hybrid_A5b_Center (primary) and O1_Hybrid_A5b_Footprint
    eval_labels = ["O1_Hybrid_A5b_Center", "O1_Hybrid_A5b_Footprint"]
    gate_eval_rows = []

    for label in eval_labels:
        masks = results[label]["masks"]

        # Run with two birth gate thresholds:
        # A) Standard baseline: max_birth_radius_px = 30.0
        # B) Harmonized RET threshold: max_birth_radius_px = 48.0
        for birth_thresh in (30.0, 48.0):
            # Run with two size gate modes:
            # 1) Standard: min_patches = 5, min_pairs = 1
            # 2) Strict persistence: min_patches = 10, min_pairs = 3, consecutive = True
            for size_mode, min_p, min_obs, consec in [
                ("Standard_p5_obs1", 5, 1, False),
                ("Strict_p10_obs3_consec", 10, 3, True),
            ]:
                tr_out = build_adapted_tracking_output(
                    det_out=det_out,
                    tracks_df=df_tracks,
                    ownership_masks=masks,
                    tracking_method=f"RET-V2-{label}",
                    birth_gate_px=birth_thresh,
                )

                cfg = PipelineConfig()
                cfg.run_name = f"test_ret_{label}_{birth_thresh:.0f}_{size_mode}"
                cfg.repo_root = str(repo_root)
                cfg.output_base_dir = "runs"
                cfg.birth_gate.max_birth_radius_px = birth_thresh
                cfg.size_gate.min_detected_patches = min_p
                cfg.size_gate.min_observed_pairs = min_obs
                cfg.size_gate.size_qualified_persistence = consec
                cfg.size_gate.consecutive_size_qualified = consec

                ctx = PipelineContext(cfg)

                # Stage 4: Identity Association
                assoc_out = IdentityAssociationStage().run(tr_out, cfg, ctx)

                # Stage 5A: Birth Radius Gate
                birth_out = FamilyBirthRadiusGateStage().run(assoc_out, cfg, ctx)

                # Stage 5B: Family Size Gate
                size_out = FamilySizeGateStage().run(birth_out, cfg, ctx)

                admitted_fams = size_out.admitted_family_ids
                admitted_trks = size_out.admitted_track_ids

                # Save family summary for this run
                out_name = f"family_summary_{label}_birth{birth_thresh:.0f}_{size_mode}.csv"
                size_out.family_summary_df.to_csv(tables_dir / out_name, index=False)

                gate_eval_rows.append({
                    "ownership_configuration": label,
                    "birth_gate_threshold_px": birth_thresh,
                    "size_gate_mode": size_mode,
                    "min_detected_patches": min_p,
                    "min_observed_pairs": min_obs,
                    "consecutive_size_qualified": consec,
                    "upstream_families": len(assoc_out.family_members),
                    "birth_gated_families_passed": len(birth_out.birth_gated_family_ids),
                    "admitted_families_count": len(admitted_fams),
                    "admitted_family_ids": str(admitted_fams),
                    "admitted_track_ids": str(admitted_trks),
                })

                print(f"[{label}] Birth <= {birth_thresh:.0f}px | {size_mode}: "
                      f"{len(birth_out.birth_gated_family_ids)} passed birth, "
                      f"{len(admitted_fams)} admitted families {admitted_fams}")

    df_gate_comp = pd.DataFrame(gate_eval_rows)
    df_gate_comp.to_csv(tables_dir / "downstream_gate_integration_comparison.csv", index=False)

    # =========================================================================
    # STEP 5: Visualizations
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 5: Generating Multi-Panel Visualizations & Sequence Animations")
    print("=" * 80)

    # Key diagnostic frames to render:
    # Pair 36, 37, 38 (East CME Track 41 / 40)
    # Pair 44, 45, 46 (Track 49 West CME & Track 50)
    # Pair 61 (Track 67 & Track 68)
    key_frames = [35, 36, 37, 43, 44, 45, 60]  # 0-indexed (Pairs 36, 37, 38, 44, 45, 46, 61)

    sx = float(det_out.geometry.sx)
    sy = float(det_out.geometry.sy)
    patch_pa = det_out.geometry.patch_pa
    patch_rad = det_out.geometry.patch_rad

    masks_o1 = results["O1_Hybrid_A5b_Footprint"]["masks"]
    df_audit_fp = results["O1_Hybrid_A5b_Footprint"]["df_audit"]

    for f_idx in key_frames:
        p_idx = f_idx + 1
        ts_str = str(det_out.manifest_df.iloc[f_idx]["end_time"])

        rd = np.asarray(rd_images[f_idx], dtype=np.float32)
        act_grid = det_out.patch_activation_grid4[f_idx]
        f_tracks = df_tracks[df_tracks["frame_idx"] == f_idx].copy()

        # Compute direct vs contested patches for this frame
        elig_fp = compute_frame_patch_eligibility(
            active_mask=act_grid,
            patch_pa=patch_pa,
            patch_rad=patch_rad,
            frame_tracks=f_tracks,
            pa_raster=det_out.geometry.pa_raster,
            rad_raster=det_out.geometry.radius_raster,
            mode="patch_footprint",
        )

        direct_mask = np.zeros((64, 64), dtype=np.int32)
        contested_mask = np.zeros((64, 64), dtype=bool)

        for (r, c), e_tids in elig_fp.items():
            if len(e_tids) == 1:
                direct_mask[r, c] = e_tids[0]
            elif len(e_tids) > 1:
                contested_mask[r, c] = True

        final_own = masks_o1[f_idx]

        # 6-panel comparison figure
        fig, axes = plt.subplots(2, 3, figsize=(18, 12), facecolor="#111111")
        plt.subplots_adjust(wspace=0.15, hspace=0.20, top=0.92, bottom=0.05, left=0.05, right=0.95)

        title_str = f"Pair {p_idx:03d} (UTC {ts_str}) — Hybrid RET-V2 & A5b Ownership Diagnostics"
        fig.suptitle(title_str, fontsize=16, fontweight="bold", color="white")

        # Robust contrast stretch for RD
        rd_valid = rd[np.isfinite(rd)]
        vmin, vmax = np.percentile(rd_valid, [1.0, 99.0]) if rd_valid.size else (-10, 10)

        # Panel 1: Original RD Image
        ax1 = axes[0, 0]
        ax1.set_facecolor("black")
        ax1.imshow(rd, cmap="gray", origin="lower", vmin=vmin, vmax=vmax)
        ax1.plot(sx, sy, "y+", markersize=10, markeredgewidth=2)
        ax1.set_title("1. Original Running Difference (RD)", color="white", fontsize=12)
        ax1.axis("off")

        # Panel 2: Detected Patches (C0)
        ax2 = axes[0, 1]
        ax2.set_facecolor("black")
        ax2.imshow(rd, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, alpha=0.5)
        # Overlay active patches as green tiles
        act_y, act_x = np.where(act_grid)
        for r, c in zip(act_y, act_x):
            rect = patches.Rectangle((c*4, r*4), 4, 4, linewidth=0.5, edgecolor="lime", facecolor="lime", alpha=0.4)
            ax2.add_patch(rect)
        ax2.plot(sx, sy, "y+", markersize=10, markeredgewidth=2)
        ax2.set_title(f"2. Original C0 Detections ({len(act_y)} patches)", color="white", fontsize=12)
        ax2.axis("off")

        # Panel 3: RET Angular & Radial Lobe Boundaries
        ax3 = axes[0, 2]
        ax3.set_facecolor("black")
        ax3.imshow(rd, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, alpha=0.5)
        theta_arr = np.linspace(0, 2*np.pi, 360)
        # Inner/outer FOV rings
        ax3.plot(sx + 22.0 * np.cos(theta_arr), sy + 22.0 * np.sin(theta_arr), "c--", linewidth=1, alpha=0.6)
        ax3.plot(sx + 122.5 * np.cos(theta_arr), sy + 122.5 * np.sin(theta_arr), "c--", linewidth=1, alpha=0.6)

        for _, trk in f_tracks.iterrows():
            tid = int(trk["track_id"])
            col = get_track_color(tid)
            cpa = float(trk["cpa_deg"])
            s = float(trk["pa_start_deg"])
            w = float(trk["pa_width_deg"])
            rf = float(trk["r_front_px"])
            rm = float(trk["r_min_px"])

            # Arc boundary in North-up WCS (origin="lower"):
            # PA measured CCW from North (+Y):
            # North (PA 0 deg) -> (sx, sy + r)
            # East (PA 90 deg) -> (sx - r, sy)  [Left]
            # South (PA 180 deg) -> (sx, sy - r)
            # West (PA 270 deg) -> (sx + r, sy)  [Right]
            arc_pas = np.linspace(s, s + w, 50)
            arc_rad = np.radians(arc_pas)
            # Front curve
            fx = sx - rf * np.sin(arc_rad)
            fy = sy + rf * np.cos(arc_rad)
            # Min curve
            mx = sx - rm * np.sin(arc_rad)
            my = sy + rm * np.cos(arc_rad)

            ax3.plot(fx, fy, color=col, linewidth=2, label=f"T{tid} (CPA {cpa:.0f}°)")
            ax3.plot(mx, my, color=col, linewidth=1, linestyle=":")
            # Radial boundary rays
            ax3.plot([mx[0], fx[0]], [my[0], fy[0]], color=col, linewidth=1)
            ax3.plot([mx[-1], fx[-1]], [my[-1], fy[-1]], color=col, linewidth=1)
            # CPA text
            cx = sx - (rf + 6) * np.sin(np.radians(cpa))
            cy = sy + (rf + 6) * np.cos(np.radians(cpa))
            ax3.text(cx, cy, f"T{tid}", color=col, fontsize=10, fontweight="bold", ha="center", va="center")

        ax3.plot(sx, sy, "y+", markersize=10, markeredgewidth=2)
        ax3.set_title(f"3. RET-V2 Lobe Boundaries ({len(f_tracks)} tracks)", color="white", fontsize=12)
        ax3.axis("off")

        # Panel 4: Directly Assigned Patches (Uncontested)
        ax4 = axes[1, 0]
        ax4.set_facecolor("black")
        ax4.imshow(rd, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, alpha=0.4)
        n_dir = int(np.count_nonzero(direct_mask))
        for r, c in zip(*np.where(direct_mask > 0)):
            tid = direct_mask[r, c]
            col = get_track_color(tid)
            rect = patches.Rectangle((c*4, r*4), 4, 4, linewidth=0.5, edgecolor=col, facecolor=col, alpha=0.6)
            ax4.add_patch(rect)
        # Unassigned active patches in gray
        for r, c in zip(*np.where((act_grid) & (direct_mask == 0))):
            rect = patches.Rectangle((c*4, r*4), 4, 4, linewidth=0.5, edgecolor="gray", facecolor="gray", alpha=0.3)
            ax4.add_patch(rect)
        ax4.plot(sx, sy, "y+", markersize=10, markeredgewidth=2)
        ax4.set_title(f"4. Directly Assigned Patches ({n_dir} assigned)", color="white", fontsize=12)
        ax4.axis("off")

        # Panel 5: Contested Patches Before Arbitration
        ax5 = axes[1, 1]
        ax5.set_facecolor("black")
        ax5.imshow(rd, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, alpha=0.4)
        n_con = int(contested_mask.sum())
        for r, c in zip(*np.where(direct_mask > 0)):
            tid = direct_mask[r, c]
            col = get_track_color(tid)
            rect = patches.Rectangle((c*4, r*4), 4, 4, linewidth=0.5, edgecolor=col, facecolor=col, alpha=0.5)
            ax5.add_patch(rect)
        # Highlight contested in yellow
        for r, c in zip(*np.where(contested_mask)):
            rect = patches.Rectangle((c*4, r*4), 4, 4, linewidth=1.5, edgecolor="yellow", facecolor="yellow", alpha=0.9)
            ax5.add_patch(rect)
        ax5.plot(sx, sy, "y+", markersize=10, markeredgewidth=2)
        ax5.set_title(f"5. Contested Boundary Patches ({n_con} highlighted yellow)", color="white", fontsize=12)
        ax5.axis("off")

        # Panel 6: Final Ownership After A5b Arbitration
        ax6 = axes[1, 2]
        ax6.set_facecolor("black")
        ax6.imshow(rd, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, alpha=0.4)
        n_fin = int(np.count_nonzero(final_own))
        for r, c in zip(*np.where(final_own > 0)):
            tid = final_own[r, c]
            col = get_track_color(tid)
            rect = patches.Rectangle((c*4, r*4), 4, 4, linewidth=0.5, edgecolor=col, facecolor=col, alpha=0.7)
            ax6.add_patch(rect)
        # Unassigned active patches in gray
        for r, c in zip(*np.where((act_grid) & (final_own == 0))):
            rect = patches.Rectangle((c*4, r*4), 4, 4, linewidth=0.5, edgecolor="dimgray", facecolor="dimgray", alpha=0.3)
            ax6.add_patch(rect)
        ax6.plot(sx, sy, "y+", markersize=10, markeredgewidth=2)
        ax6.set_title(f"6. Final Ownership After A5b Arbitration ({n_fin} owned)", color="white", fontsize=12)
        ax6.axis("off")

        save_path = vis_dir / f"hybrid_ownership_panel_pair_{p_idx:03d}.png"
        plt.savefig(save_path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        print(f"Saved visualization panel: {save_path.name}")

    # =========================================================================
    # STEP 6: Full Sequence Animation
    # =========================================================================
    print("\nGenerating full-sequence animation GIF (63 frames)...")
    anim_frames = []
    for f_idx in range(n_frames):
        p_idx = f_idx + 1
        ts_str = str(det_out.manifest_df.iloc[f_idx]["end_time"])

        rd = np.asarray(rd_images[f_idx], dtype=np.float32)
        act_grid = det_out.patch_activation_grid4[f_idx]
        f_tracks = df_tracks[df_tracks["frame_idx"] == f_idx].copy()
        own = masks_o1[f_idx]

        fig, ax = plt.subplots(figsize=(8, 8), facecolor="#111111")
        ax.set_facecolor("black")
        rd_valid = rd[np.isfinite(rd)]
        vmin, vmax = np.percentile(rd_valid, [1.0, 99.0]) if rd_valid.size else (-10, 10)
        ax.imshow(rd, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, alpha=0.5)

        # Draw owned patches
        for r, c in zip(*np.where(own > 0)):
            tid = own[r, c]
            col = get_track_color(tid)
            rect = patches.Rectangle((c*4, r*4), 4, 4, linewidth=0.5, edgecolor=col, facecolor=col, alpha=0.7)
            ax.add_patch(rect)

        # Draw unassigned active patches in gray
        for r, c in zip(*np.where((act_grid) & (own == 0))):
            rect = patches.Rectangle((c*4, r*4), 4, 4, linewidth=0.5, edgecolor="dimgray", facecolor="dimgray", alpha=0.3)
            ax.add_patch(rect)

        # Draw lobe boundaries
        for _, trk in f_tracks.iterrows():
            tid = int(trk["track_id"])
            col = get_track_color(tid)
            cpa = float(trk["cpa_deg"])
            s = float(trk["pa_start_deg"])
            w = float(trk["pa_width_deg"])
            rf = float(trk["r_front_px"])
            rm = float(trk["r_min_px"])

            arc_pas = np.linspace(s, s + w, 30)
            arc_rad = np.radians(arc_pas)
            fx = sx - rf * np.sin(arc_rad)
            fy = sy + rf * np.cos(arc_rad)
            mx = sx - rm * np.sin(arc_rad)
            my = sy + rm * np.cos(arc_rad)
            ax.plot(fx, fy, color=col, linewidth=1.5)
            ax.plot(mx, my, color=col, linewidth=1, linestyle=":")
            cx = sx - (rf + 6) * np.sin(np.radians(cpa))
            cy = sy + (rf + 6) * np.cos(np.radians(cpa))
            ax.text(cx, cy, f"T{tid}", color=col, fontsize=9, fontweight="bold", ha="center", va="center")

        ax.plot(sx, sy, "y+", markersize=8, markeredgewidth=1.5)
        ax.set_title(f"Pair {p_idx:03d} | UTC {ts_str} | Hybrid RET-V2 + A5b Ownership", color="white", fontsize=11)
        ax.axis("off")

        temp_img_path = anim_dir / f"frame_{f_idx:03d}.png"
        plt.savefig(temp_img_path, dpi=100, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()

        anim_frames.append(Image.open(temp_img_path))

    # Save animated GIF
    gif_path = anim_dir / "ret_v2_hybrid_a5b_ownership_sequence.gif"
    anim_frames[0].save(
        gif_path,
        save_all=True,
        append_images=anim_frames[1:],
        duration=250,  # 4 fps
        loop=0,
    )
    print(f"Generated animation: {gif_path.name} ({len(anim_frames)} frames)")

    # Clean up temporary frame PNGs
    for p in anim_dir.glob("frame_*.png"):
        p.unlink()

    print("\n" + "=" * 80)
    print("EXPERIMENT EXECUTION COMPLETE")
    print(f"All outputs stored in: {out_base}")
    print("=" * 80)


if __name__ == "__main__":
    main()
