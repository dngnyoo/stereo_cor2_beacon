r"""Full Diagnostic Runner for Signed RET Radial Evidence Investigation.

Executes:
1. RET-V2 reference tracking on all 63 pairs of 2010-12-12 STEREO-A COR2.
2. Independent extraction of positive (E_pos = max(Z, 0)) and negative (E_neg = max(-Z, 0)) evidence.
3. Track-conditioned signed evidence metrics for every RET-V2 track observation.
4. Non-interference verification ensuring reference tracks are unchanged.
5. 8-element synchronized frame-level diagnostic panels for all 63 pairs.
6. Synchronized 63-pair diagnostic GIF animation.
7. Observation-count group comparison (1, 2, 3-4, 5-9, 10+ obs).
8. Dedicated diagnostic plots for Case Studies (46-deg CME, Track 49, transient candidates).
9. Output provenance manifest and comprehensive metrics tables.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter

from cme_pipeline.cadence_selection import parse_timestamp
from cme_pipeline.utils.geometry import circular_diff_deg
from experiments.ret_tracking.ret_evidence_engine import (
    PolarGridGeometry,
    RadialCandidate,
    FrameRadialEvidenceResult,
)
from experiments.ret_tracking.ret_tracker import (
    RETConfig,
    RadialEvidenceTracker,
    RETTrack,
    RETTrackObservation,
    FrameRETResult,
)
from experiments.ret_tracking.signed_evidence_engine import (
    compute_signed_pixel_evidence,
    sample_signed_polar_evidence,
    accumulate_signed_radial_evidence,
    extract_track_signed_diagnostics,
    TrackSignedDiagnostics,
)


class SignedRETDiagnosticRunner:
    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.data_dir = root_dir / "runs/dual_archive_20101212/preprocessed"
        self.out_base = root_dir / "experiments/ret_tracking/results/signed_evidence_diagnostics"

        # Output subdirectories
        self.configs_dir = self.out_base / "configs"
        self.metrics_dir = self.out_base / "metrics"
        self.frame_diag_dir = self.out_base / "frame_diagnostics"
        self.track_diag_dir = self.out_base / "track_diagnostics"
        self.anim_dir = self.out_base / "animations"

        for d in [
            self.configs_dir,
            self.metrics_dir,
            self.frame_diag_dir,
            self.track_diag_dir,
            self.anim_dir,
        ]:
            d.mkdir(parents=True, exist_ok=True)

        # 1. Load manifest and RD data
        self.manifest = pd.read_csv(self.data_dir / "01_rd_manifest.csv")
        self.n_frames = len(self.manifest)
        self.rd_images = np.load(self.data_dir / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        self.valid_masks = np.load(self.data_dir / "north_up_pair_valid_masks.npy", mmap_mode="r")

        # 2. Solar geometry from WCS
        hdr_str = (self.data_dir / "target_wcs_header.txt").read_text(encoding="utf-8")
        self.wcs = WCS(fits.Header.fromstring(hdr_str, sep="\n"))
        sx, sy = self.wcs.world_to_pixel_values(0.0, 0.0)
        self.sx = float(sx)
        self.sy = float(sy)
        self.grid = PolarGridGeometry(sx=self.sx, sy=self.sy)
        self.timestamps = [parse_timestamp(t) for t in self.manifest["end_time"]]

        # 3. Precompute standardized smoothed z-score maps Z(x, y)
        print(f"Precomputing standardized z-scores for {self.n_frames} frames...")
        self.z_maps = self._precompute_z_maps()

    def _precompute_z_maps(self, gaussian_sigma: float = 1.0) -> np.ndarray:
        z_maps = np.zeros((self.n_frames, 256, 256), dtype=np.float32)
        for idx in range(self.n_frames):
            image = np.asarray(self.rd_images[idx], dtype=np.float32)
            val = np.asarray(self.valid_masks[idx], dtype=bool)

            num = gaussian_filter(np.where(val, image, 0.0), gaussian_sigma, mode="constant", cval=0.0)
            den = gaussian_filter(val.astype(float), gaussian_sigma, mode="constant", cval=0.0)

            good = val & (den > 0)
            smoothed = np.full(image.shape, np.nan, dtype=np.float32)
            smoothed[good] = (num[good] / den[good]).astype(np.float32)

            fin = smoothed[good & np.isfinite(smoothed)]
            if fin.size and float(fin.std()) > 0:
                z_maps[idx, good] = (smoothed[good] - float(fin.mean())) / float(fin.std())
        return z_maps


def add_coronagraph_rings(ax, grid: PolarGridGeometry, sx: float, sy: float):
    c_in = plt.Circle((sx, sy), grid.r_min_px, color="cyan", fill=False, linestyle="--", linewidth=1.0)
    c_out = plt.Circle((sx, sy), grid.r_max_px, color="cyan", fill=False, linestyle=":", linewidth=1.0)
    c_b = plt.Circle((sx, sy), 48.0, color="salmon", fill=False, linestyle=":", linewidth=0.8)
    ax.add_patch(c_in)
    ax.add_patch(c_out)
    ax.add_patch(c_b)
    ax.plot(sx, sy, "+", color="yellow", markersize=4)
    ax.set_xlim(0, 256)
    ax.set_ylim(256, 0)
    ax.set_aspect("equal")


def plot_8element_diagnostic_panel(
    pair_num: int,
    frame_idx: int,
    ts: datetime,
    rd_img: np.ndarray,
    val_m: np.ndarray,
    sp_pos: np.ndarray,
    sp_neg: np.ndarray,
    polar_pos: np.ndarray,
    polar_neg: np.ndarray,
    a_pos_s: np.ndarray,
    a_neg_s: np.ndarray,
    res: FrameRETResult,
    active_diags: List[TrackSignedDiagnostics],
    grid: PolarGridGeometry,
    out_path: Path,
):
    """Generates the mandatory 8-element synchronized diagnostic panel."""
    fig, axes = plt.subplots(2, 4, figsize=(22, 11))
    sx, sy = grid.sx, grid.sy

    vlim = float(np.nanpercentile(np.abs(rd_img[val_m]), 98)) if np.any(val_m) else 1.0
    vlim = max(0.1, vlim)

    # 1. Original signed RD image
    axes[0, 0].imshow(rd_img, cmap="gray", vmin=-vlim, vmax=vlim)
    add_coronagraph_rings(axes[0, 0], grid, sx, sy)
    axes[0, 0].set_title(f"1. Signed Running Difference\nPair {pair_num:02d} ({ts.strftime('%H:%M UTC')})", fontsize=10, fontweight="bold")
    axes[0, 0].axis("off")

    # 2. Positive pixel evidence
    axes[0, 1].imshow(sp_pos, cmap="viridis", vmin=0, vmax=3.5)
    add_coronagraph_rings(axes[0, 1], grid, sx, sy)
    axes[0, 1].set_title("2. Positive Evidence $\\widetilde{E}_{pos} = \\max(Z, 0)$\n(Gaussian spread $\\sigma_s=2.0$ px)", fontsize=10, fontweight="bold")
    axes[0, 1].axis("off")

    # 3. Negative pixel evidence
    axes[0, 2].imshow(sp_neg, cmap="plasma", vmin=0, vmax=3.5)
    add_coronagraph_rings(axes[0, 2], grid, sx, sy)
    axes[0, 2].set_title("3. Negative Evidence $\\widetilde{E}_{neg} = \\max(-Z, 0)$\n(Gaussian spread $\\sigma_s=2.0$ px)", fontsize=10, fontweight="bold")
    axes[0, 2].axis("off")

    # 4. RET-V2 tracks overlaid with negative evidence contours
    axes[0, 3].imshow(rd_img, cmap="gray", vmin=-vlim, vmax=vlim)
    add_coronagraph_rings(axes[0, 3], grid, sx, sy)
    # Overlay negative evidence contours
    neg_masked = np.where(val_m, sp_neg, 0.0)
    if np.max(neg_masked) > 0.5:
        axes[0, 3].contour(neg_masked, levels=[0.8, 1.5, 2.5], colors=["#ff7f0e", "#d62728", "#8c564b"], linewidths=1.0, alpha=0.8)

    # Overlay active confirmed tracks
    for trk in res.active_confirmed_tracks:
        cur_obs = [o for o in trk.observations if o.frame_idx == frame_idx]
        if not cur_obs:
            continue
        obs = cur_obs[0]
        cpa_rad = np.radians(obs.cpa_deg)
        x_ray = sx - grid.r_max_px * np.sin(cpa_rad)
        y_ray = sy + grid.r_max_px * np.cos(cpa_rad)
        axes[0, 3].plot([sx, x_ray], [sy, y_ray], color="cyan", linestyle="--", linewidth=1.0, alpha=0.7)
        x_front = sx - obs.r_front_px * np.sin(cpa_rad)
        y_front = sy + obs.r_front_px * np.cos(cpa_rad)
        axes[0, 3].plot(x_front, y_front, "^", color="lime", markersize=7, markeredgecolor="black")
        axes[0, 3].annotate(f"Trk {trk.track_id} ({obs.cpa_deg:.0f}°)\nr={obs.r_front_px:.0f}", (x_front+3, y_front-3), color="white", fontsize=7, fontweight="bold", bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.75, edgecolor="lime"))

    axes[0, 3].set_title("4. RET-V2 Tracks + Neg Contours\nConfirmed (Green), Neg Contours (Orange)", fontsize=10, fontweight="bold")
    axes[0, 3].axis("off")

    # 5. Positive polar evidence map
    im_pol_pos = axes[1, 0].imshow(polar_pos, aspect="auto", cmap="viridis", origin="lower", extent=[0, 360, grid.r_min_px, grid.r_max_px], vmin=0, vmax=3.0)
    axes[1, 0].set_xlabel("Position Angle (deg)", fontsize=9)
    axes[1, 0].set_ylabel("Radius (px)", fontsize=9)
    axes[1, 0].set_title("5. Positive Polar Map $\\widetilde{E}_{pos}(r, \\theta)$", fontsize=10, fontweight="bold")

    # 6. Negative polar evidence map
    im_pol_neg = axes[1, 1].imshow(polar_neg, aspect="auto", cmap="plasma", origin="lower", extent=[0, 360, grid.r_min_px, grid.r_max_px], vmin=0, vmax=3.0)
    axes[1, 1].set_xlabel("Position Angle (deg)", fontsize=9)
    axes[1, 1].set_ylabel("Radius (px)", fontsize=9)
    axes[1, 1].set_title("6. Negative Polar Map $\\widetilde{E}_{neg}(r, \\theta)$", fontsize=10, fontweight="bold")

    # 7. Positive and negative angular profiles overlaid
    axes[1, 2].plot(grid.pa_bins, a_pos_s, color="#1f77b4", linewidth=2.0, label="Positive $A_{pos}(\\theta)$")
    axes[1, 2].plot(grid.pa_bins, a_neg_s, color="#ff7f0e", linewidth=1.8, linestyle="--", label="Negative $A_{neg}(\\theta)$")
    axes[1, 2].set_xlim(0, 360)
    axes[1, 2].set_xlabel("Position Angle (deg)", fontsize=9)
    axes[1, 2].set_ylabel("Accumulated Evidence", fontsize=9)
    axes[1, 2].set_title("7. Angular Profiles Overlaid\nPos (Blue Solid) vs Neg (Orange Dashed)", fontsize=10, fontweight="bold")
    axes[1, 2].grid(True, linestyle="--", alpha=0.5)
    axes[1, 2].legend(fontsize=8, loc="upper right")

    # 8. Radial profiles within active track lobes
    if len(active_diags) > 0:
        colors = ["#2ca02c", "#d62728", "#9467bd", "#8c564b"]
        for i, d in enumerate(active_diags[:3]):  # show up to 3 tracks
            c_col = colors[i % len(colors)]
            d_pa = circular_diff_deg(grid.pa_bins, d.cpa_deg)
            lobe_m = np.abs(d_pa) <= (d.pos_width_deg / 2.0)
            idx_m = np.where(lobe_m)[0]
            rad_p = np.mean(polar_pos[:, idx_m], axis=1)
            rad_n = np.mean(polar_neg[:, idx_m], axis=1)

            axes[1, 3].plot(grid.r_bins, rad_p, color=c_col, linewidth=1.8, label=f"Trk {d.track_id} Pos ({d.cpa_deg:.0f}°)")
            axes[1, 3].plot(grid.r_bins, rad_n, color=c_col, linewidth=1.4, linestyle=":", label=f"Trk {d.track_id} Neg")
            if d.r_peak_neg_px is not None:
                axes[1, 3].plot(d.r_peak_pos_px, rad_p[int(np.argmax(rad_p))], "o", color=c_col, markersize=4)
                axes[1, 3].plot(d.r_peak_neg_px, rad_n[int(np.argmax(rad_n))], "s", color=c_col, markersize=4)

        axes[1, 3].set_xlabel("Radius (px)", fontsize=9)
        axes[1, 3].set_ylabel("Lobe Mean Evidence", fontsize=9)
        axes[1, 3].set_title("8. Track-Conditioned Radial Profiles\nPos (Solid) vs Neg (Dotted)", fontsize=10, fontweight="bold")
        axes[1, 3].grid(True, linestyle="--", alpha=0.5)
        axes[1, 3].legend(fontsize=7, loc="upper right")
    else:
        axes[1, 3].text(0.5, 0.5, "No Active Confirmed Tracks in Frame", ha="center", va="center", transform=axes[1, 3].transAxes, color="gray")
        axes[1, 3].set_title("8. Track Radial Profiles (None Active)", fontsize=10, fontweight="bold")

    plt.suptitle(f"Signed RET Diagnostic Inspection — Pair {pair_num:02d} ({ts.strftime('%Y-%m-%d %H:%M UTC')})", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    plt.savefig(out_path, dpi=115)
    plt.close()


def generate_group_and_case_plots(
    df_obs: pd.DataFrame,
    df_tracks: pd.DataFrame,
    out_dir: Path,
):
    """Generates distribution boxplots and time series for key CME case studies."""
    # 1. Observation Count Group Distributions
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Add group label to df_tracks
    def assign_group(hits: int) -> str:
        if hits == 1:
            return "1 obs"
        elif hits == 2:
            return "2 obs"
        elif 3 <= hits <= 4:
            return "3-4 obs"
        elif 5 <= hits <= 9:
            return "5-9 obs"
        else:
            return "10+ obs"

    df_tracks["obs_group"] = df_tracks["hits"].apply(assign_group)
    group_order = ["1 obs", "2 obs", "3-4 obs", "5-9 obs", "10+ obs"]
    groups = [g for g in group_order if g in df_tracks["obs_group"].unique()]

    # A. Neg-to-Pos Evidence Ratio by Group
    data_ratio = [df_tracks[df_tracks["obs_group"] == g]["mean_neg_to_pos_ratio"].dropna() for g in groups]
    axes[0, 0].boxplot(data_ratio, tick_labels=groups, patch_artist=True)
    axes[0, 0].set_ylabel("Mean Neg-to-Pos Evidence Ratio $S_{neg}/S_{pos}$", fontsize=9)
    axes[0, 0].set_title("A. Negative-to-Positive Ratio by Observation Group", fontsize=10, fontweight="bold")
    axes[0, 0].grid(True, linestyle="--", alpha=0.5)

    # B. Signed Radial Centroid Separation (r_pos - r_neg)
    data_sep = [df_tracks[df_tracks["obs_group"] == g]["mean_delta_r_centroid"].dropna() for g in groups]
    axes[0, 1].boxplot(data_sep, tick_labels=groups, patch_artist=True)
    axes[0, 1].axhline(0.0, color="red", linestyle=":", label="Zero Separation")
    axes[0, 1].set_ylabel("Radial Centroid Separation $\\Delta r_{centroid}$ (px)", fontsize=9)
    axes[0, 1].set_title("B. Signed Radial Separation ($r_{pos} - r_{neg}$)", fontsize=10, fontweight="bold")
    axes[0, 1].grid(True, linestyle="--", alpha=0.5)
    axes[0, 1].legend(fontsize=8)

    # C. Negative Evidence Persistence (Fraction of hits with coherent neg evidence)
    data_pers = [df_tracks[df_tracks["obs_group"] == g]["neg_evidence_persistence"].dropna() for g in groups]
    axes[1, 0].boxplot(data_pers, tick_labels=groups, patch_artist=True)
    axes[1, 0].set_ylabel("Neg Evidence Persistence Fraction", fontsize=9)
    axes[1, 0].set_title("C. Negative Evidence Temporal Persistence", fontsize=10, fontweight="bold")
    axes[1, 0].grid(True, linestyle="--", alpha=0.5)

    # D. Angular Alignment |delta PA|
    data_pa = [df_tracks[df_tracks["obs_group"] == g]["mean_abs_delta_pa"].dropna() for g in groups]
    axes[1, 1].boxplot(data_pa, tick_labels=groups, patch_artist=True)
    axes[1, 1].set_ylabel("Mean Absolute Angular Difference $|\\Delta \\theta|$ (°)", fontsize=9)
    axes[1, 1].set_title("D. Angular Peak Alignment $|\\Delta \\theta_{peak}|$", fontsize=10, fontweight="bold")
    axes[1, 1].grid(True, linestyle="--", alpha=0.5)

    plt.suptitle("Signed Evidence Metrics by Track Lifetime Group", fontsize=12, fontweight="bold", y=0.99)
    plt.tight_layout()
    p1 = out_dir / "group_distributions.png"
    plt.savefig(p1, dpi=120)
    plt.close()
    print(f"Saved {p1}")

    # 2. Case Study: 46-deg CME (Track 41) Signed Time Series
    t41_obs = df_obs[df_obs["track_id"] == 41].sort_values("pair_number")
    if len(t41_obs) > 0:
        fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

        # Radial trajectories: r_front, r_peak_pos, r_peak_neg
        axes[0].plot(t41_obs["pair_number"], t41_obs["r_front_px"], "o-", color="lime", label="Leading Front $r_{front}$")
        axes[0].plot(t41_obs["pair_number"], t41_obs["r_peak_pos_px"], "s--", color="#1f77b4", label="Positive Peak $r_{peak,pos}$")
        axes[0].plot(t41_obs["pair_number"], t41_obs["r_peak_neg_px"], "^:", color="#ff7f0e", label="Negative Peak $r_{peak,neg}$")
        axes[0].set_ylabel("Radius (px)", fontsize=9)
        axes[0].set_title("Primary CME ~46° (Track 41) Signed Radial Structure Over Time", fontsize=10, fontweight="bold")
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].legend(fontsize=8)

        # Signed Radial Separation
        axes[1].plot(t41_obs["pair_number"], t41_obs["delta_r_peak_px"], "o-", color="purple", label="Peak Separation $\\Delta r_{peak}$")
        axes[1].plot(t41_obs["pair_number"], t41_obs["delta_r_centroid_px"], "d--", color="brown", label="Centroid Separation $\\Delta r_{centroid}$")
        axes[1].axhline(0.0, color="gray", linestyle=":")
        axes[1].set_ylabel("Separation $r_{pos} - r_{neg}$ (px)", fontsize=9)
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].legend(fontsize=8)

        # Evidence Ratio
        axes[2].plot(t41_obs["pair_number"], t41_obs["neg_to_pos_ratio"], "s-", color="#d62728", label="Neg-to-Pos Ratio $S_{neg}/S_{pos}$")
        axes[2].set_xlabel("Pair Index (COR2 Image Number)", fontsize=9)
        axes[2].set_ylabel("Ratio $S_{neg}/S_{pos}$", fontsize=9)
        axes[2].grid(True, linestyle="--", alpha=0.5)
        axes[2].legend(fontsize=8)

        plt.tight_layout()
        p2 = out_dir / "cme_46deg_signed_trajectories.png"
        plt.savefig(p2, dpi=120)
        plt.close()
        print(f"Saved {p2}")

    # 3. Case Study: Track 49 Signed Time Series
    t49_obs = df_obs[df_obs["track_id"] == 49].sort_values("pair_number")
    if len(t49_obs) > 0:
        fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        axes[0].plot(t49_obs["pair_number"], t49_obs["r_front_px"], "o-", color="lime", label="Leading Front $r_{front}$")
        axes[0].plot(t49_obs["pair_number"], t49_obs["r_peak_pos_px"], "s--", color="#1f77b4", label="Positive Peak $r_{peak,pos}$")
        axes[0].plot(t49_obs["pair_number"], t49_obs["r_peak_neg_px"], "^:", color="#ff7f0e", label="Negative Peak $r_{peak,neg}$")
        axes[0].set_ylabel("Radius (px)", fontsize=9)
        axes[0].set_title("Track 49 Signed Radial Structure Over Time", fontsize=10, fontweight="bold")
        axes[0].grid(True, linestyle="--", alpha=0.5)
        axes[0].legend(fontsize=8)

        axes[1].plot(t49_obs["pair_number"], t49_obs["neg_to_pos_ratio"], "s-", color="#d62728", label="Neg-to-Pos Ratio $S_{neg}/S_{pos}$")
        axes[1].set_xlabel("Pair Index", fontsize=9)
        axes[1].set_ylabel("Ratio $S_{neg}/S_{pos}$", fontsize=9)
        axes[1].grid(True, linestyle="--", alpha=0.5)
        axes[1].legend(fontsize=8)

        plt.tight_layout()
        p3 = out_dir / "track49_signed_trajectories.png"
        plt.savefig(p3, dpi=120)
        plt.close()
        print(f"Saved {p3}")


def run_signed_ret_investigation():
    root = Path(__file__).resolve().parents[2]
    runner = SignedRETDiagnosticRunner(root)

    print("\n=======================================================")
    print("STEP 1: RUNNING RET-V2 REFERENCE TRACKER")
    print("=======================================================")
    cfg_v2 = RETConfig(variant="RET-V2")
    tracker = RadialEvidenceTracker(config=cfg_v2, grid=runner.grid)

    frame_results: List[FrameRETResult] = []
    frame_snapshots: List[Dict[str, Any]] = []

    for idx in range(runner.n_frames):
        ts = runner.timestamps[idx]
        pair_num = int(runner.manifest.iloc[idx]["pair_index"])
        dt_hours = 0.5
        if tracker.previous_timestamp is not None:
            dt_sec = (ts - tracker.previous_timestamp).total_seconds()
            dt_hours = max(0.01, dt_sec / 3600.0)

        res = tracker.step(idx, ts, runner.z_maps[idx], runner.valid_masks[idx])
        frame_results.append(res)
        frame_snapshots.append({"frame_idx": idx, "pair_num": pair_num, "timestamp": ts, "res": res})

    df_ret_v2_run = tracker.to_dataframe()

    # Verify Non-Interference against saved baseline
    ref_path = root / "experiments/ret_tracking/results/ret_v2_elapsed_time/metrics/tracks_RET_V2.csv"
    if ref_path.exists():
        df_ref = pd.read_csv(ref_path)
        assert len(df_ret_v2_run) == len(df_ref), f"Track row mismatch: {len(df_ret_v2_run)} vs {len(df_ref)}"
        np.testing.assert_allclose(df_ret_v2_run["r_front_px"].values, df_ref["r_front_px"].values, atol=1e-5)
        np.testing.assert_allclose(df_ret_v2_run["cpa_deg"].values, df_ref["cpa_deg"].values, atol=1e-5)
        print("[NON-INTERFERENCE VERIFIED]: Reference RET-V2 tracks are 100% numerically identical to saved baseline.")
    else:
        print("[WARNING]: Reference RET-V2 baseline file not found for comparison.")

    print("\n=======================================================")
    print("STEP 2: EXTRACTING SIGNED EVIDENCE ACROSS ALL 63 FRAMES")
    print("=======================================================")
    frame_signed_rows: List[Dict[str, Any]] = []
    obs_signed_rows: List[Dict[str, Any]] = []
    all_frame_diag_paths: List[Path] = []

    for idx in range(runner.n_frames):
        ts = runner.timestamps[idx]
        pair_num = int(runner.manifest.iloc[idx]["pair_index"])
        z_map = runner.z_maps[idx]
        val_m = runner.valid_masks[idx]
        res = frame_results[idx]

        # 1. Compute independent positive and negative evidence maps
        ev_pos_raw, ev_neg_raw, sp_pos, sp_neg = compute_signed_pixel_evidence(z_map, val_m, sigma_s=2.0)

        # 2. Polar sampling
        polar_pos, polar_neg, polar_val = sample_signed_polar_evidence(sp_pos, sp_neg, val_m, runner.grid)

        # 3. Radial accumulation and angular profiles
        a_pos_r, a_pos_s, a_neg_r, a_neg_s, val_len = accumulate_signed_radial_evidence(
            polar_pos, polar_neg, polar_val, runner.grid, angular_smooth_sigma_deg=2.0, normalize_by_length=True
        )

        # Frame summary metrics
        pos_total_ev = float(np.sum(a_pos_s))
        neg_total_ev = float(np.sum(a_neg_s))
        frame_ratio = float(neg_total_ev / max(1e-6, pos_total_ev))

        frame_signed_rows.append({
            "frame_idx": idx,
            "pair_number": pair_num,
            "timestamp": ts.isoformat(),
            "total_positive_evidence": round(pos_total_ev, 2),
            "total_negative_evidence": round(neg_total_ev, 2),
            "frame_neg_to_pos_ratio": round(frame_ratio, 4),
            "active_confirmed_tracks": len(res.active_confirmed_tracks),
            "active_tentative_tracks": len(res.active_tentative_tracks),
            "detected_candidates": len(res.evidence_result.candidates),
        })

        # 4. Extract track-conditioned signed diagnostics for active tracks
        active_diags_for_frame: List[TrackSignedDiagnostics] = []

        # Check all tracks active in this frame
        all_active = res.active_confirmed_tracks + res.active_tentative_tracks
        for trk in all_active:
            cur_obs_list = [o for o in trk.observations if o.frame_idx == idx]
            if not cur_obs_list:
                continue
            obs = cur_obs_list[0]

            diag = extract_track_signed_diagnostics(
                frame_idx=idx,
                pair_number=pair_num,
                timestamp=ts.isoformat(),
                track_id=trk.track_id,
                status=trk.status,
                hits=trk.hits,
                missed_count=trk.missed_count,
                cpa_deg=obs.cpa_deg,
                r_front_px=obs.r_front_px,
                pa_width_deg=obs.pa_width_deg,
                polar_pos=polar_pos,
                polar_neg=polar_neg,
                polar_val=polar_val,
                a_pos_smooth=a_pos_s,
                a_neg_smooth=a_neg_s,
                grid=runner.grid,
            )
            obs_signed_rows.append(vars(diag))
            if trk.status == "confirmed":
                active_diags_for_frame.append(diag)

        # 5. Render 8-element synchronized frame panel
        f_path = runner.frame_diag_dir / f"frame_diag_pair_{pair_num:03d}.png"
        plot_8element_diagnostic_panel(
            pair_num=pair_num,
            frame_idx=idx,
            ts=ts,
            rd_img=runner.rd_images[idx],
            val_m=val_m,
            sp_pos=sp_pos,
            sp_neg=sp_neg,
            polar_pos=polar_pos,
            polar_neg=polar_neg,
            a_pos_s=a_pos_s,
            a_neg_s=a_neg_s,
            res=res,
            active_diags=active_diags_for_frame,
            grid=runner.grid,
            out_path=f_path,
        )
        all_frame_diag_paths.append(f_path)

    print(f"Rendered {len(all_frame_diag_paths)} synchronized diagnostic frame panels.")

    # Save frame signed CSV
    df_frame_signed = pd.DataFrame(frame_signed_rows)
    csv_frame_path = runner.metrics_dir / "frame_signed_evidence.csv"
    df_frame_signed.to_csv(csv_frame_path, index=False)
    print(f"Saved {csv_frame_path} ({len(df_frame_signed)} frames)")

    # Save observation signed CSV
    df_obs_signed = pd.DataFrame(obs_signed_rows)
    csv_obs_path = runner.metrics_dir / "observation_signed_evidence.csv"
    df_obs_signed.to_csv(csv_obs_path, index=False)
    print(f"Saved {csv_obs_path} ({len(df_obs_signed)} observations)")

    print("\n=======================================================")
    print("STEP 3: AGGREGATING TRACK-LEVEL SUMMARY & GROUP METRICS")
    print("=======================================================")

    # Aggregate by track
    track_summary_rows = []
    for tid, grp in df_obs_signed.groupby("track_id"):
        hits = len(grp)
        status = grp["status"].iloc[-1]
        cpa_mean = grp["cpa_deg"].mean()
        r_front_max = grp["r_front_px"].max()

        r_sep_peak_valid = grp["delta_r_peak_px"].dropna()
        r_sep_cent_valid = grp["delta_r_centroid_px"].dropna()
        pa_diff_valid = grp["delta_pa_peak_deg"].dropna()

        # Fraction of hits where positive is radially ahead of negative
        pos_ahead_cent = float(np.mean(r_sep_cent_valid > 0.0)) if len(r_sep_cent_valid) else 0.0
        pos_ahead_peak = float(np.mean(r_sep_peak_valid > 0.0)) if len(r_sep_peak_valid) else 0.0

        # Persistence of negative evidence
        neg_coherent_count = sum(1 for s in grp["neg_evidence_status"] if s == "coherent")
        neg_multimodal_count = sum(1 for s in grp["neg_evidence_status"] if s == "multimodal")
        neg_persistent_count = neg_coherent_count + neg_multimodal_count
        neg_persistence_fraction = float(neg_persistent_count / max(1, hits))

        track_summary_rows.append({
            "track_id": tid,
            "status": status,
            "hits": hits,
            "mean_cpa_deg": round(float(cpa_mean), 2),
            "max_r_front_px": round(float(r_front_max), 2),
            "mean_neg_to_pos_ratio": round(float(grp["neg_to_pos_ratio"].mean()), 4),
            "median_neg_to_pos_ratio": round(float(grp["neg_to_pos_ratio"].median()), 4),
            "mean_delta_r_peak": round(float(r_sep_peak_valid.mean()), 2) if len(r_sep_peak_valid) else None,
            "mean_delta_r_centroid": round(float(r_sep_cent_valid.mean()), 2) if len(r_sep_cent_valid) else None,
            "fraction_pos_ahead_centroid": round(pos_ahead_cent, 3),
            "fraction_pos_ahead_peak": round(pos_ahead_peak, 3),
            "mean_abs_delta_pa": round(float(np.mean(np.abs(pa_diff_valid))), 2) if len(pa_diff_valid) else None,
            "mean_angular_overlap_jaccard": round(float(grp["angular_overlap_jaccard"].mean()), 3),
            "mean_radial_profile_overlap": round(float(grp["radial_profile_overlap"].mean()), 3),
            "neg_evidence_persistence": round(neg_persistence_fraction, 3),
            "neg_coherent_fraction": round(float(neg_coherent_count / max(1, hits)), 3),
            "is_cme_46deg": bool(tid == 41),
            "is_track_49": bool(tid == 49),
        })

    df_track_summary = pd.DataFrame(track_summary_rows)
    csv_track_path = runner.metrics_dir / "track_signed_summary.csv"
    df_track_summary.to_csv(csv_track_path, index=False)
    print(f"Saved {csv_track_path} ({len(df_track_summary)} tracks)")

    # Group-level analysis
    def assign_group(hits: int) -> str:
        if hits == 1:
            return "1 obs"
        elif hits == 2:
            return "2 obs"
        elif 3 <= hits <= 4:
            return "3-4 obs"
        elif 5 <= hits <= 9:
            return "5-9 obs"
        else:
            return "10+ obs"

    df_track_summary["obs_group"] = df_track_summary["hits"].apply(assign_group)

    group_rows = []
    group_order = ["1 obs", "2 obs", "3-4 obs", "5-9 obs", "10+ obs"]
    for grp_name in group_order:
        sub = df_track_summary[df_track_summary["obs_group"] == grp_name]
        n_trks = len(sub)
        if n_trks == 0:
            continue
        group_rows.append({
            "observation_group": grp_name,
            "track_count": n_trks,
            "mean_neg_pos_ratio": round(float(sub["mean_neg_to_pos_ratio"].mean()), 3),
            "median_neg_pos_ratio": round(float(sub["mean_neg_to_pos_ratio"].median()), 3),
            "mean_delta_r_centroid_px": round(float(sub["mean_delta_r_centroid"].dropna().mean()), 2) if len(sub["mean_delta_r_centroid"].dropna()) else None,
            "median_delta_r_centroid_px": round(float(sub["mean_delta_r_centroid"].dropna().median()), 2) if len(sub["mean_delta_r_centroid"].dropna()) else None,
            "mean_delta_r_peak_px": round(float(sub["mean_delta_r_peak"].dropna().mean()), 2) if len(sub["mean_delta_r_peak"].dropna()) else None,
            "fraction_pos_ahead_centroid": round(float(sub["fraction_pos_ahead_centroid"].mean()), 3),
            "mean_abs_delta_pa_deg": round(float(sub["mean_abs_delta_pa"].dropna().mean()), 2) if len(sub["mean_abs_delta_pa"].dropna()) else None,
            "mean_neg_persistence": round(float(sub["neg_evidence_persistence"].mean()), 3),
            "mean_angular_overlap_jaccard": round(float(sub["mean_angular_overlap_jaccard"].mean()), 3),
            "mean_radial_profile_overlap": round(float(sub["mean_radial_profile_overlap"].mean()), 3),
        })

    df_group_comp = pd.DataFrame(group_rows)
    csv_group_path = runner.metrics_dir / "group_comparison.csv"
    df_group_comp.to_csv(csv_group_path, index=False)
    print(f"Saved {csv_group_path}")
    print("\nObservation Count Group Comparison Table:")
    print(df_group_comp.to_string())

    print("\n=======================================================")
    print("STEP 4: GENERATING CASE STUDY & GROUP PLOTS")
    print("=======================================================")
    generate_group_and_case_plots(df_obs_signed, df_track_summary, runner.track_diag_dir)

    print("\n=======================================================")
    print("STEP 5: ASSEMBLING SYNCHRONIZED FULL-SEQUENCE ANIMATION")
    print("=======================================================")
    out_gif = runner.anim_dir / "signed_evidence_63pairs.gif"
    pil_imgs = [Image.open(p) for p in all_frame_diag_paths]
    pil_imgs[0].save(out_gif, save_all=True, append_images=pil_imgs[1:], duration=350, loop=0)
    print(f"Saved synchronized 63-pair diagnostic GIF to {out_gif}")

    # Provenance manifest
    manifest_data = {
        "timestamp": datetime.now().isoformat(),
        "starting_commit": "9d4a3265bcadd6524801bbc39394417f315a9a15",
        "reference_tracker": "RET-V2",
        "dataset": "runs/dual_archive_20101212/preprocessed",
        "n_frames": runner.n_frames,
        "n_total_observations": len(df_obs_signed),
        "n_total_tracks": len(df_track_summary),
        "artifacts_generated": {
            "metrics": [
                str(csv_frame_path),
                str(csv_obs_path),
                str(csv_track_path),
                str(csv_group_path),
            ],
            "animations": [str(out_gif)],
            "diagnostics": [
                str(runner.track_diag_dir / "group_distributions.png"),
                str(runner.track_diag_dir / "cme_46deg_signed_trajectories.png"),
                str(runner.track_diag_dir / "track49_signed_trajectories.png"),
            ],
        },
    }
    (runner.out_base / "manifest.json").write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
    print(f"Saved manifest to {runner.out_base / 'manifest.json'}")

    print("\n=======================================================")
    print("SIGNED RET EVIDENCE INVESTIGATION RUN COMPLETED!")
    print("=======================================================")


if __name__ == "__main__":
    run_signed_ret_investigation()
