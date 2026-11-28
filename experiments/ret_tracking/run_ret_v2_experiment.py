r"""Comprehensive Experiment Runner for RET-V2 (Per-Track Elapsed Time Correction).

Executes a full 2x2 controlled factorial experiment:
1. RET-B0:   Prominence Lobe + Legacy Global Cadence
2. RET-Time: Prominence Lobe + Track-Specific Elapsed Time
3. RET-V1:   Symmetric Valley Lobe + Legacy Global Cadence
4. RET-V2:   Symmetric Valley Lobe + Track-Specific Elapsed Time

Evaluates:
- All 63 image pairs of STEREO-A COR2 (2010-12-12 benchmark sequence).
- Specific diagnostic cases:
  * Case A: CME ~46 deg (Track 42 / 41 at Pairs 36–38)
  * Case B: Track 49 (Pairs 44–46)
- Comprehensive comparative metrics, candidate diagnostics, trajectory plots,
  synchronized 4-way animations, and provenance metadata.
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
from cme_pipeline.utils.geometry import circular_diff_deg, circular_mean_deg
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


class RETV2ExperimentRunner:
    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.data_dir = root_dir / "runs/dual_archive_20101212/preprocessed"
        self.out_base = root_dir / "experiments/ret_tracking/results/ret_v2_elapsed_time"

        # Output subdirectories
        self.configs_dir = self.out_base / "configs"
        self.metrics_dir = self.out_base / "metrics"
        self.diag_dir = self.out_base / "diagnostics"
        self.frames_dir = self.out_base / "frames"
        self.comp_dir = self.out_base / "comparisons"
        self.anim_dir = self.out_base / "animations"
        self.logs_dir = self.out_base / "logs"

        for d in [
            self.configs_dir,
            self.metrics_dir,
            self.diag_dir,
            self.frames_dir,
            self.comp_dir,
            self.anim_dir,
            self.logs_dir,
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

        # 3. Precompute standardized smoothed z-score maps
        print(f"Precomputing z-scores for {self.n_frames} frames...")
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

    def run_tracker(
        self, cfg: RETConfig
    ) -> Tuple[RadialEvidenceTracker, List[FrameRETResult], List[Dict[str, Any]], float]:
        """Runs tracker across full sequence, returning tracker, per-frame diagnostic results, snapshots, and runtime."""
        start_t = time.perf_counter()
        tracker = RadialEvidenceTracker(config=cfg, grid=self.grid)
        frame_results: List[FrameRETResult] = []
        frame_snapshots: List[Dict[str, Any]] = []

        for idx in range(self.n_frames):
            ts = self.timestamps[idx]
            pair_num = int(self.manifest.iloc[idx]["pair_index"])

            # Snapshot active tracks BEFORE step (immutable copy)
            active_before = {}
            for tid, trk in tracker.tracks.items():
                if trk.status in ("tentative", "confirmed"):
                    active_before[tid] = {
                        "status": trk.status,
                        "hits": trk.hits,
                        "missed_count": trk.missed_count,
                        "latest_cpa": trk.latest.cpa_deg,
                        "latest_r_front": trk.latest.r_front_px,
                        "latest_r_peak": trk.latest.r_peak_px,
                        "latest_width": trk.latest.pa_width_deg,
                        "current_vr": trk.current_vr,
                        "last_obs_timestamp": trk.latest.timestamp,
                    }

            dt_hours = 0.5
            if tracker.previous_timestamp is not None:
                dt_sec = (ts - tracker.previous_timestamp).total_seconds()
                dt_hours = max(0.01, dt_sec / 3600.0)

            res = tracker.step(idx, ts, self.z_maps[idx], self.valid_masks[idx])
            frame_results.append(res)

            frame_snapshots.append({
                "frame_idx": idx,
                "pair_num": pair_num,
                "timestamp": ts,
                "dt_hours": dt_hours,
                "active_before": active_before,
                "res": res,
            })

        runtime_sec = time.perf_counter() - start_t
        return tracker, frame_results, frame_snapshots, runtime_sec


def add_coronagraph_rings(
    ax, grid: PolarGridGeometry, sx: float, sy: float, r_birth: Optional[float] = None
):
    c_in = plt.Circle(
        (sx, sy),
        grid.r_min_px,
        color="cyan",
        fill=False,
        linestyle="--",
        linewidth=1.0,
        label=f"Inner ({grid.r_min_px}px)",
    )
    c_out = plt.Circle(
        (sx, sy),
        grid.r_max_px,
        color="cyan",
        fill=False,
        linestyle=":",
        linewidth=1.0,
        label=f"Outer ({grid.r_max_px}px)",
    )
    ax.add_patch(c_in)
    ax.add_patch(c_out)
    if r_birth is not None:
        c_b = plt.Circle(
            (sx, sy),
            r_birth,
            color="salmon",
            fill=False,
            linestyle=":",
            linewidth=0.9,
            label=f"Birth ({r_birth}px)",
        )
        ax.add_patch(c_b)
    ax.plot(sx, sy, "+", color="yellow", markersize=5)
    ax.set_xlim(0, 256)
    ax.set_ylim(256, 0)
    ax.set_aspect("equal")


def plot_variant_overlay(
    ax,
    variant_name: str,
    pair_num: int,
    frame_idx: int,
    ts: datetime,
    rd_img: np.ndarray,
    val_m: np.ndarray,
    snap: Dict[str, Any],
    grid: PolarGridGeometry,
    r_birth_max: float,
):
    """Draws tracking overlay for one variant using immutable frame snapshot."""
    vlim = float(np.nanpercentile(np.abs(rd_img[val_m]), 98)) if np.any(val_m) else 1.0
    vlim = max(0.1, vlim)
    ax.imshow(rd_img, cmap="gray", vmin=-vlim, vmax=vlim)
    add_coronagraph_rings(ax, grid, grid.sx, grid.sy, r_birth=r_birth_max)

    res: FrameRETResult = snap["res"]
    matched_cand_ids = {cid: tid for tid, cid in res.matched_tracks}

    # Overlay candidate fronts
    for cand in res.evidence_result.candidates:
        cpa_rad = np.radians(cand.weighted_cpa_deg)
        x_front = grid.sx - cand.r_front_px * np.sin(cpa_rad)
        y_front = grid.sy + cand.r_front_px * np.cos(cpa_rad)

        is_matched = cand.candidate_id in matched_cand_ids
        span = cand.pa_width_deg
        theta_lobe = np.linspace(-span / 2.0, span / 2.0, 15)
        arc_angles = (cand.peak_pa_deg + theta_lobe) % 360.0
        arc_rad = np.radians(arc_angles)
        arc_x = grid.sx - cand.r_front_px * np.sin(arc_rad)
        arc_y = grid.sy + cand.r_front_px * np.cos(arc_rad)

        if is_matched:
            ax.plot(arc_x, arc_y, color="lime", linewidth=1.5, alpha=0.8)
            ax.plot(x_front, y_front, "s", color="lime", markersize=6, markeredgecolor="black")
        else:
            ax.plot(arc_x, arc_y, color="crimson", linestyle="--", linewidth=1.0, alpha=0.6)
            ax.plot(x_front, y_front, "x", color="crimson", markersize=6, markeredgewidth=1.5)

    # Overlay active confirmed tracks matching CURRENT frame observation
    for trk in res.active_confirmed_tracks:
        cur_obs = [o for o in trk.observations if o.frame_idx == frame_idx]
        if not cur_obs:
            continue
        obs = cur_obs[0]
        cpa_rad = np.radians(obs.cpa_deg)
        x_ray = grid.sx - grid.r_max_px * np.sin(cpa_rad)
        y_ray = grid.sy + grid.r_max_px * np.cos(cpa_rad)
        ax.plot([grid.sx, x_ray], [grid.sy, y_ray], color="lime", linestyle="--", linewidth=1.0, alpha=0.6)

        x_front = grid.sx - obs.r_front_px * np.sin(cpa_rad)
        y_front = grid.sy + obs.r_front_px * np.cos(cpa_rad)
        ax.plot(x_front, y_front, "^", color="lime", markersize=7, markeredgecolor="black")
        ax.annotate(
            f"Trk {trk.track_id}\n{obs.cpa_deg:.0f}° | {obs.r_front_px:.0f}px",
            (x_front + 3, y_front - 3),
            color="white",
            fontsize=6.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.7, edgecolor="lime"),
        )

    # Active tentative tracks
    for trk in res.active_tentative_tracks:
        cur_obs = [o for o in trk.observations if o.frame_idx == frame_idx]
        if not cur_obs:
            continue
        obs = cur_obs[0]
        cpa_rad = np.radians(obs.cpa_deg)
        x_front = grid.sx - obs.r_front_px * np.sin(cpa_rad)
        y_front = grid.sy + obs.r_front_px * np.cos(cpa_rad)
        ax.plot(x_front, y_front, "d", color="gold", markersize=6, markeredgecolor="black")

    ax.text(
        6,
        18,
        f"{variant_name} | Pair {pair_num:02d}\nConf: {len(res.active_confirmed_tracks)}, Tent: {len(res.active_tentative_tracks)}",
        color="white",
        fontsize=7.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.2", facecolor="black", alpha=0.75, edgecolor="cyan"),
    )
    ax.axis("off")


def generate_4way_frame(
    pair_num: int,
    frame_idx: int,
    ts: datetime,
    rd_img: np.ndarray,
    val_m: np.ndarray,
    snaps_b0: Dict[str, Any],
    snaps_time: Dict[str, Any],
    snaps_v1: Dict[str, Any],
    snaps_v2: Dict[str, Any],
    grid: PolarGridGeometry,
    r_birth_max: float,
    out_path: Path,
):
    """Creates a 2x2 synchronized comparison panel across all 4 configurations."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))

    configs_snaps = [
        ("RET-B0 (Prominence + Legacy Global)", snaps_b0, axes[0, 0]),
        ("RET-Time (Prominence + Track-Specific)", snaps_time, axes[0, 1]),
        ("RET-V1 (Valley + Legacy Global)", snaps_v1, axes[1, 0]),
        ("RET-V2 (Valley + Track-Specific)", snaps_v2, axes[1, 1]),
    ]

    for title, snap, ax in configs_snaps:
        plot_variant_overlay(
            ax=ax,
            variant_name=title,
            pair_num=pair_num,
            frame_idx=frame_idx,
            ts=ts,
            rd_img=rd_img,
            val_m=val_m,
            snap=snap,
            grid=grid,
            r_birth_max=r_birth_max,
        )

    plt.suptitle(
        f"RET-V2 4-Way Comparison — Pair {pair_num:02d} ({ts.strftime('%Y-%m-%d %H:%M UTC')})",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()


def generate_trajectory_plots(
    df_b0: pd.DataFrame,
    df_time: pd.DataFrame,
    df_v1: pd.DataFrame,
    df_v2: pd.DataFrame,
    out_dir: Path,
):
    """Generates all required diagnostic trajectory plots for 46-deg CME and Track 49."""
    # 1. 46-deg CME Radial Front & Velocity
    # In B0 & Time: Track 42; in V1 & V2: Track 41
    t42_b0 = df_b0[df_b0["track_id"] == 42]
    t42_time = df_time[df_time["track_id"] == 42]
    t41_v1 = df_v1[df_v1["track_id"] == 41]
    t41_v2 = df_v2[df_v2["track_id"] == 41]

    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # A. Radial Front vs Pair Number
    ax = axes[0, 0]
    ax.plot(t42_b0["frame_idx"] + 1, t42_b0["r_front_px"], "o--", color="#d9534f", label="RET-B0 (Trk 42, Legacy)")
    ax.plot(t42_time["frame_idx"] + 1, t42_time["r_front_px"], "s-", color="#f0ad4e", label="RET-Time (Trk 42, Track-dt)")
    ax.plot(t41_v1["frame_idx"] + 1, t41_v1["r_front_px"], "^--", color="#5bc0de", label="RET-V1 (Trk 41, Legacy)")
    ax.plot(t41_v2["frame_idx"] + 1, t41_v2["r_front_px"], "d-", color="#5cb85c", label="RET-V2 (Trk 41, Track-dt)")
    ax.axvline(38, color="gray", linestyle=":", label="Pair 38 (Case A Rejection)")
    ax.set_xlabel("Pair Index (COR2 Image Number)", fontsize=10)
    ax.set_ylabel("Radial Front Position (px)", fontsize=10)
    ax.set_title("A. CME ~46° Radial Front Trajectory", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)

    # B. Instantaneous Radial Velocity
    ax = axes[0, 1]
    ax.plot(t42_b0["frame_idx"] + 1, t42_b0["v_r_instant_px_hr"], "o--", color="#d9534f", label="RET-B0")
    ax.plot(t42_time["frame_idx"] + 1, t42_time["v_r_instant_px_hr"], "s-", color="#f0ad4e", label="RET-Time")
    ax.plot(t41_v1["frame_idx"] + 1, t41_v1["v_r_instant_px_hr"], "^--", color="#5bc0de", label="RET-V1")
    ax.plot(t41_v2["frame_idx"] + 1, t41_v2["v_r_instant_px_hr"], "d-", color="#5cb85c", label="RET-V2")
    ax.axhline(-6.0, color="red", linestyle=":", label="Inward Velocity Gate (-6.0 px/hr)")
    ax.axvline(38, color="gray", linestyle=":")
    ax.set_xlabel("Pair Index", fontsize=10)
    ax.set_ylabel("Instantaneous Radial Velocity (px/hr)", fontsize=10)
    ax.set_title("B. CME ~46° Instantaneous Radial Velocity", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)

    # C. Track 49 Velocity Comparison (Pair 40-46)
    t49_b0 = df_b0[df_b0["track_id"] == 49]
    t49_time = df_time[df_time["track_id"] == 49]
    t49_v1 = df_v1[df_v1["track_id"] == 49]
    t49_v2 = df_v2[df_v2["track_id"] == 49]

    ax = axes[1, 0]
    ax.plot(t49_b0["frame_idx"] + 1, t49_b0["v_r_instant_px_hr"], "o--", color="#d9534f", label="RET-B0 Track 49 (Legacy dt=0.5h)")
    ax.plot(t49_time["frame_idx"] + 1, t49_time["v_r_instant_px_hr"], "s-", color="#f0ad4e", label="RET-Time Track 49 (Track dt=1.0h)")
    ax.axvline(46, color="purple", linestyle=":", label="Pair 46 (Reassociation after Pair 45 Miss)")
    ax.set_xlabel("Pair Index", fontsize=10)
    ax.set_ylabel("Instantaneous Velocity (px/hr)", fontsize=10)
    ax.set_title("C. Track 49 Instantaneous Velocity (Case B: 40.2 vs 20.1 px/hr)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)

    # D. Elapsed Time Used (dt_hours) for Track 49
    ax = axes[1, 1]
    ax.plot(t49_b0["frame_idx"] + 1, t49_b0["dt_hours"], "o--", color="#d9534f", label="RET-B0 (Legacy global dt)")
    ax.plot(t49_time["frame_idx"] + 1, t49_time["dt_hours"], "s-", color="#f0ad4e", label="RET-Time (Track-specific dt)")
    ax.axvline(46, color="purple", linestyle=":")
    ax.set_xlabel("Pair Index", fontsize=10)
    ax.set_ylabel("Elapsed Time dt Used (hours)", fontsize=10)
    ax.set_title("D. Track 49 Elapsed Time dt (Pair 46 uses 1.0h vs 0.5h)", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(fontsize=8)

    plt.suptitle("RET-V2 Core Diagnostic Trajectories (Cases A & B)", fontsize=13, fontweight="bold", y=0.99)
    plt.tight_layout()
    p1 = out_dir / "cme_46deg_and_track49_diagnostics.png"
    plt.savefig(p1, dpi=130)
    plt.close()
    print(f"Saved {p1}")

    # 2. Overall Kinematics and Residuals
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # A. Prediction Residual Distributions
    res_b0 = [abs(r["r_front_px"] - r["predicted_r_px"]) for _, r in df_b0.iterrows() if pd.notnull(r["predicted_r_px"])]
    res_time = [abs(r["r_front_px"] - r["predicted_r_px"]) for _, r in df_time.iterrows() if pd.notnull(r["predicted_r_px"])]
    res_v1 = [abs(r["r_front_px"] - r["predicted_r_px"]) for _, r in df_v1.iterrows() if pd.notnull(r["predicted_r_px"])]
    res_v2 = [abs(r["r_front_px"] - r["predicted_r_px"]) for _, r in df_v2.iterrows() if pd.notnull(r["predicted_r_px"])]

    axes[0].boxplot([res_b0, res_time, res_v1, res_v2], tick_labels=["RET-B0", "RET-Time", "RET-V1", "RET-V2"], patch_artist=True)
    axes[0].set_ylabel("Absolute Prediction Residual |r_obs - r_pred| (px)", fontsize=9)
    axes[0].set_title("A. Motion Prediction Residual Distribution", fontsize=10, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.5)

    # B. Mean Radial Velocity Distribution across Confirmed Tracks
    vr_b0 = [df_b0[df_b0["track_id"] == tid]["v_r_instant_px_hr"].mean() for tid in df_b0["track_id"].unique()]
    vr_time = [df_time[df_time["track_id"] == tid]["v_r_instant_px_hr"].mean() for tid in df_time["track_id"].unique()]
    vr_v1 = [df_v1[df_v1["track_id"] == tid]["v_r_instant_px_hr"].mean() for tid in df_v1["track_id"].unique()]
    vr_v2 = [df_v2[df_v2["track_id"] == tid]["v_r_instant_px_hr"].mean() for tid in df_v2["track_id"].unique()]

    axes[1].boxplot([vr_b0, vr_time, vr_v1, vr_v2], tick_labels=["RET-B0", "RET-Time", "RET-V1", "RET-V2"], patch_artist=True)
    axes[1].set_ylabel("Mean Radial Velocity (px/hr)", fontsize=9)
    axes[1].set_title("B. Track Discovered Radial Velocity", fontsize=10, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.5)

    # C. Track Durations (Frames)
    len_b0 = [len(df_b0[df_b0["track_id"] == tid]) for tid in df_b0["track_id"].unique()]
    len_time = [len(df_time[df_time["track_id"] == tid]) for tid in df_time["track_id"].unique()]
    len_v1 = [len(df_v1[df_v1["track_id"] == tid]) for tid in df_v1["track_id"].unique()]
    len_v2 = [len(df_v2[df_v2["track_id"] == tid]) for tid in df_v2["track_id"].unique()]

    axes[2].boxplot([len_b0, len_time, len_v1, len_v2], tick_labels=["RET-B0", "RET-Time", "RET-V1", "RET-V2"], patch_artist=True)
    axes[2].set_ylabel("Track Lifespan (Frames)", fontsize=9)
    axes[2].set_title("C. Track Lifespan Distribution", fontsize=10, fontweight="bold")
    axes[2].grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    p2 = out_dir / "all_variants_kinematics_and_residuals.png"
    plt.savefig(p2, dpi=130)
    plt.close()
    print(f"Saved {p2}")


def run_full_ret_v2_experiment():
    root = Path(__file__).resolve().parents[2]
    runner = RETV2ExperimentRunner(root)

    print("\n=======================================================")
    print("STEP 1: RUNNING 4-WAY CONTROLLED FACTORIAL EXPERIMENT")
    print("=======================================================")

    # 1. RET-B0
    print("\n--- Running 1/4: RET-B0 (Prominence + Legacy Global) ---")
    cfg_b0 = RETConfig(variant="RET-B0")
    trk_b0, res_b0, snaps_b0, rt_b0 = runner.run_tracker(cfg_b0)
    df_b0 = trk_b0.to_dataframe()
    df_b0.to_csv(runner.metrics_dir / "tracks_RET_B0.csv", index=False)

    # 2. RET-Time
    print("\n--- Running 2/4: RET-Time (Prominence + Track-Specific) ---")
    cfg_time = RETConfig(variant="RET-Time")
    trk_time, res_time, snaps_time, rt_time = runner.run_tracker(cfg_time)
    df_time = trk_time.to_dataframe()
    df_time.to_csv(runner.metrics_dir / "tracks_RET_Time.csv", index=False)

    # 3. RET-V1
    print("\n--- Running 3/4: RET-V1 (Symmetric Valley + Legacy Global) ---")
    cfg_v1 = RETConfig(variant="RET-V1")
    trk_v1, res_v1, snaps_v1, rt_v1 = runner.run_tracker(cfg_v1)
    df_v1 = trk_v1.to_dataframe()
    df_v1.to_csv(runner.metrics_dir / "tracks_RET_V1.csv", index=False)

    # 4. RET-V2
    print("\n--- Running 4/4: RET-V2 (Symmetric Valley + Track-Specific) ---")
    cfg_v2 = RETConfig(variant="RET-V2")
    trk_v2, res_v2, snaps_v2, rt_v2 = runner.run_tracker(cfg_v2)
    df_v2 = trk_v2.to_dataframe()
    df_v2.to_csv(runner.metrics_dir / "tracks_RET_V2.csv", index=False)

    # Save configs to JSON
    for name, cfg in [("RET_B0", cfg_b0), ("RET_Time", cfg_time), ("RET_V1", cfg_v1), ("RET_V2", cfg_v2)]:
        c_dict = {k: v for k, v in vars(cfg).items() if not k.startswith("_")}
        (runner.configs_dir / f"{name}_config.json").write_text(json.dumps(c_dict, indent=2), encoding="utf-8")

    print("\n=======================================================")
    print("STEP 2: EXTRACTING DETAILED DIAGNOSTICS FOR PAIRS 33–49")
    print("=======================================================")

    diag_rows = []
    comparisons_map = [
        ("RET-B0", snaps_b0, trk_b0, cfg_b0),
        ("RET-Time", snaps_time, trk_time, cfg_time),
        ("RET-V1", snaps_v1, trk_v1, cfg_v1),
        ("RET-V2", snaps_v2, trk_v2, cfg_v2),
    ]

    for p_num in range(33, 50):
        matching_indices = runner.manifest[runner.manifest["pair_index"] == p_num].index
        if not len(matching_indices):
            continue
        idx = matching_indices[0]
        ts = runner.timestamps[idx]

        for variant_str, snaps, tracker, cfg_cur in comparisons_map:
            snap = snaps[idx]
            res = snap["res"]
            dt_hr = snap["dt_hours"]
            active_bef = snap["active_before"]
            matched_dict = {cid: tid for tid, cid in res.matched_tracks}

            for cand in res.evidence_result.candidates:
                tid = matched_dict.get(cand.candidate_id)
                outcome = "unmatched_unborn"
                rej_reason = "none"
                r_pred_val = None
                r_prev_val = None
                vr_instant_val = None
                cost_val = None
                t_status = None
                m_count = None
                dt_eff_used = dt_hr

                if tid is not None:
                    outcome = "matched_existing_track"
                    trk_obj = tracker.tracks[tid]
                    t_status = trk_obj.status
                    m_count = trk_obj.missed_count
                    obs_match = [o for o in trk_obj.observations if o.frame_idx == idx]
                    if obs_match:
                        o = obs_match[0]
                        r_pred_val = o.predicted_r
                        cost_val = o.association_cost
                        vr_instant_val = o.v_r_instant
                        dt_eff_used = o.dt_hours
                        obs_idx = trk_obj.observations.index(o)
                        if obs_idx > 0:
                            r_prev_val = trk_obj.observations[obs_idx - 1].r_front_px
                else:
                    if cand.r_front_px <= cfg_cur.r_birth_max:
                        for born_tid in res.newly_born_tracks:
                            b_trk = tracker.tracks[born_tid]
                            if b_trk.first.candidate_id == cand.candidate_id:
                                tid = born_tid
                                outcome = "new_track_born"
                                t_status = b_trk.status
                                m_count = b_trk.missed_count
                                cost_val = 0.0
                                vr_instant_val = 0.0
                                dt_eff_used = dt_hr
                                break
                    else:
                        rej_reason = f"exceeded_birth_radius ({cand.r_front_px:.1f} > {cfg_cur.r_birth_max:.1f}px)"

                    if outcome == "unmatched_unborn":
                        reasons_list = []
                        close_tracks = [
                            t_id for t_id, t_info in active_bef.items()
                            if abs(circular_diff_deg(t_info["latest_cpa"], cand.weighted_cpa_deg)) <= 35.0
                        ]
                        if not close_tracks:
                            if cand.r_front_px > cfg_cur.r_birth_max:
                                rej_reason = f"exceeded_birth_radius ({cand.r_front_px:.1f} > {cfg_cur.r_birth_max:.1f}px)"
                            else:
                                rej_reason = "no_eligible_track_in_sector"
                        else:
                            closest_tid = min(
                                close_tracks,
                                key=lambda t_id: abs(circular_diff_deg(active_bef[t_id]["latest_cpa"], cand.weighted_cpa_deg)),
                            )
                            c_info = active_bef[closest_tid]
                            r_prev_val = c_info["latest_r_front"]

                            if cfg_cur.elapsed_time_mode == "track_specific":
                                dt_eff_used = max(0.01, (ts - c_info["last_obs_timestamp"]).total_seconds() / 3600.0)
                            else:
                                dt_eff_used = dt_hr

                            dr = cand.r_front_px - r_prev_val
                            vr_instant_val = dr / dt_eff_used
                            v_pred = c_info["current_vr"] if abs(c_info["current_vr"]) > 0.1 else 10.0
                            r_pred_val = r_prev_val + v_pred * dt_eff_used
                            pred_err = abs(cand.r_front_px - r_pred_val)
                            d_cpa = abs(circular_diff_deg(cand.weighted_cpa_deg, c_info["latest_cpa"]))
                            w_diff = abs(cand.pa_width_deg - c_info["latest_width"])
                            calc_cost = cfg_cur.w_pa * (d_cpa / 5.0) + cfg_cur.w_front * (pred_err / 5.0) + cfg_cur.w_width * (w_diff / 10.0)
                            cost_val = calc_cost

                            if d_cpa > cfg_cur.max_pa_diff_deg:
                                reasons_list.append(f"CPA_gate ({d_cpa:.1f}° > {cfg_cur.max_pa_diff_deg}°)")
                            if vr_instant_val < cfg_cur.min_radial_velocity_px_hr:
                                reasons_list.append(f"radial_velocity_inward_gate ({vr_instant_val:.2f} < {cfg_cur.min_radial_velocity_px_hr} px/hr)")
                            if vr_instant_val > cfg_cur.max_radial_velocity_px_hr:
                                reasons_list.append(f"radial_velocity_outward_gate ({vr_instant_val:.2f} > {cfg_cur.max_radial_velocity_px_hr} px/hr)")
                            if calc_cost >= cfg_cur.gating_cost_threshold:
                                reasons_list.append(f"cost_threshold ({calc_cost:.1f} >= {cfg_cur.gating_cost_threshold})")
                            if cand.r_front_px > cfg_cur.r_birth_max:
                                reasons_list.append(f"birth_gate ({cand.r_front_px:.1f} > {cfg_cur.r_birth_max}px)")

                            rej_reason = "; ".join(reasons_list)

                diag_rows.append({
                    "pair_number": p_num,
                    "internal_frame_index": idx,
                    "timestamp": ts.isoformat(),
                    "variant": variant_str,
                    "candidate_id": cand.candidate_id,
                    "peak_pa": round(cand.peak_pa_deg, 2),
                    "weighted_cpa": round(cand.weighted_cpa_deg, 2),
                    "peak_evidence": round(cand.peak_evidence, 2),
                    "total_evidence": round(cand.total_lobe_evidence, 2),
                    "left_valley_pa": round(cand.left_valley_pa_deg, 2) if cand.left_valley_pa_deg is not None else None,
                    "right_valley_pa": round(cand.right_valley_pa_deg, 2) if cand.right_valley_pa_deg is not None else None,
                    "left_valley_distance": round(cand.left_valley_dist_deg, 2) if cand.left_valley_dist_deg is not None else None,
                    "right_valley_distance": round(cand.right_valley_dist_deg, 2) if cand.right_valley_dist_deg is not None else None,
                    "selected_half_width": round(cand.selected_half_width_deg, 2) if cand.selected_half_width_deg is not None else None,
                    "final_lobe_start": round(cand.pa_start_deg, 2),
                    "final_lobe_end": round(cand.pa_end_deg, 2),
                    "final_lobe_width": round(cand.pa_width_deg, 2),
                    "radial_peak_radius": round(cand.r_peak_px, 2),
                    "observed_front_radius": round(cand.r_front_px, 2),
                    "predicted_front_radius": round(r_pred_val, 2) if r_pred_val is not None else None,
                    "previous_observed_front_radius": round(r_prev_val, 2) if r_prev_val is not None else None,
                    "elapsed_time_used": round(dt_eff_used, 4),
                    "instantaneous_radial_velocity": round(vr_instant_val, 2) if vr_instant_val is not None else None,
                    "association_cost": round(cost_val, 2) if cost_val is not None else None,
                    "track_id": tid,
                    "track_status": t_status,
                    "missed_count": m_count,
                    "association_outcome": outcome,
                    "rejection_reason": rej_reason,
                    "fallback_status": "fallback_used" if cand.fallback_used else "none",
                })

    df_diag_out = pd.DataFrame(diag_rows)
    csv_diag_path = runner.metrics_dir / "pair33_49_candidate_diagnostics.csv"
    df_diag_out.to_csv(csv_diag_path, index=False)
    print(f"Saved candidate diagnostics CSV to {csv_diag_path} ({len(df_diag_out)} rows)")

    print("\n=======================================================")
    print("STEP 3: COMPUTING FULL SEQUENCE COMPARISON METRICS")
    print("=======================================================")

    def get_variant_stats(
        name: str,
        tracker: RadialEvidenceTracker,
        res_list: List[FrameRETResult],
        df_tracks: pd.DataFrame,
        rt_sec: float,
    ) -> Dict[str, Any]:
        all_trks = tracker.get_all_tracks()
        conf_trks = tracker.get_confirmed_tracks()
        total_cands = sum(len(r.evidence_result.candidates) for r in res_list)

        lifespans = [t.hits for t in conf_trks]
        durations_hr = [t.duration_hours for t in conf_trks]
        jitters = [t.cpa_jitter for t in conf_trks if t.hits >= 3]
        vrs = [t.mean_radial_velocity for t in conf_trks if t.hits >= 3]
        cons = [t.outward_consistency for t in conf_trks if t.hits >= 2]
        widths = [obs.pa_width_deg for t in conf_trks for obs in t.observations]

        pred_res = [
            abs(o.r_front_px - o.predicted_r)
            for t in conf_trks
            for o in t.observations
            if o.predicted_r is not None
        ]

        # Reassociations (hits where previous frame was missed)
        reassociations = 0
        total_miss_events = 0
        for t in conf_trks:
            for s_idx in range(1, len(t.observations)):
                f_curr = t.observations[s_idx].frame_idx
                f_prev = t.observations[s_idx - 1].frame_idx
                gap = f_curr - f_prev
                if gap > 1:
                    reassociations += 1
                    total_miss_events += (gap - 1)

        # Gate rejections from candidate diagnostics
        diag_var = df_diag_out[df_diag_out["variant"] == name.replace("_", "-")]
        rej_inward = sum(1 for r in diag_var["rejection_reason"] if "radial_velocity_inward_gate" in str(r))
        rej_outward = sum(1 for r in diag_var["rejection_reason"] if "radial_velocity_outward_gate" in str(r))
        rej_cpa = sum(1 for r in diag_var["rejection_reason"] if "CPA_gate" in str(r))
        rej_cost = sum(1 for r in diag_var["rejection_reason"] if "cost_threshold" in str(r))
        rej_birth = sum(1 for r in diag_var["rejection_reason"] if "birth_gate" in str(r) or "exceeded_birth_radius" in str(r))

        # Terminations
        term_miss = sum(1 for t in conf_trks if t.status == "terminated" and t.latest.r_front_px < (tracker.config.r_max_px - 5.0))
        term_outer = sum(1 for t in conf_trks if t.status == "terminated" and t.latest.r_front_px >= (tracker.config.r_max_px - 5.0))

        # CME ~46 deg target track identification
        cme_target_tid = 42 if name in ("RET_B0", "RET_Time") else 41
        t_cme = df_tracks[df_tracks["track_id"] == cme_target_tid]
        cme_status = (
            f"outer_fov_exit_at_pair_{t_cme['frame_idx'].iloc[-1]+1} ({t_cme['r_front_px'].iloc[-1]:.1f}px)"
            if t_cme["r_front_px"].iloc[-1] >= 120.0
            else f"terminated_at_pair_{t_cme['frame_idx'].iloc[-1]+1} (missed)"
        )

        cme_mean_speed = (
            float((t_cme["r_front_px"].iloc[-1] - t_cme["r_front_px"].iloc[0]) / (len(t_cme) * 0.5 - 0.5))
            if len(t_cme) > 1
            else 0.0
        )

        # Track 49 stats
        t49 = df_tracks[df_tracks["track_id"] == 49]
        t49_p46 = t49[t49["frame_idx"] == 45]  # pair 46 = frame_idx 45

        return {
            "total_detected_candidates": total_cands,
            "total_initiated_tracks": len(all_trks),
            "confirmed_tracks": len(conf_trks),
            "mean_track_duration_frames": round(float(np.mean(lifespans)), 2),
            "max_track_duration_frames": int(np.max(lifespans)),
            "mean_track_duration_hours": round(float(np.mean(durations_hr)), 2),
            "max_track_duration_hours": round(float(np.max(durations_hr)), 2),
            "total_successful_observations": len(df_tracks),
            "total_missed_frame_events": total_miss_events,
            "successful_reassociations": reassociations,
            "mean_cpa_jitter_deg": round(float(np.mean(jitters)), 2),
            "median_cpa_jitter_deg": round(float(np.median(jitters)), 2),
            "mean_radial_velocity_px_hr": round(float(np.mean(vrs)), 2),
            "mean_outward_consistency": round(float(np.mean(cons)), 3),
            "mean_prediction_residual_px": round(float(np.mean(pred_res)), 2),
            "median_prediction_residual_px": round(float(np.median(pred_res)), 2),
            "mean_lobe_width_deg": round(float(np.mean(widths)), 2),
            "rejections_inward_velocity_gate": rej_inward,
            "rejections_outward_velocity_gate": rej_outward,
            "rejections_cpa_gate": rej_cpa,
            "rejections_cost_threshold": rej_cost,
            "rejections_birth_radius": rej_birth,
            "terminations_max_missed": term_miss,
            "terminations_outer_fov": term_outer,
            "runtime_seconds": round(rt_sec, 2),
            "cme_46deg_track_id": cme_target_tid,
            "cme_46deg_duration_frames": len(t_cme),
            "cme_46deg_duration_hours": round(float(t_cme["r_front_px"].count() * 0.5 - 0.5), 1),
            "cme_46deg_final_status": cme_status,
            "cme_46deg_r_front_start_px": round(float(t_cme["r_front_px"].iloc[0]), 1),
            "cme_46deg_r_front_end_px": round(float(t_cme["r_front_px"].iloc[-1]), 1),
            "cme_46deg_mean_speed_px_hr": round(cme_mean_speed, 2),
            "track_49_hits": len(t49),
            "track_49_pair46_dt_used": round(float(t49_p46["dt_hours"].iloc[0]), 2) if len(t49_p46) else None,
            "track_49_pair46_vr_instant": round(float(t49_p46["v_r_instant_px_hr"].iloc[0]), 2) if len(t49_p46) else None,
            "track_49_pair46_vr_smoothed": round(float(t49_p46["v_r_smoothed_px_hr"].iloc[0]), 2) if len(t49_p46) else None,
        }

    stats_b0 = get_variant_stats("RET_B0", trk_b0, res_b0, df_b0, rt_b0)
    stats_time = get_variant_stats("RET_Time", trk_time, res_time, df_time, rt_time)
    stats_v1 = get_variant_stats("RET_V1", trk_v1, res_v1, df_v1, rt_v1)
    stats_v2 = get_variant_stats("RET_V2", trk_v2, res_v2, df_v2, rt_v2)

    metrics_rows = []
    for k in stats_b0.keys():
        metrics_rows.append({
            "metric": k,
            "RET_B0": stats_b0[k],
            "RET_Time": stats_time[k],
            "RET_V1": stats_v1[k],
            "RET_V2": stats_v2[k],
        })

    df_metrics = pd.DataFrame(metrics_rows)
    csv_metrics_path = runner.metrics_dir / "full_sequence_comparison.csv"
    df_metrics.to_csv(csv_metrics_path, index=False)
    print(f"Saved full sequence metrics to {csv_metrics_path}")
    print("\nFull 4-Way Comparison Summary:")
    print(df_metrics.to_string())

    print("\n=======================================================")
    print("STEP 4: GENERATING DIAGNOSTIC TRAJECTORY PLOTS")
    print("=======================================================")
    generate_trajectory_plots(df_b0, df_time, df_v1, df_v2, runner.diag_dir)

    print("\n=======================================================")
    print("STEP 5: GENERATING 4-WAY COMPARISON PANELS & ANIMATIONS")
    print("=======================================================")
    all_frame_img_paths: List[Path] = []
    event_frame_img_paths: List[Path] = []

    for idx in range(runner.n_frames):
        p_num = int(runner.manifest.iloc[idx]["pair_index"])
        ts = runner.timestamps[idx]
        rd_img = runner.rd_images[idx]
        val_m = runner.valid_masks[idx]

        snap_b0 = snaps_b0[idx]
        snap_time = snaps_time[idx]
        snap_v1 = snaps_v1[idx]
        snap_v2 = snaps_v2[idx]

        fpath = runner.comp_dir / f"compare_4way_pair_{p_num:03d}.png"
        generate_4way_frame(
            pair_num=p_num,
            frame_idx=idx,
            ts=ts,
            rd_img=rd_img,
            val_m=val_m,
            snaps_b0=snap_b0,
            snaps_time=snap_time,
            snaps_v1=snap_v1,
            snaps_v2=snap_v2,
            grid=runner.grid,
            r_birth_max=48.0,
            out_path=fpath,
        )
        all_frame_img_paths.append(fpath)
        if 33 <= p_num <= 49:
            event_frame_img_paths.append(fpath)

    print(f"Rendered {len(all_frame_img_paths)} comparison panels.")

    # 1. Full 63-pair animation
    out_full_gif = runner.anim_dir / "ret_v2_4way_full_sequence.gif"
    pil_full = [Image.open(p) for p in all_frame_img_paths]
    pil_full[0].save(out_full_gif, save_all=True, append_images=pil_full[1:], duration=250, loop=0)
    print(f"Saved full sequence animation to {out_full_gif}")

    # 2. Detailed event animation (Pairs 33-49)
    out_event_gif = runner.anim_dir / "ret_v2_event_pairs33_49.gif"
    pil_event = [Image.open(p) for p in event_frame_img_paths]
    pil_event[0].save(out_event_gif, save_all=True, append_images=pil_event[1:], duration=450, loop=0)
    print(f"Saved event animation to {out_event_gif}")

    # Manifest provenance
    manifest_data = {
        "timestamp": datetime.now().isoformat(),
        "starting_commit": "9d4a3265bcadd6524801bbc39394417f315a9a15",
        "modified_files": ["experiments/ret_tracking/ret_tracker.py"],
        "new_files": [
            "tests/test_ret_v2_time.py",
            "experiments/ret_tracking/run_ret_v2_experiment.py",
        ],
        "dataset": "runs/dual_archive_20101212/preprocessed",
        "n_frames": runner.n_frames,
        "variants": ["RET-B0", "RET-Time", "RET-V1", "RET-V2"],
        "runtimes_seconds": {
            "RET-B0": rt_b0,
            "RET-Time": rt_time,
            "RET-V1": rt_v1,
            "RET-V2": rt_v2,
        },
        "artifacts_generated": {
            "metrics": [
                str(csv_metrics_path),
                str(csv_diag_path),
                str(runner.metrics_dir / "tracks_RET_B0.csv"),
                str(runner.metrics_dir / "tracks_RET_Time.csv"),
                str(runner.metrics_dir / "tracks_RET_V1.csv"),
                str(runner.metrics_dir / "tracks_RET_V2.csv"),
            ],
            "animations": [str(out_full_gif), str(out_event_gif)],
            "diagnostics": [
                str(runner.diag_dir / "cme_46deg_and_track49_diagnostics.png"),
                str(runner.diag_dir / "all_variants_kinematics_and_residuals.png"),
            ],
        },
    }
    (runner.out_base / "manifest.json").write_text(json.dumps(manifest_data, indent=2), encoding="utf-8")
    print(f"Saved run manifest to {runner.out_base / 'manifest.json'}")

    print("\n=======================================================")
    print("ALL RUNS, METRICS, AND DELIVERABLES SUCCESSFULLY COMPLETED!")
    print("=======================================================")


if __name__ == "__main__":
    run_full_ret_v2_experiment()
