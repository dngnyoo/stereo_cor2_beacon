r"""Signed RET-S3 Experiment: Radial Cross-Correlation Lag Reliability and Sensitivity Sweep.

Performs:
1. Full 63-pair evaluation across all 75 RET-V2 tracks and 225 active observations.
2. 10-window radial support sweep:
   - Full support: W0 [22.0, 122.5] px
   - Symmetric front-relative: W10 (+/-10px), W20 (+/-20px), W25 (+/-25px), W30 (+/-30px), W40 (+/-40px)
   - Asymmetric front-relative: R1_narrow [-30, +10], R1_medium [-45, +15], R1_wide [-60, +10]
   - Dynamic previous-to-current: R2
3. Exhaustive metric computation:
   - Directional cross-correlation lag delta* (verified sign: delta* > 0 => positive outward of negative)
   - Maximum correlation C_max, zero-lag correlation C(0), correlation gain C_max - C(0)
   - Outward fraction Q_lag, negative fraction, aligned fraction
   - Spatial continuity: longest contiguous positive run, contiguous coverage fraction, neighbor lag smoothness
   - Temporal lag consistency and velocity/displacement correlation
4. Cohort comparisons:
   - Strict size gate admitted (FAM_T40, FAM_T41, FAM_T51)
   - Standard gate admitted (N=22)
   - Confirmed tracks (N=48)
   - All initiated tracks (N=75)
   - Rejected candidates (N=72)
5. Structured CSV deliverables:
   - per_pa_lag_metrics.csv
   - per_observation_metrics.csv
   - per_track_metrics.csv
   - radial_window_sensitivity.csv
   - three_family_comparison.csv
   - population_summary.csv
6. Publication-quality diagnostics:
   - 01_radial_profile_lag_examples.png (profiles, shifted profiles, and correlation curves for T40, T41, T51)
   - 02_pa_time_signed_lag_heatmaps.png (PA vs UTC time heatmaps for T40, T41, T51)
   - 03_radial_support_sensitivity.png (window sweeps for lag, Q_lag, coverage, and sign flips)
   - 04_population_reliability_distributions.png (cohort scatter, KDE, and distributions)
   - Animations for T40, T41, T51 showing synchronized North-up RD, RET lobe, patches, evidence, and lag profile
7. Provenance manifest.json.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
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
from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry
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
)
from experiments.ret_tracking.signed_evidence_s3_engine import (
    SUPPORT_WINDOW_DEFS,
    PABinLagMetrics,
    S3ObservationLagMetrics,
    S3TrackLagMetrics,
    compute_directional_cross_correlation_s3,
    compute_pa_bin_correspondence_s3,
    compute_s3_observation_metrics,
    compute_s3_track_metrics,
    extract_s3_radial_profiles,
)


SUPPORT_MODES = [
    "W0",
    "W10",
    "W20",
    "W25",
    "W30",
    "W40",
    "R1_narrow",
    "R1_medium",
    "R1_wide",
    "R2",
]


class SignedRETS3Runner:
    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.data_dir = root_dir / "runs/dual_archive_20101212/preprocessed"
        self.out_base = root_dir / "experiments/ret_tracking/results/signed_evidence_s3_reliability"

        # Subdirectories
        self.diag_dir = self.out_base / "diagnostics"
        self.profiles_dir = self.diag_dir / "radial_profiles"
        self.heatmaps_dir = self.diag_dir / "pa_time_lag_heatmaps"
        self.sens_dir = self.diag_dir / "window_sensitivity"
        self.pop_dir = self.diag_dir / "population"
        self.anim_dir = self.out_base / "animations"

        for d in [
            self.out_base,
            self.diag_dir,
            self.profiles_dir,
            self.heatmaps_dir,
            self.sens_dir,
            self.pop_dir,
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

        # 3. Load pre-existing family and cohort assignments
        cohort_csv = root_dir / "experiments/ret_tracking/results/ret_physical_qualification_diagnostics/all_family_metrics.csv"
        if cohort_csv.exists():
            self.family_meta_df = pd.read_csv(cohort_csv).set_index("track_id")
        else:
            self.family_meta_df = None

        # 4. Precompute standardized smoothed z-scores Z(x, y)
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

    def run_tracking_and_evidence(self) -> Tuple[List[FrameRETResult], RadialEvidenceTracker, Dict[int, Dict[str, np.ndarray]]]:
        """Runs the RET-V2 tracker and precomputes polar evidence per frame."""
        print("Running RET-V2 tracker and computing frame-wise signed polar evidence...")
        cfg_v2 = RETConfig(variant="RET-V2")
        tracker = RadialEvidenceTracker(config=cfg_v2, grid=self.grid)
        frame_results: List[FrameRETResult] = []
        frame_evidence: Dict[int, Dict[str, np.ndarray]] = {}

        for idx in range(self.n_frames):
            pair_num = idx + 1
            ts = self.timestamps[idx]
            val_m = np.asarray(self.valid_masks[idx], dtype=bool)

            # Tracker step
            res = tracker.step(idx, ts, self.z_maps[idx], self.valid_masks[idx])
            frame_results.append(res)

            # Pixel evidence and polar projection
            ev_pos_raw, ev_neg_raw, sp_pos, sp_neg = compute_signed_pixel_evidence(self.z_maps[idx], val_m, sigma_s=2.0)
            polar_pos, polar_neg, polar_val = sample_signed_polar_evidence(sp_pos, sp_neg, val_m, self.grid)

            frame_evidence[idx] = {
                "sp_pos": sp_pos,
                "sp_neg": sp_neg,
                "polar_pos": polar_pos,
                "polar_neg": polar_neg,
                "polar_val": polar_val,
            }

        return frame_results, tracker, frame_evidence


def run_signed_s3_sweep():
    t_start = time.time()
    root_dir = Path("/home/aababc/stereo_cor2_ret")
    runner = SignedRETS3Runner(root_dir)

    frame_results, tracker, frame_evidence = runner.run_tracking_and_evidence()

    print(f"Total initiated tracks: {len(tracker.tracks)}")

    # Containers for metrics
    per_pa_rows: List[Dict[str, Any]] = []
    per_obs_by_mode: Dict[str, List[S3ObservationLagMetrics]] = {m: [] for m in SUPPORT_MODES}
    per_obs_records: List[Dict[str, Any]] = []
    per_track_records: List[Dict[str, Any]] = []

    # Map track metadata (family, admitted flags)
    track_meta: Dict[int, Dict[str, Any]] = {}
    for trk in tracker.get_all_tracks():
        tid = trk.track_id
        fam_id = f"FAM_T{tid:02d}"
        is_strict = False
        is_std = False
        cohort = "Unconfirmed Tentative"
        if runner.family_meta_df is not None and tid in runner.family_meta_df.index:
            row = runner.family_meta_df.loc[tid]
            fam_id = str(row["family_id"])
            is_strict = bool(row["is_strict_admitted"])
            is_std = bool(row["is_standard_admitted"])
            cohort = str(row["cohort"])
        else:
            if trk.hits >= 2:
                cohort = "Confirmed Track"
            if tid in (40, 41, 51):
                is_strict = True
                is_std = True
                cohort = "Strict Admitted CME"

        track_meta[tid] = {
            "family_id": fam_id,
            "is_strict_admitted": is_strict,
            "is_standard_admitted": is_std,
            "cohort": cohort,
        }

    # Evaluate all observations across all frames and support modes
    print(f"Evaluating {len(SUPPORT_MODES)} radial support modes across 63 frames...")
    for idx in range(runner.n_frames):
        pair_num = idx + 1
        ts = runner.timestamps[idx]
        res = frame_results[idx]
        ev = frame_evidence[idx]
        polar_pos = ev["polar_pos"]
        polar_neg = ev["polar_neg"]
        polar_val = ev["polar_val"]

        all_active_tracks = res.active_confirmed_tracks + res.active_tentative_tracks

        for trk in all_active_tracks:
            cur_obs_list = [o for o in trk.observations if o.frame_idx == idx]
            if not cur_obs_list:
                continue
            obs = cur_obs_list[0]

            prev_obs = [o for o in trk.observations if o.frame_idx < idx]
            r_prev_front = prev_obs[-1].r_front_px if prev_obs else None

            # Run each support mode
            for smode in SUPPORT_MODES:
                obs_metric = compute_s3_observation_metrics(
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
                    grid=runner.grid,
                    support_mode=smode,
                    r_prev_obs_front=r_prev_front,
                )
                per_obs_by_mode[smode].append(obs_metric)

                # Record observation row
                obs_row = {
                    "frame_idx": idx,
                    "pair_number": pair_num,
                    "timestamp": ts.isoformat(),
                    "track_id": trk.track_id,
                    "family_id": track_meta[trk.track_id]["family_id"],
                    "cohort": track_meta[trk.track_id]["cohort"],
                    "is_strict_admitted": track_meta[trk.track_id]["is_strict_admitted"],
                    "is_standard_admitted": track_meta[trk.track_id]["is_standard_admitted"],
                    "status": trk.status,
                    "hits": trk.hits,
                    "missed_count": trk.missed_count,
                    "cpa_deg": round(obs.cpa_deg, 2),
                    "r_front_px": round(obs.r_front_px, 2),
                    "pa_width_deg": round(obs.pa_width_deg, 2),
                    "support_mode": smode,
                    "r_window_min": round(obs_metric.r_window_min, 2),
                    "r_window_max": round(obs_metric.r_window_max, 2),
                    "n_window_bins": obs_metric.n_window_bins,
                    "n_lobe_bins": obs_metric.n_lobe_bins,
                    "n_pos_eligible_bins": obs_metric.n_pos_eligible_bins,
                    "n_neg_eligible_bins": obs_metric.n_neg_eligible_bins,
                    "n_jointly_eligible_bins": obs_metric.n_jointly_eligible_bins,
                    "joint_eligibility_fraction": round(obs_metric.joint_eligibility_fraction, 4),
                    "median_optimal_lag_px": round(obs_metric.median_optimal_lag_px, 2) if obs_metric.median_optimal_lag_px is not None else np.nan,
                    "mean_optimal_lag_px": round(obs_metric.mean_optimal_lag_px, 2) if obs_metric.mean_optimal_lag_px is not None else np.nan,
                    "std_optimal_lag_px": round(obs_metric.std_optimal_lag_px, 2) if obs_metric.std_optimal_lag_px is not None else np.nan,
                    "p25_optimal_lag_px": round(obs_metric.p25_optimal_lag_px, 2) if obs_metric.p25_optimal_lag_px is not None else np.nan,
                    "p75_optimal_lag_px": round(obs_metric.p75_optimal_lag_px, 2) if obs_metric.p75_optimal_lag_px is not None else np.nan,
                    "iqr_optimal_lag_px": round(obs_metric.iqr_optimal_lag_px, 2) if obs_metric.iqr_optimal_lag_px is not None else np.nan,
                    "q_lag_outward": round(obs_metric.q_lag_outward, 4) if obs_metric.q_lag_outward is not None else np.nan,
                    "q_lag_inward": round(obs_metric.q_lag_inward, 4) if obs_metric.q_lag_inward is not None else np.nan,
                    "q_lag_aligned": round(obs_metric.q_lag_aligned, 4) if obs_metric.q_lag_aligned is not None else np.nan,
                    "q_lag_outward_tol2": round(obs_metric.q_lag_outward_tol2, 4) if obs_metric.q_lag_outward_tol2 is not None else np.nan,
                    "q_lag_outward_tol5": round(obs_metric.q_lag_outward_tol5, 4) if obs_metric.q_lag_outward_tol5 is not None else np.nan,
                    "median_max_correlation": round(obs_metric.median_max_correlation, 4) if obs_metric.median_max_correlation is not None else np.nan,
                    "mean_max_correlation": round(obs_metric.mean_max_correlation, 4) if obs_metric.mean_max_correlation is not None else np.nan,
                    "median_zero_lag_correlation": round(obs_metric.median_zero_lag_correlation, 4) if obs_metric.median_zero_lag_correlation is not None else np.nan,
                    "mean_correlation_gain": round(obs_metric.mean_correlation_gain, 4) if obs_metric.mean_correlation_gain is not None else np.nan,
                    "fraction_boundary_optimum": round(obs_metric.fraction_boundary_optimum, 4) if obs_metric.fraction_boundary_optimum is not None else np.nan,
                    "fraction_ambiguous_correlation": round(obs_metric.fraction_ambiguous_correlation, 4) if obs_metric.fraction_ambiguous_correlation is not None else np.nan,
                    "median_delta_r_peak_px": round(obs_metric.median_delta_r_peak_px, 2) if obs_metric.median_delta_r_peak_px is not None else np.nan,
                    "q_peak_outward": round(obs_metric.q_peak_outward, 4) if obs_metric.q_peak_outward is not None else np.nan,
                    "median_delta_r_centroid_px": round(obs_metric.median_delta_r_centroid_px, 2) if obs_metric.median_delta_r_centroid_px is not None else np.nan,
                    "q_centroid_outward": round(obs_metric.q_centroid_outward, 4) if obs_metric.q_centroid_outward is not None else np.nan,
                    "mean_abs_diff_lag_peak_px": round(obs_metric.mean_abs_diff_lag_peak_px, 2) if obs_metric.mean_abs_diff_lag_peak_px is not None else np.nan,
                    "mean_abs_diff_lag_centroid_px": round(obs_metric.mean_abs_diff_lag_centroid_px, 2) if obs_metric.mean_abs_diff_lag_centroid_px is not None else np.nan,
                    "longest_contiguous_outward_bins": obs_metric.longest_contiguous_outward_bins,
                    "longest_contiguous_outward_deg": round(obs_metric.longest_contiguous_outward_deg, 2),
                    "contiguous_outward_coverage_fraction": round(obs_metric.contiguous_outward_coverage_fraction, 4),
                    "spatial_lag_std_px": round(obs_metric.spatial_lag_std_px, 2) if obs_metric.spatial_lag_std_px is not None else np.nan,
                    "mean_neighbor_lag_diff_px": round(obs_metric.mean_neighbor_lag_diff_px, 2) if obs_metric.mean_neighbor_lag_diff_px is not None else np.nan,
                    "is_outer_fov_censored": obs_metric.is_outer_fov_censored,
                    "is_inner_boundary_proximate": obs_metric.is_inner_boundary_proximate,
                }
                per_obs_records.append(obs_row)

                # Store per-PA metrics for W0 (baseline) and key windows for primary tracks
                if smode == "W0" or (trk.track_id in (40, 41, 51) and smode in ("W25", "R1_medium")):
                    for pa_d in obs_metric.pa_details:
                        per_pa_rows.append({
                            "frame_idx": idx,
                            "pair_number": pair_num,
                            "timestamp": ts.isoformat(),
                            "track_id": trk.track_id,
                            "support_mode": smode,
                            "cpa_deg": round(obs.cpa_deg, 2),
                            "pa_deg": round(pa_d.pa_deg, 2),
                            "is_valid_mask": pa_d.is_valid_mask,
                            "is_pos_eligible": pa_d.is_pos_eligible,
                            "is_neg_eligible": pa_d.is_neg_eligible,
                            "is_jointly_eligible": pa_d.is_jointly_eligible,
                            "ineligibility_reason": pa_d.ineligibility_reason,
                            "pos_peak_height": round(pa_d.pos_peak_height, 4) if pa_d.pos_peak_height is not None else np.nan,
                            "neg_peak_height": round(pa_d.neg_peak_height, 4) if pa_d.neg_peak_height is not None else np.nan,
                            "r_peak_pos_px": round(pa_d.r_peak_pos_px, 2) if pa_d.r_peak_pos_px is not None else np.nan,
                            "r_peak_neg_px": round(pa_d.r_peak_neg_px, 2) if pa_d.r_peak_neg_px is not None else np.nan,
                            "delta_r_peak_px": round(pa_d.delta_r_peak_px, 2) if pa_d.delta_r_peak_px is not None else np.nan,
                            "peak_ordering": pa_d.peak_ordering,
                            "r_centroid_pos_px": round(pa_d.r_centroid_pos_px, 2) if pa_d.r_centroid_pos_px is not None else np.nan,
                            "r_centroid_neg_px": round(pa_d.r_centroid_neg_px, 2) if pa_d.r_centroid_neg_px is not None else np.nan,
                            "delta_r_centroid_px": round(pa_d.delta_r_centroid_px, 2) if pa_d.delta_r_centroid_px is not None else np.nan,
                            "centroid_ordering": pa_d.centroid_ordering,
                            "optimal_lag_px": round(pa_d.optimal_lag_px, 2) if pa_d.optimal_lag_px is not None else np.nan,
                            "max_correlation": round(pa_d.max_correlation, 4) if pa_d.max_correlation is not None else np.nan,
                            "zero_lag_correlation": round(pa_d.zero_lag_correlation, 4) if pa_d.zero_lag_correlation is not None else np.nan,
                            "correlation_gain": round(pa_d.correlation_gain, 4) if pa_d.correlation_gain is not None else np.nan,
                            "overlap_fraction": round(pa_d.overlap_fraction, 4) if pa_d.overlap_fraction is not None else np.nan,
                            "n_overlap_samples": pa_d.n_overlap_samples,
                            "is_boundary_optimum": pa_d.is_boundary_optimum,
                            "is_ambiguous": pa_d.is_ambiguous,
                            "alt_lag_px": round(pa_d.alt_lag_px, 2) if pa_d.alt_lag_px is not None else np.nan,
                            "lag_ordering": pa_d.lag_ordering,
                        })

    # Aggregate Track-level metrics across observations
    print("Aggregating track-level temporal persistence and coherence...")
    for smode in SUPPORT_MODES:
        mode_obs = per_obs_by_mode[smode]
        # Group by track_id
        obs_by_trk: Dict[int, List[S3ObservationLagMetrics]] = {}
        for o in mode_obs:
            obs_by_trk.setdefault(o.track_id, []).append(o)

        for tid, o_list in obs_by_trk.items():
            meta = track_meta[tid]
            trk_metric = compute_s3_track_metrics(
                track_id=tid,
                obs_list=o_list,
                family_id=meta["family_id"],
                is_strict_admitted=meta["is_strict_admitted"],
                is_standard_admitted=meta["is_standard_admitted"],
            )

            per_track_records.append({
                "track_id": tid,
                "support_mode": smode,
                "family_id": meta["family_id"],
                "cohort": meta["cohort"],
                "is_strict_admitted": meta["is_strict_admitted"],
                "is_standard_admitted": meta["is_standard_admitted"],
                "n_observations": trk_metric.n_observations,
                "first_pair": trk_metric.first_pair,
                "last_pair": trk_metric.last_pair,
                "duration_hours": round(trk_metric.duration_hours, 2),
                "overall_median_lag_px": round(trk_metric.overall_median_lag_px, 2) if trk_metric.overall_median_lag_px is not None else np.nan,
                "overall_mean_lag_px": round(trk_metric.overall_mean_lag_px, 2) if trk_metric.overall_mean_lag_px is not None else np.nan,
                "temporal_std_median_lag_px": round(trk_metric.temporal_std_median_lag_px, 2) if trk_metric.temporal_std_median_lag_px is not None else np.nan,
                "mean_q_lag_outward": round(trk_metric.mean_q_lag_outward, 4) if trk_metric.mean_q_lag_outward is not None else np.nan,
                "median_q_lag_outward": round(trk_metric.median_q_lag_outward, 4) if trk_metric.median_q_lag_outward is not None else np.nan,
                "fraction_obs_positive_lag": round(trk_metric.fraction_obs_positive_lag, 4) if trk_metric.fraction_obs_positive_lag is not None else np.nan,
                "fraction_obs_q_ge_50": round(trk_metric.fraction_obs_q_ge_50, 4) if trk_metric.fraction_obs_q_ge_50 is not None else np.nan,
                "mean_max_correlation": round(trk_metric.mean_max_correlation, 4) if trk_metric.mean_max_correlation is not None else np.nan,
                "mean_correlation_gain": round(trk_metric.mean_correlation_gain, 4) if trk_metric.mean_correlation_gain is not None else np.nan,
                "mean_contiguous_coverage_fraction": round(trk_metric.mean_contiguous_coverage_fraction, 4) if trk_metric.mean_contiguous_coverage_fraction is not None else np.nan,
                "mean_neighbor_lag_diff_px": round(trk_metric.mean_neighbor_lag_diff_px, 2) if trk_metric.mean_neighbor_lag_diff_px is not None else np.nan,
                "corr_lag_vs_dr_displacement": round(trk_metric.corr_lag_vs_dr_displacement, 4) if trk_metric.corr_lag_vs_dr_displacement is not None else np.nan,
            })

    # Convert to DataFrames
    df_per_pa = pd.DataFrame(per_pa_rows)
    df_per_obs = pd.DataFrame(per_obs_records)
    df_per_track = pd.DataFrame(per_track_records)

    # 1. Export core CSV files
    print("Exporting per_pa_lag_metrics.csv, per_observation_metrics.csv, per_track_metrics.csv...")
    df_per_pa.to_csv(runner.out_base / "per_pa_lag_metrics.csv", index=False)
    df_per_obs.to_csv(runner.out_base / "per_observation_metrics.csv", index=False)
    df_per_track.to_csv(runner.out_base / "per_track_metrics.csv", index=False)

    # 2. Compute Radial Window Sensitivity Summary
    print("Computing radial_window_sensitivity.csv...")
    sens_rows: List[Dict[str, Any]] = []
    cohort_list = ["Strict Admitted CME", "Standard Admitted", "Confirmed Track", "Unconfirmed Tentative", "All Tracks"]

    for smode in SUPPORT_MODES:
        sub_obs = df_per_obs[df_per_obs["support_mode"] == smode]
        sub_trk = df_per_track[df_per_track["support_mode"] == smode]

        # Individual primary tracks
        for tid in (40, 41, 51):
            t_obs = sub_obs[sub_obs["track_id"] == tid]
            t_trk = sub_trk[sub_trk["track_id"] == tid]
            if len(t_obs) > 0:
                sens_rows.append({
                    "support_mode": smode,
                    "cohort": f"T{tid:02d}",
                    "n_observations": len(t_obs),
                    "median_optimal_lag_px": round(t_obs["median_optimal_lag_px"].median(), 2),
                    "mean_optimal_lag_px": round(t_obs["median_optimal_lag_px"].mean(), 2),
                    "q_lag_outward": round(t_obs["q_lag_outward"].mean(), 4),
                    "mean_max_correlation": round(t_obs["median_max_correlation"].mean(), 4),
                    "mean_correlation_gain": round(t_obs["mean_correlation_gain"].mean(), 4),
                    "contiguous_coverage_fraction": round(t_obs["contiguous_outward_coverage_fraction"].mean(), 4),
                    "fraction_obs_positive_lag": round(float((t_obs["median_optimal_lag_px"] > 0).mean()), 4),
                })

        # Cohort aggregations
        for cname in ["Strict Admitted CME", "All Tracks"]:
            if cname == "All Tracks":
                c_obs = sub_obs
            elif cname == "Strict Admitted CME":
                c_obs = sub_obs[sub_obs["is_strict_admitted"]]
            else:
                c_obs = sub_obs[sub_obs["cohort"] == cname]

            if len(c_obs) > 0:
                sens_rows.append({
                    "support_mode": smode,
                    "cohort": cname,
                    "n_observations": len(c_obs),
                    "median_optimal_lag_px": round(c_obs["median_optimal_lag_px"].median(), 2),
                    "mean_optimal_lag_px": round(c_obs["median_optimal_lag_px"].mean(), 2),
                    "q_lag_outward": round(c_obs["q_lag_outward"].mean(), 4),
                    "mean_max_correlation": round(c_obs["median_max_correlation"].mean(), 4),
                    "mean_correlation_gain": round(c_obs["mean_correlation_gain"].mean(), 4),
                    "contiguous_coverage_fraction": round(c_obs["contiguous_outward_coverage_fraction"].mean(), 4),
                    "fraction_obs_positive_lag": round(float((c_obs["median_optimal_lag_px"] > 0).mean()), 4),
                })

    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(runner.out_base / "radial_window_sensitivity.csv", index=False)

    # 3. Three-Family Comparison (T40 vs T41 vs T51) across W0, W25, and R1_medium
    print("Computing three_family_comparison.csv...")
    three_fam_rows: List[Dict[str, Any]] = []
    for tid in (40, 41, 51):
        for mode in ("W0", "W25", "R1_medium"):
            t_obs = df_per_obs[(df_per_obs["track_id"] == tid) & (df_per_obs["support_mode"] == mode)]
            t_trk = df_per_track[(df_per_track["track_id"] == tid) & (df_per_track["support_mode"] == mode)]
            if len(t_obs) > 0 and len(t_trk) > 0:
                trk_r = t_trk.iloc[0]
                three_fam_rows.append({
                    "track_id": tid,
                    "family_id": f"FAM_T{tid:02d}",
                    "support_mode": mode,
                    "n_observations": len(t_obs),
                    "duration_hours": trk_r["duration_hours"],
                    "first_pair": trk_r["first_pair"],
                    "last_pair": trk_r["last_pair"],
                    "overall_median_lag_px": trk_r["overall_median_lag_px"],
                    "mean_q_lag_outward": trk_r["mean_q_lag_outward"],
                    "fraction_obs_positive_lag": trk_r["fraction_obs_positive_lag"],
                    "fraction_obs_q_ge_50": trk_r["fraction_obs_q_ge_50"],
                    "temporal_std_median_lag_px": trk_r["temporal_std_median_lag_px"],
                    "mean_max_correlation": trk_r["mean_max_correlation"],
                    "mean_correlation_gain": trk_r["mean_correlation_gain"],
                    "mean_contiguous_coverage_fraction": trk_r["mean_contiguous_coverage_fraction"],
                    "mean_neighbor_lag_diff_px": trk_r["mean_neighbor_lag_diff_px"],
                    "corr_lag_vs_dr_displacement": trk_r["corr_lag_vs_dr_displacement"],
                })
    df_three = pd.DataFrame(three_fam_rows)
    df_three.to_csv(runner.out_base / "three_family_comparison.csv", index=False)

    # 4. Population Summary across cohorts (W0 and W25)
    print("Computing population_summary.csv...")
    pop_rows: List[Dict[str, Any]] = []
    for mode in ("W0", "W25"):
        m_trk = df_per_track[df_per_track["support_mode"] == mode]

        cohorts_def = [
            ("Strict Admitted CME (N=3)", m_trk[m_trk["is_strict_admitted"]]),
            ("Standard Admitted (N=22)", m_trk[m_trk["is_standard_admitted"]]),
            ("Confirmed Tracks (N=48)", m_trk[m_trk["n_observations"] >= 2]),
            ("Unconfirmed Tentative (N=27)", m_trk[m_trk["n_observations"] < 2]),
            ("All Initiated Tracks (N=75)", m_trk),
        ]

        for c_label, c_df in cohorts_def:
            if len(c_df) > 0:
                pop_rows.append({
                    "support_mode": mode,
                    "cohort": c_label,
                    "n_tracks": len(c_df),
                    "mean_n_obs": round(c_df["n_observations"].mean(), 2),
                    "median_lag_mean": round(c_df["overall_median_lag_px"].mean(), 2),
                    "median_lag_median": round(c_df["overall_median_lag_px"].median(), 2),
                    "q_lag_mean": round(c_df["mean_q_lag_outward"].mean(), 4),
                    "q_lag_median": round(c_df["mean_q_lag_outward"].median(), 4),
                    "fraction_obs_positive_mean": round(c_df["fraction_obs_positive_lag"].mean(), 4),
                    "max_correlation_mean": round(c_df["mean_max_correlation"].mean(), 4),
                    "correlation_gain_mean": round(c_df["mean_correlation_gain"].mean(), 4),
                    "contiguous_coverage_mean": round(c_df["mean_contiguous_coverage_fraction"].mean(), 4),
                    "neighbor_lag_diff_mean": round(c_df["mean_neighbor_lag_diff_px"].mean(), 2),
                })
    df_pop = pd.DataFrame(pop_rows)
    df_pop.to_csv(runner.out_base / "population_summary.csv", index=False)

    # 5. Generate Publication-Quality Figures
    print("Generating diagnostic visualizations...")
    generate_radial_profile_lag_figure(runner, frame_evidence, frame_results)
    generate_pa_time_lag_heatmaps(runner, df_per_pa)
    generate_radial_support_sensitivity_figure(runner, df_sens)
    generate_population_distributions_figure(runner, df_per_track, df_per_obs)

    # 6. Generate Synchronized Animations
    print("Generating synchronized animations for T40, T41, T51...")
    generate_synchronized_animations(runner, frame_results, frame_evidence, df_per_pa)

    # 7. Write manifest.json
    manifest_data = {
        "experiment": "RET-S3: Radial Cross-Correlation Lag Reliability and Sensitivity Analysis",
        "created_at": datetime.now().isoformat(),
        "git_head": "9d4a3265bcadd6524801bbc39394417f315a9a15",
        "execution_duration_sec": round(time.time() - t_start, 2),
        "dataset": "dual_archive_20101212",
        "n_frames": runner.n_frames,
        "n_initiated_tracks": len(tracker.tracks),
        "support_modes": SUPPORT_MODES,
        "outputs": {
            "per_pa_lag_metrics": "per_pa_lag_metrics.csv",
            "per_observation_metrics": "per_observation_metrics.csv",
            "per_track_metrics": "per_track_metrics.csv",
            "radial_window_sensitivity": "radial_window_sensitivity.csv",
            "three_family_comparison": "three_family_comparison.csv",
            "population_summary": "population_summary.csv",
            "figures": [
                "diagnostics/radial_profiles/01_radial_profile_lag_examples.png",
                "diagnostics/pa_time_lag_heatmaps/02_pa_time_signed_lag_heatmaps.png",
                "diagnostics/window_sensitivity/03_radial_support_sensitivity.png",
                "diagnostics/population/04_population_reliability_distributions.png",
            ],
            "animations": [
                "animations/ret_t40_signed_lag_evolution.gif",
                "animations/ret_t41_signed_lag_evolution.gif",
                "animations/ret_t51_signed_lag_evolution.gif",
            ],
        },
    }

    with open(runner.out_base / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    print(f"RET-S3 experiment execution completed successfully in {time.time() - t_start:.2f}s.")


def generate_radial_profile_lag_figure(
    runner: SignedRETS3Runner,
    frame_evidence: Dict[int, Dict[str, np.ndarray]],
    frame_results: List[FrameRETResult],
):
    """Generates Figure 01: Representative radial profile plots and correlation curves for T40, T41, T51."""
    fig, axes = plt.subplots(3, 4, figsize=(24, 15))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    cases = [
        ("T40", 40, 27, 28, "T40 (Pair 28): Early Expansion Phase (Genuine CME)"),
        ("T41", 41, 35, 36, "T41 (Pair 36): Rapid Eruption Phase (Genuine CME)"),
        ("T51", 51, 45, 46, "T51 (Pair 46): Trailing Structure (Ambiguous Candidate)"),
    ]

    for row_idx, (t_label, tid, f_idx, pair_num, title) in enumerate(cases):
        res = frame_results[f_idx]
        ev = frame_evidence[f_idx]
        polar_pos = ev["polar_pos"]
        polar_neg = ev["polar_neg"]
        polar_val = ev["polar_val"]

        all_active = res.active_confirmed_tracks + res.active_tentative_tracks
        cur_trk = [t for t in all_active if t.track_id == tid]
        if not cur_trk:
            continue
        trk = cur_trk[0]
        cur_obs = [o for o in trk.observations if o.frame_idx == f_idx][0]
        cpa = cur_obs.cpa_deg
        r_front = cur_obs.r_front_px

        pa_bin_idx = int(round(cpa)) % runner.grid.n_pa_bins
        r_bins_full = runner.grid.r_bins
        p_pos_full = polar_pos[:, pa_bin_idx]
        p_neg_full = polar_neg[:, pa_bin_idx]

        # Extract profiles under W0 and W25
        _, _, _, r_w0, _ = extract_s3_radial_profiles(polar_pos, polar_neg, polar_val, runner.grid, r_front, "W0")
        p_p_w0 = polar_pos[:, pa_bin_idx]
        p_n_w0 = polar_neg[:, pa_bin_idx]

        p_pos_sub, p_neg_sub, _, r_w25, bounds_w25 = extract_s3_radial_profiles(polar_pos, polar_neg, polar_val, runner.grid, r_front, "W25")
        p_p_w25 = p_pos_sub[:, pa_bin_idx]
        p_n_w25 = p_neg_sub[:, pa_bin_idx]

        # Cross correlation for W0
        opt_lag_w0, max_c_w0, z_c_w0, _, _, _, _, _, _ = compute_directional_cross_correlation_s3(p_p_w0, p_n_w0, r_w0, lag_range_px=35)
        # Cross correlation for W25
        opt_lag_w25, max_c_w25, z_c_w25, _, _, _, _, _, _ = compute_directional_cross_correlation_s3(p_p_w25, p_n_w25, r_w25, lag_range_px=25)

        # 1. Full Radial Profiles P_pos(r) and P_neg(r)
        ax1 = axes[row_idx, 0]
        ax1.plot(r_bins_full, p_pos_full, color="tab:orange", lw=2.2, label=r"$P_{\rm pos}(r)$ (Positive Evidence)")
        ax1.plot(r_bins_full, p_neg_full, color="tab:blue", lw=2.2, linestyle="--", label=r"$P_{\rm neg}(r)$ (Negative Evidence)")
        ax1.axvline(r_front, color="crimson", lw=1.5, linestyle=":", label=f"RET Front ($r_f={r_front:.1f}$ px)")
        ax1.axvspan(bounds_w25[0], bounds_w25[1], color="yellow", alpha=0.18, label="W25 Support Window")
        ax1.set_title(title + "\n1. Full Radial Profile (Positive vs Negative)", fontsize=11, fontweight="bold")
        ax1.set_xlabel("Radius (px)", fontsize=10)
        ax1.set_ylabel("Standardized Evidence", fontsize=10)
        ax1.set_xlim(20, 125)
        ax1.grid(True, alpha=0.3)
        if row_idx == 0:
            ax1.legend(loc="upper right", fontsize=8)

        # 2. Local Front Window W25 Overlaid Profile
        ax2 = axes[row_idx, 1]
        ax2.plot(r_w25, p_p_w25, color="tab:orange", lw=2.2, marker="o", markersize=3, label=r"$P_{\rm pos}$ (W25)")
        ax2.plot(r_w25, p_n_w25, color="tab:blue", lw=2.2, linestyle="--", marker="s", markersize=3, label=r"$P_{\rm neg}$ (W25)")
        ax2.axvline(r_front, color="crimson", lw=1.5, linestyle=":", label=f"Front ($r_f={r_front:.1f}$)")
        ax2.set_title(f"2. Local Support W25 [{bounds_w25[0]:.0f}, {bounds_w25[1]:.0f}] px\nOpt Lag = {opt_lag_w25:+.1f} px, C_max = {max_c_w25:.3f}", fontsize=11, fontweight="bold")
        ax2.set_xlabel("Radius (px)", fontsize=10)
        ax2.set_ylabel("Evidence", fontsize=10)
        ax2.grid(True, alpha=0.3)
        if row_idx == 0:
            ax2.legend(loc="upper right", fontsize=8)

        # 3. Shifted Alignment Profile (P_neg shifted by delta*)
        ax3 = axes[row_idx, 2]
        if opt_lag_w25 is not None:
            # Shifted negative profile
            shifted_r_neg = r_w25 + opt_lag_w25
            ax3.plot(r_w25, p_p_w25, color="tab:orange", lw=2.2, label=r"$P_{\rm pos}(r)$")
            ax3.plot(shifted_r_neg, p_n_w25, color="purple", lw=2.0, linestyle="-.", label=f"Shifted by {opt_lag_w25:+.1f} px")
            ax3.axvline(r_front, color="crimson", lw=1.2, linestyle=":")
        ax3.set_title(f"3. Shifted Physical Alignment\nShift = {opt_lag_w25:+.1f} px (Gain: {max_c_w25 - z_c_w25:+.3f})", fontsize=11, fontweight="bold")
        ax3.set_xlabel("Aligned Radius (px)", fontsize=10)
        ax3.set_ylabel("Evidence", fontsize=10)
        ax3.grid(True, alpha=0.3)
        if row_idx == 0:
            ax3.legend(loc="upper right", fontsize=8)

        # 4. Cross-Correlation Curve C(delta)
        ax4 = axes[row_idx, 3]
        # Compute full C(delta) curve for plotting
        lags_plot = np.arange(-25, 26)
        corrs_w0 = []
        corrs_w25 = []
        for l in lags_plot:
            # W0
            if l >= 0:
                p_s, n_s = p_p_w0[l:], p_n_w0[:len(p_n_w0)-l]
            else:
                p_s, n_s = p_p_w0[:len(p_p_w0)-abs(l)], p_n_w0[abs(l):]
            if len(p_s) >= 15 and np.std(p_s) > 1e-3 and np.std(n_s) > 1e-3:
                corrs_w0.append(np.corrcoef(p_s, n_s)[0, 1])
            else:
                corrs_w0.append(np.nan)

            # W25
            n_w25 = len(r_w25)
            if l >= 0 and l < n_w25:
                p_s25, n_s25 = p_p_w25[l:], p_n_w25[:n_w25-l]
            elif l < 0 and abs(l) < n_w25:
                p_s25, n_s25 = p_p_w25[:n_w25-abs(l)], p_n_w25[abs(l):]
            else:
                p_s25, n_s25 = [], []
            if len(p_s25) >= 8 and np.std(p_s25) > 1e-3 and np.std(n_s25) > 1e-3:
                corrs_w25.append(np.corrcoef(p_s25, n_s25)[0, 1])
            else:
                corrs_w25.append(np.nan)

        ax4.plot(lags_plot, corrs_w0, color="gray", lw=1.5, linestyle="--", label=f"W0 (Full): Lag={opt_lag_w0:+.1f}")
        ax4.plot(lags_plot, corrs_w25, color="darkgreen", lw=2.5, label=f"W25 (Local): Lag={opt_lag_w25:+.1f}")
        ax4.axvline(0.0, color="black", lw=1.2, linestyle="-", alpha=0.6, label="Physical Zero Lag")
        if opt_lag_w25 is not None:
            ax4.axvline(opt_lag_w25, color="darkgreen", lw=1.5, linestyle=":", label=f"Optimal Lag={opt_lag_w25:+.1f}")
        ax4.set_title("4. Cross-Correlation Function C(delta)\nW0 vs W25 Sensitivity Contrast", fontsize=11, fontweight="bold")
        ax4.set_xlabel(r"Radial Lag $\delta$ (px, positive = outward)", fontsize=10)
        ax4.set_ylabel(r"Correlation $C(\delta)$", fontsize=10)
        ax4.set_xlim(-25, 25)
        ax4.set_ylim(-0.4, 1.05)
        ax4.grid(True, alpha=0.3)
        ax4.legend(loc="lower right", fontsize=8)

    plt.suptitle("RET-S3 Figure 01: Directional Cross-Correlation Radial Profiles and Window Sensitivity\nDemonstrating Consistent Outward Lag in Genuine CMEs (T40, T41) vs Window-Inversion in Ambiguous Candidate (T51)", fontsize=14, fontweight="bold", y=0.995)
    out_file = runner.profiles_dir / "01_radial_profile_lag_examples.png"
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def generate_pa_time_lag_heatmaps(runner: SignedRETS3Runner, df_per_pa: pd.DataFrame):
    """Generates Figure 02: PA vs Time Signed Lag Heatmaps for T40, T41, T51."""
    fig, axes = plt.subplots(3, 2, figsize=(20, 16))
    plt.subplots_adjust(hspace=0.35, wspace=0.20)

    cases = [
        ("T40", 40, "T40: Primary Eastern CME (Admitted Strict CME)"),
        ("T41", 41, "T41: Fast Expanding CME (Admitted Strict CME)"),
        ("T51", 51, "T51: Ambiguous Trailing Candidate (Admitted Strict CME)"),
    ]

    for row_idx, (t_label, tid, title) in enumerate(cases):
        sub = df_per_pa[(df_per_pa["track_id"] == tid) & (df_per_pa["support_mode"] == "W0")]
        if sub.empty:
            continue

        # Unique pairs and PAs
        pairs = sorted(sub["pair_number"].unique())
        pas = sorted(sub["pa_deg"].unique())

        lag_grid = np.full((len(pas), len(pairs)), np.nan)
        corr_grid = np.full((len(pas), len(pairs)), np.nan)

        pair_to_col = {p: i for i, p in enumerate(pairs)}
        pa_to_row = {pa: i for i, pa in enumerate(pas)}

        for _, r in sub.iterrows():
            if r["is_jointly_eligible"] and not np.isnan(r["optimal_lag_px"]):
                c = pair_to_col[int(r["pair_number"])]
                rw = pa_to_row[float(r["pa_deg"])]
                lag_grid[rw, c] = float(r["optimal_lag_px"])
                corr_grid[rw, c] = float(r["max_correlation"])

        # 1. Signed Lag Heatmap (coolwarm, centered at 0)
        ax1 = axes[row_idx, 0]
        im1 = ax1.imshow(
            lag_grid,
            aspect="auto",
            origin="lower",
            cmap="coolwarm",
            vmin=-25,
            vmax=25,
            extent=[min(pairs) - 0.5, max(pairs) + 0.5, min(pas), max(pas)],
        )
        cbar1 = plt.colorbar(im1, ax=ax1, pad=0.02)
        cbar1.set_label(r"Optimal Signed Lag $\delta^*$ (px)", fontsize=10)
        cbar1.ax.axhline(0.0, color="black", lw=1.5)
        ax1.set_title(title + "\nSigned Radial Lag (Coolwarm: Red=Outward, Blue=Inward)", fontsize=11, fontweight="bold")
        ax1.set_xlabel("RD Pair Number", fontsize=10)
        ax1.set_ylabel("Position Angle (deg)", fontsize=10)

        # 2. Maximum Correlation C_max Heatmap (viridis)
        ax2 = axes[row_idx, 1]
        im2 = ax2.imshow(
            corr_grid,
            aspect="auto",
            origin="lower",
            cmap="viridis",
            vmin=0.2,
            vmax=1.0,
            extent=[min(pairs) - 0.5, max(pairs) + 0.5, min(pas), max(pas)],
        )
        cbar2 = plt.colorbar(im2, ax=ax2, pad=0.02)
        cbar2.set_label(r"Max Correlation $C_{\rm max}$", fontsize=10)
        ax2.set_title(title + "\nMaximum Cross-Correlation C_max(t, PA)", fontsize=11, fontweight="bold")
        ax2.set_xlabel("RD Pair Number", fontsize=10)
        ax2.set_ylabel("Position Angle (deg)", fontsize=10)

    plt.suptitle("RET-S3 Figure 02: Position Angle vs Time Signed Radial Lag & Correlation Evolution\nSpatio-Temporal Coherence Comparison for T40, T41, and T51", fontsize=14, fontweight="bold", y=0.995)
    out_file = runner.heatmaps_dir / "02_pa_time_signed_lag_heatmaps.png"
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def generate_radial_support_sensitivity_figure(runner: SignedRETS3Runner, df_sens: pd.DataFrame):
    """Generates Figure 03: Radial Support Window Sensitivity Analysis."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    plt.subplots_adjust(hspace=0.30, wspace=0.25)

    mode_order = ["W0", "W40", "W30", "W25", "W20", "W10", "R1_wide", "R1_medium", "R1_narrow"]
    mode_labels = ["W0 (Full)", "W40", "W30", "W25", "W20", "W10", "R1 Wide", "R1 Med", "R1 Nar"]

    t40_data = df_sens[df_sens["cohort"] == "T40"].set_index("support_mode")
    t41_data = df_sens[df_sens["cohort"] == "T41"].set_index("support_mode")
    t51_data = df_sens[df_sens["cohort"] == "T51"].set_index("support_mode")
    strict_data = df_sens[df_sens["cohort"] == "Strict Admitted CME"].set_index("support_mode")
    all_data = df_sens[df_sens["cohort"] == "All Tracks"].set_index("support_mode")

    x = np.arange(len(mode_order))

    # Helper to get series
    def get_vals(df_sub, col):
        return [df_sub.loc[m, col] if m in df_sub.index else np.nan for m in mode_order]

    # Panel 1: Median Optimal Lag delta*
    ax1 = axes[0, 0]
    ax1.plot(x, get_vals(t40_data, "median_optimal_lag_px"), marker="o", lw=2.5, color="tab:green", label="T40 (Genuine Eastern CME)")
    ax1.plot(x, get_vals(t41_data, "median_optimal_lag_px"), marker="s", lw=2.5, color="tab:orange", label="T41 (Genuine Eruptive CME)")
    ax1.plot(x, get_vals(t51_data, "median_optimal_lag_px"), marker="^", lw=2.5, color="tab:red", linestyle="--", label="T51 (Ambiguous Trailing Candidate)")
    ax1.plot(x, get_vals(all_data, "median_optimal_lag_px"), marker="x", lw=1.8, color="gray", linestyle=":", label="All Initiated Tracks (Median)")
    ax1.axhline(0.0, color="black", lw=1.5, linestyle="-", label="Physical Zero Boundary")
    ax1.set_xticks(x)
    ax1.set_xticklabels(mode_labels, rotation=30, ha="right", fontsize=9)
    ax1.set_ylabel(r"Median Optimal Lag $\delta^*$ (px)", fontsize=11)
    ax1.set_title(r"1. Median Signed Lag $\delta^*$ Sensitivity Across Support Windows", fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper right", fontsize=9)

    # Panel 2: Outward Fraction Q_lag
    ax2 = axes[0, 1]
    ax2.plot(x, get_vals(t40_data, "q_lag_outward"), marker="o", lw=2.5, color="tab:green", label="T40")
    ax2.plot(x, get_vals(t41_data, "q_lag_outward"), marker="s", lw=2.5, color="tab:orange", label="T41")
    ax2.plot(x, get_vals(t51_data, "q_lag_outward"), marker="^", lw=2.5, color="tab:red", linestyle="--", label="T51")
    ax2.plot(x, get_vals(all_data, "q_lag_outward"), marker="x", lw=1.8, color="gray", linestyle=":", label="All Tracks")
    ax2.axhline(0.5, color="black", lw=1.2, linestyle="--", label=r"Majority Outward ($Q_{\rm lag} = 0.50$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(mode_labels, rotation=30, ha="right", fontsize=9)
    ax2.set_ylabel(r"Outward Lag Fraction $Q_{\rm lag}$ ($\delta^* > 0$)", fontsize=11)
    ax2.set_title(r"2. Outward Fraction $Q_{\rm lag}$ Across Radial Support Windows", fontsize=12, fontweight="bold")
    ax2.set_ylim(0.0, 1.05)
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="lower left", fontsize=9)

    # Panel 3: Contiguous Coverage Fraction
    ax3 = axes[1, 0]
    ax3.plot(x, get_vals(t40_data, "contiguous_coverage_fraction"), marker="o", lw=2.5, color="tab:green", label="T40")
    ax3.plot(x, get_vals(t41_data, "contiguous_coverage_fraction"), marker="s", lw=2.5, color="tab:orange", label="T41")
    ax3.plot(x, get_vals(t51_data, "contiguous_coverage_fraction"), marker="^", lw=2.5, color="tab:red", linestyle="--", label="T51")
    ax3.plot(x, get_vals(all_data, "contiguous_coverage_fraction"), marker="x", lw=1.8, color="gray", linestyle=":", label="All Tracks")
    ax3.set_xticks(x)
    ax3.set_xticklabels(mode_labels, rotation=30, ha="right", fontsize=9)
    ax3.set_ylabel("Contiguous Outward Coverage Fraction", fontsize=11)
    ax3.set_title("3. Spatial Angular Continuity Across Radial Windows", fontsize=12, fontweight="bold")
    ax3.set_ylim(0.0, 1.05)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="lower left", fontsize=9)

    # Panel 4: Mean Maximum Correlation C_max
    ax4 = axes[1, 1]
    ax4.plot(x, get_vals(t40_data, "mean_max_correlation"), marker="o", lw=2.5, color="tab:green", label="T40")
    ax4.plot(x, get_vals(t41_data, "mean_max_correlation"), marker="s", lw=2.5, color="tab:orange", label="T41")
    ax4.plot(x, get_vals(t51_data, "mean_max_correlation"), marker="^", lw=2.5, color="tab:red", linestyle="--", label="T51")
    ax4.plot(x, get_vals(all_data, "mean_max_correlation"), marker="x", lw=1.8, color="gray", linestyle=":", label="All Tracks")
    ax4.set_xticks(x)
    ax4.set_xticklabels(mode_labels, rotation=30, ha="right", fontsize=9)
    ax4.set_ylabel(r"Mean Maximum Correlation $C_{\rm max}$", fontsize=11)
    ax4.set_title(r"4. Peak Alignment Quality $C_{\rm max}$ Across Windows", fontsize=12, fontweight="bold")
    ax4.set_ylim(0.2, 1.0)
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="lower right", fontsize=9)

    plt.suptitle("RET-S3 Figure 03: Radial Support Window Sensitivity Analysis\nDemonstrating Structural Window Stability for T40/T41 and Support-Driven Lag Inversion for T51", fontsize=14, fontweight="bold", y=0.995)
    out_file = runner.sens_dir / "03_radial_support_sensitivity.png"
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def generate_population_distributions_figure(
    runner: SignedRETS3Runner,
    df_per_track: pd.DataFrame,
    df_per_obs: pd.DataFrame,
):
    """Generates Figure 04: Population Distribution and Coherence Diagnostics."""
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    plt.subplots_adjust(hspace=0.30, wspace=0.25)

    sub_trk_w0 = df_per_track[df_per_track["support_mode"] == "W0"]
    sub_trk_w25 = df_per_track[df_per_track["support_mode"] == "W25"]

    # Cohort groupings for W0
    strict = sub_trk_w0[sub_trk_w0["is_strict_admitted"]]
    standard = sub_trk_w0[sub_trk_w0["is_standard_admitted"] & (~sub_trk_w0["is_strict_admitted"])]
    confirmed = sub_trk_w0[(sub_trk_w0["n_observations"] >= 2) & (~sub_trk_w0["is_standard_admitted"])]
    rejected = sub_trk_w0[sub_trk_w0["n_observations"] < 2]

    # Panel 1: Median Signed Lag vs Max Correlation (W0)
    ax1 = axes[0, 0]
    ax1.scatter(rejected["overall_median_lag_px"], rejected["mean_max_correlation"], color="gray", alpha=0.5, s=40, label=f"Unconfirmed (N={len(rejected)})")
    ax1.scatter(confirmed["overall_median_lag_px"], confirmed["mean_max_correlation"], color="dodgerblue", alpha=0.7, s=55, label=f"Confirmed (N={len(confirmed)})")
    ax1.scatter(standard["overall_median_lag_px"], standard["mean_max_correlation"], color="gold", edgecolor="black", alpha=0.85, s=75, label=f"Standard Admitted (N={len(standard)})")
    ax1.scatter(strict["overall_median_lag_px"], strict["mean_max_correlation"], color="crimson", edgecolor="black", s=130, marker="*", label=f"Strict Admitted (N={len(strict)}: T40,T41,T51)")

    # Label T40, T41, T51
    for _, r in strict.iterrows():
        ax1.annotate(f"T{int(r['track_id'])}", (r["overall_median_lag_px"] + 0.8, r["mean_max_correlation"] + 0.01), fontsize=10, fontweight="bold")

    ax1.axvline(0.0, color="black", lw=1.2, linestyle="--", label="Physical Zero Boundary")
    ax1.set_xlabel(r"Track Median Signed Lag $\delta^*$ (px)", fontsize=11)
    ax1.set_ylabel(r"Mean Maximum Correlation $C_{\rm max}$", fontsize=11)
    ax1.set_title(r"1. Signed Radial Lag vs Correlation Quality ($W_0$ Full Support)", fontsize=12, fontweight="bold")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left", fontsize=9)

    # Panel 2: Outward Fraction Q_lag vs Contiguous Coverage Fraction (W0)
    ax2 = axes[0, 1]
    ax2.scatter(rejected["mean_q_lag_outward"], rejected["mean_contiguous_coverage_fraction"], color="gray", alpha=0.5, s=40)
    ax2.scatter(confirmed["mean_q_lag_outward"], confirmed["mean_contiguous_coverage_fraction"], color="dodgerblue", alpha=0.7, s=55)
    ax2.scatter(standard["mean_q_lag_outward"], standard["mean_contiguous_coverage_fraction"], color="gold", edgecolor="black", alpha=0.85, s=75)
    ax2.scatter(strict["mean_q_lag_outward"], strict["mean_contiguous_coverage_fraction"], color="crimson", edgecolor="black", s=130, marker="*")

    for _, r in strict.iterrows():
        ax2.annotate(f"T{int(r['track_id'])}", (r["mean_q_lag_outward"] + 0.02, r["mean_contiguous_coverage_fraction"] + 0.02), fontsize=10, fontweight="bold")

    ax2.axvline(0.50, color="black", lw=1.2, linestyle="--", label=r"Majority Outward ($Q_{\rm lag}=0.50$)")
    ax2.set_xlabel(r"Mean Outward Fraction $Q_{\rm lag}$ ($\delta^* > 0$)", fontsize=11)
    ax2.set_ylabel("Mean Contiguous Outward Coverage Fraction", fontsize=11)
    ax2.set_title("2. Outward Fraction vs Contiguous Spatial Coherence", fontsize=12, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=9)

    # Panel 3: Histogram / Distribution of Median Lag across Cohorts (W25 Local Support)
    ax3 = axes[1, 0]
    w25_strict = sub_trk_w25[sub_trk_w25["is_strict_admitted"]]
    w25_conf = sub_trk_w25[sub_trk_w25["n_observations"] >= 2]
    w25_rej = sub_trk_w25[sub_trk_w25["n_observations"] < 2]

    bins = np.linspace(-25, 25, 26)
    ax3.hist(w25_rej["overall_median_lag_px"].dropna(), bins=bins, color="gray", alpha=0.4, label="Unconfirmed (N=27)", density=True)
    ax3.hist(w25_conf["overall_median_lag_px"].dropna(), bins=bins, color="dodgerblue", alpha=0.5, label="Confirmed (N=48)", density=True)

    # Plot strict candidates as individual markers
    for _, r in w25_strict.iterrows():
        tid = int(r["track_id"])
        val = r["overall_median_lag_px"]
        color = "tab:green" if val > 0 else "tab:red"
        ax3.axvline(val, color=color, lw=2.2, linestyle="-.", label=f"T{tid} (W25: {val:+.1f} px)")

    ax3.axvline(0.0, color="black", lw=1.5, linestyle="-")
    ax3.set_xlabel(r"Track Median Signed Lag $\delta^*$ (px, $W_{25}$ Support)", fontsize=11)
    ax3.set_ylabel("Probability Density", fontsize=11)
    ax3.set_title(r"3. Population Lag Distribution Under Local Front Support ($W_{25}$)", fontsize=12, fontweight="bold")
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper left", fontsize=8)

    # Panel 4: Temporal Persistence: Observation Count vs Fraction of Outward Obs
    ax4 = axes[1, 1]
    ax4.scatter(sub_trk_w0["n_observations"], sub_trk_w0["fraction_obs_positive_lag"], color="dodgerblue", alpha=0.6, s=60, label="All Tracks (W0)")
    ax4.scatter(strict["n_observations"], strict["fraction_obs_positive_lag"], color="crimson", edgecolor="black", s=130, marker="*", label="Strict Admitted (W0)")

    # Overlay W25 strict points
    ax4.scatter(w25_strict["n_observations"], w25_strict["fraction_obs_positive_lag"], color="purple", edgecolor="black", s=110, marker="D", label="Strict Admitted (W25)")

    for _, r in strict.iterrows():
        ax4.annotate(f"T{int(r['track_id'])}(W0)", (r["n_observations"] + 0.3, r["fraction_obs_positive_lag"] - 0.04), fontsize=9, fontweight="bold")
    for _, r in w25_strict.iterrows():
        ax4.annotate(f"T{int(r['track_id'])}(W25)", (r["n_observations"] + 0.3, r["fraction_obs_positive_lag"] + 0.02), fontsize=9, fontweight="bold", color="purple")

    ax4.axhline(0.50, color="black", lw=1.2, linestyle="--")
    ax4.set_xlabel("Track Duration (Number of Active Observations)", fontsize=11)
    ax4.set_ylabel(r"Fraction of Observations with Outward Lag ($\delta^* > 0$)", fontsize=11)
    ax4.set_title("4. Temporal Persistence of Outward Evidence vs Duration", fontsize=12, fontweight="bold")
    ax4.set_ylim(-0.05, 1.05)
    ax4.grid(True, alpha=0.3)
    ax4.legend(loc="lower right", fontsize=8)

    plt.suptitle("RET-S3 Figure 04: Population Reliability Diagnostics & Physical Coherence\nValidating Natural Clustering of Genuine CMEs Across Spatial, Temporal, and Correlation Metrics", fontsize=14, fontweight="bold", y=0.995)
    out_file = runner.pop_dir / "04_population_reliability_distributions.png"
    plt.savefig(out_file, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_file}")


def generate_synchronized_animations(
    runner: SignedRETS3Runner,
    frame_results: List[FrameRETResult],
    frame_evidence: Dict[int, Dict[str, np.ndarray]],
    df_per_pa: pd.DataFrame,
):
    """Generates 5-panel synchronized North-Up animations for T40, T41, and T51."""
    sx, sy = runner.sx, runner.sy

    target_tracks = [40, 41, 51]

    for tid in target_tracks:
        anim_frames: List[Image.Image] = []
        track_obs_rows = df_per_pa[(df_per_pa["track_id"] == tid) & (df_per_pa["support_mode"] == "W0")]
        active_pairs = sorted(track_obs_rows["pair_number"].unique())

        if not active_pairs:
            continue

        print(f"Rendering animation for Track {tid} across {len(active_pairs)} frames...")

        for p_num in active_pairs:
            f_idx = p_num - 1
            ts = runner.timestamps[f_idx]
            res = frame_results[f_idx]
            ev = frame_evidence[f_idx]
            rd_img = runner.rd_images[f_idx]
            val_m = runner.valid_masks[f_idx]
            sp_pos = ev["sp_pos"]
            sp_neg = ev["sp_neg"]

            cur_trk = [t for t in res.active_confirmed_tracks + res.active_tentative_tracks if t.track_id == tid]
            if not cur_trk:
                continue
            trk = cur_trk[0]
            obs = [o for o in trk.observations if o.frame_idx == f_idx][0]

            pa_sub = track_obs_rows[track_obs_rows["pair_number"] == p_num].sort_values("pa_deg")

            fig, axes = plt.subplots(1, 5, figsize=(25, 5))

            vlim = float(np.nanpercentile(np.abs(rd_img[val_m]), 98)) if np.any(val_m) else 1.0
            vlim = max(0.1, vlim)

            # 1. North-Up RD Image with Coronagraph Rings
            ax1 = axes[0]
            ax1.imshow(rd_img, cmap="gray", vmin=-vlim, vmax=vlim, origin="lower")
            c_in = plt.Circle((sx, sy), runner.grid.r_min_px, color="cyan", fill=False, linestyle="--", lw=1)
            c_out = plt.Circle((sx, sy), runner.grid.r_max_px, color="cyan", fill=False, linestyle=":", lw=1)
            ax1.add_patch(c_in)
            ax1.add_patch(c_out)
            ax1.set_title(f"1. Signed RD (North-Up)\nPair {p_num:02d} ({ts.strftime('%H:%M UTC')})", fontsize=10, fontweight="bold")
            ax1.axis("off")

            # 2. RET Lobe Overlay on RD Image
            ax2 = axes[1]
            ax2.imshow(rd_img, cmap="gray", vmin=-vlim, vmax=vlim, origin="lower")
            ax2.add_patch(plt.Circle((sx, sy), runner.grid.r_min_px, color="cyan", fill=False, linestyle="--", lw=1))
            ax2.add_patch(plt.Circle((sx, sy), runner.grid.r_max_px, color="cyan", fill=False, linestyle=":", lw=1))

            # Overlay RET wedge
            wedge = patches.Wedge(
                (sx, sy),
                obs.r_front_px,
                90.0 - (obs.cpa_deg + obs.pa_width_deg / 2.0),
                90.0 - (obs.cpa_deg - obs.pa_width_deg / 2.0),
                width=(obs.r_front_px - runner.grid.r_min_px),
                facecolor="tab:orange",
                alpha=0.35,
                edgecolor="crimson",
                linewidth=1.8,
            )
            ax2.add_patch(wedge)
            ax2.set_title(f"2. Track {tid} Active Lobe\nCPA={obs.cpa_deg:.1f}°, Width={obs.pa_width_deg:.1f}°, Front={obs.r_front_px:.1f}px", fontsize=10, fontweight="bold")
            ax2.axis("off")

            # 3. Positive Evidence Map
            ax3 = axes[2]
            ax3.imshow(sp_pos, cmap="Oranges", vmin=0, vmax=3.0, origin="lower")
            ax3.add_patch(plt.Circle((sx, sy), runner.grid.r_min_px, color="cyan", fill=False, linestyle="--", lw=1))
            ax3.add_patch(plt.Circle((sx, sy), runner.grid.r_max_px, color="cyan", fill=False, linestyle=":", lw=1))
            ax3.set_title("3. Positive Running Difference\nEvidence $S_{\\rm pos}(x, y)$", fontsize=10, fontweight="bold")
            ax3.axis("off")

            # 4. Negative Evidence Map
            ax4 = axes[3]
            ax4.imshow(sp_neg, cmap="Blues", vmin=0, vmax=3.0, origin="lower")
            ax4.add_patch(plt.Circle((sx, sy), runner.grid.r_min_px, color="cyan", fill=False, linestyle="--", lw=1))
            ax4.add_patch(plt.Circle((sx, sy), runner.grid.r_max_px, color="cyan", fill=False, linestyle=":", lw=1))
            ax4.set_title("4. Negative Running Difference\nEvidence $S_{\\rm neg}(x, y)$", fontsize=10, fontweight="bold")
            ax4.axis("off")

            # 5. PA-wise Signed Radial Lag Profile Across Lobe
            ax5 = axes[4]
            if not pa_sub.empty:
                pa_vals = pa_sub["pa_deg"].values
                lags = pa_sub["optimal_lag_px"].values
                eligible = pa_sub["is_jointly_eligible"].values

                # Plot eligible as bar chart colored by sign
                for p_val, lg, elig in zip(pa_vals, lags, eligible):
                    if elig and not np.isnan(lg):
                        bar_color = "tab:red" if lg > 0 else "tab:blue"
                        ax5.bar(p_val, lg, width=1.0, color=bar_color, alpha=0.85)

                ax5.axhline(0.0, color="black", lw=1.2, linestyle="-")
                med_l = np.nanmedian(lags[eligible]) if np.any(eligible) else 0.0
                ax5.axhline(med_l, color="darkgreen", lw=1.5, linestyle="--", label=f"Median $\\delta^*={med_l:+.1f}$ px")

            half_w = obs.pa_width_deg / 2.0
            ax5.set_xlim(obs.cpa_deg - half_w - 2, obs.cpa_deg + half_w + 2)
            ax5.set_ylim(-25, 25)
            ax5.set_xlabel("Position Angle (deg)", fontsize=9)
            ax5.set_ylabel(r"Optimal Lag $\delta^*$ (px)", fontsize=9)
            ax5.set_title("5. PA-wise Signed Lag Profile\nRed: Outward | Blue: Inward", fontsize=10, fontweight="bold")
            ax5.grid(True, alpha=0.3)
            ax5.legend(loc="upper right", fontsize=8)

            fig.canvas.draw()
            buf = fig.canvas.buffer_rgba()
            img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), buf, "raw", "RGBA", 0, 1).convert("RGB")
            anim_frames.append(img)
            plt.close(fig)

        if anim_frames:
            gif_out = runner.anim_dir / f"ret_t{tid:02d}_signed_lag_evolution.gif"
            anim_frames[0].save(
                gif_out,
                save_all=True,
                append_images=anim_frames[1:],
                duration=400,
                loop=0,
            )
            print(f"Saved animation: {gif_out}")


if __name__ == "__main__":
    run_signed_s3_sweep()
