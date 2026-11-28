r"""Signed RET-S4 Experiment: Directional Dominance and Motion–Lag Agreement Sweep.

Executes:
1. Resolves all S3 reporting inconsistencies (T40 visualization, T51 bimodal inversion, pair conventions).
2. Computes Directional Dominance metrics (C_out, C_in, C_zero, D, D_zero, D_competitive) across 10 support windows.
3. Computes Motion–Lag Agreement metrics (delta_t_RD, expected shifts, observed signed lags, residuals, agreement flags).
4. Compares causal online velocities (smoothed, instant) vs non-causal offline velocities (central difference).
5. Comprehensive evaluations across primary cases (T40, T41, T51, T45, T49) and all 75 tracks.
6. Generates 8 publication-quality diagnostic figures and 3 synchronized animations.
7. Exports all structured CSV datasets and provenance manifest.json.
"""

from __future__ import annotations

import json
import math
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
    extract_s3_radial_profiles,
)
from experiments.ret_tracking.signed_evidence_s4_engine import (
    PADirectionalDominance,
    S4ObservationMetrics,
    S4TrackMetrics,
    compute_directional_dominance_pa,
    compute_s4_observation_metrics,
    compute_s4_track_metrics,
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


class SignedRETS4Runner:
    def __init__(self, root_dir: Path):
        self.root_dir = root_dir
        self.data_dir = root_dir / "runs/dual_archive_20101212/preprocessed"
        self.out_base = root_dir / "experiments/ret_tracking/results/signed_evidence_s4_directional_motion"

        self.diag_dir = self.out_base / "diagnostics"
        self.anim_dir = self.out_base / "animations"

        for d in [self.out_base, self.diag_dir, self.anim_dir]:
            d.mkdir(parents=True, exist_ok=True)

        # 1. Manifest
        self.manifest = pd.read_csv(self.data_dir / "01_rd_manifest.csv")
        self.n_frames = len(self.manifest)
        self.rd_images = np.load(self.data_dir / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        self.valid_masks = np.load(self.data_dir / "north_up_pair_valid_masks.npy", mmap_mode="r")

        # 2. Geometry from WCS
        hdr_str = (self.data_dir / "target_wcs_header.txt").read_text(encoding="utf-8")
        self.wcs = WCS(fits.Header.fromstring(hdr_str, sep="\n"))
        sx, sy = self.wcs.world_to_pixel_values(0.0, 0.0)
        self.sx = float(sx)
        self.sy = float(sy)
        self.grid = PolarGridGeometry(sx=self.sx, sy=self.sy)
        self.timestamps = [parse_timestamp(t) for t in self.manifest["end_time"]]

        # Precompute dt_rd in hours from manifest
        self.dt_rd_hours = np.array([float(r["delta_t_min"]) / 60.0 for _, r in self.manifest.iterrows()])

        # 3. Cohort metadata
        cohort_csv = root_dir / "experiments/ret_tracking/results/ret_physical_qualification_diagnostics/all_family_metrics.csv"
        if cohort_csv.exists():
            self.family_meta_df = pd.read_csv(cohort_csv).set_index("track_id")
        else:
            self.family_meta_df = None

        # 4. Standardized smoothed z-scores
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

            res = tracker.step(idx, ts, self.z_maps[idx], self.valid_masks[idx])
            frame_results.append(res)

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


def run_signed_s4_sweep():
    t_start = time.time()
    root_dir = Path("/home/aababc/stereo_cor2_ret")
    runner = SignedRETS4Runner(root_dir)

    frame_results, tracker, frame_evidence = runner.run_tracking_and_evidence()
    tracks_list = tracker.get_all_tracks()
    print(f"Total initiated tracks: {len(tracks_list)}")

    # Map track metadata and precalculate velocities
    track_meta: Dict[int, Dict[str, Any]] = {}
    track_obs_hist: Dict[int, List[RETTrackObservation]] = {}

    for trk in tracks_list:
        tid = trk.track_id
        track_obs_hist[tid] = sorted(trk.observations, key=lambda o: o.frame_idx)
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

    # Precalculate instant and central difference velocities for every observation of every track
    obs_velocity_map: Dict[Tuple[int, int], Dict[str, Optional[float]]] = {}
    for tid, o_list in track_obs_hist.items():
        n_o = len(o_list)
        for i, o in enumerate(o_list):
            f_idx = o.frame_idx

            # 1. Smoothed velocity (online causal from tracker)
            v_smooth = float(o.v_r_smoothed)

            # 2. Instantaneous velocity: (rf_curr - rf_prev) / dt_track (causal)
            v_inst = None
            if i > 0:
                rf_prev = o_list[i - 1].r_front_px
                dt_tr_hr = max(0.01, (o.timestamp - o_list[i - 1].timestamp).total_seconds() / 3600.0)
                v_inst = float((o.r_front_px - rf_prev) / dt_tr_hr)

            # 3. Central difference velocity: (rf_next - rf_prev) / (t_next - t_prev) (non-causal offline smoother)
            v_cent = None
            if n_o >= 3:
                if 0 < i < n_o - 1:
                    rf_next = o_list[i + 1].r_front_px
                    rf_prev = o_list[i - 1].r_front_px
                    dt_span_hr = max(0.01, (o_list[i + 1].timestamp - o_list[i - 1].timestamp).total_seconds() / 3600.0)
                    v_cent = float((rf_next - rf_prev) / dt_span_hr)
                elif i == 0:
                    rf_next = o_list[i + 1].r_front_px
                    dt_span_hr = max(0.01, (o_list[i + 1].timestamp - o.timestamp).total_seconds() / 3600.0)
                    v_cent = float((rf_next - o.r_front_px) / dt_span_hr)
                else:  # i == n_o - 1
                    rf_prev = o_list[i - 1].r_front_px
                    dt_span_hr = max(0.01, (o.timestamp - o_list[i - 1].timestamp).total_seconds() / 3600.0)
                    v_cent = float((o.r_front_px - rf_prev) / dt_span_hr)
            elif n_o == 2:
                rf_other = o_list[1].r_front_px if i == 0 else o_list[0].r_front_px
                dt_span_hr = max(0.01, abs((o_list[1].timestamp - o_list[0].timestamp).total_seconds() / 3600.0))
                v_cent = float((o_list[1].r_front_px - o_list[0].r_front_px) / dt_span_hr)

            obs_velocity_map[(tid, f_idx)] = {
                "v_smoothed": v_smooth,
                "v_instant": v_inst,
                "v_central": v_cent,
            }

    # Containers for data tables
    per_pa_rows: List[Dict[str, Any]] = []
    per_obs_by_mode: Dict[str, List[S4ObservationMetrics]] = {m: [] for m in SUPPORT_MODES}
    per_obs_records: List[Dict[str, Any]] = []
    motion_lag_records: List[Dict[str, Any]] = []
    per_track_records: List[Dict[str, Any]] = []

    print(f"Evaluating {len(SUPPORT_MODES)} radial support modes across 63 frames...")
    for idx in range(runner.n_frames):
        pair_num = idx + 1
        ts = runner.timestamps[idx]
        res = frame_results[idx]
        ev = frame_evidence[idx]
        polar_pos = ev["polar_pos"]
        polar_neg = ev["polar_neg"]
        polar_val = ev["polar_val"]
        dt_rd_hr = runner.dt_rd_hours[idx]

        all_active_tracks = res.active_confirmed_tracks + res.active_tentative_tracks

        for trk in all_active_tracks:
            cur_obs_list = [o for o in trk.observations if o.frame_idx == idx]
            if not cur_obs_list:
                continue
            obs = cur_obs_list[0]

            prev_obs = [o for o in trk.observations if o.frame_idx < idx]
            r_prev_front = prev_obs[-1].r_front_px if prev_obs else None

            vel_dict = obs_velocity_map.get((trk.track_id, idx), {"v_smoothed": 0.0, "v_instant": None, "v_central": None})

            for smode in SUPPORT_MODES:
                obs_metric = compute_s4_observation_metrics(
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
                    dt_rd_hours=dt_rd_hr,
                    v_smoothed_px_hr=vel_dict["v_smoothed"],
                    v_instant_px_hr=vel_dict["v_instant"],
                    v_central_px_hr=vel_dict["v_central"],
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
                    "support_mode": smode,
                    "r_window_min": round(obs_metric.r_window_min, 2),
                    "r_window_max": round(obs_metric.r_window_max, 2),
                    "n_window_bins": obs_metric.n_window_bins,
                    "cpa_deg": round(obs.cpa_deg, 2),
                    "r_front_px": round(obs.r_front_px, 2),
                    "pa_width_deg": round(obs.pa_width_deg, 2),
                    "n_lobe_bins": obs_metric.n_lobe_bins,
                    "n_jointly_eligible_bins": obs_metric.n_jointly_eligible_bins,
                    "joint_eligibility_fraction": round(obs_metric.joint_eligibility_fraction, 4),
                    "median_optimal_lag_px": round(obs_metric.median_optimal_lag_px, 2) if obs_metric.median_optimal_lag_px is not None else np.nan,
                    "q_lag_outward": round(obs_metric.q_lag_outward, 4) if obs_metric.q_lag_outward is not None else np.nan,
                    "mean_d_contrast": round(obs_metric.mean_d_contrast, 4) if obs_metric.mean_d_contrast is not None else np.nan,
                    "median_d_contrast": round(obs_metric.median_d_contrast, 4) if obs_metric.median_d_contrast is not None else np.nan,
                    "mean_d_zero": round(obs_metric.mean_d_zero, 4) if obs_metric.mean_d_zero is not None else np.nan,
                    "median_d_zero": round(obs_metric.median_d_zero, 4) if obs_metric.median_d_zero is not None else np.nan,
                    "mean_d_competitive": round(obs_metric.mean_d_competitive, 4) if obs_metric.mean_d_competitive is not None else np.nan,
                    "median_d_competitive": round(obs_metric.median_d_competitive, 4) if obs_metric.median_d_competitive is not None else np.nan,
                    "q_d_positive": round(obs_metric.q_d_positive, 4) if obs_metric.q_d_positive is not None else np.nan,
                    "q_d_competitive_positive": round(obs_metric.q_d_competitive_positive, 4) if obs_metric.q_d_competitive_positive is not None else np.nan,
                    "longest_contiguous_d_comp_deg": round(obs_metric.longest_contiguous_d_comp_deg, 2),
                    "contiguous_d_comp_coverage_fraction": round(obs_metric.contiguous_d_comp_coverage_fraction, 4),
                    "dt_rd_hours": round(obs_metric.dt_rd_hours, 4),
                    "v_smoothed_px_hr": round(obs_metric.v_smoothed_px_hr, 2),
                    "v_instant_px_hr": round(obs_metric.v_instant_px_hr, 2) if obs_metric.v_instant_px_hr is not None else np.nan,
                    "v_central_px_hr": round(obs_metric.v_central_px_hr, 2) if obs_metric.v_central_px_hr is not None else np.nan,
                    "exp_shift_smoothed_px": round(obs_metric.exp_shift_smoothed_px, 2),
                    "exp_shift_instant_px": round(obs_metric.exp_shift_instant_px, 2) if obs_metric.exp_shift_instant_px is not None else np.nan,
                    "exp_shift_central_px": round(obs_metric.exp_shift_central_px, 2) if obs_metric.exp_shift_central_px is not None else np.nan,
                    "res_signed_smoothed_px": round(obs_metric.res_signed_smoothed_px, 2) if obs_metric.res_signed_smoothed_px is not None else np.nan,
                    "res_abs_smoothed_px": round(obs_metric.res_abs_smoothed_px, 2) if obs_metric.res_abs_smoothed_px is not None else np.nan,
                    "res_signed_instant_px": round(obs_metric.res_signed_instant_px, 2) if obs_metric.res_signed_instant_px is not None else np.nan,
                    "res_abs_instant_px": round(obs_metric.res_abs_instant_px, 2) if obs_metric.res_abs_instant_px is not None else np.nan,
                    "res_signed_central_px": round(obs_metric.res_signed_central_px, 2) if obs_metric.res_signed_central_px is not None else np.nan,
                    "res_abs_central_px": round(obs_metric.res_abs_central_px, 2) if obs_metric.res_abs_central_px is not None else np.nan,
                    "dir_agree_smoothed": obs_metric.dir_agree_smoothed,
                    "dir_agree_instant": obs_metric.dir_agree_instant,
                    "dir_agree_central": obs_metric.dir_agree_central,
                    "motion_agree_tol3_smoothed": obs_metric.motion_agree_tol3_smoothed,
                    "motion_agree_tol5_smoothed": obs_metric.motion_agree_tol5_smoothed,
                }
                per_obs_records.append(obs_row)

                # Dedicated motion_lag_agreement rows for W0, W25, and R1_medium
                if smode in ("W0", "W25", "R1_medium"):
                    motion_lag_records.append({
                        "frame_idx": idx,
                        "pair_number": pair_num,
                        "timestamp": ts.isoformat(),
                        "track_id": trk.track_id,
                        "support_mode": smode,
                        "cohort": track_meta[trk.track_id]["cohort"],
                        "dt_rd_hours": round(obs_metric.dt_rd_hours, 4),
                        "observed_lag_delta_star_px": round(obs_metric.median_optimal_lag_px, 2) if obs_metric.median_optimal_lag_px is not None else np.nan,
                        "exp_shift_smoothed_px": round(obs_metric.exp_shift_smoothed_px, 2),
                        "res_signed_smoothed_px": round(obs_metric.res_signed_smoothed_px, 2) if obs_metric.res_signed_smoothed_px is not None else np.nan,
                        "res_abs_smoothed_px": round(obs_metric.res_abs_smoothed_px, 2) if obs_metric.res_abs_smoothed_px is not None else np.nan,
                        "exp_shift_instant_px": round(obs_metric.exp_shift_instant_px, 2) if obs_metric.exp_shift_instant_px is not None else np.nan,
                        "res_signed_instant_px": round(obs_metric.res_signed_instant_px, 2) if obs_metric.res_signed_instant_px is not None else np.nan,
                        "res_abs_instant_px": round(obs_metric.res_abs_instant_px, 2) if obs_metric.res_abs_instant_px is not None else np.nan,
                        "exp_shift_central_px": round(obs_metric.exp_shift_central_px, 2) if obs_metric.exp_shift_central_px is not None else np.nan,
                        "res_signed_central_px": round(obs_metric.res_signed_central_px, 2) if obs_metric.res_signed_central_px is not None else np.nan,
                        "res_abs_central_px": round(obs_metric.res_abs_central_px, 2) if obs_metric.res_abs_central_px is not None else np.nan,
                        "dir_agree_smoothed": obs_metric.dir_agree_smoothed,
                        "dir_agree_instant": obs_metric.dir_agree_instant,
                        "dir_agree_central": obs_metric.dir_agree_central,
                        "motion_agree_tol3_smoothed": obs_metric.motion_agree_tol3_smoothed,
                        "motion_agree_tol5_smoothed": obs_metric.motion_agree_tol5_smoothed,
                    })

                # Store per-PA metrics for W0 (all tracks) and key windows for primary tracks
                if smode == "W0" or (trk.track_id in (40, 41, 45, 49, 51) and smode in ("W25", "R1_medium")):
                    for p in obs_metric.pa_details:
                        per_pa_rows.append({
                            "frame_idx": idx,
                            "pair_number": pair_num,
                            "timestamp": ts.isoformat(),
                            "track_id": trk.track_id,
                            "support_mode": smode,
                            "pa_deg": round(p.pa_deg, 2),
                            "is_valid_mask": p.is_valid_mask,
                            "is_jointly_eligible": p.is_jointly_eligible,
                            "ineligibility_reason": p.ineligibility_reason,
                            "c_max": round(p.c_max, 4) if p.c_max is not None else np.nan,
                            "c_out": round(p.c_out, 4) if p.c_out is not None else np.nan,
                            "c_in": round(p.c_in, 4) if p.c_in is not None else np.nan,
                            "c_zero": round(p.c_zero, 4) if p.c_zero is not None else np.nan,
                            "delta_star_px": round(p.delta_star_px, 2) if p.delta_star_px is not None else np.nan,
                            "delta_out_px": round(p.delta_out_px, 2) if p.delta_out_px is not None else np.nan,
                            "delta_in_px": round(p.delta_in_px, 2) if p.delta_in_px is not None else np.nan,
                            "n_ov_max": p.n_ov_max,
                            "n_ov_out": p.n_ov_out,
                            "n_ov_in": p.n_ov_in,
                            "n_ov_zero": p.n_ov_zero,
                            "d_contrast": round(p.d_contrast, 4) if p.d_contrast is not None else np.nan,
                            "d_zero": round(p.d_zero, 4) if p.d_zero is not None else np.nan,
                            "d_competitive": round(p.d_competitive, 4) if p.d_competitive is not None else np.nan,
                            "dominance_class": p.dominance_class,
                        })

    # Track-level aggregation
    print("Aggregating track-level temporal persistence and coherence...")
    for smode in SUPPORT_MODES:
        mode_obs = per_obs_by_mode[smode]
        obs_by_trk: Dict[int, List[S4ObservationMetrics]] = {}
        for o in mode_obs:
            obs_by_trk.setdefault(o.track_id, []).append(o)

        for tid, o_list in obs_by_trk.items():
            meta = track_meta[tid]
            trk_m = compute_s4_track_metrics(
                track_id=tid,
                obs_list=o_list,
                family_id=meta["family_id"],
                cohort=meta["cohort"],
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
                "n_observations": trk_m.n_observations,
                "first_pair": trk_m.first_pair,
                "last_pair": trk_m.last_pair,
                "duration_hours": round(trk_m.duration_hours, 2),
                "mean_d_contrast": round(trk_m.mean_d_contrast, 4) if trk_m.mean_d_contrast is not None else np.nan,
                "median_d_contrast": round(trk_m.median_d_contrast, 4) if trk_m.median_d_contrast is not None else np.nan,
                "mean_d_competitive": round(trk_m.mean_d_competitive, 4) if trk_m.mean_d_competitive is not None else np.nan,
                "median_d_competitive": round(trk_m.median_d_competitive, 4) if trk_m.median_d_competitive is not None else np.nan,
                "mean_q_d_positive": round(trk_m.mean_q_d_positive, 4) if trk_m.mean_q_d_positive is not None else np.nan,
                "mean_q_d_comp_positive": round(trk_m.mean_q_d_comp_positive, 4) if trk_m.mean_q_d_comp_positive is not None else np.nan,
                "fraction_obs_d_comp_positive": round(trk_m.fraction_obs_d_comp_positive, 4) if trk_m.fraction_obs_d_comp_positive is not None else np.nan,
                "pooled_pa_mean_d_contrast": round(trk_m.pooled_pa_mean_d_contrast, 4) if trk_m.pooled_pa_mean_d_contrast is not None else np.nan,
                "pooled_pa_median_d_contrast": round(trk_m.pooled_pa_median_d_contrast, 4) if trk_m.pooled_pa_median_d_contrast is not None else np.nan,
                "pooled_pa_mean_d_competitive": round(trk_m.pooled_pa_mean_d_competitive, 4) if trk_m.pooled_pa_mean_d_competitive is not None else np.nan,
                "pooled_pa_median_d_competitive": round(trk_m.pooled_pa_median_d_competitive, 4) if trk_m.pooled_pa_median_d_competitive is not None else np.nan,
                "pooled_pa_q_d_positive": round(trk_m.pooled_pa_q_d_positive, 4) if trk_m.pooled_pa_q_d_positive is not None else np.nan,
                "pooled_pa_q_d_comp_positive": round(trk_m.pooled_pa_q_d_comp_positive, 4) if trk_m.pooled_pa_q_d_comp_positive is not None else np.nan,
                "mean_d_comp_contiguous_coverage": round(trk_m.mean_d_comp_contiguous_coverage, 4) if trk_m.mean_d_comp_contiguous_coverage is not None else np.nan,
                "mean_signed_residual_smoothed_px": round(trk_m.mean_signed_residual_smoothed_px, 2) if trk_m.mean_signed_residual_smoothed_px is not None else np.nan,
                "mean_abs_residual_smoothed_px": round(trk_m.mean_abs_residual_smoothed_px, 2) if trk_m.mean_abs_residual_smoothed_px is not None else np.nan,
                "std_residual_smoothed_px": round(trk_m.std_residual_smoothed_px, 2) if trk_m.std_residual_smoothed_px is not None else np.nan,
                "fraction_dir_agree_smoothed": round(trk_m.fraction_dir_agree_smoothed, 4) if trk_m.fraction_dir_agree_smoothed is not None else np.nan,
                "fraction_tol3_agree_smoothed": round(trk_m.fraction_tol3_agree_smoothed, 4) if trk_m.fraction_tol3_agree_smoothed is not None else np.nan,
                "fraction_tol5_agree_smoothed": round(trk_m.fraction_tol5_agree_smoothed, 4) if trk_m.fraction_tol5_agree_smoothed is not None else np.nan,
                "corr_observed_vs_expected_smoothed": round(trk_m.corr_observed_vs_expected_smoothed, 4) if trk_m.corr_observed_vs_expected_smoothed is not None else np.nan,
                "mean_signed_residual_instant_px": round(trk_m.mean_signed_residual_instant_px, 2) if trk_m.mean_signed_residual_instant_px is not None else np.nan,
                "mean_abs_residual_instant_px": round(trk_m.mean_abs_residual_instant_px, 2) if trk_m.mean_abs_residual_instant_px is not None else np.nan,
                "fraction_dir_agree_instant": round(trk_m.fraction_dir_agree_instant, 4) if trk_m.fraction_dir_agree_instant is not None else np.nan,
                "mean_signed_residual_central_px": round(trk_m.mean_signed_residual_central_px, 2) if trk_m.mean_signed_residual_central_px is not None else np.nan,
                "mean_abs_residual_central_px": round(trk_m.mean_abs_residual_central_px, 2) if trk_m.mean_abs_residual_central_px is not None else np.nan,
                "fraction_dir_agree_central": round(trk_m.fraction_dir_agree_central, 4) if trk_m.fraction_dir_agree_central is not None else np.nan,
            })

    # DataFrames
    df_per_pa = pd.DataFrame(per_pa_rows)
    df_per_obs = pd.DataFrame(per_obs_records)
    df_motion_lag = pd.DataFrame(motion_lag_records)
    df_per_track = pd.DataFrame(per_track_records)

    print("Exporting core CSV datasets...")
    df_per_pa.to_csv(runner.out_base / "per_pa_directional_metrics.csv", index=False)
    df_per_obs.to_csv(runner.out_base / "per_observation_directional_metrics.csv", index=False)
    df_motion_lag.to_csv(runner.out_base / "motion_lag_agreement.csv", index=False)
    df_per_track.to_csv(runner.out_base / "per_track_metrics.csv", index=False)

    # 4. Window Sensitivity Table
    print("Computing window_sensitivity.csv...")
    sens_rows: List[Dict[str, Any]] = []
    for smode in SUPPORT_MODES:
        sub_obs = df_per_obs[df_per_obs["support_mode"] == smode]
        sub_trk = df_per_track[df_per_track["support_mode"] == smode]

        for tid in (40, 41, 51, 45, 49):
            t_obs = sub_obs[sub_obs["track_id"] == tid]
            t_trk = sub_trk[sub_trk["track_id"] == tid]
            if len(t_obs) > 0 and len(t_trk) > 0:
                sens_rows.append({
                    "support_mode": smode,
                    "cohort": f"T{tid:02d}",
                    "n_observations": len(t_obs),
                    "mean_d_contrast": round(t_obs["median_d_contrast"].mean(), 4),
                    "mean_d_competitive": round(t_obs["median_d_competitive"].mean(), 4),
                    "q_d_comp_positive": round(t_obs["q_d_competitive_positive"].mean(), 4),
                    "contiguous_coverage": round(t_obs["contiguous_d_comp_coverage_fraction"].mean(), 4),
                    "mean_abs_residual_smoothed": round(t_obs["res_abs_smoothed_px"].mean(), 2),
                    "fraction_dir_agree_smoothed": round(float((t_obs["dir_agree_smoothed"] == True).mean()), 4),
                    "fraction_tol5_agree_smoothed": round(float((t_obs["motion_agree_tol5_smoothed"] == True).mean()), 4),
                })

        # Cohort summary
        for cname in ["Strict Admitted CME", "All Tracks"]:
            if cname == "All Tracks":
                c_obs = sub_obs
            else:
                c_obs = sub_obs[sub_obs["is_strict_admitted"]]
            if len(c_obs) > 0:
                sens_rows.append({
                    "support_mode": smode,
                    "cohort": cname,
                    "n_observations": len(c_obs),
                    "mean_d_contrast": round(c_obs["median_d_contrast"].mean(), 4),
                    "mean_d_competitive": round(c_obs["median_d_competitive"].mean(), 4),
                    "q_d_comp_positive": round(c_obs["q_d_competitive_positive"].mean(), 4),
                    "contiguous_coverage": round(c_obs["contiguous_d_comp_coverage_fraction"].mean(), 4),
                    "mean_abs_residual_smoothed": round(c_obs["res_abs_smoothed_px"].mean(), 2),
                    "fraction_dir_agree_smoothed": round(float((c_obs["dir_agree_smoothed"] == True).mean()), 4),
                    "fraction_tol5_agree_smoothed": round(float((c_obs["motion_agree_tol5_smoothed"] == True).mean()), 4),
                })

    df_sens = pd.DataFrame(sens_rows)
    df_sens.to_csv(runner.out_base / "window_sensitivity.csv", index=False)

    # 5. Three-Family (and Key Cases) Comparison Table across W0, W25, R1_medium
    print("Computing three_family_comparison.csv...")
    three_fam_rows: List[Dict[str, Any]] = []
    for tid in (40, 41, 51, 45, 49):
        for mode in ("W0", "W25", "R1_medium"):
            t_trk = df_per_track[(df_per_track["track_id"] == tid) & (df_per_track["support_mode"] == mode)]
            if len(t_trk) > 0:
                r = t_trk.iloc[0]
                three_fam_rows.append({
                    "track_id": tid,
                    "family_id": f"FAM_T{tid:02d}",
                    "support_mode": mode,
                    "n_observations": r["n_observations"],
                    "duration_hours": r["duration_hours"],
                    "mean_d_contrast": r["mean_d_contrast"],
                    "median_d_contrast": r["median_d_contrast"],
                    "mean_d_competitive": r["mean_d_competitive"],
                    "median_d_competitive": r["median_d_competitive"],
                    "mean_q_d_comp_positive": r["mean_q_d_comp_positive"],
                    "fraction_obs_d_comp_pos": r["fraction_obs_d_comp_positive"],
                    "mean_d_comp_contiguous_cov": r["mean_d_comp_contiguous_coverage"],
                    "pooled_pa_mean_d_comp": r["pooled_pa_mean_d_competitive"],
                    "mean_signed_res_smoothed": r["mean_signed_residual_smoothed_px"],
                    "mean_abs_res_smoothed": r["mean_abs_residual_smoothed_px"],
                    "fraction_dir_agree_smoothed": r["fraction_dir_agree_smoothed"],
                    "fraction_tol5_agree_smoothed": r["fraction_tol5_agree_smoothed"],
                    "corr_obs_vs_exp_smoothed": r["corr_observed_vs_expected_smoothed"],
                    "mean_abs_res_instant": r["mean_abs_residual_instant_px"],
                    "fraction_dir_agree_instant": r["fraction_dir_agree_instant"],
                    "mean_abs_res_central": r["mean_abs_residual_central_px"],
                    "fraction_dir_agree_central": r["fraction_dir_agree_central"],
                })

    df_three = pd.DataFrame(three_fam_rows)
    df_three.to_csv(runner.out_base / "three_family_comparison.csv", index=False)

    # 6. Population Summary across Cohorts
    print("Computing population_summary.csv...")
    pop_rows: List[Dict[str, Any]] = []
    for mode in ("W0", "W25"):
        m_trk = df_per_track[df_per_track["support_mode"] == mode]

        cohorts_def = [
            ("Strict Admitted CME (N=3)", m_trk[m_trk["is_strict_admitted"]]),
            ("Standard-Only Admitted (N=19)", m_trk[m_trk["is_standard_admitted"] & (~m_trk["is_strict_admitted"])]),
            ("Standard Admitted Total (N=22)", m_trk[m_trk["is_standard_admitted"]]),
            ("Confirmed Non-Admitted (N=26)", m_trk[(m_trk["n_observations"] >= 2) & (~m_trk["is_standard_admitted"])]),
            ("Confirmed Tracks Total (N=48)", m_trk[m_trk["n_observations"] >= 2]),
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
                    "mean_d_contrast": round(c_df["mean_d_contrast"].mean(), 4),
                    "median_d_contrast": round(c_df["median_d_contrast"].median(), 4),
                    "mean_d_competitive": round(c_df["mean_d_competitive"].mean(), 4),
                    "median_d_competitive": round(c_df["median_d_competitive"].median(), 4),
                    "mean_q_d_comp_pos": round(c_df["mean_q_d_comp_positive"].mean(), 4),
                    "fraction_obs_d_comp_pos": round(c_df["fraction_obs_d_comp_positive"].mean(), 4),
                    "mean_d_comp_coverage": round(c_df["mean_d_comp_contiguous_coverage"].mean(), 4),
                    "mean_abs_residual_smoothed": round(c_df["mean_abs_residual_smoothed_px"].mean(), 2),
                    "fraction_dir_agree_smoothed": round(c_df["fraction_dir_agree_smoothed"].mean(), 4),
                    "fraction_tol5_agree_smoothed": round(c_df["fraction_tol5_agree_smoothed"].mean(), 4),
                    "mean_abs_residual_instant": round(c_df["mean_abs_residual_instant_px"].mean(), 2),
                    "fraction_dir_agree_instant": round(c_df["fraction_dir_agree_instant"].mean(), 4),
                })

    df_pop = pd.DataFrame(pop_rows)
    df_pop.to_csv(runner.out_base / "population_summary.csv", index=False)

    # 7. Generate Visualizations
    print("Generating 8 diagnostic visualizations...")
    generate_figures_s4(runner, frame_results, frame_evidence, df_per_pa, df_per_obs, df_motion_lag, df_per_track, df_sens)

    # 8. Generate Animations
    print("Generating synchronized animations for T40, T41, T51...")
    generate_animations_s4(runner, frame_results, frame_evidence, df_per_pa)

    # 9. Manifest
    manifest_data = {
        "experiment": "RET-S4: Directional Dominance and Motion–Lag Agreement",
        "created_at": datetime.now().isoformat(),
        "git_head": "9d4a3265bcadd6524801bbc39394417f315a9a15",
        "execution_duration_sec": round(time.time() - t_start, 2),
        "dataset": "dual_archive_20101212",
        "n_frames": runner.n_frames,
        "n_tracks": len(tracks_list),
        "support_modes": SUPPORT_MODES,
        "outputs": {
            "audit": "s3_reporting_audit.md",
            "per_pa_directional_metrics": "per_pa_directional_metrics.csv",
            "per_observation_directional_metrics": "per_observation_directional_metrics.csv",
            "motion_lag_agreement": "motion_lag_agreement.csv",
            "per_track_metrics": "per_track_metrics.csv",
            "three_family_comparison": "three_family_comparison.csv",
            "population_summary": "population_summary.csv",
            "window_sensitivity": "window_sensitivity.csv",
            "synthetic_validation": "synthetic_validation.csv",
            "figures": [
                "diagnostics/01_corrected_s3_radial_profiles.png",
                "diagnostics/02_positive_vs_negative_correlation_scatter.png",
                "diagnostics/03_directional_dominance_distributions.png",
                "diagnostics/04_pa_time_directional_dominance_heatmaps.png",
                "diagnostics/05_observed_vs_expected_displacement_scatter.png",
                "diagnostics/06_motion_lag_residual_trajectories.png",
                "diagnostics/07_directional_and_motion_window_sensitivity.png",
                "diagnostics/08_population_metric_correlations_and_clustering.png",
            ],
            "animations": [
                "animations/ret_t40_directional_motion_evolution.gif",
                "animations/ret_t41_directional_motion_evolution.gif",
                "animations/ret_t51_directional_motion_evolution.gif",
            ],
        },
    }

    with open(runner.out_base / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    print(f"RET-S4 sweep completed successfully in {time.time() - t_start:.2f}s.")


def generate_figures_s4(
    runner: SignedRETS4Runner,
    frame_results: List[FrameRETResult],
    frame_evidence: Dict[int, Dict[str, np.ndarray]],
    df_per_pa: pd.DataFrame,
    df_per_obs: pd.DataFrame,
    df_motion_lag: pd.DataFrame,
    df_per_track: pd.DataFrame,
    df_sens: pd.DataFrame,
):
    """Generates all 8 publication-quality diagnostic figures."""

    # ----------------------------------------------------
    # Figure 1: Corrected S3 Radial Profile Comparison (including T40 at Pair 36)
    # ----------------------------------------------------
    print("Generating Figure 1: 01_corrected_s3_radial_profiles.png...")
    fig1, axes1 = plt.subplots(3, 4, figsize=(24, 15))
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    cases_fig1 = [
        ("T40", 40, 35, 36, "T40 (Pair 36 / 06:54 UTC): Steady Outward CME Front"),
        ("T41", 41, 35, 36, "T41 (Pair 36 / 06:54 UTC): Fast Erupting CME Leading Edge"),
        ("T51", 51, 45, 46, "T51 (Pair 46 / 11:54 UTC): Ambiguous Trailing Candidate"),
    ]

    for row_idx, (t_label, tid, f_idx, pair_num, title) in enumerate(cases_fig1):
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

        pa_dom_w0 = compute_directional_dominance_pa(p_p_w0, p_n_w0, r_w0, pa_deg=cpa, p_val=np.ones_like(r_w0, dtype=bool), lag_range_px=35)
        pa_dom_w25 = compute_directional_dominance_pa(p_p_w25, p_n_w25, r_w25, pa_deg=cpa, p_val=np.ones_like(r_w25, dtype=bool), lag_range_px=25)

        opt_lag_w0 = pa_dom_w0.delta_star_px
        opt_lag_w25 = pa_dom_w25.delta_star_px
        max_c_w25 = pa_dom_w25.c_max
        d_comp_w25 = pa_dom_w25.d_competitive

        # 1. Full Radial Profiles
        ax1 = axes1[row_idx, 0]
        ax1.plot(r_bins_full, p_pos_full, color="tab:orange", lw=2.2, label="P_pos(r) (Positive Evidence)")
        ax1.plot(r_bins_full, p_neg_full, color="tab:blue", lw=2.2, linestyle="--", label="P_neg(r) (Negative Evidence)")
        ax1.axvline(r_front, color="crimson", lw=1.5, linestyle=":", label=f"RET Front (rf={r_front:.1f}px)")
        ax1.axvspan(bounds_w25[0], bounds_w25[1], color="yellow", alpha=0.18, label="W25 Support Window")
        ax1.set_title(title + "\n1. Full Radial Evidence Profiles", fontsize=10, fontweight="bold")
        ax1.set_xlabel("Radius (px)", fontsize=9)
        ax1.set_ylabel("Standardized Evidence", fontsize=9)
        ax1.set_xlim(20, 125)
        ax1.grid(True, alpha=0.3)
        if row_idx == 0:
            ax1.legend(loc="upper right", fontsize=8)

        # 2. Local Front Window W25
        ax2 = axes1[row_idx, 1]
        ax2.plot(r_w25, p_p_w25, color="tab:orange", lw=2.2, marker="o", markersize=3, label="P_pos (W25)")
        ax2.plot(r_w25, p_n_w25, color="tab:blue", lw=2.2, linestyle="--", marker="s", markersize=3, label="P_neg (W25)")
        ax2.axvline(r_front, color="crimson", lw=1.5, linestyle=":", label=f"Front ({r_front:.1f}px)")
        ax2.set_title(f"2. Local Support W25 [{bounds_w25[0]:.0f}, {bounds_w25[1]:.0f}] px\nOpt Lag={opt_lag_w25:+.1f}px, C_max={max_c_w25:.3f}", fontsize=10, fontweight="bold")
        ax2.set_xlabel("Radius (px)", fontsize=9)
        ax2.set_ylabel("Evidence", fontsize=9)
        ax2.grid(True, alpha=0.3)
        if row_idx == 0:
            ax2.legend(loc="upper right", fontsize=8)

        # 3. Shifted Alignment Profile
        ax3 = axes1[row_idx, 2]
        if opt_lag_w25 is not None:
            shifted_r_neg = r_w25 + opt_lag_w25
            ax3.plot(r_w25, p_p_w25, color="tab:orange", lw=2.2, label="P_pos(r)")
            ax3.plot(shifted_r_neg, p_n_w25, color="purple", lw=2.0, linestyle="-.", label=f"P_neg(r - delta*) (Shift: {opt_lag_w25:+.1f}px)")
            ax3.axvline(r_front, color="crimson", lw=1.2, linestyle=":")
        ax3.set_title(f"3. Shifted Physical Alignment\nD_comp={d_comp_w25:+.3f} ({pa_dom_w25.dominance_class})", fontsize=10, fontweight="bold")
        ax3.set_xlabel("Aligned Radius (px)", fontsize=9)
        ax3.set_ylabel("Evidence", fontsize=9)
        ax3.grid(True, alpha=0.3)
        if row_idx == 0:
            ax3.legend(loc="upper right", fontsize=8)

        # 4. Cross-Correlation Curve C(delta)
        ax4 = axes1[row_idx, 3]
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
            if 0 <= l < n_w25:
                p_s25, n_s25 = p_p_w25[l:], p_n_w25[:n_w25-l]
            elif l < 0 and abs(l) < n_w25:
                p_s25, n_s25 = p_p_w25[:n_w25-abs(l)], p_n_w25[abs(l):]
            else:
                p_s25, n_s25 = [], []
            if len(p_s25) >= 8 and np.std(p_s25) > 1e-3 and np.std(n_s25) > 1e-3:
                corrs_w25.append(np.corrcoef(p_s25, n_s25)[0, 1])
            else:
                corrs_w25.append(np.nan)

        ax4.plot(lags_plot, corrs_w0, color="gray", lw=1.5, linestyle="--", label=f"W0: Lag={opt_lag_w0:+.1f}px")
        ax4.plot(lags_plot, corrs_w25, color="darkgreen", lw=2.5, label=f"W25: Lag={opt_lag_w25:+.1f}px")
        ax4.axvline(0.0, color="black", lw=1.2, linestyle="-", alpha=0.6, label="Physical Zero Lag")
        if opt_lag_w25 is not None:
            ax4.axvline(opt_lag_w25, color="darkgreen", lw=1.5, linestyle=":", label=f"Opt Lag={opt_lag_w25:+.1f}px")
        ax4.set_title("4. Cross-Correlation Curve C(delta)\nW0 vs W25 Sensitivity Contrast", fontsize=10, fontweight="bold")
        ax4.set_xlabel("Radial Lag delta (px)", fontsize=9)
        ax4.set_ylabel("Correlation C(delta)", fontsize=9)
        ax4.set_xlim(-25, 25)
        ax4.set_ylim(-0.4, 1.05)
        ax4.grid(True, alpha=0.3)
        ax4.legend(loc="lower right", fontsize=8)

    plt.suptitle("RET-S4 Figure 01: Corrected Radial Evidence Profiles & Cross-Correlation Alignment\n(Row 1: T40 Pair 36 | Row 2: T41 Pair 36 | Row 3: T51 Pair 46)", fontsize=14, fontweight="bold", y=0.995)
    f1_out = runner.diag_dir / "01_corrected_s3_radial_profiles.png"
    plt.savefig(f1_out, dpi=200, bbox_inches="tight")
    plt.close(fig1)

    # ----------------------------------------------------
    # Figure 2: Positive vs Negative Correlation Scatterplot (C_out vs C_in)
    # ----------------------------------------------------
    print("Generating Figure 2: 02_positive_vs_negative_correlation_scatter.png...")
    fig2, ax2 = plt.subplots(figsize=(10, 9))
    sub_pa_w0 = df_per_pa[(df_per_pa["support_mode"] == "W0") & (df_per_pa["is_jointly_eligible"])].dropna(subset=["c_out", "c_in"])

    # Group into primary cases and rest of population
    t40_pa = sub_pa_w0[sub_pa_w0["track_id"] == 40]
    t41_pa = sub_pa_w0[sub_pa_w0["track_id"] == 41]
    t51_pa = sub_pa_w0[sub_pa_w0["track_id"] == 51]
    t45_pa = sub_pa_w0[sub_pa_w0["track_id"] == 45]
    t49_pa = sub_pa_w0[sub_pa_w0["track_id"] == 49]
    other_pa = sub_pa_w0[~sub_pa_w0["track_id"].isin([40, 41, 51, 45, 49])]

    ax2.scatter(other_pa["c_in"], other_pa["c_out"], color="lightgray", alpha=0.4, s=25, label=f"Other Tracks (N={len(other_pa)} PAs)")
    ax2.scatter(t51_pa["c_in"], t51_pa["c_out"], color="tab:red", alpha=0.7, s=40, label=f"T51 (Ambiguous Candidate, N={len(t51_pa)} PAs)")
    ax2.scatter(t45_pa["c_in"], t45_pa["c_out"], color="mediumpurple", alpha=0.7, s=40, label=f"T45 (Long-lived SW, N={len(t45_pa)} PAs)")
    ax2.scatter(t49_pa["c_in"], t49_pa["c_out"], color="gold", edgecolor="black", alpha=0.8, s=50, label=f"T49 (Fast W Event, N={len(t49_pa)} PAs)")
    ax2.scatter(t41_pa["c_in"], t41_pa["c_out"], color="tab:orange", alpha=0.8, s=55, label=f"T41 (Genuine Eruptive, N={len(t41_pa)} PAs)")
    ax2.scatter(t40_pa["c_in"], t40_pa["c_out"], color="tab:green", alpha=0.85, s=65, label=f"T40 (Genuine Steady, N={len(t40_pa)} PAs)")

    # Diagonal C_out = C_in
    diag_line = np.linspace(-0.2, 1.0, 100)
    ax2.plot(diag_line, diag_line, color="black", lw=1.5, linestyle="--", label="Neutral Balance (C_out = C_in)")
    ax2.fill_between(diag_line, diag_line, 1.0, color="green", alpha=0.06, label="Outward Dominant Sector (C_out > C_in)")
    ax2.fill_between(diag_line, -0.2, diag_line, color="red", alpha=0.04, label="Inward Dominant Sector (C_in > C_out)")

    ax2.set_xlim(-0.1, 1.0)
    ax2.set_ylim(-0.1, 1.0)
    ax2.set_xlabel("Maximum Inward Correlation C_in (delta < 0)", fontsize=11)
    ax2.set_ylabel("Maximum Outward Correlation C_out (delta > 0)", fontsize=11)
    ax2.set_title("RET-S4 Figure 02: Outward vs Inward Correlation Contrast (C_out vs C_in)\nEvaluating Whether Outward Evidence Uniquely Dominates Competing Inward Peaks", fontsize=12, fontweight="bold")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left", fontsize=9)

    f2_out = runner.diag_dir / "02_positive_vs_negative_correlation_scatter.png"
    plt.savefig(f2_out, dpi=200, bbox_inches="tight")
    plt.close(fig2)

    # ----------------------------------------------------
    # Figure 3: Directional Dominance Distributions
    # ----------------------------------------------------
    print("Generating Figure 3: 03_directional_dominance_distributions.png...")
    fig3, axes3 = plt.subplots(1, 2, figsize=(18, 7))

    w0_tracks = df_per_track[df_per_track["support_mode"] == "W0"]
    strict_t = w0_tracks[w0_tracks["is_strict_admitted"]]
    std_t = w0_tracks[w0_tracks["is_standard_admitted"] & (~w0_tracks["is_strict_admitted"])]
    conf_t = w0_tracks[(w0_tracks["n_observations"] >= 2) & (~w0_tracks["is_standard_admitted"])]
    unconf_t = w0_tracks[w0_tracks["n_observations"] < 2]

    # Panel A: Track Mean D_contrast (C_out - C_in)
    ax3a = axes3[0]
    bins_d = np.linspace(-0.6, 0.8, 25)
    ax3a.hist(unconf_t["mean_d_contrast"].dropna(), bins=bins_d, color="gray", alpha=0.4, label=f"Unconfirmed (N={len(unconf_t)})", density=True)
    ax3a.hist(conf_t["mean_d_contrast"].dropna(), bins=bins_d, color="dodgerblue", alpha=0.5, label=f"Confirmed Non-Admitted (N={len(conf_t)})", density=True)
    ax3a.hist(std_t["mean_d_contrast"].dropna(), bins=bins_d, color="gold", alpha=0.7, edgecolor="black", label=f"Standard-Only Admitted (N={len(std_t)})", density=True)

    # Markers for primary tracks
    for tid, color, marker in [(40, "tab:green", "o"), (41, "tab:orange", "s"), (51, "tab:red", "^"), (45, "purple", "D"), (49, "black", "*")]:
        row = w0_tracks[w0_tracks["track_id"] == tid]
        if not row.empty:
            val = row.iloc[0]["mean_d_contrast"]
            ax3a.axvline(val, color=color, lw=2.0, linestyle="--", label=f"T{tid} (D={val:+.3f})")

    ax3a.axvline(0.0, color="black", lw=1.5, linestyle="-", label="Neutral Balance (D=0)")
    ax3a.set_xlabel("Track Mean Directional Contrast D = C_out - C_in", fontsize=11)
    ax3a.set_ylabel("Probability Density", fontsize=11)
    ax3a.set_title("A. Directional Contrast D Distribution by Cohort", fontsize=12, fontweight="bold")
    ax3a.grid(True, alpha=0.3)
    ax3a.legend(loc="upper left", fontsize=8)

    # Panel B: Competitive Dominance D_competitive = C_out - max(C_in, C_zero)
    ax3b = axes3[1]
    bins_dc = np.linspace(-0.6, 0.6, 25)
    ax3b.hist(unconf_t["mean_d_competitive"].dropna(), bins=bins_dc, color="gray", alpha=0.4, density=True)
    ax3b.hist(conf_t["mean_d_competitive"].dropna(), bins=bins_dc, color="dodgerblue", alpha=0.5, density=True)
    ax3b.hist(std_t["mean_d_competitive"].dropna(), bins=bins_dc, color="gold", alpha=0.7, edgecolor="black", density=True)

    for tid, color, marker in [(40, "tab:green", "o"), (41, "tab:orange", "s"), (51, "tab:red", "^"), (45, "purple", "D"), (49, "black", "*")]:
        row = w0_tracks[w0_tracks["track_id"] == tid]
        if not row.empty:
            val = row.iloc[0]["mean_d_competitive"]
            ax3b.axvline(val, color=color, lw=2.0, linestyle="--", label=f"T{tid} (D_comp={val:+.3f})")

    ax3b.axvline(0.0, color="black", lw=1.5, linestyle="-")
    ax3b.set_xlabel("Track Mean Competitive Dominance D_comp = C_out - max(C_in, C_zero)", fontsize=11)
    ax3b.set_ylabel("Probability Density", fontsize=11)
    ax3b.set_title("B. Competitive Dominance D_competitive Distribution", fontsize=12, fontweight="bold")
    ax3b.grid(True, alpha=0.3)
    ax3b.legend(loc="upper left", fontsize=8)

    plt.suptitle("RET-S4 Figure 03: Population Distributions of Directional Dominance Metrics", fontsize=14, fontweight="bold")
    f3_out = runner.diag_dir / "03_directional_dominance_distributions.png"
    plt.savefig(f3_out, dpi=200, bbox_inches="tight")
    plt.close(fig3)

    # ----------------------------------------------------
    # Figure 4: PA-Time Directional Dominance Heatmaps
    # ----------------------------------------------------
    print("Generating Figure 4: 04_pa_time_directional_dominance_heatmaps.png...")
    fig4, axes4 = plt.subplots(3, 2, figsize=(20, 16))
    plt.subplots_adjust(hspace=0.35, wspace=0.20)

    cases_heat = [
        ("T40", 40, "T40 (Genuine CME): Directional Dominance Spatio-Temporal Evolution"),
        ("T41", 41, "T41 (Genuine CME): Directional Dominance Spatio-Temporal Evolution"),
        ("T51", 51, "T51 (Ambiguous Candidate): Directional Dominance Spatio-Temporal Evolution"),
    ]

    for row_idx, (t_label, tid, title) in enumerate(cases_heat):
        sub_pa = df_per_pa[(df_per_pa["track_id"] == tid) & (df_per_pa["support_mode"] == "W0")]
        if sub_pa.empty:
            continue

        pairs = sorted(sub_pa["pair_number"].unique())
        pas = sorted(sub_pa["pa_deg"].unique())

        d_grid = np.full((len(pas), len(pairs)), np.nan)
        d_comp_grid = np.full((len(pas), len(pairs)), np.nan)

        pair_to_col = {p: i for i, p in enumerate(pairs)}
        pa_to_row = {pa: i for i, pa in enumerate(pas)}

        for _, r in sub_pa.iterrows():
            if r["is_jointly_eligible"]:
                c = pair_to_col[int(r["pair_number"])]
                rw = pa_to_row[float(r["pa_deg"])]
                if not np.isnan(r["d_contrast"]):
                    d_grid[rw, c] = float(r["d_contrast"])
                if not np.isnan(r["d_competitive"]):
                    d_comp_grid[rw, c] = float(r["d_competitive"])

        # Left: D = C_out - C_in (coolwarm centered at 0)
        ax_l = axes4[row_idx, 0]
        im_l = ax_l.imshow(
            d_grid,
            aspect="auto",
            origin="lower",
            cmap="coolwarm",
            vmin=-0.6,
            vmax=0.6,
            extent=[min(pairs) - 0.5, max(pairs) + 0.5, min(pas), max(pas)],
        )
        cbar_l = plt.colorbar(im_l, ax=ax_l, pad=0.02)
        cbar_l.set_label("Contrast D = C_out - C_in", fontsize=10)
        cbar_l.ax.axhline(0.0, color="black", lw=1.2)
        ax_l.set_title(title + "\nDirectional Contrast D(t, PA)", fontsize=11, fontweight="bold")
        ax_l.set_xlabel("RD Pair Number", fontsize=10)
        ax_l.set_ylabel("Position Angle (deg)", fontsize=10)

        # Right: D_competitive = C_out - max(C_in, C_zero)
        ax_r = axes4[row_idx, 1]
        im_r = ax_r.imshow(
            d_comp_grid,
            aspect="auto",
            origin="lower",
            cmap="coolwarm",
            vmin=-0.6,
            vmax=0.6,
            extent=[min(pairs) - 0.5, max(pairs) + 0.5, min(pas), max(pas)],
        )
        cbar_r = plt.colorbar(im_r, ax=ax_r, pad=0.02)
        cbar_r.set_label("D_competitive = C_out - max(C_in, C_zero)", fontsize=10)
        cbar_r.ax.axhline(0.0, color="black", lw=1.2)
        ax_r.set_title(title + "\nCompetitive Dominance D_competitive(t, PA)", fontsize=11, fontweight="bold")
        ax_r.set_xlabel("RD Pair Number", fontsize=10)
        ax_r.set_ylabel("Position Angle (deg)", fontsize=10)

    plt.suptitle("RET-S4 Figure 04: Spatio-Temporal Evolution of Directional Dominance (W0 Full Support)", fontsize=14, fontweight="bold", y=0.995)
    f4_out = runner.diag_dir / "04_pa_time_directional_dominance_heatmaps.png"
    plt.savefig(f4_out, dpi=200, bbox_inches="tight")
    plt.close(fig4)

    # ----------------------------------------------------
    # Figure 5: Observed vs Expected Displacement Scatterplot (y=x)
    # ----------------------------------------------------
    print("Generating Figure 5: 05_observed_vs_expected_displacement_scatter.png...")
    fig5, axes5 = plt.subplots(1, 3, figsize=(22, 7))
    plt.subplots_adjust(wspace=0.25)

    sub_ml_w0 = df_motion_lag[df_motion_lag["support_mode"] == "W0"].dropna(subset=["observed_lag_delta_star_px"])

    v_models = [
        ("exp_shift_smoothed_px", "res_abs_smoothed_px", "A. Smoothed Velocity Model (Causal Online Filter)", axes5[0]),
        ("exp_shift_instant_px", "res_abs_instant_px", "B. Instantaneous Velocity Model (Causal Inter-Obs)", axes5[1]),
        ("exp_shift_central_px", "res_abs_central_px", "C. Central Difference Velocity (Offline Smoother)", axes5[2]),
    ]

    for exp_col, res_col, v_title, ax in v_models:
        valid_df = sub_ml_w0.dropna(subset=[exp_col])

        # Plot cohorts
        other_ml = valid_df[~valid_df["track_id"].isin([40, 41, 51, 45, 49])]
        ax.scatter(other_ml[exp_col], other_ml["observed_lag_delta_star_px"], color="gray", alpha=0.45, s=35, label="Other Tracks")

        for tid, color, marker in [(45, "purple", "D"), (49, "black", "*"), (51, "tab:red", "^"), (41, "tab:orange", "s"), (40, "tab:green", "o")]:
            t_pts = valid_df[valid_df["track_id"] == tid]
            if not t_pts.empty:
                ax.scatter(t_pts[exp_col], t_pts["observed_lag_delta_star_px"], color=color, s=70, marker=marker, label=f"T{tid}")

        # y = x reference line
        lim_max = 35.0
        line_ref = np.linspace(-5, lim_max, 100)
        ax.plot(line_ref, line_ref, color="black", lw=1.8, linestyle="-", label="Ideal Agreement (y = x)")
        ax.fill_between(line_ref, line_ref - 5.0, line_ref + 5.0, color="gray", alpha=0.15, label="+/- 5 px Tolerance Band")

        ax.set_xlim(-5, 30)
        ax.set_ylim(-15, 35)
        ax.set_xlabel(r"Expected Displacement $\Delta r_{\rm exp} = v_r \cdot \Delta t_{\rm RD}$ (px)", fontsize=10)
        ax.set_ylabel(r"Observed Signed Lag $\delta^*$ (px)", fontsize=10)
        ax.set_title(v_title, fontsize=11, fontweight="bold")
        ax.grid(True, alpha=0.3)
        if ax == axes5[0]:
            ax.legend(loc="upper left", fontsize=8)

    plt.suptitle("RET-S4 Figure 05: Motion–Lag Agreement — Observed Signed Lag vs Expected Displacement Across Velocity Estimators", fontsize=14, fontweight="bold", y=0.995)
    f5_out = runner.diag_dir / "05_observed_vs_expected_displacement_scatter.png"
    plt.savefig(f5_out, dpi=200, bbox_inches="tight")
    plt.close(fig5)

    # ----------------------------------------------------
    # Figure 6: Motion–Lag Residual Trajectories
    # ----------------------------------------------------
    print("Generating Figure 6: 06_motion_lag_residual_trajectories.png...")
    fig6, axes6 = plt.subplots(1, 2, figsize=(18, 7))
    plt.subplots_adjust(wspace=0.25)

    cases_trj = [
        (40, "T40 (Genuine CME)", "tab:green", "o"),
        (41, "T41 (Genuine CME)", "tab:orange", "s"),
        (51, "T51 (Ambiguous)", "tab:red", "^"),
        (45, "T45 (Long-lived SW)", "purple", "D"),
        (49, "T49 (Fast W Event)", "black", "*"),
    ]

    # Panel A: Signed Residual Trajectories (Observed - Expected)
    ax6a = axes6[0]
    for tid, t_name, col, mrk in cases_trj:
        t_ml = sub_ml_w0[sub_ml_w0["track_id"] == tid].sort_values("pair_number")
        if not t_ml.empty:
            ax6a.plot(t_ml["pair_number"], t_ml["res_signed_smoothed_px"], marker=mrk, color=col, lw=2.0, label=f"{t_name}")

    ax6a.axhline(0.0, color="black", lw=1.5, linestyle="-", label="Zero Residual")
    ax6a.axhspan(-5.0, 5.0, color="gray", alpha=0.15, label="+/- 5 px Band")
    ax6a.set_xlabel("RD Pair Number", fontsize=11)
    ax6a.set_ylabel(r"Signed Residual $\delta^* - \Delta r_{\rm exp}$ (px)", fontsize=11)
    ax6a.set_title("A. Signed Displacement Residual vs Time", fontsize=12, fontweight="bold")
    ax6a.grid(True, alpha=0.3)
    ax6a.legend(loc="upper right", fontsize=8)

    # Panel B: Absolute Residual Trajectories
    ax6b = axes6[1]
    for tid, t_name, col, mrk in cases_trj:
        t_ml = sub_ml_w0[sub_ml_w0["track_id"] == tid].sort_values("pair_number")
        if not t_ml.empty:
            ax6b.plot(t_ml["pair_number"], t_ml["res_abs_smoothed_px"], marker=mrk, color=col, lw=2.0, label=f"{t_name}")

    ax6b.axhline(5.0, color="red", lw=1.5, linestyle="--", label="5 px Discrepancy Gate")
    ax6b.set_xlabel("RD Pair Number", fontsize=11)
    ax6b.set_ylabel(r"Absolute Residual $|\delta^* - \Delta r_{\rm exp}|$ (px)", fontsize=11)
    ax6b.set_title("B. Absolute Motion–Lag Residual vs Time", fontsize=12, fontweight="bold")
    ax6b.grid(True, alpha=0.3)
    ax6b.legend(loc="upper right", fontsize=8)

    plt.suptitle("RET-S4 Figure 06: Temporal Trajectories of Motion–Lag Residuals (W0 Smoothed Causal Model)", fontsize=14, fontweight="bold")
    f6_out = runner.diag_dir / "06_motion_lag_residual_trajectories.png"
    plt.savefig(f6_out, dpi=200, bbox_inches="tight")
    plt.close(fig6)

    # ----------------------------------------------------
    # Figure 7: Radial Window Sensitivity Comparison
    # ----------------------------------------------------
    print("Generating Figure 7: 07_directional_and_motion_window_sensitivity.png...")
    fig7, axes7 = plt.subplots(2, 2, figsize=(18, 14))
    plt.subplots_adjust(hspace=0.30, wspace=0.25)

    mode_order = ["W0", "W40", "W30", "W25", "W20", "W10", "R1_wide", "R1_medium", "R1_narrow"]
    mode_labels = ["W0", "W40", "W30", "W25", "W20", "W10", "R1 Wide", "R1 Med", "R1 Nar"]
    x_pos = np.arange(len(mode_order))

    t40_s = df_sens[df_sens["cohort"] == "T40"].set_index("support_mode")
    t41_s = df_sens[df_sens["cohort"] == "T41"].set_index("support_mode")
    t51_s = df_sens[df_sens["cohort"] == "T51"].set_index("support_mode")
    all_s = df_sens[df_sens["cohort"] == "All Tracks"].set_index("support_mode")

    def get_s(df_sub, col):
        return [df_sub.loc[m, col] if m in df_sub.index else np.nan for m in mode_order]

    # Panel 1: D_competitive Across Windows
    ax7a = axes7[0, 0]
    ax7a.plot(x_pos, get_s(t40_s, "mean_d_competitive"), marker="o", color="tab:green", lw=2.2, label="T40")
    ax7a.plot(x_pos, get_s(t41_s, "mean_d_competitive"), marker="s", color="tab:orange", lw=2.2, label="T41")
    ax7a.plot(x_pos, get_s(t51_s, "mean_d_competitive"), marker="^", color="tab:red", lw=2.2, linestyle="--", label="T51")
    ax7a.plot(x_pos, get_s(all_s, "mean_d_competitive"), marker="x", color="gray", lw=1.8, linestyle=":", label="All Tracks")
    ax7a.axhline(0.0, color="black", lw=1.2, linestyle="-")
    ax7a.set_xticks(x_pos)
    ax7a.set_xticklabels(mode_labels, rotation=30, ha="right")
    ax7a.set_ylabel("Mean D_competitive", fontsize=10)
    ax7a.set_title("1. Competitive Dominance Across Radial Windows", fontsize=11, fontweight="bold")
    ax7a.grid(True, alpha=0.3)
    ax7a.legend(loc="upper right", fontsize=8)

    # Panel 2: Fraction Q_D_comp_positive Across Windows
    ax7b = axes7[0, 1]
    ax7b.plot(x_pos, get_s(t40_s, "q_d_comp_positive"), marker="o", color="tab:green", lw=2.2, label="T40")
    ax7b.plot(x_pos, get_s(t41_s, "q_d_comp_positive"), marker="s", color="tab:orange", lw=2.2, label="T41")
    ax7b.plot(x_pos, get_s(t51_s, "q_d_comp_positive"), marker="^", color="tab:red", lw=2.2, linestyle="--", label="T51")
    ax7b.plot(x_pos, get_s(all_s, "q_d_comp_positive"), marker="x", color="gray", lw=1.8, linestyle=":", label="All Tracks")
    ax7b.axhline(0.50, color="black", lw=1.2, linestyle="--", label="50% Threshold")
    ax7b.set_xticks(x_pos)
    ax7b.set_xticklabels(mode_labels, rotation=30, ha="right")
    ax7b.set_ylabel("Fraction with D_comp > 0", fontsize=10)
    ax7b.set_title("2. Outward Dominance Fraction Across Windows", fontsize=11, fontweight="bold")
    ax7b.grid(True, alpha=0.3)
    ax7b.legend(loc="lower left", fontsize=8)

    # Panel 3: Mean Absolute Motion–Lag Residual Across Windows
    ax7c = axes7[1, 0]
    ax7c.plot(x_pos, get_s(t40_s, "mean_abs_residual_smoothed"), marker="o", color="tab:green", lw=2.2, label="T40")
    ax7c.plot(x_pos, get_s(t41_s, "mean_abs_residual_smoothed"), marker="s", color="tab:orange", lw=2.2, label="T41")
    ax7c.plot(x_pos, get_s(t51_s, "mean_abs_residual_smoothed"), marker="^", color="tab:red", lw=2.2, linestyle="--", label="T51")
    ax7c.plot(x_pos, get_s(all_s, "mean_abs_residual_smoothed"), marker="x", color="gray", lw=1.8, linestyle=":", label="All Tracks")
    ax7c.set_xticks(x_pos)
    ax7c.set_xticklabels(mode_labels, rotation=30, ha="right")
    ax7c.set_ylabel("Mean |delta* - Delta r_exp| (px)", fontsize=10)
    ax7c.set_title("3. Mean Motion–Lag Residual Across Support Windows", fontsize=11, fontweight="bold")
    ax7c.grid(True, alpha=0.3)
    ax7c.legend(loc="upper right", fontsize=8)

    # Panel 4: Tolerance Agreement (<= 5 px) Fraction Across Windows
    ax7d = axes7[1, 1]
    ax7d.plot(x_pos, get_s(t40_s, "fraction_tol5_agree_smoothed"), marker="o", color="tab:green", lw=2.2, label="T40")
    ax7d.plot(x_pos, get_s(t41_s, "fraction_tol5_agree_smoothed"), marker="s", color="tab:orange", lw=2.2, label="T41")
    ax7d.plot(x_pos, get_s(t51_s, "fraction_tol5_agree_smoothed"), marker="^", color="tab:red", lw=2.2, linestyle="--", label="T51")
    ax7d.plot(x_pos, get_s(all_s, "fraction_tol5_agree_smoothed"), marker="x", color="gray", lw=1.8, linestyle=":", label="All Tracks")
    ax7d.axhline(0.50, color="black", lw=1.2, linestyle="--")
    ax7d.set_xticks(x_pos)
    ax7d.set_xticklabels(mode_labels, rotation=30, ha="right")
    ax7d.set_ylabel("Fraction with Residual <= 5 px", fontsize=10)
    ax7d.set_title("4. Motion–Lag Tolerance Agreement Fraction", fontsize=11, fontweight="bold")
    ax7d.grid(True, alpha=0.3)
    ax7d.legend(loc="lower left", fontsize=8)

    plt.suptitle("RET-S4 Figure 07: Radial Support Window Sensitivity of Directional Dominance & Motion–Lag Agreement", fontsize=14, fontweight="bold", y=0.995)
    f7_out = runner.diag_dir / "07_directional_and_motion_window_sensitivity.png"
    plt.savefig(f7_out, dpi=200, bbox_inches="tight")
    plt.close(fig7)

    # ----------------------------------------------------
    # Figure 8: Population-Level Clustering and Metric Correlations
    # ----------------------------------------------------
    print("Generating Figure 8: 08_population_metric_correlations_and_clustering.png...")
    fig8, axes8 = plt.subplots(2, 2, figsize=(18, 14))
    plt.subplots_adjust(hspace=0.30, wspace=0.25)

    sub_trk_w0 = df_per_track[df_per_track["support_mode"] == "W0"]

    # Panel 1: D_competitive vs Track Duration (N_obs)
    ax8a = axes8[0, 0]
    ax8a.scatter(unconf_t["n_observations"], unconf_t["mean_d_competitive"], color="gray", alpha=0.5, s=35, label="Unconfirmed (N=27)")
    ax8a.scatter(conf_t["n_observations"], conf_t["mean_d_competitive"], color="dodgerblue", alpha=0.6, s=50, label="Confirmed Non-Admitted (N=26)")
    ax8a.scatter(std_t["n_observations"], std_t["mean_d_competitive"], color="gold", edgecolor="black", alpha=0.8, s=65, label="Standard-Only Admitted (N=19)")
    ax8a.scatter(strict_t["n_observations"], strict_t["mean_d_competitive"], color="crimson", edgecolor="black", s=130, marker="*", label="Strict Admitted (N=3)")

    for _, r in strict_t.iterrows():
        ax8a.annotate(f"T{int(r['track_id'])}", (r["n_observations"] + 0.3, r["mean_d_competitive"] + 0.01), fontsize=10, fontweight="bold")

    ax8a.axhline(0.0, color="black", lw=1.2, linestyle="--")
    ax8a.set_xlabel("Track Duration (Number of Observations)", fontsize=11)
    ax8a.set_ylabel("Mean D_competitive", fontsize=11)
    ax8a.set_title("1. Competitive Dominance vs Track Duration", fontsize=12, fontweight="bold")
    ax8a.grid(True, alpha=0.3)
    ax8a.legend(loc="upper left", fontsize=8)

    # Panel 2: Mean Absolute Residual vs Duration
    ax8b = axes8[0, 1]
    ax8b.scatter(unconf_t["n_observations"], unconf_t["mean_abs_residual_smoothed_px"], color="gray", alpha=0.5, s=35)
    ax8b.scatter(conf_t["n_observations"], conf_t["mean_abs_residual_smoothed_px"], color="dodgerblue", alpha=0.6, s=50)
    ax8b.scatter(std_t["n_observations"], std_t["mean_abs_residual_smoothed_px"], color="gold", edgecolor="black", alpha=0.8, s=65)
    ax8b.scatter(strict_t["n_observations"], strict_t["mean_abs_residual_smoothed_px"], color="crimson", edgecolor="black", s=130, marker="*")

    for _, r in strict_t.iterrows():
        ax8b.annotate(f"T{int(r['track_id'])}", (r["n_observations"] + 0.3, r["mean_abs_residual_smoothed_px"] + 0.2), fontsize=10, fontweight="bold")

    ax8b.axhline(5.0, color="red", lw=1.2, linestyle="--", label="5 px Gate")
    ax8b.set_xlabel("Track Duration (Number of Observations)", fontsize=11)
    ax8b.set_ylabel("Mean Absolute Motion–Lag Residual (px)", fontsize=11)
    ax8b.set_title("2. Motion–Lag Residual vs Track Duration", fontsize=12, fontweight="bold")
    ax8b.grid(True, alpha=0.3)
    ax8b.legend(loc="upper right", fontsize=8)

    # Panel 3: D_competitive vs Mean Absolute Motion–Lag Residual (Clustering Space)
    ax8c = axes8[1, 0]
    ax8c.scatter(unconf_t["mean_abs_residual_smoothed_px"], unconf_t["mean_d_competitive"], color="gray", alpha=0.5, s=35)
    ax8c.scatter(conf_t["mean_abs_residual_smoothed_px"], conf_t["mean_d_competitive"], color="dodgerblue", alpha=0.6, s=50)
    ax8c.scatter(std_t["mean_abs_residual_smoothed_px"], std_t["mean_d_competitive"], color="gold", edgecolor="black", alpha=0.8, s=65)
    ax8c.scatter(strict_t["mean_abs_residual_smoothed_px"], strict_t["mean_d_competitive"], color="crimson", edgecolor="black", s=130, marker="*")

    for _, r in strict_t.iterrows():
        ax8c.annotate(f"T{int(r['track_id'])}", (r["mean_abs_residual_smoothed_px"] + 0.3, r["mean_d_competitive"] + 0.01), fontsize=10, fontweight="bold")

    ax8c.axhline(0.0, color="black", lw=1.2, linestyle="--")
    ax8c.axvline(5.0, color="red", lw=1.2, linestyle="--")
    ax8c.set_xlabel("Mean Absolute Motion–Lag Residual (px)", fontsize=11)
    ax8c.set_ylabel("Mean D_competitive", fontsize=11)
    ax8c.set_title("3. Dual-Metric Feature Space (D_comp vs Residual)", fontsize=12, fontweight="bold")
    ax8c.grid(True, alpha=0.3)

    # Panel 4: Directional Agreement Fraction vs Q_D_comp_positive
    ax8d = axes8[1, 1]
    ax8d.scatter(unconf_t["mean_q_d_comp_positive"], unconf_t["fraction_dir_agree_smoothed"], color="gray", alpha=0.5, s=35)
    ax8d.scatter(conf_t["mean_q_d_comp_positive"], conf_t["fraction_dir_agree_smoothed"], color="dodgerblue", alpha=0.6, s=50)
    ax8d.scatter(std_t["mean_q_d_comp_positive"], std_t["fraction_dir_agree_smoothed"], color="gold", edgecolor="black", alpha=0.8, s=65)
    ax8d.scatter(strict_t["mean_q_d_comp_positive"], strict_t["fraction_dir_agree_smoothed"], color="crimson", edgecolor="black", s=130, marker="*")

    for _, r in strict_t.iterrows():
        ax8d.annotate(f"T{int(r['track_id'])}", (r["mean_q_d_comp_positive"] + 0.02, r["fraction_dir_agree_smoothed"] - 0.03), fontsize=10, fontweight="bold")

    ax8d.axvline(0.50, color="black", lw=1.2, linestyle="--")
    ax8d.axhline(0.50, color="black", lw=1.2, linestyle="--")
    ax8d.set_xlabel("Mean Fraction with D_comp > 0", fontsize=11)
    ax8d.set_ylabel("Motion Directional Agreement Fraction", fontsize=11)
    ax8d.set_title("4. Outward Dominance vs Motion Direction Agreement", fontsize=12, fontweight="bold")
    ax8d.grid(True, alpha=0.3)

    plt.suptitle("RET-S4 Figure 08: Population-Level Clustering & Multi-Metric Discriminative Power (N=75 Tracks)", fontsize=14, fontweight="bold", y=0.995)
    f8_out = runner.diag_dir / "08_population_metric_correlations_and_clustering.png"
    plt.savefig(f8_out, dpi=200, bbox_inches="tight")
    plt.close(fig8)


def generate_animations_s4(
    runner: SignedRETS4Runner,
    frame_results: List[FrameRETResult],
    frame_evidence: Dict[int, Dict[str, np.ndarray]],
    df_per_pa: pd.DataFrame,
):
    """Generates synchronized North-Up animations displaying Directional Dominance for T40, T41, T51."""
    sx, sy = runner.sx, runner.sy
    target_tracks = [40, 41, 51]

    for tid in target_tracks:
        anim_frames: List[Image.Image] = []
        track_obs_rows = df_per_pa[(df_per_pa["track_id"] == tid) & (df_per_pa["support_mode"] == "W0")]
        active_pairs = sorted(track_obs_rows["pair_number"].unique())

        if not active_pairs:
            continue

        print(f"Rendering S4 animation for Track {tid} across {len(active_pairs)} frames...")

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

            # 1. North-Up RD Image
            ax1 = axes[0]
            ax1.imshow(rd_img, cmap="gray", vmin=-vlim, vmax=vlim, origin="lower")
            ax1.add_patch(plt.Circle((sx, sy), runner.grid.r_min_px, color="cyan", fill=False, linestyle="--", lw=1))
            ax1.add_patch(plt.Circle((sx, sy), runner.grid.r_max_px, color="cyan", fill=False, linestyle=":", lw=1))
            ax1.set_title(f"1. Signed RD (North-Up)\nPair {p_num:02d} ({ts.strftime('%H:%M UTC')})", fontsize=10, fontweight="bold")
            ax1.axis("off")

            # 2. RET Lobe Overlay on RD
            ax2 = axes[1]
            ax2.imshow(rd_img, cmap="gray", vmin=-vlim, vmax=vlim, origin="lower")
            ax2.add_patch(plt.Circle((sx, sy), runner.grid.r_min_px, color="cyan", fill=False, linestyle="--", lw=1))
            ax2.add_patch(plt.Circle((sx, sy), runner.grid.r_max_px, color="cyan", fill=False, linestyle=":", lw=1))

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
            ax2.set_title(f"2. Track {tid} Active Lobe\nCPA={obs.cpa_deg:.1f}°, Front={obs.r_front_px:.1f}px, v_sm={obs.v_r_smoothed:.1f}", fontsize=10, fontweight="bold")
            ax2.axis("off")

            # 3. Positive Evidence Map
            ax3 = axes[2]
            ax3.imshow(sp_pos, cmap="Oranges", vmin=0, vmax=3.0, origin="lower")
            ax3.add_patch(plt.Circle((sx, sy), runner.grid.r_min_px, color="cyan", fill=False, linestyle="--", lw=1))
            ax3.add_patch(plt.Circle((sx, sy), runner.grid.r_max_px, color="cyan", fill=False, linestyle=":", lw=1))
            ax3.set_title("3. Positive Running Difference\nEvidence S_pos(x, y)", fontsize=10, fontweight="bold")
            ax3.axis("off")

            # 4. Negative Evidence Map
            ax4 = axes[3]
            ax4.imshow(sp_neg, cmap="Blues", vmin=0, vmax=3.0, origin="lower")
            ax4.add_patch(plt.Circle((sx, sy), runner.grid.r_min_px, color="cyan", fill=False, linestyle="--", lw=1))
            ax4.add_patch(plt.Circle((sx, sy), runner.grid.r_max_px, color="cyan", fill=False, linestyle=":", lw=1))
            ax4.set_title("4. Negative Running Difference\nEvidence S_neg(x, y)", fontsize=10, fontweight="bold")
            ax4.axis("off")

            # 5. PA-wise Directional Dominance Profile across Lobe
            ax5 = axes[4]
            if not pa_sub.empty:
                pa_vals = pa_sub["pa_deg"].values
                d_comps = pa_sub["d_competitive"].values
                eligible = pa_sub["is_jointly_eligible"].values

                for p_val, dc, elig in zip(pa_vals, d_comps, eligible):
                    if elig and not np.isnan(dc):
                        bar_color = "tab:green" if dc > 0.05 else ("tab:red" if dc < -0.05 else "gray")
                        ax5.bar(p_val, dc, width=1.0, color=bar_color, alpha=0.85)

                ax5.axhline(0.0, color="black", lw=1.2, linestyle="-")
                med_dc = float(np.nanmedian(d_comps[eligible])) if np.any(eligible) else 0.0
                ax5.axhline(med_dc, color="darkgreen", lw=1.5, linestyle="--", label=f"Median D_comp={med_dc:+.3f}")

            half_w = obs.pa_width_deg / 2.0
            ax5.set_xlim(obs.cpa_deg - half_w - 2, obs.cpa_deg + half_w + 2)
            ax5.set_ylim(-0.6, 0.8)
            ax5.set_xlabel("Position Angle (deg)", fontsize=9)
            ax5.set_ylabel("D_comp = C_out - max(C_in, C_zero)", fontsize=9)
            ax5.set_title("5. PA-wise Directional Dominance\nGreen: Outward Dominant | Red: Inward", fontsize=10, fontweight="bold")
            ax5.grid(True, alpha=0.3)
            ax5.legend(loc="upper right", fontsize=8)

            fig.canvas.draw()
            buf = fig.canvas.buffer_rgba()
            img = Image.frombuffer("RGBA", fig.canvas.get_width_height(), buf, "raw", "RGBA", 0, 1).convert("RGB")
            anim_frames.append(img)
            plt.close(fig)

        if anim_frames:
            gif_out = runner.anim_dir / f"ret_t{tid:02d}_directional_motion_evolution.gif"
            anim_frames[0].save(
                gif_out,
                save_all=True,
                append_images=anim_frames[1:],
                duration=400,
                loop=0,
            )
            print(f"Saved animation: {gif_out}")


if __name__ == "__main__":
    run_signed_s4_sweep()
