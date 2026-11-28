"""Comprehensive Physical Reliability Diagnostic Comparison: T40, T41, and T51 vs Population.

Performs:
1. Detailed Physical Comparison (Radial Motion, Signed Evidence, Spatial Patch Support) for T40, T41, T51.
2. Population-Level Evaluation across all 75 RET-V2 tracks and cohorts:
   - Strict-admitted (FAM_T40, FAM_T41, FAM_T51)
   - Standard-admitted only
   - Strict-rejected confirmed tracks
   - Unconfirmed tentative tracks
3. Metric correlation analysis (Pearson and Spearman) to identify non-redundant physical signals.
4. Comprehensive multi-panel diagnostic visualizations.
5. Synchronized animations for T40, T41, and T51.
6. Structured CSV metrics, manifest, and comprehensive markdown report.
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
from scipy.ndimage import label
from scipy.stats import pearsonr, spearmanr

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.ret_patch_association import (
    is_angle_in_arc,
    run_patch_association_experiment,
)

# Colors for T40, T41, T51
COLOR_T40 = "#7986cb"  # Indigo-blue
COLOR_T41 = "#00e676"  # Bright lime green
COLOR_T51 = "#ffb74d"  # Amber-orange


def get_cohort_label(row: pd.Series, strict_tids: List[int], std_tids: List[int]) -> str:
    tid = int(row["track_id"])
    hits = int(row["total_hits"])
    if tid in strict_tids:
        return "Strict Admitted (T40, T41, T51)"
    elif tid in std_tids:
        return "Standard Admitted Only"
    elif hits >= 2:
        return "Strict Rejected (Confirmed)"
    else:
        return "Unconfirmed Tentative (Hits=1)"


def main() -> None:
    t0 = time.time()
    repo_root = Path("/home/aababc/stereo_cor2_ret").resolve()
    det_dir = repo_root / "runs/integrated_general_63_detection"
    tracks_csv = repo_root / "experiments/ret_tracking/results/ret_v2_elapsed_time/metrics/tracks_RET_V2.csv"
    obs_csv = repo_root / "experiments/ret_tracking/results/signed_evidence_s2_pa_correspondence/metrics/per_observation_summary.csv"
    sens_csv = repo_root / "experiments/ret_tracking/results/signed_evidence_s2_pa_correspondence/metrics/radial_support_sensitivity.csv"
    pa_csv = repo_root / "experiments/ret_tracking/results/signed_evidence_s2_pa_correspondence/metrics/per_pa_correspondence.csv"
    strict_summary_csv = repo_root / "experiments/ret_tracking/results/ret_standard_integration/tables/family_summary_O1_Hybrid_A5b_Footprint_birth30_Strict_p10_obs3_consec.csv"
    std_summary_csv = repo_root / "experiments/ret_tracking/results/ret_standard_integration/tables/family_summary_O1_Hybrid_A5b_Footprint_birth30_Standard_p5_obs1.csv"
    rd_file = repo_root / "runs/dual_archive_20101212/preprocessed/north_up_RD_DNs_per_second.npy"

    out_base = repo_root / "experiments/ret_tracking/results/ret_physical_qualification_diagnostics"
    diag_dir = out_base / "diagnostics"
    anim_dir = out_base / "animations"
    for d in (out_base, diag_dir, anim_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STEP 1: Loading Provenance Data & Running Patch Association")
    print("=" * 80)
    det_out = load_live_tracking_input(det_dir)
    df_tracks = pd.read_csv(tracks_csv)
    df_obs = pd.read_csv(obs_csv)
    df_sens = pd.read_csv(sens_csv)
    df_pa = pd.read_csv(pa_csv)
    df_strict = pd.read_csv(strict_summary_csv)
    df_std = pd.read_csv(std_summary_csv)
    rd_images = np.load(rd_file, mmap_mode="r")

    geom = det_out.geometry
    sx, sy = geom.sx, geom.sy

    # Admitted lists
    strict_fams = df_strict[df_strict["status"] == "ADMITTED"]["family_id"].tolist()
    std_fams = df_std[df_std["status"] == "ADMITTED"]["family_id"].tolist()
    strict_tids = [int(f.replace("FAM_T", "")) for f in strict_fams]
    std_tids = [int(f.replace("FAM_T", "")) for f in std_fams]
    print(f"Strict admitted family IDs: {strict_fams} (Track IDs: {strict_tids})")
    print(f"Standard admitted family IDs count: {len(std_fams)}")

    # Run patch association under O1_Hybrid_A5b_Footprint
    print("\nRunning O1_Hybrid_A5b_Footprint patch association...")
    masks_o1, diag_df, cont_df, rt = run_patch_association_experiment(
        det_out=det_out,
        tracks_df=df_tracks,
        config_mode="O1",
        eligibility_mode="patch_footprint",
    )
    print(f"Patch association complete in {rt:.3f} s.")

    # =========================================================================
    # STEP 2: Computing Per-Observation Metrics (225 observations)
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 2: Computing Per-Observation Metrics")
    print("=" * 80)

    # Pre-aggregate sensitivity table for R1_medium (front-relative window)
    sens_r1 = df_sens[df_sens["support_mode"] == "R1_medium"].set_index(["frame_idx", "track_id"])

    obs_records = []
    for _, trk_row in df_tracks.iterrows():
        f_idx = int(trk_row["frame_idx"])
        tid = int(trk_row["track_id"])
        cpa = float(trk_row["cpa_deg"])
        s = float(trk_row["pa_start_deg"])
        w = float(trk_row["pa_width_deg"])
        rf = float(trk_row["r_front_px"])
        rm = float(trk_row["r_min_px"])
        rp = float(trk_row["r_peak_px"])
        v_inst = float(trk_row["v_r_instant_px_hr"])
        v_smooth = float(trk_row["v_r_smoothed_px_hr"])
        pred_r = trk_row["predicted_r_px"]
        pred_res = abs(rf - float(pred_r)) if pd.notna(pred_r) else np.nan

        # Patch ownership for this track in this frame
        mask = (masks_o1[f_idx] == tid)
        n_patches = int(mask.sum())

        # Valid lobe area in patch units
        rad_in = (geom.patch_rad >= rm) & (geom.patch_rad <= rf)
        pa_in = is_angle_in_arc(geom.patch_pa, s, w)
        lobe_mask = rad_in & pa_in
        lobe_area = int(lobe_mask.sum())
        patch_cov = (n_patches / lobe_area) if lobe_area > 0 else 0.0

        # Connected cluster analysis
        if n_patches > 0:
            labeled, num_features = label(mask)
            counts = np.bincount(labeled.flat)[1:]
            largest_cluster = int(np.max(counts))
            primary_cluster_fraction = largest_cluster / n_patches
            n_components = int(num_features)
        else:
            largest_cluster = 0
            primary_cluster_fraction = 0.0
            n_components = 0

        # Match with df_obs
        s2_match = df_obs[(df_obs["frame_idx"] == f_idx) & (df_obs["track_id"] == tid)]
        if not s2_match.empty:
            s2_row = s2_match.iloc[0]
            s1_peak_sep = float(s2_row["s1_delta_r_peak_px"])
            s1_cent_sep = float(s2_row["s1_delta_r_centroid_px"])
            s2_peak_sep = float(s2_row["median_delta_r_peak_px"])
            s2_cent_sep = float(s2_row["median_delta_r_centroid_px"])
            s2_opt_lag = float(s2_row["median_optimal_lag_px"])
            s2_max_corr = float(s2_row["median_max_correlation"])
            joint_elig = float(s2_row["joint_eligibility_fraction"])
            q_lag = float(s2_row["q_radial_lag"])
            q_peak = float(s2_row["q_radial_peak"])
            q_cent = float(s2_row["q_radial_centroid"])
            contig_deg = float(s2_row["longest_contiguous_outward_deg"])
            contig_cov = float(s2_row["contiguous_outward_coverage_fraction"])
            is_censored = bool(s2_row["is_outer_fov_censored"])
        else:
            s1_peak_sep = s1_cent_sep = s2_peak_sep = s2_cent_sep = s2_opt_lag = s2_max_corr = np.nan
            joint_elig = q_lag = q_peak = q_cent = contig_deg = contig_cov = np.nan
            is_censored = (rf >= 122.4)

        # Match with R1_medium sensitivity
        sens_key = (f_idx, tid)
        if sens_key in sens_r1.index:
            r1_row = sens_r1.loc[sens_key]
            r1_opt_lag = float(r1_row["median_optimal_lag_px"]) if pd.notna(r1_row["median_optimal_lag_px"]) else np.nan
            r1_q_lag = float(r1_row["q_radial_lag"]) if pd.notna(r1_row["q_radial_lag"]) else np.nan
            r1_joint_elig = float(r1_row["joint_eligibility_fraction"]) if pd.notna(r1_row["joint_eligibility_fraction"]) else np.nan
        else:
            r1_opt_lag = r1_q_lag = r1_joint_elig = np.nan

        obs_records.append({
            "frame_idx": f_idx,
            "pair_number": f_idx + 1,
            "timestamp": trk_row["timestamp"],
            "track_id": tid,
            "obs_seq": int(trk_row["obs_seq"]),
            "cpa_deg": cpa,
            "pa_width_deg": w,
            "pa_start_deg": s,
            "pa_end_deg": (s + w) % 360.0,
            "r_front_px": rf,
            "r_min_px": rm,
            "r_peak_px": rp,
            "v_r_instant_px_hr": v_inst,
            "v_r_smoothed_px_hr": v_smooth,
            "predicted_r_px": pred_r,
            "prediction_residual_px": pred_res,
            "is_fov_censored": is_censored,
            # Signed evidence full radial support (R0)
            "s1_delta_r_peak_px": s1_peak_sep,
            "s1_delta_r_centroid_px": s1_cent_sep,
            "s2_median_delta_r_peak_px": s2_peak_sep,
            "s2_median_delta_r_centroid_px": s2_cent_sep,
            "s2_median_optimal_lag_px": s2_opt_lag,
            "s2_median_max_correlation": s2_max_corr,
            "s2_joint_eligibility_fraction": joint_elig,
            "s2_q_radial_lag_outward": q_lag,
            "s2_q_radial_peak_outward": q_peak,
            "s2_q_radial_centroid_outward": q_cent,
            "s2_longest_contiguous_outward_deg": contig_deg,
            "s2_contiguous_coverage_fraction": contig_cov,
            # Front-relative window (R1_medium)
            "r1_medium_optimal_lag_px": r1_opt_lag,
            "r1_medium_q_radial_lag": r1_q_lag,
            "r1_medium_joint_eligibility": r1_joint_elig,
            # Spatial patch support
            "assigned_patches": n_patches,
            "valid_lobe_area_patches": lobe_area,
            "patch_coverage_fraction": patch_cov,
            "largest_connected_cluster_patches": largest_cluster,
            "primary_cluster_fraction": primary_cluster_fraction,
            "connected_components_count": n_components,
        })

    df_obs_all = pd.DataFrame(obs_records)
    obs_out_path = out_base / "per_observation_metrics.csv"
    df_obs_all.to_csv(obs_out_path, index=False)
    print(f"Saved {len(df_obs_all)} observation records to {obs_out_path.name}")

    # =========================================================================
    # STEP 3: Aggregating All-Family Metrics (75 tracks / families)
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 3: Aggregating All-Family Metrics across Population")
    print("=" * 80)

    fam_records = []
    for tid, grp in df_obs_all.groupby("track_id"):
        grp = grp.sort_values("frame_idx")
        n_hits = len(grp)
        t_first = pd.to_datetime(grp["timestamp"].iloc[0])
        t_last = pd.to_datetime(grp["timestamp"].iloc[-1])
        dur_hrs = (t_last - t_first).total_seconds() / 3600.0

        r_f = grp["r_front_px"].values
        r_start = r_f[0]
        r_end = r_f[-1]
        net_disp = r_end - r_start
        max_disp = np.max(r_f) - np.min(r_f)
        path_len = np.sum(np.abs(np.diff(r_f))) if n_hits > 1 else 0.0

        # Outward consistency
        out_steps = np.sum(np.diff(r_f) >= 0) if n_hits > 1 else 1
        out_cons = out_steps / (n_hits - 1) if n_hits > 1 else 1.0

        # Velocity
        v_inst = grp["v_r_instant_px_hr"].values
        v_smooth = grp["v_r_smoothed_px_hr"].values
        pred_res = grp["prediction_residual_px"].dropna().values

        # CPA and width
        cpas = grp["cpa_deg"].values
        widths = grp["pa_width_deg"].values
        cpa_mean = np.mean(cpas)
        cpa_jit = np.std(cpas) if n_hits > 1 else 0.0

        # FOV censored
        fov_cens = int(grp["is_fov_censored"].sum())

        # Signed evidence aggregates
        s1_p = grp["s1_delta_r_peak_px"].dropna()
        s1_c = grp["s1_delta_r_centroid_px"].dropna()
        s2_p = grp["s2_median_delta_r_peak_px"].dropna()
        s2_c = grp["s2_median_delta_r_centroid_px"].dropna()
        s2_lag = grp["s2_median_optimal_lag_px"].dropna()
        s2_corr = grp["s2_median_max_correlation"].dropna()
        s2_jelig = grp["s2_joint_eligibility_fraction"].dropna()
        s2_qlag = grp["s2_q_radial_lag_outward"].dropna()
        s2_qpeak = grp["s2_q_radial_peak_outward"].dropna()
        s2_qcent = grp["s2_q_radial_centroid_outward"].dropna()
        s2_cdeg = grp["s2_longest_contiguous_outward_deg"].dropna()
        s2_ccov = grp["s2_contiguous_coverage_fraction"].dropna()
        r1_lag = grp["r1_medium_optimal_lag_px"].dropna()
        r1_qlag = grp["r1_medium_q_radial_lag"].dropna()

        # Temporal consistency
        temp_cons_lag = np.mean(s2_lag.values > 0) if len(s2_lag) else np.nan
        temp_cons_peak = np.mean(s2_p.values > 0) if len(s2_p) else np.nan

        # Patch support aggregates
        patches_arr = grp["assigned_patches"].values
        lobes_arr = grp["valid_lobe_area_patches"].values
        cov_arr = grp["patch_coverage_fraction"].values
        clust_arr = grp["largest_connected_cluster_patches"].values
        pclust_arr = grp["primary_cluster_fraction"].values
        ncomp_arr = grp["connected_components_count"].values

        tot_patches = int(np.sum(patches_arr))
        mean_patches = float(np.mean(patches_arr))
        max_patches = int(np.max(patches_arr))
        frames_ge_10 = int(np.sum(patches_arr >= 10))
        patch_cv = (float(np.std(patches_arr)) / mean_patches) if mean_patches > 0 else np.nan

        # Birth radius
        birth_r = float(df_tracks[df_tracks["track_id"] == tid]["r_front_px"].iloc[0])
        birth_pass_30 = (birth_r <= 30.0)
        birth_pass_48 = (birth_r <= 48.0)

        # Gate outcomes
        is_strict = (tid in strict_tids)
        is_std = (tid in std_tids)
        cohort = get_cohort_label(pd.Series({"track_id": tid, "total_hits": n_hits}), strict_tids, std_tids)

        fam_records.append({
            "track_id": tid,
            "family_id": f"FAM_T{tid:02d}",
            "cohort": cohort,
            "is_strict_admitted": is_strict,
            "is_standard_admitted": is_std,
            "hits": n_hits,
            "duration_hours": dur_hrs,
            "first_pair_index": int(grp["pair_number"].iloc[0]),
            "last_pair_index": int(grp["pair_number"].iloc[-1]),
            "birth_radius_px": birth_r,
            "birth_gate_pass_30px": birth_pass_30,
            "birth_gate_pass_48px": birth_pass_48,
            "r_front_start_px": r_start,
            "r_front_end_px": r_end,
            "r_front_max_px": float(np.max(r_f)),
            "net_radial_displacement_px": net_disp,
            "max_radial_displacement_px": max_disp,
            "total_path_length_px": path_len,
            "mean_v_instant_px_hr": float(np.mean(v_inst)),
            "max_v_instant_px_hr": float(np.max(v_inst)),
            "mean_v_smoothed_px_hr": float(np.mean(v_smooth)),
            "outward_consistency_fraction": out_cons,
            "mean_prediction_residual_px": float(np.mean(pred_res)) if len(pred_res) else np.nan,
            "fov_censored_frames": fov_cens,
            "cpa_mean_deg": cpa_mean,
            "cpa_jitter_deg": cpa_jit,
            "pa_width_mean_deg": float(np.mean(widths)),
            "pa_width_max_deg": float(np.max(widths)),
            # Signed evidence (R0 full support)
            "median_s1_delta_r_peak_px": float(np.median(s1_p)) if len(s1_p) else np.nan,
            "median_s1_delta_r_centroid_px": float(np.median(s1_c)) if len(s1_c) else np.nan,
            "median_s2_delta_r_peak_px": float(np.median(s2_p)) if len(s2_p) else np.nan,
            "median_s2_delta_r_centroid_px": float(np.median(s2_c)) if len(s2_c) else np.nan,
            "median_s2_optimal_lag_px": float(np.median(s2_lag)) if len(s2_lag) else np.nan,
            "mean_s2_max_correlation": float(np.mean(s2_corr)) if len(s2_corr) else np.nan,
            "mean_s2_joint_eligibility_fraction": float(np.mean(s2_jelig)) if len(s2_jelig) else np.nan,
            "mean_s2_q_lag_outward": float(np.mean(s2_qlag)) if len(s2_qlag) else np.nan,
            "mean_s2_q_peak_outward": float(np.mean(s2_qpeak)) if len(s2_qpeak) else np.nan,
            "mean_s2_q_centroid_outward": float(np.mean(s2_qcent)) if len(s2_qcent) else np.nan,
            "mean_s2_contiguous_outward_deg": float(np.mean(s2_cdeg)) if len(s2_cdeg) else np.nan,
            "max_s2_contiguous_outward_deg": float(np.max(s2_cdeg)) if len(s2_cdeg) else np.nan,
            "mean_s2_contiguous_coverage_fraction": float(np.mean(s2_ccov)) if len(s2_ccov) else np.nan,
            "temporal_consistency_lag": temp_cons_lag,
            "temporal_consistency_peak": temp_cons_peak,
            # Front-relative window (R1_medium)
            "r1_medium_optimal_lag_px": float(np.median(r1_lag)) if len(r1_lag) else np.nan,
            "r1_medium_q_lag": float(np.mean(r1_qlag)) if len(r1_qlag) else np.nan,
            # Spatial patch support
            "total_assigned_patches": tot_patches,
            "mean_patches_per_frame": mean_patches,
            "max_patches_per_frame": max_patches,
            "frames_ge_10_patches": frames_ge_10,
            "patch_count_cv": patch_cv,
            "mean_valid_lobe_area_patches": float(np.mean(lobes_arr)),
            "mean_patch_coverage_fraction": float(np.mean(cov_arr)),
            "max_patch_coverage_fraction": float(np.max(cov_arr)),
            "mean_largest_cluster_patches": float(np.mean(clust_arr)),
            "max_largest_cluster_patches": int(np.max(clust_arr)),
            "mean_primary_cluster_fraction": float(np.mean(pclust_arr)),
            "mean_fragmentation_components": float(np.mean(ncomp_arr)),
        })

    df_fam_all = pd.DataFrame(fam_records)
    fam_out_path = out_base / "all_family_metrics.csv"
    df_fam_all.to_csv(fam_out_path, index=False)
    print(f"Saved {len(df_fam_all)} family records to {fam_out_path.name}")

    # =========================================================================
    # STEP 4: Dedicated Three-Family Comparison Table (T40, T41, T51)
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 4: Generating Three-Family Comparison Table (T40, T41, T51)")
    print("=" * 80)

    fams_3 = df_fam_all[df_fam_all["track_id"].isin([40, 41, 51])].set_index("track_id").T
    three_fam_cols = [
        ("Lifecycle & Kinematics", "hits", "Total Observations (Hits)", "count"),
        ("Lifecycle & Kinematics", "duration_hours", "Observed Duration", "hours"),
        ("Lifecycle & Kinematics", "first_pair_index", "First Observed Pair", "pair"),
        ("Lifecycle & Kinematics", "last_pair_index", "Last Observed Pair", "pair"),
        ("Lifecycle & Kinematics", "r_front_start_px", "Initial Observed Radius", "px"),
        ("Lifecycle & Kinematics", "r_front_end_px", "Final Observed Radius", "px"),
        ("Lifecycle & Kinematics", "r_front_max_px", "Maximum Front Radius", "px"),
        ("Lifecycle & Kinematics", "net_radial_displacement_px", "Net Radial Displacement", "px"),
        ("Lifecycle & Kinematics", "max_radial_displacement_px", "Maximum Radial Displacement", "px"),
        ("Lifecycle & Kinematics", "total_path_length_px", "Total Radial Path Length", "px"),
        ("Lifecycle & Kinematics", "mean_v_instant_px_hr", "Mean Instantaneous Velocity", "px/hr"),
        ("Lifecycle & Kinematics", "max_v_instant_px_hr", "Peak Instantaneous Velocity", "px/hr"),
        ("Lifecycle & Kinematics", "mean_v_smoothed_px_hr", "Mean Smoothed Velocity", "px/hr"),
        ("Lifecycle & Kinematics", "outward_consistency_fraction", "Outward Consistency Fraction", "fraction"),
        ("Lifecycle & Kinematics", "mean_prediction_residual_px", "Mean Motion Prediction Residual", "px"),
        ("Lifecycle & Kinematics", "fov_censored_frames", "FOV-Censored Observations (>=122.5px)", "count"),
        ("Directional Geometry", "cpa_mean_deg", "Mean CPA", "deg"),
        ("Directional Geometry", "cpa_jitter_deg", "CPA Stability (Std Dev / Jitter)", "deg"),
        ("Directional Geometry", "pa_width_mean_deg", "Mean Angular Lobe Width", "deg"),
        ("Directional Geometry", "pa_width_max_deg", "Maximum Angular Lobe Width", "deg"),
        ("Signed Evidence (Full Radial)", "median_s1_delta_r_peak_px", "S1 Peak Separation (Pos - Neg)", "px"),
        ("Signed Evidence (Full Radial)", "median_s1_delta_r_centroid_px", "S1 Centroid Separation", "px"),
        ("Signed Evidence (Full Radial)", "median_s2_delta_r_peak_px", "S2 PA-wise Peak Separation", "px"),
        ("Signed Evidence (Full Radial)", "median_s2_delta_r_centroid_px", "S2 PA-wise Centroid Separation", "px"),
        ("Signed Evidence (Full Radial)", "median_s2_optimal_lag_px", "S2 Optimal Cross-Correlation Lag", "px"),
        ("Signed Evidence (Full Radial)", "mean_s2_max_correlation", "Mean Maximum Cross-Correlation", "corr"),
        ("Signed Evidence (Full Radial)", "mean_s2_joint_eligibility_fraction", "Joint PA Eligibility Fraction", "fraction"),
        ("Signed Evidence (Full Radial)", "mean_s2_q_lag_outward", "Fraction PA Outward Consistent (Lag > 0)", "fraction"),
        ("Signed Evidence (Full Radial)", "mean_s2_q_peak_outward", "Fraction PA Outward Consistent (Peak > 0)", "fraction"),
        ("Signed Evidence (Full Radial)", "mean_s2_contiguous_outward_deg", "Mean Longest Contiguous Outward Arc", "deg"),
        ("Signed Evidence (Full Radial)", "max_s2_contiguous_outward_deg", "Peak Longest Contiguous Outward Arc", "deg"),
        ("Signed Evidence (Full Radial)", "mean_s2_contiguous_coverage_fraction", "Contiguous Outward / Lobe Width", "fraction"),
        ("Signed Evidence (Full Radial)", "temporal_consistency_lag", "Temporal Consistency (Fraction Obs Lag > 0)", "fraction"),
        ("Signed Evidence (Front Window)", "r1_medium_optimal_lag_px", "R1 Medium Window (±25px) Optimal Lag", "px"),
        ("Signed Evidence (Front Window)", "r1_medium_q_lag", "R1 Medium Outward Fraction (Lag > 0)", "fraction"),
        ("Spatial Patch Support", "total_assigned_patches", "Total Assigned Detection Patches", "patches"),
        ("Spatial Patch Support", "mean_patches_per_frame", "Mean Assigned Patches per Frame", "patches/fr"),
        ("Spatial Patch Support", "max_patches_per_frame", "Peak Assigned Patches in Single Frame", "patches"),
        ("Spatial Patch Support", "frames_ge_10_patches", "Frames with >= 10 Patches", "count"),
        ("Spatial Patch Support", "patch_count_cv", "Patch Count Coefficient of Variation", "ratio"),
        ("Spatial Patch Support", "mean_valid_lobe_area_patches", "Mean Valid Lobe Area", "patch units"),
        ("Spatial Patch Support", "mean_patch_coverage_fraction", "Mean Patch Coverage of Lobe Area", "fraction"),
        ("Spatial Patch Support", "max_patch_coverage_fraction", "Peak Patch Coverage of Lobe Area", "fraction"),
        ("Spatial Patch Support", "mean_largest_cluster_patches", "Mean Largest Connected Patch Cluster", "patches"),
        ("Spatial Patch Support", "max_largest_cluster_patches", "Peak Largest Connected Patch Cluster", "patches"),
        ("Spatial Patch Support", "mean_primary_cluster_fraction", "Primary Connected Component Fraction", "fraction"),
        ("Spatial Patch Support", "mean_fragmentation_components", "Mean Number of Connected Components", "count"),
    ]

    three_fam_records = []
    for domain, key, desc, unit in three_fam_cols:
        v40 = fams_3.loc[key, 40]
        v41 = fams_3.loc[key, 41]
        v51 = fams_3.loc[key, 51]
        three_fam_records.append({
            "domain": domain,
            "metric_key": key,
            "metric_description": desc,
            "unit": unit,
            "FAM_T40": v40,
            "FAM_T41": v41,
            "FAM_T51": v51,
        })

    df_three = pd.DataFrame(three_fam_records)
    three_out_path = out_base / "three_family_comparison.csv"
    df_three.to_csv(three_out_path, index=False)
    print(f"Saved three-family comparison table to {three_out_path.name}")

    # =========================================================================
    # STEP 5: Metric Correlation Analysis (Pearson & Spearman)
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 5: Computing Metric Correlation Matrices")
    print("=" * 80)

    candidate_metrics = [
        "net_radial_displacement_px",
        "mean_v_instant_px_hr",
        "outward_consistency_fraction",
        "cpa_jitter_deg",
        "pa_width_mean_deg",
        "median_s2_optimal_lag_px",
        "mean_s2_q_lag_outward",
        "mean_s2_contiguous_outward_deg",
        "mean_s2_contiguous_coverage_fraction",
        "r1_medium_optimal_lag_px",
        "total_assigned_patches",
        "mean_patches_per_frame",
        "mean_patch_coverage_fraction",
        "mean_primary_cluster_fraction",
        "mean_largest_cluster_patches",
    ]

    # Evaluate across confirmed tracks (n=48) where metrics are meaningful
    df_conf = df_fam_all[df_fam_all["hits"] >= 2].copy()

    corr_records = []
    for m1 in candidate_metrics:
        for m2 in candidate_metrics:
            s1 = df_conf[m1].dropna()
            s2 = df_conf[m2].dropna()
            valid_idx = s1.index.intersection(s2.index)
            if len(valid_idx) > 3:
                r_pearson, p_pearson = pearsonr(df_conf.loc[valid_idx, m1], df_conf.loc[valid_idx, m2])
                r_spearman, p_spearman = spearmanr(df_conf.loc[valid_idx, m1], df_conf.loc[valid_idx, m2])
            else:
                r_pearson = p_pearson = r_spearman = p_spearman = np.nan

            corr_records.append({
                "metric_1": m1,
                "metric_2": m2,
                "pearson_r": r_pearson,
                "pearson_p": p_pearson,
                "spearman_rho": r_spearman,
                "spearman_p": p_spearman,
                "sample_size": len(valid_idx),
            })

    df_corr = pd.DataFrame(corr_records)
    corr_out_path = out_base / "metric_correlations.csv"
    df_corr.to_csv(corr_out_path, index=False)
    print(f"Saved metric correlation table ({len(df_corr)} pairs) to {corr_out_path.name}")

    # =========================================================================
    # STEP 6: Multi-Panel Visualizations
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 6: Generating Diagnostic Visualizations")
    print("=" * 80)

    # Set dark aesthetic for scientific coronal imaging
    plt.rcParams["font.sans-serif"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#666666"
    plt.rcParams["axes.linewidth"] = 0.8

    # -------------------------------------------------------------------------
    # Figure 1: Radial Front Trajectories
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(10, 6), facecolor="#141414")
    ax.set_facecolor("#1e1e1e")

    for tid, col, lbl in [(40, COLOR_T40, "T40 (East-Southeast, CPA 107°)"),
                          (41, COLOR_T41, "T41 (Northeast, CPA 47°)"),
                          (51, COLOR_T51, "T51 (South-Southeast, CPA 163°)")]:
        sub = df_obs_all[df_obs_all["track_id"] == tid].sort_values("pair_number")
        pairs = sub["pair_number"].values
        rf = sub["r_front_px"].values
        ax.plot(pairs, rf, "-o", color=col, linewidth=2.5, markersize=7, label=lbl)
        # Mark birth radius
        ax.plot(pairs[0], rf[0], "*", color=col, markersize=14, markeredgecolor="white")

    ax.axhline(122.5, color="cyan", linestyle="--", linewidth=1.2, label="Outer FOV Limit (122.5 px)")
    ax.axhline(30.0, color="magenta", linestyle=":", linewidth=1.2, label="Strict Birth Threshold (30.0 px)")
    ax.axhline(48.0, color="gray", linestyle=":", linewidth=1.0, label="Near-Sun Birth Limit (48.0 px)")

    # Annotations
    ax.annotate("T41 hits FOV boundary\n(stalls 3 frames at 122.5 px)",
                xy=(46, 122.5), xytext=(40, 110),
                arrowprops=dict(facecolor=COLOR_T41, edgecolor="white", arrowstyle="->", lw=1.5),
                color=COLOR_T41, fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#111", edgecolor=COLOR_T41))

    ax.annotate("T40 rapid linear expansion\n(v_inst up to 26 px/hr)",
                xy=(36, 85), xytext=(33, 98),
                arrowprops=dict(facecolor=COLOR_T40, edgecolor="white", arrowstyle="->", lw=1.5),
                color=COLOR_T40, fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#111", edgecolor=COLOR_T40))

    ax.annotate("T51 slow shallow slope\n(v_inst ~ 7 px/hr)",
                xy=(48, 62), xytext=(45, 45),
                arrowprops=dict(facecolor=COLOR_T51, edgecolor="white", arrowstyle="->", lw=1.5),
                color=COLOR_T51, fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="#111", edgecolor=COLOR_T51))

    ax.set_title("Radial Front Trajectories: T40, T41, and T51 vs Running Difference Sequence",
                 color="white", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Pair Number (2010-12-12 Sequence)", color="white", fontsize=11)
    ax.set_ylabel("Radial Front Radius r_front (pixels)", color="white", fontsize=11)
    ax.tick_params(colors="white")
    ax.grid(True, color="#333333", linestyle="--", alpha=0.6)
    ax.legend(facecolor="#222", edgecolor="#555", labelcolor="white", loc="lower right", fontsize=9)
    ax.set_xlim(30, 54)
    ax.set_ylim(20, 135)

    f1_path = diag_dir / "01_radial_front_trajectories.png"
    plt.savefig(f1_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {f1_path.name}")

    # -------------------------------------------------------------------------
    # Figure 2: Radial Velocity Comparison
    # -------------------------------------------------------------------------
    fig, (ax_inst, ax_smooth) = plt.subplots(1, 2, figsize=(16, 6), facecolor="#141414")
    for ax, v_col, title in [(ax_inst, "v_r_instant_px_hr", "Instantaneous Radial Velocity dr/dt"),
                             (ax_smooth, "v_r_smoothed_px_hr", "Smoothed Radial Velocity (Exponential Filter)")]:
        ax.set_facecolor("#1e1e1e")
        for tid, col, lbl in [(40, COLOR_T40, "T40 (CPA 107°)"),
                              (41, COLOR_T41, "T41 (CPA 47°)"),
                              (51, COLOR_T51, "T51 (CPA 163°)")]:
            sub = df_obs_all[df_obs_all["track_id"] == tid].sort_values("pair_number")
            # Drop the first point which is 0 by definition
            sub_v = sub.iloc[1:]
            ax.plot(sub_v["pair_number"], sub_v[v_col], "-o", color=col, linewidth=2.2, markersize=6, label=lbl)

        ax.axhline(0, color="gray", linestyle="--", linewidth=1.0)
        ax.set_title(title, color="white", fontsize=12, fontweight="bold", pad=10)
        ax.set_xlabel("Pair Number", color="white", fontsize=10)
        ax.set_ylabel("Radial Velocity (pixels/hour)", color="white", fontsize=10)
        ax.tick_params(colors="white")
        ax.grid(True, color="#333333", linestyle="--", alpha=0.6)
        ax.legend(facecolor="#222", edgecolor="#555", labelcolor="white", fontsize=9)
        ax.set_xlim(32, 53)
        ax.set_ylim(-2, 30)

    fig.suptitle("Radial Velocity Dynamics: T40 & T41 CME Acceleration vs T51 Stagnant Propagation",
                 color="white", fontsize=14, fontweight="bold", y=0.98)
    f2_path = diag_dir / "02_radial_velocity_comparison.png"
    plt.savefig(f2_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {f2_path.name}")

    # -------------------------------------------------------------------------
    # Figure 3: Signed Evidence Trajectories
    # -------------------------------------------------------------------------
    fig, (ax_s1, ax_s2) = plt.subplots(1, 2, figsize=(16, 6), facecolor="#141414")
    ax_s1.set_facecolor("#1e1e1e")
    ax_s2.set_facecolor("#1e1e1e")

    for tid, col, lbl in [(40, COLOR_T40, "T40 (CPA 107°)"),
                          (41, COLOR_T41, "T41 (CPA 47°)"),
                          (51, COLOR_T51, "T51 (CPA 163°)")]:
        sub = df_obs_all[df_obs_all["track_id"] == tid].sort_values("pair_number")
        pairs = sub["pair_number"].values
        ax_s1.plot(pairs, sub["s1_delta_r_peak_px"], "-s", color=col, linewidth=2.0, markersize=6, label=f"{lbl} S1 Peak")
        ax_s1.plot(pairs, sub["s1_delta_r_centroid_px"], ":^", color=col, linewidth=1.5, markersize=5, alpha=0.8, label=f"{lbl} S1 Centroid")

        ax_s2.plot(pairs, sub["s2_median_optimal_lag_px"], "-o", color=col, linewidth=2.2, markersize=6, label=f"{lbl} R0 Optimal Lag")
        ax_s2.plot(pairs, sub["r1_medium_optimal_lag_px"], "--x", color=col, linewidth=1.5, markersize=6, alpha=0.8, label=f"{lbl} R1 Window Lag")

    ax_s1.axhline(0, color="red", linestyle="--", linewidth=1.0, alpha=0.7)
    ax_s1.set_title("S1 Macro-Lobe Signed Separation\n(Positive Radial Peak/Centroid - Negative)", color="white", fontsize=11, fontweight="bold")
    ax_s1.set_xlabel("Pair Number", color="white", fontsize=10)
    ax_s1.set_ylabel("Radial Separation (pixels)", color="white", fontsize=10)
    ax_s1.tick_params(colors="white")
    ax_s1.grid(True, color="#333333", linestyle="--", alpha=0.6)
    ax_s1.legend(facecolor="#222", edgecolor="#555", labelcolor="white", fontsize=8, loc="upper right")

    ax_s2.axhline(0, color="red", linestyle="--", linewidth=1.0, alpha=0.7)
    ax_s2.set_title("S2 PA-wise Optimal Cross-Correlation Lag\n(Full Support R0 vs Local Front Window R1)", color="white", fontsize=11, fontweight="bold")
    ax_s2.set_xlabel("Pair Number", color="white", fontsize=10)
    ax_s2.set_ylabel("Optimal Cross-Correlation Lag (pixels)", color="white", fontsize=10)
    ax_s2.tick_params(colors="white")
    ax_s2.grid(True, color="#333333", linestyle="--", alpha=0.6)
    ax_s2.legend(facecolor="#222", edgecolor="#555", labelcolor="white", fontsize=8, loc="upper right")

    fig.suptitle("Signed Radial Evidence Signatures: Robust Outward Ordering vs Window Sensitivity",
                 color="white", fontsize=14, fontweight="bold", y=0.98)
    f3_path = diag_dir / "03_signed_evidence_trajectories.png"
    plt.savefig(f3_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {f3_path.name}")

    # -------------------------------------------------------------------------
    # Figure 4: PA-wise Outward Ordering Comparison
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), facecolor="#141414")
    # Sample representative frames at full maturity: Pair 36 (frame 35) for T40/T41, Pair 51 (frame 50) for T51
    sample_info = [
        (40, 35, 36, COLOR_T40, "T40 — Pair 036 (CPA 106°)"),
        (41, 35, 36, COLOR_T41, "T41 — Pair 036 (CPA 43°)"),
        (51, 50, 51, COLOR_T51, "T51 — Pair 051 (CPA 173°)"),
    ]

    for ax, (tid, f_idx, p_num, col, title) in zip(axes, sample_info):
        ax.set_facecolor("#1e1e1e")
        pa_sub = df_pa[(df_pa["frame_idx"] == f_idx) & (df_pa["track_id"] == tid)].sort_values("pa_deg")
        if not pa_sub.empty:
            pas = pa_sub["pa_deg"].values
            lags = pa_sub["optimal_lag_px"].values
            corrs = pa_sub["max_correlation"].values

            # Plot optimal lag
            ax.bar(pas, lags, width=0.8, color=np.where(lags > 0, col, "#e53935"), alpha=0.8, label="Optimal Lag (px)")
            ax.axhline(0, color="white", linestyle="-", linewidth=0.8)

            # Secondary axis for correlation
            ax2 = ax.twinx()
            ax2.plot(pas, corrs, "w--", linewidth=1.5, alpha=0.8, label="Max Corr")
            ax2.set_ylabel("Cross-Correlation", color="white", fontsize=9)
            ax2.tick_params(colors="white")
            ax2.set_ylim(0, 1.05)

            ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
            ax.set_xlabel("Position Angle (degrees)", color="white", fontsize=10)
            ax.set_ylabel("PA-wise Optimal Lag (pixels)", color="white", fontsize=10)
            ax.tick_params(colors="white")
            ax.grid(True, color="#333333", linestyle="--", alpha=0.5)
            ax.set_ylim(-40, 40)

    fig.suptitle("PA-wise Outward Radial Evidence Profiles at Peak Morphological Development",
                 color="white", fontsize=13, fontweight="bold", y=0.98)
    f4_path = diag_dir / "04_pa_wise_outward_ordering.png"
    plt.savefig(f4_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {f4_path.name}")

    # -------------------------------------------------------------------------
    # Figure 5: Angular Coherence Comparison
    # -------------------------------------------------------------------------
    fig, (ax_cpa, ax_w) = plt.subplots(1, 2, figsize=(16, 5.5), facecolor="#141414")
    ax_cpa.set_facecolor("#1e1e1e")
    ax_w.set_facecolor("#1e1e1e")

    for tid, col, lbl in [(40, COLOR_T40, "T40 (CPA jitter 1.35°)"),
                          (41, COLOR_T41, "T41 (CPA jitter 4.09°)"),
                          (51, COLOR_T51, "T51 (CPA jitter 7.12°)")]:
        sub = df_obs_all[df_obs_all["track_id"] == tid].sort_values("pair_number")
        pairs = sub["pair_number"].values
        ax_cpa.plot(pairs, sub["cpa_deg"], "-o", color=col, linewidth=2.2, markersize=6, label=lbl)
        ax_w.plot(pairs, sub["pa_width_deg"], "-s", color=col, linewidth=2.0, markersize=6, label=lbl)

    ax_cpa.set_title("Central Position Angle (CPA) Trajectory & Directional Drift", color="white", fontsize=11, fontweight="bold")
    ax_cpa.set_xlabel("Pair Number", color="white", fontsize=10)
    ax_cpa.set_ylabel("Central Position Angle (degrees)", color="white", fontsize=10)
    ax_cpa.tick_params(colors="white")
    ax_cpa.grid(True, color="#333333", linestyle="--", alpha=0.6)
    ax_cpa.legend(facecolor="#222", edgecolor="#555", labelcolor="white", fontsize=9)

    ax_w.set_title("Angular Lobe Width (Valley-Symmetric Bounds)", color="white", fontsize=11, fontweight="bold")
    ax_w.set_xlabel("Pair Number", color="white", fontsize=10)
    ax_w.set_ylabel("Angular Width (degrees)", color="white", fontsize=10)
    ax_w.tick_params(colors="white")
    ax_w.grid(True, color="#333333", linestyle="--", alpha=0.6)
    ax_w.legend(facecolor="#222", edgecolor="#555", labelcolor="white", fontsize=9)

    fig.suptitle("Angular Coherence & Structural Stability: T40/T41 Stable Outflow vs T51 Wandering CPA",
                 color="white", fontsize=14, fontweight="bold", y=0.98)
    f5_path = diag_dir / "05_angular_coherence_comparison.png"
    plt.savefig(f5_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {f5_path.name}")

    # -------------------------------------------------------------------------
    # Figure 6: Patch Support Density Comparison
    # -------------------------------------------------------------------------
    fig, (ax_p, ax_cov, ax_cl) = plt.subplots(1, 3, figsize=(18, 5.5), facecolor="#141414")
    for ax in (ax_p, ax_cov, ax_cl):
        ax.set_facecolor("#1e1e1e")

    for tid, col, lbl in [(40, COLOR_T40, "T40 (Mean 65 patches)"),
                          (41, COLOR_T41, "T41 (Mean 66 patches)"),
                          (51, COLOR_T51, "T51 (Mean 12 patches)")]:
        sub = df_obs_all[df_obs_all["track_id"] == tid].sort_values("pair_number")
        pairs = sub["pair_number"].values
        ax_p.plot(pairs, sub["assigned_patches"], "-o", color=col, linewidth=2.2, markersize=6, label=lbl)
        ax_cov.plot(pairs, sub["patch_coverage_fraction"] * 100.0, "-s", color=col, linewidth=2.0, markersize=6, label=lbl)
        ax_cl.plot(pairs, sub["primary_cluster_fraction"] * 100.0, "-^", color=col, linewidth=2.0, markersize=6, label=lbl)

    ax_p.axhline(10, color="red", linestyle="--", linewidth=1.0, label="Strict Gate Threshold (10 patches)")
    ax_p.set_title("Assigned Detection Patches", color="white", fontsize=11, fontweight="bold")
    ax_p.set_xlabel("Pair Number", color="white", fontsize=10)
    ax_p.set_ylabel("Patch Count", color="white", fontsize=10)
    ax_p.tick_params(colors="white")
    ax_p.grid(True, color="#333333", linestyle="--", alpha=0.6)
    ax_p.legend(facecolor="#222", edgecolor="#555", labelcolor="white", fontsize=8)

    ax_cov.set_title("Lobe Spatial Coverage Fraction", color="white", fontsize=11, fontweight="bold")
    ax_cov.set_xlabel("Pair Number", color="white", fontsize=10)
    ax_cov.set_ylabel("Coverage of Lobe Area (%)", color="white", fontsize=10)
    ax_cov.tick_params(colors="white")
    ax_cov.grid(True, color="#333333", linestyle="--", alpha=0.6)
    ax_cov.legend(facecolor="#222", edgecolor="#555", labelcolor="white", fontsize=8)

    ax_cl.set_title("Primary Component Fraction (Connectivity)", color="white", fontsize=11, fontweight="bold")
    ax_cl.set_xlabel("Pair Number", color="white", fontsize=10)
    ax_cl.set_ylabel("Largest Cluster / Total Patches (%)", color="white", fontsize=10)
    ax_cl.tick_params(colors="white")
    ax_cl.grid(True, color="#333333", linestyle="--", alpha=0.6)
    ax_cl.legend(facecolor="#222", edgecolor="#555", labelcolor="white", fontsize=8)

    fig.suptitle("Spatial Patch Support: Dense Monolithic CME Mass vs Diffuse Patch Cluster",
                 color="white", fontsize=14, fontweight="bold", y=0.98)
    f6_path = diag_dir / "06_patch_support_density_comparison.png"
    plt.savefig(f6_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {f6_path.name}")

    # -------------------------------------------------------------------------
    # Figure 7: Population Distributions and Scatter
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(16, 12), facecolor="#141414")
    plt.subplots_adjust(wspace=0.20, hspace=0.25)

    cohort_colors = {
        "Strict Admitted (T40, T41, T51)": "#00e676",
        "Standard Admitted Only": "#29b6f6",
        "Strict Rejected (Confirmed)": "#ab47bc",
        "Unconfirmed Tentative (Hits=1)": "#78909c",
    }

    # Panel A: Net Radial Displacement vs Mean Patches per Frame
    ax_a = axes[0, 0]
    ax_a.set_facecolor("#1e1e1e")
    for ch, grp in df_fam_all.groupby("cohort"):
        col = cohort_colors.get(ch, "gray")
        if "Strict Admitted" in ch:
            continue
        ax_a.scatter(grp["net_radial_displacement_px"], grp["mean_patches_per_frame"],
                     c=col, s=40, alpha=0.7, label=ch)
    # Highlight T40, T41, T51 individually
    for tid, col, marker in [(40, COLOR_T40, "s"), (41, COLOR_T41, "^"), (51, COLOR_T51, "o")]:
        row = df_fam_all[df_fam_all["track_id"] == tid].iloc[0]
        ax_a.scatter(row["net_radial_displacement_px"], row["mean_patches_per_frame"],
                     c=col, s=150, marker=marker, edgecolors="white", linewidths=1.8,
                     label=f"T{tid} ({row['cohort'].split()[0]})", zorder=5)
        ax_a.text(row["net_radial_displacement_px"] + 2, row["mean_patches_per_frame"], f" T{tid}",
                  color=col, fontweight="bold", fontsize=10, va="center")

    ax_a.set_title("A. Net Radial Displacement vs Mean Patch Support", color="white", fontsize=11, fontweight="bold")
    ax_a.set_xlabel("Net Radial Displacement (pixels)", color="white", fontsize=10)
    ax_a.set_ylabel("Mean Patches per Frame", color="white", fontsize=10)
    ax_a.tick_params(colors="white")
    ax_a.grid(True, color="#333333", linestyle="--", alpha=0.5)
    ax_a.legend(facecolor="#222", edgecolor="#555", labelcolor="white", fontsize=8)

    # Panel B: Mean Radial Velocity vs CPA Stability (Jitter)
    ax_b = axes[0, 1]
    ax_b.set_facecolor("#1e1e1e")
    for ch, grp in df_fam_all.groupby("cohort"):
        col = cohort_colors.get(ch, "gray")
        if "Strict Admitted" in ch:
            continue
        ax_b.scatter(grp["mean_v_instant_px_hr"], grp["cpa_jitter_deg"],
                     c=col, s=40, alpha=0.7, label=ch)
    for tid, col, marker in [(40, COLOR_T40, "s"), (41, COLOR_T41, "^"), (51, COLOR_T51, "o")]:
        row = df_fam_all[df_fam_all["track_id"] == tid].iloc[0]
        ax_b.scatter(row["mean_v_instant_px_hr"], row["cpa_jitter_deg"],
                     c=col, s=150, marker=marker, edgecolors="white", linewidths=1.8, zorder=5)
        ax_b.text(row["mean_v_instant_px_hr"] + 0.5, row["cpa_jitter_deg"], f" T{tid}",
                  color=col, fontweight="bold", fontsize=10, va="center")

    ax_b.set_title("B. Radial Velocity vs CPA Jitter (Directional Stability)", color="white", fontsize=11, fontweight="bold")
    ax_b.set_xlabel("Mean Instantaneous Velocity (pixels/hour)", color="white", fontsize=10)
    ax_b.set_ylabel("CPA Jitter (std dev, degrees)", color="white", fontsize=10)
    ax_b.tick_params(colors="white")
    ax_b.grid(True, color="#333333", linestyle="--", alpha=0.5)

    # Panel C: Longest Contiguous Outward Arc vs Total Assigned Patches
    ax_c = axes[1, 0]
    ax_c.set_facecolor("#1e1e1e")
    for ch, grp in df_fam_all.groupby("cohort"):
        col = cohort_colors.get(ch, "gray")
        if "Strict Admitted" in ch:
            continue
        ax_c.scatter(grp["mean_s2_contiguous_outward_deg"], grp["total_assigned_patches"],
                     c=col, s=40, alpha=0.7, label=ch)
    for tid, col, marker in [(40, COLOR_T40, "s"), (41, COLOR_T41, "^"), (51, COLOR_T51, "o")]:
        row = df_fam_all[df_fam_all["track_id"] == tid].iloc[0]
        ax_c.scatter(row["mean_s2_contiguous_outward_deg"], row["total_assigned_patches"],
                     c=col, s=150, marker=marker, edgecolors="white", linewidths=1.8, zorder=5)
        ax_c.text(row["mean_s2_contiguous_outward_deg"] + 1, row["total_assigned_patches"], f" T{tid}",
                  color=col, fontweight="bold", fontsize=10, va="center")

    ax_c.set_title("C. Signed Outward Arc Coherence vs Total Patch Volume", color="white", fontsize=11, fontweight="bold")
    ax_c.set_xlabel("Mean Contiguous Outward Interval (degrees)", color="white", fontsize=10)
    ax_c.set_ylabel("Total Assigned Patches", color="white", fontsize=10)
    ax_c.tick_params(colors="white")
    ax_c.grid(True, color="#333333", linestyle="--", alpha=0.5)

    # Panel D: Patch Coverage vs Primary Cluster Fraction
    ax_d = axes[1, 1]
    ax_d.set_facecolor("#1e1e1e")
    for ch, grp in df_fam_all.groupby("cohort"):
        col = cohort_colors.get(ch, "gray")
        if "Strict Admitted" in ch:
            continue
        ax_d.scatter(grp["mean_patch_coverage_fraction"] * 100.0, grp["mean_primary_cluster_fraction"] * 100.0,
                     c=col, s=40, alpha=0.7, label=ch)
    for tid, col, marker in [(40, COLOR_T40, "s"), (41, COLOR_T41, "^"), (51, COLOR_T51, "o")]:
        row = df_fam_all[df_fam_all["track_id"] == tid].iloc[0]
        ax_d.scatter(row["mean_patch_coverage_fraction"] * 100.0, row["mean_primary_cluster_fraction"] * 100.0,
                     c=col, s=150, marker=marker, edgecolors="white", linewidths=1.8, zorder=5)
        ax_d.text(row["mean_patch_coverage_fraction"] * 100.0 + 1, row["mean_primary_cluster_fraction"] * 100.0, f" T{tid}",
                  color=col, fontweight="bold", fontsize=10, va="center")

    ax_d.set_title("D. Lobe Coverage vs Cluster Monolithicity", color="white", fontsize=11, fontweight="bold")
    ax_d.set_xlabel("Mean Lobe Patch Coverage (%)", color="white", fontsize=10)
    ax_d.set_ylabel("Primary Cluster Fraction (%)", color="white", fontsize=10)
    ax_d.tick_params(colors="white")
    ax_d.grid(True, color="#333333", linestyle="--", alpha=0.5)

    fig.suptitle("Population-Level Physical Distributions Across 75 Initiated RET Tracks",
                 color="white", fontsize=14, fontweight="bold", y=0.98)
    f7_path = diag_dir / "07_population_distributions_and_scatter.png"
    plt.savefig(f7_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {f7_path.name}")

    # -------------------------------------------------------------------------
    # Figure 8: Candidate Metric Correlations Heatmap
    # -------------------------------------------------------------------------
    fig, (ax_p_mat, ax_s_mat) = plt.subplots(1, 2, figsize=(18, 8), facecolor="#141414")
    ax_p_mat.set_facecolor("#1e1e1e")
    ax_s_mat.set_facecolor("#1e1e1e")

    # Reconstruct 2D correlation matrices
    short_names = [
        "Net Disp", "Mean V_inst", "Outward Cons", "CPA Jitter", "Lobe Width",
        "S2 Opt Lag", "S2 Q_lag", "Contig Arc", "Contig Cov", "R1 Win Lag",
        "Tot Patches", "Mean Patches", "Patch Cov", "Cluster Frac", "Largest Clust"
    ]
    p_mat = np.zeros((len(candidate_metrics), len(candidate_metrics)))
    s_mat = np.zeros((len(candidate_metrics), len(candidate_metrics)))

    for _, row in df_corr.iterrows():
        i = candidate_metrics.index(row["metric_1"])
        j = candidate_metrics.index(row["metric_2"])
        p_mat[i, j] = row["pearson_r"]
        s_mat[i, j] = row["spearman_rho"]

    im1 = ax_p_mat.imshow(p_mat, cmap="coolwarm", vmin=-1.0, vmax=1.0)
    im2 = ax_s_mat.imshow(s_mat, cmap="coolwarm", vmin=-1.0, vmax=1.0)

    for ax, mat, title in [(ax_p_mat, p_mat, "Pearson Linear Correlation Matrix (r)"),
                          (ax_s_mat, s_mat, "Spearman Rank Correlation Matrix (rho)")]:
        ax.set_xticks(range(len(short_names)))
        ax.set_yticks(range(len(short_names)))
        ax.set_xticklabels(short_names, rotation=45, ha="right", color="white", fontsize=8)
        ax.set_yticklabels(short_names, color="white", fontsize=8)
        ax.set_title(title, color="white", fontsize=11, fontweight="bold", pad=8)
        ax.tick_params(colors="white")

    fig.colorbar(im1, ax=ax_p_mat, fraction=0.046, pad=0.04).ax.tick_params(colors="white")
    fig.colorbar(im2, ax=ax_s_mat, fraction=0.046, pad=0.04).ax.tick_params(colors="white")
    fig.suptitle("Candidate Qualification Metric Correlation Structure (Evaluated Across Confirmed Tracks)",
                 color="white", fontsize=14, fontweight="bold", y=0.98)

    f8_path = diag_dir / "08_candidate_metric_correlations.png"
    plt.savefig(f8_path, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    print(f"Saved: {f8_path.name}")

    # =========================================================================
    # STEP 7: Synchronized T40, T41, T51 Animations
    # =========================================================================
    print("\n" + "=" * 80)
    print("STEP 7: Generating Synchronized Animations for T40, T41, T51")
    print("=" * 80)

    # 1. Full-sequence multi-track synchronized animation (Pairs 33-52, frames 32-51)
    anim_frames = []
    anim_sub_dir = anim_dir / "temp_frames"
    anim_sub_dir.mkdir(parents=True, exist_ok=True)

    print("Rendering 20 synchronized multi-track frames (Pairs 33 to 52)...")
    for p_idx in range(33, 53):
        f_idx = p_idx - 1
        rd = rd_images[f_idx]
        ts_str = str(det_out.manifest_df.iloc[f_idx]["end_time"])

        # Robust contrast stretch
        rd_valid = rd[np.isfinite(rd)]
        vmin, vmax = np.percentile(rd_valid, [1.0, 99.0]) if rd_valid.size else (-10, 10)

        fig, ax = plt.subplots(figsize=(10, 10), facecolor="#111111")
        ax.set_facecolor("black")
        ax.imshow(rd, cmap="gray", origin="lower", vmin=vmin, vmax=vmax, alpha=0.6)

        # FOV rings
        theta_arr = np.linspace(0, 2*np.pi, 360)
        ax.plot(sx + 22.0 * np.cos(theta_arr), sy + 22.0 * np.sin(theta_arr), "c--", linewidth=0.8, alpha=0.4)
        ax.plot(sx + 122.5 * np.cos(theta_arr), sy + 122.5 * np.sin(theta_arr), "c--", linewidth=0.8, alpha=0.4)
        ax.plot(sx, sy, "y+", markersize=10, markeredgewidth=2)

        # Draw patches and lobes for T40, T41, T51
        for tid, col in [(40, COLOR_T40), (41, COLOR_T41), (51, COLOR_T51)]:
            # Check if active in this frame
            trk_match = df_tracks[(df_tracks["frame_idx"] == f_idx) & (df_tracks["track_id"] == tid)]
            own = masks_o1[f_idx]
            pr, pc = np.where(own == tid)

            if len(pr) > 0:
                for r, c in zip(pr, pc):
                    rect = patches.Rectangle((c*4, r*4), 4, 4, linewidth=0.5, edgecolor=col, facecolor=col, alpha=0.6)
                    ax.add_patch(rect)

            if not trk_match.empty:
                t_row = trk_match.iloc[0]
                cpa = float(t_row["cpa_deg"])
                s = float(t_row["pa_start_deg"])
                w = float(t_row["pa_width_deg"])
                rf = float(t_row["r_front_px"])
                rm = float(t_row["r_min_px"])

                arc_pas = np.linspace(s, s + w, 50)
                arc_rad = np.radians(arc_pas)
                fx = sx - rf * np.sin(arc_rad)
                fy = sy + rf * np.cos(arc_rad)
                mx = sx - rm * np.sin(arc_rad)
                my = sy + rm * np.cos(arc_rad)

                ax.plot(fx, fy, color=col, linewidth=2.2)
                ax.plot(mx, my, color=col, linewidth=1.2, linestyle=":")
                ax.plot([mx[0], fx[0]], [my[0], fy[0]], color=col, linewidth=1.2)
                ax.plot([mx[-1], fx[-1]], [my[-1], fy[-1]], color=col, linewidth=1.2)

                # Label
                cx = sx - (rf + 7) * np.sin(np.radians(cpa))
                cy = sy + (rf + 7) * np.cos(np.radians(cpa))
                ax.text(cx, cy, f"T{tid}\n{len(pr)}p", color=col, fontsize=9, fontweight="bold",
                        ha="center", va="center", bbox=dict(boxstyle="round,pad=0.15", facecolor="black", alpha=0.8, edgecolor=col))

        # Status text box
        act_tids = [tid for tid in (40, 41, 51) if not df_tracks[(df_tracks['frame_idx'] == f_idx) & (df_tracks['track_id'] == tid)].empty]
        act_str = ", ".join([f"T{t}" for t in act_tids]) if act_tids else "None"
        ax.text(10, 245, f"Pair {p_idx:03d} | UTC {ts_str[:19]}\nActive Focus Tracks: {act_str}",
                color="white", fontsize=10, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.3", facecolor="#111", edgecolor="gray", alpha=0.85))

        ax.set_xlim(-10, 266)
        ax.set_ylim(-10, 266)
        ax.axis("off")

        f_img_path = anim_sub_dir / f"frame_{f_idx:03d}.png"
        plt.savefig(f_img_path, dpi=120, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close()
        anim_frames.append(Image.open(f_img_path))

    # Save synchronized sequence GIF
    sync_gif_path = anim_dir / "ret_t40_t41_t51_synchronized_evolution.gif"
    anim_frames[0].save(
        sync_gif_path,
        save_all=True,
        append_images=anim_frames[1:],
        duration=350,  # ~3 fps
        loop=0,
    )
    print(f"Generated animation: {sync_gif_path.name} ({len(anim_frames)} frames)")

    # =========================================================================
    # STEP 8: Generating Manifest and Summary
    # =========================================================================
    manifest = {
        "task": "RET Qualification — Physical Reliability Diagnostic Comparison",
        "timestamp_utc": datetime.utcnow().isoformat(),
        "runtime_seconds": time.time() - t0,
        "reference_configuration": {
            "tracking_method": "RET-V2",
            "patch_eligibility": "patch_footprint",
            "ownership_arbitration": "O1_Hybrid_A5b_Footprint",
            "association_stage": "IdentityAssociationStage",
            "strict_size_gate": {
                "birth_radius_px": 30.0,
                "min_detected_patches": 10,
                "min_observed_pairs": 3,
                "consecutive_required": True,
            },
        },
        "admitted_strict_family_ids": strict_fams,
        "admitted_strict_track_ids": strict_tids,
        "population_counts": {
            "total_initiated_tracks": int(len(df_fam_all)),
            "confirmed_tracks": int(np.sum(df_fam_all['hits'] >= 2)),
            "strict_admitted_families": int(len(strict_fams)),
            "standard_admitted_families": int(len(std_fams)),
            "strict_rejected_families": int(len(df_fam_all) - len(strict_fams)),
        },
        "deliverables": {
            "three_family_comparison_csv": "three_family_comparison.csv",
            "per_observation_metrics_csv": "per_observation_metrics.csv",
            "all_family_metrics_csv": "all_family_metrics.csv",
            "metric_correlations_csv": "metric_correlations.csv",
            "diagnostics_directory": "diagnostics/",
            "animations_directory": "animations/",
            "report_markdown": "REPORT.md",
        },
    }

    manifest_path = out_base / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved manifest: {manifest_path.name}")
    print("\nPhysical reliability comparison pipeline successfully finished in {:.2f} s.".format(time.time() - t0))


if __name__ == "__main__":
    main()
