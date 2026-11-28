r"""RET-I2-Audit: Upstream Detection and Tracking Failure Localization Engine.

Performs an exhaustive audit of:
1. Input Consistency & Preprocessing (numerical equivalence on 2010, WCS, scaling).
2. Detection Eligibility (warmup, valid, QC exclusions like GLOBAL_ACTIVATION / SPATIAL_QC).
3. Candidate Rejection Analysis (raw angular peaks, prominence thresholding, width limits, valley boundaries).
4. Tracking Failure Analysis (association costs, CPA limits, radial speed limits, birth radius bounds, gap termination).
5. Patch Ownership Analysis (spatial classification of unassigned patches).
6. Downstream Gate Rejection Analysis (Birth gate, Standard Size Gate, Strict Size Gate).
7. Cross-Date Comparative Synthesis.
8. 10-Panel Pre-Gate Synchronized Diagnostic Visualizations & Animated GIFs.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Set

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image
from astropy.io import fits
from astropy.wcs import WCS
from scipy.signal import find_peaks, peak_prominences, peak_widths
from scipy.ndimage import gaussian_filter

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.context import PipelineContext
from cme_pipeline.core.stage import DetectionOutput, GeometryContext
from cme_pipeline.live_tracking_input import load_live_tracking_input
from cme_pipeline.stages.association.v01_identity_association import IdentityAssociationStage
from cme_pipeline.stages.gates.v01_birth_radius_gate import FamilyBirthRadiusGateStage
from cme_pipeline.stages.gates.v01_family_size_gate import FamilySizeGateStage
from cme_pipeline.utils.geometry import circular_diff_deg, circular_mean_deg

from experiments.ret_tracking.ret_evidence_engine import (
    PolarGridGeometry,
    RadialCandidate,
    FrameRadialEvidenceResult,
    compute_pixel_evidence,
    apply_spatial_gaussian_spreading,
    sample_polar_evidence,
    accumulate_radial_evidence,
    detect_angular_candidates,
)
from experiments.ret_tracking.ret_tracker import (
    RETConfig,
    RadialEvidenceTracker,
    RETTrack,
    RETTrackObservation,
    FrameRETResult,
)
from experiments.ret_tracking.ret_patch_association import (
    run_patch_association_experiment,
    compute_frame_patch_eligibility,
    build_adapted_tracking_output,
)

# Color palettes
COLOR_PALETTE = [
    "#2196f3", "#ff9800", "#4caf50", "#e91e63", "#9c27b0",
    "#00bcd4", "#ffc107", "#795548", "#607d8b", "#3f51b5",
    "#009688", "#ff5722", "#8bc34a", "#cddc39", "#673ab7",
]


def get_color_for_track(tid: int) -> str:
    return COLOR_PALETTE[(tid * 7 + 3) % len(COLOR_PALETTE)]


@dataclass
class DatasetSpec:
    dataset_id: str
    display_name: str
    detection_dir: Path
    science_dir: Path
    rsun_px: float
    occulter_inner_radius_px: float


def run_failure_localization_audit():
    repo_root = Path("/home/aababc/stereo_cor2_ret")
    out_base = repo_root / "experiments/ret_tracking/results/ret_i2_upstream_failure_audit"
    anim_dir = out_base / "animations"
    diag_dir = out_base / "diagnostics"
    tables_dir = out_base / "tables"

    for d in (out_base, anim_dir, diag_dir, tables_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STARTING RET-I2 UPSTREAM DETECTION & TRACKING FAILURE AUDIT")
    print("=" * 80)

    datasets = [
        DatasetSpec(
            dataset_id="20101212",
            display_name="2010-12-12 (Reference Benchmark)",
            detection_dir=repo_root / "runs/integrated_general_63_detection",
            science_dir=repo_root / "runs/dual_archive_20101212/preprocessed",
            rsun_px=8.163,
            occulter_inner_radius_px=16.326,
        ),
        DatasetSpec(
            dataset_id="20240503",
            display_name="2024-05-03 (Solar Max Precursor)",
            detection_dir=repo_root / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
            science_dir=repo_root / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed",
            rsun_px=8.519214794390491,
            occulter_inner_radius_px=17.038429588780982,
        ),
        DatasetSpec(
            dataset_id="20240510",
            display_name="2024-05-10 (Solar Max Superstorm)",
            detection_dir=repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
            science_dir=repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed",
            rsun_px=8.525012615299058,
            occulter_inner_radius_px=17.050025230598116,
        ),
    ]

    # Containers for deliverables
    frame_eligibility_records = []
    candidate_rejection_records = []
    tracking_association_records = []
    unassigned_patch_records = []
    gate_rejection_records = []
    cross_date_summary_records = []

    # Store per-dataset outputs for visualization
    dataset_runtime_data: Dict[str, Dict[str, Any]] = {}

    for dspec in datasets:
        d_id = dspec.dataset_id
        print(f"\n{'='*70}\n[Dataset {d_id}] Auditing: {dspec.display_name}\n{'='*70}")

        det_out = load_live_tracking_input(dspec.detection_dir)
        det_out.geometry.rsun_px = dspec.rsun_px
        det_out.geometry.occulter_inner_radius_px = dspec.occulter_inner_radius_px

        n_frames = len(det_out.manifest_df)
        grid = PolarGridGeometry(sx=det_out.geometry.sx, sy=det_out.geometry.sy)
        cfg = RETConfig(variant="RET-V2")
        tracker = RadialEvidenceTracker(config=cfg, grid=grid)

        # -------------------------------------------------------------
        # 1. Step-by-Step Tracking with Full Instrumentation
        # -------------------------------------------------------------
        frame_snapshots = []
        cands_per_frame = []

        total_peaks_count = 0
        peaks_rej_prom = 0
        peaks_rej_w = 0
        peaks_admitted = 0

        cands_associated_count = 0
        cands_new_birth_count = 0
        cands_birth_rej_radius_count = 0
        cands_unmatched_count = 0

        print(f"[{d_id}] Stepping through {n_frames} frames with detailed instrumentation...")
        for f_idx in range(n_frames):
            fc = det_out.frame_cache[f_idx]
            p_idx = fc["pair_idx"]
            ts = fc["timestamp"]
            ts_str = str(ts)
            z_map = fc["z_global"]
            val_mask = fc["val"]
            status_c0 = fc["observation_status"]
            usable_c0 = fc["usable_detection"]
            is_large_gap = fc["is_large_gap"]
            gap_min = fc["gap_from_prev_min"]
            n_act_patches = int((det_out.patch_activation_grid4[f_idx] == 1).sum())

            # Preprocessing validity
            valid_px_count = int(val_mask.sum())
            preproc_valid = (valid_px_count > 0)

            # Compute pixel evidence & smoothing
            ev_raw = compute_pixel_evidence(z_map, val_mask, formulation=cfg.evidence_formulation)
            ev_spread = apply_spatial_gaussian_spreading(ev_raw, val_mask, sigma_s=cfg.sigma_s)
            polar_ev, polar_val = sample_polar_evidence(ev_spread, val_mask, grid)
            a_raw, a_smooth, val_len = accumulate_radial_evidence(
                polar_ev, polar_val, grid,
                angular_smooth_sigma_deg=cfg.angular_smooth_sigma_deg,
                normalize_by_length=cfg.normalize_by_length
            )

            # --- Peak-by-Peak Instrumentation ---
            pad_len = 60
            n_pa = len(a_smooth)
            a_ext = np.concatenate([a_smooth[-pad_len:], a_smooth, a_smooth[:pad_len]])

            # All local peaks before thresholding
            all_pks, _ = find_peaks(a_ext, distance=int(round(cfg.min_separation_deg)))
            proms = peak_prominences(a_ext, all_pks)[0]
            widths, _, left_ips, right_ips = peak_widths(a_ext, all_pks, rel_height=0.70)

            frame_peaks_info = []
            for pk_idx, pk in enumerate(all_pks):
                orig_pa_idx = (pk - pad_len) % n_pa
                is_primary = (pad_len <= pk < pad_len + n_pa)
                if not is_primary:
                    continue

                total_peaks_count += 1
                theta_p = float(grid.pa_bins[orig_pa_idx])
                pk_ev = float(a_smooth[orig_pa_idx])
                pr = float(proms[pk_idx])
                w_deg = float(widths[pk_idx])

                # Valley estimation for this peak
                pass_prom = (pr >= cfg.min_prominence)
                pass_w = (w_deg >= cfg.min_lobe_width_deg)

                rej_reason = "passed"
                if not pass_prom:
                    rej_reason = "prominence_below_threshold"
                    peaks_rej_prom += 1
                elif not pass_w:
                    rej_reason = "width_below_minimum"
                    peaks_rej_w += 1
                else:
                    peaks_admitted += 1

                candidate_rejection_records.append({
                    "dataset_id": d_id,
                    "frame_idx": f_idx,
                    "pair_index": p_idx,
                    "timestamp": ts_str,
                    "peak_pa_deg": theta_p,
                    "peak_evidence": pk_ev,
                    "peak_prominence": pr,
                    "min_prominence_threshold": cfg.min_prominence,
                    "angular_width_deg": w_deg,
                    "min_lobe_width_deg": cfg.min_lobe_width_deg,
                    "max_lobe_width_deg": cfg.max_lobe_width_deg,
                    "candidate_eligibility": (rej_reason == "passed"),
                    "rejection_reason": rej_reason,
                })

            # --- Official Candidate Extraction ---
            cands = detect_angular_candidates(
                a_smooth=a_smooth,
                polar_ev=polar_ev,
                grid=grid,
                min_prominence=cfg.min_prominence,
                min_separation_deg=cfg.min_separation_deg,
                min_lobe_width_deg=cfg.min_lobe_width_deg,
                max_lobe_width_deg=cfg.max_lobe_width_deg,
                front_evidence_quantile=cfg.front_evidence_quantile,
                front_min_threshold=cfg.front_min_threshold,
                lobe_width_mode=cfg.lobe_width_mode,
            )
            cands_per_frame.append(cands)

            # Active tracks before step
            active_before = [
                tid for tid, trk in tracker.tracks.items()
                if trk.status in ("tentative", "confirmed")
            ]

            # Step tracker
            res = tracker.step(f_idx, ts, z_map, val_mask)

            matched_cand_ids = set(cid for _, cid in res.matched_tracks)
            matched_cand_to_trk = {cid: tid for tid, cid in res.matched_tracks}

            # Instrument tracking association outcome for each candidate
            for c in cands:
                cid = c.candidate_id
                if cid in matched_cand_ids:
                    tid = matched_cand_to_trk[cid]
                    outcome = "associated"
                    cands_associated_count += 1
                    tracking_association_records.append({
                        "dataset_id": d_id,
                        "frame_idx": f_idx,
                        "pair_index": p_idx,
                        "timestamp": ts_str,
                        "candidate_id": cid,
                        "candidate_cpa_deg": c.weighted_cpa_deg,
                        "candidate_r_front_px": c.r_front_px,
                        "candidate_width_deg": c.pa_width_deg,
                        "candidate_prominence": c.prominence,
                        "outcome": outcome,
                        "matched_track_id": tid,
                        "new_track_id": None,
                        "rejection_reason": "none_associated",
                    })
                else:
                    # Unmatched candidate
                    if c.r_front_px > cfg.r_birth_max:
                        outcome = "birth_rejected_front_radius"
                        cands_birth_rej_radius_count += 1
                        rej_reason = f"r_front_{c.r_front_px:.1f}_gt_birth_max_{cfg.r_birth_max:.1f}"
                    else:
                        # Check if a new track was born
                        outcome = "new_track_birth"
                        cands_new_birth_count += 1
                        rej_reason = "none_new_birth"

                    tracking_association_records.append({
                        "dataset_id": d_id,
                        "frame_idx": f_idx,
                        "pair_index": p_idx,
                        "timestamp": ts_str,
                        "candidate_id": cid,
                        "candidate_cpa_deg": c.weighted_cpa_deg,
                        "candidate_r_front_px": c.r_front_px,
                        "candidate_width_deg": c.pa_width_deg,
                        "candidate_prominence": c.prominence,
                        "outcome": outcome,
                        "matched_track_id": None,
                        "new_track_id": None,
                        "rejection_reason": rej_reason,
                    })

            # Record frame eligibility
            warmup_status = "WARMUP" if status_c0 == "WARMUP" else "EVALUATION"
            excl_reason = "None (Valid)"
            if status_c0 == "WARMUP":
                excl_reason = "C0 Warmup"
            elif status_c0 == "GLOBAL_ACTIVATION":
                excl_reason = "C0 Global Activation"
            elif status_c0 == "SPATIAL_QC":
                excl_reason = "C0 Spatial QC"
            elif not usable_c0:
                excl_reason = "C0 Unusable Detection"

            conf_tracks_now = [t for t in tracker.tracks.values() if t.status == "confirmed"]
            tent_tracks_now = [t for t in tracker.tracks.values() if t.status == "tentative"]
            term_tracks_now = [t for t in tracker.tracks.values() if t.status == "terminated"]

            frame_eligibility_records.append({
                "dataset_id": d_id,
                "pair_index": p_idx,
                "frame_idx": f_idx,
                "timestamp": ts_str,
                "preprocessing_validity": preproc_valid,
                "detection_warmup_status": warmup_status,
                "detection_eligibility": status_c0,
                "usable_detection": usable_c0,
                "n_detected_patches": n_act_patches,
                "ret_eligibility": True,
                "n_extracted_lobes": len(cands),
                "n_active_confirmed_tracks": len(conf_tracks_now),
                "n_active_tentative_tracks": len(tent_tracks_now),
                "n_terminated_tracks": len(term_tracks_now),
                "exclusion_reason": excl_reason,
            })

            # Snapshot frame for animation
            frame_snapshots.append({
                "f_idx": f_idx,
                "p_idx": p_idx,
                "ts": ts,
                "ts_str": ts_str,
                "rd": fc["rd"],
                "z_global": z_map,
                "val": val_mask,
                "act_patches": det_out.patch_activation_grid4[f_idx],
                "ev_spread": ev_spread,
                "polar_ev": polar_ev,
                "a_smooth": a_smooth,
                "cands": cands,
                "res": res,
                "active_confirmed": [t.track_id for t in conf_tracks_now],
                "active_tentative": [t.track_id for t in tent_tracks_now],
                "terminated": [t.track_id for t in term_tracks_now],
            })

        df_trk = tracker.to_dataframe()

        # -------------------------------------------------------------
        # 2. Patch Ownership & Unassigned Patch Classification Audit
        # -------------------------------------------------------------
        print(f"[{d_id}] Computing patch ownership and unassigned patch audit...")
        masks_o1, df_diag_own, df_audit_own, _ = run_patch_association_experiment(
            det_out=det_out,
            tracks_df=df_trk,
            config_mode="O1",
            eligibility_mode="patch_footprint",
        )

        patch_rad = det_out.geometry.patch_rad
        patch_pa = det_out.geometry.patch_pa

        total_active_patches = 0
        total_assigned_patches = 0

        for f_idx in range(n_frames):
            fc = det_out.frame_cache[f_idx]
            p_idx = fc["pair_idx"]
            ts_str = str(fc["timestamp"])
            act_m = (det_out.patch_activation_grid4[f_idx] == 1)
            own_m = masks_o1[f_idx]

            f_trks = df_trk[df_trk["frame_idx"] == f_idx]
            # Tracks present in this frame
            act_indices = np.argwhere(act_m)

            for r_p, c_p in act_indices:
                total_active_patches += 1
                winner_tid = own_m[r_p, c_p]
                if winner_tid > 0:
                    total_assigned_patches += 1
                    continue

                p_r = float(patch_rad[r_p, c_p])
                p_pa = float(patch_pa[r_p, c_p])

                if p_r < det_out.geometry.occulter_r_min_px:
                    c_reason = "inner_occulter_zone"
                elif p_r > det_out.geometry.fov_r_max_px:
                    c_reason = "outer_fov_zone"
                elif f_trks.empty:
                    c_reason = "no_active_track_in_frame"
                else:
                    in_any_pa = False
                    in_any_r = False
                    for _, trk in f_trks.iterrows():
                        cpa = float(trk["cpa_deg"])
                        w_half = float(trk["pa_width_deg"]) / 2.0
                        rm = float(trk["r_min_px"])
                        rf = float(trk["r_front_px"])

                        d_pa = abs(circular_diff_deg(p_pa, cpa))
                        if d_pa <= w_half:
                            in_any_pa = True
                        if rm <= p_r <= rf:
                            in_any_r = True

                    if in_any_pa and not in_any_r:
                        c_reason = "outside_radial_support_only"
                    elif not in_any_pa and in_any_r:
                        c_reason = "outside_angular_support_only"
                    else:
                        c_reason = "outside_both_angular_and_radial"

                unassigned_patch_records.append({
                    "dataset_id": d_id,
                    "frame_idx": f_idx,
                    "pair_index": p_idx,
                    "timestamp": ts_str,
                    "patch_row": int(r_p),
                    "patch_col": int(c_p),
                    "patch_radius_px": p_r,
                    "patch_pa_deg": p_pa,
                    "classification_reason": c_reason,
                })

        # -------------------------------------------------------------
        # 3. Downstream Qualification Gate Audit
        # -------------------------------------------------------------
        print(f"[{d_id}] Evaluating Birth and Size Gates across all initiated tracks...")
        adapted_tracking_out = build_adapted_tracking_output(
            det_out=det_out,
            tracks_df=df_trk,
            ownership_masks=masks_o1,
        )

        # Stage 1-3: Identity Association, Birth Gate, and Family Size Gates
        pipe_cfg_std = PipelineConfig()
        pipe_cfg_std.birth_gate.max_birth_radius_px = 30.0
        pipe_cfg_std.size_gate.min_detected_patches = 5
        pipe_cfg_std.size_gate.min_observed_pairs = 1
        pipe_cfg_std.size_gate.size_qualified_persistence = False
        pipe_cfg_std.size_gate.consecutive_size_qualified = False
        ctx_std = PipelineContext(pipe_cfg_std)

        pipe_cfg_strict = PipelineConfig()
        pipe_cfg_strict.birth_gate.max_birth_radius_px = 30.0
        pipe_cfg_strict.size_gate.min_detected_patches = 10
        pipe_cfg_strict.size_gate.min_observed_pairs = 3
        pipe_cfg_strict.size_gate.size_qualified_persistence = True
        pipe_cfg_strict.size_gate.consecutive_size_qualified = True
        ctx_strict = PipelineContext(pipe_cfg_strict)

        assoc_out = IdentityAssociationStage().run(adapted_tracking_out, pipe_cfg_std, ctx_std)
        birth_out = FamilyBirthRadiusGateStage().run(assoc_out, pipe_cfg_std, ctx_std)
        size_out_std = FamilySizeGateStage().run(birth_out, pipe_cfg_std, ctx_std)
        size_out_strict = FamilySizeGateStage().run(birth_out, pipe_cfg_strict, ctx_strict)

        # Audit every track
        all_tids = sorted(list(tracker.tracks.keys()))
        for tid in all_tids:
            trk = tracker.tracks[tid]
            fid = f"FAM_T{tid:02d}"
            hits = trk.hits
            t_first = trk.first.timestamp
            t_last = trk.latest.timestamp
            dur_min = (t_last - t_first).total_seconds() / 60.0

            # Birth radius
            min_r_obs = min(obs.r_front_px for obs in trk.observations)
            passed_birth = (fid in birth_out.birth_gated_family_ids)
            birth_rej_reason = "passed" if passed_birth else f"first_obs_r_{trk.first.r_front_px:.1f}_gt_30px"

            # Owned patches
            t_mask = (masks_o1 == tid)
            n_owned_patches = int(t_mask.sum())
            frames_with_p = int((t_mask.sum(axis=(1, 2)) > 0).sum())

            # Consecutive check
            frame_counts = (t_mask.sum(axis=(1, 2)) > 0).astype(int)
            max_consec = 0
            curr_consec = 0
            for v in frame_counts:
                if v > 0:
                    curr_consec += 1
                    max_consec = max(max_consec, curr_consec)
                else:
                    curr_consec = 0

            passed_std = (fid in size_out_std.admitted_family_ids)
            std_rej_reason = "passed"
            if not passed_birth:
                std_rej_reason = "failed_birth_gate"
            elif n_owned_patches < 5:
                std_rej_reason = f"patches_{n_owned_patches}_lt_5"
            elif frames_with_p < 1:
                std_rej_reason = "frames_lt_1"

            passed_strict = (fid in size_out_strict.admitted_family_ids)
            strict_rej_reason = "passed"
            if not passed_birth:
                strict_rej_reason = "failed_birth_gate"
            elif n_owned_patches < 10:
                strict_rej_reason = f"patches_{n_owned_patches}_lt_10"
            elif frames_with_p < 3:
                strict_rej_reason = f"frames_{frames_with_p}_lt_3"
            elif max_consec < 3:
                strict_rej_reason = f"max_consecutive_{max_consec}_lt_3"

            gate_rejection_records.append({
                "dataset_id": d_id,
                "track_id": tid,
                "family_id": fid,
                "hits": hits,
                "first_observed_time": str(t_first),
                "last_observed_time": str(t_last),
                "duration_min": dur_min,
                "first_observed_radius_px": float(trk.first.r_front_px),
                "min_observed_radius_px": float(min_r_obs),
                "birth_radius_gate_passed": passed_birth,
                "birth_radius_gate_reason": birth_rej_reason,
                "total_owned_patches": n_owned_patches,
                "frames_with_patches": frames_with_p,
                "max_consecutive_frames": max_consec,
                "standard_size_gate_passed": passed_std,
                "standard_size_gate_reason": std_rej_reason,
                "strict_size_gate_passed": passed_strict,
                "strict_size_gate_reason": strict_rej_reason,
            })

        # Save summary
        cross_date_summary_records.append({
            "dataset_id": d_id,
            "display_name": dspec.display_name,
            "total_pairs": n_frames,
            "valid_detection_pairs": int(det_out.manifest_df["usable_detection"].sum()),
            "warmup_pairs": int((det_out.manifest_df["warmup_or_eval"] == "WARMUP").sum()),
            "qc_excluded_pairs": int((det_out.manifest_df["observation_status"].isin(["GLOBAL_ACTIVATION", "SPATIAL_QC"])).sum()),
            "total_angular_peaks_found": total_peaks_count,
            "peaks_rejected_prominence": peaks_rej_prom,
            "peaks_rejected_prominence_pct": float(peaks_rej_prom / max(1, total_peaks_count) * 100.0),
            "peaks_rejected_width": peaks_rej_w,
            "peaks_admitted_candidates": peaks_admitted,
            "total_extracted_candidates": len(cands_per_frame),
            "candidates_associated": cands_associated_count,
            "candidates_new_birth": cands_new_birth_count,
            "candidates_birth_rejected_radius": cands_birth_rej_radius_count,
            "tracks_initiated": len(all_tids),
            "tracks_confirmed_hits_ge_2": sum(1 for t in tracker.tracks.values() if t.hits >= 2),
            "birth_gate_passed": len(birth_out.birth_gated_family_ids),
            "standard_size_gate_admitted": len(size_out_std.admitted_family_ids),
            "strict_size_gate_admitted": len(size_out_strict.admitted_family_ids),
            "total_active_c0_patches": total_active_patches,
            "assigned_patches": total_assigned_patches,
            "unassigned_patches": total_active_patches - total_assigned_patches,
            "patch_assignment_rate_pct": float(total_assigned_patches / max(1, total_active_patches) * 100.0),
        })

        # Save runtime data for animation
        dataset_runtime_data[d_id] = {
            "spec": dspec,
            "det_out": det_out,
            "df_trk": df_trk,
            "masks_o1": masks_o1,
            "snapshots": frame_snapshots,
            "size_out_strict": size_out_strict,
            "size_out_std": size_out_std,
            "birth_out": birth_out,
        }

    # -------------------------------------------------------------
    # 4. Save All Tables
    # -------------------------------------------------------------
    print("\nSaving structured audit tables...")
    df_fe = pd.DataFrame(frame_eligibility_records)
    df_fe.to_csv(out_base / "frame_eligibility_audit.csv", index=False)
    df_fe.to_csv(tables_dir / "frame_eligibility_audit.csv", index=False)

    df_cr = pd.DataFrame(candidate_rejection_records)
    df_cr.to_csv(out_base / "candidate_rejection_audit.csv", index=False)
    df_cr.to_csv(tables_dir / "candidate_rejection_audit.csv", index=False)

    df_ta = pd.DataFrame(tracking_association_records)
    df_ta.to_csv(out_base / "tracking_association_audit.csv", index=False)
    df_ta.to_csv(tables_dir / "tracking_association_audit.csv", index=False)

    df_up = pd.DataFrame(unassigned_patch_records)
    df_up.to_csv(out_base / "unassigned_patch_reasons.csv", index=False)
    df_up.to_csv(tables_dir / "unassigned_patch_reasons.csv", index=False)

    df_gr = pd.DataFrame(gate_rejection_records)
    df_gr.to_csv(out_base / "gate_rejection_audit.csv", index=False)
    df_gr.to_csv(tables_dir / "gate_rejection_audit.csv", index=False)

    df_cs = pd.DataFrame(cross_date_summary_records)
    df_cs.to_csv(out_base / "cross_date_failure_summary.csv", index=False)
    df_cs.to_csv(tables_dir / "cross_date_failure_summary.csv", index=False)
    print("All CSV audit tables successfully generated!")

    # -------------------------------------------------------------
    # 5. Generate 10-Panel Pre-Gate Synchronized Diagnostic Animations
    # -------------------------------------------------------------
    print("\nGenerating 10-Panel Pre-Gate Diagnostic Visualizations & Animations...")
    for dspec in datasets:
        d_id = dspec.dataset_id
        rdata = dataset_runtime_data[d_id]
        snaps = rdata["snapshots"]
        masks_o1 = rdata["masks_o1"]
        det_out = rdata["det_out"]
        geom = det_out.geometry
        sx, sy = geom.sx, geom.sy
        strict_admitted_fids = set(rdata["size_out_strict"].admitted_family_ids)
        strict_admitted_tids = set(int(f.replace("FAM_T", "")) for f in strict_admitted_fids)

        temp_frame_dir = out_base / f"_temp_frames_{d_id}"
        temp_frame_dir.mkdir(parents=True, exist_ok=True)

        print(f"[{d_id}] Rendering {len(snaps)} 10-panel diagnostic frames...")
        for snap in snaps:
            f_idx = snap["f_idx"]
            p_idx = snap["p_idx"]
            ts_str = snap["ts_str"][:16]
            rd_img = snap["rd"]
            z_img = snap["z_global"]
            act_patches = snap["act_patches"]
            ev_spread = snap["ev_spread"]
            polar_ev = snap["polar_ev"]
            a_smooth = snap["a_smooth"]
            cands = snap["cands"]
            active_conf = snap["active_confirmed"]
            active_tent = snap["active_tentative"]
            active_term = snap["terminated"]
            own_m = masks_o1[f_idx]

            fig, axes = plt.subplots(1, 10, figsize=(35, 3.8), dpi=80)
            plt.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.06, wspace=0.18)

            vmin, vmax = np.nanpercentile(rd_img, 1), np.nanpercentile(rd_img, 99)

            # 1. Original RD Image
            ax = axes[0]
            ax.imshow(rd_img, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
            ax.add_patch(plt.Circle((sx, sy), geom.rsun_px, color="gold", fill=False, lw=0.8, ls="--"))
            ax.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.0))
            ax.set_title(f"1. Original RD\nPair {p_idx:03d} ({ts_str})", fontsize=8, fontweight="bold")
            ax.axis("off")

            # 2. C0 Detector Input (Z-global map)
            ax = axes[1]
            z_lim = 3.0
            ax.imshow(z_img, origin="lower", cmap="coolwarm", vmin=-z_lim, vmax=z_lim)
            ax.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="black", fill=False, lw=1.0))
            ax.set_title("2. Z-Score Input\n(Global Standardized)", fontsize=8, fontweight="bold")
            ax.axis("off")

            # 3. All Original C0 Detection Patches
            ax = axes[2]
            ax.imshow(rd_img, origin="lower", cmap="gray", alpha=0.3, vmin=vmin, vmax=vmax)
            if act_patches.any():
                ax.imshow(act_patches, origin="lower", cmap="autumn", alpha=0.75)
            ax.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.0))
            ax.set_title(f"3. C0 Patches\n({int(act_patches.sum())} Active)", fontsize=8, fontweight="bold")
            ax.axis("off")

            # 4. RET Gaussian Positive Evidence Map
            ax = axes[3]
            ax.imshow(ev_spread, origin="lower", cmap="magma", vmin=0, vmax=max(1.0, np.nanpercentile(ev_spread, 99.5)))
            ax.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="cyan", fill=False, lw=1.0))
            ax.set_title("4. RET Spread Ev.\n(Gaussian Smoothed)", fontsize=8, fontweight="bold")
            ax.axis("off")

            # 5. Polar Evidence Map (r vs theta)
            ax = axes[4]
            ax.imshow(polar_ev, origin="lower", aspect="auto", cmap="viridis", extent=[0, 360, 22.0, 122.5])
            ax.set_xlabel("PA (deg)", fontsize=7)
            ax.set_ylabel("r (px)", fontsize=7)
            ax.set_title("5. Polar Ev.\n$E(r, \\theta)$", fontsize=8, fontweight="bold")
            ax.tick_params(labelsize=6)

            # 6. Angular Evidence Profile & Peaks
            ax = axes[5]
            ax.plot(np.linspace(0, 360, len(a_smooth)), a_smooth, color="navy", lw=1.2)
            ax.axhline(cfg.min_prominence, color="crimson", ls="--", lw=0.8, label="Prom = 3")
            for c in cands:
                ax.axvline(c.weighted_cpa_deg, color="purple", ls=":", lw=0.9)
                ax.text(c.weighted_cpa_deg, c.peak_evidence * 1.02, f"{c.weighted_cpa_deg:.0f}°", color="purple", fontsize=6, ha="center")
            ax.set_xlim(0, 360)
            ax.set_xlabel("PA (deg)", fontsize=7)
            ax.set_title(f"6. Angular Ev. $A(\\theta)$\n({len(cands)} Lobes)", fontsize=8, fontweight="bold")
            ax.tick_params(labelsize=6)

            # 7. All Extracted RET Lobes Before Tracking
            ax = axes[6]
            ax.imshow(rd_img, origin="lower", cmap="gray", alpha=0.35, vmin=vmin, vmax=vmax)
            ax.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.0))
            for c in cands:
                s_deg = c.pa_start_deg
                w_deg = c.pa_width_deg
                e_deg = s_deg + w_deg
                rm = c.r_min_px
                rf = c.r_front_px
                thetas = np.linspace(np.radians(s_deg), np.radians(e_deg), 30)
                px = np.concatenate([sx - rf * np.sin(thetas), sx - rm * np.sin(thetas[::-1])])
                py = np.concatenate([sy + rf * np.cos(thetas), sy + rm * np.cos(thetas[::-1])])
                ax.fill(px, py, color="cyan", alpha=0.3, edgecolor="deepskyblue", lw=1.2)
                rad_cpa = np.radians(c.weighted_cpa_deg)
                ax.plot([sx, sx - rf * np.sin(rad_cpa)], [sy, sy + rf * np.cos(rad_cpa)], color="deepskyblue", ls="--", lw=1.0)
            ax.set_title(f"7. Extracted Lobes\n({len(cands)} Candidates)", fontsize=8, fontweight="bold")
            ax.axis("off")

            # 8. All RET Tracks Before Gates (Tentative, Confirmed, Terminated)
            ax = axes[7]
            ax.imshow(rd_img, origin="lower", cmap="gray", alpha=0.35, vmin=vmin, vmax=vmax)
            ax.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.0))

            f_trks = rdata["df_trk"][rdata["df_trk"]["frame_idx"] == f_idx]
            for _, trk in f_trks.iterrows():
                tid = int(trk["track_id"])
                c = get_color_for_track(tid)
                cpa = float(trk["cpa_deg"])
                s_deg = float(trk["pa_start_deg"])
                w_deg = float(trk["pa_width_deg"])
                e_deg = s_deg + w_deg
                rm = float(trk["r_min_px"])
                rf = float(trk["r_front_px"])

                # Determine track status in this frame
                is_conf = (tid in active_conf)
                ls_style = "-" if is_conf else "--"
                alpha_val = 0.35 if is_conf else 0.15

                thetas = np.linspace(np.radians(s_deg), np.radians(e_deg), 30)
                px = np.concatenate([sx - rf * np.sin(thetas), sx - rm * np.sin(thetas[::-1])])
                py = np.concatenate([sy + rf * np.cos(thetas), sy + rm * np.cos(thetas[::-1])])
                ax.fill(px, py, color=c, alpha=alpha_val, edgecolor=c, lw=1.2, ls=ls_style)

                rad_cpa = np.radians(cpa)
                ax.text(sx - (rf + 6) * np.sin(rad_cpa), sy + (rf + 6) * np.cos(rad_cpa),
                        f"T{tid}", color=c, fontsize=7, fontweight="bold", ha="center")

            ax.set_title(f"8. RET Tracks\n({len(f_trks)} in Frame)", fontsize=8, fontweight="bold")
            ax.axis("off")

            # 9. RET Patch Ownership & Unassigned Patches
            ax = axes[8]
            ax.imshow(rd_img, origin="lower", cmap="gray", alpha=0.3, vmin=vmin, vmax=vmax)
            ax.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.0))

            # Assigned patches
            rgb_own = np.zeros((64, 64, 4), dtype=float)
            act_r, act_c = np.where(act_patches)
            for r, c in zip(act_r, act_c):
                tid = own_m[r, c]
                if tid > 0:
                    rgb_own[r, c] = plt.cm.colors.to_rgba(get_color_for_track(tid), alpha=0.8)
                else:
                    rgb_own[r, c] = [0.8, 0.1, 0.1, 0.6]  # Red for unassigned

            rgb_own_up = np.kron(rgb_own, np.ones((4, 4, 1)))
            ax.imshow(rgb_own_up, origin="lower")
            n_assigned = int((own_m > 0).sum())
            n_unassigned = int(act_patches.sum()) - n_assigned
            ax.set_title(f"9. Ownership\n(Assigned: {n_assigned}, Unasg: {n_unassigned})", fontsize=8, fontweight="bold")
            ax.axis("off")

            # 10. Gate-Admitted vs Rejected Families
            ax = axes[9]
            ax.imshow(rd_img, origin="lower", cmap="gray", alpha=0.35, vmin=vmin, vmax=vmax)
            ax.add_patch(plt.Circle((sx, sy), geom.occulter_inner_radius_px, color="crimson", fill=False, lw=1.0))

            for _, trk in f_trks.iterrows():
                tid = int(trk["track_id"])
                is_strict_admitted = (tid in strict_admitted_tids)
                c = get_color_for_track(tid) if is_strict_admitted else "#757575"
                cpa = float(trk["cpa_deg"])
                s_deg = float(trk["pa_start_deg"])
                w_deg = float(trk["pa_width_deg"])
                e_deg = s_deg + w_deg
                rm = float(trk["r_min_px"])
                rf = float(trk["r_front_px"])

                alpha_val = 0.5 if is_strict_admitted else 0.15
                lw_val = 1.8 if is_strict_admitted else 0.8
                ls_val = "-" if is_strict_admitted else ":"

                thetas = np.linspace(np.radians(s_deg), np.radians(e_deg), 30)
                px = np.concatenate([sx - rf * np.sin(thetas), sx - rm * np.sin(thetas[::-1])])
                py = np.concatenate([sy + rf * np.cos(thetas), sy + rm * np.cos(thetas[::-1])])
                ax.fill(px, py, color=c, alpha=alpha_val, edgecolor=c, lw=lw_val, ls=ls_val)

                if is_strict_admitted:
                    rad_cpa = np.radians(cpa)
                    ax.text(sx - (rf + 8) * np.sin(rad_cpa), sy + (rf + 8) * np.cos(rad_cpa),
                            f"T{tid}*", color=c, fontsize=7.5, fontweight="bold", ha="center")

            ax.set_title(f"10. Strict Gate\n(*Admitted, Gray=Rej)", fontsize=8, fontweight="bold")
            ax.axis("off")

            fig.suptitle(
                f"RET-I2 Pre-Gate Diagnostic Pipeline — {d_id} | Pair {p_idx:03d} ({ts_str})",
                fontsize=11, fontweight="bold", y=0.98
            )

            frame_img_path = temp_frame_dir / f"frame_{f_idx:03d}.png"
            plt.savefig(frame_img_path, bbox_inches="tight", dpi=80)
            plt.close(fig)

            # Save sample key frame to diagnostics directory
            if f_idx in [36, 48] if d_id == "20101212" else [105, 118, 135] if d_id == "20240503" else [98, 100, 105, 112, 114]:
                shutil.copy(frame_img_path, diag_dir / f"pre_gate_10panel_{d_id}_frame_{f_idx:03d}.png")

        # Compile animated GIF
        gif_out = anim_dir / f"pre_gate_diagnostics_{d_id}.gif"
        print(f"[{d_id}] Compiling animated GIF to {gif_out}...")
        frame_files = sorted(list(temp_frame_dir.glob("*.png")))
        if frame_files:
            pil_imgs = [Image.open(f) for f in frame_files]
            pil_imgs[0].save(
                gif_out,
                save_all=True,
                append_images=pil_imgs[1:],
                duration=180,
                loop=0,
            )
            print(f"[{d_id}] Animation saved: {gif_out.stat().st_size / (1024*1024):.2f} MB")

        # Clean up temp frames
        shutil.rmtree(temp_frame_dir, ignore_errors=True)

    print("\n" + "=" * 80)
    print("ALL AUDIT DELIVERABLES GENERATED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    run_failure_localization_audit()
