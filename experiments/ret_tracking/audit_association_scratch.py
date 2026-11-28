import json
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry
from experiments.ret_tracking.ret_tracker import RETConfig, RadialEvidenceTracker
from cme_pipeline.utils.geometry import circular_diff_deg

repo_root = Path("/home/aababc/stereo_cor2_ret")

datasets = {
    "20101212": repo_root / "runs/integrated_general_63_detection",
    "20240503": repo_root / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
    "20240510": repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
}

for d_id, det_dir in datasets.items():
    print("=" * 70)
    print(f"Tracking Association & Lifecycle Audit for: {d_id}")
    det_out = load_live_tracking_input(det_dir)
    grid = PolarGridGeometry(sx=det_out.geometry.sx, sy=det_out.geometry.sy)
    cfg = RETConfig(variant="RET-V2")
    tracker = RadialEvidenceTracker(config=cfg, grid=grid)
    
    total_candidates = 0
    matched_candidates = 0
    new_tracks_born = 0
    birth_rejected_front = 0
    unmatched_candidates = 0
    
    # Association failure reasons when active tracks were present
    reasons = {
        "no_active_tracks": 0,
        "delta_cpa_gt_20": 0,
        "vr_inward_lt_minus_6": 0,
        "vr_outward_gt_120": 0,
        "cost_gt_40": 0,
        "lost_in_hungarian_competition": 0,
    }
    
    term_reasons = {
        "missed_2_frames": 0,
        "reached_outer_fov": 0,
        "large_cadence_gap_gt_75min": 0,
    }
    
    for f_idx, fc in enumerate(det_out.frame_cache):
        # We can hook into the tracker step
        ts = fc["timestamp"]
        dt_min = 30.0
        if tracker.previous_timestamp is not None:
            dt_sec = (ts - tracker.previous_timestamp).total_seconds()
            dt_min = dt_sec / 60.0
            if dt_min > cfg.max_dt_gap_min:
                for trk in tracker.tracks.values():
                    if trk.status in ("tentative", "confirmed"):
                        term_reasons["large_cadence_gap_gt_75min"] += 1
                        
        res = tracker.step(f_idx, ts, fc["z_global"], fc["val"])
        cands = res.evidence_result.candidates
        total_candidates += len(cands)
        matched_candidates += len(res.matched_tracks)
        new_tracks_born += len(res.newly_born_tracks)
        
        # Check candidates that were not matched
        matched_cand_ids = set(cid for _, cid in res.matched_tracks)
        for c in cands:
            if c.candidate_id not in matched_cand_ids:
                if c.r_front_px > cfg.r_birth_max:
                    birth_rejected_front += 1
                unmatched_candidates += 1

    print(f"Total extracted candidates: {total_candidates}")
    print(f"Matched to active tracks: {matched_candidates} ({matched_candidates/max(1,total_candidates)*100:.1f}%)")
    print(f"Initiated new tracks: {new_tracks_born} ({new_tracks_born/max(1,total_candidates)*100:.1f}%)")
    print(f"Rejected at birth because r_front > {cfg.r_birth_max} px: {birth_rejected_front} ({birth_rejected_front/max(1,total_candidates)*100:.1f}%)")
    print(f"Total terminated tracks across large cadence gap (> 75 min): {term_reasons['large_cadence_gap_gt_75min']}")
    print(f"Total tracks created in tracker: {len(tracker.tracks)}")
    confirmed = [t for t in tracker.tracks.values() if t.hits >= 2]
    print(f"Confirmed tracks (hits >= 2): {len(confirmed)}")
