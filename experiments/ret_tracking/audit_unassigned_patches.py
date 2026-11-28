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
    print(f"Unassigned Patch Classification Audit for: {d_id}")
    det_out = load_live_tracking_input(det_dir)
    n_frames = len(det_out.frame_cache)
    
    # Load previously saved ownership masks
    own_path = repo_root / f"experiments/ret_tracking/results/ret_i2_cross_date_generalization/metrics/ownership_masks_{d_id}.npy"
    if not own_path.exists():
        print(f"Ownership mask not found: {own_path}")
        continue
    own_masks = np.load(own_path)  # (n_frames, 64, 64)
    
    # Load tracks dataframe
    trk_path = repo_root / f"experiments/ret_tracking/results/ret_i2_cross_date_generalization/metrics/tracks_RET_V2_{d_id}.csv"
    tracks_df = pd.read_csv(trk_path)
    
    patch_rad = det_out.geometry.patch_rad  # (64, 64)
    patch_pa = det_out.geometry.patch_pa    # (64, 64)
    
    total_active = 0
    total_assigned = 0
    unassigned_counts = {
        "no_active_track_in_frame": 0,
        "outside_angular_support_only": 0,
        "outside_radial_support_only": 0,
        "outside_both_angular_and_radial": 0,
        "inner_occulter_zone": 0,
        "outer_fov_zone": 0,
    }
    
    for f_idx in range(n_frames):
        act_grid = (det_out.patch_activation_grid4[f_idx] == 1)
        own_grid = own_masks[f_idx]
        
        frame_tracks = tracks_df[tracks_df["frame_idx"] == f_idx]
        confirmed_tracks = frame_tracks[frame_tracks["status"] == "confirmed"]
        
        act_indices = np.argwhere(act_grid)
        for r_p, c_p in act_indices:
            total_active += 1
            tid = own_grid[r_p, c_p]
            if tid > 0:
                total_assigned += 1
                continue
                
            p_r = float(patch_rad[r_p, c_p])
            p_pa = float(patch_pa[r_p, c_p])
            
            if p_r < det_out.geometry.occulter_r_min_px:
                unassigned_counts["inner_occulter_zone"] += 1
                continue
            if p_r > det_out.geometry.fov_r_max_px:
                unassigned_counts["outer_fov_zone"] += 1
                continue
                
            if confirmed_tracks.empty:
                unassigned_counts["no_active_track_in_frame"] += 1
                continue
                
            # Check eligibility against all active confirmed tracks
            in_any_pa = False
            in_any_r = False
            for _, trk in confirmed_tracks.iterrows():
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
                unassigned_counts["outside_radial_support_only"] += 1
            elif not in_any_pa and in_any_r:
                unassigned_counts["outside_angular_support_only"] += 1
            else:
                unassigned_counts["outside_both_angular_and_radial"] += 1

    print(f"Total active patches: {total_active}")
    print(f"Total assigned patches: {total_assigned} ({total_assigned/max(1,total_active)*100:.1f}%)")
    tot_unassigned = total_active - total_assigned
    print(f"Total unassigned patches: {tot_unassigned} ({tot_unassigned/max(1,total_active)*100:.1f}%)")
    for k, v in unassigned_counts.items():
        print(f"  - {k}: {v} ({v/max(1,tot_unassigned)*100:.1f}%)")
