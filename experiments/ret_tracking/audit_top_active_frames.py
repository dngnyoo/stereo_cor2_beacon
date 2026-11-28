import json
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.live_tracking_input import load_live_tracking_input

repo_root = Path("/home/aababc/stereo_cor2_ret")

for d_id in ["20240503", "20240510"]:
    det_dir = repo_root / f"runs/{d_id}_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc" if d_id == "20240503" else repo_root / f"runs/{d_id}_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc"
    det_out = load_live_tracking_input(det_dir)
    trk_df = pd.read_csv(repo_root / f"experiments/ret_tracking/results/ret_i2_cross_date_generalization/metrics/tracks_RET_V2_{d_id}.csv")
    
    # Calculate active patches per frame
    act_patches = (det_out.patch_activation_grid4 == 1).sum(axis=(1,2))
    
    print("=" * 80)
    print(f"Top 15 frames with HIGHEST active detection patches for {d_id}:")
    top_indices = np.argsort(act_patches)[::-1][:15]
    for idx in top_indices:
        p_idx = det_out.frame_cache[idx]["pair_idx"]
        ts = det_out.frame_cache[idx]["timestamp"]
        status = det_out.frame_cache[idx]["observation_status"]
        n_act = act_patches[idx]
        
        # Check what tracks were active in this frame
        f_trks = trk_df[trk_df["frame_idx"] == idx]
        conf_trks = f_trks[f_trks["status"] == "confirmed"]
        tent_trks = f_trks[f_trks["status"] == "tentative"]
        
        c_str = ", ".join([f"T{t}" for t in conf_trks["track_id"].tolist()]) if not conf_trks.empty else "NONE"
        t_str = ", ".join([f"T{t}" for t in tent_trks["track_id"].tolist()]) if not tent_trks.empty else "NONE"
        
        print(f"Frame {idx:3d} (Pair {p_idx:3d}) | {ts} | Status: {status:18s} | Patches: {n_act:4d} | Confirmed: {c_str} | Tentative: {t_str}")
