import json
from pathlib import Path
import numpy as np
import pandas as pd
from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.ret_evidence_engine import PolarGridGeometry
from experiments.ret_tracking.ret_tracker import RETConfig, RadialEvidenceTracker

repo_root = Path("/home/aababc/stereo_cor2_ret")

for d_id in ["20240503", "20240510"]:
    det_dir = repo_root / f"runs/{d_id}_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc" if d_id == "20240503" else repo_root / f"runs/{d_id}_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc"
    det_out = load_live_tracking_input(det_dir)
    print("=" * 80)
    print(f"Inspecting Frame Sequence for {d_id}:")
    
    # Check pairs around key events
    for f_idx, fc in enumerate(det_out.frame_cache):
        p_idx = fc["pair_idx"]
        ts = fc["timestamp"]
        status = fc["observation_status"]
        usable = fc["usable_detection"]
        n_act = int((det_out.patch_activation_grid4[f_idx] == 1).sum())
        
        # print every 5 frames or when status != VALID or large gap
        if not usable or fc["is_large_gap"] or f_idx % 10 == 0:
            print(f"Frame {f_idx:3d} | Pair {p_idx:3d} | {ts} | Status: {status:18s} | Usable: {str(usable):5s} | Active Patches: {n_act:4d} | Gap: {fc['gap_from_prev_min']:.1f}m (Large: {fc['is_large_gap']})")
