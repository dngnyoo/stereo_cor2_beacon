import numpy as np
import pandas as pd
from pathlib import Path
from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.ret_patch_association import compute_frame_patch_eligibility

repo_root = Path("/home/aababc/stereo_cor2_ret")
det_dir = repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc"
det_out = load_live_tracking_input(det_dir)
trk_df = pd.read_csv(repo_root / "experiments/ret_tracking/results/ret_i2_cross_date_generalization/metrics/tracks_RET_V2_20240510.csv")

for f_idx in [110, 112, 114]:
    p_idx = det_out.frame_cache[f_idx]["pair_idx"]
    act_m = det_out.patch_activation_grid4[f_idx]
    f_tracks = trk_df[trk_df["frame_idx"] == f_idx]
    
    print(f"Frame {f_idx} (Pair {p_idx}): Active patches = {act_m.sum()}, Tracks in frame = {len(f_tracks)}")
    for _, t in f_tracks.iterrows():
        print(f"  Track T{int(t['track_id'])}: CPA={t['cpa_deg']:.1f}, Width={t['pa_width_deg']:.1f}, r_min={t['r_min_px']:.1f}, r_front={t['r_front_px']:.1f}, status={t['status']}")
        
    elig = compute_frame_patch_eligibility(
        active_mask=act_m,
        patch_pa=det_out.geometry.patch_pa,
        patch_rad=det_out.geometry.patch_rad,
        frame_tracks=f_tracks,
        pa_raster=det_out.geometry.pa_raster,
        rad_raster=det_out.geometry.radius_raster,
        mode="patch_footprint"
    )
    
    n_0 = sum(1 for e in elig.values() if len(e) == 0)
    n_1 = sum(1 for e in elig.values() if len(e) == 1)
    n_multi = sum(1 for e in elig.values() if len(e) > 1)
    print(f"  Eligibility: 0 tracks: {n_0}, 1 track: {n_1}, >1 tracks: {n_multi}")
