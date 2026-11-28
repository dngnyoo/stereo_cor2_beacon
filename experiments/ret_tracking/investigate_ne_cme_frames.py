import numpy as np
import pandas as pd
from pathlib import Path
from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.ret_evidence_engine import (
    PolarGridGeometry,
    compute_pixel_evidence,
    apply_spatial_gaussian_spreading,
    sample_polar_evidence,
    accumulate_radial_evidence,
    detect_angular_candidates,
)
from experiments.ret_tracking.ret_tracker import RETConfig, RadialEvidenceTracker

repo_root = Path("/home/aababc/stereo_cor2_ret")
det_dir = repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc"
det_out = load_live_tracking_input(det_dir)
trk_df = pd.read_csv(repo_root / "experiments/ret_tracking/results/ret_i2_cross_date_generalization/metrics/tracks_RET_V2_20240510.csv")

grid = PolarGridGeometry(sx=det_out.geometry.sx, sy=det_out.geometry.sy)
cfg = RETConfig(variant="RET-V2")

print("Inspecting Frames 118 to 137 on 2024-05-10 for PA in [10, 80] deg:")

# Load previously generated candidate rejection audit and tracking association audit
cr_df = pd.read_csv(repo_root / "experiments/ret_tracking/results/ret_i2_upstream_failure_audit/candidate_rejection_audit.csv")
cr_2024 = cr_df[cr_df["dataset_id"] == "20240510"]

ta_df = pd.read_csv(repo_root / "experiments/ret_tracking/results/ret_i2_upstream_failure_audit/tracking_association_audit.csv")
ta_2024 = ta_df[ta_df["dataset_id"] == "20240510"]

for f_idx in range(118, 138):
    fc = det_out.frame_cache[f_idx]
    p_idx = fc["pair_idx"]
    ts = fc["timestamp"]
    status = fc["observation_status"]
    usable = fc["usable_detection"]
    
    # 1. Peaks in [10, 80] deg from candidate rejection audit
    f_peaks = cr_2024[(cr_2024["frame_idx"] == f_idx) & (cr_2024["peak_pa_deg"] >= 10) & (cr_2024["peak_pa_deg"] <= 80)]
    
    # 2. Tracks in [10, 80] deg
    f_trks = trk_df[(trk_df["frame_idx"] == f_idx) & (trk_df["cpa_deg"] >= 10) & (trk_df["cpa_deg"] <= 80)]
    
    # 3. Association outcomes in [10, 80] deg
    f_ta = ta_2024[(ta_2024["frame_idx"] == f_idx) & (ta_2024["candidate_cpa_deg"] >= 10) & (ta_2024["candidate_cpa_deg"] <= 80)]
    
    print(f"\n--- Frame {f_idx:3d} | Pair {p_idx:3d} | {ts} | Status: {status} ---")
    print(f"  Peaks in PA [10, 80] ({len(f_peaks)}):")
    for _, p in f_peaks.iterrows():
        print(f"    PA={p['peak_pa_deg']:.1f}°, Ev={p['peak_evidence']:.2f}, Prom={p['peak_prominence']:.2f}, W={p['angular_width_deg']:.1f}°, Elig={p['candidate_eligibility']}, Rej={p['rejection_reason']}")
        
    print(f"  Candidates evaluated for tracking ({len(f_ta)}):")
    for _, a in f_ta.iterrows():
        print(f"    Cand {int(a['candidate_id'])}: CPA={a['candidate_cpa_deg']:.1f}°, r_front={a['candidate_r_front_px']:.1f}px, W={a['candidate_width_deg']:.1f}°, Outcome={a['outcome']}, MatchedTrack={a['matched_track_id']}, Rej={a['rejection_reason']}")
        
    print(f"  Active Tracks in [10, 80] deg ({len(f_trks)}):")
    for _, t in f_trks.iterrows():
        print(f"    Track T{int(t['track_id'])}: CPA={t['cpa_deg']:.1f}°, r_front={t['r_front_px']:.1f}px, vr_inst={t['v_r_instant_px_hr']:.1f}, vr_sm={t['v_r_smoothed_px_hr']:.1f}, cost={t['association_cost']:.2f}")
