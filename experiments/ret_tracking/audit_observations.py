import pandas as pd
import numpy as np

# Load manifest
manifest = pd.read_csv('/home/aababc/stereo_cor2_ret/runs/dual_archive_20101212/preprocessed/01_rd_manifest.csv')
print("Manifest columns:", manifest.columns.tolist())
print(f"Total manifest rows: {len(manifest)}")

# Check Track 40, 41, 45, 49, 51 observations in tracks_RET_V2.csv
tracks_v2 = pd.read_csv('/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_v2_elapsed_time/metrics/tracks_RET_V2.csv')

target_ids = [40, 41, 45, 49, 51]
for tid in target_ids:
    sub = tracks_v2[tracks_v2['track_id'] == tid].sort_values('obs_seq')
    print(f"\n--- Track {tid} (N={len(sub)}) ---")
    for _, r in sub.iterrows():
        f_idx = int(r['frame_idx'])
        p_idx = f_idx + 1
        m_row = manifest.iloc[f_idx]
        print(f"  obs_seq={int(r['obs_seq'])}, frame_idx={f_idx}, pair_index={p_idx}, start={m_row['start_time']}, end={m_row['end_time']}, dt_min={m_row['delta_t_min']:.1f}, cpa={r['cpa_deg']:.1f}, rf={r['r_front_px']:.1f}, v_smooth={r['v_r_smoothed_px_hr']:.1f}")
