import pandas as pd
from pathlib import Path

repo_root = Path("/home/aababc/stereo_cor2_ret")
trk_df = pd.read_csv(repo_root / "experiments/ret_tracking/results/ret_i2_cross_date_generalization/metrics/tracks_RET_V2_20240510.csv")

print("Columns in tracks_RET_V2_20240510.csv:")
print(list(trk_df.columns))

# Check track 101, 104, 107, 108
for tid in [101, 104, 107, 108]:
    t = trk_df[trk_df["track_id"] == tid]
    print(f"Track {tid}: {len(t)} rows")
    if not t.empty:
        print(f"  frame_indices: {t['frame_idx'].tolist()}")
        print(f"  timestamps: {t['timestamp'].tolist()}")
        print(f"  status values: {t['status'].tolist()}")
