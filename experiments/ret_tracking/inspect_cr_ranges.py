import pandas as pd
from pathlib import Path

repo_root = Path("/home/aababc/stereo_cor2_ret")
cr_df = pd.read_csv(repo_root / "experiments/ret_tracking/results/ret_i2_upstream_failure_audit/candidate_rejection_audit.csv")

print("Dataset IDs in candidate_rejection_audit:")
print(cr_df["dataset_id"].value_counts())

for d_id, grp in cr_df.groupby("dataset_id"):
    print(f"Dataset {d_id}: frame_idx range [{grp['frame_idx'].min()} .. {grp['frame_idx'].max()}], pair_index range [{grp['pair_index'].min()} .. {grp['pair_index'].max()}]")
