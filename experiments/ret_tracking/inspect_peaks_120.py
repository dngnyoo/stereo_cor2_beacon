import pandas as pd
from pathlib import Path

repo_root = Path("/home/aababc/stereo_cor2_ret")
cr_df = pd.read_csv(repo_root / "experiments/ret_tracking/results/ret_i2_upstream_failure_audit/candidate_rejection_audit.csv")
cr_2024 = cr_df[(cr_df["dataset_id"] == "20240510") & (cr_df["frame_idx"] >= 120) & (cr_df["frame_idx"] <= 125)]

print(f"Total rows in candidate_rejection_audit for frames 120-125: {len(cr_2024)}")
print(cr_2024[["frame_idx", "peak_pa_deg", "peak_evidence", "peak_prominence", "angular_width_deg", "candidate_eligibility", "rejection_reason"]])
