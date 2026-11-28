import pandas as pd
from pathlib import Path

BASE = Path("/home/aababc/stereo_cor2_ret/experiments/ret_tracking/results/ret_st1_velocity_aligned_integration")

print("=== 1. Window vs Full-Segment Comparison ===")
print(pd.read_csv(BASE / "tables/st1_window_vs_full_comparison.csv").to_string(index=False))

print("\n=== 2. Score Bias Summary ===")
print(pd.read_csv(BASE / "tables/st1_score_bias_summary.csv").to_string(index=False))

df = pd.read_csv(BASE / "tables/st1_ridge_hypotheses_all_datasets.csv", dtype={"dataset_id": str})

print("\n=== 3. Direction Class Counts per Dataset ===")
print(df.groupby(["dataset_id", "direction_class"]).size().unstack(fill_value=0))

print("\n=== 4. Case A (20101212): T41 (PA 47), T40 (PA 107), T51 (PA 163) ===")
d10 = df[(df["dataset_id"] == "20101212") & (df["pa_deg"].isin([47, 107, 163])) & (df["direction_class"] == "outward")]
print(d10.sort_values(["pa_deg", "score_c"], ascending=[True, False]).groupby("pa_deg").head(3)[
    ["pa_deg", "t_ref_utc", "v_kms", "r_ref_px", "active_start_utc", "active_end_utc", "n_valid", "score_a", "score_b", "score_c"]
].to_string(index=False))

print("\n=== 5. Case B (20240503): Broad CME around 2024-05-01 08:53 UTC (PA 120-320) ===")
d03 = df[(df["dataset_id"] == "20240503") & (df["pa_deg"].isin([120, 150, 180, 210, 240, 270, 300, 320])) & (df["direction_class"] == "outward") & (df["t_ref_utc"] < "2024-05-01 16:00:00")]
print(d03.sort_values(["pa_deg", "score_c"], ascending=[True, False]).groupby("pa_deg").head(1)[
    ["pa_deg", "t_ref_utc", "v_kms", "r_ref_px", "active_start_utc", "active_end_utc", "n_valid", "score_c"]
].to_string(index=False))

print("\n=== 6. Case C (20240510): Missing NE CME 15:23-23:53 UTC (PA 20-60) ===")
d2410 = df[(df["dataset_id"] == "20240510") & (df["pa_deg"].isin([15, 20, 25, 30, 40, 50, 60])) & (df["t_ref_utc"] >= "2024-05-10 15:00:00")]
print(d2410.sort_values(["pa_deg", "score_c"], ascending=[True, False]).groupby("pa_deg").head(3)[
    ["pa_deg", "direction_class", "t_ref_utc", "v_kms", "r_ref_px", "active_start_utc", "active_end_utc", "n_valid", "score_a", "score_b", "score_c"]
].to_string(index=False))
