import pandas as pd
from pathlib import Path

repo_root = Path("/home/aababc/stereo_cor2_ret")
gr = pd.read_csv(repo_root / "experiments/ret_tracking/results/ret_i2_upstream_failure_audit/gate_rejection_audit.csv")

for d_id, grp in gr.groupby("dataset_id"):
    print("=" * 70)
    print(f"Dataset {d_id} Gate Rejection Breakdown ({len(grp)} tracks total):")
    print(f"Birth gate passed: {grp['birth_radius_gate_passed'].sum()} / {len(grp)}")
    print(f"Standard size gate passed: {grp['standard_size_gate_passed'].sum()} / {len(grp)}")
    print(f"Strict size gate passed: {grp['strict_size_gate_passed'].sum()} / {len(grp)}")
    
    print("\nStrict Size Gate Rejection Reasons:")
    print(grp["strict_size_gate_reason"].value_counts())
    
    # Check confirmed tracks with hits >= 3 that failed strict gate
    promising = grp[(grp["hits"] >= 3) & (~grp["strict_size_gate_passed"])]
    print(f"\nTracks with hits >= 3 that failed Strict Size Gate ({len(promising)} tracks):")
    for _, row in promising.head(10).iterrows():
        print(f"  T{row['track_id']:3d} | hits={row['hits']:2d} | dur={row['duration_min']:5.0f}m | owned_p={row['total_owned_patches']:3d} | f_with_p={row['frames_with_patches']:2d} | max_consec={row['max_consecutive_frames']:2d} | rej={row['strict_size_gate_reason']}")
