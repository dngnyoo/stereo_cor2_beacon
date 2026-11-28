import json
from pathlib import Path
import pandas as pd

repo_root = Path("/home/aababc/stereo_cor2_ret")

datasets = {
    "20101212": repo_root / "runs/integrated_general_63_detection",
    "20240503": repo_root / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
    "20240510": repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
}

for name, det_dir in datasets.items():
    print("=" * 60)
    print(f"Dataset: {name}")
    det_summary = pd.read_csv(det_dir / "frame_detection_summary.csv")
    for status, grp in det_summary.groupby("status"):
        p_min, p_max = grp["pair_index"].min(), grp["pair_index"].max()
        t_min, t_max = grp["end_time"].min(), grp["end_time"].max()
        print(f"  Status {status:18s}: {len(grp):3d} pairs | pair_idx [{p_min:3d} .. {p_max:3d}] | time [{t_min} .. {t_max}]")
