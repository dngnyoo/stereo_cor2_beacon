import json
from pathlib import Path
import pandas as pd
import numpy as np

repo_root = Path("/home/aababc/stereo_cor2_ret")

datasets = {
    "20101212": repo_root / "runs/integrated_general_63_detection",
    "20240503": repo_root / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
    "20240510": repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
}

for name, det_dir in datasets.items():
    print("=" * 60)
    print(f"Dataset: {name} ({det_dir})")
    meta = json.loads((det_dir / "detection_metadata.json").read_text())
    science_dir = Path(meta["input_dir"])
    print(f"Science dir: {science_dir}")
    
    det_summary = pd.read_csv(det_dir / "frame_detection_summary.csv")
    manifest = pd.read_csv(science_dir / "01_rd_manifest.csv")
    
    print(f"Manifest total rows: {len(manifest)}")
    print(f"Detection summary total rows: {len(det_summary)}")
    print("Detection summary status values:")
    print(det_summary["status"].value_counts(dropna=False))
    print("Detection summary usable_detection values:")
    print(det_summary["usable_detection"].value_counts(dropna=False))
    if "in_requested_date" in det_summary.columns:
        print("in_requested_date values:")
        print(det_summary["in_requested_date"].value_counts(dropna=False))
    if "exclusion_reason" in det_summary.columns:
        print("exclusion_reason values:")
        print(det_summary["exclusion_reason"].value_counts(dropna=False))
    elif "reason" in det_summary.columns:
        print("reason values:")
        print(det_summary["reason"].value_counts(dropna=False))
    else:
        # find any column with reason or rejection
        cols = [c for c in det_summary.columns if "reason" in c.lower() or "reject" in c.lower() or "exclu" in c.lower() or "flag" in c.lower()]
        print(f"Reason/rejection columns: {cols}")
        for c in cols:
            print(f"{c}:", det_summary[c].value_counts(dropna=False))
            
    print(f"Columns in det_summary: {list(det_summary.columns)}")
    print(f"Columns in manifest: {list(manifest.columns)}")
