import json
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

repo_root = Path("/home/aababc/stereo_cor2_ret")

datasets = {
    "20101212": {
        "detection_dir": repo_root / "runs/integrated_general_63_detection",
        "science_dir": repo_root / "runs/dual_archive_20101212/preprocessed",
        "raw_dir": repo_root / "runs/dual_archive_20101212",
    },
    "20240503": {
        "detection_dir": repo_root / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "science_dir": repo_root / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed",
    },
    "20240510": {
        "detection_dir": repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "science_dir": repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed",
    },
}

for name, dpaths in datasets.items():
    print("=" * 70)
    print(f"Auditing inputs for: {name}")
    science_dir = dpaths["science_dir"]
    det_dir = dpaths["detection_dir"]
    
    # 1. Manifest
    m = pd.read_csv(science_dir / "01_rd_manifest.csv")
    print(f"Manifest: {len(m)} pairs, columns: {list(m.columns)}")
    print(f"Pair index range: [{m['pair_index'].min()} .. {m['pair_index'].max()}]")
    print(f"Timestamp range: [{m['end_time'].min()} .. {m['end_time'].max()}]")
    
    # 2. RD and valid masks
    rd = np.load(science_dir / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(science_dir / "north_up_pair_valid_masks.npy", mmap_mode="r")
    print(f"RD array shape: {rd.shape}, dtype: {rd.dtype}, range: [{np.nanmin(rd):.4e} .. {np.nanmax(rd):.4e}]")
    print(f"Valid mask shape: {val.shape}, dtype: {val.dtype}, valid pixel sum range: [{val.sum(axis=(1,2)).min()} .. {val.sum(axis=(1,2)).max()}]")
    
    # Check if any frames have 0 valid pixels
    zero_val_frames = np.where(val.sum(axis=(1,2)) == 0)[0]
    print(f"Frames with 0 valid pixels: {len(zero_val_frames)}")
    
    # 3. WCS header
    hdr_str = (science_dir / "target_wcs_header.txt").read_text(encoding="utf-8")
    w = WCS(fits.Header.fromstring(hdr_str, sep="\n"))
    sx, sy = w.world_to_pixel_values(0.0, 0.0)
    print(f"Solar center from WCS: ({sx:.4f}, {sy:.4f})")
    
    # 4. Detection outputs
    det_summary = pd.read_csv(det_dir / "frame_detection_summary.csv")
    print(f"Detection summary: {len(det_summary)} rows")
    print("Status counts:")
    for k, v in det_summary["status"].value_counts().items():
        print(f"  {k}: {v}")
    print("usable_detection counts:")
    for k, v in det_summary["usable_detection"].value_counts().items():
        print(f"  {k}: {v}")
    
    raw = np.load(det_dir / "patch_state_p04.npy", mmap_mode="r")
    comp = np.load(det_dir / "patch_component_labels.npy", mmap_mode="r")
    print(f"patch_state_p04 shape: {raw.shape}, values: {np.unique(raw)}")
    print(f"patch_component_labels shape: {comp.shape}, max label: {comp.max()}")
    print(f"Active patches (state == 1) sum: {(raw == 1).sum()}")
    print(f"Active patches per frame min/mean/max: {(raw == 1).sum(axis=(1,2)).min()} / {(raw == 1).sum(axis=(1,2)).mean():.1f} / {(raw == 1).sum(axis=(1,2)).max()}")
