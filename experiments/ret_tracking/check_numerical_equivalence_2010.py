import numpy as np
import pandas as pd
from pathlib import Path
from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.run_ret_v2_experiment import RETV2ExperimentRunner

repo_root = Path("/home/aababc/stereo_cor2_ret")

print("Checking numerical equivalence of z_global and valid masks on 20101212...")

# 1. Load from RET-V2 experiment runner
runner = RETV2ExperimentRunner(repo_root)
z_maps_ref = runner.z_maps
valid_masks_ref = runner.valid_masks

# 2. Load from live tracking input
det_out = load_live_tracking_input(repo_root / "runs/integrated_general_63_detection")
z_maps_live = np.stack([fc["z_global"] for fc in det_out.frame_cache])
valid_masks_live = np.stack([fc["val"] for fc in det_out.frame_cache])

diff_z = np.abs(z_maps_ref - z_maps_live)
max_diff_z = float(np.nanmax(diff_z))
mean_diff_z = float(np.nanmean(diff_z))
masks_equal = np.array_equal(valid_masks_ref, valid_masks_live)

print(f"Max absolute z-score difference: {max_diff_z:.8e}")
print(f"Mean absolute z-score difference: {mean_diff_z:.8e}")
print(f"Valid masks identical: {masks_equal}")

# Check RD image equivalence
rd_images_ref = runner.rd_images
rd_images_live = np.stack([fc["rd"] for fc in det_out.frame_cache])
diff_rd = np.abs(rd_images_ref - rd_images_live)
print(f"Max absolute RD image difference: {np.nanmax(diff_rd):.8e}")

print("Input consistency audit complete for 2010 reference!")
