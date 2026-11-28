r"""Generate 7-Panel Synchronized Diagnostics for Key Frames Across All Datasets in RET-I2."""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.io import fits
from astropy.wcs import WCS

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.run_cross_date_generalization_experiment import (
    generate_7panel_diagnostic,
    DatasetSpec,
    COLOR_REC,
    get_color_for_track,
)

repo_root = Path("/home/aababc/stereo_cor2_ret")
out_base = repo_root / "experiments/ret_tracking/results/ret_i2_cross_date_generalization"
diag_dir = out_base / "diagnostics"
tables_dir = out_base / "tables"
metrics_dir = out_base / "metrics"
runs_dir = out_base / "runs"

datasets = [
    DatasetSpec(
        dataset_id="20101212",
        display_name="2010-12-12 (Reference Benchmark)",
        detection_dir=repo_root / "runs/integrated_general_63_detection",
        rsun_px=8.163,
        occulter_inner_radius_px=16.326,
        solar_radius_km=695700.0,
    ),
    DatasetSpec(
        dataset_id="20240503",
        display_name="2024-05-03 (Solar Max Precursor)",
        detection_dir=repo_root / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        rsun_px=8.519214794390491,
        occulter_inner_radius_px=17.038429588780982,
        solar_radius_km=695700.0,
    ),
    DatasetSpec(
        dataset_id="20240510",
        display_name="2024-05-10 (Solar Max Superstorm)",
        detection_dir=repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        rsun_px=8.525012615299058,
        occulter_inner_radius_px=17.050025230598116,
        solar_radius_km=695700.0,
    ),
]

key_pairs_map = {
    "20101212": [36, 39, 44, 48, 52],
    "20240503": [105, 118, 135, 138],
    "20240510": [69, 86, 114, 118],
}

for dspec in datasets:
    d_id = dspec.dataset_id
    print(f"\nGenerating 7-panel diagnostics for {dspec.display_name} ({d_id})...")

    det_out = load_live_tracking_input(dspec.detection_dir)
    det_out.geometry.rsun_px = dspec.rsun_px
    det_out.geometry.occulter_inner_radius_px = dspec.occulter_inner_radius_px
    geom = det_out.geometry

    df_trk = pd.read_csv(metrics_dir / f"tracks_RET_V2_{d_id}.csv")
    cat_df = pd.read_csv(tables_dir / f"cme_event_catalog_g_strict_r1_{d_id}.csv")
    own_masks = np.load(metrics_dir / f"ownership_masks_{d_id}.npy")

    rd_imgs = np.load(Path(det_out.dataset_metadata["science_dir"]) / "north_up_RD_DNs_per_second.npy", mmap_mode="r")

    # Load R1 outputs from saved stage runs
    run_r1 = runs_dir / f"{d_id}_G_strict_R1/G_strict_R1"
    rec_r1_npz = np.load(run_r1 / "arrays/family_recovered_patch_masks.npz")
    seg_r1_npz = np.load(run_r1 / "arrays/family_pixel_masks.npz")

    admitted_fids = cat_df["family_id"].tolist()
    admitted_tids = [int(fid.replace("FAM_T", "")) for fid in admitted_fids]

    pairs_to_render = key_pairs_map[d_id]
    for p_num in pairs_to_render:
        match_idx = det_out.manifest_df[det_out.manifest_df["pair_index"] == p_num].index
        if not len(match_idx):
            continue
        f_idx = int(match_idx[0])
        ts_str = str(det_out.manifest_df.iloc[f_idx]["end_time"])

        det_m = det_out.patch_activation_grid4[f_idx]
        tracks_f = df_trk[df_trk["frame_idx"] == f_idx]

        # R0: Directly from ownership masks for admitted tracks
        r0_m = np.where(np.isin(own_masks[f_idx], admitted_tids), own_masks[f_idx], 0)
        r1_m = np.zeros((64, 64), dtype=int)

        for tid in admitted_tids:
            # Check key variants in NPZ
            k_candidates = [f"mask_rec_FAM_T{tid:02d}", f"mask_rec_FAM_T{tid}", f"rec_FAM_T{tid:02d}", f"rec_FAM_T{tid}"]
            for k in k_candidates:
                if k in rec_r1_npz:
                    arr1 = rec_r1_npz[k]
                    if arr1[f_idx].any():
                        r1_m[arr1[f_idx]] = tid
                    break

        seg_f = {}
        for fid in admitted_fids:
            for k in [f"mask_{fid}", fid]:
                if k in seg_r1_npz:
                    seg_f[fid] = seg_r1_npz[k][f_idx]
                    break

        out_img = diag_dir / f"7panel_{d_id}_pair_{p_num:03d}.png"
        generate_7panel_diagnostic(
            f_idx=f_idx,
            pair_idx=p_num,
            timestamp_str=ts_str,
            rd_image=rd_imgs[f_idx],
            det_patches=det_m,
            tracks_in_frame=tracks_f,
            r0_masks=r0_m,
            r1_masks=r1_m,
            seg_masks_r1=seg_f,
            admitted_tids=admitted_tids,
            geom=geom,
            events_df=cat_df,
            dataset_id=d_id,
            out_path=out_img,
        )
        print(f"[{d_id}]   Rendered 7-panel frame: {out_img.name}")

print("\nAll 7-panel diagnostics generated successfully.")
