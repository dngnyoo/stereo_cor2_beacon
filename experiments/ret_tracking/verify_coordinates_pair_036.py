"""Comprehensive numerical verification of coordinate conventions for Pair 36."""
import numpy as np
import pandas as pd
from astropy.wcs import WCS
from astropy.io import fits
from pathlib import Path

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.ret_patch_association import run_patch_association_experiment

repo_root = Path("/home/aababc/stereo_cor2_ret").resolve()
det_dir = repo_root / "runs/integrated_general_63_detection"
tracks_csv = repo_root / "experiments/ret_tracking/results/ret_v2_elapsed_time/metrics/tracks_RET_V2.csv"

det_out = load_live_tracking_input(det_dir)
df_tracks = pd.read_csv(tracks_csv)
geom = det_out.geometry
sx, sy = geom.sx, geom.sy

# 1. Run patch association under O1 (patch_center)
masks_O1, diag_df, cont_df, _ = run_patch_association_experiment(
    det_out=det_out,
    tracks_df=df_tracks,
    config_mode="O1",
    eligibility_mode="patch_center",
)

pair_idx = 35 # 0-indexed for Pair 36 (frame_idx=35)
f_tracks = df_tracks[df_tracks["frame_idx"] == pair_idx]
ownership_mask = masks_O1[pair_idx]

print("=== 1. PAIR 36 TRACK ATTRIBUTES ===")
print(f_tracks[["track_id", "cpa_deg", "pa_start_deg", "pa_width_deg", "r_front_px", "r_min_px"]].to_string())

print("\n=== 2. CARDINAL MAPPING VERIFICATION (r=50 px) ===")
# Canonical formula:
# x = sx - r * sin(PA)
# y = sy + r * cos(PA)
cardinals = [
    ("North", 0.0),
    ("North-East", 45.0),
    ("East", 90.0),
    ("South-East", 135.0),
    ("South", 180.0),
    ("South-West", 225.0),
    ("West", 270.0),
    ("North-West", 315.0),
]

wcs_hdr = fits.Header.fromstring(geom.wcs_header_str, sep="\n")
wcs = WCS(wcs_hdr)

print(f"{'Direction':12s} | {'PA (deg)':8s} | {'x (col)':7s} | {'y (row)':7s} | {'WCS Lon':8s} | {'WCS Lat':8s} | {'Recovered PA':12s} | {'Recovered r':11s}")
print("-" * 85)
for name, pa in cardinals:
    rad = np.radians(pa)
    x = sx - 50.0 * np.sin(rad)
    y = sy + 50.0 * np.cos(rad)
    world = wcs.pixel_to_world_values(x, y)
    lon = (float(world[0]) + 180.0) % 360.0 - 180.0
    lat = float(world[1])
    rec_pa = float(np.degrees(np.arctan2(-lon, lat)) % 360.0)
    rec_r = float(np.hypot(x - sx, y - sy))
    print(f"{name:12s} | {pa:8.1f} | {x:7.2f} | {y:7.2f} | {lon:8.3f} | {lat:8.3f} | {rec_pa:12.2f} | {rec_r:11.2f}")

print("\n=== 3. TRACK 40 & TRACK 41 NUMERICAL VERIFICATION ===")
records = []
for tid in [40, 41]:
    row = f_tracks[f_tracks["track_id"] == tid].iloc[0]
    cpa = row["cpa_deg"]
    p_start = row["pa_start_deg"]
    p_end = (p_start + row["pa_width_deg"]) % 360.0
    rf = row["r_front_px"]
    rm = row["r_min_px"]

    # Buggy formula (from run_patch_association_experiment.py):
    # arc_rad = np.radians(90.0 - pa)
    # fx = sx + rf * cos(arc_rad) = sx + rf * sin(pa)
    # fy = sy + rf * sin(arc_rad) = sy + rf * cos(pa)
    fx_bug = sx + rf * np.sin(np.radians(cpa))
    fy_bug = sy + rf * np.cos(np.radians(cpa))

    # Correct formula:
    fx_cor = sx - rf * np.sin(np.radians(cpa))
    fy_cor = sy + rf * np.cos(np.radians(cpa))

    # Find assigned patches
    pr, pc = np.where(ownership_mask == tid)
    patch_x = pc * 4.0 + 1.5
    patch_y = pr * 4.0 + 1.5
    patch_rads = geom.patch_rad[pr, pc]
    patch_pas = geom.patch_pa[pr, pc]

    dist_bug = np.hypot(patch_x.mean() - fx_bug, patch_y.mean() - fy_bug)
    dist_cor = np.hypot(patch_x.mean() - fx_cor, patch_y.mean() - fy_cor)

    print(f"\n--- Track {tid} ---")
    print(f"  CPA={cpa:.1f}°, PA range=[{p_start:.1f}°, {p_end:.1f}°], r=[{rm:.1f}, {rf:.1f}] px")
    print(f"  Buggy Front Center:   x={fx_bug:.2f} (col), y={fy_bug:.2f} (row)")
    print(f"  Correct Front Center: x={fx_cor:.2f} (col), y={fy_cor:.2f} (row)")
    print(f"  Assigned patches: {len(pr)}")
    print(f"  Patch pixel bounds: x in [{patch_x.min():.1f}, {patch_x.max():.1f}], y in [{patch_y.min():.1f}, {patch_y.max():.1f}]")
    print(f"  Patch radial bounds: r in [{patch_rads.min():.1f}, {patch_rads.max():.1f}] px")
    print(f"  Patch PA bounds: PA in [{patch_pas.min():.1f}, {patch_pas.max():.1f}] deg")
    print(f"  Mean patch center: x_mean={patch_x.mean():.2f}, y_mean={patch_y.mean():.2f}")
    print(f"  Distance from Buggy Front:   {dist_bug:.2f} px")
    print(f"  Distance from Correct Front: {dist_cor:.2f} px")

    records.append({
        "track_id": tid,
        "cpa_deg": cpa,
        "pa_start_deg": p_start,
        "pa_end_deg": p_end,
        "r_min_px": rm,
        "r_front_px": rf,
        "buggy_fx": fx_bug,
        "buggy_fy": fy_bug,
        "correct_fx": fx_cor,
        "correct_fy": fy_cor,
        "n_patches": len(pr),
        "patch_x_min": patch_x.min(),
        "patch_x_max": patch_x.max(),
        "patch_y_min": patch_y.min(),
        "patch_y_max": patch_y.max(),
        "patch_x_mean": patch_x.mean(),
        "patch_y_mean": patch_y.mean(),
        "dist_to_buggy_front": dist_bug,
        "dist_to_correct_front": dist_cor,
    })

df_audit = pd.DataFrame(records)
df_audit.to_csv(repo_root / "experiments/ret_tracking/results/coord_verification_pair_036.csv", index=False)
print("\nSaved coord_verification_pair_036.csv")
