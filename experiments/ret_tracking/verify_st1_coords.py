import json
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")
ST0_VOL_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence/evidence_volumes"
AUDIT_CSV = REPO_ROOT / "experiments/ret_tracking/results/ret_i2_upstream_failure_audit/tracking_association_audit.csv"

audit_df = pd.read_csv(AUDIT_CSV, dtype={"dataset_id": str})
df_2010 = audit_df[audit_df["dataset_id"] == "20101212"]

print("=== 2010-12-12 RET-V2 Track Coordinates ===")
for tid in [40, 41, 51]:
    sub = df_2010[(df_2010["matched_track_id"] == tid) | (df_2010["new_track_id"] == tid)].sort_values("pair_index")
    cpa_min = sub["candidate_cpa_deg"].min()
    cpa_max = sub["candidate_cpa_deg"].max()
    cpa_mean = sub["candidate_cpa_deg"].mean()
    r_min = sub["candidate_r_front_px"].min()
    r_max = sub["candidate_r_front_px"].max()
    print(f"Track T{tid}: n_obs={len(sub)}, CPA min={cpa_min:.1f}, max={cpa_max:.1f}, mean={cpa_mean:.1f}")
    print(f"   pairs: {sub['pair_index'].min()}..{sub['pair_index'].max()}, r_front: {r_min:.1f}..{r_max:.1f} px")
    print(f"   time: {sub['timestamp'].iloc[0]} -> {sub['timestamp'].iloc[-1]}")
    for _, row in sub.head(3).iterrows():
        print(f"     pair {row['pair_index']}: CPA={row['candidate_cpa_deg']:.1f} deg, r_front={row['candidate_r_front_px']:.1f} px, W={row['candidate_width_deg']:.1f} deg")

print("\n=== ST0 Evidence Volumes Verification ===")
for did in ["20101212", "20240503", "20240510"]:
    npz = np.load(ST0_VOL_DIR / f"{did}_polar_evidence_volume.npz")
    meta = json.loads(str(npz["metadata_json"]))
    vol_ev = npz["volume_ev"]
    vol_val = npz["volume_val"]
    ts_str = npz["timestamps_str"]
    ts_unix = npz["timestamps_unix"]
    r_px = npz["r_bins_px"]
    r_rs = npz["r_bins_rsun"]
    pa = npz["pa_bins_deg"]
    usable = npz["usable_detections"]
    gaps = npz["is_large_gaps"]
    dt_min = np.diff(ts_unix) / 60.0
    print(f"[{did}] shape={vol_ev.shape}, r_px=[{r_px[0]:.2f}, {r_px[-1]:.2f}], rsun_px={meta['rsun_px']:.4f}, r_rsun=[{r_rs[0]:.2f}, {r_rs[-1]:.2f}]")
    print(f"   PA=[{pa[0]:.1f}, {pa[-1]:.1f}] (len={len(pa)}), usable={usable.sum()}/{len(usable)}, large_gaps={gaps.sum()}")
    print(f"   dt_min: min={dt_min.min():.2f}, median={np.median(dt_min):.2f}, max={dt_min.max():.2f}")
    # Check where peak evidence occurs on 20101212 at pair 36 (idx 35)
    if did == "20101212":
        p36_ev = vol_ev[35]  # (101, 360)
        ang_prof = p36_ev.sum(axis=0)
        top_pas = np.argsort(ang_prof)[::-1][:10]
        print(f"   Pair 36 ({ts_str[35]}) top PAs by radial sum: {[(int(p), round(float(ang_prof[p]), 1)) for p in top_pas]}")
