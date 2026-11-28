import numpy as np
import pandas as pd
from pathlib import Path
from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.ret_evidence_engine import (
    PolarGridGeometry,
    compute_pixel_evidence,
    apply_spatial_gaussian_spreading,
    sample_polar_evidence,
    accumulate_radial_evidence,
    detect_angular_candidates,
)
from experiments.ret_tracking.ret_tracker import RETConfig

repo_root = Path("/home/aababc/stereo_cor2_ret")
det_dir = repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc"
det_out = load_live_tracking_input(det_dir)
grid = PolarGridGeometry(sx=det_out.geometry.sx, sy=det_out.geometry.sy)
cfg = RETConfig(variant="RET-V2")

print("Tracing radial evidence in PA [20, 60] deg from frame 110 to 125:")

for f_idx in range(110, 126):
    fc = det_out.frame_cache[f_idx]
    p_idx = fc["pair_idx"]
    ts = fc["timestamp"]
    
    z_map = fc["z_global"]
    val_mask = fc["val"]
    ev_raw = compute_pixel_evidence(z_map, val_mask, formulation=cfg.evidence_formulation)
    ev_spread = apply_spatial_gaussian_spreading(ev_raw, val_mask, sigma_s=cfg.sigma_s)
    polar_ev, polar_val = sample_polar_evidence(ev_spread, val_mask, grid)
    a_raw, a_smooth, val_len = accumulate_radial_evidence(polar_ev, polar_val, grid)
    
    # Check polar evidence in PA 20 to 60 deg (indices 20 to 60)
    pa_indices = np.arange(20, 61)
    sector_polar = polar_ev[:, pa_indices]  # (n_r, n_pa)
    sector_profile = np.mean(sector_polar, axis=1)  # (n_r,)
    
    # Peak r, min r, front r
    max_val = np.max(sector_profile)
    pk_r = grid.r_bins[np.argmax(sector_profile)]
    
    # Lambda threshold
    lam = max(cfg.front_min_threshold, max_val * cfg.front_evidence_quantile)
    supp = np.where(sector_profile >= lam)[0]
    r_front_est = grid.r_bins[supp[-1]] if len(supp) > 0 else pk_r
    r_min_est = grid.r_bins[supp[0]] if len(supp) > 0 else pk_r
    
    # Also run candidates
    cands = detect_angular_candidates(
        a_smooth=a_smooth, polar_ev=polar_ev, grid=grid,
        min_prominence=cfg.min_prominence, min_separation_deg=cfg.min_separation_deg,
        min_lobe_width_deg=cfg.min_lobe_width_deg, max_lobe_width_deg=cfg.max_lobe_width_deg,
        front_evidence_quantile=cfg.front_evidence_quantile, front_min_threshold=cfg.front_min_threshold,
        lobe_width_mode=cfg.lobe_width_mode
    )
    ne_cands = [c for c in cands if 15 <= c.weighted_cpa_deg <= 65]
    c_str = ", ".join([f"[ID {c.candidate_id}: CPA={c.weighted_cpa_deg:.1f}°, W={c.pa_width_deg:.1f}°, r_pk={c.r_peak_px:.1f}, r_front={c.r_front_px:.1f}, prom={c.prominence:.1f}]" for c in ne_cands])
    
    print(f"F{f_idx:3d} (P{p_idx:3d}) | {ts} | Sec Max={max_val:5.2f}, r_pk={pk_r:5.1f}px, r_min={r_min_est:5.1f}px, r_front={r_front_est:5.1f}px | Candidates in [15, 65]°: {c_str if c_str else 'NONE'}")
