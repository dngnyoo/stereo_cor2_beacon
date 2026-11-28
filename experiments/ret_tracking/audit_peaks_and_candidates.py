import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_prominences, peak_widths
from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.ret_evidence_engine import (
    PolarGridGeometry,
    compute_pixel_evidence,
    apply_spatial_gaussian_spreading,
    sample_polar_evidence,
    accumulate_radial_evidence,
    detect_angular_candidates,
)
from experiments.ret_tracking.ret_tracker import RETConfig, RadialEvidenceTracker
from cme_pipeline.utils.geometry import circular_diff_deg

repo_root = Path("/home/aababc/stereo_cor2_ret")

datasets = {
    "20101212": repo_root / "runs/integrated_general_63_detection",
    "20240503": repo_root / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
    "20240510": repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
}

for d_id, det_dir in datasets.items():
    print("=" * 70)
    print(f"Deep Audit of Candidate Extraction & Tracking for: {d_id}")
    det_out = load_live_tracking_input(det_dir)
    grid = PolarGridGeometry(sx=det_out.geometry.sx, sy=det_out.geometry.sy)
    cfg = RETConfig(variant="RET-V2")
    
    total_peaks_found = 0
    peaks_rej_prominence = 0
    peaks_rej_width = 0
    candidates_admitted = 0
    
    birth_admitted = 0
    birth_rejected_front = 0
    
    n_frames = len(det_out.frame_cache)
    
    for f_idx, fc in enumerate(det_out.frame_cache):
        z_map = fc["z_global"]
        valid_mask = fc["val"]
        
        # 1. Pixel evidence
        ev_raw = compute_pixel_evidence(z_map, valid_mask, formulation=cfg.evidence_formulation)
        ev_spread = apply_spatial_gaussian_spreading(ev_raw, valid_mask, sigma_s=cfg.sigma_s)
        polar_ev, polar_val = sample_polar_evidence(ev_spread, valid_mask, grid)
        a_raw, a_smooth, val_len = accumulate_radial_evidence(
            polar_ev, polar_val, grid,
            angular_smooth_sigma_deg=cfg.angular_smooth_sigma_deg,
            normalize_by_length=cfg.normalize_by_length
        )
        
        # Extended array for peak finding
        pad_len = 60
        n_pa = len(a_smooth)
        a_ext = np.concatenate([a_smooth[-pad_len:], a_smooth, a_smooth[:pad_len]])
        
        # Find raw peaks with zero prominence first to see ALL local maxima
        all_pks, all_props = find_peaks(a_ext, distance=int(round(cfg.min_separation_deg)))
        proms = peak_prominences(a_ext, all_pks)[0]
        widths, _, _, _ = peak_widths(a_ext, all_pks, rel_height=0.70)
        
        # Primary peaks
        for pk_idx, pk in enumerate(all_pks):
            if pad_len <= pk < pad_len + n_pa:
                total_peaks_found += 1
                pr = proms[pk_idx]
                w = widths[pk_idx]
                if pr < cfg.min_prominence:
                    peaks_rej_prominence += 1
                elif w < cfg.min_lobe_width_deg:
                    peaks_rej_width += 1
                else:
                    candidates_admitted += 1
                    
        # Now run official detect_angular_candidates
        cands = detect_angular_candidates(
            a_smooth=a_smooth,
            polar_ev=polar_ev,
            grid=grid,
            min_prominence=cfg.min_prominence,
            min_separation_deg=cfg.min_separation_deg,
            min_lobe_width_deg=cfg.min_lobe_width_deg,
            max_lobe_width_deg=cfg.max_lobe_width_deg,
            front_evidence_quantile=cfg.front_evidence_quantile,
            front_min_threshold=cfg.front_min_threshold,
            lobe_width_mode=cfg.lobe_width_mode,
        )
        
        for c in cands:
            if c.r_front_px > cfg.r_birth_max:
                birth_rejected_front += 1
            else:
                birth_admitted += 1

    print(f"Total angular peaks checked: {total_peaks_found}")
    print(f"Peaks rejected by prominence (< {cfg.min_prominence}): {peaks_rej_prominence} ({peaks_rej_prominence/max(1,total_peaks_found)*100:.1f}%)")
    print(f"Peaks rejected by prominence width (< {cfg.min_lobe_width_deg} deg): {peaks_rej_width} ({peaks_rej_width/max(1,total_peaks_found)*100:.1f}%)")
    print(f"Candidates extracted by detect_angular_candidates: {birth_admitted + birth_rejected_front}")
    print(f"Candidates with r_front <= r_birth_max ({cfg.r_birth_max} px): {birth_admitted}")
    print(f"Candidates with r_front > r_birth_max ({cfg.r_birth_max} px): {birth_rejected_front} ({birth_rejected_front/max(1, birth_admitted + birth_rejected_front)*100:.1f}%)")
