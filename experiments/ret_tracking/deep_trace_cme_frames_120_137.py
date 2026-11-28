import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS
from scipy.signal import find_peaks, peak_prominences, peak_widths
from scipy.optimize import linear_sum_assignment

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.ret_evidence_engine import (
    PolarGridGeometry,
    compute_pixel_evidence,
    apply_spatial_gaussian_spreading,
    sample_polar_evidence,
    accumulate_radial_evidence,
    detect_angular_candidates,
    RadialCandidate,
)
from experiments.ret_tracking.ret_tracker import (
    RETConfig,
    RadialEvidenceTracker,
    RETTrack,
    RETTrackObservation,
)
from cme_pipeline.utils.geometry import circular_diff_deg

repo_root = Path("/home/aababc/stereo_cor2_ret")
det_dir = repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc"
det_out = load_live_tracking_input(det_dir)
grid = PolarGridGeometry(sx=det_out.geometry.sx, sy=det_out.geometry.sy)
cfg = RETConfig(variant="RET-V2")

print("=" * 80)
print("DEEP TRACE: Frames 120-137 (Pairs 121-138) on 2024-05-10 for CME around PA 20-60 deg")
print("=" * 80)

# We will run the tracker up to frame 137, instrumenting the exact step in frames 120-137.
tracker = RadialEvidenceTracker(config=cfg, grid=grid)

records = []

for f_idx in range(len(det_out.frame_cache)):
    fc = det_out.frame_cache[f_idx]
    p_idx = fc["pair_idx"]
    ts = fc["timestamp"]
    z_map = fc["z_global"]
    val_mask = fc["val"]
    
    # Active tracks BEFORE step
    active_before_ids = [
        tid for tid, trk in tracker.tracks.items()
        if trk.status in ("tentative", "confirmed")
    ]
    
    # We step normally, but if f_idx in 120..137, we capture exhaustive diagnostics
    ev_raw = compute_pixel_evidence(z_map, val_mask, formulation=cfg.evidence_formulation)
    ev_spread = apply_spatial_gaussian_spreading(ev_raw, val_mask, sigma_s=cfg.sigma_s)
    polar_ev, polar_val = sample_polar_evidence(ev_spread, val_mask, grid)
    a_raw, a_smooth, val_len = accumulate_radial_evidence(
        polar_ev, polar_val, grid,
        angular_smooth_sigma_deg=cfg.angular_smooth_sigma_deg,
        normalize_by_length=cfg.normalize_by_length
    )
    
    # Peak finding on extended array
    pad_len = 60
    n_pa = len(a_smooth)
    a_ext = np.concatenate([a_smooth[-pad_len:], a_smooth, a_smooth[:pad_len]])
    all_pks, _ = find_peaks(a_ext, distance=int(round(cfg.min_separation_deg)))
    proms = peak_prominences(a_ext, all_pks)[0]
    widths, _, left_ips, right_ips = peak_widths(a_ext, all_pks, rel_height=0.70)
    
    frame_peaks = []
    for pk_idx, pk in enumerate(all_pks):
        orig_pa_idx = (pk - pad_len) % n_pa
        if pad_len <= pk < pad_len + n_pa:
            theta_p = float(grid.pa_bins[orig_pa_idx])
            pr = float(proms[pk_idx])
            w_deg = float(widths[pk_idx])
            pk_ev = float(a_smooth[orig_pa_idx])
            frame_peaks.append({
                "pa_idx": orig_pa_idx,
                "pa_deg": theta_p,
                "prominence": pr,
                "width_deg": w_deg,
                "evidence": pk_ev,
            })
            
    # Detect official candidates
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
    
    # Step tracker and capture result
    res = tracker.step(f_idx, ts, z_map, val_mask)
    
    if 120 <= f_idx <= 137:
        # Detailed focus on CME in PA [10, 75]
        cme_peaks = [p for p in frame_peaks if 10.0 <= p["pa_deg"] <= 75.0]
        cme_cands = [c for c in cands if 10.0 <= c.weighted_cpa_deg <= 75.0]
        
        # Check active tracks in or near this sector
        cme_active_trks = [
            trk for trk in tracker.tracks.values()
            if trk.status in ("tentative", "confirmed") and abs(circular_diff_deg(trk.current_cpa, 40.0)) <= 40.0
        ]
        
        # Record frame entry
        print(f"\n================================================================================")
        print(f"FRAME {f_idx:3d} | PAIR {p_idx:3d} | TIME: {ts}")
        print(f"================================================================================")
        print(f"1. PEAKS IN PA [10, 75] deg ({len(cme_peaks)} peaks):")
        for p in cme_peaks:
            pass_prom = (p["prominence"] >= cfg.min_prominence)
            pass_w = (p["width_deg"] >= cfg.min_lobe_width_deg)
            rej = "ELIGIBLE" if (pass_prom and pass_w) else ("PROMINENCE_LT_3" if not pass_prom else "WIDTH_LT_8")
            print(f"   - Peak @ PA = {p['pa_deg']:5.1f}° | Ev = {p['evidence']:6.2f} | Prom = {p['prominence']:5.2f} | Width = {p['width_deg']:5.1f}° | Status: {rej}")
            
        print(f"\n2. EXTRACTED LOBE CANDIDATES IN PA [10, 75] deg ({len(cme_cands)} lobes):")
        for c in cme_cands:
            # Check radial profile details
            rp = c.radial_profile
            max_r_val = float(np.max(rp))
            r_pk_idx = int(np.argmax(rp))
            r_pk = float(grid.r_bins[r_pk_idx])
            lam = max(cfg.front_min_threshold, max_r_val * cfg.front_evidence_quantile)
            supp = np.where(rp >= lam)[0]
            
            # Check if there is a distinct secondary peak or outer noise
            # Find local maxima in radial profile
            r_pks, _ = find_peaks(rp)
            r_pks_radii = [float(grid.r_bins[i]) for i in r_pks]
            
            print(f"   - Candidate ID {c.candidate_id}:")
            print(f"       CPA = {c.weighted_cpa_deg:5.1f}° (Peak PA = {c.peak_pa_deg:5.1f}°)")
            print(f"       Lobe Arc = [{c.pa_start_deg:5.1f}°, {c.pa_end_deg:5.1f}°] | Width = {c.pa_width_deg:5.1f}°")
            print(f"       r_peak = {c.r_peak_px:5.1f} px ({c.r_peak_px / 8.525:.2f} R_sun) | max_ev = {max_r_val:.2f}")
            print(f"       r_front = {c.r_front_px:5.1f} px ({c.r_front_px / 8.525:.2f} R_sun) | lambda_thresh = {lam:.3f}")
            print(f"       Radial peaks along lobe: {r_pks_radii}")
            print(f"       Valley Boundaries: Left = {c.left_valley_pa_deg}, Right = {c.right_valley_pa_deg}")
            print(f"       Birth Allowed: {c.r_front_px <= cfg.r_birth_max} (r_front <= {cfg.r_birth_max} px)")
            
        print(f"\n3. TRACKING & ASSOCIATION DECISIONS:")
        matched_map = {cid: tid for tid, cid in res.matched_tracks}
        for c in cme_cands:
            cid = c.candidate_id
            if cid in matched_map:
                tid = matched_map[cid]
                trk = tracker.tracks[tid]
                print(f"   * Candidate {cid} MATCHED to existing Track T{tid} (Hits = {trk.hits}, vr_smooth = {trk.current_vr:.1f} px/hr)")
            else:
                if c.r_front_px > cfg.r_birth_max:
                    print(f"   * Candidate {cid} UNMATCHED -> BIRTH REJECTED: r_front ({c.r_front_px:.1f} px) > r_birth_max ({cfg.r_birth_max:.1f} px)")
                else:
                    print(f"   * Candidate {cid} UNMATCHED -> BIRTH ACCEPTED: Initiated new track in newly_born: {res.newly_born_tracks}")
                    
        print(f"\n4. ACTIVE TRACKS IN/NEAR SECTOR ({len(cme_active_trks)} tracks):")
        for trk in cme_active_trks:
            print(f"   - Track T{trk.track_id} | Status: {trk.status} | Hits: {trk.hits} | Missed: {trk.missed_count} | CPA = {trk.current_cpa:.1f}° | r_front = {trk.current_r_front:.1f} px | vr = {trk.current_vr:.1f} px/hr")

print("\nDeep trace completed successfully!")
