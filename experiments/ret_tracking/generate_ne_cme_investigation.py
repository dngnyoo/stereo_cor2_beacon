r"""Focused CME Failure Investigation: Frames 120-137 (Pairs 121-138) on 2024-05-10.

Traces the visually continuous Upper-Left CME (PA ~ 20-60 degrees) frame-by-frame.
Explains why an outward-propagating CME fails to produce a continuous RET track.
Generates:
- Structured frame-by-frame CSV table: tables/ne_cme_lifecycle_trace_frames_120_137.csv
- Focused 8-panel diagnostic figures for key frames
- Focused animated GIF: animations/ne_cme_propagation_frames_120_137.gif
- Technical analysis report: NE_CME_INVESTIGATION.md
"""

from __future__ import annotations

import json
import math
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image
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


def run_ne_cme_investigation():
    repo_root = Path("/home/aababc/stereo_cor2_ret")
    out_base = repo_root / "experiments/ret_tracking/results/ret_i2_upstream_failure_audit"
    tables_dir = out_base / "tables"
    anim_dir = out_base / "animations"
    diag_dir = out_base / "diagnostics"

    for d in (tables_dir, anim_dir, diag_dir):
        d.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("STARTING FOCUSED NE CME INVESTIGATION (Frames 120-137, 2024-05-10)")
    print("=" * 80)

    det_dir = repo_root / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc"
    det_out = load_live_tracking_input(det_dir)
    rsun_px = 8.525012615299058
    occulter_px = 17.050025230598116
    det_out.geometry.rsun_px = rsun_px
    det_out.geometry.occulter_inner_radius_px = occulter_px

    sx, sy = det_out.geometry.sx, det_out.geometry.sy
    grid = PolarGridGeometry(sx=sx, sy=sy)
    cfg = RETConfig(variant="RET-V2")
    tracker = RadialEvidenceTracker(config=cfg, grid=grid)

    temp_img_dir = out_base / "_temp_ne_cme_frames"
    temp_img_dir.mkdir(parents=True, exist_ok=True)

    trace_records = []

    # Run tracker up to frame 137
    for f_idx in range(len(det_out.frame_cache)):
        fc = det_out.frame_cache[f_idx]
        p_idx = fc["pair_idx"]
        ts = fc["timestamp"]
        ts_str = str(ts)
        z_map = fc["z_global"]
        val_mask = fc["val"]

        # Track state BEFORE step
        active_before = {
            tid: trk for tid, trk in tracker.tracks.items()
            if trk.status in ("tentative", "confirmed")
        }

        # Cadence check
        dt_min = 30.0
        gap_termination = False
        if tracker.previous_timestamp is not None:
            dt_sec = (ts - tracker.previous_timestamp).total_seconds()
            dt_min = dt_sec / 60.0
            if dt_min > cfg.max_dt_gap_min:
                gap_termination = True

        # Process evidence
        ev_raw = compute_pixel_evidence(z_map, val_mask, formulation=cfg.evidence_formulation)
        ev_spread = apply_spatial_gaussian_spreading(ev_raw, val_mask, sigma_s=cfg.sigma_s)
        polar_ev, polar_val = sample_polar_evidence(ev_spread, val_mask, grid)
        a_raw, a_smooth, val_len = accumulate_radial_evidence(
            polar_ev, polar_val, grid,
            angular_smooth_sigma_deg=cfg.angular_smooth_sigma_deg,
            normalize_by_length=cfg.normalize_by_length
        )

        # Extended peak detection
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
                frame_peaks.append({
                    "pa_idx": orig_pa_idx,
                    "pa_deg": float(grid.pa_bins[orig_pa_idx]),
                    "prominence": float(proms[pk_idx]),
                    "width_deg": float(widths[pk_idx]),
                    "evidence": float(a_smooth[orig_pa_idx]),
                })

        # Official candidates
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

        # Step tracker
        res = tracker.step(f_idx, ts, z_map, val_mask)

        # If inside target window [120, 137], perform deep analysis and render
        if 120 <= f_idx <= 137:
            print(f"[{f_idx:3d}] Tracing Pair {p_idx:03d} ({ts_str[:19]})...")

            # Sector filter: PA in [5, 80] deg (NE quadrant)
            sector_peaks = [p for p in frame_peaks if 5.0 <= p["pa_deg"] <= 80.0]
            sector_cands = [c for c in cands if 5.0 <= c.weighted_cpa_deg <= 80.0]

            # Primary candidate: candidate closest to CPA ~ 20-30 deg or strongest in sector
            primary_cand = None
            if sector_cands:
                # Prefer candidate near PA 20-30 deg (main body)
                near_20 = [c for c in sector_cands if 10.0 <= c.weighted_cpa_deg <= 35.0]
                if near_20:
                    primary_cand = max(near_20, key=lambda c: c.peak_evidence)
                else:
                    primary_cand = max(sector_cands, key=lambda c: c.peak_evidence)

            # Analyze matching / birth for primary candidate
            matched_map = {cid: tid for tid, cid in res.matched_tracks}
            matched_tid = matched_map.get(primary_cand.candidate_id) if primary_cand else None

            # Check Hungarian costs against all active tracks in sector
            eval_details = []
            hard_violations = []
            cost_val = np.nan
            cpa_diff = np.nan
            dr_val = np.nan
            vr_inst = np.nan
            r_pred = np.nan

            if primary_cand and active_before:
                for tid, trk in active_before.items():
                    d_cpa = abs(circular_diff_deg(primary_cand.weighted_cpa_deg, trk.latest.cpa_deg))
                    dt_hr = max(0.01, (ts - trk.latest.timestamp).total_seconds() / 3600.0)
                    dr = primary_cand.r_front_px - trk.latest.r_front_px
                    vr = dr / dt_hr
                    v_pred = trk.current_vr if abs(trk.current_vr) > 0.1 else 10.0
                    rp = trk.latest.r_front_px + v_pred * dt_hr

                    c = 1.5 * (d_cpa / 5.0) + 1.0 * (abs(primary_cand.r_front_px - rp) / 5.0) + 0.5 * (abs(primary_cand.pa_width_deg - trk.latest.pa_width_deg) / 10.0)

                    viol = []
                    if d_cpa > cfg.max_pa_diff_deg:
                        viol.append(f"delta_cpa_{d_cpa:.1f}_gt_20")
                    if vr < cfg.min_radial_velocity_px_hr:
                        viol.append(f"vr_{vr:.1f}_lt_-6")
                    if vr > cfg.max_radial_velocity_px_hr:
                        viol.append(f"vr_{vr:.1f}_gt_120")
                    if c >= cfg.gating_cost_threshold:
                        viol.append(f"cost_{c:.1f}_ge_40")

                    eval_details.append(f"T{tid}: cost={c:.1f}, dCPA={d_cpa:.1f}°, vr={vr:.1f}px/hr, viol={viol}")

            # Birth condition
            birth_attempted = (primary_cand is not None and matched_tid is None)
            birth_allowed = (primary_cand is not None and primary_cand.r_front_px <= cfg.r_birth_max)
            birth_rej_reason = "none"
            if birth_attempted and not birth_allowed:
                birth_rej_reason = f"r_front_{primary_cand.r_front_px:.1f}_gt_{cfg.r_birth_max:.1f}px"

            # Failure mechanism classification
            failure_mech = "None (Track Active)"
            if matched_tid is not None:
                failure_mech = f"Tracked as T{matched_tid}"
            elif gap_termination:
                failure_mech = f"Gap Termination ({dt_min:.1f} min > 75 min)"
            elif primary_cand is None:
                failure_mech = "No Candidate in Sector (Prominence or Width Rejection)"
            elif birth_attempted and not birth_allowed:
                failure_mech = f"Birth Rejection (r_front = {primary_cand.r_front_px:.1f} px > 48 px)"
            elif birth_attempted and birth_allowed:
                failure_mech = "New Track Born"

            # Record entry for CSV
            peaks_str = "; ".join([f"PA={p['pa_deg']:.1f}°(P={p['prominence']:.1f},W={p['width_deg']:.1f}°)" for p in sector_peaks])
            cands_str = "; ".join([f"ID{c.candidate_id}:CPA={c.weighted_cpa_deg:.1f}°,W={c.pa_width_deg:.1f}°,r_pk={c.r_peak_px:.1f},r_fr={c.r_front_px:.1f}" for c in sector_cands])

            trace_records.append({
                "frame_idx": f_idx,
                "pair_index": p_idx,
                "timestamp": ts_str,
                "dt_from_prev_min": dt_min,
                "n_peaks_in_sector": len(sector_peaks),
                "sector_peaks": peaks_str,
                "n_lobes_in_sector": len(sector_cands),
                "sector_lobes": cands_str,
                "over_segmentation_detected": len(sector_cands) > 1,
                "primary_cpa_deg": primary_cand.weighted_cpa_deg if primary_cand else np.nan,
                "primary_peak_pa_deg": primary_cand.peak_pa_deg if primary_cand else np.nan,
                "primary_width_deg": primary_cand.pa_width_deg if primary_cand else np.nan,
                "primary_r_peak_px": primary_cand.r_peak_px if primary_cand else np.nan,
                "primary_r_peak_rsun": (primary_cand.r_peak_px / rsun_px) if primary_cand else np.nan,
                "primary_r_front_px": primary_cand.r_front_px if primary_cand else np.nan,
                "primary_r_front_rsun": (primary_cand.r_front_px / rsun_px) if primary_cand else np.nan,
                "primary_prominence": primary_cand.prominence if primary_cand else np.nan,
                "birth_attempted": birth_attempted,
                "birth_allowed": birth_allowed,
                "birth_rejection_reason": birth_rej_reason,
                "matched_track_id": matched_tid if matched_tid is not None else "None",
                "active_tracks_in_frame": [t.track_id for t in tracker.tracks.values() if t.status in ("tentative", "confirmed")],
                "primary_failure_mechanism": failure_mech,
            })

            # -------------------------------------------------------------
            # Render Focused 8-Panel Diagnostic Figure
            # -------------------------------------------------------------
            fig, axes = plt.subplots(2, 4, figsize=(22, 11), dpi=100)
            plt.subplots_adjust(left=0.04, right=0.96, top=0.92, bottom=0.06, hspace=0.25, wspace=0.22)

            vmin, vmax = np.nanpercentile(fc["rd"], 1), np.nanpercentile(fc["rd"], 99)

            # Panel 1: Original RD Image (Zoomed on Upper-Left / North-East)
            ax = axes[0, 0]
            ax.imshow(fc["rd"], origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
            ax.add_patch(plt.Circle((sx, sy), rsun_px, color="gold", fill=False, lw=1.0, ls="--"))
            ax.add_patch(plt.Circle((sx, sy), occulter_px, color="crimson", fill=False, lw=1.2))
            ax.set_xlim(sx - 125, sx + 20)
            ax.set_ylim(sy - 20, sy + 125)
            ax.set_title(f"1. Original RD (North-East Zoom)\nPair {p_idx:03d} ({ts_str[11:19]} UTC)", fontsize=9, fontweight="bold")
            ax.grid(True, ls=":", color="gray", alpha=0.5)

            # Panel 2: Gaussian Spread Evidence (E_spread)
            ax = axes[0, 1]
            ax.imshow(ev_spread, origin="lower", cmap="magma", vmin=0, vmax=max(1.0, np.nanpercentile(ev_spread, 99.5)))
            ax.add_patch(plt.Circle((sx, sy), occulter_px, color="cyan", fill=False, lw=1.2))
            ax.set_xlim(sx - 125, sx + 20)
            ax.set_ylim(sy - 20, sy + 125)
            ax.set_title("2. RET Spread Evidence $E_{\\rm spread}$\n(Upper-Left Quadrant)", fontsize=9, fontweight="bold")
            ax.grid(True, ls=":", color="gray", alpha=0.5)

            # Panel 3: Polar Evidence Map Zoomed on PA [0, 90]
            ax = axes[0, 2]
            ax.imshow(polar_ev[:, :91], origin="lower", aspect="auto", cmap="viridis", extent=[0, 90, 22.0, 122.5])
            ax.axvline(20, color="white", ls="--", lw=0.8)
            ax.axvline(60, color="white", ls="--", lw=0.8)
            ax.set_xlabel("Position Angle (deg)", fontsize=8)
            ax.set_ylabel("Radius (px)", fontsize=8)
            ax.set_title("3. Polar Evidence $E(r, \\theta)$\n(PA 0° to 90°)", fontsize=9, fontweight="bold")

            # Panel 4: Angular Evidence Profile A(theta)
            ax = axes[0, 3]
            pa_sub = np.linspace(0, 90, 91)
            ax.plot(pa_sub, a_smooth[:91], color="navy", lw=1.5, label="$A(\\theta)$")
            ax.axhline(cfg.min_prominence, color="crimson", ls="--", lw=1.0, label="Prom = 3")
            for p in sector_peaks:
                ax.axvline(p["pa_deg"], color="purple", ls=":", lw=1.0)
                ax.text(p["pa_deg"], p["evidence"] * 1.02, f"{p['pa_deg']:.0f}°\n(P={p['prominence']:.1f})",
                        color="purple", fontsize=7, ha="center", fontweight="bold")
            ax.set_xlim(0, 90)
            ax.set_xlabel("Position Angle (deg)", fontsize=8)
            ax.set_ylabel("Accumulated Evidence", fontsize=8)
            ax.set_title("4. Angular Evidence Profile $A(\\theta)$\n(Peaks & Prominences)", fontsize=9, fontweight="bold")
            ax.legend(fontsize=7, loc="upper right")
            ax.grid(True, ls="--", alpha=0.5)

            # Panel 5: Extracted Candidate Lobes Overlay
            ax = axes[1, 0]
            ax.imshow(fc["rd"], origin="lower", cmap="gray", alpha=0.4, vmin=vmin, vmax=vmax)
            ax.add_patch(plt.Circle((sx, sy), occulter_px, color="crimson", fill=False, lw=1.0))
            for c in sector_cands:
                s_deg = c.pa_start_deg
                w_deg = c.pa_width_deg
                e_deg = s_deg + w_deg
                rm = c.r_min_px
                rf = c.r_front_px
                thetas = np.linspace(np.radians(s_deg), np.radians(e_deg), 30)
                px = np.concatenate([sx - rf * np.sin(thetas), sx - rm * np.sin(thetas[::-1])])
                py = np.concatenate([sy + rf * np.cos(thetas), sy + rm * np.cos(thetas[::-1])])
                c_color = "lime" if c.r_front_px <= cfg.r_birth_max else "red"
                ax.fill(px, py, color=c_color, alpha=0.3, edgecolor=c_color, lw=1.5)
                rad_cpa = np.radians(c.weighted_cpa_deg)
                ax.plot([sx, sx - rf * np.sin(rad_cpa)], [sy, sy + rf * np.cos(rad_cpa)], color=c_color, ls="--", lw=1.2)
                ax.text(sx - (rf + 6) * np.sin(rad_cpa), sy + (rf + 6) * np.cos(rad_cpa),
                        f"ID{c.candidate_id}\n({c.weighted_cpa_deg:.0f}°)", color=c_color, fontsize=7.5, fontweight="bold", ha="center")
            ax.set_xlim(sx - 125, sx + 20)
            ax.set_ylim(sy - 20, sy + 125)
            ax.set_title(f"5. Candidate Lobes in Sector\n({len(sector_cands)} Extracted, Red = $r_{{\\rm fr}} > 48$)", fontsize=9, fontweight="bold")
            ax.axis("off")

            # Panel 6: RET Tracks in Sector
            ax = axes[1, 1]
            ax.imshow(fc["rd"], origin="lower", cmap="gray", alpha=0.4, vmin=vmin, vmax=vmax)
            ax.add_patch(plt.Circle((sx, sy), occulter_px, color="crimson", fill=False, lw=1.0))
            active_sector_trks = [t for t in tracker.tracks.values() if t.status in ("tentative", "confirmed") and abs(circular_diff_deg(t.current_cpa, 40.0)) <= 40.0]
            for t in active_sector_trks:
                c_tid = "gold" if t.status == "tentative" else "deepskyblue"
                cpa = t.current_cpa
                rf = t.current_r_front
                w_half = t.latest.pa_width_deg / 2.0
                thetas = np.linspace(np.radians(cpa - w_half), np.radians(cpa + w_half), 30)
                px = np.concatenate([sx - rf * np.sin(thetas), sx - t.latest.r_min_px * np.sin(thetas[::-1])])
                py = np.concatenate([sy + rf * np.cos(thetas), sy + t.latest.r_min_px * np.cos(thetas[::-1])])
                ax.fill(px, py, color=c_tid, alpha=0.35, edgecolor=c_tid, lw=1.8)
                rad_cpa = np.radians(cpa)
                ax.text(sx - (rf + 6) * np.sin(rad_cpa), sy + (rf + 6) * np.cos(rad_cpa),
                        f"T{t.track_id} ({t.status})", color=c_tid, fontsize=8, fontweight="bold", ha="center")
            ax.set_xlim(sx - 125, sx + 20)
            ax.set_ylim(sy - 20, sy + 125)
            ax.set_title(f"6. Active Tracks in Sector\n({len(active_sector_trks)} Active: Gold=Tent, Blue=Conf)", fontsize=9, fontweight="bold")
            ax.axis("off")

            # Panel 7: Primary Radial Profile & Threshold Diagnostic
            ax = axes[1, 2]
            if primary_cand:
                rp = primary_cand.radial_profile
                r_bins = grid.r_bins
                ax.plot(r_bins, rp, color="darkorange", lw=1.8, label="Lobe Radial Profile $E(r)$")
                max_val = np.max(rp)
                lam_val = max(cfg.front_min_threshold, max_val * cfg.front_evidence_quantile)
                ax.axhline(lam_val, color="crimson", ls="--", lw=1.2, label=f"Threshold $\\lambda = {lam_val:.2f}$")
                ax.axvline(primary_cand.r_peak_px, color="blue", ls=":", lw=1.5, label=f"$r_{{\\rm peak}} = {primary_cand.r_peak_px:.1f}$ px")
                ax.axvline(primary_cand.r_front_px, color="red", ls="-", lw=1.8, label=f"$r_{{\\rm front}} = {primary_cand.r_front_px:.1f}$ px")
                ax.axvline(cfg.r_birth_max, color="green", ls="--", lw=1.2, label=f"$r_{{\\rm birth\\_max}} = {cfg.r_birth_max:.1f}$ px")
                ax.set_xlabel("Radius (px)", fontsize=8)
                ax.set_ylabel("Radial Evidence Density", fontsize=8)
                ax.set_title(f"7. Radial Profile (ID {primary_cand.candidate_id} @ {primary_cand.weighted_cpa_deg:.0f}°)\n$r_{{\\rm peak}}={primary_cand.r_peak_px:.1f}$ px vs $r_{{\\rm front}}={primary_cand.r_front_px:.1f}$ px", fontsize=9, fontweight="bold")
                ax.legend(fontsize=7, loc="upper right")
                ax.grid(True, ls="--", alpha=0.5)
            else:
                ax.text(0.5, 0.5, "No Candidate in Sector", ha="center", va="center", transform=ax.transAxes, fontsize=11, color="red")
                ax.set_title("7. Radial Profile (None)", fontsize=9, fontweight="bold")

            # Panel 8: Decision Box & Failure Root Cause
            ax = axes[1, 3]
            ax.axis("off")

            info_text = [
                f"--- DECISION AUDIT: FRAME {f_idx} (PAIR {p_idx}) ---",
                f"Timestamp: {ts_str[:19]} UTC",
                f"Time Gap from Prev: {dt_min:.1f} min",
                f"",
                f"PRIMARY CME CANDIDATE: {'ID ' + str(primary_cand.candidate_id) if primary_cand else 'NONE'}",
            ]
            if primary_cand:
                info_text.extend([
                    f"  CPA: {primary_cand.weighted_cpa_deg:.1f}° | Width: {primary_cand.pa_width_deg:.1f}°",
                    f"  Prominence: {primary_cand.prominence:.1f} (thresh >= 3.0)",
                    f"  r_peak: {primary_cand.r_peak_px:.1f} px ({primary_cand.r_peak_px / rsun_px:.2f} R_sun)",
                    f"  r_front: {primary_cand.r_front_px:.1f} px ({primary_cand.r_front_px / rsun_px:.2f} R_sun)",
                    f"",
                    f"BIRTH CHECK:",
                    f"  Birth Condition: r_front <= 48.0 px",
                    f"  Birth Allowed: {birth_allowed}",
                    f"  Birth Status: {'REJECTED (r_front > 48 px)' if not birth_allowed else 'ACCEPTED'}",
                    f"",
                    f"TRACK MATCHING:",
                    f"  Matched Track: {matched_tid if matched_tid else 'NONE (Unmatched)'}",
                ])
            info_text.extend([
                f"",
                f"DIAGNOSTIC VERDICT:",
                f"  {failure_mech}",
            ])

            box_color = "honeydew" if matched_tid else ("mistyrose" if birth_attempted and not birth_allowed else "lavender")
            ax.text(
                0.02, 0.98, "\n".join(info_text),
                transform=ax.transAxes, fontsize=8.5, va="top", fontfamily="monospace",
                bbox=dict(boxstyle="round,pad=0.6", fc=box_color, ec="black", lw=1.2)
            )

            fig.suptitle(
                f"RET-V2 Focused Tracking Audit — Upper-Left CME (PA 20°–60°) | Frame {f_idx:03d} / Pair {p_idx:03d} ({ts_str[:19]} UTC)",
                fontsize=12, fontweight="bold", y=0.98
            )

            frame_path = temp_img_dir / f"frame_{f_idx:03d}.png"
            plt.savefig(frame_path, bbox_inches="tight", dpi=100)
            plt.close(fig)

            # Copy key milestone frames to diagnostics
            if f_idx in [120, 121, 122, 125, 130, 133, 136, 137]:
                shutil.copy(frame_path, diag_dir / f"ne_cme_focused_diagnostic_pair_{p_idx:03d}.png")

    # -------------------------------------------------------------
    # Save Structured Trace Table
    # -------------------------------------------------------------
    df_trace = pd.DataFrame(trace_records)
    csv_out = tables_dir / "ne_cme_lifecycle_trace_frames_120_137.csv"
    df_trace.to_csv(csv_out, index=False)
    df_trace.to_csv(out_base / "ne_cme_lifecycle_trace_frames_120_137.csv", index=False)
    print(f"\nTrace table saved to {csv_out}")

    # -------------------------------------------------------------
    # Compile Animated GIF
    # -------------------------------------------------------------
    gif_out = anim_dir / "ne_cme_propagation_frames_120_137.gif"
    print(f"Compiling focused animated GIF to {gif_out}...")
    frames = sorted(list(temp_img_dir.glob("*.png")))
    if frames:
        imgs = [Image.open(f) for f in frames]
        imgs[0].save(
            gif_out,
            save_all=True,
            append_images=imgs[1:],
            duration=350,
            loop=0,
        )
        print(f"Animation saved: {gif_out.stat().st_size / (1024*1024):.2f} MB")

    # Clean up temp frames
    shutil.rmtree(temp_img_dir, ignore_errors=True)

    print("\n" + "=" * 80)
    print("FOCUSED INVESTIGATION COMPLETED SUCCESSFULLY!")
    print("=" * 80)


if __name__ == "__main__":
    run_ne_cme_investigation()
