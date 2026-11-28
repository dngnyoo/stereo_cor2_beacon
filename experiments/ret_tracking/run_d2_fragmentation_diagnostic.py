#!/usr/bin/env python3
"""RET-D2 Diagnostic: Track Fragmentation Analysis on 2010-12-12 (05:00-14:00 UTC).

Diagnostics only — preserves all D1-E2, D1-F1, and D2 tracking algorithms unchanged.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import gaussian_filter, maximum_filter

REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.d1_score_volume_engine import (
    backproject_polar_to_rd,
    get_trailing_window_indices,
)
from experiments.ret_tracking.d1f_temporal_decay_engine import (
    compute_d1f_volumes_at_t,
    get_extended_history_indices,
)
from experiments.ret_tracking.d2_continuous_localization import (
    circular_pa_diff_deg,
    extract_cme_candidates_at_t,
)
from experiments.ret_tracking.d2_continuous_tracker import D2ContinuousTracker
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix

ST0_VOL_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence/evidence_volumes"
DET_DIR = REPO_ROOT / "runs/integrated_general_63_detection"
OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_d2_fragmentation_diagnostic"
V_GRID_KMS = np.arange(0.0, 2001.0, 20.0)

SEL_COLORS = {
    "A": "#00e5ff",  # F1 T7 / E2 T6 (southern lobe ~117 deg)
    "B": "#ffeb3b",  # F1 T8 / E2 T7 (northern lobe ~95 deg)
    "C": "#ff5252",  # F1 T9 / E2 T8 (slower inner ~114 deg, 240-280 km/s)
}


def load_2010_volume() -> Dict[str, Any]:
    npz = np.load(ST0_VOL_DIR / "20101212_polar_evidence_volume.npz")
    meta = json.loads(str(npz["metadata_json"]))
    ts_str = [str(s) for s in npz["timestamps_str"]]
    ts_unix_utc = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    return {
        "vol_ev": npz["volume_ev"],
        "vol_val": npz["volume_val"],
        "ts_str": ts_str,
        "ts_unix_utc": ts_unix_utc,
        "r_px": npz["r_bins_px"],
        "r_rs": npz["r_bins_rsun"],
        "rsun_px": float(meta["rsun_px"]),
    }


def _find_modes_and_basins(p_r_pos: np.ndarray, r_px: np.ndarray, min_peak: float = 1.5):
    p_r = np.nan_to_num(p_r_pos, nan=0.0).astype(np.float64)
    n_pa, n_r = p_r.shape
    pad = 12
    p_pad = np.concatenate([p_r[-pad:], p_r, p_r[:pad]], axis=0)
    p_sm = gaussian_filter(p_pad, sigma=(4.0, 1.8), mode="nearest")[pad:pad + n_pa]
    p_sm2 = np.concatenate([p_sm[-3:], p_sm, p_sm[:3]], axis=0)
    loc_max = (p_sm2 == maximum_filter(p_sm2, size=(7, 5)))[3:3 + n_pa]
    coords = np.argwhere(loc_max & (p_sm >= min_peak))
    if len(coords) == 0:
        return p_sm, [], np.zeros((n_pa, n_r), dtype=np.int32) - 1
    order = np.argsort(-p_sm[coords[:, 0], coords[:, 1]])
    modes = []
    for idx in order:
        pa_i, r_i = int(coords[idx, 0]), int(coords[idx, 1])
        rv = float(r_px[r_i])
        if not any(abs(float(circular_pa_diff_deg(pa_i, mp))) < 20.0 and abs(rv - float(r_px[mr])) < 15.0 for mp, mr in modes):
            modes.append((pa_i, r_i))
    pa_g = np.arange(n_pa, dtype=np.float64)[:, None]
    r_g = r_px[None, :].astype(np.float64)
    w_list = [
        float(p_sm[mp, mr]) * np.exp(-0.5 * ((circular_pa_diff_deg(pa_g, float(mp)) / 22.0) ** 2 + ((r_g - float(r_px[mr])) / 14.0) ** 2))
        for mp, mr in modes
    ]
    w_stack = np.stack(w_list, axis=0)
    basin_id = np.argmax(w_stack, axis=0)
    return p_sm, modes, basin_id


def analyze_method(
    mname: str, tau_hr: float | None, target_tids: List[int],
    det, vdata: Dict[str, Any], sub_dir: Path,
):
    sub_dir.mkdir(parents=True, exist_ok=True)
    n_t, n_r, n_pa = vdata["vol_ev"].shape
    ts_unix, r_px, r_rs, rsun_px = vdata["ts_unix_utc"], vdata["r_px"], vdata["r_rs"], vdata["rsun_px"]
    sx, sy = det.geometry.sx, det.geometry.sy

    tracker = D2ContinuousTracker(rsun_px=rsun_px)
    frame_cache: Dict[int, Dict[str, Any]] = {}
    t_diag_start, t_diag_end = 31, 50  # 05:00 to 14:00 UTC (Pairs 32..50)

    for ti in range(t_diag_end + 1):
        win, _ = get_trailing_window_indices(ts_unix, ti, win_hours=6.0)
        vols = compute_d1f_volumes_at_t(
            vdata["vol_ev"], vdata["vol_val"], r_px, ts_unix, ti, win, V_GRID_KMS, rsun_px, tau_hours=tau_hr
        )
        cands, proj = extract_cme_candidates_at_t(
            vols["d_neff"], vols["n_valid"], vols["current_ev"], vols["current_val"],
            V_GRID_KMS, r_px, ti, vdata["ts_str"][ti], n_eff_vol=vols["n_eff"],
        )
        pair_idx = int(det.frame_cache[ti]["pair_idx"])
        recs = tracker.step(ti, pair_idx, vdata["ts_str"][ti], float(ts_unix[ti]), cands, vols["current_ev"], vols["current_val"], r_px)
        if ti >= t_diag_start:
            p_sm, modes, basin_id = _find_modes_and_basins(proj["p_d_pos"], r_px)
            frame_cache[ti] = {
                "proj": proj,
                "cands": cands,
                "p_sm": p_sm,
                "modes": modes,
                "basin_id": basin_id,
                "current_ev": vols["current_ev"],
            }

    tid_A, tid_B, tid_C = target_tids
    role_map = {tid_A: "A", tid_B: "B", tid_C: "C"}

    # 1. Compute per-frame pairwise overlap, radial sep, and velocity similarity
    pair_rows = []
    for ti in range(33, 46):
        rA = next((r for r in tracker.all_tracks[tid_A].history if r.t_idx == ti), None)
        rB = next((r for r in tracker.all_tracks[tid_B].history if r.t_idx == ti), None)
        rC = next((r for r in tracker.all_tracks[tid_C].history if r.t_idx == ti), None)
        if rA and rB and rA.is_observed and rB.is_observed:
            cA = min(frame_cache[ti]["cands"], key=lambda c: abs(c.cpa_deg - rA.cpa_deg) + abs(c.rep_r_px - rA.rep_r_px))
            cB = min(frame_cache[ti]["cands"], key=lambda c: abs(c.cpa_deg - rB.cpa_deg) + abs(c.rep_r_px - rB.rep_r_px))
            bhat_ab = tracker._bhattacharyya_pa_sim(cA.pa_dist, cB.pa_dist)
            row = {
                "t_idx": ti, "pair_idx": rA.pair_idx, "timestamp": rA.timestamp,
                "d_cpa_AB": round(abs(float(circular_pa_diff_deg(rA.cpa_deg, rB.cpa_deg))), 2),
                "d_r_rep_AB": round(abs(rA.rep_r_px - rB.rep_r_px), 2),
                "d_r_front_AB": round(abs(rA.r_front_rep_px - rB.r_front_rep_px), 2),
                "d_v_AB": round(abs(rA.v_score_kms - rB.v_score_kms), 1),
                "pa_bhat_AB": round(bhat_ab, 3),
            }
            if rC and rC.is_observed:
                cC = min(frame_cache[ti]["cands"], key=lambda c: abs(c.cpa_deg - rC.cpa_deg) + abs(c.rep_r_px - rC.rep_r_px))
                row.update({
                    "d_cpa_AC": round(abs(float(circular_pa_diff_deg(rA.cpa_deg, rC.cpa_deg))), 2),
                    "d_r_rep_AC": round(abs(rA.rep_r_px - rC.rep_r_px), 2),
                    "d_v_AC": round(abs(rA.v_score_kms - rC.v_score_kms), 1),
                    "pa_bhat_AC": round(tracker._bhattacharyya_pa_sim(cA.pa_dist, cC.pa_dist), 3),
                })
            pair_rows.append(row)
    df_pair = pd.DataFrame(pair_rows)
    df_pair.to_csv(sub_dir / f"{mname}_pairwise_metrics.csv", index=False)

    # 2. Birth-frame diagnostics (05:54 UTC = t_idx 33, Pair 34; 06:54 UTC = t_idx 35, Pair 36)
    for b_ti, b_label in [(33, "birth_0554_pair34"), (35, "birth_0654_pair36")]:
        fc_b = frame_cache[b_ti]
        proj = fc_b["proj"]
        p_r_raw = np.nan_to_num(proj["p_d_pos"], nan=0.0)
        p_v = np.nan_to_num(proj["p_dv"], nan=0.0)
        p_sm = fc_b["p_sm"]

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        # Panel 1: PA-Radius P_r with modes
        axes[0, 0].imshow(p_r_raw.T, cmap="inferno", origin="lower", aspect="auto", extent=[0, 360, float(r_rs[0]), float(r_rs[-1])])
        for mp, mr in fc_b["modes"]:
            if 40 <= mp <= 160:
                axes[0, 0].plot(mp, r_rs[mr], "c*", ms=11, mec="black")
        axes[0, 0].set_xlim(40, 160)
        axes[0, 0].set_title("1. PA-Radius P_r(PA, r) & Detected Modes", fontweight="bold")
        axes[0, 0].set_xlabel("PA (deg)")
        axes[0, 0].set_ylabel("Radius (R_sun)")

        # Panel 2: PA-Velocity P_v(PA, v)
        axes[0, 1].imshow(p_v.T, cmap="inferno", origin="lower", aspect="auto", extent=[0, 360, 0, 2000])
        axes[0, 1].set_xlim(40, 160)
        axes[0, 1].set_ylim(0, 1000)
        axes[0, 1].set_title("2. PA-Velocity P_v(PA, v)", fontweight="bold")
        axes[0, 1].set_xlabel("PA (deg)")
        axes[0, 1].set_ylabel("Velocity (km/s)")

        # Panel 3: Raw vs Smoothed PA Activity Profile & Valley
        pa_sub = np.arange(40, 161)
        a_raw = np.max(p_r_raw[40:161], axis=1)
        a_sm = np.max(p_sm[40:161], axis=1)
        axes[1, 0].plot(pa_sub, a_raw, "k-", lw=1.6, label="Raw max_r P_r(PA)")
        axes[1, 0].plot(pa_sub, a_sm, "b-", lw=2.2, label="Smoothed max_r P_sm(PA) (sigma_PA=4°)")
        axes[1, 0].axhline(1.5, color="red", ls="--", lw=1.2, label="min_peak_score=1.5")
        for mp, mr in fc_b["modes"]:
            if 40 <= mp <= 160:
                axes[1, 0].axvline(mp, color="cyan", ls=":", lw=1.5)
                axes[1, 0].text(mp, p_sm[mp, mr] + 0.3, f"PA {mp}°\nr={r_px[mr]:.0f}px", ha="center", fontsize=8)
        axes[1, 0].set_title("3. PA Activity Profile & Inter-Mode Valley", fontweight="bold")
        axes[1, 0].set_xlabel("PA (deg)")
        axes[1, 0].set_ylabel("Score")
        axes[1, 0].legend(fontsize=8)
        axes[1, 0].grid(True, alpha=0.3)

        # Panel 4: Candidate PA & Radial Distributions
        for tid in target_tids:
            recs = [r for r in tracker.all_tracks[tid].history if r.t_idx == b_ti and r.is_observed]
            if not recs:
                continue
            r = recs[0]
            col = SEL_COLORS[role_map[tid]]
            cand = min(fc_b["cands"], key=lambda c: abs(c.cpa_deg - r.cpa_deg) + abs(c.rep_r_px - r.rep_r_px))
            axes[1, 1].plot(pa_sub, cand.pa_dist[40:161], color=col, lw=2, label=f"T{tid} (CPA={cand.cpa_deg:.1f}°, v={cand.rep_v_kms:.0f})")
        axes[1, 1].set_title("4. Candidate PA Evidence Distributions", fontweight="bold")
        axes[1, 1].set_xlabel("PA (deg)")
        axes[1, 1].set_ylabel("Integrated Positive Score")
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(True, alpha=0.3)

        fig.suptitle(f"{mname} — {b_label} ({vdata['ts_str'][b_ti]})", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(sub_dir / f"{mname}_{b_label}.png", dpi=130)
        plt.close(fig)

    # 3. Pairwise evolution & valley evolution figure
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    if not df_pair.empty:
        axes[0, 0].plot(df_pair["pair_idx"], df_pair["d_cpa_AB"], "b-o", label="T7-T8 |dCPA| (deg)")
        axes[0, 0].plot(df_pair["pair_idx"], df_pair["pa_bhat_AB"] * 30.0, "g--s", label="PA Bhattacharyya x30")
        axes[0, 0].set_title("1. T7 vs T8 Angular Separation & Overlap", fontweight="bold")
        axes[0, 0].legend(fontsize=8); axes[0, 0].grid(True, alpha=0.3)

        axes[0, 1].plot(df_pair["pair_idx"], df_pair["d_r_rep_AB"], "b-o", label="T7-T8 |dr_rep| (px)")
        if "d_r_rep_AC" in df_pair:
            axes[0, 1].plot(df_pair["pair_idx"], df_pair["d_r_rep_AC"], "r-s", label="T7-T9 |dr_rep| (px)")
        axes[0, 1].set_title("2. Radial Separation Between Tracks", fontweight="bold")
        axes[0, 1].legend(fontsize=8); axes[0, 1].grid(True, alpha=0.3)

        axes[1, 0].plot(df_pair["pair_idx"], df_pair["d_v_AB"], "b-o", label="T7-T8 |dv| (km/s)")
        if "d_v_AC" in df_pair:
            axes[1, 0].plot(df_pair["pair_idx"], df_pair["d_v_AC"], "r-s", label="T7-T9 |dv| (km/s)")
        axes[1, 0].set_title("3. Velocity Difference Between Tracks", fontweight="bold")
        axes[1, 0].legend(fontsize=8); axes[1, 0].grid(True, alpha=0.3)

    # Inter-mode PA profile evolution (Pairs 34, 36, 38, 40)
    pa_sub = np.arange(50, 151)
    for ti, col in [(33, "navy"), (35, "teal"), (37, "orange"), (39, "red")]:
        a_sm = np.max(frame_cache[ti]["p_sm"][50:151], axis=1)
        axes[1, 1].plot(pa_sub, a_sm, color=col, lw=1.8, label=f"Pair {ti+1} ({vdata['ts_str'][ti][11:16]})")
    axes[1, 1].set_title("4. Smoothed PA Profile & Valley Evolution", fontweight="bold")
    axes[1, 1].set_xlabel("PA (deg)")
    axes[1, 1].legend(fontsize=8); axes[1, 1].grid(True, alpha=0.3)
    fig.suptitle(f"{mname} — Inter-Track Separation & Valley Evolution", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(sub_dir / f"{mname}_pairwise_and_valley_evolution.png", dpi=130)
    plt.close(fig)

    # 4. Synchronized 6-Panel Diagnostic Animation (05:00 to 14:00 UTC)
    vmax_ev = max(float(np.nanpercentile([np.nan_to_num(frame_cache[ti]["proj"]["p_d_pos"], nan=0.0) for ti in range(t_diag_start, t_diag_end + 1)], 99.5)), 5.0)
    t0_u = ts_unix[t_diag_start]
    frames_pil = []
    for ti in range(t_diag_start, t_diag_end + 1):
        fc = det.frame_cache[ti]
        fc_d = frame_cache[ti]
        p_r_pos = np.nan_to_num(fc_d["proj"]["p_d_pos"], nan=0.0)
        fig, axes = plt.subplots(2, 3, figsize=(19.5, 11))

        # 1. Original RD
        axes[0, 0].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        axes[0, 0].plot(sx, sy, "y+", ms=7)
        axes[0, 0].set_title(f"1. Original RD | Pair {fc['pair_idx']} ({str(fc['timestamp'])[11:19]})", fontsize=10, fontweight="bold")

        # 2. Continuous Evidence
        cart = backproject_polar_to_rd(p_r_pos, r_px, sx, sy, valid_mask_2d=fc["val"])
        axes[0, 1].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        im2 = axes[0, 1].imshow(cart, cmap="inferno", origin="lower", extent=[0, 256, 0, 256], vmin=0, vmax=vmax_ev, alpha=0.65)
        axes[0, 1].set_title(f"2. {mname} Continuous Evidence", fontsize=10, fontweight="bold")
        fig.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)

        # 3. PA-Radius with Modes & Basin Boundaries
        axes[0, 2].imshow(p_r_pos.T, cmap="inferno", origin="lower", aspect="auto", extent=[0, 360, float(r_rs[0]), float(r_rs[-1])], vmin=0, vmax=vmax_ev)
        axes[0, 2].contour(np.arange(360), r_rs, fc_d["basin_id"].T, levels=np.arange(max(1, len(fc_d["modes"]))) + 0.5, colors="cyan", linewidths=0.8)
        for mp, mr in fc_d["modes"]:
            axes[0, 2].plot(mp, r_rs[mr], "c*", ms=9, mec="black")
        axes[0, 2].set_xlim(30, 170)
        axes[0, 2].set_title("3. PA-Radius Modes & Basin Boundaries (PA 30-170°)", fontsize=10, fontweight="bold")

        # 4. Candidate Gaussian Responsibilities (for selected tracks)
        resp_rgb = np.zeros((n_r, 360, 3), dtype=np.float32)
        for tid in target_tids:
            recs = [r for r in tracker.all_tracks[tid].history if r.t_idx == ti and r.is_observed]
            if not recs:
                continue
            r = recs[0]
            cand = min(fc_d["cands"], key=lambda c: abs(c.cpa_deg - r.cpa_deg) + abs(c.rep_r_px - r.rep_r_px))
            norm_w = (cand.resp_pa_r.T / max(float(np.max(cand.resp_pa_r)), 1.0))
            ch = {"A": 2, "B": 1, "C": 0}[role_map[tid]]  # Blue/Cyan, Green/Yellow, Red
            resp_rgb[:, :, ch] = np.clip(resp_rgb[:, :, ch] + norm_w, 0, 1)
        axes[1, 0].imshow(resp_rgb, origin="lower", aspect="auto", extent=[0, 360, float(r_rs[0]), float(r_rs[-1])])
        axes[1, 0].set_xlim(30, 170)
        axes[1, 0].set_title("4. Candidate Responsibilities (B=T7/T6, G=T8/T7, R=T9/T8)", fontsize=10, fontweight="bold")

        # 5. Selected Track Overlays on RD
        axes[1, 1].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        axes[1, 1].plot(sx, sy, "y+", ms=7)
        for tid in target_tids:
            col = SEL_COLORS[role_map[tid]]
            recs = [r for r in tracker.all_tracks[tid].history if r.t_idx == ti]
            if not recs:
                continue
            r = recs[0]
            if r.is_observed and len(r.front_pas) > 0:
                fx, fy = pa_r_to_xy(r.front_pas, r.front_r_px, sx, sy)
                axes[1, 1].plot(fx, fy, ".", color=col, ms=4)
                cx, cy = pa_r_to_xy(r.cpa_deg, r.r_front_rep_px, sx, sy)
                axes[1, 1].plot([sx, cx], [sy, cy], "-", color=col, lw=1.6)
                axes[1, 1].text(cx, cy, f"T{tid}", color=col, fontsize=9, fontweight="bold")
        axes[1, 1].set_xlim(0, 256); axes[1, 1].set_ylim(0, 256)
        axes[1, 1].set_title(f"5. Selected Tracks {target_tids} Front Overlays", fontsize=10, fontweight="bold")

        # 6. Height-Time & Velocity Diagnostics
        for tid in target_tids:
            col = SEL_COLORS[role_map[tid]]
            sub = [r for r in tracker.all_tracks[tid].history if r.t_idx <= ti and r.is_observed]
            if sub:
                axes[1, 2].plot([(r.ts_unix - t0_u) / 3600.0 for r in sub], [r.r_front_rep_px / rsun_px for r in sub], "-o", color=col, ms=4, label=f"T{tid} (v={sub[-1].v_score_kms:.0f})")
        axes[1, 2].set_ylim(float(r_rs[0]), float(r_rs[-1]))
        axes[1, 2].set_xlabel("Hours since 05:00 UTC")
        axes[1, 2].set_ylabel("Front Height (R_sun)")
        axes[1, 2].set_title("6. Selected Tracks Height-Time", fontsize=10, fontweight="bold")
        axes[1, 2].legend(fontsize=8); axes[1, 2].grid(True, alpha=0.3)

        fig.suptitle(f"2010-12-12 Fragmentation Diagnostic ({mname}) | {fc['timestamp']}", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.canvas.draw()
        w_px, h_px = fig.canvas.get_width_height()
        frames_pil.append(Image.frombuffer("RGBA", (w_px, h_px), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("RGB"))
        plt.close(fig)

    frames_pil[0].save(sub_dir / f"{mname}_fragmentation_6panel.gif", save_all=True, append_images=frames_pil[1:], duration=350, loop=0)
    print(f"[{mname}] Saved diagnostics to {sub_dir}")


def main():
    det = load_live_tracking_input(DET_DIR)
    vdata = load_2010_volume()
    analyze_method("D1-F1_tau3h", 3.0, [7, 8, 9], det, vdata, OUT_DIR / "D1-F1_tau3h")
    analyze_method("D1-E2_F0", None, [6, 7, 8], det, vdata, OUT_DIR / "D1-E2_F0")
    print("2010-12-12 FRAGMENTATION DIAGNOSTIC COMPLETED!")


if __name__ == "__main__":
    main()
