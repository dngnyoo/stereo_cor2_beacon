#!/usr/bin/env python3
"""RET-D1-D: Full Real-Data Differential Motion Evidence Evaluation & Visualization."""

from __future__ import annotations

import json
import time
import tracemalloc
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.d1_score_volume_engine import (
    backproject_polar_to_rd,
    compute_d1_projections,
    get_trailing_window_indices,
)
from experiments.ret_tracking.d1d_differential_engine import (
    compute_d1d_projections,
    compute_d1d_volumes_at_t,
    evaluate_hypothesis_trace,
)
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix

ST0_VOL_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence/evidence_volumes"
OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_d1_differential_motion"
V_GRID_KMS = np.arange(-500.0, 2001.0, 10.0)

DATASETS = [
    {
        "dataset_id": "20101212",
        "display_name": "2010-12-12 (Reference Benchmark)",
        "detection_dir": REPO_ROOT / "runs/integrated_general_63_detection",
        "anim_frames": list(range(26, 54)),
        "focus_cases": [
            {"cid": "20101212_pair29_pa145", "title": "2010-12-12 Pair 29 (PA 145°)", "pa": 145, "f_idx": 28},
            {"cid": "20101212_pair29_pa260", "title": "2010-12-12 Pair 29 (PA 260°)", "pa": 260, "f_idx": 28},
            {"cid": "20101212_t40_pa107", "title": "2010-12-12 T40 (PA 107°, Pair 36)", "pa": 107, "f_idx": 35},
            {"cid": "20101212_t41_pa047", "title": "2010-12-12 T41 (PA 47°, Pair 38)", "pa": 47, "f_idx": 37},
            {"cid": "20101212_t51_pa163", "title": "2010-12-12 T51 (PA 163°, Pair 46)", "pa": 163, "f_idx": 45},
        ],
    },
    {
        "dataset_id": "20240503",
        "display_name": "2024-05-03 (Solar Max Precursor)",
        "detection_dir": REPO_ROOT / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "anim_frames": list(range(8, 36)),
        "focus_cases": [
            {"cid": "20240503_streamer_pa110", "title": "2024-05-03 Streamer (PA 110°, Pair 17)", "pa": 110, "f_idx": 16},
            {"cid": "20240503_broad_pa240", "title": "2024-05-03 Broad CME (PA 240°, Pair 17)", "pa": 240, "f_idx": 16},
        ],
    },
    {
        "dataset_id": "20240510",
        "display_name": "2024-05-10 (Solar Max Superstorm)",
        "detection_dir": REPO_ROOT / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "anim_frames": list(range(116, 138)),
        "focus_cases": [
            {"cid": "20240510_necme_pa026", "title": "2024-05-10 NE CME (PA 26°, Pair 134)", "pa": 26, "f_idx": 133},
        ],
    },
]


def load_st0_volume(did: str) -> Dict[str, Any]:
    npz = np.load(ST0_VOL_DIR / f"{did}_polar_evidence_volume.npz")
    meta = json.loads(str(npz["metadata_json"]))
    ts_str = [str(s) for s in npz["timestamps_str"]]
    ts_dt = [datetime.fromisoformat(s) for s in ts_str]
    ts_unix_utc = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    return {
        "meta": meta,
        "vol_ev": npz["volume_ev"],
        "vol_val": npz["volume_val"],
        "ts_str": ts_str,
        "ts_dt": ts_dt,
        "ts_unix_utc": ts_unix_utc,
        "r_px": npz["r_bins_px"],
        "r_rs": npz["r_bins_rsun"],
        "rsun_px": float(meta["rsun_px"]),
    }


def render_primary_6panel_animation(
    did, dname, det, vdata, pr_d0c, pr_d2a, pr_d2c, pr_d2nc,
    at_d0c, at_d1c, at_d2c, frame_list, out_gif,
):
    print(f"[{did}] Rendering Primary 6-Panel D1-D Animation ({len(frame_list)} frames)...")
    sx, sy = det.geometry.sx, det.geometry.sy
    r_px = vdata["r_px"]

    vmax_d0 = max(float(np.nanpercentile(at_d0c, 99.5)), 5.0)
    vmax_d2a = max(float(np.nanpercentile(np.maximum(0, pr_d2a), 99.5)), 10.0)
    vmax_d2c = max(float(np.nanpercentile(np.maximum(0, pr_d2c), 99.5)), 5.0)
    vmax_nc = max(int(np.nanmax(pr_d2nc)), 6)

    frames_pil = []
    for fi in frame_list:
        fc = det.frame_cache[fi]
        ts, pair_idx = fc["timestamp"], fc["pair_idx"]
        fig, axes = plt.subplots(2, 3, figsize=(21, 11))

        # 1. Original RD
        axes[0, 0].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        axes[0, 0].plot(sx, sy, "y+", markersize=8)
        axes[0, 0].set_title(f"1. North-Up RD (Pair {pair_idx})", fontsize=10, fontweight="bold")

        # 2. Original D1-C on RD
        c_d0 = backproject_polar_to_rd(pr_d0c[fi], r_px, sx, sy, valid_mask_2d=fc["val"])
        axes[0, 1].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        im2 = axes[0, 1].imshow(c_d0, cmap="inferno", origin="lower", extent=[0, 256, 0, 256], vmin=0, vmax=vmax_d0, alpha=0.6)
        axes[0, 1].set_title("2. Original D0 (D1-C) on RD", fontsize=10, fontweight="bold")
        fig.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)

        # 3. Matched D2-A on RD (positive-only clip for overlay visibility, documented!)
        c_d2a = backproject_polar_to_rd(np.maximum(0, np.nan_to_num(pr_d2a[fi], nan=0.0)), r_px, sx, sy, valid_mask_2d=fc["val"])
        axes[0, 2].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        im3 = axes[0, 2].imshow(c_d2a, cmap="inferno", origin="lower", extent=[0, 256, 0, 256], vmin=0, vmax=vmax_d2a, alpha=0.6)
        axes[0, 2].set_title("3. Matched Diff $D_A > 0$ on RD", fontsize=10, fontweight="bold")
        fig.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.04)

        # 4. Matched D2-C on RD
        c_d2c = backproject_polar_to_rd(np.maximum(0, np.nan_to_num(pr_d2c[fi], nan=0.0)), r_px, sx, sy, valid_mask_2d=fc["val"])
        axes[1, 0].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        im4 = axes[1, 0].imshow(c_d2c, cmap="inferno", origin="lower", extent=[0, 256, 0, 256], vmin=0, vmax=vmax_d2c, alpha=0.6)
        axes[1, 0].set_title("4. Matched Diff $D_C > 0$ on RD", fontsize=10, fontweight="bold")
        fig.colorbar(im4, ax=axes[1, 0], fraction=0.046, pad=0.04)

        # 5. Angular Profile Comparison (D0-C, D1-C, D2-C)
        pas = np.arange(360)
        axes[1, 1].plot(pas, at_d0c[fi], color="gray", linestyle="--", linewidth=1.2, label="D0 (Orig D1-C)")
        axes[1, 1].plot(pas, at_d1c[fi], color="orange", linestyle=":", linewidth=1.3, label="D1 (Direct Diff-C)")
        axes[1, 1].plot(pas, at_d2c[fi], color="navy", linewidth=1.8, label="D2 (Matched Diff-C)")
        axes[1, 1].axhline(0, color="red", linestyle="-", linewidth=0.8, alpha=0.5)
        axes[1, 1].set_xlim(0, 360); axes[1, 1].set_ylim(-vmax_d0 * 0.4, vmax_d0 * 1.1)
        axes[1, 1].set_title("5. Angular Profiles: D0 vs D1 vs D2", fontsize=10, fontweight="bold")
        axes[1, 1].set_xlabel("PA (deg)"); axes[1, 1].grid(True, alpha=0.3); axes[1, 1].legend(loc="upper right", fontsize=8)

        # 6. Common Valid Observation Count N_common
        c_nc = backproject_polar_to_rd(pr_d2nc[fi].astype(np.float32), r_px, sx, sy, valid_mask_2d=fc["val"])
        im6 = axes[1, 2].imshow(c_nc, cmap="viridis", origin="lower", extent=[0, 256, 0, 256], vmin=0, vmax=vmax_nc)
        axes[1, 2].set_title("6. Common Valid Count $N_{\\rm common}$", fontsize=10, fontweight="bold")
        fig.colorbar(im6, ax=axes[1, 2], fraction=0.046, pad=0.04)

        fig.suptitle(f"RET-D1-D Primary Differential Comparison — {dname} | Pair {pair_idx} ({ts.strftime('%Y-%m-%d %H:%M UTC')})", fontsize=13, fontweight="bold")
        fig.canvas.draw()
        frames_pil.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
        plt.close(fig)

    frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:], duration=300, loop=0, optimize=True)
    print(f"[{did}] Saved primary 6-panel animation to {out_gif}")


def render_signed_diagnostic_animation(
    did, dname, det, vdata, pr_d2c, pv_d2c, pvr_d2c, at_d2c, at_d2c_in, frame_list, out_gif,
):
    print(f"[{did}] Rendering Signed Differential Diagnostic Animation ({len(frame_list)} frames)...")
    sx, sy = det.geometry.sx, det.geometry.sy
    r_px, r_rs = vdata["r_px"], vdata["r_rs"]
    out_mask = V_GRID_KMS > 0.0
    v_out = V_GRID_KMS[out_mask]
    vlim = max(float(np.nanpercentile(np.abs(at_d2c), 99.5)), 6.0)

    frames_pil = []
    for fi in frame_list:
        fc = det.frame_cache[fi]
        ts, pair_idx = fc["timestamp"], fc["pair_idx"]
        fig, axes = plt.subplots(2, 3, figsize=(21, 11))

        axes[0, 0].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        axes[0, 0].set_title(f"1. Original RD (Pair {pair_idx})", fontsize=10, fontweight="bold")

        im2 = axes[0, 1].imshow(pr_d2c[fi].T, origin="lower", aspect="auto", cmap="RdBu_r", extent=[0, 360, r_rs[0], r_rs[-1]], vmin=-vlim, vmax=vlim)
        axes[0, 1].set_title("2. Signed $P_{D,C}(\\text{PA}, r)$", fontsize=10, fontweight="bold")
        axes[0, 1].set_xlabel("PA (deg)"); axes[0, 1].set_ylabel("Radius ($R_\\odot$)")
        fig.colorbar(im2, ax=axes[0, 1], fraction=0.046, pad=0.04)

        im3 = axes[0, 2].imshow(pv_d2c[fi, :, out_mask].T, origin="lower", aspect="auto", cmap="RdBu_r", extent=[0, 360, v_out[0], v_out[-1]], vmin=-vlim, vmax=vlim)
        axes[0, 2].set_title("3. Signed $P_{Dv,C}(\\text{PA}, v)$", fontsize=10, fontweight="bold")
        axes[0, 2].set_xlabel("PA (deg)"); axes[0, 2].set_ylabel("Velocity (km/s)")
        fig.colorbar(im3, ax=axes[0, 2], fraction=0.046, pad=0.04)

        im4 = axes[1, 0].imshow(pvr_d2c[fi].T, origin="lower", aspect="auto", cmap="RdBu_r", extent=[V_GRID_KMS[0], V_GRID_KMS[-1], r_rs[0], r_rs[-1]], vmin=-vlim, vmax=vlim)
        axes[1, 0].axvline(0, color="black", linestyle=":", alpha=0.6)
        axes[1, 0].set_title("4. Signed $P_{Dvr,C}(v, r)$", fontsize=10, fontweight="bold")
        axes[1, 0].set_xlabel("Velocity (km/s)"); axes[1, 0].set_ylabel("Radius ($R_\\odot$)")
        fig.colorbar(im4, ax=axes[1, 0], fraction=0.046, pad=0.04)

        pas = np.arange(360)
        axes[1, 1].plot(pas, at_d2c[fi], color="navy", linewidth=1.7, label="Outward D2-C (v > 0)")
        axes[1, 1].plot(pas, at_d2c_in[fi], color="crimson", linestyle="--", linewidth=1.3, label="Inward D2-C (v < 0)")
        axes[1, 1].axhline(0, color="black", linewidth=0.8)
        axes[1, 1].set_xlim(0, 360); axes[1, 1].set_ylim(-vlim * 0.6, vlim * 1.1)
        axes[1, 1].set_title("5. Outward vs Inward Differential $A_D(\\text{PA})$", fontsize=10, fontweight="bold")
        axes[1, 1].grid(True, alpha=0.3); axes[1, 1].legend(fontsize=8)

        c_signed = backproject_polar_to_rd(pr_d2c[fi], r_px, sx, sy, valid_mask_2d=fc["val"])
        im6 = axes[1, 2].imshow(c_signed, cmap="RdBu_r", origin="lower", extent=[0, 256, 0, 256], vmin=-vlim, vmax=vlim)
        axes[1, 2].set_title("6. Signed Differential $D_C$ on RD", fontsize=10, fontweight="bold")
        fig.colorbar(im6, ax=axes[1, 2], fraction=0.046, pad=0.04)

        fig.suptitle(f"RET-D1-D Signed Diagnostic — {dname} | Pair {pair_idx} ({ts.strftime('%Y-%m-%d %H:%M UTC')})", fontsize=13, fontweight="bold")
        fig.canvas.draw()
        frames_pil.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())).convert("RGB"))
        plt.close(fig)

    frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:], duration=300, loop=0, optimize=True)
    print(f"[{did}] Saved signed diagnostic animation to {out_gif}")


def render_focused_hypothesis_comparison(fc_spec, det, vdata, d0_at_c, d2_at_c, d2_r, d2_v, d2_nc, out_path):
    pa, f_idx = fc_spec["pa"], fc_spec["f_idx"]
    vol_ev, vol_val = vdata["vol_ev"], vdata["vol_val"]
    ts_unix, ts_dt = vdata["ts_unix_utc"], vdata["ts_dt"]
    r_px, r_rs, rsun_px = vdata["r_px"], vdata["r_rs"], vdata["rsun_px"]

    win_idx, _ = get_trailing_window_indices(ts_unix, f_idx, win_hours=6.0)
    r_cur = float(d2_r[f_idx, pa])
    v_cur = float(d2_v[f_idx, pa])
    if not np.isfinite(r_cur) or not np.isfinite(v_cur):
        return None

    tr = evaluate_hypothesis_trace(vol_ev, vol_val, r_px, ts_unix, f_idx, win_idx, pa, r_cur, v_cur, rsun_px)

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    t_win_dt = [ts_dt[i] for i in win_idx]
    t_num = mdates.date2num(t_win_dt)
    T_m, R_m = np.meshgrid(t_num, r_rs)

    # 1. PA Time-Distance Map + Moving & Stationary Trajectories
    axes[0, 0].pcolormesh(T_m, R_m, vol_ev[win_idx, :, pa].T, shading="nearest", cmap="inferno", vmin=0, vmax=4.0)
    axes[0, 0].plot(t_num, tr["r_move_px"] / rsun_px, "o-", color="cyan", linewidth=2.0, label=f"Moving (v={v_cur:.0f} km/s)")
    axes[0, 0].axhline(r_cur / rsun_px, color="lime", linestyle="--", linewidth=1.8, label=f"Stationary (r={r_cur:.1f} px)")
    axes[0, 0].xaxis_date(); axes[0, 0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[0, 0].set_ylim(r_rs[0], r_rs[-1])
    axes[0, 0].set_title(f"1. PA {pa}° Time–Distance & Trajectories", fontsize=11, fontweight="bold")
    axes[0, 0].set_ylabel("Radius ($R_\\odot$)"); axes[0, 0].legend(fontsize=8)

    # 2. Sampled Evidence: E_move vs E_static
    x_obs = np.arange(len(win_idx))
    axes[0, 1].plot(x_obs, tr["ev_move"], "o-", color="cyan", markeredgecolor="black", label="$E_{\\rm move}$")
    axes[0, 1].plot(x_obs, tr["ev_stat"], "s--", color="orange", markeredgecolor="black", label="$E_{\\rm static}$")
    axes[0, 1].set_title(f"2. Sampled Evidence ($N_{{\\rm common}}$={tr['n_common']}/{len(win_idx)})", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("Trailing Window Observation Index"); axes[0, 1].set_ylabel("Evidence Intensity")
    axes[0, 1].grid(True, alpha=0.3); axes[0, 1].legend(fontsize=8)

    # 3. Observation-Level Differences delta_i = E_move - E_stat
    deltas = np.nan_to_num(tr["delta"], nan=0.0)
    cols = ["teal" if (c and d >= 0) else ("crimson" if c else "gray") for d, c in zip(deltas, tr["common"])]
    axes[1, 0].bar(x_obs, deltas, color=cols, alpha=0.85)
    axes[1, 0].axhline(0, color="black", linewidth=1.0)
    axes[1, 0].set_title(f"3. Observation Deltas $\\delta_i$ (Teal=+, Red=-, Gray=Invalid)", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("Trailing Window Observation Index"); axes[1, 0].set_ylabel("$\\delta_i$")
    axes[1, 0].grid(True, alpha=0.3)

    # 4. Cumulative Differential Score vs D0
    cum_da = np.cumsum(np.where(tr["common"], deltas, 0.0))
    axes[1, 1].plot(x_obs, cum_da, "o-", color="navy", linewidth=2.0, label=f"Cumulative $D_A$ (Final={tr['d_a']:.2f})")
    axes[1, 1].axhline(0, color="red", linestyle=":", linewidth=1.2)
    axes[1, 1].set_title(f"4. Cumulative $D_A$ | D0-C={d0_at_c[f_idx, pa]:.2f} vs D2-C={tr['d_c']:.2f}", fontsize=11, fontweight="bold")
    axes[1, 1].set_xlabel("Trailing Window Observation Index"); axes[1, 1].set_ylabel("Cumulative $D_A$")
    axes[1, 1].grid(True, alpha=0.3); axes[1, 1].legend(fontsize=8)

    fig.suptitle(f"RET-D1-D Hypothesis Comparison — {fc_spec['title']}", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return {
        "case_id": fc_spec["cid"], "pa_deg": pa, "pair_idx": det.frame_cache[f_idx]["pair_idx"],
        "r_current_px": round(r_cur, 2), "v_kms": v_cur,
        "n_window": len(win_idx), "n_common": tr["n_common"],
        "d0_c": round(float(d0_at_c[f_idx, pa]), 3),
        "d2_a": round(tr["d_a"], 3), "d2_b": round(tr["d_b"], 3), "d2_c": round(tr["d_c"], 3),
    }


def main():
    for sub in ("animations", "score_projections", "angular_profiles", "diagnostics", "synthetic_validation", "tables"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    summary_rows = []
    focus_rows = []
    runtime_rows = []

    for dspec in DATASETS:
        did = dspec["dataset_id"]
        print(f"\n{'='*75}\n[D1-D] Processing {did}: {dspec['display_name']}\n{'='*75}")
        tracemalloc.start()
        t0_proc = time.perf_counter()

        vdata = load_st0_volume(did)
        det = load_live_tracking_input(dspec["detection_dir"])
        vol_ev, vol_val = vdata["vol_ev"], vdata["vol_val"]
        ts_unix, r_px, rsun_px = vdata["ts_unix_utc"], vdata["r_px"], vdata["rsun_px"]
        n_t, n_r, n_pa = vol_ev.shape
        n_v = len(V_GRID_KMS)

        pr_d0c = np.zeros((n_t, n_pa, n_r), dtype=np.float32)
        pr_d2a = np.full((n_t, n_pa, n_r), np.nan, dtype=np.float32)
        pr_d2c = np.full((n_t, n_pa, n_r), np.nan, dtype=np.float32)
        pr_d2nc = np.zeros((n_t, n_pa, n_r), dtype=np.int16)
        pv_d2c = np.full((n_t, n_pa, n_v), np.nan, dtype=np.float32)
        pvr_d2c = np.full((n_t, n_v, n_r), np.nan, dtype=np.float32)

        at_d0c = np.zeros((n_t, n_pa), dtype=np.float32)
        at_d1c = np.full((n_t, n_pa), np.nan, dtype=np.float32)
        at_d2a = np.full((n_t, n_pa), np.nan, dtype=np.float32)
        at_d2b = np.full((n_t, n_pa), np.nan, dtype=np.float32)
        at_d2c = np.full((n_t, n_pa), np.nan, dtype=np.float32)
        at_d2c_r = np.full((n_t, n_pa), np.nan, dtype=np.float32)
        at_d2c_v = np.full((n_t, n_pa), np.nan, dtype=np.float32)
        at_d2c_nc = np.zeros((n_t, n_pa), dtype=np.int16)
        at_d2c_in = np.full((n_t, n_pa), np.nan, dtype=np.float32)

        for ti in range(n_t):
            win_idx, _ = get_trailing_window_indices(ts_unix, ti, win_hours=6.0)
            res = compute_d1d_volumes_at_t(vol_ev, vol_val, r_px, ts_unix, ti, win_idx, V_GRID_KMS, rsun_px)
            p_d0 = compute_d1_projections(res["d0_c"], res["d0_nv"], res["current_val"], V_GRID_KMS, r_px)
            p_d1 = compute_d1d_projections(res["d1_c"], res["d0_nv"], res["current_val"], V_GRID_KMS, r_px)
            p_d2a = compute_d1d_projections(res["d2_a"], res["d2_nc"], res["current_val"], V_GRID_KMS, r_px)
            p_d2b = compute_d1d_projections(res["d2_b"], res["d2_nc"], res["current_val"], V_GRID_KMS, r_px)
            p_d2c = compute_d1d_projections(res["d2_c"], res["d2_nc"], res["current_val"], V_GRID_KMS, r_px)

            pr_d0c[ti], at_d0c[ti] = p_d0["p_r"], p_d0["a_t"]
            at_d1c[ti] = p_d1["a_d"]
            pr_d2a[ti], at_d2a[ti] = p_d2a["p_d"], p_d2a["a_d"]
            at_d2b[ti] = p_d2b["a_d"]
            pr_d2c[ti], pr_d2nc[ti] = p_d2c["p_d"], p_d2c["p_d_nc"]
            pv_d2c[ti], pvr_d2c[ti] = p_d2c["p_dv"], p_d2c["p_dvr"]
            at_d2c[ti], at_d2c_r[ti], at_d2c_v[ti], at_d2c_nc[ti] = p_d2c["a_d"], p_d2c["a_d_r"], p_d2c["a_d_v"], p_d2c["a_d_nc"]
            at_d2c_in[ti] = p_d2c["a_d_inward"]

        elapsed_s = time.perf_counter() - t0_proc
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        runtime_rows.append({
            "dataset_id": did, "n_frames": n_t,
            "total_elapsed_sec": round(elapsed_s, 2),
            "sec_per_observation": round(elapsed_s / n_t, 3),
            "peak_memory_mb": round(peak_mem / 1e6, 2),
        })
        print(f"[{did}] Computed {n_t} D1-D volumes in {elapsed_s:.2f}s ({elapsed_s/n_t:.3f}s/frame, peak {peak_mem/1e6:.1f} MB).")

        np.savez_compressed(
            OUT_DIR / f"score_projections/{did}_d1d_6h_projections.npz",
            pr_d0c=pr_d0c, pr_d2a=pr_d2a, pr_d2c=pr_d2c, pr_d2nc=pr_d2nc,
            at_d0c=at_d0c, at_d1c=at_d1c, at_d2a=at_d2a, at_d2b=at_d2b,
            at_d2c=at_d2c, at_d2c_r=at_d2c_r, at_d2c_v=at_d2c_v, at_d2c_nc=at_d2c_nc, at_d2c_in=at_d2c_in,
        )

        # Save angular profile summary CSV
        ang_rows = []
        for ti in range(n_t):
            valid_pas = np.isfinite(at_d2c[ti])
            pk_pa = int(np.nanargmax(at_d2c[ti])) if np.any(valid_pas) else -1
            ang_rows.append({
                "dataset_id": did, "frame_idx": ti, "pair_idx": det.frame_cache[ti]["pair_idx"],
                "timestamp_utc": vdata["ts_str"][ti],
                "d0_c_max": round(float(at_d0c[ti].max()), 3), "d0_c_peak_pa": int(at_d0c[ti].argmax()),
                "d2_c_max": round(float(at_d2c[ti, pk_pa]), 3) if pk_pa >= 0 else np.nan,
                "d2_c_peak_pa": pk_pa,
                "d2_c_peak_r_px": round(float(at_d2c_r[ti, pk_pa]), 2) if pk_pa >= 0 else np.nan,
                "d2_c_peak_v_kms": float(at_d2c_v[ti, pk_pa]) if pk_pa >= 0 else np.nan,
                "d2_c_peak_n_common": int(at_d2c_nc[ti, pk_pa]) if pk_pa >= 0 else 0,
                "d2_c_inward_max": round(float(np.nanmax(at_d2c_in[ti])), 3) if np.any(np.isfinite(at_d2c_in[ti])) else np.nan,
            })
        pd.DataFrame(ang_rows).to_csv(OUT_DIR / f"angular_profiles/{did}_d1d_angular_profiles.csv", index=False)

        for lbl, arr in [("D0-C", at_d0c), ("D1-C", at_d1c), ("D2-A", at_d2a), ("D2-B", at_d2b), ("D2-C", at_d2c), ("D2-C_Inward", at_d2c_in)]:
            v_arr = arr[np.isfinite(arr)]
            summary_rows.append({
                "dataset_id": did, "score_method": lbl,
                "p10": round(float(np.percentile(v_arr, 10)), 3),
                "median": round(float(np.median(v_arr)), 3),
                "p90": round(float(np.percentile(v_arr, 90)), 3),
                "p99": round(float(np.percentile(v_arr, 99)), 3),
                "max": round(float(np.max(v_arr)), 3),
                "min": round(float(np.min(v_arr)), 3),
            })

        # Animations
        render_primary_6panel_animation(
            did, dspec["display_name"], det, vdata,
            pr_d0c, pr_d2a, pr_d2c, pr_d2nc, at_d0c, at_d1c, at_d2c,
            dspec["anim_frames"], OUT_DIR / f"animations/{did}_d1d_6panel.gif"
        )
        render_signed_diagnostic_animation(
            did, dspec["display_name"], det, vdata,
            pr_d2c, pv_d2c, pvr_d2c, at_d2c, at_d2c_in,
            dspec["anim_frames"], OUT_DIR / f"animations/{did}_d1d_signed_diagnostic.gif"
        )

        # Focused hypothesis comparison
        for fc_spec in dspec["focus_cases"]:
            f_row = render_focused_hypothesis_comparison(
                fc_spec, det, vdata, at_d0c, at_d2c, at_d2c_r, at_d2c_v, at_d2c_nc,
                OUT_DIR / f"diagnostics/{fc_spec['cid']}.png"
            )
            if f_row:
                focus_rows.append(f_row)

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "tables/d1d_quantitative_summary.csv", index=False)
    pd.DataFrame(focus_rows).to_csv(OUT_DIR / "tables/d1d_focused_cases_summary.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(OUT_DIR / "tables/d1d_runtime_memory.csv", index=False)

    manifest = {
        "experiment": "RET-D1-D",
        "description": "Differential Motion Evidence Against Stationary Hypotheses",
        "timestamp": datetime.now().isoformat(),
        "datasets": [d["dataset_id"] for d in DATASETS],
    }
    with open(OUT_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== D1-D Focused Cases Comparison ===")
    print(pd.DataFrame(focus_rows).to_string(index=False))
    print("\n=== D1-D Runtime & Memory ===")
    print(pd.DataFrame(runtime_rows).to_string(index=False))
    print("\nRET-D1-D REAL-DATA EVALUATION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
