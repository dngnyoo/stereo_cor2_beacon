#!/usr/bin/env python3
"""RET-D1: Full Real-Data Continuous Score Volume Evaluation & Visualization."""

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
    compute_d1_score_volume_at_t,
    get_trailing_window_indices,
)
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix

ST0_VOL_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence/evidence_volumes"
OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_d1_dominant_propagation"

V_GRID_KMS = np.arange(-500.0, 2001.0, 10.0)  # 251 bins, dv = 10 km/s

DATASETS = [
    {
        "dataset_id": "20101212",
        "display_name": "2010-12-12 (Reference Benchmark)",
        "detection_dir": REPO_ROOT / "runs/integrated_general_63_detection",
        "milestone_frames": [35, 45],  # Pair 36 (T40/T41), Pair 46 (T51)
        "anim_frames": list(range(28, 54)),
        "focus_cases": [
            {"name": "t40", "title": "2010-12-12 T40 (PA 107°)", "pa": 107, "f_idx": 35, "t_range": (31, 43)},
            {"name": "t41", "title": "2010-12-12 T41 (PA 47°)", "pa": 47, "f_idx": 37, "t_range": (31, 50)},
            {"name": "t51", "title": "2010-12-12 T51 (PA 163°)", "pa": 163, "f_idx": 45, "t_range": (40, 53)},
        ],
    },
    {
        "dataset_id": "20240503",
        "display_name": "2024-05-03 (Solar Max Precursor)",
        "detection_dir": REPO_ROOT / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "milestone_frames": [16, 20],  # Pair 17, Pair 21
        "anim_frames": list(range(8, 36)),
        "focus_cases": [
            {"name": "broad_cme", "title": "2024-05-03 Broad CME (PA 240°)", "pa": 240, "f_idx": 16, "t_range": (8, 30)},
        ],
    },
    {
        "dataset_id": "20240510",
        "display_name": "2024-05-10 (Solar Max Superstorm)",
        "detection_dir": REPO_ROOT / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "milestone_frames": [121, 125, 133],  # Pairs 122, 126, 134
        "anim_frames": list(range(116, 138)),
        "focus_cases": [
            {"name": "ne_cme", "title": "2024-05-10 Missing NE CME (PA 25°)", "pa": 25, "f_idx": 127, "t_range": (118, 138)},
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


def render_6panel_d1_animation(
    did: str, dname: str, det, vdata: Dict[str, Any],
    pr_c: np.ndarray, pv_c: np.ndarray, pvr_c: np.ndarray,
    at_c: np.ndarray, at_stat: np.ndarray, at_in: np.ndarray,
    frame_list: List[int], out_gif: Path, vmax_c: float,
):
    print(f"[{did}] Rendering 6-panel D1-C animation ({len(frame_list)} frames)...")
    sx, sy = det.geometry.sx, det.geometry.sy
    r_px, r_rs = vdata["r_px"], vdata["r_rs"]
    out_mask = V_GRID_KMS > 0.0
    v_out = V_GRID_KMS[out_mask]

    cmap_heat = plt.cm.inferno.copy()
    cmap_heat.set_bad(color="#1f2937")  # Distinguish invalid FOV pixels clearly

    frames_pil = []
    for fi in frame_list:
        fc = det.frame_cache[fi]
        ts = fc["timestamp"]
        pair_idx = fc["pair_idx"]

        fig = plt.figure(figsize=(21, 11))
        gs = fig.add_gridspec(2, 3, hspace=0.28, wspace=0.22)

        # Panel 1: Original RD
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        ax1.plot(sx, sy, "y+", markersize=8)
        ax1.set_title(f"1. North-Up RD (Pair {pair_idx})", fontsize=10, fontweight="bold")

        # Panel 2: PA-Radius Outward Score Map P_r(PA, r)
        ax2 = fig.add_subplot(gs[0, 1])
        im2 = ax2.imshow(pr_c[fi].T, origin="lower", aspect="auto", cmap=cmap_heat,
                         extent=[0, 360, r_rs[0], r_rs[-1]], vmin=0, vmax=vmax_c)
        ax2.set_title("2. PA–Radius Outward Score $P_r(\\text{PA}, r)$ (D1-C)", fontsize=10, fontweight="bold")
        ax2.set_xlabel("PA (deg)"); ax2.set_ylabel("Radius ($R_\\odot$)")
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

        # Panel 3: PA-Velocity Outward Score Map P_v(PA, v)
        ax3 = fig.add_subplot(gs[0, 2])
        im3 = ax3.imshow(pv_c[fi, :, out_mask].T, origin="lower", aspect="auto", cmap="viridis",
                         extent=[0, 360, v_out[0], v_out[-1]], vmin=0, vmax=vmax_c)
        ax3.set_title("3. PA–Velocity Outward Score $P_v(\\text{PA}, v)$ (D1-C)", fontsize=10, fontweight="bold")
        ax3.set_xlabel("PA (deg)"); ax3.set_ylabel("Velocity (km/s)")
        fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

        # Panel 4: Angular Score Profile A_t(PA)
        ax4 = fig.add_subplot(gs[1, 0])
        pas = np.arange(360)
        ax4.plot(pas, at_c[fi], color="cyan", linewidth=1.8, label="Outward (v > 0)")
        ax4.plot(pas, at_stat[fi], color="orange", linestyle="--", linewidth=1.2, label="Stationary (v = 0)")
        ax4.plot(pas, at_in[fi], color="magenta", linestyle=":", linewidth=1.1, label="Inward (v < 0)")
        ax4.set_facecolor("#111827")
        ax4.set_xlim(0, 360); ax4.set_ylim(0, vmax_c * 1.1)
        ax4.set_title("4. Angular Score Profile $A_t(\\text{PA})$", fontsize=10, fontweight="bold")
        ax4.set_xlabel("PA (deg)"); ax4.set_ylabel("D1-C Score")
        ax4.grid(True, alpha=0.25); ax4.legend(loc="upper right", fontsize=8)

        # Panel 5: Velocity-Radius Score Map P_vr(v, r)
        ax5 = fig.add_subplot(gs[1, 1])
        im5 = ax5.imshow(pvr_c[fi].T, origin="lower", aspect="auto", cmap=cmap_heat,
                         extent=[V_GRID_KMS[0], V_GRID_KMS[-1], r_rs[0], r_rs[-1]], vmin=0, vmax=vmax_c)
        ax5.axvline(0, color="white", linestyle=":", alpha=0.6)
        ax5.set_title("5. Velocity–Radius Score $P_{vr}(v, r)$ (Max over PA)", fontsize=10, fontweight="bold")
        ax5.set_xlabel("Velocity (km/s)"); ax5.set_ylabel("Radius ($R_\\odot$)")
        fig.colorbar(im5, ax=ax5, fraction=0.046, pad=0.04)

        # Panel 6: Continuous Score Backprojection onto RD
        ax6 = fig.add_subplot(gs[1, 2])
        cart_score = backproject_polar_to_rd(pr_c[fi], r_px, sx, sy, valid_mask_2d=fc["val"])
        ax6.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        im6 = ax6.imshow(cart_score, cmap=cmap_heat, origin="lower", extent=[0, 256, 0, 256],
                         vmin=0, vmax=vmax_c, alpha=0.58)
        ax6.plot(sx, sy, "c+", markersize=8)
        ax6.set_title("6. Continuous D1-C Score Projected on RD", fontsize=10, fontweight="bold")
        fig.colorbar(im6, ax=ax6, fraction=0.046, pad=0.04)

        fig.suptitle(f"RET-D1 Continuous Outward Score Volume (6h Trailing) — {dname} | Pair {pair_idx} ({ts.strftime('%Y-%m-%d %H:%M UTC')})", fontsize=13, fontweight="bold")
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames_pil.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(fig)

    frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:], duration=300, loop=0, optimize=True)
    print(f"[{did}] Saved 6-panel D1 animation to {out_gif}")


def render_score_method_comparison_animation(det, vdata, pr_a, pr_b, pr_c, at_a, at_b, at_c, frame_list, out_gif):
    print("[20101212] Rendering D1-A vs D1-B vs D1-C comparison animation...")
    sx, sy = det.geometry.sx, det.geometry.sy
    r_px = vdata["r_px"]
    vmax_a = float(np.percentile(at_a, 99.5))
    vmax_b = float(np.percentile(at_b, 99.5))
    vmax_c = float(np.percentile(at_c, 99.5))

    frames_pil = []
    for fi in frame_list:
        fc = det.frame_cache[fi]
        ts = fc["timestamp"]
        pair_idx = fc["pair_idx"]
        fig, axes = plt.subplots(2, 3, figsize=(19, 10))
        for col_i, (pr_arr, at_arr, vmax, lbl) in enumerate([
            (pr_a[fi], at_a[fi], vmax_a, "D1-A: Sum $\\sum E_i$"),
            (pr_b[fi], at_b[fi], vmax_b, "D1-B: Mean $\\sum E_i / N_{\\rm valid}$"),
            (pr_c[fi], at_c[fi], vmax_c, "D1-C: Sqrt Norm $\\sum E_i / \\sqrt{N_{\\rm valid}}$"),
        ]):
            cart = backproject_polar_to_rd(pr_arr, r_px, sx, sy, valid_mask_2d=fc["val"])
            axes[0, col_i].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
            im = axes[0, col_i].imshow(cart, cmap="inferno", origin="lower", extent=[0, 256, 0, 256], vmin=0, vmax=vmax, alpha=0.6)
            axes[0, col_i].set_title(f"{lbl} — RD Overlay", fontsize=10, fontweight="bold")
            fig.colorbar(im, ax=axes[0, col_i], fraction=0.046, pad=0.04)

            axes[1, col_i].plot(np.arange(360), at_arr, color="navy", linewidth=1.6)
            axes[1, col_i].set_xlim(0, 360); axes[1, col_i].set_ylim(0, vmax * 1.15)
            axes[1, col_i].set_title(f"{lbl} — $A_t(\\text{{PA}})$", fontsize=10, fontweight="bold")
            axes[1, col_i].set_xlabel("PA (deg)"); axes[1, col_i].grid(True, alpha=0.3)

        fig.suptitle(f"RET-D1 Score Comparison (D1-A vs D1-B vs D1-C) — 2010-12-12 Pair {pair_idx} ({ts.strftime('%H:%M UTC')})", fontsize=13, fontweight="bold")
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        frames_pil.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(fig)

    frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:], duration=300, loop=0, optimize=True)
    print(f"[20101212] Saved score comparison animation to {out_gif}")


def render_focused_diagnostic(did: str, fc_spec: Dict[str, Any], det, vdata: Dict[str, Any], pr_c, pv_c, at_c, at_stat, res_milestone: Dict[str, Any], out_path: Path):
    pa = fc_spec["pa"]
    f_idx = fc_spec["f_idx"]
    t0, t1 = fc_spec["t_range"]
    ts_dt = vdata["ts_dt"]
    r_px, r_rs = vdata["r_px"], vdata["r_rs"]
    sx, sy = det.geometry.sx, det.geometry.sy
    fc = det.frame_cache[f_idx]
    vmax_c = float(np.percentile(at_c[t0:t1], 99.5))
    vmax_c = max(vmax_c, 5.0)

    fig = plt.figure(figsize=(21, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.32, wspace=0.22)

    t_num = mdates.date2num(ts_dt[t0:t1])
    T_pa, PA_m = np.meshgrid(t_num, np.arange(360))

    # 1. Angular Score Evolution (Time x PA)
    ax1 = fig.add_subplot(gs[0, 0])
    im1 = ax1.pcolormesh(T_pa, PA_m, at_c[t0:t1].T, shading="nearest", cmap="inferno", vmin=0, vmax=vmax_c)
    ax1.axhline(pa, color="cyan", linestyle="--", linewidth=1.4, label=f"Target PA={pa}°")
    ax1.xaxis_date(); ax1.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax1.set_title("1. Outward Angular Score $A_t(\\text{PA})$ Evolution", fontsize=10, fontweight="bold")
    ax1.set_ylabel("PA (deg)"); ax1.legend(loc="upper right", fontsize=8)
    fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)

    # 2. PA-Radius Evolution at target PA (Time x R)
    T_r, R_m = np.meshgrid(t_num, r_rs)
    ax2 = fig.add_subplot(gs[0, 1])
    im2 = ax2.pcolormesh(T_r, R_m, pr_c[t0:t1, pa, :].T, shading="nearest", cmap="inferno", vmin=0, vmax=vmax_c)
    ax2.axvline(mdates.date2num(fc["timestamp"]), color="cyan", linestyle="--", linewidth=1.4)
    ax2.xaxis_date(); ax2.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax2.set_title(f"2. $P_r(\\text{{PA}}={pa}^\\circ, r)$ Score Evolution", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Radius ($R_\\odot$)")
    fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)

    # 3. PA-Velocity Evolution at target PA (Time x V)
    out_mask = V_GRID_KMS > 0.0
    v_out = V_GRID_KMS[out_mask]
    T_v, V_m = np.meshgrid(t_num, v_out)
    ax3 = fig.add_subplot(gs[0, 2])
    im3 = ax3.pcolormesh(T_v, V_m, pv_c[t0:t1, pa, out_mask].T, shading="nearest", cmap="viridis", vmin=0, vmax=vmax_c)
    ax3.axvline(mdates.date2num(fc["timestamp"]), color="cyan", linestyle="--", linewidth=1.4)
    ax3.xaxis_date(); ax3.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax3.set_title(f"3. $P_v(\\text{{PA}}={pa}^\\circ, v)$ Score Evolution", fontsize=10, fontweight="bold")
    ax3.set_ylabel("Velocity (km/s)")
    fig.colorbar(im3, ax=ax3, fraction=0.046, pad=0.04)

    # 4. Continuous RD Score Projection at milestone frame
    ax4 = fig.add_subplot(gs[1, 0])
    cart = backproject_polar_to_rd(pr_c[f_idx], r_px, sx, sy, valid_mask_2d=fc["val"])
    ax4.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
    im4 = ax4.imshow(cart, cmap="inferno", origin="lower", extent=[0, 256, 0, 256], vmin=0, vmax=vmax_c, alpha=0.6)
    ax4.set_title(f"4. Continuous RD Projection (Pair {fc['pair_idx']})", fontsize=10, fontweight="bold")
    fig.colorbar(im4, ax=ax4, fraction=0.046, pad=0.04)

    # 5. Stationary vs Outward Angular Score at milestone frame
    ax5 = fig.add_subplot(gs[1, 1])
    ax5.plot(np.arange(360), at_c[f_idx], color="navy", linewidth=1.8, label="Outward (v > 0)")
    ax5.plot(np.arange(360), at_stat[f_idx], color="orange", linestyle="--", linewidth=1.4, label="Stationary (v = 0)")
    ax5.axvline(pa, color="red", linestyle=":", linewidth=1.2)
    ax5.set_xlim(0, 360); ax5.grid(True, alpha=0.3)
    ax5.set_title("5. Outward vs Stationary Angular Profile", fontsize=10, fontweight="bold")
    ax5.set_xlabel("PA (deg)"); ax5.set_ylabel("D1-C Score"); ax5.legend(fontsize=8)

    # 6. Representative PA-Specific Velocity-Radius Score Map S_t(PA, r, v)
    ax6 = fig.add_subplot(gs[1, 2])
    vr_slice = res_milestone["score_c"][pa]  # (n_r, n_v)
    im6 = ax6.imshow(vr_slice, origin="lower", aspect="auto", cmap="inferno",
                     extent=[V_GRID_KMS[0], V_GRID_KMS[-1], r_rs[0], r_rs[-1]], vmin=0, vmax=vmax_c)
    ax6.axvline(0, color="cyan", linestyle="--", linewidth=1.2)
    ax6.set_title(f"6. PA {pa}° Velocity–Radius Slice $S_t(v, r)$", fontsize=10, fontweight="bold")
    ax6.set_xlabel("Velocity (km/s)"); ax6.set_ylabel("Radius ($R_\\odot$)")
    fig.colorbar(im6, ax=ax6, fraction=0.046, pad=0.04)

    fig.suptitle(f"RET-D1 Focused Diagnostic — {fc_spec['title']} ({fc['timestamp'].strftime('%Y-%m-%d %H:%M UTC')})", fontsize=14, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    for sub in ("animations", "score_volumes", "score_projections", "angular_profiles", "diagnostics", "synthetic_validation", "tables"):
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    summary_rows = []
    win_comp_rows = []
    runtime_rows = []

    for dspec in DATASETS:
        did = dspec["dataset_id"]
        print(f"\n{'='*75}\n[D1] Processing {did}: {dspec['display_name']}\n{'='*75}")

        tracemalloc.start()
        t0_proc = time.perf_counter()

        vdata = load_st0_volume(did)
        det = load_live_tracking_input(dspec["detection_dir"])
        vol_ev, vol_val = vdata["vol_ev"], vdata["vol_val"]
        ts_unix, r_px, rsun_px = vdata["ts_unix_utc"], vdata["r_px"], vdata["rsun_px"]
        n_t, n_r, n_pa = vol_ev.shape
        n_v = len(V_GRID_KMS)

        # Allocate continuous projection volumes for all timestamps
        pr_a = np.zeros((n_t, n_pa, n_r), dtype=np.float32)
        pr_b = np.zeros((n_t, n_pa, n_r), dtype=np.float32)
        pr_c = np.zeros((n_t, n_pa, n_r), dtype=np.float32)
        pr_c_v = np.zeros((n_t, n_pa, n_r), dtype=np.float32)
        pv_c = np.zeros((n_t, n_pa, n_v), dtype=np.float32)
        pvr_c = np.zeros((n_t, n_v, n_r), dtype=np.float32)
        at_a = np.zeros((n_t, n_pa), dtype=np.float32)
        at_b = np.zeros((n_t, n_pa), dtype=np.float32)
        at_c = np.zeros((n_t, n_pa), dtype=np.float32)
        at_c_r = np.zeros((n_t, n_pa), dtype=np.float32)
        at_c_v = np.zeros((n_t, n_pa), dtype=np.float32)
        at_c_nv = np.zeros((n_t, n_pa), dtype=np.int16)
        at_stat = np.zeros((n_t, n_pa), dtype=np.float32)
        at_in = np.zeros((n_t, n_pa), dtype=np.float32)

        milestone_vols = {}
        focus_f_map = {fc["f_idx"]: fc for fc in dspec["focus_cases"]}

        for ti in range(n_t):
            win_idx, _ = get_trailing_window_indices(ts_unix, ti, win_hours=6.0)
            res = compute_d1_score_volume_at_t(vol_ev, vol_val, r_px, ts_unix, ti, win_idx, V_GRID_KMS, rsun_px)
            pa_c = compute_d1_projections(res["score_c"], res["n_valid"], res["current_val"], V_GRID_KMS, r_px)
            pa_a = compute_d1_projections(res["score_a"], res["n_valid"], res["current_val"], V_GRID_KMS, r_px)
            pa_b = compute_d1_projections(res["score_b"], res["n_valid"], res["current_val"], V_GRID_KMS, r_px)

            pr_a[ti], pr_b[ti], pr_c[ti] = pa_a["p_r"], pa_b["p_r"], pa_c["p_r"]
            pr_c_v[ti] = pa_c["p_r_v_kms"]
            pv_c[ti] = pa_c["p_v"]
            pvr_c[ti] = pa_c["p_vr"]
            at_a[ti], at_b[ti], at_c[ti] = pa_a["a_t"], pa_b["a_t"], pa_c["a_t"]
            at_c_r[ti], at_c_v[ti], at_c_nv[ti] = pa_c["a_t_r_px"], pa_c["a_t_v_kms"], pa_c["a_t_n_valid"]
            at_stat[ti], at_in[ti] = pa_c["a_t_stationary"], pa_c["a_t_inward"]

            if ti in dspec["milestone_frames"] or ti in focus_f_map:
                milestone_vols[ti] = res

            # Temporal window comparison on milestone frames
            if ti in dspec["milestone_frames"]:
                for w_lbl, w_hr in [("2h", 2.0), ("4h", 4.0), ("6h", 6.0), ("full_seg", None)]:
                    w_i, _ = get_trailing_window_indices(ts_unix, ti, win_hours=w_hr)
                    r_w = res if w_hr == 6.0 else compute_d1_score_volume_at_t(vol_ev, vol_val, r_px, ts_unix, ti, w_i, V_GRID_KMS, rsun_px)
                    for sc_k in ("score_a", "score_b", "score_c"):
                        p_w = compute_d1_projections(r_w[sc_k], r_w["n_valid"], r_w["current_val"], V_GRID_KMS, r_px)
                        pk_pa = int(np.argmax(p_w["a_t"]))
                        win_comp_rows.append({
                            "dataset_id": did, "frame_idx": ti, "pair_idx": det.frame_cache[ti]["pair_idx"],
                            "window_mode": w_lbl, "n_window_frames": len(w_i), "score_method": sc_k,
                            "max_a_t": round(float(p_w["a_t"].max()), 3),
                            "median_a_t": round(float(np.median(p_w["a_t"])), 3),
                            "peak_pa": pk_pa,
                            "peak_r_px": round(float(p_w["a_t_r_px"][pk_pa]), 2),
                            "peak_v_kms": float(p_w["a_t_v_kms"][pk_pa]),
                            "peak_n_valid": int(p_w["a_t_n_valid"][pk_pa]),
                        })

        elapsed_s = time.perf_counter() - t0_proc
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        runtime_rows.append({
            "dataset_id": did, "n_frames": n_t,
            "total_elapsed_sec": round(elapsed_s, 2),
            "sec_per_observation": round(elapsed_s / n_t, 3),
            "peak_memory_mb": round(peak_mem / 1e6, 2),
        })
        print(f"[{did}] Computed all {n_t} trailing 6h score volumes & projections in {elapsed_s:.2f}s ({elapsed_s/n_t:.3f}s/frame, peak {peak_mem/1e6:.1f} MB).")

        # Save compressed projection volume & milestone 3D score volumes
        np.savez_compressed(
            OUT_DIR / f"score_projections/{did}_6h_projections.npz",
            pr_a=pr_a, pr_b=pr_b, pr_c=pr_c, pr_c_v=pr_c_v,
            pv_c=pv_c, pvr_c=pvr_c, at_a=at_a, at_b=at_b, at_c=at_c,
            at_c_r=at_c_r, at_c_v=at_c_v, at_c_nv=at_c_nv,
            at_stat=at_stat, at_in=at_in,
            v_grid_kms=V_GRID_KMS, r_bins_px=r_px, timestamps_str=np.array(vdata["ts_str"]),
        )
        np.savez_compressed(
            OUT_DIR / f"score_volumes/{did}_milestone_volumes.npz",
            **{f"f{ti}_{k}": v for ti, rdict in milestone_vols.items() for k, v in rdict.items()},
            v_grid_kms=V_GRID_KMS, r_bins_px=r_px,
        )

        # Save angular profile CSV for quick inspection
        ang_rows = []
        for ti in range(n_t):
            pk_pa = int(np.argmax(at_c[ti]))
            ang_rows.append({
                "dataset_id": did, "frame_idx": ti, "pair_idx": det.frame_cache[ti]["pair_idx"],
                "timestamp_utc": vdata["ts_str"][ti],
                "max_at_c": round(float(at_c[ti].max()), 3), "peak_pa": pk_pa,
                "peak_r_px": round(float(at_c_r[ti, pk_pa]), 2), "peak_v_kms": float(at_c_v[ti, pk_pa]),
                "peak_n_valid": int(at_c_nv[ti, pk_pa]),
                "max_at_stat": round(float(at_stat[ti].max()), 3),
                "max_at_inward": round(float(at_in[ti].max()), 3),
            })
        pd.DataFrame(ang_rows).to_csv(OUT_DIR / f"angular_profiles/{did}_angular_profiles_summary.csv", index=False)

        # Quantitative summary row
        for sc_lbl, at_arr in [("D1-A", at_a), ("D1-B", at_b), ("D1-C", at_c)]:
            summary_rows.append({
                "dataset_id": did, "score_method": sc_lbl,
                "at_median": round(float(np.median(at_arr)), 3),
                "at_p90": round(float(np.percentile(at_arr, 90)), 3),
                "at_p99": round(float(np.percentile(at_arr, 99)), 3),
                "at_max": round(float(np.max(at_arr)), 3),
                "stat_p99": round(float(np.percentile(at_stat, 99)), 3) if sc_lbl == "D1-C" else None,
                "inward_p99": round(float(np.percentile(at_in, 99)), 3) if sc_lbl == "D1-C" else None,
            })

        # Visualizations
        vmax_c = float(np.percentile(at_c, 99.5))
        vmax_c = max(vmax_c, 6.0)
        render_6panel_d1_animation(
            did, dspec["display_name"], det, vdata,
            pr_c, pv_c, pvr_c, at_c, at_stat, at_in,
            dspec["anim_frames"], OUT_DIR / f"animations/{did}_d1c_6panel.gif", vmax_c=vmax_c
        )
        if did == "20101212":
            render_score_method_comparison_animation(
                det, vdata, pr_a, pr_b, pr_c, at_a, at_b, at_c,
                dspec["anim_frames"], OUT_DIR / "animations/20101212_d1_abc_comparison.gif"
            )

        for fc_spec in dspec["focus_cases"]:
            render_focused_diagnostic(
                did, fc_spec, det, vdata, pr_c, pv_c, at_c, at_stat,
                milestone_vols[fc_spec["f_idx"]],
                OUT_DIR / f"diagnostics/{did}_{fc_spec['name']}_focused.png"
            )

    pd.DataFrame(summary_rows).to_csv(OUT_DIR / "tables/d1_quantitative_summary.csv", index=False)
    pd.DataFrame(win_comp_rows).to_csv(OUT_DIR / "tables/d1_window_comparison.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(OUT_DIR / "tables/d1_runtime_memory.csv", index=False)

    manifest = {
        "experiment": "RET-D1",
        "description": "Dominant Propagation Detection Using Continuous Score Volumes",
        "timestamp": datetime.now().isoformat(),
        "velocity_grid_kms": {"min": -500.0, "max": 2000.0, "step": 10.0, "n_bins": len(V_GRID_KMS)},
        "datasets": [d["dataset_id"] for d in DATASETS],
    }
    with open(OUT_DIR / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n=== D1 Quantitative Summary ===")
    print(pd.DataFrame(summary_rows).to_string(index=False))
    print("\n=== D1 Runtime & Memory ===")
    print(pd.DataFrame(runtime_rows).to_string(index=False))
    print("\nRET-D1 REAL-DATA EVALUATION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
