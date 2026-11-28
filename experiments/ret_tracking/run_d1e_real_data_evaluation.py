#!/usr/bin/env python3
"""RET-D1-E: Real-Data Best Static Hypothesis Competition Evaluation & Visualization."""

from __future__ import annotations

import json
import resource
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from cme_pipeline.live_tracking_input import load_live_tracking_input
from experiments.ret_tracking.d1_score_volume_engine import (
    backproject_polar_to_rd,
    get_trailing_window_indices,
)
from experiments.ret_tracking.d1e_best_static_engine import (
    compute_d1e_projections,
    compute_d1e_reference_single,
    compute_d1e_volumes_at_t,
)
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix

ST0_VOL_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence/evidence_volumes"
OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_d1_best_static"
V_GRID_KMS = np.arange(0.0, 2001.0, 10.0)

DATASETS = [
    {
        "dataset_id": "20101212",
        "display_name": "2010-12-12 (Reference Benchmark)",
        "detection_dir": REPO_ROOT / "runs/integrated_general_63_detection",
        "anim_frames": list(range(26, 54)),
        "targets": [
            {"cid": "20101212_t40_pa107", "title": "2010-12-12 T40 CME (PA 107°, Pair 36)", "pa": 107, "f_idx": 35, "kind": "target"},
            {"cid": "20101212_pair29_pa145", "title": "2010-12-12 Pair 29 (PA 145°)", "pa": 145, "f_idx": 28, "kind": "failure"},
            {"cid": "20101212_pair29_pa260", "title": "2010-12-12 Pair 29 (PA 260°)", "pa": 260, "f_idx": 28, "kind": "failure"},
            {"cid": "20101212_t51_pa163", "title": "2010-12-12 T51 (PA 163°, Pair 46)", "pa": 163, "f_idx": 45, "kind": "failure"},
        ],
    },
    {
        "dataset_id": "20240503",
        "display_name": "2024-05-03 (Solar Max Precursor)",
        "detection_dir": REPO_ROOT / "runs/20240503_full_002/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "anim_frames": list(range(8, 36)),
        "targets": [
            {"cid": "20240503_streamer_pa110", "title": "2024-05-03 Streamer (PA 110°, Pair 17)", "pa": 110, "f_idx": 16, "kind": "target"},
            {"cid": "20240503_broad_pa240", "title": "2024-05-03 Broad CME (PA 240°, Pair 17)", "pa": 240, "f_idx": 16, "kind": "target"},
        ],
    },
    {
        "dataset_id": "20240510",
        "display_name": "2024-05-10 (Solar Max Superstorm)",
        "detection_dir": REPO_ROOT / "runs/20240510_full_001/stage_runs/01_02_preprocessing_detection/02_detection/data/qc",
        "anim_frames": list(range(116, 138)),
        "targets": [
            {"cid": "20240510_necme_pa026", "title": "2024-05-10 NE CME (PA 26°, Pair 134)", "pa": 26, "f_idx": 133, "kind": "target"},
        ],
    },
]


def load_st0_volume(did: str) -> Dict[str, Any]:
    npz = np.load(ST0_VOL_DIR / f"{did}_polar_evidence_volume.npz")
    meta = json.loads(str(npz["metadata_json"]))
    ts_str = [str(s) for s in npz["timestamps_str"]]
    ts_unix_utc = np.array([parse_utc_unix(s) for s in ts_str], dtype=np.float64)
    return {
        "meta": meta,
        "vol_ev": npz["volume_ev"],
        "vol_val": npz["volume_val"],
        "ts_str": ts_str,
        "ts_unix_utc": ts_unix_utc,
        "r_px": npz["r_bins_px"],
        "r_rs": npz["r_bins_rsun"],
        "rsun_px": float(meta["rsun_px"]),
    }


def render_6panel_cartesian_gif(
    did, dname, det, vdata, maps, frame_list, out_gif,
):
    print(f"[{did}] Rendering 6-Panel Cartesian GIF ({len(frame_list)} frames)...")
    sx, sy = det.geometry.sx, det.geometry.sy
    r_px = vdata["r_px"]

    vmax_c = max(float(np.nanpercentile(maps["D1-C"]["p_d"], 99.5)), 5.0)
    vmax_diff = max(float(np.nanpercentile(np.maximum(0.0, np.nan_to_num(maps["D1-D"]["p_d"], nan=0.0)), 99.5)), 5.0)

    frames_pil = []
    for fi in frame_list:
        fc = det.frame_cache[fi]
        ts, pair_idx = fc["timestamp"], fc["pair_idx"]
        fig, axes = plt.subplots(2, 3, figsize=(19, 11))

        axes[0, 0].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
        axes[0, 0].plot(sx, sy, "y+", markersize=8)
        axes[0, 0].set_title(f"1. North-Up RD (Pair {pair_idx})", fontsize=10, fontweight="bold")

        panels = [
            (axes[0, 1], "D1-C", "2. D1-C (Outward Baseline)", vmax_c),
            (axes[0, 2], "D1-D", "3. D1-D (Endpoint Static Diff > 0)", vmax_diff),
            (axes[1, 0], "D1-E1", "4. D1-E1 (Global Best Static > 0)", vmax_diff),
            (axes[1, 1], "D1-E2", "5. D1-E2 (Range Best Static > 0)", vmax_diff),
            (axes[1, 2], "D1-E3", "6. D1-E3 (Hist-Only Range > 0)", vmax_diff),
        ]
        for ax, mname, title, vm in panels:
            arr = np.maximum(0.0, np.nan_to_num(maps[mname]["p_d"][fi], nan=0.0))
            cart = backproject_polar_to_rd(arr, r_px, sx, sy, valid_mask_2d=fc["val"])
            ax.imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
            im = ax.imshow(cart, cmap="inferno", origin="lower", extent=[0, 256, 0, 256], vmin=0.0, vmax=vm, alpha=0.62)
            ax.set_title(title, fontsize=10, fontweight="bold")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle(f"RET-D1-E Cartesian Comparison — {dname} | {ts} (Pair {pair_idx})", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.canvas.draw()
        w_px, h_px = fig.canvas.get_width_height()
        img = Image.frombuffer("RGBA", (w_px, h_px), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("RGB")
        frames_pil.append(img)
        plt.close(fig)

    frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:], duration=300, loop=0)


def render_6panel_pa_radius_gif(
    did, dname, det, vdata, maps, frame_list, out_gif,
):
    print(f"[{did}] Rendering 6-Panel PA-Radius GIF ({len(frame_list)} frames)...")
    r_rs = vdata["r_rs"]
    vmax_ev = max(float(np.nanpercentile(vdata["vol_ev"], 99.5)), 4.0)
    vmax_c = max(float(np.nanpercentile(maps["D1-C"]["p_d"], 99.5)), 5.0)
    vlim_diff = max(float(np.nanpercentile(np.abs(np.nan_to_num(maps["D1-D"]["p_d"], nan=0.0)), 99.0)), 5.0)

    frames_pil = []
    for fi in frame_list:
        fc = det.frame_cache[fi]
        ts, pair_idx = fc["timestamp"], fc["pair_idx"]
        fig, axes = plt.subplots(2, 3, figsize=(19, 10))
        ext = [0, 360, float(r_rs[0]), float(r_rs[-1])]

        im0 = axes[0, 0].imshow(vdata["vol_ev"][fi], cmap="magma", origin="lower", aspect="auto", extent=ext, vmin=0, vmax=vmax_ev)
        axes[0, 0].set_title("1. Current Evidence E(t, PA, r)", fontsize=10, fontweight="bold")
        fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

        im1 = axes[0, 1].imshow(maps["D1-C"]["p_d"][fi].T, cmap="inferno", origin="lower", aspect="auto", extent=ext, vmin=0, vmax=vmax_c)
        axes[0, 1].set_title("2. D1-C P_r(PA, r)", fontsize=10, fontweight="bold")
        fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

        for ax, mname, title in [
            (axes[0, 2], "D1-D", "3. D1-D Signed P_D(PA, r)"),
            (axes[1, 0], "D1-E1", "4. D1-E1 Signed P_D(PA, r)"),
            (axes[1, 1], "D1-E2", "5. D1-E2 Signed P_D(PA, r)"),
            (axes[1, 2], "D1-E3", "6. D1-E3 Signed P_D(PA, r)"),
        ]:
            im = ax.imshow(maps[mname]["p_d"][fi].T, cmap="RdBu_r", origin="lower", aspect="auto", extent=ext, vmin=-vlim_diff, vmax=vlim_diff)
            ax.set_title(title, fontsize=10, fontweight="bold")
            ax.set_xlabel("PA (deg)")
            ax.set_ylabel("Radius (R_sun)")
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle(f"RET-D1-E PA-Radius Comparison — {dname} | {ts} (Pair {pair_idx})", fontsize=13, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.canvas.draw()
        w_px, h_px = fig.canvas.get_width_height()
        img = Image.frombuffer("RGBA", (w_px, h_px), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("RGB")
        frames_pil.append(img)
        plt.close(fig)

    frames_pil[0].save(out_gif, save_all=True, append_images=frames_pil[1:], duration=300, loop=0)


def render_target_diagnostic(
    tcfg: Dict[str, Any], vdata: Dict[str, Any], maps: Dict[str, Any], out_png: Path
):
    pa, fi = tcfg["pa"], tcfg["f_idx"]
    r_px, ts_unix, rsun_px = vdata["r_px"], vdata["ts_unix_utc"], vdata["rsun_px"]
    win_idx, _ = get_trailing_window_indices(ts_unix, fi, win_hours=6.0)

    # Select D1-C peak (r, v) at this PA/frame as reference outward trajectory
    r_c = float(maps["D1-C"]["a_d_r"][fi, pa])
    v_c = float(maps["D1-C"]["a_d_v"][fi, pa])
    if not np.isfinite(r_c) or not np.isfinite(v_c):
        r_c, v_c = 60.0, 300.0
    ref = compute_d1e_reference_single(vdata["vol_ev"], vdata["vol_val"], r_px, ts_unix, fi, win_idx, pa, r_c, v_c, rsun_px)

    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    t_hrs = (ts_unix[win_idx] - ts_unix[win_idx[0]]) / 3600.0

    # 1. Height-Time + trajectories
    axes[0, 0].imshow(
        vdata["vol_ev"][win_idx, :, pa].T, aspect="auto", origin="lower",
        extent=[t_hrs[0], t_hrs[-1], float(r_px[0]), float(r_px[-1])], cmap="magma"
    )
    axes[0, 0].plot(t_hrs, ref["r_traj"], "c-o", lw=2, ms=4, label=f"Outward (r={r_c:.1f}, v={v_c:.0f})")
    axes[0, 0].axhline(r_c, color="lime", ls="--", lw=1.5, label=f"D1-D static ({r_c:.1f})")
    if np.isfinite(ref["e1_rho_opt"]):
        axes[0, 0].axhline(ref["e1_rho_opt"], color="orange", ls=":", lw=2, label=f"E1 rho* ({ref['e1_rho_opt']:.1f})")
    if np.isfinite(ref["e2_rho_opt"]):
        axes[0, 0].axhline(ref["e2_rho_opt"], color="yellow", ls="-.", lw=1.8, label=f"E2 rho* ({ref['e2_rho_opt']:.1f})")
    axes[0, 0].set_title("1. Height-Time & Trajectories", fontweight="bold")
    axes[0, 0].set_xlabel("Trailing Window Time (hr)")
    axes[0, 0].set_ylabel("Radius (px)")
    axes[0, 0].legend(fontsize=7.5, loc="upper left")

    # 2. Static score curve across radius
    axes[0, 1].plot(r_px, ref["static_curve_full"], "k-", lw=2, label="S_static(rho | I)")
    axes[0, 1].axhline(ref["s_out"], color="cyan", ls="--", lw=2, label=f"S_out={ref['s_out']:.2f}")
    rlo, rhi = ref["r_path"]
    if np.isfinite(rlo) and np.isfinite(rhi):
        axes[0, 1].axvspan(rlo, rhi, color="cyan", alpha=0.12, label="R_path")
    axes[0, 1].set_title(f"2. Static Curve | E1={ref['e1']:.2f}, E2={ref['e2']:.2f}, E3={ref['e3']:.2f}", fontweight="bold")
    axes[0, 1].set_xlabel("Static Radius rho (px)")
    axes[0, 1].set_ylabel("Matched-Support Score")
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8)

    # Time window around fi: [max(0, fi-12), min(n_t, fi+13)]
    t0 = max(0, fi - 12)
    t1 = min(len(ts_unix), fi + 13)
    f_span = np.arange(t0, t1)

    # 3. Differential score time series
    for m, col in [("D1-C", "gray"), ("D1-D", "green"), ("D1-E1", "orange"), ("D1-E2", "blue"), ("D1-E3", "magenta")]:
        axes[0, 2].plot(f_span, maps[m]["a_d"][f_span, pa], label=m, color=col, lw=1.8)
    axes[0, 2].axvline(fi, color="red", ls=":", lw=1.2)
    axes[0, 2].axhline(0.0, color="black", ls="--", lw=0.8)
    axes[0, 2].set_title("3. Peak PA Score Time Series", fontweight="bold")
    axes[0, 2].set_xlabel("Frame Index")
    axes[0, 2].legend(fontsize=7.5)
    axes[0, 2].grid(True, alpha=0.3)

    # 4. Optimized static radius over time
    for m, col in [("D1-E1", "orange"), ("D1-E2", "blue"), ("D1-E3", "magenta")]:
        axes[1, 0].plot(f_span, maps[m]["a_d_rho_opt"][f_span, pa], label=f"{m} rho*", color=col, lw=1.8)
    axes[1, 0].plot(f_span, maps["D1-C"]["a_d_r"][f_span, pa], "c--", label="D1-C r*", lw=1.5)
    axes[1, 0].axvline(fi, color="red", ls=":", lw=1.2)
    axes[1, 0].set_title("4. Optimized Static Radius Over Time", fontweight="bold")
    axes[1, 0].set_xlabel("Frame Index")
    axes[1, 0].set_ylabel("Radius (px)")
    axes[1, 0].legend(fontsize=7.5)
    axes[1, 0].grid(True, alpha=0.3)

    # 5. Peak velocity over time
    for m, col in [("D1-C", "gray"), ("D1-D", "green"), ("D1-E1", "orange"), ("D1-E2", "blue"), ("D1-E3", "magenta")]:
        axes[1, 1].plot(f_span, maps[m]["a_d_v"][f_span, pa], label=m, color=col, lw=1.6)
    axes[1, 1].axvline(fi, color="red", ls=":", lw=1.2)
    axes[1, 1].set_title("5. Peak Velocity Over Time (km/s)", fontweight="bold")
    axes[1, 1].set_xlabel("Frame Index")
    axes[1, 1].legend(fontsize=7.5)
    axes[1, 1].grid(True, alpha=0.3)

    # 6. Temporal support & Current-frame evidence at estimated endpoint
    axes[1, 2].plot(f_span, maps["D1-E2"]["a_d_nc"][f_span, pa], "b-o", ms=3, label="E2 N_valid")
    axes[1, 2].plot(f_span, maps["D1-E3"]["a_d_nc"][f_span, pa], "m--", label="E3 N_hist")
    ax_r = axes[1, 2].twinx()
    cur_ev_series = []
    for f_k in f_span:
        rk = maps["D1-E3"]["a_d_r"][f_k, pa]
        cur_ev_series.append(float(np.interp(rk, r_px, vdata["vol_ev"][f_k, :, pa])) if np.isfinite(rk) else np.nan)
    ax_r.plot(f_span, cur_ev_series, "r-", lw=1.5, label="E_cur at E3 r*")
    axes[1, 2].axvline(fi, color="red", ls=":", lw=1.2)
    axes[1, 2].set_title("6. Support Count & Current Evidence", fontweight="bold")
    axes[1, 2].set_xlabel("Frame Index")
    axes[1, 2].set_ylabel("Support Count")
    ax_r.set_ylabel("Current Evidence", color="red")
    axes[1, 2].grid(True, alpha=0.3)

    fig.suptitle(tcfg["title"], fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def run_all():
    for sub in ["score_projections", "animations", "target_diagnostics", "failure_cases", "tables", "runtime"]:
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)

    quant_rows, target_rows, runtime_rows = [], [], []
    methods = ["D1-C", "D1-D", "D1-E1", "D1-E2", "D1-E3", "D1-D_hist"]

    for dcfg in DATASETS:
        did, dname = dcfg["dataset_id"], dcfg["display_name"]
        print(f"\n=== [D1-E] Processing {did}: {dname} ===")
        det = load_live_tracking_input(dcfg["detection_dir"])
        vdata = load_st0_volume(did)
        n_t, n_r, n_pa = vdata["vol_ev"].shape
        ts_unix, r_px, rsun_px = vdata["ts_unix_utc"], vdata["r_px"], vdata["rsun_px"]

        maps: Dict[str, Dict[str, np.ndarray]] = {}
        for m in methods:
            maps[m] = {
                "p_d": np.full((n_t, n_pa, n_r), np.nan, dtype=np.float32),
                "p_d_pos": np.full((n_t, n_pa, n_r), np.nan, dtype=np.float32),
                "p_d_v": np.full((n_t, n_pa, n_r), np.nan, dtype=np.float32),
                "p_d_nc": np.zeros((n_t, n_pa, n_r), dtype=np.int16),
                "p_d_rho_opt": np.full((n_t, n_pa, n_r), np.nan, dtype=np.float32),
                "p_d_s_static": np.full((n_t, n_pa, n_r), np.nan, dtype=np.float32),
                "p_d_diff_vs_d1d": np.full((n_t, n_pa, n_r), np.nan, dtype=np.float32),
                "a_d": np.full((n_t, n_pa), np.nan, dtype=np.float32),
                "a_d_r": np.full((n_t, n_pa), np.nan, dtype=np.float32),
                "a_d_v": np.full((n_t, n_pa), np.nan, dtype=np.float32),
                "a_d_nc": np.zeros((n_t, n_pa), dtype=np.int16),
                "a_d_rho_opt": np.full((n_t, n_pa), np.nan, dtype=np.float32),
                "a_d_s_static": np.full((n_t, n_pa), np.nan, dtype=np.float32),
                "invalid_frac": np.zeros(n_t, dtype=np.float32),
            }

        t_start = time.time()
        for t_idx in range(n_t):
            if t_idx % 20 == 0:
                print(f"[{did}] Frame {t_idx}/{n_t} ({time.time()-t_start:.1f}s)...")
            win_idx, _ = get_trailing_window_indices(ts_unix, t_idx, win_hours=6.0)
            vols = compute_d1e_volumes_at_t(
                vdata["vol_ev"], vdata["vol_val"], r_px, ts_unix, t_idx, win_idx, V_GRID_KMS, rsun_px
            )
            spec = [
                ("D1-C", vols["d1c"], vols["n_valid"], None, None),
                ("D1-D", vols["d1d"], vols["d1d_nc"], None, None),
                ("D1-E1", vols["e1"], vols["n_valid"], vols["e1_s_static"], vols["e1_rho_opt"]),
                ("D1-E2", vols["e2"], vols["n_valid"], vols["e2_s_static"], vols["e2_rho_opt"]),
                ("D1-E3", vols["e3"], vols["e3_n_hist"], vols["e3_s_static"], vols["e3_rho_opt"]),
                ("D1-D_hist", vols["d1d_hist"], vols["e3_n_hist"], None, None),
            ]
            for m, dvol, nvol, sstat, ropt in spec:
                maps[m]["invalid_frac"][t_idx] = float(np.mean(~np.isfinite(dvol[:, :, 1:])))
                pr = compute_d1e_projections(
                    dvol, nvol, vols["current_val"], V_GRID_KMS, r_px,
                    s_static_vol=sstat, rho_opt_vol=ropt, d1d_vol=vols["d1d"]
                )
                for k in ["p_d", "p_d_pos", "p_d_v", "p_d_nc", "a_d", "a_d_r", "a_d_v", "a_d_nc"]:
                    maps[m][k][t_idx] = pr[k]
                for opt_k in ["p_d_rho_opt", "p_d_s_static", "p_d_diff_vs_d1d", "a_d_rho_opt", "a_d_s_static"]:
                    if opt_k in pr:
                        maps[m][opt_k][t_idx] = pr[opt_k]

            # Record targets if t_idx matches
            for tcfg in dcfg["targets"]:
                if tcfg["f_idx"] == t_idx:
                    pa = tcfg["pa"]
                    cur_ev_pa = vdata["vol_ev"][t_idx, :, pa]
                    for m, dvol, nvol, sstat, ropt in spec:
                        ar = float(maps[m]["a_d_r"][t_idx, pa])
                        av = float(maps[m]["a_d_v"][t_idx, pa])
                        ad = float(maps[m]["a_d"][t_idx, pa])
                        anc = int(maps[m]["a_d_nc"][t_idx, pa])
                        arho = float(maps[m]["a_d_rho_opt"][t_idx, pa])
                        cur_e = float(np.interp(ar, r_px, cur_ev_pa)) if np.isfinite(ar) else np.nan
                        target_rows.append({
                            "dataset_id": did, "case_id": tcfg["cid"], "kind": tcfg["kind"],
                            "pa": pa, "f_idx": t_idx, "method": m,
                            "peak_score": round(ad, 4) if np.isfinite(ad) else np.nan,
                            "peak_r_px": round(ar, 2) if np.isfinite(ar) else np.nan,
                            "peak_v_kms": round(av, 1) if np.isfinite(av) else np.nan,
                            "opt_rho_px": round(arho, 2) if np.isfinite(arho) else np.nan,
                            "n_support": anc,
                            "cur_ev_at_peak": round(cur_e, 4) if np.isfinite(cur_e) else np.nan,
                        })

        elapsed = time.time() - t_start
        peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        print(f"[{did}] Computed {n_t} D1-E frames in {elapsed:.2f}s ({elapsed/n_t:.3f}s/frame, peak {peak_mb:.1f} MB).")
        runtime_rows.append({
            "dataset_id": did, "n_frames": n_t, "total_elapsed_sec": round(elapsed, 2),
            "sec_per_frame": round(elapsed / n_t, 3), "peak_memory_mb": round(peak_mb, 2),
        })

        # Quantitative summary
        for m in methods:
            vals = maps[m]["p_d"][np.isfinite(maps[m]["p_d"])]
            quant_rows.append({
                "dataset_id": did, "method": m,
                "p10": round(float(np.percentile(vals, 10)), 3),
                "median": round(float(np.percentile(vals, 50)), 3),
                "p90": round(float(np.percentile(vals, 90)), 3),
                "p99": round(float(np.percentile(vals, 99)), 3),
                "max": round(float(np.max(vals)), 3),
                "min": round(float(np.min(vals)), 3),
                "mean_invalid_frac": round(float(np.mean(maps[m]["invalid_frac"])), 4),
            })

        # Save projections NPZ (without duplicating full 3D/4D volumes)
        save_dict = {}
        for m in methods:
            key_p = m.lower().replace("-", "_")
            save_dict[f"{key_p}_p_d"] = maps[m]["p_d"]
            save_dict[f"{key_p}_p_d_v"] = maps[m]["p_d_v"]
            save_dict[f"{key_p}_a_d"] = maps[m]["a_d"]
            if m in ("D1-E1", "D1-E2", "D1-E3"):
                save_dict[f"{key_p}_p_d_rho_opt"] = maps[m]["p_d_rho_opt"]
                save_dict[f"{key_p}_p_d_s_static"] = maps[m]["p_d_s_static"]
        np.savez_compressed(OUT_DIR / "score_projections" / f"{did}_d1e_6h_projections.npz", **save_dict)

        # Render animations
        render_6panel_cartesian_gif(
            did, dname, det, vdata, maps, dcfg["anim_frames"],
            OUT_DIR / "animations" / f"{did}_d1e_6panel_cartesian.gif",
        )
        render_6panel_pa_radius_gif(
            did, dname, det, vdata, maps, dcfg["anim_frames"],
            OUT_DIR / "animations" / f"{did}_d1e_6panel_pa_radius.gif",
        )

        # Render Target & Failure Diagnostics
        for tcfg in dcfg["targets"]:
            sub = "target_diagnostics" if tcfg["kind"] == "target" else "failure_cases"
            render_target_diagnostic(tcfg, vdata, maps, OUT_DIR / sub / f"{tcfg['cid']}.png")

    # Alternative trailing windows (3h, 6h, 12h) on 20101212 target frame 35 (T40)
    print("\n=== [D1-E] Trailing Window Comparison on 20101212 (3h, 6h, 12h) ===")
    vdata_10 = load_st0_volume("20101212")
    win_rows = []
    for wh in [3.0, 6.0, 12.0]:
        win_idx, _ = get_trailing_window_indices(vdata_10["ts_unix_utc"], 35, win_hours=wh)
        vols = compute_d1e_volumes_at_t(
            vdata_10["vol_ev"], vdata_10["vol_val"], vdata_10["r_px"], vdata_10["ts_unix_utc"],
            35, win_idx, V_GRID_KMS, vdata_10["rsun_px"]
        )
        for m, dv in [("D1-C", vols["d1c"]), ("D1-D", vols["d1d"]), ("D1-E1", vols["e1"]), ("D1-E2", vols["e2"]), ("D1-E3", vols["e3"])]:
            win_rows.append({
                "win_hours": wh, "n_window": len(win_idx), "method": m,
                "t40_pa107_max": round(float(np.nanmax(dv[107, :, 1:])), 4),
            })

    pd.DataFrame(quant_rows).to_csv(OUT_DIR / "tables/d1e_quantitative_summary.csv", index=False)
    pd.DataFrame(target_rows).to_csv(OUT_DIR / "tables/d1e_target_summary.csv", index=False)
    pd.DataFrame(win_rows).to_csv(OUT_DIR / "tables/d1e_window_comparison.csv", index=False)
    pd.DataFrame(runtime_rows).to_csv(OUT_DIR / "runtime/d1e_runtime_memory.csv", index=False)

    git_commit = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True).strip()
    manifest = {
        "experiment": "RET-D1-E",
        "git_commit": git_commit,
        "command": "PYTHONPATH=. /home/aababc/stereo_cor2_clean/.venv/bin/python experiments/ret_tracking/run_d1e_real_data_evaluation.py",
        "v_grid_kms": [0.0, 2000.0, 10.0],
        "win_hours_primary": 6.0,
        "datasets": [d["dataset_id"] for d in DATASETS],
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("\nRET-D1-E REAL-DATA EVALUATION COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    run_all()
