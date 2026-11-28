#!/usr/bin/env python3
"""RET-D2-G: Focused Real-Data Adaptive Gaussian Fitting & Consolidation Diagnostics."""

from __future__ import annotations

import json
import resource
import sys
import time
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
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d2_continuous_localization import circular_pa_diff_deg
from experiments.ret_tracking.d2g_adaptive_gaussian_engine import (
    extract_peaks_pre_and_post_suppression,
    fit_joint_two_gaussians,
    fit_single_adaptive_gaussian,
)
from experiments.ret_tracking.d2g_gaussian_loss_metrics import (
    build_common_domain_mask,
    compute_loss_a_independent,
    compute_reconstruction_losses,
    compute_residual_maps,
)
from experiments.ret_tracking.st2_cross_pa_engine import parse_utc_unix

ST0_VOL_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_st0_spatiotemporal_evidence/evidence_volumes"
OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_d2g_gaussian_fitting"
V_GRID_KMS = np.arange(0.0, 2001.0, 20.0)


def load_st0_volume(did: str) -> Dict[str, Any]:
    npz = np.load(ST0_VOL_DIR / f"{did}_polar_evidence_volume.npz")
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


def _compute_p_r_at_t(vdata, t_idx: int, tau_hr: float | None = 3.0):
    win, _ = get_trailing_window_indices(vdata["ts_unix_utc"], t_idx, win_hours=6.0)
    vols = compute_d1f_volumes_at_t(
        vdata["vol_ev"], vdata["vol_val"], vdata["r_px"], vdata["ts_unix_utc"],
        t_idx, win, V_GRID_KMS, vdata["rsun_px"], tau_hours=tau_hr
    )
    d_vol = vols["d_neff"]
    out_mask = V_GRID_KMS > 0.0
    q_out = np.where(np.isfinite(d_vol[:, :, out_mask]), np.maximum(0.0, d_vol[:, :, out_mask]), np.nan)
    p_r = np.nanmax(np.where(np.isfinite(q_out), q_out, -1.0), axis=2)
    valid_pa_r = np.any(np.isfinite(q_out), axis=2) & vols["current_val"].astype(bool)
    p_r = np.where(valid_pa_r, np.maximum(0.0, p_r), np.nan).astype(np.float32)
    return p_r, valid_pa_r, q_out, vols["current_val"]


def render_9panel_birth_diagnostic(
    label: str, rd_img, p_r, valid_mask, r_px, r_rs,
    pa_a, r_a, pa_b, r_b, fit_a, fit_b, fit_ab, j_add, j_max, omega, out_png: Path
):
    obs = np.nan_to_num(p_r, nan=0.0)
    vmax = max(float(np.nanpercentile(obs[omega], 99.5)) if np.any(omega) else 5.0, 4.0)
    ext = [50, 160, float(r_rs[0]), float(r_rs[-1])]

    res_ab = compute_residual_maps(obs, fit_ab["grid"], omega)["signed"]
    res_add = compute_residual_maps(obs, j_add["grid"], omega)["signed"]
    res_max = compute_residual_maps(obs, j_max["grid"], omega)["signed"]
    vlim = max(float(np.nanmax(np.abs(res_ab))), 2.0)

    fig, axes = plt.subplots(3, 3, figsize=(18, 13))
    axes[0, 0].imshow(rd_img, cmap="gray", origin="lower", extent=[0, 256, 0, 256])
    axes[0, 0].set_title("1. Original North-Up RD", fontweight="bold")

    axes[0, 1].imshow(obs[50:161].T, cmap="inferno", origin="lower", aspect="auto", extent=ext, vmin=0, vmax=vmax)
    axes[0, 1].set_title("2. Raw Positive PA-Radius Evidence", fontweight="bold")

    axes[0, 2].imshow(obs[50:161].T, cmap="inferno", origin="lower", aspect="auto", extent=ext, vmin=0, vmax=vmax)
    axes[0, 2].plot([pa_a, pa_b], [r_a / 8.5, r_b / 8.5], "c*", ms=12, mec="black")
    axes[0, 2].contour(np.arange(50, 161), r_rs, omega[50:161].T.astype(float), levels=[0.5], colors="lime", linewidths=1.2)
    axes[0, 2].set_title("3. Peaks & Common Domain Omega", fontweight="bold")

    for ax, grid, title in [
        (axes[1, 0], fit_a["grid"], f"4. Indiv Fit A (PA={fit_a['mu_pa']:.1f}°, sig={fit_a['sigma_pa']:.1f}°)"),
        (axes[1, 1], fit_b["grid"], f"5. Indiv Fit B (PA={fit_b['mu_pa']:.1f}°, sig={fit_b['sigma_pa']:.1f}°)"),
        (axes[1, 2], fit_ab["grid"], f"6. Combined Fit AB (PA={fit_ab['mu_pa']:.1f}°, sig={fit_ab['sigma_pa']:.1f}°)"),
    ]:
        ax.imshow(grid[50:161].T, cmap="inferno", origin="lower", aspect="auto", extent=ext, vmin=0, vmax=vmax)
        ax.set_title(title, fontweight="bold")

    for ax, rmap, title in [
        (axes[2, 0], res_ab, "7. Combined Residual (P - G_AB)"),
        (axes[2, 1], res_add, "8. Joint Additive Residual (P - G_A - G_B)"),
        (axes[2, 2], res_max, "9. Joint Max-Env Residual (P - max(G_A, G_B))"),
    ]:
        im = ax.imshow(rmap[50:161].T, cmap="RdBu_r", origin="lower", aspect="auto", extent=ext, vmin=-vlim, vmax=vlim)
        ax.set_title(title, fontweight="bold")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"RET-D2-G 9-Panel Diagnostic — {label}", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def render_1d_profiles(label: str, obs, r_px, pa_a, r_a, pa_b, r_b, fit_a, fit_b, fit_ab, j_add, j_max, out_png: Path):
    pa_mid = int(round(fit_ab["mu_pa"])) % 360
    r_mid_idx = int(np.argmin(np.abs(r_px - fit_ab["mu_r"])))
    pa_sub = np.arange(55, 156)

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
    # 1. Angular profile at r_mid
    axes[0].plot(pa_sub, obs[pa_sub, r_mid_idx], "k-", lw=2.2, label="Observed")
    axes[0].plot(pa_sub, fit_a["grid"][pa_sub, r_mid_idx], "c--", lw=1.5, label="Indiv A")
    axes[0].plot(pa_sub, fit_b["grid"][pa_sub, r_mid_idx], "y--", lw=1.5, label="Indiv B")
    axes[0].plot(pa_sub, fit_ab["grid"][pa_sub, r_mid_idx], "r-", lw=2.0, label="Combined AB")
    axes[0].plot(pa_sub, j_add["grid"][pa_sub, r_mid_idx], "g:", lw=1.8, label="Joint Add")
    axes[0].set_title(f"1. Angular Profile (r={r_px[r_mid_idx]:.1f} px)", fontweight="bold")
    axes[0].set_xlabel("PA (deg)"); axes[0].legend(fontsize=8); axes[0].grid(True, alpha=0.3)

    # 2. Radial profile at Peak A
    axes[1].plot(r_px, obs[int(round(pa_a)), :], "k-", lw=2.2, label="Observed")
    axes[1].plot(r_px, fit_a["grid"][int(round(pa_a)), :], "c--", lw=1.5, label="Indiv A")
    axes[1].plot(r_px, fit_ab["grid"][int(round(pa_a)), :], "r-", lw=2.0, label="Combined AB")
    axes[1].set_title(f"2. Radial Profile at Peak A (PA={pa_a:.0f}°)", fontweight="bold")
    axes[1].set_xlabel("Radius (px)"); axes[1].legend(fontsize=8); axes[1].grid(True, alpha=0.3)

    # 3. Radial profile at Valley / Combined Center
    axes[2].plot(r_px, obs[pa_mid, :], "k-", lw=2.2, label="Observed")
    axes[2].plot(r_px, fit_ab["grid"][pa_mid, :], "r-", lw=2.0, label="Combined AB")
    axes[2].plot(r_px, j_max["grid"][pa_mid, :], "m:", lw=1.8, label="Joint Max-Env")
    axes[2].set_title(f"3. Radial Profile at Valley/Center (PA={pa_mid}°)", fontweight="bold")
    axes[2].set_xlabel("Radius (px)"); axes[2].legend(fontsize=8); axes[2].grid(True, alpha=0.3)

    fig.suptitle(f"RET-D2-G 1D Profiles — {label}", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def run_20101212_diagnostics(vdata, det):
    print("\n=== [D2-G] 2010-12-12 Diagnostics (05:00-14:00 UTC) ===")
    r_px, r_rs = vdata["r_px"], vdata["r_rs"]
    ts_rows, anim_cache = [], []

    # Evaluate sequence 05:00-14:00 UTC (t_idx = 31..49)
    for ti in range(31, 50):
        t0 = time.time()
        p_r, val_m, q_out, cur_val = _compute_p_r_at_t(vdata, ti, tau_hr=3.0)
        obs = np.nan_to_num(p_r, nan=0.0)
        pk_info = extract_peaks_pre_and_post_suppression(obs, r_px)
        # Select peaks in T40 sector (PA 75..135)
        t40_pks = [p for p in pk_info["post_peaks"] if 75.0 <= p["pa_deg"] <= 135.0]
        t40_pre = [p for p in pk_info["pre_peaks"] if 75.0 <= p["pa_deg"] <= 135.0]

        # Track outer front pair (highest r or close in r) if >= 2 peaks in sector
        outer_pks = sorted([p for p in t40_pks if p["r_px"] >= 35.0], key=lambda p: -p["r_px"])
        row = {
            "t_idx": ti, "pair_idx": int(det.frame_cache[ti]["pair_idx"]), "timestamp": vdata["ts_str"][ti],
            "n_pre_peaks_t40": len(t40_pre), "n_post_peaks_t40": len(t40_pks),
        }

        if len(outer_pks) >= 2:
            # Pair the two outer-front angular lobes (closest in r, or top-2 outer)
            p_a, p_b = outer_pks[0], outer_pks[1]
            if p_a["pa_deg"] > p_b["pa_deg"]:
                p_a, p_b = p_b, p_a
            omega = build_common_domain_mask([p_a["pa_deg"], p_b["pa_deg"]], [p_a["r_px"], p_b["r_px"]], r_px, val_m)
            fa = fit_single_adaptive_gaussian(obs, omega, r_px, p_a["pa_deg"], p_a["r_px"], center_mode="C0", cov_type="axis")
            fb = fit_single_adaptive_gaussian(obs, omega, r_px, p_b["pa_deg"], p_b["r_px"], center_mode="C0", cov_type="axis")
            mid_pa = (p_a["pa_deg"] + 0.5 * float(circular_pa_diff_deg(p_b["pa_deg"], p_a["pa_deg"]))) % 360.0
            mid_r = 0.5 * (p_a["r_px"] + p_b["r_px"])
            fab = fit_single_adaptive_gaussian(
                obs, omega, r_px, mid_pa, mid_r, center_mode="C2", cov_type="axis",
                extra_inits=[(p_a["pa_deg"], p_a["r_px"]), (p_b["pa_deg"], p_b["r_px"])],
            )
            fab_full = fit_single_adaptive_gaussian(
                obs, omega, r_px, mid_pa, mid_r, center_mode="C2", cov_type="full",
                extra_inits=[(p_a["pa_deg"], p_a["r_px"]), (p_b["pa_deg"], p_b["r_px"])],
            )
            la = compute_loss_a_independent(obs, [fa["grid"], fb["grid"]], fab["grid"], omega)
            l_full = compute_reconstruction_losses(obs, fab_full["grid"], omega)
            j_add = fit_joint_two_gaussians(obs, omega, r_px, p_a["pa_deg"], p_a["r_px"], p_b["pa_deg"], p_b["r_px"], combine_mode="add", center_mode="C1")
            j_max = fit_joint_two_gaussians(obs, omega, r_px, p_a["pa_deg"], p_a["r_px"], p_b["pa_deg"], p_b["r_px"], combine_mode="max", center_mode="C1")
            l_add = compute_reconstruction_losses(obs, j_add["grid"], omega)
            l_max = compute_reconstruction_losses(obs, j_max["grid"], omega)

            # Velocity consistency between Peak A and Peak B
            va_dist = np.nanmean(q_out[max(0, int(p_a["pa_deg"]) - 3):int(p_a["pa_deg"]) + 4, max(0, p_a["r_idx"] - 2):p_a["r_idx"] + 3, :], axis=(0, 1))
            vb_dist = np.nanmean(q_out[max(0, int(p_b["pa_deg"]) - 3):int(p_b["pa_deg"]) + 4, max(0, p_b["r_idx"] - 2):p_b["r_idx"] + 3, :], axis=(0, 1))
            va_n = np.maximum(va_dist, 0.0) / max(float(np.sum(np.maximum(va_dist, 0.0))), 1e-12)
            vb_n = np.maximum(vb_dist, 0.0) / max(float(np.sum(np.maximum(vb_dist, 0.0))), 1e-12)
            v_bhat = float(np.sum(np.sqrt(va_n * vb_n)))

            row.update({
                "pa_a": p_a["pa_deg"], "r_a": p_a["r_px"], "pa_b": p_b["pa_deg"], "r_b": p_b["r_px"],
                "l_ind": round(la["l_ind"], 2), "l_merged": round(la["l_merged"], 2),
                "delta_l_ind": round(la["delta_l_ind"], 2), "l_merged_norm": round(la["l_merged_norm"], 4),
                "l_merged_under": round(la["l_merged_under"], 2), "l_merged_over": round(la["l_merged_over"], 2),
                "l_full_cov_norm": round(l_full["l_norm"], 4), "tilt_deg": round(fab_full["tilt_deg"], 1),
                "l_add_joint": round(l_add["l_total"], 2), "l_max_joint": round(l_max["l_total"], 2),
                "merged_mu_pa": round(fab["mu_pa"], 2), "merged_mu_r": round(fab["mu_r"], 2),
                "merged_sig_pa": round(fab["sigma_pa"], 2), "merged_sig_r": round(fab["sigma_r"], 2),
                "v_bhat_ab": round(v_bhat, 3),
                "fit_sec": round(time.time() - t0, 3),
            })

            if ti in (33, 35):  # Pair 34 (05:54) and Pair 36 (06:54)
                lbl = f"20101212_pair{row['pair_idx']}"
                render_9panel_birth_diagnostic(
                    lbl, det.frame_cache[ti]["rd"], p_r, val_m, r_px, r_rs,
                    p_a["pa_deg"], p_a["r_px"], p_b["pa_deg"], p_b["r_px"],
                    fa, fb, fab, j_add, j_max, omega,
                    OUT_DIR / "birth_frame_diagnostics" / f"{lbl}_9panel.png",
                )
                render_1d_profiles(
                    lbl, obs, r_px, p_a["pa_deg"], p_a["r_px"], p_b["pa_deg"], p_b["r_px"],
                    fa, fb, fab, j_add, j_max,
                    OUT_DIR / "gaussian_fits" / f"{lbl}_1d_profiles.png",
                )

            anim_cache.append((ti, det.frame_cache[ti], p_r, fa, fb, fab, omega, row))
        ts_rows.append(row)

    df_ts = pd.DataFrame(ts_rows)
    df_ts.to_csv(OUT_DIR / "tables/20101212_d2g_timeseries.csv", index=False)

    # 3-Peak Partition Analysis at Pair 36 (06:54 UTC, t_idx=35): T7(121,59), T8(89,58), T9(108,43)
    p_r36, val36, q36, _ = _compute_p_r_at_t(vdata, 35, tau_hr=3.0)
    obs36 = np.nan_to_num(p_r36, nan=0.0)
    pks36 = extract_peaks_pre_and_post_suppression(obs36, r_px)["post_peaks"]
    t40_36 = [p for p in pks36 if 75.0 <= p["pa_deg"] <= 135.0]
    if len(t40_36) >= 3:
        # Sort: T8 (~89), T7 (~121), T9 (~108, inner)
        p7 = max([p for p in t40_36 if p["r_px"] > 50], key=lambda p: p["pa_deg"])
        p8 = min([p for p in t40_36 if p["r_px"] > 50], key=lambda p: p["pa_deg"])
        p9 = min(t40_36, key=lambda p: p["r_px"])
        omega_glob = build_common_domain_mask(
            [p7["pa_deg"], p8["pa_deg"], p9["pa_deg"]],
            [p7["r_px"], p8["r_px"], p9["r_px"]], r_px, val36, margin_pa_deg=25.0, margin_r_px=16.0
        )
        f7 = fit_single_adaptive_gaussian(obs36, omega_glob, r_px, p7["pa_deg"], p7["r_px"], center_mode="C0")
        f8 = fit_single_adaptive_gaussian(obs36, omega_glob, r_px, p8["pa_deg"], p8["r_px"], center_mode="C0")
        f9 = fit_single_adaptive_gaussian(obs36, omega_glob, r_px, p9["pa_deg"], p9["r_px"], center_mode="C0")
        f78 = fit_single_adaptive_gaussian(obs36, omega_glob, r_px, 0.5 * (p7["pa_deg"] + p8["pa_deg"]), 0.5 * (p7["r_px"] + p8["r_px"]), center_mode="C2", extra_inits=[(p7["pa_deg"], p7["r_px"]), (p8["pa_deg"], p8["r_px"])])
        f79 = fit_single_adaptive_gaussian(obs36, omega_glob, r_px, 0.5 * (p7["pa_deg"] + p9["pa_deg"]), 0.5 * (p7["r_px"] + p9["r_px"]), center_mode="C2", extra_inits=[(p7["pa_deg"], p7["r_px"]), (p9["pa_deg"], p9["r_px"])])
        f89 = fit_single_adaptive_gaussian(obs36, omega_glob, r_px, 0.5 * (p8["pa_deg"] + p9["pa_deg"]), 0.5 * (p8["r_px"] + p9["r_px"]), center_mode="C2", extra_inits=[(p8["pa_deg"], p8["r_px"]), (p9["pa_deg"], p9["r_px"])])
        f789 = fit_single_adaptive_gaussian(obs36, omega_glob, r_px, p9["pa_deg"], 0.5 * (p7["r_px"] + p9["r_px"]), center_mode="C2", extra_inits=[(p7["pa_deg"], p7["r_px"]), (p8["pa_deg"], p8["r_px"])])

        partitions = [
            ("A: T7 | T8 | T9", [f7, f8, f9]),
            ("B: (T7, T8) | T9", [f78, f9]),
            ("C: (T7, T9) | T8", [f79, f8]),
            ("D: T7 | (T8, T9)", [f7, f89]),
            ("E: (T7, T8, T9)", [f789]),
        ]
        part_rows = []
        for pname, mods in partitions:
            add_grid = np.sum([m["grid"] for m in mods], axis=0)
            max_grid = np.max([m["grid"] for m in mods], axis=0)
            l_add = compute_reconstruction_losses(obs36, add_grid, omega_glob)
            l_max = compute_reconstruction_losses(obs36, max_grid, omega_glob)
            grp_losses = [compute_reconstruction_losses(obs36, m["grid"], omega_glob)["l_total"] for m in mods]
            part_rows.append({
                "partition": pname, "n_groups": len(mods),
                "mean_group_loss": round(float(np.mean(grp_losses)), 2),
                "add_l_total": round(l_add["l_total"], 2), "add_l_norm": round(l_add["l_norm"], 4),
                "max_l_total": round(l_max["l_total"], 2), "max_l_under": round(l_max["l_under"], 2),
                "max_l_over": round(l_max["l_over"], 2), "max_l_norm": round(l_max["l_norm"], 4),
            })
        pd.DataFrame(part_rows).to_csv(OUT_DIR / "tables/20101212_pair36_3peak_partitions.csv", index=False)

    # Synchronized 6-Panel Animation for 2010-12-12
    if anim_cache:
        frames_pil = []
        for ti, fc, p_r, fa, fb, fab, omega, row in anim_cache:
            obs = np.nan_to_num(p_r, nan=0.0)
            vmax = max(float(np.nanpercentile(obs[omega], 99.5)), 4.0)
            ext = [50, 160, float(r_rs[0]), float(r_rs[-1])]
            fig, axes = plt.subplots(2, 3, figsize=(19, 10.5))

            axes[0, 0].imshow(fc["rd"], cmap="gray", origin="lower", extent=[0, 256, 0, 256])
            axes[0, 0].set_title(f"1. Original RD (Pair {row['pair_idx']})", fontweight="bold")

            axes[0, 1].imshow(obs[50:161].T, cmap="inferno", origin="lower", aspect="auto", extent=ext, vmin=0, vmax=vmax)
            axes[0, 1].set_title("2. Raw PA-Radius Evidence", fontweight="bold")

            indiv_max = np.maximum(fa["grid"], fb["grid"])
            axes[0, 2].imshow(indiv_max[50:161].T, cmap="inferno", origin="lower", aspect="auto", extent=ext, vmin=0, vmax=vmax)
            axes[0, 2].set_title(f"3. Individual Fits max(A, B) | L_ind={row['l_ind']:.0f}", fontweight="bold")

            axes[1, 0].imshow(fab["grid"][50:161].T, cmap="inferno", origin="lower", aspect="auto", extent=ext, vmin=0, vmax=vmax)
            axes[1, 0].set_title(f"4. Combined Fit G_AB | L_merged={row['l_merged']:.0f}", fontweight="bold")

            res_ab = compute_residual_maps(obs, fab["grid"], omega)["signed"]
            axes[1, 1].imshow(res_ab[50:161].T, cmap="RdBu_r", origin="lower", aspect="auto", extent=ext, vmin=-4.0, vmax=4.0)
            axes[1, 1].set_title(f"5. Combined Residual (L_norm={row['l_merged_norm']:.3f})", fontweight="bold")

            sub_df = df_ts[df_ts["t_idx"] <= ti].dropna(subset=["delta_l_ind"])
            axes[1, 2].plot(sub_df["pair_idx"], sub_df["delta_l_ind"], "b-o", label="Delta L_ind")
            axes[1, 2].axhline(0, color="k", ls="--", lw=0.8)
            axes[1, 2].set_xlim(33, 45); axes[1, 2].set_title("6. Consolidation Gain Over Time", fontweight="bold")
            axes[1, 2].grid(True, alpha=0.3); axes[1, 2].legend(fontsize=8)

            fig.suptitle(f"RET-D2-G Adaptive Gaussian Diagnostic — 2010-12-12 | {row['timestamp']}", fontsize=13, fontweight="bold")
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            fig.canvas.draw()
            w_px, h_px = fig.canvas.get_width_height()
            frames_pil.append(Image.frombuffer("RGBA", (w_px, h_px), fig.canvas.buffer_rgba(), "raw", "RGBA", 0, 1).convert("RGB"))
            plt.close(fig)
        frames_pil[0].save(OUT_DIR / "animations/20101212_d2g_fitting_6panel.gif", save_all=True, append_images=frames_pil[1:], duration=400, loop=0)


def run_2024_controls():
    rows = []
    # 2024-05-03 Broad CME (Pair 17, t_idx=16) & 2024-05-10 NE CME Negative Control (Pair 134, t_idx=133)
    for did, t_idx, pa_lo, pa_hi, label in [
        ("20240503", 16, 200.0, 275.0, "20240503_broad_pair17"),
        ("20240510", 133, 10.0, 80.0, "20240510_necme_neg_ctrl_pair134"),
    ]:
        vdata = load_st0_volume(did)
        p_r, val_m, q_out, _ = _compute_p_r_at_t(vdata, t_idx, tau_hr=3.0)
        obs = np.nan_to_num(p_r, nan=0.0)
        pks = [p for p in extract_peaks_pre_and_post_suppression(obs, vdata["r_px"])["post_peaks"] if pa_lo <= p["pa_deg"] <= pa_hi]
        if len(pks) >= 2:
            p_a, p_b = pks[0], pks[1]
            omega = build_common_domain_mask([p_a["pa_deg"], p_b["pa_deg"]], [p_a["r_px"], p_b["r_px"]], vdata["r_px"], val_m)
            fa = fit_single_adaptive_gaussian(obs, omega, vdata["r_px"], p_a["pa_deg"], p_a["r_px"], center_mode="C0")
            fb = fit_single_adaptive_gaussian(obs, omega, vdata["r_px"], p_b["pa_deg"], p_b["r_px"], center_mode="C0")
            mid_pa = (p_a["pa_deg"] + 0.5 * float(circular_pa_diff_deg(p_b["pa_deg"], p_a["pa_deg"]))) % 360.0
            fab = fit_single_adaptive_gaussian(obs, omega, vdata["r_px"], mid_pa, 0.5 * (p_a["r_px"] + p_b["r_px"]), center_mode="C2", extra_inits=[(p_a["pa_deg"], p_a["r_px"]), (p_b["pa_deg"], p_b["r_px"])])
            la = compute_loss_a_independent(obs, [fa["grid"], fb["grid"]], fab["grid"], omega)
            rows.append({
                "case": label, "pa_a": p_a["pa_deg"], "r_a": p_a["r_px"], "pa_b": p_b["pa_deg"], "r_b": p_b["r_px"],
                "l_ind": round(la["l_ind"], 2), "l_merged": round(la["l_merged"], 2),
                "delta_l_ind": round(la["delta_l_ind"], 2), "l_merged_norm": round(la["l_merged_norm"], 4),
                "l_merged_over": round(la["l_merged_over"], 2),
            })
    pd.DataFrame(rows).to_csv(OUT_DIR / "tables/2024_d2g_controls.csv", index=False)


def main():
    for sub in ["birth_frame_diagnostics", "gaussian_fits", "residual_maps", "velocity_diagnostics", "animations", "tables", "runtime"]:
        (OUT_DIR / sub).mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    det10 = load_live_tracking_input(REPO_ROOT / "runs/integrated_general_63_detection")
    v10 = load_st0_volume("20101212")
    run_20101212_diagnostics(v10, det10)
    run_2024_controls()
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    pd.DataFrame([{"total_sec": round(time.time() - t0, 2), "peak_memory_mb": round(peak_mb, 2)}]).to_csv(OUT_DIR / "runtime/d2g_runtime.csv", index=False)
    print("RET-D2-G REAL-DATA DIAGNOSTIC COMPLETED!")


if __name__ == "__main__":
    main()
