#!/usr/bin/env python3
"""RET-D2-G: 15-Case Synthetic Validation (G-S01..G-S15) & Parameter Sweeps."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPO_ROOT = Path("/home/aababc/stereo_cor2_ret")
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.ret_tracking.d2_continuous_localization import circular_pa_diff_deg
from experiments.ret_tracking.d2g_adaptive_gaussian_engine import (
    evaluate_axis_aligned_gaussian,
    fit_joint_two_gaussians,
    fit_single_adaptive_gaussian,
)
from experiments.ret_tracking.d2g_gaussian_loss_metrics import (
    build_common_domain_mask,
    compute_loss_a_independent,
    compute_reconstruction_losses,
)

OUT_DIR = REPO_ROOT / "experiments/ret_tracking/results/ret_d2g_gaussian_fitting"
SYN_DIR = OUT_DIR / "synthetic_validation"
SEN_DIR = OUT_DIR / "sensitivity"


def _grid():
    r_px = np.linspace(22.0, 122.5, 101, dtype=np.float32)
    pa_g = np.arange(360, dtype=np.float64)[:, None]
    r_g = r_px[None, :].astype(np.float64)
    return r_px, pa_g, r_g


def build_15_cases() -> List[Dict[str, Any]]:
    r_px, pa_g, r_g = _grid()
    cases = []

    def val_ones():
        return np.ones((360, 101), dtype=bool)

    # G-S01: Single Gaussian
    obs = evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 110.0, 55.0, 16.0, 5.0)
    cases.append({"id": "G-S01_single_gaussian", "obs": obs, "val": val_ones(), "pa": [108.0, 112.0], "r": [55.0, 55.0], "expect": "single"})

    # G-S02: One broad structure with two shallow peaks (20 deg apart)
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 5.8, 97.0, 40.0, 12.0, 4.5)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 6.4, 117.0, 40.0, 12.0, 4.5)
    )
    cases.append({"id": "G-S02_broad_two_shallow", "obs": obs, "val": val_ones(), "pa": [97.0, 117.0], "r": [40.0, 40.0], "expect": "consolidate"})

    # G-S03: One broad structure with three peaks
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 5.5, 90.0, 45.0, 10.0, 4.5)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 5.0, 108.0, 45.0, 10.0, 4.5)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 6.0, 126.0, 45.0, 10.0, 4.5)
    )
    cases.append({"id": "G-S03_broad_three_peaks", "obs": obs, "val": val_ones(), "pa": [90.0, 126.0], "r": [45.0, 45.0], "expect": "consolidate"})

    # G-S04: Two strongly overlapping Gaussian modes
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 6.0, 100.0, 55.0, 12.0, 5.0)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 5.5, 115.0, 55.0, 12.0, 5.0)
    )
    cases.append({"id": "G-S04_strong_overlap", "obs": obs, "val": val_ones(), "pa": [100.0, 115.0], "r": [55.0, 55.0], "expect": "consolidate"})

    # G-S05: Two weakly overlapping Gaussian modes
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 6.0, 90.0, 55.0, 8.0, 5.0)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 6.0, 122.0, 55.0, 8.0, 5.0)
    )
    cases.append({"id": "G-S05_weak_overlap", "obs": obs, "val": val_ones(), "pa": [90.0, 122.0], "r": [55.0, 55.0], "expect": "separate"})

    # G-S06: Two independent angular structures with deep valley
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 80.0, 60.0, 6.0, 4.5)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 130.0, 60.0, 6.0, 4.5)
    )
    cases.append({"id": "G-S06_deep_valley", "obs": obs, "val": val_ones(), "pa": [80.0, 130.0], "r": [60.0, 60.0], "expect": "separate"})

    # G-S07: Two independent radial structures at same PA
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 105.0, 42.0, 12.0, 4.0)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 6.5, 105.0, 72.0, 12.0, 4.0)
    )
    cases.append({"id": "G-S07_radial_sep_same_pa", "obs": obs, "val": val_ones(), "pa": [105.0, 105.0], "r": [42.0, 72.0], "expect": "separate"})

    # G-S08: Strong peak adjacent to weak peak
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 10.0, 95.0, 55.0, 8.0, 4.5)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 3.0, 125.0, 55.0, 8.0, 4.5)
    )
    cases.append({"id": "G-S08_strong_weak_adj", "obs": obs, "val": val_ones(), "pa": [95.0, 125.0], "r": [55.0, 55.0], "expect": "separate"})

    # G-S09: Non-Gaussian curved CME front with multiple angular peaks
    dpa = circular_pa_diff_deg(pa_g, 107.0)
    r_arc = 60.0 - 0.008 * (dpa ** 2)
    ang_mod = 6.0 * np.exp(-0.5 * (dpa / 22.0) ** 2) * (0.82 + 0.18 * np.cos(2.0 * np.pi * dpa / 20.0))
    obs = ang_mod * np.exp(-0.5 * ((r_g - r_arc) / 4.0) ** 2)
    cases.append({"id": "G-S09_curved_arc_front", "obs": obs, "val": val_ones(), "pa": [97.0, 117.0], "r": [59.0, 59.0], "expect": "consolidate"})

    # G-S10: Outer front and slower trailing structure
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 105.0, 62.0, 18.0, 4.5)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 5.5, 108.0, 43.0, 15.0, 4.0)
    )
    cases.append({"id": "G-S10_outer_and_trailing", "obs": obs, "val": val_ones(), "pa": [105.0, 108.0], "r": [62.0, 43.0], "expect": "separate"})

    # G-S11: Weak bridge between independent structures
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 80.0, 60.0, 6.0, 4.5)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 130.0, 60.0, 6.0, 4.5)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 1.5, 105.0, 60.0, 20.0, 4.5)
    )
    cases.append({"id": "G-S11_weak_bridge", "obs": obs, "val": val_ones(), "pa": [80.0, 130.0], "r": [60.0, 60.0], "expect": "separate"})

    # G-S12: Broad CME crossing 0/360 PA boundary
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 6.0, 350.0, 55.0, 12.0, 4.5)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 6.2, 10.0, 55.0, 12.0, 4.5)
    )
    cases.append({"id": "G-S12_pa_wraparound", "obs": obs, "val": val_ones(), "pa": [350.0, 10.0], "r": [55.0, 55.0], "expect": "consolidate"})

    # G-S13: Noise-induced secondary peak
    rng = np.random.default_rng(123)
    obs = evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 105.0, 55.0, 14.0, 4.5) + np.maximum(0.0, rng.normal(0.0, 0.35, size=(360, 101)))
    cases.append({"id": "G-S13_noise_secondary", "obs": obs, "val": val_ones(), "pa": [105.0, 118.0], "r": [55.0, 55.0], "expect": "consolidate"})

    # G-S14: Isolated distant weak evidence
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 8.0, 80.0, 55.0, 8.0, 4.5)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 2.5, 150.0, 65.0, 6.0, 4.0)
    )
    cases.append({"id": "G-S14_distant_weak", "obs": obs, "val": val_ones(), "pa": [80.0, 150.0], "r": [55.0, 65.0], "expect": "separate"})

    # G-S15: Invalid/missing observations between peaks
    obs = (
        evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 92.0, 55.0, 8.0, 4.5)
        + evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 118.0, 55.0, 8.0, 4.5)
    )
    val = val_ones()
    val[100:111, :] = False
    cases.append({"id": "G-S15_invalid_between", "obs": obs, "val": val, "pa": [92.0, 118.0], "r": [55.0, 55.0], "expect": "separate"})

    return cases


def run_synthetic_cases():
    SYN_DIR.mkdir(parents=True, exist_ok=True)
    r_px, _, _ = _grid()
    cases = build_15_cases()
    rows = []

    for c in cases:
        obs, val = c["obs"].astype(np.float32), c["val"]
        pa_a, pa_b = c["pa"]
        r_a, r_b = c["r"]
        omega = build_common_domain_mask([pa_a, pa_b], [r_a, r_b], r_px, val)

        # C0 fixed-center individual fits
        fit_a = fit_single_adaptive_gaussian(obs, omega, r_px, pa_a, r_a, center_mode="C0", cov_type="axis")
        fit_b = fit_single_adaptive_gaussian(obs, omega, r_px, pa_b, r_b, center_mode="C0", cov_type="axis")

        # Combined adaptive Gaussian (multi-start at midpoint & peaks)
        mid_pa = (pa_a + 0.5 * float(circular_pa_diff_deg(pa_b, pa_a))) % 360.0
        mid_r = 0.5 * (r_a + r_b)
        fit_ab = fit_single_adaptive_gaussian(
            obs, omega, r_px, mid_pa, mid_r, center_mode="C2", cov_type="axis",
            extra_inits=[(pa_a, r_a), (pa_b, r_b)],
        )

        # Full-covariance combined check
        fit_ab_full = fit_single_adaptive_gaussian(
            obs, omega, r_px, mid_pa, mid_r, center_mode="C2", cov_type="full",
            extra_inits=[(pa_a, r_a), (pa_b, r_b)],
        )

        la = compute_loss_a_independent(obs, [fit_a["grid"], fit_b["grid"]], fit_ab["grid"], omega)
        l_full = compute_reconstruction_losses(obs, fit_ab_full["grid"], omega)

        # Additive & Max-envelope joint fits
        j_add = fit_joint_two_gaussians(obs, omega, r_px, pa_a, r_a, pa_b, r_b, combine_mode="add", center_mode="C1")
        j_max = fit_joint_two_gaussians(obs, omega, r_px, pa_a, r_a, pa_b, r_b, combine_mode="max", center_mode="C1")
        l_add_j = compute_reconstruction_losses(obs, j_add["grid"], omega)
        l_max_j = compute_reconstruction_losses(obs, j_max["grid"], omega)

        rows.append({
            "case_id": c["id"],
            "expect": c["expect"],
            "l_ind": round(la["l_ind"], 2),
            "l_min": round(la["l_min"], 2),
            "l_merged": round(la["l_merged"], 2),
            "delta_l_ind": round(la["delta_l_ind"], 2),
            "l_merged_norm": round(la["l_merged_norm"], 4),
            "l_merged_under": round(la["l_merged_under"], 2),
            "l_merged_over": round(la["l_merged_over"], 2),
            "l_full_cov_norm": round(l_full["l_norm"], 4),
            "l_add_joint": round(l_add_j["l_total"], 2),
            "l_max_joint": round(l_max_j["l_total"], 2),
            "merged_sig_pa": round(fit_ab["sigma_pa"], 2),
            "merged_sig_r": round(fit_ab["sigma_r"], 2),
        })

    df = pd.DataFrame(rows)
    df.to_csv(SYN_DIR / "d2g_synthetic_15_cases.csv", index=False)
    print("Saved 15-case synthetic validation:", SYN_DIR / "d2g_synthetic_15_cases.csv")
    print(df[["case_id", "expect", "delta_l_ind", "l_merged_norm", "l_merged_over", "l_add_joint", "l_max_joint"]].to_string(index=False))


def run_sensitivity_sweeps():
    SEN_DIR.mkdir(parents=True, exist_ok=True)
    r_px, pa_g, r_g = _grid()
    val = np.ones((360, 101), dtype=bool)

    # Sweep 1: PA Separation vs Angular Width (sigma_pa)
    seps_pa = [10.0, 16.0, 22.0, 30.0, 42.0, 56.0]
    widths_pa = [6.0, 10.0, 15.0, 20.0]
    s1_rows = []
    for sp in seps_pa:
        for wp in widths_pa:
            pa_a, pa_b = 110.0 - 0.5 * sp, 110.0 + 0.5 * sp
            obs = (
                evaluate_axis_aligned_gaussian(pa_g, r_g, 6.0, pa_a, 55.0, wp, 4.5)
                + evaluate_axis_aligned_gaussian(pa_g, r_g, 6.0, pa_b, 55.0, wp, 4.5)
            ).astype(np.float32)
            omega = build_common_domain_mask([pa_a, pa_b], [55.0, 55.0], r_px, val)
            fa = fit_single_adaptive_gaussian(obs, omega, r_px, pa_a, 55.0, center_mode="C0")
            fb = fit_single_adaptive_gaussian(obs, omega, r_px, pa_b, 55.0, center_mode="C0")
            fab = fit_single_adaptive_gaussian(obs, omega, r_px, 110.0, 55.0, center_mode="C2", extra_inits=[(pa_a, 55.0), (pa_b, 55.0)])
            la = compute_loss_a_independent(obs, [fa["grid"], fb["grid"]], fab["grid"], omega)
            s1_rows.append({
                "sep_deg": sp, "sigma_pa_deg": wp, "sep_over_sigma": round(sp / wp, 2),
                "delta_l_ind": round(la["delta_l_ind"], 2), "l_merged_norm": round(la["l_merged_norm"], 4),
                "l_over_frac": round(la["l_merged_over"] / max(la["l_merged"], 1e-9), 3),
            })
    df1 = pd.DataFrame(s1_rows)
    df1.to_csv(SEN_DIR / "sweep_pa_sep_vs_width.csv", index=False)

    # Sweep 2: Radial Separation vs Amplitude Ratio
    seps_r = [6.0, 12.0, 18.0, 26.0, 36.0]
    ratios = [0.3, 0.6, 1.0]
    s2_rows = []
    for sr in seps_r:
        for rat in ratios:
            r_a, r_b = 45.0, 45.0 + sr
            obs = (
                evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0, 105.0, r_a, 12.0, 4.0)
                + evaluate_axis_aligned_gaussian(pa_g, r_g, 7.0 * rat, 105.0, r_b, 12.0, 4.0)
            ).astype(np.float32)
            omega = build_common_domain_mask([105.0, 105.0], [r_a, r_b], r_px, val)
            fa = fit_single_adaptive_gaussian(obs, omega, r_px, 105.0, r_a, center_mode="C0")
            fb = fit_single_adaptive_gaussian(obs, omega, r_px, 105.0, r_b, center_mode="C0")
            fab = fit_single_adaptive_gaussian(obs, omega, r_px, 105.0, 0.5 * (r_a + r_b), center_mode="C2", extra_inits=[(105.0, r_a), (105.0, r_b)])
            la = compute_loss_a_independent(obs, [fa["grid"], fb["grid"]], fab["grid"], omega)
            s2_rows.append({
                "sep_r_px": sr, "amp_ratio": rat, "delta_l_ind": round(la["delta_l_ind"], 2),
                "l_merged_norm": round(la["l_merged_norm"], 4),
            })
    df2 = pd.DataFrame(s2_rows)
    df2.to_csv(SEN_DIR / "sweep_r_sep_vs_amp_ratio.csv", index=False)

    # Sweep 3: Evaluation-region margin sensitivity on G-S02 and G-S06
    s3_rows = []
    for cid, pa_a, pa_b, wp in [("G-S02_shallow", 97.0, 117.0, 12.0), ("G-S06_deep", 80.0, 130.0, 6.0)]:
        obs = (
            evaluate_axis_aligned_gaussian(pa_g, r_g, 6.5, pa_a, 50.0, wp, 4.5)
            + evaluate_axis_aligned_gaussian(pa_g, r_g, 6.5, pa_b, 50.0, wp, 4.5)
        ).astype(np.float32)
        for m_pa, m_r in [(10.0, 8.0), (25.0, 16.0), (45.0, 28.0)]:
            omega = build_common_domain_mask([pa_a, pa_b], [50.0, 50.0], r_px, val, margin_pa_deg=m_pa, margin_r_px=m_r)
            fa = fit_single_adaptive_gaussian(obs, omega, r_px, pa_a, 50.0, center_mode="C0")
            fb = fit_single_adaptive_gaussian(obs, omega, r_px, pa_b, 50.0, center_mode="C0")
            fab = fit_single_adaptive_gaussian(obs, omega, r_px, 0.5 * (pa_a + pa_b), 50.0, center_mode="C2", extra_inits=[(pa_a, 50.0), (pa_b, 50.0)])
            la = compute_loss_a_independent(obs, [fa["grid"], fb["grid"]], fab["grid"], omega)
            s3_rows.append({
                "case": cid, "margin_pa": m_pa, "margin_r": m_r,
                "delta_l_ind": round(la["delta_l_ind"], 2), "l_merged_norm": round(la["l_merged_norm"], 4),
            })
    df3 = pd.DataFrame(s3_rows)
    df3.to_csv(SEN_DIR / "sweep_domain_margin_sensitivity.csv", index=False)

    # Plot sensitivity heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    for ax, val_col, title in [
        (axes[0], "delta_l_ind", "Loss A Gain (L_ind - L_merged)"),
        (axes[1], "l_merged_norm", "Normalized Merged Loss (L_norm)"),
        (axes[2], "l_over_frac", "Overestimation Fraction (L_over / L_total)"),
    ]:
        piv = df1.pivot(index="sigma_pa_deg", columns="sep_deg", values=val_col)
        im = ax.imshow(piv.values, origin="lower", aspect="auto", cmap="viridis")
        ax.set_xticks(range(len(piv.columns))); ax.set_xticklabels([str(c) for c in piv.columns])
        ax.set_yticks(range(len(piv.index))); ax.set_yticklabels([str(i) for i in piv.index])
        ax.set_xlabel("PA Separation (deg)"); ax.set_ylabel("Gaussian sigma_PA (deg)")
        ax.set_title(title, fontweight="bold")
        for yi in range(piv.shape[0]):
            for xi in range(piv.shape[1]):
                ax.text(xi, yi, f"{piv.values[yi, xi]:.2f}", ha="center", va="center", fontsize=8, color="white")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(SEN_DIR / "heatmap_pa_sep_vs_width.png", dpi=130)
    plt.close(fig)
    print("Saved sensitivity sweeps to", SEN_DIR)


if __name__ == "__main__":
    run_synthetic_cases()
    run_sensitivity_sweeps()
