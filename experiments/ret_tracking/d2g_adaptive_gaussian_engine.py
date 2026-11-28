#!/usr/bin/env python3
"""RET-D2-G: Adaptive Gaussian Fitting & Consolidation Engine.

Supports:
- Axis-aligned and full-covariance (Cholesky positive-definite) 2D Gaussians on circular (PA, r).
- Center constraint modes: C0 (fixed at peak), C1 (local neighborhood), C2 (unrestricted), Combined.
- Jointly optimized Additive (G_A + G_B) and Maximum-Envelope (max(G_A, G_B)) multi-Gaussian fits.
- Pre-suppression and post-suppression peak initialization records.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter
from scipy.optimize import least_squares

from experiments.ret_tracking.d2_continuous_localization import circular_pa_diff_deg


def evaluate_axis_aligned_gaussian(
    pa_vals: np.ndarray,
    r_vals: np.ndarray,
    amp: float,
    mu_pa: float,
    mu_r: float,
    sig_pa: float,
    sig_r: float,
) -> np.ndarray:
    dpa = circular_pa_diff_deg(pa_vals, mu_pa)
    dr = r_vals - mu_r
    return amp * np.exp(-0.5 * ((dpa / sig_pa) ** 2 + (dr / sig_r) ** 2))


def evaluate_full_cov_gaussian(
    pa_vals: np.ndarray,
    r_vals: np.ndarray,
    amp: float,
    mu_pa: float,
    mu_r: float,
    l11: float,
    l21: float,
    l22: float,
) -> np.ndarray:
    """Evaluates 2D Gaussian with Sigma = L @ L^T (guaranteed positive definite for l11, l22 > 0)."""
    dpa = circular_pa_diff_deg(pa_vals, mu_pa)
    dr = r_vals - mu_r
    # Solve L * u = [dpa, dr]^T -> u1 = dpa / l11, u2 = (dr - l21 * u1) / l22
    u1 = dpa / l11
    u2 = (dr - l21 * u1) / l22
    return amp * np.exp(-0.5 * (u1 * u1 + u2 * u2))


def cholesky_to_cov_stats(l11: float, l21: float, l22: float) -> Dict[str, float]:
    """Converts Cholesky factor L to Sigma = L @ L^T widths and tilt angle."""
    s_pa2 = l11 * l11
    s_r2 = l21 * l21 + l22 * l22
    cov = l11 * l21
    theta = 0.5 * np.arctan2(2.0 * cov, s_pa2 - s_r2)
    return {
        "sigma_pa": float(np.sqrt(s_pa2)),
        "sigma_r": float(np.sqrt(s_r2)),
        "corr": float(cov / max(np.sqrt(s_pa2 * s_r2), 1e-12)),
        "tilt_deg": float(np.degrees(theta)),
    }


def extract_peaks_pre_and_post_suppression(
    p_r_pos: np.ndarray,
    r_bins_px: np.ndarray,
    min_peak_score: float = 1.5,
    smooth_pa_sigma: float = 4.0,
    smooth_r_sigma: float = 1.8,
    min_pa_sep_deg: float = 20.0,
    min_r_sep_px: float = 15.0,
) -> Dict[str, Any]:
    """Extracts both pre-suppression local maxima and post-suppression modes."""
    p_r = np.nan_to_num(p_r_pos, nan=0.0).astype(np.float64)
    n_pa, n_r = p_r.shape
    pad = int(np.ceil(3.0 * smooth_pa_sigma))
    p_pad = np.concatenate([p_r[-pad:], p_r, p_r[:pad]], axis=0)
    p_sm = gaussian_filter(p_pad, sigma=(smooth_pa_sigma, smooth_r_sigma), mode="nearest")[pad:pad + n_pa]

    p_sm2 = np.concatenate([p_sm[-3:], p_sm, p_sm[:3]], axis=0)
    loc_max = (p_sm2 == maximum_filter(p_sm2, size=(7, 5)))[3:3 + n_pa]
    coords = np.argwhere(loc_max & (p_sm >= min_peak_score))
    if len(coords) == 0:
        return {"p_sm": p_sm, "pre_peaks": [], "post_peaks": []}

    order = np.argsort(-p_sm[coords[:, 0], coords[:, 1]])
    pre_peaks = [
        {"pa_idx": int(coords[i, 0]), "r_idx": int(coords[i, 1]),
         "pa_deg": float(coords[i, 0]), "r_px": float(r_bins_px[coords[i, 1]]),
         "sm_score": float(p_sm[coords[i, 0], coords[i, 1]]),
         "raw_score": float(p_r[coords[i, 0], coords[i, 1]])}
        for i in order
    ]
    post_peaks = []
    for pk in pre_peaks:
        if not any(
            abs(float(circular_pa_diff_deg(pk["pa_deg"], q["pa_deg"]))) < min_pa_sep_deg
            and abs(pk["r_px"] - q["r_px"]) < min_r_sep_px
            for q in post_peaks
        ):
            post_peaks.append(pk)
    return {"p_sm": p_sm, "pre_peaks": pre_peaks, "post_peaks": post_peaks}


def fit_single_adaptive_gaussian(
    observed: np.ndarray,
    omega_mask: np.ndarray,
    r_bins_px: np.ndarray,
    init_pa: float,
    init_r: float,
    center_mode: str = "C0",
    cov_type: str = "axis",
    c1_pa_radius: float = 6.0,
    c1_r_radius: float = 5.0,
    extra_inits: Optional[List[Tuple[float, float]]] = None,
) -> Dict[str, Any]:
    """Fits a single adaptive 2D Gaussian on valid pixels in omega_mask.

    center_mode:
      - 'C0': fixed center at (init_pa, init_r)
      - 'C1': locally adjustable within +-c1_pa_radius, +-c1_r_radius
      - 'C2': unrestricted center within omega_mask bounding box
    cov_type: 'axis' or 'full' (Cholesky positive-definite)
    """
    n_pa, n_r = observed.shape
    pa_idx, r_idx = np.where(omega_mask)
    pa_pts = pa_idx.astype(np.float64)
    r_pts = r_bins_px[r_idx].astype(np.float64)
    y_pts = observed[omega_mask].astype(np.float64)

    amp_max = max(float(np.max(y_pts)) * 2.0, 10.0)
    amp_init = max(float(np.interp(init_r, r_bins_px, observed[int(round(init_pa)) % 360])), 0.5)
    amp_init = min(amp_init, amp_max * 0.9)

    r_lo_dom, r_hi_dom = float(np.min(r_pts)), float(np.max(r_pts))
    pa_rel_pts = circular_pa_diff_deg(pa_pts, init_pa)
    dpa_lo, dpa_hi = float(np.min(pa_rel_pts)), float(np.max(pa_rel_pts))

    if center_mode == "C0":
        dpa_b = (0.0, 0.0)
        r_b = (init_r, init_r)
    elif center_mode == "C1":
        dpa_b = (max(dpa_lo, -c1_pa_radius), min(dpa_hi, c1_pa_radius))
        r_b = (max(r_lo_dom, init_r - c1_r_radius), min(r_hi_dom, init_r + c1_r_radius))
    elif center_mode == "C2":
        dpa_b = (dpa_lo, dpa_hi)
        r_b = (r_lo_dom, r_hi_dom)
    else:
        raise ValueError(f"Unknown center_mode: {center_mode}")

    sig_pa_bounds = (1.5, 120.0)
    sig_r_bounds = (1.0, 60.0)

    def run_opt(start_dpa: float, start_r: float):
        s_dpa = float(np.clip(start_dpa, dpa_b[0] + 1e-6, dpa_b[1] - 1e-6)) if dpa_b[1] > dpa_b[0] else dpa_b[0]
        s_r = float(np.clip(start_r, r_b[0] + 1e-6, r_b[1] - 1e-6)) if r_b[1] > r_b[0] else r_b[0]

        if cov_type == "axis":
            if center_mode == "C0":
                x0 = np.array([amp_init, 22.0, 14.0])
                lb = np.array([0.0, sig_pa_bounds[0], sig_r_bounds[0]])
                ub = np.array([amp_max, sig_pa_bounds[1], sig_r_bounds[1]])
                res = least_squares(
                    lambda p: evaluate_axis_aligned_gaussian(pa_pts, r_pts, p[0], init_pa, init_r, p[1], p[2]) - y_pts,
                    x0, bounds=(lb, ub), method="trf", max_nfev=300,
                )
                params = (res.x[0], init_pa, init_r, res.x[1], res.x[2], 0.0)
            else:
                x0 = np.array([amp_init, s_dpa, s_r, 22.0, 14.0])
                lb = np.array([0.0, dpa_b[0], r_b[0], sig_pa_bounds[0], sig_r_bounds[0]])
                ub = np.array([amp_max, dpa_b[1], r_b[1], sig_pa_bounds[1], sig_r_bounds[1]])
                res = least_squares(
                    lambda p: evaluate_axis_aligned_gaussian(pa_pts, r_pts, p[0], (init_pa + p[1]) % 360.0, p[2], p[3], p[4]) - y_pts,
                    x0, bounds=(lb, ub), method="trf", max_nfev=300,
                )
                params = (res.x[0], (init_pa + res.x[1]) % 360.0, res.x[2], res.x[3], res.x[4], 0.0)
            return res, params, lb, ub
        else:  # full covariance Cholesky
            l21_b = (-40.0, 40.0)
            if center_mode == "C0":
                x0 = np.array([amp_init, 22.0, 0.0, 14.0])
                lb = np.array([0.0, sig_pa_bounds[0], l21_b[0], sig_r_bounds[0]])
                ub = np.array([amp_max, sig_pa_bounds[1], l21_b[1], sig_r_bounds[1]])
                res = least_squares(
                    lambda p: evaluate_full_cov_gaussian(pa_pts, r_pts, p[0], init_pa, init_r, p[1], p[2], p[3]) - y_pts,
                    x0, bounds=(lb, ub), method="trf", max_nfev=350,
                )
                st = cholesky_to_cov_stats(res.x[1], res.x[2], res.x[3])
                params = (res.x[0], init_pa, init_r, st["sigma_pa"], st["sigma_r"], st["tilt_deg"], (res.x[1], res.x[2], res.x[3]))
            else:
                x0 = np.array([amp_init, s_dpa, s_r, 22.0, 0.0, 14.0])
                lb = np.array([0.0, dpa_b[0], r_b[0], sig_pa_bounds[0], l21_b[0], sig_r_bounds[0]])
                ub = np.array([amp_max, dpa_b[1], r_b[1], sig_pa_bounds[1], l21_b[1], sig_r_bounds[1]])
                res = least_squares(
                    lambda p: evaluate_full_cov_gaussian(pa_pts, r_pts, p[0], (init_pa + p[1]) % 360.0, p[2], p[3], p[4], p[5]) - y_pts,
                    x0, bounds=(lb, ub), method="trf", max_nfev=350,
                )
                st = cholesky_to_cov_stats(res.x[3], res.x[4], res.x[5])
                params = (res.x[0], (init_pa + res.x[1]) % 360.0, res.x[2], st["sigma_pa"], st["sigma_r"], st["tilt_deg"], (res.x[3], res.x[4], res.x[5]))
            return res, params, lb, ub

    starts = [(0.0, init_r)]
    if extra_inits and center_mode != "C0":
        for ep, er in extra_inits:
            starts.append((float(circular_pa_diff_deg(ep, init_pa)), er))

    best_res, best_params, best_lb, best_ub = None, None, None, None
    for sd, sr in starts:
        res, params, lb, ub = run_opt(sd, sr)
        if best_res is None or res.cost < best_res.cost:
            best_res, best_params, best_lb, best_ub = res, params, lb, ub

    # Render full (360, n_r) grid
    pa_g = np.arange(n_pa, dtype=np.float64)[:, None]
    r_g = r_bins_px[None, :].astype(np.float64)
    if cov_type == "axis":
        amp, m_pa, m_r, s_pa, s_r, tilt = best_params
        grid = evaluate_axis_aligned_gaussian(pa_g, r_g, amp, m_pa, m_r, s_pa, s_r)
    else:
        amp, m_pa, m_r, s_pa, s_r, tilt, chol = best_params
        grid = evaluate_full_cov_gaussian(pa_g, r_g, amp, m_pa, m_r, chol[0], chol[1], chol[2])

    at_bound = bool(np.any((np.abs(best_res.x - best_lb) < 1e-4) | (np.abs(best_res.x - best_ub) < 1e-4)))
    disp_pa = abs(float(circular_pa_diff_deg(m_pa, init_pa)))
    disp_r = abs(m_r - init_r)
    return {
        "grid": grid.astype(np.float32),
        "amp": float(amp),
        "mu_pa": float(m_pa),
        "mu_r": float(m_r),
        "sigma_pa": float(s_pa),
        "sigma_r": float(s_r),
        "tilt_deg": float(tilt),
        "center_disp_pa": disp_pa,
        "center_disp_r": disp_r,
        "success": bool(best_res.success),
        "at_bound": at_bound,
        "cost": float(best_res.cost),
    }


def fit_joint_two_gaussians(
    observed: np.ndarray,
    omega_mask: np.ndarray,
    r_bins_px: np.ndarray,
    pa_a: float,
    r_a: float,
    pa_b: float,
    r_b: float,
    combine_mode: str = "add",
    center_mode: str = "C1",
) -> Dict[str, Any]:
    """Jointly fits two axis-aligned Gaussians under Additive (G_A + G_B) or Max-Envelope (max(G_A, G_B))."""
    n_pa, n_r = observed.shape
    pa_idx, r_idx = np.where(omega_mask)
    pa_pts = pa_idx.astype(np.float64)
    r_pts = r_bins_px[r_idx].astype(np.float64)
    y_pts = observed[omega_mask].astype(np.float64)
    amp_max = max(float(np.max(y_pts)) * 2.0, 10.0)
    a0 = min(max(float(np.interp(r_a, r_bins_px, observed[int(round(pa_a)) % 360])), 0.5), amp_max * 0.9)
    b0 = min(max(float(np.interp(r_b, r_bins_px, observed[int(round(pa_b)) % 360])), 0.5), amp_max * 0.9)

    r_lo, r_hi = float(np.min(r_pts)), float(np.max(r_pts))
    if center_mode == "C0":
        da_b, ra_b = (-1e-5, 1e-5), (r_a - 1e-5, r_a + 1e-5)
        db_b, rb_b = (-1e-5, 1e-5), (r_b - 1e-5, r_b + 1e-5)
    elif center_mode == "C1":
        da_b, ra_b = (-6.0, 6.0), (max(r_lo, r_a - 5.0), min(r_hi, r_a + 5.0))
        db_b, rb_b = (-6.0, 6.0), (max(r_lo, r_b - 5.0), min(r_hi, r_b + 5.0))
    else:  # C2
        da_b, ra_b = (-180.0, 180.0), (r_lo, r_hi)
        db_b, rb_b = (-180.0, 180.0), (r_lo, r_hi)

    def eval_pts(p):
        ga = evaluate_axis_aligned_gaussian(pa_pts, r_pts, p[0], (pa_a + p[1]) % 360.0, p[2], p[3], p[4])
        gb = evaluate_axis_aligned_gaussian(pa_pts, r_pts, p[5], (pa_b + p[6]) % 360.0, p[7], p[8], p[9])
        return (ga + gb) if combine_mode == "add" else np.maximum(ga, gb)

    x0 = np.array([a0, 0.0, r_a, 15.0, 10.0, b0, 0.0, r_b, 15.0, 10.0])
    lb = np.array([0.0, da_b[0], ra_b[0], 1.5, 1.0, 0.0, db_b[0], rb_b[0], 1.5, 1.0])
    ub = np.array([amp_max, da_b[1], ra_b[1], 120.0, 60.0, amp_max, db_b[1], rb_b[1], 120.0, 60.0])
    x0 = np.clip(x0, lb + 1e-6, ub - 1e-6)

    res = least_squares(lambda p: eval_pts(p) - y_pts, x0, bounds=(lb, ub), method="trf", max_nfev=400)
    p = res.x
    pa_g = np.arange(n_pa, dtype=np.float64)[:, None]
    r_g = r_bins_px[None, :].astype(np.float64)
    ga_g = evaluate_axis_aligned_gaussian(pa_g, r_g, p[0], (pa_a + p[1]) % 360.0, p[2], p[3], p[4])
    gb_g = evaluate_axis_aligned_gaussian(pa_g, r_g, p[5], (pa_b + p[6]) % 360.0, p[7], p[8], p[9])
    grid = (ga_g + gb_g) if combine_mode == "add" else np.maximum(ga_g, gb_g)
    return {
        "grid": grid.astype(np.float32),
        "grid_a": ga_g.astype(np.float32),
        "grid_b": gb_g.astype(np.float32),
        "params_a": (float(p[0]), float((pa_a + p[1]) % 360.0), float(p[2]), float(p[3]), float(p[4])),
        "params_b": (float(p[5]), float((pa_b + p[6]) % 360.0), float(p[7]), float(p[8]), float(p[9])),
        "success": bool(res.success),
    }
