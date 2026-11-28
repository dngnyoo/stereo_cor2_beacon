#!/usr/bin/env python3
"""RET-D2-A: Continuous CME Localization & Candidate Representation.

Extracts CME-scale continuous evidence structures from a 3D score volume D_t(PA, r, v)
without hard binary pixel segmentation or ST1-ST3 ridge/surface merging.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter

from experiments.ret_tracking.d1e_best_static_engine import compute_d1e_projections


def circular_pa_diff_deg(a: np.ndarray | float, b: np.ndarray | float) -> np.ndarray | float:
    """Signed circular difference (a - b) wrapped to [-180, 180)."""
    return ((a - b + 180.0) % 360.0) - 180.0


def circular_pa_stats(pa_deg: np.ndarray, weights: np.ndarray) -> Tuple[float, float]:
    """Returns evidence-weighted circular CPA (deg in [0, 360)) and resultant length R in [0, 1]."""
    w = np.maximum(weights, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0:
        return np.nan, 0.0
    rad = np.radians(pa_deg)
    c = float(np.sum(w * np.cos(rad))) / w_sum
    s = float(np.sum(w * np.sin(rad))) / w_sum
    cpa = float(np.degrees(np.arctan2(s, c)) % 360.0)
    r_len = float(np.hypot(c, s))
    return cpa, r_len


def circular_pa_boundaries(
    pa_weights: np.ndarray,
    cpa_deg: float,
    q_low: float = 0.08,
    q_high: float = 0.92,
) -> Tuple[float, float, float]:
    """Computes continuous cumulative angular evidence boundaries [pa_start, pa_end] and width.

    Centers the 360-deg distribution at cpa_deg (unwrapping to [-180, +180) relative to cpa_deg),
    computes cumulative weights, and extracts quantiles [q_low, q_high].
    """
    w = np.maximum(pa_weights, 0.0)
    total = float(np.sum(w))
    if total <= 0.0 or not np.isfinite(cpa_deg):
        return np.nan, np.nan, 0.0

    rel_angles = np.arange(-180, 180, dtype=np.float64)
    pa_indices = np.round((cpa_deg + rel_angles) % 360.0).astype(np.int32) % 360
    w_rel = w[pa_indices]
    cdf = np.cumsum(w_rel) / total
    d_lo = float(np.interp(q_low, cdf, rel_angles))
    d_hi = float(np.interp(q_high, cdf, rel_angles))
    width = max(0.0, d_hi - d_lo)
    pa_start = float((cpa_deg + d_lo) % 360.0)
    pa_end = float((cpa_deg + d_hi) % 360.0)
    return pa_start, pa_end, width


@dataclass
class CMECandidate:
    """Continuous CME-level candidate representation at a single timestamp."""

    cand_id: int
    t_idx: int
    timestamp: str
    peak_pa: float
    peak_r_px: float
    peak_v_kms: float
    cpa_deg: float
    circular_r: float
    pa_start_deg: float
    pa_end_deg: float
    width_deg: float
    rep_r_px: float
    rep_v_kms: float
    v_weighted_kms: float
    peak_score: float
    integrated_score: float
    support_count: int
    n_eff: float
    cur_ev_at_peak: float
    pa_dist: np.ndarray          # (360,)
    r_dist: np.ndarray           # (n_r,)
    v_dist: np.ndarray           # (n_v,)
    resp_pa_r: np.ndarray        # (360, n_r) continuous weighted evidence


def compute_d2_projections(
    diff_vol: np.ndarray,
    n_count_vol: np.ndarray,
    current_val: np.ndarray,
    v_grid_kms: np.ndarray,
    r_bins_px: np.ndarray,
    n_eff_vol: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Computes D2-A projections preserving invalid masks and positive-evidence Q_t = max(D_t, 0)."""
    proj = compute_d1e_projections(diff_vol, n_count_vol, current_val, v_grid_kms, r_bins_px)
    q_vol = np.where(np.isfinite(diff_vol), np.maximum(0.0, diff_vol), np.nan)
    p_r_pos = proj["p_d_pos"]  # (360, n_r)
    valid_r = np.isfinite(p_r_pos) & current_val
    n_val_r = np.sum(valid_r, axis=1)
    sum_r = np.sum(np.where(valid_r, p_r_pos, 0.0), axis=1)
    a_int = np.where(n_val_r > 0, sum_r / np.maximum(n_val_r, 1), np.nan).astype(np.float32)

    proj["q_vol"] = q_vol.astype(np.float32)
    proj["a_max"] = np.where(np.any(valid_r, axis=1), np.nanmax(np.where(valid_r, p_r_pos, 0.0), axis=1), np.nan).astype(np.float32)
    proj["a_int"] = a_int
    if n_eff_vol is not None:
        out_mask = v_grid_kms > 0.0
        out_idx = np.where(out_mask)[0]
        # Match selected velocity from p_d_v
        v_sel_idx = np.argmin(np.abs(v_grid_kms[out_idx][None, None, :] - proj["p_d_v"][:, :, None]), axis=2)
        ne_out = n_eff_vol[:, :, out_mask]
        proj["p_d_neff"] = np.where(
            np.isfinite(proj["p_d"]),
            np.take_along_axis(ne_out, v_sel_idx[:, :, None], axis=2)[:, :, 0],
            0.0,
        ).astype(np.float32)
    return proj


def extract_cme_candidates_at_t(
    diff_vol: np.ndarray,
    n_count_vol: np.ndarray,
    current_ev: np.ndarray,
    current_val: np.ndarray,
    v_grid_kms: np.ndarray,
    r_bins_px: np.ndarray,
    t_idx: int,
    timestamp: str,
    n_eff_vol: Optional[np.ndarray] = None,
    min_peak_score: float = 1.5,
    smooth_pa_sigma: float = 4.0,
    smooth_r_sigma: float = 1.8,
    min_pa_sep_deg: float = 20.0,
    min_r_sep_px: float = 15.0,
) -> Tuple[List[CMECandidate], Dict[str, np.ndarray]]:
    """Extracts CME-scale continuous candidates from D_t(PA, r, v) via smoothed 2D mode-basins.

    1. Smooths P_r(PA, r) circularly in PA and linearly in r to merge intra-CME sub-peaks.
    2. Finds 2D local maxima above min_peak_score, suppressing redundant peaks within
       (min_pa_sep_deg, min_r_sep_px) so broad CMEs stay unified while separate-PA or
       separate-radius CMEs remain distinct.
    3. Assigns continuous Gaussian responsibilities R_k(PA, r) across all positive pixels.
    """
    proj = compute_d2_projections(diff_vol, n_count_vol, current_val, v_grid_kms, r_bins_px, n_eff_vol=n_eff_vol)
    p_r = np.nan_to_num(proj["p_d_pos"], nan=0.0).astype(np.float64)
    n_pa, n_r = p_r.shape

    # Circular PA smoothing via periodic padding
    pad_pa = int(np.ceil(3.0 * smooth_pa_sigma))
    p_pad = np.concatenate([p_r[-pad_pa:], p_r, p_r[:pad_pa]], axis=0)
    p_sm_pad = gaussian_filter(p_pad, sigma=(smooth_pa_sigma, smooth_r_sigma), mode="nearest")
    p_sm = p_sm_pad[pad_pa:pad_pa + n_pa]

    # 2D circular local maxima
    p_sm_pad2 = np.concatenate([p_sm[-3:], p_sm, p_sm[:3]], axis=0)
    loc_max = (p_sm_pad2 == maximum_filter(p_sm_pad2, size=(7, 5)))[3:3 + n_pa]
    cand_coords = np.argwhere(loc_max & (p_sm >= min_peak_score))

    # Sort descending by smoothed peak and merge nearby peaks belonging to one broad CME
    if len(cand_coords) == 0:
        return [], proj

    scores_at_coords = p_sm[cand_coords[:, 0], cand_coords[:, 1]]
    order = np.argsort(-scores_at_coords)
    selected_modes: List[Tuple[int, int]] = []
    for idx in order:
        pa_i, r_i = int(cand_coords[idx, 0]), int(cand_coords[idx, 1])
        r_val = float(r_bins_px[r_i])
        merged = False
        for m_pa, m_ri in selected_modes:
            dpa = abs(float(circular_pa_diff_deg(pa_i, m_pa)))
            dr = abs(r_val - float(r_bins_px[m_ri]))
            if dpa < min_pa_sep_deg and dr < min_r_sep_px:
                merged = True
                break
        if not merged:
            selected_modes.append((pa_i, r_i))

    # Compute continuous responsibilities R_k(PA, r)
    pa_grid = np.arange(n_pa, dtype=np.float64)[:, None]
    r_grid = r_bins_px[None, :].astype(np.float64)
    weights_raw = []
    for m_pa, m_ri in selected_modes:
        dpa = circular_pa_diff_deg(pa_grid, float(m_pa))
        dr = r_grid - float(r_bins_px[m_ri])
        w_k = float(p_sm[m_pa, m_ri]) * np.exp(-0.5 * ((dpa / 22.0) ** 2 + (dr / 14.0) ** 2))
        weights_raw.append(w_k)

    w_stack = np.stack(weights_raw, axis=0)  # (K, 360, n_r)
    w_sum = np.sum(w_stack, axis=0, keepdims=True)
    resp = np.where(w_sum > 1e-12, w_stack / np.maximum(w_sum, 1e-12), 0.0)

    out_mask = v_grid_kms > 0.0
    v_out = v_grid_kms[out_mask]
    q_out = np.nan_to_num(proj["q_vol"][:, :, out_mask], nan=0.0)

    candidates: List[CMECandidate] = []
    for k, (m_pa, m_ri) in enumerate(selected_modes):
        w_pa_r = resp[k] * p_r
        pa_dist = np.sum(w_pa_r, axis=1)
        r_dist = np.sum(w_pa_r, axis=0)
        integ = float(np.sum(w_pa_r))
        if integ <= 0.0:
            continue

        cpa_deg, circ_r = circular_pa_stats(np.arange(n_pa, dtype=np.float64), pa_dist)
        pa_start, pa_end, width_deg = circular_pa_boundaries(pa_dist, cpa_deg)
        rep_r = float(np.sum(r_bins_px * r_dist) / np.maximum(np.sum(r_dist), 1e-12))

        # Velocity distribution weighted by continuous responsibility R_k(PA, r)
        v_dist = np.tensordot(resp[k], q_out, axes=([0, 1], [0, 1]))
        v_peak = float(v_out[int(np.argmax(v_dist))]) if np.sum(v_dist) > 0 else float(proj["p_d_v"][m_pa, m_ri])
        v_weighted = float(np.sum(v_out * v_dist) / np.maximum(np.sum(v_dist), 1e-12)) if np.sum(v_dist) > 0 else v_peak

        # Peak inside candidate's responsibility basin
        peak_val = float(p_r[m_pa, m_ri])
        peak_v = float(proj["p_d_v"][m_pa, m_ri]) if np.isfinite(proj["p_d_v"][m_pa, m_ri]) else v_peak
        nc = int(proj["p_d_nc"][m_pa, m_ri])
        neff = float(proj["p_d_neff"][m_pa, m_ri]) if "p_d_neff" in proj else float(nc)
        cur_e = float(current_ev[m_pa, m_ri])

        candidates.append(
            CMECandidate(
                cand_id=k,
                t_idx=t_idx,
                timestamp=timestamp,
                peak_pa=float(m_pa),
                peak_r_px=float(r_bins_px[m_ri]),
                peak_v_kms=peak_v,
                cpa_deg=cpa_deg,
                circular_r=circ_r,
                pa_start_deg=pa_start,
                pa_end_deg=pa_end,
                width_deg=width_deg,
                rep_r_px=rep_r,
                rep_v_kms=v_peak,
                v_weighted_kms=v_weighted,
                peak_score=peak_val,
                integrated_score=integ,
                support_count=nc,
                n_eff=neff,
                cur_ev_at_peak=cur_e,
                pa_dist=pa_dist.astype(np.float32),
                r_dist=r_dist.astype(np.float32),
                v_dist=v_dist.astype(np.float32),
                resp_pa_r=w_pa_r.astype(np.float32),
            )
        )

    return candidates, proj
