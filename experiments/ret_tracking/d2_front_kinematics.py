#!/usr/bin/env python3
"""RET-D2-C: CME Leading-Front Extraction, Coordinate Mapping & Kinematics."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np

from experiments.ret_tracking.d2_continuous_localization import circular_pa_diff_deg
from experiments.ret_tracking.st1_velocity_aligned_engine import px_per_sec_to_kms


def pa_r_to_xy(
    pa_deg: np.ndarray | float,
    r_px: np.ndarray | float,
    sx: float,
    sy: float,
) -> Tuple[np.ndarray | float, np.ndarray | float]:
    """Canonical STEREO-A COR2 north-up, east-left PA-to-Cartesian conversion.

    PA = 0 deg -> North (x=sx, y=sy+r)
    PA = 90 deg -> East (x=sx-r, y=sy)
    PA = 180 deg -> South (x=sx, y=sy-r)
    PA = 270 deg -> West (x=sx+r, y=sy)
    """
    rad = np.radians(pa_deg)
    x = float(sx) - r_px * np.sin(rad)
    y = float(sy) + r_px * np.cos(rad)
    return x, y


def extract_cme_front(
    resp_pa_r: np.ndarray,
    current_ev: np.ndarray,
    current_val: np.ndarray,
    r_bins_px: np.ndarray,
    cpa_deg: float,
    pa_start_deg: float,
    pa_end_deg: float,
    min_pa_support_frac: float = 0.08,
) -> Dict[str, Any]:
    """Extracts continuous leading-front profiles within a CME's supported angular sector.

    Compares and preserves:
    - r_peak_px: argmax_r Q_CME(PA, r)
    - r_centroid_px: evidence-weighted radial centroid
    - r_q90_px: 90th radial evidence quantile
    - r_front_px: coherent outer-front (90th quantile where supported, NaN at unsupported PAs)
    """
    n_pa, n_r = resp_pa_r.shape
    pa_all = np.arange(n_pa, dtype=np.float64)

    # Determine PAs inside [pa_start_deg, pa_end_deg] relative to cpa_deg
    d_lo = float(circular_pa_diff_deg(pa_start_deg, cpa_deg))
    d_hi = float(circular_pa_diff_deg(pa_end_deg, cpa_deg))
    if d_lo > d_hi:
        d_lo, d_hi = d_hi, d_lo
    d_pa = circular_pa_diff_deg(pa_all, cpa_deg)
    in_sector = (d_pa >= d_lo - 1.0) & (d_pa <= d_hi + 1.0)

    pa_sums = np.sum(np.maximum(resp_pa_r, 0.0), axis=1)
    max_pa_sum = float(np.max(pa_sums)) if np.max(pa_sums) > 0 else 1.0
    supported = in_sector & (pa_sums >= min_pa_support_frac * max_pa_sum)

    r_peak = np.full(n_pa, np.nan, dtype=np.float32)
    r_cent = np.full(n_pa, np.nan, dtype=np.float32)
    r_q90 = np.full(n_pa, np.nan, dtype=np.float32)
    r_front = np.full(n_pa, np.nan, dtype=np.float32)

    for pa in np.where(supported)[0]:
        prof = np.maximum(resp_pa_r[pa], 0.0) * current_val[pa].astype(np.float64)
        tot = float(np.sum(prof))
        if tot <= 0.0:
            supported[pa] = False
            continue
        r_peak[pa] = float(r_bins_px[int(np.argmax(prof))])
        r_cent[pa] = float(np.sum(r_bins_px * prof) / tot)
        cdf = np.cumsum(prof) / tot
        q90_val = float(np.interp(0.90, cdf, r_bins_px))
        r_q90[pa] = q90_val
        # Require at least minimal current or coherent outer evidence at/near front
        r_front[pa] = q90_val

    sup_pas = np.where(supported)[0]
    cpa_i = int(round(cpa_deg)) % 360 if np.isfinite(cpa_deg) else -1
    r_front_cpa = float(r_front[cpa_i]) if (cpa_i >= 0 and np.isfinite(r_front[cpa_i])) else np.nan
    r_front_rep = float(np.nanmedian(r_front[sup_pas])) if len(sup_pas) > 0 else np.nan
    r_front_max = float(np.nanmax(r_front[sup_pas])) if len(sup_pas) > 0 else np.nan
    r_cent_rep = float(np.nanmedian(r_cent[sup_pas])) if len(sup_pas) > 0 else np.nan

    return {
        "supported_pas": sup_pas.astype(np.int32),
        "r_peak_px": r_peak,
        "r_centroid_px": r_cent,
        "r_q90_px": r_q90,
        "r_front_px": r_front,
        "r_front_cpa_px": r_front_cpa,
        "r_front_rep_px": r_front_rep,
        "r_front_max_px": r_front_max,
        "r_centroid_rep_px": r_cent_rep,
    }


def compute_track_kinematics(
    obs_times_unix: List[float],
    obs_r_front_px: List[float],
    obs_is_observed: List[bool],
    rsun_px: float,
) -> Dict[str, Any]:
    """Computes frame-to-frame observed-front velocities and track-level linear/quadratic fits.

    Never computes observed-front velocity across prediction-only frames.
    """
    n = len(obs_times_unix)
    v_front_kms = [np.nan] * n

    last_obs_idx = None
    for i in range(n):
        if obs_is_observed[i] and np.isfinite(obs_r_front_px[i]):
            if last_obs_idx is not None:
                dt = obs_times_unix[i] - obs_times_unix[last_obs_idx]
                if dt > 0.0:
                    dr_px = obs_r_front_px[i] - obs_r_front_px[last_obs_idx]
                    v_front_kms[i] = float(px_per_sec_to_kms(dr_px / dt, rsun_px))
            last_obs_idx = i

    # Track-level fit on observed front measurements
    valid_pts = [
        (t, r) for t, r, obs in zip(obs_times_unix, obs_r_front_px, obs_is_observed)
        if obs and np.isfinite(r)
    ]
    v_fit_kms, v_fit_err_kms, fit_resid_px, accel_ms2 = np.nan, np.nan, np.nan, np.nan
    if len(valid_pts) >= 3:
        t_arr = np.array([p[0] for p in valid_pts], dtype=np.float64)
        t_rel = t_arr - t_arr[0]
        r_arr = np.array([p[1] for p in valid_pts], dtype=np.float64)
        if t_rel[-1] > 0.0:
            slope, intercept = np.polyfit(t_rel, r_arr, 1)
            pred = slope * t_rel + intercept
            resid = r_arr - pred
            fit_resid_px = float(np.sqrt(np.mean(resid ** 2)))
            v_fit_kms = float(px_per_sec_to_kms(slope, rsun_px))
            denom = float(np.sum((t_rel - np.mean(t_rel)) ** 2))
            if denom > 0 and len(valid_pts) > 2:
                s2 = float(np.sum(resid ** 2)) / float(len(valid_pts) - 2)
                se_slope = np.sqrt(s2 / denom)
                v_fit_err_kms = float(px_per_sec_to_kms(se_slope, rsun_px))
        if len(valid_pts) >= 5 and t_rel[-1] >= 7200.0:
            c2, _, _ = np.polyfit(t_rel, r_arr, 2)
            # 2 * c2 is acceleration in px/s^2 -> convert to m/s^2 (1 Rsun = 6.957e8 m)
            accel_ms2 = float((2.0 * c2 / float(rsun_px)) * 6.957e8)

    return {
        "v_front_kms_series": v_front_kms,
        "v_fit_kms": v_fit_kms,
        "v_fit_err_kms": v_fit_err_kms,
        "fit_resid_px": fit_resid_px,
        "accel_ms2": accel_ms2,
        "n_front_obs": len(valid_pts),
    }
