#!/usr/bin/env python3
"""RET-D1: Continuous Velocity-Aligned Score Volume & Projection Engine.

Implements:
- Trailing-window continuous score volume S_t(PA, r_current, v) using exact
  ST0 polar evidence E(t, r, PA) and physical UTC timestamps.
- Threshold-free accumulation over all geometrically valid samples (no support floor).
- D1-A (sum), D1-B (mean), D1-C (sqrt-normalized) score calculations.
- D1-B maximum-intensity projections: P_r(PA, r), P_v(PA, v), P_vr(v, r), A_t(PA)
  with preserved argmax indices and stationary/inward diagnostic controls.
- D1-C continuous Cartesian north-up RD backprojection heatmap.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from experiments.ret_tracking.st1_velocity_aligned_engine import (
    kms_to_px_per_sec,
    split_contiguous_segments,
)


def get_trailing_window_indices(
    ts_unix_utc: np.ndarray,
    t_idx: int,
    win_hours: Optional[float],
    max_gap_min: float = 75.0,
) -> Tuple[np.ndarray, int]:
    """Returns indices in the trailing window ending at t_idx within its contiguous segment.

    Strictly excludes future observations (> t_idx) and never crosses cadence gaps > max_gap_min.
    If win_hours is None, uses all available observations in the current contiguous segment up to t_idx.
    """
    segments = split_contiguous_segments(ts_unix_utc, max_gap_min=max_gap_min)
    seg_id = 0
    seg_start = 0
    for s_id, (s_i, e_i) in enumerate(segments):
        if s_i <= t_idx < e_i:
            seg_id = s_id
            seg_start = s_i
            break

    if win_hours is None:
        return np.arange(seg_start, t_idx + 1, dtype=np.int32), seg_id

    t_cur = float(ts_unix_utc[t_idx])
    t_lo = t_cur - float(win_hours) * 3600.0
    sub = np.arange(seg_start, t_idx + 1, dtype=np.int32)
    keep = ts_unix_utc[sub] >= (t_lo - 1.0)
    return sub[keep], seg_id


def compute_d1_score_volume_at_t(
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_bins_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    v_grid_kms: np.ndarray,
    rsun_px: float,
    pa_chunk_size: int = 90,
) -> Dict[str, np.ndarray]:
    """Computes S_t(PA, r_current, v) for all 360 PAs, 101 radii, and V velocities at t_idx.

    Trajectory: r(t_i) = r_current - v * (t_current - t_i)
    Accumulates ALL geometrically valid samples without any evidence support floor.

    Returns dict with shape (360, n_r, n_v) float32/int16 arrays:
        'score_a', 'score_b', 'score_c', 'n_valid', plus 'current_ev' (360, n_r), 'current_val' (360, n_r).
    """
    n_t, n_r, n_pa = vol_ev.shape
    n_v = len(v_grid_kms)
    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)

    t_cur = float(ts_unix_utc[t_idx])
    dt_sec = (ts_unix_utc[win_indices] - t_cur).astype(np.float64)  # <= 0, shape (M,)
    v_px_s = kms_to_px_per_sec(v_grid_kms.astype(np.float64), rsun_px)  # (V,)

    # Trajectory radii r_traj[v, r, m] = r_current[r] + v_px_s[v] * dt_sec[m]
    # Identical across all PAs!
    r_traj = (
        r_bins_px[None, :, None].astype(np.float64)
        + v_px_s[:, None, None] * dt_sec[None, None, :]
    )  # (V, n_r, M)
    in_fov = (r_traj >= r0) & (r_traj <= r1)
    idx_f = (r_traj - r0) / dr
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
    w = np.clip((idx_f - i0).astype(np.float32), 0.0, 1.0)
    m_idx = np.arange(len(win_indices), dtype=np.int32)[None, None, :]

    score_a = np.zeros((n_pa, n_r, n_v), dtype=np.float32)
    score_b = np.zeros((n_pa, n_r, n_v), dtype=np.float32)
    score_c = np.zeros((n_pa, n_r, n_v), dtype=np.float32)
    n_valid_out = np.zeros((n_pa, n_r, n_v), dtype=np.int16)

    h_win = vol_ev[win_indices].astype(np.float32)   # (M, n_r, 360)
    v_win = vol_val[win_indices].astype(np.float32)  # (M, n_r, 360)

    # Process in PA chunks to bound peak RAM
    for p0 in range(0, n_pa, pa_chunk_size):
        p1 = min(n_pa, p0 + pa_chunk_size)
        h_ch = h_win[:, :, p0:p1]  # (M, n_r, P)
        v_ch = v_win[:, :, p0:p1]  # (M, n_r, P)

        # Gather -> (V, n_r, M, P)
        w_exp = w[..., None]
        ev_interp = (1.0 - w_exp) * h_ch[m_idx, i0, :] + w_exp * h_ch[m_idx, i0 + 1, :]
        val_interp = ((1.0 - w_exp) * v_ch[m_idx, i0, :] + w_exp * v_ch[m_idx, i0 + 1, :]) >= 0.5
        valid = in_fov[..., None] & val_interp

        sum_e = np.sum(np.where(valid, ev_interp, 0.0), axis=2, dtype=np.float64)  # (V, n_r, P)
        nv = np.sum(valid, axis=2, dtype=np.int16)  # (V, n_r, P)

        # Transpose (V, n_r, P) -> (P, n_r, V)
        sum_e_t = np.transpose(sum_e, (2, 1, 0))
        nv_t = np.transpose(nv, (2, 1, 0))

        score_a[p0:p1] = sum_e_t.astype(np.float32)
        score_b[p0:p1] = np.where(nv_t > 0, sum_e_t / np.maximum(nv_t, 1), 0.0).astype(np.float32)
        score_c[p0:p1] = np.where(nv_t > 0, sum_e_t / np.sqrt(np.maximum(nv_t, 1)), 0.0).astype(np.float32)
        n_valid_out[p0:p1] = nv_t

    return {
        "score_a": score_a,
        "score_b": score_b,
        "score_c": score_c,
        "n_valid": n_valid_out,
        "current_ev": vol_ev[t_idx].T.copy(),    # (360, n_r)
        "current_val": vol_val[t_idx].T.copy(),  # (360, n_r)
    }


def compute_d1_projections(
    score_vol: np.ndarray,
    n_valid_vol: np.ndarray,
    current_val: np.ndarray,
    v_grid_kms: np.ndarray,
    r_bins_px: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Computes D1-B maximum-intensity projections & argmax indices from S_t(PA, r, v).

    Uses outward velocities v > 0 for primary projections without any arbitrary 50 km/s floor.
    Also computes stationary (v == 0) and inward (v < 0) control projections.
    """
    out_mask = v_grid_kms > 0.0
    in_mask = v_grid_kms < 0.0
    stat_idx = int(np.argmin(np.abs(v_grid_kms)))

    out_indices = np.where(out_mask)[0]
    s_out = score_vol[:, :, out_mask]  # (360, n_r, V_out)
    nv_out = n_valid_vol[:, :, out_mask]

    # Mask invalid current radii or zero valid samples as -1 for argmax, 0 for projection
    valid_cell = (nv_out > 0) & current_val[:, :, None]
    s_out_masked = np.where(valid_cell, s_out, -1.0)

    # A. PA-Radius Score Map P_r(PA, r) = max_{v > 0} S_t(PA, r, v)
    best_v_rel = np.argmax(s_out_masked, axis=2)  # (360, n_r)
    p_r = np.take_along_axis(np.where(valid_cell, s_out, 0.0), best_v_rel[:, :, None], axis=2)[:, :, 0]
    p_r_v_kms = v_grid_kms[out_indices[best_v_rel]].astype(np.float32)
    p_r_n_valid = np.take_along_axis(nv_out, best_v_rel[:, :, None], axis=2)[:, :, 0]

    # B. PA-Velocity Score Map P_v(PA, v) = max_{r in valid} S_t(PA, r, v) (all v)
    valid_all = (n_valid_vol > 0) & current_val[:, :, None]
    s_all_masked = np.where(valid_all, score_vol, -1.0)
    best_r_for_v = np.argmax(s_all_masked, axis=1)  # (360, V)
    p_v = np.take_along_axis(np.where(valid_all, score_vol, 0.0), best_r_for_v[:, None, :], axis=1)[:, 0, :]
    p_v_r_px = r_bins_px[best_r_for_v].astype(np.float32)

    # C. Velocity-Radius Score Map P_vr(v, r) = max_{PA} S_t(PA, r, v) -> shape (V, n_r)
    best_pa_for_vr = np.argmax(s_all_masked, axis=0)  # (n_r, V)
    p_vr_rv = np.take_along_axis(np.where(valid_all, score_vol, 0.0), best_pa_for_vr[None, :, :], axis=0)[0]
    p_vr = p_vr_rv.T.astype(np.float32)  # (V, n_r)
    p_vr_pa = best_pa_for_vr.T.astype(np.int16)

    # D. Angular Score Profile A_t(PA) = max_{r, v > 0} S_t(PA, r, v)
    p_r_masked = np.where(current_val, p_r, -1.0)
    best_r_idx = np.argmax(p_r_masked, axis=1)  # (360,)
    a_t = np.take_along_axis(p_r, best_r_idx[:, None], axis=1)[:, 0]
    a_t_r_px = r_bins_px[best_r_idx].astype(np.float32)
    a_t_v_kms = np.take_along_axis(p_r_v_kms, best_r_idx[:, None], axis=1)[:, 0]
    a_t_n_valid = np.take_along_axis(p_r_n_valid, best_r_idx[:, None], axis=1)[:, 0]

    # Diagnostic Controls: Stationary (v == 0) & Inward (v < 0) angular profiles
    s_stat = np.where(current_val & (n_valid_vol[:, :, stat_idx] > 0), score_vol[:, :, stat_idx], 0.0)
    a_t_stat = np.max(s_stat, axis=1)

    s_in = np.where(current_val[:, :, None] & (n_valid_vol[:, :, in_mask] > 0), score_vol[:, :, in_mask], 0.0)
    a_t_inward = np.max(s_in, axis=(1, 2))

    return {
        "p_r": p_r.astype(np.float32),
        "p_r_v_kms": p_r_v_kms,
        "p_r_n_valid": p_r_n_valid,
        "p_v": p_v.astype(np.float32),
        "p_v_r_px": p_v_r_px,
        "p_vr": p_vr,
        "p_vr_pa": p_vr_pa,
        "a_t": a_t.astype(np.float32),
        "a_t_r_px": a_t_r_px,
        "a_t_v_kms": a_t_v_kms,
        "a_t_n_valid": a_t_n_valid,
        "a_t_stationary": a_t_stat.astype(np.float32),
        "a_t_inward": a_t_inward.astype(np.float32),
    }


def backproject_polar_to_rd(
    p_r: np.ndarray,
    r_bins_px: np.ndarray,
    sx: float,
    sy: float,
    valid_mask_2d: Optional[np.ndarray] = None,
    image_shape: Tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Projects continuous PA-Radius score map P_r(360, n_r) onto north-up Cartesian RD grid.

    Uses canonical STEREO-A COR2 north-up, east-left convention:
        x = sx - r * sin(PA), y = sy + r * cos(PA)
        => PA = atan2(sx - x, y - sy) mod 360
    Returns (256, 256) float32 array with NaN outside valid FOV / masked regions.
    """
    h, w = image_shape
    yy, xx = np.indices((h, w), dtype=np.float64)
    dx = xx - float(sx)
    dy = yy - float(sy)
    rr = np.hypot(dx, dy)
    pa_deg = np.degrees(np.arctan2(-dx, dy)) % 360.0

    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(len(r_bins_px) - 1)

    in_fov = (rr >= r0) & (rr <= r1)
    if valid_mask_2d is not None:
        in_fov = in_fov & valid_mask_2d

    # Pad PA axis circularly (360 -> 361) for seamless 359 <-> 0 interpolation
    p_r_pad = np.concatenate([p_r, p_r[0:1, :]], axis=0)
    r_idx = np.clip((rr - r0) / dr, 0.0, float(len(r_bins_px) - 1))
    coords = np.array([pa_deg, r_idx], dtype=np.float64)

    cart = map_coordinates(p_r_pad.astype(np.float64), coords, order=1, mode="nearest")
    out = np.full((h, w), np.nan, dtype=np.float32)
    out[in_fov] = cart[in_fov].astype(np.float32)
    return out
