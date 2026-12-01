#!/usr/bin/env python3
"""RET-D1-F: Exponentially Decaying Temporal Evidence with D1-E2 Best Static Competition.

Implements:
- F0: Frozen D1-E2 (uniform weights over finite trailing window T)
- F1: Exponential weighting w_i = exp(-(t - t_i) / tau) over matched finite window T
- F2: Extended-history exponential weighting over all eligible prior frames in contiguous segment

Preserves exact matched-support evaluation, linear radial interpolation, N_eff normalization,
and both N_eff-scaled (comparable to D1-E2) and sum-of-weights normalized diagnostics.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from time import perf_counter

import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d1e_best_static_engine import _build_range_max_tables
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


def get_extended_history_indices(
    ts_unix_utc: np.ndarray,
    t_idx: int,
    max_gap_min: float = 75.0,
    tau_hours: Optional[float] = None,
    weight_tol: float = 1e-3,
) -> Tuple[np.ndarray, int]:
    """Returns indices in the current contiguous segment up to t_idx (F2 extended history).

    When tau_hours is provided, truncates negligible weights exp(-dt/tau) < weight_tol
    (default 1e-3, i.e., retaining ~6.9*tau hours of history) for bounded memory/runtime.
    """
    idx, seg_id = get_trailing_window_indices(ts_unix_utc, t_idx, win_hours=None, max_gap_min=max_gap_min)
    if tau_hours is not None and weight_tol > 0.0 and len(idx) > 1:
        max_dt_sec = float(tau_hours) * 3600.0 * float(-np.log(weight_tol))
        t_cur = float(ts_unix_utc[t_idx])
        keep = (t_cur - ts_unix_utc[idx]) <= max_dt_sec
        idx = idx[keep]
    return idx, seg_id


def _solve_weighted_best_static_group(
    h_pa: np.ndarray,
    v_pa: np.ndarray,
    w_t: np.ndarray,
    mask_vec: np.ndarray,
    r_bins_px: np.ndarray,
    r_min_arr: np.ndarray,
    r_max_arr: np.ndarray,
    k_lo_c: np.ndarray,
    k_hi_c: np.ndarray,
    has_grid: np.ndarray,
    i0_lo: np.ndarray,
    w_lo: np.ndarray,
    i0_hi: np.ndarray,
    w_hi: np.ndarray,
    all_pa_valid: bool,
    n_r: int,
    tri: np.ndarray,
    k_grid: np.ndarray,
    count_out: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Solves exact weighted trajectory-range best static for support mask I.

    Returns:
        range_s_neff: (Q,) static score normalized by sqrt(N_eff)
        range_s_wsum: (Q,) static score normalized by sum(w_i)
        range_rho: (Q,) optimal static radius in px
        sum_w: scalar sum(w_i) over I
        n_eff: scalar (sum w_i)^2 / sum(w_i^2)
    """
    q_len = len(r_min_arr)
    w_sub = w_t[mask_vec]
    sum_w = float(np.sum(w_sub))
    sum_w2 = float(np.sum(w_sub ** 2))
    if sum_w <= 0.0 or sum_w2 <= 0.0:
        nan_q = np.full(q_len, np.nan, dtype=np.float64)
        return nan_q, nan_q.copy(), nan_q.copy(), 0.0, 0.0

    n_eff = (sum_w * sum_w) / sum_w2
    denom_neff = np.sqrt(n_eff)

    h_sub = h_pa[mask_vec, :]
    w_sum_k = np.sum(w_sub[:, None] * h_sub, axis=0, dtype=np.float64)
    scores_k = w_sum_k / denom_neff

    if all_pa_valid:
        elig_k = np.ones(n_r, dtype=bool)
    else:
        v_sub = v_pa[mask_vec, :]
        elig_k = np.all(v_sub >= 0.5, axis=0)

    rmax_val, rmax_idx = _build_range_max_tables(scores_k, elig_k, tri, k_grid)

    grid_best_s = np.where(has_grid, rmax_val[k_lo_c, k_hi_c], -np.inf)
    grid_best_k = np.where(has_grid, rmax_idx[k_lo_c, k_hi_c], -1)
    grid_best_rho = np.where(grid_best_k >= 0, r_bins_px[np.maximum(grid_best_k, 0)], np.nan)

    s_lo = (1.0 - w_lo) * scores_k[i0_lo] + w_lo * scores_k[i0_lo + 1]
    s_hi = (1.0 - w_hi) * scores_k[i0_hi] + w_hi * scores_k[i0_hi + 1]
    if all_pa_valid:
        elig_lo = np.ones(q_len, dtype=bool)
        elig_hi = np.ones(q_len, dtype=bool)
    else:
        elig_lo = np.all(((1.0 - w_lo[None, :]) * v_sub[:, i0_lo] + w_lo[None, :] * v_sub[:, i0_lo + 1]) >= 0.5, axis=0)
        elig_hi = np.all(((1.0 - w_hi[None, :]) * v_sub[:, i0_hi] + w_hi[None, :] * v_sub[:, i0_hi + 1]) >= 0.5, axis=0)

    if count_out is not None:
        prefix = np.r_[0, np.cumsum(elig_k)]
        count_out[:] = np.where(has_grid, prefix[k_hi_c + 1] - prefix[k_lo_c], 0)
        off_lo = (w_lo > 1e-9) & (w_lo < 1 - 1e-9)
        off_hi = (w_hi > 1e-9) & (w_hi < 1 - 1e-9)
        count_out[:] += elig_lo & off_lo
        count_out[:] += elig_hi & off_hi & (np.abs(r_max_arr - r_min_arr) > 1e-9)

    best_s = grid_best_s
    best_rho = grid_best_rho

    better_lo = elig_lo & (s_lo > best_s)
    if np.any(better_lo):
        best_s = np.where(better_lo, s_lo, best_s)
        best_rho = np.where(better_lo, r_min_arr, best_rho)

    better_hi = elig_hi & (s_hi > best_s)
    if np.any(better_hi):
        best_s = np.where(better_hi, s_hi, best_s)
        best_rho = np.where(better_hi, r_max_arr, best_rho)

    valid_any = np.isfinite(best_s) & (best_s > -1e30)
    range_s_neff = np.where(valid_any, best_s, np.nan)
    range_s_wsum = np.where(valid_any, best_s * (denom_neff / sum_w), np.nan)
    range_rho = np.where(valid_any, best_rho, np.nan)
    return range_s_neff, range_s_wsum, range_rho, sum_w, n_eff


def compute_d1f_volumes_at_t(
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_bins_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    v_grid_kms: np.ndarray,
    rsun_px: float,
    tau_hours: Optional[float] = None,
    *,
    static_ablation: bool = False,
    outward_only: bool = False,
    _shared_geometry: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """Computes temporally weighted D1-E2 (F0 if tau_hours is None, else F1/F2) at t_idx.

    Supports arbitrary window length M (uses packed uint8 mask bytes, no 32-bit limit).
    """
    if static_ablation and outward_only:
        raise ValueError("static_ablation and outward_only cannot be combined")
    n_t, n_r, n_pa = vol_ev.shape
    n_v = len(v_grid_kms)
    n_m = len(win_indices)
    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)

    if _shared_geometry is not None and "trajectory" in _shared_geometry:
        w_t, r_traj, in_fov, i0, w, m_idx = _shared_geometry["trajectory"]
    else:
        t_cur = float(ts_unix_utc[t_idx])
        dt_sec = (ts_unix_utc[win_indices] - t_cur).astype(np.float64)  # <= 0
        if tau_hours is None:
            w_t = np.ones(n_m, dtype=np.float64)
        else:
            tau_sec = float(tau_hours) * 3600.0
            w_t = np.exp(dt_sec / tau_sec)  # exp(-(t_cur - t_i) / tau)

        v_px_s = kms_to_px_per_sec(v_grid_kms.astype(np.float64), rsun_px)
        r_traj = (
            r_bins_px[None, :, None].astype(np.float64)
            + v_px_s[:, None, None] * dt_sec[None, None, :]
        )  # (V, n_r, M)
        in_fov = (r_traj >= r0) & (r_traj <= r1)
        idx_f = (r_traj - r0) / dr
        i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
        w = np.clip((idx_f - i0).astype(np.float32), 0.0, 1.0)
        m_idx = np.arange(n_m, dtype=np.int32)[None, None, :]
        if _shared_geometry is not None:
            _shared_geometry["trajectory"] = (w_t, r_traj, in_fov, i0, w, m_idx)

    shape_out = (n_pa, n_r, n_v)
    d_neff = np.full(shape_out, np.nan, dtype=np.float32)
    d_wsum = np.full(shape_out, np.nan, dtype=np.float32)
    s_out_neff = np.full(shape_out, np.nan, dtype=np.float32)
    s_stat_neff = np.full(shape_out, np.nan, dtype=np.float32)
    rho_opt = np.full(shape_out, np.nan, dtype=np.float32)
    n_valid_out = np.zeros(shape_out, dtype=np.int16)
    n_eff_out = np.zeros(shape_out, dtype=np.float32)
    sum_w_out = np.zeros(shape_out, dtype=np.float32)

    h_win = vol_ev[win_indices].astype(np.float32)
    v_win = vol_val[win_indices].astype(np.float32)
    tri = np.triu(np.ones((n_r, n_r), dtype=bool))
    k_grid = np.arange(n_r, dtype=np.int32)[None, :]

    def _precompute_groups(mask_bool_3d: np.ndarray):
        packed = np.packbits(mask_bool_3d.reshape(-1, n_m), axis=1)
        # Convert each row's packed bytes into a void view for fast np.unique
        n_bytes = packed.shape[1]
        void_view = packed.view(np.dtype((np.void, n_bytes))).ravel()
        uniq_v, first_idx, inv_m = np.unique(void_view, return_index=True, return_inverse=True)
        inv_2d = inv_m.reshape(n_v, n_r)
        flat_bool = mask_bool_3d.reshape(-1, n_m)
        groups = []
        tol = 1e-9
        for uid, f_idx in enumerate(first_idx):
            m_vec = flat_bool[f_idx]
            if not np.any(m_vec):
                continue
            sel = inv_2d == uid
            r_sub = r_traj[sel][:, m_vec]
            r_min_arr = np.min(r_sub, axis=1)
            r_max_arr = np.max(r_sub, axis=1)

            k_lo = np.ceil((r_min_arr - r0 - tol) / dr).astype(np.int32)
            k_hi = np.floor((r_max_arr - r0 + tol) / dr).astype(np.int32)
            k_lo_c = np.clip(k_lo, 0, n_r - 1)
            k_hi_c = np.clip(k_hi, 0, n_r - 1)
            has_grid = (k_lo <= k_hi) & (k_lo < n_r) & (k_hi >= 0)

            idx_lo = (r_min_arr - r0) / dr
            i0_lo = np.clip(np.floor(idx_lo).astype(np.int32), 0, n_r - 2)
            w_lo = np.clip(idx_lo - i0_lo, 0.0, 1.0)

            idx_hi = (r_max_arr - r0) / dr
            i0_hi = np.clip(np.floor(idx_hi).astype(np.int32), 0, n_r - 2)
            w_hi = np.clip(idx_hi - i0_hi, 0.0, 1.0)

            groups.append((m_vec, sel, r_min_arr, r_max_arr, k_lo_c, k_hi_c, has_grid, i0_lo, w_lo, i0_hi, w_hi))
        return groups

    extras = {}
    timing = np.zeros(3)
    if static_ablation:
        for key in ("local_outward", "local_static", "local_diff", "local_n_eff",
                    "local_n_valid", "local_sum_w", "half_diff", "radius_min",
                    "radius_max", "candidate_count"):
            extras[key] = np.full(shape_out, np.nan, np.float32)

    if _shared_geometry is not None and "groups" in _shared_geometry:
        fov_groups, pa_groups_cache = _shared_geometry["groups"]
    else:
        fov_groups = [] if outward_only else _precompute_groups(in_fov)
        pa_groups_cache: Dict[bytes, Tuple[Any, np.ndarray]] = {}
        if _shared_geometry is not None:
            _shared_geometry["groups"] = fov_groups, pa_groups_cache

    for pa in range(n_pa):
        h_pa = h_win[:, :, pa]
        v_pa = v_win[:, :, pa]
        all_pa_valid = bool(np.all(v_pa >= 0.5))

        near_zero = all_pa_valid and float(np.max(np.abs(h_pa))) <= 1e-6
        if near_zero and not static_ablation:
            nv_fov = np.sum(in_fov, axis=2, dtype=np.int16).T
            w_exp = w_t[None, None, :]
            w_val_fov = np.where(in_fov, w_exp, 0.0)
            sw_fov = np.sum(w_val_fov, axis=2, dtype=np.float64).T
            sw2_fov = np.sum(w_val_fov ** 2, axis=2, dtype=np.float64).T
            ne_fov = np.where(sw2_fov > 0.0, (sw_fov ** 2) / np.maximum(sw2_fov, 1e-30), 0.0)
            has_v = nv_fov > 0
            d_neff[pa] = np.where(has_v, 0.0, np.nan).astype(np.float32)
            d_wsum[pa] = np.where(has_v, 0.0, np.nan).astype(np.float32)
            s_out_neff[pa] = np.where(has_v, 0.0, np.nan).astype(np.float32)
            if not outward_only:
                s_stat_neff[pa] = np.where(has_v, 0.0, np.nan).astype(np.float32)
            n_valid_out[pa] = nv_fov
            n_eff_out[pa] = ne_fov.astype(np.float32)
            sum_w_out[pa] = sw_fov.astype(np.float32)
            continue

        tick = perf_counter() if static_ablation else 0.
        ev_move = (1.0 - w) * h_pa[m_idx, i0] + w * h_pa[m_idx, i0 + 1]
        if all_pa_valid:
            valid_move = in_fov
            groups = fov_groups
        else:
            v_key = (v_pa >= 0.5).tobytes()
            if v_key in pa_groups_cache:
                groups, valid_move = pa_groups_cache[v_key]
            else:
                val_move_i = ((1.0 - w) * v_pa[m_idx, i0] + w * v_pa[m_idx, i0 + 1]) >= 0.5
                valid_move = in_fov & val_move_i
                groups = [] if outward_only else _precompute_groups(valid_move)
                pa_groups_cache[v_key] = (groups, valid_move)

        nv = np.sum(valid_move, axis=2, dtype=np.int16)
        w_exp = w_t[None, None, :]
        w_valid = np.where(valid_move, w_exp, 0.0)
        sum_w_map = np.sum(w_valid, axis=2, dtype=np.float64)
        sum_w2_map = np.sum(w_valid ** 2, axis=2, dtype=np.float64)
        n_eff_map = np.where(sum_w2_map > 0.0, (sum_w_map ** 2) / np.maximum(sum_w2_map, 1e-30), 0.0)

        w_sum_e = np.sum(w_valid * ev_move, axis=2, dtype=np.float64)
        s_out_neff_map = np.where(n_eff_map > 0.0, w_sum_e / np.sqrt(np.maximum(n_eff_map, 1e-30)), np.nan)
        s_out_wsum_map = np.where(sum_w_map > 0.0, w_sum_e / np.maximum(sum_w_map, 1e-30), np.nan)

        if static_ablation:
            timing[0] += perf_counter() - tick
            tick = perf_counter()
            common = valid_move & (v_pa.T[None, :, :] >= .5)
            lw = np.where(common, w_exp, 0.)
            lsum = lw.sum(axis=2)
            lw2 = (lw ** 2).sum(axis=2)
            leff = np.divide(lsum ** 2, lw2, out=np.zeros_like(lsum), where=lw2 > 0)
            denom = np.where(leff > 0, np.sqrt(leff), np.nan)
            lo = (lw * ev_move).sum(axis=2) / denom
            lb = (lw * h_pa.T[None, :, :]).sum(axis=2) / denom
            for key, x in (("local_outward", lo), ("local_static", lb),
                           ("local_diff", lo-lb), ("local_n_valid", common.sum(axis=2)),
                           ("local_n_eff", leff), ("local_sum_w", lsum)):
                extras[key][pa] = x.T
            timing[1] += perf_counter() - tick
            tick = perf_counter()

        if outward_only:
            s_out_neff[pa] = s_out_neff_map.T
            d_neff[pa] = s_out_neff_map.T
            d_wsum[pa] = s_out_wsum_map.T
            n_valid_out[pa] = nv.T
            n_eff_out[pa] = n_eff_map.T
            sum_w_out[pa] = sum_w_map.T
            continue

        stat_neff_map = np.full((n_v, n_r), np.nan, dtype=np.float64)
        stat_wsum_map = np.full((n_v, n_r), np.nan, dtype=np.float64)
        rho_map = np.full((n_v, n_r), np.nan, dtype=np.float64)

        for mask_vec, sel, r_min_arr, r_max_arr, k_lo_c, k_hi_c, has_grid, i0_lo, w_lo, i0_hi, w_hi in groups:
            counts = np.empty(len(r_min_arr), dtype=np.int16) if static_ablation else None
            r_sneff, r_swsum, r_rho, _, _ = _solve_weighted_best_static_group(
                h_pa, v_pa, w_t, mask_vec, r_bins_px, r_min_arr, r_max_arr,
                k_lo_c, k_hi_c, has_grid, i0_lo, w_lo, i0_hi, w_hi, all_pa_valid, n_r, tri, k_grid, counts
            )
            stat_neff_map[sel] = r_sneff
            stat_wsum_map[sel] = r_swsum
            rho_map[sel] = r_rho
            if static_ablation:
                extras["radius_min"][pa].T[sel] = r_min_arr
                extras["radius_max"][pa].T[sel] = r_max_arr
                extras["candidate_count"][pa].T[sel] = counts

        if static_ablation:
            timing[2] += perf_counter() - tick
            if near_zero:
                s_out_neff_map = np.where(nv > 0, 0., np.nan)
                s_out_wsum_map = s_out_neff_map
                stat_neff_map = s_out_neff_map
                stat_wsum_map = s_out_neff_map
                rho_map.fill(np.nan)
                for key in ("local_outward", "local_static", "local_diff"):
                    extras[key][pa] = s_out_neff_map.T
            extras["half_diff"][pa] = (s_out_neff_map - .5 * stat_neff_map).T

        d_neff[pa] = (s_out_neff_map - stat_neff_map).T.astype(np.float32)
        d_wsum[pa] = (s_out_wsum_map - stat_wsum_map).T.astype(np.float32)
        s_out_neff[pa] = s_out_neff_map.T.astype(np.float32)
        s_stat_neff[pa] = stat_neff_map.T.astype(np.float32)
        rho_opt[pa] = rho_map.T.astype(np.float32)
        n_valid_out[pa] = nv.T
        n_eff_out[pa] = n_eff_map.T.astype(np.float32)
        sum_w_out[pa] = sum_w_map.T.astype(np.float32)

    return {
        "d_neff": d_neff,
        "d_wsum": d_wsum,
        "s_out_neff": s_out_neff,
        "s_stat_neff": s_stat_neff,
        "rho_opt": rho_opt,
        "n_valid": n_valid_out,
        "n_eff": n_eff_out,
        "sum_w": sum_w_out,
        **extras,
        **({"ablation_timing": timing} if static_ablation else {}),
        "current_ev": vol_ev[t_idx].T.copy(),
        "current_val": vol_val[t_idx].T.copy(),
    }


def compute_d1f_polarity_pair(positive, negative, valid, radius, times, index,
                              window, velocities, rsun_px, tau_hours=3.):
    """Use identical trajectory geometry and eligibility groups for independent RET solves."""
    if positive.shape != negative.shape or positive.shape != valid.shape:
        raise ValueError("polarity inputs and validity must share a grid")
    shared = {}
    geometry = (valid, radius, times, index, window, velocities, rsun_px, tau_hours)
    p = compute_d1f_volumes_at_t(positive, *geometry, _shared_geometry=shared)
    n = compute_d1f_volumes_at_t(negative, *geometry, _shared_geometry=shared)
    return p, n
