#!/usr/bin/env python3
"""RET-D1-E: Best Static Hypothesis Competition Engine.

Implements matched-support Best Static Hypothesis Competition variants:
- D1-C: Baseline outward score S_out = sum(E_move) / sqrt(|I|)
- D1-D: Endpoint-constrained matched-support differential S_out - S_static(r_current)
- D1-E1: Global Best Static (max_{rho in R_valid} S_static(rho | I))
- D1-E2: Trajectory-range Best Static (max_{rho in [min r_i, max r_i]} S_static(rho | I))
- D1-E3: Historical-only Trajectory-range Best Static (using I^- = I \\ {t_cur})
         plus D1-D_hist diagnostic on I^-.

All competing static candidates are evaluated on the exact same temporal support
mask I (or I^-) as the outward hypothesis, with identical linear interpolation,
normalization (1 / sqrt(|I|)), and validity masks. If no static candidate in the
search domain is valid across all timestamps in I (or I^-), the hypothesis is
marked invalid (NaN) rather than substituting zero.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


def _build_range_max_tables(
    scores_k: np.ndarray,
    elig_k: np.ndarray,
    tri: np.ndarray,
    k_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds exact O(1) lookup tables for max_{k0 <= k <= k1} scores_k[k] over eligible k."""
    masked = np.where(elig_k, scores_k, -np.inf)
    mat = np.where(tri, masked[None, :], -np.inf)
    rmax_val = np.maximum.accumulate(mat, axis=1)
    idx_mat = np.where((mat == rmax_val) & (rmax_val > -1e30), k_grid, -1)
    rmax_idx = np.maximum.accumulate(idx_mat, axis=1)
    return rmax_val, rmax_idx


def _eval_static_at_continuous_r(
    h_sub: np.ndarray,
    v_sub: np.ndarray,
    r_vals: np.ndarray,
    r0: float,
    dr: float,
    n_r: int,
    denom: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluates matched-support static score and eligibility at arbitrary radii r_vals.

    Args:
        h_sub: (|I|, n_r) evidence for selected timestamps I.
        v_sub: (|I|, n_r) validity (float32 0/1) for selected timestamps I.
        r_vals: (N,) array of candidate radii in px.

    Returns:
        scores: (N,) float64 scores (NaN where ineligible).
        elig: (N,) bool eligibility (valid at all i in I).
    """
    in_fov = (r_vals >= r0) & (r_vals <= r0 + dr * (n_r - 1))
    idx_f = (r_vals - r0) / dr
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
    w = np.clip(idx_f - i0, 0.0, 1.0)

    ev_interp = (1.0 - w[None, :]) * h_sub[:, i0] + w[None, :] * h_sub[:, i0 + 1]
    val_interp = ((1.0 - w[None, :]) * v_sub[:, i0] + w[None, :] * v_sub[:, i0 + 1]) >= 0.5
    elig = in_fov & np.all(val_interp, axis=0)
    scores = np.where(elig, np.sum(ev_interp, axis=0, dtype=np.float64) / denom, np.nan)
    return scores, elig


def _solve_best_static_for_mask_group(
    h_pa: np.ndarray,
    v_pa: np.ndarray,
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
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Solves exact E1 (global) and E2/E3 (trajectory-range) best static for a support mask I."""
    n_sup = int(np.sum(mask_vec))
    q_len = len(r_min_arr)
    if n_sup == 0:
        return (
            np.nan,
            np.nan,
            np.full(q_len, np.nan, dtype=np.float64),
            np.full(q_len, np.nan, dtype=np.float64),
        )

    denom = np.sqrt(float(n_sup))
    h_sub = h_pa[mask_vec, :]  # (n_sup, n_r)
    scores_k = np.sum(h_sub, axis=0, dtype=np.float64) / denom  # (n_r,)

    if all_pa_valid:
        elig_k = np.ones(n_r, dtype=bool)
        best_k = int(np.argmax(scores_k))
        e1_s = float(scores_k[best_k])
        e1_rho = float(r_bins_px[best_k])
    else:
        v_sub = v_pa[mask_vec, :]  # (n_sup, n_r)
        elig_k = np.all(v_sub >= 0.5, axis=0)
        if np.any(elig_k):
            masked_k = np.where(elig_k, scores_k, -np.inf)
            best_k = int(np.argmax(masked_k))
            e1_s = float(scores_k[best_k])
            e1_rho = float(r_bins_px[best_k])
        else:
            e1_s = np.nan
            e1_rho = np.nan

    rmax_val, rmax_idx = _build_range_max_tables(scores_k, elig_k, tri, k_grid)

    grid_best_s = np.where(has_grid, rmax_val[k_lo_c, k_hi_c], -np.inf)
    grid_best_k = np.where(has_grid, rmax_idx[k_lo_c, k_hi_c], -1)
    grid_best_rho = np.where(grid_best_k >= 0, r_bins_px[np.maximum(grid_best_k, 0)], np.nan)

    # Endpoint evaluations via 1D linear combination of scores_k
    s_lo = (1.0 - w_lo) * scores_k[i0_lo] + w_lo * scores_k[i0_lo + 1]
    s_hi = (1.0 - w_hi) * scores_k[i0_hi] + w_hi * scores_k[i0_hi + 1]
    if all_pa_valid:
        elig_lo = np.ones(q_len, dtype=bool)
        elig_hi = np.ones(q_len, dtype=bool)
    else:
        elig_lo = np.all(((1.0 - w_lo[None, :]) * v_sub[:, i0_lo] + w_lo[None, :] * v_sub[:, i0_lo + 1]) >= 0.5, axis=0)
        elig_hi = np.all(((1.0 - w_hi[None, :]) * v_sub[:, i0_hi] + w_hi[None, :] * v_sub[:, i0_hi + 1]) >= 0.5, axis=0)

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
    range_s = np.where(valid_any, best_s, np.nan)
    range_rho = np.where(valid_any, best_rho, np.nan)
    return e1_s, e1_rho, range_s, range_rho


def compute_d1e_volumes_at_t(
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_bins_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    v_grid_kms: np.ndarray,
    rsun_px: float,
) -> Dict[str, np.ndarray]:
    """Computes D1-C, D1-D, D1-E1, D1-E2, and D1-E3 score volumes at t_idx.

    Returns dict of (360, n_r, n_v) float32/int16 arrays plus current_ev/current_val.
    """
    n_t, n_r, n_pa = vol_ev.shape
    n_v = len(v_grid_kms)
    n_m = len(win_indices)
    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)

    t_cur = float(ts_unix_utc[t_idx])
    dt_sec = (ts_unix_utc[win_indices] - t_cur).astype(np.float64)
    v_px_s = kms_to_px_per_sec(v_grid_kms.astype(np.float64), rsun_px)

    # Identify current observation position inside win_indices (if present)
    is_cur_mask = win_indices == t_idx
    hist_mask_base = ~is_cur_mask  # (M,)

    r_traj = (
        r_bins_px[None, :, None].astype(np.float64)
        + v_px_s[:, None, None] * dt_sec[None, None, :]
    )  # (V, n_r, M)
    in_fov = (r_traj >= r0) & (r_traj <= r1)
    idx_f = (r_traj - r0) / dr
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
    w = np.clip((idx_f - i0).astype(np.float32), 0.0, 1.0)
    m_idx = np.arange(n_m, dtype=np.int32)[None, None, :]

    # Output arrays: shape (n_pa, n_r, n_v)
    shape_out = (n_pa, n_r, n_v)
    d1c = np.full(shape_out, np.nan, dtype=np.float32)
    n_valid_out = np.zeros(shape_out, dtype=np.int16)

    d1d = np.full(shape_out, np.nan, dtype=np.float32)
    d1d_nc = np.zeros(shape_out, dtype=np.int16)

    e1 = np.full(shape_out, np.nan, dtype=np.float32)
    e1_s_static = np.full(shape_out, np.nan, dtype=np.float32)
    e1_rho_opt = np.full(shape_out, np.nan, dtype=np.float32)

    e2 = np.full(shape_out, np.nan, dtype=np.float32)
    e2_s_static = np.full(shape_out, np.nan, dtype=np.float32)
    e2_rho_opt = np.full(shape_out, np.nan, dtype=np.float32)

    e3 = np.full(shape_out, np.nan, dtype=np.float32)
    e3_s_out_hist = np.full(shape_out, np.nan, dtype=np.float32)
    e3_s_static = np.full(shape_out, np.nan, dtype=np.float32)
    e3_rho_opt = np.full(shape_out, np.nan, dtype=np.float32)
    e3_n_hist = np.zeros(shape_out, dtype=np.int16)
    d1d_hist = np.full(shape_out, np.nan, dtype=np.float32)

    h_win = vol_ev[win_indices].astype(np.float32)   # (M, n_r, n_pa)
    v_win = vol_val[win_indices].astype(np.float32)  # (M, n_r, n_pa)
    pow2 = (1 << np.arange(n_m, dtype=np.int32))     # bitmask weights (M <= 30)
    tri = np.triu(np.ones((n_r, n_r), dtype=bool))
    k_grid = np.arange(n_r, dtype=np.int32)[None, :]

    def _precompute_groups(mask_bool_3d: np.ndarray):
        m_int_2d = np.sum(mask_bool_3d.astype(np.int32) * pow2[None, None, :], axis=2)
        uniq_m, inv_m = np.unique(m_int_2d, return_inverse=True)
        inv_2d = inv_m.reshape(n_v, n_r)
        groups = []
        tol = 1e-9
        for uid, m_int in enumerate(uniq_m):
            if m_int == 0:
                continue
            m_vec = (m_int & pow2) > 0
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

    fov_groups = _precompute_groups(in_fov)
    fov_hist_groups = _precompute_groups(in_fov & hist_mask_base[None, None, :])
    pa_groups_cache: Dict[bytes, Tuple[Any, Any, np.ndarray]] = {}

    for pa in range(n_pa):
        h_pa = h_win[:, :, pa]  # (M, n_r)
        v_pa = v_win[:, :, pa]  # (M, n_r)
        all_pa_valid = bool(np.all(v_pa >= 0.5))

        ev_move = (1.0 - w) * h_pa[m_idx, i0] + w * h_pa[m_idx, i0 + 1]  # (V, n_r, M)
        if all_pa_valid:
            valid_move = in_fov
            val_stat_cur = np.ones((1, n_r, n_m), dtype=bool)
            groups = fov_groups
            groups_h = fov_hist_groups
        else:
            v_key = (v_pa >= 0.5).tobytes()
            if v_key in pa_groups_cache:
                groups, groups_h, valid_move = pa_groups_cache[v_key]
            else:
                val_move_i = ((1.0 - w) * v_pa[m_idx, i0] + w * v_pa[m_idx, i0 + 1]) >= 0.5
                valid_move = in_fov & val_move_i  # (V, n_r, M)
                groups = _precompute_groups(valid_move)
                groups_h = _precompute_groups(valid_move & hist_mask_base[None, None, :])
                pa_groups_cache[v_key] = (groups, groups_h, valid_move)
            val_stat_cur = (v_pa.T[None, :, :]) >= 0.5

        # Static at r_current: (1, n_r, M)
        ev_stat_cur = h_pa.T[None, :, :]

        # D1-C
        nv = np.sum(valid_move, axis=2, dtype=np.int16)  # (V, n_r)
        sum_e = np.sum(np.where(valid_move, ev_move, 0.0), axis=2, dtype=np.float64)
        s_out = np.where(nv > 0, sum_e / np.sqrt(np.maximum(nv, 1)), np.nan)
        d1c[pa] = s_out.T.astype(np.float32)
        n_valid_out[pa] = nv.T

        # D1-D (matched-support endpoint-constrained)
        common = valid_move & val_stat_cur
        nc = np.sum(common, axis=2, dtype=np.int16)
        sum_d = np.sum(np.where(common, ev_move - ev_stat_cur, 0.0), axis=2, dtype=np.float64)
        d1d[pa] = np.where(nc > 0, sum_d / np.sqrt(np.maximum(nc, 1)), np.nan).T.astype(np.float32)
        d1d_nc[pa] = nc.T

        # Historical-only D1-D diagnostic
        common_h = common & hist_mask_base[None, None, :]
        nch = np.sum(common_h, axis=2, dtype=np.int16)
        sum_dh = np.sum(np.where(common_h, ev_move - ev_stat_cur, 0.0), axis=2, dtype=np.float64)
        d1d_hist[pa] = np.where(nch > 0, sum_dh / np.sqrt(np.maximum(nch, 1)), np.nan).T.astype(np.float32)

        # Group by unique temporal support bitmask I for E1 & E2
        e1_s_map = np.full((n_v, n_r), np.nan, dtype=np.float64)
        e1_rho_map = np.full((n_v, n_r), np.nan, dtype=np.float64)
        e2_s_map = np.full((n_v, n_r), np.nan, dtype=np.float64)
        e2_rho_map = np.full((n_v, n_r), np.nan, dtype=np.float64)

        for mask_vec, sel, r_min_arr, r_max_arr, k_lo_c, k_hi_c, has_grid, i0_lo, w_lo, i0_hi, w_hi in groups:
            g_s, g_rho, r_s, r_rho = _solve_best_static_for_mask_group(
                h_pa, v_pa, mask_vec, r_bins_px, r_min_arr, r_max_arr,
                k_lo_c, k_hi_c, has_grid, i0_lo, w_lo, i0_hi, w_hi, all_pa_valid, n_r, tri, k_grid
            )
            e1_s_map[sel] = g_s
            e1_rho_map[sel] = g_rho
            e2_s_map[sel] = r_s
            e2_rho_map[sel] = r_rho

        e1[pa] = (s_out - e1_s_map).T.astype(np.float32)
        e1_s_static[pa] = e1_s_map.T.astype(np.float32)
        e1_rho_opt[pa] = e1_rho_map.T.astype(np.float32)

        e2[pa] = (s_out - e2_s_map).T.astype(np.float32)
        e2_s_static[pa] = e2_s_map.T.astype(np.float32)
        e2_rho_opt[pa] = e2_rho_map.T.astype(np.float32)

        # E3: Historical-only (I^- = I \ {t_cur})
        valid_hist = valid_move & hist_mask_base[None, None, :]
        nh = np.sum(valid_hist, axis=2, dtype=np.int16)
        sum_eh = np.sum(np.where(valid_hist, ev_move, 0.0), axis=2, dtype=np.float64)
        s_out_h = np.where(nh > 0, sum_eh / np.sqrt(np.maximum(nh, 1)), np.nan)

        e3_s_map = np.full((n_v, n_r), np.nan, dtype=np.float64)
        e3_rho_map = np.full((n_v, n_r), np.nan, dtype=np.float64)

        for mask_vec, sel, r_min_arr, r_max_arr, k_lo_c, k_hi_c, has_grid, i0_lo, w_lo, i0_hi, w_hi in groups_h:
            _, _, r_s, r_rho = _solve_best_static_for_mask_group(
                h_pa, v_pa, mask_vec, r_bins_px, r_min_arr, r_max_arr,
                k_lo_c, k_hi_c, has_grid, i0_lo, w_lo, i0_hi, w_hi, all_pa_valid, n_r, tri, k_grid
            )
            e3_s_map[sel] = r_s
            e3_rho_map[sel] = r_rho

        e3[pa] = (s_out_h - e3_s_map).T.astype(np.float32)
        e3_s_out_hist[pa] = s_out_h.T.astype(np.float32)
        e3_s_static[pa] = e3_s_map.T.astype(np.float32)
        e3_rho_opt[pa] = e3_rho_map.T.astype(np.float32)
        e3_n_hist[pa] = nh.T

    return {
        "d1c": d1c,
        "n_valid": n_valid_out,
        "d1d": d1d,
        "d1d_nc": d1d_nc,
        "e1": e1,
        "e1_s_static": e1_s_static,
        "e1_rho_opt": e1_rho_opt,
        "e2": e2,
        "e2_s_static": e2_s_static,
        "e2_rho_opt": e2_rho_opt,
        "e3": e3,
        "e3_s_out_hist": e3_s_out_hist,
        "e3_s_static": e3_s_static,
        "e3_rho_opt": e3_rho_opt,
        "e3_n_hist": e3_n_hist,
        "d1d_hist": d1d_hist,
        "current_ev": vol_ev[t_idx].T.copy(),
        "current_val": vol_val[t_idx].T.copy(),
    }


def compute_d1e_projections(
    diff_vol: np.ndarray,
    n_count_vol: np.ndarray,
    current_val: np.ndarray,
    v_grid_kms: np.ndarray,
    r_bins_px: np.ndarray,
    s_static_vol: np.ndarray | None = None,
    rho_opt_vol: np.ndarray | None = None,
    d1d_vol: np.ndarray | None = None,
) -> Dict[str, np.ndarray]:
    """Computes continuous signed & positive projections with exact argmax provenance."""
    out_mask = v_grid_kms > 0.0
    out_indices = np.where(out_mask)[0]

    d_out = diff_vol[:, :, out_mask]
    nc_out = n_count_vol[:, :, out_mask]
    valid_cell = (nc_out > 0) & np.isfinite(d_out) & current_val[:, :, None]

    d_out_for_max = np.where(valid_cell, d_out, -1e9)
    best_v_rel = np.argmax(d_out_for_max, axis=2)  # (n_pa, n_r)
    any_valid_r = np.any(valid_cell, axis=2)

    p_d = np.where(any_valid_r, np.take_along_axis(d_out, best_v_rel[:, :, None], axis=2)[:, :, 0], np.nan).astype(np.float32)
    p_d_pos = np.where(any_valid_r, np.maximum(0.0, p_d), np.nan).astype(np.float32)
    p_d_v = np.where(any_valid_r, v_grid_kms[out_indices[best_v_rel]], np.nan).astype(np.float32)
    p_d_nc = np.where(any_valid_r, np.take_along_axis(nc_out, best_v_rel[:, :, None], axis=2)[:, :, 0], 0).astype(np.int16)

    out: Dict[str, np.ndarray] = {
        "p_d": p_d,
        "p_d_pos": p_d_pos,
        "p_d_v": p_d_v,
        "p_d_nc": p_d_nc,
    }

    if s_static_vol is not None:
        s_out_v = s_static_vol[:, :, out_mask]
        p_s_stat = np.where(any_valid_r, np.take_along_axis(s_out_v, best_v_rel[:, :, None], axis=2)[:, :, 0], np.nan).astype(np.float32)
        out["p_d_s_static"] = p_s_stat
    if rho_opt_vol is not None:
        rho_out_v = rho_opt_vol[:, :, out_mask]
        p_rho = np.where(any_valid_r, np.take_along_axis(rho_out_v, best_v_rel[:, :, None], axis=2)[:, :, 0], np.nan).astype(np.float32)
        out["p_d_rho_opt"] = p_rho
    if d1d_vol is not None:
        d1d_out_v = d1d_vol[:, :, out_mask]
        p_d1d_at_v = np.where(any_valid_r, np.take_along_axis(d1d_out_v, best_v_rel[:, :, None], axis=2)[:, :, 0], np.nan).astype(np.float32)
        out["p_d_diff_vs_d1d"] = (p_d - p_d1d_at_v).astype(np.float32)

    # PA-Velocity map P_Dv(PA, v) = max_r D(PA, r, v)
    valid_all = (n_count_vol > 0) & np.isfinite(diff_vol) & current_val[:, :, None]
    d_all_max = np.where(valid_all, diff_vol, -1e9)
    best_r_for_v = np.argmax(d_all_max, axis=1)
    any_v_for_pa = np.any(valid_all, axis=1)
    out["p_dv"] = np.where(any_v_for_pa, np.take_along_axis(diff_vol, best_r_for_v[:, None, :], axis=1)[:, 0, :], np.nan).astype(np.float32)

    # Velocity-Radius map P_Dvr(v, r) = max_PA D(PA, r, v)
    best_pa_for_vr = np.argmax(d_all_max, axis=0)
    any_pa_for_vr = np.any(valid_all, axis=0)
    out["p_dvr"] = np.where(any_pa_for_vr, np.take_along_axis(diff_vol, best_pa_for_vr[None, :, :], axis=0)[0], np.nan).T.astype(np.float32)

    # Angular Differential Profile A_D(PA) = max_{r, v > 0} D(PA, r, v)
    p_d_for_max = np.where(any_valid_r, p_d, -1e9)
    best_r_idx = np.argmax(p_d_for_max, axis=1)
    any_pa_valid = np.any(any_valid_r, axis=1)
    out["a_d"] = np.where(any_pa_valid, np.take_along_axis(p_d, best_r_idx[:, None], axis=1)[:, 0], np.nan).astype(np.float32)
    out["a_d_r"] = np.where(any_pa_valid, r_bins_px[best_r_idx], np.nan).astype(np.float32)
    out["a_d_v"] = np.where(any_pa_valid, np.take_along_axis(p_d_v, best_r_idx[:, None], axis=1)[:, 0], np.nan).astype(np.float32)
    out["a_d_nc"] = np.where(any_pa_valid, np.take_along_axis(p_d_nc, best_r_idx[:, None], axis=1)[:, 0], 0).astype(np.int16)
    if s_static_vol is not None:
        out["a_d_s_static"] = np.where(any_pa_valid, np.take_along_axis(out["p_d_s_static"], best_r_idx[:, None], axis=1)[:, 0], np.nan).astype(np.float32)
    if rho_opt_vol is not None:
        out["a_d_rho_opt"] = np.where(any_pa_valid, np.take_along_axis(out["p_d_rho_opt"], best_r_idx[:, None], axis=1)[:, 0], np.nan).astype(np.float32)

    return out


def compute_d1e_reference_single(
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_bins_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    pa: int,
    r_current_px: float,
    v_kms: float,
    rsun_px: float,
) -> Dict[str, Any]:
    """Simple naive reference implementation for a single (pa, r_current, v) hypothesis.

    Used to verify numerical equivalence of the vectorized range-max engine and
    to extract detailed static score curves for target/failure diagnostics.
    """
    n_r = len(r_bins_px)
    r0, r1 = float(r_bins_px[0]), float(r_bins_px[-1])
    t_cur = float(ts_unix_utc[t_idx])
    v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))

    r_traj = np.array([r_current_px + v_px_s * (float(ts_unix_utc[fi]) - t_cur) for fi in win_indices], dtype=np.float64)
    ev_move = np.zeros(len(win_indices), dtype=np.float64)
    val_move = np.zeros(len(win_indices), dtype=bool)
    for m, fi in enumerate(win_indices):
        rm = r_traj[m]
        if r0 <= rm <= r1:
            vm = float(np.interp(rm, r_bins_px, vol_val[fi, :, pa].astype(np.float32))) >= 0.5
            if vm:
                val_move[m] = True
                ev_move[m] = float(np.interp(rm, r_bins_px, vol_ev[fi, :, pa]))

    n_sup = int(np.sum(val_move))
    s_out = float(np.sum(ev_move[val_move]) / np.sqrt(n_sup)) if n_sup > 0 else np.nan

    # Static curve over all grid points for support mask I
    static_curve_full = np.full(n_r, np.nan, dtype=np.float64)
    if n_sup > 0:
        sub_fi = win_indices[val_move]
        for k in range(n_r):
            if np.all(vol_val[sub_fi, k, pa]):
                static_curve_full[k] = float(np.sum(vol_ev[sub_fi, k, pa]) / np.sqrt(n_sup))

    # E1: Global best static over grid
    if np.any(np.isfinite(static_curve_full)):
        k_e1 = int(np.nanargmax(static_curve_full))
        e1_s_stat = float(static_curve_full[k_e1])
        e1_rho = float(r_bins_px[k_e1])
        e1_val = s_out - e1_s_stat
    else:
        e1_s_stat, e1_rho, e1_val = np.nan, np.nan, np.nan

    # E2: Trajectory-range best static over grid knots in [r_min, r_max] + r_traj[val_move]
    if n_sup > 0:
        r_min, r_max = float(np.min(r_traj[val_move])), float(np.max(r_traj[val_move]))
        cands = list(r_bins_px[(r_bins_px >= r_min - 1e-9) & (r_bins_px <= r_max + 1e-9)]) + [r_min, r_max]
        best_s, best_rho = -np.inf, np.nan
        sub_fi = win_indices[val_move]
        for rho in cands:
            if all(float(np.interp(rho, r_bins_px, vol_val[fi, :, pa].astype(np.float32))) >= 0.5 for fi in sub_fi):
                sc = float(np.sum([np.interp(rho, r_bins_px, vol_ev[fi, :, pa]) for fi in sub_fi]) / np.sqrt(n_sup))
                if sc > best_s:
                    best_s, best_rho = sc, float(rho)
        if np.isfinite(best_s) and best_s > -1e30:
            e2_s_stat, e2_rho, e2_val = best_s, best_rho, s_out - best_s
        else:
            e2_s_stat, e2_rho, e2_val = np.nan, np.nan, np.nan
    else:
        r_min, r_max = np.nan, np.nan
        e2_s_stat, e2_rho, e2_val = np.nan, np.nan, np.nan

    # E3: Historical-only
    val_hist = val_move & (win_indices != t_idx)
    n_hist = int(np.sum(val_hist))
    s_out_hist = float(np.sum(ev_move[val_hist]) / np.sqrt(n_hist)) if n_hist > 0 else np.nan
    if n_hist > 0:
        rh_min, rh_max = float(np.min(r_traj[val_hist])), float(np.max(r_traj[val_hist]))
        cands_h = list(r_bins_px[(r_bins_px >= rh_min - 1e-9) & (r_bins_px <= rh_max + 1e-9)]) + [rh_min, rh_max]
        best_sh, best_rhoh = -np.inf, np.nan
        sub_fih = win_indices[val_hist]
        for rho in cands_h:
            if all(float(np.interp(rho, r_bins_px, vol_val[fi, :, pa].astype(np.float32))) >= 0.5 for fi in sub_fih):
                sc = float(np.sum([np.interp(rho, r_bins_px, vol_ev[fi, :, pa]) for fi in sub_fih]) / np.sqrt(n_hist))
                if sc > best_sh:
                    best_sh, best_rhoh = sc, float(rho)
        if np.isfinite(best_sh) and best_sh > -1e30:
            e3_s_stat, e3_rho, e3_val = best_sh, best_rhoh, s_out_hist - best_sh
        else:
            e3_s_stat, e3_rho, e3_val = np.nan, np.nan, np.nan
    else:
        rh_min, rh_max = np.nan, np.nan
        e3_s_stat, e3_rho, e3_val = np.nan, np.nan, np.nan

    return {
        "r_traj": r_traj,
        "val_move": val_move,
        "n_valid": n_sup,
        "s_out": s_out,
        "static_curve_full": static_curve_full,
        "e1": e1_val, "e1_s_static": e1_s_stat, "e1_rho_opt": e1_rho,
        "e2": e2_val, "e2_s_static": e2_s_stat, "e2_rho_opt": e2_rho, "r_path": (r_min, r_max),
        "e3": e3_val, "e3_s_out_hist": s_out_hist, "e3_s_static": e3_s_stat, "e3_rho_opt": e3_rho,
        "e3_n_hist": n_hist, "r_path_hist": (rh_min, rh_max),
    }
