"""Segmented Maximum Static engine (radial F1-F4 and temporal F5-F7, A=signed, B=positive) for RET-D40-F."""
from __future__ import annotations

import math
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import numpy as np
from numba import njit

from experiments.ret_tracking.d1_score_volume_engine import kms_to_px_per_sec
from experiments.ret_tracking.d1f_temporal_decay_engine import _build_range_max_tables
from experiments.ret_tracking.d40d_static import _prepare_dt_geometry

RESIDUAL_EPS = 1e-4

PRIMARY_MODES = (
    "F0",
    "F1-A", "F1-B",
    "F2-A", "F2-B",
    "F3-A", "F3-B",
    "F4-A", "F4-B",
    "F5-A", "F5-B",
    "F6-A", "F6-B",
    "F7-A", "F7-B",
)

MODE_LABELS = {
    "F0": "Original Global Maximum Static (E0 / D0)",
    "F1-A": "2 Radial Intervals, Signed Aggregation",
    "F1-B": "2 Radial Intervals, Positive Aggregation",
    "F2-A": "3 Radial Intervals, Signed Aggregation",
    "F2-B": "3 Radial Intervals, Positive Aggregation",
    "F3-A": "5 Radial Intervals, Signed Aggregation",
    "F3-B": "5 Radial Intervals, Positive Aggregation",
    "F4-A": "10 Radial Intervals, Signed Aggregation",
    "F4-B": "10 Radial Intervals, Positive Aggregation",
    "F5-A": "2-Obs Temporal Groups, Signed Aggregation",
    "F5-B": "2-Obs Temporal Groups, Positive Aggregation",
    "F6-A": "3-Obs Temporal Groups, Signed Aggregation",
    "F6-B": "3-Obs Temporal Groups, Positive Aggregation",
    "F7-A": "4-Obs Temporal Groups, Signed Aggregation",
    "F7-B": "4-Obs Temporal Groups, Positive Aggregation",
}

MODE_SPECS = {
    "F0": ("global", 0, "A"),
    "F1-A": ("radial", 2, "A"), "F1-B": ("radial", 2, "B"),
    "F2-A": ("radial", 3, "A"), "F2-B": ("radial", 3, "B"),
    "F3-A": ("radial", 5, "A"), "F3-B": ("radial", 5, "B"),
    "F4-A": ("radial", 10, "A"), "F4-B": ("radial", 10, "B"),
    "F5-A": ("temporal", 2, "A"), "F5-B": ("temporal", 2, "B"),
    "F6-A": ("temporal", 3, "A"), "F6-B": ("temporal", 3, "B"),
    "F7-A": ("temporal", 4, "A"), "F7-B": ("temporal", 4, "B"),
}


def make_radial_edges(r_bins_px: np.ndarray, k_intervals: int, offset_frac: float = 0.0) -> np.ndarray:
    """Construct exact deterministic partition edges covering [r0, r1] without gaps or overlap."""
    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    if offset_frac == 0.0:
        return np.linspace(r0, r1, int(k_intervals) + 1, dtype=np.float64)
    step = (r1 - r0) / float(k_intervals)
    interior = np.arange(r0 + offset_frac * step, r1 - 1e-9, step, dtype=np.float64)
    return np.concatenate((np.array([r0], dtype=np.float64), interior, np.array([r1], dtype=np.float64)))


def assign_radial_interval(r_vals: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Assign each radius in [edges[0], edges[-1]] to half-open [e_k, e_{k+1}), closed on last."""
    n_iv = len(edges) - 1
    if n_iv == 1:
        return np.zeros(r_vals.shape, dtype=np.int16)
    idx = np.searchsorted(edges[1:-1], r_vals, side="right").astype(np.int16)
    return np.clip(idx, 0, n_iv - 1)


@njit(cache=True)
def _eval_group_num_and_rho(
    subset_mask: np.int64,
    w_all: np.ndarray,
    h_pa: np.ndarray,
    v_pa: np.ndarray,
    r_bins_px: np.ndarray,
    j_lo: int,
    j_hi: int,
    check_r_lo: float,
    check_r_hi: float,
    check_endpoints: bool,
    r0: float,
    dr: float,
    n_r: int,
    mult_weights: np.ndarray,
    use_mult: bool,
    extra_radii: np.ndarray,
    n_extra: int,
) -> Tuple[float, float]:
    """Compute exact matched-support Static numerator M_k and selected radius rho_k for one subset mask."""
    n_t = len(w_all)
    w_tot = 0.0
    t_first = -1
    t_last = -1
    for t in range(n_t):
        if (subset_mask >> t) & 1:
            wt = w_all[t] * mult_weights[t] if use_mult else w_all[t]
            w_tot += wt
            if t_first < 0:
                t_first = t
            t_last = t

    if w_tot <= 0.0 or t_first < 0:
        return math.nan, math.nan

    best_s = -math.inf
    best_rho = math.nan
    if j_lo <= j_hi and j_hi >= 0 and j_lo < n_r:
        jl = 0 if j_lo < 0 else j_lo
        jh = n_r - 1 if j_hi >= n_r else j_hi
        for j in range(jl, jh + 1):
            s_j = 0.0
            ok_j = True
            for t in range(t_first, t_last + 1):
                if (subset_mask >> t) & 1:
                    if v_pa[t, j] < 0.5 or not math.isfinite(h_pa[t, j]):
                        ok_j = False
                        break
                    wt = w_all[t] * mult_weights[t] if use_mult else w_all[t]
                    s_j += wt * float(h_pa[t, j])
            if ok_j and s_j > best_s:
                best_s = s_j
                best_rho = float(r_bins_px[j])

    if check_endpoints:
        for rr in (check_r_lo, check_r_hi):
            idx_f = (rr - r0) / dr
            i0 = int(math.floor(idx_f))
            if i0 < 0:
                i0 = 0
            elif i0 > n_r - 2:
                i0 = n_r - 2
            al = idx_f - float(i0)
            if al < 0.0:
                al = 0.0
            elif al > 1.0:
                al = 1.0
            ok_pt = True
            s_pt = 0.0
            for t in range(n_t):
                if (subset_mask >> t) & 1:
                    vt = (1.0 - al) * float(v_pa[t, i0]) + al * float(v_pa[t, i0 + 1])
                    if vt < 0.5 or not (math.isfinite(h_pa[t, i0]) and math.isfinite(h_pa[t, i0 + 1])):
                        ok_pt = False
                        break
                    wt = w_all[t] * mult_weights[t] if use_mult else w_all[t]
                    ht = (1.0 - al) * float(h_pa[t, i0]) + al * float(h_pa[t, i0 + 1])
                    s_pt += wt * ht
            if ok_pt and s_pt > best_s:
                best_s = s_pt
                best_rho = rr

    if n_extra > 0:
        for ei in range(n_extra):
            rr = extra_radii[ei]
            idx_f = (rr - r0) / dr
            i0 = int(math.floor(idx_f))
            if i0 < 0:
                i0 = 0
            elif i0 > n_r - 2:
                i0 = n_r - 2
            al = idx_f - float(i0)
            if al < 0.0:
                al = 0.0
            elif al > 1.0:
                al = 1.0
            ok_pt = True
            s_pt = 0.0
            for t in range(n_t):
                if (subset_mask >> t) & 1:
                    vt = (1.0 - al) * float(v_pa[t, i0]) + al * float(v_pa[t, i0 + 1])
                    if vt < 0.5 or not (math.isfinite(h_pa[t, i0]) and math.isfinite(h_pa[t, i0 + 1])):
                        ok_pt = False
                        break
                    wt = w_all[t] * mult_weights[t] if use_mult else w_all[t]
                    ht = (1.0 - al) * float(h_pa[t, i0]) + al * float(h_pa[t, i0 + 1])
                    s_pt += wt * ht
            if ok_pt and s_pt > best_s:
                best_s = s_pt
                best_rho = rr

    if best_s <= -1e30:
        return math.nan, math.nan
    return best_s, best_rho


@njit(cache=True)
def _eval_group_from_cache(
    slot: int,
    cache_wtot: np.ndarray,
    cache_wsum: np.ndarray,
    cache_elig: np.ndarray,
    subset_mask: np.int64,
    w_all: np.ndarray,
    h_pa: np.ndarray,
    v_pa: np.ndarray,
    r_bins_px: np.ndarray,
    j_lo: int,
    j_hi: int,
    check_r_lo: float,
    check_r_hi: float,
    check_endpoints: bool,
    r0: float,
    dr: float,
    n_r: int,
    extra_radii: np.ndarray,
    n_extra: int,
) -> Tuple[float, float]:
    if cache_wtot[slot] <= 0.0:
        return math.nan, math.nan
    best_s = -math.inf
    best_rho = math.nan
    if j_lo <= j_hi and j_hi >= 0 and j_lo < n_r:
        jl = 0 if j_lo < 0 else j_lo
        jh = n_r - 1 if j_hi >= n_r else j_hi
        for j in range(jl, jh + 1):
            if cache_elig[slot, j] and cache_wsum[slot, j] > best_s:
                best_s = cache_wsum[slot, j]
                best_rho = float(r_bins_px[j])

    n_t = len(w_all)
    if check_endpoints:
        for rr in (check_r_lo, check_r_hi):
            idx_f = (rr - r0) / dr
            i0 = int(math.floor(idx_f))
            if i0 < 0:
                i0 = 0
            elif i0 > n_r - 2:
                i0 = n_r - 2
            al = idx_f - float(i0)
            if al < 0.0:
                al = 0.0
            elif al > 1.0:
                al = 1.0
            ok_pt = True
            s_pt = 0.0
            for t in range(n_t):
                if (subset_mask >> t) & 1:
                    vt = (1.0 - al) * float(v_pa[t, i0]) + al * float(v_pa[t, i0 + 1])
                    if vt < 0.5 or not (math.isfinite(h_pa[t, i0]) and math.isfinite(h_pa[t, i0 + 1])):
                        ok_pt = False
                        break
                    ht = (1.0 - al) * float(h_pa[t, i0]) + al * float(h_pa[t, i0 + 1])
                    s_pt += w_all[t] * ht
            if ok_pt and s_pt > best_s:
                best_s = s_pt
                best_rho = rr

    if n_extra > 0:
        for ei in range(n_extra):
            rr = extra_radii[ei]
            idx_f = (rr - r0) / dr
            i0 = int(math.floor(idx_f))
            if i0 < 0:
                i0 = 0
            elif i0 > n_r - 2:
                i0 = n_r - 2
            al = idx_f - float(i0)
            if al < 0.0:
                al = 0.0
            elif al > 1.0:
                al = 1.0
            ok_pt = True
            s_pt = 0.0
            for t in range(n_t):
                if (subset_mask >> t) & 1:
                    vt = (1.0 - al) * float(v_pa[t, i0]) + al * float(v_pa[t, i0 + 1])
                    if vt < 0.5 or not (math.isfinite(h_pa[t, i0]) and math.isfinite(h_pa[t, i0 + 1])):
                        ok_pt = False
                        break
                    ht = (1.0 - al) * float(h_pa[t, i0]) + al * float(h_pa[t, i0 + 1])
                    s_pt += w_all[t] * ht
            if ok_pt and s_pt > best_s:
                best_s = s_pt
                best_rho = rr

    if best_s <= -1e30:
        return math.nan, math.nan
    return best_s, best_rho


@njit(cache=True)
def _pa_segmented_scores_kernel(
    ev_out: np.ndarray,
    val_out: np.ndarray,
    r_traj: np.ndarray,
    w_all: np.ndarray,
    h_pa: np.ndarray,
    v_pa: np.ndarray,
    r_bins_px: np.ndarray,
    r0: float,
    dr: float,
    is_first: bool,
    mode_kind: int,
    group_param: int,
    rad_edges: np.ndarray,
    rad_j_lo: np.ndarray,
    rad_j_hi: np.ndarray,
    radial_domain_mode: int,
    temporal_backward: bool,
    overlapping_pairs: bool,
    per_segment_norm: bool,
):
    """Evaluate all N_c = N_v * N_r hypotheses in one PA row for one partition configuration.

    mode_kind: 0=global, 1=radial, 2=temporal
    radial_domain_mode: 0=native_interval, 1=native_plus_samples, 2=traj_span_in_interval
    Returns tuples per (c): valid_hyp, s_outward_full, s_signed, s_positive, stat_sum_a_norm, stat_sum_b_norm,
    n_valid, n_eff, n_groups, singleton_cnt, empty_cand_cnt, cur_group_pos, cur_group_signed, hist_pos_norm, max_m_norm.
    """
    n_t, n_c = ev_out.shape
    n_r = len(r_bins_px)
    n_iv = len(rad_edges) - 1
    c_coeff = 0.5 if is_first else 1.0
    tol = 1e-9

    out_valid = np.zeros(n_c, dtype=np.bool_)
    out_o = np.full(n_c, math.nan, dtype=np.float64)
    out_sa = np.full(n_c, math.nan, dtype=np.float64)
    out_sb = np.full(n_c, math.nan, dtype=np.float64)
    out_stat_a = np.full(n_c, math.nan, dtype=np.float64)
    out_nv = np.zeros(n_c, dtype=np.int16)
    out_neff = np.zeros(n_c, dtype=np.float64)
    out_ngrp = np.zeros(n_c, dtype=np.int16)
    out_sng = np.zeros(n_c, dtype=np.int16)
    out_empty_dom = np.zeros(n_c, dtype=np.int16)
    out_cur_sig = np.full(n_c, math.nan, dtype=np.float64)
    out_hist_pos = np.full(n_c, math.nan, dtype=np.float64)

    t_valid_idx = np.empty(n_t, dtype=np.int32)
    dummy_mult = np.ones(n_t, dtype=np.float64)
    mult_w = np.ones(n_t, dtype=np.float64)
    dummy_extra = np.empty(1, dtype=np.float64)
    grp_radii = np.empty(n_t, dtype=np.float64)

    max_cache = 128
    cache_masks = np.empty(max_cache, dtype=np.int64)
    cache_wsum = np.zeros((max_cache, n_r), dtype=np.float64)
    cache_elig = np.ones((max_cache, n_r), dtype=np.bool_)
    cache_wtot = np.zeros(max_cache, dtype=np.float64)
    cache_n = 0
    rad_iv_done = np.zeros((max_cache, n_iv if n_iv > 0 else 1), dtype=np.bool_)
    rad_iv_mk = np.empty((max_cache, n_iv if n_iv > 0 else 1), dtype=np.float64)

    for c in range(n_c):
        nv = 0
        sw = 0.0
        sw2 = 0.0
        u_tot = 0.0
        for t in range(n_t):
            if val_out[t, c] and math.isfinite(ev_out[t, c]):
                t_valid_idx[nv] = t
                nv += 1
                wt = w_all[t]
                sw += wt
                sw2 += wt * wt
                u_tot += wt * ev_out[t, c]
        out_nv[c] = nv
        if nv == 0 or sw2 <= 0.0:
            continue
        neff = (sw * sw) / sw2
        denom = math.sqrt(neff)
        out_neff[c] = neff
        out_o[c] = u_tot / denom

        sum_d = 0.0
        sum_dp = 0.0
        sum_m = 0.0
        ngrp = 0
        nsng = 0
        n_empty = 0
        hyp_ok = True
        cur_grp_sig = 0.0
        hist_pos_sum = 0.0
        last_t = t_valid_idx[nv - 1]

        if mode_kind == 0:
            # Global (1 full group)
            msk = np.int64(0)
            r_mn = 1e30
            r_mx = -1e30
            for idx_k in range(nv):
                t = t_valid_idx[idx_k]
                msk |= (np.int64(1) << t)
                rt = r_traj[t, c]
                if rt < r_mn:
                    r_mn = rt
                if rt > r_mx:
                    r_mx = rt
            jl = int(math.ceil((r_mn - r0 - tol) / dr))
            jh = int(math.floor((r_mx - r0 + tol) / dr))
            slot = -1
            for ci in range(cache_n):
                if cache_masks[ci] == msk:
                    slot = ci
                    break
            if slot < 0 and cache_n < max_cache:
                slot = cache_n
                cache_n += 1
                cache_masks[slot] = msk
                wt_sum = 0.0
                for j in range(n_r):
                    cache_wsum[slot, j] = 0.0
                    cache_elig[slot, j] = True
                for t in range(n_t):
                    if (msk >> t) & 1:
                        wt_t = w_all[t]
                        wt_sum += wt_t
                        for j in range(n_r):
                            if v_pa[t, j] < 0.5 or not math.isfinite(h_pa[t, j]):
                                cache_elig[slot, j] = False
                            else:
                                cache_wsum[slot, j] += wt_t * float(h_pa[t, j])
                cache_wtot[slot] = wt_sum
            if slot >= 0:
                mk, _ = _eval_group_from_cache(
                    slot, cache_wtot, cache_wsum, cache_elig, msk, w_all, h_pa, v_pa, r_bins_px, jl, jh, r_mn, r_mx, True, r0, dr, n_r, dummy_extra, 0
                )
            else:
                mk, _ = _eval_group_num_and_rho(
                    msk, w_all, h_pa, v_pa, r_bins_px, jl, jh, r_mn, r_mx, True, r0, dr, n_r, dummy_mult, False, dummy_extra, 0
                )
            if math.isnan(mk):
                hyp_ok = False
                n_empty += 1
            else:
                ngrp = 1
                if nv == 1:
                    nsng = 1
                o_seg = u_tot / denom
                m_seg = mk / denom
                dk_norm = o_seg - c_coeff * m_seg
                sum_d = dk_norm * denom
                sum_dp = dk_norm * denom if dk_norm > 0.0 else 0.0
                sum_m = mk
                cur_grp_sig = dk_norm
        elif mode_kind == 1:
            # Fixed radial intervals
            for iv in range(n_iv):
                e_lo = rad_edges[iv]
                e_hi = rad_edges[iv + 1]
                msk = np.int64(0)
                uk = 0.0
                cnt_g = 0
                sw_g = 0.0
                sw2_g = 0.0
                r_mn = 1e30
                r_mx = -1e30
                has_cur = False
                for idx_k in range(nv):
                    t = t_valid_idx[idx_k]
                    rt = r_traj[t, c]
                    in_iv = (rt >= e_lo) and ((rt <= e_hi) if iv == (n_iv - 1) else (rt < e_hi))
                    if in_iv:
                        msk |= (np.int64(1) << t)
                        wt = w_all[t]
                        uk += wt * ev_out[t, c]
                        sw_g += wt
                        sw2_g += wt * wt
                        grp_radii[cnt_g] = rt
                        cnt_g += 1
                        if rt < r_mn:
                            r_mn = rt
                        if rt > r_mx:
                            r_mx = rt
                        if t == last_t:
                            has_cur = True
                if cnt_g == 0:
                    continue
                ngrp += 1
                if cnt_g == 1:
                    nsng += 1

                slot = -1
                for ci in range(cache_n):
                    if cache_masks[ci] == msk:
                        slot = ci
                        break
                if slot < 0 and cache_n < max_cache:
                    slot = cache_n
                    cache_n += 1
                    cache_masks[slot] = msk
                    wt_sum = 0.0
                    for j in range(n_r):
                        cache_wsum[slot, j] = 0.0
                        cache_elig[slot, j] = True
                    for t in range(n_t):
                        if (msk >> t) & 1:
                            wt_t = w_all[t]
                            wt_sum += wt_t
                            for j in range(n_r):
                                if v_pa[t, j] < 0.5 or not math.isfinite(h_pa[t, j]):
                                    cache_elig[slot, j] = False
                                else:
                                    cache_wsum[slot, j] += wt_t * float(h_pa[t, j])
                    cache_wtot[slot] = wt_sum

                if radial_domain_mode == 0:
                    if slot >= 0 and rad_iv_done[slot, iv]:
                        mk = rad_iv_mk[slot, iv]
                    else:
                        jl = rad_j_lo[iv]
                        jh = rad_j_hi[iv]
                        if slot >= 0:
                            mk, _ = _eval_group_from_cache(
                                slot, cache_wtot, cache_wsum, cache_elig, msk, w_all, h_pa, v_pa, r_bins_px, jl, jh, 0.0, 0.0, False, r0, dr, n_r, dummy_extra, 0
                            )
                            rad_iv_mk[slot, iv] = mk
                            rad_iv_done[slot, iv] = True
                        else:
                            mk, _ = _eval_group_num_and_rho(
                                msk, w_all, h_pa, v_pa, r_bins_px, jl, jh, 0.0, 0.0, False, r0, dr, n_r, dummy_mult, False, dummy_extra, 0
                            )
                elif radial_domain_mode == 1:
                    jl = rad_j_lo[iv]
                    jh = rad_j_hi[iv]
                    if slot >= 0:
                        mk, _ = _eval_group_from_cache(
                            slot, cache_wtot, cache_wsum, cache_elig, msk, w_all, h_pa, v_pa, r_bins_px, jl, jh, 0.0, 0.0, False, r0, dr, n_r, grp_radii, cnt_g
                        )
                    else:
                        mk, _ = _eval_group_num_and_rho(
                            msk, w_all, h_pa, v_pa, r_bins_px, jl, jh, 0.0, 0.0, False, r0, dr, n_r, dummy_mult, False, grp_radii, cnt_g
                        )
                else:
                    jl = int(math.ceil((r_mn - r0 - tol) / dr))
                    jh = int(math.floor((r_mx - r0 + tol) / dr))
                    if jl < rad_j_lo[iv]:
                        jl = rad_j_lo[iv]
                    if jh > rad_j_hi[iv]:
                        jh = rad_j_hi[iv]
                    if slot >= 0:
                        mk, _ = _eval_group_from_cache(
                            slot, cache_wtot, cache_wsum, cache_elig, msk, w_all, h_pa, v_pa, r_bins_px, jl, jh, r_mn, r_mx, True, r0, dr, n_r, dummy_extra, 0
                        )
                    else:
                        mk, _ = _eval_group_num_and_rho(
                            msk, w_all, h_pa, v_pa, r_bins_px, jl, jh, r_mn, r_mx, True, r0, dr, n_r, dummy_mult, False, dummy_extra, 0
                        )

                if math.isnan(mk):
                    hyp_ok = False
                    n_empty += 1
                    break
                dk = uk - c_coeff * mk
                den_k = math.sqrt((sw_g * sw_g) / sw2_g) if (per_segment_norm and sw2_g > 0.0) else denom
                norm_val = dk / den_k
                if per_segment_norm:
                    sum_d += norm_val
                    sum_dp += norm_val if norm_val > 0.0 else 0.0
                    sum_m += mk / den_k
                else:
                    sum_d += dk
                    sum_dp += dk if dk > 0.0 else 0.0
                    sum_m += mk
                if has_cur:
                    cur_grp_sig = norm_val
                else:
                    if norm_val > 0.0:
                        hist_pos_sum += norm_val
        else:
            # Temporal segmentation
            gsize = group_param
            if overlapping_pairs and nv >= 2 and gsize == 2:
                # Sliding pairs (0,1), (1,2), ..., (nv-2, nv-1) with multiplicity scaling
                for t in range(n_t):
                    mult_w[t] = 1.0
                for idx_k in range(1, nv - 1):
                    mult_w[t_valid_idx[idx_k]] = 0.5
                n_pairs = nv - 1
                for pk in range(n_pairs):
                    t0_g = t_valid_idx[pk]
                    t1_g = t_valid_idx[pk + 1]
                    msk = (np.int64(1) << t0_g) | (np.int64(1) << t1_g)
                    rt0 = r_traj[t0_g, c]
                    rt1 = r_traj[t1_g, c]
                    r_mn = rt0 if rt0 < rt1 else rt1
                    r_mx = rt0 if rt0 > rt1 else rt1
                    uk = w_all[t0_g] * mult_w[t0_g] * ev_out[t0_g, c] + w_all[t1_g] * mult_w[t1_g] * ev_out[t1_g, c]
                    jl = int(math.ceil((r_mn - r0 - tol) / dr))
                    jh = int(math.floor((r_mx - r0 + tol) / dr))
                    mk, _ = _eval_group_num_and_rho(
                        msk, w_all, h_pa, v_pa, r_bins_px, jl, jh, r_mn, r_mx, True, r0, dr, n_r, mult_w, True, dummy_extra, 0
                    )
                    if math.isnan(mk):
                        hyp_ok = False
                        n_empty += 1
                        break
                    ngrp += 1
                    dk = uk - c_coeff * mk
                    sum_d += dk
                    sum_dp += dk if dk > 0.0 else 0.0
                    sum_m += mk
                    if pk == n_pairs - 1:
                        cur_grp_sig = dk / denom
                    else:
                        if dk > 0.0:
                            hist_pos_sum += dk / denom
            else:
                n_grps_tot = (nv + gsize - 1) // gsize
                for gk in range(n_grps_tot):
                    if temporal_backward:
                        hi_idx = nv - gk * gsize
                        lo_idx = hi_idx - gsize
                        if lo_idx < 0:
                            lo_idx = 0
                    else:
                        lo_idx = gk * gsize
                        hi_idx = lo_idx + gsize
                        if hi_idx > nv:
                            hi_idx = nv
                    cnt_g = hi_idx - lo_idx
                    msk = np.int64(0)
                    uk = 0.0
                    sw_g = 0.0
                    sw2_g = 0.0
                    r_mn = 1e30
                    r_mx = -1e30
                    has_cur = False
                    for pos_i in range(lo_idx, hi_idx):
                        t = t_valid_idx[pos_i]
                        msk |= (np.int64(1) << t)
                        wt = w_all[t]
                        uk += wt * ev_out[t, c]
                        sw_g += wt
                        sw2_g += wt * wt
                        rt = r_traj[t, c]
                        if rt < r_mn:
                            r_mn = rt
                        if rt > r_mx:
                            r_mx = rt
                        if t == last_t:
                            has_cur = True
                    ngrp += 1
                    if cnt_g == 1:
                        nsng += 1
                    jl = int(math.ceil((r_mn - r0 - tol) / dr))
                    jh = int(math.floor((r_mx - r0 + tol) / dr))
                    slot = -1
                    for ci in range(cache_n):
                        if cache_masks[ci] == msk:
                            slot = ci
                            break
                    if slot < 0 and cache_n < max_cache:
                        slot = cache_n
                        cache_n += 1
                        cache_masks[slot] = msk
                        wt_sum = 0.0
                        for j in range(n_r):
                            cache_wsum[slot, j] = 0.0
                            cache_elig[slot, j] = True
                        for t in range(n_t):
                            if (msk >> t) & 1:
                                wt_t = w_all[t]
                                wt_sum += wt_t
                                for j in range(n_r):
                                    if v_pa[t, j] < 0.5 or not math.isfinite(h_pa[t, j]):
                                        cache_elig[slot, j] = False
                                    else:
                                        cache_wsum[slot, j] += wt_t * float(h_pa[t, j])
                        cache_wtot[slot] = wt_sum
                    if slot >= 0:
                        mk, _ = _eval_group_from_cache(
                            slot, cache_wtot, cache_wsum, cache_elig, msk, w_all, h_pa, v_pa, r_bins_px, jl, jh, r_mn, r_mx, True, r0, dr, n_r, dummy_extra, 0
                        )
                    else:
                        mk, _ = _eval_group_num_and_rho(
                            msk, w_all, h_pa, v_pa, r_bins_px, jl, jh, r_mn, r_mx, True, r0, dr, n_r, dummy_mult, False, dummy_extra, 0
                        )
                    if math.isnan(mk):
                        hyp_ok = False
                        n_empty += 1
                        break
                    dk = uk - c_coeff * mk
                    den_k = math.sqrt((sw_g * sw_g) / sw2_g) if (per_segment_norm and sw2_g > 0.0) else denom
                    norm_val = dk / den_k
                    if per_segment_norm:
                        sum_d += norm_val
                        sum_dp += norm_val if norm_val > 0.0 else 0.0
                        sum_m += mk / den_k
                    else:
                        sum_d += dk
                        sum_dp += dk if dk > 0.0 else 0.0
                        sum_m += mk
                    if has_cur:
                        cur_grp_sig = norm_val
                    else:
                        if norm_val > 0.0:
                            hist_pos_sum += norm_val

        out_empty_dom[c] = n_empty
        if hyp_ok:
            out_valid[c] = True
            out_ngrp[c] = ngrp
            out_sng[c] = nsng
            if mode_kind == 0:
                o_full = u_tot / denom
                m_full = sum_m / denom
                sa_full = o_full - c_coeff * m_full
                out_sa[c] = sa_full
                out_sb[c] = sa_full if sa_full > 0.0 else 0.0
                out_stat_a[c] = m_full
            elif per_segment_norm:
                out_sa[c] = sum_d
                out_sb[c] = sum_dp
                out_stat_a[c] = sum_m
            else:
                out_sa[c] = sum_d / denom
                out_sb[c] = sum_dp / denom
                out_stat_a[c] = sum_m / denom
            out_cur_sig[c] = cur_grp_sig
            out_hist_pos[c] = hist_pos_sum

    return out_valid, out_o, out_sa, out_sb, out_stat_a, out_nv, out_neff, out_ngrp, out_sng, out_empty_dom, out_cur_sig, out_hist_pos


def compute_d40f_modes_at_t(
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_bins_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    v_grid_kms: np.ndarray,
    rsun_px: float,
    is_first: bool,
    modes: Tuple[str, ...] = PRIMARY_MODES,
    tau_hours: float = 3.0,
    radial_offset_frac: float = 0.0,
    radial_domain_mode: int = 0,
    temporal_backward: bool = True,
    overlapping_pairs: bool = False,
    per_segment_norm: bool = False,
    frozen_f0_vel: Optional[np.ndarray] = None,
    _shared_geometry: Optional[dict] = None,
) -> Dict[str, object]:
    """Compute selected D40-F modes for all (360, 101) cells sharing outward samples and weights."""
    t0 = perf_counter()
    _, n_r, n_pa = vol_ev.shape
    n_v = len(v_grid_kms)
    dt_sec = (ts_unix_utc[win_indices] - ts_unix_utc[t_idx]).astype(np.float64)
    dt_key = np.round(dt_sec, 3).tobytes()

    if _shared_geometry is not None and dt_key in _shared_geometry:
        geo = _shared_geometry[dt_key]
    else:
        geo = _prepare_dt_geometry(dt_sec, r_bins_px, v_grid_kms, rsun_px, tau_hours)
        if _shared_geometry is not None:
            _shared_geometry[dt_key] = geo

    w_all = geo["w_all"]
    r_traj_2d = geo["r_traj"]
    in_fov_2d = geo["in_fov"]
    i0_2d = geo["i0"]
    alpha_2d = geo["alpha"]
    r0, dr = geo["r0"], geo["dr"]
    r_bins_64 = np.asarray(r_bins_px, dtype=np.float64)
    prep_s = perf_counter() - t0

    # Group modes by partition family (kind_code, param) so A & B share identical kernel pass!
    families: Dict[Tuple[str, int], List[Tuple[str, str]]] = {}
    for m in modes:
        kind, param, agg = MODE_SPECS[m]
        families.setdefault((kind, param), []).append((m, agg))

    # Precompute radial grid interval bounds for each radial k_param
    rad_cfg = {}
    r_grid_round = np.round(r_bins_64, 6)
    for (kind, param) in families:
        if kind == "radial":
            edges = make_radial_edges(r_bins_px, param, offset_frac=radial_offset_frac)
            iv_grid = assign_radial_interval(r_grid_round, edges)
            n_iv = len(edges) - 1
            j_lo = np.array([int(np.flatnonzero(iv_grid == k)[0]) if np.any(iv_grid == k) else n_r for k in range(n_iv)], dtype=np.int32)
            j_hi = np.array([int(np.flatnonzero(iv_grid == k)[-1]) if np.any(iv_grid == k) else -1 for k in range(n_iv)], dtype=np.int32)
            rad_cfg[param] = (edges, j_lo, j_hi)
    dummy_edges = np.array([float(r_bins_px[0]), float(r_bins_px[-1])], dtype=np.float64)
    dummy_jlo = np.array([0], dtype=np.int32)
    dummy_jhi = np.array([n_r - 1], dtype=np.int32)

    cur_valid = vol_val[t_idx].T  # (n_pa, n_r)
    m_idx = np.arange(len(win_indices))[:, None]

    # Pre-allocate per-mode output maps (2D arrays -> tiny memory footprint!)
    maps: Dict[str, Dict[str, np.ndarray]] = {}
    frz_maps: Dict[str, Dict[str, np.ndarray]] = {}
    for m in modes:
        maps[m] = dict(
            valid=np.zeros((n_pa, n_r), dtype=bool),
            evidence=np.full((n_pa, n_r), np.nan, dtype=np.float32),
            signed=np.full((n_pa, n_r), np.nan, dtype=np.float32),
            outward=np.full((n_pa, n_r), np.nan, dtype=np.float32),
            static=np.full((n_pa, n_r), np.nan, dtype=np.float32),
            n_valid=np.zeros((n_pa, n_r), dtype=np.int16),
            n_eff=np.zeros((n_pa, n_r), dtype=np.float32),
            n_groups=np.zeros((n_pa, n_r), dtype=np.int16),
            n_singleton=np.zeros((n_pa, n_r), dtype=np.int16),
            cur_group_signed=np.full((n_pa, n_r), np.nan, dtype=np.float32),
            hist_pos_signed=np.full((n_pa, n_r), np.nan, dtype=np.float32),
            vel_idx=np.zeros((n_pa, n_r), dtype=np.int16),
            velocity=np.full((n_pa, n_r), np.nan, dtype=np.float32),
        )
        if frozen_f0_vel is not None and m != "F0":
            frz_maps[m] = dict(
                valid=np.zeros((n_pa, n_r), dtype=bool),
                evidence=np.full((n_pa, n_r), np.nan, dtype=np.float32),
                signed=np.full((n_pa, n_r), np.nan, dtype=np.float32),
            )

    diag = dict(
        pa_r_v_total_valid_hyp=0,
        singleton_hyp_total=0,
        empty_cand_domain_hyp=0,
        all_zero_conserv_err=0.0,
    )

    t1 = perf_counter()
    for pa in range(n_pa):
        h_pa = vol_ev[win_indices, :, pa].astype(np.float32)
        v_pa = vol_val[win_indices, :, pa].astype(np.float32)
        ev_out = ((1.0 - alpha_2d) * h_pa[m_idx, i0_2d] + alpha_2d * h_pa[m_idx, i0_2d + 1]).astype(np.float64)
        val_out = in_fov_2d & (((1.0 - alpha_2d) * v_pa[m_idx, i0_2d] + alpha_2d * v_pa[m_idx, i0_2d + 1]) >= 0.5) & np.isfinite(ev_out)
        cv_pa = cur_valid[pa]

        for (kind, param), mode_list in families.items():
            kind_code = 0 if kind == "global" else (1 if kind == "radial" else 2)
            if kind == "radial":
                edges, jlo, jhi = rad_cfg[param]
            else:
                edges, jlo, jhi = dummy_edges, dummy_jlo, dummy_jhi

            ov_v, o_v, sa_v, sb_v, stat_v, nv_v, ne_v, ngrp_v, sng_v, emp_v, cur_s_v, hist_p_v = _pa_segmented_scores_kernel(
                ev_out, val_out, r_traj_2d, w_all, h_pa, v_pa, r_bins_64, r0, dr,
                bool(is_first), kind_code, int(param), edges, jlo, jhi,
                int(radial_domain_mode), bool(temporal_backward), bool(overlapping_pairs), bool(per_segment_norm),
            )
            diag["empty_cand_domain_hyp"] += int(emp_v.sum())
            diag["singleton_hyp_total"] += int(sng_v.sum())

            # Reshape to (n_v, n_r).T -> (n_r, n_v)
            vv = (ov_v.reshape(n_v, n_r).T) & cv_pa[:, None]
            o_2 = o_v.reshape(n_v, n_r).T
            sa_2 = sa_v.reshape(n_v, n_r).T
            sb_2 = sb_v.reshape(n_v, n_r).T
            st_2 = stat_v.reshape(n_v, n_r).T
            nv_2 = nv_v.reshape(n_v, n_r).T
            ne_2 = ne_v.reshape(n_v, n_r).T
            ng_2 = ngrp_v.reshape(n_v, n_r).T
            sg_2 = sng_v.reshape(n_v, n_r).T
            cs_2 = cur_s_v.reshape(n_v, n_r).T
            hp_2 = hist_p_v.reshape(n_v, n_r).T

            for m, agg in mode_list:
                sc_raw = (sa_2 if agg == "A" else sb_2).astype(np.float32)
                valid_v = vv & np.isfinite(sc_raw)
                masked = np.where(valid_v, sc_raw, -1e9)
                vi = np.argmax(masked, axis=-1).astype(np.int16)
                r_ix = np.arange(n_r)
                hv = valid_v[r_ix, vi]
                best_s = sc_raw[r_ix, vi]
                mp = maps[m]
                mp["valid"][pa] = hv
                mp["evidence"][pa] = np.where(hv, np.maximum(best_s, 0.0), np.nan).astype(np.float32)
                mp["signed"][pa] = np.where(hv, best_s, np.nan).astype(np.float32)
                mp["outward"][pa] = np.where(hv, o_2[r_ix, vi], np.nan).astype(np.float32)
                mp["static"][pa] = np.where(hv, st_2[r_ix, vi], np.nan).astype(np.float32)
                mp["n_valid"][pa] = np.where(hv, nv_2[r_ix, vi], 0).astype(np.int16)
                mp["n_eff"][pa] = np.where(hv, ne_2[r_ix, vi], 0.0).astype(np.float32)
                mp["n_groups"][pa] = np.where(hv, ng_2[r_ix, vi], 0).astype(np.int16)
                mp["n_singleton"][pa] = np.where(hv, sg_2[r_ix, vi], 0).astype(np.int16)
                mp["cur_group_signed"][pa] = np.where(hv, cs_2[r_ix, vi], np.nan).astype(np.float32)
                mp["hist_pos_signed"][pa] = np.where(hv, hp_2[r_ix, vi], np.nan).astype(np.float32)
                mp["vel_idx"][pa] = vi
                mp["velocity"][pa] = np.where(hv, v_grid_kms[vi], np.nan).astype(np.float32)

                if frozen_f0_vel is not None and m != "F0":
                    fvi = frozen_f0_vel[pa]
                    fhv = valid_v[r_ix, fvi]
                    fs = sc_raw[r_ix, fvi]
                    frz_maps[m]["valid"][pa] = fhv
                    frz_maps[m]["evidence"][pa] = np.where(fhv, np.maximum(fs, 0.0), np.nan).astype(np.float32)
                    frz_maps[m]["signed"][pa] = np.where(fhv, fs, np.nan).astype(np.float32)

    kernel_s = perf_counter() - t1
    return dict(
        modes=maps,
        frozen_f0=frz_maps,
        diag=diag,
        timing=np.array([prep_s, kernel_s], dtype=np.float64),
    )


def decompose_trajectory_segments(
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_bins_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    pa_idx: int,
    r_idx: int,
    v_kms: float,
    rsun_px: float,
    is_first: bool,
    mode: str,
    tau_hours: float = 3.0,
    radial_offset_frac: float = 0.0,
    radial_domain_mode: int = 0,
    temporal_backward: bool = True,
    overlapping_pairs: bool = False,
) -> Dict[str, object]:
    """Full transparent segment-by-segment decomposition for one (pa, r, v) hypothesis (Section 17, 30, 31)."""
    kind, param, agg = MODE_SPECS[mode]
    n_r = len(r_bins_px)
    r0, r1 = float(r_bins_px[0]), float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)
    r_bins_64 = np.asarray(r_bins_px, dtype=np.float64)
    r_grid_round = np.round(r_bins_64, 6)
    dt_sec = (ts_unix_utc[win_indices] - ts_unix_utc[t_idx]).astype(np.float64)
    w_all = np.exp(dt_sec / (float(tau_hours) * 3600.0))
    vp = float(kms_to_px_per_sec(np.array([v_kms]), rsun_px)[0])
    r_cur = float(r_bins_64[r_idx])
    h_pa = vol_ev[win_indices, :, pa_idx].astype(np.float32)
    v_pa = vol_val[win_indices, :, pa_idx].astype(np.float32)

    valid_samples = []
    for m_pos, t_orig in enumerate(win_indices):
        rt = r_cur + vp * float(dt_sec[m_pos])
        if rt < r0 or rt > r1:
            continue
        jf = (rt - r0) / dr
        j0 = int(np.clip(math.floor(jf), 0, n_r - 2))
        al = float(np.float32(np.clip(jf - j0, 0.0, 1.0)))
        vv = ((1.0 - al) * float(v_pa[m_pos, j0]) + al * float(v_pa[m_pos, j0 + 1])) >= 0.5
        iv = (1.0 - al) * float(h_pa[m_pos, j0]) + al * float(h_pa[m_pos, j0 + 1])
        if vv and math.isfinite(iv):
            valid_samples.append(dict(m_pos=m_pos, frame_idx=int(t_orig), dt_s=float(dt_sec[m_pos]), w=float(w_all[m_pos]), r_px=rt, intensity=iv))

    nv = len(valid_samples)
    c_coeff = 0.5 if is_first else 1.0
    if nv == 0:
        return dict(mode=mode, valid=False, segments=[], n_valid=0, D=0.0, U_total=0.0, O_full=math.nan, S_A=math.nan, S_B=math.nan)

    sw = sum(s["w"] for s in valid_samples)
    sw2 = sum(s["w"] ** 2 for s in valid_samples)
    neff = (sw * sw) / sw2
    D = math.sqrt(neff)
    U_tot = sum(s["w"] * s["intensity"] for s in valid_samples)

    groups: List[Tuple[int, float, float, int, int, List[dict], np.ndarray]] = []
    mult_w = np.ones(len(win_indices), dtype=np.float64)
    dummy_extra = np.empty(1, dtype=np.float64)

    if kind == "global":
        rmn = min(s["r_px"] for s in valid_samples)
        rmx = max(s["r_px"] for s in valid_samples)
        jl = int(math.ceil((rmn - r0 - 1e-9) / dr))
        jh = int(math.floor((rmx - r0 + 1e-9) / dr))
        groups.append((0, rmn, rmx, jl, jh, valid_samples, mult_w))
    elif kind == "radial":
        edges = make_radial_edges(r_bins_px, param, offset_frac=radial_offset_frac)
        iv_grid = assign_radial_interval(r_grid_round, edges)
        for iv in range(len(edges) - 1):
            e0, e1 = float(edges[iv]), float(edges[iv + 1])
            gs = [s for s in valid_samples if (s["r_px"] >= e0) and (s["r_px"] <= e1 if iv == len(edges) - 2 else s["r_px"] < e1)]
            if not gs:
                continue
            gidx = np.flatnonzero(iv_grid == iv)
            jl = int(gidx[0]) if len(gidx) else n_r
            jh = int(gidx[-1]) if len(gidx) else -1
            if radial_domain_mode == 2:
                rmn, rmx = min(s["r_px"] for s in gs), max(s["r_px"] for s in gs)
                jl = max(jl, int(math.ceil((rmn - r0 - 1e-9) / dr)))
                jh = min(jh, int(math.floor((rmx - r0 + 1e-9) / dr)))
                groups.append((iv, rmn, rmx, jl, jh, gs, mult_w))
            else:
                groups.append((iv, e0, e1, jl, jh, gs, mult_w))
    else:
        gsize = param
        if overlapping_pairs and nv >= 2 and gsize == 2:
            mw = np.ones(len(win_indices), dtype=np.float64)
            for idx_k in range(1, nv - 1):
                mw[valid_samples[idx_k]["m_pos"]] = 0.5
            for pk in range(nv - 1):
                gs = [valid_samples[pk], valid_samples[pk + 1]]
                rmn, rmx = min(s["r_px"] for s in gs), max(s["r_px"] for s in gs)
                jl = int(math.ceil((rmn - r0 - 1e-9) / dr))
                jh = int(math.floor((rmx - r0 + 1e-9) / dr))
                groups.append((pk, rmn, rmx, jl, jh, gs, mw))
        else:
            n_grps = (nv + gsize - 1) // gsize
            for gk in range(n_grps):
                if temporal_backward:
                    hi = nv - gk * gsize
                    lo = max(0, hi - gsize)
                else:
                    lo = gk * gsize
                    hi = min(nv, lo + gsize)
                gs = valid_samples[lo:hi]
                rmn, rmx = min(s["r_px"] for s in gs), max(s["r_px"] for s in gs)
                jl = int(math.ceil((rmn - r0 - 1e-9) / dr))
                jh = int(math.floor((rmx - r0 + 1e-9) / dr))
                groups.append((gk, rmn, rmx, jl, jh, gs, mult_w))

    seg_rows = []
    for k_id, dlo, dhi, jl, jh, gs, mw in groups:
        msk = np.int64(0)
        for s in gs:
            msk |= np.int64(1) << s["m_pos"]
        use_mw = (mw is not mult_w)
        uk = sum(s["w"] * (mw[s["m_pos"]] if use_mw else 1.0) * s["intensity"] for s in gs)
        if kind == "radial" and radial_domain_mode == 1:
            ext = np.array([s["r_px"] for s in gs], dtype=np.float64)
            mk, rho = _eval_group_num_and_rho(msk, w_all, h_pa, v_pa, r_bins_64, jl, jh, dlo, dhi, False, r0, dr, n_r, mw, use_mw, ext, len(ext))
        elif kind == "radial" and radial_domain_mode == 0:
            mk, rho = _eval_group_num_and_rho(msk, w_all, h_pa, v_pa, r_bins_64, jl, jh, dlo, dhi, False, r0, dr, n_r, mw, use_mw, dummy_extra, 0)
        else:
            mk, rho = _eval_group_num_and_rho(msk, w_all, h_pa, v_pa, r_bins_64, jl, jh, dlo, dhi, True, r0, dr, n_r, mw, use_mw, dummy_extra, 0)
        dk = (uk - c_coeff * mk) if math.isfinite(mk) else math.nan
        seg_rows.append(
            dict(
                group_k=k_id,
                frame_indices=[s["frame_idx"] for s in gs],
                radii_px=[s["r_px"] for s in gs],
                weights=[s["w"] * (mw[s["m_pos"]] if use_mw else 1.0) for s in gs],
                intensities=[s["intensity"] for s in gs],
                n_samples=len(gs),
                domain_lo_px=dlo,
                domain_hi_px=dhi,
                U_k=uk,
                M_k=mk,
                selected_rho_px=rho,
                d_k=dk,
                d_k_pos=max(0.0, dk) if math.isfinite(dk) else math.nan,
                norm_d_k=(dk / D) if math.isfinite(dk) else math.nan,
                norm_d_k_pos=(max(0.0, dk) / D) if math.isfinite(dk) else math.nan,
                is_current=any(s["frame_idx"] == t_idx for s in gs),
            )
        )

    ok_all = all(math.isfinite(r["M_k"]) for r in seg_rows)
    s_a = sum(r["d_k"] for r in seg_rows) / D if ok_all else math.nan
    s_b = sum(r["d_k_pos"] for r in seg_rows) / D if ok_all else math.nan
    return dict(
        mode=mode, valid=ok_all, segments=seg_rows, n_valid=nv, D=D,
        U_total=U_tot, O_full=U_tot / D,
        S_A=s_a, S_B=s_b,
        M_sum_norm=(sum(r["M_k"] for r in seg_rows) / D) if ok_all else math.nan,
    )
