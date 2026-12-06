"""Sample-wise physically aligned joint polarity RET engine before Static subtraction (RET-D40-H)."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

from numba import njit
import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d1e_best_static_engine import _build_range_max_tables
from experiments.ret_tracking.d1f_temporal_decay_engine import _solve_weighted_best_static_group

RESIDUAL_EPS = 1e-5


def combine_values(p: np.ndarray, a: np.ndarray, op: str) -> np.ndarray:
    """Coefficient-free symmetric combination of nonnegative polarity amplitudes."""
    if op == "mean":
        return 0.5 * (p + a)
    if op == "min":
        return np.minimum(p, a)
    if op == "geo":
        return np.sqrt(np.maximum(p, 0.0) * np.maximum(a, 0.0))
    raise ValueError(f"Unknown operator: {op}")


def _interp_1d_valid(
    arr_2d: np.ndarray,
    val_2d: np.ndarray,
    r_bins_px: np.ndarray,
    r_query: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Linearly interpolate a (M, n_r) slice at (..., M) query radii using exact D1F/D40G mask semantics."""
    n_r = len(r_bins_px)
    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)
    tol = 1e-9
    in_fov = (r_query >= r0 - tol) & (r_query <= r1 + tol)
    r_clip = np.clip(r_query, r0, r1)
    idx_f = (r_clip - r0) / dr
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
    alpha = np.clip(idx_f - i0, 0.0, 1.0)
    m_idx = np.arange(arr_2d.shape[0], dtype=np.int32)
    m_b = np.broadcast_to(m_idx, r_query.shape)
    v0 = val_2d[m_b, i0].astype(np.float64)
    v1 = val_2d[m_b, i0 + 1].astype(np.float64)
    valid = in_fov & (((1.0 - alpha) * v0 + alpha * v1) >= 0.5)
    a0 = np.where(v0 >= 0.5, arr_2d[m_b, i0], 0.0)
    a1 = np.where(v1 >= 0.5, arr_2d[m_b, i0 + 1], 0.0)
    vals = np.where(valid, (1.0 - alpha) * a0 + alpha * a1, np.nan)
    return vals.astype(np.float64), valid, in_fov


@njit(cache=True)
def _eval_s2_group_numba(
    pa_p: np.ndarray,
    vp_p: np.ndarray,
    pa_a: np.ndarray,
    vp_a: np.ndarray,
    w_t: np.ndarray,
    r_bins_px: np.ndarray,
    a_mask: np.ndarray,
    sel_r_indices: np.ndarray,
    r_min_arr: np.ndarray,
    r_max_arr: np.ndarray,
    delta_px: float,
    op_code: int,
    fallback_mode: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact S2 range-max over [r_min, r_max] for a fixed velocity v and support mask a_mask.

    op_code: 0=mean, 1=min, 2=geo.
    fallback_mode: 0=strict (require P & aux valid), 1=fallback to P when aux unavail (chain/FOV).
    """
    n_m, n_r = pa_p.shape
    r0 = r_bins_px[0]
    r1 = r_bins_px[-1]
    dr = (r1 - r0) / float(n_r - 1)
    q_len = len(sel_r_indices)

    sum_w = 0.0
    sum_w2 = 0.0
    for i in range(n_m):
        if a_mask[i]:
            wi = w_t[i]
            sum_w += wi
            sum_w2 += wi * wi
    denom = np.sqrt((sum_w * sum_w) / sum_w2) if sum_w2 > 0.0 else np.nan

    # Evaluate at all grid radii k = 0..n_r-1 under support a_mask
    grid_s = np.full(n_r, -1e30, dtype=np.float64)
    grid_ok = np.zeros(n_r, dtype=np.bool_)
    if np.isfinite(denom):
        for k in range(n_r):
            rho = r_bins_px[k]
            rho_s = rho - delta_px
            in_s = (rho_s >= r0 - 1e-9) and (rho_s <= r1 + 1e-9)
            rs_clip = min(max(rho_s, r0), r1)
            idx_f = (rs_clip - r0) / dr
            j0 = int(np.floor(idx_f))
            if j0 < 0:
                j0 = 0
            elif j0 > n_r - 2:
                j0 = n_r - 2
            al = min(max(idx_f - j0, 0.0), 1.0)

            elig = True
            acc = 0.0
            for i in range(n_m):
                if not a_mask[i]:
                    continue
                if vp_p[i, k] < 0.5:
                    elig = False
                    break
                p_val = pa_p[i, k]
                va0 = vp_a[i, j0]
                va1 = vp_a[i, j0 + 1]
                aux_ok = in_s and (((1.0 - al) * va0 + al * va1) >= 0.5)
                if not aux_ok:
                    if fallback_mode == 1:
                        j_val = p_val
                    else:
                        elig = False
                        break
                else:
                    a_val = (1.0 - al) * pa_a[i, j0] + al * pa_a[i, j0 + 1]
                    if op_code == 0:
                        j_val = 0.5 * (p_val + a_val)
                    elif op_code == 1:
                        j_val = p_val if p_val < a_val else a_val
                    else:
                        j_val = np.sqrt(max(p_val, 0.0) * max(a_val, 0.0))
                acc += w_t[i] * j_val
            if elig:
                grid_ok[k] = True
                grid_s[k] = acc / denom

    out_s = np.full(q_len, np.nan, dtype=np.float64)
    out_rho = np.full(q_len, np.nan, dtype=np.float64)
    out_cnt = np.zeros(q_len, dtype=np.int16)
    if not np.isfinite(denom):
        return out_s, out_rho, out_cnt

    for qi in range(q_len):
        rmn = r_min_arr[qi]
        rmx = r_max_arr[qi]
        k_lo = int(np.ceil((rmn - r0 - 1e-9) / dr))
        k_hi = int(np.floor((rmx - r0 + 1e-9) / dr))
        best = -1e30
        best_rho = np.nan
        cnt = 0
        for k in range(max(0, k_lo), min(n_r - 1, k_hi) + 1):
            if grid_ok[k]:
                cnt += 1
                if grid_s[k] > best:
                    best = grid_s[k]
                    best_rho = r_bins_px[k]

        # Continuous boundary checks at rmn and rmx (matching d1f continuous endpoints!)
        for b_idx in range(2):
            rho_b = rmn if b_idx == 0 else rmx
            if b_idx == 1 and abs(rmx - rmn) <= 1e-9:
                continue
            bp_f = (min(max(rho_b, r0), r1) - r0) / dr
            p0 = int(np.floor(bp_f))
            if p0 < 0:
                p0 = 0
            elif p0 > n_r - 2:
                p0 = n_r - 2
            ap = min(max(bp_f - p0, 0.0), 1.0)
            in_pb = (rho_b >= r0 - 1e-9) and (rho_b <= r1 + 1e-9)

            rho_s = rho_b - delta_px
            in_sb = (rho_s >= r0 - 1e-9) and (rho_s <= r1 + 1e-9)
            bs_f = (min(max(rho_s, r0), r1) - r0) / dr
            s0 = int(np.floor(bs_f))
            if s0 < 0:
                s0 = 0
            elif s0 > n_r - 2:
                s0 = n_r - 2
            al_s = min(max(bs_f - s0, 0.0), 1.0)

            elig_b = in_pb
            acc_b = 0.0
            if elig_b:
                for i in range(n_m):
                    if not a_mask[i]:
                        continue
                    if ((1.0 - ap) * vp_p[i, p0] + ap * vp_p[i, p0 + 1]) < 0.5:
                        elig_b = False
                        break
                    pv = (1.0 - ap) * pa_p[i, p0] + ap * pa_p[i, p0 + 1]
                    aux_ok = in_sb and (((1.0 - al_s) * vp_a[i, s0] + al_s * vp_a[i, s0 + 1]) >= 0.5)
                    if not aux_ok:
                        if fallback_mode == 1:
                            jv = pv
                        else:
                            elig_b = False
                            break
                    else:
                        av = (1.0 - al_s) * pa_a[i, s0] + al_s * pa_a[i, s0 + 1]
                        if op_code == 0:
                            jv = 0.5 * (pv + av)
                        elif op_code == 1:
                            jv = pv if pv < av else av
                        else:
                            jv = np.sqrt(max(pv, 0.0) * max(av, 0.0))
                    acc_b += w_t[i] * jv
            if elig_b:
                sb = acc_b / denom
                is_off_grid = (ap > 1e-7) and (ap < 1.0 - 1e-7)
                if is_off_grid:
                    cnt += 1
                if sb > best:
                    best = sb
                    best_rho = rho_b

        out_cnt[qi] = cnt
        if best > -1e29:
            out_s[qi] = best
            out_rho[qi] = best_rho
    return out_s, out_rho, out_cnt


@njit(cache=True)
def _compute_all_pa_s2_numba(
    p_pa_mr: np.ndarray,
    vp_pa_mr: np.ndarray,
    aux_pa_mr: np.ndarray,
    va_pa_mr: np.ndarray,
    w_t: np.ndarray,
    r_bins_px: np.ndarray,
    r_p: np.ndarray,
    in_fov_p: np.ndarray,
    i0_p: np.ndarray,
    a_p: np.ndarray,
    in_fov_n: np.ndarray,
    i0_n: np.ndarray,
    a_n: np.ndarray,
    delta_arr: np.ndarray,
    op_code: int,
    fallback_mode: int,
    do_static: int,
    is_const_delta0: int,
    coeff: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Single compiled Numba kernel over all (n_pa, n_r, n_v) hypotheses for S1, S2, S2_zero, or none."""
    n_pa, n_m, n_r = p_pa_mr.shape
    n_v = len(delta_arr)
    r0 = r_bins_px[0]
    r1 = r_bins_px[-1]
    dr = (r1 - r0) / float(n_r - 1)

    out_o = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    out_b = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    out_d = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    out_nv = np.zeros((n_pa, n_r, n_v), dtype=np.int16)
    out_neff = np.zeros((n_pa, n_r, n_v), dtype=np.float32)
    out_rho = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    out_fb_frac = np.zeros((n_pa, n_r, n_v), dtype=np.float32)

    grid_s_cache = np.full((n_r, n_r), -1e30, dtype=np.float64)
    grid_ok_cache = np.zeros((n_r, n_r), dtype=np.bool_)
    wj_grid = np.zeros((n_m, n_r), dtype=np.float64)
    ok_grid = np.zeros((n_m, n_r), dtype=np.bool_)
    seen_codes = np.zeros(n_r, dtype=np.uint64)
    r_code = np.zeros(n_r, dtype=np.uint64)
    r_rmn = np.zeros(n_r, dtype=np.float64)
    r_rmx = np.zeros(n_r, dtype=np.float64)
    r_denom = np.zeros(n_r, dtype=np.float64)
    r_grp_idx = np.zeros(n_r, dtype=np.int32)
    a_mask_buf = np.zeros(n_m, dtype=np.bool_)

    # Precompute shift indices per (vi, k) when not constant delta==0
    shift_j0 = np.zeros((n_v, n_r), dtype=np.int32)
    shift_al = np.zeros((n_v, n_r), dtype=np.float64)
    shift_in = np.zeros((n_v, n_r), dtype=np.bool_)
    if do_static == 1:
        for vi in range(n_v):
            del_v = delta_arr[vi]
            if not np.isfinite(del_v):
                continue
            for k in range(n_r):
                rho_s = r_bins_px[k] - del_v
                in_s = (rho_s >= r0 - 1e-9) and (rho_s <= r1 + 1e-9)
                shift_in[vi, k] = in_s
                rs_clip = min(max(rho_s, r0), r1)
                idx_f = (rs_clip - r0) / dr
                j0 = int(np.floor(idx_f))
                if j0 < 0:
                    j0 = 0
                elif j0 > n_r - 2:
                    j0 = n_r - 2
                shift_j0[vi, k] = j0
                shift_al[vi, k] = min(max(idx_f - j0, 0.0), 1.0)

    for pa in range(n_pa):
        # For S1 / S2_zero (delta == 0 everywhere), wj_grid & ok_grid depend ONLY on pa!
        built_const = False
        for vi in range(n_v):
            del_v = delta_arr[vi]
            n_uniq = 0
            for ri in range(n_r):
                sw = 0.0
                sw2 = 0.0
                fb_w = 0.0
                acc_o = 0.0
                nv = 0
                code = np.uint64(0)
                rmn = 1e30
                rmx = -1e30
                for i in range(n_m):
                    if not in_fov_p[vi, ri, i]:
                        continue
                    idx_p = i0_p[vi, ri, i]
                    al_p = a_p[vi, ri, i]
                    vp0 = vp_pa_mr[pa, i, idx_p]
                    vp1 = vp_pa_mr[pa, i, idx_p + 1]
                    if ((1.0 - al_p) * vp0 + al_p * vp1) < 0.5:
                        continue
                    pv = (1.0 - al_p) * (p_pa_mr[pa, i, idx_p] if vp0 >= 0.5 else 0.0) + al_p * (p_pa_mr[pa, i, idx_p + 1] if vp1 >= 0.5 else 0.0)

                    aux_ok = False
                    av = 0.0
                    if in_fov_n[vi, ri, i]:
                        idx_n = i0_n[vi, ri, i]
                        al_n = a_n[vi, ri, i]
                        va0 = va_pa_mr[pa, i, idx_n]
                        va1 = va_pa_mr[pa, i, idx_n + 1]
                        if ((1.0 - al_n) * va0 + al_n * va1) >= 0.5:
                            aux_ok = True
                            av = (1.0 - al_n) * (aux_pa_mr[pa, i, idx_n] if va0 >= 0.5 else 0.0) + al_n * (aux_pa_mr[pa, i, idx_n + 1] if va1 >= 0.5 else 0.0)

                    if not aux_ok:
                        if fallback_mode == 0:
                            continue
                        jv = pv
                        fb_w += w_t[i]
                    else:
                        if op_code == 0:
                            jv = 0.5 * (pv + av)
                        elif op_code == 1:
                            jv = pv if pv < av else av
                        else:
                            jv = np.sqrt(max(pv, 0.0) * max(av, 0.0))

                    wi = w_t[i]
                    sw += wi
                    sw2 += wi * wi
                    acc_o += wi * jv
                    nv += 1
                    code |= (np.uint64(1) << np.uint64(i))
                    rp_i = r_p[vi, ri, i]
                    if rp_i < rmn:
                        rmn = rp_i
                    if rp_i > rmx:
                        rmx = rp_i

                out_nv[pa, ri, vi] = nv
                r_code[ri] = code
                r_rmn[ri] = rmn
                r_rmx[ri] = rmx
                if nv == 0 or sw2 <= 0.0:
                    r_denom[ri] = np.nan
                    r_grp_idx[ri] = -1
                    continue
                neff = (sw * sw) / sw2
                denom = np.sqrt(neff)
                r_denom[ri] = denom
                o_val = acc_o / denom
                out_neff[pa, ri, vi] = np.float32(neff)
                out_o[pa, ri, vi] = np.float32(o_val)
                if fallback_mode == 1 and sw > 0.0:
                    out_fb_frac[pa, ri, vi] = np.float32(fb_w / sw)

                if do_static == 0:
                    out_d[pa, ri, vi] = np.float32(o_val)
                    continue
                if not np.isfinite(del_v):
                    r_grp_idx[ri] = -1
                    continue

                if (is_const_delta0 == 0 or not built_const) and n_uniq == 0:
                    # Fill (n_m, n_r) wj_grid & ok_grid ONCE for this (pa, vi)
                    for i in range(n_m):
                        wi = w_t[i]
                        for k in range(n_r):
                            if vp_pa_mr[pa, i, k] < 0.5:
                                ok_grid[i, k] = False
                                wj_grid[i, k] = 0.0
                                continue
                            p_val = p_pa_mr[pa, i, k]
                            in_s = shift_in[vi, k]
                            j0 = shift_j0[vi, k]
                            al = shift_al[vi, k]
                            va0 = va_pa_mr[pa, i, j0]
                            va1 = va_pa_mr[pa, i, j0 + 1]
                            aux_ok = in_s and (((1.0 - al) * va0 + al * va1) >= 0.5)
                            if not aux_ok:
                                if fallback_mode == 1:
                                    ok_grid[i, k] = True
                                    wj_grid[i, k] = wi * p_val
                                else:
                                    ok_grid[i, k] = False
                                    wj_grid[i, k] = 0.0
                            else:
                                a_val = (1.0 - al) * aux_pa_mr[pa, i, j0] + al * aux_pa_mr[pa, i, j0 + 1]
                                if op_code == 0:
                                    j_val = 0.5 * (p_val + a_val)
                                elif op_code == 1:
                                    j_val = p_val if p_val < a_val else a_val
                                else:
                                    j_val = np.sqrt(max(p_val, 0.0) * max(a_val, 0.0))
                                ok_grid[i, k] = True
                                wj_grid[i, k] = wi * j_val
                    built_const = True

                gid = -1
                for u in range(n_uniq):
                    if seen_codes[u] == code:
                        gid = u
                        break
                if gid < 0:
                    gid = n_uniq
                    seen_codes[gid] = code
                    n_uniq += 1
                    for i in range(n_m):
                        a_mask_buf[i] = (code & (np.uint64(1) << np.uint64(i))) != np.uint64(0)
                    for k in range(n_r):
                        elig = True
                        acc = 0.0
                        for i in range(n_m):
                            if a_mask_buf[i]:
                                if not ok_grid[i, k]:
                                    elig = False
                                    break
                                acc += wj_grid[i, k]
                        grid_ok_cache[gid, k] = elig
                        grid_s_cache[gid, k] = (acc / denom) if elig else -1e30
                r_grp_idx[ri] = gid

            if do_static == 0 or (not np.isfinite(del_v)):
                continue

            for ri in range(n_r):
                gid = r_grp_idx[ri]
                if gid < 0:
                    continue
                denom = r_denom[ri]
                code = r_code[ri]
                rmn = r_rmn[ri]
                rmx = r_rmx[ri]
                k_lo = int(np.ceil((rmn - r0 - 1e-9) / dr))
                k_hi = int(np.floor((rmx - r0 + 1e-9) / dr))
                best = -1e30
                best_rho = np.nan
                for k in range(max(0, k_lo), min(n_r - 1, k_hi) + 1):
                    if grid_ok_cache[gid, k]:
                        v_g = grid_s_cache[gid, k]
                        if v_g > best:
                            best = v_g
                            best_rho = r_bins_px[k]

                for b_idx in range(2):
                    rho_b = rmn if b_idx == 0 else rmx
                    if b_idx == 1 and abs(rmx - rmn) <= 1e-9:
                        continue
                    in_pb = (rho_b >= r0 - 1e-9) and (rho_b <= r1 + 1e-9)
                    if not in_pb:
                        continue
                    bp_f = (min(max(rho_b, r0), r1) - r0) / dr
                    p0 = int(np.floor(bp_f))
                    if p0 < 0:
                        p0 = 0
                    elif p0 > n_r - 2:
                        p0 = n_r - 2
                    ap = min(max(bp_f - p0, 0.0), 1.0)

                    rho_s = rho_b - del_v
                    in_sb = (rho_s >= r0 - 1e-9) and (rho_s <= r1 + 1e-9)
                    bs_f = (min(max(rho_s, r0), r1) - r0) / dr
                    s0 = int(np.floor(bs_f))
                    if s0 < 0:
                        s0 = 0
                    elif s0 > n_r - 2:
                        s0 = n_r - 2
                    al_s = min(max(bs_f - s0, 0.0), 1.0)

                    elig_b = True
                    acc_b = 0.0
                    for i in range(n_m):
                        if (code & (np.uint64(1) << np.uint64(i))) == np.uint64(0):
                            continue
                        if ((1.0 - ap) * vp_pa_mr[pa, i, p0] + ap * vp_pa_mr[pa, i, p0 + 1]) < 0.5:
                            elig_b = False
                            break
                        pv = (1.0 - ap) * p_pa_mr[pa, i, p0] + ap * p_pa_mr[pa, i, p0 + 1]
                        aux_ok = in_sb and (((1.0 - al_s) * va_pa_mr[pa, i, s0] + al_s * va_pa_mr[pa, i, s0 + 1]) >= 0.5)
                        if not aux_ok:
                            if fallback_mode == 1:
                                jv = pv
                            else:
                                elig_b = False
                                break
                        else:
                            av = (1.0 - al_s) * aux_pa_mr[pa, i, s0] + al_s * aux_pa_mr[pa, i, s0 + 1]
                            if op_code == 0:
                                jv = 0.5 * (pv + av)
                            elif op_code == 1:
                                jv = pv if pv < av else av
                            else:
                                jv = np.sqrt(max(pv, 0.0) * max(av, 0.0))
                        acc_b += w_t[i] * jv
                    if elig_b:
                        sb = acc_b / denom
                        if sb > best:
                            best = sb
                            best_rho = rho_b

                if best > -1e29:
                    out_b[pa, ri, vi] = np.float32(best)
                    out_rho[pa, ri, vi] = np.float32(best_rho)
                    out_d[pa, ri, vi] = out_o[pa, ri, vi] - np.float32(coeff) * np.float32(best)

    return out_o, out_b, out_d, out_nv, out_neff, out_rho, out_fb_frac


@njit(cache=True)
def _compute_all_pa_s3sep_numba(
    p_pa_mr: np.ndarray,
    vp_pa_mr: np.ndarray,
    aux_pa_mr: np.ndarray,
    va_pa_mr: np.ndarray,
    w_t: np.ndarray,
    r_bins_px: np.ndarray,
    r_p: np.ndarray,
    r_n: np.ndarray,
    in_fov_p: np.ndarray,
    i0_p: np.ndarray,
    a_p: np.ndarray,
    in_fov_n: np.ndarray,
    i0_n: np.ndarray,
    a_n: np.ndarray,
    fallback_mode: int,
    coeff: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compiled Numba kernel for exact separable S3_sep (op == 'mean') over all (n_pa, n_r, n_v)."""
    n_pa, n_m, n_r = p_pa_mr.shape
    n_v = r_p.shape[0]
    r0 = r_bins_px[0]
    r1 = r_bins_px[-1]
    dr = (r1 - r0) / float(n_r - 1)

    out_o = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    out_b = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    out_d = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    out_nv = np.zeros((n_pa, n_r, n_v), dtype=np.int16)
    out_neff = np.zeros((n_pa, n_r, n_v), dtype=np.float32)
    out_rho = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    out_fb_frac = np.zeros((n_pa, n_r, n_v), dtype=np.float32)

    grid_p_cache = np.full((n_r, n_r), -1e30, dtype=np.float64)
    grid_p_ok = np.zeros((n_r, n_r), dtype=np.bool_)
    grid_a_cache = np.full((n_r, n_r), -1e30, dtype=np.float64)
    grid_a_ok = np.zeros((n_r, n_r), dtype=np.bool_)
    seen_use = np.zeros(n_r, dtype=np.uint64)
    seen_jnt = np.zeros(n_r, dtype=np.uint64)
    r_code = np.zeros(n_r, dtype=np.uint64)
    r_jnt = np.zeros(n_r, dtype=np.uint64)
    r_rmn_p = np.zeros(n_r, dtype=np.float64)
    r_rmx_p = np.zeros(n_r, dtype=np.float64)
    r_rmn_n = np.zeros(n_r, dtype=np.float64)
    r_rmx_n = np.zeros(n_r, dtype=np.float64)
    r_denom = np.zeros(n_r, dtype=np.float64)
    r_grp_idx = np.zeros(n_r, dtype=np.int32)
    use_buf = np.zeros(n_m, dtype=np.bool_)
    jnt_buf = np.zeros(n_m, dtype=np.bool_)

    for pa in range(n_pa):
        for vi in range(n_v):
            n_uniq = 0
            for ri in range(n_r):
                sw = 0.0
                sw2 = 0.0
                fb_w = 0.0
                acc_o = 0.0
                nv = 0
                c_use = np.uint64(0)
                c_jnt = np.uint64(0)
                rmn_p = 1e30
                rmx_p = -1e30
                rmn_n = 1e30
                rmx_n = -1e30
                for i in range(n_m):
                    if not in_fov_p[vi, ri, i]:
                        continue
                    idx_p = i0_p[vi, ri, i]
                    al_p = a_p[vi, ri, i]
                    vp0 = vp_pa_mr[pa, i, idx_p]
                    vp1 = vp_pa_mr[pa, i, idx_p + 1]
                    if ((1.0 - al_p) * vp0 + al_p * vp1) < 0.5:
                        continue
                    pv = (1.0 - al_p) * (p_pa_mr[pa, i, idx_p] if vp0 >= 0.5 else 0.0) + al_p * (p_pa_mr[pa, i, idx_p + 1] if vp1 >= 0.5 else 0.0)

                    aux_ok = False
                    av = 0.0
                    if in_fov_n[vi, ri, i]:
                        idx_n = i0_n[vi, ri, i]
                        al_n = a_n[vi, ri, i]
                        va0 = va_pa_mr[pa, i, idx_n]
                        va1 = va_pa_mr[pa, i, idx_n + 1]
                        if ((1.0 - al_n) * va0 + al_n * va1) >= 0.5:
                            aux_ok = True
                            av = (1.0 - al_n) * (aux_pa_mr[pa, i, idx_n] if va0 >= 0.5 else 0.0) + al_n * (aux_pa_mr[pa, i, idx_n + 1] if va1 >= 0.5 else 0.0)

                    if not aux_ok:
                        if fallback_mode == 0:
                            continue
                        jv = pv
                        fb_w += w_t[i]
                    else:
                        jv = 0.5 * (pv + av)
                        c_jnt |= (np.uint64(1) << np.uint64(i))
                        rn_i = r_n[vi, ri, i]
                        if rn_i < rmn_n:
                            rmn_n = rn_i
                        if rn_i > rmx_n:
                            rmx_n = rn_i

                    wi = w_t[i]
                    sw += wi
                    sw2 += wi * wi
                    acc_o += wi * jv
                    nv += 1
                    c_use |= (np.uint64(1) << np.uint64(i))
                    rp_i = r_p[vi, ri, i]
                    if rp_i < rmn_p:
                        rmn_p = rp_i
                    if rp_i > rmx_p:
                        rmx_p = rp_i

                out_nv[pa, ri, vi] = nv
                r_code[ri] = c_use
                r_jnt[ri] = c_jnt
                r_rmn_p[ri] = rmn_p
                r_rmx_p[ri] = rmx_p
                r_rmn_n[ri] = rmn_n
                r_rmx_n[ri] = rmx_n
                if nv == 0 or sw2 <= 0.0:
                    r_denom[ri] = np.nan
                    r_grp_idx[ri] = -1
                    continue
                neff = (sw * sw) / sw2
                denom = np.sqrt(neff)
                r_denom[ri] = denom
                o_val = acc_o / denom
                out_neff[pa, ri, vi] = np.float32(neff)
                out_o[pa, ri, vi] = np.float32(o_val)
                if fallback_mode == 1 and sw > 0.0:
                    out_fb_frac[pa, ri, vi] = np.float32(fb_w / sw)

                gid = -1
                for u in range(n_uniq):
                    if seen_use[u] == c_use and seen_jnt[u] == c_jnt:
                        gid = u
                        break
                if gid < 0:
                    gid = n_uniq
                    seen_use[gid] = c_use
                    seen_jnt[gid] = c_jnt
                    n_uniq += 1
                    for i in range(n_m):
                        bit = np.uint64(1) << np.uint64(i)
                        use_buf[i] = (c_use & bit) != np.uint64(0)
                        jnt_buf[i] = (c_jnt & bit) != np.uint64(0)
                    for k in range(n_r):
                        elig_p = True
                        acc_p = 0.0
                        elig_a = True
                        acc_a = 0.0
                        for i in range(n_m):
                            if not use_buf[i]:
                                continue
                            if vp_pa_mr[pa, i, k] < 0.5:
                                elig_p = False
                            else:
                                pmult = 1.0 if jnt_buf[i] else 2.0
                                acc_p += w_t[i] * pmult * p_pa_mr[pa, i, k]
                            if jnt_buf[i]:
                                if va_pa_mr[pa, i, k] < 0.5:
                                    elig_a = False
                                else:
                                    acc_a += w_t[i] * aux_pa_mr[pa, i, k]
                        grid_p_ok[gid, k] = elig_p
                        grid_p_cache[gid, k] = (acc_p / denom) if elig_p else -1e30
                        grid_a_ok[gid, k] = elig_a
                        grid_a_cache[gid, k] = (acc_a / denom) if elig_a else -1e30
                r_grp_idx[ri] = gid

            for ri in range(n_r):
                gid = r_grp_idx[ri]
                if gid < 0:
                    continue
                denom = r_denom[ri]
                c_use = r_code[ri]
                c_jnt = r_jnt[ri]

                # Solve B_P over [rmn_p, rmx_p]
                rmn = r_rmn_p[ri]
                rmx = r_rmx_p[ri]
                k_lo = int(np.ceil((rmn - r0 - 1e-9) / dr))
                k_hi = int(np.floor((rmx - r0 + 1e-9) / dr))
                bp = -1e30
                best_rho = np.nan
                for k in range(max(0, k_lo), min(n_r - 1, k_hi) + 1):
                    if grid_p_ok[gid, k] and grid_p_cache[gid, k] > bp:
                        bp = grid_p_cache[gid, k]
                        best_rho = r_bins_px[k]
                for b_idx in range(2):
                    rho_b = rmn if b_idx == 0 else rmx
                    if b_idx == 1 and abs(rmx - rmn) <= 1e-9:
                        continue
                    idx_f = (min(max(rho_b, r0), r1) - r0) / dr
                    j0 = int(np.floor(idx_f))
                    if j0 < 0:
                        j0 = 0
                    elif j0 > n_r - 2:
                        j0 = n_r - 2
                    al = min(max(idx_f - j0, 0.0), 1.0)
                    elig_b = True
                    acc_b = 0.0
                    for i in range(n_m):
                        bit = np.uint64(1) << np.uint64(i)
                        if (c_use & bit) == np.uint64(0):
                            continue
                        if ((1.0 - al) * vp_pa_mr[pa, i, j0] + al * vp_pa_mr[pa, i, j0 + 1]) < 0.5:
                            elig_b = False
                            break
                        pmult = 1.0 if ((c_jnt & bit) != np.uint64(0)) else 2.0
                        acc_b += w_t[i] * pmult * ((1.0 - al) * p_pa_mr[pa, i, j0] + al * p_pa_mr[pa, i, j0 + 1])
                    if elig_b:
                        sb = acc_b / denom
                        if sb > bp:
                            bp = sb
                            best_rho = rho_b

                # Solve B_A over [rmn_n, rmx_n] if any joint aux sample exists
                if c_jnt == np.uint64(0):
                    ba = 0.0
                else:
                    rmn2 = r_rmn_n[ri]
                    rmx2 = r_rmx_n[ri]
                    k_lo2 = int(np.ceil((rmn2 - r0 - 1e-9) / dr))
                    k_hi2 = int(np.floor((rmx2 - r0 + 1e-9) / dr))
                    ba = -1e30
                    for k in range(max(0, k_lo2), min(n_r - 1, k_hi2) + 1):
                        if grid_a_ok[gid, k] and grid_a_cache[gid, k] > ba:
                            ba = grid_a_cache[gid, k]
                    for b_idx in range(2):
                        rho_b = rmn2 if b_idx == 0 else rmx2
                        if b_idx == 1 and abs(rmx2 - rmn2) <= 1e-9:
                            continue
                        idx_f = (min(max(rho_b, r0), r1) - r0) / dr
                        j0 = int(np.floor(idx_f))
                        if j0 < 0:
                            j0 = 0
                        elif j0 > n_r - 2:
                            j0 = n_r - 2
                        al = min(max(idx_f - j0, 0.0), 1.0)
                        elig_b = True
                        acc_b = 0.0
                        for i in range(n_m):
                            bit = np.uint64(1) << np.uint64(i)
                            if (c_jnt & bit) == np.uint64(0):
                                continue
                            if ((1.0 - al) * va_pa_mr[pa, i, j0] + al * va_pa_mr[pa, i, j0 + 1]) < 0.5:
                                elig_b = False
                                break
                            acc_b += w_t[i] * ((1.0 - al) * aux_pa_mr[pa, i, j0] + al * aux_pa_mr[pa, i, j0 + 1])
                        if elig_b:
                            sb = acc_b / denom
                            if sb > ba:
                                ba = sb

                if bp > -1e29 and ba > -1e29:
                    b_tot = 0.5 * (bp + ba)
                    out_b[pa, ri, vi] = np.float32(b_tot)
                    out_rho[pa, ri, vi] = np.float32(best_rho)
                    out_d[pa, ri, vi] = out_o[pa, ri, vi] - np.float32(coeff) * np.float32(b_tot)

    return out_o, out_b, out_d, out_nv, out_neff, out_rho, out_fb_frac


def sample_hypothesis_trace(
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    p_val: np.ndarray,
    c_fld: np.ndarray,
    c_val: np.ndarray,
    r_bins_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    chain_ok: np.ndarray,
    prev_idx: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    pa_idx: int,
    r_idx: int,
    v_kms: float,
    rsun_px: float,
    tau_hours: float = 3.0,
    compute_s3_exact_all: bool = True,
) -> Dict[str, object]:
    """Exact high-precision trace & stationary-null comparison (S1, S2, S2_zero, S3 exact vs separable) for one hypothesis."""
    t_cur = float(ts_unix_utc[t_idx])
    dt_from_t = (ts_unix_utc[win_indices] - t_cur).astype(np.float64)
    w_t = np.exp(dt_from_t / (float(tau_hours) * 3600.0))
    v_px = float(kms_to_px_per_sec(float(v_kms), rsun_px))
    r_anchor = float(r_bins_px[r_idx])

    dt_step_win = np.full(len(win_indices), np.nan, dtype=np.float64)
    for k_m, fi in enumerate(win_indices):
        pi = int(prev_idx[fi])
        if bool(chain_ok[fi]) and pi >= 0:
            dt_step_win[k_m] = float(ts_unix_utc[fi] - ts_unix_utc[pi])

    r_p_samples = r_anchor + v_px * dt_from_t
    r_n_samples = np.where(np.isfinite(dt_step_win), r_p_samples - v_px * dt_step_win, np.nan)

    p_win = p_pos[win_indices, :, pa_idx].astype(np.float64)
    n_win = p_neg[win_indices, :, pa_idx].astype(np.float64)
    v_win = p_val[win_indices, :, pa_idx].astype(np.float64)
    c_win = np.where(c_val[win_indices, :, pa_idx], c_fld[win_indices, :, pa_idx], np.nan).astype(np.float64)
    cv_win = c_val[win_indices, :, pa_idx].astype(np.float64)

    p_samp, ok_p, in_fov_p = _interp_1d_valid(p_win, v_win, r_bins_px, r_p_samples)
    r_n_q = np.where(np.isfinite(r_n_samples), r_n_samples, -1e9)
    n_samp, ok_n_raw, in_fov_n = _interp_1d_valid(n_win, v_win, r_bins_px, r_n_q)
    c_samp, ok_c_raw, in_fov_c = _interp_1d_valid(np.nan_to_num(c_win, nan=0.0), cv_win, r_bins_px, r_n_q)

    chain_win = chain_ok[win_indices].astype(bool) & np.isfinite(dt_step_win) & (dt_step_win > 0.0)
    ok_n = ok_p & chain_win & ok_n_raw
    ok_c = ok_p & chain_win & ok_c_raw

    dt_cur = float(ts_unix_utc[t_idx] - ts_unix_utc[int(prev_idx[t_idx])]) if (bool(chain_ok[t_idx]) and int(prev_idx[t_idx]) >= 0) else np.nan
    delta_cur = v_px * dt_cur if np.isfinite(dt_cur) else np.nan

    n_r = len(r_bins_px)
    tri = np.triu(np.ones((n_r, n_r), dtype=bool))
    k_grid = np.arange(n_r, dtype=np.int32)[None, :]
    r0, r1 = float(r_bins_px[0]), float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)

    def _solve_1d_domain(h_2d, val_2d, m_mask, r_vals):
        if not np.any(m_mask):
            return np.nan, np.nan, np.nan, 0.0, 0.0
        rmn = np.array([float(np.min(r_vals[m_mask]))])
        rmx = np.array([float(np.max(r_vals[m_mask]))])
        k_lo = int(np.ceil((rmn[0] - r0 - 1e-9) / dr))
        k_hi = int(np.floor((rmx[0] - r0 + 1e-9) / dr))
        has_g = np.array([(k_lo <= k_hi) and (k_lo < n_r) and (k_hi >= 0)], dtype=bool)
        idx_lo = np.clip((rmn - r0) / dr, 0.0, n_r - 1.0)
        i0_lo = np.clip(np.floor(idx_lo).astype(np.int32), 0, n_r - 2)
        w_lo = np.clip(idx_lo - i0_lo, 0.0, 1.0)
        idx_hi = np.clip((rmx - r0) / dr, 0.0, n_r - 1.0)
        i0_hi = np.clip(np.floor(idx_hi).astype(np.int32), 0, n_r - 2)
        w_hi = np.clip(idx_hi - i0_hi, 0.0, 1.0)
        sneff, swsum, rho, sw, neff = _solve_weighted_best_static_group(
            h_2d.astype(np.float32), val_2d.astype(np.float32), w_t, m_mask, r_bins_px, rmn, rmx,
            np.array([np.clip(k_lo, 0, n_r - 1)], dtype=np.int32),
            np.array([np.clip(k_hi, 0, n_r - 1)], dtype=np.int32),
            has_g, i0_lo, w_lo, i0_hi, w_hi, False, n_r, tri, k_grid,
        )
        return float(sneff[0]), float(swsum[0]), float(rho[0]), sw, neff

    def _eval_s3_exact_2d(h_p2d, v_p2d, h_a2d, v_a2d, m_mask, r_p_arr, r_a_arr, op: str, full_fov: bool = False):
        if not np.any(m_mask):
            return np.nan, np.nan, np.nan, np.nan
        w_sub = w_t[m_mask]
        sw = float(np.sum(w_sub))
        sw2 = float(np.sum(w_sub ** 2))
        denom = np.sqrt((sw * sw) / sw2)

        def build_candidates(arr_2d, val_2d, r_sub_vals):
            rmn = float(r0) if full_fov else float(np.min(r_sub_vals))
            rmx = float(r1) if full_fov else float(np.max(r_sub_vals))
            k_lo = max(0, int(np.ceil((rmn - r0 - 1e-9) / dr)))
            k_hi = min(n_r - 1, int(np.floor((rmx - r0 + 1e-9) / dr)))
            cands = []
            for k in range(k_lo, k_hi + 1):
                if np.all(val_2d[m_mask, k] >= 0.5):
                    cands.append((float(r_bins_px[k]), arr_2d[m_mask, k]))
            if not full_fov:
                for rb in (rmn, rmx):
                    vv, okb, _ = _interp_1d_valid(arr_2d[m_mask], val_2d[m_mask], r_bins_px, np.full(np.sum(m_mask), rb))
                    if np.all(okb):
                        cands.append((rb, vv))
            return cands

        cp_list = build_candidates(h_p2d, v_p2d, r_p_arr[m_mask])
        ca_list = build_candidates(h_a2d, v_a2d, r_a_arr[m_mask])
        if not cp_list or not ca_list:
            return np.nan, np.nan, np.nan, np.nan
        p_mat = np.stack([c[1] for c in cp_list], axis=0)  # (Np, |A|)
        a_mat = np.stack([c[1] for c in ca_list], axis=0)  # (Na, |A|)
        comb_mat = combine_values(p_mat[:, None, :], a_mat[None, :, :], op)  # (Np, Na, |A|)
        scores = np.tensordot(comb_mat, w_sub, axes=([2], [0])) / denom  # (Np, Na)
        flat_i = int(np.argmax(scores))
        ip, ia = divmod(flat_i, scores.shape[1])
        return float(scores[ip, ia]), float(cp_list[ip][0]), float(ca_list[ia][0]), float(np.max(scores))

    families = {}
    for fam, aux_win, auxv_win, aux_samp, ok_joint in (
        ("PN", n_win, v_win, n_samp, ok_n),
        ("PC", np.nan_to_num(c_win, nan=0.0), cv_win, c_samp, ok_c),
    ):
        a_mask = ok_joint
        w_sub = w_t[a_mask]
        sw = float(np.sum(w_sub)) if np.any(a_mask) else 0.0
        sw2 = float(np.sum(w_sub ** 2)) if np.any(a_mask) else 0.0
        neff = (sw * sw) / sw2 if sw2 > 0.0 else 0.0
        denom = np.sqrt(neff) if neff > 0.0 else np.nan
        # Fallback support A_fb = ok_p (identical temporal support to H0)
        a_fb = ok_p
        sw_fb = float(np.sum(w_t[a_fb])) if np.any(a_fb) else 0.0
        sw2_fb = float(np.sum(w_t[a_fb] ** 2)) if np.any(a_fb) else 0.0
        neff_fb = (sw_fb * sw_fb) / sw2_fb if sw2_fb > 0.0 else 0.0
        denom_fb = np.sqrt(neff_fb) if neff_fb > 0.0 else np.nan

        # Independent-only O_P and O_aux on strict A for S3 separability & endpoint check
        b_p_strict, _, rho_p_ind, _, _ = _solve_1d_domain(p_win, v_win, a_mask, r_p_samples)
        b_a_strict, _, rho_a_ind, _, _ = _solve_1d_domain(aux_win, auxv_win, a_mask, r_n_samples)
        o_p_strict = float(np.sum(w_t[a_mask] * p_samp[a_mask]) / denom) if np.isfinite(denom) else np.nan
        o_a_strict = float(np.sum(w_t[a_mask] * aux_samp[a_mask]) / denom) if np.isfinite(denom) else np.nan

        op_dict = {}
        op_to_code = {"mean": 0, "min": 1, "geo": 2}
        for op in ("mean", "min", "geo"):
            if np.any(a_mask):
                j_samps = combine_values(p_samp[a_mask], aux_samp[a_mask], op)
                u_j = float(np.sum(w_t[a_mask] * j_samps))
                o_j = u_j / denom
                o_j_endpt = float(combine_values(np.array([o_p_strict]), np.array([o_a_strict]), op)[0])
            else:
                j_samps = np.array([], dtype=np.float64)
                u_j = o_j = o_j_endpt = np.nan

            # Fallback outward (uses p_i whenever ~ok_joint inside ok_p)
            if np.any(a_fb):
                use_aux_fb = a_mask[a_fb]
                p_fb = p_samp[a_fb]
                a_fb_s = aux_samp[a_fb]
                j_fb = np.where(use_aux_fb, combine_values(p_fb, np.nan_to_num(a_fb_s, nan=0.0), op), p_fb)
                o_j_fb = float(np.sum(w_t[a_fb] * j_fb) / denom_fb)
            else:
                o_j_fb = np.nan

            # S1 (co-located rho in [r_min^P, r_max^P]): delta=0 on common mask
            if np.any(a_mask):
                rmn_p = np.array([float(np.min(r_p_samples[a_mask]))])
                rmx_p = np.array([float(np.max(r_p_samples[a_mask]))])
                sel_0 = np.array([0], dtype=np.int32)
                s1_s, s1_r, s1_c = _eval_s2_group_numba(
                    p_win, v_win, aux_win, auxv_win, w_t, r_bins_px, a_mask, sel_0,
                    rmn_p, rmx_p, 0.0, op_to_code[op], 0,
                )
                b_s1, rho_s1, cnt_s1 = float(s1_s[0]), float(s1_r[0]), int(s1_c[0])
                if np.isfinite(delta_cur):
                    s2_s, s2_r, s2_c = _eval_s2_group_numba(
                        p_win, v_win, aux_win, auxv_win, w_t, r_bins_px, a_mask, sel_0,
                        rmn_p, rmx_p, delta_cur, op_to_code[op], 0,
                    )
                    b_s2, rho_s2, cnt_s2 = float(s2_s[0]), float(s2_r[0]), int(s2_c[0])
                else:
                    b_s2, rho_s2, cnt_s2 = np.nan, np.nan, 0
            else:
                b_s1 = rho_s1 = b_s2 = rho_s2 = np.nan
                cnt_s1 = cnt_s2 = 0

            # Fallback S2 (exact matching fallback semantics on A_fb = ok_p)
            if np.any(a_fb):
                rmn_fb = np.array([float(np.min(r_p_samples[a_fb]))])
                rmx_fb = np.array([float(np.max(r_p_samples[a_fb]))])
                sel_0 = np.array([0], dtype=np.int32)
                d_eff_fb = delta_cur if np.isfinite(delta_cur) else 0.0
                s2f_s, s2f_r, _ = _eval_s2_group_numba(
                    p_win, v_win, aux_win, auxv_win, w_t, r_bins_px, a_fb, sel_0,
                    rmn_fb, rmx_fb, d_eff_fb, op_to_code[op], 1,
                )
                b_s2_fb, rho_s2_fb = float(s2f_s[0]), float(s2f_r[0])
                s1f_s, _, _ = _eval_s2_group_numba(
                    p_win, v_win, aux_win, auxv_win, w_t, r_bins_px, a_fb, sel_0,
                    rmn_fb, rmx_fb, 0.0, op_to_code[op], 1,
                )
                b_s1_fb = float(s1f_s[0])
            else:
                b_s2_fb = rho_s2_fb = b_s1_fb = np.nan

            # S3 exact 2D (over trajectory domains [r_min^P, r_max^P] x [r_min^N, r_max^N]) + mean separability identity
            b_s3_sep = 0.5 * (b_p_strict + b_a_strict) if (op == "mean" and np.isfinite(b_p_strict) and np.isfinite(b_a_strict)) else np.nan
            if compute_s3_exact_all and np.any(a_mask):
                b_s3, rho_s3_p, rho_s3_n, _ = _eval_s3_exact_2d(
                    p_win, v_win, aux_win, auxv_win, a_mask, r_p_samples, r_n_samples, op,
                )
                # Full-FOV S3 diagnostic as well
                b_s3_fov, rho_fov_p, rho_fov_n, _ = _eval_s3_exact_2d(
                    p_win, v_win, aux_win, auxv_win, a_mask, r_p_samples, r_n_samples, op, full_fov=True,
                )
            else:
                b_s3 = rho_s3_p = rho_s3_n = b_s3_fov = rho_fov_p = rho_fov_n = np.nan

            op_dict[op] = dict(
                n_valid_strict=int(np.sum(a_mask)),
                n_eff_strict=float(neff),
                sum_w_strict=float(sw),
                o_j_strict=float(o_j),
                u_j_strict=float(u_j),
                o_j_endpoint=float(o_j_endpt),
                o_p_strict=float(o_p_strict),
                o_aux_strict=float(o_a_strict),
                b_p_strict=float(b_p_strict),
                b_aux_strict=float(b_a_strict),
                b_s1=float(b_s1),
                rho_s1=float(rho_s1),
                cnt_s1=cnt_s1,
                b_s2=float(b_s2),
                rho_s2=float(rho_s2),
                cnt_s2=cnt_s2,
                b_s3=float(b_s3),
                b_s3_separable_mean=float(b_s3_sep),
                rho_s3_p=float(rho_s3_p),
                rho_s3_n=float(rho_s3_n),
                b_s3_full_fov=float(b_s3_fov),
                n_valid_fb=int(np.sum(a_fb)),
                n_eff_fb=float(neff_fb),
                o_j_fb=float(o_j_fb),
                b_s1_fb=float(b_s1_fb),
                b_s2_fb=float(b_s2_fb),
                rho_s2_fb=float(rho_s2_fb),
                j_samples=j_samps,
            )

        families[fam] = dict(
            mask_strict=a_mask,
            mask_fb=a_fb,
            aux_samples=aux_samp,
            ok_aux_raw=(ok_n_raw if fam == "PN" else ok_c_raw),
            operators=op_dict,
        )

    return dict(
        win_indices=win_indices,
        dt_from_t=dt_from_t,
        dt_step_win=dt_step_win,
        dt_step_cur=dt_cur,
        delta_cur_px=delta_cur,
        w_t=w_t,
        r_p_samples=r_p_samples,
        r_n_samples=r_n_samples,
        p_samples=p_samp,
        ok_p=ok_p,
        chain_win=chain_win,
        in_fov_p=in_fov_p,
        in_fov_n=in_fov_n,
        families=families,
    )


def compute_d40h_mode_at_t(
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    p_val: np.ndarray,
    c_fld: np.ndarray,
    c_val: np.ndarray,
    r_bins_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    chain_ok: np.ndarray,
    prev_idx: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    v_grid_kms: np.ndarray,
    rsun_px: float,
    is_first: bool,
    family: str,
    op: str,
    static_null: str,
    fallback: bool = False,
    tau_hours: float = 3.0,
    keep_volumes: bool = False,
    _shared_cache: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """Compute full (n_pa, n_r, n_v) joint pre-Static hypothesis volume & projected 2D maps at t_idx.

    family in {"PN", "PC"}; op in {"mean", "min", "geo"};
    static_null in {"S1", "S2", "S2_zero", "S3_sep", "none"}.
    """
    if static_null == "S3_sep" and op != "mean":
        raise ValueError("S3_sep is exact ONLY for op=='mean' (non-separable for min/geo)")
    n_t, n_r, n_pa = p_pos.shape
    n_m = len(win_indices)
    n_v = len(v_grid_kms)
    r0, r1 = float(r_bins_px[0]), float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)
    op_code = {"mean": 0, "min": 1, "geo": 2}[op]
    fb_code = 1 if fallback else 0

    if _shared_cache is not None and "base_geom" in _shared_cache:
        w_t, v_px_s, dt_from_t, dt_step_win, chain_win, dt_cur, r_p, r_n, in_fov_p, in_fov_n, i0_p, a_p, i0_n, a_n = _shared_cache["base_geom"]
    else:
        t_cur = float(ts_unix_utc[t_idx])
        dt_from_t = (ts_unix_utc[win_indices] - t_cur).astype(np.float64)
        w_t = np.exp(dt_from_t / (float(tau_hours) * 3600.0))
        v_px_s = kms_to_px_per_sec(v_grid_kms.astype(np.float64), rsun_px)

        dt_step_win = np.full(n_m, np.nan, dtype=np.float64)
        for km, fi in enumerate(win_indices):
            pi = int(prev_idx[fi])
            if bool(chain_ok[fi]) and pi >= 0:
                dt_step_win[km] = float(ts_unix_utc[fi] - ts_unix_utc[pi])
        chain_win = chain_ok[win_indices].astype(bool) & np.isfinite(dt_step_win) & (dt_step_win > 0.0)
        pi_cur = int(prev_idx[t_idx])
        dt_cur = float(ts_unix_utc[t_idx] - ts_unix_utc[pi_cur]) if (bool(chain_ok[t_idx]) and pi_cur >= 0) else np.nan

        r_p = r_bins_px[None, :, None].astype(np.float64) + v_px_s[:, None, None] * dt_from_t[None, None, :]  # (V, R, M)
        r_n = np.where(chain_win[None, None, :], r_p - v_px_s[:, None, None] * np.nan_to_num(dt_step_win, nan=0.0)[None, None, :], -1e9)
        in_fov_p = (r_p >= r0 - 1e-9) & (r_p <= r1 + 1e-9)
        in_fov_n = chain_win[None, None, :] & (r_n >= r0 - 1e-9) & (r_n <= r1 + 1e-9)

        idx_p = (np.clip(r_p, r0, r1) - r0) / dr
        i0_p = np.clip(np.floor(idx_p).astype(np.int32), 0, n_r - 2)
        a_p = np.clip(idx_p - i0_p, 0.0, 1.0).astype(np.float64)

        idx_n = (np.clip(r_n, r0, r1) - r0) / dr
        i0_n = np.clip(np.floor(idx_n).astype(np.int32), 0, n_r - 2)
        a_n = np.clip(idx_n - i0_n, 0.0, 1.0).astype(np.float64)

        if _shared_cache is not None:
            _shared_cache["base_geom"] = (w_t, v_px_s, dt_from_t, dt_step_win, chain_win, dt_cur, r_p, r_n, in_fov_p, in_fov_n, i0_p, a_p, i0_n, a_n)

    if _shared_cache is not None and "pa_mr_arrays" in _shared_cache:
        p_pa_mr, vp_pa_mr, n_pa_mr, c_pa_mr, vc_pa_mr = _shared_cache["pa_mr_arrays"]
    else:
        vp_win = p_val[win_indices]
        p_win = np.where(vp_win, np.nan_to_num(p_pos[win_indices], nan=0.0), 0.0).astype(np.float64)
        n_win = np.where(vp_win, np.nan_to_num(p_neg[win_indices], nan=0.0), 0.0).astype(np.float64)
        vc_win = c_val[win_indices]
        c_win = np.where(vc_win, np.nan_to_num(c_fld[win_indices], nan=0.0), 0.0).astype(np.float64)
        p_pa_mr = np.ascontiguousarray(np.transpose(p_win, (2, 0, 1)))
        vp_pa_mr = np.ascontiguousarray(np.transpose(vp_win.astype(np.float64), (2, 0, 1)))
        n_pa_mr = np.ascontiguousarray(np.transpose(n_win, (2, 0, 1)))
        c_pa_mr = np.ascontiguousarray(np.transpose(c_win, (2, 0, 1)))
        vc_pa_mr = np.ascontiguousarray(np.transpose(vc_win.astype(np.float64), (2, 0, 1)))
        if _shared_cache is not None:
            _shared_cache["pa_mr_arrays"] = (p_pa_mr, vp_pa_mr, n_pa_mr, c_pa_mr, vc_pa_mr)

    if family == "PN":
        aux_pa_mr, va_pa_mr = n_pa_mr, vp_pa_mr
    elif family == "PC":
        aux_pa_mr, va_pa_mr = c_pa_mr, vc_pa_mr
    else:
        raise ValueError(f"Unknown family: {family}")

    m_ix = np.arange(n_m, dtype=np.int32)[None, None, :]
    tri = np.triu(np.ones((n_r, n_r), dtype=bool))
    k_grid = np.arange(n_r, dtype=np.int32)[None, :]

    shape_out = (n_pa, n_r, n_v)
    out_o = np.full(shape_out, np.nan, dtype=np.float32)
    out_b = np.full(shape_out, np.nan, dtype=np.float32)
    out_d = np.full(shape_out, np.nan, dtype=np.float32)
    out_nv = np.zeros(shape_out, dtype=np.int16)
    out_neff = np.zeros(shape_out, dtype=np.float32)
    out_rho = np.full(shape_out, np.nan, dtype=np.float32)
    out_fb_frac = np.zeros(shape_out, dtype=np.float32)

    if static_null == "S2":
        if np.isfinite(dt_cur) and dt_cur > 0.0:
            delta_arr = v_px_s * dt_cur
        else:
            # No current chain dt: fall back to latest valid dt_step inside window for delta baseline
            valid_dts = dt_step_win[chain_win]
            delta_arr = v_px_s * float(valid_dts[-1]) if len(valid_dts) else np.full(n_v, np.nan)
    elif static_null in ("S1", "S2_zero"):
        delta_arr = np.zeros(n_v, dtype=np.float64)
    else:
        delta_arr = np.full(n_v, 0.0, dtype=np.float64)

    coeff = 0.5 if is_first else 1.0
    if static_null in ("S1", "S2_zero", "S2", "none") and n_m <= 64:
        out_o, out_b, out_d, out_nv, out_neff, out_rho, out_fb_frac = _compute_all_pa_s2_numba(
            p_pa_mr,
            vp_pa_mr,
            aux_pa_mr,
            va_pa_mr,
            np.ascontiguousarray(w_t),
            np.ascontiguousarray(r_bins_px, dtype=np.float64),
            np.ascontiguousarray(r_p),
            np.ascontiguousarray(in_fov_p),
            np.ascontiguousarray(i0_p),
            np.ascontiguousarray(a_p),
            np.ascontiguousarray(in_fov_n),
            np.ascontiguousarray(i0_n),
            np.ascontiguousarray(a_n),
            np.ascontiguousarray(delta_arr),
            op_code,
            fb_code,
            0 if static_null == "none" else 1,
            1 if static_null in ("S1", "S2_zero") else 0,
            coeff,
        )
    elif static_null == "S3_sep" and n_m <= 64:
        out_o, out_b, out_d, out_nv, out_neff, out_rho, out_fb_frac = _compute_all_pa_s3sep_numba(
            p_pa_mr,
            vp_pa_mr,
            aux_pa_mr,
            va_pa_mr,
            np.ascontiguousarray(w_t),
            np.ascontiguousarray(r_bins_px, dtype=np.float64),
            np.ascontiguousarray(r_p),
            np.ascontiguousarray(r_n),
            np.ascontiguousarray(in_fov_p),
            np.ascontiguousarray(i0_p),
            np.ascontiguousarray(a_p),
            np.ascontiguousarray(in_fov_n),
            np.ascontiguousarray(i0_n),
            np.ascontiguousarray(a_n),
            fb_code,
            coeff,
        )
    else:
        p_win_all = np.transpose(p_pa_mr, (1, 2, 0))
        vp_win_all = np.transpose(vp_pa_mr, (1, 2, 0))
        aux_win_all = np.transpose(aux_pa_mr, (1, 2, 0))
        va_win_all = np.transpose(va_pa_mr, (1, 2, 0))
        for pa in range(n_pa):
            p_pa = p_win_all[:, :, pa]
            vp_pa = vp_win_all[:, :, pa]
            a_pa = aux_win_all[:, :, pa]
            va_pa = va_win_all[:, :, pa]

            # Sample outward values (V, R, M)
            vp0, vp1 = vp_pa[m_ix, i0_p], vp_pa[m_ix, i0_p + 1]
            ok_p = in_fov_p & (((1.0 - a_p) * vp0 + a_p * vp1) >= 0.5)
            p_samp = (1.0 - a_p) * np.where(vp0 >= 0.5, p_pa[m_ix, i0_p], 0.0) + a_p * np.where(vp1 >= 0.5, p_pa[m_ix, i0_p + 1], 0.0)

            va0, va1 = va_pa[m_ix, i0_n], va_pa[m_ix, i0_n + 1]
            ok_aux_only = in_fov_n & (((1.0 - a_n) * va0 + a_n * va1) >= 0.5)
            ok_joint = ok_p & ok_aux_only
            aux_samp = (1.0 - a_n) * np.where(va0 >= 0.5, a_pa[m_ix, i0_n], 0.0) + a_n * np.where(va1 >= 0.5, a_pa[m_ix, i0_n + 1], 0.0)

            a_use = ok_p if fallback else ok_joint
            j_3d = combine_values(p_samp, np.where(ok_joint, aux_samp, 0.0), op)
            if fallback:
                j_3d = np.where(ok_joint, j_3d, p_samp)

            w_valid = np.where(a_use, w_t[None, None, :], 0.0)
            sw = np.sum(w_valid, axis=2)
            sw2 = np.sum(w_valid ** 2, axis=2)
            neff = np.where(sw2 > 0.0, (sw ** 2) / np.maximum(sw2, 1e-30), 0.0)
            denom = np.sqrt(np.maximum(neff, 1e-30))
            o_map = np.where(neff > 0.0, np.sum(w_valid * np.where(a_use, j_3d, 0.0), axis=2) / denom, np.nan)
            nv_map = np.sum(a_use, axis=2, dtype=np.int16)
            if fallback:
                fb_only_w = np.sum(np.where(ok_p & (~ok_joint), w_t[None, None, :], 0.0), axis=2)
                fb_frac = np.where(sw > 0.0, fb_only_w / np.maximum(sw, 1e-30), 0.0)
                out_fb_frac[pa] = fb_frac.T.astype(np.float32)

            out_o[pa] = o_map.T.astype(np.float32)
            out_nv[pa] = nv_map.T
            out_neff[pa] = neff.T.astype(np.float32)

            if static_null == "none":
                out_d[pa] = o_map.T.astype(np.float32)
                continue

            b_map = np.full((n_v, n_r), np.nan, dtype=np.float64)
            rho_map = np.full((n_v, n_r), np.nan, dtype=np.float64)

            if static_null in ("S1", "S2_zero", "S2"):
                packed = np.packbits(a_use.reshape(-1, n_m), axis=1)
                n_bytes = packed.shape[1]
                if n_m <= 64:
                    bit_weights = (1 << np.arange(n_m, dtype=np.uint64))[None, None, :]
                    codes = np.sum(np.where(a_use, bit_weights, np.uint64(0)), axis=2)
                else:
                    codes = packed.view(np.dtype((np.void, n_bytes))).reshape(n_v, n_r)

                for vi in range(n_v):
                    del_v = float(delta_arr[vi])
                    if not np.isfinite(del_v):
                        continue
                    uniq_c, first_r, inv_r = np.unique(codes[vi], return_index=True, return_inverse=True)
                    for uid, fr in enumerate(first_r):
                        a_mask = a_use[vi, fr]
                        if not np.any(a_mask):
                            continue
                        sel_r = np.flatnonzero(inv_r == uid).astype(np.int32)
                        r_sub = r_p[vi, sel_r][:, a_mask]
                        rmn_a = np.min(r_sub, axis=1)
                        rmx_a = np.max(r_sub, axis=1)
                        bs, brho, _ = _eval_s2_group_numba(
                            p_pa, vp_pa, a_pa, va_pa, w_t, r_bins_px, a_mask,
                            sel_r, rmn_a, rmx_a, del_v, op_code, fb_code,
                        )
                        b_map[vi, sel_r] = bs
                        rho_map[vi, sel_r] = brho
            elif static_null == "S3_sep":
                all_p_val = bool(np.all(vp_pa >= 0.5))
                all_a_val = bool(np.all(va_pa >= 0.5))
                pair_bits = np.concatenate([a_use, ok_joint], axis=2) if fallback else a_use
                m_pair = pair_bits.shape[2]
                packed = np.packbits(pair_bits.reshape(-1, m_pair), axis=1)
                n_bytes = packed.shape[1]
                void_v = packed.view(np.dtype((np.void, n_bytes))).ravel()
                uniq_v, first_idx, inv_m = np.unique(void_v, return_index=True, return_inverse=True)
                inv_2d = inv_m.reshape(n_v, n_r)
                flat_use = a_use.reshape(-1, n_m)
                flat_jnt = ok_joint.reshape(-1, n_m)
                for uid, f_idx in enumerate(first_idx):
                    m_vec = flat_use[f_idx]
                    m_jnt = flat_jnt[f_idx]
                    if not np.any(m_vec):
                        continue
                    sel = inv_2d == uid
                    rp_sub = r_p[sel][:, m_vec]
                    rmn_p, rmx_p = np.min(rp_sub, axis=1), np.max(rp_sub, axis=1)
                    klo_p = np.ceil((rmn_p - r0 - 1e-9) / dr).astype(np.int32)
                    khi_p = np.floor((rmx_p - r0 + 1e-9) / dr).astype(np.int32)
                    hg_p = (klo_p <= khi_p) & (klo_p < n_r) & (khi_p >= 0)
                    idx_lop = np.clip((rmn_p - r0) / dr, 0.0, n_r - 1.0)
                    i0_lop = np.clip(np.floor(idx_lop).astype(np.int32), 0, n_r - 2)
                    w_lop = np.clip(idx_lop - i0_lop, 0.0, 1.0)
                    idx_hip = np.clip((rmx_p - r0) / dr, 0.0, n_r - 1.0)
                    i0_hip = np.clip(np.floor(idx_hip).astype(np.int32), 0, n_r - 2)
                    w_hip = np.clip(idx_hip - i0_hip, 0.0, 1.0)
                    p_mult = np.where(m_jnt, 1.0, 2.0)[:, None] if fallback else 1.0
                    bp, _, rp_opt, _, _ = _solve_weighted_best_static_group(
                        (p_pa * p_mult).astype(np.float32), vp_pa.astype(np.float32), w_t, m_vec, r_bins_px,
                        rmn_p, rmx_p, np.clip(klo_p, 0, n_r - 1), np.clip(khi_p, 0, n_r - 1), hg_p,
                        i0_lop, w_lop, i0_hip, w_hip, all_p_val, n_r, tri, k_grid,
                    )

                    if np.any(m_jnt):
                        rn_sub = r_n[sel][:, m_jnt]
                        rmn_n, rmx_n = np.min(rn_sub, axis=1), np.max(rn_sub, axis=1)
                        klo_n = np.ceil((rmn_n - r0 - 1e-9) / dr).astype(np.int32)
                        khi_n = np.floor((rmx_n - r0 + 1e-9) / dr).astype(np.int32)
                        hg_n = (klo_n <= khi_n) & (klo_n < n_r) & (khi_n >= 0)
                        idx_lon = np.clip((rmn_n - r0) / dr, 0.0, n_r - 1.0)
                        i0_lon = np.clip(np.floor(idx_lon).astype(np.int32), 0, n_r - 2)
                        w_lon = np.clip(idx_lon - i0_lon, 0.0, 1.0)
                        idx_hin = np.clip((rmx_n - r0) / dr, 0.0, n_r - 1.0)
                        i0_hin = np.clip(np.floor(idx_hin).astype(np.int32), 0, n_r - 2)
                        w_hin = np.clip(idx_hin - i0_hin, 0.0, 1.0)
                        a_eff = np.where(m_jnt[:, None], a_pa, 0.0) if fallback else a_pa
                        va_eff = np.where(m_jnt[:, None], va_pa, 1.0) if fallback else va_pa
                        ba, _, _, _, _ = _solve_weighted_best_static_group(
                            a_eff.astype(np.float32), va_eff.astype(np.float32), w_t, m_vec, r_bins_px,
                            rmn_n, rmx_n, np.clip(klo_n, 0, n_r - 1), np.clip(khi_n, 0, n_r - 1), hg_n,
                            i0_lon, w_lon, i0_hin, w_hin, False if fallback else all_a_val, n_r, tri, k_grid,
                        )
                    else:
                        ba = np.zeros_like(bp)
                    b_map[sel] = 0.5 * (bp + ba)
                    rho_map[sel] = rp_opt
            else:
                raise ValueError(f"Unknown static_null: {static_null}")

            out_b[pa] = b_map.T.astype(np.float32)
            out_d[pa] = (o_map - coeff * b_map).T.astype(np.float32)
            out_rho[pa] = rho_map.T.astype(np.float32)

    cur_valid = p_val[t_idx].T  # (n_pa, n_r)
    ok = np.isfinite(out_d) & (out_nv > 0) & cur_valid[..., None]
    support = ok.any(axis=2)
    j = np.argmax(np.where(ok, out_d, -1e9), axis=2)

    def pick(arr: np.ndarray, dtype=np.float32) -> np.ndarray:
        vals = np.take_along_axis(arr, j[..., None], axis=2)[..., 0]
        return np.where(support, vals, np.nan if np.issubdtype(dtype, np.floating) else 0).astype(dtype)

    signed = np.where(support, np.take_along_axis(out_d, j[..., None], axis=2)[..., 0], np.nan).astype(np.float32)
    evidence = np.where(support, np.maximum(signed, 0.0), np.nan).astype(np.float32)

    res = dict(
        valid=support,
        evidence=evidence,
        signed=signed,
        outward=pick(out_o, np.float32),
        static=pick(out_b, np.float32),
        rho_opt=pick(out_rho, np.float32),
        n_valid=pick(out_nv, np.int16),
        n_eff=pick(out_neff, np.float32),
        fallback_frac=pick(out_fb_frac, np.float32),
        vel_idx=np.where(support, j, 0).astype(np.int16),
        velocity=np.where(support, v_grid_kms[j], np.nan).astype(np.float32),
    )
    if keep_volumes:
        res["score_volume"] = out_d
        res["outward_volume"] = out_o
        res["static_volume"] = out_b
        res["ok_volume"] = ok
    return res
