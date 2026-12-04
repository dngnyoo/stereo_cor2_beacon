"""Temporal persistence Static estimators (C1-A, C1-B, C1-C), causal local onset (C2-H, C2-S),
and combined modes (C0..C3-B) preserving exact RET D1-F/D23/D32 semantics."""
from __future__ import annotations

import math
from time import perf_counter
from typing import Dict, Optional, Tuple, Union

import numba
import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
from experiments.ret_tracking.d32_initial import segments

PRIMARY_MODES = ("C0", "C1-A", "C1-B", "C1-C", "C2-S", "C3-A", "C3-B")
MODE_LABELS = {
    "C0": "Baseline Maximum Static (B0)",
    "C1-A": "Temporal Median Max Static (Btm)",
    "C1-B": "Persistence-Weighted Max Static (Bpersist)",
    "C1-C": "Matched Robust Outward & Static (Otm - Btm)",
    "C2-S": "Max Static + Continuous Onset (1 - 0.5η)",
    "C3-A": "Temporal Median + Continuous Onset",
    "C3-B": "Persistence Static + Continuous Onset",
}
PAIRED_MOTION_BASELINE = {
    "C0": "C0",
    "C1-A": "C1-A",
    "C1-B": "C1-B",
    "C1-C": "C1-C",
    "C2-S": "C0",
    "C3-A": "C1-A",
    "C3-B": "C1-B",
}


@numba.njit(cache=True)
def _weighted_median_sorted_ready(vals: np.ndarray, weights: np.ndarray, n: int,
                                 idx_buf: np.ndarray, val_buf: np.ndarray, w_buf: np.ndarray) -> float:
    """Deterministic step weighted median.

    Convention: stably sort finite valid samples by value ascending (preserving chronological index ties).
    Let W = sum(w_i) and C_k = sum_{j<=k} w_j. Return the first value xs_k with C_k >= 0.5 * W,
    averaging xs_k and xs_{k+1} on exact equality abs(C_k - 0.5 * W) <= 1e-12 * W.
    """
    if n <= 0:
        return math.nan
    if n == 1:
        return vals[0]
    for i in range(n):
        val_buf[i] = vals[i]
        w_buf[i] = weights[i]
        idx_buf[i] = i
    # Stable insertion sort (n <= ~16 in 6h COR2 trailing windows).
    for i in range(1, n):
        xv = val_buf[i]
        wv = w_buf[i]
        iv = idx_buf[i]
        j = i - 1
        while j >= 0 and (val_buf[j] > xv or (val_buf[j] == xv and idx_buf[j] > iv)):
            val_buf[j + 1] = val_buf[j]
            w_buf[j + 1] = w_buf[j]
            idx_buf[j + 1] = idx_buf[j]
            j -= 1
        val_buf[j + 1] = xv
        w_buf[j + 1] = wv
        idx_buf[j + 1] = iv

    w_tot = 0.0
    for i in range(n):
        w_tot += w_buf[i]
    if w_tot <= 0.0:
        return math.nan
    half = 0.5 * w_tot
    tol = 1e-12 * w_tot
    cum = 0.0
    for i in range(n):
        cum += w_buf[i]
        if cum >= half - tol:
            if abs(cum - half) <= tol and i + 1 < n:
                return 0.5 * (val_buf[i] + val_buf[i + 1])
            return val_buf[i]
    return val_buf[n - 1]


@numba.njit(cache=True)
def _unweighted_median_ready(vals: np.ndarray, n: int, buf: np.ndarray) -> float:
    """Exact unweighted sample median for sensitivity comparison."""
    if n <= 0:
        return math.nan
    if n == 1:
        return vals[0]
    for i in range(n):
        buf[i] = vals[i]
    for i in range(1, n):
        xv = buf[i]
        j = i - 1
        while j >= 0 and buf[j] > xv:
            buf[j + 1] = buf[j]
            j -= 1
        buf[j + 1] = xv
    mid = n // 2
    if n % 2 == 1:
        return buf[mid]
    return 0.5 * (buf[mid - 1] + buf[mid])


@numba.njit(cache=True)
def _persistence_and_scores_vec(vals: np.ndarray, weights: np.ndarray, n: int, denom_neff: float, h_scale: float,
                                idx_buf: np.ndarray, val_buf: np.ndarray, w_buf: np.ndarray):
    """Compute (B, Btm, Bpersist, Buwm, P, mu_w, m2_w, wm) for one matched fixed-radius vector."""
    if n <= 0:
        return math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan
    sw = 0.0
    swx = 0.0
    swx2 = 0.0
    for i in range(n):
        x = vals[i]
        if not math.isfinite(x):
            return math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan
        wi = weights[i]
        sw += wi
        swx += wi * x
        swx2 += wi * x * x
    if sw <= 0.0:
        return math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan, math.nan
    b_val = swx / denom_neff
    mu_w = swx / sw
    m2_w = swx2 / sw
    if m2_w > 0.0:
        p_fac = (mu_w * mu_w) / m2_w
        if p_fac > 1.0:
            p_fac = 1.0
        elif p_fac < 0.0:
            p_fac = 0.0
    else:
        p_fac = 0.0
    wm = _weighted_median_sorted_ready(vals, weights, n, idx_buf, val_buf, w_buf)
    uwm = _unweighted_median_ready(vals, n, val_buf)
    return b_val, h_scale * wm, p_fac * b_val, h_scale * uwm, p_fac, mu_w, m2_w, wm


@numba.njit(cache=True)
def _compute_group_tables_numba(
    h_pa: np.ndarray,
    v_pa: np.ndarray,
    w_t: np.ndarray,
    grp_masks: np.ndarray,
):
    """Precompute grid B0, Btm, Bpersist, Buwm, P and eligibility per unique temporal support group."""
    n_grp, n_m = grp_masks.shape
    n_r = h_pa.shape[1]
    b0_k = np.full((n_grp, n_r), math.nan, dtype=np.float64)
    btm_k = np.full((n_grp, n_r), math.nan, dtype=np.float64)
    bp_k = np.full((n_grp, n_r), math.nan, dtype=np.float64)
    buwm_k = np.full((n_grp, n_r), math.nan, dtype=np.float64)
    p_k = np.full((n_grp, n_r), math.nan, dtype=np.float64)
    elig_k = np.zeros((n_grp, n_r), dtype=np.bool_)

    vals = np.empty(n_m, dtype=np.float64)
    ws = np.empty(n_m, dtype=np.float64)
    idx_buf = np.empty(n_m, dtype=np.int32)
    val_buf = np.empty(n_m, dtype=np.float64)
    w_buf = np.empty(n_m, dtype=np.float64)

    for g in range(n_grp):
        cnt = 0
        sw = 0.0
        sw2 = 0.0
        for m in range(n_m):
            if grp_masks[g, m]:
                wi = w_t[m]
                ws[cnt] = wi
                sw += wi
                sw2 += wi * wi
                cnt += 1
        if cnt == 0 or sw <= 0.0 or sw2 <= 0.0:
            continue
        neff = (sw * sw) / sw2
        denom = math.sqrt(neff)
        h_scale = sw / denom

        for k in range(n_r):
            ok = True
            c_idx = 0
            for m in range(n_m):
                if grp_masks[g, m]:
                    if v_pa[m, k] < 0.5:
                        ok = False
                        break
                    xv = float(h_pa[m, k])
                    if not math.isfinite(xv):
                        ok = False
                        break
                    vals[c_idx] = xv
                    c_idx += 1
            if ok:
                elig_k[g, k] = True
                b0, btm, bp, buwm, pf, _, _, _ = _persistence_and_scores_vec(
                    vals, ws, cnt, denom, h_scale, idx_buf, val_buf, w_buf
                )
                b0_k[g, k] = b0
                btm_k[g, k] = btm
                bp_k[g, k] = bp
                buwm_k[g, k] = buwm
                p_k[g, k] = pf

    return b0_k, btm_k, bp_k, buwm_k, p_k, elig_k


@numba.njit(cache=True)
def _solve_d40c_pa_numba(
    h_pa: np.ndarray,
    w_t: np.ndarray,
    grp_masks: np.ndarray,
    b0_k: np.ndarray,
    btm_k: np.ndarray,
    bp_k: np.ndarray,
    buwm_k: np.ndarray,
    elig_k: np.ndarray,
    ev_move_flat: np.ndarray,
    valid_move_flat: np.ndarray,
    group_id_flat: np.ndarray,
    r_min_flat: np.ndarray,
    r_max_flat: np.ndarray,
    k_lo_flat: np.ndarray,
    k_hi_flat: np.ndarray,
    has_grid_flat: np.ndarray,
    i0_lo_flat: np.ndarray,
    w_lo_flat: np.ndarray,
    i0_hi_flat: np.ndarray,
    w_hi_flat: np.ndarray,
    elig_lo_flat: np.ndarray,
    elig_hi_flat: np.ndarray,
    r_bins_px: np.ndarray,
):
    """Single-pass per-PA solver for C0, C1-A, C1-B, C1-C, Buwm_max, and corresponding source radii."""
    n_cells, n_m = valid_move_flat.shape
    out_b0 = np.full(n_cells, math.nan, dtype=np.float64)
    out_btm = np.full(n_cells, math.nan, dtype=np.float64)
    out_bp = np.full(n_cells, math.nan, dtype=np.float64)
    out_buwm = np.full(n_cells, math.nan, dtype=np.float64)
    out_otm = np.full(n_cells, math.nan, dtype=np.float64)
    rho_b0 = np.full(n_cells, math.nan, dtype=np.float64)
    rho_btm = np.full(n_cells, math.nan, dtype=np.float64)
    rho_bp = np.full(n_cells, math.nan, dtype=np.float64)

    n_grp = grp_masks.shape[0]
    grp_denom = np.zeros(n_grp, dtype=np.float64)
    grp_h = np.zeros(n_grp, dtype=np.float64)
    for g in range(n_grp):
        sw = 0.0
        sw2 = 0.0
        for m in range(n_m):
            if grp_masks[g, m]:
                wi = w_t[m]
                sw += wi
                sw2 += wi * wi
        if sw > 0.0 and sw2 > 0.0:
            neff = (sw * sw) / sw2
            grp_denom[g] = math.sqrt(neff)
            grp_h[g] = sw / grp_denom[g]

    vals = np.empty(n_m, dtype=np.float64)
    ws = np.empty(n_m, dtype=np.float64)
    idx_buf = np.empty(n_m, dtype=np.int32)
    val_buf = np.empty(n_m, dtype=np.float64)
    w_buf = np.empty(n_m, dtype=np.float64)

    for c in range(n_cells):
        g = group_id_flat[c]
        if g < 0:
            continue
        denom = grp_denom[g]
        h_scale = grp_h[g]
        if denom <= 0.0:
            continue

        # Matched Outward weighted median Otm over the exact outward samples
        cnt_o = 0
        for m in range(n_m):
            if valid_move_flat[c, m]:
                vals[cnt_o] = float(ev_move_flat[c, m])
                ws[cnt_o] = w_t[m]
                cnt_o += 1
        if cnt_o > 0:
            out_otm[c] = h_scale * _weighted_median_sorted_ready(vals, ws, cnt_o, idx_buf, val_buf, w_buf)

        best_b0 = -math.inf
        best_r_b0 = math.nan
        best_btm = -math.inf
        best_r_btm = math.nan
        best_bp = -math.inf
        best_r_bp = math.nan
        best_buwm = -math.inf

        if has_grid_flat[c]:
            k0 = k_lo_flat[c]
            k1 = k_hi_flat[c]
            for k in range(k0, k1 + 1):
                if elig_k[g, k]:
                    v0 = b0_k[g, k]
                    if math.isfinite(v0) and v0 >= best_b0:
                        best_b0 = v0
                        best_r_b0 = r_bins_px[k]
                    vt = btm_k[g, k]
                    if math.isfinite(vt) and vt >= best_btm:
                        best_btm = vt
                        best_r_btm = r_bins_px[k]
                    vp = bp_k[g, k]
                    if math.isfinite(vp) and vp >= best_bp:
                        best_bp = vp
                        best_r_bp = r_bins_px[k]
                    vu = buwm_k[g, k]
                    if math.isfinite(vu) and vu >= best_buwm:
                        best_buwm = vu

        # Exact endpoint evaluation at r_min and r_max: linear b0_k interpolation for exact D1-F C0 parity,
        # exact per-sample interpolation for nonlinear Btm/Bpersist/Buwm.
        if elig_lo_flat[c]:
            il = i0_lo_flat[c]
            wl = w_lo_flat[c]
            s0_l = (1.0 - wl) * b0_k[g, il] + wl * b0_k[g, il + 1]
            if math.isfinite(s0_l) and s0_l > best_b0:
                best_b0 = s0_l
                best_r_b0 = r_min_flat[c]
            cnt_l = 0
            ok_l = True
            for m in range(n_m):
                if grp_masks[g, m]:
                    xv = (1.0 - wl) * float(h_pa[m, il]) + wl * float(h_pa[m, il + 1])
                    if not math.isfinite(xv):
                        ok_l = False
                        break
                    vals[cnt_l] = xv
                    ws[cnt_l] = w_t[m]
                    cnt_l += 1
            if ok_l and cnt_l > 0:
                _, st_l, sp_l, su_l, _, _, _, _ = _persistence_and_scores_vec(
                    vals, ws, cnt_l, denom, h_scale, idx_buf, val_buf, w_buf
                )
                if math.isfinite(st_l) and st_l > best_btm:
                    best_btm = st_l
                    best_r_btm = r_min_flat[c]
                if math.isfinite(sp_l) and sp_l > best_bp:
                    best_bp = sp_l
                    best_r_bp = r_min_flat[c]
                if math.isfinite(su_l) and su_l > best_buwm:
                    best_buwm = su_l

        if elig_hi_flat[c]:
            ih = i0_hi_flat[c]
            wh = w_hi_flat[c]
            s0_h = (1.0 - wh) * b0_k[g, ih] + wh * b0_k[g, ih + 1]
            if math.isfinite(s0_h) and s0_h > best_b0:
                best_b0 = s0_h
                best_r_b0 = r_max_flat[c]
            cnt_h = 0
            ok_h = True
            for m in range(n_m):
                if grp_masks[g, m]:
                    xv = (1.0 - wh) * float(h_pa[m, ih]) + wh * float(h_pa[m, ih + 1])
                    if not math.isfinite(xv):
                        ok_h = False
                        break
                    vals[cnt_h] = xv
                    ws[cnt_h] = w_t[m]
                    cnt_h += 1
            if ok_h and cnt_h > 0:
                _, st_h, sp_h, su_h, _, _, _, _ = _persistence_and_scores_vec(
                    vals, ws, cnt_h, denom, h_scale, idx_buf, val_buf, w_buf
                )
                if math.isfinite(st_h) and st_h > best_btm:
                    best_btm = st_h
                    best_r_btm = r_max_flat[c]
                if math.isfinite(sp_h) and sp_h > best_bp:
                    best_bp = sp_h
                    best_r_bp = r_max_flat[c]
                if math.isfinite(su_h) and su_h > best_buwm:
                    best_buwm = su_h

        if best_b0 > -math.inf:
            out_b0[c] = best_b0
            rho_b0[c] = best_r_b0
        if best_btm > -math.inf:
            out_btm[c] = best_btm
            rho_btm[c] = best_r_btm
        if best_bp > -math.inf:
            out_bp[c] = best_bp
            rho_bp[c] = best_r_bp
        if best_buwm > -math.inf:
            out_buwm[c] = best_buwm

    return out_b0, out_btm, out_bp, out_buwm, out_otm, rho_b0, rho_btm, rho_bp


def compute_local_onset_at_t(
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    ts_unix_utc: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    is_first: bool,
    tau_hours: float = 3.0,
) -> Dict[str, np.ndarray]:
    """Compute strictly causal local-onset statistics (historical max/mean/wmed excluding t_idx).

    Returns arrays in (n_pa, n_r) shape:
      current_input, hist_count, hist_mean, hist_wmed, hist_max, novelty_available,
      d_onset, eta, coeff_c2s, coeff_c2h_025, coeff_c2h_050, coeff_c2h_075.
    """
    _, n_r, n_pa = vol_ev.shape
    prev_idx = win_indices[win_indices < t_idx]
    cur_i = vol_ev[t_idx].T.astype(np.float64)
    cur_v = vol_val[t_idx].T.astype(bool)

    shape = (n_pa, n_r)
    hist_count = np.zeros(shape, dtype=np.int16)
    hist_mean = np.full(shape, np.nan, dtype=np.float64)
    hist_wmed = np.full(shape, np.nan, dtype=np.float64)
    hist_max = np.full(shape, np.nan, dtype=np.float64)
    novelty_avail = np.zeros(shape, dtype=bool)
    d_onset = np.full(shape, np.nan, dtype=np.float64)
    eta = np.zeros(shape, dtype=np.float64)

    if len(prev_idx) > 0:
        t_cur = float(ts_unix_utc[t_idx])
        dt_sec = (ts_unix_utc[prev_idx] - t_cur).astype(np.float64)
        w_prev = np.exp(dt_sec / (float(tau_hours) * 3600.0))
        hp = np.transpose(vol_ev[prev_idx].astype(np.float64), (2, 1, 0))  # (pa, r, m)
        vp = np.transpose(vol_val[prev_idx].astype(bool), (2, 1, 0)) & np.isfinite(hp)

        cnt = vp.sum(axis=2, dtype=np.int16)
        hist_count[:] = cnt
        has_h = cnt > 0
        novelty_avail[:] = cur_v & has_h

        w_masked = np.where(vp, w_prev[None, None, :], 0.0)
        sw = w_masked.sum(axis=2)
        hist_mean[has_h] = (w_masked * np.where(vp, hp, 0.0)).sum(axis=2)[has_h] / sw[has_h]
        h_max_raw = np.where(vp, hp, -np.inf).max(axis=2)
        hist_max[has_h] = h_max_raw[has_h]

        # Vectorized/short-loop weighted median per valid cell with history
        pa_i, r_i = np.nonzero(has_h)
        idx_buf = np.empty(len(prev_idx), dtype=np.int32)
        val_buf = np.empty(len(prev_idx), dtype=np.float64)
        w_buf = np.empty(len(prev_idx), dtype=np.float64)
        vals = np.empty(len(prev_idx), dtype=np.float64)
        ws = np.empty(len(prev_idx), dtype=np.float64)
        for p_k, r_k in zip(pa_i, r_i):
            c_n = 0
            for m in range(len(prev_idx)):
                if vp[p_k, r_k, m]:
                    vals[c_n] = hp[p_k, r_k, m]
                    ws[c_n] = w_prev[m]
                    c_n += 1
            hist_wmed[p_k, r_k] = _weighted_median_sorted_ready(vals, ws, c_n, idx_buf, val_buf, w_buf)

        ok = novelty_avail & np.isfinite(cur_i)
        d_val = np.maximum(0.0, cur_i - hist_max)
        d_onset[ok] = d_val[ok]
        pos_i = ok & (cur_i > 0.0)
        eta[pos_i] = np.clip(d_val[pos_i] / cur_i[pos_i], 0.0, 1.0)

    if is_first:
        c2s = np.full(shape, 0.5, dtype=np.float64)
        c2h_025 = np.full(shape, 0.5, dtype=np.float64)
        c2h_050 = np.full(shape, 0.5, dtype=np.float64)
        c2h_075 = np.full(shape, 0.5, dtype=np.float64)
    else:
        c2s = np.where(novelty_avail, 1.0 - 0.5 * eta, 1.0)
        c2h_025 = np.where(novelty_avail & (eta >= 0.25), 0.5, 1.0)
        c2h_050 = np.where(novelty_avail & (eta >= 0.50), 0.5, 1.0)
        c2h_075 = np.where(novelty_avail & (eta >= 0.75), 0.5, 1.0)

    return dict(
        current_input=cur_i.astype(np.float32),
        hist_count=hist_count,
        hist_mean=hist_mean.astype(np.float32),
        hist_wmed=hist_wmed.astype(np.float32),
        hist_max=hist_max.astype(np.float32),
        novelty_available=novelty_avail,
        d_onset=d_onset.astype(np.float32),
        eta=eta.astype(np.float32),
        coeff_c2s=c2s.astype(np.float64),
        coeff_c2h_025=c2h_025.astype(np.float64),
        coeff_c2h_050=c2h_050.astype(np.float64),
        coeff_c2h_075=c2h_075.astype(np.float64),
    )


def compute_d40c_volumes_at_t(
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_bins_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    v_grid_kms: np.ndarray,
    rsun_px: float,
    tau_hours: Optional[float] = 3.0,
    _shared_geometry: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """Single-pass computation of Outward O, Otm, B0, Btm, Bpersist, Buwm, and source radii."""
    _, n_r, n_pa = vol_ev.shape
    n_v = len(v_grid_kms)
    n_m = len(win_indices)
    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)
    n_cells = n_v * n_r
    r_bins_f64 = np.asarray(r_bins_px, dtype=np.float64)

    t_prep0 = perf_counter()
    t_cur = float(ts_unix_utc[t_idx])
    dt_sec = (ts_unix_utc[win_indices] - t_cur).astype(np.float64)
    dt_key = np.round(dt_sec, 3).tobytes()
    geo_bucket = _shared_geometry.setdefault(dt_key, {}) if _shared_geometry is not None else None
    if geo_bucket is not None and "trajectory" in geo_bucket:
        w_t, r_traj, in_fov, i0, w, m_idx = geo_bucket["trajectory"]
    else:
        w_t = np.ones(n_m, dtype=np.float64) if tau_hours is None else np.exp(dt_sec / (float(tau_hours) * 3600.0))
        v_px_s = kms_to_px_per_sec(v_grid_kms.astype(np.float64), rsun_px)
        r_traj = r_bins_px[None, :, None].astype(np.float64) + v_px_s[:, None, None] * dt_sec[None, None, :]
        in_fov = (r_traj >= r0) & (r_traj <= r1)
        idx_f = (r_traj - r0) / dr
        i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
        w = np.clip((idx_f - i0).astype(np.float32), 0.0, 1.0)
        m_idx = np.arange(n_m, dtype=np.int32)[None, None, :]
        if geo_bucket is not None:
            geo_bucket["trajectory"] = (w_t, r_traj, in_fov, i0, w, m_idx)

    shape_out = (n_pa, n_r, n_v)
    s_out = np.full(shape_out, np.nan, dtype=np.float64)
    s_otm = np.full(shape_out, np.nan, dtype=np.float64)
    b_b0 = np.full(shape_out, np.nan, dtype=np.float64)
    b_btm = np.full(shape_out, np.nan, dtype=np.float64)
    b_bp = np.full(shape_out, np.nan, dtype=np.float64)
    b_buwm = np.full(shape_out, np.nan, dtype=np.float64)
    rho_b0 = np.full(shape_out, np.nan, dtype=np.float32)
    rho_btm = np.full(shape_out, np.nan, dtype=np.float32)
    rho_bp = np.full(shape_out, np.nan, dtype=np.float32)
    n_valid_out = np.zeros(shape_out, dtype=np.int16)
    n_eff_out = np.zeros(shape_out, dtype=np.float32)
    cur_contrib_out = np.zeros(shape_out, dtype=np.float32)
    hist_contrib_out = np.zeros(shape_out, dtype=np.float32)

    h_win = vol_ev[win_indices].astype(np.float32)
    v_win = vol_val[win_indices].astype(np.float32)
    cur_pos_in_win = np.flatnonzero(win_indices == t_idx)
    cur_m = int(cur_pos_in_win[0]) if len(cur_pos_in_win) else -1

    def _precompute_groups(mask_bool_3d: np.ndarray):
        packed = np.packbits(mask_bool_3d.reshape(-1, n_m), axis=1)
        void_view = packed.view(np.dtype((np.void, packed.shape[1]))).ravel()
        _, first_idx, inv_m = np.unique(void_view, return_index=True, return_inverse=True)
        flat_bool = mask_bool_3d.reshape(-1, n_m)
        tol = 1e-9

        group_id_flat = np.full(n_cells, -1, dtype=np.int32)
        r_min_flat = np.zeros(n_cells, dtype=np.float64)
        r_max_flat = np.zeros(n_cells, dtype=np.float64)
        k_lo_flat = np.zeros(n_cells, dtype=np.int32)
        k_hi_flat = np.zeros(n_cells, dtype=np.int32)
        has_grid_flat = np.zeros(n_cells, dtype=bool)
        i0_lo_flat = np.zeros(n_cells, dtype=np.int32)
        w_lo_flat = np.zeros(n_cells, dtype=np.float64)
        i0_hi_flat = np.zeros(n_cells, dtype=np.int32)
        w_hi_flat = np.zeros(n_cells, dtype=np.float64)
        m_vecs = []
        grp_masks_list = []

        gid = 0
        r_traj_flat = r_traj.reshape(n_cells, n_m)
        for uid, f_idx in enumerate(first_idx):
            m_vec = flat_bool[f_idx]
            if not np.any(m_vec):
                continue
            sel_flat = inv_m == uid
            r_sub = r_traj_flat[sel_flat][:, m_vec]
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

            group_id_flat[sel_flat] = gid
            r_min_flat[sel_flat] = r_min_arr
            r_max_flat[sel_flat] = r_max_arr
            k_lo_flat[sel_flat] = k_lo_c
            k_hi_flat[sel_flat] = k_hi_c
            has_grid_flat[sel_flat] = has_grid
            i0_lo_flat[sel_flat] = i0_lo
            w_lo_flat[sel_flat] = w_lo
            i0_hi_flat[sel_flat] = i0_hi
            w_hi_flat[sel_flat] = w_hi
            m_vecs.append((m_vec, sel_flat, i0_lo, w_lo, i0_hi, w_hi))
            grp_masks_list.append(m_vec)
            gid += 1

        grp_masks = np.asarray(grp_masks_list, dtype=bool) if gid > 0 else np.zeros((0, n_m), dtype=bool)
        return dict(
            m_vecs=m_vecs,
            grp_masks=grp_masks,
            group_id_flat=group_id_flat,
            r_min_flat=r_min_flat,
            r_max_flat=r_max_flat,
            k_lo_flat=k_lo_flat,
            k_hi_flat=k_hi_flat,
            has_grid_flat=has_grid_flat,
            i0_lo_flat=i0_lo_flat,
            w_lo_flat=w_lo_flat,
            i0_hi_flat=i0_hi_flat,
            w_hi_flat=w_hi_flat,
        )

    if geo_bucket is not None and "groups" in geo_bucket:
        fov_groups, pa_groups_cache = geo_bucket["groups"]
    else:
        fov_groups = _precompute_groups(in_fov)
        pa_groups_cache = {}
        if geo_bucket is not None:
            geo_bucket["groups"] = fov_groups, pa_groups_cache

    profile_s = perf_counter() - t_prep0
    kernel_s = 0.0

    for pa in range(n_pa):
        t0 = perf_counter()
        h_pa = h_win[:, :, pa]
        v_pa = v_win[:, :, pa]
        all_pa_valid = bool(np.all(v_pa >= 0.5)) and bool(np.all(np.isfinite(h_pa)))
        near_zero = all_pa_valid and float(np.max(np.abs(h_pa))) <= 1e-6
        if near_zero:
            nv_fov = np.sum(in_fov, axis=2, dtype=np.int16).T
            w_val_fov = np.where(in_fov, w_t[None, None, :], 0.0)
            sw_fov = np.sum(w_val_fov, axis=2, dtype=np.float64).T
            sw2_fov = np.sum(w_val_fov ** 2, axis=2, dtype=np.float64).T
            ne_fov = np.where(sw2_fov > 0.0, (sw_fov ** 2) / np.maximum(sw2_fov, 1e-30), 0.0)
            has_v = nv_fov > 0
            zmap = np.where(has_v, 0.0, np.nan)
            s_out[pa] = zmap
            s_otm[pa] = zmap
            b_b0[pa] = zmap
            b_btm[pa] = zmap
            b_bp[pa] = zmap
            b_buwm[pa] = zmap
            n_valid_out[pa] = nv_fov
            n_eff_out[pa] = ne_fov.astype(np.float32)
            profile_s += perf_counter() - t0
            continue

        ev_move = (1.0 - w) * h_pa[m_idx, i0] + w * h_pa[m_idx, i0 + 1]
        if all_pa_valid:
            valid_move = in_fov
            gpack = fov_groups
        else:
            val_ok_grid = (v_pa >= 0.5) & np.isfinite(h_pa)
            v_key = val_ok_grid.tobytes()
            if v_key in pa_groups_cache:
                gpack, valid_move = pa_groups_cache[v_key]
            else:
                val_move_i = (((1.0 - w) * v_pa[m_idx, i0] + w * v_pa[m_idx, i0 + 1]) >= 0.5) & np.isfinite(ev_move)
                valid_move = in_fov & val_move_i
                gpack = _precompute_groups(valid_move)
                pa_groups_cache[v_key] = (gpack, valid_move)

        nv = np.sum(valid_move, axis=2, dtype=np.int16)
        w_valid = np.where(valid_move, w_t[None, None, :], 0.0)
        sum_w_map = np.sum(w_valid, axis=2, dtype=np.float64)
        sum_w2_map = np.sum(w_valid ** 2, axis=2, dtype=np.float64)
        n_eff_map = np.where(sum_w2_map > 0.0, (sum_w_map ** 2) / np.maximum(sum_w2_map, 1e-30), 0.0)
        w_sum_e = np.sum(w_valid * np.where(valid_move, ev_move, 0.0), axis=2, dtype=np.float64)
        denom_map = np.sqrt(np.maximum(n_eff_map, 1e-30))
        s_out_map = np.where(n_eff_map > 0.0, w_sum_e / denom_map, np.nan)

        if cur_m >= 0:
            cur_contrib_pa = np.where(
                n_eff_map > 0.0,
                np.where(valid_move[:, :, cur_m], w_t[cur_m] * ev_move[:, :, cur_m], 0.0) / denom_map,
                0.0,
            )
        else:
            cur_contrib_pa = np.zeros((n_v, n_r), dtype=np.float64)
        hist_contrib_pa = np.where(n_eff_map > 0.0, s_out_map - cur_contrib_pa, 0.0)

        elig_lo_flat = np.zeros(n_cells, dtype=bool)
        elig_hi_flat = np.zeros(n_cells, dtype=bool)
        if all_pa_valid:
            elig_lo_flat[:] = True
            elig_hi_flat[:] = True
        else:
            v_ok = np.where((v_pa >= 0.5) & np.isfinite(h_pa), 1.0, 0.0)
            for m_vec, sel_flat, i0_lo, w_lo, i0_hi, w_hi in gpack["m_vecs"]:
                v_sub = v_ok[m_vec, :]
                elig_lo_flat[sel_flat] = np.all(((1.0 - w_lo[None, :]) * v_sub[:, i0_lo] + w_lo[None, :] * v_sub[:, i0_lo + 1]) >= 0.5, axis=0)
                elig_hi_flat[sel_flat] = np.all(((1.0 - w_hi[None, :]) * v_sub[:, i0_hi] + w_hi[None, :] * v_sub[:, i0_hi + 1]) >= 0.5, axis=0)
        profile_s += perf_counter() - t0

        t_n0 = perf_counter()
        b0_k, btm_k, bp_k, buwm_k, _, elig_k = _compute_group_tables_numba(
            h_pa, v_pa, w_t, gpack["grp_masks"]
        )
        # Match NumPy summation order for B0 so C0 reproduces D1-F/D40-B S0 bit-for-bit across all 339 obs.
        for gid_k, (m_vec, _, _, _, _, _) in enumerate(gpack["m_vecs"]):
            w_sub = w_t[m_vec]
            sw = float(np.sum(w_sub))
            sw2 = float(np.sum(w_sub ** 2))
            if sw > 0.0 and sw2 > 0.0:
                b0_k[gid_k] = np.sum(w_sub[:, None] * h_pa[m_vec, :], axis=0, dtype=np.float64) / math.sqrt((sw * sw) / sw2)
        fb0, fbtm, fbp, fbuwm, fotm, rb0, rbtm, rbp = _solve_d40c_pa_numba(
            h_pa, w_t, gpack["grp_masks"],
            b0_k, btm_k, bp_k, buwm_k, elig_k,
            ev_move.reshape(n_cells, n_m), valid_move.reshape(n_cells, n_m),
            gpack["group_id_flat"], gpack["r_min_flat"], gpack["r_max_flat"],
            gpack["k_lo_flat"], gpack["k_hi_flat"], gpack["has_grid_flat"],
            gpack["i0_lo_flat"], gpack["w_lo_flat"], gpack["i0_hi_flat"], gpack["w_hi_flat"],
            elig_lo_flat, elig_hi_flat, r_bins_f64,
        )
        kernel_s += perf_counter() - t_n0

        s_out[pa] = s_out_map.T
        s_otm[pa] = fotm.reshape(n_v, n_r).T
        b_b0[pa] = fb0.reshape(n_v, n_r).T
        b_btm[pa] = fbtm.reshape(n_v, n_r).T
        b_bp[pa] = fbp.reshape(n_v, n_r).T
        b_buwm[pa] = fbuwm.reshape(n_v, n_r).T
        rho_b0[pa] = rb0.reshape(n_v, n_r).T.astype(np.float32)
        rho_btm[pa] = rbtm.reshape(n_v, n_r).T.astype(np.float32)
        rho_bp[pa] = rbp.reshape(n_v, n_r).T.astype(np.float32)
        n_valid_out[pa] = nv.T
        n_eff_out[pa] = n_eff_map.T.astype(np.float32)
        cur_contrib_out[pa] = cur_contrib_pa.T.astype(np.float32)
        hist_contrib_out[pa] = hist_contrib_pa.T.astype(np.float32)

    return dict(
        outward=s_out,
        outward_tm=s_otm,
        B0=b_b0,
        Btm=b_btm,
        Bpersist=b_bp,
        Buwm=b_buwm,
        rho_B0=rho_b0,
        rho_Btm=rho_btm,
        rho_Bpersist=rho_bp,
        n_valid=n_valid_out,
        n_eff=n_eff_out,
        cur_contrib=cur_contrib_out,
        hist_contrib=hist_contrib_out,
        timing=np.array([profile_s, kernel_s], dtype=np.float64),
    )


def _mode_keys(mode: str) -> Tuple[str, str]:
    """Return (outward_key, static_key) for mode."""
    if mode in ("C0", "C2-S", "C2-H"):
        return "outward", "B0"
    if mode in ("C1-A", "C3-A"):
        return "outward", "Btm"
    if mode in ("C1-B", "C3-B"):
        return "outward", "Bpersist"
    if mode == "C1-C":
        return "outward_tm", "Btm"
    if mode == "UWM":
        return "outward", "Buwm"
    raise ValueError(f"Unknown D40-C mode {mode!r}")


def select_mode_velocity_map(
    vol: Dict[str, np.ndarray],
    mode: str,
    current_valid: np.ndarray,
    velocities: np.ndarray,
    coeff: Union[float, np.ndarray],
    frozen_vel_idx: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Select argmax_v(O - c * B) using exact float64 difference before float32 cast."""
    out_key, stat_key = _mode_keys(mode)
    s_out = vol[out_key]
    b_stat = vol[stat_key]
    n_pa, n_r, _ = s_out.shape
    c_arr = np.broadcast_to(np.asarray(coeff, dtype=np.float64), (n_pa, n_r))[:, :, None]

    # Match D1-F float64 subtraction before float32 cast so exact ties remain bit-identical.
    score_v = (s_out - c_arr * b_stat).astype(np.float32)
    valid_v = np.isfinite(score_v) & (vol["n_valid"] > 0) & current_valid[:, :, None]

    if frozen_vel_idx is None:
        masked = np.where(valid_v, score_v, -1e9)
        vel_idx = np.argmax(masked, axis=-1).astype(np.int16)
    else:
        vel_idx = np.asarray(frozen_vel_idx, dtype=np.int16)

    has_valid = np.take_along_axis(valid_v, vel_idx[:, :, None], axis=-1)[..., 0]
    best_signed = np.take_along_axis(score_v, vel_idx[:, :, None], axis=-1)[..., 0]
    evidence = np.where(has_valid, np.maximum(best_signed, 0.0), np.nan).astype(np.float32)
    signed = np.where(has_valid, best_signed, np.nan).astype(np.float32)
    outward_sel = np.where(has_valid, np.take_along_axis(s_out, vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    static_sel = np.where(has_valid, np.take_along_axis(b_stat, vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)

    rho_map_key = "rho_B0" if stat_key == "B0" else ("rho_Btm" if stat_key in ("Btm", "Buwm") else "rho_Bpersist")
    rho_sel = np.where(has_valid, np.take_along_axis(vol[rho_map_key], vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)

    nv_sel = np.where(has_valid, np.take_along_axis(vol["n_valid"], vel_idx[:, :, None], axis=-1)[..., 0], 0).astype(np.int16)
    ne_sel = np.where(has_valid, np.take_along_axis(vol["n_eff"], vel_idx[:, :, None], axis=-1)[..., 0], 0.0).astype(np.float32)
    vel_sel = np.where(has_valid, velocities[vel_idx], np.nan).astype(np.float32)
    cur_c = np.where(has_valid, np.take_along_axis(vol["cur_contrib"], vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    hist_c = np.where(has_valid, np.take_along_axis(vol["hist_contrib"], vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)

    return dict(
        valid=has_valid,
        evidence=evidence,
        signed=signed,
        outward=outward_sel,
        static=static_sel,
        rho_opt=rho_sel,
        n_valid=nv_sel,
        n_eff=ne_sel,
        vel_idx=vel_idx,
        velocity=vel_sel,
        cur_contrib=cur_c,
        hist_contrib=hist_c,
        coeff_used=c_arr[..., 0].astype(np.float32),
    )


def compute_detailed_static_profile(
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
    tau_hours: float = 3.0,
) -> Dict[str, object]:
    """Compute complete fixed-radius temporal profiles and leave-one-out audit for one hypothesis."""
    _, n_r, _ = vol_ev.shape
    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)
    t_cur = float(ts_unix_utc[t_idx])
    vp = float(kms_to_px_per_sec(np.array([v_kms], dtype=np.float64), rsun_px)[0])

    dt = (ts_unix_utc[win_indices] - t_cur).astype(np.float64)
    r_traj = float(r_bins_px[r_idx]) + vp * dt
    in_fov = (r_traj >= r0) & (r_traj <= r1)
    idx_f = (r_traj - r0) / dr
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
    alpha = np.clip(idx_f - i0, 0.0, 1.0)

    h_win = vol_ev[win_indices, :, pa_idx].astype(np.float64)
    v_win = vol_val[win_indices, :, pa_idx].astype(np.float64)
    ev_out = (1.0 - alpha) * h_win[np.arange(len(win_indices)), i0] + alpha * h_win[np.arange(len(win_indices)), i0 + 1]
    val_out = ((1.0 - alpha) * v_win[np.arange(len(win_indices)), i0] + alpha * v_win[np.arange(len(win_indices)), i0 + 1]) >= 0.5
    valid = in_fov & val_out & np.isfinite(ev_out)
    valid_pos = np.flatnonzero(valid)
    valid_indices = win_indices[valid_pos]
    if len(valid_indices) == 0:
        return dict(valid=False, n_valid=0)

    w_all = np.exp(dt[valid_pos] / (float(tau_hours) * 3600.0))
    sw = float(np.sum(w_all))
    sw2 = float(np.sum(w_all ** 2))
    neff = (sw * sw) / sw2
    denom = math.sqrt(neff)
    h_scale = sw / denom

    out_samples = ev_out[valid_pos]
    idx_buf = np.empty(len(valid_indices), dtype=np.int32)
    val_buf = np.empty(len(valid_indices), dtype=np.float64)
    w_buf = np.empty(len(valid_indices), dtype=np.float64)
    otm = h_scale * _weighted_median_sorted_ready(out_samples, w_all, len(valid_indices), idx_buf, val_buf, w_buf)
    outward = float(np.sum(w_all * out_samples) / denom)

    r_min = float(np.min(r_traj[valid_pos]))
    r_max = float(np.max(r_traj[valid_pos]))
    tol = 1e-9
    k_lo = int(np.ceil((r_min - r0 - tol) / dr))
    k_hi = int(np.floor((r_max - r0 + tol) / dr))
    c_radii = []
    b0_arr, btm_arr, bp_arr, buwm_arr, p_arr = [], [], [], [], []
    wmean_arr, m2_arr, wm_arr, uwm_arr = [], [], [], []
    samples_mat = []

    def _eval_rho(x_vec: np.ndarray, rk: float) -> None:
        b0, btm, bp, buwm, pf, mu_w, m2_w, wm = _persistence_and_scores_vec(
            x_vec, w_all, len(valid_indices), denom, h_scale, idx_buf, val_buf, w_buf
        )
        uwm = _unweighted_median_ready(x_vec, len(valid_indices), val_buf)
        c_radii.append(rk)
        b0_arr.append(b0)
        btm_arr.append(btm)
        bp_arr.append(bp)
        buwm_arr.append(buwm)
        p_arr.append(pf)
        wmean_arr.append(mu_w)
        m2_arr.append(m2_w)
        wm_arr.append(wm)
        uwm_arr.append(uwm)
        samples_mat.append(x_vec.copy())

    h_sub = vol_ev[valid_indices, :, pa_idx].astype(np.float64)
    v_sub = vol_val[valid_indices, :, pa_idx] & np.isfinite(h_sub)
    for k in range(max(0, k_lo), min(n_r - 1, k_hi) + 1):
        if np.all(v_sub[:, k]):
            _eval_rho(h_sub[:, k], float(r_bins_px[k]))

    for r_end in (r_min, r_max):
        if len(c_radii) > 0 and min(abs(r_end - x) for x in c_radii) <= 1e-6:
            continue
        ix = int(np.clip(np.floor((r_end - r0) / dr), 0, n_r - 2))
        ax = float(np.clip((r_end - r0) / dr - ix, 0.0, 1.0))
        if np.all(((1.0 - ax) * v_sub[:, ix].astype(float) + ax * v_sub[:, ix + 1].astype(float)) >= 0.5):
            _eval_rho((1.0 - ax) * h_sub[:, ix] + ax * h_sub[:, ix + 1], r_end)

    c_radii_np = np.asarray(c_radii, dtype=np.float64)
    order = np.argsort(c_radii_np)
    c_radii_np = c_radii_np[order]
    b0_np = np.asarray(b0_arr, dtype=np.float64)[order]
    btm_np = np.asarray(btm_arr, dtype=np.float64)[order]
    bp_np = np.asarray(bp_arr, dtype=np.float64)[order]
    buwm_np = np.asarray(buwm_arr, dtype=np.float64)[order]
    p_np = np.asarray(p_arr, dtype=np.float64)[order]
    wmean_np = np.asarray(wmean_arr, dtype=np.float64)[order]
    m2_np = np.asarray(m2_arr, dtype=np.float64)[order]
    wm_np = np.asarray(wm_arr, dtype=np.float64)[order]
    uwm_np = np.asarray(uwm_arr, dtype=np.float64)[order]
    samples_np = np.asarray(samples_mat, dtype=np.float64)[order]

    idx_b0 = int(len(b0_np) - 1 - np.argmax(b0_np[::-1]))
    idx_btm = int(len(btm_np) - 1 - np.argmax(btm_np[::-1]))
    idx_bp = int(len(bp_np) - 1 - np.argmax(bp_np[::-1]))
    return dict(
        valid=True,
        n_valid=int(len(valid_indices)),
        n_eff=float(neff),
        sum_w=float(sw),
        h_scale=float(h_scale),
        valid_indices=valid_indices,
        historical_utc=ts_unix_utc[valid_indices].copy(),
        weights=w_all,
        norm_weights=w_all / sw,
        max_norm_weight=float(np.max(w_all) / sw),
        outward=outward,
        outward_tm=float(otm),
        outward_radii=r_traj[valid_pos],
        outward_samples=out_samples,
        outward_contrib=w_all * out_samples / denom,
        candidate_radii=c_radii_np,
        candidate_b0=b0_np,
        candidate_btm=btm_np,
        candidate_bp=bp_np,
        candidate_buwm=buwm_np,
        candidate_p=p_np,
        candidate_wmean=wmean_np,
        candidate_m2=m2_np,
        candidate_wmed=wm_np,
        candidate_uwmed=uwm_np,
        candidate_samples=samples_np,
        b0_max=float(b0_np[idx_b0]),
        rho_b0=float(c_radii_np[idx_b0]),
        btm_max=float(btm_np[idx_btm]),
        rho_btm=float(c_radii_np[idx_btm]),
        bp_max=float(bp_np[idx_bp]),
        rho_bp=float(c_radii_np[idx_bp]),
        buwm_max=float(np.max(buwm_np)),
    )


def compute_matched_leave_one_out(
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
    tau_hours: float = 3.0,
) -> list[dict]:
    """Drop each valid historical observation in turn from BOTH outward and static hypotheses."""
    full = compute_detailed_static_profile(vol_ev, vol_val, r_bins_px, ts_unix_utc, t_idx, win_indices, pa_idx, r_idx, v_kms, rsun_px, tau_hours)
    if not full.get("valid", False):
        return []
    rows = [
        dict(
            dropped_idx=-1,
            n_valid=full["n_valid"],
            n_eff=full["n_eff"],
            outward=full["outward"],
            b0_max=full["b0_max"],
            rho_b0=full["rho_b0"],
            signed_b0=full["outward"] - full["b0_max"],
            btm_max=full["btm_max"],
            rho_btm=full["rho_btm"],
            signed_btm=full["outward"] - full["btm_max"],
            bp_max=full["bp_max"],
            rho_bp=full["rho_bp"],
            signed_bp=full["outward"] - full["bp_max"],
        )
    ]
    for drop_i in full["valid_indices"]:
        sub_win = win_indices[win_indices != drop_i]
        sub = compute_detailed_static_profile(vol_ev, vol_val, r_bins_px, ts_unix_utc, t_idx, sub_win, pa_idx, r_idx, v_kms, rsun_px, tau_hours)
        if not sub.get("valid", False):
            continue
        rows.append(
            dict(
                dropped_idx=int(drop_i),
                n_valid=sub["n_valid"],
                n_eff=sub["n_eff"],
                outward=sub["outward"],
                b0_max=sub["b0_max"],
                rho_b0=sub["rho_b0"],
                signed_b0=sub["outward"] - sub["b0_max"],
                btm_max=sub["btm_max"],
                rho_btm=sub["rho_btm"],
                signed_btm=sub["outward"] - sub["btm_max"],
                bp_max=sub["bp_max"],
                rho_bp=sub["rho_bp"],
                signed_bp=sub["outward"] - sub["bp_max"],
            )
        )
    return rows
