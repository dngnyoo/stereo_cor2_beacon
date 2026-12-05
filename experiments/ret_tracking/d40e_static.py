"""Hypothesis-level temporal signal participation-guided local Static relaxation for RET-D40-E."""
from __future__ import annotations

import math
from time import perf_counter
from typing import Dict, List, Optional, Tuple

import numpy as np
from numba import njit

from experiments.ret_tracking.d1_score_volume_engine import kms_to_px_per_sec
from experiments.ret_tracking.d1f_temporal_decay_engine import _build_range_max_tables
from experiments.ret_tracking.d40c_static import compute_local_onset_at_t
from experiments.ret_tracking.d40d_static import _prepare_dt_geometry

PRIMARY_MODES = ("E0", "E1", "E2", "E3", "E4", "E5")
RESIDUAL_EPS = 1e-4


@njit(cache=True)
def _d40e_metrics_kernel(
    ev_out: np.ndarray,
    val_out: np.ndarray,
    w_all: np.ndarray,
    dt_sec: np.ndarray,
    cur_pos: int,
):
    """Compute exact bitmask, N_valid, N_eff, N_pos, unweighted/weighted N_signal, and timing diagnostics."""
    n_t, n_c = ev_out.shape
    masks = np.zeros(n_c, dtype=np.int64)
    out_nv = np.zeros(n_c, dtype=np.int16)
    out_neff = np.zeros(n_c, dtype=np.float64)
    out_npos = np.zeros(n_c, dtype=np.int16)
    out_nsig = np.full(n_c, np.nan, dtype=np.float64)
    out_nsig_unw = np.full(n_c, np.nan, dtype=np.float32)
    out_sig_avail = np.zeros(n_c, dtype=np.bool_)
    out_lfrac = np.full(n_c, np.nan, dtype=np.float32)
    out_cfrac = np.full(n_c, np.nan, dtype=np.float32)
    out_dt_span = np.full(n_c, np.nan, dtype=np.float32)
    out_first_nz = np.full(n_c, np.nan, dtype=np.float32)
    out_last_nz = np.full(n_c, np.nan, dtype=np.float32)

    clip_low = 0
    clip_high = 0
    near_zero = 0

    for c in range(n_c):
        msk = np.int64(0)
        nv = np.int16(0)
        npos = np.int16(0)
        sw = 0.0
        sw2 = 0.0
        a_sum = 0.0
        a_sum2 = 0.0
        x_sum = 0.0
        x_sum2 = 0.0
        max_a = 0.0
        cur_a = 0.0
        first_t = 0.0
        last_t = 0.0
        first_nz = math.nan
        last_nz = math.nan

        for t in range(n_t):
            if val_out[t, c]:
                msk |= (np.int64(1) << t)
                if nv == 0:
                    first_t = dt_sec[t]
                last_t = dt_sec[t]
                nv += 1
                wt = w_all[t]
                sw += wt
                sw2 += wt * wt
                xv = ev_out[t, c]
                if xv > 0.0:
                    npos += 1
                    x_sum += xv
                    x_sum2 += xv * xv
                    if math.isnan(first_nz):
                        first_nz = xv
                    last_nz = xv
                ai = wt * xv
                a_sum += ai
                a_sum2 += ai * ai
                if ai > max_a:
                    max_a = ai
                if t == cur_pos:
                    cur_a = ai

        masks[c] = msk
        out_nv[c] = nv
        out_npos[c] = npos
        if nv > 0:
            out_dt_span[c] = np.float32(last_t - first_t)
            out_first_nz[c] = np.float32(first_nz)
            out_last_nz[c] = np.float32(last_nz)
        if nv > 0 and sw2 > 0.0:
            out_neff[c] = (sw * sw) / sw2

        if a_sum > 1e-30 and a_sum2 > 1e-60:
            out_sig_avail[c] = True
            raw_ns = (a_sum * a_sum) / a_sum2
            if raw_ns < 1.0:
                clip_low += 1
                raw_ns = 1.0
            elif raw_ns > float(nv):
                clip_high += 1
                raw_ns = float(nv)
            out_nsig[c] = raw_ns
            out_lfrac[c] = np.float32(max_a / a_sum)
            out_cfrac[c] = np.float32(cur_a / a_sum)
        elif nv > 0:
            near_zero += 1

        if x_sum > 1e-30 and x_sum2 > 1e-60:
            raw_unw = (x_sum * x_sum) / x_sum2
            if raw_unw < 1.0:
                raw_unw = 1.0
            elif raw_unw > float(nv):
                raw_unw = float(nv)
            out_nsig_unw[c] = np.float32(raw_unw)

    return (
        masks,
        out_nv,
        out_neff,
        out_npos,
        out_nsig,
        out_nsig_unw,
        out_sig_avail,
        out_lfrac,
        out_cfrac,
        out_dt_span,
        out_first_nz,
        out_last_nz,
        clip_low,
        clip_high,
        near_zero,
    )


def compute_d40e_volumes_at_t(
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_bins_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    v_grid_kms: np.ndarray,
    rsun_px: float,
    tau_hours: float = 3.0,
    _shared_geometry: Optional[dict] = None,
) -> Dict[str, np.ndarray]:
    """Compute vectorized exact O, B0, rho_B0, N_valid, N_eff, and float64 N_signal diagnostics."""
    t0 = perf_counter()
    _, n_r, n_pa = vol_ev.shape
    n_v = len(v_grid_kms)
    dt_sec = (ts_unix_utc[win_indices] - ts_unix_utc[t_idx]).astype(np.float64)
    dt_key = np.round(dt_sec, 3).tobytes()
    cur_pos_matches = np.flatnonzero(win_indices == t_idx)
    cur_pos = int(cur_pos_matches[0]) if len(cur_pos_matches) else len(win_indices) - 1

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
    tri, k_grid = geo["tri"], geo["k_grid"]
    prep_s = perf_counter() - t0

    t1 = perf_counter()
    shape_out = (n_pa, n_r, n_v)
    s_out = np.full(shape_out, np.nan, dtype=np.float64)
    b_b0 = np.full(shape_out, np.nan, dtype=np.float64)
    rho_b0 = np.full(shape_out, np.nan, dtype=np.float32)
    nv_out = np.zeros(shape_out, dtype=np.int16)
    ne_out = np.zeros(shape_out, dtype=np.float64)
    npos_out = np.zeros(shape_out, dtype=np.int16)
    nsig_out = np.full(shape_out, np.nan, dtype=np.float64)
    nsig_unw_out = np.full(shape_out, np.nan, dtype=np.float32)
    sig_avail_out = np.zeros(shape_out, dtype=bool)
    lfrac_out = np.full(shape_out, np.nan, dtype=np.float32)
    cfrac_out = np.full(shape_out, np.nan, dtype=np.float32)
    dt_span_out = np.full(shape_out, np.nan, dtype=np.float32)
    first_nz_out = np.full(shape_out, np.nan, dtype=np.float32)
    last_nz_out = np.full(shape_out, np.nan, dtype=np.float32)

    m_idx = np.arange(len(win_indices))[:, None]
    tol = 1e-9
    clip_low_tot = 0
    clip_high_tot = 0
    near_zero_tot = 0

    for pa in range(n_pa):
        h_pa = vol_ev[win_indices, :, pa].astype(np.float32)
        v_pa = vol_val[win_indices, :, pa].astype(np.float32)
        ev_out = ((1.0 - alpha_2d) * h_pa[m_idx, i0_2d] + alpha_2d * h_pa[m_idx, i0_2d + 1]).astype(np.float64)
        val_out = in_fov_2d & (((1.0 - alpha_2d) * v_pa[m_idx, i0_2d] + alpha_2d * v_pa[m_idx, i0_2d + 1]) >= 0.5) & np.isfinite(ev_out)

        (
            masks,
            nv,
            neff,
            npos,
            nsig,
            nsig_unw,
            sig_avail,
            lfrac,
            cfrac,
            dt_span,
            f_nz,
            l_nz,
            c_lo,
            c_hi,
            n_z,
        ) = _d40e_metrics_kernel(ev_out, val_out, w_all, dt_sec, cur_pos)
        clip_low_tot += int(c_lo)
        clip_high_tot += int(c_hi)
        near_zero_tot += int(n_z)

        w_cell = np.where(val_out, w_all[:, None], 0.0)
        denom = np.sqrt(neff)
        with np.errstate(divide="ignore", invalid="ignore"):
            out_row = np.where(nv > 0, np.sum(w_cell * np.where(val_out, ev_out, 0.0), axis=0, dtype=np.float64) / denom, np.nan)

        b0_row = np.full(n_v * n_r, math.nan, dtype=np.float64)
        rb0_row = np.full(n_v * n_r, math.nan, dtype=np.float64)

        uniq_masks, inv = np.unique(masks, return_inverse=True)
        for gi, um in enumerate(uniq_masks):
            if um == 0:
                continue
            vm = np.array([(um >> t) & 1 for t in range(len(win_indices))], dtype=bool)
            w_sub = w_all[vm]
            den_g = math.sqrt(float((w_sub.sum() ** 2) / (w_sub ** 2).sum()))
            h_sub = h_pa[vm, :].astype(np.float64)
            v_sub = v_pa[vm, :]
            b0_k = np.sum(w_sub[:, None] * h_sub, axis=0, dtype=np.float64) / den_g
            elig_k = np.all(v_sub >= 0.5, axis=0) & np.isfinite(b0_k)

            rmax_val, rmax_idx = _build_range_max_tables(b0_k, elig_k, tri, k_grid)
            cands = np.flatnonzero(inv == gi)
            r_sub = r_traj_2d[vm][:, cands]
            r_min = r_sub.min(axis=0)
            r_max = r_sub.max(axis=0)

            k_lo = np.ceil((r_min - r0 - tol) / dr).astype(np.int32)
            k_hi = np.floor((r_max - r0 + tol) / dr).astype(np.int32)
            has_grid = (k_lo <= k_hi) & (k_lo < n_r) & (k_hi >= 0)
            k_lo_c = np.clip(k_lo, 0, n_r - 1)
            k_hi_c = np.clip(k_hi, 0, n_r - 1)

            best_s = np.where(has_grid, rmax_val[k_lo_c, k_hi_c], -math.inf)
            best_k = np.where(has_grid, rmax_idx[k_lo_c, k_hi_c], -1)
            best_r = np.where(best_k >= 0, r_bins_px[np.maximum(best_k, 0)], math.nan)

            idx_lo = (r_min - r0) / dr
            i0_lo = np.clip(np.floor(idx_lo).astype(np.int32), 0, n_r - 2)
            w_lo = np.clip(idx_lo - i0_lo, 0.0, 1.0)
            elig_lo = np.all(((1.0 - w_lo[None, :]) * v_sub[:, i0_lo] + w_lo[None, :] * v_sub[:, i0_lo + 1]) >= 0.5, axis=0)
            s_lo = (1.0 - w_lo) * b0_k[i0_lo] + w_lo * b0_k[i0_lo + 1]
            bet_lo = elig_lo & np.isfinite(s_lo) & (s_lo > best_s)
            if np.any(bet_lo):
                best_s = np.where(bet_lo, s_lo, best_s)
                best_r = np.where(bet_lo, r_min, best_r)

            idx_hi = (r_max - r0) / dr
            i0_hi = np.clip(np.floor(idx_hi).astype(np.int32), 0, n_r - 2)
            w_hi = np.clip(idx_hi - i0_hi, 0.0, 1.0)
            elig_hi = np.all(((1.0 - w_hi[None, :]) * v_sub[:, i0_hi] + w_hi[None, :] * v_sub[:, i0_hi + 1]) >= 0.5, axis=0)
            s_hi = (1.0 - w_hi) * b0_k[i0_hi] + w_hi * b0_k[i0_hi + 1]
            bet_hi = elig_hi & np.isfinite(s_hi) & (s_hi > best_s)
            if np.any(bet_hi):
                best_s = np.where(bet_hi, s_hi, best_s)
                best_r = np.where(bet_hi, r_max, best_r)

            ok_g = np.isfinite(best_s) & (best_s > -1e30)
            b0_row[cands] = np.where(ok_g, best_s, math.nan)
            rb0_row[cands] = np.where(ok_g, best_r, math.nan)

        s_out[pa] = out_row.reshape(n_v, n_r).T
        b_b0[pa] = b0_row.reshape(n_v, n_r).T
        rho_b0[pa] = rb0_row.reshape(n_v, n_r).T.astype(np.float32)
        nv_out[pa] = nv.reshape(n_v, n_r).T
        ne_out[pa] = neff.reshape(n_v, n_r).T
        npos_out[pa] = npos.reshape(n_v, n_r).T
        nsig_out[pa] = nsig.reshape(n_v, n_r).T
        nsig_unw_out[pa] = nsig_unw.reshape(n_v, n_r).T
        sig_avail_out[pa] = sig_avail.reshape(n_v, n_r).T
        lfrac_out[pa] = lfrac.reshape(n_v, n_r).T
        cfrac_out[pa] = cfrac.reshape(n_v, n_r).T
        dt_span_out[pa] = dt_span.reshape(n_v, n_r).T
        first_nz_out[pa] = f_nz.reshape(n_v, n_r).T
        last_nz_out[pa] = l_nz.reshape(n_v, n_r).T

    kernel_s = perf_counter() - t1
    return dict(
        outward=s_out,
        B0=b_b0,
        rho_B0=rho_b0,
        n_valid=nv_out,
        n_eff=ne_out,
        n_pos=npos_out,
        n_signal=nsig_out,
        n_signal_unweighted=nsig_unw_out,
        signal_available=sig_avail_out,
        largest_contrib_frac=lfrac_out,
        cur_contrib_frac=cfrac_out,
        elapsed_valid_s=dt_span_out,
        first_nz_intensity=first_nz_out,
        last_nz_intensity=last_nz_out,
        clip_counts=np.array([clip_low_tot, clip_high_tot, near_zero_tot], dtype=np.int64),
        timing=np.array([prep_s, kernel_s], dtype=np.float64),
    )


def compute_participation_factors(
    nv: np.ndarray,
    neff: np.ndarray,
    nsig: np.ndarray,
    sig_avail: np.ndarray,
    nsig_unw: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Compute P_rel, P_abs, P_eff, and optional unweighted participation factors in [0, 1]."""
    nv_f = np.asarray(nv, dtype=np.float64)
    ne_f = np.asarray(neff, dtype=np.float64)
    ns_f = np.asarray(nsig, dtype=np.float64)
    avail = np.asarray(sig_avail, dtype=bool) & np.isfinite(ns_f)

    elig_nv = (nv >= 2) & avail
    with np.errstate(divide="ignore", invalid="ignore"):
        p_rel = np.where(elig_nv, np.clip((ns_f - 1.0) / np.maximum(nv_f - 1.0, 1.0), 0.0, 1.0), 0.0)
        p_abs = np.where(elig_nv, np.clip(ns_f - 1.0, 0.0, 1.0), 0.0)
        elig_ne = elig_nv & (ne_f > 1.0 + 1e-12)
        p_eff = np.where(elig_ne, np.clip((ns_f - 1.0) / np.maximum(ne_f - 1.0, 1e-12), 0.0, 1.0), 0.0)

    out = dict(p_rel=p_rel, p_abs=p_abs, p_eff=p_eff, elig_nv=elig_nv)
    if nsig_unw is not None:
        nu_f = np.asarray(nsig_unw, dtype=np.float64)
        elig_u = (nv >= 2) & avail & np.isfinite(nu_f)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["p_unw_rel"] = np.where(elig_u, np.clip((nu_f - 1.0) / np.maximum(nv_f - 1.0, 1.0), 0.0, 1.0), 0.0)
            out["p_unw_abs"] = np.where(elig_u, np.clip(nu_f - 1.0, 0.0, 1.0), 0.0)
    return out


def select_d40e_velocity_map(
    vol: Dict[str, np.ndarray],
    mode: str,
    current_valid: np.ndarray,
    velocities: np.ndarray,
    eta: np.ndarray,
    coeff_relaxed: np.ndarray,
    is_first: bool,
    frozen_vel_idx: Optional[np.ndarray] = None,
    _pf_cache: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Select argmax_v(O - c_m(theta, r, v) * B0) with signal participation gating BEFORE max_v."""
    s_out = vol["outward"]
    b_stat = vol["B0"]
    nv = vol["n_valid"]
    neff = vol["n_eff"]
    nsig = vol["n_signal"]
    sig_avail = vol["signal_available"]
    n_pa, n_r, n_v = s_out.shape

    eta_3d = np.broadcast_to(np.asarray(eta, dtype=np.float64), (n_pa, n_r))[:, :, None]
    c_rel_3d = np.broadcast_to(np.asarray(coeff_relaxed, dtype=np.float64), (n_pa, n_r))[:, :, None]
    pf = _pf_cache if _pf_cache is not None else compute_participation_factors(nv, neff, nsig, sig_avail, vol.get("n_signal_unweighted"))

    if is_first:
        p_used_hyp = np.ones((n_pa, n_r, n_v), dtype=np.float64)
        c_hyp = np.full((n_pa, n_r, n_v), 0.5, dtype=np.float64)
    elif mode == "E0":
        p_used_hyp = np.zeros((n_pa, n_r, n_v), dtype=np.float64)
        c_hyp = np.ones((n_pa, n_r, n_v), dtype=np.float64)
    elif mode == "E1":
        m_on = nv >= 2
        p_used_hyp = np.where(m_on, 1.0, 0.0)
        c_hyp = np.where(m_on, c_rel_3d, 1.0)
    elif mode == "E2":
        p_used_hyp = pf["p_rel"]
        c_hyp = 1.0 - (1.0 - c_rel_3d) * p_used_hyp
    elif mode == "E3":
        p_used_hyp = pf["p_abs"]
        c_hyp = 1.0 - (1.0 - c_rel_3d) * p_used_hyp
    elif mode == "E4":
        m_on = (nv >= 2) & sig_avail & (nsig >= 1.5)
        p_used_hyp = np.where(m_on, 1.0, 0.0)
        c_hyp = np.where(m_on, c_rel_3d, 1.0)
    elif mode == "E5":
        m_on = (nv >= 2) & sig_avail & (nsig >= 2.0)
        p_used_hyp = np.where(m_on, 1.0, 0.0)
        c_hyp = np.where(m_on, c_rel_3d, 1.0)
    elif mode == "E2_EFF":
        p_used_hyp = pf["p_eff"]
        c_hyp = 1.0 - (1.0 - c_rel_3d) * p_used_hyp
    elif mode == "E2_UNW":
        p_used_hyp = pf["p_unw_rel"]
        c_hyp = 1.0 - (1.0 - c_rel_3d) * p_used_hyp
    elif mode == "E3_UNW":
        p_used_hyp = pf["p_unw_abs"]
        c_hyp = 1.0 - (1.0 - c_rel_3d) * p_used_hyp
    else:
        raise ValueError(f"Unknown D40-E mode {mode!r}")

    score_v = (s_out - c_hyp * b_stat).astype(np.float32)
    valid_v = np.isfinite(score_v) & (nv > 0) & current_valid[:, :, None]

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
    rho_sel = np.where(has_valid, np.take_along_axis(vol["rho_B0"], vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    nv_sel = np.where(has_valid, np.take_along_axis(nv, vel_idx[:, :, None], axis=-1)[..., 0], 0).astype(np.int16)
    ne_sel = np.where(has_valid, np.take_along_axis(neff, vel_idx[:, :, None], axis=-1)[..., 0], 0.0).astype(np.float32)
    npos_sel = np.where(has_valid, np.take_along_axis(vol["n_pos"], vel_idx[:, :, None], axis=-1)[..., 0], 0).astype(np.int16)
    nsig_sel = np.where(has_valid, np.take_along_axis(nsig, vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    nsig_unw_sel = np.where(has_valid, np.take_along_axis(vol["n_signal_unweighted"], vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    p_rel_sel = np.where(has_valid, np.take_along_axis(pf["p_rel"], vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    p_abs_sel = np.where(has_valid, np.take_along_axis(pf["p_abs"], vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    p_used_sel = np.where(has_valid, np.take_along_axis(p_used_hyp, vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    lfrac_sel = np.where(has_valid, np.take_along_axis(vol["largest_contrib_frac"], vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    cfrac_sel = np.where(has_valid, np.take_along_axis(vol["cur_contrib_frac"], vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    hfrac_sel = np.where(has_valid & np.isfinite(cfrac_sel), 1.0 - cfrac_sel, np.nan).astype(np.float32)
    coeff_sel = np.where(has_valid, np.take_along_axis(c_hyp, vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    vel_sel = np.where(has_valid, velocities[vel_idx], np.nan).astype(np.float32)

    return dict(
        valid=has_valid,
        evidence=evidence,
        signed=signed,
        outward=outward_sel,
        static=static_sel,
        rho_opt=rho_sel,
        n_valid=nv_sel,
        n_eff=ne_sel,
        n_pos=npos_sel,
        n_signal=nsig_sel,
        n_signal_unweighted=nsig_unw_sel,
        p_rel=p_rel_sel,
        p_abs=p_abs_sel,
        p_used=p_used_sel,
        largest_contrib_frac=lfrac_sel,
        cur_contrib_frac=cfrac_sel,
        hist_contrib_frac=hfrac_sel,
        coeff_used=coeff_sel,
        vel_idx=vel_idx,
        velocity=vel_sel,
    )


def compute_hypothesis_participation_table(
    vol_ev: np.ndarray,
    vol_val: np.ndarray,
    r_bins_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    pa_idx: int,
    r_idx: int,
    v_grid_kms: np.ndarray,
    rsun_px: float,
    is_first: bool,
    tau_hours: float = 3.0,
) -> List[dict]:
    """Build complete per-velocity participation table (Section 7, 14, 15, 31) at one (pa, r) cell."""
    n_r = len(r_bins_px)
    r0, r1 = float(r_bins_px[0]), float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)
    ons = compute_local_onset_at_t(vol_ev, vol_val, ts_unix_utc, t_idx, win_indices, is_first, tau_hours)
    eta = float(ons["eta"][pa_idx, r_idx])
    c_rel = float(ons["coeff_c2s"][pa_idx, r_idx])

    dt_sec = (ts_unix_utc[win_indices] - ts_unix_utc[t_idx]).astype(np.float64)
    w_all = np.exp(dt_sec / (float(tau_hours) * 3600.0))
    h_pa = vol_ev[win_indices, :, pa_idx].astype(np.float64)
    v_pa = vol_val[win_indices, :, pa_idx].astype(np.float64)
    vol_sub = compute_d40e_volumes_at_t(
        vol_ev[:, :, pa_idx : pa_idx + 1],
        vol_val[:, :, pa_idx : pa_idx + 1],
        r_bins_px,
        ts_unix_utc,
        t_idx,
        win_indices,
        v_grid_kms,
        rsun_px,
        tau_hours,
    )
    pf = compute_participation_factors(
        vol_sub["n_valid"][0, r_idx],
        vol_sub["n_eff"][0, r_idx],
        vol_sub["n_signal"][0, r_idx],
        vol_sub["signal_available"][0, r_idx],
        vol_sub["n_signal_unweighted"][0, r_idx],
    )

    vp_arr = kms_to_px_per_sec(np.asarray(v_grid_kms, dtype=np.float64), rsun_px)
    r_cur = float(r_bins_px[r_idx])
    rows = []
    for vi, (vk, vp) in enumerate(zip(v_grid_kms, vp_arr)):
        r_traj = r_cur + vp * dt_sec
        in_fov = (r_traj >= r0) & (r_traj <= r1)
        idx_f = (r_traj - r0) / dr
        i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
        alpha = np.clip((idx_f - i0).astype(np.float32), 0.0, 1.0)
        m_i = np.arange(len(win_indices))
        ev_o = (1.0 - alpha) * h_pa[m_i, i0] + alpha * h_pa[m_i, i0 + 1]
        val_o = in_fov & (((1.0 - alpha) * v_pa[m_i, i0] + alpha * v_pa[m_i, i0 + 1]) >= 0.5) & np.isfinite(ev_o)

        nv = int(vol_sub["n_valid"][0, r_idx, vi])
        ne = float(vol_sub["n_eff"][0, r_idx, vi])
        npos = int(vol_sub["n_pos"][0, r_idx, vi])
        nsig = float(vol_sub["n_signal"][0, r_idx, vi])
        nsig_u = float(vol_sub["n_signal_unweighted"][0, r_idx, vi])
        sav = bool(vol_sub["signal_available"][0, r_idx, vi])
        lfrac = float(vol_sub["largest_contrib_frac"][0, r_idx, vi])
        cfrac = float(vol_sub["cur_contrib_frac"][0, r_idx, vi])
        hfrac = (1.0 - cfrac) if math.isfinite(cfrac) else math.nan
        outw = float(vol_sub["outward"][0, r_idx, vi])
        bmax = float(vol_sub["B0"][0, r_idx, vi])
        rho = float(vol_sub["rho_B0"][0, r_idx, vi])
        p_rel = float(pf["p_rel"][vi])
        p_abs = float(pf["p_abs"][vi])
        p_eff = float(pf["p_eff"][vi])
        p_unw_rel = float(pf["p_unw_rel"][vi])
        p_unw_abs = float(pf["p_unw_abs"][vi])

        if is_first:
            coeffs = {m: 0.5 for m in PRIMARY_MODES}
        else:
            coeffs = dict(
                E0=1.0,
                E1=(c_rel if nv >= 2 else 1.0),
                E2=(1.0 - (1.0 - c_rel) * p_rel),
                E3=(1.0 - (1.0 - c_rel) * p_abs),
                E4=(c_rel if (nv >= 2 and sav and nsig >= 1.5) else 1.0),
                E5=(c_rel if (nv >= 2 and sav and nsig >= 2.0) else 1.0),
            )
        scores = {m: float(np.float32(outw - coeffs[m] * bmax)) for m in PRIMARY_MODES}
        rows.append(
            dict(
                velocity=float(vk),
                valid=bool((nv > 0) and math.isfinite(outw) and math.isfinite(bmax)),
                n_valid=nv,
                n_eff=ne,
                n_pos=npos,
                n_signal=nsig,
                n_signal_unweighted=nsig_u,
                signal_available=sav,
                p_rel=p_rel,
                p_abs=p_abs,
                p_eff=p_eff,
                p_unw_rel=p_unw_rel,
                p_unw_abs=p_unw_abs,
                largest_contrib_frac=lfrac,
                cur_contrib_frac=cfrac,
                hist_contrib_frac=hfrac,
                elapsed_valid_s=float(vol_sub["elapsed_valid_s"][0, r_idx, vi]),
                first_nz_intensity=float(vol_sub["first_nz_intensity"][0, r_idx, vi]),
                last_nz_intensity=float(vol_sub["last_nz_intensity"][0, r_idx, vi]),
                outward=outw,
                Bmax=bmax,
                rho_opt=rho,
                eta=eta,
                c_rel=c_rel,
                **{f"coeff_{m.lower()}": coeffs[m] for m in PRIMARY_MODES},
                **{f"signed_{m.lower()}": scores[m] for m in PRIMARY_MODES},
            )
        )
    return rows
