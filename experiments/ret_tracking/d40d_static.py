"""Support-gated local onset preservation (D0-D4) and participation ratio N_signal."""
from __future__ import annotations

import json
import math
from time import perf_counter
from typing import Dict, Optional

import numba
import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d1e_best_static_engine import _build_range_max_tables
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
from experiments.ret_tracking.d40c_static import compute_local_onset_at_t

PRIMARY_MODES = ("D0", "D1", "D2", "D3", "D4")
EVIDENCE_MODES = ("D0", "D1", "D2", "D3")
MODE_LABELS = {
    "D0": "Baseline Maximum Static (C0)",
    "D1": "Ungated Local Onset (C2-S)",
    "D2": "Two-Sample Gated Onset (N_valid >= 2)",
    "D3": "Three-Sample Gated Onset (N_valid >= 3)",
    "D4": "D2 Motion + Separate N_valid==1 Onset Field",
}
RESIDUAL_EPS = 1e-4


@numba.njit(cache=True)
def _d40d_metrics_kernel(
    ev_out: np.ndarray,
    val_out: np.ndarray,
    w_all: np.ndarray,
    cur_pos: int,
):
    """Compute bitmask, n_valid, n_eff, n_pos, n_signal, largest_contrib_frac, cur_contrib_frac per trajectory."""
    m_len, n_c = ev_out.shape
    masks = np.zeros(n_c, dtype=np.int64)
    out_nv = np.zeros(n_c, dtype=np.int16)
    out_neff = np.zeros(n_c, dtype=np.float64)
    out_npos = np.zeros(n_c, dtype=np.int16)
    out_nsig = np.full(n_c, math.nan, dtype=np.float64)
    out_lfrac = np.full(n_c, math.nan, dtype=np.float64)
    out_cfrac = np.full(n_c, math.nan, dtype=np.float64)

    for c in range(n_c):
        msk = np.int64(0)
        nv = 0
        sw = 0.0
        sw2 = 0.0
        a_sum = 0.0
        a_sum2 = 0.0
        max_a = 0.0
        cur_a = 0.0
        npos = 0
        for t in range(m_len):
            if val_out[t, c] and math.isfinite(ev_out[t, c]):
                msk |= np.int64(1) << np.int64(t)
                nv += 1
                wt = w_all[t]
                sw += wt
                sw2 += wt * wt
                xv = ev_out[t, c]
                if xv > 0.0:
                    npos += 1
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
        if nv > 0 and sw2 > 0.0:
            out_neff[c] = (sw * sw) / sw2
        if a_sum > 0.0:
            out_lfrac[c] = max_a / a_sum
            out_cfrac[c] = cur_a / a_sum
        if a_sum2 > 0.0:
            out_nsig[c] = (a_sum * a_sum) / a_sum2

    return masks, out_nv, out_neff, out_npos, out_nsig, out_lfrac, out_cfrac


def _prepare_dt_geometry(dt_sec: np.ndarray, r_bins_px: np.ndarray, v_grid_kms: np.ndarray, rsun_px: float, tau_hours: float):
    """Exact trajectory geometry matching D1-F / D40-C (float32 interpolation alpha)."""
    n_r = len(r_bins_px)
    n_v = len(v_grid_kms)
    r0, r1 = float(r_bins_px[0]), float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)
    vp = kms_to_px_per_sec(np.asarray(v_grid_kms, dtype=np.float64), float(rsun_px))
    r_traj = r_bins_px[None, None, :] + vp[None, :, None] * dt_sec[:, None, None]
    in_fov = (r_traj >= r0) & (r_traj <= r1)
    idx_f = (r_traj - r0) / dr
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
    # Match D1-F/D40-C float32 interpolation weights for 0.0 bit-exact parity.
    alpha = np.clip((idx_f - i0).astype(np.float32), 0.0, 1.0)
    w_all = np.exp(dt_sec / (float(tau_hours) * 3600.0))
    return dict(
        r_traj=r_traj.reshape(len(dt_sec), n_v * n_r),
        in_fov=in_fov.reshape(len(dt_sec), n_v * n_r),
        i0=i0.reshape(len(dt_sec), n_v * n_r),
        alpha=alpha.reshape(len(dt_sec), n_v * n_r),
        w_all=w_all,
        r0=r0,
        r1=r1,
        dr=dr,
        tri=np.triu(np.ones((n_r, n_r), dtype=bool)),
        k_grid=np.arange(n_r, dtype=np.int32)[None, :],
    )


def compute_d40d_volumes_at_t(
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
    """Compute vectorized exact O, B0, rho_B0, N_valid, N_eff, N_pos, N_signal, and contribution ratios."""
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
    ne_out = np.zeros(shape_out, dtype=np.float32)
    npos_out = np.zeros(shape_out, dtype=np.int16)
    nsig_out = np.full(shape_out, np.nan, dtype=np.float32)
    lfrac_out = np.full(shape_out, np.nan, dtype=np.float32)
    cfrac_out = np.full(shape_out, np.nan, dtype=np.float32)

    m_idx = np.arange(len(win_indices))[:, None]
    tol = 1e-9

    for pa in range(n_pa):
        h_pa = vol_ev[win_indices, :, pa].astype(np.float32)
        v_pa = vol_val[win_indices, :, pa].astype(np.float32)
        ev_out = ((1.0 - alpha_2d) * h_pa[m_idx, i0_2d] + alpha_2d * h_pa[m_idx, i0_2d + 1]).astype(np.float64)
        val_out = in_fov_2d & (((1.0 - alpha_2d) * v_pa[m_idx, i0_2d] + alpha_2d * v_pa[m_idx, i0_2d + 1]) >= 0.5) & np.isfinite(ev_out)

        masks, nv, neff, npos, nsig, lfrac, cfrac = _d40d_metrics_kernel(ev_out, val_out, w_all, cur_pos)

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
        ne_out[pa] = neff.reshape(n_v, n_r).T.astype(np.float32)
        npos_out[pa] = npos.reshape(n_v, n_r).T
        nsig_out[pa] = nsig.reshape(n_v, n_r).T.astype(np.float32)
        lfrac_out[pa] = lfrac.reshape(n_v, n_r).T.astype(np.float32)
        cfrac_out[pa] = cfrac.reshape(n_v, n_r).T.astype(np.float32)

    kernel_s = perf_counter() - t1
    return dict(
        outward=s_out,
        B0=b_b0,
        rho_B0=rho_b0,
        n_valid=nv_out,
        n_eff=ne_out,
        n_pos=npos_out,
        n_signal=nsig_out,
        largest_contrib_frac=lfrac_out,
        cur_contrib_frac=cfrac_out,
        timing=np.array([prep_s, kernel_s], dtype=np.float64),
    )


def select_d40d_velocity_map(
    vol: Dict[str, np.ndarray],
    mode: str,
    current_valid: np.ndarray,
    velocities: np.ndarray,
    coeff_relaxed: np.ndarray,
    is_first: bool,
    frozen_vel_idx: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Select argmax_v(O - c_m(theta, r, v) * B0) with hypothesis-level support gating BEFORE max_v."""
    s_out = vol["outward"]
    b_stat = vol["B0"]
    nv = vol["n_valid"]
    n_pa, n_r, n_v = s_out.shape
    c_rel_3d = np.broadcast_to(np.asarray(coeff_relaxed, dtype=np.float64), (n_pa, n_r))[:, :, None]

    if is_first:
        c_hyp = np.full((n_pa, n_r, n_v), 0.5, dtype=np.float64)
    elif mode == "D0":
        c_hyp = np.ones((n_pa, n_r, n_v), dtype=np.float64)
    elif mode == "D1":
        c_hyp = np.broadcast_to(c_rel_3d, (n_pa, n_r, n_v)).copy()
    elif mode in ("D2", "D4"):
        c_hyp = np.where(nv >= 2, c_rel_3d, 1.0)
    elif mode == "D3":
        c_hyp = np.where(nv >= 3, c_rel_3d, 1.0)
    else:
        raise ValueError(f"Unknown D40-D mode {mode!r}")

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
    ne_sel = np.where(has_valid, np.take_along_axis(vol["n_eff"], vel_idx[:, :, None], axis=-1)[..., 0], 0.0).astype(np.float32)
    npos_sel = np.where(has_valid, np.take_along_axis(vol["n_pos"], vel_idx[:, :, None], axis=-1)[..., 0], 0).astype(np.int16)
    nsig_sel = np.where(has_valid, np.take_along_axis(vol["n_signal"], vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    lfrac_sel = np.where(has_valid, np.take_along_axis(vol["largest_contrib_frac"], vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    cfrac_sel = np.where(has_valid, np.take_along_axis(vol["cur_contrib_frac"], vel_idx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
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
        largest_contrib_frac=lfrac_sel,
        cur_contrib_frac=cfrac_sel,
        coeff_used=coeff_sel,
        vel_idx=vel_idx,
        velocity=vel_sel,
    )


def compute_d4_onset_field(
    vol: Dict[str, np.ndarray],
    current_valid: np.ndarray,
    velocities: np.ndarray,
    coeff_relaxed: np.ndarray,
    is_first: bool,
) -> Dict[str, np.ndarray]:
    """Compute separate non-authoritative single-sample local-onset increment E_onset(theta, r)."""
    s_out = vol["outward"]
    b_stat = vol["B0"]
    nv = vol["n_valid"]
    n_pa, n_r, _ = s_out.shape

    if is_first:
        return dict(
            e_onset=np.zeros((n_pa, n_r), dtype=np.float32),
            eligible_any=np.zeros((n_pa, n_r), dtype=bool),
            comp_vel_idx=np.full((n_pa, n_r), -1, dtype=np.int16),
            comp_vel_kms=np.full((n_pa, n_r), np.nan, dtype=np.float32),
            motion_unidentifiable=np.zeros((n_pa, n_r), dtype=bool),
            n_signal_onset=np.full((n_pa, n_r), np.nan, dtype=np.float32),
            largest_contrib_frac_onset=np.full((n_pa, n_r), np.nan, dtype=np.float32),
        )

    c_rel_3d = np.broadcast_to(np.asarray(coeff_relaxed, dtype=np.float64), (n_pa, n_r))[:, :, None]
    s_full = (s_out - b_stat).astype(np.float32)
    s_rel = (s_out - c_rel_3d * b_stat).astype(np.float32)
    e_single = np.maximum(np.float32(0.0), s_rel) - np.maximum(np.float32(0.0), s_full)

    elig = current_valid[:, :, None] & (nv == 1) & np.isfinite(s_full) & np.isfinite(s_rel)
    masked = np.where(elig, e_single, np.float32(-1e9))
    comp_vidx = np.argmax(masked, axis=-1).astype(np.int16)
    elig_any = elig.any(axis=-1)
    best_e = np.where(elig_any, np.maximum(np.take_along_axis(e_single, comp_vidx[:, :, None], axis=-1)[..., 0], 0.0), 0.0).astype(np.float32)
    comp_vel = np.where(elig_any & (best_e > 0.0), velocities[comp_vidx], np.nan).astype(np.float32)
    nsig_on = np.where(elig_any & (best_e > 0.0), np.take_along_axis(vol["n_signal"], comp_vidx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    lfrac_on = np.where(elig_any & (best_e > 0.0), np.take_along_axis(vol["largest_contrib_frac"], comp_vidx[:, :, None], axis=-1)[..., 0], np.nan).astype(np.float32)
    return dict(
        e_onset=best_e,
        eligible_any=elig_any,
        comp_vel_idx=np.where(elig_any & (best_e > 0.0), comp_vidx, -1).astype(np.int16),
        comp_vel_kms=comp_vel,
        motion_unidentifiable=elig_any & (best_e > 0.0),
        n_signal_onset=nsig_on,
        largest_contrib_frac_onset=lfrac_on,
    )


def compute_hypothesis_support_table(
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
) -> list[dict]:
    """Build full per-velocity table for a single (pa_idx, r_idx) cell (Visualization A & Section 14)."""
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
    cur_pos_matches = np.flatnonzero(win_indices == t_idx)
    cur_pos = int(cur_pos_matches[0]) if len(cur_pos_matches) else len(win_indices) - 1

    vol_sub = compute_d40d_volumes_at_t(
        vol_ev[:, :, pa_idx : pa_idx + 1], vol_val[:, :, pa_idx : pa_idx + 1],
        r_bins_px, ts_unix_utc, t_idx, win_indices, v_grid_kms, rsun_px, tau_hours
    )

    rows = []
    vp_arr = kms_to_px_per_sec(np.asarray(v_grid_kms, dtype=np.float64), rsun_px)
    r_cur = float(r_bins_px[r_idx])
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
        lfrac = float(vol_sub["largest_contrib_frac"][0, r_idx, vi])
        cfrac = float(vol_sub["cur_contrib_frac"][0, r_idx, vi])
        outw = float(vol_sub["outward"][0, r_idx, vi])
        bmax = float(vol_sub["B0"][0, r_idx, vi])
        rho = float(vol_sub["rho_B0"][0, r_idx, vi])
        ok = (nv > 0) and math.isfinite(outw) and math.isfinite(bmax)

        c0 = 0.5 if is_first else 1.0
        c1 = 0.5 if is_first else c_rel
        c2 = 0.5 if is_first else (c_rel if nv >= 2 else 1.0)
        c3 = 0.5 if is_first else (c_rel if nv >= 3 else 1.0)

        samples = [float(ev_o[k]) if val_o[k] else None for k in range(len(win_indices))]
        contribs = [float(w_all[k] * ev_o[k]) if val_o[k] else None for k in range(len(win_indices))]

        rows.append(
            dict(
                velocity=float(vk),
                valid=bool(ok and bool(vol_val[t_idx, r_idx, pa_idx])),
                n_valid=nv,
                n_eff=ne,
                n_pos=npos,
                n_signal=nsig,
                largest_contrib_frac=lfrac,
                cur_contrib_frac=cfrac,
                outward=outw,
                Bmax=bmax,
                rho_opt=rho,
                eta=eta,
                coeff_d0=c0,
                coeff_d1=c1,
                coeff_d2=c2,
                coeff_d3=c3,
                signed_d0=float(np.float32(outw - c0 * bmax)) if ok else math.nan,
                signed_d1=float(np.float32(outw - c1 * bmax)) if ok else math.nan,
                signed_d2=float(np.float32(outw - c2 * bmax)) if ok else math.nan,
                signed_d3=float(np.float32(outw - c3 * bmax)) if ok else math.nan,
                samples_json=json.dumps(samples),
                weighted_contribs_json=json.dumps(contribs),
                cur_sample=float(ev_o[cur_pos]) if val_o[cur_pos] else math.nan,
            )
        )
    return rows
