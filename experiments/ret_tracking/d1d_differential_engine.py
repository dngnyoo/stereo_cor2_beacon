#!/usr/bin/env python3
"""RET-D1-D: Differential Motion Evidence Against Stationary Hypotheses.

Implements:
- D0: Original D1 scores (S_A, S_B, S_C)
- D1: Direct score difference D_direct = S(PA, r, v) - S(PA, r, 0)
- D2: Matched-support differential evidence over common valid observations:
      delta_i = E(t_i, PA, r_move(t_i)) - E(t_i, PA, r_current)
      D_A = sum(delta_i), D_B = sum(delta_i) / N_common, D_C = sum(delta_i) / sqrt(N_common)
- Continuous signed differential projections P_D(PA, r), P_Dv(PA, v), P_Dvr(v, r), A_D(PA)
  preserving argmax (r, v, N_common) provenance.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import (
    backproject_polar_to_rd,
    compute_d1_score_volume_at_t,
    get_trailing_window_indices,
)
from experiments.ret_tracking.st1_velocity_aligned_engine import kms_to_px_per_sec


def compute_d1d_volumes_at_t(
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
    """Computes D0 (original D1), D1 (direct diff), and D2 (matched-support diff) at t_idx."""
    n_t, n_r, n_pa = vol_ev.shape
    n_v = len(v_grid_kms)
    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)

    t_cur = float(ts_unix_utc[t_idx])
    dt_sec = (ts_unix_utc[win_indices] - t_cur).astype(np.float64)
    v_px_s = kms_to_px_per_sec(v_grid_kms.astype(np.float64), rsun_px)
    stat_v_idx = int(np.argmin(np.abs(v_grid_kms)))

    r_traj = (
        r_bins_px[None, :, None].astype(np.float64)
        + v_px_s[:, None, None] * dt_sec[None, None, :]
    )  # (V, n_r, M)
    in_fov = (r_traj >= r0) & (r_traj <= r1)
    idx_f = (r_traj - r0) / dr
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
    w = np.clip((idx_f - i0).astype(np.float32), 0.0, 1.0)
    m_idx = np.arange(len(win_indices), dtype=np.int32)[None, None, :]

    # Output arrays: D0 (original), D1 (direct diff), D2 (matched-support)
    d0_a = np.zeros((n_pa, n_r, n_v), dtype=np.float32)
    d0_b = np.zeros((n_pa, n_r, n_v), dtype=np.float32)
    d0_c = np.zeros((n_pa, n_r, n_v), dtype=np.float32)
    d0_nv = np.zeros((n_pa, n_r, n_v), dtype=np.int16)

    d2_a = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    d2_b = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    d2_c = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    d2_nc = np.zeros((n_pa, n_r, n_v), dtype=np.int16)

    h_win = vol_ev[win_indices].astype(np.float32)   # (M, n_r, 360)
    v_win = vol_val[win_indices].astype(np.float32)  # (M, n_r, 360)

    for p0 in range(0, n_pa, pa_chunk_size):
        p1 = min(n_pa, p0 + pa_chunk_size)
        h_ch = h_win[:, :, p0:p1]  # (M, n_r, P)
        v_ch = v_win[:, :, p0:p1]  # (M, n_r, P)

        w_exp = w[..., None]
        ev_move = (1.0 - w_exp) * h_ch[m_idx, i0, :] + w_exp * h_ch[m_idx, i0 + 1, :]
        val_move = ((1.0 - w_exp) * v_ch[m_idx, i0, :] + w_exp * v_ch[m_idx, i0 + 1, :]) >= 0.5
        valid_move = in_fov[..., None] & val_move  # (V, n_r, M, P)

        # Stationary evidence at r_static = r_current: shape (1, n_r, M, P)
        ev_stat = np.transpose(h_ch, (1, 0, 2))[None, :, :, :]
        val_stat = (np.transpose(v_ch, (1, 0, 2))[None, :, :, :]) >= 0.5

        # D0 accumulation
        sum_e = np.sum(np.where(valid_move, ev_move, 0.0), axis=2, dtype=np.float64)
        nv = np.sum(valid_move, axis=2, dtype=np.int16)
        sum_e_t = np.transpose(sum_e, (2, 1, 0))
        nv_t = np.transpose(nv, (2, 1, 0))
        d0_a[p0:p1] = sum_e_t.astype(np.float32)
        d0_b[p0:p1] = np.where(nv_t > 0, sum_e_t / np.maximum(nv_t, 1), 0.0).astype(np.float32)
        d0_c[p0:p1] = np.where(nv_t > 0, sum_e_t / np.sqrt(np.maximum(nv_t, 1)), 0.0).astype(np.float32)
        d0_nv[p0:p1] = nv_t

        # D2 matched-support accumulation (common valid set)
        common_valid = valid_move & val_stat
        delta = np.where(common_valid, ev_move - ev_stat, 0.0)
        sum_d = np.sum(delta, axis=2, dtype=np.float64)
        nc = np.sum(common_valid, axis=2, dtype=np.int16)

        sum_d_t = np.transpose(sum_d, (2, 1, 0))
        nc_t = np.transpose(nc, (2, 1, 0))

        has_c = nc_t > 0
        d2_a[p0:p1] = np.where(has_c, sum_d_t, np.nan).astype(np.float32)
        d2_b[p0:p1] = np.where(has_c, sum_d_t / np.maximum(nc_t, 1), np.nan).astype(np.float32)
        d2_c[p0:p1] = np.where(has_c, sum_d_t / np.sqrt(np.maximum(nc_t, 1)), np.nan).astype(np.float32)
        d2_nc[p0:p1] = nc_t

    # D1 direct score differences: S(PA, r, v) - S(PA, r, 0)
    d1_a = d0_a - d0_a[:, :, stat_v_idx:stat_v_idx + 1]
    d1_b = d0_b - d0_b[:, :, stat_v_idx:stat_v_idx + 1]
    d1_c = d0_c - d0_c[:, :, stat_v_idx:stat_v_idx + 1]

    # Exact stationary self-comparison (v == 0) is mathematically identically 0.0 where n_common > 0
    if abs(float(v_grid_kms[stat_v_idx])) < 1e-9:
        has_stat = d2_nc[:, :, stat_v_idx] > 0
        d2_a[:, :, stat_v_idx] = np.where(has_stat, 0.0, np.nan)
        d2_b[:, :, stat_v_idx] = np.where(has_stat, 0.0, np.nan)
        d2_c[:, :, stat_v_idx] = np.where(has_stat, 0.0, np.nan)

    return {
        "d0_a": d0_a, "d0_b": d0_b, "d0_c": d0_c, "d0_nv": d0_nv,
        "d1_a": d1_a, "d1_b": d1_b, "d1_c": d1_c,
        "d2_a": d2_a, "d2_b": d2_b, "d2_c": d2_c, "d2_nc": d2_nc,
        "current_ev": vol_ev[t_idx].T.copy(),
        "current_val": vol_val[t_idx].T.copy(),
    }


def compute_d1d_projections(
    diff_vol: np.ndarray,
    n_count_vol: np.ndarray,
    current_val: np.ndarray,
    v_grid_kms: np.ndarray,
    r_bins_px: np.ndarray,
) -> Dict[str, np.ndarray]:
    """Computes continuous signed differential projections & exact argmax provenance."""
    out_mask = v_grid_kms > 0.0
    in_mask = v_grid_kms < 0.0
    out_indices = np.where(out_mask)[0]

    d_out = diff_vol[:, :, out_mask]  # (360, n_r, V_out)
    nc_out = n_count_vol[:, :, out_mask]
    valid_cell = (nc_out > 0) & np.isfinite(d_out) & current_val[:, :, None]

    # Use -1e9 sentinel for invalid cells so genuine negative differences are preserved!
    d_out_for_max = np.where(valid_cell, d_out, -1e9)
    best_v_rel = np.argmax(d_out_for_max, axis=2)  # (360, n_r)
    any_valid_r = np.any(valid_cell, axis=2)

    p_d = np.where(any_valid_r, np.take_along_axis(d_out, best_v_rel[:, :, None], axis=2)[:, :, 0], np.nan)
    p_d_v = np.where(any_valid_r, v_grid_kms[out_indices[best_v_rel]], np.nan).astype(np.float32)
    p_d_nc = np.where(any_valid_r, np.take_along_axis(nc_out, best_v_rel[:, :, None], axis=2)[:, :, 0], 0).astype(np.int16)

    # PA-Velocity map P_Dv(PA, v) = max_r D(PA, r, v)
    valid_all = (n_count_vol > 0) & np.isfinite(diff_vol) & current_val[:, :, None]
    d_all_max = np.where(valid_all, diff_vol, -1e9)
    best_r_for_v = np.argmax(d_all_max, axis=1)
    any_v_for_pa = np.any(valid_all, axis=1)
    p_dv = np.where(any_v_for_pa, np.take_along_axis(diff_vol, best_r_for_v[:, None, :], axis=1)[:, 0, :], np.nan).astype(np.float32)

    # Velocity-Radius map P_Dvr(v, r) = max_PA D(PA, r, v)
    best_pa_for_vr = np.argmax(d_all_max, axis=0)  # (n_r, V)
    any_pa_for_vr = np.any(valid_all, axis=0)
    p_dvr = np.where(any_pa_for_vr, np.take_along_axis(diff_vol, best_pa_for_vr[None, :, :], axis=0)[0], np.nan).T.astype(np.float32)

    # Angular Differential Profile A_D(PA) = max_{r, v > 0} D(PA, r, v)
    p_d_for_max = np.where(any_valid_r, p_d, -1e9)
    best_r_idx = np.argmax(p_d_for_max, axis=1)
    any_pa_valid = np.any(any_valid_r, axis=1)
    a_d = np.where(any_pa_valid, np.take_along_axis(p_d, best_r_idx[:, None], axis=1)[:, 0], np.nan).astype(np.float32)
    a_d_r = np.where(any_pa_valid, r_bins_px[best_r_idx], np.nan).astype(np.float32)
    a_d_v = np.where(any_pa_valid, np.take_along_axis(p_d_v, best_r_idx[:, None], axis=1)[:, 0], np.nan).astype(np.float32)
    a_d_nc = np.where(any_pa_valid, np.take_along_axis(p_d_nc, best_r_idx[:, None], axis=1)[:, 0], 0).astype(np.int16)

    # Inward differential control
    if np.any(in_mask):
        d_in = diff_vol[:, :, in_mask]
        nc_in = n_count_vol[:, :, in_mask]
        val_in = (nc_in > 0) & np.isfinite(d_in) & current_val[:, :, None]
        any_in_pa = np.any(val_in, axis=(1, 2))
        a_d_inward = np.where(any_in_pa, np.max(np.where(val_in, d_in, -1e9), axis=(1, 2)), np.nan).astype(np.float32)
    else:
        a_d_inward = np.full(diff_vol.shape[0], np.nan, dtype=np.float32)

    return {
        "p_d": p_d.astype(np.float32),
        "p_d_v": p_d_v,
        "p_d_nc": p_d_nc,
        "p_dv": p_dv,
        "p_dvr": p_dvr,
        "a_d": a_d,
        "a_d_r": a_d_r,
        "a_d_v": a_d_v,
        "a_d_nc": a_d_nc,
        "a_d_inward": a_d_inward,
    }


def evaluate_hypothesis_trace(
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
    """Returns exact observation-level moving/stationary samples & deltas for focused diagnostics."""
    v_px_s = float(kms_to_px_per_sec(v_kms, rsun_px))
    t_cur = float(ts_unix_utc[t_idx])
    r0, r1 = float(r_bins_px[0]), float(r_bins_px[-1])

    r_move_list, ev_move_list, ev_stat_list, delta_list = [], [], [], []
    val_move_list, val_stat_list, common_list = [], [], []

    for fi in win_indices:
        rm = float(r_current_px) + v_px_s * (float(ts_unix_utc[fi]) - t_cur)
        r_move_list.append(rm)
        vm = (r0 <= rm <= r1) and (float(np.interp(rm, r_bins_px, vol_val[fi, :, pa].astype(np.float32))) >= 0.5)
        vs = (r0 <= r_current_px <= r1) and (float(np.interp(r_current_px, r_bins_px, vol_val[fi, :, pa].astype(np.float32))) >= 0.5)
        em = float(np.interp(rm, r_bins_px, vol_ev[fi, :, pa])) if vm else np.nan
        es = float(np.interp(r_current_px, r_bins_px, vol_ev[fi, :, pa])) if vs else np.nan
        val_move_list.append(vm)
        val_stat_list.append(vs)
        ev_move_list.append(em)
        ev_stat_list.append(es)
        cm = vm and vs
        common_list.append(cm)
        delta_list.append((em - es) if cm else np.nan)

    valid_deltas = [d for d, c in zip(delta_list, common_list) if c]
    nc = len(valid_deltas)
    da = float(np.sum(valid_deltas)) if nc > 0 else np.nan
    db = da / nc if nc > 0 else np.nan
    dc = da / np.sqrt(nc) if nc > 0 else np.nan

    return {
        "win_indices": win_indices,
        "r_move_px": np.array(r_move_list),
        "r_static_px": float(r_current_px),
        "ev_move": np.array(ev_move_list),
        "ev_stat": np.array(ev_stat_list),
        "delta": np.array(delta_list),
        "val_move": np.array(val_move_list),
        "val_stat": np.array(val_stat_list),
        "common": np.array(common_list),
        "n_common": nc,
        "d_a": da, "d_b": db, "d_c": dc,
    }
