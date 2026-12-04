"""Static estimator ablation engine preserving original RET D1-F/D23/D32 semantics."""
from __future__ import annotations

import math
from time import perf_counter
from typing import Dict, Optional

import numba
import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d30_ridge import kms_to_px_per_sec
from experiments.ret_tracking.d32_initial import segments

ESTIMATORS = ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7")
ESTIMATOR_LABELS = {
    "S0": "Maximum Static (P100)",
    "S1": "P95 Static",
    "S2": "P90 Static",
    "S3": "P75 Static",
    "S4": "Median Static (P50)",
    "S5": "Local Static B(r)",
    "S6": "Max(Median, Local)",
    "S7": "No Static (0)",
}
PERCENTILES = np.array([50.0, 75.0, 90.0, 95.0, 100.0], dtype=np.float64)


@numba.njit(cache=True)
def _linear_percentile_sorted(arr: np.ndarray, n: int, p: float) -> float:
    """Deterministic linear-interpolation percentile matching numpy.percentile(..., method='linear')."""
    if n <= 0:
        return math.nan
    if n == 1:
        return arr[0]
    pos = (p / 100.0) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return arr[lo]
    frac = pos - lo
    return arr[lo] + frac * (arr[hi] - arr[lo])


@numba.njit(cache=True)
def _insert_sorted(buf: np.ndarray, m: int, val: float) -> int:
    """Insert val into already-sorted buf[:m], returning new length m + 1."""
    pos = m
    while pos > 0 and buf[pos - 1] > val:
        buf[pos] = buf[pos - 1]
        pos -= 1
    buf[pos] = val
    return m + 1


@numba.njit(cache=True)
def _solve_pa_cells_numba(
    scores_k_all: np.ndarray,
    elig_k_all: np.ndarray,
    group_id_flat: np.ndarray,
    r_idx_flat: np.ndarray,
    r_min_flat: np.ndarray,
    r_max_flat: np.ndarray,
    k_lo_flat: np.ndarray,
    k_hi_flat: np.ndarray,
    has_grid_flat: np.ndarray,
    i0_lo_flat: np.ndarray,
    w_lo_flat: np.ndarray,
    off_lo_flat: np.ndarray,
    i0_hi_flat: np.ndarray,
    w_hi_flat: np.ndarray,
    off_hi_flat: np.ndarray,
    elig_lo_flat: np.ndarray,
    elig_hi_flat: np.ndarray,
    r_bins_px: np.ndarray,
):
    """Exact single-pass solver per PA for S0..S6, rho_opt, candidate_count, tied_max_count, and local availability."""
    n_cells = len(group_id_flat)
    n_grp, n_r = scores_k_all.shape
    s0 = np.full(n_cells, math.nan, dtype=np.float64)
    s1 = np.full(n_cells, math.nan, dtype=np.float64)
    s2 = np.full(n_cells, math.nan, dtype=np.float64)
    s3 = np.full(n_cells, math.nan, dtype=np.float64)
    s4 = np.full(n_cells, math.nan, dtype=np.float64)
    s5 = np.full(n_cells, math.nan, dtype=np.float64)
    s6 = np.full(n_cells, math.nan, dtype=np.float64)
    rho_out = np.full(n_cells, math.nan, dtype=np.float64)
    cand_n = np.zeros(n_cells, dtype=np.int16)
    tied_max = np.zeros(n_cells, dtype=np.int16)
    loc_av = np.zeros(n_cells, dtype=np.bool_)
    s6_fb = np.zeros(n_cells, dtype=np.bool_)

    # Pre-sort eligible grid candidates once per group (at most ~15 groups of length 101).
    grp_n_elig = np.zeros(n_grp, dtype=np.int32)
    grp_ord_k = np.zeros((n_grp, n_r), dtype=np.int32)
    grp_ord_v = np.zeros((n_grp, n_r), dtype=np.float64)
    for g in range(n_grp):
        cnt = 0
        for k in range(n_r):
            if elig_k_all[g, k]:
                val = scores_k_all[g, k]
                if math.isfinite(val):
                    pos = cnt
                    while pos > 0 and grp_ord_v[g, pos - 1] > val:
                        grp_ord_v[g, pos] = grp_ord_v[g, pos - 1]
                        grp_ord_k[g, pos] = grp_ord_k[g, pos - 1]
                        pos -= 1
                    grp_ord_v[g, pos] = val
                    grp_ord_k[g, pos] = k
                    cnt += 1
        grp_n_elig[g] = cnt

    buf = np.empty(n_r + 2, dtype=np.float64)

    for c in range(n_cells):
        g = group_id_flat[c]
        if g < 0:
            continue
        scores_k = scores_k_all[g]
        elig_k = elig_k_all[g]
        best_s = -math.inf
        best_rho = math.nan
        m = 0

        if has_grid_flat[c]:
            k0 = k_lo_flat[c]
            k1 = k_hi_flat[c]
            ng = grp_n_elig[g]
            for j in range(ng):
                k = grp_ord_k[g, j]
                if k0 <= k <= k1:
                    buf[m] = grp_ord_v[g, j]
                    m += 1
            for k in range(k0, k1 + 1):
                if elig_k[k]:
                    val = scores_k[k]
                    if math.isfinite(val) and val >= best_s:
                        best_s = val
                        best_rho = r_bins_px[k]

        il = i0_lo_flat[c]
        wl = w_lo_flat[c]
        s_lo = (1.0 - wl) * scores_k[il] + wl * scores_k[il + 1]
        if elig_lo_flat[c] and math.isfinite(s_lo):
            if s_lo > best_s:
                best_s = s_lo
                best_rho = r_min_flat[c]
            if off_lo_flat[c]:
                m = _insert_sorted(buf, m, s_lo)

        ih = i0_hi_flat[c]
        wh = w_hi_flat[c]
        s_hi = (1.0 - wh) * scores_k[ih] + wh * scores_k[ih + 1]
        if elig_hi_flat[c] and math.isfinite(s_hi):
            if s_hi > best_s:
                best_s = s_hi
                best_rho = r_max_flat[c]
            if off_hi_flat[c] and abs(r_max_flat[c] - r_min_flat[c]) > 1e-9:
                m = _insert_sorted(buf, m, s_hi)

        cand_n[c] = m
        if m > 0:
            p50 = _linear_percentile_sorted(buf, m, 50.0)
            s4[c] = p50
            s3[c] = _linear_percentile_sorted(buf, m, 75.0)
            s2[c] = _linear_percentile_sorted(buf, m, 90.0)
            s1[c] = _linear_percentile_sorted(buf, m, 95.0)
            s0[c] = best_s
            rho_out[c] = best_rho

            bmax = buf[m - 1]
            tcnt = 0
            for idx in range(m - 1, -1, -1):
                if abs(buf[idx] - bmax) <= 1e-12:
                    tcnt += 1
                else:
                    break
            tied_max[c] = tcnt

            ri = r_idx_flat[c]
            if elig_k[ri] and math.isfinite(scores_k[ri]):
                lv = scores_k[ri]
                s5[c] = lv
                loc_av[c] = True
                s6[c] = p50 if p50 >= lv else lv
            else:
                s6[c] = p50
                s6_fb[c] = True

    return s0, s1, s2, s3, s4, s5, s6, rho_out, cand_n, tied_max, loc_av, s6_fb


def compute_candidate_profile(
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
    """Extract complete matched-support outward and fixed-radius candidate profile for one (t, pa, r, v) hypothesis."""
    n_r = len(r_bins_px)
    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)
    t_cur = float(ts_unix_utc[t_idx])
    dt_sec = (ts_unix_utc[win_indices] - t_cur).astype(np.float64)
    w_t = np.ones(len(win_indices), dtype=np.float64) if tau_hours is None else np.exp(dt_sec / (float(tau_hours) * 3600.0))

    v_px_s = float(kms_to_px_per_sec(float(v_kms), float(rsun_px)))
    r_traj = float(r_bins_px[r_idx]) + v_px_s * dt_sec
    in_fov = (r_traj >= r0) & (r_traj <= r1)
    idx_f = (r_traj - r0) / dr
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
    w = np.clip((idx_f - i0).astype(np.float32), 0.0, 1.0)

    h_pa = vol_ev[win_indices, :, pa_idx].astype(np.float32)
    v_pa = vol_val[win_indices, :, pa_idx].astype(np.float32)
    m_idx = np.arange(len(win_indices), dtype=np.int32)
    ev_move = (1.0 - w) * h_pa[m_idx, i0] + w * h_pa[m_idx, i0 + 1]
    val_move = ((1.0 - w) * v_pa[m_idx, i0] + w * v_pa[m_idx, i0 + 1]) >= 0.5
    valid_move = in_fov & val_move

    if not np.any(valid_move):
        return dict(
            valid=False,
            n_valid=0,
            n_eff=0.0,
            outward=math.nan,
            candidate_radii=np.empty(0, dtype=np.float64),
            candidate_scores=np.empty(0, dtype=np.float64),
            tied_max_radii=np.empty(0, dtype=np.float64),
            rho_opt=math.nan,
            local_available=False,
            local_static=math.nan,
        )

    w_sub = w_t[valid_move]
    sum_w = float(np.sum(w_sub))
    sum_w2 = float(np.sum(w_sub ** 2))
    n_eff = (sum_w * sum_w) / sum_w2
    denom = math.sqrt(n_eff)

    outward_samples = ev_move[valid_move].astype(np.float64)
    outward_contrib = w_sub * outward_samples / denom
    outward = float(np.sum(outward_contrib))

    h_sub = h_pa[valid_move, :]
    v_sub = v_pa[valid_move, :]
    scores_k = np.sum(w_sub[:, None] * h_sub, axis=0, dtype=np.float64) / denom
    elig_k = np.all(v_sub >= 0.5, axis=0)

    r_sub = r_traj[valid_move]
    r_min = float(np.min(r_sub))
    r_max = float(np.max(r_sub))
    tol = 1e-9
    k_lo = int(math.ceil((r_min - r0 - tol) / dr))
    k_hi = int(math.floor((r_max - r0 + tol) / dr))
    k_lo_c = max(0, min(n_r - 1, k_lo))
    k_hi_c = max(0, min(n_r - 1, k_hi))
    has_grid = (k_lo <= k_hi) and (k_lo < n_r) and (k_hi >= 0)

    cand_r = []
    cand_s = []
    if has_grid:
        for k in range(k_lo_c, k_hi_c + 1):
            if elig_k[k] and math.isfinite(scores_k[k]):
                cand_r.append(float(r_bins_px[k]))
                cand_s.append(float(scores_k[k]))

    idx_lo = (r_min - r0) / dr
    i0_lo = max(0, min(n_r - 2, int(math.floor(idx_lo))))
    w_lo = max(0.0, min(1.0, idx_lo - i0_lo))
    elig_lo = bool(np.all(((1.0 - w_lo) * v_sub[:, i0_lo] + w_lo * v_sub[:, i0_lo + 1]) >= 0.5))
    s_lo = float((1.0 - w_lo) * scores_k[i0_lo] + w_lo * scores_k[i0_lo + 1])
    if elig_lo and (1e-9 < w_lo < 1.0 - 1e-9) and math.isfinite(s_lo):
        cand_r.append(r_min)
        cand_s.append(s_lo)

    idx_hi = (r_max - r0) / dr
    i0_hi = max(0, min(n_r - 2, int(math.floor(idx_hi))))
    w_hi = max(0.0, min(1.0, idx_hi - i0_hi))
    elig_hi = bool(np.all(((1.0 - w_hi) * v_sub[:, i0_hi] + w_hi * v_sub[:, i0_hi + 1]) >= 0.5))
    s_hi = float((1.0 - w_hi) * scores_k[i0_hi] + w_hi * scores_k[i0_hi + 1])
    if elig_hi and (1e-9 < w_hi < 1.0 - 1e-9) and abs(r_max - r_min) > 1e-9 and math.isfinite(s_hi):
        cand_r.append(r_max)
        cand_s.append(s_hi)

    cand_r_arr = np.asarray(cand_r, dtype=np.float64)
    cand_s_arr = np.asarray(cand_s, dtype=np.float64)
    order = np.argsort(cand_r_arr)
    cand_r_arr = cand_r_arr[order]
    cand_s_arr = cand_s_arr[order]

    best_s = -math.inf
    rho_opt = math.nan
    if has_grid:
        for k in range(k_lo_c, k_hi_c + 1):
            if elig_k[k] and scores_k[k] >= best_s:
                best_s = float(scores_k[k])
                rho_opt = float(r_bins_px[k])
    if elig_lo and s_lo > best_s:
        best_s = s_lo
        rho_opt = r_min
    if elig_hi and s_hi > best_s:
        best_s = s_hi
        rho_opt = r_max

    tied = cand_r_arr[np.abs(cand_s_arr - float(np.max(cand_s_arr))) <= 1e-12] if len(cand_s_arr) else np.empty(0)
    local_ok = bool(elig_k[r_idx])
    local_val = float(scores_k[r_idx]) if local_ok else math.nan

    if math.isfinite(rho_opt):
        idx_rho = (rho_opt - r0) / dr
        ir0 = max(0, min(n_r - 2, int(math.floor(idx_rho))))
        wr = max(0.0, min(1.0, idx_rho - ir0))
        max_samples = ((1.0 - wr) * h_sub[:, ir0] + wr * h_sub[:, ir0 + 1]).astype(np.float64)
    else:
        max_samples = np.full(len(w_sub), math.nan, dtype=np.float64)
    local_samples = h_sub[:, r_idx].astype(np.float64) if local_ok else np.full(len(w_sub), math.nan, dtype=np.float64)

    return dict(
        valid=True,
        n_valid=int(np.sum(valid_move)),
        n_eff=float(n_eff),
        sum_w=float(sum_w),
        valid_indices=win_indices[valid_move],
        historical_utc=ts_unix_utc[win_indices[valid_move]],
        weights=w_sub,
        outward=outward,
        outward_radii=r_sub,
        outward_samples=outward_samples,
        outward_contrib=outward_contrib,
        grid_radii=r_bins_px.copy(),
        grid_scores=scores_k,
        grid_eligible=elig_k,
        candidate_radii=cand_r_arr,
        candidate_scores=cand_s_arr,
        rho_opt=rho_opt,
        tied_max_radii=tied,
        local_available=local_ok,
        local_static=local_val,
        max_static_samples=max_samples,
        max_static_contrib=w_sub * max_samples / denom,
        local_static_samples=local_samples,
        local_static_contrib=w_sub * local_samples / denom,
        r_min=r_min,
        r_max=r_max,
    )


def compute_d40b_volumes_at_t(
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
    """Single-pass evaluation of outward scores and all static estimator volumes (S0..S7)."""
    n_t, n_r, n_pa = vol_ev.shape
    n_v = len(v_grid_kms)
    n_m = len(win_indices)
    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)
    n_cells = n_v * n_r
    r_bins_f64 = np.asarray(r_bins_px, dtype=np.float64)

    t_prep0 = perf_counter()
    if _shared_geometry is not None and "trajectory" in _shared_geometry:
        w_t, r_traj, in_fov, i0, w, m_idx = _shared_geometry["trajectory"]
    else:
        t_cur = float(ts_unix_utc[t_idx])
        dt_sec = (ts_unix_utc[win_indices] - t_cur).astype(np.float64)
        w_t = np.ones(n_m, dtype=np.float64) if tau_hours is None else np.exp(dt_sec / (float(tau_hours) * 3600.0))
        v_px_s = kms_to_px_per_sec(v_grid_kms.astype(np.float64), rsun_px)
        r_traj = r_bins_px[None, :, None].astype(np.float64) + v_px_s[:, None, None] * dt_sec[None, None, :]
        in_fov = (r_traj >= r0) & (r_traj <= r1)
        idx_f = (r_traj - r0) / dr
        i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
        w = np.clip((idx_f - i0).astype(np.float32), 0.0, 1.0)
        m_idx = np.arange(n_m, dtype=np.int32)[None, None, :]
        if _shared_geometry is not None:
            _shared_geometry["trajectory"] = (w_t, r_traj, in_fov, i0, w, m_idx)

    shape_out = (n_pa, n_r, n_v)
    s_out = np.full(shape_out, np.nan, dtype=np.float64)
    b_s0 = np.full(shape_out, np.nan, dtype=np.float64)
    b_s1 = np.full(shape_out, np.nan, dtype=np.float64)
    b_s2 = np.full(shape_out, np.nan, dtype=np.float64)
    b_s3 = np.full(shape_out, np.nan, dtype=np.float64)
    b_s4 = np.full(shape_out, np.nan, dtype=np.float64)
    b_s5 = np.full(shape_out, np.nan, dtype=np.float64)
    b_s6 = np.full(shape_out, np.nan, dtype=np.float64)
    rho_opt = np.full(shape_out, np.nan, dtype=np.float32)
    n_valid_out = np.zeros(shape_out, dtype=np.int16)
    n_eff_out = np.zeros(shape_out, dtype=np.float32)
    sum_w_out = np.zeros(shape_out, dtype=np.float32)
    cand_count_out = np.zeros(shape_out, dtype=np.int16)
    tied_max_out = np.zeros(shape_out, dtype=np.int16)
    local_avail_out = np.zeros(shape_out, dtype=bool)
    s6_fallback_out = np.zeros(shape_out, dtype=bool)

    h_win = vol_ev[win_indices].astype(np.float32)
    v_win = vol_val[win_indices].astype(np.float32)

    def _precompute_groups(mask_bool_3d: np.ndarray):
        packed = np.packbits(mask_bool_3d.reshape(-1, n_m), axis=1)
        n_bytes = packed.shape[1]
        void_view = packed.view(np.dtype((np.void, n_bytes))).ravel()
        _, first_idx, inv_m = np.unique(void_view, return_index=True, return_inverse=True)
        flat_bool = mask_bool_3d.reshape(-1, n_m)
        tol = 1e-9

        group_id_flat = np.full(n_cells, -1, dtype=np.int32)
        _, r_idx_2d = np.indices((n_v, n_r))
        r_idx_flat = r_idx_2d.ravel().astype(np.int32)
        r_min_flat = np.zeros(n_cells, dtype=np.float64)
        r_max_flat = np.zeros(n_cells, dtype=np.float64)
        k_lo_flat = np.zeros(n_cells, dtype=np.int32)
        k_hi_flat = np.zeros(n_cells, dtype=np.int32)
        has_grid_flat = np.zeros(n_cells, dtype=bool)
        i0_lo_flat = np.zeros(n_cells, dtype=np.int32)
        w_lo_flat = np.zeros(n_cells, dtype=np.float64)
        off_lo_flat = np.zeros(n_cells, dtype=bool)
        i0_hi_flat = np.zeros(n_cells, dtype=np.int32)
        w_hi_flat = np.zeros(n_cells, dtype=np.float64)
        off_hi_flat = np.zeros(n_cells, dtype=bool)
        m_vecs = []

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
            off_lo = (w_lo > 1e-9) & (w_lo < 1.0 - 1e-9)
            off_hi = (w_hi > 1e-9) & (w_hi < 1.0 - 1e-9)

            group_id_flat[sel_flat] = gid
            r_min_flat[sel_flat] = r_min_arr
            r_max_flat[sel_flat] = r_max_arr
            k_lo_flat[sel_flat] = k_lo_c
            k_hi_flat[sel_flat] = k_hi_c
            has_grid_flat[sel_flat] = has_grid
            i0_lo_flat[sel_flat] = i0_lo
            w_lo_flat[sel_flat] = w_lo
            off_lo_flat[sel_flat] = off_lo
            i0_hi_flat[sel_flat] = i0_hi
            w_hi_flat[sel_flat] = w_hi
            off_hi_flat[sel_flat] = off_hi
            m_vecs.append((m_vec, sel_flat, i0_lo, w_lo, i0_hi, w_hi))
            gid += 1

        return dict(
            m_vecs=m_vecs,
            group_id_flat=group_id_flat,
            r_idx_flat=r_idx_flat,
            r_min_flat=r_min_flat,
            r_max_flat=r_max_flat,
            k_lo_flat=k_lo_flat,
            k_hi_flat=k_hi_flat,
            has_grid_flat=has_grid_flat,
            i0_lo_flat=i0_lo_flat,
            w_lo_flat=w_lo_flat,
            off_lo_flat=off_lo_flat,
            i0_hi_flat=i0_hi_flat,
            w_hi_flat=w_hi_flat,
            off_hi_flat=off_hi_flat,
        )

    if _shared_geometry is not None and "groups" in _shared_geometry:
        fov_groups, pa_groups_cache = _shared_geometry["groups"]
    else:
        fov_groups = _precompute_groups(in_fov)
        pa_groups_cache = {}
        if _shared_geometry is not None:
            _shared_geometry["groups"] = fov_groups, pa_groups_cache

    profile_s = perf_counter() - t_prep0
    kernel_s = 0.0

    for pa in range(n_pa):
        t0 = perf_counter()
        h_pa = h_win[:, :, pa]
        v_pa = v_win[:, :, pa]
        all_pa_valid = bool(np.all(v_pa >= 0.5))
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
            b_s0[pa] = zmap
            b_s1[pa] = zmap
            b_s2[pa] = zmap
            b_s3[pa] = zmap
            b_s4[pa] = zmap
            b_s5[pa] = zmap
            b_s6[pa] = zmap
            n_valid_out[pa] = nv_fov
            n_eff_out[pa] = ne_fov.astype(np.float32)
            sum_w_out[pa] = sw_fov.astype(np.float32)
            local_avail_out[pa] = has_v
            cnt = np.where(fov_groups["has_grid_flat"], fov_groups["k_hi_flat"] - fov_groups["k_lo_flat"] + 1, 0)
            cnt = cnt + fov_groups["off_lo_flat"].astype(np.int32) + (
                fov_groups["off_hi_flat"] & (np.abs(fov_groups["r_max_flat"] - fov_groups["r_min_flat"]) > 1e-9)
            ).astype(np.int32)
            cnt_2d = cnt.reshape(n_v, n_r).T.astype(np.int16)
            cand_count_out[pa] = cnt_2d
            tied_max_out[pa] = cnt_2d
            profile_s += perf_counter() - t0
            continue

        ev_move = (1.0 - w) * h_pa[m_idx, i0] + w * h_pa[m_idx, i0 + 1]
        if all_pa_valid:
            valid_move = in_fov
            gpack = fov_groups
        else:
            v_key = (v_pa >= 0.5).tobytes()
            if v_key in pa_groups_cache:
                gpack, valid_move = pa_groups_cache[v_key]
            else:
                val_move_i = ((1.0 - w) * v_pa[m_idx, i0] + w * v_pa[m_idx, i0 + 1]) >= 0.5
                valid_move = in_fov & val_move_i
                gpack = _precompute_groups(valid_move)
                pa_groups_cache[v_key] = (gpack, valid_move)

        nv = np.sum(valid_move, axis=2, dtype=np.int16)
        w_valid = np.where(valid_move, w_t[None, None, :], 0.0)
        sum_w_map = np.sum(w_valid, axis=2, dtype=np.float64)
        sum_w2_map = np.sum(w_valid ** 2, axis=2, dtype=np.float64)
        n_eff_map = np.where(sum_w2_map > 0.0, (sum_w_map ** 2) / np.maximum(sum_w2_map, 1e-30), 0.0)
        w_sum_e = np.sum(w_valid * ev_move, axis=2, dtype=np.float64)
        s_out_map = np.where(n_eff_map > 0.0, w_sum_e / np.sqrt(np.maximum(n_eff_map, 1e-30)), np.nan)

        n_grp = len(gpack["m_vecs"])
        scores_k_all = np.full((n_grp, n_r), np.nan, dtype=np.float64)
        elig_k_all = np.zeros((n_grp, n_r), dtype=bool)
        if all_pa_valid:
            elig_lo_flat = np.ones(n_cells, dtype=bool)
            elig_hi_flat = np.ones(n_cells, dtype=bool)
        else:
            elig_lo_flat = np.zeros(n_cells, dtype=bool)
            elig_hi_flat = np.zeros(n_cells, dtype=bool)

        for gid, (m_vec, sel_flat, i0_lo, w_lo, i0_hi, w_hi) in enumerate(gpack["m_vecs"]):
            w_sub = w_t[m_vec]
            sum_w = float(np.sum(w_sub))
            sum_w2 = float(np.sum(w_sub ** 2))
            if sum_w <= 0.0 or sum_w2 <= 0.0:
                continue
            denom_neff = math.sqrt((sum_w * sum_w) / sum_w2)
            scores_k_all[gid] = np.sum(w_sub[:, None] * h_pa[m_vec, :], axis=0, dtype=np.float64) / denom_neff
            if all_pa_valid:
                elig_k_all[gid] = True
            else:
                v_sub = v_pa[m_vec, :]
                elig_k_all[gid] = np.all(v_sub >= 0.5, axis=0)
                elig_lo_flat[sel_flat] = np.all(((1.0 - w_lo[None, :]) * v_sub[:, i0_lo] + w_lo[None, :] * v_sub[:, i0_lo + 1]) >= 0.5, axis=0)
                elig_hi_flat[sel_flat] = np.all(((1.0 - w_hi[None, :]) * v_sub[:, i0_hi] + w_hi[None, :] * v_sub[:, i0_hi + 1]) >= 0.5, axis=0)
        profile_s += perf_counter() - t0

        t_n0 = perf_counter()
        s0_f, s1_f, s2_f, s3_f, s4_f, s5_f, s6_f, rho_f, cnt_f, tied_f, loc_f, s6fb_f = _solve_pa_cells_numba(
            scores_k_all, elig_k_all,
            gpack["group_id_flat"], gpack["r_idx_flat"], gpack["r_min_flat"], gpack["r_max_flat"],
            gpack["k_lo_flat"], gpack["k_hi_flat"], gpack["has_grid_flat"],
            gpack["i0_lo_flat"], gpack["w_lo_flat"], gpack["off_lo_flat"],
            gpack["i0_hi_flat"], gpack["w_hi_flat"], gpack["off_hi_flat"],
            elig_lo_flat, elig_hi_flat, r_bins_f64,
        )
        kernel_s += perf_counter() - t_n0

        s_out[pa] = s_out_map.T
        b_s0[pa] = s0_f.reshape(n_v, n_r).T
        b_s1[pa] = s1_f.reshape(n_v, n_r).T
        b_s2[pa] = s2_f.reshape(n_v, n_r).T
        b_s3[pa] = s3_f.reshape(n_v, n_r).T
        b_s4[pa] = s4_f.reshape(n_v, n_r).T
        b_s5[pa] = s5_f.reshape(n_v, n_r).T
        b_s6[pa] = s6_f.reshape(n_v, n_r).T
        rho_opt[pa] = rho_f.reshape(n_v, n_r).T.astype(np.float32)
        n_valid_out[pa] = nv.T
        n_eff_out[pa] = n_eff_map.T.astype(np.float32)
        sum_w_out[pa] = sum_w_map.T.astype(np.float32)
        cand_count_out[pa] = cnt_f.reshape(n_v, n_r).T
        tied_max_out[pa] = tied_f.reshape(n_v, n_r).T
        local_avail_out[pa] = loc_f.reshape(n_v, n_r).T
        s6_fallback_out[pa] = s6fb_f.reshape(n_v, n_r).T

    return {
        "outward": s_out,
        "S0": b_s0,
        "S1": b_s1,
        "S2": b_s2,
        "S3": b_s3,
        "S4": b_s4,
        "S5": b_s5,
        "S6": b_s6,
        "S7": np.where(np.isfinite(s_out), 0.0, np.nan),
        "rho_opt": rho_opt,
        "n_valid": n_valid_out,
        "n_eff": n_eff_out,
        "sum_w": sum_w_out,
        "candidate_count": cand_count_out,
        "tied_max_count": tied_max_out,
        "local_available": local_avail_out,
        "s6_fallback": s6_fallback_out,
        "timing": np.array([profile_s, kernel_s], dtype=np.float64),
    }


def select_velocity_map(
    vol: Dict[str, np.ndarray],
    estimator: str,
    current_valid: np.ndarray,
    velocities: np.ndarray,
    coeff: float,
    frozen_vel_idx: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Evaluate S_m = O - c_t * B_m and project over velocities (or at frozen S0 velocity)."""
    outward = vol["outward"]
    static = vol[estimator]
    c = 0.0 if estimator == "S7" else float(coeff)
    if estimator == "S7":
        score = outward.astype(np.float32)
    elif c == 1.0:
        score = (outward - static).astype(np.float32)
    else:
        score = (outward - c * static).astype(np.float32)

    ok = np.isfinite(score) & (vol["n_valid"] > 0) & current_valid[..., None]
    valid = ok.any(axis=-1)
    if frozen_vel_idx is None:
        idx = np.argmax(np.where(ok, score, -1e9), axis=-1)
    else:
        idx = frozen_vel_idx
        frozen_ok = np.take_along_axis(ok, idx[..., None], axis=-1)[..., 0]
        valid = valid & frozen_ok

    def gather(arr: np.ndarray, fill=np.nan, dtype=np.float32) -> np.ndarray:
        vals = np.take_along_axis(arr, idx[..., None], axis=-1)[..., 0]
        return np.where(valid, vals, fill).astype(dtype)

    signed = gather(score)
    best_s = np.where(valid, signed, np.nan)
    ok_second = ok.copy()
    rows_pa, cols_r = np.indices(idx.shape)
    ok_second[rows_pa, cols_r, idx] = False
    has_second = ok_second.any(axis=-1) & valid
    second_best = np.where(has_second, np.max(np.where(ok_second, score, -1e9), axis=-1), np.nan).astype(np.float32)

    return dict(
        evidence=np.where(valid, np.maximum(signed, 0.0), np.nan).astype(np.float32),
        signed=signed,
        valid=valid,
        velocity=np.where(valid, velocities[idx], np.nan).astype(np.float32),
        vel_idx=idx.astype(np.int16),
        outward=gather(outward),
        static=gather(static),
        rho_opt=gather(vol["rho_opt"]),
        n_valid=gather(vol["n_valid"], fill=0, dtype=np.int16),
        n_eff=gather(vol["n_eff"]),
        candidate_count=gather(vol["candidate_count"], fill=0, dtype=np.int16),
        tied_max_count=gather(vol["tied_max_count"], fill=0, dtype=np.int16),
        local_available=gather(vol["local_available"], fill=False, dtype=bool),
        s6_fallback=gather(vol["s6_fallback"], fill=False, dtype=bool),
        second_best=second_best,
        best_score=best_s,
    )
