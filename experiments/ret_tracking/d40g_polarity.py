"""Core engine for RET-D40-G: Polarity RET (G0-G7), Correspondence fields, and J0-J2 diagnostics."""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d22_online_evidence import PolarGridGeometry, polarities
from experiments.ret_tracking.ret_evidence_engine import apply_spatial_gaussian_spreading, sample_polar_evidence
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

PRIMARY_MODES = ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7")
MODE_LABELS = {
    "G0": "Positive-only RET + Global Maximum Static",
    "G1": "Negative-only RET + Global Maximum Static",
    "G2": "Absolute-value RET (|z|) + Global Maximum Static",
    "G3": "Positive-only RET (Outward only, no Static)",
    "G4": "Negative-only RET (Outward only, no Static)",
    "G5": "Absolute-value RET (Outward only, no Static)",
    "G6": "Correspondence C_t=min(P_{t-1},N_t) RET + Global Maximum Static",
    "G7": "Correspondence C_t RET (Outward only, no Static)",
}
RESIDUAL_EPS = 1e-4


def preprocess_symmetric_polarities(
    rd_img: np.ndarray,
    val_mask: np.ndarray,
    grid: PolarGridGeometry,
    sigma_smooth: float = 1.0,
    sigma_spread: float = 2.0,
) -> Dict[str, np.ndarray | float]:
    """Exact symmetric D22 preprocessing pipeline from signed RD to (P, N, |z|) polar cubes."""
    from scipy.ndimage import gaussian_filter

    val_b = np.asarray(val_mask, dtype=bool)
    img = np.asarray(rd_img, dtype=np.float32)
    num = gaussian_filter(np.where(val_b, img, 0.0), sigma_smooth, mode="constant", cval=0.0)
    den = gaussian_filter(val_b.astype(float), sigma_smooth, mode="constant", cval=0.0)
    smoothed = np.full(img.shape, np.nan, dtype=np.float32)
    good = val_b & (den > 0.0)
    smoothed[good] = (num[good] / den[good]).astype(np.float32)

    fin = smoothed[good & np.isfinite(smoothed)]
    mu = float(fin.mean()) if fin.size else 0.0
    sd = float(fin.std()) if fin.size else 1.0
    z_global = np.zeros(img.shape, dtype=np.float32)
    if fin.size and sd > 0.0:
        z_global[good] = (smoothed[good] - mu) / sd

    pol_pna, pol_valid = polarities(z_global, val_b, grid)
    return dict(
        z_global=z_global,
        good=good,
        polar=pol_pna,  # (3, n_r, n_pa) = [P, N, |z|]
        polar_valid=pol_valid,  # (n_r, n_pa)
        mu=mu,
        sd=sd,
    )


def compute_correspondence_sequence(
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    p_valid: np.ndarray,
    chain_available: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute direct adjacent correspondence C_t = min(P_{t-1}, N_t) and IoU overlap.

    Wherever correspondence cannot be calculated (t==0, ~chain_available[t], or ~common_valid),
    c_valid is False and c_field is NaN (never treated as measured zero!).
    Returns: c_field (n_t, n_r, n_pa), c_valid (n_t, n_r, n_pa), intersection, union, overlap_iou.
    """
    n_t = p_pos.shape[0]
    c_field = np.full(p_pos.shape, np.nan, dtype=np.float32)
    c_valid = np.zeros(p_valid.shape, dtype=bool)
    inter = np.zeros(n_t, dtype=np.float64)
    union = np.zeros(n_t, dtype=np.float64)
    iou = np.full(n_t, np.nan, dtype=np.float64)

    for i in range(1, n_t):
        if not bool(chain_available[i]):
            continue
        common = p_valid[i - 1] & p_valid[i]
        if not np.any(common):
            continue
        pp = np.maximum(np.where(common, p_pos[i - 1], 0.0), 0.0)
        nn = np.maximum(np.where(common, p_neg[i], 0.0), 0.0)
        mn = np.minimum(pp, nn).astype(np.float32)
        mx = np.maximum(pp, nn).astype(np.float32)
        c_field[i] = np.where(common, mn, np.nan)
        c_valid[i] = common
        i_sum = float(mn[common].sum(dtype=np.float64))
        u_sum = float(mx[common].sum(dtype=np.float64))
        inter[i] = i_sum
        union[i] = u_sum
        if u_sum > 0.0:
            iou[i] = i_sum / u_sum
    return c_field, c_valid, inter, union, iou


def project_volume_mode(
    vol: Dict[str, np.ndarray],
    current_valid: np.ndarray,
    v_grid_kms: np.ndarray,
    is_first: bool,
    use_static: bool,
) -> Dict[str, np.ndarray]:
    """Select optimal velocity and 2D maps from a (n_pa, n_r, n_v) D1F volume using B2 rules."""
    outw = vol["s_out_neff"]
    stat = vol["s_stat_neff"]
    nv = vol["n_valid"]
    ne = vol["n_eff"]
    if use_static:
        coeff = 0.5 if is_first else 1.0
        score = vol["d_neff"] if not is_first else (outw - coeff * stat)
    else:
        score = outw
    ok = np.isfinite(score) & (nv > 0) & current_valid[..., None]
    support = ok.any(axis=2)
    j = np.argmax(np.where(ok, score, -1e9), axis=2)

    def pick(arr: np.ndarray, dtype=np.float32) -> np.ndarray:
        vals = np.take_along_axis(arr, j[..., None], axis=2)[..., 0]
        return np.where(support, vals, np.nan if np.issubdtype(dtype, np.floating) else 0).astype(dtype)

    signed = np.where(support, np.take_along_axis(score, j[..., None], axis=2)[..., 0], np.nan).astype(np.float32)
    evidence = np.where(support, np.maximum(signed, 0.0), np.nan).astype(np.float32)
    return dict(
        valid=support,
        evidence=evidence,
        signed=signed,
        outward=pick(outw, np.float32),
        static=pick(stat, np.float32),
        rho_opt=pick(vol["rho_opt"], np.float32),
        n_valid=pick(nv, np.int16),
        n_eff=pick(ne, np.float32),
        vel_idx=np.where(support, j, 0).astype(np.int16),
        velocity=np.where(support, v_grid_kms[j], np.nan).astype(np.float32),
        score_volume=score.astype(np.float32),
        ok_volume=ok,
    )


def compute_d40g_at_t(
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    p_abs: np.ndarray,
    p_val: np.ndarray,
    c_field: np.ndarray,
    c_val: np.ndarray,
    r_bins_px: np.ndarray,
    ts_unix_utc: np.ndarray,
    t_idx: int,
    win_indices: np.ndarray,
    v_grid_kms: np.ndarray,
    rsun_px: float,
    is_first: bool,
    tau_hours: float = 3.0,
    keep_volumes: bool = False,
) -> Dict[str, dict]:
    """Compute all 8 primary D40-G modes (G0-G7) sharing trajectory geometry at frame t_idx."""
    shared_geo: dict = {}
    cur_val = p_val[t_idx].T
    cur_cval = c_val[t_idx].T
    clean_c = np.where(c_val, np.nan_to_num(c_field, nan=0.0), 0.0).astype(np.float32)

    vol_p = compute_d1f_volumes_at_t(p_pos, p_val, r_bins_px, ts_unix_utc, t_idx, win_indices, v_grid_kms, rsun_px, tau_hours, _shared_geometry=shared_geo)
    vol_n = compute_d1f_volumes_at_t(p_neg, p_val, r_bins_px, ts_unix_utc, t_idx, win_indices, v_grid_kms, rsun_px, tau_hours, _shared_geometry=shared_geo)
    vol_a = compute_d1f_volumes_at_t(p_abs, p_val, r_bins_px, ts_unix_utc, t_idx, win_indices, v_grid_kms, rsun_px, tau_hours, _shared_geometry=shared_geo)
    vol_c = compute_d1f_volumes_at_t(clean_c, c_val, r_bins_px, ts_unix_utc, t_idx, win_indices, v_grid_kms, rsun_px, tau_hours, _shared_geometry=shared_geo)

    specs = (
        ("G0", vol_p, cur_val, True),
        ("G1", vol_n, cur_val, True),
        ("G2", vol_a, cur_val, True),
        ("G3", vol_p, cur_val, False),
        ("G4", vol_n, cur_val, False),
        ("G5", vol_a, cur_val, False),
        ("G6", vol_c, cur_cval, True),
        ("G7", vol_c, cur_cval, False),
    )
    out = {}
    for m, vol, cm, use_s in specs:
        proj = project_volume_mode(vol, cm, v_grid_kms, is_first, use_s)
        if not keep_volumes:
            proj.pop("score_volume", None)
            proj.pop("ok_volume", None)
        out[m] = proj
    return out


def interpolate_lagged_volume(
    score_vol: np.ndarray,
    ok_vol: np.ndarray,
    r_bins_px: np.ndarray,
    v_grid_kms: np.ndarray,
    rsun_px: float,
    dt_step_sec: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample a 3D (n_pa, n_r, n_v) score volume at lag-aligned radius r_lag = r - v * dt_step.

    Used strictly causally for J1 (negative N_t following P_{t-1}) and J2 (correspondence C_t
    aligned to P_{t-1}'s previous radial position). Marks r_lag < r_min or invalid brackets unavailable.
    """
    n_pa, n_r, n_v = score_vol.shape
    if not (np.isfinite(dt_step_sec) and dt_step_sec > 0.0):
        return np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32), np.zeros((n_pa, n_r, n_v), dtype=bool)

    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(n_r - 1)
    vp = kms_to_px_per_sec(v_grid_kms.astype(np.float64), rsun_px)  # (n_v,)
    r_lag = r_bins_px[:, None].astype(np.float64) - vp[None, :] * float(dt_step_sec)  # (n_r, n_v)
    in_fov = (r_lag >= r0 - 1e-9) & (r_lag <= r1 + 1e-9)
    idx_f = (r_lag - r0) / dr
    i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, n_r - 2)
    i1 = i0 + 1
    al = np.clip(idx_f - i0, 0.0, 1.0).astype(np.float32)

    v_ix = np.arange(n_v, dtype=np.int32)[None, :]
    ok0 = ok_vol[:, i0, v_ix]
    ok1 = ok_vol[:, i1, v_ix]
    # Note when al == 0, only ok0 is strictly needed (exact grid match)
    avail = in_fov[None, :, :] & np.where(al[None, :, :] <= 1e-7, ok0, ok0 & ok1)
    s0 = np.where(ok0, score_vol[:, i0, v_ix], 0.0)
    s1 = np.where(ok1, score_vol[:, i1, v_ix], 0.0)
    val = ((1.0 - al[None, :, :]) * s0 + al[None, :, :] * s1).astype(np.float32)
    val = np.where(avail, val, np.nan)
    return val, avail


def compute_joint_diagnostics_at_t(
    g_res: Dict[str, dict],
    r_bins_px: np.ndarray,
    v_grid_kms: np.ndarray,
    rsun_px: float,
    dt_step_sec: float,
    chain_available_t: bool,
) -> Dict[str, dict]:
    """Evaluate J0, J1 (common-velocity lag-aligned N), J2 (lag-aligned C), and zero-lag D24 F5 control.

    Requires g_res to have been computed with keep_volumes=True!
    """
    sp_vol = g_res["G0"]["score_volume"]
    ok_p = g_res["G0"]["ok_volume"]
    sn_vol = g_res["G1"]["score_volume"]
    ok_n = g_res["G1"]["ok_volume"]
    sc_vol = g_res["G6"]["score_volume"]
    ok_c = g_res["G6"]["ok_volume"]

    # Clipped nonnegative scores per hypothesis (PA, r, v)
    ep = np.where(ok_p, np.maximum(sp_vol, 0.0), np.nan)
    en_zero = np.where(ok_n, np.maximum(sn_vol, 0.0), np.nan)

    if chain_available_t:
        sn_lag, avail_n_lag = interpolate_lagged_volume(sn_vol, ok_n, r_bins_px, v_grid_kms, rsun_px, dt_step_sec)
        sc_lag, avail_c_lag = interpolate_lagged_volume(sc_vol, ok_c, r_bins_px, v_grid_kms, rsun_px, dt_step_sec)
    else:
        sn_lag = np.full_like(sp_vol, np.nan)
        avail_n_lag = np.zeros_like(ok_p)
        sc_lag = np.full_like(sp_vol, np.nan)
        avail_c_lag = np.zeros_like(ok_p)

    en_lag = np.where(avail_n_lag, np.maximum(sn_lag, 0.0), np.nan)
    ec_lag = np.where(avail_c_lag, np.maximum(sc_lag, 0.0), np.nan)

    def summarize_joint(e_primary: np.ndarray, ok_prim: np.ndarray, e_aux: np.ndarray, ok_aux: np.ndarray) -> dict:
        both = ok_prim & ok_aux
        only_p = ok_prim & (~ok_aux)
        # Before velocity maximization: combine at identical velocity channel v!
        ep_c = np.where(both, np.maximum(e_primary, 0.0), np.nan)
        ea_c = np.where(both, np.maximum(e_aux, 0.0), np.nan)
        vol_sum = ep_c + ea_c
        vol_mean = 0.5 * vol_sum
        vol_min = np.minimum(ep_c, ea_c)
        vol_gmean = np.sqrt(np.maximum(ep_c, 0.0) * np.maximum(ea_c, 0.0))

        # Maximize each joint volume over common-valid velocities (fallback strictly separated)
        has_both = both.any(axis=2)
        has_p = ok_prim.any(axis=2)

        def max_2d(v_3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            idx = np.argmax(np.where(both, v_3d, -1e9), axis=2)
            sc_2d = np.where(has_both, np.take_along_axis(v_3d, idx[..., None], axis=2)[..., 0], np.nan).astype(np.float32)
            vel_2d = np.where(has_both, v_grid_kms[idx], np.nan).astype(np.float32)
            return sc_2d, vel_2d

        j_sum, v_sum = max_2d(vol_sum)
        j_mean, v_mean = max_2d(vol_mean)
        j_min, v_min = max_2d(vol_min)
        j_gmean, v_gmean = max_2d(vol_gmean)

        # Fallback-preserved score (use P alone ONLY when aux is genuinely unavailable across all v, never when aux==0 measured disagreement!)
        p_2d = g_res["G0"]["evidence"]
        vp_2d = g_res["G0"]["velocity"]
        unavail_fallback = has_p & (~has_both)
        j_mean_fb = np.where(has_both, j_mean, np.where(unavail_fallback, p_2d, np.nan)).astype(np.float32)
        v_mean_fb = np.where(has_both, v_mean, np.where(unavail_fallback, vp_2d, np.nan)).astype(np.float32)

        # Also evaluate N/C score at G0's winning velocity (for P-conditioned velocity agreement)
        vi_p = g_res["G0"]["vel_idx"]
        aux_at_vp_avail = np.take_along_axis(ok_aux, vi_p[..., None], axis=2)[..., 0] & has_p
        aux_at_vp = np.where(
            aux_at_vp_avail,
            np.take_along_axis(np.nan_to_num(e_aux, nan=0.0), vi_p[..., None], axis=2)[..., 0],
            np.nan,
        ).astype(np.float32)

        return dict(
            valid_joint=has_both,
            valid_p=has_p,
            unavail_aux_mask=unavail_fallback,
            score_sum=j_sum,
            score_mean=j_mean,
            score_min=j_min,
            score_gmean=j_gmean,
            score_mean_with_unavail_fallback=j_mean_fb,
            vel_sum=v_sum,
            vel_mean=v_mean,
            vel_min=v_min,
            vel_gmean=v_gmean,
            vel_mean_with_unavail_fallback=v_mean_fb,
            aux_at_vp=aux_at_vp,
            aux_at_vp_avail=aux_at_vp_avail,
        )

    j1 = summarize_joint(ep, ok_p, en_lag, avail_n_lag)
    j2 = summarize_joint(ep, ok_p, ec_lag, avail_c_lag)
    j_zerolag_d24f5 = summarize_joint(ep, ok_p, en_zero, ok_n)

    return dict(
        J0=dict(
            p_evidence=g_res["G0"]["evidence"],
            p_velocity=g_res["G0"]["velocity"],
            n_evidence=g_res["G1"]["evidence"],
            n_velocity=g_res["G1"]["velocity"],
            p_valid=g_res["G0"]["valid"],
            n_valid=g_res["G1"]["valid"],
        ),
        J1=j1,
        J2=j2,
        J_zerolag_D24F5=j_zerolag_d24f5,
        lag_volumes=dict(sn_lag=sn_lag, avail_n_lag=avail_n_lag, sc_lag=sc_lag, avail_c_lag=avail_c_lag),
    )


def sample_utclag_correspondence_trajectory(
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    p_val: np.ndarray,
    c_field: np.ndarray,
    c_val: np.ndarray,
    chain_prev_idx: np.ndarray,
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
    """Exact UTC variable-cadence trajectory audit at (t_idx, pa_idx, r_idx, v_kms).

    For each win frame s with valid previous observation s_prev = chain_prev_idx[s] >= 0:
      r_P(s)      = r_bins[r_idx] + v_px * (t_s - t_t)
      r_P(s_prev) = r_bins[r_idx] + v_px * (t_{s_prev} - t_t)   [physical position at previous frame!]
    Samples P(s, r_P(s)), P(s_prev, r_P(s_prev)), N(s, r_P(s_prev)), and C(s, r_P(s_prev)).
    """
    r0 = float(r_bins_px[0])
    r1 = float(r_bins_px[-1])
    dr = (r1 - r0) / float(len(r_bins_px) - 1)
    vp = float(kms_to_px_per_sec(v_kms, rsun_px))
    r_end = float(r_bins_px[r_idx])
    t_cur = float(ts_unix_utc[t_idx])
    tau_s = float(tau_hours) * 3600.0

    def interp_at(arr2d: np.ndarray, val2d: np.ndarray, r_q: float) -> Tuple[float, bool]:
        if not (r0 - 1e-9 <= r_q <= r1 + 1e-9):
            return math.nan, False
        idx_f = (r_q - r0) / dr
        i0 = int(max(0, min(len(r_bins_px) - 2, math.floor(idx_f))))
        al = max(0.0, min(1.0, idx_f - i0))
        v_q = (1.0 - al) * float(val2d[i0]) + al * float(val2d[i0 + 1])
        if v_q < 0.5:
            return math.nan, False
        val_q = (1.0 - al) * float(arr2d[i0]) + al * float(arr2d[i0 + 1])
        return val_q, math.isfinite(val_q)

    rows = []
    for s in win_indices.tolist():
        dt_s = float(ts_unix_utc[s] - t_cur)
        wt = math.exp(dt_s / tau_s)
        r_p = r_end + vp * dt_s
        vp_val, p_ok = interp_at(p_pos[s, :, pa_idx], p_val[s, :, pa_idx], r_p)

        sp = int(chain_prev_idx[s])
        if sp >= 0:
            dt_prev = float(ts_unix_utc[sp] - t_cur)
            r_prev = r_end + vp * dt_prev
            p_prev_val, p_prev_ok = interp_at(p_pos[sp, :, pa_idx], p_val[sp, :, pa_idx], r_prev)
            n_val, n_ok = interp_at(p_neg[s, :, pa_idx], p_val[s, :, pa_idx], r_prev)
            c_clean = np.where(c_val[s, :, pa_idx], c_field[s, :, pa_idx], np.nan)
            cv_val, c_ok = interp_at(c_clean, c_val[s, :, pa_idx], r_prev)
        else:
            r_prev = math.nan
            p_prev_val = n_val = cv_val = math.nan
            p_prev_ok = n_ok = c_ok = False

        rows.append(
            dict(
                frame=int(s),
                prev_frame=sp,
                weight=wt,
                r_p_px=r_p,
                p_cur=vp_val if p_ok else math.nan,
                r_lag_utc_px=r_prev,
                p_prev_at_lag=p_prev_val if p_prev_ok else math.nan,
                n_cur_at_lag=n_val if n_ok else math.nan,
                c_cur_at_lag=cv_val if c_ok else math.nan,
            )
        )
    return dict(pa_idx=pa_idx, r_px=r_end, v_kms=v_kms, samples=rows)
