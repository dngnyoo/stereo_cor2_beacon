"""Core RET-D40-I role separation engine: separate positive magnitude, joint motion verification (I0-I4), and matched-support attribution."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
from numba import njit

from experiments.ret_tracking.d1_score_volume_engine import kms_to_px_per_sec
from experiments.ret_tracking.d1f_temporal_decay_engine import compute_d1f_volumes_at_t
from experiments.ret_tracking.d40g_polarity import project_volume_mode
from experiments.ret_tracking.d40h_joint import RESIDUAL_EPS, compute_d40h_mode_at_t

VERIFIER_SPECS: Dict[str, Tuple[str, str, str]] = {
    "PN_min_S2": ("PN", "min", "S2"),
    "PC_min_S2": ("PC", "min", "S2"),
    "PN_mean_S3sep": ("PN", "mean", "S3_sep"),
}

ALL_VERIFIERS = ("PN_min_S2", "PC_min_S2", "PN_mean_S3sep")
ROLE_MODES = ("I0", "I1", "I2", "I3", "I4")


@njit(cache=True)
def _compute_matched_positive_numba(
    p_pa_mr: np.ndarray,
    vp_pa_mr: np.ndarray,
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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact P-only (O_P_matched, B_P_matched, ok_matched) using the exact strict joint temporal support A_J."""
    n_pa, n_m, n_r = p_pa_mr.shape
    n_v = r_p.shape[0]
    r0 = r_bins_px[0]
    r1 = r_bins_px[-1]
    dr = (r1 - r0) / float(n_r - 1)

    out_op = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    out_bp = np.full((n_pa, n_r, n_v), np.nan, dtype=np.float32)
    out_nv = np.zeros((n_pa, n_r, n_v), dtype=np.int16)

    grid_p_cache = np.full((n_r, n_r), -1e30, dtype=np.float64)
    grid_ok_cache = np.zeros((n_r, n_r), dtype=np.bool_)
    wp_grid = np.zeros((n_m, n_r), dtype=np.float64)
    ok_grid = np.zeros((n_m, n_r), dtype=np.bool_)
    seen_codes = np.zeros(n_r, dtype=np.uint64)
    r_code = np.zeros(n_r, dtype=np.uint64)
    r_rmn = np.zeros(n_r, dtype=np.float64)
    r_rmx = np.zeros(n_r, dtype=np.float64)
    r_denom = np.zeros(n_r, dtype=np.float64)
    r_grp_idx = np.zeros(n_r, dtype=np.int32)
    a_mask_buf = np.zeros(n_m, dtype=np.bool_)

    for pa in range(n_pa):
        for i in range(n_m):
            wi = w_t[i]
            for k in range(n_r):
                okp = vp_pa_mr[pa, i, k] >= 0.5
                ok_grid[i, k] = okp
                wp_grid[i, k] = (wi * p_pa_mr[pa, i, k]) if okp else 0.0

        for vi in range(n_v):
            n_uniq = 0
            for ri in range(n_r):
                sw = 0.0
                sw2 = 0.0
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
                    if not in_fov_n[vi, ri, i]:
                        continue
                    idx_n = i0_n[vi, ri, i]
                    al_n = a_n[vi, ri, i]
                    va0 = va_pa_mr[pa, i, idx_n]
                    va1 = va_pa_mr[pa, i, idx_n + 1]
                    if ((1.0 - al_n) * va0 + al_n * va1) < 0.5:
                        continue
                    pv = (1.0 - al_p) * (p_pa_mr[pa, i, idx_p] if vp0 >= 0.5 else 0.0) + al_p * (p_pa_mr[pa, i, idx_p + 1] if vp1 >= 0.5 else 0.0)
                    wi = w_t[i]
                    sw += wi
                    sw2 += wi * wi
                    acc_o += wi * pv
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
                out_op[pa, ri, vi] = np.float32(acc_o / denom)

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
                                acc += wp_grid[i, k]
                        grid_ok_cache[gid, k] = elig
                        grid_p_cache[gid, k] = (acc / denom) if elig else -1e30
                r_grp_idx[ri] = gid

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
                for k in range(max(0, k_lo), min(n_r - 1, k_hi) + 1):
                    if grid_ok_cache[gid, k] and grid_p_cache[gid, k] > best:
                        best = grid_p_cache[gid, k]
                for b_idx in range(2):
                    rho_b = rmn if b_idx == 0 else rmx
                    if b_idx == 1 and abs(rmx - rmn) <= 1e-9:
                        continue
                    if not ((rho_b >= r0 - 1e-9) and (rho_b <= r1 + 1e-9)):
                        continue
                    bp_f = (min(max(rho_b, r0), r1) - r0) / dr
                    p0 = int(np.floor(bp_f))
                    if p0 < 0:
                        p0 = 0
                    elif p0 > n_r - 2:
                        p0 = n_r - 2
                    ap = min(max(bp_f - p0, 0.0), 1.0)
                    elig_b = True
                    acc_b = 0.0
                    for i in range(n_m):
                        if (code & (np.uint64(1) << np.uint64(i))) == np.uint64(0):
                            continue
                        if ((1.0 - ap) * vp_pa_mr[pa, i, p0] + ap * vp_pa_mr[pa, i, p0 + 1]) < 0.5:
                            elig_b = False
                            break
                        pv = (1.0 - ap) * p_pa_mr[pa, i, p0] + ap * p_pa_mr[pa, i, p0 + 1]
                        acc_b += w_t[i] * pv
                    if elig_b:
                        sb = acc_b / denom
                        if sb > best:
                            best = sb
                if best > -1e29:
                    out_bp[pa, ri, vi] = np.float32(best)

    return out_op, out_bp, out_nv


def compute_base_positive_and_verifiers_at_t(
    p_pos: np.ndarray,
    p_neg: np.ndarray,
    p_abs: np.ndarray,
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
    verifiers: Tuple[str, ...] = ALL_VERIFIERS,
    compute_matched_pos: bool = True,
    tau_hours: float = 3.0,
) -> dict:
    """Compute base full-support positive volume G0 plus requested D40-H verifiers (strict c=1.0) once per frame."""
    vol_p = compute_d1f_volumes_at_t(
        p_pos, p_val, r_bins_px, ts_unix_utc, t_idx, win_indices, v_grid_kms, rsun_px, tau_hours,
    )
    g0 = project_volume_mode(vol_p, p_val[t_idx].T, v_grid_kms, is_first, True)
    g0["outward_volume"] = vol_p["s_out_neff"]
    g0["static_volume"] = vol_p["s_stat_neff"]
    g0["n_valid_volume"] = vol_p["n_valid"]
    shared_c: dict = {}
    ver_vols: dict = {}
    matched_pos: dict = {}

    for vname in verifiers:
        fam, op, sn = VERIFIER_SPECS[vname]
        # Section 11: joint competition uses full Static (is_first=False, c=1.0), never half-Static boost
        hm = compute_d40h_mode_at_t(
            p_pos, p_neg, p_val, c_fld, c_val, r_bins_px, ts_unix_utc, chain_ok, prev_idx,
            t_idx, win_indices, v_grid_kms, rsun_px, False, fam, op, sn,
            fallback=False, tau_hours=tau_hours, keep_volumes=True, _shared_cache=shared_c,
        )
        ver_vols[vname] = hm
        if compute_matched_pos and fam not in matched_pos:
            # _shared_cache holds base_geom & pa_mr_arrays populated by compute_d40h_mode_at_t
            _, _, _, _, _, _, r_p, r_n, in_fov_p, in_fov_n, i0_p, a_p, i0_n, a_n = shared_c["base_geom"]
            w_t = shared_c["base_geom"][0]
            p_pa_mr, vp_pa_mr, _, _, vc_pa_mr = shared_c["pa_mr_arrays"]
            va_pa_mr = vp_pa_mr if fam == "PN" else vc_pa_mr
            op_m, bp_m, nv_m = _compute_matched_positive_numba(
                p_pa_mr, vp_pa_mr, va_pa_mr,
                np.ascontiguousarray(w_t),
                np.ascontiguousarray(r_bins_px, dtype=np.float64),
                np.ascontiguousarray(r_p),
                np.ascontiguousarray(in_fov_p), np.ascontiguousarray(i0_p), np.ascontiguousarray(a_p),
                np.ascontiguousarray(in_fov_n), np.ascontiguousarray(i0_n), np.ascontiguousarray(a_n),
            )
            matched_pos[fam] = dict(outward_matched=op_m, static_matched=bp_m, n_valid_matched=nv_m)

    return dict(g0=g0, verifiers=ver_vols, matched_pos=matched_pos, is_first=bool(is_first))


def derive_role_separated_modes(
    base_bundle: dict,
    p_val_cur: np.ndarray,
    v_grid_kms: np.ndarray,
    verifier_name: str,
    keep_diagnostics: bool = False,
) -> dict:
    """Derive I0, I1..I4 (+ I1_strict, I3_strict, I3_matched, I4_matched, 4-quadrant, amplification) from cached volumes."""
    g0 = base_bundle["g0"]
    hm = base_bundle["verifiers"][verifier_name]
    is_first = bool(base_bundle["is_first"])
    fam = VERIFIER_SPECS[verifier_name][0]
    cur_valid = p_val_cur.T  # (n_pa, n_r)

    o_p = g0["outward_volume"].astype(np.float64)
    b_p = g0["static_volume"].astype(np.float64)
    s_p = g0["score_volume"].astype(np.float64)
    ok_p = g0["ok_volume"] & cur_valid[..., None]

    o_j = hm["outward_volume"].astype(np.float64)
    b_j = hm["static_volume"].astype(np.float64)
    s_j = hm["score_volume"].astype(np.float64)
    ok_j = hm["ok_volume"] & cur_valid[..., None]  # strictly matched joint support

    support_p = ok_p.any(axis=2)
    support_j = ok_j.any(axis=2)

    # Positive-only clipped evidence E_P(v) = max(0, S_P(v))
    e_p_vol = np.where(ok_p, np.maximum(s_p, 0.0), 0.0)
    e_j_vol = np.where(ok_j, np.maximum(s_j, 0.0), 0.0)

    # Dimensionless joint relative verification fraction q_J(v) with strict 0-denominator guard
    with np.errstate(divide="ignore", invalid="ignore"):
        q_j_raw = np.where(ok_j & (o_j > 0.0), np.maximum(0.0, s_j) / o_j, 0.0)
    # Full Static verification must satisfy 0 <= q_J <= 1
    q_j_vol = np.where(ok_j, q_j_raw, 0.0)

    # I0: exact G0 parity (use s_p argmax so even all-<=0 vel_idx matches G0 bit-exact!)
    j_i0 = np.argmax(np.where(ok_p, s_p, -1e9), axis=2)
    s_p_star = np.where(support_p, np.take_along_axis(s_p, j_i0[..., None], axis=2)[..., 0], np.nan)
    e_i0 = np.where(support_p, np.maximum(s_p_star, 0.0), np.nan).astype(np.float32)

    def _finalize_from_vol(score_vol: np.ndarray, valid_mask_2d: np.ndarray, fallback_s: Optional[np.ndarray] = None) -> dict:
        has_pos = np.any(ok_p & (score_vol > 0.0), axis=2)
        if fallback_s is not None:
            j_win = np.where(has_pos, np.argmax(np.where(ok_p, score_vol, -1e9), axis=2), np.argmax(np.where(ok_p, fallback_s, -1e9), axis=2))
        else:
            j_win = np.argmax(np.where(ok_p, score_vol, -1e9), axis=2)
        ev_2d = np.where(valid_mask_2d, np.take_along_axis(score_vol, j_win[..., None], axis=2)[..., 0], np.nan).astype(np.float32)
        return dict(
            valid=valid_mask_2d,
            evidence=ev_2d,
            vel_idx=np.where(valid_mask_2d, j_win, 0).astype(np.int16),
            velocity=np.where(valid_mask_2d, v_grid_kms[j_win], np.nan).astype(np.float32),
        )

    i0_out = dict(
        valid=g0["valid"].copy(),
        evidence=g0["evidence"].copy(),
        signed=g0["signed"].copy(),
        vel_idx=g0["vel_idx"].copy(),
        velocity=g0["velocity"].copy(),
    )

    # I1: velocity verification only
    has_pos_j_2d = np.any(ok_j & (s_j > 0.0), axis=2)
    j_joint_win = np.argmax(np.where(ok_j, s_j, -1e9), axis=2)
    s_p_at_vj = np.take_along_axis(s_p, j_joint_win[..., None], axis=2)[..., 0]
    ok_p_at_vj = np.take_along_axis(ok_p, j_joint_win[..., None], axis=2)[..., 0]
    e_p_at_vj = np.where(has_pos_j_2d & ok_p_at_vj, np.maximum(0.0, s_p_at_vj), 0.0)
    ev_i1 = np.where(support_p, np.where(has_pos_j_2d, e_p_at_vj, np.nan_to_num(i0_out["evidence"], nan=0.0)), np.nan).astype(np.float32)
    j_i1 = np.where(has_pos_j_2d, j_joint_win, i0_out["vel_idx"]).astype(np.int16)
    i1_out = dict(
        valid=support_p,
        evidence=ev_i1,
        vel_idx=j_i1,
        velocity=np.where(support_p, v_grid_kms[j_i1], np.nan).astype(np.float32),
        evidence_strict=np.where(support_p, np.where(has_pos_j_2d, e_p_at_vj, 0.0), np.nan).astype(np.float32),
    )

    # I2: independent evidence union max(E_P(v), E_J(v))
    e_i2_vol = np.where(ok_p, np.maximum(e_p_vol, np.where(ok_j, e_j_vol, 0.0)), 0.0)
    i2_out = _finalize_from_vol(e_i2_vol, support_p, s_p)

    # I3: O_P(v) * q_J(v)
    e_i3_vol = np.where(ok_j, o_p * q_j_vol, 0.0)
    i3_out = _finalize_from_vol(e_i3_vol, support_p, s_p)
    i3_out["valid_strict_j"] = support_j
    i3_out["evidence_strict_j"] = np.where(support_j, np.nan_to_num(i3_out["evidence"], nan=0.0), np.nan).astype(np.float32)

    # I4: primary positive-preserving role separation max(E_P(v), O_P(v) * q_J(v))
    e_i4_vol = np.where(ok_p, np.maximum(e_p_vol, e_i3_vol), 0.0)
    i4_out = _finalize_from_vol(e_i4_vol, support_p, s_p)

    out = dict(I0=i0_out, I1=i1_out, I2=i2_out, I3=i3_out, I4=i4_out)

    if keep_diagnostics:
        # Four-quadrant cell classification: Q1(SP>0,SJ>0), Q2(SP<=0,SJ>0), Q3(SP<=0,SJ<=0), Q4(SP>0,SJ<=0), J_unavail
        has_pos_p_2d = np.any(ok_p & (s_p > 0.0), axis=2)
        s_j_star = np.where(support_j, np.take_along_axis(s_j, j_joint_win[..., None], axis=2)[..., 0], np.nan)
        quad = np.full(support_p.shape, -1, dtype=np.int8)  # -1 invalid_p, 0 J_unavail, 1 Q1, 2 Q2, 3 Q3, 4 Q4
        quad[support_p & (~support_j)] = 0
        both_av = support_p & support_j
        quad[both_av & has_pos_p_2d & has_pos_j_2d] = 1
        quad[both_av & (~has_pos_p_2d) & has_pos_j_2d] = 2
        quad[both_av & (~has_pos_p_2d) & (~has_pos_j_2d)] = 3
        quad[both_av & has_pos_p_2d & (~has_pos_j_2d)] = 4

        j4 = i4_out["vel_idx"]
        mp = base_bundle.get("matched_pos", {}).get(fam)
        nv_j_at_i4 = (
            np.take_along_axis(mp["n_valid_matched"], j4[..., None], axis=2)[..., 0]
            if mp is not None
            else hm["n_valid"]
        )
        diag = dict(
            quadrant=quad,
            o_p_at_i4=np.where(support_p, np.take_along_axis(o_p, j4[..., None], axis=2)[..., 0], np.nan).astype(np.float32),
            b_p_at_i4=np.where(support_p, np.take_along_axis(b_p, j4[..., None], axis=2)[..., 0], np.nan).astype(np.float32),
            s_p_at_i4=np.where(support_p, np.take_along_axis(s_p, j4[..., None], axis=2)[..., 0], np.nan).astype(np.float32),
            o_j_at_i4=np.where(support_p, np.take_along_axis(np.where(ok_j, o_j, np.nan), j4[..., None], axis=2)[..., 0], np.nan).astype(np.float32),
            b_j_at_i4=np.where(support_p, np.take_along_axis(np.where(ok_j, b_j, np.nan), j4[..., None], axis=2)[..., 0], np.nan).astype(np.float32),
            s_j_at_i4=np.where(support_p, np.take_along_axis(np.where(ok_j, s_j, np.nan), j4[..., None], axis=2)[..., 0], np.nan).astype(np.float32),
            q_j_at_i4=np.where(support_p, np.take_along_axis(np.where(ok_j, q_j_vol, np.nan), j4[..., None], axis=2)[..., 0], np.nan).astype(np.float32),
            q_j_at_i0=np.where(support_p, np.take_along_axis(np.where(ok_j, q_j_vol, np.nan), i0_out["vel_idx"][..., None], axis=2)[..., 0], np.nan).astype(np.float32),
            n_valid_j_at_i4=np.where(support_p, nv_j_at_i4, 0).astype(np.int16),
            s_j_max=s_j_star.astype(np.float32),
            v_j_max=np.where(support_j, v_grid_kms[j_joint_win], np.nan).astype(np.float32),
            joint_avail=support_j,
            restored_delta=np.where(support_p, np.maximum(0.0, i4_out["evidence"] - np.nan_to_num(i0_out["evidence"], nan=0.0)), np.nan).astype(np.float32),
        )
        # Include exact O_P * max(q_P, q_J) audit residual on ordinary c=1.0 frames
        with np.errstate(divide="ignore", invalid="ignore"):
            q_p_vol = np.where(ok_p & (o_p > 0.0), np.maximum(0.0, s_p) / o_p, 0.0)
        e_i4_identity = np.where(ok_p, o_p * np.maximum(q_p_vol, np.where(ok_j, q_j_vol, 0.0)), 0.0)
        i4_id_2d = _finalize_from_vol(e_i4_identity, support_p, s_p)
        diag["max_identity_diff"] = float(np.nanmax(np.abs(i4_id_2d["evidence"][support_p] - i4_out["evidence"][support_p]))) if (not is_first and support_p.any()) else 0.0

        # Include matched-support positive attribution if computed
        if mp is not None:
            op_m = mp["outward_matched"].astype(np.float64)
            bp_m = mp["static_matched"].astype(np.float64)
            coeff_p = 0.5 if is_first else 1.0
            sp_m = op_m - coeff_p * bp_m
            ok_m = ok_j & np.isfinite(sp_m)
            e_i3m_vol = np.where(ok_m, op_m * q_j_vol, 0.0)
            e_i4m_vol = np.where(ok_p, np.maximum(e_p_vol, np.where(ok_m, e_i3m_vol, 0.0)), 0.0)
            e_pm_vol = np.where(ok_m, np.maximum(0.0, sp_m), 0.0)
            i3m_out = _finalize_from_vol(e_i3m_vol, support_p, s_p)
            i4m_out = _finalize_from_vol(e_i4m_vol, support_p, s_p)
            pm_out = _finalize_from_vol(e_pm_vol, support_p, s_p)
            diag["I3_matched"] = i3m_out
            diag["I4_matched"] = i4m_out
            diag["P_matched"] = pm_out
            diag["o_p_matched_at_i4"] = np.where(support_p, np.take_along_axis(np.where(ok_m, op_m, np.nan), j4[..., None], axis=2)[..., 0], np.nan).astype(np.float32)
            diag["b_p_matched_at_i4"] = np.where(support_p, np.take_along_axis(np.where(ok_m, bp_m, np.nan), j4[..., None], axis=2)[..., 0], np.nan).astype(np.float32)
            diag["s_p_matched_at_i4"] = np.where(support_p, np.take_along_axis(np.where(ok_m, sp_m, np.nan), j4[..., None], axis=2)[..., 0], np.nan).astype(np.float32)
        out["diag"] = diag
    return out
