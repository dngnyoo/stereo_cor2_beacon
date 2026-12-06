"""Stage 1/2 real-data correspondence, G0-G7 polarity RET, velocity agreement, Pair 038, and J0-J2 audits."""
from __future__ import annotations

import argparse
import os
import pickle
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d40b_audit import build_rois
from experiments.ret_tracking.d40b_pipeline import DAYS, RESULTS_DIR, load_inputs
from experiments.ret_tracking.d40g_polarity import (
    PRIMARY_MODES,
    RESIDUAL_EPS,
    compute_correspondence_sequence,
    compute_d40g_at_t,
    compute_joint_diagnostics_at_t,
    sample_utclag_correspondence_trajectory,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

OUT = RESULTS_DIR / "ret_d40g_polarity_correspondence"
D38_OUT = RESULTS_DIR / "ret_d38_maximum_relative_continuation" / "v01"
ALL_STAGE2_MODES = PRIMARY_MODES + ("J1_mean_fb", "J1_min_fb", "J2_mean_fb", "J_zerolag_D24F5")

_G_DATA: dict | None = None


def _init_w(data: dict) -> None:
    global _G_DATA
    _G_DATA = data


def _frame_worker(t_idx: int) -> dict:
    assert _G_DATA is not None
    p_pos, p_neg, p_abs = _G_DATA["polar"][0], _G_DATA["polar"][1], _G_DATA["polar"][2]
    p_val = _G_DATA["polar_valid"]
    c_fld, c_val = _G_DATA["c_fld"], _G_DATA["c_val"]
    rad, ts = _G_DATA["radius_px"], _G_DATA["ts"]
    rsun = float(_G_DATA["rsun"])
    first = _G_DATA["first"]
    accepted = _G_DATA["accepted"]
    chain_ok = _G_DATA["chain_ok"]
    prev_idx = _G_DATA["prev_idx"]

    win, _ = get_trailing_window_indices(ts, t_idx, 6.0)
    # Use accepted history (matching D40-E / D40-F exact G0==E0==F0 contract!)
    g_res = compute_d40g_at_t(
        p_pos, p_neg, p_abs, p_val, c_fld, c_val, rad, ts, t_idx, win,
        VELOCITY, rsun, bool(first[t_idx]), keep_volumes=True,
    )
    pi = int(prev_idx[t_idx])
    dt_step = float(ts[t_idx] - ts[pi]) if pi >= 0 else np.nan
    j_res = compute_joint_diagnostics_at_t(g_res, rad, VELOCITY, rsun, dt_step, bool(chain_ok[t_idx]))

    # Velocity-distribution & lag-aligned G0 vs G1 agreement metrics at t_idx
    ok_p = g_res["G0"]["ok_volume"]
    ok_n = g_res["G1"]["ok_volume"]
    ep_2d = np.where(g_res["G0"]["valid"], g_res["G0"]["evidence"], 0.0)
    en_2d = np.where(g_res["G1"]["valid"], g_res["G1"]["evidence"], 0.0)
    pos_p = g_res["G0"]["valid"] & (ep_2d > RESIDUAL_EPS)
    pos_n = g_res["G1"]["valid"] & (en_2d > RESIDUAL_EPS)

    v_p = float(np.average(g_res["G0"]["velocity"][pos_p], weights=ep_2d[pos_p])) if pos_p.any() else np.nan
    v_n = float(np.average(g_res["G1"]["velocity"][pos_n], weights=en_2d[pos_n])) if pos_n.any() else np.nan

    # Lag-aligned correlation over active G0 hypotheses: G0 score(v) vs lag G1 score(v) across 100 channels
    sn_lag = j_res["lag_volumes"]["sn_lag"]
    av_lag = j_res["lag_volumes"]["avail_n_lag"]
    sp_vol = g_res["G0"]["score_volume"]
    sn_vol = g_res["G1"]["score_volume"]
    # Zero-lag correlation at active cells
    zl_mask = pos_p[:, :, None] & ok_p & ok_n
    lag_mask = pos_p[:, :, None] & ok_p & av_lag
    zl_corr = float(np.corrcoef(np.maximum(sp_vol[zl_mask], 0.0), np.maximum(sn_vol[zl_mask], 0.0))[0, 1]) if zl_mask.sum() > 10 and np.std(np.maximum(sp_vol[zl_mask], 0.0)) > 0 and np.std(np.maximum(sn_vol[zl_mask], 0.0)) > 0 else np.nan
    lag_corr = float(np.corrcoef(np.maximum(sp_vol[lag_mask], 0.0), np.maximum(sn_lag[lag_mask], 0.0))[0, 1]) if lag_mask.sum() > 10 and np.std(np.maximum(sp_vol[lag_mask], 0.0)) > 0 and np.std(np.maximum(sn_lag[lag_mask], 0.0)) > 0 else np.nan

    # Radial centroids
    r2d = rad[None, :]
    r_p_cent = float(np.average(np.broadcast_to(r2d, ep_2d.shape)[pos_p], weights=ep_2d[pos_p])) if pos_p.any() else np.nan
    r_n_cent = float(np.average(np.broadcast_to(r2d, en_2d.shape)[pos_n], weights=en_2d[pos_n])) if pos_n.any() else np.nan

    # Compact per-mode outputs for evidence.npz saving (keep 2D maps only, drop 3D volumes!)
    compact_modes = {}
    for m in PRIMARY_MODES:
        gm = g_res[m]
        compact_modes[m] = dict(
            valid=gm["valid"] & bool(accepted[t_idx]),
            raw_valid=gm["valid"],
            evidence=gm["evidence"],
            signed=gm["signed"],
            outward=gm["outward"],
            static=gm["static"],
            n_valid=gm["n_valid"],
            n_eff=gm["n_eff"],
            rho_opt=gm["rho_opt"],
            vel_idx=gm["vel_idx"],
            velocity=gm["velocity"],
        )

    j1 = j_res["J1"]
    j2 = j_res["J2"]
    jz = j_res["J_zerolag_D24F5"]
    j1_min_fb = np.where(j1["valid_joint"], j1["score_min"], np.where(j1["unavail_aux_mask"], g_res["G0"]["evidence"], np.nan)).astype(np.float32)

    compact_joint = dict(
        J1_mean_fb=dict(valid=j1["valid_p"] & bool(accepted[t_idx]), evidence=j1["score_mean_with_unavail_fallback"], velocity=j1["vel_mean_with_unavail_fallback"], unavail_frac=float(j1["unavail_aux_mask"].mean())),
        J1_min_fb=dict(valid=j1["valid_p"] & bool(accepted[t_idx]), evidence=j1_min_fb, velocity=j1["vel_mean_with_unavail_fallback"]),
        J2_mean_fb=dict(valid=j2["valid_p"] & bool(accepted[t_idx]), evidence=j2["score_mean_with_unavail_fallback"], velocity=j2["vel_mean_with_unavail_fallback"]),
        J_zerolag_D24F5=dict(valid=jz["valid_joint"] & bool(accepted[t_idx]), evidence=jz["score_mean"], velocity=jz["vel_mean"]),
        J1_sum_only=dict(valid=j1["valid_joint"] & bool(accepted[t_idx]), evidence=j1["score_sum"]),
        J1_mean_only=dict(valid=j1["valid_joint"] & bool(accepted[t_idx]), evidence=j1["score_mean"]),
        J1_min_only=dict(valid=j1["valid_joint"] & bool(accepted[t_idx]), evidence=j1["score_min"]),
        J1_gmean_only=dict(valid=j1["valid_joint"] & bool(accepted[t_idx]), evidence=j1["score_gmean"]),
        J2_mean_only=dict(valid=j2["valid_joint"] & bool(accepted[t_idx]), evidence=j2["score_mean"]),
        unavail_neg_cells=int(j1["unavail_aux_mask"].sum()),
        both_avail_cells=int(j1["valid_joint"].sum()),
        contradictory_neg_zero_cells=int((j1["valid_joint"] & (j1["score_min"] <= RESIDUAL_EPS) & (g_res["G0"]["evidence"] > RESIDUAL_EPS)).sum()),
        agreeing_cells=int((j1["valid_joint"] & (j1["score_min"] > RESIDUAL_EPS)).sum()),
    )

    vel_summary = dict(
        frame=t_idx, pair=int(_G_DATA["pair"][t_idx]),
        v_g0_weighted=v_p, v_g1_weighted=v_n,
        v_diff=v_p - v_n if np.isfinite(v_p) and np.isfinite(v_n) else np.nan,
        r_g0_centroid=r_p_cent, r_g1_centroid=r_n_cent,
        r_shift_p_minus_n=r_p_cent - r_n_cent if np.isfinite(r_p_cent) and np.isfinite(r_n_cent) else np.nan,
        zero_lag_vcurve_corr=zl_corr, lag_aligned_vcurve_corr=lag_corr,
    )

    return dict(t_idx=t_idx, modes=compact_modes, joint=compact_joint, vel=vel_summary, peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run_temporal_correspondence_audit(root: Path) -> None:
    """Section 9: Full 339-frame DN/s vs ST0 correspondence IoU + mismatched time controls."""
    rows = []
    for day in DAYS:
        inp = load_inputs(day)
        rc = pd.read_csv(root / "rd_chain_audit.csv")
        rc_d = rc[rc["date"].astype(str) == day].reset_index(drop=True)
        with np.load(D38_OUT / day / "bridge/signed_bridge.npz") as f:
            signed_dn = f["signed"]  # (n_t, 360, 101)
            dn_val = np.isfinite(signed_dn)
        # Transpose (n_t, 360, 101) -> (n_t, 101, 360) for compute_correspondence_sequence consistency
        dn_p = np.swapaxes(np.where(dn_val, np.maximum(signed_dn, 0.0), 0.0), 1, 2).astype(np.float32)
        dn_n = np.swapaxes(np.where(dn_val, np.maximum(-signed_dn, 0.0), 0.0), 1, 2).astype(np.float32)
        dn_v = np.swapaxes(dn_val, 1, 2)

        p_pos, p_neg, p_val = inp["polar"][0], inp["polar"][1], inp["polar_valid"]
        chain_ok = rc_d["correspondence_available"].to_numpy(bool)

        c_st0, cv_st0, i_st0, u_st0, iou_st0 = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)
        c_dn, cv_dn, i_dn, u_dn, iou_dn = compute_correspondence_sequence(dn_p, dn_n, dn_v, chain_ok)

        rad = inp["radius_px"]
        pa = inp["pa"]
        # Radial bands & mismatched lag-2/reversed time controls
        for i in range(len(rc_d)):
            rrow = rc_d.iloc[i]
            ok = bool(chain_ok[i])
            if ok:
                pp_prev = p_pos[i - 1][cv_st0[i]].sum(dtype=np.float64)
                nn_cur = p_neg[i][cv_st0[i]].sum(dtype=np.float64)
                # Time-mismatched controls (lag=2, lag=3, reversed opposite end of day)
                def null_iou(prev_idx: int) -> float:
                    if not (0 <= prev_idx < len(rc_d)):
                        return np.nan
                    cm = p_val[prev_idx] & p_val[i]
                    if not cm.any():
                        return np.nan
                    mn = np.minimum(p_pos[prev_idx][cm], p_neg[i][cm]).sum(dtype=np.float64)
                    mx = np.maximum(p_pos[prev_idx][cm], p_neg[i][cm]).sum(dtype=np.float64)
                    return float(mn / mx) if mx > 0 else np.nan
                iou_lag2 = null_iou(i - 2)
                iou_lag3 = null_iou(i - 3)
                iou_rev = null_iou(len(rc_d) - 1 - i)
                c_map = np.where(cv_st0[i], c_st0[i], 0.0)  # (101, 360)
                c_tot = float(c_map.sum())
                c_r_cent = float((c_map.sum(axis=1) @ rad) / c_tot) if c_tot > 0 else np.nan
                inner_c = float(c_map[rad < 50.0].sum())
                mid_c = float(c_map[(rad >= 50.0) & (rad <= 85.0)].sum())
                outer_c = float(c_map[rad > 85.0].sum())
            else:
                pp_prev = nn_cur = iou_lag2 = iou_lag3 = iou_rev = c_r_cent = inner_c = mid_c = outer_c = np.nan

            rows.append(
                dict(
                    date=day, frame=i, pair=int(rrow["pair"]), target=bool(rrow["target"]),
                    status=str(rrow["status"]), correspondence_available=ok,
                    dt_step_sec=float(rrow["actual_utc_gap_sec"]) if pd.notna(rrow["actual_utc_gap_sec"]) else np.nan,
                    prev_pos_st0=pp_prev, cur_neg_st0=nn_cur,
                    inter_st0=float(i_st0[i]) if ok else np.nan, union_st0=float(u_st0[i]) if ok else np.nan,
                    iou_st0=float(iou_st0[i]) if ok else np.nan,
                    frac_prev_pos_st0=float(i_st0[i] / pp_prev) if ok and pp_prev > 0 else np.nan,
                    frac_cur_neg_st0=float(i_st0[i] / nn_cur) if ok and nn_cur > 0 else np.nan,
                    inter_dn=float(i_dn[i]) if ok else np.nan, union_dn=float(u_dn[i]) if ok else np.nan,
                    iou_dn=float(iou_dn[i]) if ok else np.nan,
                    c_r_centroid_px=c_r_cent, c_inner_mass=inner_c, c_mid_mass=mid_c, c_outer_mass=outer_c,
                    null_lag2_iou_st0=iou_lag2, null_lag3_iou_st0=iou_lag3, null_reversed_iou_st0=iou_rev,
                )
            )
    pd.DataFrame(rows).to_csv(root / "temporal_correspondence_audit.csv", index=False)


def run_pair038_polarity_audit(root: Path) -> None:
    """Section 12 & Viz A-E arrays for 20101212 Pair 038 (PA=51, R=47.125, v=300) and Pairs 033-049."""
    day = "20101212"
    inp = load_inputs(day)
    rc = pd.read_csv(root / "rd_chain_audit.csv")
    rc_d = rc[rc["date"].astype(str) == day].reset_index(drop=True)
    chain_ok = rc_d["correspondence_available"].to_numpy(bool)
    prev_idx = np.array([int(r["prev_pair"]) if pd.notna(r["prev_pair"]) else -1 for _, r in rc_d.iterrows()], dtype=np.int32)
    # Map prev_pair -> frame index cleanly
    pair_to_idx = {int(p): idx for idx, p in enumerate(inp["pair"])}
    chain_prev_idx = np.array([pair_to_idx.get(int(pp), -1) if ok else -1 for pp, ok in zip(rc_d["prev_pair"], chain_ok)], dtype=np.int32)

    p_pos, p_neg, p_abs, p_val = inp["polar"][0], inp["polar"][1], inp["polar"][2], inp["polar_valid"]
    rad, ts, pairs = inp["radius_px"], inp["ts"], inp["pair"]
    rsun = float(inp["rsun"])
    c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)

    i38 = pair_to_idx[38]
    r47 = int(np.argmin(np.abs(rad - 47.125)))
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)
    dt38 = float(ts[i38] - ts[i38 - 1])
    g38 = compute_d40g_at_t(p_pos, p_neg, p_abs, p_val, c_fld, c_val, rad, ts, i38, win38, VELOCITY, rsun, False, keep_volumes=True)
    j38 = compute_joint_diagnostics_at_t(g38, rad, VELOCITY, rsun, dt38, bool(chain_ok[i38]))

    # 1. Hypothesis curve across 100 velocities at PA=51, R=47.125 px (P at r=47.125, lag N & lag C at r - v*dt38)
    v_idx300 = int(np.argmin(np.abs(VELOCITY - 300.0)))
    sn_lag = j38["lag_volumes"]["sn_lag"]
    sc_lag = j38["lag_volumes"]["sc_lag"]
    sp_vol = g38["G0"]["score_volume"]
    sa_vol = g38["G2"]["score_volume"]
    sn_zero = g38["G1"]["score_volume"]
    out_p = compute_d40g_at_t(p_pos, p_neg, p_abs, p_val, c_fld, c_val, rad, ts, i38, win38, VELOCITY, rsun, False, keep_volumes=True)["G3"]["score_volume"]

    rows = []
    for vi, vk in enumerate(VELOCITY):
        rows.append(
            dict(
                audit_scope="pair038_pa51_r47_100vel",
                pair=38, pa=51.0, radius_px=float(rad[r47]), v_kms=float(vk),
                g0_p_signed=float(sp_vol[51, r47, vi]),
                g3_p_outward=float(out_p[51, r47, vi]),
                g1_n_zerolag_signed=float(sn_zero[51, r47, vi]),
                g1_n_lag_aligned_signed=float(sn_lag[51, r47, vi]),
                g2_abs_signed=float(sa_vol[51, r47, vi]),
                g6_corr_lag_aligned_signed=float(sc_lag[51, r47, vi]),
                j1_mean=float(0.5 * (max(sp_vol[51, r47, vi], 0.0) + max(sn_lag[51, r47, vi], 0.0))) if np.isfinite(sn_lag[51, r47, vi]) else np.nan,
                j1_min=float(min(max(sp_vol[51, r47, vi], 0.0), max(sn_lag[51, r47, vi], 0.0))) if np.isfinite(sn_lag[51, r47, vi]) else np.nan,
                j2_mean=float(0.5 * (max(sp_vol[51, r47, vi], 0.0) + max(sc_lag[51, r47, vi], 0.0))) if np.isfinite(sc_lag[51, r47, vi]) else np.nan,
                j_zerolag_d24f5=float(0.5 * (max(sp_vol[51, r47, vi], 0.0) + max(sn_zero[51, r47, vi], 0.0))),
            )
        )

    # Exact UTC lag-aligned samples along Pair 038 PA=51 R=47.125 v=300
    traj300 = sample_utclag_correspondence_trajectory(
        p_pos, p_neg, p_val, c_fld, c_val, chain_prev_idx, rad, ts, i38, win38, 51, r47, 300.0, rsun
    )
    for srow in traj300["samples"]:
        rows.append(
            dict(
                audit_scope="pair038_pa51_r47_v300_utclag_samples",
                pair=int(pairs[srow["frame"]]), pa=51.0, radius_px=float(srow["r_p_px"]), v_kms=300.0,
                g0_p_signed=float(srow["p_cur"]), g1_n_lag_aligned_signed=float(srow["n_cur_at_lag"]),
                g6_corr_lag_aligned_signed=float(srow["c_cur_at_lag"]),
                g3_p_outward=float(srow["p_prev_at_lag"]),  # store prev P at exact lag radius for direct comparison
                g1_n_zerolag_signed=float(srow["r_lag_utc_px"]),  # store exact lag radius
                g2_abs_signed=float(srow["weight"]),
            )
        )
    pd.DataFrame(rows).to_csv(root / "pair038_polarity_audit.csv", index=False)

    # Save Visualization arrays (time-radius profiles at PA 51 & PA 115 + Pair 038 100v curves)
    with np.load(D38_OUT / day / "bridge/signed_bridge.npz") as f:
        signed_dn = f["signed"]
    fig_dir = root / day / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        fig_dir / "pair038_polarity_viz_arrays.npz",
        rad=rad, velocity=VELOCITY, pairs=pairs, win38_idx=win38, win38_pairs=pairs[win38],
        pa51_signed_dn=np.swapaxes(signed_dn, 1, 2)[win38, :, 51].astype(np.float32),
        pa51_pos=p_pos[win38, :, 51], pa51_neg=p_neg[win38, :, 51],
        pa51_abs=p_abs[win38, :, 51], pa51_corr=np.where(c_val[win38, :, 51], c_fld[win38, :, 51], np.nan),
        pa115_signed_dn=np.swapaxes(signed_dn, 1, 2)[win38, :, 115].astype(np.float32),
        pa115_pos=p_pos[win38, :, 115], pa115_neg=p_neg[win38, :, 115],
        pa115_abs=p_abs[win38, :, 115], pa115_corr=np.where(c_val[win38, :, 115], c_fld[win38, :, 115], np.nan),
        vcurve_p=sp_vol[51, r47], vcurve_n_lag=sn_lag[51, r47], vcurve_n_zero=sn_zero[51, r47],
        vcurve_c_lag=sc_lag[51, r47], vcurve_a=sa_vol[51, r47],
    )


def process_all_dates_stage2(root: Path, workers: int) -> None:
    """Run G0..G7 + J0..J2 across all 339 frames (3 dates) & write evidence.npz + stage 2 audit CSVs."""
    ev_comp_rows, vel_rows, joint_rows = [], [], []
    rc = pd.read_csv(root / "rd_chain_audit.csv")

    for day in DAYS:
        t0 = perf_counter()
        inp = load_inputs(day)
        rc_d = rc[rc["date"].astype(str) == day].reset_index(drop=True)
        chain_ok = rc_d["correspondence_available"].to_numpy(bool)
        pair_to_idx = {int(p): idx for idx, p in enumerate(inp["pair"])}
        prev_idx = np.array([pair_to_idx.get(int(pp), -1) if ok else -1 for pp, ok in zip(rc_d["prev_pair"], chain_ok)], dtype=np.int32)
        c_fld, c_val, _, _, _ = compute_correspondence_sequence(inp["polar"][0], inp["polar"][1], inp["polar_valid"], chain_ok)

        data_bundle = dict(
            polar=inp["polar"], polar_valid=inp["polar_valid"],
            c_fld=c_fld, c_val=c_val,
            radius_px=inp["radius_px"], ts=inp["ts"], rsun=float(inp["rsun"]),
            first=inp["first"], accepted=inp["accepted"], pair=inp["pair"],
            chain_ok=chain_ok, prev_idx=prev_idx,
        )
        n_t = len(inp["ts"])
        outs = []
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_w, initargs=(data_bundle,)) as ex:
                for item in ex.map(_frame_worker, range(n_t)):
                    outs.append(item)
        else:
            _init_w(data_bundle)
            for ti in range(n_t):
                outs.append(_frame_worker(ti))

        pa, rad, pairs, accepted, target = inp["pa"], inp["radius_px"], inp["pair"], inp["accepted"], (inp["subset"] == "EVALUATION")
        rois = build_rois(pa, rad)
        ctrl_mask = (rois["west_streamer_control"] | rois["south_quiet_control"] | rois["northwest_control"]) if day == "20101212" else ((pa[:, None] >= 250.0) & (pa[:, None] <= 290.0) & (rad[None, :] >= 22.0))

        # Write compact evidence.npz per G0..G7 and Joint modes so Stage 3 & figures can reuse them directly!
        day_dir = root / day
        for m in PRIMARY_MODES:
            mdir = day_dir / m
            mdir.mkdir(parents=True, exist_ok=True)
            pub = np.stack([o["modes"][m]["valid"] for o in outs])
            ev = np.stack([o["modes"][m]["evidence"] for o in outs])
            sig = np.stack([o["modes"][m]["signed"] for o in outs])
            outw = np.stack([o["modes"][m]["outward"] for o in outs])
            stat = np.stack([o["modes"][m]["static"] for o in outs])
            nv = np.stack([o["modes"][m]["n_valid"] for o in outs])
            ne = np.stack([o["modes"][m]["n_eff"] for o in outs])
            vel = np.stack([o["modes"][m]["velocity"] for o in outs])
            vidx = np.stack([o["modes"][m]["vel_idx"] for o in outs])
            ev_c = np.where(pub, np.nan_to_num(ev, nan=0.0), 0.0)
            y_sum = np.where(pub.any(axis=2), ev_c.sum(axis=2, dtype=np.float64), 0.0)
            np.savez_compressed(
                mdir / "evidence.npz",
                evidence=ev, publication_valid=pub, valid=np.stack([o["modes"][m]["raw_valid"] for o in outs]),
                signed=sig, outward=outw, static=stat, n_valid=nv, n_eff=ne, velocity=vel, vel_idx=vidx, pa_time_sum=y_sum,
            )

            for scope, smask in (("all_valid", accepted), ("target_day", accepted & target)):
                idx = np.flatnonzero(smask)
                ev_s = ev_c[idx]
                pos_s = pub[idx] & (ev_s > RESIDUAL_EPS)
                row_e = dict(
                    date=day, mode=m, scope=scope, frames=int(len(idx)),
                    total_ret=float(ev_s.sum()), pos_cells=int(pos_s.sum()),
                    single_sample_ret=float(ev_s[pub[idx] & (nv[idx] == 1)].sum()),
                    stationary_ctrl_ret=float(ev_s[:, ctrl_mask].sum()),
                    mean_n_valid=float(nv[idx][pos_s].mean()) if pos_s.any() else np.nan,
                )
                if day == "20101212":
                    row_e["focused_box_ret"] = float(ev_s[:, rois["focused_box"]].sum())
                    row_e["upper_left_ret"] = float(ev_s[:, rois["upper_left"]].sum())
                    row_e["main_cme_ret"] = float(ev_s[:, rois["main_cme"]].sum())
                    p38_i = int(np.flatnonzero(pairs == 38)[0])
                    row_e["pair038_focused_box_ret"] = float(ev_c[p38_i][rois["focused_box"]].sum())
                    row_e["pair038_main_cme_ret"] = float(ev_c[p38_i][rois["main_cme"]].sum())
                ev_comp_rows.append(row_e)

        # Save Joint diagnostic evidence.npz (J1_mean_fb, J1_min_fb, J2_mean_fb, J_zerolag_D24F5)
        for jm in ("J1_mean_fb", "J1_min_fb", "J2_mean_fb", "J_zerolag_D24F5"):
            jdir = day_dir / jm
            jdir.mkdir(parents=True, exist_ok=True)
            pub = np.stack([o["joint"][jm]["valid"] for o in outs])
            ev = np.stack([o["joint"][jm]["evidence"] for o in outs])
            vel = np.stack([o["joint"][jm]["velocity"] for o in outs])
            ev_c = np.where(pub, np.nan_to_num(ev, nan=0.0), 0.0)
            y_sum = np.where(pub.any(axis=2), ev_c.sum(axis=2, dtype=np.float64), 0.0)
            np.savez_compressed(jdir / "evidence.npz", evidence=ev, publication_valid=pub, velocity=vel, pa_time_sum=y_sum)

        for vr in [o["vel"] for o in outs]:
            vr["date"] = day
            vr["target"] = bool(target[vr["frame"]])
            vr["accepted"] = bool(accepted[vr["frame"]])
            vr["correspondence_available"] = bool(chain_ok[vr["frame"]])
            vel_rows.append(vr)

        # Summarize joint support variants (J0, J1_sum, J1_mean, J1_min, J1_gmean, J1_mean_fb, J1_min_fb, J2_mean, J2_mean_fb, J_zerolag_D24F5)
        for scope, smask in (("all_valid", accepted), ("target_day", accepted & target)):
            idx = np.flatnonzero(smask)
            for jkey in ("J1_sum_only", "J1_mean_only", "J1_min_only", "J1_gmean_only", "J1_mean_fb", "J1_min_fb", "J2_mean_only", "J2_mean_fb", "J_zerolag_D24F5"):
                pub = np.stack([outs[i]["joint"][jkey]["valid"] for i in idx])
                ev = np.where(pub, np.nan_to_num(np.stack([outs[i]["joint"][jkey]["evidence"] for i in idx]), nan=0.0), 0.0)
                joint_rows.append(
                    dict(
                        date=day, scope=scope, variant=jkey, frames=int(len(idx)),
                        total_ret=float(ev.sum()),
                        pos_cells=int((pub & (ev > RESIDUAL_EPS)).sum()),
                        stationary_ctrl_ret=float(ev[:, ctrl_mask].sum()),
                        unavail_neg_cells_sum=int(sum(outs[i]["joint"]["unavail_neg_cells"] for i in idx)),
                        agreeing_cells_sum=int(sum(outs[i]["joint"]["agreeing_cells"] for i in idx)),
                        contradictory_neg_zero_sum=int(sum(outs[i]["joint"]["contradictory_neg_zero_cells"] for i in idx)),
                        focused_box_ret=float(ev[:, rois["focused_box"]].sum()) if day == "20101212" else np.nan,
                        main_cme_ret=float(ev[:, rois["main_cme"]].sum()) if day == "20101212" else np.nan,
                    )
                )

        print(f"[stage2 {day}] {n_t} frames completed in {perf_counter() - t0:.1f}s (rss_kb={max(o['peak_rss_kb'] for o in outs)})", flush=True)

    pd.DataFrame(ev_comp_rows).to_csv(root / "polarity_evidence_comparison.csv", index=False)
    pd.DataFrame(vel_rows).to_csv(root / "velocity_agreement_audit.csv", index=False)
    pd.DataFrame(joint_rows).to_csv(root / "joint_support_comparison.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    root = OUT / a.run_id
    run_temporal_correspondence_audit(root)
    print("[stage2] wrote temporal_correspondence_audit.csv", flush=True)
    run_pair038_polarity_audit(root)
    print("[stage2] wrote pair038_polarity_audit.csv & viz arrays", flush=True)
    process_all_dates_stage2(root, a.workers)


if __name__ == "__main__":
    main()
