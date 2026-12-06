"""Targeted Stage 1 & 2 synthetic physical experiments for RET-D40-G (all Section 13 & D40-E RD controls)."""
from __future__ import annotations

import argparse
import hashlib
import os
import pickle
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d22_online_evidence import polarities
from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d32_initial import fit_row
from experiments.ret_tracking.d40b_pipeline import RESULTS_DIR, _replay_tracker
from experiments.ret_tracking.d40b_synthetic import GRID, PA, RADIUS, RSUN, SX, SY, truth_metrics
from experiments.ret_tracking.d40c_synthetic import IMG_SIZE, _adiff, _base_grid
from experiments.ret_tracking.d40g_polarity import (
    PRIMARY_MODES,
    RESIDUAL_EPS,
    compute_correspondence_sequence,
    compute_d40g_at_t,
    compute_joint_diagnostics_at_t,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

OUT = RESULTS_DIR / "ret_d40g_polarity_correspondence"
D40E_MANIFEST = RESULTS_DIR / "ret_d40e_signal_participation_onset/v01/synthetic/synthetic_manifest_audit.csv"
_SYN_CACHE = Path("/home/aababc/stereo_cor2_ret/.d40g_tmp_cache/synthetic")

TRACK_EVAL_MODES = ("G0", "G1", "G2", "G6", "J1_mean_fb", "J1_min_fb", "J2_mean_fb")


def _sha_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()[:16]


def _preprocess_2d_all_polarities(rd_seq: np.ndarray, val_seq: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact symmetric D22 preprocessing yielding (3, n_t, n_r, n_pa) = [P, N, |z|], polar_valid, and polar raw RD."""
    n_t = len(rd_seq)
    pna = np.zeros((3, n_t, len(RADIUS), 360), dtype=np.float32)
    v_out = np.zeros((n_t, len(RADIUS), 360), dtype=bool)
    rd_pol = np.full((n_t, len(RADIUS), 360), np.nan, dtype=np.float32)
    coords = GRID.sampling_coords
    for t in range(n_t):
        img = rd_seq[t].astype(np.float32)
        val = val_seq[t].astype(bool)
        num = gaussian_filter(np.where(val, img, 0.0), 1.0, mode="constant", cval=0.0)
        den = gaussian_filter(val.astype(float), 1.0, mode="constant", cval=0.0)
        sm = np.full(img.shape, np.nan, dtype=np.float32)
        good = val & (den > 0.0)
        sm[good] = (num[good] / den[good]).astype(np.float32)
        fin = sm[good & np.isfinite(smoothed := sm)]
        z = np.zeros(img.shape, dtype=np.float32)
        if fin.size and float(fin.std()) > 0.0:
            z[good] = (smoothed[good] - float(fin.mean())) / float(fin.std())
        vals, mask = polarities(z, val, GRID)
        pna[:, t] = vals
        v_out[t] = mask
        # Canonical RD polar projection for DN/s correspondence comparison
        rmask = map_coordinates(val.astype(float), coords, order=1, mode="constant", cval=0.0) >= 1.0 - 1e-6
        rvals = map_coordinates(np.where(val, img, 0.0), coords, order=1, mode="constant", cval=0.0)
        rd_pol[t] = np.where(rmask, rvals, np.nan).astype(np.float32)
    return pna, v_out, rd_pol


def build_d40g_physical_scenario(name: str) -> dict:
    """Section 13 synthetic scenarios generated from physical intensity image sequences I_t -> RD_t = I_t - I_{t-1}."""
    n_t = 12
    rng, times, dt, r2d, pa2d, val_2d = _base_grid(n_t=n_t)
    if name in ("phys_14_unequal_cadence",):
        deltas = np.array([15, 45, 15, 45, 15, 45, 15, 45, 15, 45, 15], dtype=np.float64)
        times = np.r_[0.0, np.cumsum(deltas) * 60.0]
        dt = 900.0
    elif name == "d40e_rd_decay_skewed_cme":
        deltas_min = np.array([15, 45, 12, 55, 15, 40, 20, 50, 15, 35, 20], dtype=np.float64)
        times = np.r_[0.0, np.cumsum(deltas_min) * 60.0]

    # Note: for broken chain test, insert missing image gap
    t_all = np.r_[times[0] - dt, times]
    imgs = rng.normal(0.0, 0.005, (len(t_all), IMG_SIZE, IMG_SIZE))

    true_cme = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    stat_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    art_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    expected_k = np.zeros(n_t, dtype=int)
    events_truth = []
    chain_ok = np.ones(n_t, dtype=bool)
    chain_ok[0] = False
    accepted = np.ones(n_t, dtype=bool)
    first_flag = np.zeros(n_t, dtype=bool)
    first_flag[0] = True

    def blob2d(pa0, sig_pa, r0, sig_r, amp=1.0):
        return amp * np.exp(-0.5 * (_adiff(pa2d, pa0) / sig_pa) ** 2 - 0.5 * ((r2d - r0) / sig_r) ** 2)

    def add_cme(cpa, sig_pa, r0, v_kms, sig_r_fn, amp_fn, onset_idx=0, register_truth=True):
        vp = float(kms_to_px_per_sec(v_kms, RSUN))
        r_fn = lambda ts_v: r0 + vp * (ts_v - times[onset_idx])
        for ti, ts_val in enumerate(t_all):
            if ti < onset_idx:
                continue
            sr = float(sig_r_fn(ti))
            imgs[ti] += blob2d(cpa, sig_pa, r_fn(ts_val), sr, float(amp_fn(ti)))
        if register_truth:
            for t in range(onset_idx, n_t):
                rc_t = r_fn(times[t])
                sr_t = float(sig_r_fn(t + 1))
                if 22.0 <= rc_t <= 122.5:
                    true_cme[t] |= (_adiff(PA, cpa) <= 2.0 * sig_pa)[:, None] & (np.abs(RADIUS - rc_t) <= max(2.5 * sr_t, 6.0))[None, :]
                    expected_k[t] += 1
            events_truth.append(dict(id=len(events_truth) + 1, cpa=cpa, sigma=sig_pa, v_true=v_kms, r_fn=r_fn, onset=onset_idx))

    kind = "d40g_physical_rd"
    if name == "phys_01_narrow_translating":
        add_cme(50.0, 8.5, 28.0, 500.0, lambda _: 2.5, lambda _: 2.6)
    elif name == "phys_02_thick_translating":
        add_cme(50.0, 9.0, 28.0, 450.0, lambda _: 9.0, lambda _: 3.0)
    elif name == "phys_03_expanding_cme":
        add_cme(50.0, 9.0, 28.0, 480.0, lambda ti: 2.0 + 0.7 * ti, lambda _: 2.8)
    elif name == "phys_04_fading_cme":
        add_cme(50.0, 8.5, 28.0, 480.0, lambda _: 2.5, lambda ti: 4.5 * np.exp(-ti / 4.5))
    elif name == "phys_05_brightening_cme":
        add_cme(50.0, 8.5, 28.0, 480.0, lambda _: 2.5, lambda ti: 0.8 + 0.45 * ti)
    elif name == "phys_06_seq_ab_same_pa":
        add_cme(50.0, 8.5, 26.0, 400.0, lambda _: 2.5, lambda _: 1.4, onset_idx=0)
        add_cme(50.0, 8.5, 24.0, 400.0, lambda _: 2.5, lambda _: 4.2, onset_idx=2)
    elif name == "phys_07_seq_ab_partial_pa":
        add_cme(46.0, 8.5, 26.0, 360.0, lambda _: 2.5, lambda _: 1.6, onset_idx=0)
        add_cme(58.0, 8.5, 24.0, 720.0, lambda _: 2.5, lambda _: 3.5, onset_idx=2)
    elif name == "phys_08_stat_persistent":
        for ti in range(len(t_all)):
            imgs[ti] += blob2d(60.0, 6.0, 55.0, 3.0, 4.0 * ti)  # constant RD = +4.0 per frame
        stat_mask[:] |= (_adiff(PA, 60.0) <= 13.0)[:, None] & (np.abs(RADIUS - 55.0) <= 8.0)[None, :]
    elif name == "phys_09_stat_brightening":
        for ti in range(len(t_all)):
            imgs[ti] += blob2d(60.0, 6.0, 55.0, 3.0, np.sum(0.5 + 0.6 * np.arange(ti + 1)))
        stat_mask[:] |= (_adiff(PA, 60.0) <= 13.0)[:, None] & (np.abs(RADIUS - 55.0) <= 8.0)[None, :]
    elif name == "phys_10_stat_dimming":
        for ti in range(len(t_all)):
            imgs[ti] += blob2d(60.0, 6.0, 55.0, 3.0, -np.sum(0.4 + 0.5 * np.arange(ti + 1)))
        stat_mask[:] |= (_adiff(PA, 60.0) <= 13.0)[:, None] & (np.abs(RADIUS - 55.0) <= 8.0)[None, :]
    elif name == "phys_11_stat_oscillating":
        for ti in range(len(t_all)):
            imgs[ti] += blob2d(60.0, 6.0, 55.0, 3.0, 3.5 if ti % 2 == 1 else 0.0)
        stat_mask[:] |= (_adiff(PA, 60.0) <= 13.0)[:, None] & (np.abs(RADIUS - 55.0) <= 8.0)[None, :]
    elif name == "phys_12_art_1frame_bright":
        imgs[6] += blob2d(52.0, 5.0, 60.0, 2.5, 5.0)
        art_mask[5:7] |= (_adiff(PA, 52.0) <= 11.0)[:, None] & (np.abs(RADIUS - 60.0) <= 7.0)[None, :]
    elif name == "phys_13_art_1frame_dark":
        imgs[6] -= blob2d(52.0, 5.0, 60.0, 2.5, 5.0)
        art_mask[5:7] |= (_adiff(PA, 52.0) <= 11.0)[:, None] & (np.abs(RADIUS - 60.0) <= 7.0)[None, :]
    elif name == "phys_14_unequal_cadence":
        add_cme(50.0, 8.5, 28.0, 550.0, lambda _: 2.5, lambda _: 2.8)
    elif name == "phys_15_broken_rd_chain":
        add_cme(50.0, 8.5, 28.0, 480.0, lambda _: 2.5, lambda _: 2.8)
        accepted[5] = False
        chain_ok[5] = False
        chain_ok[6] = False
        first_flag[6] = True
    elif name == "phys_16_inward_moving":
        add_cme(50.0, 8.5, 105.0, -400.0, lambda _: 2.5, lambda _: 2.8, register_truth=False)
        stat_mask[:] |= (_adiff(PA, 50.0) <= 17.0)[:, None]  # non-outward feature must NOT produce outward CME births
    elif name == "phys_17_shared_noise_only":
        imgs = rng.normal(0.0, 0.25, (len(t_all), IMG_SIZE, IMG_SIZE))
        stat_mask[:] = True
    elif name == "d40e_rd_artifact_nv4_ns1":
        kind = "d40e_end_to_end"
        imgs[7] += blob2d(52.0, 5.0, 62.0, 2.5, amp=4.0)
        art_mask[6] |= (_adiff(PA, 52.0) <= 12.0)[:, None] & (np.abs(RADIUS - 62.0) <= 7.0)[None, :]
    elif name == "d40e_rd_glint_2frame_ns17":
        kind = "d40e_end_to_end"
        for ti in (6, 7):
            imgs[ti] += blob2d(60.0, 4.5, 54.0, 2.5, amp=3.4)
        art_mask[5:8] |= (_adiff(PA, 60.0) <= 11.0)[:, None] & (np.abs(RADIUS - 54.0) <= 7.0)[None, :]
    elif name == "d40e_rd_same_event_trailing_core_low_p":
        kind = "d40e_end_to_end"
        add_cme(50.0, 14.0, 26.0, 420.0, lambda _: 3.0, lambda _: 1.5, onset_idx=0)
        add_cme(46.0, 4.0, 23.0, 420.0, lambda _: 2.0, lambda _: 3.2, onset_idx=2)
    elif name == "d40e_rd_decay_skewed_cme":
        kind = "d40e_end_to_end"
        add_cme(48.0, 9.0, 28.0, 420.0, lambda _: 2.4, lambda ti: 3.2 if ti <= 5 else 1.2, onset_idx=0)
    elif name == "d40e_rd_intermittent_streamer_noise":
        kind = "d40e_end_to_end"
        for ti in (1, 3, 5, 7, 9, 11):
            imgs[ti] += blob2d(72.0, 5.0, 48.0, 3.0, amp=2.3)
        stat_mask[:] |= (_adiff(PA, 72.0) <= 12.0)[:, None] & (np.abs(RADIUS - 48.0) <= 8.0)[None, :]
    else:
        raise ValueError(name)

    rd_seq = np.diff(imgs, axis=0)
    pna, v_pol, rd_pol = _preprocess_2d_all_polarities(rd_seq, val_2d)
    return dict(
        name=name,
        kind=kind,
        times=times,
        polar=pna,  # (3, n_t, n_r, n_pa)
        polar_valid=v_pol,
        rd_polar=rd_pol,
        accepted=accepted,
        first_mask=first_flag,
        chain_ok=chain_ok,
        true_cme=true_cme,
        stationary=stat_mask,
        artifact=art_mask,
        events=events_truth,
        expected_k=expected_k,
    )


def _run_scenario(name: str) -> dict:
    cfile = _SYN_CACHE / f"{name}.pkl"
    if cfile.is_file():
        with cfile.open("rb") as f:
            return pickle.load(f)

    sc = build_d40g_physical_scenario(name)
    times = sc["times"]
    pna = sc["polar"]
    p_pos, p_neg, p_abs = pna[0], pna[1], pna[2]
    p_val = sc["polar_valid"]
    chain_ok = sc["chain_ok"]
    accepted = sc["accepted"]
    first_mask = sc["first_mask"]
    n_t = len(times)
    utc_ns = (times * 1e9).astype(np.int64) + 1_600_000_000_000_000_000

    c_fld, c_val, inter_st0, union_st0, iou_st0 = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)
    rd_p = np.where(np.isfinite(sc["rd_polar"]), np.maximum(sc["rd_polar"], 0.0), 0.0).astype(np.float32)
    rd_n = np.where(np.isfinite(sc["rd_polar"]), np.maximum(-sc["rd_polar"], 0.0), 0.0).astype(np.float32)
    rd_v = np.isfinite(sc["rd_polar"]) & p_val
    _, _, inter_dn, union_dn, iou_dn = compute_correspondence_sequence(rd_p, rd_n, rd_v, chain_ok)

    # Storage for all G0..G7 and Joint diagnostic 2D maps
    all_eval_modes = list(PRIMARY_MODES) + ["J1_sum", "J1_mean", "J1_mean_fb", "J1_min_fb", "J1_gmean", "J2_mean", "J2_mean_fb", "J_zerolag_D24F5"]
    mode_frames = {m: [] for m in all_eval_modes}
    corr_rows, vel_agree_rows = [], []

    for i in range(n_t):
        win, _ = get_trailing_window_indices(times, i, 6.0)
        win_acc = win[accepted[win]]
        dt_step = float(times[i] - times[i - 1]) if i > 0 else np.nan
        g_res = compute_d40g_at_t(
            p_pos, p_neg, p_abs, p_val, c_fld, c_val, RADIUS, times, i, win_acc,
            VELOCITY, RSUN, bool(first_mask[i]), keep_volumes=True,
        )
        j_res = compute_joint_diagnostics_at_t(g_res, RADIUS, VELOCITY, RSUN, dt_step, bool(chain_ok[i]))

        for m in PRIMARY_MODES:
            mode_frames[m].append(
                dict(valid=g_res[m]["valid"] & accepted[i], evidence=g_res[m]["evidence"], velocity=g_res[m]["velocity"])
            )
        mode_frames["J1_sum"].append(dict(valid=j_res["J1"]["valid_joint"] & accepted[i], evidence=j_res["J1"]["score_sum"], velocity=j_res["J1"]["vel_sum"]))
        mode_frames["J1_mean"].append(dict(valid=j_res["J1"]["valid_joint"] & accepted[i], evidence=j_res["J1"]["score_mean"], velocity=j_res["J1"]["vel_mean"]))
        mode_frames["J1_mean_fb"].append(dict(valid=j_res["J1"]["valid_p"] & accepted[i], evidence=j_res["J1"]["score_mean_with_unavail_fallback"], velocity=j_res["J1"]["vel_mean_with_unavail_fallback"]))
        j1_min_fb = np.where(j_res["J1"]["valid_joint"], j_res["J1"]["score_min"], np.where(j_res["J1"]["unavail_aux_mask"], g_res["G0"]["evidence"], np.nan)).astype(np.float32)
        mode_frames["J1_min_fb"].append(dict(valid=j_res["J1"]["valid_p"] & accepted[i], evidence=j1_min_fb, velocity=j_res["J1"]["vel_mean_with_unavail_fallback"]))
        mode_frames["J2_mean"].append(dict(valid=j_res["J2"]["valid_joint"] & accepted[i], evidence=j_res["J2"]["score_mean"], velocity=j_res["J2"]["vel_mean"]))
        mode_frames["J2_mean_fb"].append(dict(valid=j_res["J2"]["valid_p"] & accepted[i], evidence=j_res["J2"]["score_mean_with_unavail_fallback"], velocity=j_res["J2"]["vel_mean_with_unavail_fallback"]))
        mode_frames["J1_gmean"].append(dict(valid=j_res["J1"]["valid_joint"] & accepted[i], evidence=j_res["J1"]["score_gmean"], velocity=j_res["J1"]["vel_gmean"]))
        mode_frames["J_zerolag_D24F5"].append(dict(valid=j_res["J_zerolag_D24F5"]["valid_joint"] & accepted[i], evidence=j_res["J_zerolag_D24F5"]["score_mean"], velocity=j_res["J_zerolag_D24F5"]["vel_mean"]))

        corr_rows.append(
            dict(
                name=name, kind=sc["kind"], frame=i, dt_step_sec=dt_step, chain_available=bool(chain_ok[i]),
                inter_st0=inter_st0[i], union_st0=union_st0[i], iou_st0=iou_st0[i],
                inter_dn=inter_dn[i], union_dn=union_dn[i], iou_dn=iou_dn[i],
                prev_pos_st0=float(p_pos[i - 1][p_val[i - 1]].sum()) if i > 0 else np.nan,
                cur_neg_st0=float(p_neg[i][p_val[i]].sum()),
            )
        )

        # G0 vs G1 velocity agreement on frame i
        pos_g0 = g_res["G0"]["valid"] & (g_res["G0"]["evidence"] > RESIDUAL_EPS) & accepted[i]
        pos_g1 = g_res["G1"]["valid"] & (g_res["G1"]["evidence"] > RESIDUAL_EPS) & accepted[i]
        v_g0 = float(np.average(g_res["G0"]["velocity"][pos_g0], weights=g_res["G0"]["evidence"][pos_g0])) if pos_g0.any() else np.nan
        v_g1 = float(np.average(g_res["G1"]["velocity"][pos_g1], weights=g_res["G1"]["evidence"][pos_g1])) if pos_g1.any() else np.nan
        vel_agree_rows.append(dict(name=name, kind=sc["kind"], frame=i, v_g0_weighted=v_g0, v_g1_weighted=v_g1, v_diff=v_g0 - v_g1 if np.isfinite(v_g0) and np.isfinite(v_g1) else np.nan))

    # Summarize evidence metrics across ALL eval modes, plus tracking for TRACK_EVAL_MODES
    obs_rows, trk_rows = [], []
    tc_arr, st_arr, ar_arr = sc["true_cme"], sc["stationary"], sc["artifact"]

    for m in all_eval_modes:
        ev_frames = mode_frames[m]
        do_trk = m in TRACK_EVAL_MODES
        frames_list = []
        avail = np.zeros(n_t, dtype=bool)
        fit_cache = []
        for i in range(n_t):
            pub = ev_frames[i]["valid"]
            ev = np.where(pub, np.nan_to_num(ev_frames[i]["evidence"], nan=0.0), 0.0)
            vel = ev_frames[i]["velocity"]
            ev_tot = float(ev.sum())
            tc = tc_arr[i]
            tr = float(ev[tc].sum())
            smear = float(ev[~tc & ~st_arr[i] & ~ar_arr[i]].sum())

            # Velocity & PA error relative to primary CME truth (if events exist)
            v_err = pa_err = np.nan
            if len(sc["events"]) and ev[tc].sum() > 0:
                w_tc = np.where(tc, ev, 0.0)
                e0 = sc["events"][0]
                if i >= e0["onset"]:
                    pa_mean = float(np.average(np.broadcast_to(PA[:, None], tc.shape)[tc], weights=w_tc[tc]))
                    pa_err = float(abs((pa_mean - e0["cpa"] + 180.0) % 360.0 - 180.0))
                    vv = vel[tc]
                    ww = w_tc[tc]
                    okv = np.isfinite(vv) & (ww > 0)
                    if okv.any():
                        v_est = float(np.average(vv[okv], weights=ww[okv]))
                        v_err = float(abs(v_est - abs(e0["v_true"])))

            obs_rows.append(
                dict(
                    name=name, kind=sc["kind"], mode=m, frame=i,
                    total_ret=ev_tot, true_cme_ret=tr,
                    concentration_in_truth=float(tr / ev_tot) if ev_tot > 0 else np.nan,
                    outside_truth_evidence=float(ev[~tc].sum()),
                    radial_smear=smear,
                    stationary_leakage=float(ev[st_arr[i]].sum()),
                    artifact_leakage=float(ev[ar_arr[i]].sum()),
                    velocity_err_kms=v_err, pa_err_deg=pa_err,
                )
            )

            if do_trk:
                y = np.where(pub.any(axis=1), ev.sum(axis=1), 0.0)
                fit = fit_row(y, PA, cut=100)
                pk = np.asarray(fit["parameters"], float).reshape(-1, 3)[np.asarray(fit["keep"], bool)]
                w, _, _ = partition(pk, float(fit["background"]), y, PA)
                qf = w[:, :, None] * ev
                frames_list.append(Frame(i, int(utc_ns[i]), pk, qf, pub))
                avail[i] = bool(accepted[i] and pub.any())
                fit_cache.append((pk, qf))

        if do_trk:
            decisions, _ = _replay_tracker(frames_list, avail, PA, RADIUS, RSUN)
            tpairs = []
            for i in range(n_t):
                pk, qf = fit_cache[i]
                ids = np.asarray(decisions[i]["ids"], dtype=int)
                tids = []
                for slot in range(len(pk)):
                    qs = qf[slot]
                    qt = float(qs.sum())
                    mid = 0
                    if qt > 0 and len(sc["events"]):
                        best_f = 0.0
                        for e in sc["events"]:
                            if i < e["onset"]:
                                continue
                            rc = e["r_fn"](times[i])
                            if not (22.0 <= rc <= 122.5):
                                continue
                            em = (_adiff(PA, e["cpa"]) <= 2.0 * e["sigma"])[:, None] & (np.abs(RADIUS - rc) <= 8.0)[None, :]
                            fr = float(qs[em].sum() / qt)
                            if fr > 0.30 and fr > best_f:
                                best_f, mid = fr, e["id"]
                    tids.append(mid)
                for tt, tp in zip(tids, ids.tolist()):
                    tpairs.append((int(utc_ns[i]), int(tt), int(tp)))
            tm = truth_metrics(name, sc["kind"], m, tpairs)
            tm["name"] = name
            tm["mode"] = m
            tm["true_event_coverage"] = float(tm["covered"] / tm["truth"]) if tm["truth"] > 0 else np.nan
            trk_rows.append(tm)

    rep = None
    if name in ("phys_01_narrow_translating", "phys_02_thick_translating", "phys_06_seq_ab_same_pa", "phys_11_stat_oscillating", "phys_12_art_1frame_bright", "phys_16_inward_moving"):
        t_rep = 6 if "art" in name or "oscillating" in name else 7
        rep = dict(
            rd=sc["rd_polar"][t_rep].astype(np.float32),
            p=p_pos[t_rep].T.astype(np.float32),
            n=p_neg[t_rep].T.astype(np.float32),
            a=p_abs[t_rep].T.astype(np.float32),
            c=c_fld[t_rep].T.astype(np.float32),
        )
        for m in PRIMARY_MODES + ("J1_mean", "J2_mean", "J_zerolag_D24F5"):
            rep[m.lower()] = mode_frames[m][t_rep]["evidence"].astype(np.float32)

    out = dict(
        name=name, kind=sc["kind"], obs=obs_rows, trk=trk_rows, corr=corr_rows, vel=vel_agree_rows,
        in_fp=_sha_arr(p_pos), tr_fp=_sha_arr(tc_arr), rep=rep,
        peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    _SYN_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cfile.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, cfile)
    return out


SCENARIO_LIST = [
    "phys_01_narrow_translating", "phys_02_thick_translating", "phys_03_expanding_cme",
    "phys_04_fading_cme", "phys_05_brightening_cme", "phys_06_seq_ab_same_pa",
    "phys_07_seq_ab_partial_pa", "phys_08_stat_persistent", "phys_09_stat_brightening",
    "phys_10_stat_dimming", "phys_11_stat_oscillating", "phys_12_art_1frame_bright",
    "phys_13_art_1frame_dark", "phys_14_unequal_cadence", "phys_15_broken_rd_chain",
    "phys_16_inward_moving", "phys_17_shared_noise_only",
    "d40e_rd_artifact_nv4_ns1", "d40e_rd_glint_2frame_ns17",
    "d40e_rd_same_event_trailing_core_low_p", "d40e_rd_decay_skewed_cme",
    "d40e_rd_intermittent_streamer_noise",
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    t0 = perf_counter()
    root = OUT / a.run_id
    syn = root / "synthetic"
    syn.mkdir(parents=True, exist_ok=True)

    results = []
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for item in ex.map(_run_scenario, SCENARIO_LIST):
                results.append(item)
    else:
        for nm in SCENARIO_LIST:
            results.append(_run_scenario(nm))

    # Verify SHA-256 parity against D40-E archived physical controls where names match
    if D40E_MANIFEST.is_file():
        ref_man = pd.read_csv(D40E_MANIFEST).set_index("name")
        matched = 0
        for r in results:
            if r["name"] in ref_man.index:
                assert r["in_fp"] == ref_man.loc[r["name"], "input_fingerprint"], f"Input FP mismatch {r['name']}"
                assert r["tr_fp"] == ref_man.loc[r["name"], "truth_fingerprint"], f"Truth FP mismatch {r['name']}"
                matched += 1
        print(f"[d40g synthetic] verified {matched} archived D40-E scenario SHA-256 fingerprints bit-exact!", flush=True)

    obs_df = pd.concat([pd.DataFrame(r["obs"]) for r in results], ignore_index=True)
    trk_df = pd.concat([pd.DataFrame(r["trk"]) for r in results], ignore_index=True)
    corr_df = pd.concat([pd.DataFrame(r["corr"]) for r in results], ignore_index=True)
    vel_df = pd.concat([pd.DataFrame(r["vel"]) for r in results], ignore_index=True)

    per_sc = obs_df.groupby(["name", "kind", "mode"], as_index=False).agg(
        total_ret=("total_ret", "sum"),
        true_cme_ret=("true_cme_ret", "sum"),
        outside_truth_evidence=("outside_truth_evidence", "sum"),
        radial_smear=("radial_smear", "sum"),
        stationary_leakage=("stationary_leakage", "sum"),
        artifact_leakage=("artifact_leakage", "sum"),
        velocity_err_kms=("velocity_err_kms", "mean"),
        pa_err_deg=("pa_err_deg", "mean"),
    )
    per_sc["concentration_in_truth"] = per_sc["true_cme_ret"] / per_sc["total_ret"].replace(0.0, np.nan)
    per_sc = per_sc.merge(trk_df, on=["name", "kind", "mode"], how="left")
    for col in ("median_latency", "true_event_coverage", "wrong", "fragments", "merges", "id_switches"):
        if col in per_sc.columns:
            per_sc[col] = pd.to_numeric(per_sc[col], errors="coerce")
    per_sc.to_csv(syn / "synthetic_per_scenario.csv", index=False)

    sum_df = per_sc.groupby(["kind", "mode"], as_index=False).agg(
        scenarios=("name", "nunique"),
        true_cme_ret=("true_cme_ret", "mean"),
        concentration_in_truth=("concentration_in_truth", "mean"),
        outside_truth_evidence=("outside_truth_evidence", "mean"),
        stationary_leakage=("stationary_leakage", "sum"),
        artifact_leakage=("artifact_leakage", "sum"),
        radial_smear=("radial_smear", "sum"),
        velocity_err_kms=("velocity_err_kms", "mean"),
        pa_err_deg=("pa_err_deg", "mean"),
        true_event_coverage=("true_event_coverage", "mean"),
        wrong=("wrong", "sum"),
        fragments=("fragments", "sum"),
        merges=("merges", "sum"),
        id_switches=("id_switches", "sum"),
        median_latency=("median_latency", "mean"),
    )
    sum_df.to_csv(root / "synthetic_summary.csv", index=False)

    stat_sc = [
        "phys_08_stat_persistent", "phys_09_stat_brightening", "phys_10_stat_dimming", "phys_11_stat_oscillating",
        "phys_12_art_1frame_bright", "phys_13_art_1frame_dark", "phys_16_inward_moving", "phys_17_shared_noise_only",
        "d40e_rd_artifact_nv4_ns1", "d40e_rd_glint_2frame_ns17", "d40e_rd_intermittent_streamer_noise",
    ]
    per_sc[per_sc["name"].isin(stat_sc)].to_csv(root / "stationary_control_audit.csv", index=False)
    corr_df.to_csv(syn / "synthetic_correspondence_iou.csv", index=False)
    vel_df.to_csv(syn / "synthetic_velocity_agreement.csv", index=False)

    rep_arrays = {}
    for r in results:
        if r["rep"] is not None:
            for k, v in r["rep"].items():
                rep_arrays[f"{r['name']}__{k}"] = v
    np.savez_compressed(syn / "synthetic_rep_viz.npz", pa=PA, radius=RADIUS, **rep_arrays)

    print(
        f"[d40g synthetic] {len(results)} scenarios complete in {perf_counter() - t0:.1f}s, "
        f"peak_worker_rss_kb={max(r['peak_rss_kb'] for r in results)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
