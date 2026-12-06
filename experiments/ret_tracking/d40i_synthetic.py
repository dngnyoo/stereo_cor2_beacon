"""Stage 2 synthetic evaluation for RET-D40-I: 30 D40-H scenarios + 13 role-separation controls + 96 sequential A+B sweep."""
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

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d32_initial import fit_row
from experiments.ret_tracking.d40b_pipeline import RESULTS_DIR, _replay_tracker
from experiments.ret_tracking.d40b_synthetic import PA, RADIUS, RSUN, truth_metrics
from experiments.ret_tracking.d40c_synthetic import IMG_SIZE, _adiff, _base_grid
from experiments.ret_tracking.d40f_synthetic import D40E_MANIFEST
from experiments.ret_tracking.d40g_polarity import compute_correspondence_sequence
from experiments.ret_tracking.d40g_synthetic import (
    SCENARIO_LIST as D40G_SCENARIOS,
    _preprocess_2d_all_polarities,
    build_d40g_physical_scenario,
)
from experiments.ret_tracking.d40h_joint import RESIDUAL_EPS
from experiments.ret_tracking.d40h_stage1 import ADVERSARIAL_LIST, build_d40h_adversarial_scenario
from experiments.ret_tracking.d40h_synthetic import build_sequential_ab_d40h
from experiments.ret_tracking.d40i_roles import (
    ALL_VERIFIERS,
    ROLE_MODES,
    compute_base_positive_and_verifiers_at_t,
    derive_role_separated_modes,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

OUT = RESULTS_DIR / "ret_d40i_role_separated_motion_verification"
D40E_SEQ_CSV = RESULTS_DIR / "ret_d40e_signal_participation_onset/v01/synthetic/sequential_cme_sweep.csv"
D40E_OUT = RESULTS_DIR / "ret_d40e_signal_participation_onset/v01"
_SYN_CACHE = Path("/home/aababc/stereo_cor2_ret/.d40i_tmp_cache/synthetic")

ROLE_CONTROL_LIST = [
    "i_ctrl_01_strong_pos_weak_neg",
    "i_ctrl_02_outward_cme_temp_zero_neg",
    "i_ctrl_03_later_cme_cancels_neg",
    "i_ctrl_04_weak_stat_pos_strong_neg_noise",
    "i_ctrl_05_strong_stat_pos_weak_pos_joint",
    "i_ctrl_06_hist_joint_no_cur_pos",
    "i_ctrl_07_art_1frame_bright",
    "i_ctrl_08_art_1frame_dark",
    "i_ctrl_09_shared_obs_noise",
    "i_ctrl_10_broad_slow_cme",
    "i_ctrl_11_fast_fov_truncated",
    "i_ctrl_12_broken_rd_chain",
    "i_ctrl_13_unequal_cadence",
]

# All 16 Stage 2 evaluated mode labels
PRIMARY_ROLE_MODES = ["I0"] + [f"{rm}__{vn}" for vn in ALL_VERIFIERS for rm in ("I1", "I2", "I3", "I4")]
D40H_REF_MODES = [f"D40H__{vn}" for vn in ALL_VERIFIERS]
ALL_STAGE2_MODES = PRIMARY_ROLE_MODES + D40H_REF_MODES

REP_SAVE_NAMES = {
    "phys_01_narrow_translating",
    "phys_02_thick_translating",
    "phys_06_seq_ab_same_pa",
    "phys_12_art_1frame_bright",
    "phys_17_shared_noise_only",
    "adv_01_two_fixed_peaks_opp_pol",
    "adv_03_alt_stat_two_radii",
    "i_ctrl_01_strong_pos_weak_neg",
    "i_ctrl_02_outward_cme_temp_zero_neg",
    "i_ctrl_05_strong_stat_pos_weak_pos_joint",
    "i_ctrl_06_hist_joint_no_cur_pos",
    "seq_ba4_sep2_same_400_400_same_pa_rd",
}


def _sha_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()[:16]


def build_d40i_role_control_scenario(name: str) -> dict:
    """Build Section 16 calibrated 2D intensity -> RD scenarios testing role separation and amplification."""
    n_t = 12
    dt_base = 900.0 if name == "i_ctrl_11_fast_fov_truncated" else 1800.0
    rng, times, dt, r2d, pa2d, val_2d = _base_grid(n_t=n_t, dt=dt_base)
    if name == "i_ctrl_13_unequal_cadence":
        deltas_min = np.array([15, 50, 14, 48, 16, 45, 18, 42, 15, 50, 15], dtype=np.float64)
        times = np.r_[0.0, np.cumsum(deltas_min) * 60.0]
        dt = float(deltas_min[0] * 60.0)

    t_all = np.r_[times[0] - dt, times]
    imgs = rng.normal(0.0, 0.005, (len(t_all), IMG_SIZE, IMG_SIZE))

    true_cme = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    stat_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    art_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    chain_ok = np.ones(n_t, dtype=bool)
    chain_ok[0] = False
    prev_idx = np.arange(n_t, dtype=np.int32) - 1
    accepted = np.ones(n_t, dtype=bool)
    first_flag = np.zeros(n_t, dtype=bool)
    first_flag[0] = True
    events_truth = []
    expected_k = np.zeros(n_t, dtype=int)

    def blob2d(pa0, sig_pa, r0, sig_r, amp=1.0):
        return amp * np.exp(-0.5 * (_adiff(pa2d, pa0) / sig_pa) ** 2 - 0.5 * ((r2d - r0) / sig_r) ** 2)

    def add_cme(cpa, sig_pa, r0, v_kms, sig_r_fn, amp_fn, onset_idx=0, trail_fill=0.0):
        vp = float(kms_to_px_per_sec(v_kms, RSUN))
        r_fn = lambda ts_v: r0 + vp * (ts_v - times[onset_idx])
        for ti, ts_val in enumerate(t_all):
            if ti - 1 < onset_idx and ti < onset_idx:
                continue
            rc_t = r_fn(ts_val)
            sr_t = float(sig_r_fn(ti))
            amp_t = float(amp_fn(ti))
            imgs[ti] += blob2d(cpa, sig_pa, rc_t, sr_t, amp_t)
            if trail_fill > 0.0 and ti > onset_idx:
                # Broad sustained trailing plateau inside (r0..rc_t) suppresses negative wake while front rises
                shelf = 0.5 * (1.0 - np.tanh((r2d - rc_t) / 2.5)) * 0.5 * (1.0 + np.tanh((r2d - 22.0) / 2.0))
                imgs[ti] += trail_fill * np.exp(-0.5 * (_adiff(pa2d, cpa) / sig_pa) ** 2) * shelf
        for t in range(onset_idx, n_t):
            rc_t = r_fn(times[t])
            sr_t = float(sig_r_fn(t + 1))
            if 22.0 <= rc_t <= 122.5 and float(amp_fn(t + 1)) > 0.2:
                true_cme[t] |= (_adiff(PA, cpa) <= 2.0 * sig_pa)[:, None] & (np.abs(RADIUS - rc_t) <= max(2.5 * sr_t, 7.0))[None, :]
                expected_k[t] += 1
        events_truth.append(dict(id=len(events_truth) + 1, cpa=cpa, sigma=sig_pa, v_true=v_kms, r_fn=r_fn, onset=onset_idx))

    if name == "i_ctrl_01_strong_pos_weak_neg":
        kind = "role_weak_negative"
        add_cme(50.0, 9.0, 28.0, 480.0, lambda _: 2.4, lambda _: 3.6, trail_fill=2.8)
    elif name == "i_ctrl_02_outward_cme_temp_zero_neg":
        kind = "role_weak_negative"
        # Moving CME whose behind plateau fills in at t=6..8, temporarily zeroing negative RD behind the front!
        vp = float(kms_to_px_per_sec(460.0, RSUN))
        r_fn = lambda ts_v: 28.0 + vp * (ts_v - times[0])
        for ti, ts_val in enumerate(t_all):
            rc = r_fn(ts_val)
            imgs[ti] += blob2d(50.0, 8.5, rc, 2.5, 3.0)
            if 7 <= ti <= 9:
                # Maintain trailing mass where frame t-1 had its peak so I_t >= I_{t-1} (N=0) while front moves outward
                rc_prev = r_fn(t_all[ti - 1])
                imgs[ti] += blob2d(50.0, 8.5, rc_prev, 2.5, 3.0)
        for t in range(n_t):
            rc = r_fn(times[t])
            if 22.0 <= rc <= 122.5:
                true_cme[t] |= (_adiff(PA, 50.0) <= 17.0)[:, None] & (np.abs(RADIUS - rc) <= 7.0)[None, :]
                expected_k[t] += 1
        events_truth.append(dict(id=1, cpa=50.0, sigma=8.5, v_true=460.0, r_fn=r_fn, onset=0))
    elif name == "i_ctrl_03_later_cme_cancels_neg":
        kind = "role_weak_negative"
        add_cme(50.0, 8.5, 28.0, 420.0, lambda _: 2.4, lambda _: 1.8, onset_idx=0)
        add_cme(50.0, 8.5, 24.0, 420.0, lambda _: 2.4, lambda _: 4.6, onset_idx=2)
    elif name == "i_ctrl_04_weak_stat_pos_strong_neg_noise":
        kind = "role_amplification"
        for ti in range(len(t_all)):
            imgs[ti] += blob2d(60.0, 7.0, 52.0, 3.0, 0.4 * ti)
            imgs[ti] += blob2d(60.0, 7.0, 44.0, 3.0, max(0.0, 28.0 - 2.4 * ti))
        stat_mask[:] |= (_adiff(PA, 60.0) <= 16.0)[:, None] & ((RADIUS >= 36.0) & (RADIUS <= 62.0))[None, :]
    elif name == "i_ctrl_05_strong_stat_pos_weak_pos_joint":
        kind = "role_amplification"
        # Strong positive stationary structure (large O_P suppressed by B_P -> S_P <= 0) + weak noise yielding tiny spurious q_J
        for ti in range(len(t_all)):
            imgs[ti] += blob2d(60.0, 8.0, 46.0, 3.2, 3.5 * ti)
            imgs[ti] += rng.normal(0.0, 0.35, (IMG_SIZE, IMG_SIZE)) * ((r2d >= 30.0) & (r2d <= 70.0) & (_adiff(pa2d, 60.0) <= 22.0))
        stat_mask[:] |= (_adiff(PA, 60.0) <= 24.0)[:, None] & ((RADIUS >= 28.0) & (RADIUS <= 75.0))[None, :]
    elif name == "i_ctrl_06_hist_joint_no_cur_pos":
        kind = "role_amplification"
        # Moving CME active on t=0..5, vanishes completely on t>=6 -> cur_p == 0 while window still contains t=2..5!
        vp = float(kms_to_px_per_sec(480.0, RSUN))
        r_fn = lambda ts_v: 28.0 + vp * (ts_v - times[0])
        for ti, ts_val in enumerate(t_all):
            if ti <= 6:
                imgs[ti] += blob2d(52.0, 8.5, r_fn(ts_val), 2.5, 3.2)
                if ti > 0:
                    true_cme[ti - 1] |= (_adiff(PA, 52.0) <= 17.0)[:, None] & (np.abs(RADIUS - r_fn(times[ti - 1])) <= 7.0)[None, :]
                    expected_k[ti - 1] = 1
        # Frames t=6..11 have no CME, so any leakage at r > 70 tests phantom restoration when cur_p == 0!
        stat_mask[6:] |= (_adiff(PA, 52.0) <= 20.0)[:, None] & (RADIUS >= 22.0)[None, :]
        events_truth.append(dict(id=1, cpa=52.0, sigma=8.5, v_true=480.0, r_fn=r_fn, onset=0))
    elif name == "i_ctrl_07_art_1frame_bright":
        kind = "role_artifact"
        imgs[6] += blob2d(52.0, 5.0, 60.0, 2.5, 5.0)
        art_mask[5:7] |= (_adiff(PA, 52.0) <= 11.0)[:, None] & (np.abs(RADIUS - 60.0) <= 7.0)[None, :]
    elif name == "i_ctrl_08_art_1frame_dark":
        kind = "role_artifact"
        imgs[6] -= blob2d(52.0, 5.0, 60.0, 2.5, 5.0)
        art_mask[5:7] |= (_adiff(PA, 52.0) <= 11.0)[:, None] & (np.abs(RADIUS - 60.0) <= 7.0)[None, :]
    elif name == "i_ctrl_09_shared_obs_noise":
        kind = "role_noise"
        imgs = rng.normal(0.0, 0.25, (len(t_all), IMG_SIZE, IMG_SIZE))
        stat_mask[:] = True
    elif name == "i_ctrl_10_broad_slow_cme":
        kind = "role_kinematic"
        add_cme(55.0, 14.0, 28.0, 260.0, lambda _: 10.0, lambda _: 2.8)
    elif name == "i_ctrl_11_fast_fov_truncated":
        kind = "role_kinematic"
        add_cme(50.0, 8.5, 32.0, 1150.0, lambda _: 2.5, lambda _: 3.2)
    elif name == "i_ctrl_12_broken_rd_chain":
        kind = "role_chain"
        add_cme(50.0, 8.5, 28.0, 480.0, lambda _: 2.5, lambda _: 2.8)
        accepted[5] = False
        chain_ok[5] = False
        chain_ok[6] = False
        first_flag[6] = True
    elif name == "i_ctrl_13_unequal_cadence":
        kind = "role_chain"
        add_cme(50.0, 8.5, 28.0, 540.0, lambda _: 2.5, lambda _: 2.8)
    else:
        raise ValueError(name)

    rd_seq = np.diff(imgs, axis=0)
    pna, v_pol, rd_pol = _preprocess_2d_all_polarities(rd_seq, val_2d)
    return dict(
        name=name, kind=kind, times=times, polar=pna, polar_valid=v_pol, rd_polar=rd_pol,
        accepted=accepted, first_mask=first_flag, chain_ok=chain_ok, prev_idx=prev_idx,
        true_cme=true_cme, stationary=stat_mask, artifact=art_mask, events=events_truth, expected_k=expected_k,
    )


def _match_track_to_truth_unified(pk, qf, sc_events, tc_i, ts_val, frame_i) -> list[int]:
    """Unified D40-C/E canonical truth-matcher (|R - rc| <= 6.0 px, frac > 0.35) so E0/I0/E3/E5/D40H/I4 are strictly comparable."""
    tids = []
    for slot in range(len(pk)):
        qs = qf[slot]
        qt = float(qs.sum())
        mid = 0
        if qt > 0 and len(sc_events):
            best_f = 0.0
            for e in sc_events:
                if frame_i < e["onset"]:
                    continue
                if "r_fn" in e:
                    rc = e["r_fn"](ts_val)
                    if not (22.0 <= rc <= 122.5):
                        continue
                    sig_e = float(e.get("sigma", 10.0))
                    em = (_adiff(PA, e["cpa"]) <= 2.0 * sig_e)[:, None] & (np.abs(RADIUS - rc) <= 6.0)[None, :]
                else:
                    em = tc_i & (_adiff(PA, e["cpa"]) <= 24.0)[:, None]
                fr = float(qs[em].sum() / qt)
                if fr > 0.35 and fr > best_f:
                    best_f, mid = fr, e["id"]
        tids.append(mid)
    return tids


def _eval_scenario_d40i(sc: dict, mode_names: list[str], compute_matched_pos: bool = True, is_seq: bool = False, save_rep: bool = False) -> dict:
    name, kind = sc["name"], sc["kind"]
    times = sc["times"]
    pna = sc["polar"]
    p_pos, p_neg, p_abs = pna[0], pna[1], pna[2]
    p_val = sc["polar_valid"]
    chain_ok = sc["chain_ok"]
    accepted = sc["accepted"]
    first_mask = sc["first_mask"]
    prev_idx = sc.get("prev_idx", np.arange(len(times), dtype=np.int32) - 1)
    n_t = len(times)
    utc_ns = (times * 1e9).astype(np.int64) + 1_600_000_000_000_000_000

    c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)
    need_verifiers = tuple(sorted({m.split("__", 1)[1] for m in mode_names if "__" in m})) or ALL_VERIFIERS

    mode_frames = {m: [] for m in mode_names}
    vel_rows, quad_rows, amp_rows = [], [], []
    tc_arr, st_arr, ar_arr = sc["true_cme"], sc["stationary"], sc["artifact"]

    # Determine dominant verifier to avoid duplicating diag rows when running sweep vs core
    for i in range(n_t):
        win, _ = get_trailing_window_indices(times, i, 6.0)
        win_acc = win[accepted[win]]
        bun = compute_base_positive_and_verifiers_at_t(
            p_pos, p_neg, p_abs, p_val, c_fld, c_val, RADIUS, times, chain_ok, prev_idx,
            i, win_acc, VELOCITY, RSUN, bool(first_mask[i]),
            verifiers=need_verifiers, compute_matched_pos=compute_matched_pos,
        )
        per_ver = {vn: derive_role_separated_modes(bun, p_val[i], VELOCITY, vn, keep_diagnostics=compute_matched_pos) for vn in need_verifiers}

        for m in mode_names:
            if m == "I0":
                d0 = per_ver[need_verifiers[0]]["I0"]
                mode_frames[m].append(dict(valid=d0["valid"] & accepted[i], evidence=d0["evidence"], velocity=d0["velocity"]))
            elif m.startswith("D40H__"):
                vn = m.split("__", 1)[1]
                dh = bun["verifiers"][vn]
                mode_frames[m].append(dict(valid=dh["valid"] & accepted[i], evidence=dh["evidence"], velocity=dh["velocity"]))
            else:
                rm, vn = m.split("__", 1)
                dr = per_ver[vn][rm]
                mode_frames[m].append(dict(valid=dr["valid"] & accepted[i], evidence=dr["evidence"], velocity=dr["velocity"]))

        if compute_matched_pos and accepted[i]:
            p_cur_2d = p_pos[i].T  # (n_pa, n_r)
            inw_sc = (name == "phys_16_inward_moving")
            for vn in need_verifiers:
                ov = per_ver[vn]
                dg = ov["diag"]
                ev4 = np.where(ov["I4"]["valid"], np.nan_to_num(ov["I4"]["evidence"], nan=0.0), 0.0)
                ev0 = np.where(ov["I0"]["valid"], np.nan_to_num(ov["I0"]["evidence"], nan=0.0), 0.0)
                # 1. Velocity audit on CME cells
                if len(sc["events"]) and tc_arr[i].any():
                    tc = tc_arr[i]
                    e0 = sc["events"][0]
                    if i >= e0["onset"]:
                        for rm_k, v_arr, e_arr in (
                            ("I0", ov["I0"]["velocity"], ev0),
                            ("I1", ov["I1"]["velocity"], np.where(ov["I1"]["valid"], np.nan_to_num(ov["I1"]["evidence"], nan=0.0), 0.0)),
                            ("I1_strict", ov["I1"]["velocity"], np.where(ov["I1"]["valid"], np.nan_to_num(ov["I1"]["evidence_strict"], nan=0.0), 0.0)),
                            ("I3", ov["I3"]["velocity"], np.where(ov["I3"]["valid"], np.nan_to_num(ov["I3"]["evidence"], nan=0.0), 0.0)),
                            ("I4", ov["I4"]["velocity"], ev4),
                        ):
                            w_m = np.where(tc, e_arr, 0.0)
                            okv = np.isfinite(v_arr) & (w_m > 0.0)
                            v_est = float(np.average(v_arr[okv], weights=w_m[okv])) if okv.any() else np.nan
                            vel_rows.append(
                                dict(
                                    name=name, kind=kind, frame=i, verifier=vn, mode=rm_k,
                                    v_true=abs(float(e0["v_true"])), v_est=v_est,
                                    v_err_abs=abs(v_est - abs(float(e0["v_true"]))) if np.isfinite(v_est) else np.nan,
                                    true_cme_ret=float(e_arr[tc].sum()),
                                )
                            )

                # 2. Four-quadrant cell audit
                qd = dg["quadrant"]
                for qcode, qlbl in ((1, "Q1_both"), (2, "Q2_joint_only"), (3, "Q3_neither"), (4, "Q4_pos_only"), (0, "J_unavail")):
                    qm = qd == qcode
                    if not qm.any():
                        continue
                    v4 = ov["I4"]["velocity"][qm]
                    w4 = ev4[qm]
                    okvw = np.isfinite(v4) & (w4 > 0.0)
                    quad_rows.append(
                        dict(
                            name=name, kind=kind, frame=i, verifier=vn, quadrant=qlbl,
                            cells=int(qm.sum()), pos_cells_i4=int((qm & (ev4 > RESIDUAL_EPS)).sum()),
                            i0_ret=float(ev0[qm].sum()), i4_ret=float(ev4[qm].sum()),
                            restored_ret=float(np.maximum(0.0, ev4[qm] - ev0[qm]).sum()),
                            true_cme_ret=float(ev4[qm & tc_arr[i]].sum()),
                            stationary_ret=float(ev4[qm & st_arr[i]].sum()),
                            artifact_ret=float(ev4[qm & ar_arr[i]].sum()),
                            inward_ret=float(ev4[qm].sum()) if inw_sc else 0.0,
                            mean_v_i4=float(np.average(v4[okvw], weights=w4[okvw])) if okvw.any() else np.nan,
                        )
                    )

                # 3. Critical Amplification Audit on Q2 restored cells (where I4 > I0 + eps)
                rest_m = dg["joint_avail"] & (ev4 > ev0 + 1e-4)
                if rest_m.any():
                    oj_r = dg["o_j_at_i4"][rest_m]
                    op_r = dg["o_p_at_i4"][rest_m]
                    sj_r = dg["s_j_at_i4"][rest_m]
                    qj_r = dg["q_j_at_i4"][rest_m]
                    nvj_r = dg["n_valid_j_at_i4"][rest_m]
                    dr_r = ev4[rest_m] - ev0[rest_m]
                    pc_r = p_cur_2d[rest_m]
                    false_m = (~tc_arr[i][rest_m])
                    for b_lbl, b_mask in (
                        ("all_restored", np.ones(len(oj_r), dtype=bool)),
                        ("weak_oj_lt_0p5", oj_r < 0.5),
                        ("weak_oj_lt_1p0", oj_r < 1.0),
                        ("high_ratio_ge_3", (op_r / np.maximum(oj_r, 1e-6)) >= 3.0),
                    ):
                        if not b_mask.any():
                            continue
                        amp_rows.append(
                            dict(
                                name=name, kind=kind, frame=i, verifier=vn, amp_bin=b_lbl,
                                cells=int(b_mask.sum()),
                                mean_op_over_oj=float(np.nanmean(op_r[b_mask] / np.maximum(oj_r[b_mask], 1e-6))),
                                max_op_over_oj=float(np.nanmax(op_r[b_mask] / np.maximum(oj_r[b_mask], 1e-6))),
                                mean_s_j=float(np.nanmean(sj_r[b_mask])),
                                mean_q_j=float(np.nanmean(qj_r[b_mask])),
                                mean_cur_p=float(np.nanmean(pc_r[b_mask])),
                                mean_nv_j=float(np.nanmean(nvj_r[b_mask])),
                                total_restored_ret=float(dr_r[b_mask].sum()),
                                false_restored_ret=float(dr_r[b_mask & false_m].sum()),
                            )
                        )

    obs_rows, trk_rows, seq_rows = [], [], []
    for m in mode_names:
        ef = mode_frames[m]
        frames_list, fit_cache = [], []
        avail = np.zeros(n_t, dtype=bool)
        a_before = a_at = a_after = b_init = b_later = out_ret = a_tot = b_tot = 0.0
        a_ids, b_ids = set(), set()
        a_cov = b_cov = a_exp = b_exp = 0

        for i in range(n_t):
            pub = ef[i]["valid"]
            ev = np.where(pub, np.nan_to_num(ef[i]["evidence"], nan=0.0), 0.0)
            vel = ef[i]["velocity"]
            ev_tot = float(ev.sum())
            tc = tc_arr[i]
            tr = float(ev[tc].sum())
            smear = float(ev[~tc & ~st_arr[i] & ~ar_arr[i]].sum())

            v_err = pa_err = np.nan
            if len(sc["events"]) and tr > 0.0:
                w_tc = np.where(tc, ev, 0.0)
                e0 = sc["events"][0]
                if i >= e0["onset"]:
                    pa_mean = float(np.average(np.broadcast_to(PA[:, None], tc.shape)[tc], weights=w_tc[tc]))
                    pa_err = float(abs((pa_mean - e0["cpa"] + 180.0) % 360.0 - 180.0))
                    vv, ww = vel[tc], w_tc[tc]
                    okv = np.isfinite(vv) & (ww > 0)
                    if okv.any():
                        v_err = float(abs(float(np.average(vv[okv], weights=ww[okv])) - abs(e0["v_true"])))

            obs_rows.append(
                dict(
                    name=name, kind=kind, mode=m, frame=i,
                    total_ret=ev_tot, true_cme_ret=tr,
                    concentration_in_truth=float(tr / ev_tot) if ev_tot > 0 else np.nan,
                    outside_truth_evidence=float(ev[~tc].sum()),
                    radial_smear=smear,
                    stationary_leakage=float(ev[st_arr[i]].sum()),
                    artifact_leakage=float(ev[ar_arr[i]].sum()),
                    velocity_err_kms=v_err, pa_err_deg=pa_err,
                )
            )

            y = np.where(pub.any(axis=1), ev.sum(axis=1), 0.0)
            fit = fit_row(y, PA, cut=100)
            pk = np.asarray(fit["parameters"], float).reshape(-1, 3)[np.asarray(fit["keep"], bool)]
            w, _, _ = partition(pk, float(fit["background"]), y, PA)
            qf = w[:, :, None] * ev
            frames_list.append(Frame(i, int(utc_ns[i]), pk, qf, pub))
            avail[i] = bool(accepted[i] and pub.any())
            fit_cache.append((ev, pk, qf))

        decisions, _ = _replay_tracker(frames_list, avail, PA, RADIUS, RSUN)
        tpairs = []
        expected_k_arr = sc.get("expected_k", np.full(n_t, len(sc["events"]), dtype=int))
        k_errs = []
        for i in range(n_t):
            ev, pk, qf = fit_cache[i]
            ids = np.asarray(decisions[i]["ids"], dtype=int)
            k_errs.append(abs(len(pk) - int(expected_k_arr[i])))
            tids = _match_track_to_truth_unified(pk, qf, sc["events"], tc_arr[i], float(times[i]), i)
            for tt, tp in zip(tids, ids.tolist()):
                tpairs.append((int(utc_ns[i]), int(tt), int(tp)))
            if is_seq:
                onset_b = int(sc["events"][1]["onset"])
                ma, mb = sc["ev_a_mask"][i], sc["ev_b_mask"][i]
                ra, rb = float(ev[ma].sum()), float(ev[mb].sum())
                a_tot += ra
                b_tot += rb
                out_ret += float(ev[~(ma | mb)].sum())
                if i < onset_b:
                    a_before += ra
                elif i == onset_b:
                    a_at += ra
                    b_init += rb
                else:
                    a_after += ra
                    b_later += rb
                if ma.any():
                    a_exp += 1
                    if any(tt == 1 and tp > 0 for tt, tp in zip(tids, ids.tolist())):
                        a_cov += 1
                if mb.any():
                    b_exp += 1
                    if any(tt == 2 and tp > 0 for tt, tp in zip(tids, ids.tolist())):
                        b_cov += 1
                for tt, tp in zip(tids, ids.tolist()):
                    if tp > 0 and tt == 1:
                        a_ids.add(int(tp))
                    elif tp > 0 and tt == 2:
                        b_ids.add(int(tp))

        tm = truth_metrics(name, kind, m, tpairs)
        tm["name"] = name
        tm["mode"] = m
        tm["gaussian_count_mae"] = float(np.mean(k_errs)) if k_errs else np.nan
        tm["true_event_coverage"] = float(tm["covered"] / tm["truth"]) if tm["truth"] > 0 else np.nan
        trk_rows.append(tm)
        if is_seq:
            a_det = int(len(a_ids) > 0)
            b_det = int(len(b_ids) > 0)
            seq_rows.append(
                dict(
                    name=name, estimator=m,
                    total_ret=float(a_tot + b_tot + out_ret), cme_a_ret=a_tot, cme_b_ret=b_tot, outside_ret=out_ret,
                    a_ret_before_b=a_before, a_ret_at_b=a_at, a_ret_after_b=a_after,
                    b_ret_initial=b_init, b_ret_later=b_later,
                    cme_a_coverage=float(a_cov / max(a_exp, 1)), cme_b_coverage=float(b_cov / max(b_exp, 1)),
                    a_detected=a_det, b_detected=b_det, both_detected=int(bool(a_det and b_det)),
                    ab_same_track_merge=int(bool(a_ids & b_ids)),
                    true_event_coverage=tm["true_event_coverage"], wrong_tracks=tm["wrong"],
                    fragmentation=tm["fragments"], incorrect_merges=tm["merges"],
                    identity_switches=tm["id_switches"], median_latency=tm["median_latency"],
                    gaussian_count_mae=tm["gaussian_count_mae"],
                )
            )

    rep = None
    if save_rep:
        t_rep = 6 if ("art" in name or "oscillating" in name or name.startswith("adv_06") or "i_ctrl_07" in name or "i_ctrl_08" in name) else 7
        t_rep = min(t_rep, n_t - 1)
        rep = dict(rd=sc["rd_polar"][t_rep].astype(np.float32), p=p_pos[t_rep].T.astype(np.float32), n=p_neg[t_rep].T.astype(np.float32))
        for m in mode_names:
            rep[m.lower()] = mode_frames[m][t_rep]["evidence"].astype(np.float32)

    return dict(
        name=name, kind=kind, obs=obs_rows, trk=trk_rows, seq=seq_rows,
        vel=vel_rows, quad=quad_rows, amp=amp_rows,
        in_fp=_sha_arr(p_pos), tr_fp=_sha_arr(tc_arr), rep=rep,
        peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _worker_core(sc_name: str) -> dict:
    cfile = _SYN_CACHE / f"core_{sc_name}.pkl"
    if cfile.is_file():
        with cfile.open("rb") as f:
            return pickle.load(f)
    if sc_name.startswith("i_ctrl_"):
        sc = build_d40i_role_control_scenario(sc_name)
    elif sc_name.startswith("adv_"):
        sc = build_d40h_adversarial_scenario(sc_name)
    else:
        sc = build_d40g_physical_scenario(sc_name)
    out = _eval_scenario_d40i(sc, ALL_STAGE2_MODES, compute_matched_pos=True, is_seq=False, save_rep=(sc_name in REP_SAVE_NAMES))
    _SYN_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cfile.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, cfile)
    return out


def _build_seq_sweep_specs():
    specs = []
    for ratio in (0.5, 1.0, 2.0, 4.0):
        for sep in (1, 2, 3, 4):
            for va, vb, sp_tag in ((400.0, 400.0, "same_400_400"), (360.0, 720.0, "fast_b_360_720")):
                for pa_ov in ("same_pa", "partial_pa"):
                    specs.append((ratio, sep, va, vb, sp_tag, pa_ov, "end_to_end_RD"))
            specs.append((ratio, sep, 600.0, 300.0, "slow_b_600_300", "same_pa", "end_to_end_RD"))
            specs.append((ratio, sep, 400.0, 400.0, "same_400_400", "same_pa", "idealized_positive"))
    return specs


def _worker_seq(args_tuple) -> dict:
    spec, sel_modes = args_tuple
    ratio, sep, va, vb, sp_tag, pa_ov, itype = spec
    sname = f"seq_ba{ratio:g}_sep{sep}_{sp_tag}_{pa_ov}_{'rd' if itype == 'end_to_end_RD' else 'pos'}"
    tag = hashlib.sha1("_".join(sel_modes).encode()).hexdigest()[:8]
    cfile = _SYN_CACHE / f"seq_{sname}__{tag}.pkl"
    if cfile.is_file():
        with cfile.open("rb") as f:
            return pickle.load(f)
    sc = build_sequential_ab_d40h(sname, ratio, sep, va, vb, pa_ov, itype)
    out = _eval_scenario_d40i(sc, sel_modes, compute_matched_pos=False, is_seq=True, save_rep=(sname in REP_SAVE_NAMES))
    for r in out["seq"]:
        r.update(dict(b_over_a=ratio, onset_sep=sep, va_kms=va, vb_kms=vb, speed_regime=sp_tag, pa_overlap=pa_ov, input_type=itype))
    _SYN_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cfile.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, cfile)
    return out


def select_stage3_candidates(per_sc: pd.DataFrame, root: Path) -> list[str]:
    """Screen all 13 D40-I candidates cleanly using Section 20 scientific criteria (at most 3 new candidates)."""
    stat_names = {
        "phys_08_stat_persistent", "phys_09_stat_brightening", "phys_10_stat_dimming", "phys_11_stat_oscillating",
        "phys_12_art_1frame_bright", "phys_13_art_1frame_dark", "phys_16_inward_moving", "phys_17_shared_noise_only",
        "d40e_rd_artifact_nv4_ns1", "d40e_rd_glint_2frame_ns17", "d40e_rd_intermittent_streamer_noise",
    } | set(ADVERSARIAL_LIST[:4]) | {
        "i_ctrl_04_weak_stat_pos_strong_neg_noise", "i_ctrl_05_strong_stat_pos_weak_pos_joint",
        "i_ctrl_06_hist_joint_no_cur_pos", "i_ctrl_07_art_1frame_bright", "i_ctrl_08_art_1frame_dark", "i_ctrl_09_shared_obs_noise",
    }
    weak_neg_names = {"i_ctrl_01_strong_pos_weak_neg", "i_ctrl_02_outward_cme_temp_zero_neg", "i_ctrl_03_later_cme_cancels_neg"}
    cme_names = {
        "phys_01_narrow_translating", "phys_02_thick_translating", "phys_03_expanding_cme", "phys_04_fading_cme",
        "phys_05_brightening_cme", "phys_06_seq_ab_same_pa", "phys_07_seq_ab_partial_pa",
        "phys_14_unequal_cadence", "phys_15_broken_rd_chain", "adv_05_strong_inner_stat_weak_outer",
        "adv_07_long_cadence_broad_cme", "adv_08_short_cadence_narrow_cme",
        "i_ctrl_10_broad_slow_cme", "i_ctrl_11_fast_fov_truncated", "i_ctrl_12_broken_rd_chain", "i_ctrl_13_unequal_cadence",
    } | weak_neg_names

    h0_stat = float(per_sc[(per_sc["mode"] == "I0") & (per_sc["name"].isin(stat_names))]["stationary_leakage"].sum())
    h0_art = float(per_sc[(per_sc["mode"] == "I0") & (per_sc["name"].isin(stat_names))]["artifact_leakage"].sum())
    h0_inw = float(per_sc[(per_sc["mode"] == "I0") & (per_sc["name"] == "phys_16_inward_moving")]["total_ret"].sum())
    rows = []
    for m, grp in per_sc.groupby("mode"):
        is_d40i_new = m in PRIMARY_ROLE_MODES and m != "I0"
        g_stat = grp[grp["name"].isin(stat_names)]
        g_cme = grp[grp["name"].isin(cme_names)]
        g_wn = grp[grp["name"].isin(weak_neg_names)]
        g_amp5 = grp[grp["name"] == "i_ctrl_05_strong_stat_pos_weak_pos_joint"]
        stat_sum = float(g_stat["stationary_leakage"].sum())
        art_sum = float(g_stat["artifact_leakage"].sum())
        inw_sum = float(grp[grp["name"] == "phys_16_inward_moving"]["total_ret"].sum())
        amp5_stat = float(g_amp5["stationary_leakage"].sum()) if len(g_amp5) else np.nan
        smear_sum = float(g_cme["radial_smear"].sum())
        cme_ret = float(g_cme["true_cme_ret"].mean())
        wn_ret = float(g_wn["true_cme_ret"].mean())
        cme_cov = float(g_cme["true_event_coverage"].mean())
        vel_err = float(g_cme["velocity_err_kms"].mean())
        wrong = int(grp["wrong"].sum())
        frag = int(grp["fragments"].sum())
        merges = int(grp["merges"].sum())

        # Criterion check: preserve weak-negatives & bound stationary, artifact, and inward amplification leakage
        preserves_pos = wn_ret >= 0.70 * float(per_sc[(per_sc["mode"] == "I0") & (per_sc["name"].isin(weak_neg_names))]["true_cme_ret"].mean())
        bounded_leak = (stat_sum <= 1.50 * max(h0_stat, 1.0)) and (art_sum <= 2.0 * max(h0_art, 1.0)) and (inw_sum <= 2.0 * max(h0_inw, 1.0))
        score = (
            cme_cov * 1000.0 + wn_ret * 0.02 + cme_ret * 0.01
            - stat_sum * 0.03 - art_sum * 0.1 - inw_sum * 0.05 - vel_err * 0.6 - 200.0 * (wrong + merges + 0.5 * frag)
        )
        rows.append(
            dict(
                mode=m, is_new_d40i=is_d40i_new, preserves_weak_neg=preserves_pos, bounded_stat_leak=bounded_leak,
                cme_ret_mean=cme_ret, weak_neg_cme_ret_mean=wn_ret, cme_cov_mean=cme_cov, vel_err_kms=vel_err,
                stat_leak_sum=stat_sum, amp_ctrl05_stat_leak=amp5_stat, art_leak_sum=art_sum,
                inward_leak=inw_sum, radial_smear_cme=smear_sum,
                wrong_sum=wrong, fragments_sum=frag, merges_sum=merges, rank_score=score,
            )
        )

    df_c = pd.DataFrame(rows).sort_values(["is_new_d40i", "preserves_weak_neg", "bounded_stat_leak", "rank_score"], ascending=[False, False, False, False])
    elig_df = df_c[df_c["is_new_d40i"] & df_c["preserves_weak_neg"] & df_c["bounded_stat_leak"]].copy()
    elig_df["role_family"] = elig_df["mode"].str.split("__").str[0]
    # Select best passing representative per distinct role family (prioritizing I3, I4, I1 cleanly <=3)
    shortlist = []
    for rfam in ("I3", "I4", "I1"):
        sub_rf = elig_df[elig_df["role_family"] == rfam]
        if len(sub_rf) and len(shortlist) < 3:
            shortlist.append(str(sub_rf.iloc[0]["mode"]))
    for m_alt in elig_df["mode"].tolist():
        if m_alt not in shortlist and len(shortlist) < 3:
            shortlist.append(str(m_alt))
    df_c["selected_for_stage3"] = df_c["mode"].isin(["I0"] + shortlist)
    df_c.to_csv(root / "candidate_selection.csv", index=False)
    return shortlist


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--skip-sweep", action="store_true")
    a = p.parse_args()

    t0 = perf_counter()
    root = OUT / a.run_id
    syn = root / "synthetic"
    syn.mkdir(parents=True, exist_ok=True)

    core_names = list(D40G_SCENARIOS) + list(ADVERSARIAL_LIST) + list(ROLE_CONTROL_LIST)
    results = []
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for item in ex.map(_worker_core, core_names):
                results.append(item)
                print(f"[stage2 core] {item['name']} done", flush=True)
    else:
        for nm in core_names:
            item = _worker_core(nm)
            results.append(item)
            print(f"[stage2 core] {item['name']} done", flush=True)

    if D40E_MANIFEST.is_file():
        ref_man = pd.read_csv(D40E_MANIFEST).set_index("name")
        matched = 0
        for r in results:
            if r["name"] in ref_man.index:
                assert r["in_fp"] == ref_man.loc[r["name"], "input_fingerprint"], f"Input FP mismatch {r['name']}"
                assert r["tr_fp"] == ref_man.loc[r["name"], "truth_fingerprint"], f"Truth FP mismatch {r['name']}"
                matched += 1
        print(f"[stage2 core] verified {matched} archived D40-E SHA-256 fingerprints bit-exact", flush=True)

    obs_df = pd.concat([pd.DataFrame(r["obs"]) for r in results], ignore_index=True)
    trk_df = pd.concat([pd.DataFrame(r["trk"]) for r in results], ignore_index=True)
    vel_df = pd.concat([pd.DataFrame(r["vel"]) for r in results if r["vel"]], ignore_index=True)
    quad_df = pd.concat([pd.DataFrame(r["quad"]) for r in results if r["quad"]], ignore_index=True)
    amp_df = pd.concat([pd.DataFrame(r["amp"]) for r in results if r["amp"]], ignore_index=True)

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

    per_sc.groupby(["kind", "mode"], as_index=False).agg(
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
    ).to_csv(root / "synthetic_summary.csv", index=False)

    stat_ctrl = {
        "phys_08_stat_persistent", "phys_09_stat_brightening", "phys_10_stat_dimming", "phys_11_stat_oscillating",
        "phys_12_art_1frame_bright", "phys_13_art_1frame_dark", "phys_16_inward_moving", "phys_17_shared_noise_only",
        "d40e_rd_artifact_nv4_ns1", "d40e_rd_glint_2frame_ns17", "d40e_rd_intermittent_streamer_noise",
    } | set(ADVERSARIAL_LIST[:6]) | {
        "i_ctrl_04_weak_stat_pos_strong_neg_noise", "i_ctrl_05_strong_stat_pos_weak_pos_joint",
        "i_ctrl_06_hist_joint_no_cur_pos", "i_ctrl_07_art_1frame_bright", "i_ctrl_08_art_1frame_dark", "i_ctrl_09_shared_obs_noise",
    }
    per_sc[per_sc["name"].isin(stat_ctrl)].to_csv(root / "stationary_control_audit.csv", index=False)
    per_sc[per_sc["name"].isin(ROLE_CONTROL_LIST)].to_csv(root / "weak_negative_control_audit.csv", index=False)
    vel_df.to_csv(root / "velocity_selection_audit.csv", index=False)
    quad_df.to_csv(root / "hypothesis_quadrant_audit.csv", index=False)
    amp_df.to_csv(root / "joint_amplification_audit.csv", index=False)

    shortlist = select_stage3_candidates(per_sc, root)
    print(f"[stage2] shortlisted Stage 3 candidates (<=3): {shortlist}", flush=True)

    rep_arrays = {}
    for r in results:
        if r["rep"] is not None:
            for k, v in r["rep"].items():
                rep_arrays[f"{r['name']}__{k}"] = v

    if not a.skip_sweep:
        sweep_modes = ["I0"] + shortlist + list(D40H_REF_MODES)
        specs = _build_seq_sweep_specs()
        seq_results = []
        tasks = [(sp, sweep_modes) for sp in specs]
        if a.workers > 1:
            with ProcessPoolExecutor(max_workers=a.workers) as ex:
                for item in ex.map(_worker_seq, tasks):
                    seq_results.append(item)
        else:
            for tk in tasks:
                seq_results.append(_worker_seq(tk))

        if D40E_MANIFEST.is_file():
            ref_man = pd.read_csv(D40E_MANIFEST).set_index("name")
            m_seq = 0
            for sr in seq_results:
                if sr["name"] in ref_man.index:
                    assert sr["in_fp"] == ref_man.loc[sr["name"], "input_fingerprint"], f"Seq FP mismatch {sr['name']}"
                    assert sr["tr_fp"] == ref_man.loc[sr["name"], "truth_fingerprint"], f"Seq truth mismatch {sr['name']}"
                    m_seq += 1
            print(f"[stage2 sweep] verified {m_seq}/96 D40-E sequential A+B SHA-256 fingerprints bit-exact", flush=True)

        seq_df = pd.concat([pd.DataFrame(sr["seq"]) for sr in seq_results], ignore_index=True)
        # Reconstruct archived E3/E5 rows from cached D40-E csv (already evaluated with exact same unified (6.0px, 0.35) matcher!)
        if D40E_SEQ_CSV.is_file():
            e_df = pd.read_csv(D40E_SEQ_CSV)
            e_sub = e_df[e_df["estimator"].isin(["E0", "E3", "E5"])].copy()
            e_sub["estimator"] = e_sub["estimator"].map({"E0": "D40E__E0", "E3": "D40E__E3", "E5": "D40E__E5"})
            e_sub["a_detected"] = (e_sub["cme_a_coverage"] > 0.0).astype(int)
            e_sub["b_detected"] = (e_sub["cme_b_coverage"] > 0.0).astype(int)
            e_sub["both_detected"] = ((e_sub["a_detected"] == 1) & (e_sub["b_detected"] == 1)).astype(int)
            keep_cols = [c for c in seq_df.columns if c in e_sub.columns]
            seq_df = pd.concat([seq_df, e_sub[keep_cols]], ignore_index=True)
        for col in (
            "cme_a_ret",
            "a_ret_after_b",
            "cme_b_ret",
            "cme_a_coverage",
            "cme_b_coverage",
            "true_event_coverage",
            "a_detected",
            "b_detected",
            "both_detected",
            "ab_same_track_merge",
            "wrong_tracks",
            "fragmentation",
            "identity_switches",
            "median_latency",
        ):
            if col in seq_df.columns:
                seq_df[col] = pd.to_numeric(seq_df[col], errors="coerce")
        seq_df.to_csv(root / "sequential_cme_sweep.csv", index=False)

        # Conditional & unconditional separation table separately for 80 physical RD vs 16 idealized_positive
        sep_rows = []
        for itype_grp, sub_df in seq_df.groupby("input_type"):
            for est, grp in sub_df.groupby("estimator"):
                both_g = grp[grp["both_detected"] == 1]
                sep_rows.append(
                    dict(
                        input_type=itype_grp, estimator=est, scenarios=int(len(grp)),
                        cme_a_ret_mean=float(grp["cme_a_ret"].mean()),
                        a_ret_after_b_mean=float(grp["a_ret_after_b"].mean()),
                        cme_b_ret_mean=float(grp["cme_b_ret"].mean()),
                        cme_a_coverage_mean=float(grp["cme_a_coverage"].mean()),
                        cme_b_coverage_mean=float(grp["cme_b_coverage"].mean()),
                        a_detected_frac=float(grp["a_detected"].mean()),
                        b_detected_frac=float(grp["b_detected"].mean()),
                        joint_ab_detected_frac=float(grp["both_detected"].mean()),
                        unconditional_ab_merge_rate=float(grp["ab_same_track_merge"].mean()),
                        conditional_ab_merge_rate=float(both_g["ab_same_track_merge"].mean()) if len(both_g) else np.nan,
                        both_detected_count=int(len(both_g)),
                        wrong_tracks_mean=float(grp["wrong_tracks"].mean()),
                        fragmentation_mean=float(grp["fragmentation"].mean()),
                        id_switches_mean=float(grp["identity_switches"].mean()),
                        median_latency_mean=float(grp["median_latency"].mean()),
                    )
                )
        pd.DataFrame(sep_rows).to_csv(root / "conditional_event_separation.csv", index=False)

        for sr in seq_results:
            if sr["rep"] is not None:
                for k, v in sr["rep"].items():
                    rep_arrays[f"{sr['name']}__{k}"] = v

    np.savez_compressed(syn / "synthetic_rep_viz.npz", pa=PA, radius=RADIUS, **rep_arrays)
    print(f"[d40i stage2] DONE in {perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
