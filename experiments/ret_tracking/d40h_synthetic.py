"""Stage 2 synthetic evaluation suite for RET-D40-H (22 D40-G + 8 adversarial controls + 96 sequential A+B sweep)."""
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
from experiments.ret_tracking.d40g_polarity import compute_correspondence_sequence, compute_d40g_at_t
from experiments.ret_tracking.d40g_synthetic import (
    SCENARIO_LIST as D40G_SCENARIOS,
    _preprocess_2d_all_polarities,
    build_d40g_physical_scenario,
)
from experiments.ret_tracking.d40h_joint import RESIDUAL_EPS, compute_d40h_mode_at_t
from experiments.ret_tracking.d40h_stage1 import ADVERSARIAL_LIST, build_d40h_adversarial_scenario
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

OUT = RESULTS_DIR / "ret_d40h_joint_polarity_competition"
D40E_SEQ_CSV = RESULTS_DIR / "ret_d40e_signal_participation_onset/v01/synthetic/sequential_cme_sweep.csv"
_SYN_CACHE = Path("/home/aababc/stereo_cor2_ret/.d40h_tmp_cache/synthetic")

# Core Stage 2 estimator specs: (label, family, op, static_null, fallback)
STAGE2_MODES = [
    ("H0", None, None, None, False),
    ("PN_mean_S2", "PN", "mean", "S2", False),
    ("PN_min_S2", "PN", "min", "S2", False),
    ("PN_geo_S2", "PN", "geo", "S2", False),
    ("PC_mean_S2", "PC", "mean", "S2", False),
    ("PC_min_S2", "PC", "min", "S2", False),
    ("PC_geo_S2", "PC", "geo", "S2", False),
    ("PN_mean_S3sep", "PN", "mean", "S3_sep", False),
    ("PC_mean_S3sep", "PC", "mean", "S3_sep", False),
    ("PN_mean_S1", "PN", "mean", "S1", False),
    ("PN_mean_S2_fb", "PN", "mean", "S2", True),
    ("PN_geo_S2_fb", "PN", "geo", "S2", True),
]
MODE_MAP = {m[0]: m for m in STAGE2_MODES}

STAT_CTRL_NAMES = [
    "phys_08_stat_persistent", "phys_09_stat_brightening", "phys_10_stat_dimming", "phys_11_stat_oscillating",
    "phys_12_art_1frame_bright", "phys_13_art_1frame_dark", "phys_16_inward_moving", "phys_17_shared_noise_only",
    "d40e_rd_artifact_nv4_ns1", "d40e_rd_glint_2frame_ns17", "d40e_rd_intermittent_streamer_noise",
] + list(ADVERSARIAL_LIST)

REP_SAVE_NAMES = {
    "phys_01_narrow_translating",
    "phys_02_thick_translating",
    "phys_06_seq_ab_same_pa",
    "phys_12_art_1frame_bright",
    "phys_17_shared_noise_only",
    "adv_01_two_fixed_peaks_opp_pol",
    "adv_02_sep_stat_bright_dim",
    "adv_05_strong_inner_stat_weak_outer",
    "adv_06_accidental_pos_neg_artifacts",
    "adv_07_long_cadence_broad_cme",
    "seq_ba4_sep2_same_400_400_same_pa_rd",
}


def _sha_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()[:16]


def build_sequential_ab_d40h(
    name: str,
    b_over_a: float,
    onset_sep: int,
    va_kms: float,
    vb_kms: float,
    pa_overlap: str,
    input_type: str = "end_to_end_RD",
) -> dict:
    """Build sequential CME A+B scenario identically to d40c_synthetic, plus P/N/abs polarities & chain_ok."""
    n_t = 12
    rng, times, dt, r2d, pa2d, val_2d = _base_grid(n_t=n_t)
    cpa_a = 48.0
    sig_pa = 8.0
    cpa_b = 48.0 if pa_overlap == "same_pa" else 58.0
    r_start_a = 27.0
    r_start_b = 22.5
    sig_r = 2.4
    amp_a = 1.2
    amp_b = amp_a * float(b_over_a)

    vp_a = float(kms_to_px_per_sec(va_kms, RSUN))
    vp_b = float(kms_to_px_per_sec(vb_kms, RSUN))
    r_fn_a = lambda ts_v: r_start_a + vp_a * (ts_v - times[0])
    r_fn_b = lambda ts_v: r_start_b + vp_b * (ts_v - times[onset_sep])

    true_cme = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    ev_a_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    ev_b_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    stat_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    art_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    expected_k = np.zeros(n_t, dtype=int)

    for t in range(n_t):
        rc_a = r_fn_a(times[t])
        if 22.0 <= rc_a <= 122.5:
            m_pa = _adiff(PA, cpa_a) <= 2.0 * sig_pa
            m_r = np.abs(RADIUS - rc_a) <= 2.5 * sig_r
            ev_a_mask[t] |= m_pa[:, None] & m_r[None, :]
            true_cme[t] |= ev_a_mask[t]
            expected_k[t] += 1
        if t >= onset_sep:
            rc_b = r_fn_b(times[t])
            if 22.0 <= rc_b <= 122.5:
                m_pa = _adiff(PA, cpa_b) <= 2.0 * sig_pa
                m_r = np.abs(RADIUS - rc_b) <= 2.5 * sig_r
                ev_b_mask[t] |= m_pa[:, None] & m_r[None, :]
                true_cme[t] |= ev_b_mask[t]
                expected_k[t] += 1

    events_truth = [
        dict(id=1, label="A", cpa=cpa_a, sigma=sig_pa, v_true=va_kms, r_fn=r_fn_a, onset=0),
        dict(id=2, label="B", cpa=cpa_b, sigma=sig_pa, v_true=vb_kms, r_fn=r_fn_b, onset=onset_sep),
    ]
    accepted = np.ones(n_t, dtype=bool)
    first_flag = np.zeros(n_t, dtype=bool)
    first_flag[0] = True
    chain_ok = np.ones(n_t, dtype=bool)
    chain_ok[0] = False

    if input_type == "idealized_positive":
        p_pos = np.zeros((n_t, len(RADIUS), 360), dtype=np.float32)
        v_pol = np.ones((n_t, len(RADIUS), 360), dtype=bool)
        for t in range(n_t):
            rc_a = r_fn_a(times[t])
            field = np.zeros((360, len(RADIUS)), dtype=np.float64)
            if 20.0 <= rc_a <= 125.0:
                field += (6.0 * amp_a) * np.exp(-0.5 * (_adiff(PA, cpa_a) / sig_pa) ** 2)[:, None] * np.exp(-0.5 * ((RADIUS - rc_a) / sig_r) ** 2)[None, :]
            if t >= onset_sep:
                rc_b = r_fn_b(times[t])
                if 20.0 <= rc_b <= 125.0:
                    field += (6.0 * amp_b) * np.exp(-0.5 * (_adiff(PA, cpa_b) / sig_pa) ** 2)[:, None] * np.exp(-0.5 * ((RADIUS - rc_b) / sig_r) ** 2)[None, :]
            p_pos[t] = field.T.astype(np.float32)
        p_neg = np.zeros_like(p_pos)
        pna = np.stack([p_pos, p_neg, p_pos.copy()], axis=0)
        rd_pol = np.transpose(p_pos, (0, 2, 1))
        return dict(
            name=name, kind="sequential_ab_idealized", times=times, polar=pna, polar_valid=v_pol, rd_polar=rd_pol,
            accepted=accepted, first_mask=first_flag, chain_ok=chain_ok,
            true_cme=true_cme, ev_a_mask=ev_a_mask, ev_b_mask=ev_b_mask,
            stationary=stat_mask, artifact=art_mask, events=events_truth, expected_k=expected_k,
        )

    t_all = np.r_[times[0] - dt, times]
    imgs = rng.normal(0.0, 0.005, (len(t_all), IMG_SIZE, IMG_SIZE))
    for ti, ts_val in enumerate(t_all):
        rc_a = r_fn_a(ts_val)
        imgs[ti] += amp_a * np.exp(-0.5 * (_adiff(pa2d, cpa_a) / sig_pa) ** 2 - 0.5 * ((r2d - rc_a) / sig_r) ** 2)
        if ti - 1 >= onset_sep:
            rc_b = r_fn_b(ts_val)
            imgs[ti] += amp_b * np.exp(-0.5 * (_adiff(pa2d, cpa_b) / sig_pa) ** 2 - 0.5 * ((r2d - rc_b) / sig_r) ** 2)

    rd_seq = np.diff(imgs, axis=0)
    pna, v_pol, rd_pol = _preprocess_2d_all_polarities(rd_seq, val_2d)
    return dict(
        name=name, kind="sequential_ab_rd", times=times, polar=pna, polar_valid=v_pol, rd_polar=rd_pol,
        accepted=accepted, first_mask=first_flag, chain_ok=chain_ok,
        true_cme=true_cme, ev_a_mask=ev_a_mask, ev_b_mask=ev_b_mask,
        stationary=stat_mask, artifact=art_mask, events=events_truth, expected_k=expected_k,
    )


def _eval_scenario_modes(sc: dict, mode_specs: list[tuple], is_seq: bool = False, save_rep: bool = False) -> dict:
    """Evaluate selected D40-H / H0 modes end-to-end on one synthetic scenario."""
    name = sc["name"]
    kind = sc["kind"]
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
    mode_labels = [m[0] for m in mode_specs]
    mode_frames = {lbl: [] for lbl in mode_labels}
    g1_frames = []

    for i in range(n_t):
        win, _ = get_trailing_window_indices(times, i, 6.0)
        win_acc = win[accepted[win]]
        shared_c = {}
        g_res = compute_d40g_at_t(
            p_pos, p_neg, p_abs, p_val, c_fld, c_val, RADIUS, times, i, win_acc,
            VELOCITY, RSUN, bool(first_mask[i]), keep_volumes=False,
        )
        g1_frames.append(dict(valid=g_res["G1"]["valid"] & accepted[i], evidence=g_res["G1"]["evidence"], velocity=g_res["G1"]["velocity"]))
        for lbl, fam, op, sn, fb in mode_specs:
            if lbl == "H0":
                gm = g_res["G0"]
                mode_frames[lbl].append(
                    dict(valid=gm["valid"] & accepted[i], evidence=gm["evidence"], velocity=gm["velocity"], n_valid=gm["n_valid"])
                )
            else:
                hm = compute_d40h_mode_at_t(
                    p_pos, p_neg, p_val, c_fld, c_val, RADIUS, times, chain_ok, prev_idx,
                    i, win_acc, VELOCITY, RSUN, bool(first_mask[i]), fam, op, sn,
                    fallback=fb, _shared_cache=shared_c,
                )
                mode_frames[lbl].append(
                    dict(valid=hm["valid"] & accepted[i], evidence=hm["evidence"], velocity=hm["velocity"], n_valid=hm["n_valid"])
                )

    tc_arr, st_arr, ar_arr = sc["true_cme"], sc["stationary"], sc["artifact"]
    obs_rows, trk_rows, seq_rows, vel_rows = [], [], [], []

    # Velocity agreement against H0 and G1 (matched support vs common support)
    h0_frames = mode_frames.get("H0")
    for lbl in mode_labels:
        ef = mode_frames[lbl]
        for i in range(n_t):
            if not accepted[i]:
                continue
            m_cand = ef[i]["valid"] & (ef[i]["evidence"] > RESIDUAL_EPS)
            v_cand = float(np.average(ef[i]["velocity"][m_cand], weights=ef[i]["evidence"][m_cand])) if m_cand.any() else np.nan
            m_g1 = g1_frames[i]["valid"] & (g1_frames[i]["evidence"] > RESIDUAL_EPS)
            v_g1_matched = float(np.average(g1_frames[i]["velocity"][m_g1], weights=g1_frames[i]["evidence"][m_g1])) if m_g1.any() else np.nan
            v_cand_common_g1 = v_g1_common = v_cand_common_h0 = v_h0_common = np.nan
            common_g1 = m_cand & m_g1
            if common_g1.any():
                v_cand_common_g1 = float(np.average(ef[i]["velocity"][common_g1], weights=ef[i]["evidence"][common_g1]))
                v_g1_common = float(np.average(g1_frames[i]["velocity"][common_g1], weights=g1_frames[i]["evidence"][common_g1]))
            if h0_frames is not None:
                m_h0 = h0_frames[i]["valid"] & (h0_frames[i]["evidence"] > RESIDUAL_EPS)
                common_h0 = m_cand & m_h0
                if common_h0.any():
                    v_cand_common_h0 = float(np.average(ef[i]["velocity"][common_h0], weights=ef[i]["evidence"][common_h0]))
                    v_h0_common = float(np.average(h0_frames[i]["velocity"][common_h0], weights=h0_frames[i]["evidence"][common_h0]))
            vel_rows.append(
                dict(
                    name=name, kind=kind, frame=i, mode=lbl,
                    n_pos_cand=int(m_cand.sum()), n_common_g1=int(common_g1.sum()),
                    v_cand_matched=v_cand, v_g1_matched=v_g1_matched,
                    diff_matched_g1=(v_cand - v_g1_matched) if (np.isfinite(v_cand) and np.isfinite(v_g1_matched)) else np.nan,
                    v_cand_common_g1=v_cand_common_g1, v_g1_common=v_g1_common,
                    diff_common_g1=(v_cand_common_g1 - v_g1_common) if (np.isfinite(v_cand_common_g1) and np.isfinite(v_g1_common)) else np.nan,
                    v_cand_common_h0=v_cand_common_h0, v_h0_common=v_h0_common,
                    diff_common_h0=(v_cand_common_h0 - v_h0_common) if (np.isfinite(v_cand_common_h0) and np.isfinite(v_h0_common)) else np.nan,
                )
            )

    for lbl in mode_labels:
        ef = mode_frames[lbl]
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
                    name=name, kind=kind, mode=lbl, frame=i,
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

        expected_k_arr = sc.get("expected_k", np.full(n_t, len(sc["events"]), dtype=int))
        decisions, _ = _replay_tracker(frames_list, avail, PA, RADIUS, RSUN)
        tpairs = []
        k_errs = []
        for i in range(n_t):
            ev, pk, qf = fit_cache[i]
            ids = np.asarray(decisions[i]["ids"], dtype=int)
            k_errs.append(abs(len(pk) - int(expected_k_arr[i])))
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
                        if "r_fn" in e:
                            rc = e["r_fn"](times[i])
                            if not (22.0 <= rc <= 122.5):
                                continue
                            sig_e = float(e.get("sigma", 10.0))
                            em = (_adiff(PA, e["cpa"]) <= 2.0 * sig_e)[:, None] & (np.abs(RADIUS - rc) <= 8.0)[None, :]
                        else:
                            em = tc_arr[i] & (_adiff(PA, e["cpa"]) <= 24.0)[:, None]
                        fr = float(qs[em].sum() / qt)
                        if fr > 0.30 and fr > best_f:
                            best_f, mid = fr, e["id"]
                tids.append(mid)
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

        tm = truth_metrics(name, kind, lbl, tpairs)
        tm["name"] = name
        tm["mode"] = lbl
        tm["gaussian_count_mae"] = float(np.mean(k_errs)) if k_errs else np.nan
        tm["true_event_coverage"] = float(tm["covered"] / tm["truth"]) if tm["truth"] > 0 else np.nan
        trk_rows.append(tm)
        if is_seq:
            seq_rows.append(
                dict(
                    name=name, estimator=lbl,
                    total_ret=float(a_tot + b_tot + out_ret), cme_a_ret=a_tot, cme_b_ret=b_tot, outside_ret=out_ret,
                    a_ret_before_b=a_before, a_ret_at_b=a_at, a_ret_after_b=a_after,
                    b_ret_initial=b_init, b_ret_later=b_later,
                    cme_a_coverage=float(a_cov / max(a_exp, 1)), cme_b_coverage=float(b_cov / max(b_exp, 1)),
                    ab_same_track_merge=int(bool(a_ids & b_ids)),
                    true_event_coverage=tm["true_event_coverage"], wrong_tracks=tm["wrong"],
                    fragmentation=tm["fragments"], incorrect_merges=tm["merges"],
                    identity_switches=tm["id_switches"], median_latency=tm["median_latency"],
                    gaussian_count_mae=tm["gaussian_count_mae"],
                )
            )

    rep = None
    if save_rep:
        t_rep = 6 if ("art" in name or "oscillating" in name or name.startswith("adv_06") or name.startswith("adv_05")) else (8 if name.startswith("adv_") else 7)
        t_rep = min(t_rep, n_t - 1)
        rep = dict(
            rd=sc["rd_polar"][t_rep].astype(np.float32),
            p=p_pos[t_rep].T.astype(np.float32),
            n=p_neg[t_rep].T.astype(np.float32),
            c=c_fld[t_rep].T.astype(np.float32),
        )
        for lbl in mode_labels:
            rep[lbl.lower()] = mode_frames[lbl][t_rep]["evidence"].astype(np.float32)

    return dict(
        name=name, kind=kind, obs=obs_rows, trk=trk_rows, seq=seq_rows, vel=vel_rows,
        in_fp=_sha_arr(p_pos), tr_fp=_sha_arr(tc_arr), rep=rep,
        peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _worker_core(sc_name: str) -> dict:
    cfile = _SYN_CACHE / f"core_{sc_name}.pkl"
    if cfile.is_file():
        with cfile.open("rb") as f:
            return pickle.load(f)
    sc = build_d40h_adversarial_scenario(sc_name) if sc_name.startswith("adv_") else build_d40g_physical_scenario(sc_name)
    out = _eval_scenario_modes(sc, STAGE2_MODES, is_seq=False, save_rep=(sc_name in REP_SAVE_NAMES))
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
    tag = "_".join(m[0] for m in sel_modes)
    cfile = _SYN_CACHE / f"seq_{sname}__{hashlib.sha1(tag.encode()).hexdigest()[:8]}.pkl"
    if cfile.is_file():
        with cfile.open("rb") as f:
            return pickle.load(f)
    sc = build_sequential_ab_d40h(sname, ratio, sep, va, vb, pa_ov, itype)
    out = _eval_scenario_modes(sc, sel_modes, is_seq=True, save_rep=(sname in REP_SAVE_NAMES))
    for r in out["seq"]:
        r.update(dict(b_over_a=ratio, onset_sep=sep, va_kms=va, vb_kms=vb, speed_regime=sp_tag, pa_overlap=pa_ov, input_type=itype))
    _SYN_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cfile.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump(out, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, cfile)
    return out


def select_stage3_candidates(per_sc: pd.DataFrame, root: Path) -> list[str]:
    """Select <= 3 defensible new D40-H candidates for full 339-frame Stage 3 real-data evaluation."""
    stat_sc = set(STAT_CTRL_NAMES)
    cme_sc = {
        "phys_01_narrow_translating", "phys_02_thick_translating", "phys_03_expanding_cme",
        "phys_04_fading_cme", "phys_05_brightening_cme", "phys_06_seq_ab_same_pa",
        "phys_07_seq_ab_partial_pa", "phys_14_unequal_cadence", "phys_15_broken_rd_chain",
        "d40e_rd_same_event_trailing_core_low_p", "d40e_rd_decay_skewed_cme",
        "adv_05_strong_inner_stat_weak_outer", "adv_07_long_cadence_broad_cme", "adv_08_short_cadence_narrow_cme",
    }
    sing_path = root / "singleton_joint_audit.csv"
    sing_fail_ops = set()
    if sing_path.is_file():
        sdf = pd.read_csv(sing_path)
        for _, r in sdf.iterrows():
            if not bool(r["reproduced_exact"]):
                sing_fail_ops.add(f"{r['static_null']}_{r['op']}")

    agg_rows = []
    h0_stat = float(per_sc[(per_sc["mode"] == "H0") & (per_sc["name"].isin(stat_sc))]["stationary_leakage"].sum())
    for m, grp in per_sc.groupby("mode"):
        g_stat = grp[grp["name"].isin(stat_sc)]
        g_cme = grp[grp["name"].isin(cme_sc)]
        stat_sum = float(g_stat["stationary_leakage"].sum())
        art_sum = float(g_stat["artifact_leakage"].sum())
        inw_sum = float(grp[grp["name"] == "phys_16_inward_moving"]["total_ret"].sum())
        cme_ret = float(g_cme["true_cme_ret"].mean())
        cme_cov = float(g_cme["true_event_coverage"].mean())
        vel_err = float(g_cme["velocity_err_kms"].mean())
        wrong = int(grp["wrong"].sum())
        frag = int(grp["fragments"].sum())
        merges = int(grp["merges"].sum())

        singleton_ok = True
        if m.endswith("_S1"):
            singleton_ok = False
        passes_stat = (stat_sum <= 1.25 * max(h0_stat, 1.0)) and (art_sum <= 500.0) and (inw_sum <= 1800.0)
        is_strict_new = m not in ("H0",) and not m.endswith("_S1") and not m.endswith("_fb")
        score = cme_cov * 1000.0 + cme_ret * 0.02 - stat_sum * 0.05 - art_sum * 0.1 - vel_err * 0.5 - 200.0 * (wrong + merges)
        agg_rows.append(
            dict(
                mode=m, is_new_candidate=(m != "H0"), is_strict_new=is_strict_new,
                singleton_reproduced=singleton_ok, passes_controls=bool(singleton_ok and passes_stat),
                syn_cme_ret_mean=cme_ret, syn_cme_cov_mean=cme_cov, syn_cme_vel_err=vel_err,
                syn_stat_leak_sum=stat_sum, syn_art_leak_sum=art_sum, syn_inward_leak=inw_sum,
                syn_wrong_sum=wrong, syn_fragments_sum=frag, syn_merges_sum=merges,
                rank_score=score,
            )
        )
    df_cand = pd.DataFrame(agg_rows).sort_values(["passes_controls", "is_strict_new", "rank_score"], ascending=[False, False, False])
    eligible = df_cand[df_cand["is_new_candidate"] & df_cand["passes_controls"] & df_cand["is_strict_new"]]["mode"].tolist()
    shortlist = eligible[:3]
    df_cand["selected_for_stage3"] = df_cand["mode"].isin(["H0"] + shortlist)
    df_cand.to_csv(root / "candidate_selection.csv", index=False)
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

    core_names = list(D40G_SCENARIOS) + list(ADVERSARIAL_LIST)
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
        print(f"[stage2 core] verified {matched} archived D40-E scenario SHA-256 fingerprints bit-exact", flush=True)

    obs_df = pd.concat([pd.DataFrame(r["obs"]) for r in results], ignore_index=True)
    trk_df = pd.concat([pd.DataFrame(r["trk"]) for r in results], ignore_index=True)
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
    per_sc[per_sc["name"].isin(STAT_CTRL_NAMES)].to_csv(root / "stationary_control_audit.csv", index=False)
    vel_df.to_csv(root / "velocity_agreement_audit.csv", index=False)

    shortlist = select_stage3_candidates(per_sc, root)
    print(f"[stage2] shortlisted Stage 3 candidates (<=3): {shortlist}", flush=True)

    rep_arrays = {}
    for r in results:
        if r["rep"] is not None:
            for k, v in r["rep"].items():
                rep_arrays[f"{r['name']}__{k}"] = v

    if not a.skip_sweep:
        sweep_modes = [MODE_MAP["H0"]] + [MODE_MAP[m] for m in shortlist]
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
        # Join archived E0/E3/E5 from D40-E sweep for direct comparison
        if D40E_SEQ_CSV.is_file():
            e_df = pd.read_csv(D40E_SEQ_CSV)
            e_sub = e_df[e_df["estimator"].isin(["E0", "E3", "E5"])].copy()
            keep_cols = [c for c in seq_df.columns if c in e_sub.columns]
            seq_df = pd.concat([seq_df, e_sub[keep_cols]], ignore_index=True)
        seq_df.to_csv(root / "sequential_cme_sweep.csv", index=False)

        for sr in seq_results:
            if sr["rep"] is not None:
                for k, v in sr["rep"].items():
                    rep_arrays[f"{sr['name']}__{k}"] = v

    np.savez_compressed(syn / "synthetic_rep_viz.npz", pa=PA, radius=RADIUS, **rep_arrays)
    print(f"[stage2] DONE in {perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
