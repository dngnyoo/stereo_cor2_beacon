"""Synthetic evaluation suite for RET-D40-D (reusing all 127 D40-C scenarios + Section 19 targeted controls)."""
from __future__ import annotations

import argparse
import hashlib
import json
import resource
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d32_initial import fit_row
from experiments.ret_tracking.d40b_pipeline import _replay_tracker
from experiments.ret_tracking.d40b_synthetic import (
    PA,
    RADIUS,
    RSUN,
    SCENARIOS as D40B_SCENARIOS,
    _canonical_preprocess_2d,
    build_scenario as build_d40b_scenario,
    truth_metrics,
)
from experiments.ret_tracking.d40c_static import compute_local_onset_at_t
from experiments.ret_tracking.d40c_synthetic import (
    IMG_SIZE,
    _adiff,
    _base_grid,
    build_d40c_extra_scenario,
    build_sequential_ab_scenario,
)
from experiments.ret_tracking.d40d_pipeline import OUT
from experiments.ret_tracking.d40d_static import (
    EVIDENCE_MODES,
    PRIMARY_MODES,
    RESIDUAL_EPS,
    compute_d4_onset_field,
    compute_d40d_volumes_at_t,
    select_d40d_velocity_map,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY


def _sha_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()[:16]


def build_d40d_targeted_scenario(name: str) -> dict:
    """Section 19 targeted temporal-support and N_valid-vs-N_signal controls."""
    n_t = 12
    rng, times, dt, r2d, pa2d, val_2d = _base_grid(n_t=n_t)
    if name == "d40d_cme_unequal_cadence":
        deltas_min = np.array([15, 40, 12, 50, 18, 35, 24, 48, 15, 30, 22], dtype=np.float64)
        times = np.r_[0.0, np.cumsum(deltas_min) * 60.0]

    t_all = np.r_[times[0] - dt, times]
    imgs = rng.normal(0.0, 0.005, (len(t_all), IMG_SIZE, IMG_SIZE))
    true_cme = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    stat_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    art_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    expected_k = np.zeros(n_t, dtype=int)
    events_truth = []

    def blob2d(pa0, sig_pa, r0, sig_r, amp=1.0):
        return amp * np.exp(-0.5 * (_adiff(pa2d, pa0) / sig_pa) ** 2 - 0.5 * ((r2d - r0) / sig_r) ** 2)

    def add_moving(cpa, sig_pa, r0, v_kms, sig_r, amp, onset_idx=0, val_frames_mask=None):
        vp = float(kms_to_px_per_sec(v_kms, RSUN))
        r_fn = lambda ts_v: r0 + vp * (ts_v - times[onset_idx])
        for ti, ts_val in enumerate(t_all):
            if ti - 1 < onset_idx and ti < onset_idx:
                continue
            rc = r_fn(ts_val)
            imgs[ti] += blob2d(cpa, sig_pa, rc, sig_r, amp)
        for t in range(n_t):
            if t < onset_idx or (val_frames_mask is not None and not val_frames_mask[t]):
                continue
            rc_t = r_fn(times[t])
            if 22.0 <= rc_t <= 122.5:
                m_pa = _adiff(PA, cpa) <= 2.0 * sig_pa
                m_r = np.abs(RADIUS - rc_t) <= 2.5 * sig_r
                true_cme[t] |= m_pa[:, None] & m_r[None, :]
                expected_k[t] += 1
        events_truth.append(dict(id=len(events_truth) + 1, cpa=cpa, sigma=sig_pa, v_true=v_kms, r_fn=r_fn, onset=onset_idx))

    if name == "d40d_artifact_1frame_1valid":
        # Bright artifact at frame 6 near inner edge + earlier masked invalid so n_valid==1 on high-speed paths
        imgs[7] += blob2d(50.0, 5.0, 26.0, 2.5, amp=3.8)
        val_2d[:6] = False
        art_mask[6] |= (_adiff(PA, 50.0) <= 12.0)[:, None] & (np.abs(RADIUS - 26.0) <= 7.0)[None, :]
    elif name == "d40d_artifact_1frame_3valid":
        # Single-frame bright artifact at r=56 where trajectories have >=3 valid zero samples & 1 nonzero (N_valid>=3, N_pos=1, N_signal=1)
        imgs[7] += blob2d(50.0, 5.0, 56.0, 2.5, amp=3.8)
        art_mask[6] |= (_adiff(PA, 50.0) <= 12.0)[:, None] & (np.abs(RADIUS - 56.0) <= 7.0)[None, :]
    elif name == "d40d_artifact_2frame":
        for ti in (6, 7):
            imgs[ti] += blob2d(58.0, 4.5, 52.0, 2.6, amp=3.4)
        art_mask[5:8] |= (_adiff(PA, 58.0) <= 11.0)[:, None] & (np.abs(RADIUS - 52.0) <= 7.0)[None, :]
    elif name == "d40d_stationary_intermittent":
        for ti in (2, 3, 6, 7, 10, 11):
            imgs[ti] += blob2d(50.0, 6.0, 46.0, 2.8, amp=2.2)
        stat_mask[:] |= (_adiff(PA, 50.0) <= 14.0)[:, None] & (np.abs(RADIUS - 46.0) <= 7.0)[None, :]
    elif name == "d40d_stationary_sudden_step":
        for ti in range(len(t_all)):
            amp = 2.8 if ti >= 6 else 0.7
            imgs[ti] += blob2d(50.0, 6.5, 44.0, 2.8, amp=amp)
        stat_mask[:] |= (_adiff(PA, 50.0) <= 14.0)[:, None] & (np.abs(RADIUS - 44.0) <= 7.0)[None, :]
    elif name == "d40d_stationary_persistent_noise":
        for ti in range(len(t_all)):
            amp = 1.6 * (1.0 + 0.30 * np.sin(0.8 * ti))
            imgs[ti] += blob2d(75.0, 4.5, 50.0, 14.0, amp=amp)
        stat_mask[:] |= (_adiff(PA, 75.0) <= 10.0)[:, None] & ((RADIUS >= 24.0) & (RADIUS <= 80.0))[None, :]
    elif name == "d40d_cme_inner_emergence":
        add_moving(46.0, 9.0, 21.0, 460.0, 2.3, 1.8, onset_idx=3)
    elif name == "d40d_cme_2supported":
        # Genuine CME with valid mask restricted to frames 5 & 6 (2 outward supported samples at t=6)
        add_moving(46.0, 9.0, 32.0, 440.0, 2.4, 1.8, onset_idx=0)
        val_2d[:5] = False
        val_2d[7:] = False
    elif name == "d40d_cme_3supported":
        add_moving(46.0, 9.0, 32.0, 440.0, 2.4, 1.8, onset_idx=0)
        val_2d[:4] = False
        val_2d[7:] = False
    elif name == "d40d_cme_fast_fov_truncated":
        add_moving(46.0, 9.0, 25.0, 1200.0, 2.5, 1.8, onset_idx=2)
    elif name == "d40d_cme_outer_weak_tail_inner_hist":
        # Strong historical inner bright peak + weak outer tail (N_valid=4, N_signal ~ 1.4-1.8)
        for ti in range(len(t_all)):
            if ti <= 6:
                imgs[ti] += blob2d(50.0, 8.0, 28.0 + 3.5 * ti, 2.3, amp=3.2)
            else:
                imgs[ti] += blob2d(50.0, 8.0, 28.0 + 3.5 * ti, 2.5, amp=0.55)
        for t in range(n_t):
            rc_t = 28.0 + 3.5 * (t + 1)
            if 22.0 <= rc_t <= 122.5:
                true_cme[t] |= (_adiff(PA, 50.0) <= 16.0)[:, None] & (np.abs(RADIUS - rc_t) <= 6.5)[None, :]
                expected_k[t] += 1
        events_truth.append(dict(id=1, label="single", cpa=50.0, sigma=8.0, v_true=360.0, r_fn=lambda tv: 31.5 + 3.5 * (tv / dt), onset=0))
    elif name == "d40d_cme_1missing_obs":
        add_moving(46.0, 9.0, 30.0, 420.0, 2.4, 1.8, onset_idx=0)
        val_2d[5] = False
    elif name == "d40d_cme_unequal_cadence":
        add_moving(46.0, 9.0, 30.0, 440.0, 2.4, 1.8, onset_idx=0)
    else:
        raise ValueError(name)

    rd_seq = np.diff(imgs, axis=0)
    p_pol, v_pol = _canonical_preprocess_2d(rd_seq, val_2d)
    return dict(
        name=name, kind="d40d_targeted", times=times, polar=p_pol, polar_valid=v_pol,
        true_cme=true_cme, stationary=stat_mask, artifact=art_mask,
        events=events_truth, expected_k=expected_k,
    )


def _run_scenario(sc: dict, is_seq: bool = False, save_rep: bool = False) -> dict:
    times = sc["times"]
    p_pol = sc["polar"]
    v_pol = sc["polar_valid"]
    n_t = len(times)
    utc_ns = (times * 1e9).astype(np.int64) + 1_600_000_000_000_000_000

    per_mode_sel = {m: [] for m in EVIDENCE_MODES}
    d4_ons_list = []
    shared_geo = {}
    t_shared = t_sel = t_d4 = 0.0
    rep_vol = rep_ons = rep_d4 = None

    for i in range(n_t):
        is_first = bool(i == 0)
        win, _ = get_trailing_window_indices(times, i, 6.0)
        t0 = perf_counter()
        vol = compute_d40d_volumes_at_t(p_pol, v_pol, RADIUS, times, i, win, VELOCITY, RSUN, 3.0, _shared_geometry=shared_geo)
        ons = compute_local_onset_at_t(p_pol, v_pol, times, i, win, is_first, 3.0)
        t_shared += perf_counter() - t0

        t1 = perf_counter()
        for m in EVIDENCE_MODES:
            per_mode_sel[m].append(select_d40d_velocity_map(vol, m, v_pol[i].T, VELOCITY, ons["coeff_c2s"], is_first))
        t_sel += perf_counter() - t1

        t2 = perf_counter()
        d4o = compute_d4_onset_field(vol, v_pol[i].T, VELOCITY, ons["coeff_c2s"], is_first)
        t_d4 += perf_counter() - t2
        d4_ons_list.append(d4o)
        if save_rep and i == 7:
            rep_vol = vol
            rep_ons = ons
            rep_d4 = d4o

    obs_rows, trk_rows, seq_rows = [], [], []
    name, kind = sc["name"], sc["kind"]
    true_cme = sc["true_cme"]
    stat = sc["stationary"]
    art = sc["artifact"]

    d2_cache = {}
    for m in EVIDENCE_MODES:
        sels = per_mode_sel[m]
        frames_list = []
        avail = np.zeros(n_t, dtype=bool)
        fit_cache = []
        for i in range(n_t):
            sel = sels[i]
            pub = sel["valid"]
            ev = np.where(pub, np.nan_to_num(sel["evidence"], nan=0.0), 0.0)
            y = np.where(pub.any(axis=1), ev.sum(axis=1), 0.0)
            fit = fit_row(y, PA, cut=100)
            pk = np.asarray(fit["parameters"], float).reshape(-1, 3)[np.asarray(fit["keep"], bool)]
            w, _, _ = partition(pk, float(fit["background"]), y, PA)
            q_field = w[:, :, None] * ev
            frames_list.append(Frame(i, int(utc_ns[i]), pk, q_field, pub))
            avail[i] = bool(pub.any())
            fit_cache.append((ev, pub, sel, pk, q_field))

        decisions, _ = _replay_tracker(frames_list, avail, PA, RADIUS, RSUN)
        truth_pairs, k_errs = [], []

        a_before = a_at = a_after = b_init = b_later = out_ret = a_tot = b_tot = 0.0
        a_ids, b_ids = set(), set()
        a_cov = b_cov = a_exp = b_exp = 0
        nsig_vals = []

        for i in range(n_t):
            ev, pub, sel, pk, q_field = fit_cache[i]
            ids = np.asarray(decisions[i]["ids"], dtype=int)
            k_errs.append(abs(len(pk) - int(sc["expected_k"][i])))
            ev_total = float(ev.sum())
            tc = true_cme[i]
            true_ret = float(ev[tc].sum())
            stat_unmasked = float(ev[stat[i]].sum())
            art_unmasked = float(ev[art[i]].sum())
            pos_m = pub & (ev > RESIDUAL_EPS)
            if pos_m.any() and np.isfinite(sel["n_signal"][pos_m]).any():
                nsig_vals.append(float(np.nanmean(sel["n_signal"][pos_m])))

            obs_rows.append(
                dict(
                    name=name, kind=kind, estimator=m, frame=i,
                    total_ret=ev_total, true_cme_ret=true_ret,
                    concentration_in_truth=float(true_ret / ev_total) if ev_total > 0 else np.nan,
                    outside_truth_leakage=float(ev[~tc].sum()),
                    stationary_leakage=stat_unmasked,
                    artifact_leakage=art_unmasked,
                    single_sample_ret=float(ev[pub & (sel["n_valid"] == 1)].sum()),
                    two_sample_ret=float(ev[pub & (sel["n_valid"] == 2)].sum()),
                    three_plus_ret=float(ev[pub & (sel["n_valid"] >= 3)].sum()),
                    meaningful_pos_cells=int(pos_m.sum()),
                    gaussian_count=len(pk), expected_count=int(sc["expected_k"][i]),
                    mean_n_signal=float(np.nanmean(sel["n_signal"][pos_m])) if pos_m.any() and np.isfinite(sel["n_signal"][pos_m]).any() else np.nan,
                    mean_lfrac=float(np.nanmean(sel["largest_contrib_frac"][pos_m])) if pos_m.any() and np.isfinite(sel["largest_contrib_frac"][pos_m]).any() else np.nan,
                )
            )

            true_ids = []
            for slot in range(len(pk)):
                q_s = q_field[slot]
                q_tot = float(q_s.sum())
                matched_id = 0
                if q_tot > 0:
                    best_f = 0.0
                    for e in sc["events"]:
                        if i < e["onset"]:
                            continue
                        rc_e = e["r_fn"](times[i])
                        if not (22.0 <= rc_e <= 122.5):
                            continue
                        em = (_adiff(PA, e["cpa"]) <= 2.0 * e["sigma"])[:, None] & (np.abs(RADIUS - rc_e) <= 6.0)[None, :]
                        frac = float(q_s[em].sum() / q_tot)
                        if frac > 0.35 and frac > best_f:
                            best_f = frac
                            matched_id = e["id"]
                true_ids.append(matched_id)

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
                    if any(tt == 1 and tp > 0 for tt, tp in zip(true_ids, ids.tolist())):
                        a_cov += 1
                if mb.any():
                    b_exp += 1
                    if any(tt == 2 and tp > 0 for tt, tp in zip(true_ids, ids.tolist())):
                        b_cov += 1
                for tt, tp in zip(true_ids, ids.tolist()):
                    if tp > 0:
                        if tt == 1:
                            a_ids.add(int(tp))
                        elif tt == 2:
                            b_ids.add(int(tp))

            for tt, tp in zip(true_ids, ids.tolist()):
                truth_pairs.append((int(utc_ns[i]), int(tt), int(tp)))

        tm = truth_metrics(name, kind, m, truth_pairs)
        tm["name"] = name
        tm["estimator"] = m
        tm["wrong_tracks"] = tm["wrong"]
        tm["false_births"] = tm["wrong"]
        tm["incorrect_merges"] = tm["merges"]
        tm["fragmentation"] = tm["fragments"]
        tm["identity_switches"] = tm["id_switches"]
        tm["true_event_coverage"] = float(tm["covered"] / tm["truth"]) if tm["truth"] > 0 else np.nan
        tm["gaussian_count_mae"] = float(np.mean(k_errs))
        trk_rows.append(tm)

        if m == "D2":
            # Store exact D2 cache so D4 authoritative copy needs no rerun!
            d2_obs = [dict(r, estimator="D4") for r in obs_rows[-n_t:]]
            d2_tm = dict(tm, estimator="D4", method="D4")
            d4_on_tot = float(sum(x["e_onset"][sc["polar_valid"][ii].T].sum() for ii, x in enumerate(d4_ons_list)))
            d2_obs[0]["d4_e_onset_total"] = d4_on_tot
            d2_cache["obs"] = d2_obs
            d2_cache["tm"] = d2_tm

        if is_seq:
            seq_row = dict(
                name=name, estimator=m,
                total_ret=float(a_tot + b_tot + out_ret),
                cme_a_ret=a_tot, cme_b_ret=b_tot, outside_ret=out_ret,
                a_ret_before_b=a_before, a_ret_at_b=a_at, a_ret_after_b=a_after,
                b_ret_initial=b_init, b_ret_later=b_later,
                cme_a_coverage=float(a_cov / max(a_exp, 1)),
                cme_b_coverage=float(b_cov / max(b_exp, 1)),
                ab_same_track_merge=int(bool(a_ids & b_ids)),
                true_event_coverage=tm["true_event_coverage"],
                wrong_tracks=tm["wrong"], fragmentation=tm["fragments"],
                incorrect_merges=tm["merges"], identity_switches=tm["id_switches"],
                median_latency=tm["median_latency"], gaussian_count_mae=tm["gaussian_count_mae"],
                mean_n_signal=float(np.mean(nsig_vals)) if nsig_vals else np.nan,
            )
            seq_rows.append(seq_row)
            if m == "D2":
                seq_rows.append(dict(seq_row, estimator="D4"))

    obs_rows.extend(d2_cache["obs"])
    trk_rows.append(d2_cache["tm"])

    rep = None
    if save_rep and rep_vol is not None:
        rep = dict(
            input_pa_r=p_pol[7].T.astype(np.float32),
            eta=rep_ons["eta"].astype(np.float32),
            e_onset=rep_d4["e_onset"].astype(np.float32),
            d0=per_mode_sel["D0"][7]["evidence"].astype(np.float32),
            d1=per_mode_sel["D1"][7]["evidence"].astype(np.float32),
            d2=per_mode_sel["D2"][7]["evidence"].astype(np.float32),
            d3=per_mode_sel["D3"][7]["evidence"].astype(np.float32),
            d2_nsig=per_mode_sel["D2"][7]["n_signal"].astype(np.float32),
        )

    return dict(
        obs=obs_rows, trk=trk_rows, seq=seq_rows,
        shared_s=t_shared, sel_s=t_sel, d4_s=t_d4, rep=rep,
        in_fp=_sha_arr(p_pol), tr_fp=_sha_arr(true_cme),
    )


def _worker_sweep(spec):
    ratio, sep, va, vb, sp_tag, pa_ov, itype = spec
    sname = f"seq_ba{ratio:g}_sep{sep}_{sp_tag}_{pa_ov}_{'rd' if itype == 'end_to_end_RD' else 'pos'}"
    sc = build_sequential_ab_scenario(sname, ratio, sep, va, vb, pa_ov, itype)
    res = _run_scenario(sc, is_seq=True, save_rep=(sname == "seq_ba4_sep2_same_400_400_same_pa_rd"))
    for r in res["seq"]:
        r.update(dict(b_over_a=ratio, onset_sep=sep, va_kms=va, vb_kms=vb, speed_regime=sp_tag, pa_overlap=pa_ov, input_type=itype))
    man = dict(name=sname, suite="sequential_ab_96", kind=sc["kind"], b_over_a=ratio, onset_sep=sep, va_kms=va, vb_kms=vb, speed_regime=sp_tag, pa_overlap=pa_ov, input_type=itype, input_fingerprint=res["in_fp"], truth_fingerprint=res["tr_fp"])
    return sname, res, man


def _worker_other(spec):
    src, sname, kind, arg = spec
    if src == "d40b":
        sc = build_d40b_scenario(sname, arg)
    elif src == "seq":
        sc = build_sequential_ab_scenario(sname, *arg)
    elif src == "d40c_extra":
        sc = build_d40c_extra_scenario(sname, arg)
    else:
        sc = build_d40d_targeted_scenario(sname)
    save_r = sname in ("same_event_bright_trailing_core", "d40d_artifact_1frame_3valid", "d40d_cme_outer_weak_tail_inner_hist")
    res = _run_scenario(sc, is_seq=False, save_rep=save_r)
    for row in res["obs"]:
        row["kind"] = kind
    for row in res["trk"]:
        row["kind"] = kind
    man = dict(name=sname, suite=kind, kind=kind, b_over_a=np.nan, onset_sep=np.nan, va_kms=np.nan, vb_kms=np.nan, speed_regime="", pa_overlap="", input_type=src, input_fingerprint=res["in_fp"], truth_fingerprint=res["tr_fp"])
    return sname, res, man


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()

    t_start = perf_counter()
    loc = OUT / a.run_id / "synthetic"
    loc.mkdir(parents=True, exist_ok=True)

    # Exact 96 sequential scenarios (verified D40-C manifest)
    sweep_specs = []
    for ratio in (0.5, 1.0, 2.0, 4.0):
        for sep in (1, 2, 3, 4):
            for va, vb, sp_tag in ((400.0, 400.0, "same_400_400"), (360.0, 720.0, "fast_b_360_720")):
                for pa_ov in ("same_pa", "partial_pa"):
                    sweep_specs.append((ratio, sep, va, vb, sp_tag, pa_ov, "end_to_end_RD"))
            sweep_specs.append((ratio, sep, 600.0, 300.0, "slow_b_600_300", "same_pa", "end_to_end_RD"))
            sweep_specs.append((ratio, sep, 400.0, 400.0, "same_400_400", "same_pa", "idealized_positive"))

    # 31 D40-C control specs + 13 additional Section 19 targeted temporal-support controls
    other_specs = [("d40b", n, f"d40b_{k}", k) for n, k in D40B_SCENARIOS]
    other_specs.extend([
        ("seq", "seq_ab_rep_equal", "sequential_ab", (1.0, 2, 400.0, 400.0, "same_pa", "end_to_end_RD")),
        ("seq", "seq_ab_rep_bright_b", "sequential_ab", (4.0, 2, 400.0, 400.0, "same_pa", "end_to_end_RD")),
        ("seq", "seq_ab_rep_fast_b", "sequential_ab", (2.0, 2, 360.0, 720.0, "partial_pa", "end_to_end_RD")),
        ("d40c_extra", "same_event_bright_trailing_core", "same_event_substructure", "same_event_bright_trailing_core"),
        ("d40c_extra", "same_event_two_substructures", "same_event_substructure", "same_event_two_substructures"),
        ("d40c_extra", "fluctuating_stationary_onset", "d40c_stationary", "fluctuating_stationary_onset"),
        ("d40c_extra", "streamer_step_increase", "d40c_stationary", "streamer_step_increase"),
        ("d40c_extra", "transient_glint_multi_frame", "d40c_artifact", "transient_glint_multi_frame"),
        ("d40c_extra", "crossing_features_stationary_cme", "d40c_crossing", "crossing_features_stationary_cme"),
        ("d40c_extra", "diffuse_cme_slow_onset", "d40c_diffuse", "diffuse_cme_slow_onset"),
        ("d40c_extra", "stationary_radial_smear_edge", "d40c_smear", "stationary_radial_smear_edge"),
    ])
    for tname in (
        "d40d_artifact_1frame_1valid",
        "d40d_artifact_1frame_3valid",
        "d40d_artifact_2frame",
        "d40d_stationary_intermittent",
        "d40d_stationary_sudden_step",
        "d40d_stationary_persistent_noise",
        "d40d_cme_inner_emergence",
        "d40d_cme_2supported",
        "d40d_cme_3supported",
        "d40d_cme_fast_fov_truncated",
        "d40d_cme_outer_weak_tail_inner_hist",
        "d40d_cme_1missing_obs",
        "d40d_cme_unequal_cadence",
    ):
        other_specs.append(("d40d", tname, "d40d_targeted", tname))

    seq_rows, obs_all, trk_all, man_rows = [], [], [], []
    rep_save = {}
    sh_s = sel_s = d4_s = 0.0

    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for idx, (sname, res, man) in enumerate(pool.map(_worker_sweep, sweep_specs), 1):
            seq_rows.extend(res["seq"])
            man_rows.append(man)
            sh_s += res["shared_s"]
            sel_s += res["sel_s"]
            d4_s += res["d4_s"]
            if res["rep"] is not None:
                for k, v in res["rep"].items():
                    rep_save[f"{sname}__{k}"] = v
            if idx % 24 == 0 or idx == len(sweep_specs):
                print(f"[synthetic] sweep {idx}/{len(sweep_specs)} ({perf_counter()-t_start:.1f}s)", flush=True)

        for sname, res, man in pool.map(_worker_other, other_specs):
            obs_all.extend(res["obs"])
            trk_all.extend(res["trk"])
            man_rows.append(man)
            sh_s += res["shared_s"]
            sel_s += res["sel_s"]
            d4_s += res["d4_s"]
            if res["rep"] is not None:
                for k, v in res["rep"].items():
                    rep_save[f"{sname}__{k}"] = v

    pd.DataFrame(seq_rows).to_csv(loc / "sequential_cme_sweep.csv", index=False)
    df_obs = pd.DataFrame(obs_all)
    df_trk = pd.DataFrame(trk_all)
    df_obs.to_csv(loc / "synthetic_metrics.csv", index=False)
    df_trk.to_csv(loc / "synthetic_tracking_metrics.csv", index=False)
    pd.DataFrame(man_rows).to_csv(loc.parent / "synthetic_manifest_audit.csv", index=False)
    np.savez_compressed(loc / "synthetic_rep_viz.npz", pa=PA, radius=RADIUS, **rep_save)

    sum_obs = df_obs.groupby(["kind", "estimator"], as_index=False).agg(
        total_ret=("total_ret", "sum"),
        true_cme_ret=("true_cme_ret", "sum"),
        mean_concentration=("concentration_in_truth", "mean"),
        stationary_leakage=("stationary_leakage", "sum"),
        artifact_leakage=("artifact_leakage", "sum"),
        outside_truth_leakage=("outside_truth_leakage", "sum"),
        single_sample_ret=("single_sample_ret", "sum"),
        two_sample_ret=("two_sample_ret", "sum"),
        three_plus_ret=("three_plus_ret", "sum"),
        mean_n_signal=("mean_n_signal", "mean"),
    )
    sum_trk = df_trk.groupby(["kind", "estimator"], as_index=False).agg(
        wrong_tracks=("wrong_tracks", "sum"),
        false_births=("false_births", "sum"),
        identity_switches=("identity_switches", "sum"),
        fragmentation=("fragmentation", "sum"),
        incorrect_merges=("incorrect_merges", "sum"),
        true_event_coverage=("true_event_coverage", "mean"),
        gaussian_count_mae=("gaussian_count_mae", "mean"),
    )
    sum_obs.merge(sum_trk, on=["kind", "estimator"]).to_csv(loc / "synthetic_summary.csv", index=False)

    rt = dict(
        seconds=perf_counter() - t_start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
        sweep_scenarios=len(sweep_specs),
        control_scenarios=len(other_specs),
        batch_shared_volume_s=sh_s,
        batch_mode_select_s=sel_s,
        batch_d4_onset_s=d4_s,
        estimated_standalone_4mode_s=sh_s * 4.0 + sel_s + d4_s,
    )
    (loc / "runtime.json").write_text(json.dumps(rt, indent=2) + "\n")
    print(f"[synthetic] complete in {rt['seconds']:.2f}s ({len(sweep_specs)}+{len(other_specs)} scenarios)", flush=True)


if __name__ == "__main__":
    main()
