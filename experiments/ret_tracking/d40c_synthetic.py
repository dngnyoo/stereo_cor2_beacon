"""Synthetic ablation suite for RET-D40-C (sequential CMEs, same-event controls, D40-B controls)."""
from __future__ import annotations

import argparse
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
    SX,
    SY,
    _canonical_preprocess_2d,
    build_scenario as build_d40b_scenario,
    truth_metrics,
)
from experiments.ret_tracking.d40c_pipeline import OUT
from experiments.ret_tracking.d40c_static import (
    PRIMARY_MODES,
    compute_d40c_volumes_at_t,
    compute_local_onset_at_t,
    select_mode_velocity_map,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

SECONDARY_MODES = ("UWM", "C2-H_0.25", "C2-H_0.50", "C2-H_0.75")
IMG_SIZE = 256


def _base_grid(n_t: int = 12, dt: float = 24.0 * 60.0):
    rng = np.random.default_rng(20261204)
    times = np.arange(n_t, dtype=np.float64) * dt
    yy, xx = np.mgrid[0:IMG_SIZE, 0:IMG_SIZE]
    dx = xx - SX
    dy = yy - SY
    r2d = np.hypot(dx, dy)
    pa2d = (np.degrees(np.arctan2(-dx, dy)) + 360.0) % 360.0
    val_2d = np.ones((n_t, IMG_SIZE, IMG_SIZE), dtype=bool)
    val_2d[:, (r2d < 20.0) | (r2d > 125.0)] = False
    return rng, times, dt, r2d, pa2d, val_2d


def _adiff(a, b):
    return np.abs((a - b + 180.0) % 360.0 - 180.0)


def build_sequential_ab_scenario(
    name: str,
    b_over_a: float,
    onset_sep: int,
    va_kms: float,
    vb_kms: float,
    pa_overlap: str,
    input_type: str = "end_to_end_RD",
) -> dict:
    """Construct controlled two-CME sequential scenario A then B."""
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

    if input_type == "idealized_positive":
        p_pol = np.zeros((n_t, len(RADIUS), 360), dtype=np.float32)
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
            p_pol[t] = field.T.astype(np.float32)
        return dict(
            name=name, kind="sequential_ab_idealized", times=times, polar=p_pol, polar_valid=v_pol,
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
    p_pol, v_pol = _canonical_preprocess_2d(rd_seq, val_2d)
    return dict(
        name=name, kind="sequential_ab_rd", times=times, polar=p_pol, polar_valid=v_pol,
        true_cme=true_cme, ev_a_mask=ev_a_mask, ev_b_mask=ev_b_mask,
        stationary=stat_mask, artifact=art_mask, events=events_truth, expected_k=expected_k,
    )


def build_d40c_extra_scenario(name: str, kind: str) -> dict:
    """Build Section 25 same-event substructure & non-CME artifact/stationary controls."""
    n_t = 12
    rng, times, dt, r2d, pa2d, val_2d = _base_grid(n_t=n_t)
    t_all = np.r_[times[0] - dt, times]
    imgs = rng.normal(0.0, 0.005, (len(t_all), IMG_SIZE, IMG_SIZE))

    true_cme = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    stat_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    art_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    expected_k = np.zeros(n_t, dtype=int)
    events_truth = []

    def blob2d(pa0, sig_pa, r0, sig_r, amp=1.0):
        return amp * np.exp(-0.5 * (_adiff(pa2d, pa0) / sig_pa) ** 2 - 0.5 * ((r2d - r0) / sig_r) ** 2)

    def add_moving(cpa, sig_pa, r0, v_kms, sig_r, amp, offset_blobs=None):
        vp = float(kms_to_px_per_sec(v_kms, RSUN))
        r_fn = lambda ts_v: r0 + vp * (ts_v - times[0])
        for ti, ts_val in enumerate(t_all):
            rc = r_fn(ts_val)
            imgs[ti] += blob2d(cpa, sig_pa, rc, sig_r, amp)
            if offset_blobs:
                for dpa, dr, sr, a2 in offset_blobs:
                    imgs[ti] += blob2d(cpa + dpa, sig_pa * 0.9, rc + dr, sr, a2)
        for t in range(n_t):
            rc_t = r_fn(times[t])
            if 22.0 <= rc_t <= 122.5:
                m_pa = _adiff(PA, cpa) <= 2.2 * sig_pa
                r_lo = rc_t - (14.0 if offset_blobs else 2.5 * sig_r)
                r_hi = rc_t + 2.5 * sig_r
                true_cme[t] |= m_pa[:, None] & ((RADIUS >= r_lo) & (RADIUS <= r_hi))[None, :]
                expected_k[t] += 1
        events_truth.append(dict(id=len(events_truth) + 1, label="single", cpa=cpa, sigma=sig_pa, v_true=v_kms, r_fn=r_fn, onset=0))

    if name == "same_event_bright_trailing_core":
        # One physical CME: weaker outer front + much brighter trailing substructure 8 px behind at same velocity
        add_moving(48.0, 9.0, 36.0, 420.0, 2.2, 0.9, offset_blobs=[(0.0, -8.0, 2.4, 2.4)])
    elif name == "same_event_two_substructures":
        # One physical CME with two laterally/radially staggered knots in the same event
        add_moving(50.0, 10.0, 35.0, 400.0, 2.3, 1.4, offset_blobs=[(3.0, -6.5, 2.5, 1.9)])
    elif name == "fluctuating_stationary_onset":
        # Stationary feature whose brightness abruptly spikes in mid-sequence
        for ti in range(len(t_all)):
            boost = 2.6 if ti >= 6 else (1.0 + 0.25 * np.sin(1.2 * ti))
            imgs[ti] += blob2d(50.0, 7.0, 44.0, 2.8, amp=1.3 * boost)
        stat_mask[:] |= (_adiff(PA, 50.0) <= 15.0)[:, None] & (np.abs(RADIUS - 44.0) <= 7.0)[None, :]
    elif name == "streamer_step_increase":
        for ti in range(len(t_all)):
            amp = 2.5 if ti >= 5 else 0.7
            imgs[ti] += amp * np.exp(-0.5 * (_adiff(pa2d, 74.0) / 4.0) ** 2) * np.exp(-0.5 * ((r2d - 52.0) / 18.0) ** 2)
        stat_mask[:] |= (_adiff(PA, 74.0) <= 9.0)[:, None] & ((RADIUS >= 24.0) & (RADIUS <= 88.0))[None, :]
    elif name == "transient_glint_multi_frame":
        # 2-frame stationary bright artifact at fixed radius
        for ti in (5, 6):
            imgs[ti] += blob2d(62.0, 4.5, 50.0, 2.8, amp=3.5)
        art_mask[4:7] |= (_adiff(PA, 62.0) <= 11.0)[:, None] & (np.abs(RADIUS - 50.0) <= 7.0)[None, :]
    elif name == "crossing_features_stationary_cme":
        # Outward CME crossing a bright stationary streamer plus second CME at adjacent PA
        for ti in range(len(t_all)):
            imgs[ti] += (1.0 + 0.2 * np.sin(0.9 * ti)) * 2.4 * np.exp(-0.5 * (_adiff(pa2d, 52.0) / 4.5) ** 2 - 0.5 * ((r2d - 48.0) / 3.0) ** 2)
        stat_mask[:] |= (_adiff(PA, 52.0) <= 9.0)[:, None] & (np.abs(RADIUS - 48.0) <= 6.5)[None, :]
        add_moving(46.0, 8.5, 29.0, 460.0, 2.3, 1.4)
    elif name == "diffuse_cme_slow_onset":
        add_moving(46.0, 16.0, 30.0, 320.0, 4.0, 1.1)
    elif name == "stationary_radial_smear_edge":
        for ti in range(len(t_all)):
            imgs[ti] += (1.0 + 0.35 * np.cos(0.8 * ti)) * blob2d(50.0, 6.0, 28.0, 2.5, amp=2.8)
        stat_mask[:] |= (_adiff(PA, 50.0) <= 14.0)[:, None] & ((RADIUS >= 22.0) & (RADIUS <= 42.0))[None, :]
    else:
        raise ValueError(name)

    rd_seq = np.diff(imgs, axis=0)
    p_pol, v_pol = _canonical_preprocess_2d(rd_seq, val_2d)
    return dict(
        name=name, kind=kind, times=times, polar=p_pol, polar_valid=v_pol,
        true_cme=true_cme, stationary=stat_mask, artifact=art_mask,
        events=events_truth, expected_k=expected_k,
    )


def _run_scenario(sc: dict, modes: tuple[str, ...], track_ab: bool = False) -> tuple[list[dict], list[dict], list[dict], dict]:
    """Run all requested modes cleanly through evidence -> F3 -> O2 -> C2/S2 on a scenario."""
    times = sc["times"]
    p_pol = sc["polar"]
    v_pol = sc["polar_valid"]
    n_t = len(times)
    utc_ns = (times * 1e9).astype(np.int64) + 1_600_000_000_000_000_000

    per_mode_sel = {m: [] for m in modes}
    shared_geo = {}
    t_shared = 0.0
    t_sel = 0.0
    t_onset = 0.0
    rep_vols = []
    rep_ons = []

    for i in range(n_t):
        win, _ = get_trailing_window_indices(times, i, 6.0)
        t0 = perf_counter()
        vol = compute_d40c_volumes_at_t(p_pol, v_pol, RADIUS, times, i, win, VELOCITY, RSUN, 3.0, _shared_geometry=shared_geo)
        t_shared += perf_counter() - t0
        t1 = perf_counter()
        ons = compute_local_onset_at_t(p_pol, v_pol, times, i, win, bool(i == 0), 3.0)
        t_onset += perf_counter() - t1

        if i == 7:
            rep_vols.append(vol)
            rep_ons.append(ons)

        t2 = perf_counter()
        coeff_b2 = 0.5 if i == 0 else 1.0
        for m in modes:
            if m in ("C2-S", "C3-A", "C3-B"):
                c_use = ons["coeff_c2s"]
                m_base = m
            elif m == "C2-H_0.25":
                c_use = ons["coeff_c2h_025"]
                m_base = "C2-H"
            elif m == "C2-H_0.50":
                c_use = ons["coeff_c2h_050"]
                m_base = "C2-H"
            elif m == "C2-H_0.75":
                c_use = ons["coeff_c2h_075"]
                m_base = "C2-H"
            else:
                c_use = coeff_b2
                m_base = m
            per_mode_sel[m].append(select_mode_velocity_map(vol, m_base, v_pol[i].T, VELOCITY, c_use))
        t_sel += perf_counter() - t2

    obs_rows = []
    trk_rows = []
    ab_rows = []
    name, kind = sc["name"], sc["kind"]
    true_cme = sc["true_cme"]
    stat = sc["stationary"]
    art = sc["artifact"]

    for m in modes:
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
        truth_pairs = []
        k_errs = []

        # Event A / B tracking accumulators
        ev_a_ret = 0.0
        ev_b_ret = 0.0
        ev_out_ret = 0.0
        a_ids_seen = set()
        b_ids_seen = set()
        a_frames_cov = 0
        b_frames_cov = 0
        a_frames_exp = 0
        b_frames_exp = 0

        for i in range(n_t):
            ev, pub, sel, pk, q_field = fit_cache[i]
            ids = np.asarray(decisions[i]["ids"], dtype=int)
            k_errs.append(abs(len(pk) - int(sc["expected_k"][i])))

            ev_total = float(ev.sum())
            tc = true_cme[i]
            true_ret = float(ev[tc].sum())
            conc = float(true_ret / ev_total) if ev_total > 0 else np.nan
            out_leak = float(ev[~tc].sum())
            stat_leak = float(ev[stat[i]].sum())
            art_leak = float(ev[art[i]].sum())

            ang_cov = float((ev.sum(axis=1)[tc.any(axis=1)] > 0.1).mean()) if tc.any() else np.nan
            rad_cov = float((ev[tc] > 0.1).mean()) if tc.any() else np.nan
            pos_tc = tc & (ev > 0)
            v_true = float(np.mean([e["v_true"] for e in sc["events"] if i >= e["onset"]])) if any(i >= e["onset"] for e in sc["events"]) else np.nan
            vel_err = float(np.nanmean(sel["velocity"][pos_tc]) - v_true) if (pos_tc.any() and np.isfinite(v_true)) else np.nan
            ss_mask = pos_tc & (sel["n_valid"] == 1)
            ss_bias = float(np.nanmean(sel["velocity"][ss_mask])) if ss_mask.any() else np.nan

            if track_ab:
                ma = sc["ev_a_mask"][i]
                mb = sc["ev_b_mask"][i]
                ev_a_ret += float(ev[ma].sum())
                ev_b_ret += float(ev[mb].sum())
                ev_out_ret += float(ev[~(ma | mb)].sum())
                if ma.any():
                    a_frames_exp += 1
                if mb.any():
                    b_frames_exp += 1

            obs_rows.append(
                dict(
                    name=name, kind=kind, estimator=m, frame=i,
                    total_ret=ev_total, true_cme_ret=true_ret, concentration_in_truth=conc,
                    outside_truth_leakage=out_leak, stationary_leakage=stat_leak, artifact_leakage=art_leak,
                    angular_coverage_deg=ang_cov, radial_coverage_px=rad_cov,
                    gaussian_count=len(pk), expected_count=int(sc["expected_k"][i]),
                    velocity_error_kms=vel_err, single_sample_mean_velocity=ss_bias,
                    single_sample_ret=float(ev[sel["n_valid"] == 1].sum()),
                )
            )

            true_ids = []
            for slot in range(len(pk)):
                q_s = q_field[slot]
                q_tot = float(q_s.sum())
                matched_id = 0
                if q_tot > 0:
                    best_frac = 0.0
                    for e in sc["events"]:
                        if i < e["onset"]:
                            continue
                        rc_e = e["r_fn"](times[i])
                        if not (22.0 <= rc_e <= 122.5):
                            continue
                        em = (_adiff(PA, e["cpa"]) <= 2.0 * e["sigma"])[:, None] & (np.abs(RADIUS - rc_e) <= 6.0)[None, :]
                        frac = float(q_s[em].sum() / q_tot)
                        if frac > 0.35 and frac > best_frac:
                            best_frac = frac
                            matched_id = e["id"]
                true_ids.append(matched_id)

            if track_ab:
                a_hit = any(tid_t == 1 and tid_p > 0 for tid_t, tid_p in zip(true_ids, ids.tolist()))
                b_hit = any(tid_t == 2 and tid_p > 0 for tid_t, tid_p in zip(true_ids, ids.tolist()))
                if sc["ev_a_mask"][i].any() and a_hit:
                    a_frames_cov += 1
                if sc["ev_b_mask"][i].any() and b_hit:
                    b_frames_cov += 1
                for tid_t, tid_p in zip(true_ids, ids.tolist()):
                    if tid_p > 0:
                        if tid_t == 1:
                            a_ids_seen.add(int(tid_p))
                        elif tid_t == 2:
                            b_ids_seen.add(int(tid_p))

            for tid_true, tid_pred in zip(true_ids, ids.tolist()):
                truth_pairs.append((int(utc_ns[i]), int(tid_true), int(tid_pred)))

        tm = truth_metrics(name, kind, m, truth_pairs)
        tm["estimator"] = m
        tm["wrong_tracks"] = tm["wrong"]
        tm["false_births"] = tm["wrong"]
        tm["incorrect_merges"] = tm["merges"]
        tm["fragmentation"] = tm["fragments"]
        tm["identity_switches"] = tm["id_switches"]
        tm["true_event_coverage"] = float(tm["covered"] / tm["truth"]) if tm["truth"] > 0 else np.nan
        tm["gaussian_count_mae"] = float(np.mean(k_errs))
        trk_rows.append(tm)

        if track_ab:
            ab_rows.append(
                dict(
                    name=name,
                    estimator=m,
                    total_ret=float(ev_a_ret + ev_b_ret + ev_out_ret),
                    cme_a_ret=ev_a_ret,
                    cme_b_ret=ev_b_ret,
                    outside_ret=ev_out_ret,
                    cme_a_coverage=float(a_frames_cov / max(a_frames_exp, 1)),
                    cme_b_coverage=float(b_frames_cov / max(b_frames_exp, 1)),
                    cme_a_track_count=len(a_ids_seen),
                    cme_b_track_count=len(b_ids_seen),
                    ab_same_track_merge=int(bool(a_ids_seen & b_ids_seen)),
                    true_event_coverage=tm["true_event_coverage"],
                    wrong_tracks=tm["wrong"],
                    fragmentation=tm["fragments"],
                    incorrect_merges=tm["merges"],
                    identity_switches=tm["id_switches"],
                    gaussian_count_mae=tm["gaussian_count_mae"],
                )
            )

    timing = dict(shared_s=t_shared, onset_s=t_onset, sel_s=t_sel, rep_vol=rep_vols[0] if rep_vols else None, rep_ons=rep_ons[0] if rep_ons else None)
    return obs_rows, trk_rows, ab_rows, timing


def _run_sweep_task(spec):
    ratio, sep, va, vb, sp_tag, pa_ov, itype = spec
    sname = f"seq_ba{ratio:g}_sep{sep}_{sp_tag}_{pa_ov}_{'rd' if itype == 'end_to_end_RD' else 'pos'}"
    sc = build_sequential_ab_scenario(sname, ratio, sep, va, vb, pa_ov, itype)
    _, _, ab_rows, tim = _run_scenario(sc, PRIMARY_MODES, track_ab=True)
    for r in ab_rows:
        r.update(dict(b_over_a=ratio, onset_sep=sep, va_kms=va, vb_kms=vb, speed_regime=sp_tag, pa_overlap=pa_ov, input_type=itype))
    rep = (dict(polar=sc["polar"], polar_valid=sc["polar_valid"]), tim["rep_vol"], tim["rep_ons"]) if sname in ("seq_ba4_sep2_same_400_400_same_pa_rd", "seq_ba2_sep2_fast_b_360_720_partial_pa_rd") else None
    return sname, ab_rows, rep


def _build_ctrl_by_spec(item):
    src, sname, kind, args = item
    if src == "d40b":
        return sname, kind, build_d40b_scenario(sname, args)
    if src == "seq":
        return sname, kind, build_sequential_ab_scenario(sname, *args)
    return sname, kind, build_d40c_extra_scenario(sname, args)


def _run_ctrl_task(item):
    sname, kind, sc = _build_ctrl_by_spec(item)
    o_r, t_r, _, tim = _run_scenario(sc, PRIMARY_MODES, track_ab=False)
    for row in o_r:
        row["kind"] = kind
    for row in t_r:
        row["kind"] = kind
    rep = (dict(polar=sc["polar"], polar_valid=sc["polar_valid"]), tim["rep_vol"], tim["rep_ons"]) if sname in ("same_event_bright_trailing_core", "fluctuating_stationary_onset") else None
    return sname, o_r, t_r, tim["shared_s"], tim["sel_s"], tim["onset_s"], rep


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args()

    t_start = perf_counter()
    loc = OUT / a.run_id / "synthetic"
    loc.mkdir(parents=True, exist_ok=True)

    # 1. Sequential CME A & B systematic sweep
    sweep_rows = []
    sweep_specs = []
    for ratio in (0.5, 1.0, 2.0, 4.0):
        for sep in (1, 2, 3, 4):
            for va, vb, sp_tag in ((400.0, 400.0, "same_400_400"), (360.0, 720.0, "fast_b_360_720")):
                for pa_ov in ("same_pa", "partial_pa"):
                    sweep_specs.append((ratio, sep, va, vb, sp_tag, pa_ov, "end_to_end_RD"))
            sweep_specs.append((ratio, sep, 600.0, 300.0, "slow_b_600_300", "same_pa", "end_to_end_RD"))
            sweep_specs.append((ratio, sep, 400.0, 400.0, "same_400_400", "same_pa", "idealized_positive"))

    rep_viz = {}
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for idx, (sname, ab_rows, rep) in enumerate(pool.map(_run_sweep_task, sweep_specs), 1):
            sweep_rows.extend(ab_rows)
            if rep is not None:
                rep_viz[sname] = rep
            if idx % 16 == 0 or idx == len(sweep_specs):
                print(f"[synthetic] sweep {idx}/{len(sweep_specs)} ({perf_counter()-t_start:.1f}s)", flush=True)
    pd.DataFrame(sweep_rows).to_csv(loc / "sequential_cme_sweep.csv", index=False)
    print(f"[synthetic] sequential sweep ({len(sweep_specs)} cases) done in {perf_counter()-t_start:.2f}s", flush=True)

    # 2. Control suite: 20 D40-B scenarios + D40-C extra controls + representative sequential scenarios
    obs_all, trk_all = [], []
    control_specs = [("d40b", n, f"d40b_{k}", k) for n, k in D40B_SCENARIOS]
    extras = [
        ("seq", "seq_ab_rep_equal", "sequential_ab", (1.0, 2, 400.0, 400.0, "same_pa", "end_to_end_RD")),
        ("seq", "seq_ab_rep_bright_b", "sequential_ab", (4.0, 2, 400.0, 400.0, "same_pa", "end_to_end_RD")),
        ("seq", "seq_ab_rep_fast_b", "sequential_ab", (2.0, 2, 360.0, 720.0, "partial_pa", "end_to_end_RD")),
        ("extra", "same_event_bright_trailing_core", "same_event_substructure", "same_event_bright_trailing_core"),
        ("extra", "same_event_two_substructures", "same_event_substructure", "same_event_two_substructures"),
        ("extra", "fluctuating_stationary_onset", "d40c_stationary", "fluctuating_stationary_onset"),
        ("extra", "streamer_step_increase", "d40c_stationary", "streamer_step_increase"),
        ("extra", "transient_glint_multi_frame", "d40c_artifact", "transient_glint_multi_frame"),
        ("extra", "crossing_features_stationary_cme", "d40c_crossing", "crossing_features_stationary_cme"),
        ("extra", "diffuse_cme_slow_onset", "d40c_diffuse", "diffuse_cme_slow_onset"),
        ("extra", "stationary_radial_smear_edge", "d40c_smear", "stationary_radial_smear_edge"),
    ]
    shared_time_s = 0.0
    sel_time_s = 0.0
    onset_time_s = 0.0
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for sname, o_r, t_r, sh_s, sl_s, on_s, rep in pool.map(_run_ctrl_task, control_specs + extras):
            obs_all.extend(o_r)
            trk_all.extend(t_r)
            shared_time_s += sh_s
            sel_time_s += sl_s
            onset_time_s += on_s
            if rep is not None:
                rep_viz[sname] = rep
    print(f"[synthetic] controls ({len(control_specs) + len(extras)} cases) done at {perf_counter()-t_start:.1f}s", flush=True)

    # 3. Secondary sensitivity (UWM, C2-H thresholds) on representative subset
    sec_rows = []
    sec_specs = [x for x in extras if x[1] in ("seq_ab_rep_bright_b", "same_event_bright_trailing_core", "fluctuating_stationary_onset", "transient_glint_multi_frame")]
    for sp in sec_specs:
        sname, kind, sc = _build_ctrl_by_spec(sp)
        o_r, t_r, _, _ = _run_scenario(sc, ("C0", "C1-A", "C2-S") + SECONDARY_MODES, track_ab=False)
        df_o = pd.DataFrame(o_r).groupby("estimator", as_index=False).agg(
            total_ret=("total_ret", "sum"),
            true_cme_ret=("true_cme_ret", "sum"),
            stationary_leakage=("stationary_leakage", "sum"),
            artifact_leakage=("artifact_leakage", "sum"),
        )
        df_t = pd.DataFrame(t_r)[["estimator", "true_event_coverage", "wrong_tracks", "fragmentation", "gaussian_count_mae"]]
        m_df = df_o.merge(df_t, on="estimator")
        m_df["name"] = sname
        m_df["kind"] = kind
        sec_rows.extend(m_df.to_dict("records"))
    pd.DataFrame(sec_rows).to_csv(loc / "synthetic_secondary_sensitivity.csv", index=False)

    # Save representative frame-7 arrays for Visualization B figures
    viz_save = {}
    for k_v, (sc, vol, ons) in rep_viz.items():
        if vol is None:
            continue
        for m in PRIMARY_MODES:
            c_use = ons["coeff_c2s"] if m in ("C2-S", "C3-A", "C3-B") else 1.0
            sel = select_mode_velocity_map(vol, m, sc["polar_valid"][7].T, VELOCITY, c_use)
            viz_save[f"{k_v}__{m}__ev"] = np.where(sel["valid"], np.nan_to_num(sel["evidence"], nan=0.0), 0.0).astype(np.float32)
            viz_save[f"{k_v}__{m}__out"] = np.nan_to_num(sel["outward"], nan=0.0).astype(np.float32)
            viz_save[f"{k_v}__{m}__sta"] = np.nan_to_num(sel["static"], nan=0.0).astype(np.float32)
        viz_save[f"{k_v}__input"] = sc["polar"][7].T.astype(np.float32)
        viz_save[f"{k_v}__eta"] = ons["eta"].astype(np.float32)
        viz_save[f"{k_v}__coeff"] = ons["coeff_c2s"].astype(np.float32)
    np.savez_compressed(loc / "synthetic_rep_viz.npz", pa=PA, radius=RADIUS, **viz_save)

    df_obs = pd.DataFrame(obs_all)
    df_trk = pd.DataFrame(trk_all)
    df_obs.to_csv(loc / "synthetic_metrics.csv", index=False)
    df_trk.to_csv(loc / "synthetic_tracking_metrics.csv", index=False)

    sum_obs = df_obs.groupby(["kind", "estimator"], as_index=False).agg(
        total_ret=("total_ret", "sum"),
        true_cme_ret=("true_cme_ret", "sum"),
        mean_concentration=("concentration_in_truth", "mean"),
        stationary_leakage=("stationary_leakage", "sum"),
        artifact_leakage=("artifact_leakage", "sum"),
        outside_truth_leakage=("outside_truth_leakage", "sum"),
        single_sample_ret=("single_sample_ret", "sum"),
        mean_abs_vel_err=("velocity_error_kms", lambda s: float(np.nanmean(np.abs(s))) if np.isfinite(s).any() else np.nan),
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
        control_scenarios=len(control_specs) + len(extras),
        batch_shared_volume_s=shared_time_s,
        batch_onset_s=onset_time_s,
        batch_mode_select_s=sel_time_s,
        estimated_standalone_7mode_s=shared_time_s * 7.0 + sel_time_s + onset_time_s,
    )
    (loc / "runtime.json").write_text(json.dumps(rt, indent=2) + "\n")
    print(f"[synthetic] complete in {rt['seconds']:.2f}s (RSS {rt['peak_rss_mib']:.1f} MiB)", flush=True)


if __name__ == "__main__":
    main()
