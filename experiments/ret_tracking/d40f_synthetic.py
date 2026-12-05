"""Synthetic evaluation suite for RET-D40-F (154 locked D40-E scenarios + 28 D40-F mechanism controls)."""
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
from experiments.ret_tracking.d40b_synthetic import (
    PA,
    RADIUS,
    RSUN,
    SCENARIOS as D40B_SCENARIOS,
    _canonical_preprocess_2d,
    build_scenario as build_d40b_scenario,
    truth_metrics,
)
from experiments.ret_tracking.d40c_synthetic import (
    IMG_SIZE,
    _adiff,
    _base_grid,
    build_d40c_extra_scenario,
    build_sequential_ab_scenario,
)
from experiments.ret_tracking.d40d_synthetic import build_d40d_targeted_scenario
from experiments.ret_tracking.d40e_synthetic import build_d40e_control_scenario
from experiments.ret_tracking.d40f_static import PRIMARY_MODES, RESIDUAL_EPS, compute_d40f_modes_at_t
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

OUT = RESULTS_DIR / "ret_d40f_segmented_maximum_static"
D40E_MANIFEST = RESULTS_DIR / "ret_d40e_signal_participation_onset/v01/synthetic/synthetic_manifest_audit.csv"
_SYN_CACHE = Path("/home/aababc/stereo_cor2_ret/.d40f_tmp_cache/synthetic")


def _sha_arr(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8)).hexdigest()[:16]


def build_d40f_control_scenario(name: str) -> dict:
    """Build Section 19, 21, 22, 23 D40-F mechanism control scenarios."""
    n_t = 12
    rng, times, dt, r2d, pa2d, val_2d = _base_grid(n_t=n_t)
    if name in ("d40f_unequal_cadence_600kms",):
        deltas_min = np.array([12, 55, 15, 50, 14, 48, 16, 45, 18, 40, 20], dtype=np.float64)
        times = np.r_[0.0, np.cumsum(deltas_min) * 60.0]

    true_cme = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    stat_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    art_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    expected_k = np.zeros(n_t, dtype=int)
    events_truth = []

    def polar_blob(cpa, sig_pa, rc, sig_r, amp):
        return amp * np.exp(-0.5 * (_adiff(PA, cpa)[:, None] / sig_pa) ** 2 - 0.5 * ((RADIUS[None, :] - rc) / sig_r) ** 2)

    def blob2d(pa0, sig_pa, r0, sig_r, amp=1.0):
        return amp * np.exp(-0.5 * (_adiff(pa2d, pa0) / sig_pa) ** 2 - 0.5 * ((r2d - r0) / sig_r) ** 2)

    is_ideal = (
        name.endswith("_ideal")
        or name.startswith("d40f_stat_alternating")
        or name.startswith("d40f_stat_radially_broad")
        or name.startswith("d40f_stat_two_fixed")
        or name == "d40f_artifact_1frame_bright"
        or name.startswith("d40f_thick_const_")
        or name.startswith("d40f_thick_mass_")
        or name.startswith("d40f_thick_stat_")
        or name in (
            "d40f_thick_growing_trail",
            "d40f_thick_multipeak_front",
            "d40f_short_1valid_cme",
            "d40f_short_2valid_1000kms",
            "d40f_short_3valid_900kms",
            "d40f_fov_truncated_1100kms",
            "d40f_unequal_cadence_600kms",
            "d40f_segment_start_first_cme",
            "d40f_smear_edge_boundary_straddle",
        )
    )

    if is_ideal:
        p_pol = np.zeros((n_t, len(RADIUS), 360), dtype=np.float32)
        v_pol = np.ones((n_t, len(RADIUS), 360), dtype=bool)
        is_first_mask = np.zeros(n_t, dtype=bool)
        is_first_mask[0] = True

        def add_ideal_cme(cpa, sig_pa, r0, v_kms, sig_r, amp_fn, onset_idx=0, track_id_tag=True):
            vp = float(kms_to_px_per_sec(v_kms, RSUN))
            r_fn = lambda ts_v: r0 + vp * (ts_v - times[onset_idx])
            for t in range(onset_idx, n_t):
                rc = r_fn(times[t])
                if 20.0 <= rc <= 125.0:
                    p_pol[t] += polar_blob(cpa, sig_pa, rc, sig_r, amp_fn(t)).T.astype(np.float32)
                if track_id_tag and 22.0 <= rc <= 122.5:
                    true_cme[t] |= (_adiff(PA, cpa) <= 2.0 * sig_pa)[:, None] & (np.abs(RADIUS - rc) <= max(2.5 * sig_r, 6.0))[None, :]
                    expected_k[t] += 1
            if track_id_tag:
                events_truth.append(dict(id=len(events_truth) + 1, cpa=cpa, sigma=sig_pa, v_true=v_kms, r_fn=r_fn, onset=onset_idx))

        if name == "d40f_stat_20_0000_ideal":
            p_pol[3] += polar_blob(50.0, 5.0, 45.0, 2.2, 20.0).T.astype(np.float32)
            stat_mask[:] |= (_adiff(PA, 50.0) <= 12.0)[:, None] & (np.abs(RADIUS - 45.0) <= 7.0)[None, :]
        elif name == "d40f_stat_10_50_step_ideal":
            for t in range(n_t):
                amp = 10.0 if t < 5 else 50.0
                p_pol[t] += polar_blob(55.0, 5.0, 52.0, 2.5, amp).T.astype(np.float32)
            stat_mask[:] |= (_adiff(PA, 55.0) <= 12.0)[:, None] & (np.abs(RADIUS - 52.0) <= 7.0)[None, :]
        elif name == "d40f_stat_alternating_18_0":
            for t in range(0, n_t, 2):
                p_pol[t] += polar_blob(62.0, 5.0, 48.0, 2.4, 18.0).T.astype(np.float32)
            stat_mask[:] |= (_adiff(PA, 62.0) <= 12.0)[:, None] & (np.abs(RADIUS - 48.0) <= 7.0)[None, :]
        elif name == "d40f_stat_radially_broad_sigma16":
            for t in range(n_t):
                p_pol[t] += polar_blob(70.0, 6.0, 65.0, 16.0, 4.0).T.astype(np.float32)
            stat_mask[:] |= (_adiff(PA, 70.0) <= 14.0)[:, None] & (np.abs(RADIUS - 65.0) <= 32.0)[None, :]
        elif name == "d40f_stat_two_fixed_peaks":
            for t in range(n_t):
                p_pol[t] += polar_blob(50.0, 5.0, 45.0, 2.2, 8.0).T.astype(np.float32)
                p_pol[t] += polar_blob(50.0, 5.0, 70.0, 2.5, 14.0).T.astype(np.float32)
            stat_mask[:] |= (_adiff(PA, 50.0) <= 12.0)[:, None] & ((np.abs(RADIUS - 45.0) <= 7.0) | (np.abs(RADIUS - 70.0) <= 7.0))[None, :]
        elif name == "d40f_artifact_1frame_bright":
            p_pol[6] += polar_blob(52.0, 4.5, 60.0, 2.5, 25.0).T.astype(np.float32)
            art_mask[6] |= (_adiff(PA, 52.0) <= 11.0)[:, None] & (np.abs(RADIUS - 60.0) <= 7.0)[None, :]
        elif name.startswith("d40f_thick_const_s"):
            sig_r = float(name.rsplit("_s", 1)[1])
            add_ideal_cme(50.0, 8.0, 26.0, 450.0, sig_r, lambda t: 3.0, onset_idx=0)
        elif name.startswith("d40f_thick_mass_s"):
            sig_r = float(name.rsplit("_s", 1)[1])
            amp = 3.0 * (4.0 / sig_r)
            add_ideal_cme(50.0, 8.0, 26.0, 450.0, sig_r, lambda t, a=amp: a, onset_idx=0)
        elif name.startswith("d40f_thick_stat_s"):
            sig_r = float(name.rsplit("_s", 1)[1])
            for t in range(n_t):
                p_pol[t] += polar_blob(50.0, 8.0, 65.0, sig_r, 3.0).T.astype(np.float32)
            stat_mask[:] |= (_adiff(PA, 50.0) <= 16.0)[:, None] & (np.abs(RADIUS - 65.0) <= 2.5 * sig_r)[None, :]
        elif name == "d40f_thick_growing_trail":
            add_ideal_cme(50.0, 9.0, 28.0, 420.0, 7.5, lambda t: 1.5 + 0.35 * t, onset_idx=0)
        elif name == "d40f_thick_multipeak_front":
            add_ideal_cme(50.0, 8.5, 34.0, 450.0, 2.5, lambda t: 3.0, onset_idx=0, track_id_tag=True)
            add_ideal_cme(50.0, 8.5, 22.0, 450.0, 2.5, lambda t: 2.8, onset_idx=0, track_id_tag=False)
        elif name == "d40f_short_1valid_cme":
            add_ideal_cme(48.0, 8.5, 30.0, 500.0, 2.5, lambda t: 3.2, onset_idx=0)
            v_pol[:6] = False
            v_pol[7:] = False
        elif name == "d40f_short_2valid_1000kms":
            add_ideal_cme(48.0, 8.5, 25.0, 1000.0, 2.5, lambda t: 3.2, onset_idx=3)
            v_pol[3:5] = False
        elif name == "d40f_short_3valid_900kms":
            add_ideal_cme(48.0, 8.5, 24.0, 900.0, 2.5, lambda t: 3.0, onset_idx=2)
            v_pol[2:4] = False
        elif name == "d40f_fov_truncated_1100kms":
            add_ideal_cme(48.0, 8.5, 30.0, 1100.0, 2.5, lambda t: 3.2, onset_idx=2)
        elif name == "d40f_unequal_cadence_600kms":
            add_ideal_cme(48.0, 8.5, 26.0, 600.0, 2.5, lambda t: 3.0, onset_idx=0)
        elif name == "d40f_segment_start_first_cme":
            is_first_mask[5] = True
            v_pol[4] = False
            add_ideal_cme(50.0, 8.5, 32.0, 420.0, 2.5, lambda t: 2.8, onset_idx=5)
        elif name == "d40f_smear_edge_boundary_straddle":
            for t in range(n_t):
                p_pol[t] += polar_blob(50.0, 6.0, 45.0, 4.0, 18.0).T.astype(np.float32)
            stat_mask[:] |= (_adiff(PA, 50.0) <= 13.0)[:, None] & (np.abs(RADIUS - 45.0) <= 11.0)[None, :]
        else:
            raise ValueError(name)

        p_pol = np.maximum(0.0, p_pol).astype(np.float32)
        return dict(
            name=name, kind="d40f_idealized", times=times, polar=p_pol, polar_valid=v_pol,
            is_first_mask=is_first_mask, true_cme=true_cme, stationary=stat_mask, artifact=art_mask,
            events=events_truth, expected_k=expected_k,
        )

    # End-to-end 2D calibrated RD scenarios
    t_all = np.r_[times[0] - dt, times]
    imgs = rng.normal(0.0, 0.005, (len(t_all), IMG_SIZE, IMG_SIZE))
    if name == "d40f_stat_20_0000_rd":
        # Cumulative step at t=4 makes one frame of RD have bright +20 stationary bump then 0 afterward
        imgs[4:] += blob2d(50.0, 5.0, 45.0, 2.2, amp=20.0)
        stat_mask[:] |= (_adiff(PA, 50.0) <= 12.0)[:, None] & (np.abs(RADIUS - 45.0) <= 7.0)[None, :]
    elif name == "d40f_stat_10_50_step_rd":
        for ti in range(len(t_all)):
            if ti < 6:
                imgs[ti] += blob2d(55.0, 5.0, 52.0, 2.5, amp=10.0 * ti)
            else:
                imgs[ti] += blob2d(55.0, 5.0, 52.0, 2.5, amp=10.0 * 5 + 50.0 * (ti - 5))
        stat_mask[:] |= (_adiff(PA, 55.0) <= 12.0)[:, None] & (np.abs(RADIUS - 52.0) <= 7.0)[None, :]
    elif name == "d40f_thick_rd_extended":
        vp = float(kms_to_px_per_sec(450.0, RSUN))
        r_fn = lambda ts_v: 28.0 + vp * (ts_v - times[0])
        for ti, ts_val in enumerate(t_all):
            imgs[ti] += blob2d(50.0, 9.0, r_fn(ts_val), 8.0, amp=3.2)
        for t in range(n_t):
            rc_t = r_fn(times[t])
            if 22.0 <= rc_t <= 122.5:
                true_cme[t] |= (_adiff(PA, 50.0) <= 18.0)[:, None] & (np.abs(RADIUS - rc_t) <= 20.0)[None, :]
                expected_k[t] += 1
        events_truth.append(dict(id=1, cpa=50.0, sigma=9.0, v_true=450.0, r_fn=r_fn, onset=0))
    else:
        raise ValueError(name)

    rd_seq = np.diff(imgs, axis=0)
    p_pol, v_pol = _canonical_preprocess_2d(rd_seq, val_2d)
    is_first_mask = np.zeros(n_t, dtype=bool)
    is_first_mask[0] = True
    return dict(
        name=name, kind="d40f_end_to_end", times=times, polar=p_pol, polar_valid=v_pol,
        is_first_mask=is_first_mask, true_cme=true_cme, stationary=stat_mask, artifact=art_mask,
        events=events_truth, expected_k=expected_k,
    )


def _run_scenario(sc: dict, is_seq: bool = False, save_rep: bool = False) -> dict:
    times = sc["times"]
    p_pol = sc["polar"]
    v_pol = sc["polar_valid"]
    n_t = len(times)
    utc_ns = (times * 1e9).astype(np.int64) + 1_600_000_000_000_000_000
    is_first_mask = sc.get("is_first_mask")

    per_mode_sel = {m: [] for m in PRIMARY_MODES}
    shared_geo = {}
    t_compute = 0.0

    for i in range(n_t):
        is_first = bool(is_first_mask[i]) if is_first_mask is not None else bool(i == 0)
        win, _ = get_trailing_window_indices(times, i, 6.0)
        t0 = perf_counter()
        out = compute_d40f_modes_at_t(
            p_pol, v_pol, RADIUS, times, i, win, VELOCITY, RSUN, is_first, modes=PRIMARY_MODES, _shared_geometry=shared_geo
        )
        t_compute += perf_counter() - t0
        for m in PRIMARY_MODES:
            mm = out["modes"][m]
            per_mode_sel[m].append(
                {
                    "valid": mm["valid"],
                    "evidence": mm["evidence"],
                    "n_valid": mm["n_valid"],
                    "n_singleton": mm["n_singleton"],
                    "n_groups": mm["n_groups"],
                }
            )

    obs_rows, trk_rows, seq_rows = [], [], []
    name, kind = sc["name"], sc["kind"]
    true_cme = sc["true_cme"]
    stat = sc["stationary"]
    art = sc["artifact"]

    for m in PRIMARY_MODES:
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

        for i in range(n_t):
            ev, pub, sel, pk, q_field = fit_cache[i]
            ids = np.asarray(decisions[i]["ids"], dtype=int)
            k_errs.append(abs(len(pk) - int(sc["expected_k"][i])))
            ev_total = float(ev.sum())
            tc = true_cme[i]
            true_ret = float(ev[tc].sum())
            pos_m = pub & (ev > RESIDUAL_EPS)
            smear_outside_tc = float(ev[~tc & ~stat[i] & ~art[i]].sum())

            obs_rows.append(
                dict(
                    name=name,
                    kind=kind,
                    estimator=m,
                    frame=i,
                    total_ret=ev_total,
                    true_cme_ret=true_ret,
                    concentration_in_truth=float(true_ret / ev_total) if ev_total > 0 else np.nan,
                    outside_truth_leakage=float(ev[~tc].sum()),
                    radial_smear_outside_truth=smear_outside_tc,
                    stationary_leakage=float(ev[stat[i]].sum()),
                    artifact_leakage=float(ev[art[i]].sum()),
                    single_sample_ret=float(ev[pub & (sel["n_valid"] == 1)].sum()),
                    singleton_pos_cells=int((pos_m & (sel["n_singleton"] > 0)).sum()),
                    mean_n_singleton=float(np.mean(sel["n_singleton"][pos_m])) if pos_m.any() else 0.0,
                    meaningful_pos_cells=int(pos_m.sum()),
                    gaussian_count=len(pk),
                    expected_count=int(sc["expected_k"][i]),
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
                        em = (_adiff(PA, e["cpa"]) <= 2.0 * e["sigma"])[:, None] & (np.abs(RADIUS - rc_e) <= max(2.5 * e.get("sig_r", 2.5), 6.0))[None, :]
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
        tm["incorrect_merges"] = tm["merges"]
        tm["fragmentation"] = tm["fragments"]
        tm["identity_switches"] = tm["id_switches"]
        tm["true_event_coverage"] = float(tm["covered"] / tm["truth"]) if tm["truth"] > 0 else np.nan
        tm["gaussian_count_mae"] = float(np.mean(k_errs))
        trk_rows.append(tm)

        if is_seq:
            seq_rows.append(
                dict(
                    name=name,
                    estimator=m,
                    total_ret=float(a_tot + b_tot + out_ret),
                    cme_a_ret=a_tot,
                    cme_b_ret=b_tot,
                    outside_ret=out_ret,
                    a_ret_before_b=a_before,
                    a_ret_at_b=a_at,
                    a_ret_after_b=a_after,
                    b_ret_initial=b_init,
                    b_ret_later=b_later,
                    cme_a_coverage=float(a_cov / max(a_exp, 1)),
                    cme_b_coverage=float(b_cov / max(b_exp, 1)),
                    ab_same_track_merge=int(bool(a_ids & b_ids)),
                    true_event_coverage=tm["true_event_coverage"],
                    wrong_tracks=tm["wrong"],
                    fragmentation=tm["fragments"],
                    incorrect_merges=tm["merges"],
                    identity_switches=tm["id_switches"],
                    median_latency=tm["median_latency"],
                    gaussian_count_mae=tm["gaussian_count_mae"],
                )
            )

    rep = None
    if save_rep:
        t_rep = 6 if name in ("d40f_stat_20_0000_ideal", "d40f_artifact_1frame_bright") else (3 if "20_0000" in name else 7)
        t_rep = min(t_rep, n_t - 1)
        rep = dict(input_pa_r=p_pol[t_rep].T.astype(np.float32), frame_idx=np.int32(t_rep))
        for m in PRIMARY_MODES:
            rep[m.lower()] = per_mode_sel[m][t_rep]["evidence"].astype(np.float32)

    return dict(
        obs=obs_rows,
        trk=trk_rows,
        seq=seq_rows,
        compute_s=t_compute,
        rep=rep,
        in_fp=_sha_arr(p_pol),
        tr_fp=_sha_arr(true_cme),
        peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )


def _worker_sweep(spec):
    ratio, sep, va, vb, sp_tag, pa_ov, itype = spec
    sname = f"seq_ba{ratio:g}_sep{sep}_{sp_tag}_{pa_ov}_{'rd' if itype == 'end_to_end_RD' else 'pos'}"
    cfile = _SYN_CACHE / f"{sname}.pkl"
    if cfile.is_file():
        with cfile.open("rb") as f:
            return pickle.load(f)
    sc = build_sequential_ab_scenario(sname, ratio, sep, va, vb, pa_ov, itype)
    res = _run_scenario(sc, is_seq=True, save_rep=(sname == "seq_ba4_sep2_same_400_400_same_pa_rd"))
    for r in res["seq"]:
        r.update(dict(b_over_a=ratio, onset_sep=sep, va_kms=va, vb_kms=vb, speed_regime=sp_tag, pa_overlap=pa_ov, input_type=itype))
    man = dict(
        name=sname, suite="sequential_ab_96", kind=sc["kind"], b_over_a=ratio, onset_sep=sep, va_kms=va, vb_kms=vb,
        speed_regime=sp_tag, pa_overlap=pa_ov, input_type=itype, input_fingerprint=res["in_fp"], truth_fingerprint=res["tr_fp"],
    )
    _SYN_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cfile.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump((sname, res, man), f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, cfile)
    return sname, res, man


def _worker_other(spec):
    src, sname, kind, arg = spec
    cfile = _SYN_CACHE / f"{sname}.pkl"
    if cfile.is_file():
        with cfile.open("rb") as f:
            return pickle.load(f)
    if src == "d40b":
        sc = build_d40b_scenario(sname, arg)
    elif src == "seq":
        sc = build_sequential_ab_scenario(sname, *arg)
    elif src == "d40c_extra":
        sc = build_d40c_extra_scenario(sname, arg)
    elif src == "d40d":
        sc = build_d40d_targeted_scenario(sname)
    elif src == "d40e":
        sc = build_d40e_control_scenario(sname)
    else:
        sc = build_d40f_control_scenario(sname)

    save_r = sname in (
        "d40f_stat_20_0000_ideal",
        "d40f_stat_10_50_step_ideal",
        "d40f_stat_radially_broad_sigma16",
        "d40f_artifact_1frame_bright",
        "d40f_thick_const_s8",
        "d40f_thick_multipeak_front",
        "d40d_artifact_1frame_3valid",
        "same_event_bright_trailing_core",
    )
    res = _run_scenario(sc, is_seq=False, save_rep=save_r)
    for row in res["obs"]:
        row["kind"] = kind
    for row in res["trk"]:
        row["kind"] = kind
    man = dict(
        name=sname, suite=kind, kind=kind, b_over_a=np.nan, onset_sep=np.nan, va_kms=np.nan, vb_kms=np.nan,
        speed_regime="", pa_overlap="", input_type=src, input_fingerprint=res["in_fp"], truth_fingerprint=res["tr_fp"],
    )
    _SYN_CACHE.mkdir(parents=True, exist_ok=True)
    tmp = cfile.with_suffix(".tmp")
    with tmp.open("wb") as f:
        pickle.dump((sname, res, man), f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, cfile)
    return sname, res, man


def build_all_specs():
    sweep_specs = []
    for ratio in (0.5, 1.0, 2.0, 4.0):
        for sep in (1, 2, 3, 4):
            for va, vb, sp_tag in ((400.0, 400.0, "same_400_400"), (360.0, 720.0, "fast_b_360_720")):
                for pa_ov in ("same_pa", "partial_pa"):
                    sweep_specs.append((ratio, sep, va, vb, sp_tag, pa_ov, "end_to_end_RD"))
            sweep_specs.append((ratio, sep, 600.0, 300.0, "slow_b_600_300", "same_pa", "end_to_end_RD"))
            sweep_specs.append((ratio, sep, 400.0, 400.0, "same_400_400", "same_pa", "idealized_positive"))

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
        "d40d_artifact_1frame_1valid", "d40d_artifact_1frame_3valid", "d40d_artifact_2frame",
        "d40d_stationary_intermittent", "d40d_stationary_sudden_step", "d40d_stationary_persistent_noise",
        "d40d_cme_inner_emergence", "d40d_cme_2supported", "d40d_cme_3supported",
        "d40d_cme_fast_fov_truncated", "d40d_cme_outer_weak_tail_inner_hist",
        "d40d_cme_1missing_obs", "d40d_cme_unequal_cadence",
    ):
        other_specs.append(("d40d", tname, "d40d_targeted", tname))
    for ename in (
        "d40e_ideal_artifact_nv3_ns1", "d40e_ideal_stationary_spike_nv4_ns12", "d40e_ideal_genuine_weak_2sample",
        "d40e_ideal_genuine_4sample_skewed", "d40e_ideal_twostep_streak", "d40e_ideal_allzero_history",
        "d40e_ideal_unequal_cadence_decay",
    ):
        other_specs.append(("d40e", ename, "d40e_idealized", ename))
    for ename in (
        "d40e_rd_artifact_nv4_ns1", "d40e_rd_glint_2frame_ns17", "d40e_rd_same_event_trailing_core_low_p",
        "d40e_rd_weak_2sample_cme", "d40e_rd_decay_skewed_cme", "d40e_rd_sequential_ab_dense_inner",
        "d40e_rd_intermittent_streamer_noise",
    ):
        other_specs.append(("d40e", ename, "d40e_end_to_end", ename))

    # 28 new D40-F mechanism controls
    for fn in ("d40f_stat_20_0000_ideal", "d40f_stat_20_0000_rd", "d40f_stat_10_50_step_ideal", "d40f_stat_10_50_step_rd",
               "d40f_stat_alternating_18_0", "d40f_stat_radially_broad_sigma16", "d40f_stat_two_fixed_peaks"):
        other_specs.append(("d40f", fn, "d40f_stationary", fn))
    other_specs.append(("d40f", "d40f_artifact_1frame_bright", "d40f_artifact", "d40f_artifact_1frame_bright"))
    for s in (1, 2, 4, 8, 16):
        other_specs.append(("d40f", f"d40f_thick_const_s{s}", "d40f_thickness", f"d40f_thick_const_s{s}"))
        other_specs.append(("d40f", f"d40f_thick_mass_s{s}", "d40f_thickness", f"d40f_thick_mass_s{s}"))
        other_specs.append(("d40f", f"d40f_thick_stat_s{s}", "d40f_thickness_stationary", f"d40f_thick_stat_s{s}"))
    for fn in ("d40f_thick_growing_trail", "d40f_thick_multipeak_front", "d40f_thick_rd_extended"):
        other_specs.append(("d40f", fn, "d40f_thickness", fn))
    for fn in ("d40f_short_1valid_cme", "d40f_short_2valid_1000kms", "d40f_short_3valid_900kms",
               "d40f_fov_truncated_1100kms", "d40f_unequal_cadence_600kms", "d40f_segment_start_first_cme"):
        other_specs.append(("d40f", fn, "d40f_short_support", fn))
    other_specs.append(("d40f", "d40f_smear_edge_boundary_straddle", "d40f_smear", "d40f_smear_edge_boundary_straddle"))
    return sweep_specs, other_specs


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    t_start = perf_counter()
    root = OUT / a.run_id
    loc = root / "synthetic"
    loc.mkdir(parents=True, exist_ok=True)

    sweep_specs, other_specs = build_all_specs()
    obs_all, trk_all, seq_all, man_rows = [], [], [], []
    rep_arrays = {}
    t_comp_sum = 0.0
    peak_workers_kb = 0

    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for idx, (sname, res, man) in enumerate(ex.map(_worker_sweep, sweep_specs), 1):
                obs_all.extend(res["obs"])
                trk_all.extend(res["trk"])
                seq_all.extend(res["seq"])
                man_rows.append(man)
                t_comp_sum += res["compute_s"]
                peak_workers_kb = max(peak_workers_kb, res.get("peak_rss_kb", 0))
                if res["rep"] is not None:
                    for k, v in res["rep"].items():
                        rep_arrays[f"{sname}_{k}"] = v
                if idx % 24 == 0:
                    print(f"[synthetic] sweep {idx}/{len(sweep_specs)} elapsed={perf_counter() - t_start:.1f}s", flush=True)

            for idx, (sname, res, man) in enumerate(ex.map(_worker_other, other_specs), 1):
                obs_all.extend(res["obs"])
                trk_all.extend(res["trk"])
                man_rows.append(man)
                t_comp_sum += res["compute_s"]
                peak_workers_kb = max(peak_workers_kb, res.get("peak_rss_kb", 0))
                if res["rep"] is not None:
                    for k, v in res["rep"].items():
                        rep_arrays[f"{sname}_{k}"] = v
                if idx % 20 == 0 or idx == len(other_specs):
                    print(f"[synthetic] other {idx}/{len(other_specs)} elapsed={perf_counter() - t_start:.1f}s", flush=True)
    else:
        for spec in sweep_specs:
            sname, res, man = _worker_sweep(spec)
            obs_all.extend(res["obs"])
            trk_all.extend(res["trk"])
            seq_all.extend(res["seq"])
            man_rows.append(man)
            t_comp_sum += res["compute_s"]
            if res["rep"] is not None:
                for k, v in res["rep"].items():
                    rep_arrays[f"{sname}_{k}"] = v
        for spec in other_specs:
            sname, res, man = _worker_other(spec)
            obs_all.extend(res["obs"])
            trk_all.extend(res["trk"])
            man_rows.append(man)
            t_comp_sum += res["compute_s"]
            if res["rep"] is not None:
                for k, v in res["rep"].items():
                    rep_arrays[f"{sname}_{k}"] = v

    obs_df = pd.DataFrame(obs_all)
    trk_df = pd.DataFrame(trk_all)
    seq_df = pd.DataFrame(seq_all)
    man_df = pd.DataFrame(man_rows)

    # Verify all 154 D40-E scenario hashes match D40-E reference manifest bit-for-bit!
    if D40E_MANIFEST.is_file():
        ref_man = pd.read_csv(D40E_MANIFEST).set_index("name")
        matched = 0
        for _, row in man_df.iterrows():
            nm = row["name"]
            if nm in ref_man.index:
                assert row["input_fingerprint"] == ref_man.loc[nm, "input_fingerprint"], f"Input FP mismatch: {nm}"
                assert row["truth_fingerprint"] == ref_man.loc[nm, "truth_fingerprint"], f"Truth FP mismatch: {nm}"
                matched += 1
        assert matched == 154, f"Expected 154 verified D40-E scenarios, matched {matched}"
        print(f"[synthetic] verified all {matched}/154 D40-E scenario SHA-256 fingerprints!", flush=True)

    # Build top-level & synthetic tables required by Sections 19..26
    trk_agg = obs_df.groupby(["name", "kind", "estimator"], as_index=False).agg(
        total_ret=("total_ret", "sum"),
        true_cme_ret=("true_cme_ret", "sum"),
        outside_truth_leakage=("outside_truth_leakage", "sum"),
        radial_smear_outside_truth=("radial_smear_outside_truth", "sum"),
        stationary_leakage=("stationary_leakage", "sum"),
        artifact_leakage=("artifact_leakage", "sum"),
        single_sample_ret=("single_sample_ret", "sum"),
        singleton_pos_cells=("singleton_pos_cells", "sum"),
        mean_k=("gaussian_count", "mean"),
    )
    trk_agg["concentration_in_truth"] = trk_agg["true_cme_ret"] / trk_agg["total_ret"].replace(0.0, np.nan)
    per_sc = trk_df.merge(trk_agg, on=["name", "kind", "estimator"], how="left")

    sum_df = per_sc.groupby(["kind", "estimator"], as_index=False).agg(
        scenarios=("name", "nunique"),
        total_ret=("total_ret", "mean"),
        true_cme_ret=("true_cme_ret", "mean"),
        concentration_in_truth=("concentration_in_truth", "mean"),
        stationary_leakage=("stationary_leakage", "mean"),
        artifact_leakage=("artifact_leakage", "mean"),
        radial_smear_outside_truth=("radial_smear_outside_truth", "mean"),
        single_sample_ret=("single_sample_ret", "mean"),
        singleton_pos_cells=("singleton_pos_cells", "mean"),
        true_event_coverage=("true_event_coverage", "mean"),
        wrong_tracks=("wrong_tracks", "sum"),
        fragmentation=("fragmentation", "sum"),
        incorrect_merges=("incorrect_merges", "sum"),
        identity_switches=("identity_switches", "sum"),
        gaussian_count_mae=("gaussian_count_mae", "mean"),
    )
    sum_df.to_csv(loc / "synthetic_summary.csv", index=False)
    man_df.to_csv(loc / "synthetic_manifest_audit.csv", index=False)
    seq_df.to_csv(loc / "sequential_cme_sweep.csv", index=False)

    # Focused deliverables at top level (v01/)
    stat_df = per_sc[per_sc["kind"].isin(["d40b_stationary", "d40c_stationary", "d40d_targeted", "d40e_idealized", "d40e_end_to_end", "d40f_stationary", "d40f_artifact", "d40f_thickness_stationary"])]
    stat_df.to_csv(root / "stationary_control_audit.csv", index=False)

    thick_df = per_sc[per_sc["kind"].isin(["d40f_thickness", "d40f_thickness_stationary"])]
    thick_df.to_csv(root / "radial_thickness_sweep.csv", index=False)

    smear_df = per_sc[per_sc["kind"].isin(["d40c_smear", "d40f_smear", "d40f_thickness", "d40f_short_support"])]
    smear_df.to_csv(root / "radial_smear_audit.csv", index=False)

    # Full per-scenario synthetic table for Stage 2 & audit
    per_sc.to_csv(loc / "synthetic_per_scenario.csv", index=False)
    if rep_arrays:
        np.savez_compressed(loc / "representative_controls.npz", **rep_arrays)

    print(
        f"[synthetic] complete: {len(man_df)} scenarios, wall={perf_counter() - t_start:.1f}s, "
        f"compute_sum={t_comp_sum:.1f}s, peak_worker_rss_kb={peak_workers_kb}",
        flush=True,
    )


if __name__ == "__main__":
    main()
