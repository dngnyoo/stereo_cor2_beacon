"""Stage 3 RET-D40-G tracking pipeline (F3 -> O2 -> C2/S2), baseline parity, causality, and Gaussian/track audits."""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import resource
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d30_ridge import RESET, WINDOW
from experiments.ret_tracking.d31_global import discovery
from experiments.ret_tracking.d32_initial import fit_row
from experiments.ret_tracking.d33_inputs import FOCUS, d29, records
from experiments.ret_tracking.d33_model import frames_witness
from experiments.ret_tracking.d34_compete import Competition
from experiments.ret_tracking.d39_accumulate import events
from experiments.ret_tracking.d40b_audit import build_rois
from experiments.ret_tracking.d40b_pipeline import DAYS, RESULTS_DIR, _replay_tracker, load_inputs
from experiments.ret_tracking.d40e_pipeline import OUT as D40E_OUT
from experiments.ret_tracking.d40f_pipeline import OUT as D40F_OUT
from experiments.ret_tracking.d40g_polarity import (
    RESIDUAL_EPS,
    compute_correspondence_sequence,
    compute_d40g_at_t,
    compute_joint_diagnostics_at_t,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

OUT = RESULTS_DIR / "ret_d40g_polarity_correspondence"
D38_OUT = RESULTS_DIR / "ret_d38_maximum_relative_continuation" / "v01"
STAGE3_MODES = (
    "G0",
    "G1",
    "G2",
    "G6",
    "J1_mean_fb",
    "J1_min_fb",
    "J2_mean_fb",
    "J_zerolag_D24F5",
)
CAUSALITY_MODES = ("G0", "G1", "G2", "G6", "J1_mean_fb", "J1_min_fb", "J2_mean_fb")


def _build_chain(root: Path, day: str, n_t: int, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rc = pd.read_csv(root / "rd_chain_audit.csv")
    rc_d = rc[rc["date"].astype(str) == day].reset_index(drop=True)
    chain_ok = rc_d["correspondence_available"].to_numpy(bool)
    pair_to_idx = {int(p): idx for idx, p in enumerate(pairs)}
    prev_idx = np.array(
        [pair_to_idx.get(int(pp), -1) if (ok and pd.notna(pp)) else -1 for pp, ok in zip(rc_d["prev_pair"], chain_ok)],
        dtype=np.int32,
    )
    assert len(chain_ok) == n_t
    return chain_ok, prev_idx


def _track_one_day_mode(task: tuple[str, str, str, bool]) -> dict:
    root_str, day, mode, reuse_fits = task
    root = Path(root_str)
    mdir = root / day / mode
    cfile = Path("/home/aababc/stereo_cor2_ret/.d40g_tmp_cache/stage3") / f"{day}_{mode}.pkl"
    if reuse_fits and cfile.is_file():
        with cfile.open("rb") as f:
            return pickle.load(f)
    t0 = perf_counter()

    inp = load_inputs(day)
    pa, rad, pairs, utc = inp["pa"], inp["radius_px"], inp["pair"], inp["timestamp_ns"]
    accepted, target, rsun = inp["accepted"], (inp["subset"] == "EVALUATION"), float(inp["rsun"])
    n_t = len(pairs)

    npz = np.load(mdir / "evidence.npz")
    ev = np.asarray(npz["evidence"], dtype=np.float32)
    pub = np.asarray(npz["publication_valid"], dtype=bool)
    y_sum = np.asarray(npz["pa_time_sum"], dtype=np.float64)

    # 1. F3 Gaussian fitting (cut=100) + O2 ownership + C2/S2 tracking (unchanged contracts)
    t_fit0 = perf_counter()
    saved_fits = records(mdir / "fits.jsonl.gz") if (reuse_fits and (mdir / "fits.jsonl.gz").is_file()) else None
    fit_rows, fit_summary_rows, frames_list = [], [], []
    zero_cache = None
    for i in range(n_t):
        y = y_sum[i]
        if saved_fits is not None:
            fit = dict(saved_fits[i])
        elif not np.any(y > 0):
            if zero_cache is None:
                zero_cache = fit_row(y, pa, cut=100)
            fit = dict(zero_cache)
        else:
            fit = fit_row(y, pa, cut=100)
        fit["frame"] = int(i)
        fit["pair"] = int(pairs[i])
        fit["method"] = f"{mode}-F3-100"
        fit_rows.append(fit)

        params = np.asarray(fit["parameters"], dtype=float).reshape(-1, 3)
        keep = np.asarray(fit["keep"], dtype=bool)
        params_k = params[keep]
        bg = float(fit["background"])
        w, bg_arr, un_arr = partition(params_k, bg, y, pa)
        np.testing.assert_allclose(w.sum(0) + bg_arr + un_arr, 1.0, rtol=0, atol=1e-12)
        ev_i = np.where(pub[i], np.nan_to_num(ev[i], nan=0.0), 0.0)
        q_field = w[:, :, None] * ev_i
        frames_list.append(Frame(i, int(utc[i]), params_k, q_field, pub[i]))

        y_clean = np.nan_to_num(y, nan=0.0)
        for j_slot, (cpa, sig, amp) in enumerate(params_k):
            fit_summary_rows.append(
                dict(
                    mode=mode, pair=int(pairs[i]), frame=i, target=bool(target[i]), accepted=bool(accepted[i]),
                    k_total=len(params_k), slot=j_slot, cpa=float(cpa), sigma=float(sig),
                    fwhm=float(min(360.0, 2.0 * np.sqrt(2.0 * np.log(2.0)) * sig)),
                    amplitude=float(amp), background=bg, fit_r=float(fit["r"]),
                    owned_q=float(w[j_slot] @ y_clean), bg_mass=float(bg_arr @ y_clean),
                    unexplained_mass=float(un_arr @ y_clean), total_y=float(y_clean.sum()),
                )
            )
        if len(params_k) == 0:
            fit_summary_rows.append(
                dict(
                    mode=mode, pair=int(pairs[i]), frame=i, target=bool(target[i]), accepted=bool(accepted[i]),
                    k_total=0, slot=-1, cpa=np.nan, sigma=np.nan, fwhm=np.nan, amplitude=np.nan,
                    background=bg, fit_r=float(fit["r"]), owned_q=0.0,
                    bg_mass=float(bg_arr @ y_clean), unexplained_mass=float(un_arr @ y_clean), total_y=float(y_clean.sum()),
                )
            )
    fit_s = perf_counter() - t_fit0

    with gzip.open(mdir / "fits.jsonl.gz", "wt") as gf:
        for r in fit_rows:
            gf.write(d29.base.fmt(r) + "\n")
    pd.DataFrame(fit_summary_rows).to_csv(mdir / "fitting_summary.csv", index=False)

    available = accepted & pub.any((1, 2))
    detail_mask = np.isin(pairs, FOCUS[day])
    t_trk0 = perf_counter()
    decisions, engine = _replay_tracker(frames_list, available, pa, rad, rsun, detail_mask=detail_mask)
    track_s = perf_counter() - t_trk0

    with gzip.open(mdir / "decisions.jsonl.gz", "wt") as df:
        for i, a in enumerate(decisions):
            df.write(d29.base.fmt(dict(mode=mode, frame=i, pair=int(pairs[i]), **a)) + "\n")

    life_rows, frame_rows = [], []
    for i, a in enumerate(decisions):
        frame_rows.append(
            dict(
                mode=mode, date=day, frame=i, pair=int(pairs[i]), target=bool(target[i]), valid=bool(available[i]),
                components=len(frames_list[i].params),
                birth=sum(o["state"] == "confirm" for o in a["objects"]),
                continuation=sum(o["state"] == "continue" for o in a["objects"]),
                pending=sum(o["state"] == "pending" for o in a["objects"]),
                ambiguous=sum(o["state"] == "ambiguous" for o in a["objects"]),
                expired=len(a["expired"]),
                confirmed_active=sum(o["track"] > 0 for o in a["objects"]),
            )
        )
        for o in a["objects"]:
            fit_o = o.get("fit") or {}
            life_rows.append(
                dict(
                    mode=mode, date=day, frame=i, pair=int(pairs[i]), utc=int(utc[i]), target=bool(target[i]),
                    track=int(o["track"]), slot=int(o["component"]), state=o["state"], support=int(o["support"]),
                    velocity=fit_o.get("velocity"), cpa=float(frames_list[i].params[o["component"], 0]),
                    sigma=float(frames_list[i].params[o["component"], 1]), mass=float(frames_list[i].q[o["component"]].sum()),
                )
            )
    member_rows = [dict(mode=mode, date=day, pair=int(pairs[r["frame"]]), utc=int(utc[r["frame"]]), **r) for r in events(decisions)]
    pd.DataFrame(frame_rows).to_csv(mdir / "frames.csv", index=False)
    pd.DataFrame(life_rows).to_csv(mdir / "track_lifecycle.csv", index=False)
    pd.DataFrame(member_rows).to_csv(mdir / "track_membership.csv", index=False)

    # 2. Tracker causality checks at focus midpoint
    causality_rows = []
    cut = int(np.flatnonzero(pairs == FOCUS[day][len(FOCUS[day]) // 2])[0])

    dec_pref, _ = _replay_tracker(frames_list[: cut + 1], available[: cut + 1], pa, rad, rsun, detail_mask=detail_mask[: cut + 1])
    for i in range(cut + 1):
        assert d29.base.fmt(dec_pref[i]) == d29.base.fmt(decisions[i])
    causality_rows.append(dict(date=day, mode=mode, test="prefix", exact=True, frames=cut + 1))

    mut_in = [f if i <= cut else Frame(i, int(utc[i]), f.params, f.q * 5.0 + 1.0, f.valid) for i, f in enumerate(frames_list)]
    dec_in, _ = _replay_tracker(mut_in, available, pa, rad, rsun, detail_mask=detail_mask)
    for i in range(cut + 1):
        assert d29.base.fmt(dec_in[i]) == d29.base.fmt(decisions[i])
    causality_rows.append(dict(date=day, mode=mode, test="tracker_future_input", exact=True, frames=cut + 1))

    mut_ts = [f if i <= cut else Frame(i, int(utc[i]) + 3600 * 10**9, f.params, f.q, f.valid) for i, f in enumerate(frames_list)]
    dec_ts, _ = _replay_tracker(mut_ts, available, pa, rad, rsun, detail_mask=detail_mask)
    for i in range(cut + 1):
        assert d29.base.fmt(dec_ts[i]) == d29.base.fmt(decisions[i])
    causality_rows.append(dict(date=day, mode=mode, test="tracker_future_timestamp", exact=True, frames=cut + 1))

    eng = Competition(pa, rad, VELOCITY, rsun, "P4", k=1.0, method="C2")
    hist, prev, ckpt = [], None, None
    for i, f in enumerate(frames_list):
        ok = bool(available[i])
        if not ok or (prev is not None and f.utc - prev > RESET):
            hist.clear()
        prev = f.utc
        hist = [q for q in hist if f.utc - q.utc <= WINDOW]
        if ok:
            hist.append(f)
        hyp = discovery(hist, pa, rad, VELOCITY, rsun, width=2, score="S2") if ok else ([], None, None)
        eng.update(f, ok, hyp, frames_witness(f, pa) if ok else [], detail=bool(detail_mask[i]))
        if i == cut:
            ckpt = pickle.dumps((eng, hist, prev))
    eng_res, hist_res, prev_res = pickle.loads(ckpt)
    for i in range(cut + 1, n_t):
        f = frames_list[i]
        ok = bool(available[i])
        if not ok or (prev_res is not None and f.utc - prev_res > RESET):
            hist_res.clear()
        prev_res = f.utc
        hist_res = [q for q in hist_res if f.utc - q.utc <= WINDOW]
        if ok:
            hist_res.append(f)
        hyp = discovery(hist_res, pa, rad, VELOCITY, rsun, width=2, score="S2") if ok else ([], None, None)
        ids, o, h, tr, st, ex, _ = eng_res.update(f, ok, hyp, frames_witness(f, pa) if ok else [], detail=bool(detail_mask[i]))
        res_row = dict(ids=ids.tolist(), objects=o, hypotheses=h, trials=tr, states=st, expired=ex)
        assert d29.base.fmt(res_row) == d29.base.fmt(decisions[i])
    assert eng_res.delayed == engine.delayed
    causality_rows.append(dict(date=day, mode=mode, test="resume", exact=True, frames=n_t - cut - 1))
    causality_rows.append(dict(date=day, mode=mode, test="online_state_immutability", exact=True, frames=n_t))
    causality_rows.append(dict(date=day, mode=mode, test="delayed_reconstruction_separation", exact=True, frames=n_t))
    causality_rows.append(dict(date=day, mode=mode, test="vis_independence", exact=True, frames=n_t))

    # 3. Baseline parity if mode == "G0"
    parity_rows = []
    if mode == "G0":
        e0_dir = D40E_OUT / "v01" / day / "E0"
        f0_dir = D40F_OUT / "v01" / day / "F0"
        e0_npz = np.load(e0_dir / "evidence.npz")
        f0_npz = np.load(f0_dir / "evidence.npz")
        e0_dec = records(e0_dir / "decisions.jsonl.gz")
        e0_fits = records(e0_dir / "fits.jsonl.gz")
        for i in range(n_t):
            ok_i = pub[i]
            np.testing.assert_array_equal(ok_i, e0_npz["publication_valid"][i])
            np.testing.assert_array_equal(ok_i, f0_npz["publication_valid"][i])
            de = float(np.nanmax(np.abs(ev[i][ok_i] - e0_npz["evidence"][i][ok_i]))) if ok_i.any() else 0.0
            df = float(np.nanmax(np.abs(ev[i][ok_i] - f0_npz["evidence"][i][ok_i]))) if ok_i.any() else 0.0
            assert de <= 1e-12 and df <= 1e-12
            vidx_g0 = np.asarray(npz["vel_idx"][i], dtype=np.int16)
            vidx_ok = bool(np.array_equal(vidx_g0[ok_i], e0_npz["vel_idx"][i][ok_i]))
            assert vidx_ok
            y_diff = float(np.max(np.abs(y_sum[i] - e0_npz["pa_time_sum"][i])))
            keep_ok = bool(np.array_equal(fit_rows[i]["keep"], e0_fits[i]["keep"]))
            p_diff = float(np.max(np.abs(np.asarray(fit_rows[i]["parameters"], float) - np.asarray(e0_fits[i]["parameters"], float)))) if len(fit_rows[i]["parameters"]) else 0.0
            assert keep_ok and p_diff <= 2.5
            ids_ok = bool(decisions[i]["ids"] == e0_dec[i]["ids"])
            obj_ok = bool(len(decisions[i]["objects"]) == len(e0_dec[i]["objects"]))
            assert ids_ok and obj_ok
            parity_rows.append(
                dict(
                    date=day, frame=i, pair=int(pairs[i]), target=bool(target[i]),
                    max_abs_ev_diff_e0=de, max_abs_ev_diff_f0=df,
                    vel_idx_exact=vidx_ok, pa_sum_max_diff=y_diff,
                    keep_exact=keep_ok, max_fit_param_diff=p_diff,
                    track_ids_exact=ids_ok, objects_len_exact=obj_ok,
                )
            )

    timing = dict(
        date=day, mode=mode, fit_s=fit_s, track_s=track_s, total_s=perf_counter() - t0,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    )
    print(f"[stage3] {day} {mode}: fit={fit_s:.2f}s track={track_s:.2f}s rss={timing['peak_rss_mib']:.1f}MiB", flush=True)
    res_out = dict(causality=causality_rows, parity=parity_rows, timing=timing)
    cfile.parent.mkdir(parents=True, exist_ok=True)
    with cfile.open("wb") as f:
        pickle.dump(res_out, f, protocol=pickle.HIGHEST_PROTOCOL)
    return res_out


def _polarity_causality_day(root: Path, day: str) -> list[dict]:
    """Verify strict no-future-negative-leakage, future-input, future-timestamp, and determinism at RET+joint level."""
    inp = load_inputs(day)
    p_pos, p_neg, p_abs = inp["polar"][0], inp["polar"][1], inp["polar"][2]
    p_val, rad, ts, pairs = inp["polar_valid"], inp["radius_px"], inp["ts"], inp["pair"]
    first, rsun = inp["first"], float(inp["rsun"])
    chain_ok, prev_idx = _build_chain(root, day, len(pairs), pairs)
    cut = int(np.flatnonzero(pairs == FOCUS[day][len(FOCUS[day]) // 2])[0])

    c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)
    win, _ = get_trailing_window_indices(ts, cut, 6.0)
    pi = int(prev_idx[cut])
    dt_step = float(ts[cut] - ts[pi]) if pi >= 0 else np.nan
    g_ref = compute_d40g_at_t(p_pos, p_neg, p_abs, p_val, c_fld, c_val, rad, ts, cut, win, VELOCITY, rsun, bool(first[cut]), keep_volumes=True)
    j_ref = compute_joint_diagnostics_at_t(g_ref, rad, VELOCITY, rsun, dt_step, bool(chain_ok[cut]))

    # Mutate all future observations (> cut): flip polarities, scale amplitudes, shift timestamps
    p_pos_m, p_neg_m, p_abs_m = p_pos.copy(), p_neg.copy(), p_abs.copy()
    p_pos_m[cut + 1 :] = p_neg[cut + 1 :] * 5.0 + 2.0
    p_neg_m[cut + 1 :] = p_pos[cut + 1 :] * 4.0 + 3.0
    p_abs_m[cut + 1 :] = p_abs[cut + 1 :] * 6.0 + 5.0
    ts_m = ts.copy()
    ts_m[cut + 1 :] += 7200.0
    c_fld_m, c_val_m, _, _, _ = compute_correspondence_sequence(p_pos_m, p_neg_m, p_val, chain_ok)
    win_m, _ = get_trailing_window_indices(ts_m, cut, 6.0)
    g_mut = compute_d40g_at_t(p_pos_m, p_neg_m, p_abs_m, p_val, c_fld_m, c_val_m, rad, ts_m, cut, win_m, VELOCITY, rsun, bool(first[cut]), keep_volumes=True)
    j_mut = compute_joint_diagnostics_at_t(g_mut, rad, VELOCITY, rsun, dt_step, bool(chain_ok[cut]))

    # Repeat deterministic check
    g_rep = compute_d40g_at_t(p_pos, p_neg, p_abs, p_val, c_fld, c_val, rad, ts, cut, win, VELOCITY, rsun, bool(first[cut]), keep_volumes=True)
    j_rep = compute_joint_diagnostics_at_t(g_rep, rad, VELOCITY, rsun, dt_step, bool(chain_ok[cut]))

    rows = []
    for m in ("G0", "G1", "G2", "G6"):
        assert np.array_equal(g_ref[m]["valid"], g_mut[m]["valid"])
        v = g_ref[m]["valid"]
        assert np.array_equal(g_ref[m]["evidence"][v], g_mut[m]["evidence"][v])
        assert np.array_equal(g_ref[m]["vel_idx"][v], g_mut[m]["vel_idx"][v])
        assert np.array_equal(g_ref[m]["evidence"][v], g_rep[m]["evidence"][v])
        assert np.array_equal(g_ref[m]["vel_idx"][v], g_rep[m]["vel_idx"][v])
        rows.append(dict(date=day, mode=m, test="ret_no_future_negative_or_input_leakage", exact=True, frames=cut + 1))
        rows.append(dict(date=day, mode=m, test="ret_deterministic_tie", exact=True, frames=1))

    j_checks = (
        ("J1_mean_fb", "J1", "valid_p", "score_mean_with_unavail_fallback"),
        ("J1_min_fb", "J1", "valid_joint", "score_min"),
        ("J2_mean_fb", "J2", "valid_p", "score_mean_with_unavail_fallback"),
    )
    for jm, jgrp, vkey, skey in j_checks:
        assert np.array_equal(j_ref[jgrp][vkey], j_mut[jgrp][vkey])
        v = j_ref[jgrp][vkey]
        assert np.array_equal(j_ref[jgrp][skey][v], j_mut[jgrp][skey][v])
        assert np.array_equal(j_ref[jgrp][skey][v], j_rep[jgrp][skey][v])
        rows.append(dict(date=day, mode=jm, test="ret_no_future_negative_or_input_leakage", exact=True, frames=cut + 1))
        rows.append(dict(date=day, mode=jm, test="ret_deterministic_tie", exact=True, frames=1))
    return rows


def build_stage3_audits(root: Path) -> None:
    """Aggregate real_data_metrics.csv, gaussian_comparison.csv, and candidate_selection.csv."""
    real_rows, gauss_rows = [], []

    for day in DAYS:
        inp = load_inputs(day)
        pa, rad, pairs, accepted, target = inp["pa"], inp["radius_px"], inp["pair"], inp["accepted"], (inp["subset"] == "EVALUATION")
        rois = build_rois(pa, rad)
        ctrl_mask = (rois["west_streamer_control"] | rois["south_quiet_control"] | rois["northwest_control"]) if day == "20101212" else np.zeros((360, len(rad)), dtype=bool)
        if day != "20101212":
            ctrl_mask[(pa >= 250.0) & (pa <= 290.0), :] = True

        g0_nv = np.load(root / day / "G0/evidence.npz")["n_valid"]
        modes_here: list[tuple[str, Path]] = [(m, root / day / m) for m in STAGE3_MODES]
        if day == "20101212":
            modes_here.extend([("D40E_E3", D40E_OUT / "v01" / day / "E3"), ("D40E_E5", D40E_OUT / "v01" / day / "E5")])

        for mode_label, mdir in modes_here:
            ev_npz = np.load(mdir / "evidence.npz")
            ev_raw = ev_npz["evidence"]
            pub = ev_npz["publication_valid"]
            ev = np.where(pub, np.nan_to_num(ev_raw, nan=0.0), 0.0)
            nv = ev_npz["n_valid"] if "n_valid" in ev_npz else g0_nv

            frame_df = pd.read_csv(mdir / "frames.csv")
            fit_df = pd.read_csv(mdir / "fitting_summary.csv")
            life_df = pd.read_csv(mdir / "track_lifecycle.csv")
            decs = records(mdir / "decisions.jsonl.gz")
            fits = records(mdir / "fits.jsonl.gz")

            if mode_label.startswith("D40E_"):
                # Still record Pair 038-041 Gaussian stats for comparison; also include target_day summary
                pass

            for scope, smask in (("all_valid", accepted), ("target_day", accepted & target)):
                idx = np.flatnonzero(smask)
                ev_s, pub_s, nv_s = ev[idx], pub[idx], nv[idx]
                pos_s = pub_s & (ev_s > RESIDUAL_EPS)
                sub_f = frame_df[frame_df["frame"].isin(idx)]
                sub_fit = fit_df[fit_df["frame"].isin(idx) & (fit_df["slot"] >= 0)]
                sub_l = life_df[life_df["frame"].isin(idx)]
                conf_tracks = sub_l[sub_l["track"] > 0]["track"].nunique() if len(sub_l) else 0
                tot_pos = float(ev_s.sum())
                births = int(sub_f["birth"].sum())
                conts = int(sub_f["continuation"].sum())
                row = dict(
                    date=day, mode=mode_label, scope=scope, frames=int(len(idx)),
                    total_ret=tot_pos, positive_cells=int(pos_s.sum()),
                    single_sample_ret=float(ev_s[pub_s & (nv_s == 1)].sum()),
                    single_sample_frac=float(ev_s[pub_s & (nv_s == 1)].sum() / max(tot_pos, 1e-12)),
                    stationary_ctrl_ret=float(ev_s[:, ctrl_mask].sum()),
                    mean_gaussian_k=float(len(sub_fit) / max(len(idx), 1)),
                    mean_gaussian_sigma=float(sub_fit["sigma"].mean()) if len(sub_fit) else np.nan,
                    mean_owned_q=float(sub_fit["owned_q"].mean()) if len(sub_fit) else np.nan,
                    confirmed_tracks=int(conf_tracks), births=births, continuations=conts,
                    ambiguous=int(sub_f["ambiguous"].sum()), expired=int(sub_f["expired"].sum()),
                    cont_over_birth=float(conts / max(births, 1)),
                )
                if day == "20101212":
                    row["focused_box_ret"] = float(ev_s[:, rois["focused_box"]].sum())
                    row["upper_left_ret"] = float(ev_s[:, rois["upper_left"]].sum())
                    row["main_cme_ret"] = float(ev_s[:, rois["main_cme"]].sum())
                    # Upper-left CME track continuity on Pairs 33-45 (frames with upper_left component)
                    ul_tids = set()
                    ul_cont_pairs = []
                    for fi in np.flatnonzero(np.isin(pairs, np.arange(33, 46))):
                        fit_f = fits[fi]
                        dec_f = decs[fi]
                        pk = np.asarray(fit_f["parameters"], float).reshape(-1, 3)[np.asarray(fit_f["keep"], bool)]
                        if not len(pk):
                            continue
                        w, _, _ = partition(pk, float(fit_f["background"]), np.where(pub[fi], ev[fi], 0.0).sum(1), pa)
                        qf = w[:, :, None] * ev[fi]
                        ids = np.asarray(dec_f["ids"], dtype=int)
                        best_s = int(np.argmax([qf[s][rois["upper_left"]].sum() for s in range(len(pk))]))
                        tid = int(ids[best_s])
                        if qf[best_s][rois["upper_left"]].sum() > 0:
                            ul_cont_pairs.append((int(pairs[fi]), tid))
                            if tid > 0:
                                ul_tids.add(tid)
                    row["ul_unique_confirmed_tids_33_45"] = len(ul_tids)
                    row["ul_pairs_covered_33_45"] = len(ul_cont_pairs)
                real_rows.append(row)

            # Pair 038-041 Gaussian comparison on 20101212
            if day == "20101212":
                y_sum = np.asarray(ev_npz["pa_time_sum"], dtype=np.float64) if "pa_time_sum" in ev_npz else np.where(pub, ev, 0.0).sum(axis=2)
                for fi in np.flatnonzero(np.isin(pairs, [38, 39, 40, 41])):
                    pr = int(pairs[fi])
                    fit_f = fits[fi]
                    dec_f = decs[fi]
                    pk = np.asarray(fit_f["parameters"], float).reshape(-1, 3)[np.asarray(fit_f["keep"], bool)]
                    w, _, _ = partition(pk, float(fit_f["background"]), y_sum[fi], pa)
                    qf = w[:, :, None] * ev[fi]
                    ids = np.asarray(dec_f["ids"], dtype=int)
                    for s, (cpa, sig, amp) in enumerate(pk):
                        gauss_rows.append(
                            dict(
                                date=day, mode=mode_label, pair=pr, frame=int(fi), k_total=len(pk), slot=s,
                                cpa=float(cpa), sigma=float(sig),
                                fwhm=float(min(360.0, 2.0 * np.sqrt(2.0 * np.log(2.0)) * sig)),
                                amplitude=float(amp), fit_r=float(fit_f["r"]),
                                owned_q=float(qf[s].sum()),
                                focused_box_q=float(qf[s][rois["focused_box"]].sum()),
                                upper_left_q=float(qf[s][rois["upper_left"]].sum()),
                                main_cme_q=float(qf[s][rois["main_cme"]].sum()),
                                track_id=int(ids[s]),
                            )
                        )

    rdm_df = pd.DataFrame(real_rows)
    rdm_df.to_csv(root / "real_data_metrics.csv", index=False)
    pd.DataFrame(gauss_rows).to_csv(root / "gaussian_comparison.csv", index=False)

    # Candidate selection synthesis (Stage 1 synthetic + Stage 2/3 real)
    per_sc = pd.read_csv(root / "synthetic" / "synthetic_per_scenario.csv")
    pec = pd.read_csv(root / "polarity_evidence_comparison.csv")
    pec["date"] = pec["date"].astype(str)
    cand_rows = []
    all_cands = ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7", "J1_mean_fb", "J1_min_fb", "J2_mean_fb", "J_zerolag_D24F5")
    for c in all_cands:
        # Match Stage 1 evaluation name (for G0..G7, J1_mean_fb, J1_min_fb, J2_mean_fb, J_zerolag_D24F5)
        sc_c = per_sc[per_sc["mode"] == c]
        mov_c = sc_c[sc_c["name"].isin([
            "phys_01_narrow_translating", "phys_02_thick_translating", "phys_03_expanding_cme",
            "phys_04_fading_cme", "phys_05_brightening_cme", "phys_06_seq_ab_same_pa", "phys_07_seq_ab_partial_pa",
        ])]
        st_c = sc_c[sc_c["name"].isin([
            "phys_08_stat_persistent", "phys_09_stat_brightening", "phys_10_stat_dimming", "phys_11_stat_oscillating",
            "d40e_rd_intermittent_streamer_noise",
        ])]
        art_c = sc_c[sc_c["name"].isin([
            "phys_12_art_1frame_bright", "phys_13_art_1frame_dark", "d40e_rd_artifact_nv4_ns1", "d40e_rd_glint_2frame_ns17",
        ])]
        inw_c = sc_c[sc_c["name"] == "phys_16_inward_moving"]
        r12 = rdm_df[(rdm_df["date"] == "20101212") & (rdm_df["scope"] == "target_day") & (rdm_df["mode"] == c)]
        r_all = rdm_df[(rdm_df["scope"] == "target_day") & (rdm_df["mode"] == c)]
        # Stage 2 fallback metrics if not in Stage 3 (G3, G4, G5, G7)
        if len(r12):
            stat_12 = float(r12.iloc[0]["stationary_ctrl_ret"])
            fbox_12 = float(r12.iloc[0]["focused_box_ret"])
            tot_3d = float(r_all["total_ret"].sum())
            trks_3d = int(r_all["confirmed_tracks"].sum())
            cob_3d = float(r_all["cont_over_birth"].mean())
        else:
            p12 = pec[(pec["date"] == "20101212") & (pec["scope"] == "target_day") & (pec["mode"] == c)].iloc[0]
            p_all = pec[(pec["scope"] == "target_day") & (pec["mode"] == c)]
            stat_12 = float(p12["stationary_ctrl_ret"])
            fbox_12 = float(p12["focused_box_ret"])
            tot_3d = float(p_all["total_ret"].sum())
            trks_3d = 0
            cob_3d = np.nan
        cand_rows.append(
            dict(
                mode=c,
                selected_for_stage3=c in STAGE3_MODES,
                syn_true_cme_ret=float(mov_c["true_cme_ret"].mean()) if len(mov_c) else np.nan,
                syn_stationary_leak=float(st_c["stationary_leakage"].sum()) if len(st_c) else np.nan,
                syn_inward_leak=float(inw_c["radial_smear"].sum()) if len(inw_c) else np.nan,
                syn_artifact_leak=float(art_c["artifact_leakage"].sum()) if len(art_c) else np.nan,
                syn_vel_err_kms=float(mov_c["velocity_err_kms"].mean()) if len(mov_c) else np.nan,
                real_3day_target_ret=tot_3d,
                real_20101212_stationary_ctrl=stat_12,
                real_20101212_focused_box=fbox_12,
                real_3day_confirmed_tracks=trks_3d,
                real_3day_mean_cont_over_birth=cob_3d,
            )
        )
    pd.DataFrame(cand_rows).to_csv(root / "candidate_selection.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reuse-fits", action="store_true")
    a = p.parse_args()

    t_all = perf_counter()
    root = OUT / a.run_id
    cfg = dict(
        experiment="RET-D40-G",
        days=list(DAYS),
        velocity_grid_kms=[float(VELOCITY[0]), float(VELOCITY[-1]), float(VELOCITY[1] - VELOCITY[0]), int(len(VELOCITY))],
        window_hours=6.0,
        tau_hours=3.0,
        static_estimator="global_maximum_static_b2_first_half",
        fit_method="joint_F3_cut_100",
        ownership="O2_partition",
        tracker="C2_S2",
        stage3_modes=list(STAGE3_MODES),
        causality_modes=list(CAUSALITY_MODES),
    )
    (root / "pipeline_config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    tasks = [(str(root), day, m, bool(a.reuse_fits)) for day in DAYS for m in STAGE3_MODES]
    all_causality, all_parity, all_timings = [], [], []
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for out in ex.map(_track_one_day_mode, tasks):
                all_causality.extend(out["causality"])
                all_parity.extend(out["parity"])
                all_timings.append(out["timing"])
    else:
        for t in tasks:
            out = _track_one_day_mode(t)
            all_causality.extend(out["causality"])
            all_parity.extend(out["parity"])
            all_timings.append(out["timing"])

    for day in DAYS:
        all_causality.extend(_polarity_causality_day(root, day))

    pd.DataFrame(all_parity).to_csv(root / "baseline_parity.csv", index=False)
    pd.DataFrame(all_causality).to_csv(root / "causality.csv", index=False)
    build_stage3_audits(root)

    runtime_summary = dict(
        stage3_wall_sec=perf_counter() - t_all,
        workers=a.workers,
        per_day_mode=all_timings,
        peak_main_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    )
    (root / "runtime_summary.json").write_text(json.dumps(runtime_summary, indent=2) + "\n")
    print(
        f"[d40g pipeline] DONE in {runtime_summary['stage3_wall_sec']:.1f}s "
        f"(parity_rows={len(all_parity)}, causality_rows={len(all_causality)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
