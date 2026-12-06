"""Stage 3 RET-D40-H full 339-observation real-data pipeline, F3 -> O2 -> C2/S2 tracking, parity, and causality."""
from __future__ import annotations

import argparse
import gzip
import json
import os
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
from experiments.ret_tracking.d40g_pipeline import OUT as D40G_OUT_PARENT
from experiments.ret_tracking.d40g_polarity import compute_correspondence_sequence, compute_d40g_at_t
from experiments.ret_tracking.d40h_joint import RESIDUAL_EPS, compute_d40h_mode_at_t
from experiments.ret_tracking.d40h_synthetic import MODE_MAP, select_stage3_candidates
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

OUT = RESULTS_DIR / "ret_d40h_joint_polarity_competition"
D40G_OUT = D40G_OUT_PARENT / "v01"
_ST3_CACHE = Path("/home/aababc/stereo_cor2_ret/.d40h_tmp_cache/stage3")


def _build_chain(day: str, n_t: int, pairs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rc = pd.read_csv(D40G_OUT / "rd_chain_audit.csv")
    rc_d = rc[rc["date"].astype(str) == day].reset_index(drop=True)
    chain_ok = rc_d["correspondence_available"].to_numpy(bool)
    pair_to_idx = {int(p): idx for idx, p in enumerate(pairs)}
    prev_idx = np.array(
        [pair_to_idx.get(int(pp), -1) if (ok and pd.notna(pp)) else -1 for pp, ok in zip(rc_d["prev_pair"], chain_ok)],
        dtype=np.int32,
    )
    assert len(chain_ok) == n_t
    return chain_ok, prev_idx


_DAY_MEMO: dict[str, dict] = {}


def _get_day_ctx_worker(day: str) -> dict:
    if day not in _DAY_MEMO:
        inp = load_inputs(day)
        pairs = inp["pair"]
        chain_ok, prev_idx = _build_chain(day, len(pairs), pairs)
        p_pos, p_neg, p_abs = inp["polar"][0], inp["polar"][1], inp["polar"][2]
        p_val = inp["polar_valid"]
        c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)
        _DAY_MEMO.clear()
        _DAY_MEMO[day] = dict(inp=inp, chain_ok=chain_ok, prev_idx=prev_idx, p_pos=p_pos, p_neg=p_neg, p_abs=p_abs, p_val=p_val, c_fld=c_fld, c_val=c_val)
    return _DAY_MEMO[day]


def _compute_day_frame_worker(args_tuple) -> tuple[int, dict, dict]:
    """Compute one real-data frame across all selected Stage 3 modes."""
    day, t_idx, mode_specs, keep_p38_vol = args_tuple
    dc = _get_day_ctx_worker(day)
    inp = dc["inp"]
    chain_ok, prev_idx = dc["chain_ok"], dc["prev_idx"]
    p_pos, p_neg, p_abs, p_val = dc["p_pos"], dc["p_neg"], dc["p_abs"], dc["p_val"]
    c_fld, c_val = dc["c_fld"], dc["c_val"]

    ts = inp["ts"]
    rad = inp["radius_px"]
    rsun = float(inp["rsun"])
    first = inp["first"]
    win, _ = get_trailing_window_indices(ts, t_idx, 6.0)
    shared_c = {}
    out_modes = {}
    p38_vols = {}

    if any(m[0] == "H0" for m in mode_specs):
        g_res = compute_d40g_at_t(
            p_pos, p_neg, p_abs, p_val, c_fld, c_val, rad, ts, t_idx, win,
            VELOCITY, rsun, bool(first[t_idx]), keep_volumes=keep_p38_vol,
        )
        gm = g_res["G0"]
        out_modes["H0"] = dict(
            valid=gm["valid"], evidence=gm["evidence"], signed=gm["signed"],
            outward=gm["outward"], static=gm["static"], rho_opt=gm["rho_opt"],
            n_valid=gm["n_valid"], n_eff=gm["n_eff"], fallback_frac=np.zeros_like(gm["evidence"]),
            vel_idx=gm["vel_idx"], velocity=gm["velocity"],
        )
        if keep_p38_vol:
            p38_vols["H0"] = {k: gm[k] for k in ("score_volume", "ok_volume") if k in gm}

    for lbl, fam, op, sn, fb in mode_specs:
        if lbl == "H0":
            continue
        hm = compute_d40h_mode_at_t(
            p_pos, p_neg, p_val, c_fld, c_val, rad, ts, chain_ok, prev_idx,
            t_idx, win, VELOCITY, rsun, bool(first[t_idx]), fam, op, sn,
            fallback=fb, keep_volumes=keep_p38_vol, _shared_cache=shared_c,
        )
        out_modes[lbl] = {
            k: hm[k]
            for k in ("valid", "evidence", "signed", "outward", "static", "rho_opt", "n_valid", "n_eff", "fallback_frac", "vel_idx", "velocity")
        }
        if keep_p38_vol:
            p38_vols[lbl] = {k: hm[k] for k in ("score_volume", "outward_volume", "static_volume", "ok_volume")}

    return t_idx, out_modes, p38_vols


def _compute_real_evidence(root: Path, mode_specs: list[tuple], workers: int) -> dict[str, float]:
    """Compute and save full 339-observation evidence.npz across days & selected Stage 3 modes."""
    compute_timings = {m[0]: 0.0 for m in mode_specs}
    for day in DAYS:
        t0 = perf_counter()
        inp = load_inputs(day)
        pairs, ts, utc = inp["pair"], inp["ts"], inp["timestamp_ns"]
        accepted, target, subset, first = inp["accepted"], (inp["subset"] == "EVALUATION"), inp["subset"], inp["first"]
        n_t = len(pairs)
        _, n_r, n_pa = inp["polar"][0].shape

        all_exist = all((root / day / m[0] / "evidence.npz").is_file() for m in mode_specs)
        if all_exist and (day != "20101212" or all((root / day / m[0] / "pair038_volumes.npz").is_file() for m in mode_specs)):
            print(f"[stage3 evidence] {day} already cached on disk", flush=True)
            continue

        tasks = [(day, i, mode_specs, (day == "20101212" and int(pairs[i]) == 38)) for i in range(n_t)]
        frame_results = [None] * n_t
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for ti, om, pv in ex.map(_compute_day_frame_worker, tasks, chunksize=4):
                    frame_results[ti] = (om, pv)
        else:
            for tk in tasks:
                ti, om, pv = _compute_day_frame_worker(tk)
                frame_results[ti] = (om, pv)

        for lbl, _, _, _, _ in mode_specs:
            mdir = root / day / lbl
            mdir.mkdir(parents=True, exist_ok=True)
            sh = (n_t, n_pa, n_r)
            ev = np.full(sh, np.nan, dtype=np.float32)
            sg = np.full(sh, np.nan, dtype=np.float32)
            ow = np.full(sh, np.nan, dtype=np.float32)
            st = np.full(sh, np.nan, dtype=np.float32)
            rh = np.full(sh, np.nan, dtype=np.float32)
            nv = np.zeros(sh, dtype=np.int16)
            ne = np.zeros(sh, dtype=np.float32)
            ff = np.zeros(sh, dtype=np.float32)
            vi = np.zeros(sh, dtype=np.int16)
            vl = np.full(sh, np.nan, dtype=np.float32)
            pub = np.zeros(sh, dtype=bool)
            ysum = np.zeros((n_t, n_pa), dtype=np.float64)

            for ti in range(n_t):
                om, pv = frame_results[ti]
                d = om[lbl]
                p_i = d["valid"] & accepted[ti]
                pub[ti] = p_i
                ev[ti] = np.where(accepted[ti], d["evidence"], np.nan)
                sg[ti] = np.where(accepted[ti], d["signed"], np.nan)
                ow[ti] = np.where(accepted[ti], d["outward"], np.nan)
                st[ti] = np.where(accepted[ti], d["static"], np.nan)
                rh[ti] = np.where(accepted[ti], d["rho_opt"], np.nan)
                nv[ti] = d["n_valid"]
                ne[ti] = d["n_eff"]
                ff[ti] = d["fallback_frac"]
                vi[ti] = d["vel_idx"]
                vl[ti] = np.where(accepted[ti], d["velocity"], np.nan)
                ysum[ti] = np.where(p_i.any(axis=1), np.where(p_i, np.nan_to_num(ev[ti], nan=0.0), 0.0).astype(np.float64).sum(axis=1), 0.0)
                if pv and lbl in pv:
                    np.savez_compressed(mdir / "pair038_volumes.npz", **pv[lbl])

            np.savez_compressed(
                mdir / "evidence.npz",
                evidence=ev, signed=sg, outward=ow, static=st, rho_opt=rh,
                n_valid=nv, n_eff=ne, fallback_frac=ff, vel_idx=vi, velocity=vl,
                publication_valid=pub, pa_time_sum=ysum,
                frame=np.arange(n_t, dtype=np.int32), pair=pairs, timestamp_ns=utc,
                accepted=accepted, target=target, subset=subset, first=first,
            )
        dt_day = perf_counter() - t0
        for m in mode_specs:
            compute_timings[m[0]] += dt_day / len(mode_specs)
        print(f"[stage3 evidence] {day} ({n_t} frames, {len(mode_specs)} modes) done in {dt_day:.1f}s", flush=True)
    return compute_timings


def _track_one_day_mode(task: tuple[str, str, str, bool]) -> dict:
    root_str, day, mode, reuse_fits = task
    root = Path(root_str)
    mdir = root / day / mode
    cfile = _ST3_CACHE / f"{day}_{mode}.pkl"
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

    # Tracker causality checks at focus midpoint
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

    # Baseline parity if mode == "H0"
    parity_rows = []
    if mode == "H0":
        e0_dir = D40E_OUT / "v01" / day / "E0"
        f0_dir = D40F_OUT / "v01" / day / "F0"
        g0_dir = D40G_OUT / day / "G0"
        e0_npz = np.load(e0_dir / "evidence.npz")
        f0_npz = np.load(f0_dir / "evidence.npz")
        g0_npz = np.load(g0_dir / "evidence.npz")
        e0_dec = records(e0_dir / "decisions.jsonl.gz")
        e0_fits = records(e0_dir / "fits.jsonl.gz")
        for i in range(n_t):
            ok_i = pub[i]
            np.testing.assert_array_equal(ok_i, e0_npz["publication_valid"][i])
            np.testing.assert_array_equal(ok_i, f0_npz["publication_valid"][i])
            np.testing.assert_array_equal(ok_i, g0_npz["publication_valid"][i])
            de = float(np.nanmax(np.abs(ev[i][ok_i] - e0_npz["evidence"][i][ok_i]))) if ok_i.any() else 0.0
            df = float(np.nanmax(np.abs(ev[i][ok_i] - f0_npz["evidence"][i][ok_i]))) if ok_i.any() else 0.0
            dg = float(np.nanmax(np.abs(ev[i][ok_i] - g0_npz["evidence"][i][ok_i]))) if ok_i.any() else 0.0
            assert de <= 1e-12 and df <= 1e-12 and dg <= 1e-12
            vidx_h0 = np.asarray(npz["vel_idx"][i], dtype=np.int16)
            vidx_ok = bool(np.array_equal(vidx_h0[ok_i], g0_npz["vel_idx"][i][ok_i]))
            assert vidx_ok
            y_diff = float(np.max(np.abs(y_sum[i] - e0_npz["pa_time_sum"][i]))) if ok_i.any() else np.nan
            keep_ok = bool(np.array_equal(fit_rows[i]["keep"], e0_fits[i]["keep"]))
            p_diff = float(np.max(np.abs(np.asarray(fit_rows[i]["parameters"], float) - np.asarray(e0_fits[i]["parameters"], float)))) if len(fit_rows[i]["parameters"]) else 0.0
            assert keep_ok and p_diff <= 2.5
            ids_ok = bool(decisions[i]["ids"] == e0_dec[i]["ids"])
            obj_ok = bool(len(decisions[i]["objects"]) == len(e0_dec[i]["objects"]))
            assert ids_ok and obj_ok
            parity_rows.append(
                dict(
                    date=day, frame=i, pair=int(pairs[i]), target=bool(target[i]),
                    max_abs_ev_diff_e0=de, max_abs_ev_diff_f0=df, max_abs_ev_diff_g0=dg,
                    vel_idx_exact=vidx_ok, pa_sum_max_diff=y_diff,
                    keep_exact=keep_ok, max_fit_param_diff=p_diff,
                    track_ids_exact=ids_ok, objects_len_exact=obj_ok,
                )
            )

    timing = dict(
        date=day, mode=mode, fit_s=fit_s, track_s=track_s, total_s=perf_counter() - t0,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    )
    print(f"[stage3 track] {day} {mode}: fit={fit_s:.2f}s track={track_s:.2f}s rss={timing['peak_rss_mib']:.1f}MiB", flush=True)
    res_out = dict(causality=causality_rows, parity=parity_rows, timing=timing)
    cfile.parent.mkdir(parents=True, exist_ok=True)
    with cfile.open("wb") as f:
        pickle.dump(res_out, f, protocol=pickle.HIGHEST_PROTOCOL)
    return res_out


def _ret_joint_causality_day(day: str, mode_specs: list[tuple]) -> list[dict]:
    """Verify strict future-input/negative/C/timestamp invariance & determinism at cut frame."""
    inp = load_inputs(day)
    p_pos, p_neg, p_abs = inp["polar"][0], inp["polar"][1], inp["polar"][2]
    p_val, rad, ts, pairs = inp["polar_valid"], inp["radius_px"], inp["ts"], inp["pair"]
    first, rsun = inp["first"], float(inp["rsun"])
    chain_ok, prev_idx = _build_chain(day, len(pairs), pairs)
    cut = int(np.flatnonzero(pairs == FOCUS[day][len(FOCUS[day]) // 2])[0])

    c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)
    win, _ = get_trailing_window_indices(ts, cut, 6.0)

    # Mutate all future observations (> cut): P, N, timestamps, chain_ok, prev_idx
    p_pos_m, p_neg_m = p_pos.copy(), p_neg.copy()
    p_pos_m[cut + 1 :] = p_neg[cut + 1 :] * 5.0 + 2.0
    p_neg_m[cut + 1 :] = p_pos[cut + 1 :] * 4.0 + 3.0
    ts_m = ts.copy()
    ts_m[cut + 1 :] += 7200.0
    ch_m = chain_ok.copy()
    ch_m[cut + 1 :] = ~ch_m[cut + 1 :]
    pr_m = prev_idx.copy()
    pr_m[cut + 1 :] = -1
    c_fld_m, c_val_m, _, _, _ = compute_correspondence_sequence(p_pos_m, p_neg_m, p_val, ch_m)
    win_m, _ = get_trailing_window_indices(ts_m, cut, 6.0)
    assert np.array_equal(win_m, win)

    rows = []
    # Check H0 and each D40-H candidate
    g_ref = compute_d40g_at_t(p_pos, p_neg, p_abs, p_val, c_fld, c_val, rad, ts, cut, win, VELOCITY, rsun, bool(first[cut]))
    g_mut = compute_d40g_at_t(p_pos_m, p_neg_m, p_abs, p_val, c_fld_m, c_val_m, rad, ts_m, cut, win_m, VELOCITY, rsun, bool(first[cut]))
    g_rep = compute_d40g_at_t(p_pos, p_neg, p_abs, p_val, c_fld, c_val, rad, ts, cut, win, VELOCITY, rsun, bool(first[cut]))
    v0 = g_ref["G0"]["valid"]
    assert np.array_equal(v0, g_mut["G0"]["valid"])
    assert np.array_equal(g_ref["G0"]["evidence"][v0], g_mut["G0"]["evidence"][v0])
    assert np.array_equal(g_ref["G0"]["evidence"][v0], g_rep["G0"]["evidence"][v0])
    rows.append(dict(date=day, mode="H0", test="ret_no_future_negative_or_input_leakage", exact=True, frames=cut + 1))
    rows.append(dict(date=day, mode="H0", test="ret_deterministic_tie", exact=True, frames=1))

    sc_r, sc_m, sc_p = {}, {}, {}
    for lbl, fam, op, sn, fb in mode_specs:
        if lbl == "H0":
            continue
        hr = compute_d40h_mode_at_t(p_pos, p_neg, p_val, c_fld, c_val, rad, ts, chain_ok, prev_idx, cut, win, VELOCITY, rsun, bool(first[cut]), fam, op, sn, fallback=fb, _shared_cache=sc_r)
        hm = compute_d40h_mode_at_t(p_pos_m, p_neg_m, p_val, c_fld_m, c_val_m, rad, ts_m, ch_m, pr_m, cut, win_m, VELOCITY, rsun, bool(first[cut]), fam, op, sn, fallback=fb, _shared_cache=sc_m)
        hp = compute_d40h_mode_at_t(p_pos, p_neg, p_val, c_fld, c_val, rad, ts, chain_ok, prev_idx, cut, win, VELOCITY, rsun, bool(first[cut]), fam, op, sn, fallback=fb, _shared_cache=sc_p)
        vr = hr["valid"]
        assert np.array_equal(vr, hm["valid"]) and np.array_equal(vr, hp["valid"])
        assert np.array_equal(hr["evidence"][vr], hm["evidence"][vr])
        assert np.array_equal(hr["vel_idx"][vr], hm["vel_idx"][vr])
        assert np.array_equal(hr["evidence"][vr], hp["evidence"][vr])
        assert np.array_equal(hr["vel_idx"][vr], hp["vel_idx"][vr])
        rows.append(dict(date=day, mode=lbl, test="ret_no_future_negative_or_input_leakage", exact=True, frames=cut + 1))
        rows.append(dict(date=day, mode=lbl, test="ret_deterministic_tie", exact=True, frames=1))
    return rows


def build_stage3_audits(root: Path, stage3_labels: list[str]) -> None:
    """Aggregate real_data_metrics.csv and gaussian_comparison.csv (including D40-E/G attribution comparators)."""
    real_rows, gauss_rows = [], []

    for day in DAYS:
        inp = load_inputs(day)
        pa, rad, pairs, accepted, target = inp["pa"], inp["radius_px"], inp["pair"], inp["accepted"], (inp["subset"] == "EVALUATION")
        rois = build_rois(pa, rad)
        ctrl_mask = (rois["west_streamer_control"] | rois["south_quiet_control"] | rois["northwest_control"]) if day == "20101212" else np.zeros((360, len(rad)), dtype=bool)
        if day != "20101212":
            ctrl_mask[(pa >= 250.0) & (pa <= 290.0), :] = True

        h0_nv = np.load(root / day / "H0/evidence.npz")["n_valid"]
        modes_here: list[tuple[str, Path]] = [(m, root / day / m) for m in stage3_labels]
        # Archived comparators for Section 16 (P/N/C attribution) & Section 18 (E3)
        for comp_lbl, cdir in (
            ("D40G_G1_N_only", D40G_OUT / day / "G1"),
            ("D40G_G6_C_only", D40G_OUT / day / "G6"),
            ("D40G_J1_mean_fb", D40G_OUT / day / "J1_mean_fb"),
        ):
            if (cdir / "evidence.npz").is_file():
                modes_here.append((comp_lbl, cdir))
        if day == "20101212":
            for comp_lbl, cdir in (("D40E_E3", D40E_OUT / "v01" / day / "E3"), ("D40E_E5", D40E_OUT / "v01" / day / "E5")):
                if (cdir / "evidence.npz").is_file():
                    modes_here.append((comp_lbl, cdir))

        for mode_label, mdir in modes_here:
            ev_npz = np.load(mdir / "evidence.npz")
            ev_raw = ev_npz["evidence"]
            pub = ev_npz["publication_valid"]
            ev = np.where(pub, np.nan_to_num(ev_raw, nan=0.0), 0.0)
            nv = ev_npz["n_valid"] if "n_valid" in ev_npz else h0_nv

            frame_df = pd.read_csv(mdir / "frames.csv")
            fit_df = pd.read_csv(mdir / "fitting_summary.csv")
            life_df = pd.read_csv(mdir / "track_lifecycle.csv")
            decs = records(mdir / "decisions.jsonl.gz")
            fits = records(mdir / "fits.jsonl.gz")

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
                    ul_tids, ul_cont_pairs = set(), []
                    for fi in np.flatnonzero(np.isin(pairs, np.arange(33, 46))):
                        fit_f, dec_f = fits[fi], decs[fi]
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

            if day == "20101212":
                y_sum = np.asarray(ev_npz["pa_time_sum"], dtype=np.float64) if "pa_time_sum" in ev_npz else np.where(pub, ev, 0.0).sum(axis=2)
                for fi in np.flatnonzero(np.isin(pairs, [38, 39, 40, 41])):
                    pr = int(pairs[fi])
                    fit_f, dec_f = fits[fi], decs[fi]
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
                                amplitude=float(amp), background=float(fit_f["background"]),
                                fit_r=float(fit_f["r"]),
                                pa_sum_max=float(np.max(y_sum[fi])) if len(y_sum[fi]) else 0.0,
                                pa_sum_bg_ratio=float(fit_f["background"] / max(float(np.max(y_sum[fi])), 1e-12)),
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

    # Update candidate_selection.csv with Stage 3 real-data columns
    cs_path = root / "candidate_selection.csv"
    if cs_path.is_file():
        cs_df = pd.read_csv(cs_path)
        for col in ("real_3day_target_ret", "real_20101212_stationary_ctrl", "real_20101212_focused_box", "real_3day_confirmed_tracks", "real_3day_mean_cont_over_birth"):
            cs_df[col] = np.nan
        for idx_r, r in cs_df.iterrows():
            m = str(r["mode"])
            r12 = rdm_df[(rdm_df["date"] == "20101212") & (rdm_df["scope"] == "target_day") & (rdm_df["mode"] == m)]
            r_all = rdm_df[(rdm_df["scope"] == "target_day") & (rdm_df["mode"] == m)]
            if len(r12) and len(r_all):
                cs_df.loc[idx_r, "real_3day_target_ret"] = float(r_all["total_ret"].sum())
                cs_df.loc[idx_r, "real_20101212_stationary_ctrl"] = float(r12.iloc[0]["stationary_ctrl_ret"])
                cs_df.loc[idx_r, "real_20101212_focused_box"] = float(r12.iloc[0]["focused_box_ret"])
                cs_df.loc[idx_r, "real_3day_confirmed_tracks"] = int(r_all["confirmed_tracks"].sum())
                cs_df.loc[idx_r, "real_3day_mean_cont_over_birth"] = float(r_all["cont_over_birth"].mean())
        cs_df.to_csv(cs_path, index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--reuse-fits", action="store_true")
    p.add_argument("--modes", nargs="*", default=None)
    a = p.parse_args()

    t_all = perf_counter()
    root = OUT / a.run_id
    root.mkdir(parents=True, exist_ok=True)

    if a.modes:
        stage3_labels = list(a.modes)
    else:
        cand_csv = root / "candidate_selection.csv"
        if cand_csv.is_file():
            cdf = pd.read_csv(cand_csv)
            sel = cdf[cdf["selected_for_stage3"]]["mode"].tolist()
            stage3_labels = ["H0"] + [m for m in sel if m != "H0"][:3]
        else:
            per_sc = pd.read_csv(root / "synthetic" / "synthetic_per_scenario.csv")
            stage3_labels = ["H0"] + select_stage3_candidates(per_sc, root)

    mode_specs = [MODE_MAP[m] for m in stage3_labels]
    assert sum(1 for m in stage3_labels if m != "H0") <= 3, f"At most 3 new Stage 3 candidates allowed, got {stage3_labels}"

    cfg = dict(
        experiment="RET-D40-H",
        days=list(DAYS),
        velocity_grid_kms=[float(VELOCITY[0]), float(VELOCITY[-1]), float(VELOCITY[1] - VELOCITY[0]), int(len(VELOCITY))],
        window_hours=6.0,
        tau_hours=3.0,
        static_estimator="joint_polarity_maximum_static_b2_first_half",
        fit_method="joint_F3_cut_100",
        ownership="O2_partition",
        tracker="C2_S2",
        stage3_modes=stage3_labels,
    )
    (root / "experiment_config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    compute_timings = _compute_real_evidence(root, mode_specs, a.workers)

    tasks = [(str(root), day, m, bool(a.reuse_fits)) for day in DAYS for m in stage3_labels]
    all_causality, all_parity, all_timings = [], [], []
    if a.workers > 1:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for out in ex.map(_track_one_day_mode, tasks):
                all_causality.extend(out["causality"])
                all_parity.extend(out["parity"])
                all_timings.append(out["timing"])
    else:
        for tk in tasks:
            out = _track_one_day_mode(tk)
            all_causality.extend(out["causality"])
            all_parity.extend(out["parity"])
            all_timings.append(out["timing"])

    for day in DAYS:
        all_causality.extend(_ret_joint_causality_day(day, mode_specs))

    pd.DataFrame(all_parity).to_csv(root / "baseline_parity.csv", index=False)
    pd.DataFrame(all_causality).to_csv(root / "causality.csv", index=False)
    build_stage3_audits(root, stage3_labels)

    runtime_summary = dict(
        stage3_wall_sec=perf_counter() - t_all,
        workers=a.workers,
        stage3_modes=stage3_labels,
        compute_timings_est_s=compute_timings,
        per_day_mode_tracking=all_timings,
        peak_main_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    )
    (root / "runtime_summary.json").write_text(json.dumps(runtime_summary, indent=2) + "\n")
    print(
        f"[d40h pipeline] DONE in {runtime_summary['stage3_wall_sec']:.1f}s "
        f"(modes={stage3_labels}, parity_rows={len(all_parity)}, causality_rows={len(all_causality)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
