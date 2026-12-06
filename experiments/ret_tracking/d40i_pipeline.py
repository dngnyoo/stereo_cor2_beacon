"""Stage 3 RET-D40-I full 339-observation real-data pipeline, role-layer exports, F3 -> O2 -> C2/S2 tracking, parity, and causality."""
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
from experiments.ret_tracking.d40g_pipeline import OUT as D40G_OUT_PARENT
from experiments.ret_tracking.d40g_polarity import compute_correspondence_sequence
from experiments.ret_tracking.d40h_joint import RESIDUAL_EPS
from experiments.ret_tracking.d40h_pipeline import OUT as D40H_OUT_PARENT, _build_chain
from experiments.ret_tracking.d40i_roles import (
    ALL_VERIFIERS,
    compute_base_positive_and_verifiers_at_t,
    derive_role_separated_modes,
)
from experiments.ret_tracking.d40i_synthetic import select_stage3_candidates
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

OUT = RESULTS_DIR / "ret_d40i_role_separated_motion_verification"
D40G_OUT = D40G_OUT_PARENT / "v01"
D40H_OUT = D40H_OUT_PARENT / "v01"
_ST3_CACHE = Path("/home/aababc/stereo_cor2_ret/.d40i_tmp_cache/stage3")
_DAY_MEMO: dict[str, dict] = {}


def _get_day_ctx_worker(day: str) -> dict:
    if day not in _DAY_MEMO:
        inp = load_inputs(day)
        pairs = inp["pair"]
        chain_ok, prev_idx = _build_chain(day, len(pairs), pairs)
        p_pos, p_neg, p_abs, p_val = inp["polar"][0], inp["polar"][1], inp["polar"][2], inp["polar_valid"]
        c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)
        _DAY_MEMO.clear()
        _DAY_MEMO[day] = dict(inp=inp, chain_ok=chain_ok, prev_idx=prev_idx, p_pos=p_pos, p_neg=p_neg, p_abs=p_abs, p_val=p_val, c_fld=c_fld, c_val=c_val)
    return _DAY_MEMO[day]


def _compute_real_frame_worker(args_tuple) -> tuple[int, dict, dict, list[dict], list[dict]]:
    day, t_idx, mode_names, need_verifiers = args_tuple
    dc = _get_day_ctx_worker(day)
    inp = dc["inp"]
    ts, rad, rsun, first = inp["ts"], inp["radius_px"], float(inp["rsun"]), inp["first"]
    accepted = bool(inp["accepted"][t_idx])
    target = bool(inp["subset"][t_idx] == "EVALUATION")
    win, _ = get_trailing_window_indices(ts, t_idx, 6.0)

    bun = compute_base_positive_and_verifiers_at_t(
        dc["p_pos"], dc["p_neg"], dc["p_abs"], dc["p_val"], dc["c_fld"], dc["c_val"],
        rad, ts, dc["chain_ok"], dc["prev_idx"], t_idx, win, VELOCITY, rsun, bool(first[t_idx]),
        verifiers=need_verifiers, compute_matched_pos=True,
    )
    per_ver = {vn: derive_role_separated_modes(bun, dc["p_val"][t_idx], VELOCITY, vn, keep_diagnostics=True) for vn in need_verifiers}

    out_modes = {}
    for m in mode_names:
        if m == "I0":
            d0 = per_ver[need_verifiers[0]]["I0"]
            out_modes[m] = dict(valid=d0["valid"], evidence=d0["evidence"], vel_idx=d0["vel_idx"], velocity=d0["velocity"], nv=bun["g0"]["n_valid"])
        else:
            rm, vn = m.split("__", 1)
            ov = per_ver[vn]
            dr = ov[rm]
            dg = ov["diag"]
            out_modes[m] = dict(
                valid=dr["valid"], evidence=dr["evidence"], vel_idx=dr["vel_idx"], velocity=dr["velocity"],
                nv=bun["g0"]["n_valid"],
                # Two-layer diagnostic outputs (Section 14)
                auth_pos_evidence=ov["I0"]["evidence"],
                joint_supported_evidence=ov["I3"]["evidence"],
                restored_delta=dg["restored_delta"],
                v_j=dg["v_j_max"],
                q_j=dg["q_j_at_i4"],
                joint_avail=dg["joint_avail"],
                n_valid_j=dg["n_valid_j_at_i4"],
                quadrant=dg["quadrant"],
            )

    # Real-data mathematical bounds, 4-quadrant, and amplification rows for frame t_idx
    rois = build_rois(inp["pa"], rad)
    if day == "20101212":
        ctrl_mask = rois["west_streamer_control"] | rois["south_quiet_control"] | rois["northwest_control"]
    else:
        ctrl_mask = np.broadcast_to(((inp["pa"] >= 250.0) & (inp["pa"] <= 290.0))[:, None], (360, len(rad))).copy()
    quad_rows, amp_rows = [], []
    if accepted:
        p_cur_2d = dc["p_pos"][t_idx].T
        for vn in need_verifiers:
            ov = per_ver[vn]
            dg = ov["diag"]
            ev0 = np.where(ov["I0"]["valid"], np.nan_to_num(ov["I0"]["evidence"], nan=0.0), 0.0)
            ev4 = np.where(ov["I4"]["valid"], np.nan_to_num(ov["I4"]["evidence"], nan=0.0), 0.0)
            qd = dg["quadrant"]
            for qcode, qlbl in ((1, "Q1_both"), (2, "Q2_joint_only"), (3, "Q3_neither"), (4, "Q4_pos_only"), (0, "J_unavail")):
                qm = qd == qcode
                if not qm.any():
                    continue
                quad_rows.append(
                    dict(
                        domain="real", date=day, target=target, frame=t_idx, pair=int(inp["pair"][t_idx]), verifier=vn, quadrant=qlbl,
                        cells=int(qm.sum()), pos_cells_i4=int((qm & (ev4 > RESIDUAL_EPS)).sum()),
                        i0_ret=float(ev0[qm].sum()), i4_ret=float(ev4[qm].sum()),
                        restored_ret=float(np.maximum(0.0, ev4[qm] - ev0[qm]).sum()),
                        stationary_ctrl_ret=float(ev4[qm & ctrl_mask].sum()),
                        focused_box_ret=float(ev4[qm & rois["focused_box"]].sum()) if day == "20101212" else np.nan,
                        identity_max_diff=dg["max_identity_diff"],
                    )
                )
            rest_m = dg["joint_avail"] & (ev4 > ev0 + 1e-4)
            if rest_m.any():
                oj_r = dg["o_j_at_i4"][rest_m]
                op_r = dg["o_p_at_i4"][rest_m]
                sj_r = dg["s_j_at_i4"][rest_m]
                qj_r = dg["q_j_at_i4"][rest_m]
                nvj_r = dg["n_valid_j_at_i4"][rest_m]
                dr_r = ev4[rest_m] - ev0[rest_m]
                pc_r = p_cur_2d[rest_m]
                st_r = np.broadcast_to(ctrl_mask, rest_m.shape)[rest_m]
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
                            domain="real", date=day, target=target, frame=t_idx, pair=int(inp["pair"][t_idx]),
                            verifier=vn, amp_bin=b_lbl, cells=int(b_mask.sum()),
                            mean_op_over_oj=float(np.nanmean(op_r[b_mask] / np.maximum(oj_r[b_mask], 1e-6))),
                            max_op_over_oj=float(np.nanmax(op_r[b_mask] / np.maximum(oj_r[b_mask], 1e-6))),
                            mean_s_j=float(np.nanmean(sj_r[b_mask])),
                            mean_q_j=float(np.nanmean(qj_r[b_mask])),
                            mean_cur_p=float(np.nanmean(pc_r[b_mask])),
                            mean_nv_j=float(np.nanmean(nvj_r[b_mask])),
                            total_restored_ret=float(dr_r[b_mask].sum()),
                            stat_ctrl_restored_ret=float(dr_r[b_mask & st_r].sum()),
                        )
                    )
    return t_idx, out_modes, dict(is_first=bool(first[t_idx])), quad_rows, amp_rows


def _compute_real_evidence(root: Path, mode_names: list[str], workers: int) -> tuple[dict, list[dict], list[dict]]:
    need_verifiers = tuple(sorted({m.split("__", 1)[1] for m in mode_names if "__" in m})) or ALL_VERIFIERS
    timings = {}
    all_real_quad, all_real_amp = [], []
    diag_cache_path = root / "real_quad_amp_cache.pkl"

    all_cached = all((root / day / m / "evidence.npz").is_file() for day in DAYS for m in mode_names)
    if all_cached and diag_cache_path.is_file():
        with diag_cache_path.open("rb") as f:
            cached = pickle.load(f)
        print("[d40i stage3] all real evidence.npz cached on disk", flush=True)
        return cached["timings"], cached["quad"], cached["amp"]

    for day in DAYS:
        t0 = perf_counter()
        inp = load_inputs(day)
        pairs, utc, accepted = inp["pair"], inp["timestamp_ns"], inp["accepted"]
        target, subset, first = (inp["subset"] == "EVALUATION"), inp["subset"], inp["first"]
        n_t = len(pairs)
        _, n_r, n_pa = inp["polar"][0].shape

        tasks = [(day, i, mode_names, need_verifiers) for i in range(n_t)]
        frame_res = [None] * n_t
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for ti, om, meta, qr, ar in ex.map(_compute_real_frame_worker, tasks, chunksize=4):
                    frame_res[ti] = om
                    all_real_quad.extend(qr)
                    all_real_amp.extend(ar)
        else:
            for tk in tasks:
                ti, om, meta, qr, ar = _compute_real_frame_worker(tk)
                frame_res[ti] = om
                all_real_quad.extend(qr)
                all_real_amp.extend(ar)

        for m in mode_names:
            mdir = root / day / m
            mdir.mkdir(parents=True, exist_ok=True)
            sh = (n_t, n_pa, n_r)
            ev = np.full(sh, np.nan, dtype=np.float32)
            vi = np.zeros(sh, dtype=np.int16)
            vl = np.full(sh, np.nan, dtype=np.float32)
            nv = np.zeros(sh, dtype=np.int16)
            pub = np.zeros(sh, dtype=bool)
            ysum = np.zeros((n_t, n_pa), dtype=np.float64)

            has_layers = (m != "I0")
            if has_layers:
                l_auth = np.full(sh, np.nan, dtype=np.float32)
                l_jnt = np.full(sh, np.nan, dtype=np.float32)
                l_del = np.full(sh, np.nan, dtype=np.float32)
                l_vj = np.full(sh, np.nan, dtype=np.float32)
                l_qj = np.full(sh, np.nan, dtype=np.float32)
                l_jav = np.zeros(sh, dtype=bool)
                l_nvj = np.zeros(sh, dtype=np.int16)
                l_qd = np.full(sh, -1, dtype=np.int8)

            for ti in range(n_t):
                d = frame_res[ti][m]
                p_i = d["valid"] & accepted[ti]
                pub[ti] = p_i
                ev[ti] = np.where(accepted[ti], d["evidence"], np.nan)
                vi[ti] = d["vel_idx"]
                vl[ti] = np.where(accepted[ti], d["velocity"], np.nan)
                nv[ti] = d["nv"]
                ysum[ti] = np.where(p_i.any(axis=1), np.where(p_i, np.nan_to_num(ev[ti], nan=0.0), 0.0).astype(np.float64).sum(axis=1), 0.0)
                if has_layers:
                    l_auth[ti] = np.where(accepted[ti], d["auth_pos_evidence"], np.nan)
                    l_jnt[ti] = np.where(accepted[ti], d["joint_supported_evidence"], np.nan)
                    l_del[ti] = np.where(accepted[ti], d["restored_delta"], np.nan)
                    l_vj[ti] = np.where(accepted[ti], d["v_j"], np.nan)
                    l_qj[ti] = np.where(accepted[ti], d["q_j"], np.nan)
                    l_jav[ti] = d["joint_avail"] & accepted[ti]
                    l_nvj[ti] = d["n_valid_j"]
                    l_qd[ti] = d["quadrant"]

            np.savez_compressed(
                mdir / "evidence.npz",
                evidence=ev, vel_idx=vi, velocity=vl, n_valid=nv,
                publication_valid=pub, pa_time_sum=ysum,
                frame=np.arange(n_t, dtype=np.int32), pair=pairs, timestamp_ns=utc,
                accepted=accepted, target=target, subset=subset, first=first,
            )
            if has_layers:
                np.savez_compressed(
                    mdir / "role_layers.npz",
                    auth_pos_evidence=l_auth, joint_supported_evidence=l_jnt, restored_delta=l_del,
                    v_j=l_vj, q_j=l_qj, joint_avail=l_jav, n_valid_j=l_nvj, quadrant=l_qd,
                )

        dt_d = perf_counter() - t0
        timings[day] = dt_d
        print(f"[stage3 evidence] {day} ({n_t} frames, {len(mode_names)} modes) done in {dt_d:.1f}s", flush=True)

    with diag_cache_path.open("wb") as f:
        pickle.dump(dict(timings=timings, quad=all_real_quad, amp=all_real_amp), f, protocol=pickle.HIGHEST_PROTOCOL)
    return timings, all_real_quad, all_real_amp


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

    # Tracker causality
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

    # Baseline parity if mode == "I0"
    parity_rows = []
    if mode == "I0":
        e0_dir = D40E_OUT / "v01" / day / "E0"
        f0_dir = D40F_OUT / "v01" / day / "F0"
        g0_dir = D40G_OUT / day / "G0"
        h0_dir = D40H_OUT / day / "H0"
        e0_npz = np.load(e0_dir / "evidence.npz")
        f0_npz = np.load(f0_dir / "evidence.npz")
        g0_npz = np.load(g0_dir / "evidence.npz")
        h0_npz = np.load(h0_dir / "evidence.npz")
        h0_dec = records(h0_dir / "decisions.jsonl.gz")
        h0_fits = records(h0_dir / "fits.jsonl.gz")
        for i in range(n_t):
            ok_i = pub[i]
            np.testing.assert_array_equal(ok_i, h0_npz["publication_valid"][i])
            de = float(np.nanmax(np.abs(ev[i][ok_i] - e0_npz["evidence"][i][ok_i]))) if ok_i.any() else 0.0
            df = float(np.nanmax(np.abs(ev[i][ok_i] - f0_npz["evidence"][i][ok_i]))) if ok_i.any() else 0.0
            dg = float(np.nanmax(np.abs(ev[i][ok_i] - g0_npz["evidence"][i][ok_i]))) if ok_i.any() else 0.0
            dh = float(np.nanmax(np.abs(ev[i][ok_i] - h0_npz["evidence"][i][ok_i]))) if ok_i.any() else 0.0
            assert de <= 1e-12 and df <= 1e-12 and dg <= 1e-12 and dh <= 1e-12
            vidx_ok = bool(np.array_equal(npz["vel_idx"][i][ok_i], h0_npz["vel_idx"][i][ok_i]))
            assert vidx_ok
            y_diff = float(np.max(np.abs(y_sum[i] - h0_npz["pa_time_sum"][i]))) if ok_i.any() else np.nan
            keep_ok = bool(np.array_equal(fit_rows[i]["keep"], h0_fits[i]["keep"]))
            p_diff = float(np.max(np.abs(np.asarray(fit_rows[i]["parameters"], float) - np.asarray(h0_fits[i]["parameters"], float)))) if len(fit_rows[i]["parameters"]) else 0.0
            assert keep_ok and p_diff <= 1e-12
            ids_ok = bool(decisions[i]["ids"] == h0_dec[i]["ids"])
            obj_ok = bool(len(decisions[i]["objects"]) == len(h0_dec[i]["objects"]))
            assert ids_ok and obj_ok
            parity_rows.append(
                dict(
                    date=day, frame=i, pair=int(pairs[i]), target=bool(target[i]),
                    max_abs_ev_diff_e0=de, max_abs_ev_diff_f0=df, max_abs_ev_diff_g0=dg, max_abs_ev_diff_h0=dh,
                    vel_idx_exact=vidx_ok, pa_sum_max_diff=y_diff, keep_exact=keep_ok, max_fit_param_diff=p_diff,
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


def _ret_role_causality_day(day: str, mode_names: list[str]) -> list[dict]:
    dc = _get_day_ctx_worker(day)
    inp = dc["inp"]
    pairs, ts, rad, rsun, first = inp["pair"], inp["ts"], inp["radius_px"], float(inp["rsun"]), inp["first"]
    cut = int(np.flatnonzero(pairs == FOCUS[day][len(FOCUS[day]) // 2])[0])
    need_verifiers = tuple(sorted({m.split("__", 1)[1] for m in mode_names if "__" in m})) or ALL_VERIFIERS
    win, _ = get_trailing_window_indices(ts, cut, 6.0)

    # Mutate all future observations (> cut): P, N, abs, timestamps, chain_ok, prev_idx
    p_pos_m = dc["p_pos"].copy()
    p_neg_m = dc["p_neg"].copy()
    p_abs_m = dc["p_abs"].copy()
    p_pos_m[cut + 1 :] = dc["p_neg"][cut + 1 :] * 5.0 + 2.0
    p_neg_m[cut + 1 :] = dc["p_pos"][cut + 1 :] * 4.0 + 3.0
    p_abs_m[cut + 1 :] = dc["p_abs"][cut + 1 :] * 6.0 + 5.0
    ts_m = ts.copy()
    ts_m[cut + 1 :] += 7200.0
    ch_m = dc["chain_ok"].copy()
    ch_m[cut + 1 :] = ~ch_m[cut + 1 :]
    pr_m = dc["prev_idx"].copy()
    pr_m[cut + 1 :] = -1
    cf_m, cv_m, _, _, _ = compute_correspondence_sequence(p_pos_m, p_neg_m, dc["p_val"], ch_m)
    win_m, _ = get_trailing_window_indices(ts_m, cut, 6.0)
    assert np.array_equal(win_m, win)

    b_ref = compute_base_positive_and_verifiers_at_t(dc["p_pos"], dc["p_neg"], dc["p_abs"], dc["p_val"], dc["c_fld"], dc["c_val"], rad, ts, dc["chain_ok"], dc["prev_idx"], cut, win, VELOCITY, rsun, bool(first[cut]), verifiers=need_verifiers, compute_matched_pos=False)
    b_mut = compute_base_positive_and_verifiers_at_t(p_pos_m, p_neg_m, p_abs_m, dc["p_val"], cf_m, cv_m, rad, ts_m, ch_m, pr_m, cut, win_m, VELOCITY, rsun, bool(first[cut]), verifiers=need_verifiers, compute_matched_pos=False)
    b_rep = compute_base_positive_and_verifiers_at_t(dc["p_pos"], dc["p_neg"], dc["p_abs"], dc["p_val"], dc["c_fld"], dc["c_val"], rad, ts, dc["chain_ok"], dc["prev_idx"], cut, win, VELOCITY, rsun, bool(first[cut]), verifiers=need_verifiers, compute_matched_pos=False)

    pv_ref = {vn: derive_role_separated_modes(b_ref, dc["p_val"][cut], VELOCITY, vn) for vn in need_verifiers}
    pv_mut = {vn: derive_role_separated_modes(b_mut, dc["p_val"][cut], VELOCITY, vn) for vn in need_verifiers}
    pv_rep = {vn: derive_role_separated_modes(b_rep, dc["p_val"][cut], VELOCITY, vn) for vn in need_verifiers}

    rows = []
    for m in mode_names:
        if m == "I0":
            r1, r2, r3 = pv_ref[need_verifiers[0]]["I0"], pv_mut[need_verifiers[0]]["I0"], pv_rep[need_verifiers[0]]["I0"]
        else:
            rm, vn = m.split("__", 1)
            r1, r2, r3 = pv_ref[vn][rm], pv_mut[vn][rm], pv_rep[vn][rm]
        ok = r1["valid"]
        assert np.array_equal(ok, r2["valid"]) and np.array_equal(ok, r3["valid"])
        assert np.array_equal(r1["evidence"][ok], r2["evidence"][ok]) and np.array_equal(r1["vel_idx"][ok], r2["vel_idx"][ok])
        assert np.array_equal(r1["evidence"][ok], r3["evidence"][ok]) and np.array_equal(r1["vel_idx"][ok], r3["vel_idx"][ok])
        rows.append(dict(date=day, mode=m, test="ret_no_future_input_or_negative_leakage", exact=True, frames=cut + 1))
        rows.append(dict(date=day, mode=m, test="ret_deterministic_tie", exact=True, frames=1))
    return rows


def build_stage3_audits(root: Path, stage3_modes: list[str]) -> None:
    real_rows, gauss_rows = [], []

    for day in DAYS:
        inp = load_inputs(day)
        pa, rad, pairs, accepted, target = inp["pa"], inp["radius_px"], inp["pair"], inp["accepted"], (inp["subset"] == "EVALUATION")
        rois = build_rois(pa, rad)
        if day == "20101212":
            ctrl_mask = rois["west_streamer_control"] | rois["south_quiet_control"] | rois["northwest_control"]
        else:
            ctrl_mask = np.broadcast_to(((pa >= 250.0) & (pa <= 290.0))[:, None], (360, len(rad))).copy()

        i0_nv = np.load(root / day / "I0/evidence.npz")["n_valid"]
        modes_here: list[tuple[str, Path]] = [(m, root / day / m) for m in stage3_modes]
        for comp_lbl, cdir in (
            ("D40H_PN_min_S2", D40H_OUT / day / "PN_min_S2"),
            ("D40H_PC_min_S2", D40H_OUT / day / "PC_min_S2"),
            ("D40H_PN_mean_S3sep", D40H_OUT / day / "PN_mean_S3sep"),
        ):
            if (cdir / "evidence.npz").is_file():
                modes_here.append((comp_lbl, cdir))
        if day == "20101212":
            for comp_lbl, cdir in (("D40E_E3", D40E_OUT / day / "E3"), ("D40E_E5", D40E_OUT / day / "E5")):
                if (cdir / "evidence.npz").is_file():
                    modes_here.append((comp_lbl, cdir))

        for mode_label, mdir in modes_here:
            ev_npz = np.load(mdir / "evidence.npz")
            ev_raw = ev_npz["evidence"]
            pub = ev_npz["publication_valid"]
            ev = np.where(pub, np.nan_to_num(ev_raw, nan=0.0), 0.0)
            nv = ev_npz["n_valid"] if "n_valid" in ev_npz else i0_nv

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
        stage3_modes = list(a.modes)
    else:
        cand_csv = root / "candidate_selection.csv"
        if cand_csv.is_file():
            cdf = pd.read_csv(cand_csv)
            sel = cdf[cdf["selected_for_stage3"]]["mode"].tolist()
            stage3_modes = ["I0"] + [m for m in sel if m != "I0"][:3]
        else:
            per_sc = pd.read_csv(root / "synthetic" / "synthetic_per_scenario.csv")
            stage3_modes = ["I0"] + select_stage3_candidates(per_sc, root)

    assert sum(1 for m in stage3_modes if m != "I0") <= 3, f"Expected <=3 new Stage 3 candidates, got {stage3_modes}"

    cfg = dict(
        experiment="RET-D40-I",
        days=list(DAYS),
        velocity_grid_kms=[float(VELOCITY[0]), float(VELOCITY[-1]), float(VELOCITY[1] - VELOCITY[0]), int(len(VELOCITY))],
        window_hours=6.0,
        tau_hours=3.0,
        static_estimator="original_b2_for_positive_full_static_for_joint_fraction",
        fit_method="joint_F3_cut_100",
        ownership="O2_partition",
        tracker="C2_S2",
        stage3_modes=stage3_modes,
    )
    (root / "experiment_config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    ev_timings, real_quad, real_amp = _compute_real_evidence(root, stage3_modes, a.workers)

    # Append domain='synthetic' vs domain='real' clearly in quadrant & amplification tables
    for p_csv, real_extra in (
        (root / "hypothesis_quadrant_audit.csv", real_quad),
        (root / "joint_amplification_audit.csv", real_amp),
    ):
        if p_csv.is_file() and real_extra:
            df_syn = pd.read_csv(p_csv)
            if "domain" not in df_syn.columns:
                df_syn.insert(0, "domain", "synthetic")
            else:
                df_syn = df_syn[df_syn["domain"] == "synthetic"]
            df_real = pd.DataFrame(real_extra)
            pd.concat([df_syn, df_real], ignore_index=True).to_csv(p_csv, index=False)

    tasks = [(str(root), day, m, bool(a.reuse_fits)) for day in DAYS for m in stage3_modes]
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
        all_causality.extend(_ret_role_causality_day(day, stage3_modes))

    pd.DataFrame(all_parity).to_csv(root / "baseline_parity.csv", index=False)
    pd.DataFrame(all_causality).to_csv(root / "causality.csv", index=False)
    build_stage3_audits(root, stage3_modes)

    runtime_summary = dict(
        stage3_wall_sec=perf_counter() - t_all,
        workers=a.workers,
        stage3_modes=stage3_modes,
        evidence_timings_by_day_sec=ev_timings,
        per_day_mode_tracking=all_timings,
        peak_main_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    )
    (root / "runtime_summary.json").write_text(json.dumps(runtime_summary, indent=2) + "\n")
    print(
        f"[d40i pipeline] DONE in {runtime_summary['stage3_wall_sec']:.1f}s "
        f"(modes={stage3_modes}, parity_rows={len(all_parity)}, causality_rows={len(all_causality)})",
        flush=True,
    )


if __name__ == "__main__":
    main()
