"""End-to-end RET-D40-D pipeline (D0-D3 + D4 authoritative equality with D2)."""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import resource
import shutil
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
from experiments.ret_tracking.d40b_pipeline import D23, D39, DAYS, RESULTS_DIR, _replay_tracker, load_inputs
from experiments.ret_tracking.d40c_pipeline import OUT as D40C_OUT
from experiments.ret_tracking.d40c_static import compute_local_onset_at_t
from experiments.ret_tracking.d40d_static import (
    EVIDENCE_MODES,
    MODE_LABELS,
    PRIMARY_MODES,
    RESIDUAL_EPS,
    compute_d4_onset_field,
    compute_d40d_volumes_at_t,
    select_d40d_velocity_map,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

OUT = RESULTS_DIR / "ret_d40d_support_gated_onset"


def _write_config(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        experiment="RET-D40-D",
        title="Support-Gated Local Onset Preservation",
        primary_modes=list(PRIMARY_MODES),
        evidence_modes=list(EVIDENCE_MODES),
        mode_labels=MODE_LABELS,
        d4_authoritative_mode="D2",
        residual_eps=RESIDUAL_EPS,
        n_signal_zero_convention="nan",
        dates=list(DAYS),
        window_hours=6.0,
        tau_hours=3.0,
        velocity_grid_kms=[float(VELOCITY[0]), float(VELOCITY[-1]), len(VELOCITY)],
        b2_segment_first_coeff=0.5,
        local_onset_formula="1 - 0.5 * eta",
    )
    (root / "experiment_config.json").write_text(json.dumps(cfg, indent=2) + "\n")


def run_evidence(root: Path, day: str) -> None:
    t_total0 = perf_counter()
    _write_config(root)
    loc = root / day
    loc.mkdir(parents=True, exist_ok=True)
    inp = load_inputs(day)
    p = inp["polar"][0]
    valid = inp["polar_valid"]
    radius = inp["radius_px"]
    ts = inp["ts"]
    rsun = float(inp["rsun"])
    accepted = inp["accepted"]
    first = inp["first"]
    n_t = p.shape[0]

    per_mode = {m: [] for m in EVIDENCE_MODES}
    frozen_d0 = {m: [] for m in EVIDENCE_MODES[1:]}
    ons_frames = []
    d4_frames = []
    parity_rows = []
    focused_vols = {}
    shared_geo = {}

    prep_s = 0.0
    kernel_s = 0.0
    vel_s = 0.0

    with (
        np.load(D40C_OUT / "v01" / day / "C0/evidence.npz") as c0_arc,
        np.load(D40C_OUT / "v01" / day / "C2-S/evidence.npz") as c2s_arc,
    ):
        for i in range(n_t):
            pair = int(inp["pair"][i])
            is_first = bool(first[i])
            win, _ = get_trailing_window_indices(ts, i, 6.0)
            vol = compute_d40d_volumes_at_t(p, valid, radius, ts, i, win, VELOCITY, rsun, 3.0, _shared_geometry=shared_geo)
            prep_s += float(vol["timing"][0])
            kernel_s += float(vol["timing"][1])

            ons = compute_local_onset_at_t(p, valid, ts, i, win, is_first, 3.0)
            ons_frames.append(ons)
            d4o = compute_d4_onset_field(vol, valid[i].T, VELOCITY, ons["coeff_c2s"], is_first)
            d4_frames.append(d4o)

            if day == "20101212" and pair in (38, 39, 40, 41):
                pa_sel = slice(40, 61)
                r_sel = (radius >= 40.0) & (radius <= 60.0)
                for k in ("outward", "B0", "rho_B0", "n_valid", "n_eff", "n_pos", "n_signal", "largest_contrib_frac", "cur_contrib_frac"):
                    focused_vols[f"p{pair}_{k}"] = vol[k][pa_sel, r_sel, :].astype(np.float32 if vol[k].dtype == np.float64 else vol[k].dtype)

            t_v0 = perf_counter()
            d0_sel = select_d40d_velocity_map(vol, "D0", valid[i].T, VELOCITY, ons["coeff_c2s"], is_first)
            per_mode["D0"].append(d0_sel)
            for m in EVIDENCE_MODES[1:]:
                per_mode[m].append(select_d40d_velocity_map(vol, m, valid[i].T, VELOCITY, ons["coeff_c2s"], is_first))
                frozen_d0[m].append(select_d40d_velocity_map(vol, m, valid[i].T, VELOCITY, ons["coeff_c2s"], is_first, frozen_vel_idx=d0_sel["vel_idx"]))
            vel_s += perf_counter() - t_v0

            # Pointwise score-ordering invariant on ordinary observations (D0 <= D3 <= D2 <= D1)
            ok = d0_sel["valid"]
            if not is_first and ok.any():
                ev0 = per_mode["D0"][-1]["evidence"][ok]
                ev3 = per_mode["D3"][-1]["evidence"][ok]
                ev2 = per_mode["D2"][-1]["evidence"][ok]
                ev1 = per_mode["D1"][-1]["evidence"][ok]
                assert np.all(ev0 <= ev3 + 1e-6) and np.all(ev3 <= ev2 + 1e-6) and np.all(ev2 <= ev1 + 1e-6)

            d1_sel = per_mode["D1"][-1]
            np.testing.assert_array_equal(ok, c0_arc["valid"][i])
            np.testing.assert_array_equal(ok & accepted[i], c0_arc["publication_valid"][i])
            d0_ev_diff = float(np.nanmax(np.abs(d0_sel["evidence"][ok] - c0_arc["evidence"][i][ok]))) if ok.any() else 0.0
            d0_vel_mis = int(np.sum(d0_sel["velocity"][ok] != c0_arc["velocity"][i][ok])) if ok.any() else 0
            d0_nv_mis = int(np.sum(d0_sel["n_valid"][ok] != c0_arc["n_valid"][i][ok])) if ok.any() else 0
            d1_ev_diff = float(np.nanmax(np.abs(d1_sel["evidence"][ok] - c2s_arc["evidence"][i][ok]))) if ok.any() else 0.0
            d1_vel_mis = int(np.sum(d1_sel["velocity"][ok] != c2s_arc["velocity"][i][ok])) if ok.any() else 0
            assert d0_ev_diff <= 1e-12 and d0_vel_mis == 0 and d0_nv_mis == 0
            assert d1_ev_diff <= 1e-12 and d1_vel_mis == 0
            parity_rows.append(
                dict(
                    date=day,
                    pair=pair,
                    first=is_first,
                    accepted=bool(accepted[i]),
                    d0_c0_ev_diff=d0_ev_diff,
                    d0_c0_vel_mis=d0_vel_mis,
                    d0_c0_nv_mis=d0_nv_mis,
                    d1_c2s_ev_diff=d1_ev_diff,
                    d1_c2s_vel_mis=d1_vel_mis,
                )
            )
            if (i + 1) % 30 == 0 or i + 1 == n_t:
                print(f"[evidence] {day} {i+1}/{n_t}", flush=True)

    t_io0 = perf_counter()
    pd.DataFrame(parity_rows).to_csv(loc / "baseline_parity.csv", index=False)
    if focused_vols:
        r_sel = (radius >= 40.0) & (radius <= 60.0)
        np.savez_compressed(loc / "focused_roi_volumes.npz", pa=np.arange(40, 61), radius=radius[r_sel], velocity=VELOCITY, **focused_vols)

    ons_stack = {k: np.stack([x[k] for x in ons_frames]) for k in ons_frames[0]}
    d4_stack = {f"d4_{k}": np.stack([x[k] for x in d4_frames]) for k in d4_frames[0]}
    np.savez_compressed(loc / "onset_diagnostics.npz", pair=inp["pair"], utc_ns=inp["timestamp_ns"], accepted=accepted, first=first, **ons_stack, **d4_stack)

    ev_clean_map = {}
    for m in EVIDENCE_MODES:
        frames = per_mode[m]
        data = {k: np.stack([x[k] for x in frames]) for k in frames[0]}
        pub_valid = data["valid"] & accepted[:, None, None]
        ev_clean_map[m] = np.where(pub_valid, np.nan_to_num(data["evidence"], nan=0.0), 0.0).astype(np.float32)

    d0_ev_clean = ev_clean_map["D0"]
    for m in EVIDENCE_MODES:
        dest = loc / m
        dest.mkdir(parents=True, exist_ok=True)
        frames = per_mode[m]
        data = {k: np.stack([x[k] for x in frames]) for k in frames[0]}
        pub_valid = data["valid"] & accepted[:, None, None]
        ev_clean = ev_clean_map[m]
        pa_sum, pa_max, pa_sup = d29.raw.project(ev_clean, pub_valid, 2)
        rad_sum, rad_max, rad_sup = d29.raw.project(ev_clean, pub_valid, 1)

        if m == "D0":
            extra = dict(frozen_evidence=data["evidence"], frozen_signed=data["signed"], frozen_valid=data["valid"])
        else:
            frz = frozen_d0[m]
            extra = dict(
                frozen_evidence=np.stack([x["evidence"] for x in frz]),
                frozen_signed=np.stack([x["signed"] for x in frz]),
                frozen_valid=np.stack([x["valid"] for x in frz]),
            )

        np.savez_compressed(
            dest / "evidence.npz",
            **data,
            **extra,
            v_motion=d0_ev_clean,
            v_onset_increment=np.maximum(0.0, ev_clean - d0_ev_clean).astype(np.float32),
            publication_valid=pub_valid,
            pa_time_sum=pa_sum,
            pa_time_max=pa_max,
            pa_time_support=pa_sup,
            radius_time_sum=rad_sum,
            radius_time_max=rad_max,
            radius_time_support=rad_sup,
            utc_ns=inp["timestamp_ns"],
            pair=inp["pair"],
            radius_px=radius,
            radius_rsun=inp["radius_rsun"],
            channels_kms=VELOCITY,
            first_segment_flag=first,
        )

    io_s = perf_counter() - t_io0
    rt = dict(date=day, frames=int(n_t), profile_prep_s=prep_s, kernel_s=kernel_s, vel_opt_s=vel_s, io_s=io_s, total_s=perf_counter() - t_total0, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
    (loc / "evidence_runtime.json").write_text(json.dumps(rt, indent=2) + "\n")
    print(f"[evidence] {day} done in {rt['total_s']:.2f}s (RSS {rt['peak_rss_mib']:.1f} MiB)", flush=True)


def run_track(root: Path, day: str) -> None:
    t_total0 = perf_counter()
    loc = root / day
    inp = load_inputs(day)
    pa, rad, rsun = inp["pa"], inp["radius_px"], float(inp["rsun"])
    utc, pairs, accepted = inp["timestamp_ns"], inp["pair"], inp["accepted"]
    target = inp["subset"] == "EVALUATION"
    n_t = len(utc)
    cut = 38 if day == "20101212" else 118

    c0_fits_ref = records(D40C_OUT / "v01" / day / "C0/fits.jsonl.gz")
    c0_dec_ref = records(D40C_OUT / "v01" / day / "C0/decisions.jsonl.gz")
    c2s_fits_ref = records(D40C_OUT / "v01" / day / "C2-S/fits.jsonl.gz")
    c2s_dec_ref = records(D40C_OUT / "v01" / day / "C2-S/decisions.jsonl.gz")

    # Verify causal onset & D4 single-sample onset future invariance
    ts_s = inp["ts"]
    p_mut = inp["polar"][0].copy()
    v_mut = inp["polar_valid"].copy()
    ts_mut = ts_s.copy()
    p_mut[cut + 1 :] = p_mut[cut + 1 :] * 4.0 + 3.0
    ts_mut[cut + 1 :] += 3600.0
    win_orig, _ = get_trailing_window_indices(ts_s, cut, 6.0)
    win_mut, _ = get_trailing_window_indices(ts_mut, cut, 6.0)
    ons_o = compute_local_onset_at_t(inp["polar"][0], inp["polar_valid"], ts_s, cut, win_orig, bool(inp["first"][cut]), 3.0)
    ons_m = compute_local_onset_at_t(p_mut, v_mut, ts_mut, cut, win_mut, bool(inp["first"][cut]), 3.0)
    v_o = compute_d40d_volumes_at_t(inp["polar"][0], inp["polar_valid"], rad, ts_s, cut, win_orig, VELOCITY, rsun, 3.0)
    v_m = compute_d40d_volumes_at_t(p_mut, v_mut, rad, ts_mut, cut, win_mut, VELOCITY, rsun, 3.0)
    d4_o = compute_d4_onset_field(v_o, inp["polar_valid"][cut].T, VELOCITY, ons_o["coeff_c2s"], bool(inp["first"][cut]))
    d4_m = compute_d4_onset_field(v_m, v_mut[cut].T, VELOCITY, ons_m["coeff_c2s"], bool(inp["first"][cut]))
    assert np.array_equal(ons_o["coeff_c2s"], ons_m["coeff_c2s"])
    assert np.array_equal(d4_o["e_onset"], d4_m["e_onset"])

    timings = []
    causality_rows = [
        dict(date=day, mode="ALL", test="onset_future_invariance", exact=True, frames=cut + 1),
        dict(date=day, mode="D4", test="d4_onset_future_invariance", exact=True, frames=cut + 1),
    ]

    for m in EVIDENCE_MODES:
        dest = loc / m
        with np.load(dest / "evidence.npz") as f:
            ev = np.where(f["publication_valid"], np.nan_to_num(f["evidence"], nan=0.0), 0.0)
            pub_valid = f["publication_valid"]
            y_sum = f["pa_time_sum"]

        t_fit0 = perf_counter()
        fit_rows, fit_summary_rows, frames_list = [], [], []
        zero_cache = None
        for i in range(n_t):
            y = y_sum[i]
            if not np.any(y > 0):
                if zero_cache is None:
                    zero_cache = fit_row(y, pa, cut=100)
                fit = dict(zero_cache)
            else:
                fit = fit_row(y, pa, cut=100)
            fit["frame"] = int(i)
            fit["pair"] = int(pairs[i])
            fit["method"] = f"{m}-F3-100"
            fit_rows.append(fit)

            params = np.asarray(fit["parameters"], dtype=float).reshape(-1, 3)
            keep = np.asarray(fit["keep"], dtype=bool)
            params_k = params[keep]
            bg = float(fit["background"])
            w, bg_arr, un_arr = partition(params_k, bg, y, pa)
            np.testing.assert_allclose(w.sum(0) + bg_arr + un_arr, 1.0, rtol=0, atol=1e-12)
            q_field = w[:, :, None] * ev[i]
            frames_list.append(Frame(i, int(utc[i]), params_k, q_field, pub_valid[i]))

            y_clean = np.nan_to_num(y, nan=0.0)
            for j_slot, (cpa, sig, amp) in enumerate(params_k):
                fit_summary_rows.append(
                    dict(
                        mode=m, pair=int(pairs[i]), frame=i, target=bool(target[i]), accepted=bool(accepted[i]),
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
                        mode=m, pair=int(pairs[i]), frame=i, target=bool(target[i]), accepted=bool(accepted[i]),
                        k_total=0, slot=-1, cpa=np.nan, sigma=np.nan, fwhm=np.nan, amplitude=np.nan,
                        background=bg, fit_r=float(fit["r"]), owned_q=0.0,
                        bg_mass=float(bg_arr @ y_clean), unexplained_mass=float(un_arr @ y_clean), total_y=float(y_clean.sum()),
                    )
                )
        fit_s = perf_counter() - t_fit0

        with gzip.open(dest / "fits.jsonl.gz", "wt") as gf:
            for r in fit_rows:
                gf.write(d29.base.fmt(r) + "\n")
        pd.DataFrame(fit_summary_rows).to_csv(dest / "fitting_summary.csv", index=False)

        available = accepted & pub_valid.any((1, 2))
        detail_mask = np.isin(pairs, FOCUS[day])
        t_trk0 = perf_counter()
        decisions, engine = _replay_tracker(frames_list, available, pa, rad, rsun, detail_mask=detail_mask)
        track_s = perf_counter() - t_trk0

        if m == "D0":
            for a, b in zip(decisions, c0_dec_ref):
                assert d29.base.fmt(a) == d29.base.fmt({k: v for k, v in b.items() if k not in ("mode", "frame", "pair")})
            for a, b in zip(fit_rows, c0_fits_ref):
                assert d29.base.fmt({k: v for k, v in a.items() if k != "method"}) == d29.base.fmt({k: v for k, v in b.items() if k != "method"})
        elif m == "D1":
            for a, b in zip(decisions, c2s_dec_ref):
                assert d29.base.fmt(a) == d29.base.fmt({k: v for k, v in b.items() if k not in ("mode", "frame", "pair")})
            for a, b in zip(fit_rows, c2s_fits_ref):
                assert d29.base.fmt({k: v for k, v in a.items() if k != "method"}) == d29.base.fmt({k: v for k, v in b.items() if k != "method"})

        with gzip.open(dest / "decisions.jsonl.gz", "wt") as df:
            for i, a in enumerate(decisions):
                df.write(d29.base.fmt(dict(mode=m, frame=i, pair=int(pairs[i]), **a)) + "\n")

        life_rows, frame_rows = [], []
        for i, a in enumerate(decisions):
            frame_rows.append(
                dict(
                    mode=m, date=day, frame=i, pair=int(pairs[i]), target=bool(target[i]), valid=bool(available[i]),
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
                        mode=m, date=day, frame=i, pair=int(pairs[i]), utc=int(utc[i]), target=bool(target[i]),
                        track=int(o["track"]), slot=int(o["component"]), state=o["state"], support=int(o["support"]),
                        velocity=fit_o.get("velocity"), cpa=float(frames_list[i].params[o["component"], 0]),
                        sigma=float(frames_list[i].params[o["component"], 1]), mass=float(frames_list[i].q[o["component"]].sum()),
                    )
                )
        member_rows = [dict(mode=m, date=day, pair=int(pairs[r["frame"]]), utc=int(utc[r["frame"]]), **r) for r in events(decisions)]
        pd.DataFrame(frame_rows).to_csv(dest / "frames.csv", index=False)
        pd.DataFrame(life_rows).to_csv(dest / "track_lifecycle.csv", index=False)
        pd.DataFrame(member_rows).to_csv(dest / "track_membership.csv", index=False)

        # 4 causal verifications
        dec_pref, _ = _replay_tracker(frames_list[: cut + 1], available[: cut + 1], pa, rad, rsun, detail_mask=detail_mask[: cut + 1])
        for i in range(cut + 1):
            assert d29.base.fmt(dec_pref[i]) == d29.base.fmt(decisions[i])
        causality_rows.append(dict(date=day, mode=m, test="prefix", exact=True, frames=cut + 1))

        mut_in = [f if i <= cut else Frame(i, int(utc[i]), f.params, f.q * 5.0 + 1.0, f.valid) for i, f in enumerate(frames_list)]
        dec_in, _ = _replay_tracker(mut_in, available, pa, rad, rsun, detail_mask=detail_mask)
        for i in range(cut + 1):
            assert d29.base.fmt(dec_in[i]) == d29.base.fmt(decisions[i])
        causality_rows.append(dict(date=day, mode=m, test="future_input", exact=True, frames=cut + 1))

        mut_ts = [f if i <= cut else Frame(i, int(utc[i]) + 3600 * 10**9, f.params, f.q, f.valid) for i, f in enumerate(frames_list)]
        dec_ts, _ = _replay_tracker(mut_ts, available, pa, rad, rsun, detail_mask=detail_mask)
        for i in range(cut + 1):
            assert d29.base.fmt(dec_ts[i]) == d29.base.fmt(decisions[i])
        causality_rows.append(dict(date=day, mode=m, test="future_timestamp", exact=True, frames=cut + 1))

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
        causality_rows.append(dict(date=day, mode=m, test="resume", exact=True, frames=n_t - cut - 1))

        timings.append(dict(date=day, mode=m, fit_s=fit_s, track_s=track_s, reused_d2=False, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0))
        print(f"[track] {day} {m} fit={fit_s:.2f}s track={track_s:.2f}s", flush=True)

    # D4 authoritative reuse of D2 (no redundant F3 or tracker rerun!)
    d4_dir = loc / "D4"
    d4_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("fits.jsonl.gz", "decisions.jsonl.gz", "frames.csv", "track_lifecycle.csv", "track_membership.csv", "fitting_summary.csv"):
        shutil.copy2(loc / "D2" / fname, d4_dir / fname)
    (d4_dir / "authoritative_manifest.json").write_text(json.dumps(dict(authoritative_mode="D2", exact_copy=True, separate_onset_source="../onset_diagnostics.npz"), indent=2) + "\n")
    causality_rows.append(dict(date=day, mode="D4", test="d4_equals_d2_authoritative", exact=True, frames=n_t))
    timings.append(dict(date=day, mode="D4", fit_s=0.0, track_s=0.0, reused_d2=True, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0))

    pd.DataFrame(causality_rows).to_csv(loc / "causality.csv", index=False)
    pd.DataFrame(timings).to_csv(loc / "tracking_runtime.csv", index=False)
    print(f"[track] {day} all modes done in {perf_counter()-t_total0:.2f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("evidence", "track"))
    p.add_argument("--date", choices=DAYS, required=True)
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    root = OUT / a.run_id
    if a.stage == "evidence":
        run_evidence(root, a.date)
    else:
        run_track(root, a.date)


if __name__ == "__main__":
    main()
