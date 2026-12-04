"""End-to-end static estimator ablation pipeline (RET -> F3 fitting -> O2 ownership -> C2/S2 tracking)."""
from __future__ import annotations

import argparse
import gzip
import json
import pickle
import resource
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d27_volume import Frame
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d30_ridge import RESET, WINDOW
from experiments.ret_tracking.d31_global import discovery
from experiments.ret_tracking.d32_initial import fit_row, segments
from experiments.ret_tracking.d33_inputs import FOCUS, d29, records
from experiments.ret_tracking.d33_model import frames_witness
from experiments.ret_tracking.d34_compete import Competition
from experiments.ret_tracking.d39_accumulate import events
from experiments.ret_tracking.d40b_static import ESTIMATORS, compute_d40b_volumes_at_t, select_velocity_map
from experiments.ret_tracking.run_d22_online_ret import VELOCITY
from experiments.ret_tracking import run_d40 as _run_d40
from experiments.ret_tracking.run_d40 import D38, D39

D22 = d29.base.D22
RESULTS_DIR = _run_d40.OUT.parent
D23 = RESULTS_DIR / "ret_d23_static_ablation" / "v01"
D32 = RESULTS_DIR / "ret_d32_initial_evidence_preservation" / "v01"
D40 = _run_d40.OUT / "v01"
OUT = RESULTS_DIR / "ret_d40b_static_estimator_ablation"
DAYS = d29.DAYS


def load_inputs(day: str) -> dict:
    with np.load(D22 / day / "inputs.npz") as f:
        data = {k: f[k] for k in f.files if k != "signed_z"}
    tt = pd.read_csv(D32 / day / "rd_timetable.csv")
    np.testing.assert_array_equal(tt["pair"].to_numpy(), data["pair"])
    np.testing.assert_array_equal(tt["utc"].to_numpy(), data["timestamp_ns"])
    starts, segs, _, _ = segments(data["timestamp_ns"], data["accepted"] & data["polar_valid"].any((1, 2)))
    np.testing.assert_array_equal(starts, tt["first"].to_numpy(bool))
    data["first"] = starts
    data["segment"] = segs
    data["pa"] = np.arange(360.0)
    return data


def run_evidence(root: Path, day: str) -> None:
    t_total0 = perf_counter()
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
    n_t, n_r, n_pa = p.shape

    per_est = {m: [] for m in ESTIMATORS}
    frozen_est = {m: [] for m in ESTIMATORS[1:]}
    parity_rows = []
    focused_vols = {}

    profile_s = 0.0
    kernel_s = 0.0
    vel_opt_s = 0.0
    io_s = 0.0

    with np.load(D23 / day / "S0-P/evidence.npz") as s0_arc, np.load(D23 / day / "S3-P/evidence.npz") as s3_arc:
        for i in range(n_t):
            pair = int(inp["pair"][i])
            coeff = 0.5 if first[i] else 1.0
            win, _ = get_trailing_window_indices(ts, i, 6.0)
            vol = compute_d40b_volumes_at_t(p, valid, radius, ts, i, win, VELOCITY, rsun, 3.0)
            profile_s += float(vol["timing"][0])
            kernel_s += float(vol["timing"][1])

            if day == "20101212" and pair in (38, 39, 40, 41):
                pa_sel = slice(40, 61)
                r_sel = (radius >= 40.0) & (radius <= 60.0)
                focused_vols[f"p{pair}_outward"] = vol["outward"][pa_sel, r_sel, :].astype(np.float32)
                for m in ESTIMATORS:
                    focused_vols[f"p{pair}_{m}"] = vol[m][pa_sel, r_sel, :].astype(np.float32)
                focused_vols[f"p{pair}_rho_opt"] = vol["rho_opt"][pa_sel, r_sel, :]
                focused_vols[f"p{pair}_n_valid"] = vol["n_valid"][pa_sel, r_sel, :]
                focused_vols[f"p{pair}_n_eff"] = vol["n_eff"][pa_sel, r_sel, :]
                focused_vols[f"p{pair}_cand_count"] = vol["candidate_count"][pa_sel, r_sel, :]
                focused_vols[f"p{pair}_local_avail"] = vol["local_available"][pa_sel, r_sel, :]

            t_v0 = perf_counter()
            s0_sel = select_velocity_map(vol, "S0", valid[i].T, VELOCITY, coeff)
            per_est["S0"].append(s0_sel)
            for m in ESTIMATORS[1:]:
                per_est[m].append(select_velocity_map(vol, m, valid[i].T, VELOCITY, coeff))
                frozen_est[m].append(
                    select_velocity_map(vol, m, valid[i].T, VELOCITY, coeff, frozen_vel_idx=s0_sel["vel_idx"])
                )
            vel_opt_s += perf_counter() - t_v0

            ref = s3_arc if first[i] else s0_arc
            ok = s0_sel["valid"]
            np.testing.assert_array_equal(ok, ref["valid"][i])
            np.testing.assert_array_equal(ok & accepted[i], ref["publication_valid"][i])
            ev_diff = float(np.nanmax(np.abs(s0_sel["evidence"][ok] - ref["evidence"][i][ok]))) if ok.any() else 0.0
            sig_diff = float(np.nanmax(np.abs(s0_sel["signed"][ok] - ref["signed"][i][ok]))) if ok.any() else 0.0
            out_diff = float(np.nanmax(np.abs(s0_sel["outward"][ok] - ref["outward"][i][ok]))) if ok.any() else 0.0
            sta_diff = float(np.nanmax(np.abs(s0_sel["static"][ok] - ref["static"][i][ok]))) if ok.any() else 0.0
            vel_mis = int(np.sum(s0_sel["velocity"][ok] != ref["velocity"][i][ok])) if ok.any() else 0
            nv_mis = int(np.sum(s0_sel["n_valid"][ok] != ref["n_valid"][i][ok])) if ok.any() else 0
            ne_diff = float(np.nanmax(np.abs(s0_sel["n_eff"][ok] - ref["n_eff"][i][ok]))) if ok.any() else 0.0
            assert ev_diff == 0.0 and vel_mis == 0 and nv_mis == 0, (day, pair, ev_diff, vel_mis, nv_mis)
            parity_rows.append(
                dict(
                    date=day,
                    pair=pair,
                    first=bool(first[i]),
                    accepted=bool(accepted[i]),
                    max_ev_diff=ev_diff,
                    max_signed_diff=sig_diff,
                    max_outward_diff=out_diff,
                    max_static_diff=sta_diff,
                    vel_mismatch=vel_mis,
                    n_valid_mismatch=nv_mis,
                    max_neff_diff=ne_diff,
                )
            )
            if (i + 1) % 25 == 0 or i + 1 == n_t:
                print(f"[evidence] {day} {i+1}/{n_t}", flush=True)

    t_io0 = perf_counter()
    pd.DataFrame(parity_rows).to_csv(loc / "baseline_parity.csv", index=False)
    if focused_vols:
        r_sel = (radius >= 40.0) & (radius <= 60.0)
        np.savez_compressed(
            loc / "focused_roi_volumes.npz",
            pa=np.arange(40, 61),
            radius=radius[r_sel],
            velocity=VELOCITY,
            **focused_vols,
        )

    s0_stack_ev = np.stack([x["evidence"] for x in per_est["S0"]])
    s0_stack_sig = np.stack([x["signed"] for x in per_est["S0"]])
    s0_stack_val = np.stack([x["valid"] for x in per_est["S0"]])
    for m in ESTIMATORS:
        dest = loc / m
        dest.mkdir(parents=True, exist_ok=True)
        frames = per_est[m]
        data = {k: np.stack([x[k] for x in frames]) for k in frames[0]}
        pub_valid = data["valid"] & accepted[:, None, None]
        ev_clean = np.where(pub_valid, np.nan_to_num(data["evidence"], nan=0.0), 0.0).astype(np.float32)
        pa_sum, pa_max, pa_sup = d29.raw.project(ev_clean, pub_valid, 2)
        rad_sum, rad_max, rad_sup = d29.raw.project(ev_clean, pub_valid, 1)
        extra = {}
        if m == "S0":
            extra = dict(
                frozen_evidence=s0_stack_ev,
                frozen_signed=s0_stack_sig,
                frozen_valid=s0_stack_val,
            )
        else:
            frz = frozen_est[m]
            extra = dict(
                frozen_evidence=np.stack([x["evidence"] for x in frz]),
                frozen_signed=np.stack([x["signed"] for x in frz]),
                frozen_valid=np.stack([x["valid"] for x in frz]),
                frozen_static=np.stack([x["static"] for x in frz]),
            )
        np.savez_compressed(
            dest / "evidence.npz",
            **data,
            **extra,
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
    rt = dict(
        date=day,
        frames=int(n_t),
        profile_prep_s=profile_s,
        kernel_s=kernel_s,
        vel_opt_s=vel_opt_s,
        io_s=io_s,
        total_s=perf_counter() - t_total0,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    )
    (loc / "evidence_runtime.json").write_text(json.dumps(rt, indent=2) + "\n")
    print(f"[evidence] {day} done in {rt['total_s']:.2f}s (RSS {rt['peak_rss_mib']:.1f} MiB)", flush=True)


def _replay_tracker(frames_list, available, pa, rad, rsun, detail_mask=None):
    engine = Competition(pa, rad, VELOCITY, rsun, "P4", k=1.0, method="C2")
    history = []
    previous = None
    decisions = []
    for i, f in enumerate(frames_list):
        ok = bool(available[i])
        if not ok or (previous is not None and f.utc - previous > RESET):
            history.clear()
        previous = f.utc
        history = [p for p in history if f.utc - p.utc <= WINDOW]
        if ok:
            history.append(f)
        hypotheses = discovery(history, pa, rad, VELOCITY, rsun, width=2, score="S2") if ok else ([], None, None)
        current = frames_witness(f, pa) if ok else []
        det = bool(detail_mask[i]) if detail_mask is not None else False
        ids, o, h, tr, st, ex, _ = engine.update(f, ok, hypotheses, current, detail=det)
        decisions.append(dict(ids=ids.tolist(), objects=o, hypotheses=h, trials=tr, states=st, expired=ex))
    return decisions, engine


def run_track(root: Path, day: str) -> None:
    t_total0 = perf_counter()
    loc = root / day
    inp = load_inputs(day)
    pa = inp["pa"]
    rad = inp["radius_px"]
    rsun = float(inp["rsun"])
    utc = inp["timestamp_ns"]
    pairs = inp["pair"]
    accepted = inp["accepted"]
    target = inp["subset"] == "EVALUATION"
    n_t = len(utc)

    d39_arc = np.load(D39 / day / "signed_rd_and_candidates.npz")
    d40_ref = [a for a in records(D40 / day / "G0/decisions.jsonl.gz") if a["mode"] == "B0"]

    timings = []
    causality_rows = []
    cut = 38 if day == "20101212" else 118

    for m in ESTIMATORS:
        dest = loc / m
        with np.load(dest / "evidence.npz") as f:
            ev = np.where(f["publication_valid"], np.nan_to_num(f["evidence"], nan=0.0), 0.0)
            pub_valid = f["publication_valid"]
            y_sum = f["pa_time_sum"]
            n_valid_arr = f["n_valid"]
            n_eff_arr = f["n_eff"]

        t_fit0 = perf_counter()
        fit_rows = []
        fit_summary_rows = []
        frames_list = []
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
            if m == "S0":
                pair = int(pairs[i])
                np.testing.assert_array_equal(params_k, d39_arc[f"p{pair}_parameters"])
                np.testing.assert_array_equal(q_field, d39_arc[f"p{pair}_q"])
            frames_list.append(Frame(i, int(utc[i]), params_k, q_field, pub_valid[i]))

            y_clean = np.nan_to_num(y, nan=0.0)
            for j_slot, (cpa, sig, amp) in enumerate(params_k):
                fit_summary_rows.append(
                    dict(
                        estimator=m,
                        pair=int(pairs[i]),
                        frame=i,
                        target=bool(target[i]),
                        accepted=bool(accepted[i]),
                        k_total=len(params_k),
                        slot=j_slot,
                        cpa=float(cpa),
                        sigma=float(sig),
                        fwhm=float(min(360.0, 2.0 * np.sqrt(2.0 * np.log(2.0)) * sig)),
                        amplitude=float(amp),
                        background=bg,
                        fit_r=float(fit["r"]),
                        owned_q=float((w[j_slot] @ y_clean)),
                        bg_mass=float(bg_arr @ y_clean),
                        unexplained_mass=float(un_arr @ y_clean),
                        total_y=float(y_clean.sum()),
                    )
                )
            if len(params_k) == 0:
                fit_summary_rows.append(
                    dict(
                        estimator=m,
                        pair=int(pairs[i]),
                        frame=i,
                        target=bool(target[i]),
                        accepted=bool(accepted[i]),
                        k_total=0,
                        slot=-1,
                        cpa=np.nan,
                        sigma=np.nan,
                        fwhm=np.nan,
                        amplitude=np.nan,
                        background=bg,
                        fit_r=float(fit["r"]),
                        owned_q=0.0,
                        bg_mass=float(bg_arr @ y_clean),
                        unexplained_mass=float(un_arr @ y_clean),
                        total_y=float(y_clean.sum()),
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

        if m == "S0":
            for a, b in zip(decisions, d40_ref):
                assert d29.base.fmt(a) == d29.base.fmt(
                    {k: v for k, v in b.items() if k not in ("mode", "frame", "pair")}
                ), f"S0 tracking parity failed on {day}"

        with gzip.open(dest / "decisions.jsonl.gz", "wt") as df:
            for i, a in enumerate(decisions):
                df.write(d29.base.fmt(dict(mode=m, frame=i, pair=int(pairs[i]), **a)) + "\n")

        life_rows = []
        frame_rows = []
        for i, a in enumerate(decisions):
            frame_rows.append(
                dict(
                    estimator=m,
                    date=day,
                    frame=i,
                    pair=int(pairs[i]),
                    target=bool(target[i]),
                    valid=bool(available[i]),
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
                        estimator=m,
                        date=day,
                        frame=i,
                        pair=int(pairs[i]),
                        utc=int(utc[i]),
                        target=bool(target[i]),
                        track=int(o["track"]),
                        slot=int(o["component"]),
                        state=o["state"],
                        support=int(o["support"]),
                        velocity=fit_o.get("velocity"),
                        cpa=float(frames_list[i].params[o["component"], 0]),
                        sigma=float(frames_list[i].params[o["component"], 1]),
                        mass=float(frames_list[i].q[o["component"]].sum()),
                    )
                )
        member_rows = [
            dict(estimator=m, date=day, pair=int(pairs[r["frame"]]), utc=int(utc[r["frame"]]), **r)
            for r in events(decisions)
        ]
        pd.DataFrame(frame_rows).to_csv(dest / "frames.csv", index=False)
        pd.DataFrame(life_rows).to_csv(dest / "track_lifecycle.csv", index=False)
        pd.DataFrame(member_rows).to_csv(dest / "track_membership.csv", index=False)

        # Causal verification: prefix invariance, future evidence mutation, future timestamp mutation, resume
        if m in ("S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7"):
            # 1. Prefix up to cut
            dec_pref, _ = _replay_tracker(frames_list[: cut + 1], available[: cut + 1], pa, rad, rsun, detail_mask=detail_mask[: cut + 1])
            for i in range(cut + 1):
                assert d29.base.fmt(dec_pref[i]) == d29.base.fmt(decisions[i])
            causality_rows.append(dict(date=day, estimator=m, test="prefix", exact=True, frames=cut + 1))

            # 2. Future evidence + timestamp mutation
            mut_frames = [
                f if i <= cut else Frame(i, int(utc[i]) + 3600 * 10**9, f.params, f.q * 5.0 + 1.0, f.valid)
                for i, f in enumerate(frames_list)
            ]
            dec_mut, _ = _replay_tracker(mut_frames, available, pa, rad, rsun, detail_mask=detail_mask)
            for i in range(cut + 1):
                assert d29.base.fmt(dec_mut[i]) == d29.base.fmt(decisions[i])
            causality_rows.append(dict(date=day, estimator=m, test="future_mutation", exact=True, frames=cut + 1))

            # 3. Serialized checkpoint resume at cut
            eng = Competition(pa, rad, VELOCITY, rsun, "P4", k=1.0, method="C2")
            hist = []
            prev = None
            ckpt = None
            for i, f in enumerate(frames_list):
                ok = bool(available[i])
                if not ok or (prev is not None and f.utc - prev > RESET):
                    hist.clear()
                prev = f.utc
                hist = [q for q in hist if f.utc - q.utc <= WINDOW]
                if ok:
                    hist.append(f)
                hyp = discovery(hist, pa, rad, VELOCITY, rsun, width=2, score="S2") if ok else ([], None, None)
                cur = frames_witness(f, pa) if ok else []
                eng.update(f, ok, hyp, cur, detail=bool(detail_mask[i]))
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
                cur = frames_witness(f, pa) if ok else []
                ids, o, h, tr, st, ex, _ = eng_res.update(f, ok, hyp, cur, detail=bool(detail_mask[i]))
                res_row = dict(ids=ids.tolist(), objects=o, hypotheses=h, trials=tr, states=st, expired=ex)
                assert d29.base.fmt(res_row) == d29.base.fmt(decisions[i])
            assert eng_res.delayed == engine.delayed
            causality_rows.append(dict(date=day, estimator=m, test="resume", exact=True, frames=n_t - cut - 1))

        timings.append(
            dict(
                date=day,
                estimator=m,
                fit_s=fit_s,
                track_s=track_s,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
            )
        )
        print(f"[track] {day} {m} fit={fit_s:.2f}s track={track_s:.2f}s", flush=True)

    d39_arc.close()
    pd.DataFrame(causality_rows).to_csv(loc / "causality.csv", index=False)
    pd.DataFrame(timings).to_csv(loc / "tracking_runtime.csv", index=False)
    print(f"[track] {day} all estimators done in {perf_counter()-t_total0:.2f}s", flush=True)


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
