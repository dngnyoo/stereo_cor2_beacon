"""End-to-end RET-D40-E pipeline (E0-E5 + authoritative D4 copy of E1)."""
from __future__ import annotations

import argparse
import gzip
import json
import os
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
from experiments.ret_tracking.d40b_pipeline import DAYS, RESULTS_DIR, _replay_tracker, load_inputs
from experiments.ret_tracking.d40c_pipeline import OUT as D40C_OUT
from experiments.ret_tracking.d40c_static import compute_local_onset_at_t
from experiments.ret_tracking.d40d_pipeline import OUT as D40D_OUT
from experiments.ret_tracking.d40d_static import compute_d4_onset_field
from experiments.ret_tracking.d40e_static import (
    PRIMARY_MODES,
    RESIDUAL_EPS,
    compute_d40e_volumes_at_t,
    compute_participation_factors,
    select_d40e_velocity_map,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

OUT = RESULTS_DIR / "ret_d40e_signal_participation_onset"
AUTHORITATIVE_MODES = PRIMARY_MODES + ("D4",)
MODE_LABELS = {
    "E0": "Original Maximum Static (D0 / C0)",
    "E1": "Geometric Support Gate N_valid>=2 (D2)",
    "E2": "Continuous Relative Participation P_rel=(N_sig-1)/(N_valid-1)",
    "E3": "Continuous Absolute Participation P_abs=clip(N_sig-1,0,1)",
    "E4": "Hard Participation Gate N_valid>=2 & N_signal>=1.5",
    "E5": "Hard Participation Gate N_valid>=2 & N_signal>=2.0",
    "D4": "Separate N_valid==1 Onset Layer + Authoritative E1",
}


def _write_config(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        experiment="RET-D40-E",
        title="Signal Participation-Guided Local Static Relaxation",
        primary_modes=list(PRIMARY_MODES),
        authoritative_modes=list(AUTHORITATIVE_MODES),
        mode_labels=MODE_LABELS,
        d4_authoritative_mode="E1",
        residual_eps=RESIDUAL_EPS,
        n_signal_formula="(sum a_i)^2 / sum(a_i^2), a_i = w_i * I_i",
        n_signal_zero_convention="nan",
        p_rel_formula="clip((N_signal - 1) / (N_valid - 1), 0, 1)",
        p_abs_formula="clip(N_signal - 1, 0, 1)",
        dates=list(DAYS),
        window_hours=6.0,
        tau_hours=3.0,
        velocity_grid_kms=[float(VELOCITY[0]), float(VELOCITY[-1]), len(VELOCITY)],
        b2_segment_first_coeff=0.5,
        local_onset_formula="1 - (1 - c_rel) * P_m",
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

    per_mode = {m: [] for m in PRIMARY_MODES}
    frozen_e0 = {m: [] for m in PRIMARY_MODES[1:]}
    frozen_e1 = {m: [] for m in PRIMARY_MODES[2:]}
    ons_frames = []
    d4_frames = []
    parity_rows = []
    clip_rows = []
    focused_vols = {}
    shared_geo = {}

    prep_s = kernel_s = vel_s = pf_s = ons_s = 0.0
    cache_dir = Path("/home/aababc/stereo_cor2_ret/.d40e_tmp_cache/evidence") / root.name / day
    cache_dir.mkdir(parents=True, exist_ok=True)

    with (
        np.load(D40D_OUT / "v01" / day / "D0/evidence.npz") as d0_arc,
        np.load(D40D_OUT / "v01" / day / "D2/evidence.npz") as d2_arc,
        np.load(D40C_OUT / "v01" / day / "C0/evidence.npz") as c0_arc,
        np.load(D40C_OUT / "v01" / day / "C2-S/evidence.npz") as c2s_arc,
    ):
        for i in range(n_t):
            pair = int(inp["pair"][i])
            is_first = bool(first[i])
            cfile = cache_dir / f"f{i:03d}.pkl"
            if cfile.is_file():
                with cfile.open("rb") as cf:
                    pkt = pickle.load(cf)
                for m in PRIMARY_MODES:
                    per_mode[m].append(pkt["per_mode"][m])
                for m in PRIMARY_MODES[1:]:
                    frozen_e0[m].append(pkt["frozen_e0"][m])
                for m in PRIMARY_MODES[2:]:
                    frozen_e1[m].append(pkt["frozen_e1"][m])
                ons_frames.append(pkt["ons"])
                d4_frames.append(pkt["d4"])
                parity_rows.append(pkt["parity"])
                clip_rows.append(pkt["clip"])
                focused_vols.update(pkt["focused"])
                prep_s += pkt["dt"][0]; kernel_s += pkt["dt"][1]; pf_s += pkt["dt"][2]; ons_s += pkt["dt"][3]; vel_s += pkt["dt"][4]
                if (i + 1) % 15 == 0 or i + 1 == n_t:
                    print(f"[evidence] {day} {i+1}/{n_t} (cached)", flush=True)
                continue

            win, _ = get_trailing_window_indices(ts, i, 6.0)

            vol = compute_d40e_volumes_at_t(p, valid, radius, ts, i, win, VELOCITY, rsun, 3.0, _shared_geometry=shared_geo)
            dt_prep = float(vol["timing"][0])
            dt_kern = float(vol["timing"][1])
            prep_s += dt_prep
            kernel_s += dt_kern

            t_pf0 = perf_counter()
            pf = compute_participation_factors(
                vol["n_valid"], vol["n_eff"], vol["n_signal"], vol["signal_available"], vol["n_signal_unweighted"]
            )
            dt_pf = perf_counter() - t_pf0
            pf_s += dt_pf

            t_o0 = perf_counter()
            ons = compute_local_onset_at_t(p, valid, ts, i, win, is_first, 3.0)
            ons_frames.append(ons)
            d4o = compute_d4_onset_field(vol, valid[i].T, VELOCITY, ons["coeff_c2s"], is_first)
            d4_frames.append(d4o)
            dt_ons = perf_counter() - t_o0
            ons_s += dt_ons

            cc = vol["clip_counts"]
            clip_row = dict(date=day, frame=i, pair=pair, clip_low=int(cc[0]), clip_high=int(cc[1]), near_zero_fallback=int(cc[2]))
            clip_rows.append(clip_row)

            f_loc = {}
            if day == "20101212" and pair in (37, 38, 39, 40, 41):
                pa_sel = slice(40, 61)
                r_sel = (radius >= 40.0) & (radius <= 60.0)
                for k in (
                    "outward", "B0", "rho_B0", "n_valid", "n_eff", "n_pos", "n_signal",
                    "n_signal_unweighted", "signal_available", "largest_contrib_frac",
                    "cur_contrib_frac", "elapsed_valid_s", "first_nz_intensity", "last_nz_intensity",
                ):
                    arr = vol[k][pa_sel, r_sel, :]
                    f_loc[f"p{pair}_{k}"] = arr.astype(np.float32) if arr.dtype == np.float64 else arr
                focused_vols.update(f_loc)

            t_v0 = perf_counter()
            e0_sel = select_d40e_velocity_map(vol, "E0", valid[i].T, VELOCITY, ons["eta"], ons["coeff_c2s"], is_first, _pf_cache=pf)
            e1_sel = select_d40e_velocity_map(vol, "E1", valid[i].T, VELOCITY, ons["eta"], ons["coeff_c2s"], is_first, _pf_cache=pf)
            per_mode["E0"].append(e0_sel)
            per_mode["E1"].append(e1_sel)
            frozen_e0["E1"].append(
                select_d40e_velocity_map(vol, "E1", valid[i].T, VELOCITY, ons["eta"], ons["coeff_c2s"], is_first, frozen_vel_idx=e0_sel["vel_idx"], _pf_cache=pf)
            )
            for m in PRIMARY_MODES[2:]:
                per_mode[m].append(
                    select_d40e_velocity_map(vol, m, valid[i].T, VELOCITY, ons["eta"], ons["coeff_c2s"], is_first, _pf_cache=pf)
                )
                frozen_e0[m].append(
                    select_d40e_velocity_map(vol, m, valid[i].T, VELOCITY, ons["eta"], ons["coeff_c2s"], is_first, frozen_vel_idx=e0_sel["vel_idx"], _pf_cache=pf)
                )
                frozen_e1[m].append(
                    select_d40e_velocity_map(vol, m, valid[i].T, VELOCITY, ons["eta"], ons["coeff_c2s"], is_first, frozen_vel_idx=e1_sel["vel_idx"], _pf_cache=pf)
                )
            dt_vel = perf_counter() - t_v0
            vel_s += dt_vel

            ok = e0_sel["valid"]
            if not is_first and ok.any():
                ev0 = per_mode["E0"][-1]["evidence"][ok]
                ev1 = per_mode["E1"][-1]["evidence"][ok]
                ev2 = per_mode["E2"][-1]["evidence"][ok]
                ev3 = per_mode["E3"][-1]["evidence"][ok]
                ev4 = per_mode["E4"][-1]["evidence"][ok]
                ev5 = per_mode["E5"][-1]["evidence"][ok]
                assert np.all(ev0 <= ev2 + 1e-6) and np.all(ev2 <= ev3 + 1e-6) and np.all(ev3 <= ev1 + 1e-6)
                assert np.all(ev0 <= ev5 + 1e-6) and np.all(ev5 <= ev4 + 1e-6) and np.all(ev4 <= ev1 + 1e-6)

            # Strict D40-D bit-exact parity (E0==D0, E1==D2) and D40-C numerical parity logged separately
            np.testing.assert_array_equal(ok, d0_arc["valid"][i])
            np.testing.assert_array_equal(ok & accepted[i], d0_arc["publication_valid"][i])
            e0_d0_diff = float(np.nanmax(np.abs(e0_sel["evidence"][ok] - d0_arc["evidence"][i][ok]))) if ok.any() else 0.0
            e0_d0_vel_mis = int(np.sum(e0_sel["velocity"][ok] != d0_arc["velocity"][i][ok])) if ok.any() else 0
            e0_d0_nv_mis = int(np.sum(e0_sel["n_valid"][ok] != d0_arc["n_valid"][i][ok])) if ok.any() else 0
            e1_d2_diff = float(np.nanmax(np.abs(e1_sel["evidence"][ok] - d2_arc["evidence"][i][ok]))) if ok.any() else 0.0
            e1_d2_vel_mis = int(np.sum(e1_sel["velocity"][ok] != d2_arc["velocity"][i][ok])) if ok.any() else 0
            assert e0_d0_diff == 0.0 and e0_d0_vel_mis == 0 and e0_d0_nv_mis == 0, (day, pair, e0_d0_diff, e0_d0_vel_mis)
            assert e1_d2_diff == 0.0 and e1_d2_vel_mis == 0, (day, pair, e1_d2_diff, e1_d2_vel_mis)

            e0_c0_diff = float(np.nanmax(np.abs(e0_sel["evidence"][ok] - c0_arc["evidence"][i][ok]))) if ok.any() else 0.0
            e0_c0_vel_mis = int(np.sum(e0_sel["velocity"][ok] != c0_arc["velocity"][i][ok])) if ok.any() else 0
            c2s_nv_ge2 = ok & (c2s_arc["n_valid"][i] >= 2)
            assert e0_c0_diff <= 1e-12 and e0_c0_vel_mis == 0

            parity_row = dict(
                date=day,
                pair=pair,
                first=is_first,
                accepted=bool(accepted[i]),
                e0_d0_bitexact_diff=e0_d0_diff,
                e0_d0_vel_mis=e0_d0_vel_mis,
                e0_d0_nv_mis=e0_d0_nv_mis,
                e1_d2_bitexact_diff=e1_d2_diff,
                e1_d2_vel_mis=e1_d2_vel_mis,
                e0_c0_tol_diff=e0_c0_diff,
                e0_c0_vel_mis=e0_c0_vel_mis,
                c2s_nv_ge2_cells=int(c2s_nv_ge2.sum()),
            )
            parity_rows.append(parity_row)

            tmp = cfile.with_suffix(".tmp")
            with tmp.open("wb") as cf:
                pickle.dump(
                    dict(
                        per_mode={m: per_mode[m][-1] for m in PRIMARY_MODES},
                        frozen_e0={m: frozen_e0[m][-1] for m in PRIMARY_MODES[1:]},
                        frozen_e1={m: frozen_e1[m][-1] for m in PRIMARY_MODES[2:]},
                        ons=ons, d4=d4o, parity=parity_row, clip=clip_row, focused=f_loc,
                        dt=(dt_prep, dt_kern, dt_pf, dt_ons, dt_vel),
                    ),
                    cf,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )
            os.replace(tmp, cfile)

            if (i + 1) % 15 == 0 or i + 1 == n_t:
                print(f"[evidence] {day} {i+1}/{n_t}", flush=True)

    t_io0 = perf_counter()
    pd.DataFrame(parity_rows).to_csv(loc / "baseline_parity.csv", index=False)
    pd.DataFrame(clip_rows).to_csv(loc / "clipping_audit.csv", index=False)
    if focused_vols:
        r_sel = (radius >= 40.0) & (radius <= 60.0)
        np.savez_compressed(loc / "focused_roi_volumes.npz", pa=np.arange(40, 61), radius=radius[r_sel], velocity=VELOCITY, **focused_vols)

    ons_stack = {k: np.stack([x[k] for x in ons_frames]) for k in ons_frames[0]}
    d4_stack = {f"d4_{k}": np.stack([x[k] for x in d4_frames]) for k in d4_frames[0]}
    np.savez_compressed(loc / "onset_diagnostics.npz", pair=inp["pair"], utc_ns=inp["timestamp_ns"], accepted=accepted, first=first, **ons_stack, **d4_stack)

    ev_clean_map = {}
    for m in PRIMARY_MODES:
        frames = per_mode[m]
        data = {k: np.stack([x[k] for x in frames]) for k in frames[0]}
        pub_valid = data["valid"] & accepted[:, None, None]
        ev_clean_map[m] = np.where(pub_valid, np.nan_to_num(data["evidence"], nan=0.0), 0.0).astype(np.float32)

    e0_ev_clean = ev_clean_map["E0"]
    for m in PRIMARY_MODES:
        dest = loc / m
        dest.mkdir(parents=True, exist_ok=True)
        frames = per_mode[m]
        data = {k: np.stack([x[k] for x in frames]) for k in frames[0]}
        pub_valid = data["valid"] & accepted[:, None, None]
        ev_clean = ev_clean_map[m]
        pa_sum, pa_max, pa_sup = d29.raw.project(ev_clean, pub_valid, 2)
        rad_sum, rad_max, rad_sup = d29.raw.project(ev_clean, pub_valid, 1)

        if m == "E0":
            extra = dict(
                frozen_evidence=data["evidence"],
                frozen_signed=data["signed"],
                frozen_valid=data["valid"],
            )
        elif m == "E1":
            frz0 = frozen_e0[m]
            extra = dict(
                frozen_evidence=np.stack([x["evidence"] for x in frz0]),
                frozen_signed=np.stack([x["signed"] for x in frz0]),
                frozen_valid=np.stack([x["valid"] for x in frz0]),
                frozen_e1_evidence=data["evidence"],
                frozen_e1_signed=data["signed"],
            )
        else:
            frz0 = frozen_e0[m]
            frz1 = frozen_e1[m]
            extra = dict(
                frozen_evidence=np.stack([x["evidence"] for x in frz0]),
                frozen_signed=np.stack([x["signed"] for x in frz0]),
                frozen_valid=np.stack([x["valid"] for x in frz0]),
                frozen_e1_evidence=np.stack([x["evidence"] for x in frz1]),
                frozen_e1_signed=np.stack([x["signed"] for x in frz1]),
            )

        np.savez_compressed(
            dest / "evidence.npz",
            **data,
            **extra,
            v_motion=e0_ev_clean,
            v_onset_increment=np.maximum(0.0, ev_clean - e0_ev_clean).astype(np.float32),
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
        profile_prep_s=prep_s,
        kernel_s=kernel_s,
        pf_s=pf_s,
        onset_s=ons_s,
        vel_opt_s=vel_s,
        io_s=io_s,
        total_s=perf_counter() - t_total0,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0,
    )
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

    d0_fits_ref = records(D40D_OUT / "v01" / day / "D0/fits.jsonl.gz")
    d0_dec_ref = records(D40D_OUT / "v01" / day / "D0/decisions.jsonl.gz")
    d2_fits_ref = records(D40D_OUT / "v01" / day / "D2/fits.jsonl.gz")
    d2_dec_ref = records(D40D_OUT / "v01" / day / "D2/decisions.jsonl.gz")

    # Verify causal onset, N_signal volume, and D4 single-sample onset future invariance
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
    v_o = compute_d40e_volumes_at_t(inp["polar"][0], inp["polar_valid"], rad, ts_s, cut, win_orig, VELOCITY, rsun, 3.0)
    v_m = compute_d40e_volumes_at_t(p_mut, v_mut, rad, ts_mut, cut, win_mut, VELOCITY, rsun, 3.0)
    d4_o = compute_d4_onset_field(v_o, inp["polar_valid"][cut].T, VELOCITY, ons_o["coeff_c2s"], bool(inp["first"][cut]))
    d4_m = compute_d4_onset_field(v_m, v_mut[cut].T, VELOCITY, ons_m["coeff_c2s"], bool(inp["first"][cut]))
    assert np.array_equal(ons_o["coeff_c2s"], ons_m["coeff_c2s"], equal_nan=True)
    assert np.array_equal(v_o["n_signal"], v_m["n_signal"], equal_nan=True)
    assert np.array_equal(d4_o["e_onset"], d4_m["e_onset"], equal_nan=True)

    timings = []
    causality_rows = [
        dict(date=day, mode="ALL", test="onset_future_invariance", exact=True, frames=cut + 1),
        dict(date=day, mode="ALL", test="nsignal_future_invariance", exact=True, frames=cut + 1),
        dict(date=day, mode="D4", test="d4_onset_future_invariance", exact=True, frames=cut + 1),
    ]

    for m in PRIMARY_MODES:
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

        if m == "E0":
            for a, b in zip(decisions, d0_dec_ref):
                assert d29.base.fmt(a) == d29.base.fmt({k: v for k, v in b.items() if k not in ("mode", "frame", "pair")})
            for a, b in zip(fit_rows, d0_fits_ref):
                assert d29.base.fmt({k: v for k, v in a.items() if k != "method"}) == d29.base.fmt({k: v for k, v in b.items() if k != "method"})
        elif m == "E1":
            for a, b in zip(decisions, d2_dec_ref):
                assert d29.base.fmt(a) == d29.base.fmt({k: v for k, v in b.items() if k not in ("mode", "frame", "pair")})
            for a, b in zip(fit_rows, d2_fits_ref):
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

        # 4 causal verifications per mode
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

        timings.append(dict(date=day, mode=m, fit_s=fit_s, track_s=track_s, reused_e1=False, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0))
        print(f"[track] {day} {m} fit={fit_s:.2f}s track={track_s:.2f}s", flush=True)

    # D4 authoritative reuse of E1 (exact D40-D D2 copy; no redundant F3 or tracker rerun!)
    d4_dir = loc / "D4"
    d4_dir.mkdir(parents=True, exist_ok=True)
    for fname in ("fits.jsonl.gz", "decisions.jsonl.gz", "frames.csv", "track_lifecycle.csv", "track_membership.csv", "fitting_summary.csv"):
        shutil.copy2(loc / "E1" / fname, d4_dir / fname)
    (d4_dir / "authoritative_manifest.json").write_text(
        json.dumps(dict(authoritative_mode="E1", exact_copy=True, separate_onset_source="../onset_diagnostics.npz"), indent=2) + "\n"
    )
    causality_rows.append(dict(date=day, mode="D4", test="d4_equals_e1_authoritative", exact=True, frames=n_t))
    timings.append(dict(date=day, mode="D4", fit_s=0.0, track_s=0.0, reused_e1=True, peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0))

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
