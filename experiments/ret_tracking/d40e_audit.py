"""Comprehensive quantitative audit for RET-D40-E signal participation-guided relaxation."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d33_inputs import d29, records
from experiments.ret_tracking.d40b_audit import build_rois
from experiments.ret_tracking.d40b_pipeline import DAYS, load_inputs
from experiments.ret_tracking.d40c_static import compute_local_onset_at_t
from experiments.ret_tracking.d40e_pipeline import AUTHORITATIVE_MODES, OUT
from experiments.ret_tracking.d40e_static import (
    PRIMARY_MODES,
    RESIDUAL_EPS,
    compute_d40e_volumes_at_t,
    compute_hypothesis_participation_table,
    compute_participation_factors,
    select_d40e_velocity_map,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY


def audit_velocity_grids(root: Path) -> None:
    """Section 3: Record exact pipeline velocity grids."""
    rows = [
        dict(stage="RET_evidence_D22_to_D40E", source="experiments/ret_tracking/run_d22_online_ret.py:VELOCITY",
             n_channels=len(VELOCITY), v_min_kms=float(VELOCITY[0]), v_max_kms=float(VELOCITY[-1]), dv_kms=float(VELOCITY[1] - VELOCITY[0]),
             archived_matches_100=True, note="Exact 100-channel grid used across D40-E evidence E0..E5."),
        dict(stage="Global_tracking_ridge_D31", source="experiments/ret_tracking/d40e_pipeline.py:discovery(..., VELOCITY)",
             n_channels=len(VELOCITY), v_min_kms=float(VELOCITY[0]), v_max_kms=float(VELOCITY[-1]), dv_kms=float(VELOCITY[1] - VELOCITY[0]),
             archived_matches_100=True, note="Discovery scans outward VELOCITY plus 0 and -VELOCITY."),
        dict(stage="Persistent_model_refinement_D33_D34", source="experiments/ret_tracking/d40e_pipeline.py:Competition(..., VELOCITY)",
             n_channels=len(VELOCITY), v_min_kms=float(VELOCITY[0]), v_max_kms=float(VELOCITY[-1]), dv_kms=float(VELOCITY[1] - VELOCITY[0]),
             archived_matches_100=True, note="Persistent fixed_grid refinement scans identical 100-channel VELOCITY grid."),
        dict(stage="Plotting_only_subset_D31_review", source="experiments/ret_tracking/d31_review.py:247",
             n_channels=6, v_min_kms=20.0, v_max_kms=1600.0, dv_kms=np.nan,
             archived_matches_100=False, note="Plotting panel subset (20, 100, 240, 400, 800, 1600) only."),
    ]
    pd.DataFrame(rows).to_csv(root / "velocity_grid_audit.csv", index=False)


def _max_consecutive_1d(arr_bool_2d: np.ndarray) -> int:
    if arr_bool_2d.shape[1] == 0:
        return 0
    best = 0
    cur = np.zeros(arr_bool_2d.shape[1], dtype=np.int32)
    for t in range(arr_bool_2d.shape[0]):
        cur = np.where(arr_bool_2d[t], cur + 1, 0)
        m = int(cur.max())
        if m > best:
            best = m
    return best


def audit_focus_20101212(root: Path) -> None:
    """Focus audits for 20101212: hypothesis participation, weight sensitivity, ROI comparison, Gaussian comparison, Pair039 audit."""
    day = "20101212"
    loc = root / day
    inp = load_inputs(day)
    pa, rad, pairs, ts = inp["pa"], inp["radius_px"], inp["pair"], inp["ts"]
    rsun = float(inp["rsun"])
    p_st0, p_val = inp["polar"][0], inp["polar_valid"]
    rois = build_rois(pa, rad)

    # 1. Hypothesis-level table across all 100 velocities at Pair 038 (PA 51, R=47.125), plus N_valid=2 focus cell & stationary cell
    i38 = int(np.flatnonzero(pairs == 38)[0])
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)
    r47 = int(np.argmin(np.abs(rad - 47.125)))
    r44 = int(np.argmin(np.abs(rad - 44.0)))
    r52 = int(np.argmin(np.abs(rad - 52.0)))

    hyp_cells = [
        ("pair038_motivating_pa51_r47", 38, i38, win38, 51, r47),
        ("pair038_outer_edge_pa48_r52", 38, i38, win38, 48, r52),
        ("pair038_stationary_ctrl_pa265_r44", 38, i38, win38, 265, r44),
    ]
    hyp_rows = []
    for label, pr, tidx, win, pi, ri in hyp_cells:
        trows = compute_hypothesis_participation_table(
            p_st0, p_val, rad, ts, tidx, win, pi, ri, VELOCITY, rsun, bool(inp["first"][tidx]), 3.0
        )
        for r in trows:
            r.update(cell_label=label, pair=pr, pa=float(pa[pi]), radius=float(rad[ri]))
        hyp_rows.extend(trows)
    pd.DataFrame(hyp_rows).to_csv(root / "participation_hypothesis_audit.csv", index=False)

    # 2. Time-decay weight sensitivity on focused frames (20101212 Pairs 37..41) + 20240503 sample frames (cadence diversity)
    sens_rows = []
    shared_geo_12 = {}
    for pair in (37, 38, 39, 40, 41):
        i = int(np.flatnonzero(pairs == pair)[0])
        is_first = bool(inp["first"][i])
        win, _ = get_trailing_window_indices(ts, i, 6.0)
        vol = compute_d40e_volumes_at_t(p_st0, p_val, rad, ts, i, win, VELOCITY, rsun, 3.0, _shared_geometry=shared_geo_12)
        pf = compute_participation_factors(vol["n_valid"], vol["n_eff"], vol["n_signal"], vol["signal_available"], vol["n_signal_unweighted"])
        ons = compute_local_onset_at_t(p_st0, p_val, ts, i, win, is_first, 3.0)
        cur_v = p_val[i].T
        for sm in ("E2", "E2_EFF", "E2_UNW", "E3", "E3_UNW", "E1"):
            sel = select_d40e_velocity_map(vol, sm, cur_v, VELOCITY, ons["eta"], ons["coeff_c2s"], is_first, _pf_cache=pf)
            pub = sel["valid"] & bool(inp["accepted"][i])
            ev = np.where(pub, np.nan_to_num(sel["evidence"], nan=0.0), 0.0)
            for rname, rmask in (("full_frame", np.ones((360, len(rad)), bool)), ("focused_box", rois["focused_box"]), ("upper_left", rois["upper_left"]), ("stationary_ctrl", rois["west_streamer_control"] | rois["south_quiet_control"] | rois["northwest_control"])):
                m = pub & rmask
                pos = m & (ev > RESIDUAL_EPS)
                sens_rows.append(
                    dict(
                        date=day, pair=pair, variant=sm, roi=rname,
                        total_ret=float(ev[m].sum()), meaningful_pos_cells=int(pos.sum()),
                        mean_p_used=float(np.nanmean(sel["p_used"][pos])) if pos.any() and np.isfinite(sel["p_used"][pos]).any() else np.nan,
                        mean_n_signal=float(np.nanmean(sel["n_signal"][pos])) if pos.any() and np.isfinite(sel["n_signal"][pos]).any() else np.nan,
                        mean_n_signal_unweighted=float(np.nanmean(sel["n_signal_unweighted"][pos])) if pos.any() and np.isfinite(sel["n_signal_unweighted"][pos]).any() else np.nan,
                    )
                )
    pd.DataFrame(sens_rows).to_csv(root / "participation_weight_sensitivity.csv", index=False)

    # 3. ROI Evidence Comparison (Pairs 35..41) & Gaussian Comparison (Pairs 38..41)
    est_ev = {}
    for m in PRIMARY_MODES:
        with np.load(loc / m / "evidence.npz") as f:
            est_ev[m] = {k: f[k] for k in f.files if k in (
                "evidence", "frozen_evidence", "frozen_valid", "frozen_e1_evidence",
                "publication_valid", "velocity", "n_valid", "n_eff", "n_signal", "p_rel", "p_abs",
                "largest_contrib_frac", "cur_contrib_frac", "v_motion", "v_onset_increment", "pa_time_sum"
            )}
    with np.load(loc / "onset_diagnostics.npz") as oa:
        d4_e_all = oa["d4_e_onset"]

    est_life = {m: pd.read_csv(loc / m / "track_lifecycle.csv") for m in PRIMARY_MODES}
    est_fits_raw = {m: records(loc / m / "fits.jsonl.gz") for m in PRIMARY_MODES}
    est_dec_raw = {m: records(loc / m / "decisions.jsonl.gz") for m in PRIMARY_MODES}

    roi_rows, gauss_rows, p39_rows = [], [], []
    focus_ext = (35, 36, 37, 38, 39, 40, 41)
    e0_ev_all = np.where(est_ev["E0"]["publication_valid"], np.nan_to_num(est_ev["E0"]["evidence"], nan=0.0), 0.0)
    e0_vel_all = est_ev["E0"]["velocity"]
    e1_vel_all = est_ev["E1"]["velocity"]

    for pair in focus_ext:
        i = int(np.flatnonzero(pairs == pair)[0])
        is_first = bool(inp["first"][i])
        e0_ev, e0_vel, e1_vel = e0_ev_all[i], e0_vel_all[i], e1_vel_all[i]

        for m in PRIMARY_MODES:
            d = est_ev[m]
            pub = d["publication_valid"][i]
            ev = np.where(pub, np.nan_to_num(d["evidence"][i], nan=0.0), 0.0)
            frz_e0 = np.where(pub & d["frozen_valid"][i], np.nan_to_num(d["frozen_evidence"][i], nan=0.0), 0.0)
            frz_e1 = np.where(pub, np.nan_to_num(d["frozen_e1_evidence"][i], nan=0.0), 0.0) if "frozen_e1_evidence" in d else ev.copy()
            nv, ns = d["n_valid"][i], d["n_signal"][i]
            prel, pabs = d["p_rel"][i], d["p_abs"][i]
            lfrac, cfrac = d["largest_contrib_frac"][i], d["cur_contrib_frac"][i]
            vel, v_mot, v_inc = d["velocity"][i], d["v_motion"][i], d["v_onset_increment"][i]

            fit = est_fits_raw[m][i]
            pk = np.asarray(fit["parameters"], dtype=float).reshape(-1, 3)[np.asarray(fit["keep"], dtype=bool)]
            y = d["pa_time_sum"][i]
            w, bg_arr, un_arr = partition(pk, float(fit["background"]), y, pa)
            q_slots = w[:, :, None] * ev
            bg_q, un_q = bg_arr[:, None] * ev, un_arr[:, None] * ev

            life_i = est_life[m]
            life_i = life_i[life_i["pair"] == pair].set_index("slot") if len(life_i) else pd.DataFrame()
            ul_slots = [s for s, rp in enumerate(pk) if 15.0 <= rp[0] <= 70.0]
            best_ul = max(ul_slots, key=lambda s: float(q_slots[s][rois["upper_left"]].sum())) if ul_slots else None

            for roi_name, rmask in rois.items():
                sel_m = rmask & pub
                vel_modes = [("reoptimized", ev), ("frozen_e0_vel", frz_e0)]
                if m in ("E2", "E3", "E4", "E5"):
                    vel_modes.append(("frozen_e1_vel", frz_e1))
                for vmode, e_cur in vel_modes:
                    pos_m = sel_m & (e_cur > RESIDUAL_EPS)
                    exact_m = sel_m & (e_cur > 0.0)
                    res_only = sel_m & (e_cur > 0.0) & (e_cur <= RESIDUAL_EPS)
                    if vmode == "reoptimized":
                        t_q = float(q_slots[best_ul][sel_m].sum()) if best_ul is not None else 0.0
                        oth_c = sum(float(q_slots[s][sel_m].sum()) for s in range(len(pk)) if s != best_ul and int(life_i.loc[s, "track"] if s in life_i.index else 0) > 0)
                        unconf = sum(float(q_slots[s][sel_m].sum()) for s in range(len(pk)) if s != best_ul and int(life_i.loc[s, "track"] if s in life_i.index else 0) == 0)
                        bg_m, un_m = float(bg_q[sel_m].sum()), float(un_q[sel_m].sum())
                        n_s_mean = float(np.nanmean(ns[pos_m])) if pos_m.any() and np.isfinite(ns[pos_m]).any() else np.nan
                        pr_mean = float(np.nanmean(prel[pos_m])) if pos_m.any() and np.isfinite(prel[pos_m]).any() else np.nan
                        pa_mean = float(np.nanmean(pabs[pos_m])) if pos_m.any() and np.isfinite(pabs[pos_m]).any() else np.nan
                        multi_s_dom = float(np.mean(ns[pos_m & (nv >= 2)] < 1.5)) if (pos_m & (nv >= 2)).any() else np.nan
                        mean_cf = float(np.nanmean(cfrac[pos_m])) if pos_m.any() else np.nan
                        mean_lf = float(np.nanmean(lfrac[pos_m])) if pos_m.any() else np.nan
                        vm_tot, vi_tot = float(v_mot[sel_m].sum()), float(v_inc[sel_m].sum())
                        vsh_e0 = float(np.mean(vel[pos_m] != e0_vel[pos_m])) if pos_m.any() else np.nan
                        vsh_e1 = float(np.mean(vel[pos_m] != e1_vel[pos_m])) if pos_m.any() else np.nan
                    else:
                        t_q = oth_c = unconf = bg_m = un_m = np.nan
                        n_s_mean = pr_mean = pa_mean = multi_s_dom = mean_cf = mean_lf = vsh_e0 = vsh_e1 = np.nan
                        vm_tot = float(e0_ev[sel_m].sum())
                        vi_tot = float(np.maximum(0.0, e_cur - e0_ev)[sel_m].sum())

                    roi_rows.append(
                        dict(
                            pair=pair, mode=m, velocity_mode=vmode, roi=roi_name,
                            total_ret=float(e_cur[sel_m].sum()),
                            meaningful_pos_cells=int(pos_m.sum()),
                            exact_pos_cells=int(exact_m.sum()),
                            residual_only_cells=int(res_only.sum()),
                            v_motion_ret=vm_tot,
                            v_onset_increment_ret=vi_tot,
                            ret_n1=float(e_cur[sel_m & (nv == 1)].sum()),
                            ret_n2=float(e_cur[sel_m & (nv == 2)].sum()),
                            ret_n3plus=float(e_cur[sel_m & (nv >= 3)].sum()),
                            ret_n1_seg_start=float(e_cur[pos_m & (nv == 1)].sum()) if is_first else 0.0,
                            ret_n1_ordinary=float(e_cur[pos_m & (nv == 1)].sum()) if not is_first else 0.0,
                            mean_n_signal=n_s_mean,
                            mean_p_rel=pr_mean,
                            mean_p_abs=pa_mean,
                            frac_multi_valid_sig_lt_1_5=multi_s_dom,
                            mean_largest_contrib_frac=mean_lf,
                            mean_cur_contrib_frac=mean_cf,
                            frac_vel_changed_from_e0=vsh_e0,
                            frac_vel_changed_from_e1=vsh_e1,
                            upper_left_matched_q=t_q, other_confirmed_q=oth_c, unconfirmed_q=unconf,
                            background_q=bg_m, unexplained_q=un_m,
                            d4_e_onset_ret=float(d4_e_all[i][sel_m].sum()) if (m == "E1" and vmode == "reoptimized") else np.nan,
                        )
                    )
                    if m == "E1":
                        roi_rows.append(dict(roi_rows[-1], mode="D4"))

            if pair in (38, 39, 40, 41):
                g_prof = d29.model(pk, float(fit["background"]), y, pa)["g"]
                for s_idx, (cpa, sig, amp) in enumerate(pk):
                    tid = int(life_i.loc[s_idx, "track"]) if s_idx in life_i.index else 0
                    state = str(life_i.loc[s_idx, "state"]) if s_idx in life_i.index else "none"
                    max_ov = 0.0
                    for o_idx in range(len(pk)):
                        if o_idx == s_idx:
                            continue
                        den = float(np.maximum(g_prof[s_idx], g_prof[o_idx]).sum())
                        if den > 0:
                            max_ov = max(max_ov, float(np.minimum(g_prof[s_idx], g_prof[o_idx]).sum() / den))
                    grow = dict(
                        pair=pair, mode=m, k_total=len(pk), slot=s_idx, track=tid, state=state,
                        cpa=float(cpa), sigma=float(sig),
                        fwhm=float(min(360.0, 2.0 * np.sqrt(2.0 * np.log(2.0)) * sig)),
                        amplitude=float(amp), background=float(fit["background"]), fit_r=float(fit["r"]),
                        owned_q=float(fit["mass"][s_idx]), max_angular_overlap=max_ov,
                        focused_box_q=float(q_slots[s_idx][rois["focused_box"] & pub].sum()),
                        upper_left_q=float(q_slots[s_idx][rois["upper_left"] & pub].sum()),
                        main_cme_q=float(q_slots[s_idx][rois["main_cme"] & pub].sum()),
                    )
                    gauss_rows.append(grow)
                    if m == "E1":
                        gauss_rows.append(dict(grow, mode="D4"))

            # Section 27: Pair 036..042 upper-left association trial audit (exact tracker diagnostics!)
            if pair in (36, 37, 38, 39, 40, 41, 42):
                dec = est_dec_raw[m][i]
                obj_by_slot = {o["component"]: o for o in dec.get("objects", [])}
                trials = dec.get("trials", []) or []
                for tr in trials:
                    old = tr.get("old") or {}
                    if not (15.0 <= float(old.get("pa", -999)) <= 80.0 or 15.0 <= float(tr.get("cpa", -999)) <= 80.0):
                        continue
                    slot = int(tr["component"])
                    obj = obj_by_slot.get(slot, {})
                    osup = (tr.get("old_support") or [{}])[-1]
                    prop = tr.get("proposed") or {}
                    acc = tr.get("accepted") or {}
                    p39_rows.append(
                        dict(
                            mode=m, pair=pair, track=int(tr["track"]), component=slot,
                            old_pa=float(old.get("pa", np.nan)), old_vel=float(old.get("velocity", np.nan)),
                            predicted_px=float(tr.get("predicted_px", np.nan)),
                            cpa=float(tr["cpa"]), sigma=float(tr["sigma"]), mass=float(tr["mass"]),
                            slot_focused_box_q=float(q_slots[slot][rois["focused_box"] & pub].sum()) if slot < len(q_slots) else np.nan,
                            slot_upper_left_q=float(q_slots[slot][rois["upper_left"] & pub].sum()) if slot < len(q_slots) else np.nan,
                            angular_fraction=float(tr.get("angular_fraction", np.nan)),
                            conditioned_mass=float(tr.get("conditioned_mass", np.nan)),
                            s2=float(tr.get("s2", np.nan)),
                            absolute_raw=float(tr.get("absolute", np.nan)),
                            direct_overlap=float(tr.get("direct", np.nan)),
                            aligned_overlap=float(tr.get("aligned", np.nan)),
                            shift_bins=float(tr.get("shift_bins", np.nan)),
                            support_qualified=bool(osup.get("qualified", False)),
                            eligible=bool(tr.get("eligible", False)),
                            reason=str(tr.get("reason", "")),
                            proposed_pa=float(prop.get("pa", np.nan)),
                            proposed_vel=float(prop.get("velocity", np.nan)),
                            accepted_pa=float(acc.get("pa", np.nan)),
                            accepted_vel=float(acc.get("velocity", np.nan)),
                            delta_pa=float(tr.get("delta_pa", np.nan)) if tr.get("delta_pa") is not None else np.nan,
                            delta_v=float(tr.get("delta_v", np.nan)) if tr.get("delta_v") is not None else np.nan,
                            delta_r=float(tr.get("delta_r", np.nan)) if tr.get("delta_r") is not None else np.nan,
                            assigned_track=int(obj.get("track", -1)),
                            assigned_state=str(obj.get("state", "")),
                        )
                    )

    pd.DataFrame(roi_rows).to_csv(root / "roi_evidence_comparison.csv", index=False)
    pd.DataFrame(gauss_rows).to_csv(root / "gaussian_comparison.csv", index=False)
    pd.DataFrame(p39_rows).to_csv(root / "pair039_association_audit.csv", index=False)


def audit_global_all_dates(root: Path) -> None:
    """Global real-data metrics, N_valid vs N_signal buckets, 2-sample bridge audit, repeated relaxation, D4 single-sample followup."""
    real_rows, part_rows, bridge_rows, rep_rows, single_rows = [], [], [], [], []
    # Also compute target-day weight sensitivity on 20240503 (sample every 8th frame? no, let's check all 20101212 focus + key 20240503 frames? No, participation_weight_sensitivity already ran on 20101212)

    nsig_bands = [
        ("nan_all_zero", lambda ns, sa: ~sa),
        ("1.00_1.25", lambda ns, sa: sa & (ns < 1.25)),
        ("1.25_1.50", lambda ns, sa: sa & (ns >= 1.25) & (ns < 1.50)),
        ("1.50_1.75", lambda ns, sa: sa & (ns >= 1.50) & (ns < 1.75)),
        ("1.75_2.00", lambda ns, sa: sa & (ns >= 1.75) & (ns <= 2.00)),
        ("gt_2.00", lambda ns, sa: sa & (ns > 2.00)),
    ]

    for day in DAYS:
        loc = root / day
        inp = load_inputs(day)
        pa, rad, pairs, ts = inp["pa"], inp["radius_px"], inp["pair"], inp["ts"]
        rsun = float(inp["rsun"])
        rois = build_rois(pa, rad)
        ctrl_mask = rois["west_streamer_control"] | rois["south_quiet_control"] | rois["northwest_control"]
        target_mask = inp["subset"] == "EVALUATION"
        accepted = inp["accepted"]
        first = inp["first"]

        with np.load(loc / "onset_diagnostics.npz") as ons, np.load(loc / "E0/evidence.npz") as e0_arc:
            e0_ev = np.where(e0_arc["publication_valid"], np.nan_to_num(e0_arc["evidence"], nan=0.0), 0.0)
            e0_sig = e0_arc["signed"]
            e0_pub = e0_arc["publication_valid"]
            eta_all = ons["eta"]
            nov_avail = ons["novelty_available"]
            d4_e_all = ons["d4_e_onset"]

            with np.load(loc / "E1/evidence.npz") as e1_arc:
                e1_ev_all = np.where(e1_arc["publication_valid"], np.nan_to_num(e1_arc["evidence"], nan=0.0), 0.0)
                e1_nv_all = e1_arc["n_valid"]
            e1_life = pd.read_csv(loc / "E1/track_lifecycle.csv")

            for m in PRIMARY_MODES:
                with np.load(loc / m / "evidence.npz") as f:
                    pub = f["publication_valid"]
                    ev = np.where(pub, np.nan_to_num(f["evidence"], nan=0.0), 0.0)
                    sig = f["signed"]
                    nv, ne, npos = f["n_valid"], f["n_eff"], f["n_pos"]
                    nsig, prel, pabs, pused = f["n_signal"], f["p_rel"], f["p_abs"], f["p_used"]
                    lfrac, cfrac = f["largest_contrib_frac"], f["cur_contrib_frac"]
                    coeff_u, vel, v_inc = f["coeff_used"], f["velocity"], f["v_onset_increment"]

                fits = pd.read_csv(loc / m / "fitting_summary.csv")
                frames = pd.read_csv(loc / m / "frames.csv")
                life = pd.read_csv(loc / m / "track_lifecycle.csv")
                memb = pd.read_csv(loc / m / "track_membership.csv") if (loc / m / "track_membership.csv").stat().st_size > 1 else pd.DataFrame()

                for scope, f_sel in (("full_history", np.ones(len(accepted), dtype=bool)), ("target_day", target_mask)):
                    f_idx = np.flatnonzero(f_sel)
                    ev_s, pub_s = ev[f_idx], pub[f_idx]
                    nv_s, ne_s, ns_s = nv[f_idx], ne[f_idx], nsig[f_idx]
                    pr_s, pa_s = prel[f_idx], pabs[f_idx]
                    lf_s, cf_s, np_s = lfrac[f_idx], cfrac[f_idx], npos[f_idx]
                    vi_s, vel_s = v_inc[f_idx], vel[f_idx]
                    fi_f = first[f_idx][:, None, None]

                    pos_s = pub_s & (ev_s > RESIDUAL_EPS)
                    exact_pos_s = pub_s & (ev_s > 0.0)
                    ctrl_s = pub_s & ctrl_mask[None, :, :]
                    out_s = pub_s & (~ctrl_mask[None, :, :])

                    fr_s = frames[frames["frame"].isin(f_idx)]
                    fi_s = fits[(fits["frame"].isin(f_idx)) & (fits["slot"] >= 0)]
                    conf_li = life[(life["frame"].isin(f_idx)) & (life["track"] > 0)]
                    if len(conf_li):
                        t_grp = conf_li.groupby("track")
                        mean_life = float(t_grp["frame"].agg(lambda s: int(s.max() - s.min() + 1)).mean())
                        mean_vel = float(conf_li["velocity"].dropna().mean()) if conf_li["velocity"].notna().any() else np.nan
                        n_tracks = int(conf_li["track"].nunique())
                    else:
                        mean_life, mean_vel, n_tracks = 0.0, np.nan, 0

                    births_f = fr_s[fr_s["birth"] > 0]["frame"].tolist()
                    exp_f = fr_s[fr_s["expired"] > 0]["frame"].tolist()
                    first_exp = min(exp_f) if exp_f else 10**9
                    repl_births = int(sum(1 for bf in births_f if bf >= first_exp))

                    tot_ret = float(ev_s.sum())
                    row_real = dict(
                        date=day, mode=m, scope=scope,
                        observations=int(len(f_idx)), accepted_observations=int(accepted[f_idx].sum()),
                        total_ret=tot_ret, meaningful_pos_cells=int(pos_s.sum()), exact_pos_cells=int(exact_pos_s.sum()),
                        residual_only_ret=float(ev_s[exact_pos_s & (~pos_s)].sum()),
                        single_sample_ret=float(ev_s[exact_pos_s & (nv_s == 1)].sum()),
                        single_sample_ret_frac=float(ev_s[exact_pos_s & (nv_s == 1)].sum() / max(tot_ret, 1e-12)),
                        two_sample_ret=float(ev_s[pos_s & (nv_s == 2)].sum()),
                        two_sample_ret_frac=float(ev_s[pos_s & (nv_s == 2)].sum() / max(tot_ret, 1e-12)),
                        three_plus_ret=float(ev_s[pos_s & (nv_s >= 3)].sum()),
                        three_plus_ret_frac=float(ev_s[pos_s & (nv_s >= 3)].sum() / max(tot_ret, 1e-12)),
                        mean_neff=float(np.nanmean(ne_s[pos_s])) if pos_s.any() else np.nan,
                        mean_n_signal=float(np.nanmean(ns_s[pos_s])) if pos_s.any() and np.isfinite(ns_s[pos_s]).any() else np.nan,
                        mean_p_rel=float(np.nanmean(pr_s[pos_s])) if pos_s.any() and np.isfinite(pr_s[pos_s]).any() else np.nan,
                        mean_p_abs=float(np.nanmean(pa_s[pos_s])) if pos_s.any() and np.isfinite(pa_s[pos_s]).any() else np.nan,
                        frac_high_vel_1000=float(np.mean(vel_s[pos_s] >= 1000.0)) if pos_s.any() else np.nan,
                        mean_cur_contrib_frac=float(np.nanmean(cf_s[pos_s])) if pos_s.any() else np.nan,
                        stationary_control_ret=float(ev_s[ctrl_s].sum()),
                        outside_control_ret=float(ev_s[out_s].sum()),
                        v_onset_increment_ret=float(vi_s[pub_s].sum()),
                        mean_gaussians_per_obs=float(fr_s["components"].mean()),
                        confirmed_tracks=n_tracks,
                        births=int(fr_s["birth"].sum()), continuations=int(fr_s["continuation"].sum()),
                        replacement_births=repl_births, expiries=int(fr_s["expired"].sum()),
                        unsupported_observations=int((fr_s["valid"] & (fr_s["confirmed_active"] == 0)).sum()),
                        accepted_members=int(len(memb[memb["frame"].isin(f_idx)])) if len(memb) else 0,
                        mean_track_lifetime_frames=mean_life, mean_track_velocity_kms=mean_vel,
                        mean_cpa_deg=float(fi_s["cpa"].mean()) if len(fi_s) else np.nan,
                        mean_sigma_deg=float(fi_s["sigma"].mean()) if len(fi_s) else np.nan,
                    )
                    real_rows.append(row_real)
                    if m == "E1":
                        real_rows.append(dict(row_real, mode="D4"))

                    # Bucket audit (nv == 1, 2, >=3)
                    for bkt, bmask in (("all_pos", pos_s), ("nv_1", pos_s & (nv_s == 1)), ("nv_2", pos_s & (nv_s == 2)), ("nv_3plus", pos_s & (nv_s >= 3))):
                        vals_ns = ns_s[bmask & np.isfinite(ns_s)]
                        vals_lf = lf_s[bmask & np.isfinite(lf_s)]
                        vals_cf = cf_s[bmask & np.isfinite(cf_s)]
                        vals_np = np_s[bmask]
                        part_rows.append(
                            dict(
                                date=day, mode=m, scope=scope, bucket=bkt,
                                cells=int(bmask.sum()), ret_mass=float(ev_s[bmask].sum()),
                                mean_n_pos=float(np.mean(vals_np)) if len(vals_np) else np.nan,
                                frac_n_pos_eq_1=float(np.mean(vals_np == 1)) if len(vals_np) else np.nan,
                                n_signal_p25=float(np.quantile(vals_ns, 0.25)) if len(vals_ns) else np.nan,
                                n_signal_p50=float(np.quantile(vals_ns, 0.50)) if len(vals_ns) else np.nan,
                                n_signal_p75=float(np.quantile(vals_ns, 0.75)) if len(vals_ns) else np.nan,
                                frac_n_signal_lt_1_5=float(np.mean(vals_ns < 1.5)) if len(vals_ns) else np.nan,
                                frac_n_signal_lt_2_0=float(np.mean(vals_ns < 2.0)) if len(vals_ns) else np.nan,
                                frac_lfrac_gt_0_70=float(np.mean(vals_lf > 0.70)) if len(vals_lf) else np.nan,
                                mean_cur_contrib_frac=float(np.mean(vals_cf)) if len(vals_cf) else np.nan,
                            )
                        )

                    # Two-sample bridge vs 3+ sample audit by N_signal band
                    sa_s = np.isfinite(ns_s)
                    for nvb, nv_mask in (("nv_2", nv_s == 2), ("nv_3plus", nv_s >= 3)):
                        for bname, bfn in nsig_bands:
                            bm = pos_s & (~fi_f) & nv_mask & bfn(ns_s, sa_s)
                            bridge_rows.append(
                                dict(
                                    date=day, mode=m, scope=scope, nv_bucket=nvb, n_signal_band=bname,
                                    cells=int(bm.sum()),
                                    stationary_ctrl_cells=int((bm & ctrl_mask[None, :, :]).sum()),
                                    ret_mass=float(ev_s[bm].sum()),
                                    stationary_ctrl_ret=float(ev_s[bm & ctrl_mask[None, :, :]].sum()),
                                    mean_p_rel=float(np.nanmean(pr_s[bm])) if bm.any() and np.isfinite(pr_s[bm]).any() else np.nan,
                                    mean_p_abs=float(np.nanmean(pa_s[bm])) if bm.any() and np.isfinite(pa_s[bm]).any() else np.nan,
                                    mean_cur_contrib_frac=float(np.nanmean(cf_s[bm])) if bm.any() and np.isfinite(cf_s[bm]).any() else np.nan,
                                    frac_n_pos_eq_1=float(np.mean(np_s[bm] == 1)) if bm.any() else np.nan,
                                )
                            )

                    # Repeated local relaxation audit across all 4 stages & regions
                    for reg_name, rmask in (("all_valid", np.ones((360, len(rad)), dtype=bool)), ("stationary_controls", ctrl_mask)):
                        m3 = pub_s & (~fi_f) & rmask[None, :, :]
                        eta_s, nav_s, cu_s = eta_all[f_idx], nov_avail[f_idx], coeff_u[f_idx]
                        sig_e0_s, ev_e0_s, sig_s = e0_sig[f_idx], e0_ev[f_idx], sig[f_idx]
                        for stg, st_mask in (
                            ("raw_novelty", m3 & nav_s & (eta_s > 0.05)),
                            ("winning_hyp_relaxed", m3 & (cu_s < 0.999)),
                            ("actual_score_increase", m3 & (sig_s > sig_e0_s + 1e-6)),
                            ("positive_ret_increment", m3 & (ev_s > ev_e0_s + RESIDUAL_EPS)),
                        ):
                            cnt_per_cell = st_mask.sum(axis=0)
                            col_mask = rmask if rmask.any() else np.ones((360, len(rad)), dtype=bool)
                            max_streak = _max_consecutive_1d(st_mask[:, col_mask])
                            ns_act = ns_s[st_mask & np.isfinite(ns_s)]
                            cf_act = cf_s[st_mask & np.isfinite(cf_s)]
                            pr_act = pr_s[st_mask & np.isfinite(pr_s)]
                            pa_act = pa_s[st_mask & np.isfinite(pa_s)]
                            rep_rows.append(
                                dict(
                                    date=day, mode=m, scope=scope, region=reg_name, stage=stg,
                                    active_cell_frames=int(st_mask.sum()),
                                    unique_cells_2plus=int((cnt_per_cell >= 2).sum()),
                                    max_repeats_per_cell=int(cnt_per_cell.max()) if cnt_per_cell.size else 0,
                                    max_consecutive_streak=int(max_streak),
                                    ret_mass_on_active=float(ev_s[st_mask].sum()),
                                    increment_mass_on_active=float(vi_s[st_mask].sum()),
                                    mean_n_signal=float(np.mean(ns_act)) if len(ns_act) else np.nan,
                                    mean_p_rel=float(np.mean(pr_act)) if len(pr_act) else np.nan,
                                    mean_p_abs=float(np.mean(pa_act)) if len(pa_act) else np.nan,
                                    mean_cur_contrib_frac=float(np.mean(cf_act)) if len(cf_act) else np.nan,
                                )
                            )

            # Retrospective follow-up of D4 single-sample onset candidates
            t_idx_target = np.flatnonzero(target_mask & accepted & (~first))
            cand_rows = []
            vp_lo_px, vp_hi_px = [float(x) for x in kms_to_px_per_sec(np.array([100.0, 1200.0]), rsun)]
            fut_out_map = (e1_ev_all > 0.5) & (e1_nv_all >= 2)
            fut_stat_map = e1_ev_all > 0.5
            track_pa_mask = np.zeros((len(ts), 360), dtype=bool)
            for fi_t, grp_t in e1_life[e1_life["track"] > 0].groupby("frame"):
                for cpa_t, sig_t in zip(grp_t["cpa"], grp_t["sigma"]):
                    w_t = max(10.0, 1.5 * float(sig_t))
                    track_pa_mask[int(fi_t)] |= (np.abs((pa - float(cpa_t) + 180.0) % 360.0 - 180.0) <= w_t)

            for ti in t_idx_target:
                em = (d4_e_all[ti] > RESIDUAL_EPS) & e0_pub[ti]
                pis, ris = np.nonzero(em)
                fut_frames = [fj for fj in range(ti + 1, len(ts)) if accepted[fj] and 0.0 < (ts[fj] - ts[ti]) <= 3.0 * 3600.0]
                fut_pa_out = [np.maximum.reduce([np.roll(fut_out_map[fj], sh, axis=0) for sh in range(-4, 5)]) for fj in fut_frames]
                fut_stat_max = [np.maximum.reduce([np.roll(fut_stat_map[fj], sh, axis=1) for sh in (-1, 0, 1)]) for fj in fut_frames]
                for pi_c, ri_c in zip(pis.tolist(), ris.tolist()):
                    r_val = float(rad[ri_c])
                    e_val = float(d4_e_all[ti, pi_c, ri_c])
                    in_stat_ctrl = bool(ctrl_mask[pi_c, ri_c])
                    fut_outward = fut_track = fut_stationary = False
                    for idx_f, fj in enumerate(fut_frames):
                        dt_s = float(ts[fj] - ts[ti])
                        k0 = int(np.searchsorted(rad, max(22.0, r_val + vp_lo_px * dt_s - 2.0), side="left"))
                        k1 = int(np.searchsorted(rad, min(122.5, r_val + vp_hi_px * dt_s + 2.0), side="right"))
                        if k1 > k0 and fut_pa_out[idx_f][pi_c, k0:k1].any():
                            fut_outward = True
                        if fut_stat_max[idx_f][pi_c, ri_c]:
                            fut_stationary = True
                        if track_pa_mask[fj, pi_c]:
                            fut_track = True
                    if in_stat_ctrl:
                        outcome = "stationary_control"
                    elif fut_outward and fut_track:
                        outcome = "outward_motion_and_track"
                    elif fut_outward:
                        outcome = "later_outward_motion_no_track"
                    elif fut_track:
                        outcome = "track_pa_overlap_only"
                    elif fut_stationary:
                        outcome = "remains_stationary"
                    else:
                        outcome = "disappears_1frame"
                    cand_rows.append(dict(date=day, pair=int(pairs[ti]), pa=pi_c, radius=r_val, e_onset=e_val, outcome=outcome, already_in_e1_track=bool(track_pa_mask[ti, pi_c])))

            df_c = pd.DataFrame(cand_rows)
            tot_e = float(df_c["e_onset"].sum()) if len(df_c) else 0.0
            for outc, g in (df_c.groupby("outcome") if len(df_c) else []):
                single_rows.append(
                    dict(
                        date=day, outcome=outc, candidates=int(len(g)),
                        frac_candidates=float(len(g) / len(df_c)),
                        e_onset_sum=float(g["e_onset"].sum()),
                        frac_e_onset_mass=float(g["e_onset"].sum() / max(tot_e, 1e-12)),
                        frac_already_in_e1_track=float(g["already_in_e1_track"].mean()),
                    )
                )

    pd.DataFrame(real_rows).to_csv(root / "real_data_metrics.csv", index=False)
    pd.DataFrame(part_rows).to_csv(root / "evidence_participation_audit.csv", index=False)
    pd.DataFrame(bridge_rows).to_csv(root / "two_sample_bridge_audit.csv", index=False)
    pd.DataFrame(rep_rows).to_csv(root / "stationary_relaxation_audit.csv", index=False)
    pd.DataFrame(single_rows).to_csv(root / "single_sample_onset_audit.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("all", "focus", "real_metrics"), default="all")
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    root = OUT / a.run_id
    t0 = perf_counter()
    audit_velocity_grids(root)
    if a.stage in ("all", "focus"):
        audit_focus_20101212(root)
    if a.stage in ("all", "real_metrics"):
        audit_global_all_dates(root)
    print(f"[audit] {a.stage} completed in {perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()

