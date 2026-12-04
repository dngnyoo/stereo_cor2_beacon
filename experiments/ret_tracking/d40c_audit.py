"""Comprehensive quantitative audit for RET-D40-C (Temporal Persistence Static & Local Onset Preservation)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d33_inputs import d29, records
from experiments.ret_tracking.d40b_audit import FOCUS_PAIRS, build_rois
from experiments.ret_tracking.d40b_pipeline import DAYS, load_inputs
from experiments.ret_tracking.d40c_pipeline import OUT
from experiments.ret_tracking.d40c_static import (
    PAIRED_MOTION_BASELINE,
    PRIMARY_MODES,
    compute_d40c_volumes_at_t,
    compute_detailed_static_profile,
    compute_local_onset_at_t,
    compute_matched_leave_one_out,
    select_mode_velocity_map,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY
from experiments.ret_tracking.run_d39 import Inputs as D39Inputs


def audit_motivating_cell_and_source_radius(root: Path) -> None:
    day = "20101212"
    loc = root / day
    inp = load_inputs(day)
    pa, rad, pairs, ts = inp["pa"], inp["radius_px"], inp["pair"], inp["ts"]
    rsun = float(inp["rsun"])
    p_st0, p_val = inp["polar"][0], inp["polar_valid"]
    d39 = D39Inputs(day)
    rois = build_rois(pa, rad)

    est_arc = {m: np.load(loc / m / "evidence.npz") for m in PRIMARY_MODES}
    est_data = {
        m: {k: est_arc[m][k] for k in ("evidence", "velocity", "n_valid", "v_onset_increment", "vel_idx")}
        for m in PRIMARY_MODES
    }
    for z in est_arc.values():
        z.close()
    with np.load(loc / "onset_diagnostics.npz") as ons_arc:
        ons_eta = ons_arc["eta"]
        ons_c2s = ons_arc["coeff_c2s"]

    source_rows = []
    with np.load(loc / "focused_roi_volumes.npz") as fvol:
        f_pa = fvol["pa"]
        f_rad = fvol["radius"]
        v_idx_all = est_data["C0"]["vel_idx"]
        for pair in FOCUS_PAIRS:
            i = int(np.flatnonzero(pairs == pair)[0])
            v_idx_c0 = v_idx_all[i]
            f_b0 = fvol[f"p{pair}_B0"]
            f_btm = fvol[f"p{pair}_Btm"]
            f_bper = fvol[f"p{pair}_Bpersist"]
            f_buwm = fvol[f"p{pair}_Buwm"]
            f_rb0 = fvol[f"p{pair}_rho_B0"]
            f_rbtm = fvol[f"p{pair}_rho_Btm"]
            f_rbper = fvol[f"p{pair}_rho_Bpersist"]
            f_out = fvol[f"p{pair}_outward"]
            f_otm = fvol[f"p{pair}_outward_tm"]
            f_nv = fvol[f"p{pair}_n_valid"]
            f_neff = fvol[f"p{pair}_n_eff"]
            for pi in range(len(f_pa)):
                p_idx = int(f_pa[pi])
                for ri in range(len(f_rad)):
                    r_idx = int(np.flatnonzero(rad == f_rad[ri])[0])
                    vj = int(v_idx_c0[p_idx, r_idx])
                    b0 = float(f_b0[pi, ri, vj])
                    btm = float(f_btm[pi, ri, vj])
                    bper = float(f_bper[pi, ri, vj])
                    buwm = float(f_buwm[pi, ri, vj])
                    rho_b0 = float(f_rb0[pi, ri, vj])
                    rho_btm = float(f_rbtm[pi, ri, vj])
                    rho_bper = float(f_rbper[pi, ri, vj])
                    r_val = float(f_rad[ri])
                    row = dict(
                        pair=pair,
                        pa=float(f_pa[pi]),
                        radius=r_val,
                        pos_rd=float(np.maximum(d39.signed[i, p_idx, r_idx], 0.0)),
                        pre_st0=float(p_st0[i, r_idx, p_idx]),
                        c0_velocity=float(VELOCITY[vj]),
                        outward=float(f_out[pi, ri, vj]),
                        outward_tm=float(f_otm[pi, ri, vj]),
                        B0=b0,
                        Btm=btm,
                        Bpersist=bper,
                        Buwm=buwm,
                        rho_B0=rho_b0,
                        rho_Btm=rho_btm,
                        rho_Bpersist=rho_bper,
                        disp_B0=rho_b0 - r_val if np.isfinite(rho_b0) else np.nan,
                        disp_Btm=rho_btm - r_val if np.isfinite(rho_btm) else np.nan,
                        disp_Bpersist=rho_bper - r_val if np.isfinite(rho_bper) else np.nan,
                        n_valid=int(f_nv[pi, ri, vj]),
                        n_eff=float(f_neff[pi, ri, vj]),
                        eta=float(ons_eta[i, p_idx, r_idx]),
                        coeff_c2s=float(ons_c2s[i, p_idx, r_idx]),
                    )
                    for m in PRIMARY_MODES:
                        row[f"{m}_ret"] = float(est_data[m]["evidence"][i, p_idx, r_idx])
                        row[f"{m}_vel"] = float(est_data[m]["velocity"][i, p_idx, r_idx])
                        row[f"{m}_nv"] = int(est_data[m]["n_valid"][i, p_idx, r_idx])
                        row[f"{m}_onset_inc"] = float(est_data[m]["v_onset_increment"][i, p_idx, r_idx])
                    source_rows.append(row)

    df_src = pd.DataFrame(source_rows)
    df_src.to_csv(loc / "static_source_radius_comparison.csv", index=False)

    # First-priority inspection on Pair 038 (including explicit motivating cell PA 51, R 47.125) & restored representatives
    i38 = int(np.flatnonzero(pairs == 38)[0])
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)
    p38 = df_src[df_src["pair"] == 38].copy()

    # Exact target cell: PA=51, radius nearest 47.125
    r_target = float(p38.iloc[(p38["radius"] - 47.125).abs().argmin()]["radius"])
    mot = p38[(p38["pa"] == 51.0) & (p38["radius"] == r_target)].iloc[0]

    reps = [("0_motivating_pa51_r47", mot, "C1-B")]
    used = {mot.name}
    for cat, sub, col, tgt in (
        ("1_suppressed_c0_high_pre", p38[p38["C0_ret"] == 0], "pre_st0", "C2-S"),
        ("2_surviving_c0_core", p38[p38["C0_ret"] > 0], "C0_ret", "C0"),
        ("3_restored_c1a", p38[(p38["C0_ret"] == 0) & (p38["C1-A_ret"] > 0)], "C1-A_ret", "C1-A"),
        ("4_restored_c1b", p38[(p38["C0_ret"] == 0) & (p38["C1-B_ret"] > 0)], "C1-B_ret", "C1-B"),
        ("5_restored_c2s_multi", p38[(p38["C0_ret"] == 0) & (p38["C2-S_ret"] > 0) & (p38["C2-S_nv"] >= 2)], "C2-S_ret", "C2-S"),
        ("6_restored_c3b_multi", p38[(p38["C0_ret"] == 0) & (p38["C3-B_ret"] > 0) & (p38["C3-B_nv"] >= 2)], "C3-B_ret", "C3-B"),
    ):
        avail = sub[~sub.index.isin(used)]
        if len(avail) == 0:
            avail = p38[~p38.index.isin(used)]
        pick = p38.loc[avail[col].idxmax()]
        used.add(pick.name)
        reps.append((cat, pick, tgt))

    prof_rows = []
    loo_rows = []
    for cat, row, tgt in reps:
        pa_i = int(row["pa"])
        r_i = int(np.flatnonzero(rad == row["radius"])[0])
        vels = {"C0_vel": float(row["c0_velocity"]), f"{tgt}_vel": float(row[f"{tgt}_vel"])}
        if cat == "0_motivating_pa51_r47":
            vels["v300_ref"] = 300.0
        for vtag, vv in vels.items():
            if not np.isfinite(vv):
                continue
            prof = compute_detailed_static_profile(p_st0, p_val, rad, ts, i38, win38, pa_i, r_i, vv, rsun, 3.0)
            if not prof["valid"]:
                continue
            c_rad = prof["candidate_radii"]
            c_samp = prof["candidate_samples"]
            s_b0 = c_samp[int(np.argmin(np.abs(c_rad - prof["rho_b0"])))]
            s_btm = c_samp[int(np.argmin(np.abs(c_rad - prof["rho_btm"])))]
            s_bp = c_samp[int(np.argmin(np.abs(c_rad - prof["rho_bp"])))]
            for wi, widx in enumerate(prof["valid_indices"]):
                prof_rows.append(
                    dict(
                        category=cat,
                        velocity_tag=vtag,
                        pa=pa_i,
                        radius=float(row["radius"]),
                        velocity=vv,
                        witness_pair=int(pairs[widx]),
                        witness_dt_hours=float((ts[i38] - ts[widx]) / 3600.0),
                        weight=float(prof["weights"][wi]),
                        n_eff=float(prof["n_eff"]),
                        outward_radius=float(prof["outward_radii"][wi]),
                        outward_sample=float(prof["outward_samples"][wi]),
                        static_rho_b0_sample=float(s_b0[wi]),
                        static_rho_btm_sample=float(s_btm[wi]),
                        static_rho_bper_sample=float(s_bp[wi]),
                        outward_mean=float(prof["outward"]),
                        B0=float(prof["b0_max"]),
                        Btm=float(prof["btm_max"]),
                        Bpersist=float(prof["bp_max"]),
                        Buwm=float(prof["buwm_max"]),
                        rho_B0=float(prof["rho_b0"]),
                        rho_Btm=float(prof["rho_btm"]),
                        rho_Bpersist=float(prof["rho_bp"]),
                    )
                )
        # Leave-one-out on C0 trajectory (and v=300 for motivating cell)
        v_loo = 300.0 if cat == "0_motivating_pa51_r47" else float(row["c0_velocity"])
        if np.isfinite(v_loo):
            for lr in compute_matched_leave_one_out(p_st0, p_val, rad, ts, i38, win38, pa_i, r_i, v_loo, rsun, 3.0):
                d_idx = int(lr["dropped_idx"])
                drop_pair = "NONE" if d_idx < 0 else int(pairs[d_idx])
                loo_rows.append(dict(category=cat, pa=pa_i, radius=float(row["radius"]), velocity=v_loo, drop_pair=drop_pair, **lr))

    pd.DataFrame(prof_rows).to_csv(loc / "static_temporal_profiles.csv", index=False)
    pd.DataFrame(loo_rows).to_csv(loc / "leave_one_out_audit.csv", index=False)

    # Secondary real-data sensitivity (UWM, C2-H 0.25/0.50/0.75) on Pairs 38..41 ROIs
    sec_rows = []
    shared_geo = {}
    for pair in FOCUS_PAIRS:
        i = int(np.flatnonzero(pairs == pair)[0])
        win, _ = get_trailing_window_indices(ts, i, 6.0)
        vol = compute_d40c_volumes_at_t(p_st0, p_val, rad, ts, i, win, VELOCITY, rsun, 3.0, _shared_geometry=shared_geo)
        ons = compute_local_onset_at_t(p_st0, p_val, ts, i, win, bool(inp["first"][i]), 3.0)
        pub = inp["accepted"][i] & p_val[i].T
        for m_sec, c_val, m_base in (
            ("C0", 0.5 if inp["first"][i] else 1.0, "C0"),
            ("C1-A", 0.5 if inp["first"][i] else 1.0, "C1-A"),
            ("UWM", 0.5 if inp["first"][i] else 1.0, "UWM"),
            ("C2-S", ons["coeff_c2s"], "C2-S"),
            ("C2-H_0.25", ons["coeff_c2h_025"], "C2-H"),
            ("C2-H_0.50", ons["coeff_c2h_050"], "C2-H"),
            ("C2-H_0.75", ons["coeff_c2h_075"], "C2-H"),
        ):
            sel = select_mode_velocity_map(vol, m_base, p_val[i].T, VELOCITY, c_val)
            ev = np.where(pub & sel["valid"], np.nan_to_num(sel["evidence"], nan=0.0), 0.0)
            for roi_name in ("focused_box", "upper_left", "main_cme", "west_streamer_control"):
                rm = rois[roi_name] & pub & sel["valid"]
                sec_rows.append(
                    dict(
                        pair=pair,
                        variant=m_sec,
                        roi=roi_name,
                        total_ret=float(ev[rm].sum()),
                        pos_cells=int((ev[rm] > 0).sum()),
                        frac_n1=float(ev[rm & (sel["n_valid"] == 1)].sum() / max(ev[rm].sum(), 1e-12)),
                    )
                )
    pd.DataFrame(sec_rows).to_csv(loc / "focused_secondary_sensitivity.csv", index=False)


def audit_roi_velocity_and_gaussians(root: Path) -> None:
    day = "20101212"
    loc = root / day
    inp = load_inputs(day)
    pa, rad, pairs = inp["pa"], inp["radius_px"], inp["pair"]
    rois = build_rois(pa, rad)

    est_ev = {m: np.load(loc / m / "evidence.npz") for m in PRIMARY_MODES}
    est_life = {m: pd.read_csv(loc / m / "track_lifecycle.csv") for m in PRIMARY_MODES}
    est_fits_raw = {m: records(loc / m / "fits.jsonl.gz") for m in PRIMARY_MODES}

    roi_rows = []
    vel_rows = []
    gauss_rows = []

    for pair in FOCUS_PAIRS:
        i = int(np.flatnonzero(pairs == pair)[0])
        c0_d = est_ev["C0"]
        c0_ev = np.where(c0_d["publication_valid"][i], np.nan_to_num(c0_d["evidence"][i], nan=0.0), 0.0)
        c0_vel = c0_d["velocity"][i]

        for m in PRIMARY_MODES:
            d = est_ev[m]
            pub = d["publication_valid"][i]
            ev = np.where(pub, np.nan_to_num(d["evidence"][i], nan=0.0), 0.0)
            vel = d["velocity"][i]
            nv = d["n_valid"][i]
            ne = d["n_eff"][i]
            cur_c = d["cur_contrib"][i]
            hist_c = d["hist_contrib"][i]
            cur_frac = np.where((cur_c + hist_c) > 0, cur_c / (cur_c + hist_c), np.nan)
            v_mot = d["v_motion"][i]
            v_rel = d["v_relaxed"][i]
            v_inc = d["v_onset_increment"][i]
            frz_ev = np.where(pub & d["frozen_valid"][i], np.nan_to_num(d["frozen_evidence"][i], nan=0.0), 0.0)

            fit = est_fits_raw[m][i]
            params = np.asarray(fit["parameters"], dtype=float).reshape(-1, 3)
            keep = np.asarray(fit["keep"], dtype=bool)
            pk = params[keep]
            y = d["pa_time_sum"][i]
            w, bg_arr, un_arr = partition(pk, float(fit["background"]), y, pa)
            q_slots = w[:, :, None] * ev
            bg_q = bg_arr[:, None] * ev
            un_q = un_arr[:, None] * ev

            life_i = est_life[m]
            life_i = life_i[life_i["pair"] == pair].set_index("slot") if len(life_i) else pd.DataFrame()
            ul_slots = [s for s, row_p in enumerate(pk) if 15.0 <= row_p[0] <= 70.0]
            best_ul = max(ul_slots, key=lambda s: float(q_slots[s][rois["upper_left"]].sum())) if ul_slots else None

            for roi_name, rmask in rois.items():
                sel_mask = rmask & pub
                for mode_tag, e_cur in (("reoptimized", ev), ("frozen_c0_vel", frz_ev)):
                    newly_pos = sel_mask & (c0_ev == 0) & (e_cur > 0)
                    pos_m = sel_mask & (e_cur > 0)
                    if mode_tag == "reoptimized":
                        t_q = float(q_slots[best_ul][sel_mask].sum()) if best_ul is not None else 0.0
                        oth_conf = 0.0
                        unconf = 0.0
                        for s_idx in range(len(pk)):
                            if s_idx == best_ul:
                                continue
                            tid = int(life_i.loc[s_idx, "track"]) if s_idx in life_i.index else 0
                            qm = float(q_slots[s_idx][sel_mask].sum())
                            if tid > 0:
                                oth_conf += qm
                            else:
                                unconf += qm
                        bg_m = float(bg_q[sel_mask].sum())
                        un_m = float(un_q[sel_mask].sum())
                        vm_tot = float(v_mot[sel_mask].sum())
                        vr_tot = float(v_rel[sel_mask].sum())
                        vi_tot = float(v_inc[sel_mask].sum())
                        vi_n1 = float(v_inc[sel_mask & (nv == 1)].sum())
                        vi_n2p = float(v_inc[sel_mask & (nv >= 2)].sum())
                        mean_cf = float(np.nanmean(cur_frac[pos_m])) if pos_m.any() else np.nan
                        v_diff = np.where(pos_m & np.isfinite(vel) & np.isfinite(c0_vel), vel - c0_vel, np.nan)
                        mean_vd = float(np.nanmean(v_diff)) if np.isfinite(v_diff).any() else np.nan
                        mean_vel = float(np.nanmean(vel[pos_m])) if pos_m.any() else np.nan
                    else:
                        t_q = oth_conf = unconf = bg_m = un_m = np.nan
                        vm_tot = vr_tot = vi_tot = vi_n1 = vi_n2p = mean_cf = mean_vd = mean_vel = np.nan

                    roi_rows.append(
                        dict(
                            pair=pair,
                            mode=m,
                            velocity_mode=mode_tag,
                            roi=roi_name,
                            total_ret=float(e_cur[sel_mask].sum()),
                            positive_cells=int(pos_m.sum()),
                            newly_positive_cells=int(newly_pos.sum()),
                            ret_n1=float(e_cur[sel_mask & (nv == 1)].sum()),
                            ret_n2=float(e_cur[sel_mask & (nv == 2)].sum()),
                            ret_n3plus=float(e_cur[sel_mask & (nv >= 3)].sum()),
                            new_ret_n1=float(e_cur[newly_pos & (nv == 1)].sum()),
                            new_ret_n2=float(e_cur[newly_pos & (nv == 2)].sum()),
                            new_ret_n3plus=float(e_cur[newly_pos & (nv >= 3)].sum()),
                            v_motion_ret=vm_tot,
                            v_relaxed_ret=vr_tot,
                            v_onset_increment_ret=vi_tot,
                            v_onset_inc_n1=vi_n1,
                            v_onset_inc_n2plus=vi_n2p,
                            mean_cur_contrib_frac=mean_cf,
                            mean_neff_pos=float(np.nanmean(ne[pos_m])) if pos_m.any() else np.nan,
                            mean_vel_pos=mean_vel,
                            mean_vel_diff=mean_vd,
                            upper_left_matched_q=t_q,
                            other_confirmed_q=oth_conf,
                            unconfirmed_q=unconf,
                            background_q=bg_m,
                            unexplained_q=un_m,
                        )
                    )

            # Velocity & support breakdown on focused_box & upper_left
            for roi_name in ("focused_box", "upper_left"):
                rm = rois[roi_name] & pub & (ev > 0)
                vel_rows.append(
                    dict(
                        pair=pair,
                        mode=m,
                        roi=roi_name,
                        total_ret=float(ev[rm].sum()),
                        frozen_ret=float(frz_ev[rois[roi_name] & pub].sum()),
                        pos_cells=int(rm.sum()),
                        cells_n1=int((rm & (nv == 1)).sum()),
                        cells_n2=int((rm & (nv == 2)).sum()),
                        cells_n3plus=int((rm & (nv >= 3)).sum()),
                        ret_n1=float(ev[rm & (nv == 1)].sum()),
                        ret_n2=float(ev[rm & (nv == 2)].sum()),
                        ret_n3plus=float(ev[rm & (nv >= 3)].sum()),
                        mean_cur_contrib_frac=float(np.nanmean(cur_frac[rm])) if rm.any() else np.nan,
                        frac_vel_changed_from_c0=float(np.mean(vel[rm] != c0_vel[rm])) if rm.any() else np.nan,
                        mean_abs_vel_diff=float(np.nanmean(np.abs(vel[rm] - c0_vel[rm]))) if rm.any() else np.nan,
                    )
                )

            if pair in (38, 39, 40):
                g_prof = d29.model(pk, float(fit["background"]), y, pa)["g"]
                for s_idx, (cpa, sig, amp) in enumerate(pk):
                    tid = int(life_i.loc[s_idx, "track"]) if s_idx in life_i.index else 0
                    state = str(life_i.loc[s_idx, "state"]) if s_idx in life_i.index else "none"
                    max_ov = 0.0
                    for o_idx in range(len(pk)):
                        if o_idx == s_idx:
                            continue
                        denom_ov = float(np.maximum(g_prof[s_idx], g_prof[o_idx]).sum())
                        if denom_ov > 0:
                            max_ov = max(max_ov, float(np.minimum(g_prof[s_idx], g_prof[o_idx]).sum() / denom_ov))
                    gauss_rows.append(
                        dict(
                            pair=pair, mode=m, k_total=len(pk), slot=s_idx, track=tid, state=state,
                            cpa=float(cpa), sigma=float(sig),
                            fwhm=float(min(360.0, 2.0 * np.sqrt(2.0 * np.log(2.0)) * sig)),
                            amplitude=float(amp), background=float(fit["background"]), fit_r=float(fit["r"]),
                            owned_q=float(fit["mass"][s_idx]), max_angular_overlap=max_ov,
                            focused_box_q=float(q_slots[s_idx][rois["focused_box"] & pub].sum()),
                            upper_left_q=float(q_slots[s_idx][rois["upper_left"] & pub].sum()),
                            main_cme_q=float(q_slots[s_idx][rois["main_cme"] & pub].sum()),
                        )
                    )

    pd.DataFrame(roi_rows).to_csv(loc / "roi_evidence_comparison.csv", index=False)
    pd.DataFrame(vel_rows).to_csv(loc / "velocity_support_audit.csv", index=False)
    pd.DataFrame(gauss_rows).to_csv(loc / "gaussian_comparison.csv", index=False)
    for z in est_ev.values():
        z.close()


def audit_local_onset_and_real_data(root: Path) -> None:
    real_rows = []
    onset_rows = []
    for day in DAYS:
        loc = root / day
        inp = load_inputs(day)
        pa, rad = inp["pa"], inp["radius_px"]
        rois = build_rois(pa, rad)
        ctrl_mask = rois["west_streamer_control"] | rois["south_quiet_control"] | rois["northwest_control"]
        target_mask = inp["subset"] == "EVALUATION"
        accepted = inp["accepted"]

        with np.load(loc / "onset_diagnostics.npz") as ons, np.load(loc / "C0/evidence.npz") as c0_arc:
            c0_ev = np.where(c0_arc["publication_valid"], np.nan_to_num(c0_arc["evidence"], nan=0.0), 0.0)
            c0_pub = c0_arc["publication_valid"]
            eta_all = ons["eta"]
            c2s_all = ons["coeff_c2s"]

            for m in PRIMARY_MODES:
                with np.load(loc / m / "evidence.npz") as f:
                    pub = f["publication_valid"]
                    ev = np.where(pub, np.nan_to_num(f["evidence"], nan=0.0), 0.0)
                    nv = f["n_valid"]
                    ne = f["n_eff"]
                    cur_c = f["cur_contrib"]
                    hist_c = f["hist_contrib"]
                    cur_f = np.where((cur_c + hist_c) > 0, cur_c / (cur_c + hist_c), np.nan)
                    v_inc = f["v_onset_increment"]
                    btm_gt = (f["static"] > f["outward"]) if m == "C1-A" else np.zeros_like(pub)
                fits = pd.read_csv(loc / m / "fitting_summary.csv")
                frames = pd.read_csv(loc / m / "frames.csv")
                life = pd.read_csv(loc / m / "track_lifecycle.csv")
                memb = pd.read_csv(loc / m / "track_membership.csv") if (loc / m / "track_membership.csv").stat().st_size > 1 else pd.DataFrame()

                for scope, f_sel in (("full_history", np.ones(len(accepted), dtype=bool)), ("target_day", target_mask)):
                    f_idx = np.flatnonzero(f_sel)
                    ev_s = ev[f_idx]
                    c0_s = c0_ev[f_idx]
                    pub_s = pub[f_idx]
                    nv_s = nv[f_idx]
                    ne_s = ne[f_idx]
                    vi_s = v_inc[f_idx]
                    newly_pos = pub_s & (c0_s == 0) & (ev_s > 0)
                    pos_s = pub_s & (ev_s > 0)
                    ctrl_s = pub_s & ctrl_mask[None, :, :]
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

                    ne_pos = ne_s[pos_s]
                    real_rows.append(
                        dict(
                            date=day,
                            mode=m,
                            paired_motion_baseline=PAIRED_MOTION_BASELINE[m],
                            scope=scope,
                            observations=int(len(f_idx)),
                            accepted_observations=int(accepted[f_idx].sum()),
                            total_ret=float(ev_s.sum()),
                            newly_restored_ret=float(ev_s[newly_pos].sum()),
                            v_onset_increment_ret=float(vi_s[pub_s].sum()),
                            stationary_control_ret=float(ev_s[ctrl_s].sum()),
                            v_onset_inc_stationary_ctrl=float(vi_s[ctrl_s].sum()),
                            mean_gaussians_per_obs=float(fr_s["components"].mean()),
                            confirmed_tracks=n_tracks,
                            births=int(fr_s["birth"].sum()),
                            continuations=int(fr_s["continuation"].sum()),
                            replacement_births=repl_births,
                            unsupported_observations=int((fr_s["valid"] & (fr_s["confirmed_active"] == 0)).sum()),
                            expiries=int(fr_s["expired"].sum()),
                            accepted_members=int(len(memb[memb["frame"].isin(f_idx)])) if len(memb) else 0,
                            mean_track_lifetime_frames=mean_life,
                            mean_track_velocity_kms=mean_vel,
                            mean_cpa_deg=float(fi_s["cpa"].mean()) if len(fi_s) else np.nan,
                            mean_sigma_deg=float(fi_s["sigma"].mean()) if len(fi_s) else np.nan,
                            single_sample_pos_cells=int((pos_s & (nv_s == 1)).sum()),
                            single_sample_ret_frac=float(ev_s[pos_s & (nv_s == 1)].sum() / max(ev_s.sum(), 1e-12)),
                            mean_cur_contrib_frac=float(np.nanmean(cur_f[f_idx][pos_s])) if pos_s.any() else np.nan,
                            neff_p25=float(np.quantile(ne_pos, 0.25)) if len(ne_pos) else np.nan,
                            neff_p50=float(np.quantile(ne_pos, 0.50)) if len(ne_pos) else np.nan,
                            neff_p75=float(np.quantile(ne_pos, 0.75)) if len(ne_pos) else np.nan,
                            suppressed_frac=float((btm_gt[f_idx] & pub_s).mean()),
                        )
                    )

            # Local onset triggering frequency & repeated relaxation audit (Section 34)
            for scope, f_sel in (("full_history", np.ones(len(accepted), dtype=bool)), ("target_day", target_mask)):
                f_idx = np.flatnonzero(f_sel)
                eta_s = eta_all[f_idx]
                c2s_s = c2s_all[f_idx]
                pub_s = c0_pub[f_idx]
                for reg_name, rmask in (("all_valid", np.ones((360, len(rad)), dtype=bool)), ("stationary_controls", ctrl_mask)):
                    m_3d = pub_s & rmask[None, :, :]
                    rel_cnt = (m_3d & (eta_s > 0.05)).sum(axis=0)
                    onset_rows.append(
                        dict(
                            date=day,
                            scope=scope,
                            region=reg_name,
                            mean_eta=float(np.nanmean(eta_s[m_3d])) if m_3d.any() else np.nan,
                            frac_eta_gt_025=float((eta_s[m_3d] > 0.25).mean()) if m_3d.any() else np.nan,
                            frac_eta_gt_050=float((eta_s[m_3d] > 0.50).mean()) if m_3d.any() else np.nan,
                            frac_eta_gt_075=float((eta_s[m_3d] > 0.75).mean()) if m_3d.any() else np.nan,
                            mean_coeff_c2s=float(np.nanmean(c2s_s[m_3d])) if m_3d.any() else np.nan,
                            cells_relaxed_2plus_frames=int((rel_cnt >= 2).sum()),
                            cells_relaxed_5plus_frames=int((rel_cnt >= 5).sum()),
                            max_relaxation_frames_per_cell=int(rel_cnt.max()) if rel_cnt.size else 0,
                        )
                    )

    pd.DataFrame(real_rows).to_csv(root / "real_data_metrics.csv", index=False)
    pd.DataFrame(onset_rows).to_csv(root / "local_onset_audit.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("all", "focus", "real_metrics"), default="all")
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    root = OUT / a.run_id
    t0 = perf_counter()
    if a.stage in ("all", "focus"):
        audit_motivating_cell_and_source_radius(root)
        audit_roi_velocity_and_gaussians(root)
    if a.stage in ("all", "real_metrics"):
        audit_local_onset_and_real_data(root)
    print(f"[audit] {a.stage} completed in {perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
