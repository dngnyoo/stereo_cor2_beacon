"""Comprehensive quantitative audit for RET-D40-B static estimator ablation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from matplotlib.path import Path as Polygon

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d33_inputs import d29, records
from experiments.ret_tracking.d40b_pipeline import DAYS, OUT, load_inputs
from experiments.ret_tracking.d40b_static import ESTIMATORS, compute_candidate_profile
from experiments.ret_tracking.run_d22_online_ret import VELOCITY
from experiments.ret_tracking.run_d39 import Inputs as D39Inputs

FOCUS_PAIRS = (38, 39, 40, 41)


def build_rois(pa: np.ndarray, rad: np.ndarray, vertices=None, sx=None, sy=None) -> dict[str, np.ndarray]:
    pa2d = pa[:, None]
    r2d = rad[None, :]
    rois = {
        "focused_box": (pa2d >= 40.0) & (pa2d <= 60.0) & (r2d >= 40.0) & (r2d <= 60.0),
        "upper_left": (pa2d >= 20.0) & (pa2d <= 80.0) & (r2d >= 22.0) & (r2d <= 122.5),
        "main_cme": (pa2d >= 90.0) & (pa2d <= 150.0) & (r2d >= 22.0) & (r2d <= 122.5),
        # Documented non-CME stationary/quiet control sectors outside both 20101212 CME wedges.
        "west_streamer_control": (pa2d >= 250.0) & (pa2d <= 290.0) & (r2d >= 22.0) & (r2d <= 122.5),
        "south_quiet_control": (pa2d >= 190.0) & (pa2d <= 240.0) & (r2d >= 22.0) & (r2d <= 122.5),
        "northwest_control": (pa2d >= 300.0) & (pa2d <= 350.0) & (r2d >= 22.0) & (r2d <= 122.5),
    }
    if vertices is not None and sx is not None and sy is not None:
        v = np.asarray(vertices, float)
        x, y = pa_r_to_xy(pa2d, r2d, sx, sy)
        poly = Polygon(np.vstack((v, v[0])), closed=True)
        rois["user_polygon"] = poly.contains_points(np.c_[x.ravel(), y.ravel()], radius=1e-10).reshape(x.shape)
    return rois


def audit_source_radius_and_paths(root: Path) -> None:
    day = "20101212"
    loc = root / day
    inp = load_inputs(day)
    pa = inp["pa"]
    rad = inp["radius_px"]
    pairs = inp["pair"]
    ts = inp["ts"]
    rsun = float(inp["rsun"])
    p_st0 = inp["polar"][0]
    p_val = inp["polar_valid"]

    d39 = D39Inputs(day)
    rois = build_rois(pa, rad)
    fbox = rois["focused_box"]

    with np.load(loc / "focused_roi_volumes.npz") as fvol:
        f_pa = fvol["pa"]
        f_rad = fvol["radius"]

        est_data = {m: np.load(loc / m / "evidence.npz") for m in ESTIMATORS}
        source_rows = []
        for pair in FOCUS_PAIRS:
            i = int(np.flatnonzero(pairs == pair)[0])
            s0 = est_data["S0"]
            s1 = est_data["S1"]
            s2 = est_data["S2"]
            s3 = est_data["S3"]
            s4 = est_data["S4"]
            s5 = est_data["S5"]
            s6 = est_data["S6"]

            v_idx_s0 = s0["vel_idx"][i]
            for pi in range(len(f_pa)):
                p_idx = int(f_pa[pi])
                for ri in range(len(f_rad)):
                    r_idx = int(np.flatnonzero(rad == f_rad[ri])[0])
                    vj = int(v_idx_s0[p_idx, r_idx])
                    outw = float(fvol[f"p{pair}_outward"][pi, ri, vj])
                    b0 = float(fvol[f"p{pair}_S0"][pi, ri, vj])
                    b1 = float(fvol[f"p{pair}_S1"][pi, ri, vj])
                    b2 = float(fvol[f"p{pair}_S2"][pi, ri, vj])
                    b3 = float(fvol[f"p{pair}_S3"][pi, ri, vj])
                    b4 = float(fvol[f"p{pair}_S4"][pi, ri, vj])
                    b5 = float(fvol[f"p{pair}_S5"][pi, ri, vj])
                    b6 = float(fvol[f"p{pair}_S6"][pi, ri, vj])
                    rho = float(fvol[f"p{pair}_rho_opt"][pi, ri, vj])
                    nv = int(fvol[f"p{pair}_n_valid"][pi, ri, vj])
                    neff = float(fvol[f"p{pair}_n_eff"][pi, ri, vj])
                    ccnt = int(fvol[f"p{pair}_cand_count"][pi, ri, vj])
                    sret0 = float(s0["signed"][i, p_idx, r_idx])
                    pret0 = float(s0["evidence"][i, p_idx, r_idx])
                    disp = rho - float(f_rad[ri]) if np.isfinite(rho) else np.nan
                    if nv == 1:
                        mech = "single_sample_tie"
                    elif sret0 > 0:
                        mech = "surviving_positive"
                    elif abs(disp) <= 1.5:
                        mech = "local_dominant"
                    elif disp < -1.5:
                        mech = "remote_inner_static"
                    else:
                        mech = "remote_outer_static"
                    source_rows.append(
                        dict(
                            pair=pair,
                            pa=float(f_pa[pi]),
                            radius=float(f_rad[ri]),
                            pos_rd=float(np.maximum(d39.signed[i, p_idx, r_idx], 0.0)),
                            pre_st0=float(p_st0[i, r_idx, p_idx]),
                            s0_velocity=float(VELOCITY[vj]),
                            outward=outw,
                            s0_static=b0,
                            rho_opt=rho,
                            rho_displacement=disp,
                            tied_max_count=int(s0["tied_max_count"][i, p_idx, r_idx]),
                            local_static=b5,
                            median_static=b4,
                            p75_static=b3,
                            p90_static=b2,
                            p95_static=b1,
                            max_median_local=b6,
                            s0_signed_ret=sret0,
                            s0_positive_ret=pret0,
                            s4_positive_ret=float(s4["evidence"][i, p_idx, r_idx]),
                            s5_positive_ret=float(s5["evidence"][i, p_idx, r_idx]),
                            s6_positive_ret=float(s6["evidence"][i, p_idx, r_idx]),
                            n_valid=nv,
                            n_eff=neff,
                            candidate_count=ccnt,
                            suppression_mechanism=mech,
                        )
                    )
        df_src = pd.DataFrame(source_rows)
        df_src.to_csv(loc / "focused_source_radius_audit.csv", index=False)

        # Select 7 representative cells from Pair 038 focused ROI (PA 40-60, R 40-60)
        p38 = df_src[df_src["pair"] == 38].copy()
        i38 = int(np.flatnonzero(pairs == 38)[0])
        p38["s2_ret"] = [float(est_data["S2"]["evidence"][i38, int(r.pa), int(np.flatnonzero(rad == r.radius)[0])]) for r in p38.itertuples()]
        p38["s3_ret"] = [float(est_data["S3"]["evidence"][i38, int(r.pa), int(np.flatnonzero(rad == r.radius)[0])]) for r in p38.itertuples()]
        p38["s4_nv"] = [int(est_data["S4"]["n_valid"][i38, int(r.pa), int(np.flatnonzero(rad == r.radius)[0])]) for r in p38.itertuples()]
        p38["s5_nv"] = [int(est_data["S5"]["n_valid"][i38, int(r.pa), int(np.flatnonzero(rad == r.radius)[0])]) for r in p38.itertuples()]
        p38["s4_vel"] = [float(est_data["S4"]["velocity"][i38, int(r.pa), int(np.flatnonzero(rad == r.radius)[0])]) for r in p38.itertuples()]
        p38["s5_vel"] = [float(est_data["S5"]["velocity"][i38, int(r.pa), int(np.flatnonzero(rad == r.radius)[0])]) for r in p38.itertuples()]

        def pick_one(sub, score_col, used):
            avail = sub[~sub.index.isin(used)]
            if len(avail) == 0:
                avail = p38[~p38.index.isin(used)]
            idx = avail[score_col].idxmax()
            used.add(idx)
            return p38.loc[idx]

        used_idx = set()
        # 1. Strong positive RD with zero S0 RET (prefer multi-sample if strong, else max pos_rd)
        c1 = pick_one(p38[p38["s0_positive_ret"] == 0], "pos_rd", used_idx)
        # 2. Strong positive RD with low S0 RET (0 < RET < 1.5)
        c2 = pick_one(p38[(p38["s0_positive_ret"] > 0) & (p38["s0_positive_ret"] < 1.5)], "pos_rd", used_idx)
        # 3. Surviving S0 core
        c3 = pick_one(p38[p38["s0_positive_ret"] > 0], "s0_positive_ret", used_idx)
        # 4. Newly restored Median Static structure (prefer multi-sample S4 n_valid >= 2)
        sub4 = p38[(p38["s0_positive_ret"] == 0) & (p38["s4_positive_ret"] > 0.5) & (p38["s4_nv"] >= 2)]
        if len(sub4) == 0:
            sub4 = p38[(p38["s0_positive_ret"] == 0) & (p38["s4_positive_ret"] > 0)]
        c4 = pick_one(sub4, "s4_positive_ret", used_idx)
        # 5. Newly restored percentile static (P75/P90, multi-sample preferred)
        sub5 = p38[(p38["s0_positive_ret"] == 0) & (p38["s3_ret"] > 0) & (p38["s4_nv"] >= 2)]
        if len(sub5) == 0:
            sub5 = p38[(p38["s0_positive_ret"] == 0) & (p38["s2_ret"] > 0)]
        c5 = pick_one(sub5, "s3_ret", used_idx)
        # 6. Structure restored only (or strongly selectively) by Local Static S5 vs S0 & S4
        sub6 = p38[(p38["s0_positive_ret"] == 0) & (p38["s4_positive_ret"] <= 0.1) & (p38["s5_positive_ret"] > 0)]
        if len(sub6) == 0:
            p38["s5_gain"] = p38["s5_positive_ret"] - p38["s4_positive_ret"]
            sub6 = p38[p38["s5_positive_ret"] > p38["s4_positive_ret"]]
            c6 = pick_one(sub6, "s5_gain", used_idx)
        else:
            c6 = pick_one(sub6, "s5_positive_ret", used_idx)
        # 7. Suspected stationary false positive in focused ROI (low pos_rd/high static, multi-sample, zero S0, positive S4/S5)
        sub7 = p38[(p38["s0_positive_ret"] == 0) & (p38["s4_nv"] >= 3) & (p38["pos_rd"] < 150) & ((p38["s4_positive_ret"] > 0) | (p38["s5_positive_ret"] > 0))]
        if len(sub7) == 0:
            sub7 = p38[(p38["s0_positive_ret"] == 0) & (p38["s4_nv"] >= 2)]
        c7 = pick_one(sub7, "s4_positive_ret", used_idx)

        reps = [
            ("1_strong_pos_rd_zero_s0", c1, "S0"),
            ("2_strong_pos_rd_low_s0", c2, "S0"),
            ("3_surviving_s0_core", c3, "S0"),
            ("4_restored_median_s4", c4, "S4"),
            ("5_restored_percentile", c5, "S3"),
            ("6_restored_local_s5", c6, "S5"),
            ("7_suspected_stationary_fp", c7, "S4"),
        ]

        win38, _ = get_trailing_window_indices(ts, i38, 6.0)
        path_rows = []
        prof_rows = []
        rep_meta = []
        for label, row, target_est in reps:
            pa_i = int(row["pa"])
            r_i = int(np.flatnonzero(rad == row["radius"])[0])
            # Inspect at both S0 winning velocity and target estimator winning velocity
            v_map = {"S0": float(row["s0_velocity"]), target_est: float(est_data[target_est]["velocity"][i38, pa_i, r_i])}
            rep_meta.append(
                dict(
                    category=label,
                    target_estimator=target_est,
                    pa=pa_i,
                    radius=float(row["radius"]),
                    pos_rd=float(row["pos_rd"]),
                    pre_st0=float(row["pre_st0"]),
                    s0_vel=float(row["s0_velocity"]),
                    s4_vel=float(row["s4_vel"]),
                    s5_vel=float(row["s5_vel"]),
                    s0_ret=float(row["s0_positive_ret"]),
                    s3_ret=float(row["s3_ret"]),
                    s4_ret=float(row["s4_positive_ret"]),
                    s5_ret=float(row["s5_positive_ret"]),
                    s6_ret=float(row["s6_positive_ret"]),
                    s0_nv=int(row["n_valid"]),
                    s4_nv=int(row["s4_nv"]),
                    s5_nv=int(row["s5_nv"]),
                )
            )
            for v_tag, v_val in (("S0_vel", v_map["S0"]), (f"{target_est}_vel", v_map[target_est])):
                prof = compute_candidate_profile(p_st0, p_val, rad, ts, i38, win38, pa_i, r_i, v_val, rsun, 3.0)
                if not prof["valid"]:
                    continue
                for idx_s, w_idx in enumerate(prof["valid_indices"]):
                    path_rows.append(
                        dict(
                            category=label,
                            hypothesis_tag=v_tag,
                            pa=pa_i,
                            radius=float(row["radius"]),
                            velocity=v_val,
                            current_positive_input=float(p_st0[i38, r_i, pa_i]),
                            witness_pair=int(pairs[w_idx]),
                            historical_utc=float(prof["historical_utc"][idx_s]),
                            outward_radius=float(prof["outward_radii"][idx_s]),
                            outward_sample=float(prof["outward_samples"][idx_s]),
                            max_static_radius=float(prof["rho_opt"]),
                            max_static_sample=float(prof["max_static_samples"][idx_s]),
                            local_static_sample=float(prof["local_static_samples"][idx_s]),
                            weight=float(prof["weights"][idx_s]),
                            n_eff=float(prof["n_eff"]),
                            outward_contrib=float(prof["outward_contrib"][idx_s]),
                            max_static_contrib=float(prof["max_static_contrib"][idx_s]),
                            local_static_contrib=float(prof["local_static_contrib"][idx_s]),
                        )
                    )
                c_s = prof["candidate_scores"]
                pcts = np.percentile(c_s, [50, 75, 90, 95, 100], method="linear") if len(c_s) else [np.nan] * 5
                for rk, bs in zip(prof["candidate_radii"], prof["candidate_scores"]):
                    prof_rows.append(
                        dict(
                            category=label,
                            hypothesis_tag=v_tag,
                            pa=pa_i,
                            radius=float(row["radius"]),
                            velocity=v_val,
                            n_valid=int(prof["n_valid"]),
                            n_eff=float(prof["n_eff"]),
                            outward=float(prof["outward"]),
                            rho_opt=float(prof["rho_opt"]),
                            local_static=float(prof["local_static"]),
                            p50=float(pcts[0]),
                            p75=float(pcts[1]),
                            p90=float(pcts[2]),
                            p95=float(pcts[3]),
                            p100=float(pcts[4]),
                            candidate_radius=float(rk),
                            candidate_score=float(bs),
                        )
                    )
        pd.DataFrame(rep_meta).to_csv(loc / "representative_cells.csv", index=False)
        pd.DataFrame(path_rows).to_csv(loc / "representative_temporal_paths.csv", index=False)
        pd.DataFrame(prof_rows).to_csv(loc / "representative_candidate_profiles.csv", index=False)
        for z in est_data.values():
            z.close()


def audit_roi_and_gaussians(root: Path, vertices=None) -> None:
    day = "20101212"
    loc = root / day
    inp = load_inputs(day)
    pa = inp["pa"]
    rad = inp["radius_px"]
    pairs = inp["pair"]
    p_st0 = inp["polar"][0]
    d39 = D39Inputs(day)
    rois = build_rois(pa, rad, vertices, d39.sx, d39.sy)

    est_ev = {m: np.load(loc / m / "evidence.npz") for m in ESTIMATORS}
    est_fits = {m: pd.read_csv(loc / m / "fitting_summary.csv") for m in ESTIMATORS}
    est_life = {m: pd.read_csv(loc / m / "track_lifecycle.csv") for m in ESTIMATORS}
    est_fits_raw = {m: records(loc / m / "fits.jsonl.gz") for m in ESTIMATORS}

    roi_rows = []
    gauss_rows = []

    for pair in FOCUS_PAIRS:
        i = int(np.flatnonzero(pairs == pair)[0])
        s0_d = est_ev["S0"]
        s0_ev = np.where(s0_d["publication_valid"][i], np.nan_to_num(s0_d["evidence"][i], nan=0.0), 0.0)
        s0_vel = s0_d["velocity"][i]
        win_len = int(len(get_trailing_window_indices(inp["ts"], i, 6.0)[0]))

        for m in ESTIMATORS:
            d = est_ev[m]
            pub = d["publication_valid"][i]
            ev = np.where(pub, np.nan_to_num(d["evidence"][i], nan=0.0), 0.0)
            vel = d["velocity"][i]
            nv = d["n_valid"][i]
            ne = d["n_eff"][i]
            sb = d["second_best"][i]
            bs = d["best_score"][i]
            frz_ev = np.where(pub & d["frozen_valid"][i], np.nan_to_num(d["frozen_evidence"][i], nan=0.0), 0.0)

            # Gaussian fit & ownership for (pair, m)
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
            # Match upper-left structure slot (CPA in [15, 70])
            ul_slots = [s for s, row_p in enumerate(pk) if 15.0 <= row_p[0] <= 70.0]
            best_ul = max(ul_slots, key=lambda s: float(q_slots[s][rois["upper_left"]].sum())) if ul_slots else None

            for roi_name, rmask in rois.items():
                sel_mask = rmask & pub
                for mode_tag, e_cur in (("reoptimized", ev), ("frozen_s0_vel", frz_ev)):
                    newly_pos = sel_mask & (s0_ev == 0) & (e_cur > 0)
                    strengthened = sel_mask & (s0_ev > 0) & (e_cur > s0_ev)
                    weakened = sel_mask & (s0_ev > 0) & (e_cur < s0_ev)
                    lost = sel_mask & (s0_ev > 0) & (e_cur == 0)

                    # Ownership breakdown (for reoptimized primary)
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
                    else:
                        t_q = oth_conf = unconf = bg_m = un_m = np.nan

                    if mode_tag == "reoptimized":
                        n_1 = sel_mask & (nv == 1) & (e_cur > 0)
                        n_2 = sel_mask & (nv == 2) & (e_cur > 0)
                        n_3p = sel_mask & (nv >= 3) & (e_cur > 0)
                        new_1 = newly_pos & (nv == 1)
                        new_2 = newly_pos & (nv == 2)
                        new_3p = newly_pos & (nv >= 3)
                        pos_m = sel_mask & (e_cur > 0)
                        v_diff = np.where(pos_m & np.isfinite(vel) & np.isfinite(s0_vel), vel - s0_vel, np.nan)
                        margin = np.where(pos_m & np.isfinite(bs) & np.isfinite(sb), bs - sb, np.nan)
                    else:
                        n_1 = n_2 = n_3p = new_1 = new_2 = new_3p = pos_m = np.zeros_like(sel_mask)
                        v_diff = margin = np.array([np.nan])

                    roi_rows.append(
                        dict(
                            pair=pair,
                            estimator=m,
                            velocity_mode=mode_tag,
                            roi=roi_name,
                            total_ret=float(e_cur[sel_mask].sum()),
                            max_ret=float(e_cur[sel_mask].max()) if sel_mask.any() else 0.0,
                            positive_cells=int((sel_mask & (e_cur > 0)).sum()),
                            newly_positive_cells=int(newly_pos.sum()),
                            strengthened_cells=int(strengthened.sum()),
                            weakened_cells=int(weakened.sum()),
                            lost_cells=int(lost.sum()),
                            restored_st0_input=float(p_st0[i].T[newly_pos].sum()),
                            ret_n1=float(e_cur[n_1].sum()),
                            ret_n2=float(e_cur[n_2].sum()),
                            ret_n3plus=float(e_cur[n_3p].sum()),
                            new_ret_n1=float(e_cur[new_1].sum()),
                            new_ret_n2=float(e_cur[new_2].sum()),
                            new_ret_n3plus=float(e_cur[new_3p].sum()),
                            new_cells_n1=int(new_1.sum()),
                            new_cells_n2=int(new_2.sum()),
                            new_cells_n3plus=int(new_3p.sum()),
                            mean_neff_pos=float(np.nanmean(ne[pos_m])) if pos_m.any() else np.nan,
                            mean_vel_pos=float(np.nanmean(vel[pos_m])) if pos_m.any() else np.nan,
                            median_vel_pos=float(np.nanmedian(vel[pos_m])) if pos_m.any() else np.nan,
                            mean_vel_diff=float(np.nanmean(v_diff)) if np.isfinite(v_diff).any() else np.nan,
                            frac_high_vel_1000=float(np.mean(vel[pos_m] >= 1000.0)) if pos_m.any() else np.nan,
                            frac_fov_truncated=float(np.mean(nv[pos_m] < win_len)) if pos_m.any() else np.nan,
                            mean_vel_margin=float(np.nanmean(margin)) if np.isfinite(margin).any() else np.nan,
                            upper_left_matched_q=t_q,
                            other_confirmed_q=oth_conf,
                            unconfirmed_q=unconf,
                            background_q=bg_m,
                            unexplained_q=un_m,
                        )
                    )

            if pair in (38, 39, 40):
                # Pairwise component overlap in angular space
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
                            pair=pair,
                            estimator=m,
                            k_total=len(pk),
                            slot=s_idx,
                            track=tid,
                            state=state,
                            cpa=float(cpa),
                            sigma=float(sig),
                            fwhm=float(min(360.0, 2.0 * np.sqrt(2.0 * np.log(2.0)) * sig)),
                            amplitude=float(amp),
                            background=float(fit["background"]),
                            fit_r=float(fit["r"]),
                            owned_q=float(fit["mass"][s_idx]),
                            max_angular_overlap=max_ov,
                            focused_box_q=float(q_slots[s_idx][rois["focused_box"] & pub].sum()),
                            upper_left_q=float(q_slots[s_idx][rois["upper_left"] & pub].sum()),
                            main_cme_q=float(q_slots[s_idx][rois["main_cme"] & pub].sum()),
                        )
                    )

    pd.DataFrame(roi_rows).to_csv(loc / "roi_estimator_comparison.csv", index=False)
    pd.DataFrame(gauss_rows).to_csv(loc / "focused_gaussian_comparison.csv", index=False)
    for z in est_ev.values():
        z.close()


def audit_real_data_metrics(root: Path) -> None:
    rows = []
    for day in DAYS:
        loc = root / day
        inp = load_inputs(day)
        pa = inp["pa"]
        rad = inp["radius_px"]
        rois = build_rois(pa, rad)
        ctrl_mask = rois["west_streamer_control"] | rois["south_quiet_control"] | rois["northwest_control"]
        target_mask = inp["subset"] == "EVALUATION"
        accepted = inp["accepted"]

        s0_ev_arc = np.load(loc / "S0/evidence.npz")
        s0_ev = np.where(s0_ev_arc["publication_valid"], np.nan_to_num(s0_ev_arc["evidence"], nan=0.0), 0.0)

        for m in ESTIMATORS:
            with np.load(loc / m / "evidence.npz") as f:
                pub = f["publication_valid"]
                ev = np.where(pub, np.nan_to_num(f["evidence"], nan=0.0), 0.0)
                nv = f["n_valid"]
                ne = f["n_eff"]
            fits = pd.read_csv(loc / m / "fitting_summary.csv")
            frames = pd.read_csv(loc / m / "frames.csv")
            life = pd.read_csv(loc / m / "track_lifecycle.csv")
            memb = pd.read_csv(loc / m / "track_membership.csv") if (loc / m / "track_membership.csv").stat().st_size > 1 else pd.DataFrame()

            for scope, f_sel in (("full_history", np.ones(len(accepted), dtype=bool)), ("target_day", target_mask)):
                f_idx = np.flatnonzero(f_sel)
                ev_s = ev[f_idx]
                s0_s = s0_ev[f_idx]
                pub_s = pub[f_idx]
                nv_s = nv[f_idx]
                ne_s = ne[f_idx]

                newly_pos = pub_s & (s0_s == 0) & (ev_s > 0)
                pos_s = pub_s & (ev_s > 0)
                ctrl_s = pub_s & ctrl_mask[None, :, :]
                fr_s = frames[frames["frame"].isin(f_idx)]
                fi_s = fits[(fits["frame"].isin(f_idx)) & (fits["slot"] >= 0)]
                li_s = life[life["frame"].isin(f_idx)]
                conf_li = li_s[li_s["track"] > 0]

                # Track stats
                if len(conf_li):
                    t_grp = conf_li.groupby("track")
                    lifetimes = t_grp["frame"].agg(lambda s: int(s.max() - s.min() + 1))
                    mean_life = float(lifetimes.mean())
                    mean_vel = float(conf_li["velocity"].dropna().mean()) if conf_li["velocity"].notna().any() else np.nan
                    n_tracks = int(conf_li["track"].nunique())
                else:
                    mean_life = 0.0
                    mean_vel = np.nan
                    n_tracks = 0

                # Replacement births: track born after another track expired in the same PA vicinity? Approximate via births after first track expiry
                births_frames = fr_s[fr_s["birth"] > 0]["frame"].tolist()
                exp_frames = fr_s[fr_s["expired"] > 0]["frame"].tolist()
                first_exp = min(exp_frames) if exp_frames else 10**9
                repl_births = int(sum(1 for bf in births_frames if bf >= first_exp))

                ne_pos = ne_s[pos_s]
                rows.append(
                    dict(
                        date=day,
                        estimator=m,
                        scope=scope,
                        observations=int(len(f_idx)),
                        accepted_observations=int(accepted[f_idx].sum()),
                        total_ret=float(ev_s.sum()),
                        newly_restored_ret=float(ev_s[newly_pos].sum()),
                        stationary_control_ret=float(ev_s[ctrl_s].sum()),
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
                        neff_p25=float(np.quantile(ne_pos, 0.25)) if len(ne_pos) else np.nan,
                        neff_p50=float(np.quantile(ne_pos, 0.50)) if len(ne_pos) else np.nan,
                        neff_p75=float(np.quantile(ne_pos, 0.75)) if len(ne_pos) else np.nan,
                    )
                )
        s0_ev_arc.close()

    pd.DataFrame(rows).to_csv(root / "real_data_metrics.csv", index=False)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--stage", choices=("all", "focus", "real_metrics"), default="all")
    p.add_argument("--run-id", default="v01")
    p.add_argument("--roi-json", type=Path)
    a = p.parse_args()
    root = OUT / a.run_id
    vertices = json.loads(a.roi_json.read_text()) if a.roi_json else None
    t0 = perf_counter()
    if a.stage in ("all", "focus"):
        audit_source_radius_and_paths(root)
        audit_roi_and_gaussians(root, vertices)
    if a.stage in ("all", "real_metrics"):
        audit_real_data_metrics(root)
    print(f"[audit] {a.stage} completed in {perf_counter()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
