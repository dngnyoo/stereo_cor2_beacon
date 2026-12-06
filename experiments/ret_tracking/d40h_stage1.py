"""Stage 1 mathematical validation, Pair 038 decomposition, exact S1/S2/S3, and adversarial controls (RET-D40-H)."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d40b_audit import build_rois
from experiments.ret_tracking.d40b_pipeline import RESULTS_DIR, load_inputs
from experiments.ret_tracking.d40b_synthetic import PA, RADIUS, RSUN
from experiments.ret_tracking.d40c_synthetic import IMG_SIZE, _adiff, _base_grid
from experiments.ret_tracking.d40g_polarity import (
    compute_correspondence_sequence,
    compute_d40g_at_t,
    compute_joint_diagnostics_at_t,
)
from experiments.ret_tracking.d40g_synthetic import _preprocess_2d_all_polarities, build_d40g_physical_scenario
from experiments.ret_tracking.d40h_joint import (
    RESIDUAL_EPS,
    combine_values,
    compute_d40h_mode_at_t,
    sample_hypothesis_trace,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

D40G_OUT = RESULTS_DIR / "ret_d40g_polarity_correspondence" / "v01"
OUT = RESULTS_DIR / "ret_d40h_joint_polarity_competition"


def _load_real_day_with_chain(day: str) -> dict:
    inp = load_inputs(day)
    rc = pd.read_csv(D40G_OUT / "rd_chain_audit.csv")
    rc_d = rc[rc["date"].astype(str) == day].reset_index(drop=True)
    chain_ok = rc_d["correspondence_available"].to_numpy(bool)
    p2i = {int(p): idx for idx, p in enumerate(inp["pair"])}
    prev_idx = np.array(
        [p2i.get(int(pp), -1) if (ok and pd.notna(pp)) else -1 for pp, ok in zip(rc_d["prev_pair"], chain_ok)],
        dtype=np.int32,
    )
    p_pos, p_neg, p_val = inp["polar"][0], inp["polar"][1], inp["polar_valid"]
    c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)
    return dict(inp=inp, p_pos=p_pos, p_neg=p_neg, p_val=p_val, c_fld=c_fld, c_val=c_val, chain_ok=chain_ok, prev_idx=prev_idx)


def build_d40h_adversarial_scenario(name: str) -> dict:
    """Section 14 targeted 8 adversarial physical scenarios generated from I_t -> RD_t = I_t - I_{t-1}."""
    n_t = 12
    dt_base = 3600.0 if name == "adv_07_long_cadence_broad_cme" else (900.0 if name == "adv_08_short_cadence_narrow_cme" else 1800.0)
    rng, times, _, r2d, pa2d, val_2d = _base_grid(n_t=n_t, dt=dt_base)
    t_all = np.r_[times[0] - dt_base, times]
    imgs = rng.normal(0.0, 0.005, (len(t_all), IMG_SIZE, IMG_SIZE))

    true_cme = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    stat_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    art_mask = np.zeros((n_t, 360, len(RADIUS)), dtype=bool)
    chain_ok = np.ones(n_t, dtype=bool)
    chain_ok[0] = False
    prev_idx = np.arange(n_t, dtype=np.int32) - 1
    accepted = np.ones(n_t, dtype=bool)
    first_flag = np.zeros(n_t, dtype=bool)
    first_flag[0] = True
    events_truth = []

    def blob2d(pa0, sig_pa, r0, sig_r, amp=1.0):
        return amp * np.exp(-0.5 * (_adiff(pa2d, pa0) / sig_pa) ** 2 - 0.5 * ((r2d - r0) / sig_r) ** 2)

    def reg_stat(pa0, r0, hw_pa=18.0, hw_r=10.0):
        pm = _adiff(pa2d_pol, pa0) <= hw_pa
        rm = np.abs(RADIUS - r0) <= hw_r
        stat_mask[:, pm[:, None] & rm[None, :]] = True

    pa2d_pol = PA

    if name == "adv_01_two_fixed_peaks_opp_pol":
        # Two fixed peaks producing persistent +RD at r1=54 and -RD at r2=46 (monotonically opposite drift)
        for ti in range(len(t_all)):
            imgs[ti] += blob2d(60.0, 7.0, 54.0, 3.0, 0.5 + 0.5 * ti)
            imgs[ti] += blob2d(60.0, 7.0, 46.0, 3.0, 7.0 - 0.5 * ti)
        reg_stat(60.0, 54.0)
        reg_stat(60.0, 46.0)
        kind = "stationary_adversarial"
    elif name == "adv_02_sep_stat_bright_dim":
        # Spatially separated stationary brightening (r1=64) and dimming (r2=48)
        for ti in range(len(t_all)):
            imgs[ti] += blob2d(60.0, 8.0, 64.0, 3.5, 0.3 * (ti ** 1.3))
            imgs[ti] += blob2d(60.0, 8.0, 48.0, 3.5, max(0.0, 8.0 - 0.35 * (ti ** 1.3)))
        reg_stat(60.0, 64.0)
        reg_stat(60.0, 48.0)
        kind = "stationary_adversarial"
    elif name == "adv_03_alt_stat_two_radii":
        # Out-of-phase alternating stationary brightness at r1=58 and r2=50 (P at one while N at the other!)
        for ti in range(len(t_all)):
            if ti % 2 == 0:
                imgs[ti] += blob2d(60.0, 7.0, 58.0, 3.0, 3.0)
            else:
                imgs[ti] += blob2d(60.0, 7.0, 50.0, 3.0, 3.0)
        reg_stat(60.0, 58.0)
        reg_stat(60.0, 50.0)
        kind = "stationary_adversarial"
    elif name == "adv_04_simul_pos_neg_match_outward":
        # Simultaneous fixed stationary +RD at r1=56 and -RD at r2=56 - v*dt (v=380, dt=1800 -> ~8.0 px)
        delta_px = float(kms_to_px_per_sec(380.0, RSUN) * 1800.0)
        for ti in range(len(t_all)):
            imgs[ti] += blob2d(60.0, 7.0, 56.0, 3.0, 0.6 * ti)
            imgs[ti] += blob2d(60.0, 7.0, 56.0 - delta_px, 3.0, 8.0 - 0.6 * ti)
        reg_stat(60.0, 56.0)
        reg_stat(60.0, 56.0 - delta_px)
        kind = "stationary_adversarial"
    elif name == "adv_05_strong_inner_stat_weak_outer":
        # Strong inner stationary (r=34) + weak outer moving CME (r=44 -> 78 at v=360 km/s)
        for ti in range(len(t_all)):
            imgs[ti] += blob2d(55.0, 8.0, 34.0, 3.5, 1.5 * ti)
        reg_stat(55.0, 34.0)
        vp = float(kms_to_px_per_sec(360.0, RSUN))
        for ti, tval in enumerate(t_all):
            r_c = 44.0 + vp * (tval - times[0])
            imgs[ti] += blob2d(55.0, 7.0, r_c, 3.5, 1.4)
        for t in range(n_t):
            r_c = 44.0 + vp * (times[t] - times[0])
            pm = _adiff(pa2d_pol, 55.0) <= 15.0
            rm = np.abs(RADIUS - r_c) <= 10.0
            true_cme[t, pm[:, None] & rm[None, :]] = True
        events_truth.append(dict(id=1, cpa=55.0, v_true=360.0, onset=0))
        kind = "moving_adversarial"
    elif name == "adv_06_accidental_pos_neg_artifacts":
        # Isolated N spike at (t=5, r=48) and unrelated P spike at (t=8, r=70) along apparent v=554 km/s!
        imgs[6] -= blob2d(60.0, 7.0, 48.0, 3.0, 3.0)  # makes RD[5] negative, RD[6] positive artifact - wait: keep spike net via step at t=5 only in diff
        # Directly make isolated transient flashes: positive at t=8, negative at t=5
        for ti in range(5, len(t_all)):
            if ti == 5:
                imgs[ti] -= blob2d(60.0, 7.0, 48.0, 3.0, 4.0)
            elif ti >= 6:
                imgs[ti] -= blob2d(60.0, 7.0, 48.0, 3.0, 4.0)
        for ti in range(8, len(t_all)):
            imgs[ti] += blob2d(60.0, 7.0, 70.0, 3.0, 4.0)
        pm = _adiff(pa2d_pol, 60.0) <= 16.0
        art_mask[5, pm[:, None] & (np.abs(RADIUS - 48.0) <= 8.0)[None, :]] = True
        art_mask[8, pm[:, None] & (np.abs(RADIUS - 70.0) <= 8.0)[None, :]] = True
        kind = "artifact_adversarial"
    elif name == "adv_07_long_cadence_broad_cme":
        # dt = 3600s, v = 350 km/s, broad radial sigma_r = 10 px
        vp = float(kms_to_px_per_sec(350.0, RSUN))
        for ti, tval in enumerate(t_all):
            r_c = 28.0 + vp * (tval - times[0])
            imgs[ti] += blob2d(60.0, 12.0, r_c, 10.0, 3.0)
        for t in range(n_t):
            r_c = 28.0 + vp * (times[t] - times[0])
            pm = _adiff(pa2d_pol, 60.0) <= 24.0
            rm = np.abs(RADIUS - r_c) <= 22.0
            true_cme[t, pm[:, None] & rm[None, :]] = True
        events_truth.append(dict(id=1, cpa=60.0, v_true=350.0, onset=0))
        kind = "moving_adversarial"
    elif name == "adv_08_short_cadence_narrow_cme":
        # dt = 900s, v = 600 km/s, narrow sigma_r = 2.0 px
        vp = float(kms_to_px_per_sec(600.0, RSUN))
        for ti, tval in enumerate(t_all):
            r_c = 32.0 + vp * (tval - times[0])
            imgs[ti] += blob2d(60.0, 7.0, r_c, 2.0, 3.5)
        for t in range(n_t):
            r_c = 32.0 + vp * (times[t] - times[0])
            pm = _adiff(pa2d_pol, 60.0) <= 15.0
            rm = np.abs(RADIUS - r_c) <= 8.0
            true_cme[t, pm[:, None] & rm[None, :]] = True
        events_truth.append(dict(id=1, cpa=60.0, v_true=600.0, onset=0))
        kind = "moving_adversarial"
    else:
        raise ValueError(name)

    rd_seq = np.diff(imgs, axis=0)
    pna, v_pol, rd_pol = _preprocess_2d_all_polarities(rd_seq, val_2d)
    return dict(
        name=name, kind=kind, times=times, polar=pna, polar_valid=v_pol, rd_polar=rd_pol,
        accepted=accepted, first_mask=first_flag, chain_ok=chain_ok, prev_idx=prev_idx,
        true_cme=true_cme, stationary=stat_mask, artifact=art_mask, events=events_truth,
    )


ADVERSARIAL_LIST = [
    "adv_01_two_fixed_peaks_opp_pol",
    "adv_02_sep_stat_bright_dim",
    "adv_03_alt_stat_two_radii",
    "adv_04_simul_pos_neg_match_outward",
    "adv_05_strong_inner_stat_weak_outer",
    "adv_06_accidental_pos_neg_artifacts",
    "adv_07_long_cadence_broad_cme",
    "adv_08_short_cadence_narrow_cme",
]


def run_stage1_audits(root: Path) -> None:
    t0 = perf_counter()
    d12 = _load_real_day_with_chain("20101212")
    inp = d12["inp"]
    rad, ts, pairs = inp["radius_px"], inp["ts"], inp["pair"]
    rsun = float(inp["rsun"])
    p_pos, p_neg, p_val = d12["p_pos"], d12["p_neg"], d12["p_val"]
    c_fld, c_val = d12["c_fld"], d12["c_val"]
    chain_ok, prev_idx = d12["chain_ok"], d12["prev_idx"]

    # 1. Sample-wise physical alignment audit (Pair 038 PA 51 R=47.125, PA 115 R=55, Pair 033 broken RD, plus phys_14 & phys_15)
    align_rows = []
    i38 = int(np.flatnonzero(pairs == 38)[0])
    i33 = int(np.flatnonzero(pairs == 33)[0])
    r47 = int(np.argmin(np.abs(rad - 47.125)))
    r55 = int(np.argmin(np.abs(rad - 55.0)))
    cases_align = [
        ("20101212_pair038_pa51_v300", d12, i38, 51, r47, 300.0),
        ("20101212_pair038_pa51_v320", d12, i38, 51, r47, 320.0),
        ("20101212_pair038_pa51_v340", d12, i38, 51, r47, 340.0),
        ("20101212_pair038_pa51_v360", d12, i38, 51, r47, 360.0),
        ("20101212_pair038_pa115_v500", d12, i38, 115, r55, 500.0),
        ("20101212_pair033_broken_pa51_v300", d12, i33, 51, int(np.argmin(np.abs(rad - 30.0))), 300.0),
    ]
    for case_nm, ctx, t_i, pa_i, r_i, v_kms in cases_align:
        ci_ts = ctx["inp"]["ts"]
        win, _ = get_trailing_window_indices(ci_ts, t_i, 6.0)
        tr = sample_hypothesis_trace(
            ctx["p_pos"], ctx["p_neg"], ctx["p_val"], ctx["c_fld"], ctx["c_val"],
            ctx["inp"]["radius_px"], ci_ts, ctx["chain_ok"], ctx["prev_idx"],
            t_i, win, pa_i, r_i, v_kms, float(ctx["inp"]["rsun"]),
        )
        for km, fi in enumerate(win):
            align_rows.append(
                dict(
                    case=case_nm, frame=int(fi), pair=int(ctx["inp"]["pair"][fi]),
                    dt_from_t_sec=float(tr["dt_from_t"][km]),
                    dt_step_sec=float(tr["dt_step_win"][km]) if np.isfinite(tr["dt_step_win"][km]) else np.nan,
                    w_i=float(tr["w_t"][km]),
                    r_p_px=float(tr["r_p_samples"][km]),
                    r_n_px=float(tr["r_n_samples"][km]) if np.isfinite(tr["r_n_samples"][km]) else np.nan,
                    ok_p=bool(tr["ok_p"][km]),
                    chain_ok=bool(tr["chain_win"][km]),
                    ok_n_strict=bool(tr["families"]["PN"]["mask_strict"][km]),
                    ok_c_strict=bool(tr["families"]["PC"]["mask_strict"][km]),
                    p_i=float(tr["p_samples"][km]) if np.isfinite(tr["p_samples"][km]) else np.nan,
                    n_i=float(tr["families"]["PN"]["aux_samples"][km]) if np.isfinite(tr["families"]["PN"]["aux_samples"][km]) else np.nan,
                    c_i=float(tr["families"]["PC"]["aux_samples"][km]) if np.isfinite(tr["families"]["PC"]["aux_samples"][km]) else np.nan,
                )
            )
    pd.DataFrame(align_rows).to_csv(root / "joint_sample_alignment_audit.csv", index=False)

    # 2. Pair 038 motivating hypothesis (PA=51, R=47.125) full 100-velocity audit + inner bright culvert inspection
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)
    shared_g = {}
    pi38 = int(prev_idx[i38])
    g_res = compute_d40g_at_t(p_pos, p_neg, inp["polar"][2], p_val, c_fld, c_val, rad, ts, i38, win38, VELOCITY, rsun, False, keep_volumes=True)
    j_res = compute_joint_diagnostics_at_t(g_res, rad, VELOCITY, rsun, float(ts[i38] - ts[pi38]), bool(chain_ok[i38]))

    p38_rows = []
    static_audit_rows = []
    fusion_rows = []
    # Also inspect exact frame/radius winning B_P in G0 at v=300 km/s
    for vi, v_kms in enumerate(VELOCITY):
        tr = sample_hypothesis_trace(p_pos, p_neg, p_val, c_fld, c_val, rad, ts, chain_ok, prev_idx, i38, win38, 51, r47, float(v_kms), rsun)
        for fam in ("PN", "PC"):
            fdict = tr["families"][fam]
            for op in ("mean", "min", "geo"):
                od = fdict["operators"][op]
                for s_name, b_val, rho_val in (
                    ("S1", od["b_s1"], od["rho_s1"]),
                    ("S2", od["b_s2"], od["rho_s2"]),
                    ("S3_exact", od["b_s3"], od["rho_s3_p"]),
                ):
                    signed_s = od["o_j_strict"] - b_val if (np.isfinite(od["o_j_strict"]) and np.isfinite(b_val)) else np.nan
                    p38_rows.append(
                        dict(
                            pair=38, pa=51.0, radius_px=float(rad[r47]), v_kms=float(v_kms),
                            family=fam, op=op, static_null=s_name, support="strict",
                            n_valid=od["n_valid_strict"], n_eff=od["n_eff_strict"],
                            u_j=od["u_j_strict"], o_j=od["o_j_strict"], b_j=b_val,
                            signed=signed_s, rho_opt_p=rho_val,
                            rho_opt_n=od["rho_s3_n"] if s_name == "S3_exact" else (rho_val - float(tr["delta_cur_px"]) if s_name == "S2" else rho_val),
                            o_p=od["o_p_strict"], b_p=od["b_p_strict"], o_aux=od["o_aux_strict"], b_aux=od["b_aux_strict"],
                            d40g_g0_signed=float(g_res["G0"]["score_volume"][51, r47, vi]),
                            d40g_g1_lag_signed=float(j_res["lag_volumes"]["sn_lag"][51, r47, vi]),
                            d40g_g6_lag_signed=float(j_res["lag_volumes"]["sc_lag"][51, r47, vi]),
                            d40g_j1_mean=float(np.maximum(g_res["G0"]["score_volume"][51, r47, vi], 0.0) + np.maximum(j_res["lag_volumes"]["sn_lag"][51, r47, vi], 0.0)) * 0.5,
                        )
                    )
                if op == "mean" and np.isfinite(od["b_s3"]):
                    static_audit_rows.append(
                        dict(
                            scope="pair038_pa51_r47", v_kms=float(v_kms), family=fam, op=op,
                            b_s1=od["b_s1"], b_s2=od["b_s2"], b_s3_exact=od["b_s3"],
                            b_s3_sep=od["b_s3_separable_mean"],
                            s3_sep_abs_diff=abs(od["b_s3"] - od["b_s3_separable_mean"]),
                            b_s3_full_fov=od["b_s3_full_fov"],
                        )
                    )
                elif op in ("min", "geo") and np.isfinite(od["b_s3"]):
                    static_audit_rows.append(
                        dict(
                            scope="pair038_pa51_r47", v_kms=float(v_kms), family=fam, op=op,
                            b_s1=od["b_s1"], b_s2=od["b_s2"], b_s3_exact=od["b_s3"],
                            b_s3_sep=np.nan, s3_sep_abs_diff=np.nan,
                            b_s3_full_fov=od["b_s3_full_fov"],
                        )
                    )
                # Fusion order comparison on strict common support at key velocities
                if int(round(v_kms)) in (300, 320, 340, 360) and fam == "PN":
                    fusion_rows.append(
                        dict(
                            case="pair038_pa51_r47", v_kms=float(v_kms), op=op,
                            o_samplewise_prestatic=od["o_j_strict"],
                            o_accumulated_prestatic=od["o_j_endpoint"],
                            accum_minus_samplewise=od["o_j_endpoint"] - od["o_j_strict"] if np.isfinite(od["o_j_endpoint"]) else np.nan,
                            s2_signed_samplewise=od["o_j_strict"] - od["b_s2"] if np.isfinite(od["b_s2"]) else np.nan,
                            s2_signed_accum=od["o_j_endpoint"] - od["b_s2"] if np.isfinite(od["b_s2"]) else np.nan,
                            d40g_post_static=float(combine_values(np.maximum(g_res["G0"]["score_volume"][51, r47, vi], 0.0), np.maximum(j_res["lag_volumes"]["sn_lag"][51, r47, vi], 0.0), op)),
                        )
                    )

    pd.DataFrame(p38_rows).to_csv(root / "pair038_joint_hypothesis_audit.csv", index=False)
    pd.DataFrame(static_audit_rows).to_csv(root / "joint_static_null_audit.csv", index=False)

    # Save exact Pair 038 Viz A-C arrays (compute full-day frame i38 maps for H1..H3 candidates and sample trajectories)
    fig_dir = root / "20101212" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    win38_p = np.flatnonzero(np.isin(pairs, np.arange(33, 46)))
    p38_df = pd.DataFrame(p38_rows)
    np.savez_compressed(
        fig_dir / "pair038_joint_viz_arrays.npz",
        rad=rad, velocity=VELOCITY, win38_pairs=pairs[win38_p], win38_ts=ts[win38_p],
        pa51_pos=p_pos[win38_p, :, 51], pa51_neg=p_neg[win38_p, :, 51], pa51_corr=np.where(c_val[win38_p, :, 51], c_fld[win38_p, :, 51], np.nan),
        dt_from_38=ts[win38_p] - ts[i38], dt_step_win=np.array([ts[k] - ts[prev_idx[k]] if (chain_ok[k] and prev_idx[k] >= 0) else np.nan for k in win38_p]),
        rsun=np.array([rsun]),
    )

    # 3. Singleton |A|==1 reproduction & variable cadence audit
    sing_rows = []
    # Construct isolated single observation with P peak at r=50 (amp=5.0) and N peak at r=50 - delta (v=380, dt=1800)
    rng_s, ts_s, _, r2d_s, pa2d_s, val2d_s = _base_grid(n_t=3, dt=1800.0)
    rd_s = np.zeros((2, IMG_SIZE, IMG_SIZE), dtype=np.float32)
    # Build two separate frames: only frame 1 valid with isolated P at r=54 and N at r=54-delta
    v_test = 380.0
    delta_s = float(kms_to_px_per_sec(v_test, RSUN) * 1800.0)
    z_pol_p = np.zeros((2, len(RADIUS), 360), dtype=np.float32)
    z_pol_n = np.zeros((2, len(RADIUS), 360), dtype=np.float32)
    vp_s = np.ones((2, len(RADIUS), 360), dtype=bool)
    vp_s[0] = False  # isolate strictly 1 valid observation in P/N -> |A| == 1 at frame 1!
    r_p0 = 54.0
    r_n0 = r_p0 - delta_s
    z_pol_p[1, :, 60] = 6.0 * np.exp(-0.5 * ((RADIUS - r_p0) / 1.5) ** 2)
    z_pol_n[1, :, 60] = 6.0 * np.exp(-0.5 * ((RADIUS - r_n0) / 1.5) ** 2)
    ch_s = np.array([False, True])
    pr_s = np.array([-1, 0], dtype=np.int32)
    c_s, cv_s, _, _, _ = compute_correspondence_sequence(z_pol_p, z_pol_n, vp_s, ch_s)
    # Note at frame 1, C_1 uses frame 0 which has vp_s[0]=False, so set ch_s=[False, True] with vp_s[0]=False tests singleton N!
    r_idx_p0 = int(np.argmin(np.abs(RADIUS - r_p0)))
    tr_s = sample_hypothesis_trace(z_pol_p, z_pol_n, vp_s, c_s, cv_s, RADIUS, ts_s[1:], ch_s, pr_s, 1, np.array([0, 1]), 60, r_idx_p0, v_test, RSUN)
    for op in ("mean", "min", "geo"):
        od = tr_s["families"]["PN"]["operators"][op]
        for s_name, bv in (("S1", od["b_s1"]), ("S2", od["b_s2"]), ("S3_exact", od["b_s3"])):
            ret_val = max(0.0, float(od["o_j_strict"] - bv))
            sing_rows.append(
                dict(
                    case="isolated_singleton_1frame_pn", op=op, static_null=s_name,
                    n_valid=od["n_valid_strict"], o_j=od["o_j_strict"], b_j=bv,
                    signed=float(od["o_j_strict"] - bv), ret_after_clip=ret_val,
                    reproduced_exact=bool(ret_val <= 1e-12),
                )
            )
    pd.DataFrame(sing_rows).to_csv(root / "singleton_joint_audit.csv", index=False)

    # 4. Matched support vs fallback audit on real 20101212 Pair 038 (PA 0..180, frame i38) + all 3 days support counts
    ms_rows = []
    for day_lbl, dd in (("20101212", d12),):
        pass
    for fam in ("PN", "PC"):
        for op in ("mean", "min", "geo"):
            for fb_flag in (False, True):
                sc_c = {} if False else None
                res_m = compute_d40h_mode_at_t(
                    p_pos, p_neg, p_val, c_fld, c_val, rad, ts, chain_ok, prev_idx,
                    i38, win38, VELOCITY, rsun, False, fam, op, "S2", fallback=fb_flag,
                )
                ev_m = np.where(res_m["valid"], np.nan_to_num(res_m["evidence"], nan=0.0), 0.0)
                rois = build_rois(inp["pa"], rad)
                ms_rows.append(
                    dict(
                        date="20101212", pair=38, family=fam, op=op, static_null="S2",
                        support_mode="fallback" if fb_flag else "strict",
                        valid_cells=int(res_m["valid"].sum()),
                        pos_cells=int((res_m["valid"] & (ev_m > RESIDUAL_EPS)).sum()),
                        total_ret=float(ev_m.sum()),
                        focused_box_ret=float(ev_m[rois["focused_box"]].sum()),
                        main_cme_ret=float(ev_m[rois["main_cme"]].sum()),
                        mean_fallback_frac=float(res_m["fallback_frac"][res_m["valid"]].mean()) if res_m["valid"].any() else 0.0,
                    )
                )
    pd.DataFrame(ms_rows).to_csv(root / "matched_support_audit.csv", index=False)

    # 5. Adversarial stationary & moving controls (8 targeted D40-H + key D40-G controls) across S1, S2, S3_sep & H0
    ctrl_names = ADVERSARIAL_LIST + [
        "phys_01_narrow_translating", "phys_06_seq_ab_same_pa", "phys_08_stat_persistent",
        "phys_11_stat_oscillating", "phys_12_art_1frame_bright", "phys_16_inward_moving", "phys_17_shared_noise_only",
    ]
    adv_rows = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for res_c in ex.map(_run_one_stage1_control, ctrl_names):
            adv_rows.extend(res_c["rows"])
            fusion_rows.extend(res_c["fusion"])
            print(f"[stage1 control] {res_c['name']} complete", flush=True)

    pd.DataFrame(fusion_rows).to_csv(root / "fusion_order_comparison.csv", index=False)
    pd.DataFrame(adv_rows).to_csv(root / "stationary_control_audit.csv", index=False)
    print(f"[stage1] DONE in {perf_counter() - t0:.1f}s", flush=True)


def _run_one_stage1_control(sc_name: str) -> dict:
    sc = build_d40h_adversarial_scenario(sc_name) if sc_name.startswith("adv_") else build_d40g_physical_scenario(sc_name)
    sp_pos, sp_neg, sp_val = sc["polar"][0], sc["polar"][1], sc["polar_valid"]
    s_ts, s_ch = sc["times"], sc["chain_ok"]
    s_pr = sc.get("prev_idx", np.arange(len(s_ts), dtype=np.int32) - 1)
    sc_fld, sc_val, _, _, _ = compute_correspondence_sequence(sp_pos, sp_neg, sp_val, s_ch)
    n_t = len(s_ts)

    cfgs = [("H0", None, None, None)]
    for fam in ("PN", "PC"):
        for op in ("mean", "min", "geo"):
            for sn in ("S1", "S2"):
                cfgs.append((f"{fam}_{op}_{sn}", fam, op, sn))
        cfgs.append((f"{fam}_mean_S3sep", fam, "mean", "S3_sep"))

    ev_acc = {c[0]: np.zeros((n_t, 360, len(RADIUS)), dtype=np.float32) for c in cfgs}
    for ti in range(n_t):
        win_t, _ = get_trailing_window_indices(s_ts, ti, 6.0)
        g_t = compute_d40g_at_t(sp_pos, sp_neg, sc["polar"][2], sp_val, sc_fld, sc_val, RADIUS, s_ts, ti, win_t, VELOCITY, RSUN, bool(sc["first_mask"][ti]))
        ev_acc["H0"][ti] = np.where(g_t["G0"]["valid"], np.nan_to_num(g_t["G0"]["evidence"], nan=0.0), 0.0)
        sc_cache = {}
        for cname, fam, op, sn in cfgs[1:]:
            hm = compute_d40h_mode_at_t(
                sp_pos, sp_neg, sp_val, sc_fld, sc_val, RADIUS, s_ts, s_ch, s_pr,
                ti, win_t, VELOCITY, RSUN, bool(sc["first_mask"][ti]), fam, op, sn,
                fallback=False, _shared_cache=sc_cache,
            )
            ev_acc[cname][ti] = np.where(hm["valid"], np.nan_to_num(hm["evidence"], nan=0.0), 0.0)

    tc_m, st_m, ar_m = sc["true_cme"], sc["stationary"], sc["artifact"]
    rows = []
    for cname, _, _, _ in cfgs:
        ev_c = ev_acc[cname]
        rows.append(
            dict(
                name=sc_name, kind=sc["kind"], mode=cname,
                total_ret=float(ev_c.sum()),
                true_cme_ret=float(ev_c[tc_m].sum()),
                stationary_leakage=float(ev_c[st_m].sum()),
                artifact_leakage=float(ev_c[ar_m].sum()),
                outside_truth=float(ev_c[~tc_m & ~st_m & ~ar_m].sum()),
            )
        )
    frows = []
    if sc_name == "adv_06_accidental_pos_neg_artifacts":
        win_a6, _ = get_trailing_window_indices(s_ts, 8, 6.0)
        r70 = int(np.argmin(np.abs(RADIUS - 70.0)))
        tr6 = sample_hypothesis_trace(sp_pos, sp_neg, sp_val, sc_fld, sc_val, RADIUS, s_ts, s_ch, s_pr, 8, win_a6, 60, r70, 560.0, RSUN)
        for op in ("mean", "min", "geo"):
            od6 = tr6["families"]["PN"]["operators"][op]
            frows.append(
                dict(
                    case="adv_06_t8_pa60_r70_v560", v_kms=560.0, op=op,
                    o_samplewise_prestatic=od6["o_j_strict"],
                    o_accumulated_prestatic=od6["o_j_endpoint"],
                    accum_minus_samplewise=od6["o_j_endpoint"] - od6["o_j_strict"],
                    s2_signed_samplewise=od6["o_j_strict"] - od6["b_s2"],
                    s2_signed_accum=od6["o_j_endpoint"] - od6["b_s2"],
                    d40g_post_static=np.nan,
                )
            )
    return dict(name=sc_name, rows=rows, fusion=frows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    root = OUT / a.run_id
    root.mkdir(parents=True, exist_ok=True)
    run_stage1_audits(root)


if __name__ == "__main__":
    main()
