"""Stage 1 audits for RET-D40-I: Pair 038 full breakdown, matched-support attribution, mathematical bounds, and Viz A-E arrays."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d40b_audit import build_rois
from experiments.ret_tracking.d40b_pipeline import RESULTS_DIR, load_inputs
from experiments.ret_tracking.d40b_synthetic import RADIUS, RSUN
from experiments.ret_tracking.d40g_polarity import compute_correspondence_sequence
from experiments.ret_tracking.d40h_joint import RESIDUAL_EPS, combine_values, sample_hypothesis_trace
from experiments.ret_tracking.d40h_pipeline import _build_chain
from experiments.ret_tracking.d40i_roles import (
    ALL_VERIFIERS,
    VERIFIER_SPECS,
    compute_base_positive_and_verifiers_at_t,
    derive_role_separated_modes,
)
from experiments.ret_tracking.run_d22_online_ret import VELOCITY

OUT = RESULTS_DIR / "ret_d40i_role_separated_motion_verification"


def _load_real_day_chain(day: str) -> dict:
    inp = load_inputs(day)
    pairs = inp["pair"]
    chain_ok, prev_idx = _build_chain(day, len(pairs), pairs)
    p_pos, p_neg, p_abs, p_val = inp["polar"][0], inp["polar"][1], inp["polar"][2], inp["polar_valid"]
    c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)
    return dict(inp=inp, chain_ok=chain_ok, prev_idx=prev_idx, p_pos=p_pos, p_neg=p_neg, p_abs=p_abs, p_val=p_val, c_fld=c_fld, c_val=c_val)


def run_stage1(root: Path) -> None:
    t0 = perf_counter()
    root.mkdir(parents=True, exist_ok=True)
    d12 = _load_real_day_chain("20101212")
    inp = d12["inp"]
    pa, rad, ts, pairs = inp["pa"], inp["radius_px"], inp["ts"], inp["pair"]
    rsun = float(inp["rsun"])
    first = inp["first"]
    rois = build_rois(pa, rad)
    ctrl12 = rois["west_streamer_control"] | rois["south_quiet_control"] | rois["northwest_control"]

    i38 = int(np.flatnonzero(pairs == 38)[0])
    i33 = int(np.flatnonzero(pairs == 33)[0])
    r47 = int(np.argmin(np.abs(rad - 47.125)))
    win38, _ = get_trailing_window_indices(ts, i38, 6.0)
    win33, _ = get_trailing_window_indices(ts, i33, 6.0)

    # 1. Pair 038 (PA=51, R=47.125) 100-velocity role separation + matched-support + historical sample audit
    p38_rows = []
    # Also compute exact full positive & matched positive samples at PA=51, R=47.125 across all 100 velocities
    bun38 = compute_base_positive_and_verifiers_at_t(
        d12["p_pos"], d12["p_neg"], d12["p_abs"], d12["p_val"], d12["c_fld"], d12["c_val"],
        rad, ts, d12["chain_ok"], d12["prev_idx"], i38, win38, VELOCITY, rsun, False,
    )
    g0 = bun38["g0"]
    o_p_38 = g0["outward_volume"][51, r47].astype(np.float64)
    b_p_38 = g0["static_volume"][51, r47].astype(np.float64)
    s_p_38 = g0["score_volume"][51, r47].astype(np.float64)
    ok_p_38 = g0["ok_volume"][51, r47]
    nv_p_38 = g0["n_valid_volume"][51, r47]
    v_i0_51 = float(g0["velocity"][51, r47])

    # Precompute sample-wise current & historical contributions at 300-360 km/s
    hist_contrib = {}
    for vk in (300.0, 320.0, 340.0, 360.0):
        tr = sample_hypothesis_trace(
            d12["p_pos"], d12["p_neg"], d12["p_val"], d12["c_fld"], d12["c_val"],
            rad, ts, d12["chain_ok"], d12["prev_idx"], i38, win38, 51, r47, vk, rsun,
        )
        okp = tr["ok_p"]
        wp = tr["w_t"] * np.where(okp, tr["p_samples"], 0.0)
        tot_wp = float(np.sum(wp))
        cur_p = float(tr["p_samples"][-1])
        cur_n = float(tr["families"]["PN"]["aux_samples"][-1]) if tr["families"]["PN"]["ok_aux_raw"][-1] else np.nan
        cur_frac_p = float(wp[-1] / max(tot_wp, 1e-12))
        il_pn_mean = tr["families"]["PN"]["operators"]["mean"]
        hist_contrib[int(vk)] = dict(
            cur_p=cur_p, cur_n=cur_n, cur_p_frac=cur_frac_p,
            pn_mean_s2_oj=il_pn_mean["o_j_strict"], pn_mean_s2_bj=il_pn_mean["b_s2"],
            pn_mean_s2_sj=il_pn_mean["o_j_strict"] - il_pn_mean["b_s2"],
            pn_mean_s2_qj=max(0.0, il_pn_mean["o_j_strict"] - il_pn_mean["b_s2"]) / max(il_pn_mean["o_j_strict"], 1e-12),
        )

    viz_bundle = dict(rad=rad, pa=pa, velocity=VELOCITY)
    # Save I0 + 3 verifiers full Pair 038 maps + diagnostics
    ms_attr_rows = []
    role_rows = []

    for frame_lbl, ti, win_ti, is_f_flag, bun_t in (
        ("pair038_pa51_r47_ordinary", i38, win38, False, bun38),
        ("pair033_is_first_segment_start", i33, win33, bool(first[i33]), None),
    ):
        if bun_t is None:
            bun_t = compute_base_positive_and_verifiers_at_t(
                d12["p_pos"], d12["p_neg"], d12["p_abs"], d12["p_val"], d12["c_fld"], d12["c_val"],
                rad, ts, d12["chain_ok"], d12["prev_idx"], ti, win_ti, VELOCITY, rsun, is_f_flag,
            )
        pvc = d12["p_val"][ti]
        g_t = bun_t["g0"]
        sup_t = g_t["valid"]
        op_max_t = np.where(sup_t, np.nanmax(np.where(g_t["ok_volume"], g_t["outward_volume"], -np.inf), axis=2), np.nan)

        for vname in ALL_VERIFIERS:
            fam, op, sn = VERIFIER_SPECS[vname]
            out_v = derive_role_separated_modes(bun_t, pvc, VELOCITY, vname, keep_diagnostics=True)
            dg = out_v["diag"]
            i0_ev = np.where(sup_t, out_v["I0"]["evidence"], 0.0)

            for rname in ("I0", "I1", "I2", "I3", "I4"):
                ev_r = np.where(sup_t, out_v[rname]["evidence"], 0.0)
                role_rows.append(
                    dict(
                        scope=frame_lbl, verifier=vname, mode=rname, is_first=is_f_flag,
                        valid_cells=int(sup_t.sum()), pos_cells=int((ev_r > RESIDUAL_EPS).sum()),
                        total_ret=float(ev_r.sum()),
                        focused_box_ret=float(ev_r[rois["focused_box"]].sum()),
                        upper_left_ret=float(ev_r[rois["upper_left"]].sum()),
                        main_cme_ret=float(ev_r[rois["main_cme"]].sum()),
                        stationary_ctrl_ret=float(ev_r[ctrl12].sum()),
                        i4_ge_i0_always=bool(np.all(np.where(sup_t, out_v["I4"]["evidence"] >= out_v["I0"]["evidence"] - 1e-6, True))),
                        e_le_op_always=bool(np.all(np.where(sup_t, ev_r <= op_max_t + 1e-5, True))),
                        identity_max_diff=dg["max_identity_diff"],
                        q_j_min=float(np.nanmin(dg["q_j_at_i4"])) if np.any(np.isfinite(dg["q_j_at_i4"])) else 0.0,
                        q_j_max=float(np.nanmax(dg["q_j_at_i4"])) if np.any(np.isfinite(dg["q_j_at_i4"])) else 0.0,
                        joint_avail_cells=int(dg["joint_avail"].sum()),
                    )
                )

            # Matched-support attribution across ROIs on Pair 038 & Pair 033
            i3m = np.where(sup_t, dg["I3_matched"]["evidence"], 0.0)
            i4m = np.where(sup_t, dg["I4_matched"]["evidence"], 0.0)
            pm = np.where(sup_t, dg["P_matched"]["evidence"], 0.0)
            i3f = np.where(sup_t, out_v["I3"]["evidence"], 0.0)
            i4f = np.where(sup_t, out_v["I4"]["evidence"], 0.0)
            j_ev = np.where(bun_t["verifiers"][vname]["valid"], np.nan_to_num(bun_t["verifiers"][vname]["evidence"], nan=0.0), 0.0)
            for roi_n, roi_m in (
                ("full_frame", sup_t),
                ("focused_box", rois["focused_box"]),
                ("upper_left", rois["upper_left"]),
                ("main_cme", rois["main_cme"]),
                ("stationary_ctrl", ctrl12),
            ):
                ms_attr_rows.append(
                    dict(
                        scope=frame_lbl, verifier=vname, roi=roi_n,
                        i0_full_pos_ret=float(i0_ev[roi_m].sum()),
                        p_matched_support_ret=float(pm[roi_m].sum()),
                        support_change_effect_ret=float(pm[roi_m].sum() - i0_ev[roi_m].sum()),
                        d40h_joint_ret=float(j_ev[roi_m].sum()),
                        i3_full_op_ret=float(i3f[roi_m].sum()),
                        i3_matched_op_ret=float(i3m[roi_m].sum()),
                        i4_full_op_ret=float(i4f[roi_m].sum()),
                        i4_matched_op_ret=float(i4m[roi_m].sum()),
                        full_vs_matched_op_diff=float(i4f[roi_m].sum() - i4m[roi_m].sum()),
                    )
                )

            if frame_lbl == "pair038_pa51_r47_ordinary":
                # Populate 100-velocity table at PA=51, R=47.125
                hm = bun_t["verifiers"][vname]
                mp = bun_t["matched_pos"][fam]
                o_j_v = hm["outward_volume"][51, r47].astype(np.float64)
                b_j_v = hm["static_volume"][51, r47].astype(np.float64)
                s_j_v = hm["score_volume"][51, r47].astype(np.float64)
                ok_j_v = hm["ok_volume"][51, r47]
                nv_j_v = mp["n_valid_matched"][51, r47]
                op_m_v = mp["outward_matched"][51, r47].astype(np.float64)
                bp_m_v = mp["static_matched"][51, r47].astype(np.float64)
                sp_m_v = op_m_v - bp_m_v
                for vi, v_kms in enumerate(VELOCITY):
                    okp_i = bool(ok_p_38[vi])
                    okj_i = bool(ok_j_v[vi])
                    op_i = float(o_p_38[vi]) if okp_i else np.nan
                    bp_i = float(b_p_38[vi]) if okp_i else np.nan
                    sp_i = float(s_p_38[vi]) if okp_i else np.nan
                    qp_i = (max(0.0, sp_i) / op_i) if (okp_i and op_i > 0.0) else 0.0
                    oj_i = float(o_j_v[vi]) if okj_i else np.nan
                    bj_i = float(b_j_v[vi]) if okj_i else np.nan
                    sj_i = float(s_j_v[vi]) if okj_i else np.nan
                    qj_i = (max(0.0, sj_i) / oj_i) if (okj_i and oj_i > 0.0) else 0.0
                    opm_i = float(op_m_v[vi]) if okj_i else np.nan
                    bpm_i = float(bp_m_v[vi]) if okj_i else np.nan
                    spm_i = float(sp_m_v[vi]) if okj_i else np.nan
                    qpm_i = (max(0.0, spm_i) / opm_i) if (okj_i and opm_i > 0.0) else 0.0

                    ep_i = max(0.0, sp_i) if okp_i else 0.0
                    ej_i = max(0.0, sj_i) if okj_i else 0.0
                    ei2_i = max(ep_i, ej_i)
                    ei3_i = (op_i * qj_i) if (okp_i and okj_i) else 0.0
                    ei4_i = max(ep_i, ei3_i) if okp_i else 0.0
                    ei3m_i = (opm_i * qj_i) if okj_i else 0.0
                    ei4m_i = max(ep_i, ei3m_i) if okp_i else 0.0

                    hc = hist_contrib.get(int(round(v_kms)), {})
                    p38_rows.append(
                        dict(
                            pair=38, pa=51.0, radius_px=47.125, verifier=vname, v_kms=float(v_kms),
                            n_valid_p=int(nv_p_38[vi]), n_valid_j=int(nv_j_v[vi]), ok_p=okp_i, ok_j=okj_i,
                            o_p=op_i, b_p=bp_i, s_p=sp_i, q_p=qp_i,
                            o_p_matched=opm_i, b_p_matched=bpm_i, s_p_matched=spm_i, q_p_matched=qpm_i,
                            o_j=oj_i, b_j=bj_i, s_j=sj_i, q_j=qj_i,
                            e_i0=ep_i, e_i1_frozen_at_vj=(ep_i if (okj_i and sj_i > 0.0) else 0.0),
                            e_i2=ei2_i, e_i3=ei3_i, e_i4=ei4_i,
                            e_i3_matched=ei3m_i, e_i4_matched=ei4m_i,
                            v_i0_winner=v_i0_51, v_j_winner=float(dg["v_j_max"][51, r47]),
                            v_i4_winner=float(out_v["I4"]["velocity"][51, r47]),
                            cur_p_38=hc.get("cur_p", np.nan), cur_n_38=hc.get("cur_n", np.nan),
                            cur_p_hist_frac=hc.get("cur_p_frac", np.nan),
                            ref_pn_mean_s2_oj=hc.get("pn_mean_s2_oj", np.nan),
                            ref_pn_mean_s2_bj=hc.get("pn_mean_s2_bj", np.nan),
                            ref_pn_mean_s2_sj=hc.get("pn_mean_s2_sj", np.nan),
                            ref_pn_mean_s2_qj=hc.get("pn_mean_s2_qj", np.nan),
                        )
                    )

                # Store Viz A-E arrays for primary verifiers on Pair 038
                tag = vname.lower()
                if vname == ALL_VERIFIERS[0]:
                    j0 = out_v["I0"]["vel_idx"]
                    viz_bundle["i0_ev"] = out_v["I0"]["evidence"]
                    viz_bundle["i0_vel"] = out_v["I0"]["velocity"]
                    viz_bundle["i0_o_p"] = np.where(sup_t, np.take_along_axis(g_t["outward_volume"], j0[..., None], axis=2)[..., 0], np.nan).astype(np.float32)
                    viz_bundle["i0_b_p"] = np.where(sup_t, np.take_along_axis(g_t["static_volume"], j0[..., None], axis=2)[..., 0], np.nan).astype(np.float32)
                    viz_bundle["i0_s_p"] = out_v["I0"]["signed"]
                viz_bundle[f"{tag}__o_j"] = dg["o_j_at_i4"]
                viz_bundle[f"{tag}__b_j"] = dg["b_j_at_i4"]
                viz_bundle[f"{tag}__s_j"] = dg["s_j_at_i4"]
                viz_bundle[f"{tag}__q_j"] = dg["q_j_at_i4"]
                viz_bundle[f"{tag}__q_j_at_i0"] = dg["q_j_at_i0"]
                viz_bundle[f"{tag}__quad"] = dg["quadrant"]
                viz_bundle[f"{tag}__v_j"] = dg["v_j_max"]
                for rname in ("I1", "I2", "I3", "I4"):
                    viz_bundle[f"{tag}__{rname.lower()}_ev"] = out_v[rname]["evidence"]
                    viz_bundle[f"{tag}__{rname.lower()}_vel"] = out_v[rname]["velocity"]
                viz_bundle[f"{tag}__d40h_ev"] = bun_t["verifiers"][vname]["evidence"]
                viz_bundle[f"{tag}__o_p_at_i4"] = dg["o_p_at_i4"]
                viz_bundle[f"{tag}__restored"] = dg["restored_delta"]

    pd.DataFrame(p38_rows).to_csv(root / "pair038_role_separation_audit.csv", index=False)
    pd.DataFrame(ms_attr_rows).to_csv(root / "matched_support_attribution.csv", index=False)
    pd.DataFrame(role_rows).to_csv(root / "role_separation_audit.csv", index=False)

    fig_dir = root / "20101212" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(fig_dir / "pair038_i0_to_i4_arrays.npz", **viz_bundle)
    print(f"[d40i stage1] DONE in {perf_counter() - t0:.1f}s (p38_rows={len(p38_rows)}, attr_rows={len(ms_attr_rows)}, role_rows={len(role_rows)})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    run_stage1(OUT / a.run_id)


if __name__ == "__main__":
    main()
