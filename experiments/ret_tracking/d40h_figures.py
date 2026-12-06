"""Visualizations A-D, synthetic mechanism grids, and cross-date target-day animations for RET-D40-H."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d29_gaussian as d29
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices, kms_to_px_per_sec
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d33_inputs import records
from experiments.ret_tracking.d39_accumulate import owned
from experiments.ret_tracking.d40_overlay import Overlay, age_factor, composite, labels, track_color
from experiments.ret_tracking.d40_review import export
from experiments.ret_tracking.d40b_pipeline import DAYS, RESULTS_DIR, load_inputs
from experiments.ret_tracking.d40b_synthetic import PA, RADIUS, RSUN
from experiments.ret_tracking.d40c_figures import (
    C,
    _cart_roi_masks,
    _contours,
    _draw_cart_rois,
    _draw_polar_boxes,
    _polar_to_cart,
    _quant,
    _title,
)
from experiments.ret_tracking.d40e_pipeline import OUT as D40E_OUT
from experiments.ret_tracking.d40g_pipeline import OUT as D40G_OUT_PARENT
from experiments.ret_tracking.d40g_polarity import compute_correspondence_sequence
from experiments.ret_tracking.d40g_synthetic import build_d40g_physical_scenario
from experiments.ret_tracking.d40h_joint import compute_d40h_mode_at_t
from experiments.ret_tracking.d40h_pipeline import OUT, _build_chain
from experiments.ret_tracking.d40h_stage1 import build_d40h_adversarial_scenario
from experiments.ret_tracking.d40h_synthetic import MODE_MAP
from experiments.ret_tracking.run_d22_online_ret import VELOCITY
from experiments.ret_tracking.run_d39 import Inputs as D39Inputs

D40G_OUT = D40G_OUT_PARENT / "v01"

FULL_ANIM_TOPICS = (
    "joint_polarity_inputs",
    "joint_static_competition",
    "joint_ret_comparison",
    "joint_velocity_comparison",
    "rd_tracking_overlay_comparison",
)

SYN_ANIM_CONTROLS = (
    "phys_01_narrow_translating",
    "phys_06_seq_ab_same_pa",
    "adv_01_two_fixed_peaks_opp_pol",
    "phys_17_shared_noise_only",
)


def _get_stage3_modes(root: Path) -> list[str]:
    cand = root / "candidate_selection.csv"
    if cand.is_file():
        df = pd.read_csv(cand)
        sel = df[df["selected_for_stage3"]]["mode"].tolist()
        return ["H0"] + [m for m in sel if m != "H0"][:3]
    return ["H0"] + [p.name for p in sorted((root / "20101212").iterdir()) if p.is_dir() and p.name != "H0" and (p / "evidence.npz").is_file()][:3]


def _load_day_context(root: Path, day: str, modes: tuple[str, ...]) -> dict:
    loc = root / day
    d39 = D39Inputs(day)
    inp = load_inputs(day)
    chain_ok, prev_idx = _build_chain(day, len(inp["pair"]), inp["pair"])
    p_pos, p_neg, p_val = inp["polar"][0], inp["polar"][1], inp["polar_valid"]
    c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)

    est = {}
    for m in modes:
        mdir = loc / m
        if not (mdir / "evidence.npz").is_file():
            continue
        with np.load(mdir / "evidence.npz") as f:
            ev_d = {k: f[k] for k in f.files}
        fits = records(mdir / "fits.jsonl.gz") if (mdir / "fits.jsonl.gz").is_file() else None
        decs = records(mdir / "decisions.jsonl.gz") if (mdir / "decisions.jsonl.gz").is_file() else None
        est[m] = dict(ev=ev_d, fits=fits, decs=decs, overlay=Overlay(decs, d39.utc) if decs is not None else None)

    for lbl, cdir in (
        ("D40G_J1_mean_fb", D40G_OUT / day / "J1_mean_fb"),
        ("D40E_E3", D40E_OUT / "v01" / day / "E3"),
    ):
        if (cdir / "evidence.npz").is_file() and (day == "20101212" or lbl.startswith("D40G_")):
            with np.load(cdir / "evidence.npz") as f:
                ev_d = {k: f[k] for k in f.files}
            fits = records(cdir / "fits.jsonl.gz") if (cdir / "fits.jsonl.gz").is_file() else None
            decs = records(cdir / "decisions.jsonl.gz") if (cdir / "decisions.jsonl.gz").is_file() else None
            est[lbl] = dict(ev=ev_d, fits=fits, decs=decs, overlay=Overlay(decs, d39.utc) if decs is not None else None)

    pre_scale = max(_quant(p_pos, 0.995), 2.5)
    ret_scale = max(_quant(est["H0"]["ev"]["evidence"], 0.995), 2.5)
    h0_pos = est["H0"]["ev"]["evidence"][est["H0"]["ev"]["evidence"] > 0]
    q_scale = float(np.quantile(h0_pos, 0.99)) if len(h0_pos) else 1.0
    return dict(
        d39=d39, inp=inp, chain_ok=chain_ok, prev_idx=prev_idx,
        c_fld=c_fld, c_val=c_val, est=est,
        scales=dict(pre_std=pre_scale, ret_score=ret_scale, q_scale=q_scale),
    )


def _q_at(ctx: dict, m: str, i: int):
    e = ctx["est"][m]
    ev_d = e["ev"]
    pub = ev_d["publication_valid"][i]
    ev = np.where(pub, np.nan_to_num(ev_d["evidence"][i], nan=0.0), 0.0)
    fit = e["fits"][i]
    pk = np.asarray(fit["parameters"], dtype=float).reshape(-1, 3)[np.asarray(fit["keep"], bool)]
    y_s = ev_d["pa_time_sum"][i] if "pa_time_sum" in ev_d else np.where(pub.any(axis=1), ev.sum(axis=1), 0.0)
    w, _, _ = partition(pk, float(fit["background"]), y_s, ctx["inp"]["pa"])
    return pk, w, w[:, :, None] * ev, np.asarray(e["decs"][i]["ids"], dtype=int), pub


def render_viz_abc(root: Path) -> None:
    """Visualizations A, B, C and Cross-Date Stage 3 Summary."""
    day = "20101212"
    fig_dir = root / day / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    modes = tuple(_get_stage3_modes(root))
    ctx = _load_day_context(root, day, modes)
    inp, d39, scales = ctx["inp"], ctx["d39"], ctx["scales"]
    pa, rad, pairs, ts = inp["pa"], inp["radius_px"], inp["pair"], inp["ts"]
    i38 = int(np.flatnonzero(pairs == 38)[0])
    cart_ul, cart_box = _cart_roi_masks(d39)

    # Visualization A: Sample-wise Joint Polarity Trajectory Alignment at PA=51 deg and PA=115 deg
    win_idx = np.flatnonzero(np.isin(pairs, np.arange(33, 46)))
    win_pairs = pairs[win_idx]
    dt_from_38 = (ts[win_idx] - ts[i38]).astype(float)
    rsun = float(inp["rsun"])
    prev_idx = ctx["prev_idx"]
    chain_ok = ctx["chain_ok"]
    dt_step = np.array([ts[k] - ts[prev_idx[k]] if (chain_ok[k] and prev_idx[k] >= 0) else np.nan for k in win_idx])
    y_p = np.arange(len(win_idx))

    r_51_p = 47.125 + kms_to_px_per_sec(300.0, rsun) * dt_from_38
    r_51_n = r_51_p - kms_to_px_per_sec(300.0, rsun) * dt_step
    r_115_p = 55.0 + kms_to_px_per_sec(500.0, rsun) * dt_from_38
    r_115_n = r_115_p - kms_to_px_per_sec(500.0, rsun) * dt_step

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.2), layout="constrained")
    for r_ix, (p_ang, rp, rn, tag) in enumerate([
        (51, r_51_p, r_51_n, "PA=51 deg (Upper-Left CME, v=300 km/s)"),
        (115, r_115_p, r_115_n, "PA=115 deg (Main CME, v=500 km/s)"),
    ]):
        pp = np.where(inp["polar_valid"][win_idx, :, p_ang], inp["polar"][0, win_idx, :, p_ang], np.nan)
        nn = np.where(inp["polar_valid"][win_idx, :, p_ang], inp["polar"][1, win_idx, :, p_ang], np.nan)
        cc = np.where(ctx["c_val"][win_idx, :, p_ang], ctx["c_fld"][win_idx, :, p_ang], np.nan)
        for c_ix, (arr, ttl, cm) in enumerate([
            (pp, f"{tag}\nP(t_i, r_i^P)", "magma"),
            (nn, "N(t_i, r_i^N)", "magma"),
            (cc, "C(t_i, r_i^N)", "viridis"),
        ]):
            im = axes[r_ix, c_ix].imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), -0.5, len(win_idx) - 0.5), aspect="auto", cmap=cm, vmin=0.0, vmax=scales["pre_std"])
            axes[r_ix, c_ix].plot(rp, y_p, "o-", color="lime", lw=1.4, ms=3.5, label="r_i^P(t_i)")
            axes[r_ix, c_ix].plot(rn, y_p, "s--", color="cyan", lw=1.2, ms=3.2, label="r_i^N(t_i)")
            axes[r_ix, c_ix].set(title=ttl, xlim=(22, 118), yticks=y_p[::2], yticklabels=[f"P{int(p):03d}" for p in win_pairs[::2]], xlabel="Radius (px)")
            if r_ix == 0 and c_ix == 0:
                axes[r_ix, c_ix].legend(fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.78, label="Preprocessed std units")
    fig.suptitle("RET-D40-H Viz A | Sample-Wise Physical Alignment Along Moving CME Trajectories (Pairs 033-045)", fontsize=12)
    fig.savefig(fig_dir / "viz_a_samplewise_alignment.png", dpi=135)
    plt.close(fig)

    # Visualization B: Joint Motion Competition O_J(v) vs B_S1(v), B_S2(v), B_S3(v) on 20101212 Pair 038 (PA=51, R=47.125)
    p38_df = pd.read_csv(root / "pair038_joint_hypothesis_audit.csv")
    fig, axes = plt.subplots(2, 3, figsize=(18, 8.2), layout="constrained")
    for c_ix, op in enumerate(("mean", "min", "geo")):
        sub = p38_df[(p38_df["family"] == "PN") & (p38_df["op"] == op) & (p38_df["support"] == "strict")]
        piv_o = sub.pivot(index="v_kms", columns="static_null", values="o_j").sort_index()
        piv_b = sub.pivot(index="v_kms", columns="static_null", values="b_j").sort_index()
        piv_s = sub.pivot(index="v_kms", columns="static_null", values="signed").sort_index()
        v_x = piv_o.index.to_numpy(float)
        axes[0, c_ix].plot(v_x, piv_o["S2"], "k-", lw=1.8, label="O_J(v) [pre-Static]")
        axes[0, c_ix].plot(v_x, piv_b["S1"], ":", color="tab:red", lw=1.5, label="B_S1(v) [co-located]")
        axes[0, c_ix].plot(v_x, piv_b["S2"], "-", color="tab:blue", lw=1.5, label="B_S2(v) [fixed delta_v]")
        axes[0, c_ix].plot(v_x, piv_b["S3_exact"], "--", color="tab:green", lw=1.5, label="B_S3(v) [indep rho]")
        axes[0, c_ix].axvline(300.0, color="gray", ls=":", lw=1.0)
        axes[0, c_ix].set(title=f"PN {op}: Outward vs Static Nulls", xlim=(20, 1400), ylabel="Score (std / sqrt(N_eff))")
        axes[0, c_ix].legend(fontsize=7.5)

        axes[1, c_ix].plot(v_x, piv_s["S1"], ":", color="tab:red", lw=1.5, label="D_S1(v) = O_J - B_S1")
        axes[1, c_ix].plot(v_x, piv_s["S2"], "-", color="tab:blue", lw=1.8, label="D_S2(v) = O_J - B_S2")
        axes[1, c_ix].plot(v_x, piv_s["S3_exact"], "--", color="tab:green", lw=1.5, label="D_S3(v) = O_J - B_S3")
        axes[1, c_ix].axhline(0.0, color="black", lw=0.8)
        axes[1, c_ix].axvline(300.0, color="gray", ls=":", lw=1.0)
        axes[1, c_ix].set(title=f"PN {op}: Signed D_J(v)", xlim=(20, 1400), xlabel="Velocity (km/s)", ylabel="Signed Score")
        axes[1, c_ix].legend(fontsize=7.5)
    fig.suptitle("RET-D40-H Viz B | Pair 038 (PA=51 deg, R=47.125 px) Joint Motion Competition Across Velocity Channels", fontsize=12)
    fig.savefig(fig_dir / "viz_b_joint_competition_vs_static.png", dpi=135)
    plt.close(fig)

    # Visualization C: Pair 038 Spatial RET, PA Sum + F3 Fits, and Causal Track Contours
    comp_modes = [m for m in (list(modes) + ["D40G_J1_mean_fb", "D40E_E3"]) if m in ctx["est"] and ctx["est"][m]["fits"] is not None]
    fig, axes = plt.subplots(3, len(comp_modes), figsize=(3.4 * len(comp_modes), 9.6), layout="constrained")
    rd_rgb = C.rd_image(d39, i38)
    y_max = 80.0
    for m in comp_modes:
        ys = ctx["est"][m]["ev"]["pa_time_sum"][i38] if "pa_time_sum" in ctx["est"][m]["ev"] else np.where(ctx["est"][m]["ev"]["publication_valid"][i38], ctx["est"][m]["ev"]["evidence"][i38], 0.0).sum(1)
        y_max = max(y_max, float(np.nanmax(ys)) * 1.1)

    for col, m in enumerate(comp_modes):
        ev_d = ctx["est"][m]["ev"]
        arr = np.where(ev_d["publication_valid"][i38], ev_d["evidence"][i38], np.nan)
        im_r = axes[0, col].imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
        axes[0, col].set(title=f"{m} RET", ylim=(0, 180), xlabel="Radius (px)")
        _draw_polar_boxes(axes[0, col])

        pk, _, _, _, pub = _q_at(ctx, m, i38)
        y_s = ev_d["pa_time_sum"][i38] if "pa_time_sum" in ev_d else np.where(pub, np.nan_to_num(ev_d["evidence"][i38]), 0.0).sum(1)
        mod = d29.model(pk, float(ctx["est"][m]["fits"][i38]["background"]), y_s, pa)
        axes[1, col].plot(pa, y_s, color="black", lw=1.0)
        axes[1, col].plot(pa, mod["b"] + mod["g"].sum(0), "--", color="darkorange", lw=1.0)
        for g_s in mod["g"]:
            axes[1, col].plot(pa, g_s, lw=0.8)
        axes[1, col].set(title=f"PA Sum & F3 (k={len(pk)})", xlim=(0, 180), ylim=(0, y_max), xlabel="PA (deg)")

        ov = ctx["est"][m]["overlay"]
        rows_all = ov.rows(i38, "H0", "O1", active=True)
        axes[2, col].imshow(rd_rgb[::-1], origin="lower")
        for tid, z_list in rows_all.items():
            col_t = track_color(tid) / 255.0
            for jj, kk in z_list:
                al = float(age_factor((int(d39.utc[i38]) - int(d39.utc[jj])) / 1e9))
                pk_j, _, q_j, _, pub_j = _q_at(ctx, m, jj)
                if kk < len(pk_j):
                    cq = _polar_to_cart(d39, jj, q_j[kk], pub_j)
                    _contours(axes[2, col], cq, scales["q_scale"], color=col_t, alpha=al)
        _draw_cart_rois(axes[2, col], cart_ul, cart_box)
        axes[2, col].set(title="Track Q Contours on RD", xticks=[], yticks=[])
    fig.colorbar(im_r, ax=axes[0, :].tolist(), shrink=0.75, label="RET evidence")
    fig.suptitle("RET-D40-H Viz C | Pair 038 RET, F3 Gaussian Fits & Causal Track Overlays", fontsize=12)
    fig.savefig(fig_dir / "viz_c_pair038_ret_and_gaussians.png", dpi=135)
    plt.close(fig)

    # Cross-Date Stage 3 Summary
    rdm = pd.read_csv(root / "real_data_metrics.csv")
    t_rdm = rdm[(rdm["scope"] == "target_day") & (rdm["mode"].isin(list(modes) + ["D40G_J1_mean_fb"]))]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8), layout="constrained")
    order = [m for m in list(modes) + ["D40G_J1_mean_fb"] if m in t_rdm["mode"].unique()]
    for ax, col, ttl in (
        (axes[0], "stationary_ctrl_ret", "Target-Day Stationary Control RET"),
        (axes[1], "confirmed_tracks", "Confirmed Tracks per Target Day"),
        (axes[2], "cont_over_birth", "Continuation / Birth Ratio"),
    ):
        piv = t_rdm.pivot(index="mode", columns="date", values=col).reindex(order)
        piv.plot(kind="bar", ax=ax)
        ax.set(title=ttl, xlabel="Mode")
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("RET-D40-H Cross-Date Real Target-Day Joint Polarity Performance", fontsize=12)
    fig.savefig(fig_dir / "cross_date_stage3_summary.png", dpi=135)
    plt.close(fig)
    print(f"[figures] Viz A-C & Stage 3 summary saved to {fig_dir}", flush=True)


def render_synthetic_figures_and_anims(root: Path) -> None:
    """Visualization D (synthetic failure/discriminator grid + summary) & 4 synthetic animations."""
    syn_dir = root / "synthetic"
    fig_dir = syn_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    modes = tuple(_get_stage3_modes(root))

    # Summary bar comparison on stationary vs CME controls
    per_sc = pd.read_csv(syn_dir / "synthetic_per_scenario.csv")
    plot_modes = [m for m in ("H0", "PN_mean_S1", "PN_mean_S2", "PN_min_S2", "PN_geo_S2", "PC_mean_S2", "PC_geo_S2", "PN_mean_S3sep", "PN_mean_S2_fb") if m in per_sc["mode"].unique()]
    st_names = ["phys_08_stat_persistent", "phys_11_stat_oscillating", "adv_01_two_fixed_peaks_opp_pol", "adv_02_sep_stat_bright_dim", "adv_03_alt_stat_two_radii", "adv_04_simul_pos_neg_match_outward", "phys_12_art_1frame_bright", "adv_06_accidental_pos_neg_artifacts"]
    sub_st = per_sc[(per_sc["name"].isin(st_names)) & (per_sc["mode"].isin(plot_modes))].copy()
    sub_st["leak"] = sub_st["stationary_leakage"] + sub_st["artifact_leakage"]
    piv_st = sub_st.groupby(["mode", "name"])["leak"].sum().unstack().reindex(plot_modes)

    cme_names = ["phys_01_narrow_translating", "phys_02_thick_translating", "phys_06_seq_ab_same_pa", "adv_05_strong_inner_stat_weak_outer", "adv_07_long_cadence_broad_cme"]
    g_cme = per_sc[(per_sc["name"].isin(cme_names)) & (per_sc["mode"].isin(plot_modes))].groupby("mode")[["true_cme_ret", "velocity_err_kms"]].mean().reindex(plot_modes)

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.0), layout="constrained")
    piv_st.plot(kind="bar", ax=axes[0], stacked=True)
    axes[0].set(title="Adversarial Stationary + Artifact Leakage", ylabel="Total Leakage (RET)")
    axes[0].legend(fontsize=6.5)
    axes[0].tick_params(axis="x", rotation=30)
    g_cme["true_cme_ret"].plot(kind="bar", ax=axes[1], color="tab:blue")
    axes[1].set(title="Moving CME Mean True RET", ylabel="True CME RET")
    axes[1].tick_params(axis="x", rotation=30)
    g_cme["velocity_err_kms"].plot(kind="bar", ax=axes[2], color="tab:orange")
    axes[2].set(title="Moving CME Mean Velocity Error", ylabel="|v_est - v_true| (km/s)")
    axes[2].tick_params(axis="x", rotation=30)
    fig.suptitle("RET-D40-H Synthetic Suite Summary: Stationary Rejection vs Moving CME Recovery", fontsize=12)
    fig.savefig(fig_dir / "syn_summary_comparison.png", dpi=135)
    plt.close(fig)

    # Visualization D: Synthetic Failure & Discriminator Snapshots
    with np.load(syn_dir / "synthetic_rep_viz.npz") as rz:
        rad = rz["radius"]
        row_specs = [
            ("adv_01_two_fixed_peaks_opp_pol", "Adv 01 Co-Located Opposite Pol (S1 fails)"),
            ("adv_02_sep_stat_bright_dim", "Adv 02 Separated Stat Bright/Dim"),
            ("phys_02_thick_translating", "Phys 02 Broad CME (sigma_r=9 px)"),
            ("phys_06_seq_ab_same_pa", "Phys 06 Sequential CME A+B"),
            ("adv_06_accidental_pos_neg_artifacts", "Adv 06 Unrelated P & N Artifacts"),
            ("phys_17_shared_noise_only", "Phys 17 Shared Noise Only"),
        ]
        cand_cols = [("h0", "H0 (G0)"), ("pn_mean_s1", "PN_mean_S1")]
        for m in modes[1:]:
            cand_cols.append((m.lower(), m))
        col_specs = [("p", "Input P"), ("n", "Input N")] + cand_cols

        fig, axes = plt.subplots(len(row_specs), len(col_specs), figsize=(3.2 * len(col_specs), 2.5 * len(row_specs)), layout="constrained")
        for r_ix, (sname, sttl) in enumerate(row_specs):
            for c_ix, (ck, cttl) in enumerate(col_specs):
                key = f"{sname}__{ck}"
                arr = rz[key] if key in rz else np.zeros((360, len(rad)), dtype=np.float32)
                im = axes[r_ix, c_ix].imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=6.0)
                if r_ix == 0:
                    axes[r_ix, c_ix].set_title(cttl, fontsize=9.5)
                if c_ix == 0:
                    axes[r_ix, c_ix].set_ylabel(sttl + "\nPA", fontsize=8)
                axes[r_ix, c_ix].set_ylim(20, 110)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.72)
        fig.suptitle("RET-D40-H Viz D | Synthetic Discriminator & Failure Mechanism Comparisons", fontsize=12)
        fig.savefig(fig_dir / "viz_d_synthetic_failure_mechanisms.png", dpi=135)
        plt.close(fig)

    # Synthetic 12-frame control animations
    prim_m = modes[1] if len(modes) > 1 else "H0"
    for sname in SYN_ANIM_CONTROLS:
        folder = syn_dir / "animations" / sname
        if (folder / "tracking.gif").is_file() and (folder / "tracking_contact_01.png").is_file() and (folder / "target_manifest.csv").is_file():
            continue
        sc = build_d40h_adversarial_scenario(sname) if sname.startswith("adv_") else build_d40g_physical_scenario(sname)
        rd_seq = sc["rd_polar"]
        n_t = rd_seq.shape[0]
        p_pos, p_neg, p_val = sc["polar"][0], sc["polar"][1], sc["polar_valid"]
        ts, chain_ok, first_mask = sc["times"], sc["chain_ok"], sc["first_mask"]
        prev_idx = sc.get("prev_idx", np.arange(n_t, dtype=np.int32) - 1)
        c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)

        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for i in range(n_t):
            win, _ = get_trailing_window_indices(ts, i, 6.0)
            fig, axes = plt.subplots(1, 2 + len(modes), figsize=(3.8 * (2 + len(modes)), 4.0), layout="constrained")
            axes[0].imshow(rd_seq[i], origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="RdBu_r", vmin=-15, vmax=15)
            axes[0].set(title=f"Signed RD f={i}", ylim=(20, 110), xlabel="Radius", ylabel="PA (deg)")
            _, fam, op, sn, fb = MODE_MAP[prim_m]
            sh_c = {}
            hm_p = compute_d40h_mode_at_t(p_pos, p_neg, p_val, c_fld, c_val, RADIUS, ts, chain_ok, prev_idx, i, win, VELOCITY, RSUN, bool(first_mask[i]), fam, op, sn, fallback=fb, _shared_cache=sh_c)
            axes[1].imshow(np.where(hm_p["valid"], hm_p["outward"], np.nan), origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=0.0, vmax=6.0)
            axes[1].set(title=f"Outward O_J ({prim_m})", ylim=(20, 110), xlabel="Radius")
            for m_ix, mlbl in enumerate(modes):
                if mlbl == "H0":
                    from experiments.ret_tracking.d40g_polarity import compute_d40g_at_t
                    gm = compute_d40g_at_t(p_pos, p_neg, sc["polar"][2], p_val, c_fld, c_val, RADIUS, ts, i, win, VELOCITY, RSUN, bool(first_mask[i]))["G0"]
                    arr = np.where(gm["valid"], gm["evidence"], np.nan)
                else:
                    _, fm, opm, snm, fbm = MODE_MAP[mlbl]
                    hm_m = compute_d40h_mode_at_t(p_pos, p_neg, p_val, c_fld, c_val, RADIUS, ts, chain_ok, prev_idx, i, win, VELOCITY, RSUN, bool(first_mask[i]), fm, opm, snm, fallback=fbm, _shared_cache=sh_c)
                    arr = np.where(hm_m["valid"], hm_m["evidence"], np.nan)
                im = axes[2 + m_ix].imshow(arr, origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=6.0)
                axes[2 + m_ix].set(title=mlbl, ylim=(20, 110), xlabel="Radius")
            fig.colorbar(im, ax=axes[2:].tolist(), shrink=0.8)
            fig.suptitle(f"{sname} | Frame {i:02d}")
            fp = frames_dir / f"Frame{i:02d}.png"
            fig.savefig(fp, dpi=80)
            plt.close(fig)
            files.append(fp)
        export(folder, files)
        pd.DataFrame(dict(frame=list(range(n_t)), file=[f.name for f in files])).to_csv(folder / "target_manifest.csv", index=False)
        print(f"[syn_anim] exported {sname} ({n_t} frames)", flush=True)


def _render_anim_task(task: tuple[str, str, str, str, list[int], tuple[str, ...]]) -> str:
    root_str, day, folder_rel, topic, indices_list, modes = task
    root = Path(root_str)
    folder = root / day / folder_rel / topic
    if (folder / "tracking.gif").is_file() and (folder / "tracking_contact_01.png").is_file() and (folder / "target_manifest.csv").is_file():
        return f"cached:{day}/{folder_rel}/{topic}"

    ctx = _load_day_context(root, day, modes)
    d39, inp, scales = ctx["d39"], ctx["inp"], ctx["scales"]
    pa, rad, ts = inp["pa"], inp["radius_px"], inp["ts"]
    rsun = float(inp["rsun"])
    prev_idx, chain_ok = ctx["prev_idx"], ctx["chain_ok"]
    cart_ul, cart_box = _cart_roi_masks(d39)
    indices = np.asarray(indices_list, dtype=int)
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    files = []
    prim_m = modes[1] if len(modes) > 1 else modes[0]

    @lru_cache(maxsize=2000)
    def get_cart_maps(m: str, frame_i: int, slot: int):
        pk, w_all, q_pol, _, pub = _q_at(ctx, m, frame_i)
        if slot >= len(pk):
            b = np.full(d39.rd.shape[1:], np.nan)
            return np.stack((b, b, b, b, b))
        cq = _polar_to_cart(d39, frame_i, q_pol[slot], pub)
        cw = np.interp(d39.sampler.pa, pa, w_all[slot], period=360.0)
        cs = np.where(d39.valid[frame_i] & d39.available[frame_i], d39.rd[frame_i], np.nan)
        return owned(cq, cs, cw)

    for i in indices:
        pair = int(d39.pair[i])
        f_out = frames_dir / f"Pair{pair:03d}.png"
        if f_out.is_file() and f_out.stat().st_size > 1024:
            files.append(f_out)
            continue

        if topic == "joint_polarity_inputs":
            fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.1), layout="constrained")
            p0 = np.where(inp["polar_valid"][i].T, inp["polar"][0, i].T, np.nan)
            p1 = np.where(inp["polar_valid"][i].T, inp["polar"][1, i].T, np.nan)
            cc = np.where(ctx["c_val"][i].T, ctx["c_fld"][i].T, np.nan)
            # Sample-wise lag-shifted N_t along 400 km/s reference shift
            pi = int(prev_idx[i])
            if chain_ok[i] and pi >= 0:
                delta = kms_to_px_per_sec(400.0, rsun) * float(ts[i] - ts[pi])
                n_lag = np.array([np.interp(rad - delta, rad, inp["polar"][1, i, :, a], left=np.nan, right=np.nan) for a in range(360)])
                n_lag = np.where(inp["polar_valid"][i].T, n_lag, np.nan)
            else:
                n_lag = np.full_like(p1, np.nan)
            for ax, arr, ttl, cm in ((axes[0], p0, "P_t (Pos)", "magma"), (axes[1], p1, "N_t (Neg)", "magma"), (axes[2], n_lag, "N_t(r-v*dt) @400", "magma"), (axes[3], cc, "C_t corr", "viridis")):
                im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cm, vmin=0.0, vmax=scales["pre_std"])
                ax.set(title=ttl, ylim=(0, 180), xlabel="Radius")
                if day == "20101212":
                    _draw_polar_boxes(ax)
            axes[4].imshow(C.rd_image(d39, i)[::-1], origin="lower")
            axes[4].set(title="Signed RD", xticks=[], yticks=[])
            fig.colorbar(im, ax=axes[:4].tolist(), shrink=0.78)
            fig.suptitle(_title(d39, i, "Joint Polarity Inputs & Lag-Shifted N"))

        elif topic == "joint_static_competition":
            ev_p = ctx["est"][prim_m]["ev"]
            ev_h0 = ctx["est"]["H0"]["ev"]
            pub_p = ev_p["publication_valid"][i]
            panels = [
                (f"Outward O_J ({prim_m})", np.where(pub_p, ev_p["outward"][i], np.nan)),
                (f"Static Null B_J ({prim_m})", np.where(pub_p, ev_p["static"][i], np.nan)),
                (f"Joint RET ({prim_m})", np.where(pub_p, ev_p["evidence"][i], np.nan)),
                ("H0 (G0) RET", np.where(ev_h0["publication_valid"][i], ev_h0["evidence"][i], np.nan)),
            ]
            fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.1), layout="constrained")
            for ax, (ttl, arr) in zip(axes[:4], panels):
                im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                ax.set(title=ttl, ylim=(0, 180), xlabel="Radius")
                if day == "20101212":
                    _draw_polar_boxes(ax)
            axes[4].imshow(C.rd_image(d39, i)[::-1], origin="lower")
            axes[4].set(title="Signed RD", xticks=[], yticks=[])
            fig.colorbar(im, ax=axes[:4].tolist(), shrink=0.78)
            fig.suptitle(_title(d39, i, "Joint Outward vs Static Null Competition"))

        elif topic == "joint_ret_comparison":
            comp = list(modes) + (["D40G_J1_mean_fb"] if "D40G_J1_mean_fb" in ctx["est"] else [])
            fig, axes = plt.subplots(1, len(comp) + 1, figsize=(3.6 * (len(comp) + 1), 4.1), layout="constrained")
            for ax, m in zip(axes[:-1], comp):
                ev_d = ctx["est"][m]["ev"]
                arr = np.where(ev_d["publication_valid"][i], ev_d["evidence"][i], np.nan)
                im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                ax.set(title=m, ylim=(0, 180), xlabel="Radius")
                if day == "20101212":
                    _draw_polar_boxes(ax)
            axes[-1].imshow(C.rd_image(d39, i)[::-1], origin="lower")
            axes[-1].set(title="Signed RD", xticks=[], yticks=[])
            fig.colorbar(im, ax=axes[:-1].tolist(), shrink=0.78)
            fig.suptitle(_title(d39, i, "Joint RET Comparison Across Candidates"))

        elif topic == "joint_velocity_comparison":
            ev_h0 = ctx["est"]["H0"]["ev"]
            ev_p = ctx["est"][prim_m]["ev"]
            v_h0 = np.where(ev_h0["publication_valid"][i] & (ev_h0["evidence"][i] > 0.05), ev_h0["velocity"][i], np.nan)
            v_p = np.where(ev_p["publication_valid"][i] & (ev_p["evidence"][i] > 0.05), ev_p["velocity"][i], np.nan)
            v_diff = v_p - v_h0
            fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.1), layout="constrained")
            im0 = axes[0].imshow(v_h0, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="turbo", vmin=100, vmax=1200)
            axes[0].set(title="H0 v* (km/s)", ylim=(0, 180), xlabel="Radius", ylabel="PA")
            im1 = axes[1].imshow(v_p, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="turbo", vmin=100, vmax=1200)
            axes[1].set(title=f"{prim_m} v* (km/s)", ylim=(0, 180), xlabel="Radius")
            im2 = axes[2].imshow(v_diff, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="coolwarm", vmin=-400, vmax=400)
            axes[2].set(title=f"{prim_m} - H0 dv*", ylim=(0, 180), xlabel="Radius")
            axes[3].imshow(C.rd_image(d39, i)[::-1], origin="lower")
            axes[3].set(title="Signed RD", xticks=[], yticks=[])
            fig.colorbar(im1, ax=axes[:2].tolist(), shrink=0.78, label="km/s")
            fig.colorbar(im2, ax=[axes[2]], shrink=0.78, label="dv (km/s)")
            fig.suptitle(_title(d39, i, "Joint Polarity Velocity Map Comparison"))

        elif topic == "rd_tracking_overlay_comparison":
            comp = list(modes)
            rd_rgb = C.rd_image(d39, i)
            fig, axes = plt.subplots(2, len(comp), figsize=(3.6 * len(comp), 6.8), layout="constrained")
            for col, m in enumerate(comp):
                ov = ctx["est"][m]["overlay"]
                rows_all = ov.rows(i, "H0", "O1", active=True)
                states = [(tid, "expired" if ov.expired.get(tid, 10**9) <= i else
                           "birth" if any(x["track"] == tid and x["state"] == "confirm" for x in ov.trace[i]["objects"]) else
                           "associated" if any(jj == i for jj, _ in z) else "unsupported")
                          for tid, z in sorted(rows_all.items())]
                age_q_arr = composite(rd_rgb, i, d39.utc, rows_all, lambda jj, kk, _m=m: get_cart_maps(_m, jj, kk), 0, scales["q_scale"])
                axes[0, col].imshow(np.asarray(labels(age_q_arr, states))[::-1], origin="lower")
                if day == "20101212":
                    _draw_cart_rois(axes[0, col], cart_ul, cart_box)
                axes[0, col].set(title=f"{m}: Age Q", xticks=[], yticks=[])
                axes[1, col].imshow(rd_rgb[::-1], origin="lower")
                for tid, z_list in rows_all.items():
                    col_t = track_color(tid) / 255.0
                    for jj, kk in z_list:
                        al = float(age_factor((int(d39.utc[i]) - int(d39.utc[jj])) / 1e9))
                        _contours(axes[1, col], get_cart_maps(m, jj, kk)[0], scales["q_scale"], color=col_t, alpha=al)
                axes[1, col].set(title=f"{m}: Contours", xticks=[], yticks=[])
            fig.suptitle(_title(d39, i, "RD Tracking Overlay Comparison"))

        fig.savefig(f_out, dpi=80)
        plt.close(fig)
        files.append(f_out)

    export(folder, files)
    pd.DataFrame(dict(pair=d39.pair[indices], utc=d39.utc[indices], qc=d39.meta.qc.iloc[indices].to_numpy(), file=[f.name for f in files])).to_csv(folder / "target_manifest.csv", index=False)
    return f"{day}/{folder_rel}/{topic} ({len(files)} frames)"


def render_all_animations(root: Path, workers: int) -> None:
    t0 = perf_counter()
    modes = tuple(_get_stage3_modes(root))
    tasks = []
    for day in DAYS:
        inp = load_inputs(day)
        target = np.flatnonzero(inp["subset"] == "EVALUATION").tolist()
        for topic in FULL_ANIM_TOPICS:
            tasks.append((str(root), day, "animations", topic, target, modes))
        if day == "20101212":
            focus_idx = np.flatnonzero(np.isin(inp["pair"], np.arange(33, 50))).tolist()
            for topic in FULL_ANIM_TOPICS:
                tasks.append((str(root), day, "focused_033_049", topic, focus_idx, modes))

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for msg in ex.map(_render_anim_task, tasks):
                print(f"[anim] {msg}", flush=True)
    else:
        for t in tasks:
            print(f"[anim] {_render_anim_task(t)}", flush=True)
    print(f"[anim] all {len(tasks)} animation suites finished in {perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("real_figs", "synthetic", "animations", "all"))
    p.add_argument("--run-id", default="v01")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()

    root = OUT / a.run_id
    if a.stage in ("real_figs", "all"):
        render_viz_abc(root)
    if a.stage in ("synthetic", "all"):
        render_synthetic_figures_and_anims(root)
    if a.stage in ("animations", "all"):
        render_all_animations(root, workers=a.workers)


if __name__ == "__main__":
    main()
