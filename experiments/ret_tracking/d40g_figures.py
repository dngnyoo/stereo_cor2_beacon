"""Visualizations A-E, synthetic mechanism plots/animations, and cross-date animations for RET-D40-G."""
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
from experiments.ret_tracking.d40b_synthetic import PA, RADIUS, RSUN, _canonical_preprocess_2d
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
from experiments.ret_tracking.d40g_polarity import (
    PRIMARY_MODES,
    RESIDUAL_EPS,
    compute_correspondence_sequence,
    compute_d40g_at_t,
    compute_joint_diagnostics_at_t,
)
from experiments.ret_tracking.d40g_synthetic import build_d40g_physical_scenario
from experiments.ret_tracking.run_d22_online_ret import VELOCITY
from experiments.ret_tracking.run_d39 import Inputs as D39Inputs

OUT = RESULTS_DIR / "ret_d40g_polarity_correspondence"

FULL_ANIM_TOPICS = (
    "polarity_input_comparison",
    "polarity_ret_comparison",
    "absolute_ret_comparison",
    "temporal_correspondence",
    "joint_velocity_support",
    "rd_tracking_overlay_comparison",
)

SYN_ANIM_CONTROLS = (
    "phys_01_narrow_translating",
    "phys_06_seq_ab_same_pa",
    "phys_11_stat_oscillating",
    "phys_17_shared_noise_only",
)


def _load_day_context(root: Path, day: str, modes: tuple[str, ...]) -> dict:
    loc = root / day
    d39 = D39Inputs(day)
    inp = load_inputs(day)
    rc = pd.read_csv(root / "rd_chain_audit.csv")
    rc_d = rc[rc["date"].astype(str) == day].reset_index(drop=True)
    chain_ok = rc_d["correspondence_available"].to_numpy(bool)
    p_pos, p_neg, p_abs, p_val = inp["polar"][0], inp["polar"][1], inp["polar"][2], inp["polar_valid"]
    c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)

    est = {}
    for m in modes:
        with np.load(loc / m / "evidence.npz") as f:
            ev_d = {k: f[k] for k in f.files}
        fits = records(loc / m / "fits.jsonl.gz") if (loc / m / "fits.jsonl.gz").is_file() else None
        decs = records(loc / m / "decisions.jsonl.gz") if (loc / m / "decisions.jsonl.gz").is_file() else None
        est[m] = dict(ev=ev_d, fits=fits, decs=decs, overlay=Overlay(decs, d39.utc) if decs is not None else None)

    e3_dir = D40E_OUT / "v01" / day / "E3"
    if day == "20101212" and (e3_dir / "evidence.npz").is_file():
        with np.load(e3_dir / "evidence.npz") as f:
            ev_d = {k: f[k] for k in f.files}
        fits = records(e3_dir / "fits.jsonl.gz")
        decs = records(e3_dir / "decisions.jsonl.gz")
        est["D40E_E3"] = dict(ev=ev_d, fits=fits, decs=decs, overlay=Overlay(decs, d39.utc))

    pre_scale = max(_quant(p_pos, 0.995), 2.5)
    ret_scale = max(_quant(est["G0"]["ev"]["evidence"], 0.995), 2.5)
    g0_pos = est["G0"]["ev"]["evidence"][est["G0"]["ev"]["evidence"] > 0]
    q_scale = float(np.quantile(g0_pos, 0.99)) if len(g0_pos) else 1.0
    return dict(
        d39=d39, inp=inp, c_fld=c_fld, c_val=c_val, est=est,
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


def render_viz_abcde(root: Path) -> None:
    """Visualizations A-E and Cross-Date Polarity Tracking Summary."""
    day = "20101212"
    fig_dir = root / day / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    ctx = _load_day_context(root, day, PRIMARY_MODES + ("J1_mean_fb", "J1_min_fb", "J2_mean_fb", "J_zerolag_D24F5"))
    inp, d39, scales = ctx["inp"], ctx["d39"], ctx["scales"]
    pa, rad, pairs = inp["pa"], inp["radius_px"], inp["pair"]
    i38 = int(np.flatnonzero(pairs == 38)[0])
    cart_ul, cart_box = _cart_roi_masks(d39)

    # Visualization A: Polarity Inputs at Pair 038 (P, N, |z|, C_t, Signed RD)
    fig, axes = plt.subplots(1, 5, figsize=(21, 4.2), layout="constrained")
    p_pos = np.where(inp["polar_valid"][i38].T, inp["polar"][0, i38].T, np.nan)
    p_neg = np.where(inp["polar_valid"][i38].T, inp["polar"][1, i38].T, np.nan)
    p_abs = np.where(inp["polar_valid"][i38].T, inp["polar"][2, i38].T, np.nan)
    c_map = np.where(ctx["c_val"][i38].T, ctx["c_fld"][i38].T, np.nan)
    vmax_p = scales["pre_std"]
    for ax, arr, ttl, cm in (
        (axes[0], p_pos, "P (Positive-Only Input)", "magma"),
        (axes[1], p_neg, "N (Negative-Only Input)", "magma"),
        (axes[2], p_abs, "|z| (Absolute Input)", "magma"),
        (axes[3], c_map, "C_38 = min(P_37, N_38)", "viridis"),
    ):
        im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cm, vmin=0.0, vmax=vmax_p)
        ax.set(title=ttl, ylim=(0, 180), xlabel="Radius (px)")
        _draw_polar_boxes(ax)
    axes[0].set_ylabel("PA (deg)")
    axes[4].imshow(C.rd_image(d39, i38)[::-1], origin="lower")
    axes[4].set(title="Pair 038 Signed RD", xticks=[], yticks=[])
    fig.colorbar(im, ax=axes[:4].tolist(), shrink=0.82, label="Preprocessed std units")
    fig.suptitle("RET-D40-G Viz A | 2010-12-12 Pair 038 Symmetric Polarity Inputs & Temporal Correspondence", fontsize=12)
    fig.savefig(fig_dir / "viz_a_polarity_inputs.png", dpi=135)
    plt.close(fig)

    # Visualization B: Polarity RET With vs Without Max Static (G0-G7)
    fig, axes = plt.subplots(2, 4, figsize=(18.5, 8.2), layout="constrained")
    b_specs = [("G0", "G0: P + Max Static"), ("G1", "G1: N + Max Static"), ("G2", "G2: |z| + Max Static"), ("G6", "G6: C_t + Max Static"),
               ("G3", "G3: P Outward (No Static)"), ("G4", "G4: N Outward (No Static)"), ("G5", "G5: |z| Outward (No Static)"), ("G7", "G7: C_t Outward (No Static)")]
    for ax, (m, ttl) in zip(axes.ravel(), b_specs):
        ev_d = ctx["est"][m]["ev"]
        arr = np.where(ev_d["publication_valid"][i38], ev_d["evidence"][i38], np.nan)
        im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
        ax.set(title=ttl, ylim=(0, 180), xlabel="Radius (px)")
        _draw_polar_boxes(ax)
    axes[0, 0].set_ylabel("PA (deg) [With Static]")
    axes[1, 0].set_ylabel("PA (deg) [No Static]")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.82, label="RET evidence")
    fig.suptitle("RET-D40-G Viz B | 2010-12-12 Pair 038 RET With vs Without Maximum Static", fontsize=12)
    fig.savefig(fig_dir / "viz_b_polarity_ret_with_without_static.png", dpi=135)
    plt.close(fig)

    # Visualization C: Time-Radius P, N, Correspondence Diagrams (PA=51 deg & PA=115 deg, Pairs 33..45)
    with np.load(fig_dir / "pair038_polarity_viz_arrays.npz") as va:
        win_pairs = va["win38_pairs"]
        y_p = np.arange(len(win_pairs))
        ts = inp["ts"]
        win_idx = va["win38_idx"]
        dt_from_38 = (ts[win_idx] - ts[i38]).astype(float)
        # Overlay reference P trajectory passing Pair 038 R=47.125 at 300 km/s (PA=51) and 500 km/s (PA=115)
        r38_51 = 47.125 + kms_to_px_per_sec(300.0, float(inp["rsun"])) * dt_from_38
        r38_115 = 55.0 + kms_to_px_per_sec(500.0, float(inp["rsun"])) * dt_from_38
        r38_51_lag = r38_51 - kms_to_px_per_sec(300.0, float(inp["rsun"])) * 1800.0
        r38_115_lag = r38_115 - kms_to_px_per_sec(500.0, float(inp["rsun"])) * 1800.0

        fig, axes = plt.subplots(2, 4, figsize=(19, 8.2), layout="constrained")
        rows_cfg = [
            (0, "PA=51° (Upper-Left CME)", r38_51, r38_51_lag, va["pa51_signed_dn"], va["pa51_pos"], va["pa51_neg"], va["pa51_corr"]),
            (1, "PA=115° (Main CME)", r38_115, r38_115_lag, va["pa115_signed_dn"], va["pa115_pos"], va["pa115_neg"], va["pa115_corr"]),
        ]
        for r_ix, plabel, rp, rn_lag, sdn, pp, nn, cc in rows_cfg:
            axes[r_ix, 0].imshow(sdn, origin="lower", extent=(float(rad[0]), float(rad[-1]), -0.5, len(win_pairs) - 0.5), aspect="auto", cmap="RdBu_r", vmin=-80, vmax=80)
            axes[r_ix, 1].imshow(pp, origin="lower", extent=(float(rad[0]), float(rad[-1]), -0.5, len(win_pairs) - 0.5), aspect="auto", cmap="magma", vmin=0, vmax=scales["pre_std"])
            axes[r_ix, 2].imshow(nn, origin="lower", extent=(float(rad[0]), float(rad[-1]), -0.5, len(win_pairs) - 0.5), aspect="auto", cmap="magma", vmin=0, vmax=scales["pre_std"])
            axes[r_ix, 3].imshow(cc, origin="lower", extent=(float(rad[0]), float(rad[-1]), -0.5, len(win_pairs) - 0.5), aspect="auto", cmap="viridis", vmin=0, vmax=scales["pre_std"])
            ttls = [f"{plabel} | Signed RD", "Positive P(t)", "Negative N(t)", "Correspondence C_t=min(P_{t-1},N_t)"]
            for c_ix in range(4):
                ax = axes[r_ix, c_ix]
                ax.plot(rp, y_p, "o-", color="lime", lw=1.3, ms=3.5, label="P(t) traj")
                ax.plot(rn_lag, y_p, "s--", color="cyan", lw=1.1, ms=3.2, label="Lag -1800s")
                ax.set(title=ttls[c_ix], xlim=(22, 118), yticks=y_p[::2], yticklabels=[f"P{int(p):03d}" for p in win_pairs[::2]], xlabel="Radius (px)")
                if r_ix == 0 and c_ix == 0:
                    ax.legend(fontsize=7.5)
        fig.suptitle("RET-D40-G Viz C | Time-Radius Positive-to-Negative Transition (2010-12-12 Pairs 033-045)", fontsize=12)
        fig.savefig(fig_dir / "viz_c_time_radius_correspondence.png", dpi=135)
        plt.close(fig)

        # Visualization D: Pair 038 Velocity Curves & Target-Day Cross-Frame Velocity Correlation
        vel = va["velocity"]
        p38 = pd.read_csv(root / "pair038_polarity_audit.csv")
        sub_p38 = p38[p38["audit_scope"] == "pair038_pa51_r47_100vel"].sort_values("v_kms")
        va_df = pd.read_csv(root / "velocity_agreement_audit.csv")
        va12 = va_df[(va_df["date"].astype(str) == day) & (va_df["target"] == True) & (va_df["correspondence_available"] == True)]

        fig, axes = plt.subplots(1, 3, figsize=(19, 4.8), layout="constrained")
        axes[0].plot(vel, sub_p38["g3_p_outward"], "k-", lw=1.6, label="G3: P outward (no Static)")
        axes[0].plot(vel, sub_p38["g0_p_signed"], "-", color="tab:red", lw=1.6, label="G0: P - Static")
        axes[0].plot(vel, sub_p38["g1_n_lag_aligned_signed"], "-", color="tab:blue", lw=1.6, label="G1_lag: N(t, r-v*dt) - Static")
        axes[0].plot(vel, sub_p38["g1_n_zerolag_signed"], "--", color="tab:cyan", lw=1.2, label="G1_zero: N(t, r) - Static")
        axes[0].plot(vel, sub_p38["g6_corr_lag_aligned_signed"], "-", color="tab:green", lw=1.4, label="G6_lag: C_t - Static")
        axes[0].plot(vel, sub_p38["g2_abs_signed"], ":", color="tab:purple", lw=1.4, label="G2: |z| - Static")
        axes[0].axhline(0.0, color="gray", lw=0.8)
        axes[0].axvline(300.0, color="lime", ls=":", lw=1.1)
        axes[0].set(title="Pair 038 (PA=51°, R=47.125) Signed Score(v)", xlabel="Velocity (km/s)", ylabel="Score", xlim=(20, 1200))
        axes[0].legend(fontsize=7.2)

        axes[1].plot(vel, sub_p38["j1_mean"], "o-", ms=2.5, color="tab:orange", lw=1.6, label="J1_mean(v) [lagged P+N]")
        axes[1].plot(vel, sub_p38["j1_min"], "s-", ms=2.5, color="tab:blue", lw=1.4, label="J1_min(v) [lagged P&N]")
        axes[1].plot(vel, sub_p38["j2_mean"], "--", color="tab:green", lw=1.4, label="J2_mean(v) [lagged P+C]")
        axes[1].plot(vel, sub_p38["j_zerolag_d24f5"], ":", color="tab:purple", lw=1.6, label="Zero-lag D24 F5")
        axes[1].set(title="Joint Verification BEFORE Velocity Max", xlabel="Velocity (km/s)", ylabel="Clipped Joint Score", xlim=(20, 1200))
        axes[1].legend(fontsize=7.5)

        axes[2].plot(va12["pair"], va12["lag_aligned_vcurve_corr"], "o-", ms=4, color="tab:blue", lw=1.6, label="Lag-aligned (P, N_lag) corr")
        axes[2].plot(va12["pair"], va12["zero_lag_vcurve_corr"], "s--", ms=3.5, color="tab:red", lw=1.3, label="Zero-lag (P, N) corr")
        axes[2].axhline(0.0, color="gray", lw=0.8)
        axes[2].set(title="2010-12-12 Target Active-Cell v-Curve Corr", xlabel="Pair", ylabel="Pearson r across v channels")
        axes[2].legend(fontsize=8)
        fig.suptitle("RET-D40-G Viz D | Common-Velocity Polarity Verification & Lag Alignment", fontsize=12)
        fig.savefig(fig_dir / "viz_d_velocity_agreement_and_joint_pair038.png", dpi=135)
        plt.close(fig)

    # Visualization E: Pair 038-040 Focused Gaussian + Track Overlay Comparison + Cross-Date Summary
    comp_modes = ["G0", "G1", "G2", "G6", "J1_mean_fb", "J1_min_fb", "J2_mean_fb", "D40E_E3"]
    fig, axes = plt.subplots(2, len(comp_modes), figsize=(3.2 * len(comp_modes), 6.5), layout="constrained")
    rd_rgb = C.rd_image(d39, i38)
    y_max = 80.0
    for m in comp_modes:
        if m in ctx["est"] and ctx["est"][m]["fits"] is not None:
            y_s = ctx["est"][m]["ev"]["pa_time_sum"][i38] if "pa_time_sum" in ctx["est"][m]["ev"] else np.where(ctx["est"][m]["ev"]["publication_valid"][i38], ctx["est"][m]["ev"]["evidence"][i38], 0.0).sum(1)
            y_max = max(y_max, float(np.nanmax(y_s)) * 1.1)
    for col, m in enumerate(comp_modes):
        pk, w_all, q_pol, ids, pub = _q_at(ctx, m, i38)
        y_s = ctx["est"][m]["ev"]["pa_time_sum"][i38] if "pa_time_sum" in ctx["est"][m]["ev"] else np.where(pub, np.nan_to_num(ctx["est"][m]["ev"]["evidence"][i38]), 0.0).sum(1)
        mod = d29.model(pk, float(ctx["est"][m]["fits"][i38]["background"]), y_s, pa)
        axes[0, col].plot(pa, y_s, color="black", lw=1.0)
        axes[0, col].plot(pa, mod["b"] + mod["g"].sum(0), "--", color="darkorange", lw=1.0)
        for s_ix, g_s in enumerate(mod["g"]):
            axes[0, col].plot(pa, g_s, lw=0.8)
        axes[0, col].set(title=f"{m}: k={len(pk)}", xlim=(0, 180), ylim=(0, y_max), xlabel="PA (deg)")

        ov = ctx["est"][m]["overlay"]
        rows_all = ov.rows(i38, "H0", "O1", active=True)
        axes[1, col].imshow(rd_rgb[::-1], origin="lower")
        for tid, z_list in rows_all.items():
            col_t = track_color(tid) / 255.0
            for jj, kk in z_list:
                al = float(age_factor((int(d39.utc[i38]) - int(d39.utc[jj])) / 1e9))
                pk_j, _, q_j, _, pub_j = _q_at(ctx, m, jj)
                if kk < len(pk_j):
                    cq = _polar_to_cart(d39, jj, q_j[kk], pub_j)
                    _contours(axes[1, col], cq, scales["q_scale"], color=col_t, alpha=al)
        _draw_cart_rois(axes[1, col], cart_ul, cart_box)
        axes[1, col].set(title="Q contours on RD", xticks=[], yticks=[])
    fig.suptitle("RET-D40-G Viz E | Pair 038 Gaussian Fits & Causal Track Contours", fontsize=12)
    fig.savefig(fig_dir / "viz_e_focused_pair038_gaussians_tracks.png", dpi=135)
    plt.close(fig)

    # Cross-Date Track Continuity & Leakage Summary
    rdm = pd.read_csv(root / "real_data_metrics.csv")
    t_rdm = rdm[(rdm["scope"] == "target_day") & (~rdm["mode"].str.startswith("D40E_"))]
    modes_ord = ["G0", "G1", "G2", "G6", "J1_mean_fb", "J1_min_fb", "J2_mean_fb", "J_zerolag_D24F5"]
    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8), layout="constrained")
    for ax, col, ttl in (
        (axes[0], "stationary_ctrl_ret", "Target-Day Stationary Control RET"),
        (axes[1], "confirmed_tracks", "Confirmed Tracks per Target Day"),
        (axes[2], "cont_over_birth", "Continuation / Birth Ratio"),
    ):
        piv = t_rdm.pivot(index="mode", columns="date", values=col).reindex(modes_ord)
        piv.plot(kind="bar", ax=ax)
        ax.set(title=ttl, xlabel="Mode")
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("RET-D40-G Cross-Date Real Target-Day Polarity & Joint Tracking Summary", fontsize=12)
    fig.savefig(fig_dir / "cross_date_polarity_summary.png", dpi=135)
    plt.close(fig)
    print(f"[figures] Viz A-E saved to {fig_dir}", flush=True)


def render_synthetic_figures_and_anims(root: Path) -> None:
    """Synthetic physical scenario comparison grids, leakage bars, and 4 control animations."""
    syn_dir = root / "synthetic"
    fig_dir = syn_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stationary / Artifact / Inward / CME comparison bars across modes
    per_sc = pd.read_csv(syn_dir / "synthetic_per_scenario.csv")
    sum_df = pd.read_csv(root / "synthetic_summary.csv")
    modes_bar = ["G0", "G1", "G2", "G6", "J1_mean", "J1_min_fb", "J1_gmean", "J2_mean", "J_zerolag_D24F5"]
    st_names = ["phys_08_stat_persistent", "phys_09_stat_brightening", "phys_10_stat_dimming", "phys_11_stat_oscillating", "phys_12_art_1frame_bright", "phys_13_art_1frame_dark"]
    sub_st = per_sc[(per_sc["name"].isin(st_names)) & (per_sc["mode"].isin(modes_bar))].copy()
    sub_st["leak"] = sub_st["stationary_leakage"] + sub_st["artifact_leakage"]
    piv_st = sub_st.pivot(index="mode", columns="name", values="leak").reindex(modes_bar)

    fig, axes = plt.subplots(1, 3, figsize=(19, 5.0), layout="constrained")
    piv_st.plot(kind="bar", ax=axes[0])
    axes[0].set(title="Stationary & 1-Frame Artifact Leakage", xlabel="Mode", ylabel="Total Leakage (RET)")
    axes[0].legend(fontsize=7)
    axes[0].tick_params(axis="x", rotation=30)

    mov_df = per_sc[per_sc["name"].isin([
        "phys_01_narrow_translating", "phys_02_thick_translating", "phys_03_expanding_cme",
        "phys_04_fading_cme", "phys_05_brightening_cme", "phys_06_seq_ab_same_pa", "phys_07_seq_ab_partial_pa",
    ]) & (per_sc["mode"].isin(modes_bar))]
    g_mov = mov_df.groupby("mode")[["true_cme_ret", "velocity_err_kms"]].mean().reindex(modes_bar)
    g_mov["true_cme_ret"].plot(kind="bar", ax=axes[1], color="tab:blue")
    axes[1].set(title="Moving CME Mean True RET", xlabel="Mode", ylabel="True CME RET")
    axes[1].tick_params(axis="x", rotation=30)

    g_mov["velocity_err_kms"].plot(kind="bar", ax=axes[2], color="tab:orange")
    axes[2].set(title="Moving CME Mean Velocity Error (km/s)", xlabel="Mode", ylabel="|v_est - v_true| (km/s)")
    axes[2].tick_params(axis="x", rotation=30)
    fig.suptitle("RET-D40-G Synthetic Suite: Polarities, |z|, Correspondence C_t, and Lagged Joint J1/J2", fontsize=12)
    fig.savefig(fig_dir / "syn_polarities_and_static.png", dpi=135)
    plt.close(fig)

    # 2. Representative scenario grid (phys_01, phys_06, phys_11, phys_12)
    with np.load(syn_dir / "synthetic_rep_viz.npz") as rz:
        rad = rz["radius"]
        scs = [
            ("phys_01_narrow_translating", "Narrow CME (v=400)"),
            ("phys_06_seq_ab_same_pa", "Sequential CME A+B"),
            ("phys_11_stat_oscillating", "Oscillating Stationary"),
            ("phys_12_art_1frame_bright", "1-Frame Bright Artifact"),
        ]
        cols = [("p", "Input P"), ("n", "Input N"), ("c", "Corr C_t"), ("g0", "G0 (P+S)"), ("g1", "G1 (N+S)"), ("g6", "G6 (C+S)"), ("j1_mean", "J1_mean")]
        fig, axes = plt.subplots(len(scs), len(cols), figsize=(21, 10.5), layout="constrained")
        for r_ix, (sname, sttl) in enumerate(scs):
            for c_ix, (k, cttl) in enumerate(cols):
                arr = rz[f"{sname}__{k}"]
                im = axes[r_ix, c_ix].imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=6.0)
                if r_ix == 0:
                    axes[r_ix, c_ix].set_title(cttl, fontsize=10)
                if c_ix == 0:
                    axes[r_ix, c_ix].set_ylabel(sttl + "\nPA (deg)", fontsize=9)
                axes[r_ix, c_ix].set_ylim(20, 120)
                if r_ix == len(scs) - 1:
                    axes[r_ix, c_ix].set_xlabel("Radius (px)")
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.72)
        fig.suptitle("RET-D40-G Synthetic Representative Polar Snapshots", fontsize=12)
        fig.savefig(fig_dir / "syn_physical_scenarios_grid.png", dpi=135)
        plt.close(fig)

    # 3. Synthetic control animations via d40_review.export
    for sname in SYN_ANIM_CONTROLS:
        folder = syn_dir / "animations" / sname
        if (folder / "tracking.gif").is_file() and (folder / "tracking_contact_01.png").is_file() and (folder / "target_manifest.csv").is_file():
            continue
        sc = build_d40g_physical_scenario(sname)
        rd_seq = sc["rd_polar"]
        n_t = rd_seq.shape[0]
        p_pos, p_neg, p_abs = sc["polar"][0], sc["polar"][1], sc["polar"][2]
        p_val = sc["polar_valid"]
        ts = sc["times"]
        chain_ok = sc["chain_ok"]
        first_mask = sc["first_mask"]
        c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)

        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        files = []
        vmax = 6.0
        for i in range(n_t):
            win, _ = get_trailing_window_indices(ts, i, 6.0)
            g_res = compute_d40g_at_t(p_pos, p_neg, p_abs, p_val, c_fld, c_val, RADIUS, ts, i, win, VELOCITY, RSUN, bool(first_mask[i]), keep_volumes=True)
            dt_step = float(ts[i] - ts[i - 1]) if i > 0 and chain_ok[i] else np.nan
            j_res = compute_joint_diagnostics_at_t(g_res, RADIUS, VELOCITY, RSUN, dt_step, bool(chain_ok[i]))

            fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.0), layout="constrained")
            axes[0].imshow(rd_seq[i], origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="RdBu_r", vmin=-15, vmax=15)
            axes[0].set(title=f"Signed RD f={i}", ylim=(20, 100), xlabel="Radius", ylabel="PA (deg)")
            panels = [
                ("G0 (P+S)", np.where(g_res["G0"]["valid"], g_res["G0"]["evidence"], np.nan)),
                ("G1 (N+S)", np.where(g_res["G1"]["valid"], g_res["G1"]["evidence"], np.nan)),
                ("G6 (C+S)", np.where(g_res["G6"]["valid"], g_res["G6"]["evidence"], np.nan)),
                ("J1_mean_fb", np.where(j_res["J1"]["valid_p"], j_res["J1"]["score_mean_with_unavail_fallback"], np.nan)),
            ]
            for ax, (pttl, arr) in zip(axes[1:], panels):
                im = ax.imshow(arr, origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=vmax)
                ax.set(title=pttl, ylim=(20, 100), xlabel="Radius")
            fig.colorbar(im, ax=axes[1:].tolist(), shrink=0.8)
            fig.suptitle(f"{sname} | Frame {i:02d}")
            fp = frames_dir / f"Frame{i:02d}.png"
            fig.savefig(fp, dpi=80)
            plt.close(fig)
            files.append(fp)
        export(folder, files)
        pd.DataFrame(dict(frame=list(range(n_t)), file=[f.name for f in files])).to_csv(folder / "target_manifest.csv", index=False)
        print(f"[syn_anim] exported {sname} ({n_t} frames)", flush=True)


def _render_anim_task(task: tuple[str, str, str, str, list[int]]) -> str:
    root_str, day, folder_rel, topic, indices_list = task
    root = Path(root_str)
    folder = root / day / folder_rel / topic
    if (folder / "tracking.gif").is_file() and (folder / "tracking_contact_01.png").is_file() and (folder / "target_manifest.csv").is_file():
        return f"cached:{day}/{folder_rel}/{topic}"

    need_modes = ("G0", "G1", "G2", "G6", "G3", "G4", "G5", "J1_mean_fb", "J1_min_fb", "J2_mean_fb")
    ctx = _load_day_context(root, day, need_modes)
    d39, inp, scales = ctx["d39"], ctx["inp"], ctx["scales"]
    pa, rad = inp["pa"], inp["radius_px"]
    cart_ul, cart_box = _cart_roi_masks(d39)
    indices = np.asarray(indices_list, dtype=int)
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    files = []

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

        if topic == "polarity_input_comparison":
            fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.1), layout="constrained")
            p0 = np.where(inp["polar_valid"][i].T, inp["polar"][0, i].T, np.nan)
            p1 = np.where(inp["polar_valid"][i].T, inp["polar"][1, i].T, np.nan)
            p2 = np.where(inp["polar_valid"][i].T, inp["polar"][2, i].T, np.nan)
            cc = np.where(ctx["c_val"][i].T, ctx["c_fld"][i].T, np.nan)
            for ax, arr, ttl, cm in ((axes[0], p0, "P input", "magma"), (axes[1], p1, "N input", "magma"), (axes[2], p2, "|z| input", "magma"), (axes[3], cc, "C_t corr", "viridis")):
                im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cm, vmin=0.0, vmax=scales["pre_std"])
                ax.set(title=ttl, ylim=(0, 180), xlabel="Radius")
                if day == "20101212":
                    _draw_polar_boxes(ax)
            axes[4].imshow(C.rd_image(d39, i)[::-1], origin="lower")
            axes[4].set(title="Signed RD", xticks=[], yticks=[])
            fig.colorbar(im, ax=axes[:4].tolist(), shrink=0.78)
            fig.suptitle(_title(d39, i, "Polarity Input Comparison"))

        elif topic in ("polarity_ret_comparison", "absolute_ret_comparison", "joint_velocity_support"):
            mode_sets = {
                "polarity_ret_comparison": ("G0", "G1", "G6", "G3", "G4"),
                "absolute_ret_comparison": ("G0", "G2", "G5", "J1_mean_fb", "J1_min_fb"),
                "joint_velocity_support": ("G0", "G1", "J1_mean_fb", "J1_min_fb", "J2_mean_fb"),
            }[topic]
            fig, axes = plt.subplots(1, len(mode_sets) + 1, figsize=(3.6 * (len(mode_sets) + 1), 4.1), layout="constrained")
            for ax, m in zip(axes[:-1], mode_sets):
                ev_d = ctx["est"][m]["ev"]
                arr = np.where(ev_d["publication_valid"][i], ev_d["evidence"][i], np.nan)
                im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                ax.set(title=m, ylim=(0, 180), xlabel="Radius")
                if day == "20101212":
                    _draw_polar_boxes(ax)
            axes[-1].imshow(C.rd_image(d39, i)[::-1], origin="lower")
            axes[-1].set(title="Signed RD", xticks=[], yticks=[])
            fig.colorbar(im, ax=axes[:-1].tolist(), shrink=0.78)
            fig.suptitle(_title(d39, i, topic.replace("_", " ").title()))

        elif topic == "temporal_correspondence":
            fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.1), layout="constrained")
            prev_i = max(0, i - 1)
            pp_prev = np.where(inp["polar_valid"][prev_i].T, inp["polar"][0, prev_i].T, np.nan)
            pn_cur = np.where(inp["polar_valid"][i].T, inp["polar"][1, i].T, np.nan)
            cc = np.where(ctx["c_val"][i].T, ctx["c_fld"][i].T, np.nan)
            g6 = np.where(ctx["est"]["G6"]["ev"]["publication_valid"][i], ctx["est"]["G6"]["ev"]["evidence"][i], np.nan)
            for ax, arr, ttl, cm in ((axes[0], pp_prev, "P_{t-1}", "magma"), (axes[1], pn_cur, "N_t", "magma"), (axes[2], cc, "C_t=min(P_{t-1},N_t)", "viridis"), (axes[3], g6, "G6 (C_t+Static)", "magma")):
                im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cm, vmin=0.0, vmax=scales["pre_std"])
                ax.set(title=ttl, ylim=(0, 180), xlabel="Radius")
            axes[4].imshow(C.rd_image(d39, i)[::-1], origin="lower")
            axes[4].set(title="Signed RD", xticks=[], yticks=[])
            fig.colorbar(im, ax=axes[:4].tolist(), shrink=0.78)
            fig.suptitle(_title(d39, i, "Temporal Positive-Negative Correspondence"))

        elif topic == "rd_tracking_overlay_comparison":
            comp_modes = ("G0", "G1", "G2", "G6", "J1_mean_fb", "J1_min_fb")
            rd_rgb = C.rd_image(d39, i)
            fig, axes = plt.subplots(2, len(comp_modes), figsize=(3.4 * len(comp_modes), 6.8), layout="constrained")
            for col, m in enumerate(comp_modes):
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
    tasks = []
    for day in DAYS:
        inp = load_inputs(day)
        target = np.flatnonzero(inp["subset"] == "EVALUATION").tolist()
        for topic in FULL_ANIM_TOPICS:
            tasks.append((str(root), day, "animations", topic, target))
        if day == "20101212":
            focus_idx = np.flatnonzero(np.isin(inp["pair"], np.arange(33, 50))).tolist()
            for topic in FULL_ANIM_TOPICS:
                tasks.append((str(root), day, "focused_033_049", topic, focus_idx))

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
        render_viz_abcde(root)
    if a.stage in ("synthetic", "all"):
        render_synthetic_figures_and_anims(root)
    if a.stage in ("animations", "all"):
        render_all_animations(root, workers=a.workers)


if __name__ == "__main__":
    main()
