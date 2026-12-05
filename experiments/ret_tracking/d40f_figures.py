"""Visualizations A-D, synthetic mechanism plots/GIFs, and cross-date comparison animations for RET-D40-F."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d29_gaussian as d29
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d33_inputs import records
from experiments.ret_tracking.d39_accumulate import owned
from experiments.ret_tracking.d40_overlay import Overlay, age_factor, composite, labels, track_color
from experiments.ret_tracking.d40_review import export
from experiments.ret_tracking.d40b_pipeline import DAYS, load_inputs
from experiments.ret_tracking.d40b_synthetic import PA, RADIUS, build_scenario as _b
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
from experiments.ret_tracking.d40c_synthetic import build_sequential_ab_scenario
from experiments.ret_tracking.d40e_pipeline import OUT as D40E_OUT
from experiments.ret_tracking.d40f_pipeline import OUT
from experiments.ret_tracking.d40f_static import PRIMARY_MODES, RESIDUAL_EPS, compute_d40f_modes_at_t
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.run_d22_online_ret import VELOCITY
from experiments.ret_tracking.run_d39 import Inputs as D39Inputs

FULL_ANIM_TOPICS = (
    "segmented_static_comparison",
    "segment_support_comparison",
    "ret_comparison",
    "gaussian_fit_comparison",
    "rd_tracking_overlay_comparison",
)

SYN_ANIM_CONTROLS = (
    ("sequential_ab", "seq", ("seq_ba4_sep2_same_400_400_same_pa_rd", 4.0, 2, 400.0, 400.0, "same_pa", "end_to_end_RD")),
    ("stat_20_0000", "d40f", "d40f_stat_20_0000_ideal"),
    ("stat_10_50_step", "d40f", "d40f_stat_10_50_step_ideal"),
    ("stat_broad_sigma16", "d40f", "d40f_stat_radially_broad_sigma16"),
    ("artifact_1frame_bright", "d40f", "d40f_artifact_1frame_bright"),
    ("thick_const_s8", "d40f", "d40f_thick_const_s8"),
)


def render_viz_ab(root: Path) -> None:
    """Visualizations A & B: Pair 038 trajectory partition diagram and exact segment score decomposition."""
    fig_dir = root / "20101212" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    with np.load(fig_dir / "pair038_viz_arrays.npz") as f:
        rad = f["rad"]
        vel = f["velocity"]
        modes = [str(m) for m in f["modes"]]
        win_pairs = f["win38_pairs"]
        win_idx = f["win38_idx"]
        prof = f["pa51_profiles"]
        s_frames = f["pa51_r47_v300_frames"]
        s_radii = f["pa51_r47_v300_radii"]
        f3_edges = f["pa51_r47_f3_edges"]
        ov = f["pair038_motivating_pa51_r47_outward"]
        st_mat = f["pair038_motivating_pa51_r47_static"]
        sg_mat = f["pair038_motivating_pa51_r47_signed"]

    sp_df = pd.read_csv(root / "segment_partition_audit.csv")
    sd_df = pd.read_csv(root / "segment_score_decomposition.csv")

    # Visualization A: 1x3 Trajectory + Radial/Temporal Static comparison + Velocity curves
    fig, axes = plt.subplots(1, 3, figsize=(19, 5.2), layout="constrained")
    im = axes[0].imshow(
        prof, origin="lower", extent=(float(rad[0]), float(rad[-1]), -0.5, len(win_pairs) - 0.5),
        aspect="auto", cmap="magma", vmin=0.0, vmax=max(float(np.nanpercentile(prof, 99.5)), 5.0),
    )
    axes[0].set_yticks(range(len(win_pairs)))
    axes[0].set_yticklabels([f"P{int(p):03d}" for p in win_pairs], fontsize=8)
    for ed in f3_edges:
        axes[0].axvline(float(ed), color="cyan", ls="--", lw=0.9, alpha=0.8)
    y_pos = [int(np.flatnonzero(win_idx == fi)[0]) for fi in s_frames]
    axes[0].plot(s_radii, y_pos, "o-", color="lime", lw=1.6, ms=6, label="v=300 km/s samples")
    axes[0].axvline(29.035, color="red", ls=":", lw=1.2, label="F0 Static ρ=29.0 px")
    # Highlight F5 temporal group brackets around (P35,P36) & (P37,P38)
    axes[0].axhspan(min(y_pos[:2]) - 0.35, max(y_pos[:2]) + 0.35, color="white", alpha=0.12, label="Temporal F5 groups")
    axes[0].axhspan(min(y_pos[2:]) - 0.35, max(y_pos[2:]) + 0.35, color="white", alpha=0.12)
    axes[0].set(title="PA 51° Trailing Window & Partitions (v=300 km/s)", xlabel="Radius (px)", ylabel="Window Frame")
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.colorbar(im, ax=axes[0], shrink=0.82, label="ST0 Intensity")

    # Panel 2: Compare Global vs F3 vs F5 per-segment M_k vs U_k
    sub_v300 = sd_df[(sd_df["cell_label"] == "pair038_motivating_pa51_r47_v300") & (sd_df["mode"].isin(["F0", "F3-B", "F5-B", "F6-B"]))]
    labels_x, u_vals, m_vals = [], [], []
    for _, r in sub_v300.iterrows():
        labels_x.append(f"{r['mode']}\ng{int(r['group_k'])} ({r['pair_ids']})")
        u_vals.append(float(r["U_k"]))
        m_vals.append(float(r["M_k"]))
    xp = np.arange(len(labels_x))
    axes[1].bar(xp - 0.18, u_vals, 0.35, label="U_k (Outward)", color="#2980b9")
    axes[1].bar(xp + 0.18, m_vals, 0.35, label="M_k (Same-Support Max Static)", color="#c0392b")
    axes[1].set_xticks(xp)
    axes[1].set_xticklabels(labels_x, fontsize=7, rotation=25, ha="right")
    axes[1].set(title="Per-Segment U_k vs Same-Domain M_k (v=300)", ylabel="Weighted Sum Magnitude")
    axes[1].legend(fontsize=8)

    # Panel 3: Velocity curves O(v), Static M(v), Signed S(v) across key modes
    axes[2].plot(vel, ov, color="black", lw=1.8, label="Outward O(v)")
    for m, col, ls in [("F0", "#7f8c8d", "--"), ("F2-B", "#e67e22", "-."), ("F3-B", "#2980b9", "-"), ("F5-B", "#27ae60", "-"), ("F6-B", "#8e44ad", "-")]:
        mi = modes.index(m)
        axes[2].plot(vel, sg_mat[mi], color=col, ls=ls, lw=1.5, label=f"{m} S(v)")
    axes[2].axhline(0.0, color="gray", lw=0.7)
    axes[2].axvline(300.0, color="lime", ls=":", lw=1.2)
    axes[2].set(title="PA 51° R=47.125: Velocity Curves", xlabel="Velocity (km/s)", ylabel="Score (RET)")
    axes[2].legend(fontsize=7.5, ncol=2)
    fig.suptitle("RET-D40-F Viz A: Pair 038 PA 51° R=47.125 — Segmented Competition vs Global Static", fontsize=13)
    fig.savefig(fig_dir / "Pair038_segmented_static_trajectory.png", dpi=135)
    plt.close(fig)

    # Visualization B: Full 15-mode Score Decomposition at Pair 038 PA 51° R=47.125 v=300
    sub_part = sp_df[sp_df["cell_label"] == "pair038_motivating_pa51_r47_v300"].copy()
    sub_sd = sd_df[sd_df["cell_label"] == "pair038_motivating_pa51_r47_v300"].copy()
    fig, axes = plt.subplots(1, 2, figsize=(16, 5.2), layout="constrained")
    x = np.arange(len(sub_part))
    axes[0].bar(x - 0.18, sub_part["S_A"], 0.35, label="S_A = Σ d_k / D (Signed)", color="#3498db")
    axes[0].bar(x + 0.18, sub_part["S_B"], 0.35, label="S_B = Σ max(0,d_k) / D (Positive)", color="#2ecc71")
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(sub_part["mode"], rotation=35, ha="right", fontsize=8)
    axes[0].set(title="Aggregate Signed vs Positive Score Across All 15 Modes (v=300)", ylabel="Score (RET)")
    axes[0].legend(fontsize=8.5)

    b_modes = ["F0", "F1-B", "F2-B", "F3-B", "F4-B", "F5-B", "F6-B", "F7-B"]
    cur_vals, hist_vals = [], []
    for bm in b_modes:
        ss = sub_sd[sub_sd["mode"] == bm]
        cur_vals.append(float(ss[ss["is_current"]]["norm_d_k_pos"].sum()))
        hist_vals.append(float(ss[~ss["is_current"]]["norm_d_k_pos"].sum()))
    xb = np.arange(len(b_modes))
    axes[1].bar(xb, cur_vals, 0.55, label="Current Endpoint Segment (pos)", color="#e67e22")
    axes[1].bar(xb, hist_vals, 0.55, bottom=cur_vals, label="Historical Segments (pos)", color="#8e44ad")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(b_modes, fontsize=8.5)
    axes[1].set(title="Current vs Historical Segment Contribution (B-Modes, v=300)", ylabel="Positive Score Contribution (RET)")
    axes[1].legend(fontsize=8.5)
    fig.suptitle("RET-D40-F Viz B: Segment-Level Score Decomposition at PA 51°, R=47.125 px", fontsize=13)
    fig.savefig(fig_dir / "Pair038_segment_score_decomposition.png", dpi=135)
    plt.close(fig)
    print(f"[figures] Viz A & B saved to {fig_dir}", flush=True)


def render_synthetic_figures_and_anims(root: Path, sel_modes: list[str]) -> None:
    """Visualization C: stationary controls, radial thickness sweep, sequential A+B sweep, and 6 control animations."""
    syn_dir = root / "synthetic"
    fig_dir = syn_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stationary control leakage figure
    st_df = pd.read_csv(root / "stationary_control_audit.csv")
    d40f_st = st_df[st_df["name"].isin([
        "d40f_stat_20_0000_ideal", "d40f_stat_10_50_step_ideal", "d40f_stat_alternating_18_0",
        "d40f_stat_radially_broad_sigma16", "d40f_artifact_1frame_bright",
    ])]
    if len(d40f_st):
        piv = d40f_st.pivot(index="estimator", columns="name", values="stationary_leakage").reindex(PRIMARY_MODES)
        art_s = d40f_st[d40f_st["name"] == "d40f_artifact_1frame_bright"].set_index("estimator")["artifact_leakage"].reindex(PRIMARY_MODES)
        piv["d40f_artifact_1frame_bright"] = art_s
        fig, ax = plt.subplots(figsize=(14, 5.2), layout="constrained")
        piv.plot(kind="bar", ax=ax)
        ax.set(title="RET-D40-F Critical Stationary & Single-Frame Artifact Leakage Across All 15 Modes", xlabel="Mode", ylabel="Total Leakage (RET)")
        ax.legend(fontsize=7.5, ncol=2)
        fig.savefig(fig_dir / "stationary_and_artifact_controls.png", dpi=135)
        plt.close(fig)

    # 2. Radial thickness sweep figure
    th_df = pd.read_csv(root / "radial_thickness_sweep.csv")
    if len(th_df):
        fig, axes = plt.subplots(1, 3, figsize=(17, 5.0), layout="constrained")
        plot_modes = ["F0", "F1-B", "F2-B", "F3-B", "F4-B", "F5-B", "F6-B", "F7-B"]
        for ax, prefix, ttl in [
            (axes[0], "d40f_thick_const_s", "Moving CME (Const Amp, σ_r=1..16)"),
            (axes[1], "d40f_thick_mass_s", "Moving CME (Mass-Controlled, σ_r=1..16)"),
            (axes[2], "d40f_thick_stat_s", "Matched Stationary (σ_r=1..16) Leakage"),
        ]:
            sub = th_df[th_df["name"].str.startswith(prefix)].copy()
            sub["sigma_r"] = sub["name"].str.extract(r"_s(\d+)").astype(int)
            col_y = "stationary_leakage" if "stat_" in prefix else "true_cme_ret"
            for m in plot_modes:
                gm = sub[sub["estimator"] == m].sort_values("sigma_r")
                ax.plot(gm["sigma_r"], gm[col_y], "o-", label=m)
            ax.set(title=ttl, xlabel="Radial Width σ_r (px)", ylabel=col_y.replace("_", " ").title(), xticks=[1, 2, 4, 8, 16])
            ax.legend(fontsize=7, ncol=2)
        fig.suptitle("RET-D40-F Viz C: Radial Thickness Sweep (Moving CME vs Matched Stationary)", fontsize=12)
        fig.savefig(fig_dir / "radial_thickness_sweep.png", dpi=135)
        plt.close(fig)

    # 3. Sequential A+B sweep figure
    seq_df = pd.read_csv(syn_dir / "sequential_cme_sweep.csv")
    sub_rd = seq_df[(seq_df["input_type"] == "end_to_end_RD") & (seq_df["speed_regime"] == "same_400_400") & (seq_df["pa_overlap"] == "same_pa")]
    if len(sub_rd):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
        for m in ["F0", "F1-B", "F2-B", "F3-B", "F5-B", "F6-B", "F7-B"]:
            g_ba = sub_rd[sub_rd["estimator"] == m].groupby("b_over_a")[["cme_a_ret", "cme_a_coverage", "ab_same_track_merge"]].mean()
            axes[0].plot(g_ba.index, g_ba["cme_a_ret"], "o-", label=m)
            axes[1].plot(g_ba.index, g_ba["cme_a_coverage"], "o-", label=m)
            axes[2].plot(g_ba.index, g_ba["ab_same_track_merge"], "o-", label=m)
        axes[0].set(title="CME-A RET vs B/A", xlabel="B/A Ratio", ylabel="CME-A RET")
        axes[1].set(title="CME-A Coverage vs B/A", xlabel="B/A Ratio", ylabel="Coverage", ylim=(0.0, 1.05))
        axes[2].set(title="A/B Same-Track Merge Rate", xlabel="B/A Ratio", ylabel="Merge Rate", ylim=(-0.05, 1.05))
        axes[0].legend(fontsize=7.5, ncol=2)
        fig.suptitle("RET-D40-F Sequential CME A+B Sweep (End-to-End RD, Same PA=48°, 400/400 km/s)", fontsize=12)
        fig.savefig(fig_dir / "sequential_cme_sweep_summary.png", dpi=135)
        plt.close(fig)

    # 4. Six mechanism control animations via d40_review.export
    from experiments.ret_tracking.d40f_synthetic import build_d40f_control_scenario
    anim_modes = tuple(sel_modes[:4]) if len(sel_modes) else ("F0", "F3-B", "F5-B", "F6-B")
    for anim_name, kind_s, arg in SYN_ANIM_CONTROLS:
        folder = syn_dir / "animations" / anim_name
        if (folder / "tracking.gif").is_file() and (folder / "tracking_contact_01.png").is_file() and (folder / "target_manifest.csv").is_file():
            continue
        sc = build_sequential_ab_scenario(*arg) if kind_s == "seq" else build_d40f_control_scenario(arg)
        p_pol, v_pol, ts = sc["polar"], sc["polar_valid"], sc["times"]
        n_t = len(ts)
        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        files = []
        vmax = max(float(np.quantile(p_pol, 0.995)), 2.0)
        shared_g = {}
        is_fm = sc.get("is_first_mask")
        for i in range(n_t):
            win, _ = get_trailing_window_indices(ts, i, 6.0)
            res = compute_d40f_modes_at_t(
                p_pol, v_pol, RADIUS, ts, i, win, VELOCITY, 8.163,
                bool(is_fm[i]) if is_fm is not None else bool(i == 0), modes=anim_modes, _shared_geometry=shared_g,
            )
            fig, axes = plt.subplots(1, 1 + len(anim_modes), figsize=(4.3 * (1 + len(anim_modes)), 4.2), layout="constrained")
            axes[0].imshow(p_pol[i].T, origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=vmax)
            axes[0].set(title=f"Input Frame {i}", xlabel="Radius (px)", ylabel="PA (°)", ylim=(20, 100))
            for ax, m in zip(axes[1:], anim_modes):
                mm = res["modes"][m]
                ev = np.where(mm["valid"], mm["evidence"], np.nan)
                im = ax.imshow(ev, origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=vmax)
                ax.set(title=f"{m} RET", xlabel="Radius (px)", ylim=(20, 100))
            fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.78)
            fig.suptitle(f"{anim_name} | Frame {i:02d}")
            fp = frames_dir / f"Frame{i:02d}.png"
            fig.savefig(fp, dpi=80)
            plt.close(fig)
            files.append(fp)
        export(folder, files)
        pd.DataFrame(dict(frame=list(range(n_t)), file=[f.name for f in files])).to_csv(folder / "target_manifest.csv", index=False)
        print(f"[syn_anim] exported {anim_name} ({n_t} frames)", flush=True)


def _load_day_ctx(root: Path, day: str, sel_modes: list[str]) -> dict:
    loc = root / day
    d39 = D39Inputs(day)
    inp = load_inputs(day)
    est = {}
    all_keys = list(sel_modes)
    for m in sel_modes:
        with np.load(loc / m / "evidence.npz") as f:
            ev_d = {k: f[k] for k in f.files}
        fits = records(loc / m / "fits.jsonl.gz")
        decs = records(loc / m / "decisions.jsonl.gz")
        est[m] = dict(ev=ev_d, fits=fits, decs=decs, overlay=Overlay(decs, d39.utc))
    # Also attach archived D40-E E3 for comparison if present
    e3_dir = D40E_OUT / "v01" / day / "E3"
    if (e3_dir / "evidence.npz").is_file():
        with np.load(e3_dir / "evidence.npz") as f:
            ev_d = {k: f[k] for k in f.files}
        fits = records(e3_dir / "fits.jsonl.gz")
        decs = records(e3_dir / "decisions.jsonl.gz")
        est["D40E_E3"] = dict(ev=ev_d, fits=fits, decs=decs, overlay=Overlay(decs, d39.utc))
        all_keys.append("D40E_E3")

    rd_scale = float(np.quantile(np.abs(d39.rd[d39.valid]), 0.99))
    pre_scale = _quant(inp["polar"][0], 0.995)
    ret_scale = _quant(est["F0"]["ev"]["evidence"], 0.995)
    f0_pos = est["F0"]["ev"]["evidence"][est["F0"]["ev"]["evidence"] > 0]
    q_scale = float(np.quantile(f0_pos, 0.99)) if len(f0_pos) else 1.0
    return dict(d39=d39, inp=inp, est=est, keys=all_keys, scales=dict(rd_dns=rd_scale, pre_std=pre_scale, ret_score=ret_scale, q_scale=q_scale))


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


def render_focus_real(root: Path, sel_modes: list[str]) -> None:
    """Visualization D: 20101212 Pairs 038-041 comparisons + cross-date summary figure."""
    day = "20101212"
    ctx = _load_day_ctx(root, day, sel_modes)
    d39, inp, scales = ctx["d39"], ctx["inp"], ctx["scales"]
    pa, rad = inp["pa"], inp["radius_px"]
    cart_ul, cart_box = _cart_roi_masks(d39)
    out_fig = root / day / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    comp_modes = ctx["keys"]  # selected D40-F modes + D40E_E3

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

    for pair in (38, 39, 40, 41):
        i = int(np.flatnonzero(d39.pair == pair)[0])
        rd_rgb = C.rd_image(d39, i)
        n_c = len(comp_modes)
        fig, axes = plt.subplots(3, max(n_c, 3), figsize=(4.2 * max(n_c, 3), 12), layout="constrained")

        # Row 0: RD, ST0, and PA Sum + Gaussian fits overlay
        axes[0, 0].imshow(rd_rgb[::-1], origin="lower")
        _draw_cart_rois(axes[0, 0], cart_ul, cart_box)
        axes[0, 0].set(title="Canonical Signed RD", xticks=[], yticks=[])
        axes[0, 1].imshow(inp["polar"][0][i].T, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["pre_std"])
        axes[0, 1].set(title="Positive ST0 Input", ylim=(0, 180), xlabel="Radius", ylabel="PA (°)")
        _draw_polar_boxes(axes[0, 1])
        for m in comp_modes:
            y_m = ctx["est"][m]["ev"]["pa_time_sum"][i] if "pa_time_sum" in ctx["est"][m]["ev"] else np.where(ctx["est"][m]["ev"]["publication_valid"][i], np.nan_to_num(ctx["est"][m]["ev"]["evidence"][i]), 0.0).sum(axis=1)
            axes[0, 2].plot(pa, y_m, lw=1.3, label=m)
        axes[0, 2].set(title="PA-Sum Y(PA)", xlim=(0, 180), xlabel="PA (°)", ylabel="Y")
        axes[0, 2].legend(fontsize=7.5)
        for col_extra in range(3, axes.shape[1]):
            axes[0, col_extra].axis("off")

        # Row 1: Polar RET across comp_modes
        for col, m in enumerate(comp_modes):
            ev_d = ctx["est"][m]["ev"]
            im = axes[1, col].imshow(np.where(ev_d["publication_valid"][i], ev_d["evidence"][i], np.nan), origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
            axes[1, col].set(title=f"{m} RET", ylim=(0, 180), xlabel="Radius", ylabel="PA (°)")
            _draw_polar_boxes(axes[1, col])
        fig.colorbar(im, ax=axes[1, :len(comp_modes)].tolist(), shrink=0.75, label="RET")

        # Row 2: Causal tracking overlay across comp_modes
        for col, m in enumerate(comp_modes):
            ov = ctx["est"][m]["overlay"]
            rows_all = ov.rows(i, "H0", "O1", active=True)
            states = [(tid, "expired" if ov.expired.get(tid, 10**9) <= i else
                       "birth" if any(x["track"] == tid and x["state"] == "confirm" for x in ov.trace[i]["objects"]) else
                       "associated" if any(jj == i for jj, _ in z) else "unsupported")
                      for tid, z in sorted(rows_all.items())]
            age_q_arr = composite(rd_rgb, i, d39.utc, rows_all, lambda jj, kk, _m=m: get_cart_maps(_m, jj, kk), 0, scales["q_scale"])
            axes[2, col].imshow(np.asarray(labels(age_q_arr, states))[::-1], origin="lower")
            _draw_cart_rois(axes[2, col], cart_ul, cart_box)
            axes[2, col].set(title=f"{m} Age-Faded Q Tracks", xticks=[], yticks=[])

        fig.suptitle(_title(d39, i, "RET-D40-F Real-Data Comparison (Segmented vs F0 vs D40-E E3)"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_comparison.png", dpi=130)
        plt.close(fig)

    # Cross-date summary figure
    rdm = pd.read_csv(root / "real_data_metrics.csv")
    sub_td = rdm[rdm["scope"] == "target_day"]
    if len(sub_td):
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
        for ax, col_m, ttl in [
            (axes[0], "total_ret", "Target-Day Total RET"),
            (axes[1], "stationary_ctrl_ret", "Stationary Control Leakage"),
            (axes[2], "cont_over_birth", "Track Continuation / Birth Ratio"),
        ]:
            piv = sub_td.pivot(index="date", columns="mode", values=col_m)
            piv.plot(kind="bar", ax=ax)
            ax.set(title=ttl, xlabel="Date")
            ax.legend(fontsize=7, ncol=2)
        fig.suptitle("RET-D40-F Cross-Date Performance vs F0, D40-E (E3/E5), D40-D (D2), D40-B (S2)", fontsize=12)
        fig.savefig(root / "summary_cross_date.png", dpi=135)
        plt.close(fig)
    print(f"[figures] Pair 038-041 comparisons + cross-date summary saved", flush=True)


def render_animations(root: Path, day: str, sel_modes: list[str]) -> None:
    t0 = perf_counter()
    ctx = _load_day_ctx(root, day, sel_modes)
    d39, inp, scales = ctx["d39"], ctx["inp"], ctx["scales"]
    pa, rad = inp["pa"], inp["radius_px"]
    target = np.flatnonzero(inp["subset"] == "EVALUATION")
    cart_ul, cart_box = _cart_roi_masks(d39)
    comp_modes = ctx["keys"]
    loc = root / day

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

    def make_anim(folder: Path, indices: np.ndarray, topic: str, ylim=(0, 180)) -> None:
        if (folder / "tracking.gif").is_file() and (folder / "tracking_contact_01.png").is_file() and (folder / "target_manifest.csv").is_file():
            return
        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        files = []
        n_m = len(comp_modes)
        for i in indices:
            pair = int(d39.pair[i])
            f_out = frames_dir / f"Pair{pair:03d}.png"
            if f_out.is_file() and f_out.stat().st_size > 1024:
                files.append(f_out)
                continue
            if topic in ("segmented_static_comparison", "ret_comparison", "focused_upper_left", "focused_main_cme", "focused_stationary_leakage"):
                fig, axes = plt.subplots(1, n_m + 1, figsize=(4.0 * (n_m + 1), 4.3), layout="constrained")
                for ax, m in zip(axes[:n_m], comp_modes):
                    ev_d = ctx["est"][m]["ev"]
                    arr = ev_d["static"][i] if (topic == "segmented_static_comparison" and "static" in ev_d) else ev_d["evidence"][i]
                    val = np.where(ev_d["publication_valid"][i], arr, np.nan)
                    im = ax.imshow(val, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                    ax.set(title=f"{m}", ylim=ylim, xlabel="Radius")
                    if day == "20101212":
                        _draw_polar_boxes(ax)
                axes[n_m].imshow(C.rd_image(d39, i)[::-1], origin="lower")
                axes[n_m].set(title="Signed RD", xticks=[], yticks=[])
                fig.colorbar(im, ax=axes[:n_m].tolist(), shrink=0.78)
                fig.suptitle(_title(d39, i, topic.replace("_", " ").title()))
            elif topic == "segment_support_comparison":
                fig, axes = plt.subplots(1, len(sel_modes), figsize=(4.2 * len(sel_modes), 4.3), layout="constrained")
                if len(sel_modes) == 1:
                    axes = [axes]
                for ax, m in zip(axes, sel_modes):
                    ev_d = ctx["est"][m]["ev"]
                    ng = np.where(ev_d["publication_valid"][i] & (ev_d["evidence"][i] > RESIDUAL_EPS), ev_d["n_groups"][i], np.nan)
                    im = ax.imshow(ng, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=1.0, vmax=5.0)
                    ax.set(title=f"{m} n_groups (RET>{RESIDUAL_EPS:g})", ylim=(0, 180), xlabel="Radius")
                fig.colorbar(im, ax=list(axes), shrink=0.78, label="Segment groups")
                fig.suptitle(_title(d39, i, "Segment Group Count Support"))
            elif topic == "gaussian_fit_comparison":
                fig, axes = plt.subplots(1, n_m, figsize=(4.0 * n_m, 4.2), layout="constrained")
                y_max = 10.0
                for m in comp_modes:
                    ev_d = ctx["est"][m]["ev"]
                    y_s = ev_d["pa_time_sum"][i] if "pa_time_sum" in ev_d else np.where(ev_d["publication_valid"][i], np.nan_to_num(ev_d["evidence"][i]), 0.0).sum(axis=1)
                    if np.isfinite(y_s).any():
                        y_max = max(y_max, float(np.nanmax(y_s)) * 1.1)
                for ax, m in zip(axes, comp_modes):
                    pk, _, _, ids, pub = _q_at(ctx, m, i)
                    ev_d = ctx["est"][m]["ev"]
                    y_s = ev_d["pa_time_sum"][i] if "pa_time_sum" in ev_d else np.where(pub, np.nan_to_num(ev_d["evidence"][i]), 0.0).sum(axis=1)
                    mod = d29.model(pk, float(ctx["est"][m]["fits"][i]["background"]), y_s, pa)
                    ax.plot(pa, y_s, color="black", lw=1.0)
                    ax.plot(pa, mod["b"] + mod["g"].sum(0), "--", color="darkorange", lw=1.0)
                    for s_idx, g_s in enumerate(mod["g"]):
                        ax.plot(pa, g_s, lw=0.8, label=f"T{ids[s_idx]}" if ids[s_idx] > 0 else f"P{s_idx}")
                    ax.set(title=f"{m}: k={len(pk)}", xlim=(0, 360), ylim=(0, y_max))
                fig.suptitle(_title(d39, i, "Gaussian Fits"))
            elif topic == "rd_tracking_overlay_comparison":
                rd_rgb = C.rd_image(d39, i)
                fig, axes = plt.subplots(2, n_m, figsize=(4.0 * n_m, 7.6), layout="constrained")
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
                fig.suptitle(_title(d39, i, "Causal Tracking Overlay"))

            fig.savefig(f_out, dpi=80)
            plt.close(fig)
            files.append(f_out)

        export(folder, files)
        pd.DataFrame(dict(pair=d39.pair[indices], utc=d39.utc[indices], qc=d39.meta.qc.iloc[indices].to_numpy(), file=[f.name for f in files])).to_csv(folder / "target_manifest.csv", index=False)
        print(f"[anim] {day} {folder.name} ({len(files)} frames)", flush=True)

    for topic in FULL_ANIM_TOPICS:
        make_anim(loc / "animations" / topic, target, topic)
    if day == "20101212":
        focus_idx = np.flatnonzero(np.isin(d39.pair, range(33, 50)))
        for topic in FULL_ANIM_TOPICS:
            make_anim(loc / "focused_033_049" / topic, focus_idx, topic)
        make_anim(loc / "focused_upper_left", focus_idx, "focused_upper_left", ylim=(20, 80))
        make_anim(loc / "focused_main_cme", focus_idx, "focused_main_cme", ylim=(90, 150))
        make_anim(loc / "focused_stationary_leakage", target, "focused_stationary_leakage", ylim=(250, 290))
    print(f"[anim] {day} complete in {perf_counter() - t0:.1f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("viz_ab", "synthetic", "focus", "animate", "all"))
    p.add_argument("--date", choices=DAYS, default="20101212")
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    root = OUT / a.run_id
    cfg_path = root / "experiment_config.json"
    sel_modes = list(json.loads(cfg_path.read_text())["selected_modes"]) if cfg_path.is_file() else ["F0"]
    if a.stage in ("viz_ab", "all"):
        render_viz_ab(root)
    if a.stage in ("synthetic", "all"):
        render_synthetic_figures_and_anims(root, sel_modes)
    if a.stage in ("focus", "all"):
        render_focus_real(root, sel_modes)
    if a.stage == "animate":
        render_animations(root, a.date, sel_modes)
    elif a.stage == "all":
        for d in DAYS:
            render_animations(root, d, sel_modes)


if __name__ == "__main__":
    main()
