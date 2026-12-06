"""Visualizations A-E, synthetic role-control comparisons, and 5 target-day animation topics for RET-D40-I."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d29_gaussian as d29
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d33_inputs import records
from experiments.ret_tracking.d39_accumulate import owned
from experiments.ret_tracking.d40_overlay import Overlay, age_factor, composite, labels, track_color
from experiments.ret_tracking.d40_review import export
from experiments.ret_tracking.d40b_pipeline import DAYS, load_inputs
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
from experiments.ret_tracking.d40g_polarity import compute_correspondence_sequence
from experiments.ret_tracking.d40g_synthetic import build_d40g_physical_scenario
from experiments.ret_tracking.d40h_pipeline import OUT as D40H_OUT_PARENT, _build_chain
from experiments.ret_tracking.d40i_pipeline import OUT
from experiments.ret_tracking.d40i_roles import ALL_VERIFIERS, compute_base_positive_and_verifiers_at_t, derive_role_separated_modes
from experiments.ret_tracking.d40i_synthetic import build_d40i_role_control_scenario
from experiments.ret_tracking.run_d22_online_ret import VELOCITY
from experiments.ret_tracking.run_d39 import Inputs as D39Inputs

D40H_OUT = D40H_OUT_PARENT / "v01"

FULL_ANIM_TOPICS = (
    "positive_joint_separation",
    "joint_verification_fraction",
    "hypothesis_quadrant_comparison",
    "role_separated_ret_comparison",
    "rd_tracking_overlay_comparison",
)

SYN_ANIM_CONTROLS = (
    "phys_01_narrow_translating",
    "i_ctrl_02_outward_cme_temp_zero_neg",
    "i_ctrl_05_strong_stat_pos_weak_pos_joint",
    "i_ctrl_06_hist_joint_no_cur_pos",
)


def _get_stage3_modes(root: Path) -> list[str]:
    cand = root / "candidate_selection.csv"
    if cand.is_file():
        df = pd.read_csv(cand)
        sel = df[df["selected_for_stage3"]]["mode"].tolist()
        return ["I0"] + [m for m in sel if m != "I0"][:3]
    return ["I0"] + [p.name for p in sorted((root / "20101212").iterdir()) if p.is_dir() and p.name != "I0" and (p / "evidence.npz").is_file()][:3]


def _load_day_context(root: Path, day: str, modes: tuple[str, ...]) -> dict:
    loc = root / day
    d39 = D39Inputs(day)
    inp = load_inputs(day)
    chain_ok, prev_idx = _build_chain(day, len(inp["pair"]), inp["pair"])
    est = {}
    for m in modes:
        mdir = loc / m
        if not (mdir / "evidence.npz").is_file():
            continue
        with np.load(mdir / "evidence.npz") as f:
            ev_d = {k: f[k] for k in f.files}
        if (mdir / "role_layers.npz").is_file():
            with np.load(mdir / "role_layers.npz") as lf:
                ev_d.update({k: lf[k] for k in lf.files})
        fits = records(mdir / "fits.jsonl.gz") if (mdir / "fits.jsonl.gz").is_file() else None
        decs = records(mdir / "decisions.jsonl.gz") if (mdir / "decisions.jsonl.gz").is_file() else None
        est[m] = dict(ev=ev_d, fits=fits, decs=decs, overlay=Overlay(decs, d39.utc) if decs is not None else None)

    for lbl, cdir in (
        ("D40H_PN_min_S2", D40H_OUT / day / "PN_min_S2"),
        ("D40H_PN_mean_S3sep", D40H_OUT / day / "PN_mean_S3sep"),
        ("D40E_E3", D40E_OUT / "v01" / day / "E3"),
        ("D40E_E5", D40E_OUT / "v01" / day / "E5"),
    ):
        if (cdir / "evidence.npz").is_file() and (day == "20101212" or lbl.startswith("D40H_")):
            with np.load(cdir / "evidence.npz") as f:
                ev_d = {k: f[k] for k in f.files}
            fits = records(cdir / "fits.jsonl.gz") if (cdir / "fits.jsonl.gz").is_file() else None
            decs = records(cdir / "decisions.jsonl.gz") if (cdir / "decisions.jsonl.gz").is_file() else None
            est[lbl] = dict(ev=ev_d, fits=fits, decs=decs, overlay=Overlay(decs, d39.utc) if decs is not None else None)

    ret_scale = max(_quant(est["I0"]["ev"]["evidence"], 0.995), 2.5)
    i0_pos = est["I0"]["ev"]["evidence"][est["I0"]["ev"]["evidence"] > 0]
    q_scale = float(np.quantile(i0_pos, 0.99)) if len(i0_pos) else 1.0
    return dict(d39=d39, inp=inp, chain_ok=chain_ok, prev_idx=prev_idx, est=est, scales=dict(ret_score=ret_scale, q_scale=q_scale))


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
    """Visualizations A-E and Cross-Date Stage 3 Summary."""
    day = "20101212"
    fig_dir = root / day / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    modes = tuple(_get_stage3_modes(root))
    ctx = _load_day_context(root, day, modes)
    inp, d39, scales = ctx["inp"], ctx["d39"], ctx["scales"]
    pa, rad, pairs = inp["pa"], inp["radius_px"], inp["pair"]
    i38 = int(np.flatnonzero(pairs == 38)[0])
    cart_ul, cart_box = _cart_roi_masks(d39)

    prim_vn = next((m.split("__", 1)[1] for m in modes if "__" in m), "PN_min_S2")
    tag = prim_vn.lower()
    with np.load(fig_dir / "pair038_i0_to_i4_arrays.npz") as va:
        vmax_ret = scales["ret_score"]
        # Viz A: Separate Positive and Joint Evidence (8 panels)
        fig, axes = plt.subplots(2, 4, figsize=(19.5, 8.2), layout="constrained")
        axes[0, 0].imshow(C.rd_image(d39, i38)[::-1], origin="lower")
        axes[0, 0].set(title="Pair 038 Signed RD", xticks=[], yticks=[])
        p_panels = [
            (axes[0, 1], va["i0_o_p"], "Positive Outward O_P (std/sqrt(Neff))", "magma", 0.0, 12.0),
            (axes[0, 2], va["i0_b_p"], "Positive Max Static B_P (std/sqrt(Neff))", "magma", 0.0, 12.0),
            (axes[0, 3], np.maximum(va["i0_s_p"], 0.0), "Positive Signed S_P>0 [I0] (RET)", "magma", 0.0, vmax_ret),
            (axes[1, 0], va[f"{tag}__o_j"], f"Joint Outward O_J ({prim_vn})", "magma", 0.0, 12.0),
            (axes[1, 1], va[f"{tag}__b_j"], f"Joint Static B_J ({prim_vn})", "magma", 0.0, 12.0),
            (axes[1, 2], np.maximum(va[f"{tag}__s_j"], 0.0), f"Joint Signed S_J>0 ({prim_vn})", "magma", 0.0, vmax_ret),
            (axes[1, 3], va[f"{tag}__q_j"], f"Dimensionless q_J = max(0,S_J)/O_J [0..1]", "viridis", 0.0, 1.0),
        ]
        for ax, arr, ttl, cm, v0, v1 in p_panels:
            im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cm, vmin=v0, vmax=v1)
            ax.set(title=ttl, ylim=(0, 180), xlabel="Radius (px)")
            _draw_polar_boxes(ax)
            fig.colorbar(im, ax=ax, shrink=0.82)
        axes[1, 0].set_ylabel("PA (deg)")
        fig.suptitle(f"RET-D40-I Viz A | Separate Positive & Joint Evidence + Dimensionless Fraction q_J ({prim_vn})", fontsize=12)
        fig.savefig(fig_dir / "viz_a_separate_pos_and_joint.png", dpi=135)
        plt.close(fig)

        # Viz B: Role-Separated Final Evidence (I0, I1, I2, I3, I4, D40-H joint, D40-E E3)
        b_cards = [
            ("I0 (Original Pos)", va["i0_ev"]),
            (f"I1 ({prim_vn} vel-only)", va[f"{tag}__i1_ev"]),
            (f"I2 ({prim_vn} union)", va[f"{tag}__i2_ev"]),
            (f"I3 ({prim_vn} O_P*q_J)", va[f"{tag}__i3_ev"]),
            (f"I4 ({prim_vn} max(E_P,O_P*q_J))", va[f"{tag}__i4_ev"]),
            (f"D40-H {prim_vn}", va[f"{tag}__d40h_ev"]),
            ("D40-E E3 (archived)", np.where(ctx["est"]["D40E_E3"]["ev"]["publication_valid"][i38], ctx["est"]["D40E_E3"]["ev"]["evidence"][i38], np.nan)),
        ]
        fig, axes = plt.subplots(2, 4, figsize=(19.5, 8.2), layout="constrained")
        for ax, (ttl, arr) in zip(axes.ravel()[:7], b_cards):
            im_b = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=vmax_ret)
            ax.set(title=ttl, ylim=(0, 180), xlabel="Radius (px)")
            _draw_polar_boxes(ax)
        axes.ravel()[7].imshow(C.rd_image(d39, i38)[::-1], origin="lower")
        axes.ravel()[7].set(title="Signed RD", xticks=[], yticks=[])
        fig.colorbar(im_b, ax=axes.ravel()[:7].tolist(), shrink=0.78, label="RET evidence magnitude")
        fig.suptitle("RET-D40-I Viz B | Role-Separated RET Evidence Comparison (Pair 038)", fontsize=12)
        fig.savefig(fig_dir / "viz_b_role_separated_i0_to_i4.png", dpi=135)
        plt.close(fig)

        # Viz C: Four-Quadrant Spatial Maps (Q1..Q4 + J_unavail) across all 3 verifiers
        cmap_q = mcolors.ListedColormap(["#7f7f7f", "#2ca02c", "#1f77b4", "#e0e0e0", "#ff7f0e"])
        norm_q = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap_q.N)
        fig, axes = plt.subplots(1, 4, figsize=(19.5, 4.4), layout="constrained")
        for ax, vn in zip(axes[:3], ALL_VERIFIERS):
            qd = va[f"{vn.lower()}__quad"].astype(float)
            qd[qd < 0] = np.nan
            im_q = ax.imshow(qd, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cmap_q, norm=norm_q)
            ax.set(title=f"{vn}: 4-Quadrant Map", ylim=(0, 180), xlabel="Radius (px)")
            _draw_polar_boxes(ax)
        axes[0].set_ylabel("PA (deg)")
        cbar = fig.colorbar(im_q, ax=axes[:3].tolist(), ticks=[0, 1, 2, 3, 4], shrink=0.82)
        cbar.ax.set_yticklabels(["J_unavail", "Q1 Both", "Q2 Joint-only", "Q3 Neither", "Q4 Pos-only"])

        # Panel 4: Quantitative bar chart from hypothesis_quadrant_audit.csv (Synthetic moving CME vs Stationary vs Real)
        qdf = pd.read_csv(root / "hypothesis_quadrant_audit.csv")
        q_real = qdf[(qdf.get("domain", pd.Series("synthetic", index=qdf.index)) == "real") & (qdf["verifier"] == prim_vn) & (qdf["target"] == True)]
        if len(q_real):
            piv_q = q_real.groupby("quadrant")[["i4_ret", "stationary_ctrl_ret"]].sum()
            piv_q.plot(kind="bar", ax=axes[3])
            axes[3].set(title=f"3-Day Target Real RET by Quadrant ({prim_vn})", ylabel="Total RET")
            axes[3].tick_params(axis="x", rotation=25)
        fig.suptitle("RET-D40-I Viz C | Four-Quadrant Classification (Q1 Both, Q2 Joint-Only, Q3 Neither, Q4 Pos-Only, J_unavail)", fontsize=12)
        fig.savefig(fig_dir / "viz_c_four_quadrant_maps.png", dpi=135)
        plt.close(fig)

        # Viz D: Velocity Comparison (v_I0, v_J, v_I4, q_J at v_I0)
        fig, axes = plt.subplots(1, 4, figsize=(19.0, 4.3), layout="constrained")
        ev4_m = va[f"{tag}__i4_ev"] > 0.05
        ev0_m = va["i0_ev"] > 0.05
        v_panels = [
            (axes[0], np.where(ev0_m, va["i0_vel"], np.nan), "Original Positive v_I0 (km/s)", "turbo", 100, 1200),
            (axes[1], np.where(ev4_m, va[f"{tag}__v_j"], np.nan), f"Joint Winning v_J ({prim_vn})", "turbo", 100, 1200),
            (axes[2], np.where(ev4_m, va[f"{tag}__i4_vel"], np.nan), f"Final I4 Winning v_I4 ({prim_vn})", "turbo", 100, 1200),
            (axes[3], np.where(ev0_m, va[f"{tag}__q_j_at_i0"], np.nan), f"q_J(v_I0) at Pos-Selected v", "viridis", 0.0, 1.0),
        ]
        for ax, arr, ttl, cm, v0, v1 in v_panels:
            im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cm, vmin=v0, vmax=v1)
            ax.set(title=ttl, ylim=(0, 180), xlabel="Radius (px)")
            _draw_polar_boxes(ax)
            fig.colorbar(im, ax=ax, shrink=0.82)
        axes[0].set_ylabel("PA (deg)")
        fig.suptitle("RET-D40-I Viz D | Winning Velocity & Cross-Role Verification Fraction on Pair 038", fontsize=12)
        fig.savefig(fig_dir / "viz_d_velocity_comparison.png", dpi=135)
        plt.close(fig)

        # Viz E: Critical Amplification Audit (S_J, q_J, O_P, Restored I4-I0, synthetic & real weak-O_J false evidence)
        fig, axes = plt.subplots(1, 5, figsize=(21.0, 4.2), layout="constrained")
        amp_panels = [
            (axes[0], np.maximum(va[f"{tag}__s_j"], 0.0), f"Joint Residual S_J>0 ({prim_vn})", "magma", 0.0, vmax_ret),
            (axes[1], va[f"{tag}__q_j"], "Relative Fraction q_J [0..1]", "viridis", 0.0, 1.0),
            (axes[2], va[f"{tag}__o_p_at_i4"], "Positive Magnitude O_P(v_I4)", "magma", 0.0, 14.0),
            (axes[3], va[f"{tag}__restored"], "Restored Delta = I4 - I0", "magma", 0.0, vmax_ret),
        ]
        for ax, arr, ttl, cm, v0, v1 in amp_panels:
            im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cm, vmin=v0, vmax=v1)
            ax.set(title=ttl, ylim=(0, 180), xlabel="Radius (px)")
            _draw_polar_boxes(ax)
            fig.colorbar(im, ax=ax, shrink=0.80)
        adf = pd.read_csv(root / "joint_amplification_audit.csv")
        sub_a = adf[(adf["verifier"] == prim_vn) & (adf["domain"] == "synthetic")].groupby("amp_bin")[["total_restored_ret", "false_restored_ret"]].sum()
        if len(sub_a):
            sub_a.plot(kind="bar", ax=axes[4])
            axes[4].set(title="Syn Amplification (Restored vs False)", ylabel="Total RET")
            axes[4].tick_params(axis="x", rotation=25)
        fig.suptitle(f"RET-D40-I Viz E | Critical Amplification Audit ({prim_vn}: Weak Joint Residual x Large O_P)", fontsize=12)
        fig.savefig(fig_dir / "viz_e_amplification_audit.png", dpi=135)
        plt.close(fig)

    # Focused Pair 038 Gaussian + Track Contours comparison + Cross-Date Stage 3 Summary
    comp_modes = [m for m in (list(modes) + ["D40H_PN_min_S2", "D40H_PN_mean_S3sep", "D40E_E3"]) if m in ctx["est"] and ctx["est"][m]["fits"] is not None]
    fig, axes = plt.subplots(2, len(comp_modes), figsize=(3.4 * len(comp_modes), 6.6), layout="constrained")
    rd_rgb = C.rd_image(d39, i38)
    y_max = max(80.0, max(float(np.nanmax(ctx["est"][m]["ev"]["pa_time_sum"][i38])) * 1.1 for m in comp_modes if "pa_time_sum" in ctx["est"][m]["ev"]))
    for col, m in enumerate(comp_modes):
        pk, _, _, _, pub = _q_at(ctx, m, i38)
        ev_d = ctx["est"][m]["ev"]
        y_s = ev_d["pa_time_sum"][i38] if "pa_time_sum" in ev_d else np.where(pub, np.nan_to_num(ev_d["evidence"][i38]), 0.0).sum(1)
        mod = d29.model(pk, float(ctx["est"][m]["fits"][i38]["background"]), y_s, pa)
        axes[0, col].plot(pa, y_s, color="black", lw=1.0)
        axes[0, col].plot(pa, mod["b"] + mod["g"].sum(0), "--", color="darkorange", lw=1.0)
        for g_s in mod["g"]:
            axes[0, col].plot(pa, g_s, lw=0.8)
        axes[0, col].set(title=f"{m} (k={len(pk)})", xlim=(0, 180), ylim=(0, y_max), xlabel="PA (deg)")

        ov = ctx["est"][m]["overlay"]
        rows_all = ov.rows(i38, "H0", "O1", active=True)
        axes[1, col].imshow(rd_rgb[::-1], origin="lower")
        for tid, z_list in rows_all.items():
            col_t = track_color(tid) / 255.0
            for jj, kk in z_list:
                al = float(age_factor((int(d39.utc[i38]) - int(d39.utc[jj])) / 1e9))
                pk_j, _, q_j, _, pub_j = _q_at(ctx, m, jj)
                if kk < len(pk_j):
                    _contours(axes[1, col], _polar_to_cart(d39, jj, q_j[kk], pub_j), scales["q_scale"], color=col_t, alpha=al)
        _draw_cart_rois(axes[1, col], cart_ul, cart_box)
        axes[1, col].set(title="Track Q Contours", xticks=[], yticks=[])
    fig.suptitle("RET-D40-I | Pair 038 F3 Gaussian Fits & Causal Track Contours", fontsize=12)
    fig.savefig(fig_dir / "pair038_gaussians_and_tracks.png", dpi=135)
    plt.close(fig)

    rdm = pd.read_csv(root / "real_data_metrics.csv")
    t_rdm = rdm[(rdm["scope"] == "target_day") & (rdm["mode"].isin(list(modes) + ["D40H_PN_min_S2", "D40H_PN_mean_S3sep"]))]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.8), layout="constrained")
    order = [m for m in list(modes) + ["D40H_PN_min_S2", "D40H_PN_mean_S3sep"] if m in t_rdm["mode"].unique()]
    for ax, col, ttl in (
        (axes[0], "stationary_ctrl_ret", "Target-Day Stationary Control RET"),
        (axes[1], "confirmed_tracks", "Confirmed Tracks per Target Day"),
        (axes[2], "cont_over_birth", "Continuation / Birth Ratio"),
    ):
        piv = t_rdm.pivot(index="mode", columns="date", values=col).reindex(order)
        piv.plot(kind="bar", ax=ax)
        ax.set(title=ttl, xlabel="Mode")
        ax.tick_params(axis="x", rotation=25)
    fig.suptitle("RET-D40-I Cross-Date Real Target-Day Role-Separated Summary", fontsize=12)
    fig.savefig(fig_dir / "cross_date_stage3_summary.png", dpi=135)
    plt.close(fig)
    print(f"[figures] Viz A-E & Pair 038 tracking saved to {fig_dir}", flush=True)


def render_synthetic_figures_and_anims(root: Path) -> None:
    syn_dir = root / "synthetic"
    fig_dir = syn_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    modes = tuple(_get_stage3_modes(root))

    with np.load(syn_dir / "synthetic_rep_viz.npz") as rz:
        rad = rz["radius"]
        row_specs = [
            ("phys_01_narrow_translating", "Phys 01 Narrow CME"),
            ("i_ctrl_02_outward_cme_temp_zero_neg", "Ctrl 02 Temp Zero Neg CME"),
            ("i_ctrl_05_strong_stat_pos_weak_pos_joint", "Ctrl 05 Strong Stat + Weak Joint"),
            ("i_ctrl_06_hist_joint_no_cur_pos", "Ctrl 06 Hist Joint No Cur Pos"),
            ("adv_03_alt_stat_two_radii", "Adv 03 Alt Stat Peaks"),
            ("phys_17_shared_noise_only", "Phys 17 Shared Noise"),
        ]
        cols = [("p", "Input P"), ("n", "Input N"), ("i0", "I0 (Pos)")]
        for m in modes[1:]:
            cols.append((m.lower(), m))
        cols.append(("d40h__pn_min_s2", "D40H PN_min_S2"))
        fig, axes = plt.subplots(len(row_specs), len(cols), figsize=(3.2 * len(cols), 2.5 * len(row_specs)), layout="constrained")
        for r_ix, (sname, sttl) in enumerate(row_specs):
            for c_ix, (ck, cttl) in enumerate(cols):
                key = f"{sname}__{ck}"
                arr = rz[key] if key in rz else np.zeros((360, len(rad)), dtype=np.float32)
                im = axes[r_ix, c_ix].imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=6.0)
                if r_ix == 0:
                    axes[r_ix, c_ix].set_title(cttl, fontsize=9)
                if c_ix == 0:
                    axes[r_ix, c_ix].set_ylabel(sttl + "\nPA", fontsize=8)
                axes[r_ix, c_ix].set_ylim(20, 110)
        fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.72)
        fig.suptitle("RET-D40-I Synthetic Role-Separation Controls & Amplification Traps", fontsize=12)
        fig.savefig(fig_dir / "syn_role_controls_grid.png", dpi=135)
        plt.close(fig)

    # Synthetic 12-frame animations
    for sname in SYN_ANIM_CONTROLS:
        folder = syn_dir / "animations" / sname
        if (folder / "tracking.gif").is_file() and (folder / "tracking_contact_01.png").is_file() and (folder / "target_manifest.csv").is_file():
            continue
        sc = build_d40i_role_control_scenario(sname) if sname.startswith("i_ctrl_") else build_d40g_physical_scenario(sname)
        rd_seq = sc["rd_polar"]
        n_t = rd_seq.shape[0]
        p_pos, p_neg, p_abs, p_val = sc["polar"][0], sc["polar"][1], sc["polar"][2], sc["polar_valid"]
        ts, chain_ok, first_mask = sc["times"], sc["chain_ok"], sc["first_mask"]
        prev_idx = sc.get("prev_idx", np.arange(n_t, dtype=np.int32) - 1)
        c_fld, c_val, _, _, _ = compute_correspondence_sequence(p_pos, p_neg, p_val, chain_ok)
        need_v = tuple(sorted({m.split("__", 1)[1] for m in modes if "__" in m})) or ALL_VERIFIERS

        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for i in range(n_t):
            win, _ = get_trailing_window_indices(ts, i, 6.0)
            bun = compute_base_positive_and_verifiers_at_t(p_pos, p_neg, p_abs, p_val, c_fld, c_val, RADIUS, ts, chain_ok, prev_idx, i, win, VELOCITY, RSUN, bool(first_mask[i]), verifiers=need_v, compute_matched_pos=False)
            pv = {vn: derive_role_separated_modes(bun, p_val[i], VELOCITY, vn) for vn in need_v}
            fig, axes = plt.subplots(1, 1 + len(modes), figsize=(3.8 * (1 + len(modes)), 4.0), layout="constrained")
            axes[0].imshow(rd_seq[i], origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="RdBu_r", vmin=-15, vmax=15)
            axes[0].set(title=f"Signed RD f={i}", ylim=(20, 110), xlabel="Radius", ylabel="PA (deg)")
            for ix, m in enumerate(modes):
                if m == "I0":
                    d = pv[need_v[0]]["I0"]
                else:
                    rm, vn = m.split("__", 1)
                    d = pv[vn][rm]
                im = axes[1 + ix].imshow(np.where(d["valid"], d["evidence"], np.nan), origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=6.0)
                axes[1 + ix].set(title=m, ylim=(20, 110), xlabel="Radius")
            fig.colorbar(im, ax=axes[1:].tolist(), shrink=0.8)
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
    pa, rad = inp["pa"], inp["radius_px"]
    cart_ul, cart_box = _cart_roi_masks(d39)
    indices = np.asarray(indices_list, dtype=int)
    frames_dir = folder / "frames"
    frames_dir.mkdir(parents=True, exist_ok=True)
    files = []
    prim_m = next((m for m in modes if m != "I0"), modes[0])
    d40h_ref = f"D40H_{prim_m.split('__', 1)[1]}" if "__" in prim_m else "D40H_PN_min_S2"
    cmap_q = mcolors.ListedColormap(["#7f7f7f", "#2ca02c", "#1f77b4", "#e0e0e0", "#ff7f0e"])
    norm_q = mcolors.BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap_q.N)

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

        ev_i0 = ctx["est"]["I0"]["ev"]
        ev_p = ctx["est"][prim_m]["ev"]
        pub0 = ev_i0["publication_valid"][i]
        pubp = ev_p["publication_valid"][i]

        if topic == "positive_joint_separation":
            fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.1), layout="constrained")
            p0 = np.where(pub0, ev_i0["evidence"][i], np.nan)
            pj = np.where(pubp, ev_p["joint_supported_evidence"][i], np.nan)
            pd_r = np.where(pubp, ev_p["restored_delta"][i], np.nan)
            dh = np.where(ctx["est"][d40h_ref]["ev"]["publication_valid"][i], ctx["est"][d40h_ref]["ev"]["evidence"][i], np.nan) if d40h_ref in ctx["est"] else pj
            for ax, arr, ttl in ((axes[0], p0, "I0 Authoritative Pos"), (axes[1], pj, f"I3 O_P*q_J ({prim_m})"), (axes[2], pd_r, "Restored I4-I0"), (axes[3], dh, d40h_ref)):
                im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                ax.set(title=ttl, ylim=(0, 180), xlabel="Radius")
                if day == "20101212":
                    _draw_polar_boxes(ax)
            axes[4].imshow(C.rd_image(d39, i)[::-1], origin="lower")
            axes[4].set(title="Signed RD", xticks=[], yticks=[])
            fig.colorbar(im, ax=axes[:4].tolist(), shrink=0.78)
            fig.suptitle(_title(d39, i, "Positive vs Joint Separation"))

        elif topic == "joint_verification_fraction":
            fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.1), layout="constrained")
            qj = np.where(pubp, ev_p["q_j"][i], np.nan)
            im_q = axes[0].imshow(qj, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
            axes[0].set(title=f"q_J [0..1] ({prim_m})", ylim=(0, 180), xlabel="Radius")
            fig.colorbar(im_q, ax=axes[0], shrink=0.78)
            for ax, arr, ttl in (
                (axes[1], np.where(pub0, ev_i0["evidence"][i], np.nan), "I0 Pos RET"),
                (axes[2], np.where(pubp, ev_p["joint_supported_evidence"][i], np.nan), "I3 O_P*q_J"),
                (axes[3], np.where(pubp, ev_p["evidence"][i], np.nan), prim_m),
            ):
                im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                ax.set(title=ttl, ylim=(0, 180), xlabel="Radius")
                if day == "20101212":
                    _draw_polar_boxes(ax)
            axes[4].imshow(C.rd_image(d39, i)[::-1], origin="lower")
            axes[4].set(title="Signed RD", xticks=[], yticks=[])
            fig.colorbar(im, ax=axes[1:4].tolist(), shrink=0.78)
            fig.suptitle(_title(d39, i, "Dimensionless Joint Verification Fraction"))

        elif topic == "hypothesis_quadrant_comparison":
            fig, axes = plt.subplots(1, 5, figsize=(19.5, 4.1), layout="constrained")
            qd = ev_p["quadrant"][i].astype(float)
            qd[qd < 0] = np.nan
            im_q = axes[0].imshow(qd, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cmap_q, norm=norm_q)
            axes[0].set(title=f"Quadrant ({prim_m})", ylim=(0, 180), xlabel="Radius")
            fig.colorbar(im_q, ax=axes[0], ticks=[0, 1, 2, 3, 4], shrink=0.78)
            for ax, arr, ttl in (
                (axes[1], np.where(pub0, ev_i0["evidence"][i], np.nan), "I0"),
                (axes[2], np.where(pubp, ev_p["evidence"][i], np.nan), prim_m),
                (axes[3], np.where(pubp, ev_p["restored_delta"][i], np.nan), "Q2 Restored"),
            ):
                im = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                ax.set(title=ttl, ylim=(0, 180), xlabel="Radius")
                if day == "20101212":
                    _draw_polar_boxes(ax)
            axes[4].imshow(C.rd_image(d39, i)[::-1], origin="lower")
            axes[4].set(title="Signed RD", xticks=[], yticks=[])
            fig.colorbar(im, ax=axes[1:4].tolist(), shrink=0.78)
            fig.suptitle(_title(d39, i, "Hypothesis Quadrant Comparison"))

        elif topic == "role_separated_ret_comparison":
            comp = list(modes) + ([d40h_ref] if d40h_ref in ctx["est"] else [])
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
            fig.suptitle(_title(d39, i, "Role-Separated RET Comparison"))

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
        render_viz_abcde(root)
    if a.stage in ("synthetic", "all"):
        render_synthetic_figures_and_anims(root)
    if a.stage in ("animations", "all"):
        render_all_animations(root, workers=a.workers)


if __name__ == "__main__":
    main()
