"""Visualizations A-E, synthetic figures, and target-day / focused animations for RET-D40-D."""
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
from experiments.ret_tracking.d40c_figures import (
    C,
    _cart_roi_masks,
    _contours,
    _draw_cart_rois,
    _draw_polar_boxes,
    _polar_to_cart,
    _quant,
    _ray,
    _title,
)
from experiments.ret_tracking.d40d_pipeline import OUT
from experiments.ret_tracking.d40d_static import EVIDENCE_MODES, RESIDUAL_EPS
from experiments.ret_tracking.run_d39 import Inputs as D39Inputs

FULL_ANIM_TOPICS = (
    "support_gated_ret_comparison",
    "velocity_support_comparison",
    "evidence_participation_comparison",
    "local_relaxation_comparison",
    "motion_onset_separation",
    "gaussian_fit_comparison",
    "rd_tracking_overlay_comparison",
)


def _load_day_context(root: Path, day: str) -> dict:
    loc = root / day
    d39 = D39Inputs(day)
    inp = load_inputs(day)
    est = {}
    for m in EVIDENCE_MODES:
        with np.load(loc / m / "evidence.npz") as f:
            ev_data = {k: f[k] for k in f.files}
        fits = records(loc / m / "fits.jsonl.gz")
        decs = records(loc / m / "decisions.jsonl.gz")
        ov = Overlay(decs, d39.utc)
        est[m] = dict(ev=ev_data, fits=fits, decs=decs, overlay=ov)
    with np.load(loc / "onset_diagnostics.npz") as f:
        ons = {k: f[k] for k in f.files}

    if day == "20101212":
        keep = [int(np.flatnonzero(d39.pair == p)[0]) for p in (38, 39, 40, 41)]
        rd_scale = float(np.quantile(np.abs(d39.rd[d39.valid]), 0.99))
        pre_scale = _quant(inp["polar"][0][keep], 0.995)
        ret_scale = _quant(np.stack([est[m]["ev"]["evidence"][keep] for m in EVIDENCE_MODES]), 0.995)
        d0_pos = est["D0"]["ev"]["evidence"][est["D0"]["ev"]["evidence"] > 0]
        q_scale = float(np.quantile(d0_pos, 0.99)) if len(d0_pos) else 1.0
    else:
        rd_scale = float(np.quantile(np.abs(d39.rd[d39.valid]), 0.99))
        pre_scale = _quant(inp["polar"][0], 0.995)
        ret_scale = _quant(est["D0"]["ev"]["evidence"], 0.995)
        d0_pos = est["D0"]["ev"]["evidence"][est["D0"]["ev"]["evidence"] > 0]
        q_scale = float(np.quantile(d0_pos, 0.99)) if len(d0_pos) else 1.0

    scales = dict(rd_dns=rd_scale, pre_std=pre_scale, ret_score=ret_scale, q_scale=q_scale)
    return dict(d39=d39, inp=inp, est=est, ons=ons, scales=scales)


def _q_components_at(ctx: dict, m: str, i: int):
    e = ctx["est"][m]
    ev_d = e["ev"]
    pub = ev_d["publication_valid"][i]
    ev = np.where(pub, np.nan_to_num(ev_d["evidence"][i], nan=0.0), 0.0)
    fit = e["fits"][i]
    params = np.asarray(fit["parameters"], dtype=float).reshape(-1, 3)
    keep = np.asarray(fit["keep"], dtype=bool)
    pk = params[keep]
    w, bg, un = partition(pk, float(fit["background"]), ev_d["pa_time_sum"][i], ctx["inp"]["pa"])
    q_pol = w[:, :, None] * ev
    ids = np.asarray(e["decs"][i]["ids"], dtype=int)
    return pk, w, bg, un, q_pol, ids, pub


def render_focused_figures(root: Path) -> None:
    day = "20101212"
    loc = root / day
    out_fig = loc / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    ctx = _load_day_context(root, day)
    d39, inp, ons, scales = ctx["d39"], ctx["inp"], ctx["ons"], ctx["scales"]
    (loc / "display_scales.json").write_text(json.dumps(scales, indent=2) + "\n")
    cart_ul, cart_box = _cart_roi_masks(d39)
    pa, rad = inp["pa"], inp["radius_px"]
    i38 = int(np.flatnonzero(d39.pair == 38)[0])

    # Visualization A: Pair 038 PA51, R=47.125 all 100 velocity hypotheses
    df_h = pd.read_csv(root / "hypothesis_support_audit.csv")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    v = df_h["velocity"].to_numpy()
    axes[0, 0].plot(v, df_h["outward"], lw=1.6, label="Outward O(v)", color="#27ae60")
    axes[0, 0].plot(v, df_h["Bmax"], lw=1.6, label="Max Static B0(v)", color="#c0392b")
    axes[0, 0].plot(v, df_h["coeff_d1"] * df_h["Bmax"], "--", lw=1.3, label="D1: (1-0.5η) B0", color="#e67e22")
    axes[0, 0].axvline(300.0, color="blue", ls=":", lw=1.2, label="300 km/s (N_valid=4)")
    axes[0, 0].set(title="Outward vs Original & Relaxed Static Across Velocities", xlabel="Velocity (km/s)", ylabel="Score (RET units)")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(v, df_h["n_valid"], "o-", ms=2.5, label="N_valid (geometric valid)")
    axes[0, 1].plot(v, df_h["n_eff"], "-", lw=1.4, label="N_eff")
    axes[0, 1].plot(v, df_h["n_pos"], "--", lw=1.3, label="N_pos (>0)")
    axes[0, 1].plot(v, df_h["n_signal"], "-", lw=1.6, color="#8e44ad", label="N_signal (participation)")
    axes[0, 1].axhline(2.0, color="gray", ls=":", lw=0.9, label="D2 gate (N_valid>=2)")
    axes[0, 1].axhline(3.0, color="black", ls=":", lw=0.9, label="D3 gate (N_valid>=3)")
    axes[0, 1].axvline(300.0, color="blue", ls=":", lw=1.2)
    axes[0, 1].set(title="Support Counts vs Evidence Participation Ratio N_signal", xlabel="Velocity (km/s)", ylabel="Count / Ratio")
    axes[0, 1].legend(fontsize=7.5, ncol=2)

    axes[1, 0].plot(v, df_h["coeff_d0"], label="D0 coeff", color="black")
    axes[1, 0].plot(v, df_h["coeff_d1"], label="D1 coeff (ungated)", color="#e67e22")
    axes[1, 0].plot(v, df_h["coeff_d2"], "--", label="D2 coeff (N_valid>=2)", color="#2980b9")
    axes[1, 0].plot(v, df_h["coeff_d3"], "-.", label="D3 coeff (N_valid>=3)", color="#16a085")
    axes[1, 0].axvline(300.0, color="blue", ls=":", lw=1.2)
    axes[1, 0].set(title="Hypothesis-Level Relaxation Coefficients c_m(v)", xlabel="Velocity (km/s)", ylabel="Static Coefficient", ylim=(0.55, 1.05))
    axes[1, 0].legend(fontsize=8)

    for col, col_name, lbl in (("black", "signed_d0", "D0 (win=1200)"), ("#e67e22", "signed_d1", "D1 (win=300)"), ("#2980b9", "signed_d2", "D2 (win=300)"), ("#16a085", "signed_d3", "D3 (win=300)")):
        axes[1, 1].plot(v, df_h[col_name], lw=1.5, label=lbl, color=col)
    axes[1, 1].axhline(0.0, color="black", ls="--", lw=1.0)
    axes[1, 1].axvline(300.0, color="blue", ls=":", lw=1.2, label="300 km/s (+4.0801)")
    axes[1, 1].set(title="Signed Scores S_m(v) = O(v) - c_m(v) Bmax(v)", xlabel="Velocity (km/s)", ylabel="Signed Score (RET)")
    axes[1, 1].legend(fontsize=8)

    fig.suptitle("RET-D40-D Visualization A: 2010-12-12 Pair 038 PA 51°, R=47.125 px (η=0.7707, c_rel=0.6146)", fontsize=13)
    fig.savefig(out_fig / "Pair038_velocity_support_gating.png", dpi=135)
    plt.close(fig)

    # Focused Maps for Pairs 038, 039, 040, 041
    @lru_cache(maxsize=600)
    def get_cart_maps(m: str, frame_i: int, slot: int):
        pk, w_all, _, _, q_pol, _, pub = _q_components_at(ctx, m, frame_i)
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
        ret_vmax = scales["ret_score"]

        # 1. Visualization B: Support-Gated RET Stage & Difference Comparison (3x4)
        fig, axes = plt.subplots(3, 4, figsize=(19, 12), layout="constrained")
        axes[0, 0].imshow(rd_rgb[::-1], origin="lower")
        _draw_cart_rois(axes[0, 0], cart_ul, cart_box)
        axes[0, 0].set(title="Canonical Signed RD (DN/s)", xticks=[], yticks=[])

        def show_p(ax, arr, title, cmap="magma", vmin=0.0, vmax=ret_vmax, unit="RET score"):
            im0 = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set(title=title, xlabel="Radius (px)", ylabel="PA (°)", ylim=(0, 180))
            _draw_polar_boxes(ax)
            fig.colorbar(im0, ax=ax, shrink=0.72, label=unit)

        show_p(axes[0, 1], inp["polar"][0][i].T, "Positive ST0 Input", vmax=scales["pre_std"], unit="std")
        show_p(axes[0, 2], ons["eta"][i], "Local Novelty η ∈ [0,1]", cmap="viridis", vmax=1.0, unit="η")
        show_p(axes[0, 3], np.where(ctx["est"]["D0"]["ev"]["publication_valid"][i], ons["d4_e_onset"][i], np.nan), "D4 Separate Single-Sample E_onset", cmap="cool", vmax=ret_vmax * 0.6)

        for idx_m, m in enumerate(EVIDENCE_MODES):
            ev_d = ctx["est"][m]["ev"]
            show_p(axes[1, idx_m], np.where(ev_d["publication_valid"][i], ev_d["evidence"][i], np.nan), f"{m} Final RET")

        d0_ev = np.where(ctx["est"]["D0"]["ev"]["publication_valid"][i], ctx["est"]["D0"]["ev"]["evidence"][i], 0.0)
        d1_ev = np.where(ctx["est"]["D1"]["ev"]["publication_valid"][i], ctx["est"]["D1"]["ev"]["evidence"][i], 0.0)
        d2_ev = np.where(ctx["est"]["D2"]["ev"]["publication_valid"][i], ctx["est"]["D2"]["ev"]["evidence"][i], 0.0)
        d3_ev = np.where(ctx["est"]["D3"]["ev"]["publication_valid"][i], ctx["est"]["D3"]["ev"]["evidence"][i], 0.0)
        pub_i = ctx["est"]["D0"]["ev"]["publication_valid"][i]

        show_p(axes[2, 0], np.where(pub_i, d2_ev - d0_ev, np.nan), "D2 Gain Over D0 (D2 - D0)", cmap="inferno", vmax=ret_vmax * 0.6)
        show_p(axes[2, 1], np.where(pub_i, d3_ev - d0_ev, np.nan), "D3 Gain Over D0 (D3 - D0)", cmap="inferno", vmax=ret_vmax * 0.6)
        show_p(axes[2, 2], np.where(pub_i, d1_ev - d2_ev, np.nan), "Removed Single-Sample (D1 - D2)", cmap="cividis", vmax=ret_vmax * 0.5)
        show_p(axes[2, 3], np.where(pub_i, d2_ev - d3_ev, np.nan), "2-Sample Differential (D2 - D3)", cmap="cividis", vmax=ret_vmax * 0.5)

        fig.suptitle(_title(d39, i, "Visualization B: Support-Gated RET & Difference Maps (Common Fixed Scale)"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_support_gated_ret.png", dpi=130)
        plt.close(fig)

        # 2. Evidence Participation Figure
        fig, axes = plt.subplots(2, 3, figsize=(16, 8), layout="constrained")
        for col, m in enumerate(("D0", "D2", "D3")):
            ev_d = ctx["est"][m]["ev"]
            pm = ev_d["publication_valid"][i] & (ev_d["evidence"][i] > RESIDUAL_EPS)
            im_nv = axes[0, col].imshow(np.where(pm, ev_d["n_valid"][i], np.nan), origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="plasma", vmin=1.0, vmax=8.0)
            axes[0, col].set(title=f"{m}: Winning N_valid (RET>{RESIDUAL_EPS:g})", ylim=(0, 180)); _draw_polar_boxes(axes[0, col])
            fig.colorbar(im_nv, ax=axes[0, col], shrink=0.75)

            im_ns = axes[1, col].imshow(np.where(pm, ev_d["n_signal"][i], np.nan), origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=1.0, vmax=8.0)
            axes[1, col].set(title=f"{m}: Participation Ratio N_signal", ylim=(0, 180), xlabel="Radius (px)", ylabel="PA (°)"); _draw_polar_boxes(axes[1, col])
            fig.colorbar(im_ns, ax=axes[1, col], shrink=0.75)
        fig.suptitle(_title(d39, i, "Temporal Support N_valid vs Participation Ratio N_signal"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_evidence_participation.png", dpi=130)
        plt.close(fig)

        # 3. Visualization C: Gaussian Fitting Comparison (Full 360 + PA 20-80 zoom)
        fig, axes = plt.subplots(2, 4, figsize=(19, 8), layout="constrained")
        y_vals = [float(np.nanmax(ctx["est"][m]["ev"]["pa_time_sum"][i])) for m in EVIDENCE_MODES]
        y_max = max(max(y_vals) * 1.12, 10.0)
        for col, m in enumerate(EVIDENCE_MODES):
            pk, _, _, _, _, ids, _ = _q_components_at(ctx, m, i)
            y_m = ctx["est"][m]["ev"]["pa_time_sum"][i]
            mod = d29.model(pk, float(ctx["est"][m]["fits"][i]["background"]), y_m, pa)
            for row_i, xlim in ((0, (0, 360)), (1, (20, 80))):
                ax = axes[row_i, col]
                ax.plot(pa, y_m, color="black", lw=1.1, label="Y")
                ax.plot(pa, mod["b"] + mod["g"].sum(0), "--", color="darkorange", lw=1.0, label="B+ΣG")
                for s_idx, g_s in enumerate(mod["g"]):
                    ax.plot(pa, g_s, lw=0.9, label=f"T{ids[s_idx]}" if ids[s_idx] > 0 else f"P{s_idx}")
                ax.set(title=f"{m}: k={len(pk)} ({'360°' if row_i == 0 else 'PA 20-80°'})", xlim=xlim, ylim=(0, y_max))
                ax.legend(fontsize=6, ncol=2)
        fig.suptitle(_title(d39, i, "Visualization C: Joint F3 Gaussian Fits & Residuals (D0–D3)"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_gaussian_comparison.png", dpi=130)
        plt.close(fig)

        # 4. Visualization D: D4 Authoritative D2 Motion vs Separate Single-Sample Onset
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
        d2_ev = np.where(ctx["est"]["D2"]["ev"]["publication_valid"][i], ctx["est"]["D2"]["ev"]["evidence"][i], 0.0)
        d4_e = np.where(ctx["est"]["D2"]["ev"]["publication_valid"][i], ons["d4_e_onset"][i], 0.0)
        _, _, _, _, q2_pol, ids2, pub2 = _q_components_at(ctx, "D2", i)
        cart_d2_ev = _polar_to_cart(d39, i, d2_ev, pub2)
        cart_d4_on = _polar_to_cart(d39, i, d4_e, pub2)
        q2_sum = q2_pol.sum(axis=0) if len(q2_pol) else np.zeros_like(d2_ev)

        axes[0, 0].imshow(rd_rgb[::-1], origin="lower"); _draw_cart_rois(axes[0, 0], cart_ul, cart_box)
        axes[0, 0].set(title="Canonical Signed RD (DN/s)", xticks=[], yticks=[])
        im1 = axes[0, 1].imshow(np.where(pub2, d2_ev, np.nan), origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=ret_vmax)
        axes[0, 1].set(title="D4 Authoritative Motion Evidence (=D2)", ylim=(0, 180)); _draw_polar_boxes(axes[0, 1]); fig.colorbar(im1, ax=axes[0, 1], shrink=0.75)
        im2 = axes[0, 2].imshow(np.where(pub2, d4_e, np.nan), origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="cool", vmin=0.0, vmax=ret_vmax * 0.6)
        axes[0, 2].set(title="D4 Separate N_valid==1 E_onset", ylim=(0, 180)); _draw_polar_boxes(axes[0, 2]); fig.colorbar(im2, ax=axes[0, 2], shrink=0.75)

        im3 = axes[1, 0].imshow(np.where(pub2, q2_sum, np.nan), origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=ret_vmax)
        axes[1, 0].set(title="D2 Motion Gaussian-Owned Q", ylim=(0, 180), xlabel="Radius (px)", ylabel="PA (°)"); _draw_polar_boxes(axes[1, 0]); fig.colorbar(im3, ax=axes[1, 0], shrink=0.75)

        axes[1, 1].imshow(rd_rgb[::-1], origin="lower")
        _contours(axes[1, 1], cart_d2_ev, scales["q_scale"], color="#2ecc71")
        _contours(axes[1, 1], cart_d4_on, scales["q_scale"] * 0.5, color="#e84393")
        axes[1, 1].set(title="RD + D2 Motion (Green) vs D4 Onset (Magenta)", xticks=[], yticks=[])

        axes[1, 2].imshow(rd_rgb[::-1], origin="lower")
        ov = ctx["est"]["D2"]["overlay"]
        rows_all = ov.rows(i, "H0", "O1", active=True)
        for tid, z_list in rows_all.items():
            col_t = track_color(tid) / 255.0
            for jj, kk in z_list:
                al = float(age_factor((int(d39.utc[i]) - int(d39.utc[jj])) / 1e9))
                _contours(axes[1, 2], get_cart_maps("D2", jj, kk)[0], scales["q_scale"], color=col_t, alpha=al)
        _contours(axes[1, 2], cart_d4_on, scales["q_scale"] * 0.5, color="magenta", alpha=0.8)
        axes[1, 2].set(title="Confirmed Track Contours + Unconfirmed Onset", xticks=[], yticks=[])

        fig.suptitle(_title(d39, i, "Visualization D: D4 Motion-vs-Onset Separation (Non-Authoritative Onset)"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_motion_onset_separation.png", dpi=130)
        plt.close(fig)

        # 5. Visualization E: RD Contour & Age-Faded Causal Tracking Overlay
        fig, axes = plt.subplots(2, 4, figsize=(17, 9), layout="constrained")
        for col, m in enumerate(EVIDENCE_MODES):
            axes[0, col].imshow(rd_rgb[::-1], origin="lower")
            _draw_cart_rois(axes[0, col], cart_ul, cart_box)
            pk, _, _, _, _, ids, _ = _q_components_at(ctx, m, i)
            for s_idx in range(len(pk)):
                tid = int(ids[s_idx])
                col_t = (track_color(tid) / 255.0) if tid > 0 else np.array([1.0, 0.85, 0.2])
                _contours(axes[0, col], get_cart_maps(m, i, s_idx)[0], scales["q_scale"], color=col_t)
                c_p, sig_p, _ = pk[s_idx]
                for off in (0, -1, 1):
                    _ray(axes[0, col], d39, (c_p + off * sig_p) % 360.0, col_t, "-" if off == 0 else "--")
            axes[0, col].set(title=f"{m}: Current Q + Rays (k={len(pk)})", xticks=[], yticks=[])

            ov = ctx["est"][m]["overlay"]
            rows_all = ov.rows(i, "H0", "O1", active=True)
            states = [(tid, "expired" if ov.expired.get(tid, 10**9) <= i else
                       "birth" if any(x["track"] == tid and x["state"] == "confirm" for x in ov.trace[i]["objects"]) else
                       "associated" if any(jj == i for jj, _ in z) else "unsupported")
                      for tid, z in sorted(rows_all.items())]
            age_arr = composite(rd_rgb, i, d39.utc, rows_all, lambda jj, kk, _m=m: get_cart_maps(_m, jj, kk), 0, scales["q_scale"])
            axes[1, col].imshow(np.asarray(labels(age_arr, states))[::-1], origin="lower")
            axes[1, col].set(title=f"{m}: Causal Age-Faded Overlay", xticks=[], yticks=[])
        fig.suptitle(_title(d39, i, "Visualization E: RD Contours & Patch-Free Causal Tracking (D0–D3)"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_rd_contour_comparison.png", dpi=130)
        plt.close(fig)

    print(f"[figures] 20101212 focus figures saved in {out_fig}", flush=True)


def render_synthetic_figures(root: Path) -> None:
    loc = root / "synthetic"
    out_fig = loc / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    df_sw = pd.read_csv(loc / "sequential_cme_sweep.csv")

    sub_rd = df_sw[(df_sw["input_type"] == "end_to_end_RD") & (df_sw["speed_regime"] == "same_400_400") & (df_sw["pa_overlap"] == "same_pa")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    for m in EVIDENCE_MODES:
        g_ba = sub_rd[sub_rd["estimator"] == m].groupby("b_over_a")[["cme_a_ret", "true_event_coverage", "ab_same_track_merge"]].mean()
        axes[0].plot(g_ba.index, g_ba["cme_a_ret"], "o-", label=m)
        axes[1].plot(g_ba.index, g_ba["true_event_coverage"], "o-", label=m)
        axes[2].plot(g_ba.index, g_ba["ab_same_track_merge"], "o-", label=m)
    axes[0].set(title="CME A Mean RET vs B/A", xlabel="B/A Ratio", ylabel="CME A RET")
    axes[1].set(title="True Event Coverage vs B/A", xlabel="B/A Ratio", ylabel="Coverage", ylim=(0.0, 1.05))
    axes[2].set(title="A/B Same-Track Merge Rate", xlabel="B/A Ratio", ylabel="Merge Rate", ylim=(-0.05, 1.05))
    axes[0].legend(fontsize=8)
    fig.suptitle("RET-D40-D Sequential CME A+B Sweep (End-to-End RD, Same PA=48°, 400/400 km/s)", fontsize=12)
    fig.savefig(out_fig / "sequential_cme_sweep_summary.png", dpi=135)
    plt.close(fig)

    with np.load(loc / "synthetic_rep_viz.npz") as f:
        pa, rad = f["pa"], f["radius"]
        for tag, title_txt in (
            ("seq_ba4_sep2_same_400_400_same_pa_rd", "Sequential CME A+B (B/A=4, sep=2, Same PA)"),
            ("same_event_bright_trailing_core", "Single CME with Bright Trailing Core"),
            ("d40d_artifact_1frame_3valid", "Single-Frame Artifact (N_valid>=3, N_pos=1, N_signal=1)"),
            ("d40d_cme_outer_weak_tail_inner_hist", "Outer Weak Tail + Strong Historical Inner Signal"),
        ):
            if f"{tag}__input_pa_r" not in f:
                continue
            fig, axes = plt.subplots(2, 4, figsize=(18, 8), layout="constrained")
            vmax = max(float(np.quantile(f[f"{tag}__d1"], 0.995)), 1.0)
            axes[0, 0].imshow(f[f"{tag}__input_pa_r"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma")
            axes[0, 0].set(title="Input ST0 (Frame 7)", ylim=(0, 120))
            axes[0, 1].imshow(f[f"{tag}__eta"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
            axes[0, 1].set(title="Local Novelty η", ylim=(0, 120))
            axes[0, 2].imshow(f[f"{tag}__e_onset"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="cool", vmin=0.0, vmax=vmax * 0.6)
            axes[0, 2].set(title="D4 Separate E_onset", ylim=(0, 120))
            axes[0, 3].imshow(f[f"{tag}__d2_nsig"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=1.0, vmax=6.0)
            axes[0, 3].set(title="D2 Participation N_signal", ylim=(0, 120))
            for ax, (mk, lbl) in zip(axes[1], (("d0", "D0 RET"), ("d1", "D1 RET"), ("d2", "D2 RET"), ("d3", "D3 RET"))):
                im = ax.imshow(f[f"{tag}__{mk}"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=vmax)
                ax.set(title=lbl, ylim=(0, 120), xlabel="Radius (px)", ylabel="PA (°)")
                fig.colorbar(im, ax=ax, shrink=0.75)
            fig.suptitle(title_txt, fontsize=13)
            fig.savefig(out_fig / f"{tag}_d40d.png", dpi=130)
            plt.close(fig)
    print(f"[figures] synthetic figures saved in {out_fig}", flush=True)
    _render_synthetic_animations(loc)


def _render_synthetic_animations(loc: Path) -> None:
    from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
    from experiments.ret_tracking.d40b_synthetic import PA, RADIUS, RSUN
    from experiments.ret_tracking.d40c_static import compute_local_onset_at_t
    from experiments.ret_tracking.d40c_synthetic import build_d40c_extra_scenario, build_sequential_ab_scenario
    from experiments.ret_tracking.d40d_static import compute_d4_onset_field, compute_d40d_volumes_at_t, select_d40d_velocity_map
    from experiments.ret_tracking.run_d22_online_ret import VELOCITY

    specs = (
        ("sequential_ab", "Sequential CME A+B (B/A=4, sep=2, same PA)", build_sequential_ab_scenario("seq_anim", 4.0, 2, 400.0, 400.0, "same_pa", "end_to_end_RD")),
        ("same_event_trailing_core", "Single CME with Bright Trailing Core", build_d40c_extra_scenario("same_event_bright_trailing_core", "same_event_bright_trailing_core")),
    )
    for folder_name, title_txt, sc in specs:
        folder = loc / "animations" / folder_name
        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        times, p_pol, v_pol = sc["times"], sc["polar"], sc["polar_valid"]
        n_t = len(times)
        shared_geo = {}
        frame_data = []
        vmax = 1.0
        for i in range(n_t):
            is_first = bool(i == 0)
            win, _ = get_trailing_window_indices(times, i, 6.0)
            vol = compute_d40d_volumes_at_t(p_pol, v_pol, RADIUS, times, i, win, VELOCITY, RSUN, 3.0, _shared_geometry=shared_geo)
            ons = compute_local_onset_at_t(p_pol, v_pol, times, i, win, is_first, 3.0)
            sels = {m: select_d40d_velocity_map(vol, m, v_pol[i].T, VELOCITY, ons["coeff_c2s"], is_first) for m in EVIDENCE_MODES}
            d4o = compute_d4_onset_field(vol, v_pol[i].T, VELOCITY, ons["coeff_c2s"], is_first)
            vmax = max(vmax, float(np.nanquantile(np.nan_to_num(sels["D1"]["evidence"], nan=0.0), 0.995)))
            frame_data.append((p_pol[i].T, sels, d4o))

        files = []
        rows = []
        for i, (inp_i, sels, d4o) in enumerate(frame_data):
            fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), layout="constrained")
            for ax, m in zip(axes.flat[:4], EVIDENCE_MODES):
                ev_m = np.where(sels[m]["valid"], sels[m]["evidence"], np.nan)
                im = ax.imshow(ev_m, origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=vmax)
                ax.set(title=f"{m} RET", ylim=(0, 120), xlabel="Radius (px)", ylabel="PA (°)")
            axes.flat[4].imshow(np.where(sels["D2"]["valid"], d4o["e_onset"], np.nan), origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="cool", vmin=0.0, vmax=vmax * 0.6)
            axes.flat[4].set(title="D4 Separate E_onset", ylim=(0, 120), xlabel="Radius (px)", ylabel="PA (°)")
            axes.flat[5].imshow(inp_i, origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="magma")
            axes.flat[5].set(title="Preprocessed ST0", ylim=(0, 120), xlabel="Radius (px)", ylabel="PA (°)")
            fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.72, label="RET score")
            fig.suptitle(f"{title_txt} | Frame {i:02d} (t={times[i]/3600.0:.2f} h)")
            f_out = frames_dir / f"Frame{i:02d}.png"
            fig.savefig(f_out, dpi=85)
            plt.close(fig)
            files.append(f_out)
            rows.append(dict(frame=i, time_s=float(times[i]), file=f_out.name))
        export(folder, files)
        pd.DataFrame(rows).to_csv(folder / "target_manifest.csv", index=False)
        print(f"[anim] synthetic/{folder_name} ({len(files)} frames)", flush=True)


def render_animations(root: Path, day: str) -> None:
    t0 = perf_counter()
    loc = root / day
    ctx = _load_day_context(root, day)
    d39, inp, ons, scales = ctx["d39"], ctx["inp"], ctx["ons"], ctx["scales"]
    pa, rad = inp["pa"], inp["radius_px"]
    target = np.flatnonzero(inp["subset"] == "EVALUATION")
    cart_ul, cart_box = _cart_roi_masks(d39)

    @lru_cache(maxsize=600)
    def get_cart_maps(m: str, frame_i: int, slot: int):
        pk, w_all, _, _, q_pol, _, pub = _q_components_at(ctx, m, frame_i)
        if slot >= len(pk):
            b = np.full(d39.rd.shape[1:], np.nan)
            return np.stack((b, b, b, b, b))
        cq = _polar_to_cart(d39, frame_i, q_pol[slot], pub)
        cw = np.interp(d39.sampler.pa, pa, w_all[slot], period=360.0)
        cs = np.where(d39.valid[frame_i] & d39.available[frame_i], d39.rd[frame_i], np.nan)
        return owned(cq, cs, cw)

    def make_anim(folder: Path, indices: np.ndarray, topic: str, ylim=(0, 180)) -> None:
        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for i in indices:
            pair = int(d39.pair[i])
            if topic in ("support_gated_ret_comparison", "focused_upper_left", "focused_main_cme", "focused_stationary_leakage", "focused_transient_artifact"):
                fig, axes = plt.subplots(2, 3, figsize=(15, 7.5), layout="constrained")
                for ax, m in zip(axes.flat[:4], EVIDENCE_MODES):
                    ev_d = ctx["est"][m]["ev"]
                    val = np.where(ev_d["publication_valid"][i], ev_d["evidence"][i], np.nan)
                    im = ax.imshow(val, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                    ax.set(title=f"{m} RET", ylim=ylim)
                    if day == "20101212":
                        _draw_polar_boxes(ax)
                ax4 = axes.flat[4]
                ax4.imshow(np.where(ctx["est"]["D2"]["ev"]["publication_valid"][i], ons["d4_e_onset"][i], np.nan), origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="cool", vmin=0.0, vmax=scales["ret_score"] * 0.6)
                ax4.set(title="D4 Separate E_onset", ylim=ylim)
                axes.flat[5].imshow(C.rd_image(d39, i)[::-1], origin="lower")
                axes.flat[5].set(title="Canonical Signed RD", xticks=[], yticks=[])
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="RET score")
                fig.suptitle(_title(d39, i, topic.replace("_", " ").title()))
            elif topic == "velocity_support_comparison":
                fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
                for ax, m in zip(axes.flat, EVIDENCE_MODES):
                    ev_d = ctx["est"][m]["ev"]
                    nv = np.where(ev_d["publication_valid"][i] & (ev_d["evidence"][i] > RESIDUAL_EPS), ev_d["n_valid"][i], np.nan)
                    im = ax.imshow(nv, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="plasma", vmin=1.0, vmax=8.0)
                    ax.set(title=f"{m} N_valid (RET>{RESIDUAL_EPS:g})", ylim=(0, 180))
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="Valid samples")
                fig.suptitle(_title(d39, i, "Winning Velocity Temporal Support"))
            elif topic == "evidence_participation_comparison":
                fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
                for ax, m in zip(axes.flat, EVIDENCE_MODES):
                    ev_d = ctx["est"][m]["ev"]
                    ns = np.where(ev_d["publication_valid"][i] & (ev_d["evidence"][i] > RESIDUAL_EPS), ev_d["n_signal"][i], np.nan)
                    im = ax.imshow(ns, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=1.0, vmax=8.0)
                    ax.set(title=f"{m} N_signal", ylim=(0, 180))
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="N_signal")
                fig.suptitle(_title(d39, i, "Evidence Participation Ratio N_signal"))
            elif topic == "local_relaxation_comparison":
                fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
                axes[0, 0].imshow(ons["eta"][i], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
                axes[0, 0].set(title="Raw Novelty η", ylim=(0, 180))
                for ax, m in zip(axes.flat[1:], ("D1", "D2", "D3")):
                    ev_d = ctx["est"][m]["ev"]
                    c_u = np.where(ev_d["publication_valid"][i], ev_d["coeff_used"][i], np.nan)
                    im = ax.imshow(c_u, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="cividis", vmin=0.5, vmax=1.0)
                    ax.set(title=f"{m} Applied coeff_used", ylim=(0, 180))
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="Static coeff")
                fig.suptitle(_title(d39, i, "Local Novelty & Applied Relaxation Coefficients"))
            elif topic == "motion_onset_separation":
                fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
                d2_ev = np.where(ctx["est"]["D2"]["ev"]["publication_valid"][i], ctx["est"]["D2"]["ev"]["evidence"][i], np.nan)
                d4_e = np.where(ctx["est"]["D2"]["ev"]["publication_valid"][i], ons["d4_e_onset"][i], np.nan)
                im0 = axes[0].imshow(d2_ev, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                axes[0].set(title="D4 Motion (=D2)", ylim=(0, 180)); fig.colorbar(im0, ax=axes[0], shrink=0.8)
                im1 = axes[1].imshow(d4_e, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="cool", vmin=0.0, vmax=scales["ret_score"] * 0.6)
                axes[1].set(title="D4 Separate E_onset", ylim=(0, 180)); fig.colorbar(im1, ax=axes[1], shrink=0.8)
                axes[2].imshow(C.rd_image(d39, i)[::-1], origin="lower")
                axes[2].set(title="Canonical Signed RD", xticks=[], yticks=[])
                fig.suptitle(_title(d39, i, "D4 Motion vs Separate Onset"))
            elif topic == "gaussian_fit_comparison":
                fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
                y_vals = [float(np.nanmax(v)) for m in EVIDENCE_MODES for v in (ctx["est"][m]["ev"]["pa_time_sum"][i],) if np.isfinite(v).any()]
                y_max = (max(y_vals) * 1.1) if y_vals else 10.0
                if not np.isfinite(y_max) or y_max <= 0:
                    y_max = 10.0
                for ax, m in zip(axes.flat, EVIDENCE_MODES):
                    pk, _, _, _, _, ids, _ = _q_components_at(ctx, m, i)
                    y_m = ctx["est"][m]["ev"]["pa_time_sum"][i]
                    mod = d29.model(pk, float(ctx["est"][m]["fits"][i]["background"]), y_m, pa)
                    ax.plot(pa, y_m, color="black", lw=1.0, label="Y")
                    ax.plot(pa, mod["b"] + mod["g"].sum(0), "--", color="darkorange", lw=1.0, label="B+ΣG")
                    for s_idx, g_s in enumerate(mod["g"]):
                        ax.plot(pa, g_s, lw=0.8, label=f"T{ids[s_idx]}" if ids[s_idx] > 0 else f"P{s_idx}")
                    ax.set(title=f"{m}: k={len(pk)}", xlim=(0, 360), ylim=(0, y_max))
                    ax.legend(fontsize=6, ncol=2)
                fig.suptitle(_title(d39, i, "Gaussian Fitting Across Modes (D0–D3)"))
            elif topic == "rd_tracking_overlay_comparison":
                rd_rgb = C.rd_image(d39, i)
                fig, axes = plt.subplots(2, 4, figsize=(15, 8), layout="constrained")
                for col, m in enumerate(EVIDENCE_MODES):
                    ov = ctx["est"][m]["overlay"]
                    rows_all = ov.rows(i, "H0", "O1", active=True)
                    states = [(tid, "expired" if ov.expired.get(tid, 10**9) <= i else
                               "birth" if any(x["track"] == tid and x["state"] == "confirm" for x in ov.trace[i]["objects"]) else
                               "associated" if any(jj == i for jj, _ in z) else "unsupported")
                              for tid, z in sorted(rows_all.items())]
                    age_q_arr = composite(rd_rgb, i, d39.utc, rows_all, lambda jj, kk, _m=m: get_cart_maps(_m, jj, kk), 0, scales["q_scale"])
                    axes[0, col].imshow(np.asarray(labels(age_q_arr, states))[::-1], origin="lower")
                    axes[0, col].set(title=f"{m}: Age-faded Q", xticks=[], yticks=[])
                    axes[1, col].imshow(rd_rgb[::-1], origin="lower")
                    for tid, z_list in rows_all.items():
                        col_t = track_color(tid) / 255.0
                        for jj, kk in z_list:
                            al = float(age_factor((int(d39.utc[i]) - int(d39.utc[jj])) / 1e9))
                            _contours(axes[1, col], get_cart_maps(m, jj, kk)[0], scales["q_scale"], color=col_t, alpha=al)
                    axes[1, col].set(title=f"{m}: Age-faded Contours", xticks=[], yticks=[])
                fig.suptitle(_title(d39, i, "Patch-Free Causal Tracking Overlays (D0–D3)"))

            f_out = frames_dir / f"Pair{pair:03d}.png"
            fig.savefig(f_out, dpi=82)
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
    elif day == "20240503":
        make_anim(loc / "focused_transient_artifact", target, "focused_transient_artifact", ylim=(190, 250))

    print(f"[anim] {day} done in {perf_counter()-t0:.2f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("focus", "synthetic", "animate"))
    p.add_argument("--date", choices=DAYS, default="20101212")
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    root = OUT / a.run_id
    if a.stage == "focus":
        render_focused_figures(root)
    elif a.stage == "synthetic":
        render_synthetic_figures(root)
    else:
        render_animations(root, a.date)


if __name__ == "__main__":
    main()
