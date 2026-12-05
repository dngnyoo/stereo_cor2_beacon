"""Visualizations, Pair039 interruption diagnostic, synthetic plots, and animations for RET-D40-E."""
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
from experiments.ret_tracking.d40e_pipeline import OUT
from experiments.ret_tracking.d40e_static import PRIMARY_MODES, RESIDUAL_EPS
from experiments.ret_tracking.run_d39 import Inputs as D39Inputs

FULL_ANIM_TOPICS = (
    "participation_ret_comparison",
    "velocity_support_comparison",
    "evidence_participation_comparison",
    "local_relaxation_comparison",
    "motion_onset_separation",
    "gaussian_fit_comparison",
    "rd_tracking_overlay_comparison",
)

MODE_COLORS = {
    "E0": "#111111",
    "E1": "#2980b9",
    "E2": "#27ae60",
    "E3": "#8e44ad",
    "E4": "#e67e22",
    "E5": "#c0392b",
}


def _load_day_context(root: Path, day: str) -> dict:
    loc = root / day
    d39 = D39Inputs(day)
    inp = load_inputs(day)
    est = {}
    for m in PRIMARY_MODES:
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
        ret_scale = _quant(np.stack([est[m]["ev"]["evidence"][keep] for m in PRIMARY_MODES]), 0.995)
        e0_pos = est["E0"]["ev"]["evidence"][est["E0"]["ev"]["evidence"] > 0]
        q_scale = float(np.quantile(e0_pos, 0.99)) if len(e0_pos) else 1.0
    else:
        rd_scale = float(np.quantile(np.abs(d39.rd[d39.valid]), 0.99))
        pre_scale = _quant(inp["polar"][0], 0.995)
        ret_scale = _quant(est["E0"]["ev"]["evidence"], 0.995)
        e0_pos = est["E0"]["ev"]["evidence"][est["E0"]["ev"]["evidence"] > 0]
        q_scale = float(np.quantile(e0_pos, 0.99)) if len(e0_pos) else 1.0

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

    # 1. Hypothesis-level participation gating at Pair 038 (PA 51, R=47.125)
    df_all = pd.read_csv(root / "participation_hypothesis_audit.csv")
    df_h = df_all[df_all["cell_label"] == "pair038_motivating_pa51_r47"].copy()
    v = df_h["velocity"].to_numpy()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    axes[0, 0].plot(v, df_h["outward"], lw=1.7, label="Outward O(v)", color="#27ae60")
    axes[0, 0].plot(v, df_h["Bmax"], lw=1.7, label="Max Static B0(v)", color="#c0392b")
    axes[0, 0].plot(v, df_h["coeff_e1"] * df_h["Bmax"], "--", lw=1.4, label="E1: c_rel B0", color="#2980b9")
    axes[0, 0].plot(v, df_h["coeff_e2"] * df_h["Bmax"], "-.", lw=1.4, label="E2: (1-0.5ηP_rel) B0", color="#27ae60")
    axes[0, 0].axvline(300.0, color="navy", ls=":", lw=1.2)
    axes[0, 0].set(title="Outward O(v) vs Original & Participation-Relaxed Static", xlabel="Velocity (km/s)", ylabel="Score (RET)")
    axes[0, 0].legend(fontsize=8)

    axes[0, 1].plot(v, df_h["n_valid"], "o-", ms=2.2, label="N_valid")
    axes[0, 1].plot(v, df_h["n_eff"], "-", lw=1.3, label="N_eff")
    axes[0, 1].plot(v, df_h["n_pos"], "--", lw=1.2, label="N_pos (>0)")
    axes[0, 1].plot(v, df_h["n_signal"], "-", lw=1.7, color="#8e44ad", label="N_signal")
    axes[0, 1].axhline(1.5, color="#e67e22", ls=":", lw=1.0, label="E4 gate (1.5)")
    axes[0, 1].axhline(2.0, color="#c0392b", ls=":", lw=1.0, label="E5 gate (2.0)")
    axes[0, 1].axvline(300.0, color="navy", ls=":", lw=1.2)
    axes[0, 1].set(title="Geometric N_valid / N_eff vs Signal Participation N_signal", xlabel="Velocity (km/s)", ylabel="Count / Ratio")
    axes[0, 1].legend(fontsize=7.5, ncol=2)

    axes[1, 0].plot(v, df_h["p_rel"], "-", lw=1.4, label="P_rel", color="#27ae60")
    axes[1, 0].plot(v, df_h["p_abs"], "--", lw=1.4, label="P_abs", color="#8e44ad")
    for m in PRIMARY_MODES:
        axes[1, 0].plot(v, df_h[f"coeff_{m.lower()}"], lw=1.2, label=f"c_{m}", color=MODE_COLORS[m], alpha=0.85)
    axes[1, 0].axvline(300.0, color="navy", ls=":", lw=1.2)
    axes[1, 0].set(title="Participation Factors P_rel, P_abs & Coefficients c_m(v)", xlabel="Velocity (km/s)", ylabel="Value in [0, 1]", ylim=(-0.02, 1.05))
    axes[1, 0].legend(fontsize=7, ncol=2)

    for m in PRIMARY_MODES:
        axes[1, 1].plot(v, df_h[f"signed_{m.lower()}"], lw=1.5, label=m, color=MODE_COLORS[m])
    axes[1, 1].axhline(0.0, color="black", ls="--", lw=1.0)
    axes[1, 1].axvline(300.0, color="navy", ls=":", lw=1.2, label="300 km/s")
    axes[1, 1].set(title="Signed Scores S_m(v) Across All Modes E0–E5", xlabel="Velocity (km/s)", ylabel="Signed Score (RET)")
    axes[1, 1].legend(fontsize=8, ncol=2)

    fig.suptitle("RET-D40-E: Pair 038 PA 51°, R=47.125 px — Signal Participation & Score Curves", fontsize=13)
    fig.savefig(out_fig / "Pair038_participation_hypothesis_gating.png", dpi=135)
    plt.close(fig)

    @lru_cache(maxsize=2000)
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
        pub_i = ctx["est"]["E0"]["ev"]["publication_valid"][i]

        def show_p(ax, arr, title, cmap="magma", vmin=0.0, vmax=ret_vmax, unit="RET", fig_obj=None):
            im0 = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set(title=title, xlabel="Radius (px)", ylabel="PA (°)", ylim=(0, 180))
            _draw_polar_boxes(ax)
            if fig_obj is not None:
                fig_obj.colorbar(im0, ax=ax, shrink=0.72, label=unit)
            return im0

        # 2. Signal Participation RET & Differences (4x4)
        fig, axes = plt.subplots(4, 4, figsize=(20, 16), layout="constrained")
        axes[0, 0].imshow(rd_rgb[::-1], origin="lower")
        _draw_cart_rois(axes[0, 0], cart_ul, cart_box)
        axes[0, 0].set(title="Canonical Signed RD (DN/s)", xticks=[], yticks=[])
        show_p(axes[0, 1], inp["polar"][0][i].T, "Positive ST0 Input", vmax=scales["pre_std"], unit="std", fig_obj=fig)
        show_p(axes[0, 2], ons["eta"][i], "Local Novelty η ∈ [0,1]", cmap="viridis", vmax=1.0, unit="η", fig_obj=fig)
        show_p(axes[0, 3], np.where(pub_i, ons["d4_e_onset"][i], np.nan), "D4 Separate E_onset (N_valid=1)", cmap="cool", vmax=ret_vmax * 0.6, fig_obj=fig)

        ev_map = {m: np.where(ctx["est"][m]["ev"]["publication_valid"][i], ctx["est"][m]["ev"]["evidence"][i], 0.0) for m in PRIMARY_MODES}
        for idx_m, m in enumerate(PRIMARY_MODES[:4]):
            show_p(axes[1, idx_m], np.where(pub_i, ev_map[m], np.nan), f"{m} Final RET", fig_obj=fig)
        show_p(axes[2, 0], np.where(pub_i, ev_map["E4"], np.nan), "E4 Final RET (N_sig>=1.5)", fig_obj=fig)
        show_p(axes[2, 1], np.where(pub_i, ev_map["E5"], np.nan), "E5 Final RET (N_sig>=2.0)", fig_obj=fig)
        show_p(axes[2, 2], np.where(pub_i, ev_map["E1"] - ev_map["E0"], np.nan), "E1 - E0 (Geom Onset Gain)", cmap="inferno", vmax=ret_vmax * 0.6, fig_obj=fig)
        show_p(axes[2, 3], np.where(pub_i, ev_map["E2"] - ev_map["E0"], np.nan), "E2 - E0 (P_rel Gain)", cmap="inferno", vmax=ret_vmax * 0.6, fig_obj=fig)

        show_p(axes[3, 0], np.where(pub_i, ev_map["E3"] - ev_map["E0"], np.nan), "E3 - E0 (P_abs Gain)", cmap="inferno", vmax=ret_vmax * 0.6, fig_obj=fig)
        show_p(axes[3, 1], np.where(pub_i, ev_map["E1"] - ev_map["E2"], np.nan), "E1 - E2 (Low P_rel Attenuation)", cmap="cividis", vmax=ret_vmax * 0.5, fig_obj=fig)
        show_p(axes[3, 2], np.where(pub_i, ev_map["E3"] - ev_map["E2"], np.nan), "E3 - E2 (Abs vs Rel Diff)", cmap="cividis", vmax=ret_vmax * 0.5, fig_obj=fig)
        show_p(axes[3, 3], np.where(pub_i, ev_map["E1"] - ev_map["E5"], np.nan), "E1 - E5 (Suppressed N_sig<2.0)", cmap="cividis", vmax=ret_vmax * 0.5, fig_obj=fig)

        fig.suptitle(_title(d39, i, "RET-D40-E: Signal Participation RET & Mode Differences (Fixed Scale)"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_signal_participation_ret.png", dpi=125)
        plt.close(fig)

        # 3. Participation Diagnostics (2x4: N_valid, N_signal, P_rel, P_abs, coeff E2/E3/E4/E5)
        fig, axes = plt.subplots(2, 4, figsize=(19, 8), layout="constrained")
        e1_d = ctx["est"]["E1"]["ev"]
        pm_e1 = e1_d["publication_valid"][i] & (e1_d["evidence"][i] > RESIDUAL_EPS)
        show_p(axes[0, 0], np.where(pm_e1, e1_d["n_valid"][i], np.nan), "E1 Winning N_valid", cmap="plasma", vmin=1.0, vmax=8.0, unit="samples", fig_obj=fig)
        show_p(axes[0, 1], np.where(pm_e1, e1_d["n_signal"][i], np.nan), "E1 Winning N_signal", cmap="viridis", vmin=1.0, vmax=6.0, unit="N_signal", fig_obj=fig)
        show_p(axes[0, 2], np.where(pm_e1, e1_d["p_rel"][i], np.nan), "E1 P_rel", cmap="cividis", vmin=0.0, vmax=1.0, unit="P_rel", fig_obj=fig)
        show_p(axes[0, 3], np.where(pm_e1, e1_d["p_abs"][i], np.nan), "E1 P_abs", cmap="cividis", vmin=0.0, vmax=1.0, unit="P_abs", fig_obj=fig)
        for ax, m in zip(axes[1], ("E2", "E3", "E4", "E5")):
            ed = ctx["est"][m]["ev"]
            show_p(ax, np.where(pub_i, ed["coeff_used"][i], np.nan), f"{m} Applied Static Coeff", cmap="cividis", vmin=0.5, vmax=1.0, unit="coeff", fig_obj=fig)
        fig.suptitle(_title(d39, i, "Participation Diagnostics: N_valid, N_signal, P_rel, P_abs, & Applied Static Coefficients"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_participation_diagnostics.png", dpi=125)
        plt.close(fig)

        # 4. Gaussian Fitting Comparison (2x6 across E0..E5)
        fig, axes = plt.subplots(2, 6, figsize=(23, 8), layout="constrained")
        y_vals = [float(np.nanmax(ctx["est"][m]["ev"]["pa_time_sum"][i])) for m in PRIMARY_MODES]
        y_max = max(max(y_vals) * 1.12, 10.0)
        for col, m in enumerate(PRIMARY_MODES):
            pk, _, _, _, _, ids, _ = _q_components_at(ctx, m, i)
            y_m = ctx["est"][m]["ev"]["pa_time_sum"][i]
            mod = d29.model(pk, float(ctx["est"][m]["fits"][i]["background"]), y_m, pa)
            for row_i, xlim in ((0, (0, 360)), (1, (20, 80))):
                ax = axes[row_i, col]
                ax.plot(pa, y_m, color="black", lw=1.0, label="Y")
                ax.plot(pa, mod["b"] + mod["g"].sum(0), "--", color="darkorange", lw=1.0, label="B+ΣG")
                for s_idx, g_s in enumerate(mod["g"]):
                    ax.plot(pa, g_s, lw=0.85, label=f"T{ids[s_idx]}" if ids[s_idx] > 0 else f"P{s_idx}")
                ax.set(title=f"{m}: k={len(pk)} ({'360°' if row_i == 0 else 'PA 20-80°'})", xlim=xlim, ylim=(0, y_max))
                ax.legend(fontsize=5.5, ncol=2)
        fig.suptitle(_title(d39, i, "Joint F3 Gaussian Fits & Residuals (E0–E5)"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_gaussian_comparison.png", dpi=125)
        plt.close(fig)

        # 5. D4 Motion vs Onset Separation (Authoritative E1 + D4 E_onset)
        fig, axes = plt.subplots(2, 3, figsize=(16, 9), layout="constrained")
        e1_ev = ev_map["E1"]
        d4_e = np.where(pub_i, ons["d4_e_onset"][i], 0.0)
        _, _, _, _, q1_pol, _, pub1 = _q_components_at(ctx, "E1", i)
        cart_e1_ev = _polar_to_cart(d39, i, e1_ev, pub1)
        cart_d4_on = _polar_to_cart(d39, i, d4_e, pub1)
        q1_sum = q1_pol.sum(axis=0) if len(q1_pol) else np.zeros_like(e1_ev)

        axes[0, 0].imshow(rd_rgb[::-1], origin="lower"); _draw_cart_rois(axes[0, 0], cart_ul, cart_box)
        axes[0, 0].set(title="Canonical Signed RD (DN/s)", xticks=[], yticks=[])
        show_p(axes[0, 1], np.where(pub1, e1_ev, np.nan), "D4 Authoritative Motion (=E1)", fig_obj=fig)
        show_p(axes[0, 2], np.where(pub1, d4_e, np.nan), "D4 Separate E_onset (N_valid==1)", cmap="cool", vmax=ret_vmax * 0.6, fig_obj=fig)
        show_p(axes[1, 0], np.where(pub1, q1_sum, np.nan), "E1 Motion Gaussian-Owned Q", fig_obj=fig)
        axes[1, 1].imshow(rd_rgb[::-1], origin="lower")
        _contours(axes[1, 1], cart_e1_ev, scales["q_scale"], color="#2ecc71")
        _contours(axes[1, 1], cart_d4_on, scales["q_scale"] * 0.5, color="#e84393")
        axes[1, 1].set(title="RD + E1 Motion (Green) vs D4 Onset (Magenta)", xticks=[], yticks=[])
        axes[1, 2].imshow(rd_rgb[::-1], origin="lower")
        ov = ctx["est"]["E1"]["overlay"]
        for tid, z_list in ov.rows(i, "H0", "O1", active=True).items():
            col_t = track_color(tid) / 255.0
            for jj, kk in z_list:
                al = float(age_factor((int(d39.utc[i]) - int(d39.utc[jj])) / 1e9))
                _contours(axes[1, 2], get_cart_maps("E1", jj, kk)[0], scales["q_scale"], color=col_t, alpha=al)
        _contours(axes[1, 2], cart_d4_on, scales["q_scale"] * 0.5, color="magenta", alpha=0.8)
        axes[1, 2].set(title="Confirmed Track Contours + Unconfirmed Onset", xticks=[], yticks=[])
        fig.suptitle(_title(d39, i, "D4 Motion-vs-Onset Separation (Non-Authoritative Onset Layer)"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_motion_onset_separation.png", dpi=125)
        plt.close(fig)

        # 6. RD Contours & Age-Faded Causal Tracking Overlays (2x6 across E0..E5)
        fig, axes = plt.subplots(2, 6, figsize=(23, 8), layout="constrained")
        for col, m in enumerate(PRIMARY_MODES):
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
            axes[0, col].set(title=f"{m}: Q + Rays (k={len(pk)})", xticks=[], yticks=[])

            ov = ctx["est"][m]["overlay"]
            rows_all = ov.rows(i, "H0", "O1", active=True)
            states = [(tid, "expired" if ov.expired.get(tid, 10**9) <= i else
                       "birth" if any(x["track"] == tid and x["state"] == "confirm" for x in ov.trace[i]["objects"]) else
                       "associated" if any(jj == i for jj, _ in z) else "unsupported")
                      for tid, z in sorted(rows_all.items())]
            age_arr = composite(rd_rgb, i, d39.utc, rows_all, lambda jj, kk, _m=m: get_cart_maps(_m, jj, kk), 0, scales["q_scale"])
            axes[1, col].imshow(np.asarray(labels(age_arr, states))[::-1], origin="lower")
            axes[1, col].set(title=f"{m}: Age-Faded Overlay", xticks=[], yticks=[])
        fig.suptitle(_title(d39, i, "RD Contours & Patch-Free Causal Tracking Overlays (E0–E5)"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_rd_contour_comparison.png", dpi=125)
        plt.close(fig)

        # 7. Two-sample bridge vs 3+ sample breakdown (2x3)
        from matplotlib.colors import ListedColormap
        cat_cmap = ListedColormap(["#f1c40f", "#e74c3c", "#2980b9", "#7f8c8d", "#16a085"])
        fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), layout="constrained")
        for ax, m in zip(axes.flat, PRIMARY_MODES):
            ed = ctx["est"][m]["ev"]
            ev_m = np.where(pub_i, np.nan_to_num(ed["evidence"][i], nan=0.0), np.nan)
            nv_m = ed["n_valid"][i]
            ns_m = ed["n_signal"][i]
            cat = np.full(ev_m.shape, np.nan, dtype=float)
            pos = pub_i & (ev_m > RESIDUAL_EPS)
            cat[pos & (nv_m == 1)] = 1.0
            cat[pos & (nv_m == 2) & (ns_m < 1.5)] = 2.0
            cat[pos & (nv_m == 2) & (ns_m >= 1.5)] = 3.0
            cat[pos & (nv_m >= 3) & (ns_m < 1.5)] = 4.0
            cat[pos & (nv_m >= 3) & (ns_m >= 1.5)] = 5.0
            im = ax.imshow(cat, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cat_cmap, vmin=0.5, vmax=5.5)
            ax.set(title=f"{m}: Support × Participation", ylim=(0, 180), xlabel="Radius (px)", ylabel="PA (°)")
            _draw_polar_boxes(ax)
        cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.72, ticks=[1, 2, 3, 4, 5], label="Support & Participation Class")
        cb.set_ticklabels(["1: N1", "2: N2 (<1.5)", "3: N2 (>=1.5)", "4: N3+ (<1.5)", "5: N3+ (>=1.5)"])
        fig.suptitle(_title(d39, i, "Two-Sample Bridge & Multi-Sample Participation Classification"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_two_sample_vs_multi_sample.png", dpi=125)
        plt.close(fig)

    # 8. Dedicated Pair 037-041 upper-left interruption summary figure (Section 27)
    p39_df = pd.read_csv(root / "pair039_association_audit.csv")
    g_df = pd.read_csv(root / "gaussian_comparison.csv")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    for m in PRIMARY_MODES:
        sub_g = g_df[(g_df["mode"] == m) & (g_df["cpa"] >= 20) & (g_df["cpa"] <= 70)].sort_values("pair")
        if len(sub_g):
            # pick dominant UL slot per pair
            dom = sub_g.sort_values("upper_left_q", ascending=False).groupby("pair", as_index=False).first()
            axes[0, 0].plot(dom["pair"], dom["cpa"], "o-", label=m, color=MODE_COLORS[m])
            axes[0, 1].plot(dom["pair"], dom["sigma"], "o-", label=m, color=MODE_COLORS[m])
            axes[1, 0].plot(dom["pair"], dom["upper_left_q"], "o-", label=m, color=MODE_COLORS[m])
    axes[0, 0].set(title="Upper-Left Component Centroid PA (Pair 38–41)", xlabel="Pair", ylabel="CPA (°)")
    axes[0, 1].set(title="Upper-Left Component Width σ (Pair 38–41)", xlabel="Pair", ylabel="σ (°)")
    axes[1, 0].set(title="Upper-Left Component Owned Q Mass (Pair 38–41)", xlabel="Pair", ylabel="Owned Q")
    axes[0, 0].legend(fontsize=8)

    if len(p39_df):
        sub_t = p39_df[p39_df["mode"].isin(PRIMARY_MODES)].copy()
        # show best S2 score per (mode, pair)
        best_s2 = sub_t.groupby(["mode", "pair"], as_index=False)["s2"].max()
        for m in PRIMARY_MODES:
            gm = best_s2[best_s2["mode"] == m]
            axes[1, 1].plot(gm["pair"], gm["s2"], "o-", label=m, color=MODE_COLORS[m])
        axes[1, 1].axvline(39.0, color="red", ls="--", lw=1.1, label="Pair 039 Gap")
        axes[1, 1].set(title="Upper-Left Best Candidate S2 Support Score Across Pairs 36–42", xlabel="Pair", ylabel="Max S2 Score")
        axes[1, 1].legend(fontsize=8)
    fig.suptitle("2010-12-12 Pair 039 Upper-Left Track Interruption Diagnostic (E0–E5)", fontsize=13)
    fig.savefig(out_fig / "Pair039_interruption_diagnostic.png", dpi=135)
    plt.close(fig)
    print(f"[figures] 20101212 focus figures saved in {out_fig}", flush=True)


def render_synthetic_figures(root: Path) -> None:
    loc = root / "synthetic"
    out_fig = loc / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    df_sw = pd.read_csv(loc / "sequential_cme_sweep.csv")
    sub_rd = df_sw[(df_sw["input_type"] == "end_to_end_RD") & (df_sw["speed_regime"] == "same_400_400") & (df_sw["pa_overlap"] == "same_pa")]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    for m in PRIMARY_MODES:
        g_ba = sub_rd[sub_rd["estimator"] == m].groupby("b_over_a")[["cme_a_ret", "true_event_coverage", "ab_same_track_merge"]].mean()
        axes[0].plot(g_ba.index, g_ba["cme_a_ret"], "o-", label=m, color=MODE_COLORS[m])
        axes[1].plot(g_ba.index, g_ba["true_event_coverage"], "o-", label=m, color=MODE_COLORS[m])
        axes[2].plot(g_ba.index, g_ba["ab_same_track_merge"], "o-", label=m, color=MODE_COLORS[m])
    axes[0].set(title="CME A Mean RET vs B/A", xlabel="B/A Ratio", ylabel="CME A RET")
    axes[1].set(title="True Event Coverage vs B/A", xlabel="B/A Ratio", ylabel="Coverage", ylim=(0.0, 1.05))
    axes[2].set(title="A/B Same-Track Merge Rate", xlabel="B/A Ratio", ylabel="Merge Rate", ylim=(-0.05, 1.05))
    axes[0].legend(fontsize=8)
    fig.suptitle("RET-D40-E Sequential CME A+B Sweep (End-to-End RD, Same PA=48°, 400/400 km/s)", fontsize=12)
    fig.savefig(out_fig / "sequential_cme_sweep_summary.png", dpi=135)
    plt.close(fig)

    # Decay sensitivity plot
    sens_df = pd.read_csv(loc / "synthetic_weight_sensitivity.csv")
    if len(sens_df):
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), layout="constrained")
        g = sens_df.groupby("variant", as_index=False)[["true_cme_ret", "stationary_leakage", "artifact_leakage"]].sum()
        axes[0].bar(g["variant"], g["true_cme_ret"], color=["#27ae60", "#1abc9c", "#16a085", "#8e44ad", "#9b59b6"])
        axes[0].set(title="True CME RET Sum (D40-E Controls)", ylabel="Total RET")
        axes[1].bar(g["variant"], g["artifact_leakage"] + g["stationary_leakage"], color=["#27ae60", "#1abc9c", "#16a085", "#8e44ad", "#9b59b6"])
        axes[1].set(title="Artifact + Stationary Leakage Sum", ylabel="Leakage RET")
        fig.suptitle("Synthetic Time-Decay Sensitivity (Weighted vs N_eff vs Unweighted Participation)", fontsize=12)
        fig.savefig(out_fig / "participation_decay_sensitivity.png", dpi=135)
        plt.close(fig)

    with np.load(loc / "synthetic_rep_viz.npz") as f:
        pa, rad = f["pa"], f["radius"]
        for tag, title_txt in (
            ("seq_ba4_sep2_same_400_400_same_pa_rd", "Sequential CME A+B (B/A=4, sep=2, Same PA)"),
            ("same_event_bright_trailing_core", "Single CME with Bright Trailing Core"),
            ("d40d_artifact_1frame_3valid", "Single-Frame Artifact (N_valid>=3, N_pos=1, N_signal=1)"),
            ("d40d_cme_outer_weak_tail_inner_hist", "Outer Weak Tail + Strong Historical Inner Signal"),
            ("d40e_rd_artifact_nv4_ns1", "D40-E Control: Single-Frame 2D RD Artifact (N_valid>=4, N_sig=1)"),
            ("d40e_rd_decay_skewed_cme", "D40-E Control: Unequal Cadence + Decay-Skewed CME"),
        ):
            if f"{tag}__input_pa_r" not in f:
                continue
            fig, axes = plt.subplots(2, 5, figsize=(21, 8), layout="constrained")
            vmax = max(float(np.quantile(f[f"{tag}__e1"], 0.995)), 1.0)
            axes[0, 0].imshow(f[f"{tag}__input_pa_r"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma")
            axes[0, 0].set(title="Input ST0 (Frame 7)", ylim=(0, 120))
            axes[0, 1].imshow(f[f"{tag}__eta"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
            axes[0, 1].set(title="Local Novelty η", ylim=(0, 120))
            axes[0, 2].imshow(f[f"{tag}__e_onset"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="cool", vmin=0.0, vmax=vmax * 0.6)
            axes[0, 2].set(title="D4 Separate E_onset", ylim=(0, 120))
            axes[0, 3].imshow(f[f"{tag}__e1_nsig"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=1.0, vmax=6.0)
            axes[0, 3].set(title="E1 Participation N_signal", ylim=(0, 120))
            axes[0, 4].imshow(f[f"{tag}__e0"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=vmax)
            axes[0, 4].set(title="E0 (Max Static)", ylim=(0, 120))
            for ax, m in zip(axes[1], PRIMARY_MODES[1:]):
                im = ax.imshow(f[f"{tag}__{m.lower()}"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=vmax)
                ax.set(title=f"{m} RET", ylim=(0, 120), xlabel="Radius (px)", ylabel="PA (°)")
                fig.colorbar(im, ax=ax, shrink=0.75)
            fig.suptitle(title_txt, fontsize=13)
            fig.savefig(out_fig / f"{tag}_d40e.png", dpi=125)
            plt.close(fig)
    print(f"[figures] synthetic figures saved in {out_fig}", flush=True)
    _render_synthetic_animations(loc)


def _render_synthetic_animations(loc: Path) -> None:
    from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
    from experiments.ret_tracking.d40b_synthetic import RADIUS, RSUN
    from experiments.ret_tracking.d40c_static import compute_local_onset_at_t
    from experiments.ret_tracking.d40c_synthetic import build_d40c_extra_scenario, build_sequential_ab_scenario
    from experiments.ret_tracking.d40d_static import compute_d4_onset_field
    from experiments.ret_tracking.d40e_static import compute_d40e_volumes_at_t, compute_participation_factors, select_d40e_velocity_map
    from experiments.ret_tracking.d40e_synthetic import build_d40e_control_scenario
    from experiments.ret_tracking.run_d22_online_ret import VELOCITY

    specs = (
        ("sequential_ab", "Sequential CME A+B (B/A=4, sep=2, same PA)", build_sequential_ab_scenario("seq_anim", 4.0, 2, 400.0, 400.0, "same_pa", "end_to_end_RD")),
        ("same_event_trailing_core", "Single CME with Bright Trailing Core", build_d40c_extra_scenario("same_event_bright_trailing_core", "same_event_bright_trailing_core")),
        ("d40e_artifact_nv4_ns1", "D40-E Single-Frame 2D RD Artifact (N_valid>=4, N_signal=1)", build_d40e_control_scenario("d40e_rd_artifact_nv4_ns1")),
    )
    for folder_name, title_txt, sc in specs:
        folder = loc / "animations" / folder_name
        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        times, p_pol, v_pol = sc["times"], sc["polar"], sc["polar_valid"]
        shared_geo = {}
        frame_data, vmax = [], 1.0
        for i in range(len(times)):
            is_first = bool(i == 0)
            win, _ = get_trailing_window_indices(times, i, 6.0)
            vol = compute_d40e_volumes_at_t(p_pol, v_pol, RADIUS, times, i, win, VELOCITY, RSUN, 3.0, _shared_geometry=shared_geo)
            pf = compute_participation_factors(vol["n_valid"], vol["n_eff"], vol["n_signal"], vol["signal_available"])
            ons = compute_local_onset_at_t(p_pol, v_pol, times, i, win, is_first, 3.0)
            sels = {m: select_d40e_velocity_map(vol, m, v_pol[i].T, VELOCITY, ons["eta"], ons["coeff_c2s"], is_first, _pf_cache=pf) for m in PRIMARY_MODES}
            d4o = compute_d4_onset_field(vol, v_pol[i].T, VELOCITY, ons["coeff_c2s"], is_first)
            vmax = max(vmax, float(np.nanquantile(np.nan_to_num(sels["E1"]["evidence"], nan=0.0), 0.995)))
            frame_data.append((p_pol[i].T, sels, d4o))

        files, rows = [], []
        for i, (inp_i, sels, d4o) in enumerate(frame_data):
            fig, axes = plt.subplots(2, 4, figsize=(18, 7.5), layout="constrained")
            for ax, m in zip(axes.flat[:6], PRIMARY_MODES):
                ev_m = np.where(sels[m]["valid"], sels[m]["evidence"], np.nan)
                im = ax.imshow(ev_m, origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=vmax)
                ax.set(title=f"{m} RET", ylim=(0, 120), xlabel="Radius (px)", ylabel="PA (°)")
            axes.flat[6].imshow(np.where(sels["E1"]["valid"], d4o["e_onset"], np.nan), origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="cool", vmin=0.0, vmax=vmax * 0.6)
            axes.flat[6].set(title="D4 Separate E_onset", ylim=(0, 120), xlabel="Radius (px)", ylabel="PA (°)")
            axes.flat[7].imshow(inp_i, origin="lower", extent=(float(RADIUS[0]), float(RADIUS[-1]), 0, 360), aspect="auto", cmap="magma")
            axes.flat[7].set(title="Preprocessed ST0", ylim=(0, 120), xlabel="Radius (px)", ylabel="PA (°)")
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

    @lru_cache(maxsize=2000)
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
        if (folder / "tracking.gif").is_file() and (folder / "tracking_contact_01.png").is_file() and (folder / "target_manifest.csv").is_file():
            print(f"[anim] {day} {folder.name} cached, skipping", flush=True)
            return
        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for i in indices:
            pair = int(d39.pair[i])
            f_out_pre = frames_dir / f"Pair{pair:03d}.png"
            if f_out_pre.is_file() and f_out_pre.stat().st_size > 1024:
                files.append(f_out_pre)
                continue
            if topic in (
                "participation_ret_comparison", "focused_upper_left", "focused_main_cme",
                "focused_stationary_leakage", "focused_artifact_multivalid", "focused_genuine_two_sample_cme",
            ):
                fig, axes = plt.subplots(2, 4, figsize=(19, 8), layout="constrained")
                for ax, m in zip(axes.flat[:6], PRIMARY_MODES):
                    ev_d = ctx["est"][m]["ev"]
                    val = np.where(ev_d["publication_valid"][i], ev_d["evidence"][i], np.nan)
                    im = ax.imshow(val, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                    ax.set(title=f"{m} RET", ylim=ylim)
                    if day == "20101212":
                        _draw_polar_boxes(ax)
                axes.flat[6].imshow(np.where(ctx["est"]["E1"]["ev"]["publication_valid"][i], ons["d4_e_onset"][i], np.nan), origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="cool", vmin=0.0, vmax=scales["ret_score"] * 0.6)
                axes.flat[6].set(title="D4 Separate E_onset", ylim=ylim)
                axes.flat[7].imshow(C.rd_image(d39, i)[::-1], origin="lower")
                axes.flat[7].set(title="Canonical Signed RD", xticks=[], yticks=[])
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.72, label="RET score")
                fig.suptitle(_title(d39, i, topic.replace("_", " ").title()))
            elif topic == "velocity_support_comparison":
                fig, axes = plt.subplots(2, 3, figsize=(16, 7.5), layout="constrained")
                for ax, m in zip(axes.flat, PRIMARY_MODES):
                    ev_d = ctx["est"][m]["ev"]
                    nv = np.where(ev_d["publication_valid"][i] & (ev_d["evidence"][i] > RESIDUAL_EPS), ev_d["n_valid"][i], np.nan)
                    im = ax.imshow(nv, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="plasma", vmin=1.0, vmax=8.0)
                    ax.set(title=f"{m} N_valid (RET>{RESIDUAL_EPS:g})", ylim=(0, 180))
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="Valid samples")
                fig.suptitle(_title(d39, i, "Winning Velocity Temporal Support N_valid (E0–E5)"))
            elif topic == "evidence_participation_comparison":
                fig, axes = plt.subplots(2, 3, figsize=(16, 7.5), layout="constrained")
                for ax, m in zip(axes.flat, PRIMARY_MODES):
                    ev_d = ctx["est"][m]["ev"]
                    ns = np.where(ev_d["publication_valid"][i] & (ev_d["evidence"][i] > RESIDUAL_EPS), ev_d["n_signal"][i], np.nan)
                    im = ax.imshow(ns, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=1.0, vmax=6.0)
                    ax.set(title=f"{m} N_signal", ylim=(0, 180))
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="N_signal")
                fig.suptitle(_title(d39, i, "Temporal Signal Participation N_signal (E0–E5)"))
            elif topic == "local_relaxation_comparison":
                fig, axes = plt.subplots(2, 3, figsize=(16, 7.5), layout="constrained")
                axes[0, 0].imshow(ons["eta"][i], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
                axes[0, 0].set(title="Raw Novelty η", ylim=(0, 180))
                for ax, m in zip(axes.flat[1:], PRIMARY_MODES[1:]):
                    ev_d = ctx["est"][m]["ev"]
                    im = ax.imshow(np.where(ev_d["publication_valid"][i], ev_d["coeff_used"][i], np.nan), origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="cividis", vmin=0.5, vmax=1.0)
                    ax.set(title=f"{m} Applied coeff_used", ylim=(0, 180))
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="Static coeff")
                fig.suptitle(_title(d39, i, "Local Novelty & Applied Relaxation Coefficients"))
            elif topic == "motion_onset_separation":
                fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), layout="constrained")
                e1_ev = np.where(ctx["est"]["E1"]["ev"]["publication_valid"][i], ctx["est"]["E1"]["ev"]["evidence"][i], np.nan)
                d4_e = np.where(ctx["est"]["E1"]["ev"]["publication_valid"][i], ons["d4_e_onset"][i], np.nan)
                im0 = axes[0].imshow(e1_ev, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                axes[0].set(title="D4 Motion (=E1)", ylim=(0, 180)); fig.colorbar(im0, ax=axes[0], shrink=0.8)
                im1 = axes[1].imshow(d4_e, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="cool", vmin=0.0, vmax=scales["ret_score"] * 0.6)
                axes[1].set(title="D4 Separate E_onset", ylim=(0, 180)); fig.colorbar(im1, ax=axes[1], shrink=0.8)
                axes[2].imshow(C.rd_image(d39, i)[::-1], origin="lower")
                axes[2].set(title="Canonical Signed RD", xticks=[], yticks=[])
                fig.suptitle(_title(d39, i, "D4 Motion vs Separate Onset"))
            elif topic == "gaussian_fit_comparison":
                fig, axes = plt.subplots(2, 3, figsize=(16, 7.5), layout="constrained")
                y_vals = [float(np.nanmax(v)) for m in PRIMARY_MODES for v in (ctx["est"][m]["ev"]["pa_time_sum"][i],) if np.isfinite(v).any()]
                y_max = (max(y_vals) * 1.1) if y_vals else 10.0
                if not np.isfinite(y_max) or y_max <= 0:
                    y_max = 10.0
                for ax, m in zip(axes.flat, PRIMARY_MODES):
                    pk, _, _, _, _, ids, _ = _q_components_at(ctx, m, i)
                    y_m = ctx["est"][m]["ev"]["pa_time_sum"][i]
                    mod = d29.model(pk, float(ctx["est"][m]["fits"][i]["background"]), y_m, pa)
                    ax.plot(pa, y_m, color="black", lw=1.0, label="Y")
                    ax.plot(pa, mod["b"] + mod["g"].sum(0), "--", color="darkorange", lw=1.0, label="B+ΣG")
                    for s_idx, g_s in enumerate(mod["g"]):
                        ax.plot(pa, g_s, lw=0.8, label=f"T{ids[s_idx]}" if ids[s_idx] > 0 else f"P{s_idx}")
                    ax.set(title=f"{m}: k={len(pk)}", xlim=(0, 360), ylim=(0, y_max))
                    ax.legend(fontsize=5.5, ncol=2)
                fig.suptitle(_title(d39, i, "Gaussian Fitting Across Modes (E0–E5)"))
            elif topic in ("rd_tracking_overlay_comparison", "focused_pair039_interruption"):
                rd_rgb = C.rd_image(d39, i)
                fig, axes = plt.subplots(2, 6, figsize=(21, 8), layout="constrained")
                for col, m in enumerate(PRIMARY_MODES):
                    ov = ctx["est"][m]["overlay"]
                    rows_all = ov.rows(i, "H0", "O1", active=True)
                    states = [(tid, "expired" if ov.expired.get(tid, 10**9) <= i else
                               "birth" if any(x["track"] == tid and x["state"] == "confirm" for x in ov.trace[i]["objects"]) else
                               "associated" if any(jj == i for jj, _ in z) else "unsupported")
                              for tid, z in sorted(rows_all.items())]
                    age_q_arr = composite(rd_rgb, i, d39.utc, rows_all, lambda jj, kk, _m=m: get_cart_maps(_m, jj, kk), 0, scales["q_scale"])
                    axes[0, col].imshow(np.asarray(labels(age_q_arr, states))[::-1], origin="lower")
                    if topic == "focused_pair039_interruption":
                        _draw_cart_rois(axes[0, col], cart_ul, cart_box)
                    axes[0, col].set(title=f"{m}: Age-faded Q", xticks=[], yticks=[])
                    axes[1, col].imshow(rd_rgb[::-1], origin="lower")
                    for tid, z_list in rows_all.items():
                        col_t = track_color(tid) / 255.0
                        for jj, kk in z_list:
                            al = float(age_factor((int(d39.utc[i]) - int(d39.utc[jj])) / 1e9))
                            _contours(axes[1, col], get_cart_maps(m, jj, kk)[0], scales["q_scale"], color=col_t, alpha=al)
                    axes[1, col].set(title=f"{m}: Age-faded Contours", xticks=[], yticks=[])
                fig.suptitle(_title(d39, i, "Patch-Free Causal Tracking Overlays (E0–E5)" if topic == "rd_tracking_overlay_comparison" else "Focused Pair 039 Track Interruption Comparison (E0–E5)"))

            f_out = frames_dir / f"Pair{pair:03d}.png"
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
        make_anim(loc / "focused_pair039_interruption", np.flatnonzero(np.isin(d39.pair, range(36, 43))), "focused_pair039_interruption", ylim=(20, 80))
        make_anim(loc / "focused_main_cme", focus_idx, "focused_main_cme", ylim=(90, 150))
        make_anim(loc / "focused_stationary_leakage", target, "focused_stationary_leakage", ylim=(250, 290))
    elif day == "20240503":
        make_anim(loc / "focused_artifact_multivalid", target, "focused_artifact_multivalid", ylim=(190, 250))
    elif day == "20240510":
        make_anim(loc / "focused_genuine_two_sample_cme", target, "focused_genuine_two_sample_cme", ylim=(0, 180))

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

