"""Visualizations A-E, synthetic A/B figures, and target-day animations for RET-D40-C."""
from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import contourpy
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from experiments.ret_tracking import run_d29_gaussian as d29
from experiments.ret_tracking.d1_score_volume_engine import get_trailing_window_indices
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d33_inputs import records
from experiments.ret_tracking.d39_accumulate import owned
from experiments.ret_tracking.d40_overlay import Overlay, age_factor, composite, labels, track_color
from experiments.ret_tracking.d40_review import export
from experiments.ret_tracking.d40b_pipeline import DAYS, load_inputs
from experiments.ret_tracking.d40c_pipeline import OUT
from experiments.ret_tracking.d40c_static import PRIMARY_MODES
from experiments.ret_tracking.run_d39 import Inputs as D39Inputs

C = ref.fig
LEVELS = (0.10, 0.25, 0.50, 0.75)
COMPACT_MODES = ("C0", "C1-A", "C1-B", "C2-S", "C3-A", "C3-B")
FULL_ANIM_TOPICS = (
    "static_and_onset_comparison",
    "ret_comparison",
    "motion_vs_onset_separation",
    "gaussian_fit_comparison",
    "temporal_support_comparison",
    "rd_contour_comparison",
    "rd_tracking_overlay_comparison",
)


def _quant(arr: np.ndarray, q: float) -> float:
    v = np.abs(arr[np.isfinite(arr)])
    return float(np.quantile(v, q)) if v.size and np.any(v) else 1.0


def _title(d39: D39Inputs, i: int, extra: str = "") -> str:
    ns = pd.Timestamp(int(d39.utc[i]), unit="ns", tz="UTC")
    base = f"Pair {d39.pair[i]:03d} | {ns:%Y-%m-%d %H:%M:%S UTC} | {d39.meta.qc.iloc[i]}"
    return f"{base} | {extra}" if extra else base


def _draw_polar_boxes(ax) -> None:
    ax.plot([22.0, 122.5, 122.5, 22.0, 22.0], [20.0, 20.0, 80.0, 80.0, 20.0], color="cyan", lw=0.75)
    ax.plot([40.0, 60.0, 60.0, 40.0, 40.0], [40.0, 40.0, 60.0, 60.0, 40.0], color="lime", lw=1.0)


def _cart_roi_masks(d39: D39Inputs):
    pa = d39.sampler.pa
    rad = d39.sampler.radius
    ul = (pa >= 20.0) & (pa <= 80.0) & (rad >= 22.0) & (rad <= 122.5)
    box = (pa >= 40.0) & (pa <= 60.0) & (rad >= 40.0) & (rad <= 60.0)
    return ul, box


def _draw_cart_rois(ax, cart_ul, cart_box) -> None:
    if cart_ul is not None and cart_ul.any():
        ax.contour(cart_ul.astype(float), [0.5], colors=["cyan"], linewidths=0.7)
    if cart_box is not None and cart_box.any():
        ax.contour(cart_box.astype(float), [0.5], colors=["lime"], linewidths=1.0)


def _polar_to_cart(d39: D39Inputs, i: int, field_pa_r: np.ndarray, pub_mask: np.ndarray) -> np.ndarray:
    support = d39.sampler.support(pub_mask, d39.valid[i])
    return np.where(support, d39.sampler.sample(np.where(pub_mask, np.nan_to_num(field_pa_r, nan=0.0), 0.0)), np.nan)


def _ray(ax, d39: D39Inputs, pa_deg: float, color, ls: str) -> None:
    x, y = pa_r_to_xy(pa_deg, np.asarray([d39.rad[0], d39.rad[-1]]), d39.sx, d39.sy)
    ax.plot(x, y, color=color, ls=ls, lw=0.8)


def _contours(ax, field: np.ndarray, scale: float, color=None, alpha: float = 1.0) -> None:
    if field is None or not np.isfinite(field).any():
        return
    vmax = float(np.nanmax(field))
    if vmax <= 0:
        return
    g = contourpy.contour_generator(z=np.ma.masked_invalid(field))
    cols = ["#6df6ff", "#ffca22", "#ff906b", "#fff6f5"]
    for j, frac in enumerate(LEVELS):
        lvl = frac * scale
        if 0 < lvl < vmax:
            for seg in g.lines(lvl):
                ax.plot(seg[:, 0], seg[:, 1], color=cols[j] if color is None else color, lw=0.8 + 0.2 * j, alpha=alpha)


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
        keep = [int(np.flatnonzero(d39.pair == p)[0]) for p in (38, 39, 40)]
        rd_scale = float(np.quantile(np.abs(d39.rd[d39.valid]), 0.99))
        pre_scale = _quant(inp["polar"][0][keep], 0.995)
        out_scale = _quant(est["C0"]["ev"]["outward"][keep], 0.995)
        ret_scale = _quant(np.stack([est[m]["ev"]["evidence"][keep] for m in ("C0", "C1-B", "C2-S", "C3-B")]), 0.995)
        c0_pos = est["C0"]["ev"]["evidence"][est["C0"]["ev"]["evidence"] > 0]
        q_scale = float(np.quantile(c0_pos, 0.99)) if len(c0_pos) else 1.0
    else:
        rd_scale = float(np.quantile(np.abs(d39.rd[d39.valid]), 0.99))
        pre_scale = _quant(inp["polar"][0], 0.995)
        out_scale = _quant(est["C0"]["ev"]["outward"], 0.995)
        ret_scale = _quant(est["C0"]["ev"]["evidence"], 0.995)
        c0_pos = est["C0"]["ev"]["evidence"][est["C0"]["ev"]["evidence"] > 0]
        q_scale = float(np.quantile(c0_pos, 0.99)) if len(c0_pos) else 1.0

    scales = dict(rd_dns=rd_scale, pre_std=pre_scale, outward_score=out_scale, ret_score=ret_scale, q_scale=q_scale)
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
    dec = e["decs"][i]
    ids = np.asarray(dec["ids"], dtype=int)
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

    # Visualization A1: Motivating cell (20101212 Pair 038, PA=51, R=47.125, v=300 km/s) 4-panel diagnosis
    i38 = int(np.flatnonzero(d39.pair == 38)[0])
    df_prof = pd.read_csv(loc / "static_temporal_profiles.csv")
    df_loo = pd.read_csv(loc / "leave_one_out_audit.csv")
    df_src = pd.read_csv(loc / "static_source_radius_comparison.csv")

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    # Panel 1: PA 51 deg time-radius ST0 strip (Pairs 32..42)
    idx_strip = [int(np.flatnonzero(d39.pair == p)[0]) for p in range(32, 43) if np.any(d39.pair == p)]
    strip = np.stack([inp["polar"][0][ii, :, 51] for ii in idx_strip])
    im = axes[0, 0].imshow(strip, origin="lower", extent=(float(rad[0]), float(rad[-1]), d39.pair[idx_strip[0]] - 0.5, d39.pair[idx_strip[-1]] + 0.5),
                           aspect="auto", cmap="magma", vmin=0.0, vmax=scales["pre_std"])
    mot_prof = df_prof[(df_prof["category"] == "0_motivating_pa51_r47") & (df_prof["velocity_tag"] == "v300_ref")].sort_values("witness_pair")
    if len(mot_prof):
        axes[0, 0].plot(mot_prof["outward_radius"], mot_prof["witness_pair"], "o-", color="lime", lw=1.6, label="Outward v=300 km/s (A)")
        axes[0, 0].axvline(float(mot_prof["rho_B0"].iloc[0]), color="cyan", ls="--", lw=1.5, label=f"ρ_B0={mot_prof['rho_B0'].iloc[0]:.2f} px (B)")
    axes[0, 0].set(title="PA 51° Space–Time Preprocessed ST0 (Pairs 32–42)", xlabel="Radius (px)", ylabel="Pair Index", xlim=(20, 80))
    axes[0, 0].legend(fontsize=8)
    fig.colorbar(im, ax=axes[0, 0], shrink=0.8, label="Preprocessed ST0 (std)")

    # Panel 2: Pair 038 motivating cell Leave-one-out comparison (O - B0, O - Btm, O - Bpersist)
    mot_loo = df_loo[df_loo["category"] == "0_motivating_pa51_r47"]
    x_pos = np.arange(len(mot_loo))
    w_bar = 0.24
    axes[0, 1].bar(x_pos - w_bar, mot_loo["signed_b0"], width=w_bar, label="O - B0")
    axes[0, 1].bar(x_pos, mot_loo["signed_btm"], width=w_bar, label="O - Btm")
    axes[0, 1].bar(x_pos + w_bar, mot_loo["signed_bp"], width=w_bar, label="O - Bpersist")
    axes[0, 1].axhline(0.0, color="black", lw=1.0, ls="--")
    lbls = [f"drop={r.drop_pair}" if r.drop_pair != "NONE" else "ALL" for r in mot_loo.itertuples()]
    axes[0, 1].set_xticks(x_pos, lbls)
    axes[0, 1].set(title="Motivating Cell (PA51°, R=47.125, v=300): Leave-One-Out", ylabel="Signed Score (RET units)")
    axes[0, 1].legend(fontsize=8)

    # Panel 3: Witness sample comparison at (PA51, R=47.125, v=300)
    if len(mot_prof):
        xp = np.arange(len(mot_prof))
        axes[1, 0].bar(xp - 0.18, mot_prof["outward_sample"], width=0.36, color="#2ecc71", label="Outward sample (CME A)")
        axes[1, 0].bar(xp + 0.18, mot_prof["static_rho_b0_sample"], width=0.36, color="#e74c3c", label="ρ=29.04 px sample (CME B)")
        axes[1, 0].axhline(float(mot_prof["outward_mean"].iloc[0]), color="#27ae60", ls="--", label=f"Outward={mot_prof['outward_mean'].iloc[0]:.2f}")
        axes[1, 0].axhline(float(mot_prof["B0"].iloc[0]), color="#c0392b", ls="--", label=f"B0={mot_prof['B0'].iloc[0]:.2f}")
        axes[1, 0].axhline(float(mot_prof["Bpersist"].iloc[0]), color="#2980b9", ls="-.", label=f"Bpersist={mot_prof['Bpersist'].iloc[0]:.2f}")
        axes[1, 0].set_xticks(xp, [f"P{int(p)} (w={w:.2f})" for p, w in zip(mot_prof["witness_pair"], mot_prof["weight"])])
        axes[1, 0].set(title="Witness Samples & Persistence Weighting (ρ_B0 = 29.04 px)", ylabel="Preprocessed ST0")
        axes[1, 0].legend(fontsize=8)

    # Panel 4: Mode RET vs Outward/Static along PA=51 at Pair 038
    p38_pa51 = df_src[(df_src["pair"] == 38) & (df_src["pa"] == 51.0)].sort_values("radius")
    for m_plot, col in (("C0", "black"), ("C1-A", "#8e44ad"), ("C1-B", "#2980b9"), ("C2-S", "#e67e22"), ("C3-A", "#16a085"), ("C3-B", "#d35400")):
        axes[1, 1].plot(p38_pa51["radius"], p38_pa51[f"{m_plot}_ret"], lw=1.6, label=m_plot, color=col)
    axes[1, 1].axvline(47.125, color="red", ls=":", lw=1.2, label="Motivating R=47.125")
    axes[1, 1].set(title="Pair 038 PA 51° Focused Radial Profile (R 40–60 px)", xlabel="Radius (px)", ylabel="Positive RET score")
    axes[1, 1].legend(fontsize=8, ncol=2)
    fig.suptitle("RET-D40-C First-Priority Diagnosis: 2010-12-12 Pair 038 PA 51°, R=47.125 px", fontsize=13)
    fig.savefig(out_fig / "Pair038_PA51_R47_diagnosis.png", dpi=135)
    plt.close(fig)

    # Visualization A2 & C & D & E for Pairs 038, 039, 040
    for pair in (38, 39, 40):
        i = int(np.flatnonzero(d39.pair == pair)[0])
        rd_rgb = C.rd_image(d39, i)
        out_vmax = scales["outward_score"]
        ret_vmax = scales["ret_score"]

        # 1. Multi-mode stage comparison (4x5): RD, Pre, Outward, B0, Btm, Bpersist, Static_C2S, Static_C3B, RET C0..C3-B
        fig, axes = plt.subplots(3, 5, figsize=(21, 11), layout="constrained")
        axes[0, 0].imshow(rd_rgb[::-1], origin="lower")
        _draw_cart_rois(axes[0, 0], cart_ul, cart_box)
        axes[0, 0].set(title="Canonical Signed RD (DN/s)", xticks=[], yticks=[])

        def show_p(ax, arr, title, cmap="magma", vmin=0.0, vmax=ret_vmax, unit="RET score"):
            im0 = ax.imshow(arr, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set(title=title, xlabel="Radius (px)", ylabel="PA (°)", ylim=(0, 180))
            _draw_polar_boxes(ax)
            fig.colorbar(im0, ax=ax, shrink=0.72, label=unit)

        show_p(axes[0, 1], inp["polar"][0][i].T, "Preprocessed Pos ST0", vmax=scales["pre_std"], unit="std")
        show_p(axes[0, 2], ctx["est"]["C0"]["ev"]["outward"][i], "C0 Outward Score", vmax=out_vmax)
        show_p(axes[0, 3], ctx["est"]["C0"]["ev"]["static"][i], "C0 Static B0", vmax=out_vmax)
        show_p(axes[0, 4], ctx["est"]["C1-A"]["ev"]["static"][i], "C1-A Static Btm", vmax=out_vmax)

        show_p(axes[1, 0], ctx["est"]["C1-B"]["ev"]["static"][i], "C1-B Static Bpersist", vmax=out_vmax)
        show_p(axes[1, 1], ctx["est"]["C1-C"]["ev"]["static"][i], "C1-C Matched Btm", vmax=out_vmax)
        show_p(axes[1, 2], ons["eta"][i], "Local Onset η ∈ [0,1]", cmap="viridis", vmax=1.0, unit="η")
        show_p(axes[1, 3], ons["coeff_c2s"][i], "C2-S Local Coeff (1-0.5η)", cmap="cividis", vmin=0.5, vmax=1.0, unit="c_local")
        show_p(axes[1, 4], ctx["est"]["C3-B"]["ev"]["static"][i], "C3-B Static (c·Bpersist)", vmax=out_vmax)

        for idx_m, m in enumerate(("C0", "C1-B", "C2-S", "C3-A", "C3-B")):
            ev_d = ctx["est"][m]["ev"]
            show_p(axes[2, idx_m], np.where(ev_d["publication_valid"][i], ev_d["evidence"][i], np.nan), f"{m} Final RET")

        fig.suptitle(_title(d39, i, "RET-D40-C Stage Comparison (Common Fixed Scales)"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_stage_comparison.png", dpi=130)
        plt.close(fig)

        # 2. Visualization D: Motion vs Relaxed vs Local Onset Increment
        fig, axes = plt.subplots(2, 4, figsize=(18, 8), layout="constrained")
        for col, (m_rel, m_base) in enumerate((("C2-S", "C0"), ("C3-A", "C1-A"), ("C3-B", "C1-B"))):
            ev_d = ctx["est"][m_rel]["ev"]
            pub = ev_d["publication_valid"][i]
            vm = np.where(pub, ev_d["v_motion"][i], np.nan)
            vi = np.where(pub, ev_d["v_onset_increment"][i], np.nan)
            im_m = axes[0, col].imshow(vm, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=ret_vmax)
            axes[0, col].set(title=f"Motion-Only Baseline ({m_base})", ylim=(0, 180)); _draw_polar_boxes(axes[0, col])
            fig.colorbar(im_m, ax=axes[0, col], shrink=0.75)
            im_i = axes[1, col].imshow(vi, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="inferno", vmin=0.0, vmax=ret_vmax)
            axes[1, col].set(title=f"{m_rel} Onset Increment (V_rel - V_mot)", ylim=(0, 180)); _draw_polar_boxes(axes[1, col])
            fig.colorbar(im_i, ax=axes[1, col], shrink=0.75)

        axes[0, 3].imshow(ons["eta"][i], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        axes[0, 3].set(title="Onset Novelty η (All PA 0-360°)", xlabel="Radius (px)", ylabel="PA (°)")
        _draw_polar_boxes(axes[0, 3])
        im_r = axes[1, 3].imshow(ctx["est"]["C3-B"]["ev"]["v_onset_increment"][i], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="inferno", vmin=0.0, vmax=ret_vmax)
        axes[1, 3].set(title="C3-B Increment (All PA 0-360°)", xlabel="Radius (px)", ylabel="PA (°)")
        _draw_polar_boxes(axes[1, 3])
        fig.colorbar(im_r, ax=axes[1, 3], shrink=0.75)
        fig.suptitle(_title(d39, i, "Visualization D: Motion Evidence vs Local-Onset Increment"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_onset_separation.png", dpi=130)
        plt.close(fig)

        # 3. Visualization C & E: Support n_valid, Gaussian Fits & Patch-free Causal Overlay (C0, C1-B, C2-S, C3-B)
        fig, axes = plt.subplots(3, 4, figsize=(18, 13), layout="constrained")
        show_4 = ("C0", "C1-B", "C2-S", "C3-B")
        y_vals = [float(np.nanmax(ctx["est"][m]["ev"]["pa_time_sum"][i])) for m in show_4]
        y_max = max(max(y_vals) * 1.12, 10.0)
        for col, m in enumerate(show_4):
            ev_d = ctx["est"][m]["ev"]
            nv = np.where(ev_d["publication_valid"][i] & (ev_d["evidence"][i] > 0), ev_d["n_valid"][i], np.nan)
            im_n = axes[0, col].imshow(nv, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="plasma", vmin=1.0, vmax=8.0)
            axes[0, col].set(title=f"{m}: Winning n_valid", ylim=(0, 180)); _draw_polar_boxes(axes[0, col])
            fig.colorbar(im_n, ax=axes[0, col], shrink=0.7)

            pk, w, _, _, q_pol, ids, pub = _q_components_at(ctx, m, i)
            y_m = ev_d["pa_time_sum"][i]
            mod = d29.model(pk, float(ctx["est"][m]["fits"][i]["background"]), y_m, pa)
            axes[1, col].plot(pa, y_m, color="black", lw=1.1, label="Y")
            axes[1, col].plot(pa, mod["b"] + mod["g"].sum(0), "--", color="darkorange", lw=1.0, label="B+ΣG")
            for s_idx, g_s in enumerate(mod["g"]):
                axes[1, col].plot(pa, g_s, lw=0.8, label=f"T{ids[s_idx]}" if ids[s_idx] > 0 else f"P{s_idx}")
            axes[1, col].set(title=f"{m}: F3 Fit (k={len(pk)})", xlim=(0, 180), ylim=(0, y_max), xlabel="PA (°)")
            axes[1, col].legend(fontsize=6, ncol=2)

            ov = ctx["est"][m]["overlay"]
            rows_all = ov.rows(i, "H0", "O1", active=True)
            states = [(tid, "expired" if ov.expired.get(tid, 10**9) <= i else
                       "birth" if any(x["track"] == tid and x["state"] == "confirm" for x in ov.trace[i]["objects"]) else
                       "associated" if any(jj == i for jj, _ in z) else "unsupported")
                      for tid, z in sorted(rows_all.items())]

            def _get_cart_m(jj, kk, _m=m):
                pk2, w2, _, _, qp2, _, pub2 = _q_components_at(ctx, _m, jj)
                if kk >= len(pk2):
                    b = np.full(d39.rd.shape[1:], np.nan)
                    return np.stack((b, b, b, b, b))
                cq = _polar_to_cart(d39, jj, qp2[kk], pub2)
                cw = np.interp(d39.sampler.pa, pa, w2[kk], period=360.0)
                cs = np.where(d39.valid[jj] & d39.available[jj], d39.rd[jj], np.nan)
                return owned(cq, cs, cw)

            age_arr = composite(rd_rgb, i, d39.utc, rows_all, _get_cart_m, 0, scales["q_scale"])
            axes[2, col].imshow(np.asarray(labels(age_arr, states))[::-1], origin="lower")
            axes[2, col].set(title=f"{m}: Causal Age-Faded Overlay", xticks=[], yticks=[])
        fig.suptitle(_title(d39, i, "Visualizations C & E: Support, Gaussians & Causal Tracking"), fontsize=13)
        fig.savefig(out_fig / f"Pair{pair:03d}_gaussian_tracking.png", dpi=130)
        plt.close(fig)

    print(f"[figures] 20101212 focus figures saved in {out_fig}", flush=True)


def render_synthetic_figures(root: Path) -> None:
    loc = root / "synthetic"
    out_fig = loc / "figures"
    out_fig.mkdir(parents=True, exist_ok=True)
    df_sw = pd.read_csv(loc / "sequential_cme_sweep.csv")
    df_sum = pd.read_csv(loc / "synthetic_summary.csv")

    # 1. Synthetic Visualization B1: Sequential A & B Frame-7 Stage & Mode Comparison
    with np.load(loc / "synthetic_rep_viz.npz") as f:
        pa, rad = f["pa"], f["radius"]
        for tag, title_txt in (
            ("seq_ba4_sep2_same_400_400_same_pa_rd", "Sequential CME A+B (B/A=4, sep=2, same PA=48°, 400/400 km/s)"),
            ("seq_ba2_sep2_fast_b_360_720_partial_pa_rd", "Sequential CME A+B (B/A=2, sep=2, partial PA 48/58°, 360/720 km/s)"),
            ("same_event_bright_trailing_core", "Control: Single CME with Bright Trailing Core"),
            ("fluctuating_stationary_onset", "Control: Fluctuating Stationary Feature Step-Up"),
        ):
            fig, axes = plt.subplots(2, 4, figsize=(18, 8), layout="constrained")
            inp = f[f"{tag}__input"]
            vmax = max(float(np.quantile(np.abs(f[f"{tag}__C3-B__ev"]), 0.995)), 1.0)
            im0 = axes[0, 0].imshow(inp, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma")
            axes[0, 0].set(title="Preprocessed ST0 (Frame 7)", ylim=(0, 120)); fig.colorbar(im0, ax=axes[0, 0], shrink=0.75)
            im_e = axes[0, 1].imshow(f[f"{tag}__eta"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
            axes[0, 1].set(title="Local Onset η", ylim=(0, 120)); fig.colorbar(im_e, ax=axes[0, 1], shrink=0.75)
            for ax, m in zip(axes.flat[2:], ("C0", "C1-A", "C1-B", "C2-S", "C3-A", "C3-B")):
                im_m = ax.imshow(f[f"{tag}__{m}__ev"], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=vmax)
                ax.set(title=f"{m} RET", ylim=(0, 120), xlabel="Radius (px)", ylabel="PA (°)")
                fig.colorbar(im_m, ax=ax, shrink=0.75)
            fig.suptitle(title_txt, fontsize=13)
            fig.savefig(out_fig / f"{tag}_comparison.png", dpi=130)
            plt.close(fig)

    # 2. Sequential CME Sweep Summary Curves across B/A & onset separation
    sub_rd = df_sw[(df_sw["input_type"] == "end_to_end_RD") & (df_sw["speed_regime"] == "same_400_400") & (df_sw["pa_overlap"] == "same_pa")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), layout="constrained")
    for m in PRIMARY_MODES:
        g_ba = sub_rd[sub_rd["estimator"] == m].groupby("b_over_a")[["cme_a_ret", "cme_b_ret", "true_event_coverage"]].mean()
        axes[0].plot(g_ba.index, g_ba["cme_a_ret"], "o-", label=m)
        axes[1].plot(g_ba.index, g_ba["cme_b_ret"], "o-", label=m)
        axes[2].plot(g_ba.index, g_ba["true_event_coverage"], "o-", label=m)
    axes[0].set(title="CME A Mean RET vs B/A", xlabel="B/A Brightness Ratio", ylabel="CME A RET")
    axes[1].set(title="CME B Mean RET vs B/A", xlabel="B/A Brightness Ratio", ylabel="CME B RET")
    axes[2].set(title="True Event Track Coverage vs B/A", xlabel="B/A Brightness Ratio", ylabel="Coverage", ylim=(0, 1.05))
    axes[0].legend(fontsize=8, ncol=2)
    fig.suptitle("Controlled Sequential CME A + B Sweep (End-to-End RD, Same PA=48°, 400/400 km/s)", fontsize=12)
    fig.savefig(out_fig / "sequential_cme_sweep_summary.png", dpi=135)
    plt.close(fig)

    # 3. Synthetic Leakage & Track Quality Comparison across Kinds
    kinds = [k for k in df_sum["kind"].unique() if k in ("d40b_end_to_end", "d40c_stationary", "d40c_artifact", "same_event_substructure", "sequential_ab")]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), layout="constrained")
    piv_leak = df_sum[df_sum["kind"].isin(kinds)].pivot(index="kind", columns="estimator", values="stationary_leakage")[list(PRIMARY_MODES)]
    piv_cov = df_sum[df_sum["kind"].isin(kinds)].pivot(index="kind", columns="estimator", values="true_event_coverage")[list(PRIMARY_MODES)]
    piv_leak.plot(kind="bar", ax=axes[0], title="Stationary Leakage by Control Kind")
    piv_cov.plot(kind="bar", ax=axes[1], title="True Event Track Coverage by Control Kind")
    fig.savefig(out_fig / "synthetic_control_summary.png", dpi=130)
    plt.close(fig)
    print(f"[figures] synthetic figures saved in {out_fig}", flush=True)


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
            blank = np.full(d39.rd.shape[1:], np.nan)
            return np.stack((blank, blank, blank, blank, blank))
        cq = _polar_to_cart(d39, frame_i, q_pol[slot], pub)
        cw = np.interp(d39.sampler.pa, pa, w_all[slot], period=360.0)
        cs = np.where(d39.valid[frame_i] & d39.available[frame_i], d39.rd[frame_i], np.nan)
        return owned(cq, cs, cw)

    def get_cart_q(m: str, frame_i: int, slot: int):
        return get_cart_maps(m, frame_i, slot)[0]

    def make_anim(folder: Path, indices: np.ndarray, topic: str) -> None:
        frames_dir = folder / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        files = []
        for i in indices:
            pair = int(d39.pair[i])
            if topic == "static_and_onset_comparison":
                fig, axes = plt.subplots(2, 4, figsize=(16, 7), layout="constrained")
                for ax, m in zip(axes.flat[:7], PRIMARY_MODES):
                    im = ax.imshow(ctx["est"][m]["ev"]["static"][i], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360),
                                   aspect="auto", cmap="magma", vmin=0.0, vmax=scales["outward_score"])
                    ax.set(title=f"{m} Static", ylim=(0, 180))
                    if day == "20101212":
                        _draw_polar_boxes(ax)
                im_e = axes.flat[7].imshow(ons["eta"][i], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360),
                                           aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
                axes.flat[7].set(title="Local Onset η", ylim=(0, 180))
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="Static / η")
                fig.suptitle(_title(d39, i, "Static Estimators & Local Onset η"))
            elif topic == "ret_comparison":
                fig, axes = plt.subplots(2, 4, figsize=(16, 7), layout="constrained")
                for ax, m in zip(axes.flat[:7], PRIMARY_MODES):
                    ev_d = ctx["est"][m]["ev"]
                    val = np.where(ev_d["publication_valid"][i], ev_d["evidence"][i], np.nan)
                    im = ax.imshow(val, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360),
                                   aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                    ax.set(title=f"{m} RET", ylim=(0, 180))
                    if day == "20101212":
                        _draw_polar_boxes(ax)
                axes.flat[7].imshow(C.rd_image(d39, i)[::-1], origin="lower")
                axes.flat[7].set(title="Canonical Signed RD", xticks=[], yticks=[])
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="RET score")
                fig.suptitle(_title(d39, i, "Final Positive RET (C0–C3-B)"))
            elif topic == "motion_vs_onset_separation":
                fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
                for col, m in enumerate(("C2-S", "C3-A", "C3-B")):
                    ev_d = ctx["est"][m]["ev"]
                    pub = ev_d["publication_valid"][i]
                    axes[0, col].imshow(np.where(pub, ev_d["v_motion"][i], np.nan), origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                    axes[0, col].set(title=f"{m}: V_motion", ylim=(0, 180))
                    im = axes[1, col].imshow(np.where(pub, ev_d["v_onset_increment"][i], np.nan), origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="inferno", vmin=0.0, vmax=scales["ret_score"])
                    axes[1, col].set(title=f"{m}: V_onset_inc", ylim=(0, 180))
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="RET score")
                fig.suptitle(_title(d39, i, "Motion Baseline vs Local-Onset Increment"))
            elif topic == "gaussian_fit_comparison":
                fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
                y_vals = [float(np.nanmax(v)) for m in COMPACT_MODES for v in (ctx["est"][m]["ev"]["pa_time_sum"][i],) if np.isfinite(v).any()]
                y_max = (max(y_vals) * 1.1) if y_vals else 10.0
                if not np.isfinite(y_max) or y_max <= 0:
                    y_max = 10.0
                for ax, m in zip(axes.flat, COMPACT_MODES):
                    pk, _, _, _, _, ids, _ = _q_components_at(ctx, m, i)
                    y_m = ctx["est"][m]["ev"]["pa_time_sum"][i]
                    mod = d29.model(pk, float(ctx["est"][m]["fits"][i]["background"]), y_m, pa)
                    ax.plot(pa, y_m, color="black", lw=1.0, label="Y")
                    ax.plot(pa, mod["b"] + mod["g"].sum(0), "--", color="darkorange", lw=1.0, label="B+ΣG")
                    for s_idx, g_s in enumerate(mod["g"]):
                        ax.plot(pa, g_s, lw=0.8, label=f"T{ids[s_idx]}" if ids[s_idx] > 0 else f"P{s_idx}")
                    ax.set(title=f"{m}: k={len(pk)}", xlim=(0, 360), ylim=(0, y_max))
                    ax.legend(fontsize=6, ncol=2)
                fig.suptitle(_title(d39, i, "Gaussian Fits Across Modes"))
            elif topic == "temporal_support_comparison":
                fig, axes = plt.subplots(2, 3, figsize=(14, 7), layout="constrained")
                for ax, m in zip(axes.flat, COMPACT_MODES):
                    ev_d = ctx["est"][m]["ev"]
                    nv = np.where(ev_d["publication_valid"][i] & (ev_d["evidence"][i] > 0), ev_d["n_valid"][i], np.nan)
                    im = ax.imshow(nv, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="plasma", vmin=1.0, vmax=8.0)
                    ax.set(title=f"{m} n_valid", ylim=(0, 180))
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="Valid samples")
                fig.suptitle(_title(d39, i, "Temporal Support (n_valid where RET > 0)"))
            elif topic == "rd_contour_comparison":
                fig, axes = plt.subplots(2, 3, figsize=(14, 8), layout="constrained")
                rd_rgb = C.rd_image(d39, i)
                for ax, m in zip(axes.flat, COMPACT_MODES):
                    ax.imshow(rd_rgb[::-1], origin="lower")
                    if day == "20101212":
                        _draw_cart_rois(ax, cart_ul, cart_box)
                    pk, _, _, _, _, ids, _ = _q_components_at(ctx, m, i)
                    for s_idx in range(len(pk)):
                        tid = int(ids[s_idx])
                        col = (track_color(tid) / 255.0) if tid > 0 else np.array([1.0, 0.85, 0.2])
                        _contours(ax, get_cart_q(m, i, s_idx), scales["q_scale"], color=col)
                        c_p, sig_p, _ = pk[s_idx]
                        for off in (0, -1, 1):
                            _ray(ax, d39, (c_p + off * sig_p) % 360.0, col, "-" if off == 0 else "--")
                    ax.set(title=f"{m} (k={len(pk)})", xticks=[], yticks=[])
                fig.suptitle(_title(d39, i, "Canonical RD + Angular Rays + Q Contours"))
            elif topic == "rd_tracking_overlay_comparison":
                rd_rgb = C.rd_image(d39, i)
                fig, axes = plt.subplots(2, 4, figsize=(15, 8), layout="constrained")
                for col, m in enumerate(("C0", "C1-B", "C2-S", "C3-B")):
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
                            _contours(axes[1, col], get_cart_q(m, jj, kk), scales["q_scale"], color=col_t, alpha=al)
                    axes[1, col].set(title=f"{m}: Age-faded Contours", xticks=[], yticks=[])
                fig.suptitle(_title(d39, i, "Patch-Free Causal Tracking Overlays (C0, C1-B, C2-S, C3-B)"))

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
