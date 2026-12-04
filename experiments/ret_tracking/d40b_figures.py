"""Fixed-scale stage visualizations, source-radius diagnostics, RD contours, and target-day animations for RET-D40-B."""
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
from PIL import Image

from experiments.ret_tracking import run_d29_gaussian as d29
from experiments.ret_tracking.d2_front_kinematics import pa_r_to_xy
from experiments.ret_tracking.d29_gaussian import partition
from experiments.ret_tracking.d29_review import ref
from experiments.ret_tracking.d33_inputs import records
from experiments.ret_tracking.d39_accumulate import owned
from experiments.ret_tracking.d40_overlay import Overlay, age_factor, composite, labels, track_color
from experiments.ret_tracking.d40_review import export
from experiments.ret_tracking.d40b_audit import build_rois
from experiments.ret_tracking.d40b_pipeline import DAYS, OUT, load_inputs
from experiments.ret_tracking.d40b_static import ESTIMATORS, ESTIMATOR_LABELS
from experiments.ret_tracking.run_d39 import Inputs as D39Inputs

C = ref.fig
LEVELS = (0.10, 0.25, 0.50, 0.75)
COMPACT_EST = ("S0", "S4", "S5", "S6")
FULL_ANIM_TOPICS = (
    "static_estimator_comparison",
    "ret_comparison",
    "gaussian_fit_comparison",
    "gaussian_ownership_comparison",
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


def _draw_polar_boxes(ax, rois_pa_range=True) -> None:
    # Focused box: PA 40-60, R 40-60; Upper-left wedge: PA 20-80, R 22-122.5
    ax.plot([22.0, 122.5, 122.5, 22.0, 22.0], [20.0, 20.0, 80.0, 80.0, 20.0], color="cyan", lw=0.75)
    if rois_pa_range:
        ax.plot([40.0, 60.0, 60.0, 40.0, 40.0], [40.0, 40.0, 60.0, 60.0, 40.0], color="lime", lw=1.0)


def _draw_cart_rois(ax, cart_ul: np.ndarray, cart_box: np.ndarray) -> None:
    if cart_ul is not None and cart_ul.any():
        ax.contour(cart_ul.astype(float), [0.5], colors=["cyan"], linewidths=0.7)
    if cart_box is not None and cart_box.any():
        ax.contour(cart_box.astype(float), [0.5], colors=["lime"], linewidths=1.0)


def _cart_roi_masks(d39: D39Inputs):
    pa = d39.sampler.pa
    rad = d39.sampler.radius
    ul = (pa >= 20.0) & (pa <= 80.0) & (rad >= 22.0) & (rad <= 122.5)
    box = (pa >= 40.0) & (pa <= 60.0) & (rad >= 40.0) & (rad <= 60.0)
    return ul, box


def _polar_to_cart(d39: D39Inputs, i: int, field_pa_r: np.ndarray, pub_mask: np.ndarray) -> np.ndarray:
    support = d39.sampler.support(pub_mask, d39.valid[i])
    val = np.where(support, d39.sampler.sample(np.where(pub_mask, np.nan_to_num(field_pa_r, nan=0.0), 0.0)), np.nan)
    return val


def _ray(ax, d39: D39Inputs, pa_deg: float, color, ls: str) -> None:
    x, y = pa_r_to_xy(pa_deg, np.asarray([d39.rad[0], d39.rad[-1]]), d39.sx, d39.sy)
    ax.plot(x, y, color=color, ls=ls, lw=0.8)


def _contours(ax, field: np.ndarray, scale: float, relative: bool, color=None, alpha: float = 1.0) -> None:
    if field is None or not np.isfinite(field).any():
        return
    vmax = float(np.nanmax(field))
    if vmax <= 0:
        return
    base = vmax if relative else scale
    g = contourpy.contour_generator(z=np.ma.masked_invalid(field))
    cols = ["#6df6ff", "#ffca22", "#ff906b", "#fff6f5"]
    for j, frac in enumerate(LEVELS):
        lvl = frac * base
        if 0 < lvl < vmax:
            for seg in g.lines(lvl):
                ax.plot(seg[:, 0], seg[:, 1], color=cols[j] if color is None else color, lw=0.8 + 0.2 * j, alpha=alpha)


def _load_day_context(root: Path, day: str) -> dict:
    loc = root / day
    d39 = D39Inputs(day)
    inp = load_inputs(day)
    est = {}
    for m in ESTIMATORS:
        with np.load(loc / m / "evidence.npz") as f:
            ev_data = {k: f[k] for k in f.files}
        fits = records(loc / m / "fits.jsonl.gz")
        decs = records(loc / m / "decisions.jsonl.gz")
        ov = Overlay(decs, d39.utc)
        est[m] = dict(ev=ev_data, fits=fits, decs=decs, overlay=ov)
    if day == "20101212":
        keep = [int(np.flatnonzero(d39.pair == p)[0]) for p in (38, 39, 40)]
        rd_scale = float(np.quantile(np.abs(d39.rd[d39.valid]), 0.99))
        pre_scale = _quant(inp["polar"][0][keep], 0.995)
        out_scale = _quant(est["S0"]["ev"]["outward"][keep], 0.995)
        ret_scale = _quant(
            np.stack([est[m]["ev"]["evidence"][keep] for m in ("S0", "S4", "S5", "S6")]),
            0.995,
        )
        q_scale = float(np.quantile(est["S0"]["ev"]["evidence"][est["S0"]["ev"]["evidence"] > 0], 0.99))
    else:
        rd_scale = float(np.quantile(np.abs(d39.rd[d39.valid]), 0.99))
        pre_scale = _quant(inp["polar"][0], 0.995)
        out_scale = _quant(est["S0"]["ev"]["outward"], 0.995)
        ret_scale = _quant(est["S0"]["ev"]["evidence"], 0.995)
        s0_pos = est["S0"]["ev"]["evidence"][est["S0"]["ev"]["evidence"] > 0]
        q_scale = float(np.quantile(s0_pos, 0.99)) if len(s0_pos) else 1.0
    scales = dict(
        rd_dns=rd_scale,
        pre_std=pre_scale,
        outward_score=out_scale,
        ret_score=ret_scale,
        q_scale=q_scale,
        d40a_outward_bug_note="D40-A used comparable ret scale for polar_evidence; D40-B enforces common fixed RET score limits across outward, static, signed_ret, and positive_ret with explicit RET score labels (never DN/s).",
    )
    return dict(d39=d39, inp=inp, est=est, scales=scales)


def _q_components_at(ctx: dict, m: str, i: int):
    d39 = ctx["d39"]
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
    d39 = ctx["d39"]
    inp = ctx["inp"]
    scales = ctx["scales"]
    (loc / "display_scales.json").write_text(json.dumps(scales, indent=2) + "\n")
    cart_ul, cart_box = _cart_roi_masks(d39)
    pa = inp["pa"]
    rad = inp["radius_px"]

    df_src = pd.read_csv(loc / "focused_source_radius_audit.csv")
    df_rep = pd.read_csv(loc / "representative_cells.csv")
    df_paths = pd.read_csv(loc / "representative_temporal_paths.csv")
    df_profs = pd.read_csv(loc / "representative_candidate_profiles.csv")

    for pair in (38, 39, 40):
        i = int(np.flatnonzero(d39.pair == pair)[0])
        s0 = ctx["est"]["S0"]["ev"]
        rd_rgb = C.rd_image(d39, i)
        out_vmax = scales["outward_score"]
        ret_vmax = scales["ret_score"]

        # 1. Visualization A: Static estimator comparison (Polar PA 0-180 + Canonical Cartesian)
        fig, axes = plt.subplots(4, 5, figsize=(21, 14), layout="constrained")
        # Row 0: RD, Preprocessed ST0, Outward, S0..S1 static; Row 1: S2..S6 static
        # Row 2: S0..S4 RET; Row 3: S5..S7 RET + Cartesian S0 vs S4 RET
        ax00 = axes[0, 0]
        ax00.imshow(rd_rgb[::-1], origin="lower")
        _draw_cart_rois(ax00, cart_ul, cart_box)
        ax00.set(title="Canonical Signed RD (DN/s)", xticks=[], yticks=[])

        def show_pol(ax, val, title, cmap="magma", vmin=0.0, vmax=ret_vmax, unit="RET score"):
            im = ax.imshow(val, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360),
                           aspect="auto", cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set(title=title, xlabel="Radius (px)", ylabel="PA (°)", ylim=(0, 180))
            _draw_polar_boxes(ax)
            fig.colorbar(im, ax=ax, shrink=0.75, label=unit)

        show_pol(axes[0, 1], inp["polar"][0][i].T, "Preprocessed Positive (ST0)", vmax=scales["pre_std"], unit="Std input")
        show_pol(axes[0, 2], s0["outward"][i], "Outward Score O (Common)", vmax=out_vmax, unit="RET score")
        static_slots = [
            (axes[0, 3], "S0", "S0: Max Static"),
            (axes[0, 4], "S1", "S1: P95 Static"),
            (axes[1, 0], "S2", "S2: P90 Static"),
            (axes[1, 1], "S3", "S3: P75 Static"),
            (axes[1, 2], "S4", "S4: Median Static"),
            (axes[1, 3], "S5", "S5: Local Static B(r)"),
            (axes[1, 4], "S6", "S6: Max(Median, Local)"),
        ]
        for ax, m, lbl in static_slots:
            show_pol(ax, ctx["est"][m]["ev"]["static"][i], lbl, vmax=out_vmax)

        ret_slots = [
            (axes[2, 0], "S0", "RET S0 (Max Static)"),
            (axes[2, 1], "S1", "RET S1 (P95)"),
            (axes[2, 2], "S2", "RET S2 (P90)"),
            (axes[2, 3], "S3", "RET S3 (P75)"),
            (axes[2, 4], "S4", "RET S4 (Median)"),
            (axes[3, 0], "S5", "RET S5 (Local)"),
            (axes[3, 1], "S6", "RET S6 (Max(Med,Loc))"),
            (axes[3, 2], "S7", "RET S7 (No Static)"),
        ]
        for ax, m, lbl in ret_slots:
            ev_m = np.where(ctx["est"][m]["ev"]["publication_valid"][i], ctx["est"][m]["ev"]["evidence"][i], np.nan)
            show_pol(ax, ev_m, lbl, vmax=ret_vmax)

        for ax, m, lbl in ((axes[3, 3], "S0", "Cart RET S0 (Max)"), (axes[3, 4], "S4", "Cart RET S4 (Median)")):
            ev_d = ctx["est"][m]["ev"]
            c_ev = _polar_to_cart(d39, i, ev_d["evidence"][i], ev_d["publication_valid"][i])
            im = ax.imshow(c_ev, origin="lower", cmap="magma", vmin=0.0, vmax=ret_vmax)
            _draw_cart_rois(ax, cart_ul, cart_box)
            ax.set(title=lbl, xticks=[], yticks=[])
            fig.colorbar(im, ax=ax, shrink=0.75, label="RET score")

        fig.suptitle(_title(d39, i, "Static Estimator Comparison (Polar + Canonical Cartesian)"))
        fig.savefig(out_fig / f"Pair{pair:03d}_static_comparison.png", dpi=125)
        plt.close(fig)

        # 2. Visualization B: Static Source Radius Audit
        fig, axes = plt.subplots(3, 4, figsize=(18, 11), layout="constrained")
        show_pol(axes[0, 0], d39.signed[i], "Signed RD (DN/s)", cmap="coolwarm", vmin=-scales["rd_dns"], vmax=scales["rd_dns"], unit="DN/s")
        show_pol(axes[0, 1], inp["polar"][0][i].T, "Positive ST0 Input", vmax=scales["pre_std"], unit="Std input")
        show_pol(axes[0, 2], s0["outward"][i], "Outward Score O", vmax=out_vmax)
        show_pol(axes[0, 3], s0["static"][i], "Maximum Static B0", vmax=out_vmax)

        ev0 = np.where(s0["publication_valid"][i], s0["evidence"][i], np.nan)
        show_pol(axes[1, 0], ev0, "Original Positive RET (S0)", vmax=ret_vmax)
        show_pol(axes[1, 1], s0["rho_opt"][i], "Max-Static Source Radius ρ_opt", cmap="viridis", vmin=22.0, vmax=122.5, unit="Radius (px)")
        disp = s0["rho_opt"][i] - rad[None, :]
        show_pol(axes[1, 2], disp, "Source Displacement ρ_opt − r", cmap="coolwarm", vmin=-40.0, vmax=40.0, unit="Δr (px)")
        show_pol(axes[1, 3], s0["n_valid"][i].astype(float), "Valid Temporal Samples n_valid", cmap="plasma", vmin=1.0, vmax=8.0, unit="Samples")

        show_pol(axes[2, 0], s0["n_eff"][i], "Effective Support N_eff", cmap="plasma", vmin=1.0, vmax=7.0, unit="N_eff")
        show_pol(axes[2, 1], s0["velocity"][i], "S0 Winning Velocity", cmap="turbo", vmin=20.0, vmax=2000.0, unit="km/s")

        # Bottom-right 2 panels: multi-sample fixed-radius candidate B(rho) profiles from Pair038 representative cells
        for ax, cat_key, h_tag in (
            (axes[2, 2], "2_strong_pos_rd_low_s0", "S0_vel"),
            (axes[2, 3], "4_restored_median_s4", "S4_vel"),
        ):
            sub_p = df_profs[(df_profs["category"] == cat_key) & (df_profs["hypothesis_tag"] == h_tag)]
            if not len(sub_p):
                sub_p = df_profs[df_profs["category"] == cat_key]
            if len(sub_p):
                sub_p = sub_p.drop_duplicates(subset=["candidate_radius"]).sort_values("candidate_radius")
                r0_row = sub_p.iloc[0]
                ax.plot(sub_p["candidate_radius"], sub_p["candidate_score"], color="navy", lw=1.5, label="B(ρ)")
                ax.axhline(r0_row["outward"], color="black", lw=1.2, ls="-", label=f"O={r0_row['outward']:.2f}")
                ax.axhline(r0_row["p100"], color="crimson", lw=1.0, ls="--", label=f"S0 Max={r0_row['p100']:.2f}")
                ax.axhline(r0_row["p90"], color="darkorange", lw=0.9, ls="-.", label=f"S2 P90={r0_row['p90']:.2f}")
                ax.axhline(r0_row["p75"], color="goldenrod", lw=0.9, ls="-.", label=f"S3 P75={r0_row['p75']:.2f}")
                ax.axhline(r0_row["p50"], color="teal", lw=1.1, ls="-", label=f"S4 Med={r0_row['p50']:.2f}")
                ax.axvline(r0_row["radius"], color="lime", lw=1.0, ls=":", label=f"r={r0_row['radius']:.1f}")
                ax.set(
                    xlabel="Fixed Radius ρ (px)",
                    ylabel="RET score",
                )
                ax.set_title(
                    f"B(ρ): {cat_key}\n[{h_tag}, v={int(r0_row['velocity'])}] PA {int(r0_row['pa'])}°, r={r0_row['radius']:.1f}, n={int(r0_row['n_valid'])}",
                    fontsize=9,
                )
                ax.legend(fontsize=6, ncol=2)

        fig.suptitle(_title(d39, i, "Maximum Static Source-Radius & Temporal Support Audit"))
        fig.savefig(out_fig / f"Pair{pair:03d}_static_source_radius.png", dpi=125)
        plt.close(fig)

        # 3. Temporal Paths figure (7 representative focused-ROI cells)
        fig, axes = plt.subplots(2, 4, figsize=(18, 8.5), layout="constrained")
        for ax, rep in zip(axes.flat, df_rep.itertuples()):
            cat_rows = df_paths[df_paths["category"] == rep.category]
            alt_tags = [t for t in cat_rows["hypothesis_tag"].unique() if t != "S0_vel"]
            use_tag = alt_tags[0] if alt_tags else "S0_vel"
            sub_pt = cat_rows[cat_rows["hypothesis_tag"] == use_tag].drop_duplicates(subset=["witness_pair"]).sort_values("witness_pair")
            if len(sub_pt):
                v_plot = float(sub_pt["velocity"].iloc[0])
                nv_plot = int(len(sub_pt))
                ax.plot(sub_pt["witness_pair"], sub_pt["outward_contrib"], "o-", color="tab:blue", lw=1.3, label="Outward contrib")
                ax.plot(sub_pt["witness_pair"], sub_pt["max_static_contrib"], "s--", color="crimson", lw=1.1, label="Max-Static contrib")
                ax.plot(sub_pt["witness_pair"], sub_pt["local_static_contrib"], "^:", color="teal", lw=1.1, label="Local-Static contrib")
                ax.set(title=f"{rep.category} ({use_tag})\nPA={rep.pa}°, r={rep.radius:.1f}, v={v_plot:.0f} (v0={rep.s0_vel:.0f}), nv={nv_plot}",
                       xlabel="Witness Pair", ylabel="Weighted contrib (RET score)")
                ax.legend(fontsize=6)
        axes.flat[-1].axis("off")
        axes.flat[-1].text(0.05, 0.5, df_rep[["category", "pa", "radius", "s0_ret", "s4_ret", "s5_ret", "s6_ret"]].to_string(index=False),
                           family="monospace", fontsize=7, va="center")
        fig.suptitle(_title(d39, i, "Pair 038 Focused ROI Representative Temporal Paths (PA 40–60°, R 40–60 px)"))
        fig.savefig(out_fig / f"Pair{pair:03d}_roi_temporal_paths.png", dpi=125)
        plt.close(fig)

        # 4. Visualization D: Restored Evidence and Support (S4, S5, S6, S2 vs S0)
        fig, axes = plt.subplots(4, 4, figsize=(18, 13), layout="constrained")
        ev0_clean = np.where(s0["publication_valid"][i], np.nan_to_num(s0["evidence"][i], nan=0.0), 0.0)
        for col, m in enumerate(("S2", "S4", "S5", "S6")):
            em = ctx["est"][m]["ev"]
            pub_m = em["publication_valid"][i]
            evm = np.where(pub_m, np.nan_to_num(em["evidence"][i], nan=0.0), 0.0)
            diff_m = np.where(pub_m, evm - ev0_clean, np.nan)
            new_pos = np.where(pub_m & (ev0_clean == 0) & (evm > 0), evm, 0.0)
            nv_m = em["n_valid"][i]
            ss_m = np.where(pub_m & (ev0_clean == 0) & (evm > 0) & (nv_m == 1), evm, 0.0)
            ms_m = np.where(pub_m & (ev0_clean == 0) & (evm > 0) & (nv_m >= 2), evm, 0.0)
            v_chg = np.where(pub_m & (evm > 0) & np.isfinite(em["velocity"][i]) & np.isfinite(s0["velocity"][i]),
                             em["velocity"][i] - s0["velocity"][i], np.nan)
            show_pol(axes[0, col], np.where(pub_m, evm, np.nan), f"{m} RET", vmax=ret_vmax)
            show_pol(axes[1, col], diff_m, f"{m} − S0 Signed Diff", cmap="coolwarm", vmin=-ret_vmax, vmax=ret_vmax)
            show_pol(axes[2, col], np.where(pub_m, ss_m, np.nan), f"{m} Newly Restored (n_valid=1)", vmax=ret_vmax)
            show_pol(axes[3, col], np.where(pub_m, ms_m, np.nan), f"{m} Newly Restored (n_valid≥2)", vmax=ret_vmax)
        fig.suptitle(_title(d39, i, "Restored Evidence & Temporal Support (n_valid=1 vs n_valid≥2)"))
        fig.savefig(out_fig / f"Pair{pair:03d}_restored_evidence.png", dpi=125)
        plt.close(fig)

        # 5. Visualization C: Gaussian Fitting Comparison (PA Sum + components + residuals)
        fig, axes = plt.subplots(2, 4, figsize=(19, 8.5), layout="constrained")
        y_max = max(float(np.nanmax(ctx["est"][m]["ev"]["pa_time_sum"][i])) for m in ESTIMATORS) * 1.1 or 10.0
        for ax, m in zip(axes.flat, ESTIMATORS):
            pk, w, bg, un, q_pol, ids, _ = _q_components_at(ctx, m, i)
            y_m = ctx["est"][m]["ev"]["pa_time_sum"][i]
            mod = d29.model(pk, float(ctx["est"][m]["fits"][i]["background"]), y_m, pa)
            ax.plot(pa, y_m, color="black", lw=1.2, label="Y(θ)")
            ax.plot(pa, mod["b"] + mod["g"].sum(axis=0), "--", color="darkorange", lw=1.0, label="B+ΣG")
            ax.plot(pa, y_m - mod["b"] - mod["g"].sum(axis=0), color="grey", lw=0.7, label="Residual")
            for s_idx, g_s in enumerate(mod["g"]):
                c_p, sig_p, _ = pk[s_idx]
                lbl = f"T{ids[s_idx]}" if ids[s_idx] > 0 else f"G{s_idx}(pend)"
                ax.plot(pa, g_s, lw=0.9, label=f"{lbl} {c_p:.1f}°±{sig_p:.1f}°")
            ax.axvspan(20.0, 80.0, color="cyan", alpha=0.08)
            ax.axvspan(40.0, 60.0, color="lime", alpha=0.10)
            ax.set(title=f"{m}: {ESTIMATOR_LABELS[m]} (k={len(pk)})", xlim=(0, 180), ylim=(-0.2 * y_max, y_max),
                   xlabel="PA (°)", ylabel="RET PA Sum")
            ax.legend(fontsize=5.5, ncol=2)
        fig.suptitle(_title(d39, i, "Gaussian Fitting Comparison (Full 360° F3 Fits, Shown PA 0–180°)"))
        fig.savefig(out_fig / f"Pair{pair:03d}_gaussian_comparison.png", dpi=125)
        plt.close(fig)

        # 6. Visualization E: RD Contour Comparison (All 8 estimators, CPA/±σ/±2σ + actual Q contours)
        fig, axes = plt.subplots(2, 4, figsize=(19, 9.5), layout="constrained")
        for ax, m in zip(axes.flat, ESTIMATORS):
            ax.imshow(rd_rgb[::-1], origin="lower")
            _draw_cart_rois(ax, cart_ul, cart_box)
            pk, w, bg, un, q_pol, ids, pub = _q_components_at(ctx, m, i)
            for s_idx in range(len(pk)):
                c_p, sig_p, _ = pk[s_idx]
                tid = int(ids[s_idx])
                col = (track_color(tid) / 255.0) if tid > 0 else np.array([1.0, 0.85, 0.2])
                cq = _polar_to_cart(d39, i, q_pol[s_idx], pub)
                _contours(ax, cq, scales["q_scale"], relative=False, color=col)
                if 0 <= c_p <= 95:
                    for off in (0, -1, 1, -2, 2):
                        _ray(ax, d39, (c_p + off * sig_p) % 360.0, col, "-" if off == 0 else "--" if abs(off) == 1 else ":")
                    if np.nanmax(cq, initial=0.0) > 0:
                        yy_m, xx_m = np.unravel_index(np.nanargmax(cq), cq.shape)
                        tag = f"T{tid}" if tid > 0 else f"P{s_idx}"
                        ax.text(xx_m, yy_m, tag, color=col, fontsize=6.5, backgroundcolor="#1a1a1a")
            ax.set(title=f"{m}: {ESTIMATOR_LABELS[m]} (k={len(pk)})", xticks=[], yticks=[])
        fig.suptitle(_title(d39, i, "RD + Angular Boundaries (±1σ/±2σ) + Fixed-Scale Q Contours"))
        fig.savefig(out_fig / f"Pair{pair:03d}_rd_contour_comparison.png", dpi=125)
        plt.close(fig)

    print(f"[figures] focused Pairs 038-040 saved to {out_fig}", flush=True)


def render_animations(root: Path, day: str) -> None:
    t0 = perf_counter()
    loc = root / day
    ctx = _load_day_context(root, day)
    d39 = ctx["d39"]
    inp = ctx["inp"]
    scales = ctx["scales"]
    pa = inp["pa"]
    rad = inp["radius_px"]
    cart_ul, cart_box = _cart_roi_masks(d39)
    target = np.flatnonzero(inp["subset"] == "EVALUATION")
    assert len(target) == (33 if day == "20101212" else 43)
    if day == "20240510":
        assert int((~d39.available[target]).sum()) == 12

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
            if topic == "static_estimator_comparison":
                fig, axes = plt.subplots(2, 4, figsize=(16, 7), layout="constrained")
                for ax, m in zip(axes.flat, ESTIMATORS):
                    im = ax.imshow(ctx["est"][m]["ev"]["static"][i], origin="lower",
                                   extent=(float(rad[0]), float(rad[-1]), 0, 360),
                                   aspect="auto", cmap="magma", vmin=0.0, vmax=scales["outward_score"])
                    ax.set(title=f"{m} Static", ylim=(0, 180))
                    if day == "20101212":
                        _draw_polar_boxes(ax)
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="RET score")
                fig.suptitle(_title(d39, i, "Static Estimators (Common RET Score Scale)"))
            elif topic == "ret_comparison":
                fig, axes = plt.subplots(2, 4, figsize=(16, 7), layout="constrained")
                for ax, m in zip(axes.flat, ESTIMATORS):
                    ev_d = ctx["est"][m]["ev"]
                    val = np.where(ev_d["publication_valid"][i], ev_d["evidence"][i], np.nan)
                    im = ax.imshow(val, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360),
                                   aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                    ax.set(title=f"{m} RET", ylim=(0, 180))
                    if day == "20101212":
                        _draw_polar_boxes(ax)
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="RET score")
                fig.suptitle(_title(d39, i, "Final Positive RET (S0–S7)"))
            elif topic == "gaussian_fit_comparison":
                fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
                y_vals = [float(np.nanmax(v)) for m in COMPACT_EST for v in (ctx["est"][m]["ev"]["pa_time_sum"][i],) if np.isfinite(v).any()]
                y_max = (max(y_vals) * 1.1) if y_vals else 10.0
                if not np.isfinite(y_max) or y_max <= 0:
                    y_max = 10.0
                for ax, m in zip(axes.flat, COMPACT_EST):
                    pk, _, _, _, _, ids, _ = _q_components_at(ctx, m, i)
                    y_m = ctx["est"][m]["ev"]["pa_time_sum"][i]
                    mod = d29.model(pk, float(ctx["est"][m]["fits"][i]["background"]), y_m, pa)
                    ax.plot(pa, y_m, color="black", lw=1.1, label="Y")
                    ax.plot(pa, mod["b"] + mod["g"].sum(0), "--", color="darkorange", lw=1.0, label="B+ΣG")
                    for s_idx, g_s in enumerate(mod["g"]):
                        ax.plot(pa, g_s, lw=0.8, label=f"T{ids[s_idx]}" if ids[s_idx] > 0 else f"P{s_idx}")
                    ax.set(title=f"{m}: k={len(pk)}", xlim=(0, 360), ylim=(0, y_max))
                    ax.legend(fontsize=6, ncol=2)
                fig.suptitle(_title(d39, i, "Gaussian Fitting (S0, S4, S5, S6)"))
            elif topic == "gaussian_ownership_comparison":
                fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
                for ax, m in zip(axes.flat, COMPACT_EST):
                    pk, _, _, _, q_pol, ids, pub = _q_components_at(ctx, m, i)
                    q_tot = np.where(pub, q_pol.sum(axis=0), np.nan) if len(pk) else np.zeros((360, len(rad)))
                    im = ax.imshow(q_tot, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360),
                                   aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                    ax.set(title=f"{m} Owned Q (k={len(pk)})", ylim=(0, 180))
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="RET score")
                fig.suptitle(_title(d39, i, "Gaussian-Owned Q Comparison"))
            elif topic == "temporal_support_comparison":
                fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
                for ax, m in zip(axes.flat, COMPACT_EST):
                    ev_d = ctx["est"][m]["ev"]
                    nv = np.where(ev_d["publication_valid"][i] & (ev_d["evidence"][i] > 0), ev_d["n_valid"][i], np.nan)
                    im = ax.imshow(nv, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360),
                                   aspect="auto", cmap="plasma", vmin=1.0, vmax=8.0)
                    ax.set(title=f"{m} n_valid (where RET>0)", ylim=(0, 180))
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="Valid samples")
                fig.suptitle(_title(d39, i, "Temporal Support of Winning Velocity"))
            elif topic == "rd_contour_comparison":
                fig, axes = plt.subplots(2, 2, figsize=(11, 9), layout="constrained")
                rd_rgb = C.rd_image(d39, i)
                for ax, m in zip(axes.flat, COMPACT_EST):
                    ax.imshow(rd_rgb[::-1], origin="lower")
                    if day == "20101212":
                        _draw_cart_rois(ax, cart_ul, cart_box)
                    pk, _, _, _, q_pol, ids, pub = _q_components_at(ctx, m, i)
                    for s_idx in range(len(pk)):
                        tid = int(ids[s_idx])
                        col = (track_color(tid) / 255.0) if tid > 0 else np.array([1.0, 0.85, 0.2])
                        cq = get_cart_q(m, i, s_idx)
                        _contours(ax, cq, scales["q_scale"], relative=False, color=col)
                        c_p, sig_p, _ = pk[s_idx]
                        for off in (0, -1, 1):
                            _ray(ax, d39, (c_p + off * sig_p) % 360.0, col, "-" if off == 0 else "--")
                    ax.set(title=f"{m} (k={len(pk)})", xticks=[], yticks=[])
                fig.suptitle(_title(d39, i, "RD + Angular Rays + Q Contours"))
            elif topic == "rd_tracking_overlay_comparison":
                # Section 32: Current-only Q, Age-faded Q, Age-faded absolute RD, and Age-faded contour overlays for S0, S4, S5, S6
                rd_rgb = C.rd_image(d39, i)
                fig, axes = plt.subplots(4, 4, figsize=(15, 15), layout="constrained")
                for col, m in enumerate(COMPACT_EST):
                    ov = ctx["est"][m]["overlay"]
                    rows_all = ov.rows(i, "H0", "O1", active=True)
                    rows_cur = {t: [z for z in x if z[0] == i] for t, x in rows_all.items() if any(z[0] == i for z in x)}
                    states = [(tid, "expired" if ov.expired.get(tid, 10**9) <= i else
                               "birth" if any(x["track"] == tid and x["state"] == "confirm" for x in ov.trace[i]["objects"]) else
                               "associated" if any(jj == i for jj, _ in z) else "unsupported")
                              for tid, z in sorted(rows_all.items())]
                    cur_arr = composite(rd_rgb, i, d39.utc, rows_cur, lambda jj, kk, _m=m: get_cart_maps(_m, jj, kk), 0, scales["q_scale"])
                    age_q_arr = composite(rd_rgb, i, d39.utc, rows_all, lambda jj, kk, _m=m: get_cart_maps(_m, jj, kk), 0, scales["q_scale"])
                    age_abs_arr = composite(rd_rgb, i, d39.utc, rows_all, lambda jj, kk, _m=m: get_cart_maps(_m, jj, kk), 3, scales["rd_dns"])
                    axes[0, col].imshow(np.asarray(labels(cur_arr, states))[::-1], origin="lower")
                    axes[0, col].set(title=f"{m}: Current-only Q", xticks=[], yticks=[])
                    axes[1, col].imshow(np.asarray(labels(age_q_arr, states))[::-1], origin="lower")
                    axes[1, col].set(title=f"{m}: Age-faded Q (τ=60m)", xticks=[], yticks=[])
                    axes[2, col].imshow(np.asarray(labels(age_abs_arr, states))[::-1], origin="lower")
                    axes[2, col].set(title=f"{m}: Age-faded Abs RD", xticks=[], yticks=[])
                    # Row 3: Age-faded Q contours on canonical RD
                    axes[3, col].imshow(rd_rgb[::-1], origin="lower")
                    for tid, z_list in rows_all.items():
                        col_t = track_color(tid) / 255.0
                        for jj, kk in z_list:
                            al = float(age_factor((int(d39.utc[i]) - int(d39.utc[jj])) / 1e9))
                            _contours(axes[3, col], get_cart_q(m, jj, kk), scales["q_scale"], relative=False, color=col_t, alpha=al)
                    axes[3, col].set(title=f"{m}: Age-faded Q Contours", xticks=[], yticks=[])
                fig.suptitle(_title(d39, i, "Patch-Free Causal Tracking Overlays (S0, S4, S5, S6)"))
            elif topic == "static_source_radius":
                fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
                s0 = ctx["est"]["S0"]["ev"]
                im0 = axes[0].imshow(s0["rho_opt"][i], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360),
                                     aspect="auto", cmap="viridis", vmin=22.0, vmax=122.5)
                axes[0].set(title="ρ_opt (px)", ylim=(0, 180)); fig.colorbar(im0, ax=axes[0], shrink=0.8)
                im1 = axes[1].imshow(s0["rho_opt"][i] - rad[None, :], origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360),
                                     aspect="auto", cmap="coolwarm", vmin=-40.0, vmax=40.0)
                axes[1].set(title="ρ_opt − r (px)", ylim=(0, 180)); fig.colorbar(im1, ax=axes[1], shrink=0.8)
                im2 = axes[2].imshow(np.where(s0["publication_valid"][i], s0["evidence"][i], np.nan), origin="lower",
                                     extent=(float(rad[0]), float(rad[-1]), 0, 360), aspect="auto", cmap="magma",
                                     vmin=0.0, vmax=scales["ret_score"])
                axes[2].set(title="S0 RET", ylim=(0, 180)); fig.colorbar(im2, ax=axes[2], shrink=0.8)
                for ax in axes:
                    _draw_polar_boxes(ax)
                fig.suptitle(_title(d39, i, "Static Source Radius Animation"))
            elif topic in ("focused_upper_left", "focused_main_cme"):
                pa_lo, pa_hi = (20, 80) if topic == "focused_upper_left" else (90, 150)
                fig, axes = plt.subplots(2, 2, figsize=(12, 7), layout="constrained")
                for ax, m in zip(axes.flat, COMPACT_EST):
                    ev_d = ctx["est"][m]["ev"]
                    val = np.where(ev_d["publication_valid"][i], ev_d["evidence"][i], np.nan)
                    im = ax.imshow(val, origin="lower", extent=(float(rad[0]), float(rad[-1]), 0, 360),
                                   aspect="auto", cmap="magma", vmin=0.0, vmax=scales["ret_score"])
                    ax.set(title=f"{m} RET", ylim=(pa_lo, pa_hi))
                fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.7, label="RET score")
                fig.suptitle(_title(d39, i, topic.replace("_", " ").title()))

            f_out = frames_dir / f"Pair{pair:03d}.png"
            fig.savefig(f_out, dpi=82)
            plt.close(fig)
            files.append(f_out)

        export(folder, files)
        pd.DataFrame(
            dict(
                pair=d39.pair[indices],
                utc=d39.utc[indices],
                qc=d39.meta.qc.iloc[indices].to_numpy(),
                file=[f.name for f in files],
            )
        ).to_csv(folder / "target_manifest.csv", index=False)
        print(f"[anim] {day} {folder.name} ({len(files)} frames)", flush=True)

    for topic in FULL_ANIM_TOPICS:
        make_anim(loc / "animations" / topic, target, topic)

    if day == "20101212":
        focus_idx = np.flatnonzero(np.isin(d39.pair, range(33, 50)))
        for topic in FULL_ANIM_TOPICS:
            make_anim(loc / "focused_033_049" / topic, focus_idx, topic)
        make_anim(loc / "focused_upper_left", focus_idx, "focused_upper_left")
        make_anim(loc / "focused_main_cme", focus_idx, "focused_main_cme")
        make_anim(loc / "animations" / "static_source_radius", target, "static_source_radius")

    print(f"[anim] {day} all animations done in {perf_counter()-t0:.2f}s", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("focus", "animate"))
    p.add_argument("--date", choices=DAYS, default="20101212")
    p.add_argument("--run-id", default="v01")
    a = p.parse_args()
    root = OUT / a.run_id
    if a.stage == "focus":
        render_focused_figures(root)
    else:
        render_animations(root, a.date)


if __name__ == "__main__":
    main()
