"""P2-A / P2-B Detection integration benchmark for N0, N1, C1, N3, N3-G, N3-R.

Reuses archived preprocessed RD inputs (read-only) and runs the full causal
detection pipeline (including warmup history) without modifying Tracking,
Association, Filtering, Recovery, or Segmentation.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.wcs import WCS

from collections import deque
from datetime import timedelta
from scipy.ndimage import label

from cme_pipeline.stages.detection.detection import (
    CONNECTIVITY_8,
    SCALES,
    SHAPES,
    _outer_background_p95,
    _pure_hierarchy,
    _scores,
    _smooth_and_z,
    _threshold,
    run_detection,
)
from cme_pipeline.stages.preprocessing.cadence_selection import parse_timestamp
from cme_pipeline.stages.detection.normalization import BOUNDED_CDF_METHODS
from cme_pipeline.stages.detection.p16_spatial_diagnostics import spatial_metrics
from cme_pipeline.utils.geometry import compute_wcs_rasters

CASES = [
    ("B01", "colleague_20091216_verify", "2009-12-15 00:24", "2009-12-15 06:24"),
    ("B02", "colleague_20091216_verify", "2009-12-16 02:54", "2009-12-16 06:54"),
    ("B03", "colleague_20091216_verify", "2009-12-16 08:24", "2009-12-16 16:24"),
    ("B04", "colleague_20091216_17_verify", "2009-12-16 22:54", "2009-12-17 01:54"),
    ("B05", "colleague_20101212_verify", "2010-12-12 04:39", "2010-12-12 10:00"),
]
RUNS = sorted({c[1] for c in CASES})
PRE = Path("01_preprocessing/data/acquisition/preprocessed")
RAW = Path("02_detection/data/raw")

METHODS = [
    ("N0", "global_zscore", {}),
    ("N1", "global_median_mad", {}),
    ("C1", "clipped_global_zscore", {"percentile": 99.5}),
    ("N3", "masked_signed_clahe", {"tile": 32, "clip_limit": 0.01, "bins": 256, "percentile": 99.5}),
    ("N3G", "global_masked_signed_cdf", {"clip_limit": 0.01, "bins": 256, "percentile": 99.5}),
    ("N3R4", "robust_masked_signed_clahe", {"tile": 32, "clip_limit": 0.01, "bins": 256, "range_mad_k": 4.0}),
    ("N3R6", "robust_masked_signed_clahe", {"tile": 32, "clip_limit": 0.01, "bins": 256, "range_mad_k": 6.0}),
    ("N3R8", "robust_masked_signed_clahe", {"tile": 32, "clip_limit": 0.01, "bins": 256, "range_mad_k": 8.0}),
]
PRIMARY_IDS = ["N0", "N1", "C1", "N3", "N3R6"]


def _load_geometry(pre_dir: Path):
    hdr_str = (pre_dir / "target_wcs_header.txt").read_text(encoding="utf-8")
    wcs = WCS(fits.Header.fromstring(hdr_str, sep="\n"))
    sx, sy = wcs.world_to_pixel_values(0.0, 0.0)
    return compute_wcs_rasters(wcs=wcs, center_xy=(sx, sy), patch_size=4)


def _baseline_kwargs(run_dir: Path) -> dict:
    meta = json.loads((run_dir / RAW / "detection_metadata.json").read_text())
    kwargs = dict(
        denoiser=meta["denoiser"],
        requested_date=str(meta["requested_date"]),
        qc_max_active_fraction=meta["qc_max_active_fraction"],
        t24_mad_multiplier=meta["t24_mad_multiplier"],
        floor_mode=meta["floor_mode"],
        outer_floor_inner_px=meta["outer_floor_inner_px"],
        outer_floor_outer_px=meta["outer_floor_outer_px"],
        score_mode=meta["score_mode"],
    )
    if meta.get("evaluation_start_date") is not None:
        kwargs["evaluation_start_date"] = str(meta["evaluation_start_date"])
    return kwargs


def _compute_run_cache(pre_dir: Path, norm_method: str, norm_params: dict, score_mode: str):
    """Compute Gaussian-smoothed normalized scores once per frame for fast P2-A/P2-B/QC replay."""
    rd = np.load(pre_dir / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val = np.load(pre_dir / "north_up_pair_valid_masks.npy", mmap_mode="r")
    man = pd.read_csv(pre_dir / "01_rd_manifest.csv")
    cache = []
    for i in range(len(man)):
        img = np.asarray(rd[i], dtype=np.float64)
        v = np.asarray(val[i], dtype=bool)
        has_data = bool(v.any() and np.isfinite(img[v]).all())
        if has_data:
            z, _, mean, std = _smooth_and_z(
                img, v, denoiser="gaussian",
                normalization_method=norm_method,
                normalization_params=norm_params,
            )
            has_data = z is not None
        else:
            z, mean, std = None, float("nan"), float("nan")
        scores, accepted = {}, {}
        for sz in SCALES:
            if has_data:
                scores[sz], accepted[sz] = _scores(z, v, sz, score_mode=score_mode)
            else:
                scores[sz] = np.full(SHAPES[sz], np.nan)
                accepted[sz] = np.zeros(SHAPES[sz], dtype=bool)
        cache.append((has_data, scores, accepted, mean, std))
    return man, cache


def _run_cached_detection(
    man: pd.DataFrame, cache: list, out_dir: Path, *,
    kwargs: dict, absolute_p04_floor: float, norm_method: str, norm_params: dict,
):
    """Exact replica of detection.py causal D4 loop using precomputed per-frame scores."""
    out_dir.mkdir(parents=True, exist_ok=False)
    histories = {sz: deque() for sz in SCALES}
    first_time = parse_timestamp(man.iloc[0]["end_time"])
    eval_start = kwargs.get("evaluation_start_date")
    req_date = str(kwargs["requested_date"])
    t24_k = float(kwargs["t24_mad_multiplier"])
    qc_max = float(kwargs["qc_max_active_fraction"])
    inner_px = float(kwargs["outer_floor_inner_px"])
    outer_px = float(kwargs["outer_floor_outer_px"])
    score_mode = str(kwargs["score_mode"])

    rows, states, labels_list = [], [], []
    for idx in range(len(man)):
        item = man.iloc[idx]
        current = parse_timestamp(item["end_time"])
        has_data, scores, accepted, mean, std = cache[idx]

        thresholds = {}
        has_history = True
        lower = current - timedelta(hours=24)
        for sz in SCALES:
            hist = histories[sz]
            while hist and hist[0][0] < lower:
                hist.popleft()
            pooled = np.concatenate([vals for _, vals in hist]) if hist else np.array([])
            thresholds[sz] = _threshold(pooled, mad_multiplier=t24_k)
            has_history &= bool(len(pooled) > 0 and np.isfinite(thresholds[sz]))

        if not has_data or not np.any(accepted[4]):
            status = "MISSING_DATA"
        elif (current - first_time).total_seconds() < 24 * 3600:
            status = "WARMUP"
        elif not has_history:
            status = "NO_HISTORY"
        else:
            status = "VALID"

        flat = {
            sz: accepted[sz] & (scores[sz] > thresholds[sz])
            if status == "VALID" else np.zeros(SHAPES[sz], bool)
            for sz in SCALES
        }
        pre_h = _pure_hierarchy(flat)
        denom = int(accepted[4].sum())
        active_frac = float((pre_h[4] & accepted[4]).sum() / denom) if denom else float("nan")
        floor = effective = float("nan")
        floor_bound = False
        floor_count = 0
        if status == "VALID":
            if active_frac >= qc_max:
                status = "GLOBAL_ACTIVATION"
            else:
                effective = float(thresholds[4])
                floor, floor_count = _outer_background_p95(
                    scores[4], accepted[4],
                    inner_radius_px=inner_px, outer_radius_px=outer_px, min_patches=3,
                )
                if np.isfinite(floor):
                    effective = max(effective, floor)
                    floor_bound = bool(floor > thresholds[4])
                effective = max(effective, float(absolute_p04_floor))
                pre_h[4] = accepted[4] & (scores[4] > effective) & np.repeat(
                    np.repeat(pre_h[8], 2, axis=0), 2, axis=1
                )
        if status == "VALID":
            state = pre_h[4].astype(np.int8)
            components, _ = label(state.astype(bool), structure=CONNECTIVITY_8)
            components = components.astype(np.int32)
        else:
            state = np.full((64, 64), -1, dtype=np.int8)
            components = np.full((64, 64), -1, dtype=np.int32)
        states.append(state)
        labels_list.append(components)
        rows.append({
            "pair_index": item["pair_index"], "end_time": item["end_time"],
            "analysis_date": req_date,
            "in_requested_date": (
                eval_start <= current.strftime("%Y%m%d") <= req_date
                if eval_start is not None else current.strftime("%Y%m%d") == req_date
            ),
            "status": status, "usable_detection": status == "VALID",
            "denoiser": kwargs["denoiser"], "detector": "d4", "score_mode": score_mode,
            "active_fraction_pre": active_frac, "t24_mad_multiplier": t24_k,
            "T24_p16": thresholds[16], "T24_p08": thresholds[8], "T24_p04": thresholds[4],
            "floor_p04": floor, "effective_threshold_p04": effective,
            "floor_bound_p04": floor_bound, "floor_mode_p04": kwargs["floor_mode"],
            "outer_floor_k_p04": 0.0, "floor_sample_count_p04": floor_count,
            "frame_z_mean": mean, "frame_z_std": std,
            "n_active_p04": int(state.sum()) if status == "VALID" else "",
        })
        if has_data:
            for sz in SCALES:
                vals = scores[sz][accepted[sz]]
                if len(vals):
                    histories[sz].append((current, vals.copy()))

    np.save(out_dir / "patch_state_p04.npy", np.stack(states))
    np.save(out_dir / "patch_component_labels.npy", np.stack(labels_list))
    pd.DataFrame(rows).to_csv(out_dir / "frame_detection_summary.csv", index=False)
    (out_dir / "detection_metadata.json").write_text(json.dumps({
        "detector": "detection", "denoiser": kwargs["denoiser"],
        "score_mode": score_mode, "t24_mad_multiplier": t24_k,
        "requested_date": req_date,
        "absolute_p04_floor": float(absolute_p04_floor),
        "normalization_method": norm_method,
        "normalization_params": dict(norm_params or {}),
        "normalization_score_scale": (
            "bounded_signed_cdf" if norm_method in BOUNDED_CDF_METHODS else "unbounded_z"
        ),
        "history_rule": "strictly earlier observations within trailing 24h",
    }, indent=2), encoding="utf-8")


def _compute_p16_qc_from_cache(
    det_dir: Path, cache: list, indices: np.ndarray, cutoff: float = 1.5,
) -> dict[int, dict]:
    summary = pd.read_csv(det_dir / "frame_detection_summary.csv")
    out = {}
    for i in indices:
        ii = int(i)
        has_data, scores, accepted, _, _ = cache[ii]
        t24 = float(summary.iloc[ii]["T24_p16"])
        if not has_data:
            out[ii] = {"p16_nwtv": np.nan, "p16_active_frac": np.nan, "qc_pass": False}
            continue
        m, _, _, _, _ = spatial_metrics(scores[16], accepted[16], t24)
        nwtv = float(m["p16_normalized_weighted_tile_variance"])
        status = str(summary.iloc[ii]["status"])
        qc_pass = bool(status == "VALID" and (not np.isfinite(nwtv) or nwtv >= cutoff))
        out[ii] = {
            "p16_nwtv": nwtv,
            "p16_active_frac": float(m["p16_active_fraction"]),
            "p16_n_active": int(m["n_active_p16"]),
            "qc_pass": qc_pass,
        }
    return out


def _b03_roi_counts(
    state: np.ndarray, rd_img: np.ndarray, valid: np.ndarray,
    patch_pa: np.ndarray, patch_rad: np.ndarray,
    patch_x: np.ndarray, patch_y: np.ndarray,
) -> dict[str, int]:
    """Separate active P04 patches into east-limb CME-like sector vs extreme-pixel blob vicinity."""
    active = state == 1
    cme_sector = (patch_pa >= 60.0) & (patch_pa <= 130.0) & (patch_rad >= 24.0) & (patch_rad <= 105.0)
    # Build pixel mask of extreme raw RD outliers (|RD| > 500 DN/s), mapped to patches within 16 px.
    ext_y, ext_x = np.nonzero(valid & (np.abs(rd_img) > 500.0))
    near_blob = np.zeros((64, 64), dtype=bool)
    if len(ext_y):
        for py, px in zip(ext_y, ext_x):
            near_blob |= np.hypot(patch_x - px, patch_y - py) <= 12.0
    # Also track primary peak vicinity explicitly
    raw_abs = np.where(valid, np.abs(rd_img), -1.0)
    my, mx = np.unravel_index(int(np.argmax(raw_abs)), rd_img.shape)
    near_peak = np.hypot(patch_x - mx, patch_y - my) <= 12.0
    return {
        "n_active_total": int(active.sum()),
        "n_cme_sector": int((active & cme_sector).sum()),
        "n_near_outlier_blob": int((active & near_blob).sum()),
        "n_near_primary_peak": int((active & near_peak).sum()),
        "n_background_other": int((active & ~cme_sector & ~near_blob).sum()),
    }


def _b05_separation_metrics(
    state: np.ndarray, labels: np.ndarray, patch_pa: np.ndarray, patch_rad: np.ndarray,
) -> dict:
    active = state == 1
    if not active.any():
        return {"n_active": 0, "n_comps": 0, "largest_frac": np.nan,
                "north_px": 0, "south_px": 0, "shared_component": False, "separate_components": False}
    comp_ids, counts = np.unique(labels[active], return_counts=True)
    largest_frac = float(counts.max() / counts.sum())
    north_roi = (patch_pa >= 25.0) & (patch_pa <= 60.0) & (patch_rad >= 24.0) & (patch_rad <= 80.0)
    south_roi = (patch_pa >= 90.0) & (patch_pa <= 150.0) & (patch_rad >= 24.0) & (patch_rad <= 95.0)
    n_ids = set(np.unique(labels[active & north_roi]).tolist())
    s_ids = set(np.unique(labels[active & south_roi]).tolist())
    shared = bool(n_ids & s_ids)
    separate = bool(n_ids and s_ids and not shared)
    return {
        "n_active": int(active.sum()),
        "n_comps": int(len(comp_ids)),
        "largest_frac": largest_frac,
        "north_px": int((active & north_roi).sum()),
        "south_px": int((active & south_roi).sum()),
        "shared_component": shared,
        "separate_components": separate,
    }


def _plot_threshold_timeseries(out_dir: Path, frame_df: pd.DataFrame):
    sub = frame_df[(frame_df["phase"] == "P2B") & (frame_df["method_id"].isin(PRIMARY_IDS))]
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    for ax, case in zip(axes.flat, ("B01", "B02", "B03", "B04", "B05")):
        cd = sub[sub["case"] == case]
        for mid in PRIMARY_IDS:
            md = cd[cd["method_id"] == mid].sort_values("rd_index")
            ax.plot(md["rd_index"], md["effective_threshold_p04"], marker="o", ms=3, lw=1.3, label=mid)
        ax.set_title(f"{case}: Effective P04 threshold (P2-B)")
        ax.set_xlabel("RD frame index")
        ax.set_ylabel("Effective P04 threshold")
        ax.grid(alpha=0.25)
    axes.flat[5].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[5].legend(handles, labels, loc="center", fontsize=11, title="Method (P2-B)")
    fig.suptitle("P2-B Causal-Calibrated Effective P04 Threshold Time Series", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "p2b_threshold_timeseries.png", dpi=150)
    plt.close(fig)


def _plot_component_sizes(out_dir: Path, frame_df: pd.DataFrame):
    sub = frame_df[(frame_df["phase"] == "P2B") & (frame_df["method_id"].isin(PRIMARY_IDS))]
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8), sharey=True)
    for ax, case in zip(axes, ("B01", "B02", "B03", "B04", "B05")):
        cd = sub[sub["case"] == case]
        data = [cd[cd["method_id"] == m]["n_active_p04"].fillna(0).to_numpy() for m in PRIMARY_IDS]
        ax.boxplot(data, tick_labels=PRIMARY_IDS, showfliers=True)
        ax.set_title(case)
        ax.tick_params(axis="x", rotation=25)
        ax.grid(axis="y", alpha=0.25)
    axes[0].set_ylabel("Active P04 patches / frame")
    fig.suptitle("P2-B Active P04 Patch Count Distributions (B01–B05)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_dir / "p2b_active_patch_distributions.png", dpi=150)
    plt.close(fig)


def _plot_representative_grid(
    out_path: Path, runs_root: Path, phase_dir: Path,
    run_name: str, rd_index: int, title: str,
):
    """Plot Normalized | P16 | P08 | P04 | Connected components for PRIMARY_IDS."""
    pre = runs_root / run_name / PRE
    rd = np.asarray(np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")[rd_index], dtype=np.float64)
    val = np.asarray(np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")[rd_index], dtype=bool)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    methods_map = {m[0]: (m[1], m[2]) for m in METHODS}

    fig, axes = plt.subplots(len(PRIMARY_IDS), 5, figsize=(15.5, 3.0 * len(PRIMARY_IDS)))
    for r, mid in enumerate(PRIMARY_IDS):
        nm, np_ = methods_map[mid]
        det_dir = phase_dir / mid / run_name
        summary = pd.read_csv(det_dir / "frame_detection_summary.csv")
        row = summary.iloc[rd_index]
        states = np.load(det_dir / "patch_state_p04.npy", mmap_mode="r")[rd_index]
        labels = np.load(det_dir / "patch_component_labels.npy", mmap_mode="r")[rd_index]
        z, _, _, _ = _smooth_and_z(rd, val, denoiser="gaussian", normalization_method=nm, normalization_params=np_)
        if z is not None:
            flat = {}
            for sz in SCALES:
                sc, acc = _scores(z, val, sz, score_mode="abs")
                t = float(row[f"T24_p{sz:02d}"])
                flat[sz] = acc & (sc > t)
            hier = _pure_hierarchy(flat)
            lim = 1.0 if nm in BOUNDED_CDF_METHODS else 3.0
        else:
            hier = {16: np.zeros((16, 16)), 8: np.zeros((32, 32)), 4: np.zeros((64, 64))}
            lim = 1.0

        axes[r, 0].imshow(z if z is not None else np.zeros_like(rd), origin="lower", cmap=cmap, vmin=-lim, vmax=lim)
        axes[r, 0].set_ylabel(f"{mid}\n(±{lim:g})", fontsize=10, fontweight="bold")
        axes[r, 1].imshow(hier[16], origin="lower", cmap="gray", vmin=0, vmax=1)
        axes[r, 2].imshow(hier[8], origin="lower", cmap="gray", vmin=0, vmax=1)
        axes[r, 3].imshow(states == 1, origin="lower", cmap="gray", vmin=0, vmax=1)
        comp_vis = np.where(labels > 0, labels, np.nan)
        cm_comp = plt.get_cmap("tab20").copy()
        cm_comp.set_bad("black")
        axes[r, 4].imshow(comp_vis, origin="lower", cmap=cm_comp, interpolation="nearest")
        n_act = int((states == 1).sum())
        n_cmp = int(len(np.unique(labels[labels > 0])))
        axes[r, 3].set_title(f"P04 ({n_act} px)", fontsize=9)
        axes[r, 4].set_title(f"Comps ({n_cmp})", fontsize=9)
        if r == 0:
            axes[r, 0].set_title("Normalized map", fontsize=9.5)
            axes[r, 1].set_title("P16 active", fontsize=9.5)
            axes[r, 2].set_title("P08 active", fontsize=9.5)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(title, fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _make_p2_gif(
    out_path: Path, runs_root: Path, phase_dir: Path, run_name: str,
    indices: np.ndarray, case: str,
):
    pre = runs_root / run_name / PRE
    rd_all = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val_all = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
    man = pd.read_csv(pre / "01_rd_manifest.csv")
    times = pd.to_datetime(man.end_time, utc=True)
    mids = ["N0", "N1", "N3", "N3R6"]
    states_by_m = {m: np.load(phase_dir / m / run_name / "patch_state_p04.npy", mmap_mode="r") for m in mids}

    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.6))
    i0 = int(indices[0])
    imgs = [axes[0].imshow(np.where(val_all[i0], rd_all[i0], np.nan), origin="lower", cmap=cmap, vmin=-150, vmax=150)]
    axes[0].set_title("RD (±150 DN/s)", fontsize=9.5)
    axes[0].axis("off")
    for k, m in enumerate(mids, start=1):
        imgs.append(axes[k].imshow(states_by_m[m][i0] == 1, origin="lower", cmap="gray", vmin=0, vmax=1))
        axes[k].set_title(f"{m} P04", fontsize=9.5)
        axes[k].axis("off")
    supt = fig.suptitle("", fontsize=11)
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])

    def update(t):
        ii = int(indices[t])
        imgs[0].set_array(np.where(val_all[ii], rd_all[ii], np.nan))
        counts = []
        for k, m in enumerate(mids, start=1):
            st = states_by_m[m][ii] == 1
            imgs[k].set_array(st)
            counts.append(f"{m}={int(st.sum())}")
        supt.set_text(f"{case} (P2-B) | {times.iloc[ii].strftime('%Y-%m-%d %H:%M')} UTC | idx={ii} | " + " ".join(counts))
        return (*imgs, supt)

    anim = FuncAnimation(fig, update, frames=len(indices), interval=550, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=2))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "figures").mkdir()

    # Step 1: P2-A (production thresholds, absolute_p04_floor=0.5)
    p2a_dir = out / "P2A"
    p2b_dir = out / "P2B"
    calib_rows = []
    frame_rows = []
    b03_rows = []
    b05_rows = []

    geom_cache = {r: _load_geometry(args.runs / r / PRE) for r in RUNS}
    score_caches: dict[tuple[str, str], list] = {}

    for run_name in RUNS:
        run_dir = args.runs / run_name
        pre = run_dir / PRE
        kwargs = _baseline_kwargs(run_dir)
        # Count warmup frames using N0 baseline summary
        n0_arch = pd.read_csv(run_dir / RAW / "frame_detection_summary.csv")
        n_warmup = int((n0_arch["status"] == "WARMUP").sum())
        n0_q = None

        for mid, nm, np_ in METHODS:
            man, cache = _compute_run_cache(pre, nm, np_, kwargs["score_mode"])
            score_caches[(run_name, mid)] = cache
            w_list = [sc[4][acc[4]] for i in range(n_warmup) for hd, sc, acc, _, _ in [cache[i]] if hd]
            w_sc = np.concatenate(w_list) if w_list else np.array([], dtype=np.float64)
            if mid == "N0":
                n0_q = float(np.mean(w_sc <= 0.5)) if len(w_sc) else 0.5
                cal_floor = 0.5
                # Canonical run_detection call for N0 regression parity
                d_a = p2a_dir / mid / run_name
                d_a.parent.mkdir(parents=True, exist_ok=True)
                run_detection(
                    pre, output_dir=d_a, absolute_p04_floor=0.5,
                    normalization_method=nm, normalization_params=np_, **kwargs,
                )
            else:
                cal_floor = float(np.quantile(w_sc, n0_q)) if len(w_sc) else 0.0
                d_a = p2a_dir / mid / run_name
                _run_cached_detection(
                    man, cache, d_a, kwargs=kwargs, absolute_p04_floor=0.5,
                    norm_method=nm, norm_params=np_,
                )
            w_med = float(np.median(w_sc)) if len(w_sc) else np.nan
            w_p95 = float(np.percentile(w_sc, 95)) if len(w_sc) else np.nan
            d_b = p2b_dir / mid / run_name
            _run_cached_detection(
                man, cache, d_b, kwargs=kwargs, absolute_p04_floor=cal_floor,
                norm_method=nm, norm_params=np_,
            )
            calib_rows.append({
                "run": run_name, "method_id": mid, "normalization_method": nm,
                "score_scale": "bounded_signed_cdf" if nm in BOUNDED_CDF_METHODS else "unbounded_z",
                "p2a_floor": 0.5,
                "p2a_scale_compatible": bool(nm not in BOUNDED_CDF_METHODS),
                "n_warmup_frames": n_warmup,
                "n0_warmup_quantile_of_0p5": n0_q,
                "p2b_calibrated_floor": cal_floor,
                "warmup_p04_median": w_med,
                "warmup_p04_p95": w_p95,
            })
            print(f"[{run_name}] {mid}: P2-A done | P2-B floor={cal_floor:.4f}", flush=True)

    pd.DataFrame(calib_rows).to_csv(out / "p2b_calibration_table.csv", index=False)

    # Step 2: Verify exact N0 P2-A reproduction vs archived raw detection
    repro = []
    for run_name in RUNS:
        run_dir = args.runs / run_name
        d0 = p2a_dir / "N0" / run_name
        repro.append({
            "run": run_name,
            "patch_state_equal": bool(np.array_equal(
                np.load(run_dir / RAW / "patch_state_p04.npy"),
                np.load(d0 / "patch_state_p04.npy"),
            )),
            "labels_equal": bool(np.array_equal(
                np.load(run_dir / RAW / "patch_component_labels.npy"),
                np.load(d0 / "patch_component_labels.npy"),
            )),
        })
    (out / "p2_n0_regression.json").write_text(json.dumps(repro, indent=2), encoding="utf-8")

    # Step 3: Benchmark evaluation across B01-B05
    for case, run_name, start, end in CASES:
        run_dir = args.runs / run_name
        pre = run_dir / PRE
        man = pd.read_csv(pre / "01_rd_manifest.csv")
        times = pd.to_datetime(man.end_time, utc=True)
        indices = np.flatnonzero(
            (times.dt.floor("min") >= pd.Timestamp(start, tz="UTC"))
            & (times.dt.floor("min") <= pd.Timestamp(end, tz="UTC"))
        )
        rd_all = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        val_all = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
        geom = geom_cache[run_name]

        for phase, pdir in (("P2A", p2a_dir), ("P2B", p2b_dir)):
            for mid, nm, np_ in METHODS:
                det_dir = pdir / mid / run_name
                summ = pd.read_csv(det_dir / "frame_detection_summary.csv")
                states = np.load(det_dir / "patch_state_p04.npy", mmap_mode="r")
                labels = np.load(det_dir / "patch_component_labels.npy", mmap_mode="r")
                qc_map = _compute_p16_qc_from_cache(det_dir, score_caches[(run_name, mid)], indices)
                for i in indices:
                    ii = int(i)
                    r = summ.iloc[ii]
                    st = states[ii]
                    lb = labels[ii]
                    n_act = int((st == 1).sum()) if str(r["status"]) == "VALID" else np.nan
                    n_cmp = int(len(np.unique(lb[lb > 0]))) if str(r["status"]) == "VALID" else 0
                    qc = qc_map[ii]
                    stamp = times.iloc[ii].strftime("%Y-%m-%d %H:%M")
                    frame_rows.append({
                        "phase": phase, "case": case, "run": run_name,
                        "method_id": mid, "normalization_method": nm,
                        "rd_index": ii, "pair_index": int(man.iloc[ii].pair_index),
                        "end_time": man.iloc[ii].end_time, "stamp": stamp,
                        "status": str(r["status"]),
                        "T24_p16": float(r["T24_p16"]),
                        "T24_p08": float(r["T24_p08"]),
                        "T24_p04": float(r["T24_p04"]),
                        "floor_p04": float(r["floor_p04"]),
                        "effective_threshold_p04": float(r["effective_threshold_p04"]),
                        "floor_bound_p04": bool(r["floor_bound_p04"]),
                        "active_fraction_pre": float(r["active_fraction_pre"]),
                        "n_active_p04": n_act,
                        "n_components": n_cmp,
                        "p16_nwtv": qc["p16_nwtv"],
                        "p16_active_frac": qc["p16_active_frac"],
                        "qc_pass": qc["qc_pass"],
                        "tracking_input_patches": int(n_act) if (qc["qc_pass"] and np.isfinite(n_act)) else 0,
                    })
                    if case == "B03" and stamp in {
                        "2009-12-16 09:54", "2009-12-16 10:54", "2009-12-16 11:24"
                    }:
                        roi = _b03_roi_counts(
                            st, np.asarray(rd_all[ii], dtype=np.float64),
                            np.asarray(val_all[ii], dtype=bool),
                            geom["patch_pa"], geom["patch_rad"], geom["patch_x"], geom["patch_y"],
                        )
                        b03_rows.append({"phase": phase, "method_id": mid, "stamp": stamp,
                                         "rd_index": ii, "qc_pass": qc["qc_pass"], **roi})
                    if case == "B05" and stamp in {
                        "2010-12-12 05:24", "2010-12-12 06:54", "2010-12-12 08:54"
                    }:
                        sep = _b05_separation_metrics(st, lb, geom["patch_pa"], geom["patch_rad"])
                        b05_rows.append({"phase": phase, "method_id": mid, "stamp": stamp,
                                         "rd_index": ii, "qc_pass": qc["qc_pass"], **sep})

        # Temporal animations for B03 and B05 (P2-B)
        if case in ("B03", "B05"):
            _make_p2_gif(out / "figures" / f"{case}_P2B_temporal.gif", args.runs, p2b_dir, run_name, indices, case)

    fdf = pd.DataFrame(frame_rows)
    fdf.to_csv(out / "p2_frame_metrics.csv", index=False)
    pd.DataFrame(b03_rows).to_csv(out / "p2_b03_roi_breakdown.csv", index=False)
    pd.DataFrame(b05_rows).to_csv(out / "p2_b05_separation.csv", index=False)

    # Case-level summary table
    summary_rows = []
    for (phase, case, mid), grp in fdf.groupby(["phase", "case", "method_id"], sort=True):
        summary_rows.append({
            "phase": phase, "case": case, "method_id": mid,
            "n_frames": len(grp),
            "n_valid": int((grp["status"] == "VALID").sum()),
            "n_qc_pass": int(grp["qc_pass"].sum()),
            "n_global_act": int((grp["status"] == "GLOBAL_ACTIVATION").sum()),
            "active_p04_sum": int(grp["n_active_p04"].fillna(0).sum()),
            "tracking_input_sum": int(grp["tracking_input_patches"].sum()),
            "active_p04_med": float(grp["n_active_p04"].fillna(0).median()),
            "n_comp_med": float(grp["n_components"].median()),
            "eff_thr_med": float(grp["effective_threshold_p04"].median()),
            "p16_nwtv_med": float(grp["p16_nwtv"].median()),
        })
    pd.DataFrame(summary_rows).to_csv(out / "p2_comparison_by_case.csv", index=False)

    # Step 4: Figures
    _plot_threshold_timeseries(out / "figures", fdf)
    _plot_component_sizes(out / "figures", fdf)
    reps = [
        ("B02", "colleague_20091216_verify", 104, "B02 | 2009-12-16 04:54 UTC (P2-B)"),
        ("B03", "colleague_20091216_verify", 114, "B03 | 2009-12-16 09:54 UTC (P2-B)"),
        ("B03", "colleague_20091216_verify", 116, "B03 | 2009-12-16 10:54 UTC (P2-B)"),
        ("B04", "colleague_20091216_17_verify", 141, "B04 | 2009-12-16 23:24 UTC (P2-B)"),
        ("B05", "colleague_20101212_verify", 69, "B05 | 2010-12-12 06:54 UTC (P2-B)"),
        ("B05", "colleague_20101212_verify", 73, "B05 | 2010-12-12 08:54 UTC (P2-B)"),
    ]
    for case, rname, idx, ttl in reps:
        stamp_tag = ttl.split("|")[1].strip().split(" UTC")[0].replace("-", "").replace(":", "").replace(" ", "_")
        _plot_representative_grid(
            out / "figures" / f"grid_{case}_{stamp_tag}.png",
            args.runs, p2b_dir, rname, idx, ttl,
        )

    print("Saved P2 detection benchmark to", out)


if __name__ == "__main__":
    main()
