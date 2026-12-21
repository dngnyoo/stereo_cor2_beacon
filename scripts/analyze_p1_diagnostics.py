"""Extended read-only P1 diagnostics for N0-N3 and mechanism ablations.

Does not modify baseline artifacts or production pipeline behavior.
Computes scale-free contrast, signal-dependent background stretching,
tile-boundary jumps, invalid-pixel mask bias, outlier diffusion under
Gaussian smoothing, real-data N3 invariants, temporal consistency,
B05 cross-structure profiles, histograms/CDFs, and B03/B05 animations.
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
from scipy.ndimage import gaussian_filter

from cme_pipeline.core.sparse_masks import load_family_masks
from cme_pipeline.stages.detection.detection import _smooth_and_z
from scripts.experiment_adaptive_normalization import (
    CASES,
    PRE,
    _clip_histogram,
    reference_clahe,
    robust_z,
)


def clipped_global_z(smoothed: np.ndarray, valid: np.ndarray, percentile: float = 99.5):
    """Ablation control: clip smoothed RD at +-P(percentile)(|RD|), then global Z-score."""
    mask = valid & np.isfinite(smoothed)
    out = np.full(smoothed.shape, np.nan)
    vals = smoothed[mask]
    if not len(vals):
        return out, np.nan, np.nan, np.nan
    q = float(np.percentile(np.abs(vals), percentile))
    if q <= 0:
        return out, 0.0, 0.0, 0.0
    clipped = np.clip(vals, -q, q)
    mean, std = float(clipped.mean()), float(clipped.std())
    if std > 0:
        out[mask] = (clipped - mean) / std
    return out, q, mean, std


def global_masked_signed_cdf(smoothed: np.ndarray, valid: np.ndarray, *,
                             clip_limit: float = 0.01, bins: int = 256,
                             percentile: float = 99.5):
    """Ablation control: global (non-tiled) masked zero-anchored clipped CDF."""
    mask = valid & np.isfinite(smoothed)
    h, w = smoothed.shape
    return reference_clahe(
        smoothed, mask, tile=max(h, w), clip_limit=clip_limit,
        bins=bins, masked=True, signed=True, percentile=percentile,
    )


def scale_free_metrics(arr: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    """Scale-invariant magnitude stats to avoid display-range illusions."""
    m = valid & np.isfinite(arr)
    v = np.abs(arr[m])
    if not len(v):
        return {k: np.nan for k in ("abs_med", "abs_mad", "abs_p95", "abs_p99", "abs_max", "contrast_p99_over_med")}
    med = float(np.median(v))
    mad = float(1.4826 * np.median(np.abs(v - med)))
    p95, p99 = (float(x) for x in np.percentile(v, [95, 99]))
    return {
        "abs_med": med,
        "abs_mad": mad,
        "abs_p95": p95,
        "abs_p99": p99,
        "abs_max": float(v.max()),
        "contrast_p99_over_med": (p99 / med) if med > 1e-12 else np.nan,
    }


def tile_boundary_jump_ratio(arr: np.ndarray, valid: np.ndarray, tile: int = 32) -> float:
    """Ratio of mean |grad| across tile seams to mean |grad| inside tiles."""
    m = valid & np.isfinite(arr)
    h, w = arr.shape
    # Horizontal seams (between row k*tile-1 and k*tile)
    dy = np.abs(arr[1:, :] - arr[:-1, :])
    my = m[1:, :] & m[:-1, :]
    seam_y = np.zeros(h - 1, dtype=bool)
    seam_y[tile - 1::tile] = True
    # Vertical seams
    dx = np.abs(arr[:, 1:] - arr[:, :-1])
    mx = m[:, 1:] & m[:, :-1]
    seam_x = np.zeros(w - 1, dtype=bool)
    seam_x[tile - 1::tile] = True

    seam_vals = np.concatenate([dy[seam_y][my[seam_y]], dx[:, seam_x][mx[:, seam_x]]])
    int_vals = np.concatenate([dy[~seam_y][my[~seam_y]], dx[:, ~seam_x][mx[:, ~seam_x]]])
    if len(seam_vals) == 0 or len(int_vals) == 0:
        return np.nan
    denom = float(int_vals.mean())
    return float(seam_vals.mean() / denom) if denom > 1e-12 else np.nan


def border_vs_interior_bias(arr: np.ndarray, valid: np.ndarray, tile: int = 32) -> dict[str, float]:
    """Compare absolute-signal statistics in partial-valid (border) vs fully-valid (interior) tiles."""
    h, w = arr.shape
    border_vals, interior_vals = [], []
    for iy in range(0, h, tile):
        for ix in range(0, w, tile):
            vm = valid[iy:iy + tile, ix:ix + tile]
            am = arr[iy:iy + tile, ix:ix + tile]
            frac = float(vm.mean())
            if frac == 1.0:
                interior_vals.append(am[vm & np.isfinite(am)])
            elif 0.1 <= frac <= 0.85:
                border_vals.append(am[vm & np.isfinite(am)])
    if not border_vals or not interior_vals:
        return {"border_med_abs": np.nan, "interior_med_abs": np.nan, "border_over_interior_std": np.nan}
    bv = np.concatenate(border_vals)
    iv = np.concatenate(interior_vals)
    # Center-invariant spread comparison (N2 is in [0,1], others centered near 0)
    b_std, i_std = float(np.std(bv)), float(np.std(iv))
    return {
        "border_med_abs": float(np.median(np.abs(bv - np.median(iv)))),
        "interior_med_abs": float(np.median(np.abs(iv - np.median(iv)))),
        "border_over_interior_std": (b_std / i_std) if i_std > 1e-12 else np.nan,
    }


def outlier_stats(arr: np.ndarray, valid: np.ndarray, thr_abs: float = 500.0) -> dict[str, float]:
    vals = arr[valid & np.isfinite(arr)]
    if not len(vals):
        return {}
    centered = vals - vals.mean()
    sq = centered ** 2
    tot = float(sq.sum())
    order = np.sort(sq)[::-1]
    abs_v = np.abs(vals)
    med = float(np.median(vals))
    mad = float(1.4826 * np.median(np.abs(vals - med)))
    std = float(vals.std())
    return {
        "max_abs": float(abs_v.max()),
        "std": std,
        "mad_scale": mad,
        "std_over_mad": (std / mad) if mad > 1e-12 else np.nan,
        "p995_abs": float(np.percentile(abs_v, 99.5)),
        "p999_abs": float(np.percentile(abs_v, 99.9)),
        "n_abs_gt_500": int((abs_v > thr_abs).sum()),
        "n_robz_gt_10": int((np.abs(vals - med) / mad > 10).sum()) if mad > 1e-12 else 0,
        "top1_var_pct": (100.0 * float(order[:1].sum()) / tot) if tot > 0 else np.nan,
        "top5_var_pct": (100.0 * float(order[:5].sum()) / tot) if tot > 0 else np.nan,
        "top10_var_pct": (100.0 * float(order[:10].sum()) / tot) if tot > 0 else np.nan,
    }


def make_temporal_gif(out_path: Path, frames: list[dict], title_prefix: str):
    """Create side-by-side temporal animation for RD, N0, N1, N3, and baseline union mask."""
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    gray = plt.get_cmap("gray").copy()
    gray.set_bad("black")
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
    imgs = []
    f0 = frames[0]
    specs = [
        ("RD (±150 DN/s)", f0["rd"], cmap, -150, 150),
        ("N0: Global Z (±3)", f0["N0"], cmap, -3, 3),
        ("N1: Med/MAD Z (±3)", f0["N1"], cmap, -3, 3),
        ("N3: Signed CDF (±1)", f0["N3"], cmap, -1, 1),
        ("Baseline mask (N0)", f0["mask"], gray, 0, 1),
    ]
    for ax, (label, arr, cm, lo, hi) in zip(axes, specs):
        imgs.append(ax.imshow(arr, origin="lower", cmap=cm, vmin=lo, vmax=hi, animated=True))
        ax.set_title(label, fontsize=10)
        ax.axis("off")
    supt = fig.suptitle("", fontsize=11)
    fig.text(0.5, 0.015, "Display scales fixed per method; N0/N1 Z-score vs N3 bounded CDF.",
             ha="center", fontsize=8.5)
    fig.tight_layout(rect=[0, 0.04, 1, 0.92])

    def update(i):
        fr = frames[i]
        for im, key in zip(imgs, ("rd", "N0", "N1", "N3", "mask")):
            im.set_array(fr[key])
        supt.set_text(
            f"{title_prefix} | {fr['stamp']} UTC | idx={fr['rd_index']} pair={fr['pair_index']} "
            f"| SD/MAD={fr['sd_mad']:.1f} | N0 px={fr['mask_px']}"
        )
        return (*imgs, supt)

    anim = FuncAnimation(fig, update, frames=len(frames), interval=500, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=2))
    plt.close(fig)


def plot_matched_quantile_b03_b05(out_dir: Path, samples: dict[str, dict]):
    """Compare N0, N1, N3, C_clip_z, N3_global using each frame's own 99th-percentile |val| display."""
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    methods = [("rd", "Original RD (±150)"), ("N0", "N0: Global Z"), ("C_clip_z", "Clip-only Z (P99.5)"),
               ("N1", "N1: Med/MAD Z"), ("N3_global", "N3g: Global Signed CDF"), ("N3", "N3: Local Signed CDF")]
    for key, rec in samples.items():
        fig, axes = plt.subplots(2, 3, figsize=(13, 8.2))
        v = rec["valid"]
        for ax, (m, label) in zip(axes.flat, methods):
            arr = rec[m]
            if m == "rd":
                lo, hi = -150.0, 150.0
                shown = np.where(v, arr, np.nan)
                sub = "fixed ±150 DN/s"
            else:
                vals = np.abs(arr[v & np.isfinite(arr)])
                p99 = float(np.percentile(vals, 99)) if len(vals) else 1.0
                lo, hi = -p99, p99
                shown = arr
                sub = f"matched ±P99={p99:.2f}"
            im = ax.imshow(shown, origin="lower", cmap=cmap, vmin=lo, vmax=hi)
            ax.set_title(f"{label}\n({sub})", fontsize=10)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
        fig.suptitle(f"Matched-quantile (P99) diagnostic & mechanism ablations: {rec['title']}", fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.savefig(out_dir / f"matched_p99_{key}.png", dpi=150)
        plt.close(fig)


def plot_histograms_and_cdfs(out_dir: Path, samples: dict[str, dict]):
    """Plot smoothed RD & normalized distributions and empirical CDFs for key frames."""
    keys = ["B02_0454", "B03_0954", "B04_2324", "B05_0654"]
    keys = [k for k in keys if k in samples]
    fig, axes = plt.subplots(len(keys), 3, figsize=(14, 3.2 * len(keys)))
    if len(keys) == 1:
        axes = axes[None, :]
    for row, key in enumerate(keys):
        rec = samples[key]
        v = rec["valid"]
        sm = rec["smoothed"][v]
        q = float(np.percentile(np.abs(sm), 99.5))
        ax0, ax1, ax2 = axes[row]
        ax0.hist(np.clip(sm, -q, q), bins=120, color="steelblue", alpha=0.85, density=True)
        ax0.axvline(0, color="k", lw=0.8, ls="--")
        ax0.set_title(f"{rec['title']}\nSmoothed RD clipped to ±P99.5={q:.1f} DN/s", fontsize=9)
        ax0.set_ylabel("Density")

        # Empirical CDF comparison for N0, N1, C_clip_z (clipped view [-4, 4])
        for m, col, lbl in [("N0", "tab:blue", "N0"), ("N1", "tab:orange", "N1"),
                            ("C_clip_z", "tab:green", "Clip-only Z")]:
            vals = np.sort(rec[m][v & np.isfinite(rec[m])])
            ys = np.linspace(0, 1, len(vals))
            sel = np.linspace(0, len(vals) - 1, min(1500, len(vals)), dtype=int)
            ax1.plot(vals[sel], ys[sel], color=col, lw=1.3, label=lbl)
        ax1.set_xlim(-4, 4)
        ax1.set_title("Empirical CDF (Z-like methods)", fontsize=9)
        ax1.grid(alpha=0.25)
        if row == 0:
            ax1.legend(fontsize=8)

        for m, col, lbl in [("N3_global", "tab:purple", "N3 global"), ("N3", "tab:red", "N3 local")]:
            vals = np.sort(rec[m][v & np.isfinite(rec[m])])
            ys = np.linspace(0, 1, len(vals))
            sel = np.linspace(0, len(vals) - 1, min(1500, len(vals)), dtype=int)
            ax2.plot(vals[sel], ys[sel], color=col, lw=1.3, label=lbl)
        ax2.set_xlim(-1, 1)
        ax2.axvline(0, color="k", lw=0.6, ls="--")
        ax2.set_title("Empirical CDF (signed CDF methods)", fontsize=9)
        ax2.grid(alpha=0.25)
        if row == 0:
            ax2.legend(fontsize=8)
    fig.suptitle("Smoothed RD histograms and normalized empirical CDFs (valid pixels only)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_dir / "histograms_and_cdfs.png", dpi=150)
    plt.close(fig)


def plot_outlier_diffusion_b03(out_dir: Path, run_dir: Path, rd_index: int, stamp: str):
    """Visualize Gaussian sigma=1.0 spatial diffusion around the extreme pixel in B03 09:54."""
    rd = np.load(run_dir / PRE / "north_up_RD_DNs_per_second.npy", mmap_mode="r")[rd_index].astype(np.float64)
    val = np.load(run_dir / PRE / "north_up_pair_valid_masks.npy", mmap_mode="r")[rd_index].astype(bool)
    z, smoothed, mean, std = _smooth_and_z(rd, val, denoiser="gaussian")
    raw_abs = np.where(val, np.abs(rd), -1.0)
    py, px = np.unravel_index(int(np.argmax(raw_abs)), rd.shape)
    half = 12
    y0, y1 = max(0, py - half), min(256, py + half + 1)
    x0, x1 = max(0, px - half), min(256, px + half + 1)
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    panels = [
        (np.where(val[y0:y1, x0:x1], rd[y0:y1, x0:x1], np.nan), f"Raw RD near ({px},{py})\nmax={rd[py,px]:.1f} DN/s", -500, 500),
        (smoothed[y0:y1, x0:x1], f"Gaussian σ=1.0 smoothed\npeak={smoothed[py,px]:.1f} DN/s", -500, 500),
        (z[y0:y1, x0:x1], f"N0 Global Z\nSD={std:.1f} DN/s", -5, 5),
    ]
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    for ax, (arr, ttl, lo, hi) in zip(axes, panels):
        im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=lo, vmax=hi, extent=[x0, x1, y0, y1])
        ax.plot(px + 0.5, py + 0.5, "kx", ms=8, mew=1.5)
        ax.set_title(ttl, fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    fig.suptitle(f"B03 {stamp} UTC: Extreme-pixel footprint before/after Gaussian smoothing", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "b03_outlier_diffusion.png", dpi=150)
    plt.close(fig)
    return {"peak_xy": [int(px), int(py)], "raw_peak": float(rd[py, px]),
            "smoothed_peak": float(smoothed[py, px]),
            "raw_gt_500_px": int((np.abs(rd[val]) > 500).sum()),
            "smoothed_gt_500_px": int((np.abs(smoothed[val]) > 500).sum())}


def plot_b05_pa_profile(out_dir: Path, run_dir: Path, rd_index: int, stamp: str):
    """Angular (PA) profile at fixed radius through B05 06:54 northern/southern structures."""
    from astropy.io import fits
    from astropy.wcs import WCS
    from cme_pipeline.utils.geometry import compute_wcs_rasters

    pre = run_dir / PRE
    hdr_str = (pre / "target_wcs_header.txt").read_text(encoding="utf-8")
    wcs = WCS(fits.Header.fromstring(hdr_str, sep="\n"))
    sx, sy = wcs.world_to_pixel_values(0.0, 0.0)
    rasters = compute_wcs_rasters(wcs=wcs, center_xy=(sx, sy), patch_size=4)
    pa = rasters["pa_raster"]
    rad = rasters["radius_raster"]

    rd = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")[rd_index].astype(np.float64)
    val = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")[rd_index].astype(bool)
    z0, sm, _, _ = _smooth_and_z(rd, val, denoiser="gaussian")
    z1, _, _ = robust_z(sm, val)
    zc, _, _, _ = clipped_global_z(sm, val)
    n3g = global_masked_signed_cdf(sm, val)
    n3 = reference_clahe(sm, val, masked=True, signed=True)

    # Read archived family masks for mask 0069 (rd_index 69)
    fam_masks = load_family_masks(run_dir / "07_segmentation/data/arrays/family_pixel_masks.npz")
    f_info = {fid: int(m[rd_index].sum()) for fid, m in fam_masks.items() if int(m[rd_index].sum()) > 0}

    # East-limb PA band [30, 160] deg, radius band [38, 46] px (cuts both FAM_T16 & FAM_T15)
    bins = np.arange(30, 162, 2)
    centers = 0.5 * (bins[:-1] + bins[1:])
    ring = val & (rad >= 38) & (rad <= 46)
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.6), sharex=True)
    for ax, arrs, ttl in [
        (axes[0], [(sm, "Smoothed RD (DN/s)", "k")], "Physical smoothed RD (radius 38–46 px)"),
        (axes[1], [(z0, "N0 Global Z", "tab:blue"), (zc, "Clip-only Z", "tab:green"),
                   (z1, "N1 Med/MAD Z", "tab:orange")], "Z-like normalized scores (median per 2° PA bin)"),
        (axes[2], [(n3g, "N3 global CDF", "tab:purple"), (n3, "N3 local CDF", "tab:red")],
         "Bounded signed CDF scores (median per 2° PA bin)"),
    ]:
        for arr, lbl, col in arrs:
            ys = [np.nanmedian(arr[ring & (pa >= lo) & (pa < hi)]) if (ring & (pa >= lo) & (pa < hi)).any() else np.nan
                  for lo, hi in zip(bins[:-1], bins[1:])]
            ax.plot(centers, ys, label=lbl, color=col, lw=1.6)
        ax.axhline(0, color="gray", lw=0.7, ls="--")
        ax.set_ylabel(ttl.split("(")[0].strip())
        ax.set_title(ttl, fontsize=10)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8.5, loc="upper right")
    # Mark PA coverage of active baseline families inside this radial band
    for fid, color in [("FAM_T15", "tab:blue"), ("FAM_T16", "tab:red")]:
        if fid in fam_masks:
            fm = fam_masks[fid][rd_index] & (rad >= 38) & (rad <= 46)
            if fm.any():
                pvals = pa[fm]
                for ax in axes:
                    ax.axvspan(float(pvals.min()), float(pvals.max()), color=color, alpha=0.08)
    axes[-1].set_xlabel("Position Angle (deg, counter-clockwise from North)")
    fig.suptitle(f"B05 {stamp} UTC PA profile (r=38–46 px) | archived family px={f_info}", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_dir / "b05_pa_profile_0654.png", dpi=150)
    plt.close(fig)
    return {"family_pixels_at_frame": f_info}


def plot_bg_stretching(out_dir: Path, df: pd.DataFrame):
    """Plot P99.5(|smoothed RD|) vs background median(|map|) to expose signal-dependent stretching."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    for col, lbl, marker in [("N0_abs_med", "N0 Global Z", "o"),
                             ("N1_abs_med", "N1 Med/MAD Z", "s"),
                             ("C_clip_z_abs_med", "Clip-only Z", "^")]:
        axes[0].scatter(df["sm_p995_abs"], df[col], label=lbl, s=28, alpha=0.8, marker=marker)
    axes[0].set(xlabel="Smoothed |RD| P99.5 (DN/s)", ylabel="Frame median(|score|)",
                title="Z-like methods: background floor vs frame peak")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8.5)

    for col, lbl, marker in [("N3_global_abs_med", "N3 global CDF", "o"),
                             ("N3_abs_med", "N3 local CDF", "s")]:
        axes[1].scatter(df["sm_p995_abs"], df[col], label=lbl, s=28, alpha=0.8, marker=marker)
    axes[1].set(xlabel="Smoothed |RD| P99.5 (DN/s)", ylabel="Frame median(|score|)",
                title="Signed CDF methods: signal-dependent stretching")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8.5)

    fig.suptitle("P1 Diagnostic: Signal-dependent background amplification across B01–B05 (56 frames)", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_dir / "signal_dependent_background.png", dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--p1-dir", type=Path, required=True)
    args = p.parse_args()
    out_dir = args.p1_dir / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=False)

    all_rows = []
    outlier_rows = []
    invariant_failures = 0
    invariant_checked = 0
    samples = {}
    b03_frames, b05_frames = [], []
    extra = {}

    for case, run_name, start, end, _ in CASES:
        run_dir = args.runs / run_name
        pre = run_dir / PRE
        manifest = pd.read_csv(pre / "01_rd_manifest.csv")
        times = pd.to_datetime(manifest.end_time, utc=True)
        rd_all = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        val_all = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
        union_all = np.load(run_dir / "07_segmentation/data/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
        indices = np.flatnonzero(
            (times.dt.floor("min") >= pd.Timestamp(start, tz="UTC"))
            & (times.dt.floor("min") <= pd.Timestamp(end, tz="UTC"))
        )
        prev_maps = None
        for idx in indices:
            rd = np.asarray(rd_all[idx], dtype=np.float64)
            v = np.asarray(val_all[idx], dtype=bool)
            if not v.any() or not np.isfinite(rd[v]).all():
                continue
            z0, sm, mean, std = _smooth_and_z(rd, v, denoiser="gaussian")
            z1, med, mad = robust_z(sm, v)
            zc, qc, mc, sc = clipped_global_z(sm, v)
            n2 = reference_clahe(sm, v, masked=False, signed=False)
            n3 = reference_clahe(sm, v, masked=True, signed=True)
            n3g = global_masked_signed_cdf(sm, v)

            # Real-data invariant audit on N3
            invariant_checked += 1
            bad = (
                not np.isnan(n3[~v]).all()
                or not np.isfinite(n3[v]).all()
                or not np.all(n3[v & (sm == 0)] == 0)
                or not np.all(n3[v & (sm > 0)] >= 0)
                or not np.all(n3[v & (sm < 0)] <= 0)
                or float(np.max(np.abs(n3[v]))) > 1.0 + 1e-12
            )
            if bad:
                invariant_failures += 1

            raw_os = outlier_stats(rd, v)
            sm_os = outlier_stats(sm, v)
            stamp = times.iloc[idx].strftime("%Y-%m-%d %H:%M")
            row = {
                "case": case, "run": run_name, "rd_index": int(idx),
                "pair_index": int(manifest.iloc[idx].pair_index),
                "end_time": manifest.iloc[idx].end_time,
                "stamp": stamp,
                "baseline_union_px": int(union_all[idx].sum()),
                "raw_std": raw_os["std"], "raw_mad_scale": raw_os["mad_scale"],
                "raw_sd_over_mad": raw_os["std_over_mad"],
                "raw_max_abs": raw_os["max_abs"],
                "raw_top1_var_pct": raw_os["top1_var_pct"],
                "raw_top5_var_pct": raw_os["top5_var_pct"],
                "sm_std": sm_os["std"], "sm_mad_scale": sm_os["mad_scale"],
                "sm_sd_over_mad": sm_os["std_over_mad"],
                "sm_max_abs": sm_os["max_abs"],
                "sm_p995_abs": sm_os["p995_abs"],
                "sm_top1_var_pct": sm_os["top1_var_pct"],
                "sm_top5_var_pct": sm_os["top5_var_pct"],
                "clip_z_std": sc,
            }
            cur_maps = {"N0": z0, "N1": z1, "C_clip_z": zc, "N2": n2, "N3_global": n3g, "N3": n3}
            for mname, marr in cur_maps.items():
                sf = scale_free_metrics(marr, v)
                for k, val_s in sf.items():
                    row[f"{mname}_{k}"] = val_s
                row[f"{mname}_tile_jump"] = tile_boundary_jump_ratio(marr, v, tile=32)
                bb = border_vs_interior_bias(marr, v, tile=32)
                row[f"{mname}_border_std_ratio"] = bb["border_over_interior_std"]
                if prev_maps is not None:
                    pm, pv = prev_maps
                    both = v & pv & np.isfinite(marr) & np.isfinite(pm[mname])
                    if both.sum() > 10:
                        row[f"{mname}_temp_corr"] = float(np.corrcoef(marr[both], pm[mname][both])[0, 1])
                    else:
                        row[f"{mname}_temp_corr"] = np.nan
                else:
                    row[f"{mname}_temp_corr"] = np.nan
            prev_maps = (cur_maps, v)
            all_rows.append(row)

            if (case, stamp) in {
                ("B03", "2009-12-16 09:54"), ("B03", "2009-12-16 10:54"), ("B03", "2009-12-16 11:24"),
                ("B04", "2009-12-16 23:24"), ("B04", "2009-12-17 00:54"),
            }:
                outlier_rows.append({"case": case, "stamp": stamp, "rd_index": int(idx),
                                     "stage": "raw_RD", **raw_os})
                outlier_rows.append({"case": case, "stamp": stamp, "rd_index": int(idx),
                                     "stage": "smoothed_RD", **sm_os})

            sample_key = f"{case}_{times.iloc[idx].strftime('%H%M')}"
            if (case, times.iloc[idx].strftime("%Y-%m-%d %H:%M")) in {
                ("B02", "2009-12-16 04:54"),
                ("B03", "2009-12-16 09:54"),
                ("B03", "2009-12-16 10:54"),
                ("B04", "2009-12-16 23:24"),
                ("B05", "2010-12-12 06:54"),
                ("B05", "2010-12-12 08:54"),
            }:
                samples[sample_key] = dict(
                    title=f"{case} | {stamp} UTC", valid=v, rd=rd, smoothed=sm, **cur_maps
                )
            if case == "B03":
                b03_frames.append(dict(
                    stamp=stamp, rd_index=int(idx), pair_index=int(manifest.iloc[idx].pair_index),
                    sd_mad=sm_os["std_over_mad"], mask_px=int(union_all[idx].sum()),
                    rd=np.where(v, rd, np.nan), N0=z0, N1=z1, N3=n3, mask=union_all[idx],
                ))
                if stamp == "2009-12-16 09:54":
                    extra["b03_diffusion"] = plot_outlier_diffusion_b03(out_dir, run_dir, int(idx), stamp)
            if case == "B05":
                b05_frames.append(dict(
                    stamp=stamp, rd_index=int(idx), pair_index=int(manifest.iloc[idx].pair_index),
                    sd_mad=sm_os["std_over_mad"], mask_px=int(union_all[idx].sum()),
                    rd=np.where(v, rd, np.nan), N0=z0, N1=z1, N3=n3, mask=union_all[idx],
                ))
                if stamp == "2010-12-12 06:54":
                    extra["b05_profile"] = plot_b05_pa_profile(out_dir, run_dir, int(idx), stamp)

    df = pd.DataFrame(all_rows)
    df.to_csv(out_dir / "p1_extended_metrics.csv", index=False)
    pd.DataFrame(outlier_rows).to_csv(out_dir / "outlier_diffusion_table.csv", index=False)

    # Case-level summary table
    summary_rows = []
    for case, grp in df.groupby("case", sort=True):
        s = {"case": case, "n_frames": len(grp),
             "sm_sd_over_mad_med": float(grp["sm_sd_over_mad"].median()),
             "sm_sd_over_mad_max": float(grp["sm_sd_over_mad"].max()),
             "sm_p995_med": float(grp["sm_p995_abs"].median()),
             "sm_p995_max": float(grp["sm_p995_abs"].max()),
             "baseline_union_px_sum": int(grp["baseline_union_px"].sum())}
        for m in ("N0", "C_clip_z", "N1", "N2", "N3_global", "N3"):
            s[f"{m}_contrast_med"] = float(grp[f"{m}_contrast_p99_over_med"].median())
            s[f"{m}_tile_jump_med"] = float(grp[f"{m}_tile_jump"].median())
            s[f"{m}_border_std_ratio_med"] = float(grp[f"{m}_border_std_ratio"].median())
            s[f"{m}_temp_corr_med"] = float(grp[f"{m}_temp_corr"].median())
        summary_rows.append(s)
    pd.DataFrame(summary_rows).to_csv(out_dir / "p1_case_summary.csv", index=False)

    # Figures and animations
    plot_matched_quantile_b03_b05(out_dir, samples)
    plot_histograms_and_cdfs(out_dir, samples)
    plot_bg_stretching(out_dir, df)
    make_temporal_gif(out_dir / "B03_temporal_comparison.gif", b03_frames, "B03")
    make_temporal_gif(out_dir / "B05_temporal_comparison.gif", b05_frames, "B05")

    # Correlation between frame P99.5 and background floor
    stretch_corr = {
        m: float(np.corrcoef(df["sm_p995_abs"], df[f"{m}_abs_med"])[0, 1])
        for m in ("N0", "C_clip_z", "N1", "N3_global", "N3")
    }
    report = {
        "n3_real_data_frames_checked": invariant_checked,
        "n3_real_data_invariant_failures": invariant_failures,
        "p995_vs_abs_med_corr": stretch_corr,
        **extra,
    }
    (out_dir / "p1_audit_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved extended P1 diagnostics to {out_dir}")


if __name__ == "__main__":
    main()
