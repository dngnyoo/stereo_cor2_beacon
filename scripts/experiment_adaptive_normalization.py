"""Read-only P0/P1 normalization experiment on archived COR2 RD.

Run from repository root with PYTHONPATH=. python scripts/experiment_adaptive_normalization.py.
N2 is an unmasked, NumPy reference CLAHE (not a scikit-image equivalence claim).
N3 is masked, zero-anchored CLAHE. Neither is connected to the production detector.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cme_pipeline.stages.detection.detection import _smooth_and_z, run_detection


# Case selection is by manifest end time (UTC), never by hard-coded array index.
CASES = [
    ("B01", "colleague_20091216_verify", "2009-12-15 00:24", "2009-12-15 06:24",
     ["2009-12-15 01:54", "2009-12-15 02:54"]),
    ("B02", "colleague_20091216_verify", "2009-12-16 02:54", "2009-12-16 06:54",
     ["2009-12-16 02:54", "2009-12-16 04:54"]),
    ("B03", "colleague_20091216_verify", "2009-12-16 08:24", "2009-12-16 16:24",
     ["2009-12-16 09:54", "2009-12-16 10:54", "2009-12-16 11:24"]),
    ("B04", "colleague_20091216_17_verify", "2009-12-16 22:54", "2009-12-17 01:54",
     ["2009-12-16 22:54", "2009-12-16 23:24", "2009-12-17 00:54"]),
    ("B05", "colleague_20101212_verify", "2010-12-12 04:39", "2010-12-12 10:00",
     ["2010-12-12 05:24", "2010-12-12 06:54", "2010-12-12 08:54"]),
]
PRE = Path("01_preprocessing/data/acquisition/preprocessed")
RAW = Path("02_detection/data/raw")


def _clip_histogram(hist, limit):
    """Redistribute integer counts deterministically without exceeding the cap."""
    hist = np.asarray(hist, dtype=np.int64).copy()
    total = int(hist.sum())
    cap = max(int(np.ceil(total / len(hist))), int(np.ceil(limit * total)))
    hist = np.minimum(hist, cap)
    excess = total - int(hist.sum())
    while excess:
        free = np.flatnonzero(hist < cap)
        if not len(free):
            raise AssertionError("histogram capacity exhausted")
        share = excess // len(free)
        if share:
            inc = np.minimum(cap - hist[free], share)
            hist[free] += inc
            excess -= int(inc.sum())
        else:
            # Spread remainder across available bins rather than bias low bins.
            take = free[(np.arange(excess) * len(free)) // excess]
            hist[take] += 1
            excess = 0
    assert hist.sum() == total and np.all(hist <= cap)
    return hist


def reference_clahe(image, valid, *, tile=32, clip_limit=.01, bins=256,
                    masked=True, signed=True, percentile=99.5):
    """Fixed grid, clipped local CDFs, bilinear interpolation at tile centers.

    Signed mode anchors each tile at physical RD zero, NOT its local median.
    Invalid samples never enter masked histograms. Sparse/constant tiles fall
    back to the global CDF. A globally constant frame returns a neutral map.
    """
    image = np.asarray(image, dtype=float)
    valid = np.asarray(valid, dtype=bool) & np.isfinite(image)
    if image.ndim != 2 or valid.shape != image.shape:
        raise ValueError("expected matching 2D arrays")
    h, w = image.shape
    if h % tile or w % tile or bins < 4 or not 0 < clip_limit <= 1:
        raise ValueError("invalid tile/bin/clip settings")
    result = np.full(image.shape, np.nan)
    values = image[valid]
    if not len(values):
        return result
    q = float(np.percentile(np.abs(values), percentile))
    if q <= 0 or np.ptp(values) <= 0:
        result[valid] = 0. if signed else .5
        return result

    edges = np.linspace(-q, q, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    # Explicitly include CDF endpoints and the zero anchor in interpolation.
    xp = np.concatenate(([-q], centers, [q]))
    filled = np.where(valid, np.clip(image, -q, q), 0.)
    global_values = filled[valid] if masked else filled.ravel()

    def cdf(samples):
        counts, _ = np.histogram(samples, bins=edges)
        clipped = _clip_histogram(counts, clip_limit)
        return np.concatenate(([0.], (np.cumsum(clipped) - .5 * clipped)
                               / clipped.sum(), [1.]))

    fallback = cdf(global_values)
    nr, nc = h // tile, w // tile
    lookup = np.empty((nr, nc, len(xp)))
    for iy in range(nr):
        for ix in range(nc):
            sl = (slice(iy * tile, (iy + 1) * tile),
                  slice(ix * tile, (ix + 1) * tile))
            samples = filled[sl][valid[sl]] if masked else filled[sl].ravel()
            lookup[iy, ix] = (cdf(samples) if len(samples) >= 32
                              and np.ptp(samples) > 0 else fallback)

    y, x = np.indices(image.shape, dtype=float)
    gy = np.clip((y + .5) / tile - .5, 0, nr - 1)
    gx = np.clip((x + .5) / tile - .5, 0, nc - 1)
    iy = gy.astype(int)
    ix = gx.astype(int)
    dy, dx = gy - iy, gx - ix
    upper_y = np.minimum(iy + 1, nr - 1)
    upper_x = np.minimum(ix + 1, nc - 1)
    # Evaluate neighboring tile LUTs only at the current pixel's bin.
    k = np.clip(np.searchsorted(xp, filled, side="right") - 1, 0, len(xp) - 2)
    f = (filled - xp[k]) / (xp[k + 1] - xp[k])
    k0 = int(np.searchsorted(xp, 0., side="right") - 1)
    f0 = -xp[k0] / (xp[k0 + 1] - xp[k0])

    def evaluate(row, col):
        lut = lookup
        val = (1 - f) * lut[row, col, k] + f * lut[row, col, k + 1]
        if not signed:
            return val
        zero = (1 - f0) * lut[row, col, k0] + f0 * lut[row, col, k0 + 1]
        # When a clipped CDF is flat, preserve non-reversal and exact zero.
        delta = val - zero
        return np.where(filled > 0, np.maximum(delta, 0) / np.maximum(1 - zero, 1e-12),
                        np.where(filled < 0, np.minimum(delta, 0) / np.maximum(zero, 1e-12), 0.))

    mapped = ((1 - dy) * (1 - dx) * evaluate(iy, ix)
              + (1 - dy) * dx * evaluate(iy, upper_x)
              + dy * (1 - dx) * evaluate(upper_y, ix)
              + dy * dx * evaluate(upper_y, upper_x))
    result[valid] = np.clip(mapped[valid], -1. if signed else 0., 1.)
    return result


def robust_z(smoothed, valid):
    mask = valid & np.isfinite(smoothed)
    values = smoothed[mask]
    out = np.full(smoothed.shape, np.nan)
    if not len(values):
        return out, np.nan, np.nan
    med = float(np.median(values))
    scale = float(1.4826 * np.median(np.abs(values - med)))
    if scale > 0:
        out[mask] = (values - med) / scale
    return out, med, scale


def self_test():
    rng = np.random.default_rng(20261221)
    a = rng.normal(size=(64, 64))
    a[15, 15] = 0.
    v = np.ones(a.shape, bool)
    v[:, :9] = False
    a[0, 0] = 1e12
    b = reference_clahe(a, v)
    assert np.isnan(b[~v]).all()
    assert np.isfinite(b[v]).all()
    assert b[15, 15] == 0.
    assert np.all(b[v & (a > 0)] >= 0)
    assert np.all(b[v & (a < 0)] <= 0)
    assert np.max(np.abs(b[v])) <= 1
    a[0, 0] = -1e12
    assert np.array_equal(b, reference_clahe(a, v), equal_nan=True)
    assert np.all(reference_clahe(np.zeros_like(a), v)[v] == 0)
    hist = np.array([100, 0, 0, 0, 0, 0, 0, 0])
    assert _clip_histogram(hist, .01).sum() == 100
    print("Synthetic CLAHE invariants PASS")


def baseline_replay(run, out):
    """Use exact production detector; compare archived raw detection artifacts."""
    meta = json.loads((run / RAW / "detection_metadata.json").read_text())
    kwargs = dict(
        denoiser=meta["denoiser"], requested_date=str(meta["requested_date"]),
        qc_max_active_fraction=meta["qc_max_active_fraction"],
        t24_mad_multiplier=meta["t24_mad_multiplier"], floor_mode=meta["floor_mode"],
        outer_floor_inner_px=meta["outer_floor_inner_px"],
        outer_floor_outer_px=meta["outer_floor_outer_px"],
        absolute_p04_floor=meta["absolute_p04_floor"], score_mode=meta["score_mode"],
    )
    if meta.get("evaluation_start_date") is not None:
        kwargs["evaluation_start_date"] = str(meta["evaluation_start_date"])
    run_detection(run / PRE, output_dir=out, **kwargs)
    result = {"run": run.name}
    for name in ("patch_state_p04.npy", "patch_component_labels.npy"):
        old = np.load(run / RAW / name)
        new = np.load(out / name)
        result[name] = bool(np.array_equal(old, new))
    try:
        pd.testing.assert_frame_equal(
            pd.read_csv(run / RAW / "frame_detection_summary.csv"),
            pd.read_csv(out / "frame_detection_summary.csv"),
            check_dtype=False, check_exact=False, rtol=1e-10, atol=1e-10)
        result["summary_equal"] = True
    except AssertionError as exc:
        result["summary_equal"] = False
        result["summary_difference"] = str(exc)
    return result


def figure(path, image, valid, maps, mask, title):
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    gray = plt.get_cmap("gray").copy()
    gray.set_bad("black")
    panels = [
        ("Original RD (DN/s)", np.where(valid, image, np.nan), cmap, -150, 150),
        ("N0: production Z", maps[0], cmap, -3, 3),
        ("N1: median/MAD Z", maps[1], cmap, -3, 3),
        ("N2: unmasked CLAHE CDF", maps[2], gray, 0, 1),
        ("N3: masked signed CDF", maps[3], cmap, -1, 1),
        ("Archived union mask (N0)", mask, gray, 0, 1),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for ax, (label, arr, cm, lo, hi) in zip(axes.flat, panels):
        im = ax.imshow(arr, origin="lower", cmap=cm, vmin=lo, vmax=hi)
        ax.set_title(label)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=.045, pad=.02)
    fig.suptitle(title)
    fig.text(.5, .015, "Different score scales: visual diagnostics only; not a detection comparison.",
             ha="center", fontsize=10)
    fig.tight_layout(rect=[0, .04, 1, .95])
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replay-baseline", action="store_true")
    args = p.parse_args()
    self_test()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.replay_baseline:
        results = []
        for name in sorted({case[1] for case in CASES}):
            record = baseline_replay(args.runs / name, args.out / ("N0_replay_" + name))
            results.append(record)
            print(record, flush=True)
        (args.out / "P0_baseline_replay.json").write_text(json.dumps(results, indent=2))
        if not all(r["patch_state_p04.npy"] and r["patch_component_labels.npy"]
                   and r["summary_equal"] for r in results):
            raise SystemExit("P0 mismatch: inspect replay JSON before P1")
    records = []
    for case, name, start, end, examples in CASES:
        run = args.runs / name
        pre = run / PRE
        manifest = pd.read_csv(pre / "01_rd_manifest.csv")
        times = pd.to_datetime(manifest.end_time, utc=True)
        rd = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        valid = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
        union = np.load(run / "07_segmentation/data/arrays/final_pixel_segmentation_union.npy",
                        mmap_mode="r")
        assert len(times) == len(rd) == len(valid) == len(union)
        indices = np.flatnonzero((times.dt.floor("min") >= pd.Timestamp(start, tz="UTC"))
                                 & (times.dt.floor("min") <= pd.Timestamp(end, tz="UTC")))
        if not len(indices):
            raise ValueError("No frames for " + case)
        dest = args.out / case
        dest.mkdir()
        maps_all, used = [], []
        for i in indices:
            image = np.asarray(rd[i], dtype=np.float64)
            v = np.asarray(valid[i], dtype=bool)
            if not v.any() or not np.isfinite(image[v]).all():
                continue
            z, smoothed, mean, std = _smooth_and_z(image, v, denoiser="gaussian")
            if z is None:
                continue
            rz, med, mad = robust_z(smoothed, v)
            n2 = reference_clahe(smoothed, v, masked=False, signed=False)
            n3 = reference_clahe(smoothed, v, masked=True, signed=True)
            maps = np.stack((z, rz, n2, n3))
            maps_all.append(maps.astype(np.float32))
            used.append(i)
            stamp = times.iloc[i].strftime("%Y-%m-%d %H:%M")
            records.append(dict(case=case, run=name, rd_index=int(i),
                                pair_index=int(manifest.iloc[i].pair_index),
                                end_time=manifest.iloc[i].end_time,
                                smoothed_mean=mean, smoothed_std=std,
                                smoothed_median=med, smoothed_mad_scale=mad,
                                std_over_mad=std / mad if mad > 0 else np.nan,
                                baseline_union_pixels=int(union[i].sum())))
            if stamp in examples:
                figure(dest / (times.iloc[i].strftime("%Y%m%d_%H%M") + ".png"),
                       image, v, maps, union[i], case + " | " + stamp + " UTC")
        if maps_all:
            np.savez_compressed(dest / "normalization_maps.npz",
                                rd_indices=np.asarray(used),
                                methods=np.asarray(["N0", "N1", "N2", "N3"]),
                                maps=np.stack(maps_all))
        print(case, "selected", len(indices), "processed", len(used), flush=True)
    pd.DataFrame(records).to_csv(args.out / "P1_frame_diagnostics.csv", index=False)
    (args.out / "P1_settings.json").write_text(json.dumps(dict(
        tile=32, clip_limit=.01, bins=256, percentile=99.5,
        n2="unmasked NumPy reference CLAHE; invalid filled with zero",
        n3="masked signed zero-anchored CLAHE",
        scope="visual diagnostics only; no alternate detection or tracking",
        cases=CASES), indent=2))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
