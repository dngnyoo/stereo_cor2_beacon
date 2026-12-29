#!/usr/bin/env python3
"""L7-H: Reconstruct sparse family masks & render blinded RD-only, segmentation, GIF, and kinematic reviews.

Strictly uses archived E12 sparse family masks (no full annual union arrays)
and selectively extracted RD NPZ files. Preserves north-up orientation and
consistent per-case RD intensity scaling (clearly distinguished from algorithmic normalization).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd

# Reuse archived sparse mask decoder directly
ARCHIVE_ROOT = Path("/home/aababc/stereo_cor2_archive/server_backup/stereo_cor2_e12")
sys.path.insert(0, str(ARCHIVE_ROOT))
from cme_pipeline.core.sparse_masks import load_family_masks  # noqa: E402

E12_RUNS = ARCHIVE_ROOT / "runs"
OUT_ROOT = Path("results/l7_case_visualization_001")
CENTER_XY = (126.618, 127.503)
SOLAR_RADIUS_KM = 695700.0
DEFAULT_RSUN_PX = 8.48

FAMILY_COLORS = [
    "#ef4444", "#0ea5e9", "#22c55e", "#f59e0b", "#a855f7",
    "#ec4899", "#14b8a6", "#f97316", "#eab308", "#06b6d4",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_checksums(data_dir: Path) -> tuple[bool, list[dict]]:
    chk = data_dir / "extraction_checksums.sha256"
    if not chk.is_file():
        return False, []
    rows = []
    all_ok = True
    for line in chk.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, fname = line.split(None, 1)
        fp = data_dir / fname
        actual = sha256_file(fp) if fp.is_file() else "MISSING"
        ok = actual == expected
        all_ok &= ok
        rows.append({"file": fname, "expected": expected, "actual": actual, "ok": ok})
    return all_ok, rows


def build_radius_grid(shape: tuple[int, int] = (256, 256), rsun_px: float = DEFAULT_RSUN_PX) -> np.ndarray:
    yy, xx = np.indices(shape, dtype=float)
    return np.hypot(xx - CENTER_XY[0], yy - CENTER_XY[1]) / rsun_px


def pick_contact_indices(n: int, max_panels: int = 12) -> list[int]:
    if n <= max_panels:
        return list(range(n))
    return sorted(set(int(round(x)) for x in np.linspace(0, n - 1, max_panels)))


def make_contact_sheet_rd(
    rd_frames: np.ndarray,
    valid_masks: np.ndarray,
    timestamps: list[str],
    vmin: float,
    vmax: float,
    case_id: str,
    out_path: Path,
) -> None:
    sel = pick_contact_indices(len(rd_frames), max_panels=12)
    cols = 4
    rows = int(np.ceil(len(sel) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 3.1))
    axes = np.atleast_1d(axes).ravel()
    for ax, i in zip(axes, sel):
        img = np.where(valid_masks[i], rd_frames[i], np.nan)
        ax.imshow(img, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
        ax.plot(CENTER_XY[0], CENTER_XY[1], "r+", ms=5, mew=0.8)
        ts_short = timestamps[i][5:16].replace("T", " ")
        ax.set_title(ts_short, fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[len(sel):]:
        ax.axis("off")
    fig.suptitle(f"RD-Only Blinded Review (north-up) | Scale: [{vmin:.4f}, {vmax:.4f}] DN/s", fontsize=10, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def make_contact_sheet_seg(
    rd_frames: np.ndarray,
    valid_masks: np.ndarray,
    timestamps: list[str],
    fam_masks_sub: dict[str, np.ndarray],
    vmin: float,
    vmax: float,
    case_id: str,
    out_path: Path,
) -> None:
    sel = pick_contact_indices(len(rd_frames), max_panels=12)
    cols = 4
    rows = int(np.ceil(len(sel) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 3.1))
    axes = np.atleast_1d(axes).ravel()
    fids = sorted(fam_masks_sub.keys())
    cmap_map = {fid: FAMILY_COLORS[k % len(FAMILY_COLORS)] for k, fid in enumerate(fids)}

    for ax, i in zip(axes, sel):
        img = np.where(valid_masks[i], rd_frames[i], np.nan)
        ax.imshow(img, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
        active_labels = []
        for fid in fids:
            m = fam_masks_sub[fid][i]
            if m.any():
                c = cmap_map[fid]
                ax.contour(m.astype(float), levels=[0.5], colors=[c], linewidths=0.9)
                active_labels.append(fid.replace("mask_", ""))
        ax.plot(CENTER_XY[0], CENTER_XY[1], "r+", ms=4, mew=0.7)
        ts_short = timestamps[i][5:16].replace("T", " ")
        lbl = f"{ts_short}\n" + (",".join(active_labels[:3]) + ("..." if len(active_labels) > 3 else "") if active_labels else "no mask")
        ax.set_title(lbl, fontsize=7.5)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[len(sel):]:
        ax.axis("off")
    fig.suptitle(f"{case_id} — Segmentation Overlay | Active families: {len(fids)} | Scale: [{vmin:.4f}, {vmax:.4f}] DN/s", fontsize=10, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def make_gif(
    rd_frames: np.ndarray,
    valid_masks: np.ndarray,
    timestamps: list[str],
    fam_masks_sub: dict[str, np.ndarray],
    vmin: float,
    vmax: float,
    case_id: str,
    out_path: Path,
) -> bool:
    try:
        from PIL import Image
    except ImportError:
        return False
    fids = sorted(fam_masks_sub.keys())
    cmap_map = {fid: FAMILY_COLORS[k % len(FAMILY_COLORS)] for k, fid in enumerate(fids)}
    pil_frames = []
    # Cap GIF frames at 24 for compact size
    idxs = pick_contact_indices(len(rd_frames), max_panels=24)
    for i in idxs:
        fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.2), dpi=100)
        img = np.where(valid_masks[i], rd_frames[i], np.nan)
        axes[0].imshow(img, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
        axes[0].set_title("RD-only", fontsize=8.5)
        axes[1].imshow(img, origin="lower", cmap="gray", vmin=vmin, vmax=vmax)
        for fid in fids:
            m = fam_masks_sub[fid][i]
            if m.any():
                axes[1].contour(m.astype(float), levels=[0.5], colors=[cmap_map[fid]], linewidths=0.9)
        axes[1].set_title("Segmentation overlay", fontsize=8.5)
        for ax in axes:
            ax.plot(CENTER_XY[0], CENTER_XY[1], "r+", ms=4, mew=0.7)
            ax.set_xticks([]); ax.set_yticks([])
        fig.suptitle(f"{case_id} | {timestamps[i][:19]} UTC", fontsize=8.8)
        fig.tight_layout()
        fig.canvas.draw()
        rgba = np.asarray(fig.canvas.buffer_rgba())
        pil_frames.append(Image.fromarray(rgba).convert("RGB"))
        plt.close(fig)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pil_frames[0].save(
        out_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=350,
        loop=0,
    )
    return True


def make_kinematics_plot(
    case_id: str,
    timestamps: list[str],
    fam_masks_sub: dict[str, np.ndarray],
    rsun_grid: np.ndarray,
    frame_meas_df: pd.DataFrame,
    out_path: Path,
) -> None:
    dts = pd.to_datetime(timestamps, utc=True, format="ISO8601")
    hrs = np.array([(t - dts[0]).total_seconds() / 3600.0 for t in dts])
    fids = sorted(fam_masks_sub.keys())
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))

    if not fids:
        for ax in axes:
            ax.text(0.5, 0.5, "No active E12 family masks\nin this window", ha="center", va="center", transform=ax.transAxes, fontsize=9)
            ax.grid(alpha=0.25)
    else:
        for k, fid in enumerate(fids[:6]):
            c = FAMILY_COLORS[k % len(FAMILY_COLORS)]
            lbl = fid.replace("mask_", "")
            m3 = fam_masks_sub[fid]
            areas = m3.sum(axis=(1, 2))
            p95 = [float(np.percentile(rsun_grid[m3[i]], 95)) if areas[i] > 0 else np.nan for i in range(len(m3))]
            p90 = [float(np.percentile(rsun_grid[m3[i]], 90)) if areas[i] > 0 else np.nan for i in range(len(m3))]
            rmax = [float(np.max(rsun_grid[m3[i]])) if areas[i] > 0 else np.nan for i in range(len(m3))]
            axes[0].plot(hrs, rmax, "o-", color=c, ms=3.5, lw=1.2, label=f"{lbl} max")
            axes[0].plot(hrs, p95, "--", color=c, lw=0.9, alpha=0.8, label=f"{lbl} p95")
            axes[0].plot(hrs, p90, ":", color=c, lw=0.8, alpha=0.7)
            axes[2].plot(hrs, areas, "o-", color=c, ms=3.5, lw=1.2, label=lbl)

            if frame_meas_df is not None and not frame_meas_df.empty:
                fm = frame_meas_df[frame_meas_df["family_id"] == lbl].copy()
                if not fm.empty:
                    fmt = pd.to_datetime(fm["timestamp"], utc=True, format="ISO8601")
                    fmh = [(t - dts[0]).total_seconds() / 3600.0 for t in fmt]
                    axes[1].plot(fmh, fm["angular_width_deg"], "o-", color=c, ms=3.5, lw=1.2, label=lbl)

    axes[0].set_title("Front Height (solid=max, dash=p95, dot=p90)")
    axes[0].set_xlabel("Elapsed Hours"); axes[0].set_ylabel("Radius (R☉)")
    axes[1].set_title("Angular Width vs Time (Archived Catalog)")
    axes[1].set_xlabel("Elapsed Hours"); axes[1].set_ylabel("Width (deg)")
    axes[2].set_title("Segmented Mask Area vs Time")
    axes[2].set_xlabel("Elapsed Hours"); axes[2].set_ylabel("Pixels")
    for ax in axes:
        ax.grid(alpha=0.25)
        if fids:
            ax.legend(fontsize=6.8)
    fig.suptitle(f"{case_id} — Kinematic Review (exploratory p90/p95 do NOT replace archived max-radius)", fontsize=9.8, fontweight="bold")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=OUT_ROOT / "case_data" / "pilot")
    p.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    p.add_argument("--mode", choices=["pilot", "full"], default="pilot")
    args = p.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # 1. Verify SHA256 checksums of retrieved NPZ files
    chk_ok, chk_rows = verify_checksums(args.data_dir)
    if not chk_ok:
        raise RuntimeError(f"Checksum verification FAILED in {args.data_dir}: {chk_rows}")
    # Copy checksum file to output root
    (out / "extraction_checksums.sha256").write_text(
        (args.data_dir / "extraction_checksums.sha256").read_text(encoding="utf-8"),
        encoding="utf-8",
    )

    # 2. Load extracted RD NPZ archives keyed by year
    rd_store = {}
    for npz_p in sorted(args.data_dir.glob("e12_*_selected_rd.npz")):
        with np.load(npz_p, allow_pickle=False) as d:
            y = int(d["year"].item())
            ai = d["array_indices"].astype(int)
            rd_store[y] = {
                "array_indices": ai,
                "idx_to_pos": {int(v): k for k, v in enumerate(ai)},
                "pair_indices": d["pair_indices"].astype(int),
                "end_times": [str(x) for x in d["end_times"]],
                "rd_frames": d["rd_frames"],
                "valid_masks": d["valid_masks"],
                "orig_rd_shape": tuple(int(x) for x in d["orig_rd_shape"]),
            }

    # 3. Load frame extraction audit & select target cases
    fa = pd.read_csv(out / "frame_extraction_audit.csv")
    if args.mode == "pilot":
        fa = fa[fa["is_pilot"]].copy()
    else:
        fa = fa[fa["in_primary_queue"]].copy()

    # Load sparse family masks ONCE per year present
    fam_cache = {}
    fmeas_cache = {}
    for y in sorted(rd_store.keys()):
        mp = E12_RUNS / f"e12_{y}_identity_002/stage_runs/07_segmentation/07_segmentation/data/arrays/family_pixel_masks.npz"
        fam_cache[y] = load_family_masks(mp) if mp.is_file() else {}
        fp = E12_RUNS / f"e12_{y}_identity_002/stage_runs/08_catalog/08_catalog/data/tables/cme_frame_measurements.csv"
        fmeas_cache[y] = pd.read_csv(fp) if fp.is_file() else pd.DataFrame()

    rsun_grid = build_radius_grid((256, 256), DEFAULT_RSUN_PX)
    align_rows = []
    vis_rows = []

    for cid, g in fa.groupby("case_id", sort=True):
        g = g.sort_values(["year", "array_index"])
        # Gather RD frames, valid masks, timestamps, and overlapping family masks
        rd_list, mk_list, ts_list = [], [], []
        fam_sub: dict[str, list[np.ndarray]] = {}
        active_fids_in_case = set()
        ys = sorted(g["year"].unique())
        # First pass: collect frames and find which families are active in these indices
        rows_info = []
        for _, fr in g.iterrows():
            y = int(fr["year"])
            ai = int(fr["array_index"])
            if y not in rd_store or ai not in rd_store[y]["idx_to_pos"]:
                continue
            pos = rd_store[y]["idx_to_pos"][ai]
            rd_list.append(rd_store[y]["rd_frames"][pos])
            mk_list.append(rd_store[y]["valid_masks"][pos])
            ts_list.append(rd_store[y]["end_times"][pos])
            rows_info.append((y, ai))
            for key, smask in fam_cache[y].items():
                if ai in smask.frames:
                    active_fids_in_case.add((y, key))

        if not rd_list:
            continue

        rd_arr = np.stack(rd_list)
        mk_arr = np.stack(mk_list)
        # Consistent per-case symmetric intensity scale (p99.5 of |RD| over valid pixels)
        vals = np.abs(rd_arr[mk_arr])
        vals = vals[np.isfinite(vals)]
        scale = float(np.percentile(vals, 99.5)) if len(vals) else 1.0
        scale = max(scale, 1e-4)
        vmin, vmax = -scale, scale

        # Reconstruct ONLY active family masks for this case's selected frames
        fam_masks_sub = {}
        for y, key in sorted(active_fids_in_case):
            smask = fam_cache[y][key]
            arr = np.zeros((len(rows_info), 256, 256), dtype=bool)
            n_active_in_case = 0
            for k, (ry, rai) in enumerate(rows_info):
                if ry == y and rai in smask.frames:
                    arr[k] = smask[rai]
                    n_active_in_case += 1
            fam_masks_sub[f"{y}:{key}" if len(ys) > 1 else key] = arr
            align_rows.append({
                "case_id": cid,
                "year": y,
                "family_key": key,
                "orig_mask_shape": str(smask.shape),
                "rd_orig_shape": str(rd_store[y]["orig_rd_shape"]),
                "shapes_match": smask.shape[0] == rd_store[y]["orig_rd_shape"][0] and smask.shape[1:] == (256, 256),
                "n_active_frames_in_case": n_active_in_case,
                "total_mask_pixels_in_case": int(arr.sum()),
            })

        cdir = out / "cases" / cid.replace(":", "_")
        rd_png = cdir / "rd_only" / "contact_sheet_rd_only.png"
        seg_png = cdir / "segmentation" / "contact_sheet_segmentation.png"
        gif_p = cdir / "animation" / "evolution.gif"
        kin_png = cdir / "kinematics" / "kinematics_review.png"

        make_contact_sheet_rd(rd_arr, mk_arr, ts_list, vmin, vmax, cid, rd_png)
        make_contact_sheet_seg(rd_arr, mk_arr, ts_list, fam_masks_sub, vmin, vmax, cid, seg_png)
        gif_ok = make_gif(rd_arr, mk_arr, ts_list, fam_masks_sub, vmin, vmax, cid, gif_p)

        fm_all = pd.concat([fmeas_cache[y] for y in ys if not fmeas_cache[y].empty], ignore_index=True) if ys else pd.DataFrame()
        make_kinematics_plot(cid, ts_list, fam_masks_sub, rsun_grid, fm_all, kin_png)

        vis_rows.append({
            "case_id": cid,
            "years": ";".join(str(y) for y in ys),
            "n_frames_rendered": len(rd_arr),
            "n_active_families": len(fam_masks_sub),
            "rd_display_vmin_dns": round(vmin, 6),
            "rd_display_vmax_dns": round(vmax, 6),
            "rd_only_png": str(rd_png),
            "segmentation_png": str(seg_png),
            "evolution_gif": str(gif_p) if gif_ok else "",
            "kinematics_png": str(kin_png),
        })
        print(f"[RENDERED] {cid}: {len(rd_arr)} frames, {len(fam_masks_sub)} families, scale=±{scale:.5f} DN/s")

    pd.DataFrame(align_rows).to_csv(out / "family_mask_alignment_audit.csv", index=False)
    pd.DataFrame(vis_rows).to_csv(out / "case_visualization_inventory.csv", index=False)

    summary = {
        "mode": args.mode,
        "checksums_all_ok": chk_ok,
        "n_checksum_files_verified": len(chk_rows),
        "n_cases_rendered": len(vis_rows),
        "n_family_alignments_audited": len(align_rows),
        "n_alignment_shape_mismatches": int(sum(1 for r in align_rows if not r["shapes_match"])),
        "elapsed_sec": round(time.time() - t0, 2),
        "human_visual_review_completed": False,
    }
    (out / "extraction_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
