"""Simple Adaptive Histogram Normalization Comparison: S0 vs S1 vs S2 (ref: E3).

S0: Production global Z-score (reuses E0)
S1: Global Median/MAD (reuses E2/N1)
S2: Basic masked signed AHE using local positive/negative ECDFs (no clipping, no bins)
E3: Existing N3R6 robust masked signed CLAHE (secondary reference, reuses E3)
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd

from cme_pipeline.core.sparse_masks import load_family_masks, save_sparse_masks
from cme_pipeline.orchestration.standard_recovery_parent import identity_masks
from cme_pipeline.stages.association.identity import IdentityAssociationStage
from cme_pipeline.stages.detection.detection import _smooth_and_z
from cme_pipeline.stages.detection.p16_qc_tracking_input import run as apply_spatial_qc
from cme_pipeline.stages.detection.p16_spatial_diagnostics import run as compute_p16_metrics
from cme_pipeline.stages.filtering.birth_filter import BirthFilterStage
from cme_pipeline.stages.filtering.pre_tracking_component_size import filter_small_components
from cme_pipeline.stages.filtering.size_filter import SizeFilterStage
from cme_pipeline.stages.segmentation.segmentation import IslandFirstSegmentationStage
from cme_pipeline.stages.tracking.adapter import adapt_tracking_output
from cme_pipeline.stages.tracking.live_tracking_input import load_live_tracking_input
from cme_pipeline.stages.tracking.registry import get_tracking_stage
from scripts.experiment_p2_detection import (
    _b03_roi_counts,
    _b05_separation_metrics,
    _baseline_kwargs,
    _compute_run_cache,
    _load_geometry,
    _run_cached_detection,
)
from scripts.experiment_p2b_bounded_cdf import _fit_k_for_quantile
from scripts.experiment_p3_p4_full_pipeline import (
    CASES,
    PRE,
    RUNS,
    _ctx,
    _iou,
    _make_cfg,
)

S2_PARAMS = {"tile": 32, "min_sign_samples": 32}
COMPARE_ORDER = [
    ("S0", "global_zscore", {}, 3.0),
    ("S1", "global_median_mad", {}, 3.0),
    ("S2", "basic_signed_ahe", S2_PARAMS, 1.0),
    ("E3", "robust_masked_signed_clahe", {"tile": 32, "clip_limit": 0.01, "bins": 256, "range_mad_k": 6.0}, 1.0),
]
REP_FRAMES = [
    ("B01", "colleague_20091216_verify", 50, "2009-12-15 01:54"),
    ("B02", "colleague_20091216_verify", 104, "2009-12-16 04:54"),
    ("B03", "colleague_20091216_verify", 114, "2009-12-16 09:54"),
    ("B03", "colleague_20091216_verify", 116, "2009-12-16 10:54"),
    ("B04", "colleague_20091216_17_verify", 141, "2009-12-16 23:24"),
    ("B05", "colleague_20101212_verify", 69, "2010-12-12 06:54"),
    ("B05", "colleague_20101212_verify", 73, "2010-12-12 08:54"),
]


def _run_s2_full_pipeline(det_raw_dir: Path, runs_root: Path, run_name: str, out_dir: Path) -> dict:
    """Run QC -> pre-size gate -> tracking -> association -> filtering -> segmentation for S2-B."""
    exp_dir = out_dir / "S2" / run_name
    raw_dst = exp_dir / "02_detection" / "raw"
    raw_dst.parent.mkdir(parents=True, exist_ok=True)
    if not raw_dst.exists():
        shutil.copytree(det_raw_dir, raw_dst)
    meta = json.loads((raw_dst / "detection_metadata.json").read_text())
    arch_meta = json.loads((runs_root / run_name / "02_detection/data/raw/detection_metadata.json").read_text())
    meta.setdefault("input_dir", arch_meta["input_dir"])
    for k in ("evaluation_start_date", "evaluation_end_date"):
        if k in arch_meta:
            meta.setdefault(k, arch_meta[k])
    (raw_dst / "detection_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    req_date = str(meta["requested_date"])

    p16_dir = exp_dir / "02_detection" / "p16_spatial_diagnostics"
    compute_p16_metrics(raw_dst, p16_dir, date=req_date, visualize="off")
    qc_dir = exp_dir / "02_detection" / "qc"
    apply_spatial_qc(raw_dst, p16_dir / "p16_spatial_metrics.csv", qc_dir, date=req_date, cutoff=1.5)

    detected = load_live_tracking_input(qc_dir)
    detected = filter_small_components(detected, min_component_patches=8)
    cfg = _make_cfg(req_date, exp_dir)
    tracked = get_tracking_stage("a5b_nr2").run(detected, cfg, _ctx(cfg, "03_tracking"))

    tr_arr = exp_dir / "03_tracking" / "arrays"
    tr_tbl = exp_dir / "03_tracking" / "tables"
    tr_arr.mkdir(parents=True, exist_ok=True)
    tr_tbl.mkdir(parents=True, exist_ok=True)
    np.save(tr_arr / "track_ownership_masks.npy", tracked.track_ownership_masks)
    np.save(tr_arr / "tracking_input_activation_p04.npy", detected.patch_activation_grid4)
    np.save(tr_arr / "tracking_input_component_labels.npy", detected.raw_component_labels)
    tracked.track_states_df.to_csv(tr_tbl / "live_tracking_states.csv", index=False)
    tracked.manifest_df.to_csv(tr_tbl / "live_observation_manifest.csv", index=False)

    adapted = adapt_tracking_output(tracked, max_birth_radius_px=30.0)
    assoc = IdentityAssociationStage().run(adapted, cfg, _ctx(cfg, "04_association"))
    birth = BirthFilterStage().run(assoc, cfg, _ctx(cfg, "05_filtering"))
    size = SizeFilterStage().run(birth, cfg, _ctx(cfg, "05_filtering"))
    fi_tbl = exp_dir / "05_filtering" / "tables"
    fi_tbl.mkdir(parents=True, exist_ok=True)
    size.family_summary_df.to_csv(fi_tbl / "04_full_day_family_summary.csv", index=False)
    (exp_dir / "05_filtering" / "admitted_families.json").write_text(json.dumps({
        "family_ids": sorted(size.admitted_family_ids),
        "track_ids": sorted(size.admitted_track_ids),
    }, indent=2), encoding="utf-8")

    rec_union, fam_rec = identity_masks(assoc, size.admitted_family_ids, sparse=True)
    rec_size = replace(size, recovered_patch_masks=rec_union,
                       family_recovered_patch_masks=fam_rec,
                       total_recovered_patches=int(rec_union.sum()))
    seg = IslandFirstSegmentationStage().run(rec_size, cfg, _ctx(cfg, "07_segmentation"))
    sg_arr = exp_dir / "07_segmentation" / "arrays"
    sg_arr.mkdir(parents=True, exist_ok=True)
    np.save(sg_arr / "final_pixel_segmentation_union.npy", seg.final_pixel_segmentation_union)
    save_sparse_masks(sg_arr / "family_pixel_masks.npz", seg.family_pixel_masks)
    return {
        "run": run_name, "tracks": int(tracked.total_tracks),
        "admitted": len(size.admitted_family_ids),
        "seg_px": int(seg.final_pixel_segmentation_union.sum()),
    }


def _plot_signal_6panel(out_path: Path, rd: np.ndarray, val: np.ndarray, title: str):
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    _, sm, _, _ = _smooth_and_z(rd, val, denoiser="gaussian")
    panels = [("Original RD (±150 DN/s)", np.where(val, rd, np.nan), -150, 150),
              ("Smoothed RD (±150 DN/s)", np.where(val, sm, np.nan), -150, 150)]
    for sid, nm, np_, lim in COMPARE_ORDER:
        z, _, _, _ = _smooth_and_z(rd, val, denoiser="gaussian", normalization_method=nm, normalization_params=np_)
        panels.append((f"{sid} (±{lim:g})", z if z is not None else np.zeros_like(rd), -lim, lim))
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8.2))
    for ax, (lbl, arr, lo, hi) in zip(axes.flat, panels):
        im = ax.imshow(arr, origin="lower", cmap=cmap, vmin=lo, vmax=hi)
        ax.set_title(lbl, fontsize=10)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_5col_stage(
    out_path: Path, out_root: Path, run_name: str, idx: int,
    rd: np.ndarray, val: np.ndarray, stage: str, title: str,
):
    """5-column comparison: Original RD | S0 | S1 | S2 | E3."""
    cmap_rd = plt.get_cmap("coolwarm").copy()
    cmap_rd.set_bad("black")
    cmap_lbl = plt.get_cmap("tab20").copy()
    cmap_lbl.set_bad("black")
    fig, axes = plt.subplots(1, 5, figsize=(17.0, 3.6))
    axes[0].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap_rd, vmin=-150, vmax=150)
    axes[0].set_title("Original RD (±150)", fontsize=9.5)
    axes[0].axis("off")
    for k, (sid, nm, np_, lim) in enumerate(COMPARE_ORDER, start=1):
        edir = out_root / sid / run_name
        ax = axes[k]
        if stage == "normalized":
            z, _, _, _ = _smooth_and_z(rd, val, denoiser="gaussian", normalization_method=nm, normalization_params=np_)
            ax.imshow(z if z is not None else np.zeros_like(rd), origin="lower", cmap=cmap_rd, vmin=-lim, vmax=lim)
            ax.set_title(f"{sid} (±{lim:g})", fontsize=9.5)
        elif stage == "detection":
            st = np.load(edir / "02_detection/raw/patch_state_p04.npy", mmap_mode="r")[idx]
            ax.imshow(st == 1, origin="lower", cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{sid}: {int((st == 1).sum())} P04", fontsize=9.5)
        elif stage == "ownership":
            own = np.load(edir / "03_tracking/arrays/track_ownership_masks.npy", mmap_mode="r")[idx]
            ax.imshow(np.where(own > 0, own, np.nan), origin="lower", cmap=cmap_lbl, interpolation="nearest")
            ax.set_title(f"{sid}: {int((own > 0).sum())} owned", fontsize=9.5)
        elif stage == "union":
            u = np.load(edir / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")[idx]
            ax.imshow(u, origin="lower", cmap="gray", vmin=0, vmax=1)
            ax.set_title(f"{sid}: {int(u.sum())} px", fontsize=9.5)
        elif stage == "family":
            fams = load_family_masks(edir / "07_segmentation/arrays/family_pixel_masks.npz")
            lbl = np.zeros((256, 256), dtype=np.int32)
            n_act = 0
            for fi, fk in enumerate(sorted(fams), start=1):
                m = fams[fk][idx]
                if m.any():
                    lbl[m] = fi
                    n_act += 1
            ax.imshow(np.where(lbl > 0, lbl, np.nan), origin="lower", cmap=cmap_lbl, interpolation="nearest")
            ax.set_title(f"{sid}: {n_act} fam", fontsize=9.5)
        elif stage == "overlay":
            u = np.load(edir / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")[idx]
            ax.imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap_rd, vmin=-150, vmax=150)
            if u.any():
                ax.contour(u.astype(float), levels=[0.5], colors=["lime"], linewidths=1.0)
            ax.set_title(f"{sid} overlay ({int(u.sum())} px)", fontsize=9.5)
        ax.axis("off")
    fig.suptitle(title, fontsize=11.5)
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _make_5col_gif(out_path: Path, runs_root: Path, out_root: Path, run_name: str, indices: np.ndarray, case: str):
    pre = runs_root / run_name / PRE
    rd_all = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val_all = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
    man = pd.read_csv(pre / "01_rd_manifest.csv")
    times = pd.to_datetime(man.end_time, utc=True)
    unions = {s[0]: np.load(out_root / s[0] / run_name / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
              for s in COMPARE_ORDER}
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.6))
    i0 = int(indices[0])
    imgs = [axes[0].imshow(np.where(val_all[i0], rd_all[i0], np.nan), origin="lower", cmap=cmap, vmin=-150, vmax=150)]
    axes[0].set_title("Original RD", fontsize=9.5)
    axes[0].axis("off")
    for k, (sid, *_) in enumerate(COMPARE_ORDER, start=1):
        imgs.append(axes[k].imshow(unions[sid][i0], origin="lower", cmap="gray", vmin=0, vmax=1))
        axes[k].set_title(f"{sid} Seg", fontsize=9.5)
        axes[k].axis("off")
    supt = fig.suptitle("", fontsize=11)
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])

    def update(t):
        ii = int(indices[t])
        imgs[0].set_array(np.where(val_all[ii], rd_all[ii], np.nan))
        parts = []
        for k, (sid, *_) in enumerate(COMPARE_ORDER, start=1):
            u = unions[sid][ii]
            imgs[k].set_array(u)
            parts.append(f"{sid}={int(u.sum())}")
        supt.set_text(f"{case} | {times.iloc[ii].strftime('%Y-%m-%d %H:%M')} UTC | idx={ii} | " + " ".join(parts))
        return (*imgs, supt)

    FuncAnimation(fig, update, frames=len(indices), interval=550, blit=False).save(out_path, writer=PillowWriter(fps=2))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--p34-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    figs = out / "figures"
    figs.mkdir()

    # Step 1: Copy verified S0 (E0), S1 (E2), E3 (N3R6)
    for sid, eid in (("S0", "E0"), ("S1", "E2"), ("E3", "E3")):
        for r in RUNS:
            shutil.copytree(args.p34_dir / eid / r, out / sid / r)
            print(f"[{sid}] reused {eid}/{r}", flush=True)

    # Step 2: Run S2-A (compat check) and S2-B (warmup-calibrated T24 + floor) + full pipeline
    calib_rows = []
    s2a_summary = []
    for r in RUNS:
        run_dir = args.runs / r
        pre = run_dir / PRE
        kw = _baseline_kwargs(run_dir)
        n0_arch = pd.read_csv(run_dir / "02_detection/data/raw/frame_detection_summary.csv")
        n_warmup = int((n0_arch["status"] == "WARMUP").sum())

        _, n0_cache = _compute_run_cache(pre, "global_zscore", {}, "abs")
        n0_w = np.concatenate([sc[4][acc[4]] for i in range(n_warmup) for hd, sc, acc, _, _ in [n0_cache[i]] if hd])
        n0_med = float(np.median(n0_w))
        n0_mad = float(1.4826 * np.median(np.abs(n0_w - n0_med)))
        target_q = float(np.mean(n0_w <= n0_med + 3.0 * n0_mad))
        floor_q = float(np.mean(n0_w <= 0.5))

        man, s2_cache = _compute_run_cache(pre, "basic_signed_ahe", S2_PARAMS, "abs")
        # S2-A: existing thresholds
        d_s2a = out / "S2A_compat" / r
        _run_cached_detection(man, s2_cache, d_s2a, kwargs=kw, absolute_p04_floor=0.5,
                              norm_method="basic_signed_ahe", norm_params=S2_PARAMS)
        s2a_st = np.load(d_s2a / "patch_state_p04.npy", mmap_mode="r")
        s2a_df = pd.read_csv(d_s2a / "frame_detection_summary.csv")
        s2a_summary.append({
            "run": r,
            "valid_frames": int((s2a_df["status"] == "VALID").sum()),
            "eff_thr_med": float(s2a_df.loc[s2a_df["status"] == "VALID", "effective_threshold_p04"].median()),
            "active_p04_sum": int((s2a_st == 1).sum()),
        })

        # S2-B: causal warmup-calibrated T24 multiplier + floor
        s2_w = np.concatenate([sc[4][acc[4]] for i in range(n_warmup) for hd, sc, acc, _, _ in [s2_cache[i]] if hd])
        k_cal, thr_w = _fit_k_for_quantile(s2_w, target_q)
        fl_cal = float(np.quantile(s2_w, floor_q))
        kw_b = dict(kw)
        kw_b["t24_mad_multiplier"] = k_cal
        d_s2b = out / "S2B_raw" / r
        _run_cached_detection(man, s2_cache, d_s2b, kwargs=kw_b, absolute_p04_floor=fl_cal,
                              norm_method="basic_signed_ahe", norm_params=S2_PARAMS)
        calib_rows.append({
            "run": r, "n_warmup": n_warmup, "target_warmup_quantile": target_q,
            "floor_warmup_quantile": floor_q, "s2b_t24_mad_k": k_cal,
            "s2b_warmup_t24": thr_w, "s2b_floor": fl_cal,
            "s2_warmup_p04_med": float(np.median(s2_w)),
            "s2_warmup_p04_p95": float(np.percentile(s2_w, 95)),
        })
        info = _run_s2_full_pipeline(d_s2b, args.runs, r, out)
        print(f"[S2-B] {r}: k={k_cal:.4f} thr_w={thr_w:.4f} fl={fl_cal:.4f} -> "
              f"tracks={info['tracks']} admitted={info['admitted']} seg_px={info['seg_px']}", flush=True)

    pd.DataFrame(s2a_summary).to_csv(out / "s2a_compatibility_diagnostic.csv", index=False)
    pd.DataFrame(calib_rows).to_csv(out / "s2b_calibration_table.csv", index=False)

    # Step 3: Quantitative benchmark comparison (B01-B05)
    case_rows, b03_rows, b05_rows = [], [], []
    geom_cache = {r: _load_geometry(args.runs / r / PRE) for r in RUNS}
    for case, r, start, end in CASES:
        pre = args.runs / r / PRE
        man = pd.read_csv(pre / "01_rd_manifest.csv")
        times = pd.to_datetime(man.end_time, utc=True)
        indices = np.flatnonzero(
            (times.dt.floor("min") >= pd.Timestamp(start, tz="UTC"))
            & (times.dt.floor("min") <= pd.Timestamp(end, tz="UTC"))
        )
        s0_u = np.load(out / "S0" / r / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
        s0_win = np.stack([s0_u[int(i)] for i in indices])
        rd_all = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        val_all = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
        geom = geom_cache[r]

        for sid, *_ in COMPARE_ORDER:
            edir = out / sid / r
            raw_st = np.load(edir / "02_detection/raw/patch_state_p04.npy", mmap_mode="r")
            qc_st = np.load(edir / "02_detection/qc/patch_state_p04.npy", mmap_mode="r")
            qc_df = pd.read_csv(edir / "02_detection/qc/frame_detection_summary.csv")
            tin = np.load(edir / "03_tracking/arrays/tracking_input_activation_p04.npy", mmap_mode="r")
            u_arr = np.load(edir / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
            fams = load_family_masks(edir / "07_segmentation/arrays/family_pixel_masks.npz")
            u_win = np.stack([u_arr[int(i)] for i in indices])
            win_fams = sorted(fk.removeprefix("mask_") for fk, fm in fams.items() if any(fm[int(i)].any() for i in indices))
            case_rows.append({
                "case": case, "method": sid, "n_frames": len(indices),
                "n_spatial_qc_fail": int(sum(str(qc_df.iloc[int(i)]["status"]) == "SPATIAL_QC" for i in indices)),
                "raw_active_p04_sum": int(sum((raw_st[int(i)] == 1).sum() for i in indices)),
                "qc_surviving_p04_sum": int(sum((qc_st[int(i)] == 1).sum() for i in indices)),
                "actual_tracking_input_sum": int(sum(tin[int(i)].sum() for i in indices)),
                "active_seg_frames": int(sum(u_arr[int(i)].any() for i in indices)),
                "seg_union_px_sum": int(u_win.sum()),
                "n_active_families": len(win_fams),
                "active_families": ";".join(win_fams),
                "union_iou_vs_s0": _iou(u_win, s0_win),
            })
            if case == "B03":
                for idx_b, st_b in [(114, "09:54"), (116, "10:54"), (117, "11:24")]:
                    roi = _b03_roi_counts(raw_st[idx_b], np.asarray(rd_all[idx_b], dtype=np.float64),
                                          np.asarray(val_all[idx_b], dtype=bool),
                                          geom["patch_pa"], geom["patch_rad"], geom["patch_x"], geom["patch_y"])
                    b03_rows.append({"method": sid, "stamp": st_b, "rd_index": idx_b, **roi})
            if case == "B05":
                lbl = np.load(edir / "02_detection/raw/patch_component_labels.npy", mmap_mode="r")
                for idx_b, st_b in [(66, "05:24"), (69, "06:54"), (73, "08:54")]:
                    sep = _b05_separation_metrics(raw_st[idx_b], lbl[idx_b], geom["patch_pa"], geom["patch_rad"])
                    b05_rows.append({"method": sid, "stamp": st_b, "rd_index": idx_b, **sep})
        # Temporal GIF for ALL 5 benchmark cases (B01-B05)
        _make_5col_gif(figs / f"{case}_S0_S1_S2_E3.gif", args.runs, out, r, indices, case)

    sdf = pd.DataFrame(case_rows)
    sdf.to_csv(out / "simple_ahn_case_summary.csv", index=False)
    pd.DataFrame(b03_rows).to_csv(out / "simple_ahn_b03_roi.csv", index=False)
    pd.DataFrame(b05_rows).to_csv(out / "simple_ahn_b05_audit.csv", index=False)

    # Step 4: Representative PNGs (6-panel signal + separate 5-col stage comparisons)
    for case, r, idx, stamp in REP_FRAMES:
        pre = args.runs / r / PRE
        rd = np.asarray(np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")[idx], dtype=np.float64)
        val = np.asarray(np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")[idx], dtype=bool)
        tag = f"{case}_{stamp.replace('-', '').replace(':', '').replace(' ', '_')}"
        _plot_signal_6panel(figs / f"signal6_{tag}.png", rd, val, f"{case} | {stamp} UTC — Signal Comparison")
        if case in ("B02", "B03", "B04", "B05"):
            for stage in ("normalized", "detection", "ownership", "union", "family", "overlay"):
                _plot_5col_stage(
                    figs / f"{stage}_{tag}.png", out, r, idx, rd, val, stage,
                    f"{case} | {stamp} UTC — {stage.capitalize()} (Original RD | S0 | S1 | S2 | E3)",
                )

    print("=== S2-A COMPATIBILITY ===")
    print(pd.DataFrame(s2a_summary).to_string(index=False))
    print("\n=== SIMPLE AHN CASE SUMMARY ===")
    print(sdf.to_string(index=False))
    print("Saved Simple AHN comparison to", out)


if __name__ == "__main__":
    main()
