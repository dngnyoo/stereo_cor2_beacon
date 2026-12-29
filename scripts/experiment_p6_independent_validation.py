"""Phase P6 — Independent Validation of V0 (N0), V1 (N1/S1), and V2 (N3R6/E3).

Evaluates two independent local sequences NOT used during B01-B05 development:
  - B06: 2024-05-10 (independent active 2024 period, may20240510_c3_test)
  - B07: 2010-12-21 (independent low-activity control, cor2_20101221)

Applies strictly causal warmup-only T24 calibration for V2 (no 2009-2010 threshold
transfer and no tuning on evaluation outcomes). P16 Spatial QC remains ON (cutoff=1.5).
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path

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
from scripts.experiment_p2_detection import _compute_run_cache, _run_cached_detection
from scripts.experiment_p2b_bounded_cdf import _fit_k_for_quantile
from scripts.experiment_p3_p4_full_pipeline import _ctx, _iou, _make_cfg

HOME = Path.home()
BENCHMARKS = [
    {
        "case": "B06",
        "role": "independent_active_2024",
        "eval_date": "20240510",
        "pre_dir": HOME / "stereo_cor2_clean/runs/may20240510_c3_test/preprocessed",
        "source_name": "may20240510_c3_test",
        "catalog_dir": HOME / "stereo_cor2_catalog/runs/batch_validation_001/references/20240510",
        "rationale": "Independent 2024 solar-maximum active period with calm and extreme-outlier frames (raw SD/MAD med=1.70, max=19.20) and cached CACTus/SEEDS catalogs.",
    },
    {
        "case": "B07",
        "role": "independent_low_activity_control",
        "eval_date": "20101221",
        "pre_dir": HOME / "stereo_cor2_demo_light/runs/cor2_20101221/01_preprocessing/data/acquisition/preprocessed",
        "source_name": "cor2_20101221",
        "catalog_dir": None,
        "rationale": "Lowest raw-RD-activity independent local sequence (std med=40.3 DN/s, P99.5 med=111.5 DN/s, 0 gaps on eval day). Treated as a low-activity control, NOT CME-free ground truth.",
    },
]

METHODS = [
    ("V0", "global_zscore", {}, 3.0),
    ("V1", "global_median_mad", {}, 3.0),
    ("V2", "robust_masked_signed_clahe", {"tile": 32, "clip_limit": 0.01, "bins": 256, "range_mad_k": 6.0}, 1.0),
]


def _write_manifest(out: Path):
    rows = []
    for b in BENCHMARKS:
        pre = b["pre_dir"]
        man = pd.read_csv(pre / "01_rd_manifest.csv")
        ts = pd.to_datetime(man.end_time, utc=True, format="ISO8601")
        gaps = ts.diff().dt.total_seconds().dropna() / 60.0
        eval_mask = man["date_str"].astype(str) == b["eval_date"]
        first_ts = ts.iloc[0]
        n_warmup = int(((ts - first_ts).dt.total_seconds() < 24 * 3600).sum())
        rows.append({
            "case": b["case"],
            "role": b["role"],
            "eval_date": b["eval_date"],
            "source_name": b["source_name"],
            "pre_dir": str(pre),
            "seq_start_utc": str(ts.iloc[0]),
            "seq_end_utc": str(ts.iloc[-1]),
            "total_pairs": int(len(man)),
            "n_warmup_pairs": n_warmup,
            "n_eval_pairs": int(eval_mask.sum()),
            "median_gap_min": float(gaps.median()),
            "max_gap_min": float(gaps.max()),
            "gaps_gt_60min": int((gaps > 60).sum()),
            "external_catalog_cached": bool(b["catalog_dir"] is not None and b["catalog_dir"].is_dir()),
            "rationale": b["rationale"],
        })
    (out / "benchmark_manifest.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    pd.DataFrame(rows).to_csv(out / "benchmark_manifest.csv", index=False)
    return rows


def _run_full_pipeline_from_det(
    vid: str, det_raw: Path, pre_dir: Path, eval_date: str, case: str, out: Path,
) -> dict:
    exp_dir = out / vid / case
    meta = json.loads((det_raw / "detection_metadata.json").read_text())
    meta["input_dir"] = str(pre_dir)
    meta["requested_date"] = eval_date
    (det_raw / "detection_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    p16_dir = exp_dir / "02_detection" / "p16_spatial_diagnostics"
    compute_p16_metrics(det_raw, p16_dir, date=eval_date, visualize="off")
    qc_dir = exp_dir / "02_detection" / "qc"
    apply_spatial_qc(det_raw, p16_dir / "p16_spatial_metrics.csv", qc_dir, date=eval_date, cutoff=1.5)

    detected = load_live_tracking_input(qc_dir)
    detected = filter_small_components(detected, min_component_patches=8)
    cfg = _make_cfg(eval_date, exp_dir)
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
    rejected = sorted(set(assoc.family_members.keys()) - set(size.admitted_family_ids))
    (exp_dir / "05_filtering" / "admitted_families.json").write_text(json.dumps({
        "family_ids": sorted(size.admitted_family_ids),
        "track_ids": sorted(size.admitted_track_ids),
        "rejected_family_ids": rejected,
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
        "tracks": int(tracked.total_tracks),
        "admitted": len(size.admitted_family_ids),
        "rejected": len(rejected),
        "seg_px": int(seg.final_pixel_segmentation_union.sum()),
    }


def _plot_4col_overlay(out_path: Path, pre: Path, out: Path, case: str, idx: int, stamp: str):
    rd = np.asarray(np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")[idx], dtype=np.float64)
    val = np.asarray(np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")[idx], dtype=bool)
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6))
    axes[0, 0].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap, vmin=-150, vmax=150)
    axes[0, 0].set_title("Original RD (±150 DN/s)", fontsize=10)
    axes[1, 0].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap, vmin=-150, vmax=150)
    axes[1, 0].set_title("Original RD (overlay ref)", fontsize=10)
    for k, (vid, nm, np_, lim) in enumerate(METHODS, start=1):
        z, _, _, _ = _smooth_and_z(rd, val, denoiser="gaussian", normalization_method=nm, normalization_params=np_)
        u = np.load(out / vid / case / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")[idx]
        axes[0, k].imshow(z if z is not None else np.zeros_like(rd), origin="lower", cmap=cmap, vmin=-lim, vmax=lim)
        axes[0, k].set_title(f"{vid} ({nm[:10]} ±{lim:g})", fontsize=9.5)
        axes[1, k].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap, vmin=-150, vmax=150)
        if u.any():
            axes[1, k].contour(u.astype(float), levels=[0.5], colors=["lime"], linewidths=1.0)
        axes[1, k].set_title(f"{vid} seg overlay ({int(u.sum())} px)", fontsize=9.5)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{case} | {stamp} UTC — Independent Validation (Original RD | V0 | V1 | V2)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _make_4col_gif(out_path: Path, pre: Path, out: Path, case: str, indices: np.ndarray):
    rd_all = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val_all = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
    man = pd.read_csv(pre / "01_rd_manifest.csv")
    times = pd.to_datetime(man.end_time, utc=True, format="ISO8601")
    unions = {v[0]: np.load(out / v[0] / case / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
              for v in METHODS}
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    fig, axes = plt.subplots(1, 4, figsize=(15.0, 3.8))
    i0 = int(indices[0])
    imgs = [axes[0].imshow(np.where(val_all[i0], rd_all[i0], np.nan), origin="lower", cmap=cmap, vmin=-150, vmax=150)]
    axes[0].set_title("Original RD", fontsize=10)
    axes[0].axis("off")
    for k, (vid, *_) in enumerate(METHODS, start=1):
        imgs.append(axes[k].imshow(unions[vid][i0], origin="lower", cmap="gray", vmin=0, vmax=1))
        axes[k].set_title(f"{vid} Seg", fontsize=10)
        axes[k].axis("off")
    supt = fig.suptitle("", fontsize=11)
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])

    def update(t):
        ii = int(indices[t])
        imgs[0].set_array(np.where(val_all[ii], rd_all[ii], np.nan))
        parts = [f"{v[0]}={int(unions[v[0]][ii].sum())}" for v in METHODS]
        for k, (vid, *_) in enumerate(METHODS, start=1):
            imgs[k].set_array(unions[vid][ii])
        supt.set_text(f"{case} | {times.iloc[ii].strftime('%Y-%m-%d %H:%M')} UTC | idx={ii} | " + " ".join(parts))
        return (*imgs, supt)

    FuncAnimation(fig, update, frames=len(indices), interval=400, blit=False).save(out_path, writer=PillowWriter(fps=2))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    figs = out / "figures"
    figs.mkdir()

    manifest_rows = _write_manifest(out)
    print("=== P6-A BENCHMARK MANIFEST ===")
    print(pd.DataFrame(manifest_rows)[["case", "eval_date", "total_pairs", "n_warmup_pairs", "n_eval_pairs", "max_gap_min"]].to_string(index=False))

    calib_rows, case_rows, nwtv_rows = [], [], []
    for b in BENCHMARKS:
        case, pre, eval_date = b["case"], b["pre_dir"], b["eval_date"]
        man = pd.read_csv(pre / "01_rd_manifest.csv")
        ts = pd.to_datetime(man.end_time, utc=True, format="ISO8601")
        n_warmup = int(((ts - ts.iloc[0]).dt.total_seconds() < 24 * 3600).sum())
        eval_idx = np.flatnonzero(man["date_str"].astype(str) == eval_date)
        kw = dict(
            denoiser="gaussian", requested_date=eval_date,
            qc_max_active_fraction=0.70, t24_mad_multiplier=3.0,
            floor_mode="outer_p95", outer_floor_inner_px=88.0,
            outer_floor_outer_px=116.0, score_mode="abs",
        )

        n0_q = target_q = None
        for vid, nm, np_, _ in METHODS:
            man_c, cache = _compute_run_cache(pre, nm, np_, "abs")
            w_sc = np.concatenate([sc[4][acc[4]] for i in range(n_warmup) for hd, sc, acc, _, _ in [cache[i]] if hd])
            if vid == "V0":
                n0_med = float(np.median(w_sc))
                n0_mad = float(1.4826 * np.median(np.abs(w_sc - n0_med)))
                target_q = float(np.mean(w_sc <= n0_med + 3.0 * n0_mad))
                n0_q = float(np.mean(w_sc <= 0.5))
                k_use, fl_use = 3.0, 0.5
            elif vid == "V1":
                k_use = 3.0
                fl_use = float(np.quantile(w_sc, n0_q))
            else:
                k_use, _ = _fit_k_for_quantile(w_sc, target_q)
                fl_use = float(np.quantile(w_sc, n0_q))
            kw_m = dict(kw)
            kw_m["t24_mad_multiplier"] = k_use
            raw_dir = out / vid / case / "02_detection" / "raw"
            _run_cached_detection(man_c, cache, raw_dir, kwargs=kw_m, absolute_p04_floor=fl_use,
                                  norm_method=nm, norm_params=np_)
            info = _run_full_pipeline_from_det(vid, raw_dir, pre, eval_date, case, out)
            calib_rows.append({
                "case": case, "vid": vid, "norm_method": nm, "n_warmup": n_warmup,
                "t24_mad_k": k_use, "calibrated_floor": fl_use,
                "warmup_p04_med": float(np.median(w_sc)),
                "warmup_p04_p95": float(np.percentile(w_sc, 95)),
            })
            print(f"[{case}/{vid}] k={k_use:.4f} fl={fl_use:.4f} -> tracks={info['tracks']} "
                  f"adm={info['admitted']} seg_px={info['seg_px']}", flush=True)

        # Case summary on evaluation day
        v0_u = np.load(out / "V0" / case / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
        v0_win = np.stack([v0_u[int(i)] for i in eval_idx])
        for vid, nm, _, _ in METHODS:
            edir = out / vid / case
            raw_st = np.load(edir / "02_detection/raw/patch_state_p04.npy", mmap_mode="r")
            qc_st = np.load(edir / "02_detection/qc/patch_state_p04.npy", mmap_mode="r")
            qc_df = pd.read_csv(edir / "02_detection/qc/frame_detection_summary.csv")
            p16_df = pd.read_csv(edir / "02_detection/p16_spatial_diagnostics/p16_spatial_metrics.csv").set_index("pair_index")
            tin = np.load(edir / "03_tracking/arrays/tracking_input_activation_p04.npy", mmap_mode="r")
            u_arr = np.load(edir / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
            fams = load_family_masks(edir / "07_segmentation/arrays/family_pixel_masks.npz")
            u_win = np.stack([u_arr[int(i)] for i in eval_idx])
            win_fams = sorted(fk for fk, fm in fams.items() if any(fm[int(i)].any() for i in eval_idx))
            nwtvs = []
            for i in eval_idx:
                pi = int(man.iloc[int(i)].pair_index)
                if pi in p16_df.index:
                    v = float(p16_df.loc[pi]["p16_normalized_weighted_tile_variance"])
                    nwtvs.append(v)
                    nwtv_rows.append({"case": case, "vid": vid, "rd_index": int(i), "p16_nwtv": v})
            case_rows.append({
                "case": case, "eval_date": eval_date, "vid": vid, "norm_method": nm,
                "n_eval_frames": len(eval_idx),
                "p16_qc_rejected": int(sum(str(qc_df.iloc[int(i)]["status"]) == "SPATIAL_QC" for i in eval_idx)),
                "global_act_rejected": int(sum(str(qc_df.iloc[int(i)]["status"]) == "GLOBAL_ACTIVATION" for i in eval_idx)),
                "raw_active_p04_sum": int(sum((raw_st[int(i)] == 1).sum() for i in eval_idx)),
                "qc_surviving_p04_sum": int(sum((qc_st[int(i)] == 1).sum() for i in eval_idx)),
                "actual_tracking_input_sum": int(sum(tin[int(i)].sum() for i in eval_idx)),
                "active_seg_frames": int(sum(u_arr[int(i)].any() for i in eval_idx)),
                "seg_union_px_sum": int(u_win.sum()),
                "n_active_families": len(win_fams),
                "active_families": ";".join(win_fams),
                "p16_nwtv_med": float(np.nanmedian(nwtvs)) if nwtvs else np.nan,
                "union_iou_vs_v0": _iou(u_win, v0_win),
            })

        # Representative frame figures (peak V0 seg frame + midpoint) and GIF
        sums_v0 = [int(v0_u[int(i)].sum()) for i in eval_idx]
        peak_i = int(eval_idx[int(np.argmax(sums_v0))])
        mid_i = int(eval_idx[len(eval_idx) // 2])
        for tag, ii in (("peak", peak_i), ("mid", mid_i)):
            _plot_4col_overlay(figs / f"{case}_{tag}_V0_V1_V2.png", pre, out, case, ii,
                               ts.iloc[ii].strftime("%Y-%m-%d %H:%M"))
        _make_4col_gif(figs / f"{case}_V0_V1_V2.gif", pre, out, case, eval_idx)

    pd.DataFrame(calib_rows).to_csv(out / "p6_warmup_calibration.csv", index=False)
    cdf = pd.DataFrame(case_rows)
    cdf.to_csv(out / "p6_case_summary.csv", index=False)
    ndf = pd.DataFrame(nwtv_rows)
    ndf.to_csv(out / "p6_p16_nwtv.csv", index=False)

    # NWTV time series figure
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.6))
    for ax, case in zip(axes, ("B06", "B07")):
        cd = ndf[ndf["case"] == case]
        for vid in ("V0", "V1", "V2"):
            g = cd[cd["vid"] == vid].sort_values("rd_index")
            ax.plot(g["rd_index"], g["p16_nwtv"], marker="o", ms=3, lw=1.3, label=vid)
        ax.axhline(1.5, color="k", ls="--", lw=1.1, label="QC cutoff = 1.5")
        ax.set(title=f"{case}: P16 NWTV", xlabel="RD frame index", ylabel="NWTV")
        ax.set_ylim(0, min(18, max(5.0, float(cd["p16_nwtv"].quantile(0.95)) * 1.25)))
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle("Phase P6 Independent Validation: P16 Normalized Weighted Tile Variance", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(figs / "p16_nwtv_timeseries_B06_B07.png", dpi=145)
    plt.close(fig)

    print("\n=== P6 CASE SUMMARY ===")
    print(cdf.to_string(index=False))

    # External catalog count snapshot for B06 (2024-05-10)
    cat_dir = BENCHMARKS[0]["catalog_dir"]
    cat_info = {}
    if cat_dir and cat_dir.is_dir():
        c_f = cat_dir / "cactus/cactus_events_csv.csv"
        s_f = cat_dir / "seeds/seeds_frames_csv.csv"
        if c_f.is_file():
            cdf_cat = pd.read_csv(c_f)
            cat_info["cactus_events_total"] = int(len(cdf_cat))
            cat_info["cactus_columns"] = list(cdf_cat.columns)
        if s_f.is_file():
            sdf_cat = pd.read_csv(s_f)
            cat_info["seeds_frame_rows"] = int(len(sdf_cat))
    (out / "b06_external_catalog_snapshot.json").write_text(json.dumps(cat_info, indent=2), encoding="utf-8")
    print("Saved P6 independent validation to", out)


if __name__ == "__main__":
    main()
