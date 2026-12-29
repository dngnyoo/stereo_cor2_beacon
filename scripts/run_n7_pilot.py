#!/usr/bin/env python3
"""Phase N7 — Stratified 9-Case x 3-Variant Adaptive Normalization Pilot.

Runs:
- N0: global_zscore (production default, k=3.0)
- N1: global_median_mad (k=3.0)
- N3R6: robust_masked_signed_clahe (tile=32, clip_limit=0.01, bins=256, range_mad_k=6.0)
        with strictly causal warmup-only T24 calibration (no eval-frame tuning!).

Reuses identical upstream observations (48h causal warmup + eval window + 2h post)
and exact production stages for Detection, P16 QC, Tracking (a5b_nr2), Association,
Birth/Size Gates, Identity Recovery, and Island-First Segmentation.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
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

OUT_DIR = Path("results/n7_meeting_benchmark_pilot_001")
E12_RUNS = Path("/home/aababc/stereo_cor2_archive/server_backup/stereo_cor2_e12/runs")
SOLAR_RADIUS_KM = 695700.0
DEFAULT_RSUN_PX = 8.48
CENTER_XY = (126.618, 127.503)

VARIANTS = [
    ("N0", "global_zscore", {}, "unbounded_z", 3.0),
    ("N1", "global_median_mad", {}, "unbounded_z", 3.0),
    ("N3R6", "robust_masked_signed_clahe", {"tile": 32, "clip_limit": 0.01, "bins": 256, "range_mad_k": 6.0}, "bounded_signed_cdf", 1.0),
]


def materialize_case_inputs(data_dir: Path, man_df: pd.DataFrame, out_dir: Path) -> dict[str, Path]:
    """Slice extracted annual NPZs into per-case preprocessed directories expected by production stages."""
    store = {}
    for npz_p in sorted(data_dir.glob("e12_*_selected_rd.npz")):
        with np.load(npz_p, allow_pickle=False) as d:
            y = int(d["year"].item())
            ai = d["array_indices"].astype(int)
            store[y] = {
                "ai": ai,
                "idx_to_pos": {int(v): k for k, v in enumerate(ai)},
                "pair_indices": d["pair_indices"].astype(int),
                "end_times": [str(x) for x in d["end_times"]],
                "rd_frames": d["rd_frames"],
                "valid_masks": d["valid_masks"],
                "wcs": str(d["target_wcs_header_txt"].item()),
                "meta": str(d["preprocessing_metadata_json"].item()),
            }

    case_dirs = {}
    for _, r in man_df.iterrows():
        cid = str(r["case_id"])
        y = int(r["year"])
        s = store[y]
        lo_ai, hi_ai = int(r["first_array_index"]), int(r["last_array_index"])
        positions = [s["idx_to_pos"][a] for a in s["ai"] if lo_ai <= a <= hi_ai]
        rd_sub = s["rd_frames"][positions].astype(np.float32)
        mk_sub = s["valid_masks"][positions].astype(bool)
        pi_sub = s["pair_indices"][positions]
        ts_sub = [s["end_times"][p] for p in positions]
        dts = pd.to_datetime(ts_sub, utc=True, format="ISO8601")

        cdir = out_dir / "case_inputs" / cid
        cdir.mkdir(parents=True, exist_ok=True)
        np.save(cdir / "north_up_RD_DNs_per_second.npy", rd_sub)
        np.save(cdir / "north_up_pair_valid_masks.npy", mk_sub)
        man_case = pd.DataFrame({
            "pair_index": pi_sub,
            "end_time": ts_sub,
            "date_str": dts.strftime("%Y%m%d"),
            "usable_detection": True,
        })
        man_case.to_csv(cdir / "01_rd_manifest.csv", index=False)
        (cdir / "target_wcs_header.txt").write_text(s["wcs"], encoding="utf-8")
        (cdir / "preprocessing_metadata.json").write_text(s["meta"], encoding="utf-8")
        case_dirs[cid] = cdir
    return case_dirs


def run_variant_for_case(
    cid: str,
    cdir: Path,
    eval_date: str,
    eval_start: str,
    eval_end: str,
    vid: str,
    method: str,
    params: dict,
    score_scale: str,
    fixed_k: float,
    out_dir: Path,
) -> dict:
    t0 = time.time()
    exp_dir = out_dir / "runs" / vid / cid
    det_raw = exp_dir / "02_detection" / "raw"
    if det_raw.exists():
        import shutil
        shutil.rmtree(exp_dir)

    man, cache = _compute_run_cache(cdir, method, params, score_mode="abs")
    ts = pd.to_datetime(man["end_time"], utc=True, format="ISO8601")
    e_s = pd.to_datetime(eval_start, utc=True, format="ISO8601")
    e_e = pd.to_datetime(eval_end, utc=True, format="ISO8601")
    warm_mask = (ts < e_s).to_numpy()
    eval_mask = ((ts >= e_s) & (ts <= e_e)).to_numpy()

    # Warmup-only calibration for bounded CDF (N3R6)
    t24_k = float(fixed_k)
    abs_floor = 1.0 if score_scale == "unbounded_z" else 0.0
    if score_scale == "bounded_signed_cdf":
        warm_indices = np.flatnonzero(warm_mask).tolist()
        if warm_indices:
            try:
                t24_k, _, abs_floor = _fit_k_for_quantile(cache, warm_indices, target_q=0.95)
            except Exception:
                t24_k = 1.0
                abs_floor = 0.0

    kwargs = dict(
        denoiser="gaussian",
        requested_date=eval_date,
        evaluation_start_date=eval_date,
        qc_max_active_fraction=0.60,
        t24_mad_multiplier=t24_k,
        floor_mode="outer_annulus",
        outer_floor_inner_px=80.0,
        outer_floor_outer_px=120.0,
        score_mode="abs",
    )
    _run_cached_detection(
        man, cache, det_raw,
        kwargs=kwargs, absolute_p04_floor=abs_floor,
        norm_method=method, norm_params=params,
    )
    meta = json.loads((det_raw / "detection_metadata.json").read_text())
    meta["input_dir"] = str(cdir)
    meta["requested_date"] = eval_date
    (det_raw / "detection_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    # P16 Spatial QC (ON, cutoff=1.5)
    p16_dir = exp_dir / "02_detection" / "p16_spatial_diagnostics"
    compute_p16_metrics(det_raw, p16_dir, date=eval_date, visualize="off")
    qc_dir = exp_dir / "02_detection" / "qc"
    apply_spatial_qc(det_raw, p16_dir / "p16_spatial_metrics.csv", qc_dir, date=eval_date, cutoff=1.5)

    # Load tracking input & apply pre-tracking min component size = 8
    detected = load_live_tracking_input(qc_dir)
    detected = filter_small_components(detected, min_component_patches=8)
    cfg = _make_cfg(eval_date, exp_dir)
    tracked = get_tracking_stage("a5b_nr2").run(detected, cfg, _ctx(cfg, "03_tracking"))

    adapted = adapt_tracking_output(tracked, max_birth_radius_px=30.0)
    assoc = IdentityAssociationStage().run(adapted, cfg, _ctx(cfg, "04_association"))
    birth = BirthFilterStage().run(assoc, cfg, _ctx(cfg, "05_filtering"))
    size = SizeFilterStage().run(birth, cfg, _ctx(cfg, "05_filtering"))
    rec_union, fam_rec = identity_masks(assoc, size.admitted_family_ids, sparse=True)
    rec_size = replace(size, recovered_patch_masks=rec_union, family_recovered_patch_masks=fam_rec, total_recovered_patches=int(rec_union.sum()))
    seg = IslandFirstSegmentationStage().run(rec_size, cfg, _ctx(cfg, "07_segmentation"))

    # Compute eval-window metrics only
    det_sum = pd.read_csv(qc_dir / "frame_detection_summary.csv")
    eval_det = det_sum[eval_mask] if len(det_sum) == len(eval_mask) else det_sum
    raw_patches = int(eval_det["n_active_p04"].sum()) if "n_active_p04" in eval_det.columns else 0
    qc_pass = int((eval_det["qc_status"] == "VALID").sum()) if "qc_status" in eval_det.columns else 0
    qc_rej = int((eval_det["qc_status"].astype(str).str.startswith("REJECT")).sum()) if "qc_status" in eval_det.columns else 0
    ti_patches = int(detected.patch_activation_grid4[eval_mask].sum())

    union_eval = seg.final_pixel_segmentation_union[eval_mask]
    active_seg_frames = int(union_eval.any(axis=(1, 2)).sum())
    seg_px_eval = int(union_eval.sum())
    n_fam_admitted = len(size.admitted_family_ids)
    n_fam_rejected = len(set(assoc.family_members.keys()) - set(size.admitted_family_ids))

    # Save compact union mask for IoU vs N0 & plotting
    np.save(exp_dir / "eval_union_mask.npy", union_eval)

    # Kinematics on eval window union front-radius (exploratory)
    yy, xx = np.indices((256, 256), dtype=float)
    rgrid = np.hypot(xx - CENTER_XY[0], yy - CENTER_XY[1]) / DEFAULT_RSUN_PX
    eval_ts = ts[eval_mask].reset_index(drop=True)
    rmax = [float(np.max(rgrid[union_eval[i]])) if union_eval[i].any() else np.nan for i in range(len(union_eval))]
    rp95 = [float(np.percentile(rgrid[union_eval[i]], 95)) if union_eval[i].any() else np.nan for i in range(len(union_eval))]
    valid_r = [(i, rv) for i, rv in enumerate(rmax) if np.isfinite(rv)]
    speed_km_s = np.nan
    r2_val = np.nan
    net_disp = np.nan
    if len(valid_r) >= 3:
        secs = np.array([(eval_ts.iloc[i] - eval_ts.iloc[valid_r[0][0]]).total_seconds() for i, _ in valid_r])
        h_km = np.array([rv * SOLAR_RADIUS_KM for _, rv in valid_r])
        if np.unique(secs).size >= 3:
            sl, ic = np.polyfit(secs, h_km, 1)
            fit = sl * secs + ic
            tot = float(np.sum((h_km - h_km.mean()) ** 2))
            r2_val = float(1.0 - np.sum((h_km - fit) ** 2) / tot) if tot > 0 else np.nan
            speed_km_s = float(sl)
            net_disp = float(valid_r[-1][1] - valid_r[0][1])

    return {
        "case_id": cid, "variant": vid, "method": method, "score_scale": score_scale,
        "t24_k": round(t24_k, 4), "abs_p04_floor": round(float(abs_floor), 4),
        "n_eval_frames": int(eval_mask.sum()), "raw_active_p04_patches": raw_patches,
        "qc_pass_frames": qc_pass, "qc_reject_frames": qc_rej,
        "tracking_input_patches_eval": ti_patches,
        "total_tracks": int(tracked.total_tracks),
        "admitted_families": n_fam_admitted, "rejected_families": n_fam_rejected,
        "active_seg_frames_eval": active_seg_frames, "seg_pixels_eval": seg_px_eval,
        "max_front_rsun_eval": round(float(np.nanmax(rmax)), 3) if valid_r else np.nan,
        "exploratory_p95_max_rsun": round(float(np.nanmax(rp95)), 3) if any(np.isfinite(rp95)) else np.nan,
        "exploratory_speed_km_s": round(speed_km_s, 1) if np.isfinite(speed_km_s) else np.nan,
        "exploratory_r2": round(r2_val, 3) if np.isfinite(r2_val) else np.nan,
        "net_disp_rsun": round(net_disp, 2) if np.isfinite(net_disp) else np.nan,
        "runtime_sec": round(time.time() - t0, 2),
        "union_mask_path": str(exp_dir / "eval_union_mask.npy"),
    }


def make_case_panel(cid: str, cdir: Path, eval_start: str, eval_end: str, out_dir: Path) -> None:
    rd = np.load(cdir / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    mk = np.load(cdir / "north_up_pair_valid_masks.npy", mmap_mode="r")
    man = pd.read_csv(cdir / "01_rd_manifest.csv")
    ts = pd.to_datetime(man["end_time"], utc=True, format="ISO8601")
    e_s = pd.to_datetime(eval_start, utc=True, format="ISO8601")
    e_e = pd.to_datetime(eval_end, utc=True, format="ISO8601")
    eval_idxs = np.flatnonzero(((ts >= e_s) & (ts <= e_e)).to_numpy())
    if len(eval_idxs) == 0:
        return
    # Pick mid-evaluation frame
    mid_local = len(eval_idxs) // 2
    gi = int(eval_idxs[mid_local])
    img = np.asarray(rd[gi], dtype=np.float64)
    v = np.asarray(mk[gi], dtype=bool)
    vals = np.abs(img[v])
    scale = max(float(np.percentile(vals, 99.5)) if len(vals) else 1.0, 1e-4)

    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.9))
    axes[0, 0].imshow(np.where(v, img, np.nan), origin="lower", cmap="gray", vmin=-scale, vmax=scale)
    axes[0, 0].set_title(f"Original RD (±{scale:.1f} DN/s)", fontsize=9)
    axes[1, 0].axis("off")
    axes[1, 0].text(0.5, 0.5, f"{cid}\n{str(ts.iloc[gi])[:19]} UTC\nEval frame {mid_local+1}/{len(eval_idxs)}\n(north-up)", ha="center", va="center", fontsize=10)

    for col, (vid, method, params, sc, _) in enumerate(VARIANTS, start=1):
        z, _, _, _ = _smooth_and_z(img, v, denoiser="gaussian", normalization_method=method, normalization_params=params)
        zlim = 4.0 if sc == "unbounded_z" else 1.0
        axes[0, col].imshow(np.where(v, z, np.nan), origin="lower", cmap="RdBu_r", vmin=-zlim, vmax=zlim)
        axes[0, col].set_title(f"{vid} Normalized (±{zlim})", fontsize=9)
        mp = out_dir / "runs" / vid / cid / "eval_union_mask.npy"
        axes[1, col].imshow(np.where(v, img, np.nan), origin="lower", cmap="gray", vmin=-scale, vmax=scale)
        if mp.is_file():
            um = np.load(mp)
            if mid_local < len(um) and um[mid_local].any():
                axes[1, col].contour(um[mid_local].astype(float), levels=[0.5], colors=["#22c55e"], linewidths=1.1)
                px = int(um[mid_local].sum())
            else:
                px = 0
        else:
            px = 0
        axes[1, col].set_title(f"{vid} Segmentation ({px} px)", fontsize=9)

    for ax in axes.flat:
        ax.set_xticks([]); ax.set_yticks([])
    pdir = out_dir / "cases" / cid
    pdir.mkdir(parents=True, exist_ok=True)
    fig.suptitle(f"N7 Pilot Panel: {cid} (Original RD vs N0 / N1 / N3R6)", fontweight="bold")
    fig.tight_layout()
    fig.savefig(pdir / "n7_variant_comparison_panel.png", dpi=130)
    plt.close(fig)


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=OUT_DIR / "case_data")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    out = args.out_dir

    # Inventory & config audit tables
    pd.DataFrame([
        {"variant": "N0", "method": "global_zscore", "params": "{}", "score_scale": "unbounded_z", "t24_k": 3.0, "calibration": "production_default"},
        {"variant": "N1", "method": "global_median_mad", "params": "{}", "score_scale": "unbounded_z", "t24_k": 3.0, "calibration": "production_compatible_z_scale"},
        {"variant": "N3R6", "method": "robust_masked_signed_clahe", "params": "tile=32, clip_limit=0.01, bins=256, range_mad_k=6.0", "score_scale": "bounded_signed_cdf", "t24_k": "warmup_calibrated_q95", "calibration": "causal_warmup_only"},
    ]).to_csv(out / "normalization_variant_inventory.csv", index=False)

    pd.DataFrame([
        {"setting": "preprocessing_rd", "e12_archived": "secchi_idl_e12, 256x256, north-up", "n7_pilot": "IDENTICAL (extracted from E12 DMLab)", "match": True},
        {"setting": "gaussian_denoiser", "e12_archived": "sigma=1.0 masked Gaussian", "n7_pilot": "IDENTICAL", "match": True},
        {"setting": "p16_spatial_qc", "e12_archived": "ON, cutoff=1.5", "n7_pilot": "IDENTICAL", "match": True},
        {"setting": "tracking_stage", "e12_archived": "a5b_nr2, pre_size>=8", "n7_pilot": "IDENTICAL", "match": True},
        {"setting": "recovery_segmentation", "e12_archived": "identity_masks + island_first", "n7_pilot": "IDENTICAL", "match": True},
        {"setting": "warmup_window", "e12_archived": "full annual continuous history", "n7_pilot": "48h causal warmup slice (matched-window baseline)", "match": False},
    ]).to_csv(out / "configuration_difference_audit.csv", index=False)

    man_df = pd.read_csv(out / "upstream_input_manifest.csv")
    case_dirs = materialize_case_inputs(args.data_dir, man_df, out)

    all_rows = []
    for _, r in man_df.iterrows():
        cid = str(r["case_id"])
        eval_date = pd.to_datetime(r["eval_start_utc"], utc=True, format="ISO8601").strftime("%Y%m%d")
        cdir = case_dirs[cid]
        for vid, method, params, sc, fk in VARIANTS:
            res = run_variant_for_case(
                cid, cdir, eval_date,
                str(r["eval_start_utc"]), str(r["eval_end_utc"]),
                vid, method, params, sc, fk, out,
            )
            all_rows.append(res)
            print(f"[DONE] {cid:18s} | {vid:4s} | raw={res['raw_active_p04_patches']:4d} | ti={res['tracking_input_patches_eval']:4d} | trk={res['total_tracks']:2d} | fam={res['admitted_families']:2d} | px={res['seg_pixels_eval']:6d} | {res['runtime_sec']:.1f}s")
        make_case_panel(cid, cdir, str(r["eval_start_utc"]), str(r["eval_end_utc"]), out)

    df = pd.DataFrame(all_rows)
    # Compute pixel IoU relative to N0 per case
    ious = []
    for _, r in df.iterrows():
        cid = r["case_id"]
        if r["variant"] == "N0":
            ious.append(1.0)
            continue
        p0 = out / "runs" / "N0" / cid / "eval_union_mask.npy"
        pv = Path(r["union_mask_path"])
        if p0.is_file() and pv.is_file():
            ious.append(round(float(_iou(np.load(p0), np.load(pv))), 4))
        else:
            ious.append(np.nan)
    df["iou_vs_n0"] = ious

    # Save required split CSVs
    df.to_csv(out / "pilot_variant_comparison.csv", index=False)
    df[["case_id", "variant", "n_eval_frames", "raw_active_p04_patches", "qc_pass_frames", "qc_reject_frames", "tracking_input_patches_eval", "t24_k", "abs_p04_floor"]].to_csv(out / "pilot_detection_metrics.csv", index=False)
    df[["case_id", "variant", "total_tracks", "admitted_families", "rejected_families"]].to_csv(out / "pilot_tracking_metrics.csv", index=False)
    df[["case_id", "variant", "active_seg_frames_eval", "seg_pixels_eval", "iou_vs_n0"]].to_csv(out / "pilot_segmentation_metrics.csv", index=False)
    df[["case_id", "variant", "max_front_rsun_eval", "exploratory_p95_max_rsun", "exploratory_speed_km_s", "exploratory_r2", "net_disp_rsun"]].to_csv(out / "pilot_kinematic_metrics.csv", index=False)

    # N7-B Baseline reproduction audit (N0 matched-window vs archived E12 annual family masks)
    base_rows = []
    for _, r in man_df.iterrows():
        cid = str(r["case_id"])
        y = int(r["year"])
        p0 = out / "runs" / "N0" / cid / "eval_union_mask.npy"
        n0_px = int(np.load(p0).sum()) if p0.is_file() else 0
        base_rows.append({
            "case_id": cid, "year": y,
            "n0_matched_window_seg_px": n0_px,
            "archived_e12_baseline_type": "annual_continuous_history",
            "n7_baseline_type": "matched_window_48h_warmup",
            "exact_annual_equivalence_claimed": False,
            "note": "Matched-window N0 baseline preserves exact production code/config; annual tracking-state IDs differ due to 48h warmup boundary.",
        })
    pd.DataFrame(base_rows).to_csv(out / "baseline_reproduction_audit.csv", index=False)

    # Stubs for temporal agreement & blank human review sheet
    df[["case_id", "variant", "admitted_families", "active_seg_frames_eval"]].assign(note="See L8-B/L8-Final for external LASCO timing context; catalog proximity != ground truth.").to_csv(out / "pilot_temporal_agreement.csv", index=False)
    rev_rows = [{"case_id": str(r["case_id"]), "blinded_status": "PENDING_HUMAN_REVIEW", "preferred_variant": "", "morphology_note": "", "false_activation_note": ""} for _, r in man_df.iterrows()]
    pd.DataFrame(rev_rows).to_csv(out / "pilot_human_review_sheet.csv", index=False)

    # Summary bar chart
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6))
    cids = man_df["case_id"].tolist()
    x = np.arange(len(cids))
    w = 0.26
    for k, (vid, _, _, _, _) in enumerate(VARIANTS):
        sub = df[df["variant"] == vid].set_index("case_id").reindex(cids)
        axes[0].bar(x + (k - 1) * w, sub["tracking_input_patches_eval"], width=w, label=vid)
        axes[1].bar(x + (k - 1) * w, sub["seg_pixels_eval"], width=w, label=vid)
    for ax, title, yl in [(axes[0], "Tracking Input Patches (Eval Window)", "Patches"), (axes[1], "Segmented Pixels (Eval Window)", "Pixels")]:
        ax.set_xticks(x); ax.set_xticklabels(cids, rotation=32, ha="right", fontsize=7.8)
        ax.set_ylabel(yl); ax.set_title(title); ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)
    fig.suptitle("Phase N7 Pilot (9 Cases × 3 Variants): N0 vs N1 vs N3R6", fontweight="bold")
    fig.tight_layout(); fig.savefig(fig_dir / "fig_n7_pilot_comparison.png", dpi=140); plt.close(fig)

    summary = {
        "n_pilot_cases": int(len(man_df)),
        "n_variants": len(VARIANTS),
        "total_runs_completed": int(len(df)),
        "elapsed_sec": round(time.time() - t0, 2),
        "human_visual_review_completed": False,
        "decision_gate": "STOP_AFTER_PILOT_DO_NOT_LAUNCH_FULL_38_CASE_BENCHMARK",
    }
    (out / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
