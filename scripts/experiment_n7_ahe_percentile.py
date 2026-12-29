#!/usr/bin/env python3
"""Phase N7-AHE-T: Simple Signed AHE with Percentile-Based Causal T24 Threshold.

Evaluates 5 variants on 5 pilot cases (reusing N7 48h-warmup local RD inputs):
- V0: global_zscore + median_mad (k=3.0, abs_floor=1.0)
- V1: global_zscore + percentile (q=q*, abs_floor=1.0)
- V2: global_median_mad + median_mad (k=3.0, abs_floor=1.0)
- V3: basic_signed_ahe + median_mad (k=3.0, abs_floor=1.0) [negative control]
- V4: basic_signed_ahe + percentile (q=q*, abs_floor=0.0) [native [-1, 1] scale]

Uses authoritative normalized_qc_decisions.csv for QC metrics (fixes N7 bug).
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from collections import deque
from dataclasses import replace
from datetime import timedelta
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
def parse_timestamp(s):
    return pd.to_datetime(s, utc=True, format="ISO8601").to_pydatetime()
from cme_pipeline.orchestration.standard_recovery_parent import identity_masks
from cme_pipeline.stages.association.identity import IdentityAssociationStage
from scipy.ndimage import label as nd_label
from cme_pipeline.stages.detection.detection import (
    CONNECTIVITY_8,
    SCALES,
    SHAPES,
    _scores,
    _smooth_and_z,
)
RAW_COMPONENT_LABELS_NAME = "raw_component_labels.npy"

def _components(mask):
    lbl, _ = nd_label(mask, structure=CONNECTIVITY_8)
    return lbl.astype(np.int32)
from cme_pipeline.stages.detection.p16_qc_tracking_input import run as apply_spatial_qc
from cme_pipeline.stages.detection.p16_spatial_diagnostics import run as compute_p16_metrics
from cme_pipeline.stages.detection.temporal_threshold import compute_temporal_threshold
from cme_pipeline.stages.filtering.birth_filter import BirthFilterStage
from cme_pipeline.stages.filtering.pre_tracking_component_size import filter_small_components
from cme_pipeline.stages.filtering.size_filter import SizeFilterStage
from cme_pipeline.stages.segmentation.segmentation import IslandFirstSegmentationStage
from cme_pipeline.stages.tracking.adapter import adapt_tracking_output
from cme_pipeline.stages.tracking.live_tracking_input import load_live_tracking_input
from cme_pipeline.stages.tracking.registry import get_tracking_stage
from scripts.experiment_p2_detection import _compute_run_cache
from scripts.experiment_p3_p4_full_pipeline import _ctx, _make_cfg

N7_INPUTS = Path("results/n7_meeting_benchmark_pilot_001/case_inputs")
N7_MAN = Path("results/n7_meeting_benchmark_pilot_001/upstream_input_manifest.csv")
OUT_DIR = Path("results/n7_simple_ahe_percentile_001")
PILOT_5 = ["LF_007_S1", "LF_051_S2", "LF_065_S10R", "FAINT_HIST_B01", "HIST_20101212_B05"]
PERCENTILES = [0.90, 0.95, 0.975, 0.99]
CENTER_XY = (126.618, 127.503)
DEFAULT_RSUN_PX = 8.48
SOLAR_RADIUS_KM = 695700.0


def run_detection_with_threshold_method(
    man: pd.DataFrame,
    cache: list,
    out_dir: Path,
    *,
    eval_date: str,
    norm_method: str,
    norm_params: dict,
    threshold_method: str,
    mad_multiplier: float,
    quantile_q: float,
    absolute_p04_floor: float,
    score_mode: str = "abs",
    outer_floor_inner_px: float = 80.0,
    outer_floor_outer_px: float = 120.0,
    qc_max_active_fraction: float = 0.60,
    write_outputs: bool = True,
) -> dict:
    """Exact causal D4 loop supporting median_mad or percentile T24 threshold."""
    if write_outputs:
        out_dir.mkdir(parents=True, exist_ok=True)
    histories = {sz: deque() for sz in SCALES}
    first_time = parse_timestamp(man.iloc[0]["end_time"])

    rows, states, labels_list = [], [], []
    n_t24_gt_1 = 0
    n_valid_frames = 0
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
            thresholds[sz] = compute_temporal_threshold(
                pooled,
                method=threshold_method,
                mad_multiplier=mad_multiplier,
                quantile_q=quantile_q,
            )
            has_history &= bool(len(pooled) > 0 and np.isfinite(thresholds[sz]))

        if not has_data or not np.any(accepted[4]):
            status = "MISSING_DATA"
        elif (current - first_time).total_seconds() < 24 * 3600:
            status = "WARMUP"
        elif not has_history:
            status = "NO_HISTORY"
        else:
            status = "VALID"

        state4 = np.zeros(SHAPES[4], dtype=bool)
        labels4 = np.zeros(SHAPES[4], dtype=np.int32)
        outer_p95 = float("nan")
        eff_p04 = float("nan")
        n_active_pre = 0
        n_gt_t24 = 0
        n_gt_floor = 0
        if status == "VALID":
            n_valid_frames += 1
            if np.isfinite(thresholds[4]) and thresholds[4] > 1.0:
                n_t24_gt_1 += 1
            # Outer-annulus floor (same geometry as production)
            y4, x4 = np.indices(SHAPES[4], dtype=float)
            rad4 = np.hypot(x4 * 4 + 1.5 - CENTER_XY[0], y4 * 4 + 1.5 - CENTER_XY[1])
            outer_mask = accepted[4] & (rad4 >= outer_floor_inner_px) & (rad4 <= outer_floor_outer_px)
            outer_vals = scores[4][outer_mask]
            outer_p95 = float(np.percentile(outer_vals, 95)) if outer_vals.size else float("nan")
            eff_p04 = max(thresholds[4], absolute_p04_floor, outer_p95 if np.isfinite(outer_p95) else 0.0)
            n_gt_t24 = int((accepted[4] & (scores[4] > thresholds[4])).sum())
            n_gt_floor = int((accepted[4] & (scores[4] > absolute_p04_floor)).sum())

            # Hierarchical activation P16 -> P08 -> P04
            a16 = accepted[16] & (scores[16] > thresholds[16])
            a8 = accepted[8] & (scores[8] > thresholds[8]) & np.repeat(np.repeat(a16, 2, axis=0), 2, axis=1)
            state4 = accepted[4] & (scores[4] > eff_p04) & np.repeat(np.repeat(a8, 2, axis=0), 2, axis=1)
            n_active_pre = int(state4.sum())
            frac = n_active_pre / float(accepted[4].sum()) if accepted[4].any() else 0.0
            if frac > qc_max_active_fraction:
                status = "GLOBAL_ACTIVATION_QC"
            labels4 = _components(state4)

        if has_data:
            for sz in SCALES:
                vals = scores[sz][accepted[sz]]
                if vals.size:
                    histories[sz].append((current, vals))

        rows.append({
            "pair_index": int(item["pair_index"]),
            "end_time": str(item["end_time"]),
            "analysis_date": eval_date,
            "in_requested_date": current.strftime("%Y%m%d") == eval_date,
            "status": status,
            "detection_status": status,
            "usable_detection": status == "VALID",
            "denoiser": "gaussian",
            "detector": "d4",
            "score_mode": score_mode,
            "active_fraction_pre": n_active_pre / float(accepted[4].sum()) if accepted[4].any() else float("nan"),
            "active_fraction_pre_p04": n_active_pre / float(accepted[4].sum()) if accepted[4].any() else 0.0,
            "t24_mad_multiplier": mad_multiplier,
            "T24_p16": thresholds[16],
            "T24_p08": thresholds[8],
            "T24_p04": thresholds[4],
            "floor_p04": outer_p95,
            "outer_p95_p04": outer_p95,
            "effective_threshold_p04": eff_p04,
            "floor_bound_p04": bool(np.isfinite(outer_p95) and np.isfinite(thresholds[4]) and outer_p95 > thresholds[4]),
            "floor_mode_p04": "outer_annulus",
            "outer_floor_k_p04": 0.0,
            "floor_sample_count_p04": 0,
            "n_valid_p04": int(accepted[4].sum()),
            "n_gt_t24_p04": n_gt_t24,
            "n_gt_abs_floor_p04": n_gt_floor,
            "n_active_p04": n_active_pre if status == "VALID" else 0,
            "norm_center": mean,
            "norm_scale": std,
        })
        if status == "VALID":
            states.append(state4.astype(np.int8))
            labels_list.append(labels4.astype(np.int32))
        else:
            states.append(np.full(SHAPES[4], -1, dtype=np.int8))
            labels_list.append(np.full(SHAPES[4], -1, dtype=np.int32))

    summary_df = pd.DataFrame(rows)
    if write_outputs:
        summary_df.to_csv(out_dir / "frame_detection_summary.csv", index=False)
        np.save(out_dir / "patch_state_p04.npy", np.stack(states))
        np.save(out_dir / "patch_component_labels.npy", np.stack(labels_list))
        np.save(out_dir / "patch_activation_grid4.npy", (np.stack(states) == 1))
        np.save(out_dir / RAW_COMPONENT_LABELS_NAME, np.stack(labels_list))
        meta = {
            "detector": "d4",
            "requested_date": eval_date,
            "evaluation_start_date": eval_date,
            "denoiser": "gaussian",
            "score_mode": score_mode,
            "normalization_method": norm_method,
            "normalization_params": norm_params,
            "threshold_method": threshold_method,
            "t24_mad_multiplier": mad_multiplier,
            "t24_quantile_q": quantile_q,
            "absolute_p04_floor": absolute_p04_floor,
            "floor_mode": "outer_annulus",
            "outer_floor_inner_px": outer_floor_inner_px,
            "outer_floor_outer_px": outer_floor_outer_px,
            "qc_max_active_fraction": qc_max_active_fraction,
        }
        (out_dir / "detection_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "summary_df": summary_df,
        "states": np.stack(states),
        "n_valid_frames": n_valid_frames,
        "n_t24_gt_1": n_t24_gt_1,
        "frac_t24_gt_1": round(n_t24_gt_1 / max(1, n_valid_frames), 4),
    }


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    out = args.out_dir
    for sub in ("figures", "cases", "review"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    man_df = pd.read_csv(N7_MAN)
    man_df = man_df[man_df["case_id"].isin(PILOT_5)].copy()
    order = {c: i for i, c in enumerate(PILOT_5)}
    man_df["ord"] = man_df["case_id"].map(order)
    man_df = man_df.sort_values("ord").reset_index(drop=True)

    # Precompute score caches once per (case, method)
    caches = {}
    mans = {}
    for _, r in man_df.iterrows():
        cid = str(r["case_id"])
        cdir = N7_INPUTS / cid
        for method, params in [("global_zscore", {}), ("global_median_mad", {}), ("basic_signed_ahe", {"tile": 32, "min_sign_samples": 32})]:
            m, c = _compute_run_cache(cdir, method, params, score_mode="abs")
            mans[cid] = m
            caches[(cid, method)] = c

    # Step 1: Warmup-only percentile calibration (reuse if already saved)
    cal_p = out / "percentile_calibration.csv"
    if cal_p.is_file():
        cal_df = pd.read_csv(cal_p)
        target_warm_rate = float(cal_df["target_n0_warmup_rate"].iloc[0])
        ahe_cal = cal_df[cal_df["method"] == "basic_signed_ahe"].sort_values("abs_diff_from_n0")
        q_star = float(ahe_cal.iloc[0]["percentile_q"])
        print(f"[CALIBRATION CACHED] target N0 warmup active rate={target_warm_rate:.5f} -> frozen q*={q_star}")
    else:
        cal_rows = []
        n0_warm_rates = []
        for _, r in man_df.iterrows():
            cid = str(r["case_id"])
            m = mans[cid]
            ts = pd.to_datetime(m["end_time"], utc=True, format="ISO8601")
            e_s = pd.to_datetime(r["eval_start_utc"], utc=True, format="ISO8601")
            wm = (ts < e_s).to_numpy()
            res0 = run_detection_with_threshold_method(
                m, caches[(cid, "global_zscore")], out / "tmp",
                eval_date=e_s.strftime("%Y%m%d"), norm_method="global_zscore", norm_params={},
                threshold_method="median_mad", mad_multiplier=3.0, quantile_q=0.95,
                absolute_p04_floor=1.0, write_outputs=False,
            )
            sub = res0["summary_df"][wm & (res0["summary_df"]["detection_status"] == "VALID")]
            if not sub.empty:
                n0_warm_rates.append(float(sub["active_fraction_pre_p04"].mean()))
        target_warm_rate = float(np.mean(n0_warm_rates)) if n0_warm_rates else 0.01

        for q in PERCENTILES:
            for method, floor in [("global_zscore", 1.0), ("basic_signed_ahe", 0.0)]:
                rates, t24_meds = [], []
                for _, r in man_df.iterrows():
                    cid = str(r["case_id"])
                    m = mans[cid]
                    ts = pd.to_datetime(m["end_time"], utc=True, format="ISO8601")
                    e_s = pd.to_datetime(r["eval_start_utc"], utc=True, format="ISO8601")
                    wm = (ts < e_s).to_numpy()
                    res = run_detection_with_threshold_method(
                        m, caches[(cid, method)], out / "tmp",
                        eval_date=e_s.strftime("%Y%m%d"), norm_method=method, norm_params={},
                        threshold_method="percentile", mad_multiplier=3.0, quantile_q=q,
                        absolute_p04_floor=floor, write_outputs=False,
                    )
                    sub = res["summary_df"][wm & (res["summary_df"]["detection_status"] == "VALID")]
                    if not sub.empty:
                        rates.append(float(sub["active_fraction_pre_p04"].mean()))
                        t24_meds.append(float(sub["T24_p04"].median()))
                mean_rate = float(np.mean(rates)) if rates else np.nan
                cal_rows.append({
                    "percentile_q": q, "method": method, "abs_p04_floor": floor,
                    "target_n0_warmup_rate": round(target_warm_rate, 6),
                    "mean_warmup_active_rate": round(mean_rate, 6),
                    "abs_diff_from_n0": round(abs(mean_rate - target_warm_rate), 6),
                    "median_t24_p04": round(float(np.median(t24_meds)), 4) if t24_meds else np.nan,
                })
        cal_df = pd.DataFrame(cal_rows)
        cal_df.to_csv(cal_p, index=False)
        ahe_cal = cal_df[cal_df["method"] == "basic_signed_ahe"].sort_values("abs_diff_from_n0")
        q_star = float(ahe_cal.iloc[0]["percentile_q"])
        print(f"[CALIBRATION] target N0 warmup active rate={target_warm_rate:.5f} -> frozen q*={q_star}")

    variants = [
        ("V0", "global_zscore", {}, "median_mad", 3.0, q_star, 1.0),
        ("V1", "global_zscore", {}, "percentile", 3.0, q_star, 1.0),
        ("V2", "global_median_mad", {}, "median_mad", 3.0, q_star, 1.0),
        ("V3", "basic_signed_ahe", {"tile": 32, "min_sign_samples": 32}, "median_mad", 3.0, q_star, 1.0),
        ("V4", "basic_signed_ahe", {"tile": 32, "min_sign_samples": 32}, "percentile", 3.0, q_star, 0.0),
    ]

    # Step 2: Run 5 cases x 5 variants = 25 full-pipeline runs
    comp_rows, thresh_rows, compat_rows, attr_rows, qc_rows, fam_rows = [], [], [], [], [], []
    for _, r in man_df.iterrows():
        cid = str(r["case_id"])
        cdir = N7_INPUTS / cid
        m = mans[cid]
        ts = pd.to_datetime(m["end_time"], utc=True, format="ISO8601")
        e_s = pd.to_datetime(r["eval_start_utc"], utc=True, format="ISO8601")
        e_e = pd.to_datetime(r["eval_end_utc"], utc=True, format="ISO8601")
        eval_date = e_s.strftime("%Y%m%d")
        eval_mask = ((ts >= e_s) & (ts <= e_e)).to_numpy()

        for vid, method, params, tmeth, mk, qv, fl in variants:
            tv0 = time.time()
            exp_dir = out / "runs" / vid / cid
            if exp_dir.exists():
                shutil.rmtree(exp_dir)
            det_raw = exp_dir / "02_detection" / "raw"
            dres = run_detection_with_threshold_method(
                m, caches[(cid, method)], det_raw,
                eval_date=eval_date, norm_method=method, norm_params=params,
                threshold_method=tmeth, mad_multiplier=mk, quantile_q=qv,
                absolute_p04_floor=fl, write_outputs=True,
            )
            meta = json.loads((det_raw / "detection_metadata.json").read_text())
            meta["input_dir"] = str(cdir)
            (det_raw / "detection_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            p16_dir = exp_dir / "02_detection" / "p16_spatial_diagnostics"
            compute_p16_metrics(det_raw, p16_dir, date=eval_date, visualize="off")
            qc_dir = exp_dir / "02_detection" / "qc"
            apply_spatial_qc(det_raw, p16_dir / "p16_spatial_metrics.csv", qc_dir, date=eval_date, cutoff=1.5)

            # Authoritative QC decisions from normalized_qc_decisions.csv
            qc_dec_p = qc_dir / "normalized_qc_decisions.csv"
            qc_pass_eval = qc_rej_eval = qc_pass_all = qc_rej_all = np.nan
            if qc_dec_p.is_file():
                qdf = pd.read_csv(qc_dec_p)
                if "qc_status" in qdf.columns:
                    col = qdf["qc_status"].astype(str)
                elif "decision" in qdf.columns:
                    col = qdf["decision"].astype(str)
                else:
                    col = qdf.iloc[:, -1].astype(str)
                qc_pass_all = int((col == "VALID").sum() + (col == "PASS").sum())
                qc_rej_all = int(col.str.contains("REJECT|QC|FAIL|SPATIAL", case=False, na=False).sum())
                q_ts = pd.to_datetime(qdf["end_time"], utc=True, format="ISO8601") if "end_time" in qdf.columns else None
                if q_ts is not None:
                    qm = ((q_ts >= e_s) & (q_ts <= e_e)).to_numpy()
                    qc_pass_eval = int((col[qm].isin(["VALID", "PASS"])).sum())
                    qc_rej_eval = int(col[qm].str.contains("REJECT|QC|FAIL|SPATIAL", case=False, na=False).sum())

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

            sdf = dres["summary_df"]
            sdf_eval = sdf[eval_mask]
            raw_p04 = int(sdf_eval["n_active_p04"].sum())
            ti_p04 = int(detected.patch_activation_grid4[eval_mask].sum())
            union_eval = seg.final_pixel_segmentation_union[eval_mask]
            seg_px = int(union_eval.sum())
            seg_frames = int(union_eval.any(axis=(1, 2)).sum())
            n_adm = len(size.admitted_family_ids)
            eval_idxs_int = np.flatnonzero(eval_mask).tolist()
            n_eval_fam = sum(
                1 for fid in size.admitted_family_ids
                if any(
                    (i in seg.family_pixel_masks[fid].frames) if hasattr(seg.family_pixel_masks[fid], "frames")
                    else bool(seg.family_pixel_masks[fid][i].any())
                    for i in eval_idxs_int
                )
            )
            np.save(exp_dir / "eval_union_mask.npy", union_eval)

            comp_rows.append({
                "case_id": cid, "variant": vid, "norm_method": method, "threshold_method": tmeth,
                "quantile_q": qv if tmeth == "percentile" else np.nan, "abs_p04_floor": fl,
                "n_eval_frames": int(eval_mask.sum()), "raw_active_p04": raw_p04,
                "qc_pass_eval": qc_pass_eval, "qc_reject_eval": qc_rej_eval,
                "tracking_input_patches": ti_p04, "raw_tracks": int(tracked.total_tracks),
                "admitted_families": n_adm, "eval_seg_families": n_eval_fam,
                "eval_seg_frames": seg_frames, "eval_seg_pixels": seg_px,
                "frac_t24_gt_1": dres["frac_t24_gt_1"], "runtime_sec": round(time.time() - tv0, 2),
            })
            thresh_rows.append({
                "case_id": cid, "variant": vid,
                "t24_p04_median": round(float(sdf_eval["T24_p04"].median()), 4),
                "t24_p04_max": round(float(sdf_eval["T24_p04"].max()), 4),
                "outer_p95_median": round(float(sdf_eval["outer_p95_p04"].median()), 4),
                "eff_p04_median": round(float(sdf_eval["effective_threshold_p04"].median()), 4),
                "frac_t24_exceeds_1": dres["frac_t24_gt_1"],
            })
            compat_rows.append({
                "case_id": cid, "variant": vid, "norm_method": method,
                "bounded_range": "[-1,1]" if method == "basic_signed_ahe" else "unbounded",
                "frac_t24_gt_1": dres["frac_t24_gt_1"],
                "abs_floor_would_block_all": bool(method == "basic_signed_ahe" and fl >= 1.0),
                "eval_n_gt_t24_sum": int(sdf_eval["n_gt_t24_p04"].sum()),
                "eval_n_gt_abs_floor_sum": int(sdf_eval["n_gt_abs_floor_p04"].sum()),
            })
            attr_rows.append({
                "case_id": cid, "variant": vid, "raw_active_p04": raw_p04,
                "tracking_input_after_qc_and_size8": ti_p04, "raw_tracks": int(tracked.total_tracks),
                "admitted_families": n_adm, "eval_seg_families": n_eval_fam, "eval_seg_pixels": seg_px,
            })
            qc_rows.append({
                "case_id": cid, "variant": vid,
                "qc_pass_all": qc_pass_all, "qc_reject_all": qc_rej_all,
                "qc_pass_eval": qc_pass_eval, "qc_reject_eval": qc_rej_eval,
                "global_activation_qc_eval": int((sdf_eval["detection_status"] == "GLOBAL_ACTIVATION_QC").sum()),
            })
            fam_rows.append({
                "case_id": cid, "variant": vid,
                "raw_tracks": int(tracked.total_tracks),
                "admitted_families": n_adm,
                "eval_seg_families": n_eval_fam,
            })
            print(f"[DONE] {cid:17s} | {vid} | raw={raw_p04:4d} | ti={ti_p04:4d} | qcrej={qc_rej_eval} | fam={n_eval_fam:2d} | px={seg_px:6d} | t24>1={dres['frac_t24_gt_1']:.2f}")

    comp_df = pd.DataFrame(comp_rows)
    comp_df.to_csv(out / "pilot_variant_comparison.csv", index=False)
    pd.DataFrame(thresh_rows).to_csv(out / "threshold_distribution_audit.csv", index=False)
    pd.DataFrame(compat_rows).to_csv(out / "threshold_compatibility_audit.csv", index=False)
    pd.DataFrame(attr_rows).to_csv(out / "detection_stage_attrition.csv", index=False)
    pd.DataFrame(qc_rows).to_csv(out / "qc_decision_summary.csv", index=False)
    pd.DataFrame(fam_rows).to_csv(out / "family_lifecycle_audit.csv", index=False)

    pd.DataFrame([
        {"setting": "ahe_impl", "value": "basic_signed_ahe(tile=32, min_sign_samples=32), native [-1,1]", "changed": False},
        {"setting": "threshold_method", "value": f"V0/V2/V3=median_mad(k=3.0); V1/V4=percentile(q*={q_star})", "changed": True},
        {"setting": "abs_p04_floor", "value": "V0/V1/V2/V3=1.0; V4=0.0 (bounded [-1,1] compatibility)", "changed": True},
        {"setting": "p16_spatial_qc", "value": "ON, cutoff=1.5 (unchanged)", "changed": False},
    ]).to_csv(out / "configuration_difference_audit.csv", index=False)

    # Render summary figure & per-case panel
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    x = np.arange(len(PILOT_5))
    w = 0.16
    for k, (vid, *_) in enumerate(variants):
        sub = comp_df[comp_df["variant"] == vid].set_index("case_id").reindex(PILOT_5)
        axes[0].bar(x + (k - 2) * w, sub["tracking_input_patches"], width=w, label=vid)
        axes[1].bar(x + (k - 2) * w, sub["eval_seg_pixels"], width=w, label=vid)
    for ax, title, yl in [(axes[0], "Tracking Input Patches (Eval)", "Patches"), (axes[1], "Segmented Pixels (Eval)", "Pixels")]:
        ax.set_xticks(x); ax.set_xticklabels(PILOT_5, rotation=24, ha="right", fontsize=8)
        ax.set_ylabel(yl); ax.set_title(title); ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)
    fig.suptitle(f"Phase N7-AHE-T (q*={q_star}): V0–V4 Pilot Comparison", fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig_n7_ahe_t_comparison.png", dpi=140); plt.close(fig)

    # Per-case synchronized panel (Original RD, Z, Med/MAD, AHE, V0/V1/V4 seg overlays)
    for _, r in man_df.iterrows():
        cid = str(r["case_id"])
        cdir = N7_INPUTS / cid
        rd = np.load(cdir / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        mk = np.load(cdir / "north_up_pair_valid_masks.npy", mmap_mode="r")
        m = mans[cid]
        ts = pd.to_datetime(m["end_time"], utc=True, format="ISO8601")
        e_s = pd.to_datetime(r["eval_start_utc"], utc=True, format="ISO8601")
        e_e = pd.to_datetime(r["eval_end_utc"], utc=True, format="ISO8601")
        ei = np.flatnonzero(((ts >= e_s) & (ts <= e_e)).to_numpy())
        ml = len(ei) // 2
        gi = int(ei[ml])
        img = np.asarray(rd[gi], dtype=np.float64)
        v = np.asarray(mk[gi], dtype=bool)
        sc = max(float(np.percentile(np.abs(img[v]), 99.5)), 1e-4)

        fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.7))
        axes[0, 0].imshow(np.where(v, img, np.nan), origin="lower", cmap="gray", vmin=-sc, vmax=sc)
        axes[0, 0].set_title(f"Original RD (±{sc:.1f})", fontsize=8.8)
        for col, (lbl, meth, prm, lim) in enumerate([
            ("Global Z", "global_zscore", {}, 4.0),
            ("Median/MAD", "global_median_mad", {}, 4.0),
            ("Simple Signed AHE", "basic_signed_ahe", {"tile": 32, "min_sign_samples": 32}, 1.0),
        ], start=1):
            z, _, _, _ = _smooth_and_z(img, v, denoiser="gaussian", normalization_method=meth, normalization_params=prm)
            axes[0, col].imshow(np.where(v, z, np.nan), origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
            axes[0, col].set_title(f"{lbl} (±{lim})", fontsize=8.8)

        for col, vid in enumerate(["V0", "V1", "V3", "V4"]):
            axes[1, col].imshow(np.where(v, img, np.nan), origin="lower", cmap="gray", vmin=-sc, vmax=sc)
            mp = out / "runs" / vid / cid / "eval_union_mask.npy"
            px = 0
            if mp.is_file():
                um = np.load(mp)
                if ml < len(um) and um[ml].any():
                    axes[1, col].contour(um[ml].astype(float), levels=[0.5], colors=["#22c55e"], linewidths=1.1)
                    px = int(um[ml].sum())
            axes[1, col].set_title(f"{vid} Seg ({px} px)", fontsize=8.8)
        for ax in axes.flat:
            ax.set_xticks([]); ax.set_yticks([])
        cd = out / "cases" / cid
        cd.mkdir(parents=True, exist_ok=True)
        fig.suptitle(f"N7-AHE-T Panel: {cid} | {str(ts.iloc[gi])[:19]} UTC (q*={q_star})", fontweight="bold")
        fig.tight_layout(); fig.savefig(cd / "n7_ahe_t_panel.png", dpi=130); plt.close(fig)

    # Minimal standalone review HTML
    links = "".join(f'<h3>{c}</h3><img src="../cases/{c}/n7_ahe_t_panel.png" style="max-width:100%;border:1px solid #334155;"/>' for c in PILOT_5)
    html = f'<!doctype html><html><body style="background:#0f172a;color:#e2e8f0;font-family:sans-serif;padding:16px;"><h1>N7-AHE-T Pilot Review (q*={q_star})</h1><img src="../figures/fig_n7_ahe_t_comparison.png" style="max-width:100%;"/>{links}</body></html>'
    (out / "review" / "index.html").write_text(html, encoding="utf-8")

    (out / "simple_ahe_implementation_audit.md").write_text(
        "# Simple Signed AHE Implementation Audit\n\n"
        "- Function: `cme_pipeline.stages.detection.normalization.basic_signed_ahe`\n"
        "- Tiles: `32x32` Cartesian, `min_sign_samples=32`, valid-pixel masked.\n"
        "- Separate positive/negative mid-rank ECDFs anchored at physical zero (`0.0 -> 0.0`), bilinear interpolation.\n"
        "- Native output range: `[-1, 1]`. No clipping, no binning, no MAD range, no inverse-normal transform.\n",
        encoding="utf-8",
    )

    summary = {
        "frozen_percentile_q_star": q_star,
        "target_n0_warmup_rate": round(target_warm_rate, 6),
        "n_cases": len(PILOT_5),
        "n_variants": len(variants),
        "total_runs": len(comp_df),
        "elapsed_sec": round(time.time() - t0, 2),
        "human_visual_review_completed": False,
    }
    (out / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
