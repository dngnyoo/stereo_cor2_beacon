"""P2-B2 addendum: bounded-CDF detection with causal warmup-calibrated T24 multiplier.

In P2-A and P2-B, the additive rule T24 = median + 3.0 * 1.4826 * MAD produced
thresholds in [1.02, 1.34] > 1.0 for every bounded [-1, 1] CDF method.
Here we calibrate a single per-(run, method) multiplier k_m strictly on WARMUP
frames so that each method's warmup P04 threshold matches N0's warmup P04
exceedance quantile (zero future evaluation leakage), keeping score_mode=abs
and outer_p95 floor logic unchanged.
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

from cme_pipeline.stages.detection.detection import (
    SCALES,
    _pure_hierarchy,
    _scores,
    _smooth_and_z,
)
from scripts.experiment_p2_detection import (
    CASES,
    PRE,
    RAW,
    RUNS,
    _b03_roi_counts,
    _b05_separation_metrics,
    _baseline_kwargs,
    _compute_p16_qc_from_cache,
    _compute_run_cache,
    _load_geometry,
    _run_cached_detection,
)

BOUNDED_METHODS = [
    ("N3", "masked_signed_clahe", {"tile": 32, "clip_limit": 0.01, "bins": 256, "percentile": 99.5}),
    ("N3G", "global_masked_signed_cdf", {"clip_limit": 0.01, "bins": 256, "percentile": 99.5}),
    ("N3R6", "robust_masked_signed_clahe", {"tile": 32, "clip_limit": 0.01, "bins": 256, "range_mad_k": 6.0}),
]


def _fit_k_for_quantile(scores: np.ndarray, target_q: float) -> tuple[float, float]:
    """Solve med + k * 1.4826 * MAD == quantile(scores, target_q) on warmup scores."""
    med = float(np.median(scores))
    mad_s = float(1.4826 * np.median(np.abs(scores - med)))
    target_val = float(np.quantile(scores, target_q))
    if mad_s <= 0.0:
        return 0.0, target_val
    return max(0.0, (target_val - med) / mad_s), target_val


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "figures").mkdir()

    geom_cache = {r: _load_geometry(args.runs / r / PRE) for r in RUNS}
    calib_rows, frame_rows, b03_rows, b05_rows = [], [], [], []
    caches = {}

    for run_name in RUNS:
        run_dir = args.runs / run_name
        pre = run_dir / PRE
        kwargs = _baseline_kwargs(run_dir)
        n0_arch = pd.read_csv(run_dir / RAW / "frame_detection_summary.csv")
        n_warmup = int((n0_arch["status"] == "WARMUP").sum())

        # Reference N0 warmup P04 quantile of N0's own warmup T24 (=med + 3*MAD)
        man, n0_cache = _compute_run_cache(pre, "global_zscore", {}, kwargs["score_mode"])
        n0_w = np.concatenate([sc[4][acc[4]] for i in range(n_warmup) for hd, sc, acc, _, _ in [n0_cache[i]] if hd])
        n0_med = float(np.median(n0_w))
        n0_mad = float(1.4826 * np.median(np.abs(n0_w - n0_med)))
        n0_t24_w = n0_med + 3.0 * n0_mad
        target_q = float(np.mean(n0_w <= n0_t24_w))
        floor_q = float(np.mean(n0_w <= 0.5))

        for mid, nm, np_ in BOUNDED_METHODS:
            man, cache = _compute_run_cache(pre, nm, np_, kwargs["score_mode"])
            caches[(run_name, mid)] = cache
            w_sc = np.concatenate([sc[4][acc[4]] for i in range(n_warmup) for hd, sc, acc, _, _ in [cache[i]] if hd])
            k_cal, thr_w = _fit_k_for_quantile(w_sc, target_q)
            fl_cal = float(np.quantile(w_sc, floor_q))
            kw_cal = dict(kwargs)
            kw_cal["t24_mad_multiplier"] = k_cal
            det_dir = out / mid / run_name
            _run_cached_detection(
                man, cache, det_dir, kwargs=kw_cal,
                absolute_p04_floor=fl_cal, norm_method=nm, norm_params=np_,
            )
            calib_rows.append({
                "run": run_name, "method_id": mid, "normalization_method": nm,
                "n_warmup_frames": n_warmup, "n0_warmup_t24_p04": n0_t24_w,
                "target_warmup_quantile": target_q, "calibrated_t24_mad_k": k_cal,
                "warmup_t24_at_k": thr_w, "calibrated_p04_floor": fl_cal,
            })
            print(f"[{run_name}] {mid}: k_cal={k_cal:.4f} (thr={thr_w:.4f}) floor={fl_cal:.4f}", flush=True)

    pd.DataFrame(calib_rows).to_csv(out / "p2b2_bounded_calibration.csv", index=False)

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
        for mid, nm, np_ in BOUNDED_METHODS:
            det_dir = out / mid / run_name
            summ = pd.read_csv(det_dir / "frame_detection_summary.csv")
            states = np.load(det_dir / "patch_state_p04.npy", mmap_mode="r")
            labels = np.load(det_dir / "patch_component_labels.npy", mmap_mode="r")
            qc_map = _compute_p16_qc_from_cache(det_dir, caches[(run_name, mid)], indices)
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
                    "phase": "P2B2", "case": case, "method_id": mid,
                    "rd_index": ii, "stamp": stamp, "status": str(r["status"]),
                    "eff_thr_p04": float(r["effective_threshold_p04"]),
                    "n_active_p04": n_act, "n_components": n_cmp,
                    "p16_nwtv": qc["p16_nwtv"], "qc_pass": qc["qc_pass"],
                    "tracking_input_patches": int(n_act) if (qc["qc_pass"] and np.isfinite(n_act)) else 0,
                })
                if case == "B03" and stamp in {"2009-12-16 09:54", "2009-12-16 10:54", "2009-12-16 11:24"}:
                    roi = _b03_roi_counts(
                        st, np.asarray(rd_all[ii], dtype=np.float64),
                        np.asarray(val_all[ii], dtype=bool),
                        geom["patch_pa"], geom["patch_rad"], geom["patch_x"], geom["patch_y"],
                    )
                    b03_rows.append({"phase": "P2B2", "method_id": mid, "stamp": stamp,
                                     "rd_index": ii, "qc_pass": qc["qc_pass"], **roi})
                if case == "B05" and stamp in {"2010-12-12 05:24", "2010-12-12 06:54", "2010-12-12 08:54"}:
                    sep = _b05_separation_metrics(st, lb, geom["patch_pa"], geom["patch_rad"])
                    b05_rows.append({"phase": "P2B2", "method_id": mid, "stamp": stamp,
                                     "rd_index": ii, "qc_pass": qc["qc_pass"], **sep})

    fdf = pd.DataFrame(frame_rows)
    fdf.to_csv(out / "p2b2_frame_metrics.csv", index=False)
    pd.DataFrame(b03_rows).to_csv(out / "p2b2_b03_roi_breakdown.csv", index=False)
    pd.DataFrame(b05_rows).to_csv(out / "p2b2_b05_separation.csv", index=False)
    srows = []
    for (case, mid), grp in fdf.groupby(["case", "method_id"], sort=True):
        srows.append({
            "case": case, "method_id": mid, "n_frames": len(grp),
            "n_qc_pass": int(grp["qc_pass"].sum()),
            "active_p04_sum": int(grp["n_active_p04"].fillna(0).sum()),
            "tracking_input_sum": int(grp["tracking_input_patches"].sum()),
            "active_p04_med": float(grp["n_active_p04"].fillna(0).median()),
            "n_comp_med": float(grp["n_components"].median()),
            "eff_thr_med": float(grp["eff_thr_p04"].median()),
            "p16_nwtv_med": float(grp["p16_nwtv"].median()),
        })
    sdf = pd.DataFrame(srows)
    sdf.to_csv(out / "p2b2_comparison_by_case.csv", index=False)

    # Compact visual comparison for B03 09:54 and B05 06:54
    for case, rname, idx, ttl in [
        ("B03", "colleague_20091216_verify", 114, "B03 | 2009-12-16 09:54 UTC (P2-B2 bounded T24)"),
        ("B05", "colleague_20101212_verify", 69, "B05 | 2010-12-12 06:54 UTC (P2-B2 bounded T24)"),
    ]:
        pre = args.runs / rname / PRE
        rd = np.asarray(np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")[idx], dtype=np.float64)
        val = np.asarray(np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")[idx], dtype=bool)
        fig, axes = plt.subplots(3, 4, figsize=(12.5, 9.0))
        cmap = plt.get_cmap("coolwarm").copy()
        cmap.set_bad("black")
        for r, (mid, nm, np_) in enumerate(BOUNDED_METHODS):
            det_dir = out / mid / rname
            st = np.load(det_dir / "patch_state_p04.npy", mmap_mode="r")[idx]
            lb = np.load(det_dir / "patch_component_labels.npy", mmap_mode="r")[idx]
            row = pd.read_csv(det_dir / "frame_detection_summary.csv").iloc[idx]
            z, _, _, _ = _smooth_and_z(rd, val, denoiser="gaussian", normalization_method=nm, normalization_params=np_)
            flat = {sz: acc & (sc > float(row[f"T24_p{sz:02d}"]))
                    for sz in SCALES for sc, acc in [_scores(z, val, sz, score_mode="abs")]}
            hier = _pure_hierarchy(flat)
            axes[r, 0].imshow(z, origin="lower", cmap=cmap, vmin=-1, vmax=1)
            axes[r, 0].set_ylabel(f"{mid}\nthr={float(row['effective_threshold_p04']):.3f}", fontsize=9.5, fontweight="bold")
            axes[r, 1].imshow(hier[16], origin="lower", cmap="gray", vmin=0, vmax=1)
            axes[r, 2].imshow(st == 1, origin="lower", cmap="gray", vmin=0, vmax=1)
            axes[r, 2].set_title(f"P04 ({int((st == 1).sum())} px)", fontsize=9)
            cm_c = plt.get_cmap("tab20").copy()
            cm_c.set_bad("black")
            axes[r, 3].imshow(np.where(lb > 0, lb, np.nan), origin="lower", cmap=cm_c, interpolation="nearest")
            axes[r, 3].set_title(f"Comps ({int(len(np.unique(lb[lb > 0])))})", fontsize=9)
            if r == 0:
                axes[r, 0].set_title("Signed CDF (±1)", fontsize=9.5)
                axes[r, 1].set_title("P16 active", fontsize=9.5)
            for ax in axes[r]:
                ax.set_xticks([])
                ax.set_yticks([])
        fig.suptitle(ttl, fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(out / "figures" / f"p2b2_{case}_{idx}.png", dpi=140)
        plt.close(fig)

    print(sdf.to_string(index=False))
    print("Saved P2-B2 bounded-CDF addendum to", out)


if __name__ == "__main__":
    main()
