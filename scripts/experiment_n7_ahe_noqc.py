#!/usr/bin/env python3
"""Phase N7-AHE-Q — Simple Signed AHE without Detection QC (5-case pilot).

Reuses V0 and V4 from results/n7_simple_ahe_percentile_001/.
Runs:
- V5: basic_signed_ahe + P90 T24 (abs_floor=0.0), P16 Spatial QC OFF (global QC ON)
- V6: basic_signed_ahe + P90 T24 (abs_floor=0.0), ALL detection QC OFF
- V7: global_zscore + MAD k=3.0 T24 (abs_floor=1.0), ALL detection QC OFF
"""
from __future__ import annotations

import argparse
import json
import shutil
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
from scripts.experiment_n7_ahe_percentile import (
    CENTER_XY,
    DEFAULT_RSUN_PX,
    N7_INPUTS,
    N7_MAN,
    PILOT_5,
    SOLAR_RADIUS_KM,
    run_detection_with_threshold_method,
)
from scripts.experiment_p2_detection import _compute_run_cache
from scripts.experiment_p3_p4_full_pipeline import _ctx, _make_cfg

PREV_DIR = Path("results/n7_simple_ahe_percentile_001")
OUT_DIR = Path("results/n7_simple_ahe_noqc_001")
Q_STAR = 0.90

NEW_VARIANTS = [
    ("V5", "basic_signed_ahe", {"tile": 32, "min_sign_samples": 32}, "percentile", 3.0, Q_STAR, 0.0, 0.60, "OFF"),
    ("V6", "basic_signed_ahe", {"tile": 32, "min_sign_samples": 32}, "percentile", 3.0, Q_STAR, 0.0, 1.01, "OFF"),
    ("V7", "global_zscore", {}, "median_mad", 3.0, Q_STAR, 1.0, 1.01, "OFF"),
]


def count_eval_families(seg, admitted_ids, eval_idxs_int: list[int]) -> int:
    return sum(
        1 for fid in admitted_ids
        if any(
            (i in seg.family_pixel_masks[fid].frames) if hasattr(seg.family_pixel_masks[fid], "frames")
            else bool(seg.family_pixel_masks[fid][i].any())
            for i in eval_idxs_int
        )
    )


def compute_eval_kinematics(union_eval: np.ndarray, eval_ts: pd.Series) -> tuple[float, float, float]:
    yy, xx = np.indices((256, 256), dtype=float)
    rgrid = np.hypot(xx - CENTER_XY[0], yy - CENTER_XY[1]) / DEFAULT_RSUN_PX
    rmax = [float(np.max(rgrid[union_eval[i]])) if union_eval[i].any() else np.nan for i in range(len(union_eval))]
    valid = [(i, rv) for i, rv in enumerate(rmax) if np.isfinite(rv)]
    if len(valid) < 3:
        return (np.nan, np.nan, np.nan)
    secs = np.array([(eval_ts.iloc[i] - eval_ts.iloc[valid[0][0]]).total_seconds() for i, _ in valid])
    if np.unique(secs).size < 3:
        return (np.nan, np.nan, np.nan)
    h_km = np.array([rv * SOLAR_RADIUS_KM for _, rv in valid])
    sl, ic = np.polyfit(secs, h_km, 1)
    fit = sl * secs + ic
    tot = float(np.sum((h_km - h_km.mean()) ** 2))
    r2 = float(1.0 - np.sum((h_km - fit) ** 2) / tot) if tot > 0 else np.nan
    disp = float(valid[-1][1] - valid[0][1])
    return (round(float(sl), 1), round(r2, 3) if np.isfinite(r2) else np.nan, round(disp, 2))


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

    # Reuse V0 and V4 rows from N7-AHE-T
    prev_comp = pd.read_csv(PREV_DIR / "pilot_variant_comparison.csv")
    reused_rows = prev_comp[prev_comp["variant"].isin(["V0", "V4"])].to_dict(orient="records")
    for rr in reused_rows:
        rr["source"] = "REUSED_N7_AHE_T"
        rr["global_qc_max_frac"] = 0.60
        rr["p16_qc_cutoff"] = 1.5
        rr["exploratory_speed_km_s"] = np.nan
        rr["exploratory_r2"] = np.nan
        rr["net_disp_rsun"] = np.nan

    new_rows = []
    attr_rows = []
    for _, r in man_df.iterrows():
        cid = str(r["case_id"])
        cdir = N7_INPUTS / cid
        m_ahe, c_ahe = _compute_run_cache(cdir, "basic_signed_ahe", {"tile": 32, "min_sign_samples": 32}, score_mode="abs")
        m_z, c_z = _compute_run_cache(cdir, "global_zscore", {}, score_mode="abs")
        cache_map = {"basic_signed_ahe": (m_ahe, c_ahe), "global_zscore": (m_z, c_z)}

        e_s = pd.to_datetime(r["eval_start_utc"], utc=True, format="ISO8601")
        e_e = pd.to_datetime(r["eval_end_utc"], utc=True, format="ISO8601")
        eval_date = e_s.strftime("%Y%m%d")

        for vid, method, params, tmeth, mk, qv, fl, qc_max, p16_cut in NEW_VARIANTS:
            tv0 = time.time()
            m, cache = cache_map[method]
            ts = pd.to_datetime(m["end_time"], utc=True, format="ISO8601")
            eval_mask = ((ts >= e_s) & (ts <= e_e)).to_numpy()
            eval_idxs_int = np.flatnonzero(eval_mask).tolist()

            exp_dir = out / "runs" / vid / cid
            if exp_dir.exists():
                shutil.rmtree(exp_dir)
            det_raw = exp_dir / "02_detection" / "raw"
            dres = run_detection_with_threshold_method(
                m, cache, det_raw,
                eval_date=eval_date, norm_method=method, norm_params=params,
                threshold_method=tmeth, mad_multiplier=mk, quantile_q=qv,
                absolute_p04_floor=fl, qc_max_active_fraction=qc_max, write_outputs=True,
            )
            meta = json.loads((det_raw / "detection_metadata.json").read_text())
            meta["input_dir"] = str(cdir)
            (det_raw / "detection_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

            p16_dir = exp_dir / "02_detection" / "p16_spatial_diagnostics"
            compute_p16_metrics(det_raw, p16_dir, date=eval_date, visualize="off")
            qc_pass_eval = int((dres["summary_df"][eval_mask]["status"] == "VALID").sum())
            qc_rej_eval = int((dres["summary_df"][eval_mask]["status"] == "GLOBAL_ACTIVATION_QC").sum())

            # P16 Spatial QC disabled: load raw detection directly into tracking
            detected = load_live_tracking_input(det_raw)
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

            sdf_eval = dres["summary_df"][eval_mask]
            raw_p04 = int(sdf_eval["n_active_p04"].sum())
            ti_p04 = int(detected.patch_activation_grid4[eval_mask].sum())
            union_eval = seg.final_pixel_segmentation_union[eval_mask]
            seg_px = int(union_eval.sum())
            seg_frames = int(union_eval.any(axis=(1, 2)).sum())
            n_adm = len(size.admitted_family_ids)
            n_eval_fam = count_eval_families(seg, size.admitted_family_ids, eval_idxs_int)
            np.save(exp_dir / "eval_union_mask.npy", union_eval)

            spd, r2, disp = compute_eval_kinematics(union_eval, ts[eval_mask].reset_index(drop=True))
            row = {
                "case_id": cid, "variant": vid, "norm_method": method, "threshold_method": tmeth,
                "quantile_q": qv if tmeth == "percentile" else np.nan, "abs_p04_floor": fl,
                "n_eval_frames": int(eval_mask.sum()), "raw_active_p04": raw_p04,
                "qc_pass_eval": qc_pass_eval, "qc_reject_eval": qc_rej_eval,
                "tracking_input_patches": ti_p04, "raw_tracks": int(tracked.total_tracks),
                "admitted_families": n_adm, "eval_seg_families": n_eval_fam,
                "eval_seg_frames": seg_frames, "eval_seg_pixels": seg_px,
                "frac_t24_gt_1": dres["frac_t24_gt_1"], "runtime_sec": round(time.time() - tv0, 2),
                "source": "NEW_N7_AHE_Q", "global_qc_max_frac": qc_max, "p16_qc_cutoff": p16_cut,
                "exploratory_speed_km_s": spd, "exploratory_r2": r2, "net_disp_rsun": disp,
            }
            new_rows.append(row)
            attr_rows.append({
                "case_id": cid, "variant": vid, "raw_active_p04": raw_p04,
                "tracking_input_after_size8": ti_p04, "raw_tracks": int(tracked.total_tracks),
                "admitted_families": n_adm, "eval_seg_families": n_eval_fam, "eval_seg_pixels": seg_px,
                "global_qc_max_frac": qc_max, "p16_qc_cutoff": p16_cut,
            })
            print(f"[DONE] {cid:17s} | {vid} | raw={raw_p04:4d} | ti={ti_p04:4d} | trk={tracked.total_tracks:2d} | fam={n_eval_fam:2d} | px={seg_px:6d} | R2={r2}")

        # Build synchronized case comparison panel (Original RD | AHE | V0 | V4 | V5 | V6 | V7)
        rd = np.load(cdir / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        mk = np.load(cdir / "north_up_pair_valid_masks.npy", mmap_mode="r")
        ts = pd.to_datetime(m_z["end_time"], utc=True, format="ISO8601")
        ei = np.flatnonzero(((ts >= e_s) & (ts <= e_e)).to_numpy())
        ml = len(ei) // 2
        gi = int(ei[ml])
        img = np.asarray(rd[gi], dtype=np.float64)
        v = np.asarray(mk[gi], dtype=bool)
        sc = max(float(np.percentile(np.abs(img[v]), 99.5)), 1e-4)

        fig, axes = plt.subplots(2, 4, figsize=(13.2, 6.7))
        axes[0, 0].imshow(np.where(v, img, np.nan), origin="lower", cmap="gray", vmin=-sc, vmax=sc)
        axes[0, 0].set_title(f"Original RD (±{sc:.1f})", fontsize=8.8)
        z_ahe, _, _, _ = _smooth_and_z(img, v, denoiser="gaussian", normalization_method="basic_signed_ahe", normalization_params={"tile": 32, "min_sign_samples": 32})
        axes[0, 1].imshow(np.where(v, z_ahe, np.nan), origin="lower", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
        axes[0, 1].set_title("Simple Signed AHE (±1.0)", fontsize=8.8)
        z_g, _, _, _ = _smooth_and_z(img, v, denoiser="gaussian", normalization_method="global_zscore", normalization_params={})
        axes[0, 2].imshow(np.where(v, z_g, np.nan), origin="lower", cmap="RdBu_r", vmin=-4.0, vmax=4.0)
        axes[0, 2].set_title("Global Z-score (±4.0)", fontsize=8.8)
        axes[0, 3].axis("off")
        axes[0, 3].text(0.5, 0.5, f"{cid}\n{str(ts.iloc[gi])[:19]} UTC\nEval frame {ml+1}/{len(ei)}", ha="center", va="center", fontsize=10)

        for col, (vid, base_dir) in enumerate([("V4", PREV_DIR), ("V5", out), ("V6", out), ("V7", out)]):
            axes[1, col].imshow(np.where(v, img, np.nan), origin="lower", cmap="gray", vmin=-sc, vmax=sc)
            mp = base_dir / "runs" / vid / cid / "eval_union_mask.npy"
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
        fig.suptitle(f"N7-AHE-Q Panel: {cid} (V4=QC ON, V5=No P16 QC, V6=No QC AHE, V7=No QC Z)", fontweight="bold")
        fig.tight_layout(); fig.savefig(cd / "n7_ahe_q_panel.png", dpi=130); plt.close(fig)

        # Compact animated GIF comparing V5 | V6 | V7
        try:
            from PIL import Image
            pil_frames = []
            idxs = sorted(set(int(round(x)) for x in np.linspace(0, len(ei) - 1, min(16, len(ei)))))
            ums = {vid: np.load(out / "runs" / vid / cid / "eval_union_mask.npy") for vid in ("V5", "V6", "V7")}
            for li in idxs:
                gidx = int(ei[li])
                im = np.where(np.asarray(mk[gidx], bool), np.asarray(rd[gidx], float), np.nan)
                fg, axg = plt.subplots(1, 3, figsize=(9.0, 3.2), dpi=90)
                for a, vid in zip(axg, ("V5", "V6", "V7")):
                    a.imshow(im, origin="lower", cmap="gray", vmin=-sc, vmax=sc)
                    if li < len(ums[vid]) and ums[vid][li].any():
                        a.contour(ums[vid][li].astype(float), levels=[0.5], colors=["#22c55e"], linewidths=1.0)
                    a.set_title(vid, fontsize=8.5); a.set_xticks([]); a.set_yticks([])
                fg.suptitle(f"{cid} | {str(ts.iloc[gidx])[:19]} UTC", fontsize=8.5)
                fg.tight_layout(); fg.canvas.draw()
                pil_frames.append(Image.fromarray(np.asarray(fg.canvas.buffer_rgba())).convert("RGB"))
                plt.close(fg)
            pil_frames[0].save(cd / "evolution_v5_v6_v7.gif", save_all=True, append_images=pil_frames[1:], duration=380, loop=0)
        except Exception:
            pass

    comp_df = pd.DataFrame(reused_rows + new_rows)
    comp_df.to_csv(out / "pilot_variant_comparison.csv", index=False)
    pd.DataFrame(attr_rows).to_csv(out / "detection_stage_attrition.csv", index=False)
    pd.DataFrame([
        {"variant": "V0", "norm": "global_zscore", "t24": "median_mad(k=3.0)", "global_qc": "ON (0.60)", "p16_qc": "ON (1.5)"},
        {"variant": "V4", "norm": "basic_signed_ahe", "t24": "percentile(q=0.90)", "global_qc": "ON (0.60)", "p16_qc": "ON (1.5)"},
        {"variant": "V5", "norm": "basic_signed_ahe", "t24": "percentile(q=0.90)", "global_qc": "ON (0.60)", "p16_qc": "OFF (1e9)"},
        {"variant": "V6", "norm": "basic_signed_ahe", "t24": "percentile(q=0.90)", "global_qc": "OFF (1.01)", "p16_qc": "OFF (1e9)"},
        {"variant": "V7", "norm": "global_zscore", "t24": "median_mad(k=3.0)", "global_qc": "OFF (1.01)", "p16_qc": "OFF (1e9)"},
    ]).to_csv(out / "configuration_difference_audit.csv", index=False)

    # Summary bar chart
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.5))
    x = np.arange(len(PILOT_5))
    w = 0.16
    for k, vid in enumerate(["V0", "V4", "V5", "V6", "V7"]):
        sub = comp_df[comp_df["variant"] == vid].set_index("case_id").reindex(PILOT_5)
        axes[0].bar(x + (k - 2) * w, sub["tracking_input_patches"], width=w, label=vid)
        axes[1].bar(x + (k - 2) * w, sub["eval_seg_pixels"], width=w, label=vid)
    for ax, title, yl in [(axes[0], "Tracking Input Patches (Eval)", "Patches"), (axes[1], "Segmented Pixels (Eval)", "Pixels")]:
        ax.set_xticks(x); ax.set_xticklabels(PILOT_5, rotation=24, ha="right", fontsize=8)
        ax.set_ylabel(yl); ax.set_title(title); ax.grid(axis="y", alpha=0.25); ax.legend(fontsize=8)
    fig.suptitle("Phase N7-AHE-Q: Effect of Removing Detection QC on Simple Signed AHE", fontweight="bold")
    fig.tight_layout(); fig.savefig(out / "figures" / "fig_n7_ahe_q_comparison.png", dpi=140); plt.close(fig)

    # Standalone HTML review page
    body = "".join(
        f'<h3>{c}</h3><img src="../cases/{c}/n7_ahe_q_panel.png" style="max-width:100%;border:1px solid #334155;"/>'
        f'<br/><img src="../cases/{c}/evolution_v5_v6_v7.gif" style="max-width:100%;margin-top:6px;"/>'
        for c in PILOT_5
    )
    html = f'<!doctype html><html><body style="background:#0f172a;color:#e2e8f0;font-family:sans-serif;padding:16px;"><h1>N7-AHE-Q Pilot Review (V0/V4/V5/V6/V7)</h1><img src="../figures/fig_n7_ahe_q_comparison.png" style="max-width:100%;"/>{body}</body></html>'
    (out / "review" / "index.html").write_text(html, encoding="utf-8")

    summary = {"n_cases": len(PILOT_5), "new_runs": len(new_rows), "elapsed_sec": round(time.time() - t0, 2)}
    (out / "pilot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
