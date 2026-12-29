"""Controlled P16 Spatial QC Ablation Study: Q0-Q7 (ON vs OFF for S0, S1, S2, E3).

Reuses verified QC-ON outputs (Q0=S0, Q2=S1, Q4=S2, Q6=E3) from simple_ahn_comparison_001.
Runs QC-OFF (Q1, Q3, Q5, Q7) disabling ONLY P16 normalized weighted tile variance rejection,
preserving raw detection, causal T24, outer/absolute floors, global activation QC,
missing-data handling, and all downstream tracking/filtering/segmentation stages.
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
from cme_pipeline.stages.detection.detection import _scores, _smooth_and_z
from cme_pipeline.stages.filtering.birth_filter import BirthFilterStage
from cme_pipeline.stages.filtering.pre_tracking_component_size import filter_small_components
from cme_pipeline.stages.filtering.size_filter import SizeFilterStage
from cme_pipeline.stages.segmentation.segmentation import IslandFirstSegmentationStage
from cme_pipeline.stages.tracking.adapter import adapt_tracking_output
from cme_pipeline.stages.tracking.live_tracking_input import load_live_tracking_input
from cme_pipeline.stages.tracking.registry import get_tracking_stage
from scripts.experiment_p2_detection import _b03_roi_counts, _load_geometry
from scripts.experiment_p3_p4_full_pipeline import (
    CASES,
    PRE,
    RUNS,
    _ctx,
    _iou,
    _make_cfg,
)

MATRIX = [
    ("Q0", "S0", "ON", "global_zscore", {}, 3.0),
    ("Q1", "S0", "OFF", "global_zscore", {}, 3.0),
    ("Q2", "S1", "ON", "global_median_mad", {}, 3.0),
    ("Q3", "S1", "OFF", "global_median_mad", {}, 3.0),
    ("Q4", "S2", "ON", "basic_signed_ahe", {"tile": 32, "min_sign_samples": 32}, 1.0),
    ("Q5", "S2", "OFF", "basic_signed_ahe", {"tile": 32, "min_sign_samples": 32}, 1.0),
    ("Q6", "E3", "ON", "robust_masked_signed_clahe", {"tile": 32, "clip_limit": 0.01, "bins": 256, "range_mad_k": 6.0}, 1.0),
    ("Q7", "E3", "OFF", "robust_masked_signed_clahe", {"tile": 32, "clip_limit": 0.01, "bins": 256, "range_mad_k": 6.0}, 1.0),
]
PAIRS = [("Q0", "Q1", "S0"), ("Q2", "Q3", "S1"), ("Q4", "Q5", "S2"), ("Q6", "Q7", "E3")]
REPS = [
    ("B01", "colleague_20091216_verify", 50, "2009-12-15 01:54"),
    ("B02", "colleague_20091216_verify", 104, "2009-12-16 04:54"),
    ("B03", "colleague_20091216_verify", 114, "2009-12-16 09:54"),
    ("B04", "colleague_20091216_17_verify", 141, "2009-12-16 23:24"),
    ("B05", "colleague_20101212_verify", 69, "2010-12-12 06:54"),
]


def _run_qc_off(qid: str, on_dir: Path, run_name: str, out_root: Path) -> dict:
    """Run downstream pipeline straight from raw detection (skipping ONLY P16 SPATIAL_QC)."""
    exp_dir = out_root / qid / run_name
    raw_dst = exp_dir / "02_detection" / "raw"
    p16_dst = exp_dir / "02_detection" / "p16_spatial_diagnostics"
    shutil.copytree(on_dir / "02_detection" / "raw", raw_dst)
    shutil.copytree(on_dir / "02_detection" / "p16_spatial_diagnostics", p16_dst)

    meta = json.loads((raw_dst / "detection_metadata.json").read_text())
    req_date = str(meta["requested_date"])

    # Feed raw detection directly into tracking loader (Global activation / warmup / missing data intact).
    detected = load_live_tracking_input(raw_dst)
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


def _plot_nwtv_timeseries(out_path: Path, nwtv_df: pd.DataFrame):
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.0))
    for ax, case in zip(axes.flat, ("B01", "B02", "B03", "B04", "B05")):
        cd = nwtv_df[nwtv_df["case"] == case]
        for label, grp in cd.groupby("method_label", sort=False):
            g = grp.sort_values("rd_index")
            ax.plot(g["rd_index"], g["p16_nwtv"], marker="o", ms=3, lw=1.3, label=label)
        ax.axhline(1.5, color="k", ls="--", lw=1.1, label="QC cutoff = 1.5")
        ax.set_title(f"{case}: P16 normalized weighted tile variance")
        ax.set_xlabel("RD frame index")
        ax.set_ylabel("NWTV = Var(tile) / Mean(tile)^2")
        ax.set_ylim(0, min(18, max(5.0, float(cd["p16_nwtv"].quantile(0.95)) * 1.25)))
        ax.grid(alpha=0.25)
    axes.flat[5].axis("off")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    axes.flat[5].legend(handles, labels, loc="center", fontsize=10.5, title="Normalization")
    fig.suptitle("P16 Spatial QC Mechanism: Normalized Weighted Tile Variance Across B01–B05", fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=145)
    plt.close(fig)


def _plot_consolidated_5col(
    out_path: Path, runs_root: Path, out_root: Path, qc_state: str,
    run_name: str, idx: int, case: str, stamp: str,
):
    """Original RD | Z-score | Median/MAD | Basic AHE | Robust CLAHE (seg overlay)."""
    pre = runs_root / run_name / PRE
    rd = np.asarray(np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")[idx], dtype=np.float64)
    val = np.asarray(np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")[idx], dtype=bool)
    qids = [m[0] for m in MATRIX if m[2] == qc_state]
    titles = ["Original RD (±150)", "Z-score (S0)", "Median/MAD (S1)", "Basic AHE (S2)", "Robust CLAHE (E3)"]
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    fig, axes = plt.subplots(1, 5, figsize=(17.0, 3.6))
    axes[0].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap, vmin=-150, vmax=150)
    axes[0].set_title(titles[0], fontsize=9.5)
    axes[0].axis("off")
    for k, qid in enumerate(qids, start=1):
        u = np.load(out_root / qid / run_name / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")[idx]
        axes[k].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap, vmin=-150, vmax=150)
        if u.any():
            axes[k].contour(u.astype(float), levels=[0.5], colors=["lime"], linewidths=1.0)
        axes[k].set_title(f"{titles[k]} [{qid}]\nseg={int(u.sum())} px", fontsize=9.0)
        axes[k].axis("off")
    fig.suptitle(f"{case} | {stamp} UTC — P16 Spatial QC {qc_state} (Segmentation Overlay)", fontsize=12)
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def _plot_pair_on_off(
    out_path: Path, runs_root: Path, out_root: Path,
    q_on: str, q_off: str, label: str, nm: str, np_: dict, lim: float,
    run_name: str, idx: int, case: str, stamp: str,
):
    """2-row direct ON vs OFF comparison across all 10 requested panels."""
    pre = runs_root / run_name / PRE
    rd = np.asarray(np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")[idx], dtype=np.float64)
    val = np.asarray(np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")[idx], dtype=bool)
    z, _, _, _ = _smooth_and_z(rd, val, denoiser="gaussian", normalization_method=nm, normalization_params=np_)
    s16, _ = _scores(z, val, 16, score_mode="abs") if z is not None else (np.zeros((16, 16)), None)
    cmap_rd = plt.get_cmap("coolwarm").copy()
    cmap_rd.set_bad("black")
    cmap_lbl = plt.get_cmap("tab20").copy()
    cmap_lbl.set_bad("black")
    cols = ["RD", "Norm", "P16 act", "Raw P04", "QC P04", "Track In", "Owner", "Union", "Family", "Overlay"]
    fig, axes = plt.subplots(2, 10, figsize=(22.0, 4.9))
    for r_i, (qid, state_lbl) in enumerate([(q_on, "QC ON"), (q_off, "QC OFF")]):
        edir = out_root / qid / run_name
        raw_st = np.load(edir / "02_detection/raw/patch_state_p04.npy", mmap_mode="r")[idx]
        qc_p = edir / "02_detection/qc/patch_state_p04.npy"
        qc_st = np.load(qc_p, mmap_mode="r")[idx] if qc_p.is_file() else raw_st
        tin = np.load(edir / "03_tracking/arrays/tracking_input_activation_p04.npy", mmap_mode="r")[idx]
        own = np.load(edir / "03_tracking/arrays/track_ownership_masks.npy", mmap_mode="r")[idx]
        u = np.load(edir / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")[idx]
        fams = load_family_masks(edir / "07_segmentation/arrays/family_pixel_masks.npz")
        flbl = np.zeros((256, 256), dtype=np.int32)
        for fi, fk in enumerate(sorted(fams), start=1):
            flbl[fams[fk][idx]] = fi

        axes[r_i, 0].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap_rd, vmin=-150, vmax=150)
        axes[r_i, 0].set_ylabel(f"{qid}\n{state_lbl}", fontsize=9.5, fontweight="bold")
        axes[r_i, 1].imshow(z if z is not None else np.zeros_like(rd), origin="lower", cmap=cmap_rd, vmin=-lim, vmax=lim)
        axes[r_i, 2].imshow(s16, origin="lower", cmap="viridis")
        axes[r_i, 3].imshow(raw_st == 1, origin="lower", cmap="gray", vmin=0, vmax=1)
        axes[r_i, 4].imshow(qc_st == 1, origin="lower", cmap="gray", vmin=0, vmax=1)
        axes[r_i, 5].imshow(tin, origin="lower", cmap="gray", vmin=0, vmax=1)
        axes[r_i, 6].imshow(np.where(own > 0, own, np.nan), origin="lower", cmap=cmap_lbl, interpolation="nearest")
        axes[r_i, 7].imshow(u, origin="lower", cmap="gray", vmin=0, vmax=1)
        axes[r_i, 8].imshow(np.where(flbl > 0, flbl, np.nan), origin="lower", cmap=cmap_lbl, interpolation="nearest")
        axes[r_i, 9].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap_rd, vmin=-150, vmax=150)
        if u.any():
            axes[r_i, 9].contour(u.astype(float), levels=[0.5], colors=["lime"], linewidths=0.9)
        if r_i == 0:
            for c_i, cname in enumerate(cols):
                axes[r_i, c_i].set_title(cname, fontsize=9)
        axes[r_i, 7].set_xlabel(f"{int(u.sum())} px", fontsize=8)
        for ax in axes[r_i]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle(f"{case} | {stamp} UTC — {label}: QC-ON ({q_on}) vs QC-OFF ({q_off})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=130)
    plt.close(fig)


def _make_qcoff_gif(out_path: Path, runs_root: Path, out_root: Path, run_name: str, indices: np.ndarray, case: str):
    pre = runs_root / run_name / PRE
    rd_all = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val_all = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
    man = pd.read_csv(pre / "01_rd_manifest.csv")
    times = pd.to_datetime(man.end_time, utc=True)
    qids = ["Q1", "Q3", "Q5", "Q7"]
    lbls = ["Q1 (S0 OFF)", "Q3 (S1 OFF)", "Q5 (S2 OFF)", "Q7 (E3 OFF)"]
    unions = {q: np.load(out_root / q / run_name / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
              for q in qids}
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.6))
    i0 = int(indices[0])
    imgs = [axes[0].imshow(np.where(val_all[i0], rd_all[i0], np.nan), origin="lower", cmap=cmap, vmin=-150, vmax=150)]
    axes[0].set_title("Original RD", fontsize=9.5)
    axes[0].axis("off")
    for k, lbl in enumerate(lbls, start=1):
        imgs.append(axes[k].imshow(unions[qids[k - 1]][i0], origin="lower", cmap="gray", vmin=0, vmax=1))
        axes[k].set_title(lbl, fontsize=9.5)
        axes[k].axis("off")
    supt = fig.suptitle("", fontsize=11)
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])

    def update(t):
        ii = int(indices[t])
        imgs[0].set_array(np.where(val_all[ii], rd_all[ii], np.nan))
        parts = []
        for k, q in enumerate(qids, start=1):
            u = unions[q][ii]
            imgs[k].set_array(u)
            parts.append(f"{q}={int(u.sum())}")
        supt.set_text(f"{case} (QC-OFF) | {times.iloc[ii].strftime('%Y-%m-%d %H:%M')} UTC | idx={ii} | " + " ".join(parts))
        return (*imgs, supt)

    FuncAnimation(fig, update, frames=len(indices), interval=550, blit=False).save(out_path, writer=PillowWriter(fps=2))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--simple-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    figs = out / "figures"
    figs.mkdir()

    # Step 1: Copy verified QC-ON outputs and run QC-OFF counterparts
    parity_rows, run_rows = [], []
    for q_on, q_off, src_label in PAIRS:
        for r in RUNS:
            shutil.copytree(args.simple_dir / src_label / r, out / q_on / r)
            info = _run_qc_off(q_off, out / q_on / r, r, out)
            # Raw parity check within ON/OFF pair
            st_eq = bool(np.array_equal(
                np.load(out / q_on / r / "02_detection/raw/patch_state_p04.npy"),
                np.load(out / q_off / r / "02_detection/raw/patch_state_p04.npy"),
            ))
            lb_eq = bool(np.array_equal(
                np.load(out / q_on / r / "02_detection/raw/patch_component_labels.npy"),
                np.load(out / q_off / r / "02_detection/raw/patch_component_labels.npy"),
            ))
            csv_eq = (
                (out / q_on / r / "02_detection/raw/frame_detection_summary.csv").read_text()
                == (out / q_off / r / "02_detection/raw/frame_detection_summary.csv").read_text()
            )
            parity_rows.append({
                "pair": f"{q_on}/{q_off}", "method": src_label, "run": r,
                "raw_patch_state_equal": st_eq, "raw_labels_equal": lb_eq, "raw_summary_equal": csv_eq,
            })
            run_rows.append({"qid": q_off, "method": src_label, "qc": "OFF", "run": r, **info})
            print(f"[{q_on}/{q_off} {src_label}] {r}: raw_eq={st_eq & lb_eq & csv_eq} "
                  f"OFF(tracks={info['tracks']}, adm={info['admitted']}, seg_px={info['seg_px']})", flush=True)

    pd.DataFrame(parity_rows).to_csv(out / "q_pair_raw_parity.csv", index=False)
    pd.DataFrame(run_rows).to_csv(out / "q_off_run_summary.csv", index=False)

    # Step 2: Benchmark metrics + P16 NWTV mechanism table
    case_rows, nwtv_rows, b03_rows = [], [], []
    geom_cache = {r: _load_geometry(args.runs / r / PRE) for r in RUNS}
    for case, r, start, end in CASES:
        pre = args.runs / r / PRE
        man = pd.read_csv(pre / "01_rd_manifest.csv")
        times = pd.to_datetime(man.end_time, utc=True)
        indices = np.flatnonzero(
            (times.dt.floor("min") >= pd.Timestamp(start, tz="UTC"))
            & (times.dt.floor("min") <= pd.Timestamp(end, tz="UTC"))
        )
        q0_u = np.load(out / "Q0" / r / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
        q0_win = np.stack([q0_u[int(i)] for i in indices])
        rd_all = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        val_all = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
        geom = geom_cache[r]

        for qid, mlabel, qc_state, nm, np_, _ in MATRIX:
            edir = out / qid / r
            raw_st = np.load(edir / "02_detection/raw/patch_state_p04.npy", mmap_mode="r")
            qc_p = edir / "02_detection/qc/patch_state_p04.npy"
            qc_st = np.load(qc_p, mmap_mode="r") if qc_p.is_file() else raw_st
            qc_df_p = edir / "02_detection/qc/frame_detection_summary.csv"
            qc_df = pd.read_csv(qc_df_p if qc_df_p.is_file() else (edir / "02_detection/raw/frame_detection_summary.csv"))
            p16_df = pd.read_csv(edir / "02_detection/p16_spatial_diagnostics/p16_spatial_metrics.csv")
            tin = np.load(edir / "03_tracking/arrays/tracking_input_activation_p04.npy", mmap_mode="r")
            u_arr = np.load(edir / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
            fams = load_family_masks(edir / "07_segmentation/arrays/family_pixel_masks.npz")
            u_win = np.stack([u_arr[int(i)] for i in indices])
            win_fams = sorted(fk.removeprefix("mask_") for fk, fm in fams.items() if any(fm[int(i)].any() for i in indices))
            n_qc_fail = int(sum(str(qc_df.iloc[int(i)]["status"]) == "SPATIAL_QC" for i in indices)) if qc_state == "ON" else 0
            n_glob_fail = int(sum(str(qc_df.iloc[int(i)]["status"]) == "GLOBAL_ACTIVATION" for i in indices))

            case_rows.append({
                "case": case, "qid": qid, "method": mlabel, "qc": qc_state,
                "n_frames": len(indices), "p16_qc_rejected": n_qc_fail,
                "global_act_rejected": n_glob_fail,
                "raw_active_p04_sum": int(sum((raw_st[int(i)] == 1).sum() for i in indices)),
                "qc_surviving_p04_sum": int(sum((qc_st[int(i)] == 1).sum() for i in indices)),
                "actual_tracking_input_sum": int(sum(tin[int(i)].sum() for i in indices)),
                "active_seg_frames": int(sum(u_arr[int(i)].any() for i in indices)),
                "seg_union_px_sum": int(u_win.sum()),
                "n_active_families": len(win_fams),
                "active_families": ";".join(win_fams),
                "union_iou_vs_q0": _iou(u_win, q0_win),
            })
            if qc_state == "ON":
                # Record P16 mechanism metrics once per method (same raw input for ON and OFF)
                p16_map = p16_df.set_index("pair_index")
                for i in indices:
                    ii = int(i)
                    pi = int(man.iloc[ii].pair_index)
                    if pi in p16_map.index:
                        pr = p16_map.loc[pi]
                        nwtv_rows.append({
                            "case": case, "method_label": mlabel, "rd_index": ii, "pair_index": pi,
                            "p16_nwtv": float(pr["p16_normalized_weighted_tile_variance"]),
                            "p16_active_frac": float(pr["p16_active_fraction"]),
                            "p16_mean_tile_excess": float(pr["p16_mean_tile_excess"]),
                            "qc_rejected_at_1p5": bool(str(qc_df.iloc[ii]["status"]) == "SPATIAL_QC"),
                        })
            if case == "B03" and qc_state == "OFF":
                for idx_b, st_b in [(114, "09:54"), (116, "10:54"), (117, "11:24")]:
                    roi = _b03_roi_counts(
                        tin[idx_b].astype(np.int8),
                        np.asarray(rd_all[idx_b], dtype=np.float64),
                        np.asarray(val_all[idx_b], dtype=bool),
                        geom["patch_pa"], geom["patch_rad"], geom["patch_x"], geom["patch_y"],
                    )
                    b03_rows.append({"qid": qid, "method": mlabel, "stamp": st_b, "rd_index": idx_b, **roi})

        _make_qcoff_gif(figs / f"{case}_QCOFF_temporal.gif", args.runs, out, r, indices, case)

    cdf = pd.DataFrame(case_rows)
    cdf.to_csv(out / "qc_ablation_case_summary.csv", index=False)
    ndf = pd.DataFrame(nwtv_rows)
    ndf.to_csv(out / "p16_nwtv_mechanism.csv", index=False)
    pd.DataFrame(b03_rows).to_csv(out / "qcoff_b03_track_in_roi.csv", index=False)

    # Step 3: Figures
    _plot_nwtv_timeseries(figs / "p16_nwtv_timeseries.png", ndf)
    for case, r, idx, stamp in REPS:
        tag = f"{case}_{stamp.replace('-', '').replace(':', '').replace(' ', '_')}"
        _plot_consolidated_5col(figs / f"consolidated_QCON_{tag}.png", args.runs, out, "ON", r, idx, case, stamp)
        _plot_consolidated_5col(figs / f"consolidated_QCOFF_{tag}.png", args.runs, out, "OFF", r, idx, case, stamp)
        for q_on, q_off, lbl in PAIRS:
            m_info = next(m for m in MATRIX if m[0] == q_on)
            if case in ("B02", "B03", "B05") or (case == "B01" and lbl in ("S0", "S2", "E3")):
                _plot_pair_on_off(
                    figs / f"pair_{lbl}_{tag}.png", args.runs, out, q_on, q_off,
                    lbl, m_info[3], m_info[4], m_info[5], r, idx, case, stamp,
                )

    print("=== QC ABLATION CASE SUMMARY ===")
    print(cdf.to_string(index=False))
    print("\n=== P16 NWTV MEDIANS ===")
    print(ndf.groupby(["case", "method_label"])["p16_nwtv"].agg(["median", "min", "max"]).to_string())
    print("Saved QC ablation results to", out)


if __name__ == "__main__":
    main()
