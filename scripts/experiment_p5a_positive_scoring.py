"""P5-A: Controlled positive-only scoring experiment (A0-A3) and B05 bridge analysis.

Reuses verified E0 (A0: N0+abs) and E1 (A2: C1+abs) from p3_p4_full_pipeline_001.
Runs A1 (N0+positive) and A3 (C1+positive) through the full causal pipeline
with consistent score_mode semantics in detection, P16 QC, and tracking.
Segmentation keeps the signed baseline N0 signal criterion (> 0.0).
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
from scipy.ndimage import label

from cme_pipeline.core.sparse_masks import load_family_masks, save_sparse_masks
from cme_pipeline.orchestration.standard_recovery_parent import identity_masks
from cme_pipeline.stages.association.identity import IdentityAssociationStage
from cme_pipeline.stages.detection.detection import (
    CONNECTIVITY_8,
    SCALES,
    _pure_hierarchy,
    _scores,
    _smooth_and_z,
    run_detection,
)
from cme_pipeline.stages.detection.p16_qc_tracking_input import run as apply_spatial_qc
from cme_pipeline.stages.detection.p16_spatial_diagnostics import run as compute_p16_metrics
from cme_pipeline.stages.filtering.birth_filter import BirthFilterStage
from cme_pipeline.stages.filtering.pre_tracking_component_size import filter_small_components
from cme_pipeline.stages.filtering.size_filter import SizeFilterStage
from cme_pipeline.stages.segmentation.segmentation import IslandFirstSegmentationStage
from cme_pipeline.stages.tracking.adapter import adapt_tracking_output
from cme_pipeline.stages.tracking.live_tracking_input import load_live_tracking_input
from cme_pipeline.stages.tracking.registry import get_tracking_stage
from scripts.experiment_p3_p4_full_pipeline import (
    CASES,
    PRE,
    RUNS,
    _ctx,
    _iou,
    _make_cfg,
)
from scripts.experiment_p2_detection import _b03_roi_counts, _load_geometry

MATRIX = [
    ("A0", "N0", "global_zscore", {}, "abs", "E0"),
    ("A1", "N0", "global_zscore", {}, "positive", None),
    ("A2", "C1", "clipped_global_zscore", {"percentile": 99.5}, "abs", "E1"),
    ("A3", "C1", "clipped_global_zscore", {"percentile": 99.5}, "positive", None),
]


def _link_or_copy_existing(src: Path, dst: Path):
    if dst.exists():
        raise FileExistsError(dst)
    shutil.copytree(src, dst)


def _baseline_kwargs(run_dir: Path) -> dict:
    meta = json.loads((run_dir / "02_detection/data/raw/detection_metadata.json").read_text())
    kw = dict(
        denoiser=meta["denoiser"],
        requested_date=str(meta["requested_date"]),
        qc_max_active_fraction=meta["qc_max_active_fraction"],
        t24_mad_multiplier=meta["t24_mad_multiplier"],
        floor_mode=meta["floor_mode"],
        outer_floor_inner_px=meta["outer_floor_inner_px"],
        outer_floor_outer_px=meta["outer_floor_outer_px"],
        absolute_p04_floor=meta["absolute_p04_floor"],
    )
    if meta.get("evaluation_start_date") is not None:
        kw["evaluation_start_date"] = str(meta["evaluation_start_date"])
    return kw


def _run_positive_pipeline(
    aid: str, norm_method: str, norm_params: dict, score_mode: str,
    runs_root: Path, run_name: str, out_root: Path,
) -> dict:
    run_dir = runs_root / run_name
    pre = run_dir / PRE
    exp_dir = out_root / aid / run_name
    raw_dir = exp_dir / "02_detection" / "raw"
    raw_dir.parent.mkdir(parents=True, exist_ok=False)
    kw = _baseline_kwargs(run_dir)
    req_date = str(kw["requested_date"])

    # Stage 02.1/02.2: Full causal detection with regenerated positive-only warmup history
    run_detection(
        pre, output_dir=raw_dir, score_mode=score_mode,
        normalization_method=norm_method, normalization_params=norm_params, **kw,
    )
    # Warmup threshold/floor audit (read-only)
    summ = pd.read_csv(raw_dir / "frame_detection_summary.csv")
    valid_eval = summ[summ["status"] == "VALID"]
    floor_bound_n = int(valid_eval["floor_bound_p04"].astype(str).str.lower().eq("true").sum())

    # Stage 02.3/02.4: P16 spatial QC (uses score_mode from detection_metadata.json)
    p16_dir = exp_dir / "02_detection" / "p16_spatial_diagnostics"
    compute_p16_metrics(raw_dir, p16_dir, date=req_date, visualize="off")
    qc_dir = exp_dir / "02_detection" / "qc"
    apply_spatial_qc(raw_dir, p16_dir / "p16_spatial_metrics.csv", qc_dir, date=req_date, cutoff=1.5)

    # Stage 03: Tracking with consistent score_mode + separate segmentation_signal
    detected = load_live_tracking_input(qc_dir)
    detected = filter_small_components(detected, min_component_patches=8)
    assert detected.dataset_metadata["score_mode"] == score_mode
    cfg = _make_cfg(req_date, exp_dir)
    tracker = get_tracking_stage("a5b_nr2")
    tracked = tracker.run(detected, cfg, _ctx(cfg, "03_tracking"))

    tr_arr = exp_dir / "03_tracking" / "arrays"
    tr_tbl = exp_dir / "03_tracking" / "tables"
    tr_arr.mkdir(parents=True, exist_ok=True)
    tr_tbl.mkdir(parents=True, exist_ok=True)
    np.save(tr_arr / "track_ownership_masks.npy", tracked.track_ownership_masks)
    np.save(tr_arr / "tracking_input_activation_p04.npy", detected.patch_activation_grid4)
    np.save(tr_arr / "tracking_input_component_labels.npy", detected.raw_component_labels)
    tracked.track_states_df.to_csv(tr_tbl / "live_tracking_states.csv", index=False)
    tracked.manifest_df.to_csv(tr_tbl / "live_observation_manifest.csv", index=False)

    # Stage 04-07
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
        "exp_id": aid, "run": run_name, "norm_method": norm_method, "score_mode": score_mode,
        "valid_t24_p04_med": float(valid_eval["T24_p04"].median()),
        "valid_eff_thr_med": float(valid_eval["effective_threshold_p04"].median()),
        "floor_bound_frames": floor_bound_n,
        "n_tracks": int(tracked.total_tracks),
        "n_admitted_families": len(size.admitted_family_ids),
        "total_seg_px": int(seg.final_pixel_segmentation_union.sum()),
    }


def _b05_bridge_analysis(runs_root: Path, out_root: Path, geom_b05: dict) -> tuple[list[dict], dict]:
    """Analyze P16/P08/P04 negative-only bridges for B05 (05:24, 06:54, 08:54)."""
    run_name = "colleague_20101212_verify"
    pre = runs_root / run_name / PRE
    rd_all = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val_all = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
    north_roi = (geom_b05["patch_pa"] >= 25.0) & (geom_b05["patch_pa"] <= 60.0) & (geom_b05["patch_rad"] >= 24.0) & (geom_b05["patch_rad"] <= 80.0)
    south_roi = (geom_b05["patch_pa"] >= 90.0) & (geom_b05["patch_pa"] <= 150.0) & (geom_b05["patch_rad"] >= 24.0) & (geom_b05["patch_rad"] <= 95.0)

    rows = []
    cache_figs = {}
    for pair_id, norm_label, nm, np_, abs_id, pos_id in [
        ("N0", "N0", "global_zscore", {}, "A0", "A1"),
        ("C1", "C1", "clipped_global_zscore", {"percentile": 99.5}, "A2", "A3"),
    ]:
        s_abs = pd.read_csv(out_root / abs_id / run_name / "02_detection/raw/frame_detection_summary.csv")
        s_pos = pd.read_csv(out_root / pos_id / run_name / "02_detection/raw/frame_detection_summary.csv")
        st_abs = np.load(out_root / abs_id / run_name / "02_detection/raw/patch_state_p04.npy", mmap_mode="r")
        st_pos = np.load(out_root / pos_id / run_name / "02_detection/raw/patch_state_p04.npy", mmap_mode="r")
        for idx, stamp in [(66, "05:24"), (69, "06:54"), (73, "08:54")]:
            rd = np.asarray(rd_all[idx], dtype=np.float64)
            val = np.asarray(val_all[idx], dtype=bool)
            z, _, _, _ = _smooth_and_z(rd, val, denoiser="gaussian", normalization_method=nm, normalization_params=np_)
            pos_sc, acc4 = _scores(z, val, 4, score_mode="positive")
            neg_sc, _ = _scores(-z, val, 4, score_mode="positive")
            thr_abs = float(s_abs.iloc[idx]["effective_threshold_p04"])
            thr_pos = float(s_pos.iloc[idx]["effective_threshold_p04"])

            act_abs = st_abs[idx] == 1
            act_pos = st_pos[idx] == 1
            neg_only = act_abs & ~act_pos & (neg_sc > thr_abs)
            mixed = act_abs & (pos_sc > thr_abs) & (neg_sc > thr_abs)
            pure_pos = act_abs & (pos_sc > thr_abs) & ~(neg_sc > thr_abs)

            # Connectivity check: abs vs abs_without_neg_only vs positive-only
            def _sep_flag(mask):
                lbl, nc = label(mask, structure=CONNECTIVITY_8)
                nid = set(np.unique(lbl[mask & north_roi]).tolist())
                sid = set(np.unique(lbl[mask & south_roi]).tolist())
                return nc, bool(nid & sid), bool(nid and sid and not (nid & sid))

            nc_abs, sh_abs, sp_abs = _sep_flag(act_abs)
            nc_rm, sh_rm, sp_rm = _sep_flag(act_abs & ~neg_only)
            nc_pos, sh_pos, sp_pos = _sep_flag(act_pos)
            rows.append({
                "norm": norm_label, "stamp": stamp, "rd_index": idx,
                "thr_abs": thr_abs, "thr_pos": thr_pos,
                "n_act_abs": int(act_abs.sum()), "n_act_pos": int(act_pos.sum()),
                "n_pure_pos": int(pure_pos.sum()), "n_mixed_sign": int(mixed.sum()),
                "n_neg_only_removed": int(neg_only.sum()),
                "abs_comps": nc_abs, "abs_shared": sh_abs, "abs_separate": sp_abs,
                "rm_neg_only_comps": nc_rm, "rm_neg_only_separate": sp_rm,
                "pos_comps": nc_pos, "pos_shared": sh_pos, "pos_separate": sp_pos,
            })
            if pair_id == "N0" and idx == 69:
                cache_figs["N0_0654"] = dict(
                    rd=np.where(val, rd, np.nan), pos_sc=pos_sc, neg_sc=neg_sc,
                    act_abs=act_abs, act_pos=act_pos, neg_only=neg_only, mixed=mixed,
                    pure_pos=pure_pos,
                )
    return rows, cache_figs


def _plot_b05_8panel(out_path: Path, out_root: Path, info: dict):
    run_name = "colleague_20101212_verify"
    idx = 69
    own_a0 = np.load(out_root / "A0" / run_name / "03_tracking/arrays/track_ownership_masks.npy", mmap_mode="r")[idx]
    own_a1 = np.load(out_root / "A1" / run_name / "03_tracking/arrays/track_ownership_masks.npy", mmap_mode="r")[idx]
    fams_a0 = load_family_masks(out_root / "A0" / run_name / "07_segmentation/arrays/family_pixel_masks.npz")
    fams_a1 = load_family_masks(out_root / "A1" / run_name / "07_segmentation/arrays/family_pixel_masks.npz")

    def _fam_lbl(fams):
        arr = np.zeros((256, 256), dtype=np.int32)
        for k, fk in enumerate(sorted(fams), start=1):
            arr[fams[fk][idx]] = k
        return np.where(arr > 0, arr, np.nan)

    cmap_rd = plt.get_cmap("coolwarm").copy()
    cmap_rd.set_bad("black")
    cmap_lbl = plt.get_cmap("tab20").copy()
    cmap_lbl.set_bad("black")

    bridge = np.zeros((64, 64, 3), dtype=float)
    bridge[info["pure_pos"]] = [0.2, 0.85, 0.3]   # green = pure positive
    bridge[info["mixed"]] = [1.0, 0.85, 0.1]      # yellow = mixed sign
    bridge[info["neg_only"]] = [1.0, 0.2, 0.2]    # red = negative-only bridge

    fig, axes = plt.subplots(2, 4, figsize=(15.5, 7.6))
    axes[0, 0].imshow(info["rd"], origin="lower", cmap=cmap_rd, vmin=-150, vmax=150)
    axes[0, 0].set_title("1. Original RD (±150 DN/s)")
    axes[0, 1].imshow(info["pos_sc"], origin="lower", cmap="magma", vmin=0, vmax=5)
    axes[0, 1].set_title("2. Positive P04 score")
    axes[0, 2].imshow(info["neg_sc"], origin="lower", cmap="viridis", vmin=0, vmax=5)
    axes[0, 2].set_title("3. Negative P04 score")
    axes[0, 3].imshow(info["act_abs"], origin="lower", cmap="gray", vmin=0, vmax=1)
    axes[0, 3].set_title(f"4. A0 abs det ({int(info['act_abs'].sum())} px)")

    axes[1, 0].imshow(info["act_pos"], origin="lower", cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title(f"5. A1 pos det ({int(info['act_pos'].sum())} px)")
    axes[1, 1].imshow(bridge, origin="lower", interpolation="nearest")
    axes[1, 1].set_title(f"6. Bridges (G=pos, Y=mix, R=neg:{int(info['neg_only'].sum())})")
    # Side-by-side ownership A0 | A1
    own_pair = np.hstack([np.where(own_a0 > 0, own_a0, np.nan), np.where(own_a1 > 0, own_a1, np.nan)])
    axes[1, 2].imshow(own_pair, origin="lower", cmap=cmap_lbl, interpolation="nearest")
    axes[1, 2].axvline(63.5, color="white", lw=1.0)
    axes[1, 2].set_title("7. Ownership: A0 (L) | A1 (R)")
    # Side-by-side family seg A0 | A1
    fam_pair = np.hstack([_fam_lbl(fams_a0), _fam_lbl(fams_a1)])
    axes[1, 3].imshow(fam_pair, origin="lower", cmap=cmap_lbl, interpolation="nearest")
    axes[1, 3].axvline(255.5, color="white", lw=1.0)
    axes[1, 3].set_title("8. Family seg: A0 (L) | A1 (R)")

    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("P5-A B05 Connectivity Bridge Analysis | 2010-12-12 06:54 UTC (N0: A0 abs vs A1 positive)", fontsize=12.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _make_gif(out_path: Path, runs_root: Path, out_root: Path, run_name: str, indices: np.ndarray, case: str):
    pre = runs_root / run_name / PRE
    rd_all = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val_all = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
    man = pd.read_csv(pre / "01_rd_manifest.csv")
    times = pd.to_datetime(man.end_time, utc=True)
    unions = {aid: np.load(out_root / aid / run_name / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
              for aid, *_ in MATRIX}
    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.6))
    i0 = int(indices[0])
    imgs = [axes[0].imshow(np.where(val_all[i0], rd_all[i0], np.nan), origin="lower", cmap=cmap, vmin=-150, vmax=150)]
    axes[0].set_title("RD (±150 DN/s)", fontsize=9.5)
    axes[0].axis("off")
    labels_t = ["A0 (N0 abs)", "A1 (N0 pos)", "A2 (C1 abs)", "A3 (C1 pos)"]
    for k, ((aid, *_), lbl) in enumerate(zip(MATRIX, labels_t), start=1):
        imgs.append(axes[k].imshow(unions[aid][i0], origin="lower", cmap="gray", vmin=0, vmax=1))
        axes[k].set_title(lbl, fontsize=9.5)
        axes[k].axis("off")
    supt = fig.suptitle("", fontsize=11)
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])

    def update(t):
        ii = int(indices[t])
        imgs[0].set_array(np.where(val_all[ii], rd_all[ii], np.nan))
        parts = [f"{aid}={int(unions[aid][ii].sum())}" for aid, *_ in MATRIX]
        for k, (aid, *_) in enumerate(MATRIX, start=1):
            imgs[k].set_array(unions[aid][ii])
        supt.set_text(f"{case} (P5-A) | {times.iloc[ii].strftime('%Y-%m-%d %H:%M')} UTC | idx={ii} | " + " ".join(parts))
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
    (out / "figures").mkdir()

    # Step 1: Copy verified A0/A2 from P3/P4; run A1/A3 with full regenerated causal history
    run_rows = []
    for aid, mid, nm, np_, sm, reuse in MATRIX:
        for run_name in RUNS:
            if reuse is not None:
                _link_or_copy_existing(args.p34_dir / reuse / run_name, out / aid / run_name)
                summ = pd.read_csv(out / aid / run_name / "02_detection/raw/frame_detection_summary.csv")
                ve = summ[summ["status"] == "VALID"]
                seg_u = np.load(out / aid / run_name / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
                adm = json.loads((out / aid / run_name / "05_filtering/admitted_families.json").read_text())["family_ids"]
                run_rows.append({
                    "exp_id": aid, "run": run_name, "norm_method": nm, "score_mode": sm,
                    "reused_from": reuse,
                    "valid_t24_p04_med": float(ve["T24_p04"].median()),
                    "valid_eff_thr_med": float(ve["effective_threshold_p04"].median()),
                    "floor_bound_frames": int(ve["floor_bound_p04"].astype(str).str.lower().eq("true").sum()),
                    "n_admitted_families": len(adm),
                    "total_seg_px": int(seg_u.sum()),
                })
                print(f"[{aid}/{mid}/{sm}] {run_name}: reused {reuse} (seg_px={int(seg_u.sum())})", flush=True)
            else:
                info = _run_positive_pipeline(aid, nm, np_, sm, args.runs, run_name, out)
                info["reused_from"] = ""
                run_rows.append(info)
                print(f"[{aid}/{mid}/{sm}] {run_name}: tracks={info['n_tracks']} "
                      f"admitted={info['n_admitted_families']} seg_px={info['total_seg_px']}", flush=True)
    pd.DataFrame(run_rows).to_csv(out / "p5a_run_summary.csv", index=False)

    # Step 2: Benchmark comparison across B01-B05
    case_rows = []
    b03_roi_rows = []
    b02_b03_tracks = []
    geom_cache = {r: _load_geometry(args.runs / r / PRE) for r in RUNS}

    for case, run_name, start, end in CASES:
        pre = args.runs / run_name / PRE
        man = pd.read_csv(pre / "01_rd_manifest.csv")
        times = pd.to_datetime(man.end_time, utc=True)
        indices = np.flatnonzero(
            (times.dt.floor("min") >= pd.Timestamp(start, tz="UTC"))
            & (times.dt.floor("min") <= pd.Timestamp(end, tz="UTC"))
        )
        a0_u = np.load(out / "A0" / run_name / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
        a0_win = np.stack([a0_u[int(i)] for i in indices])
        rd_all = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
        val_all = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
        geom = geom_cache[run_name]

        for aid, mid, nm, np_, sm, _ in MATRIX:
            edir = out / aid / run_name
            raw_st = np.load(edir / "02_detection/raw/patch_state_p04.npy", mmap_mode="r")
            qc_st = np.load(edir / "02_detection/qc/patch_state_p04.npy", mmap_mode="r")
            qc_df = pd.read_csv(edir / "02_detection/qc/frame_detection_summary.csv")
            tin = np.load(edir / "03_tracking/arrays/tracking_input_activation_p04.npy", mmap_mode="r")
            u_arr = np.load(edir / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
            fams = load_family_masks(edir / "07_segmentation/arrays/family_pixel_masks.npz")
            u_win = np.stack([u_arr[int(i)] for i in indices])
            win_fams = sorted(fk.removeprefix("mask_") for fk, fm in fams.items() if any(fm[int(i)].any() for i in indices))
            case_rows.append({
                "case": case, "exp_id": aid, "method_id": mid, "score_mode": sm,
                "n_frames": len(indices),
                "n_spatial_qc_fail": int(sum(str(qc_df.iloc[int(i)]["status"]) == "SPATIAL_QC" for i in indices)),
                "raw_active_p04_sum": int(sum((raw_st[int(i)] == 1).sum() for i in indices)),
                "qc_surviving_p04_sum": int(sum((qc_st[int(i)] == 1).sum() for i in indices)),
                "actual_tracking_input_sum": int(sum(tin[int(i)].sum() for i in indices)),
                "active_seg_frames": int(sum(u_arr[int(i)].any() for i in indices)),
                "seg_union_px_sum": int(u_win.sum()),
                "n_active_families": len(win_fams),
                "active_families": ";".join(win_fams),
                "union_iou_vs_a0": _iou(u_win, a0_win),
            })
            if case == "B03":
                for idx_b, stamp_b in [(114, "09:54"), (116, "10:54"), (117, "11:24")]:
                    roi = _b03_roi_counts(
                        raw_st[idx_b], np.asarray(rd_all[idx_b], dtype=np.float64),
                        np.asarray(val_all[idx_b], dtype=bool),
                        geom["patch_pa"], geom["patch_rad"], geom["patch_x"], geom["patch_y"],
                    )
                    b03_roi_rows.append({"exp_id": aid, "method_id": mid, "score_mode": sm,
                                         "stamp": stamp_b, "rd_index": idx_b, **roi})
        if case in ("B02", "B03", "B05"):
            _make_gif(out / "figures" / f"{case}_P5A_temporal.gif", args.runs, out, run_name, indices, case)

    # Trace B02-to-B03 continuation for A0-A3
    for aid, mid, nm, np_, sm, _ in MATRIX:
        rname = "colleague_20091216_verify"
        df = pd.read_csv(out / aid / rname / "05_filtering/tables/04_full_day_family_summary.csv")
        adm = json.loads((out / aid / rname / "05_filtering/admitted_families.json").read_text())["family_ids"]
        for _, row in df[df["family_id"].isin(adm)].iterrows():
            b02_b03_tracks.append({
                "exp_id": aid, "method_id": mid, "score_mode": sm,
                "family_id": row["family_id"],
                "size_qualified_pairs": row["size_qualified_pairs"],
                "longest_consecutive": row["longest_consecutive_size_qualified"],
            })

    sdf = pd.DataFrame(case_rows)
    sdf.to_csv(out / "p5a_case_summary.csv", index=False)
    pd.DataFrame(b03_roi_rows).to_csv(out / "p5a_b03_roi_breakdown.csv", index=False)
    pd.DataFrame(b02_b03_tracks).to_csv(out / "p5a_b02_b03_continuation.csv", index=False)

    # Step 3: B05 Bridge Analysis + Dedicated 8-panel figure
    bridge_rows, cache_figs = _b05_bridge_analysis(args.runs, out, geom_cache["colleague_20101212_verify"])
    pd.DataFrame(bridge_rows).to_csv(out / "p5a_b05_bridge_analysis.csv", index=False)
    _plot_b05_8panel(out / "figures" / "B05_bridge_analysis_0654.png", out, cache_figs["N0_0654"])

    print(sdf.to_string(index=False))
    print("\n=== B05 BRIDGE ANALYSIS ===")
    print(pd.DataFrame(bridge_rows).to_string(index=False))
    print("Saved P5-A results to", out)


if __name__ == "__main__":
    main()
