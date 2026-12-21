"""P3/P4 Full-Pipeline Evaluation of E0 (N0), E1 (C1), E2 (N1), E3 (N3R6).

Reuses archived preprocessed RD (read-only) and P2-B / P2-B2 raw detection outputs.
Audits actual tracking-input patches (post min_component_patches=8 gate), verifies
exact E0 full-pipeline parity against archived baseline runs, evaluates B01-B05,
and generates full stage comparison figures and temporal animations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np
import pandas as pd

from cme_pipeline.core.config import PipelineConfig
from cme_pipeline.core.context import PipelineContext
from cme_pipeline.core.sparse_masks import load_family_masks, save_sparse_masks
from cme_pipeline.stages.association.identity import IdentityAssociationStage
from cme_pipeline.stages.detection.detection import _smooth_and_z
from cme_pipeline.stages.detection.p16_qc_tracking_input import run as apply_spatial_qc
from cme_pipeline.stages.detection.p16_spatial_diagnostics import run as compute_p16_metrics
from cme_pipeline.stages.filtering.birth_filter import BirthFilterStage
from cme_pipeline.stages.filtering.pre_tracking_component_size import filter_small_components
from cme_pipeline.stages.filtering.size_filter import SizeFilterStage
from cme_pipeline.orchestration.standard_recovery_parent import identity_masks
from cme_pipeline.stages.segmentation.segmentation import IslandFirstSegmentationStage
from cme_pipeline.stages.tracking.adapter import adapt_tracking_output
from cme_pipeline.stages.tracking.live_tracking_input import load_live_tracking_input
from cme_pipeline.stages.tracking.registry import get_tracking_stage

CASES = [
    ("B01", "colleague_20091216_verify", "2009-12-15 00:24", "2009-12-15 06:24"),
    ("B02", "colleague_20091216_verify", "2009-12-16 02:54", "2009-12-16 06:54"),
    ("B03", "colleague_20091216_verify", "2009-12-16 08:24", "2009-12-16 16:24"),
    ("B04", "colleague_20091216_17_verify", "2009-12-16 22:54", "2009-12-17 01:54"),
    ("B05", "colleague_20101212_verify", "2010-12-12 04:39", "2010-12-12 10:00"),
]
RUNS = sorted({c[1] for c in CASES})
PRE = Path("01_preprocessing/data/acquisition/preprocessed")

EXPERIMENTS = [
    ("E0", "N0", "P2B/N0", "global_zscore", {}),
    ("E1", "C1", "P2B/C1", "clipped_global_zscore", {"percentile": 99.5}),
    ("E2", "N1", "P2B/N1", "global_median_mad", {}),
    ("E3", "N3R6", "P2B2_bounded_cdf/N3R6", "robust_masked_signed_clahe",
     {"tile": 32, "clip_limit": 0.01, "bins": 256, "range_mad_k": 6.0}),
]


def _make_cfg(requested_date: str, root: Path) -> PipelineConfig:
    cfg = PipelineConfig()
    cfg.repo_root = str(root.parent)
    cfg.output_base_dir = root.name
    cfg.date_str = int(requested_date)
    cfg.detection.method = "d4"
    cfg.detection.denoiser = "gaussian"
    cfg.tracking.method = "a5b_nr2"
    cfg.tracking.parameters = {
        "max_missed_frames": 1,
        "terminate_on_qc": True,
        "outward_gate_enabled": True,
        "outward_gate_tolerance_px": 4.0,
        "score_weight_beta": 1.0,
    }
    cfg.association.method = "identity"
    cfg.birth_gate.max_birth_radius_px = 30.0
    cfg.size_gate.min_detected_patches = 10
    cfg.size_gate.min_observed_pairs = 3
    cfg.size_gate.size_qualified_persistence = True
    cfg.size_gate.consecutive_size_qualified = True
    return cfg


def _ctx(cfg: PipelineConfig, run_name: str) -> PipelineContext:
    c = PipelineConfig(**cfg.__dict__)
    c.run_name = run_name
    return PipelineContext(c, write_legacy_stage_outputs=False)


def _run_experiment(exp_id: str, det_src_dir: Path, runs_root: Path, run_name: str, out_root: Path):
    """Run QC -> pre-size gate -> tracking -> association -> filtering -> segmentation."""
    import shutil
    exp_dir = out_root / exp_id / run_name
    det_raw_dir = exp_dir / "02_detection" / "raw"
    det_raw_dir.mkdir(parents=True, exist_ok=False)
    for fname in ("patch_state_p04.npy", "patch_component_labels.npy", "frame_detection_summary.csv"):
        shutil.copy2(det_src_dir / fname, det_raw_dir / fname)
    meta = json.loads((det_src_dir / "detection_metadata.json").read_text())
    arch_meta = json.loads((runs_root / run_name / "02_detection/data/raw/detection_metadata.json").read_text())
    meta.setdefault("input_dir", arch_meta["input_dir"])
    for key in ("evaluation_start_date", "evaluation_end_date"):
        if key in arch_meta:
            meta.setdefault(key, arch_meta[key])
    (det_raw_dir / "detection_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    req_date = str(meta["requested_date"])

    # Stage 02.3 / 02.4: P16 spatial diagnostics & QC (using matching normalization!)
    p16_dir = exp_dir / "02_detection" / "p16_spatial_diagnostics"
    compute_p16_metrics(det_raw_dir, p16_dir, date=req_date, visualize="off")
    qc_dir = exp_dir / "02_detection" / "qc"
    apply_spatial_qc(det_raw_dir, p16_dir / "p16_spatial_metrics.csv", qc_dir, date=req_date, cutoff=1.5)

    # Stage 03: load live tracking input (consistent score scale + separate segmentation_signal)
    detected = load_live_tracking_input(qc_dir)
    detected = filter_small_components(detected, min_component_patches=8)
    cfg = _make_cfg(req_date, exp_dir)
    tr_ctx = _ctx(cfg, "03_tracking")
    tracker = get_tracking_stage("a5b_nr2")
    tracked = tracker.run(detected, cfg, tr_ctx)

    tr_arr = exp_dir / "03_tracking" / "arrays"
    tr_tbl = exp_dir / "03_tracking" / "tables"
    tr_arr.mkdir(parents=True, exist_ok=True)
    tr_tbl.mkdir(parents=True, exist_ok=True)
    np.save(tr_arr / "track_ownership_masks.npy", tracked.track_ownership_masks)
    np.save(tr_arr / "tracking_input_activation_p04.npy", detected.patch_activation_grid4)
    np.save(tr_arr / "tracking_input_component_labels.npy", detected.raw_component_labels)
    tracked.track_states_df.to_csv(tr_tbl / "live_tracking_states.csv", index=False)
    tracked.manifest_df.to_csv(tr_tbl / "live_observation_manifest.csv", index=False)

    # Stage 04: Identity Association
    adapted = adapt_tracking_output(tracked, max_birth_radius_px=30.0)
    assoc = IdentityAssociationStage().run(adapted, cfg, _ctx(cfg, "04_association"))
    as_tbl = exp_dir / "04_association" / "tables"
    as_tbl.mkdir(parents=True, exist_ok=True)
    assoc.track_membership_df.to_csv(as_tbl / "02_full_day_e1_track_states.csv", index=False)

    # Stage 05: Birth + Consecutive Size-Qualified Persistence Filtering
    birth = BirthFilterStage().run(assoc, cfg, _ctx(cfg, "05_filtering"))
    size = SizeFilterStage().run(birth, cfg, _ctx(cfg, "05_filtering"))
    fi_tbl = exp_dir / "05_filtering" / "tables"
    fi_tbl.mkdir(parents=True, exist_ok=True)
    size.family_summary_df.to_csv(fi_tbl / "04_full_day_family_summary.csv", index=False)
    rejected_fams = sorted(set(assoc.family_members.keys()) - set(size.admitted_family_ids))
    (exp_dir / "05_filtering" / "admitted_families.json").write_text(json.dumps({
        "family_ids": sorted(size.admitted_family_ids),
        "track_ids": sorted(size.admitted_track_ids),
        "rejected_family_ids": rejected_fams,
    }, indent=2), encoding="utf-8")

    # Stage 06/07: Official Identity Recovery -> Island-First Segmentation (uses segmentation_signal!)
    from dataclasses import replace
    rec_union, fam_rec = identity_masks(assoc, size.admitted_family_ids, sparse=True)
    rec_size = replace(
        size,
        recovered_patch_masks=rec_union,
        family_recovered_patch_masks=fam_rec,
        total_recovered_patches=int(rec_union.sum()),
    )
    seg = IslandFirstSegmentationStage().run(rec_size, cfg, _ctx(cfg, "07_segmentation"))
    sg_arr = exp_dir / "07_segmentation" / "arrays"
    sg_arr.mkdir(parents=True, exist_ok=True)
    np.save(sg_arr / "final_pixel_segmentation_union.npy", seg.final_pixel_segmentation_union)
    save_sparse_masks(sg_arr / "family_pixel_masks.npz", seg.family_pixel_masks)

    return {
        "exp_dir": exp_dir,
        "qc_dir": qc_dir,
        "det_raw_dir": det_raw_dir,
        "norm_method": detected.dataset_metadata["normalization_method"],
        "norm_scale": detected.dataset_metadata["normalization_score_scale"],
        "n_tracks": int(tracked.total_tracks),
        "n_admitted_families": len(size.admitted_family_ids),
        "n_rejected_families": len(rejected_fams),
        "admitted_families": sorted(size.admitted_family_ids),
        "total_seg_px": int(seg.final_pixel_segmentation_union.sum()),
    }


def _check_e0_regression(runs_root: Path, e0_dir: Path, run_name: str) -> dict:
    arch = runs_root / run_name
    exp = e0_dir / run_name
    res = {"run": run_name}
    checks = [
        ("qc_patch_state", arch / "02_detection/data/qc/patch_state_p04.npy", exp / "02_detection/qc/patch_state_p04.npy"),
        ("qc_labels", arch / "02_detection/data/qc/patch_component_labels.npy", exp / "02_detection/qc/patch_component_labels.npy"),
        ("tracking_input_act", arch / "03_tracking/data/arrays/tracking_input_activation_p04.npy", exp / "03_tracking/arrays/tracking_input_activation_p04.npy"),
        ("tracking_input_lbl", arch / "03_tracking/data/arrays/tracking_input_component_labels.npy", exp / "03_tracking/arrays/tracking_input_component_labels.npy"),
        ("track_ownership", arch / "03_tracking/data/arrays/track_ownership_masks.npy", exp / "03_tracking/arrays/track_ownership_masks.npy"),
        ("seg_union", arch / "07_segmentation/data/arrays/final_pixel_segmentation_union.npy", exp / "07_segmentation/arrays/final_pixel_segmentation_union.npy"),
    ]
    for name, pa, pe in checks:
        res[name] = bool(np.array_equal(np.load(pa), np.load(pe)))
    # Family masks parity
    fa = load_family_masks(arch / "07_segmentation/data/arrays/family_pixel_masks.npz")
    fe = load_family_masks(exp / "07_segmentation/arrays/family_pixel_masks.npz")
    res["family_keys_equal"] = (set(fa.keys()) == set(fe.keys()))
    res["family_masks_equal"] = res["family_keys_equal"] and all(
        np.array_equal(fa[k][i], fe[k][i])
        for k in fa for i in range(fa[k].shape[0])
    )
    # Filtering summary parity (admitted flags & family counts)
    f_arch = pd.read_csv(arch / "05_filtering/data/tables/04_full_day_family_summary.csv")
    f_exp = pd.read_csv(exp / "05_filtering/tables/04_full_day_family_summary.csv")
    res["filtering_rows_equal"] = (len(f_arch) == len(f_exp))
    res["all_exact"] = all(bool(v) for k, v in res.items() if k != "run")
    return res


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return float(inter / union) if union > 0 else (1.0 if not a.any() and not b.any() else 0.0)


def _match_families_to_e0(
    e0_fams: dict, exp_fams: dict, indices: np.ndarray, case: str, exp_id: str,
) -> list[dict]:
    rows = []
    e0_sub = {k: np.stack([m[int(i)] for i in indices]) for k, m in e0_fams.items() if any(m[int(i)].any() for i in indices)}
    exp_sub = {k: np.stack([m[int(i)] for i in indices]) for k, m in exp_fams.items() if any(m[int(i)].any() for i in indices)}
    for ef, em in sorted(exp_sub.items()):
        best_ref, best_iou = None, 0.0
        for rf, rm in e0_sub.items():
            val = _iou(em, rm)
            if val > best_iou:
                best_ref, best_iou = rf, val
        rows.append({
            "case": case, "exp_id": exp_id, "family_id": ef,
            "total_px_in_window": int(em.sum()),
            "active_frames": int(em.any(axis=(1, 2)).sum()),
            "matched_e0_family": best_ref or "",
            "iou_with_e0_family": best_iou,
        })
    return rows


def _plot_stage_grid(
    out_path: Path, runs_root: Path, out_root: Path,
    run_name: str, rd_index: int, title: str,
):
    """9-column stage grid across E0-E3 for a representative timestamp."""
    pre = runs_root / run_name / PRE
    rd = np.asarray(np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")[rd_index], dtype=np.float64)
    val = np.asarray(np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")[rd_index], dtype=bool)
    cmap_rd = plt.get_cmap("coolwarm").copy()
    cmap_rd.set_bad("black")
    cmap_lbl = plt.get_cmap("tab20").copy()
    cmap_lbl.set_bad("black")

    cols = ["Original RD", "Normalized", "Det comps", "QC P04", "Track in", "Ownership", "Union seg", "Fam seg", "RD+seg"]
    fig, axes = plt.subplots(len(EXPERIMENTS), len(cols), figsize=(21.5, 2.75 * len(EXPERIMENTS)))
    for r, (eid, mid, p2sub, nm, np_) in enumerate(EXPERIMENTS):
        edir = out_root / eid / run_name
        det_lbl = np.load(out_root.parent / "p2_detection_001" / p2sub / run_name / "patch_component_labels.npy", mmap_mode="r")[rd_index]
        qc_st = np.load(edir / "02_detection/qc/patch_state_p04.npy", mmap_mode="r")[rd_index]
        tin = np.load(edir / "03_tracking/arrays/tracking_input_activation_p04.npy", mmap_mode="r")[rd_index]
        own = np.load(edir / "03_tracking/arrays/track_ownership_masks.npy", mmap_mode="r")[rd_index]
        union = np.load(edir / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")[rd_index]
        fams = load_family_masks(edir / "07_segmentation/arrays/family_pixel_masks.npz")
        fam_lbl = np.zeros((256, 256), dtype=np.int32)
        for idx_f, fk in enumerate(sorted(fams), start=1):
            fam_lbl[fams[fk][rd_index]] = idx_f

        z, _, _, _ = _smooth_and_z(rd, val, denoiser="gaussian", normalization_method=nm, normalization_params=np_)
        lim = 1.0 if eid == "E3" else 3.0

        axes[r, 0].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap_rd, vmin=-150, vmax=150)
        axes[r, 0].set_ylabel(f"{eid} ({mid})", fontsize=10, fontweight="bold")
        axes[r, 1].imshow(z if z is not None else np.zeros_like(rd), origin="lower", cmap=cmap_rd, vmin=-lim, vmax=lim)
        axes[r, 2].imshow(np.where(det_lbl > 0, det_lbl, np.nan), origin="lower", cmap=cmap_lbl, interpolation="nearest")
        axes[r, 3].imshow(qc_st == 1, origin="lower", cmap="gray", vmin=0, vmax=1)
        axes[r, 4].imshow(tin, origin="lower", cmap="gray", vmin=0, vmax=1)
        axes[r, 5].imshow(np.where(own > 0, own, np.nan), origin="lower", cmap=cmap_lbl, interpolation="nearest")
        axes[r, 6].imshow(union, origin="lower", cmap="gray", vmin=0, vmax=1)
        axes[r, 7].imshow(np.where(fam_lbl > 0, fam_lbl, np.nan), origin="lower", cmap=cmap_lbl, interpolation="nearest")
        axes[r, 8].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap_rd, vmin=-150, vmax=150)
        if union.any():
            axes[r, 8].contour(union.astype(float), levels=[0.5], colors=["lime"], linewidths=0.9)

        axes[r, 4].set_title(f"{int(tin.sum())} px", fontsize=8.5)
        axes[r, 6].set_title(f"{int(union.sum())} px", fontsize=8.5)
        if r == 0:
            for c, cname in enumerate(cols):
                axes[r, c].set_title(cname, fontsize=9.5)
        for ax in axes[r]:
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out_path, dpi=135)
    plt.close(fig)


def _make_temporal_gif(
    out_path: Path, runs_root: Path, out_root: Path, run_name: str, indices: np.ndarray, case: str,
):
    pre = runs_root / run_name / PRE
    rd_all = np.load(pre / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val_all = np.load(pre / "north_up_pair_valid_masks.npy", mmap_mode="r")
    man = pd.read_csv(pre / "01_rd_manifest.csv")
    times = pd.to_datetime(man.end_time, utc=True)
    unions = {e[0]: np.load(out_root / e[0] / run_name / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
              for e in EXPERIMENTS}

    cmap = plt.get_cmap("coolwarm").copy()
    cmap.set_bad("black")
    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.6))
    i0 = int(indices[0])
    imgs = [axes[0].imshow(np.where(val_all[i0], rd_all[i0], np.nan), origin="lower", cmap=cmap, vmin=-150, vmax=150)]
    axes[0].set_title("RD (±150 DN/s)", fontsize=9.5)
    axes[0].axis("off")
    for k, (eid, mid, *_) in enumerate(EXPERIMENTS, start=1):
        imgs.append(axes[k].imshow(unions[eid][i0], origin="lower", cmap="gray", vmin=0, vmax=1))
        axes[k].set_title(f"{eid} ({mid}) Seg", fontsize=9.5)
        axes[k].axis("off")
    supt = fig.suptitle("", fontsize=11)
    fig.tight_layout(rect=[0, 0.02, 1, 0.90])

    def update(t):
        ii = int(indices[t])
        imgs[0].set_array(np.where(val_all[ii], rd_all[ii], np.nan))
        parts = []
        for k, (eid, *_) in enumerate(EXPERIMENTS, start=1):
            u = unions[eid][ii]
            imgs[k].set_array(u)
            parts.append(f"{eid}={int(u.sum())}")
        supt.set_text(f"{case} Full-Pipeline Seg | {times.iloc[ii].strftime('%Y-%m-%d %H:%M')} UTC | idx={ii} | " + " ".join(parts))
        return (*imgs, supt)

    anim = FuncAnimation(fig, update, frames=len(indices), interval=550, blit=False)
    anim.save(out_path, writer=PillowWriter(fps=2))
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--p2-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "figures").mkdir()

    # Step 1: Run E0-E3 full pipeline across all 3 runs
    run_meta = []
    for eid, mid, p2sub, nm, np_ in EXPERIMENTS:
        for run_name in RUNS:
            det_raw = args.p2_dir / p2sub / run_name
            info = _run_experiment(eid, det_raw, args.runs, run_name, out)
            run_meta.append({"exp_id": eid, "method_id": mid, "run": run_name,
                             "norm_method": info["norm_method"], "norm_scale": info["norm_scale"],
                             "n_tracks": info["n_tracks"],
                             "n_admitted_families": info["n_admitted_families"],
                             "n_rejected_families": info["n_rejected_families"],
                             "total_seg_px": info["total_seg_px"]})
            print(f"[{eid}/{mid}] {run_name}: tracks={info['n_tracks']} "
                  f"admitted={info['n_admitted_families']} seg_px={info['total_seg_px']}", flush=True)
    pd.DataFrame(run_meta).to_csv(out / "p3_p4_run_summary.csv", index=False)

    # Step 2: E0 full-pipeline baseline regression check
    reg = [_check_e0_regression(args.runs, out / "E0", r) for r in RUNS]
    (out / "e0_baseline_regression.json").write_text(json.dumps(reg, indent=2), encoding="utf-8")
    print("E0 regression:", reg, flush=True)

    # Step 3: Benchmark-level comparison (corrected raw / QC / actual tracking input / seg / IoU)
    case_rows, match_rows, frame_rows = [], [], []
    for case, run_name, start, end in CASES:
        pre = args.runs / run_name / PRE
        man = pd.read_csv(pre / "01_rd_manifest.csv")
        times = pd.to_datetime(man.end_time, utc=True)
        indices = np.flatnonzero(
            (times.dt.floor("min") >= pd.Timestamp(start, tz="UTC"))
            & (times.dt.floor("min") <= pd.Timestamp(end, tz="UTC"))
        )
        e0_union = np.load(out / "E0" / run_name / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
        e0_fams = load_family_masks(out / "E0" / run_name / "07_segmentation/arrays/family_pixel_masks.npz")
        e0_win = np.stack([e0_union[int(i)] for i in indices])

        for eid, mid, p2sub, _, _ in EXPERIMENTS:
            edir = out / eid / run_name
            raw_st = np.load(args.p2_dir / p2sub / run_name / "patch_state_p04.npy", mmap_mode="r")
            qc_st = np.load(edir / "02_detection/qc/patch_state_p04.npy", mmap_mode="r")
            qc_df = pd.read_csv(edir / "02_detection/qc/frame_detection_summary.csv")
            tin = np.load(edir / "03_tracking/arrays/tracking_input_activation_p04.npy", mmap_mode="r")
            own = np.load(edir / "03_tracking/arrays/track_ownership_masks.npy", mmap_mode="r")
            u_arr = np.load(edir / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")
            fams = load_family_masks(edir / "07_segmentation/arrays/family_pixel_masks.npz")

            raw_sum = qc_sum = tin_sum = seg_sum = 0
            n_qc_fail = n_active_seg_frames = 0
            u_win = np.stack([u_arr[int(i)] for i in indices])
            for i in indices:
                ii = int(i)
                r_act = int((raw_st[ii] == 1).sum())
                q_act = int((qc_st[ii] == 1).sum())
                t_act = int(tin[ii].sum())
                s_px = int(u_arr[ii].sum())
                raw_sum += r_act
                qc_sum += q_act
                tin_sum += t_act
                seg_sum += s_px
                if str(qc_df.iloc[ii]["status"]) == "SPATIAL_QC":
                    n_qc_fail += 1
                if s_px > 0:
                    n_active_seg_frames += 1
                frame_rows.append({
                    "case": case, "exp_id": eid, "method_id": mid, "rd_index": ii,
                    "stamp": times.iloc[ii].strftime("%Y-%m-%d %H:%M"),
                    "status": str(qc_df.iloc[ii]["status"]),
                    "raw_active_p04_patches": r_act,
                    "qc_surviving_p04_patches": q_act,
                    "actual_tracking_input_patches": t_act,
                    "owned_patches": int((own[ii] > 0).sum()),
                    "seg_union_px": s_px,
                })
            # Families active in benchmark window
            win_fams = [fk for fk, fm in fams.items() if any(fm[int(i)].any() for i in indices)]
            case_rows.append({
                "case": case, "exp_id": eid, "method_id": mid,
                "n_frames": len(indices), "n_spatial_qc_fail": n_qc_fail,
                "raw_active_p04_sum": raw_sum,
                "qc_surviving_p04_sum": qc_sum,
                "actual_tracking_input_sum": tin_sum,
                "active_seg_frames": n_active_seg_frames,
                "seg_union_px_sum": seg_sum,
                "n_active_families": len(win_fams),
                "active_families": ";".join(sorted(win_fams)),
                "union_iou_vs_e0": _iou(u_win, e0_win),
            })
            match_rows.extend(_match_families_to_e0(e0_fams, fams, indices, case, eid))

        if case in ("B02", "B03", "B04", "B05"):
            _make_temporal_gif(out / "figures" / f"{case}_full_pipeline.gif", args.runs, out, run_name, indices, case)

    pd.DataFrame(case_rows).to_csv(out / "p3_p4_case_summary.csv", index=False)
    pd.DataFrame(frame_rows).to_csv(out / "p3_p4_frame_metrics.csv", index=False)
    pd.DataFrame(match_rows).to_csv(out / "p3_p4_family_matching.csv", index=False)

    # Step 4: Representative 9-column stage figures
    reps = [
        ("B02", "colleague_20091216_verify", 104, "B02 | 2009-12-16 04:54 UTC (Full Pipeline E0–E3)"),
        ("B03", "colleague_20091216_verify", 114, "B03 | 2009-12-16 09:54 UTC (Full Pipeline E0–E3)"),
        ("B03", "colleague_20091216_verify", 116, "B03 | 2009-12-16 10:54 UTC (Full Pipeline E0–E3)"),
        ("B04", "colleague_20091216_17_verify", 141, "B04 | 2009-12-16 23:24 UTC (Full Pipeline E0–E3)"),
        ("B05", "colleague_20101212_verify", 69, "B05 | 2010-12-12 06:54 UTC (Full Pipeline E0–E3)"),
        ("B05", "colleague_20101212_verify", 73, "B05 | 2010-12-12 08:54 UTC (Full Pipeline E0–E3)"),
    ]
    for case, rname, idx, ttl in reps:
        tag = ttl.split("|")[1].strip().split(" UTC")[0].replace("-", "").replace(":", "").replace(" ", "_")
        _plot_stage_grid(out / "figures" / f"stages_{case}_{tag}.png", args.runs, out, rname, idx, ttl)

    print("Saved P3/P4 full-pipeline results to", out)
    print(pd.DataFrame(case_rows).to_string(index=False))


if __name__ == "__main__":
    main()
