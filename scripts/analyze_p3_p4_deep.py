"""Deep P3/P4 audit: E0 family-mask parity, B01 QC breaks, B03/B04/B05 family details, dedicated figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from cme_pipeline.core.sparse_masks import load_family_masks
from scripts.experiment_p3_p4_full_pipeline import EXPERIMENTS, PRE, RUNS


def main():
    runs_root = Path.home() / "stereo_cor2_demo_light" / "runs"
    p34 = Path("results/p3_p4_full_pipeline_001")
    figs = p34 / "figures"

    # 1. Exact E0 family-mask parity (accounting for archived "mask_" key prefix)
    parity = []
    for r in RUNS:
        fa = load_family_masks(runs_root / r / "07_segmentation/data/arrays/family_pixel_masks.npz")
        fe = load_family_masks(p34 / "E0" / r / "07_segmentation/arrays/family_pixel_masks.npz")
        na = {k.removeprefix("mask_"): v for k, v in fa.items()}
        ne = {k.removeprefix("mask_"): v for k, v in fe.items()}
        ok_keys = set(na) == set(ne)
        ok_masks = ok_keys and all(
            np.array_equal(na[k][i], ne[k][i]) for k in na for i in range(na[k].shape[0])
        )
        parity.append({
            "run": r,
            "archived_key_example": sorted(fa)[0] if fa else "",
            "experiment_key_example": sorted(fe)[0] if fe else "",
            "family_keys_equal_ignoring_prefix": ok_keys,
            "family_masks_bit_exact": ok_masks,
        })
    (p34 / "e0_family_mask_parity.json").write_text(json.dumps(parity, indent=2), encoding="utf-8")
    print("=== E0 FAMILY MASK PARITY ===")
    print(json.dumps(parity, indent=2))

    # 2. B01 P16 SPATIAL_QC rejections
    fm = pd.read_csv(p34 / "p3_p4_frame_metrics.csv")
    print("\n=== B01 SPATIAL_QC REJECTIONS ===")
    b01_qc = fm[(fm.case == "B01") & (fm.status == "SPATIAL_QC")]
    print(b01_qc[["exp_id", "method_id", "rd_index", "stamp", "raw_active_p04_patches"]].to_string(index=False))

    # 3. Family filtering summary for B03 / B04 / B05
    print("\n=== FAMILY FILTERING SUMMARY (ADMITTED) ===")
    audit_rows = []
    for eid, r, tag in [
        ("E1", "colleague_20091216_verify", "B03_E1"),
        ("E2", "colleague_20091216_verify", "B03_E2"),
        ("E3", "colleague_20091216_verify", "B03_E3"),
        ("E0", "colleague_20091216_17_verify", "B04_E0"),
        ("E1", "colleague_20091216_17_verify", "B04_E1"),
        ("E2", "colleague_20091216_17_verify", "B04_E2"),
        ("E3", "colleague_20091216_17_verify", "B04_E3"),
        ("E0", "colleague_20101212_verify", "B05_E0"),
        ("E1", "colleague_20101212_verify", "B05_E1"),
        ("E2", "colleague_20101212_verify", "B05_E2"),
        ("E3", "colleague_20101212_verify", "B05_E3"),
    ]:
        df = pd.read_csv(p34 / eid / r / "05_filtering/tables/04_full_day_family_summary.csv")
        adm_ids = json.loads((p34 / eid / r / "05_filtering/admitted_families.json").read_text())["family_ids"]
        adm = df[df["family_id"].isin(adm_ids)]
        cols = [c for c in [
            "family_id", "member_track_ids", "birth_radius_px", "initial_cpa_deg",
            "size_qualified_pairs", "longest_consecutive_size_qualified",
            "total_observed_pairs", "first_pair", "last_pair",
        ] if c in adm.columns]
        print(f"--- {tag} (admitted={len(adm)}) ---")
        print(adm[cols].to_string(index=False))
        for _, row in adm.iterrows():
            audit_rows.append({"tag": tag, "exp_id": eid, "run": r, **{c: row[c] for c in cols}})
    pd.DataFrame(audit_rows).to_csv(p34 / "p3_p4_admitted_family_details.csv", index=False)

    # 4. Dedicated B03 figure: CME candidate vs extreme-pixel artifact (09:54 & 10:54)
    r_b03 = "colleague_20091216_verify"
    pre_b03 = runs_root / r_b03 / PRE
    rd_all = np.load(pre_b03 / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val_all = np.load(pre_b03 / "north_up_pair_valid_masks.npy", mmap_mode="r")
    cmap_rd = plt.get_cmap("coolwarm").copy()
    cmap_rd.set_bad("black")

    fig, axes = plt.subplots(2, 5, figsize=(16.5, 6.8))
    for r_i, (idx, stamp) in enumerate([(114, "09:54 UTC"), (116, "10:54 UTC")]):
        rd = np.asarray(rd_all[idx], dtype=np.float64)
        val = np.asarray(val_all[idx], dtype=bool)
        # Mark extreme raw RD pixels (|RD| > 500 DN/s)
        ey, ex = np.nonzero(val & (np.abs(rd) > 500.0))
        axes[r_i, 0].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap_rd, vmin=-150, vmax=150)
        axes[r_i, 0].scatter(ex, ey, s=14, facecolors="none", edgecolors="yellow", lw=0.8, label="|RD|>500")
        axes[r_i, 0].set_ylabel(stamp, fontsize=10, fontweight="bold")
        if r_i == 0:
            axes[r_i, 0].set_title("RD + extreme px (yellow)", fontsize=9.5)
            axes[r_i, 0].legend(fontsize=7.5, loc="lower right")
        for c_i, (eid, mid, *_) in enumerate(EXPERIMENTS, start=1):
            edir = p34 / eid / r_b03
            tin = np.load(edir / "03_tracking/arrays/tracking_input_activation_p04.npy", mmap_mode="r")[idx]
            seg = np.load(edir / "07_segmentation/arrays/final_pixel_segmentation_union.npy", mmap_mode="r")[idx]
            axes[r_i, c_i].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap_rd, vmin=-150, vmax=150)
            if tin.any():
                tin_px = np.kron(tin.astype(float), np.ones((4, 4)))
                axes[r_i, c_i].contour(tin_px, levels=[0.5], colors=["cyan"], linewidths=0.8)
            if seg.any():
                axes[r_i, c_i].contour(seg.astype(float), levels=[0.5], colors=["lime"], linewidths=1.1)
            axes[r_i, c_i].scatter(ex, ey, s=10, facecolors="none", edgecolors="yellow", lw=0.6, alpha=0.8)
            axes[r_i, c_i].set_title(f"{eid} ({mid}): tin={int(tin.sum())}, seg={int(seg.sum())}", fontsize=9)
        for ax in axes[r_i]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("B03 CME Candidate vs Extreme-Pixel Artifacts (cyan=tracking input, green=final seg, yellow=|RD|>500 DN/s)", fontsize=11.5)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(figs / "B03_cme_vs_artifact.png", dpi=150)
    plt.close(fig)

    # 5. Dedicated B05 figure: ownership & family separation across 05:24, 06:54, 08:54
    r_b05 = "colleague_20101212_verify"
    pre_b05 = runs_root / r_b05 / PRE
    rd_b05 = np.load(pre_b05 / "north_up_RD_DNs_per_second.npy", mmap_mode="r")
    val_b05 = np.load(pre_b05 / "north_up_pair_valid_masks.npy", mmap_mode="r")
    cmap_lbl = plt.get_cmap("tab20").copy()
    cmap_lbl.set_bad("black")

    fig, axes = plt.subplots(3, 5, figsize=(16.5, 9.8))
    for r_i, (idx, stamp) in enumerate([(66, "05:24 UTC"), (69, "06:54 UTC"), (73, "08:54 UTC")]):
        rd = np.asarray(rd_b05[idx], dtype=np.float64)
        val = np.asarray(val_b05[idx], dtype=bool)
        axes[r_i, 0].imshow(np.where(val, rd, np.nan), origin="lower", cmap=cmap_rd, vmin=-150, vmax=150)
        axes[r_i, 0].set_ylabel(stamp, fontsize=10, fontweight="bold")
        if r_i == 0:
            axes[r_i, 0].set_title("RD (±150 DN/s)", fontsize=9.5)
        for c_i, (eid, mid, *_) in enumerate(EXPERIMENTS, start=1):
            fams = load_family_masks(p34 / eid / r_b05 / "07_segmentation/arrays/family_pixel_masks.npz")
            lbl = np.zeros((256, 256), dtype=np.int32)
            active = {}
            for k_i, fk in enumerate(sorted(fams), start=1):
                m = fams[fk][idx]
                if m.any():
                    lbl[m] = k_i
                    active[fk] = int(m.sum())
            axes[r_i, c_i].imshow(np.where(lbl > 0, lbl, np.nan), origin="lower", cmap=cmap_lbl, interpolation="nearest")
            txt = ", ".join(f"{k.replace('FAM_', '')}:{v}" for k, v in active.items()) or "none"
            axes[r_i, c_i].set_title(f"{eid} ({mid}) | {txt}", fontsize=8.5)
        for ax in axes[r_i]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("B05 Individual Family Segmentation Audit (2010-12-12; E1–E3 do not separate eastern pair)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(figs / "B05_merging_audit.png", dpi=150)
    plt.close(fig)
    print("Saved dedicated B03 & B05 figures.")


if __name__ == "__main__":
    main()
