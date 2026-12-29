#!/usr/bin/env python3
"""L7-H2: Compute exact storage breakdown and deep alignment audit."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT_ROOT = Path("results/l7_case_visualization_001")


def dir_size_bytes(root: Path, pattern: str = "*") -> int:
    if not root.exists():
        return 0
    return sum(p.stat().st_size for p in root.rglob(pattern) if p.is_file())


def main():
    out = OUT_ROOT
    npz_bytes = dir_size_bytes(out / "case_data" / "full", "*.npz")
    rd_png_bytes = dir_size_bytes(out / "cases", "contact_sheet_rd_only.png")
    seg_png_bytes = dir_size_bytes(out / "cases", "contact_sheet_segmentation.png")
    gif_bytes = dir_size_bytes(out / "cases", "evolution.gif")
    kin_bytes = dir_size_bytes(out / "cases", "kinematics_review.png")
    meta_bytes = (
        dir_size_bytes(out / "extraction_manifests")
        + dir_size_bytes(out / "review")
        + sum(p.stat().st_size for p in out.glob("*.csv"))
        + sum(p.stat().st_size for p in out.glob("*.json"))
        + sum(p.stat().st_size for p in out.glob("*.sha256"))
    )

    storage = {
        "extracted_npz_full_mb": round(npz_bytes / (1024 ** 2), 2),
        "contact_sheets_rd_only_mb": round(rd_png_bytes / (1024 ** 2), 2),
        "contact_sheets_segmentation_mb": round(seg_png_bytes / (1024 ** 2), 2),
        "gif_animations_mb": round(gif_bytes / (1024 ** 2), 2),
        "kinematic_plots_mb": round(kin_bytes / (1024 ** 2), 2),
        "metadata_and_review_html_mb": round(meta_bytes / (1024 ** 2), 2),
        "total_full_mb": round((npz_bytes + rd_png_bytes + seg_png_bytes + gif_bytes + kin_bytes + meta_bytes) / (1024 ** 2), 2),
    }

    # Deep alignment audit across all downloaded full NPZ files
    fa = pd.read_csv(out / "frame_extraction_audit.csv")
    fa_q = fa[fa["in_primary_queue"]].copy()
    npzs = sorted((out / "case_data" / "full").glob("e12_*_selected_rd.npz"))
    ts_mismatches = 0
    pair_mismatches = 0
    total_npz_frames = 0
    for npz_p in npzs:
        with np.load(npz_p, allow_pickle=False) as d:
            y = int(d["year"].item())
            ai = d["array_indices"].astype(int)
            pi = d["pair_indices"].astype(int)
            ts = [str(x) for x in d["end_times"]]
            total_npz_frames += len(ai)
            sub = fa_q[fa_q["year"] == y].drop_duplicates(subset=["array_index"]).set_index("array_index")
            for a, p_i, t_s in zip(ai, pi, ts):
                if a in sub.index:
                    row = sub.loc[a]
                    if int(row["pair_index"]) != int(p_i):
                        pair_mismatches += 1
                    if str(row["end_time"]) != str(t_s):
                        ts_mismatches += 1

    vis = pd.read_csv(out / "case_visualization_inventory.csv")
    q = pd.read_csv(out / "case_visual_review_queue.csv")
    missing_cases = sorted(set(q["case_id"]) - set(vis["case_id"]))

    report = {
        "storage_breakdown_mb": storage,
        "npz_files_audited": len(npzs),
        "total_unique_npz_frames": total_npz_frames,
        "timestamp_mismatches": ts_mismatches,
        "pair_index_mismatches": pair_mismatches,
        "primary_queue_cases": int(len(q)),
        "rendered_cases": int(len(vis)),
        "missing_cases_count": len(missing_cases),
        "missing_cases": missing_cases,
    }
    (out / "l7h2_final_audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
