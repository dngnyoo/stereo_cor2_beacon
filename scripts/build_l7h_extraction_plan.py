#!/usr/bin/env python3
"""L7-H: Audit unified extraction manifest, map explicit array_index, build pilot & full requests.

Also creates:
- case_visual_review_queue.csv (excludes superseded v2 flagged S1/S10 from primary queue)
- review/human_review_sheet.csv (blank human judgment fields, PENDING_HUMAN_REVIEW)
- frame_extraction_audit.csv
- case_image_availability.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_l5_robustness import to_unix_sec

E12_RUNS = Path("/home/aababc/stereo_cor2_archive/server_backup/stereo_cor2_e12/runs")
L7_DIR = Path("results/l7_qualitative_event_investigation_001")
OUT_ROOT = Path("results/l7_case_visualization_001")
LOCAL_DEMO_RUNS = Path("/home/aababc/stereo_cor2_demo_light/runs")

PILOT_CASE_IDS = [
    ("LF_007_S1", "S1_VERIFIED_ISOLATED"),
    ("LF_029_S7", "S7_NARROW_CME"),
    ("LF_051_S2", "S2_FAST_CME"),
    ("LF_065_S10R", "S10_CATALOG_QUIET_DAY"),
    ("HIST_20101212_B05", "HIST_20101212_MULTIPLE_CME"),
]


def load_annual_manifest(year: int) -> pd.DataFrame:
    p = E12_RUNS / f"e12_{year}_identity_002/stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv"
    df = pd.read_csv(p, usecols=["pair_index", "end_time"])
    df["array_index"] = np.arange(len(df), dtype=np.int64)
    df["end_dt"] = pd.to_datetime(df["end_time"], utc=True, format="ISO8601", errors="coerce")
    df["end_sec"] = to_unix_sec(df["end_dt"])
    df["year"] = year
    return df


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    args = p.parse_args()
    out = args.out_dir
    for sub in ("extraction_scripts", "extraction_manifests", "case_data", "cases", "review"):
        (out / sub).mkdir(parents=True, exist_ok=True)

    # Copy standalone server extraction script into extraction_scripts/
    src_script = Path("scripts/server_extract_rd_frames.py")
    (out / "extraction_scripts" / "server_extract_rd_frames.py").write_text(src_script.read_text(encoding="utf-8"), encoding="utf-8")

    v3 = pd.read_csv(L7_DIR / "lasco_case_selection_frozen_v3.csv")
    faint = pd.read_csv(L7_DIR / "lasco_faint_visual_screening_candidates.csv")
    strat = pd.read_csv(L7_DIR / "stratified_case_selection.csv")

    # Identify superseded v2 flagged S1/S10 cases (excluded from primary queue, preserved in metadata)
    superseded_ids = set(
        v3.loc[
            v3["revalidation_status"].isin(["FLAGGED_NOT_ISOLATED_IN_FULL_CDAW", "FLAGGED_HAS_CDAW_EVENTS"]),
            "case_id",
        ].astype(str)
    )

    # Build unified case list with primary queue flag
    case_entries = []
    for _, r in v3.iterrows():
        cid = str(r["case_id"])
        is_sup = cid in superseded_ids
        case_entries.append({
            "case_id": cid,
            "suite": "L7F3_V3",
            "category": str(r["primary_category"]),
            "reference_id": str(r["reference_event_id"]),
            "eval_start_utc": str(r["eval_start_utc"]),
            "eval_end_utc": str(r["eval_end_utc"]),
            "in_primary_review_queue": not is_sup,
            "exclusion_or_role": "SUPERSEDED_FLAGGED_IN_FULL_CDAW" if is_sup else str(r["v3_role"]),
        })
    for _, r in faint.iterrows():
        case_entries.append({
            "case_id": str(r["screening_id"]),
            "suite": "FAINT_SCREENING",
            "category": "S4_FAINT_SCREENING",
            "reference_id": str(r["event_id"]),
            "eval_start_utc": str(r["eval_start_utc"]),
            "eval_end_utc": str(r["eval_end_utc"]),
            "in_primary_review_queue": True,
            "exclusion_or_role": "PENDING_FAINTNESS_VERIFICATION",
        })
    for _, r in strat.iterrows():
        t_ref = pd.to_datetime(r["reference_time_utc"], utc=True, format="ISO8601")
        case_entries.append({
            "case_id": str(r["case_id"]),
            "suite": "L7_DIAGNOSTIC_60",
            "category": str(r["stratum"]),
            "reference_id": str(r["case_id"]),
            "eval_start_utc": (t_ref - pd.Timedelta(hours=6)).isoformat(),
            "eval_end_utc": (t_ref + pd.Timedelta(hours=6)).isoformat(),
            "in_primary_review_queue": True,
            "exclusion_or_role": "DIAGNOSTIC_STRATIFIED",
        })
    case_entries.append({
        "case_id": "HIST_20101212_B05",
        "suite": "HISTORICAL_REGRESSION",
        "category": "HIST_MULTIPLE_CME",
        "reference_id": "2010-12-12",
        "eval_start_utc": "2010-12-12T04:39:00+00:00",
        "eval_end_utc": "2010-12-12T10:00:00+00:00",
        "in_primary_review_queue": True,
        "exclusion_or_role": "HISTORICAL_BENCHMARK",
    })

    cdf = pd.DataFrame(case_entries)
    cdf["start_dt"] = pd.to_datetime(cdf["eval_start_utc"], utc=True, format="ISO8601")
    cdf["end_dt"] = pd.to_datetime(cdf["eval_end_utc"], utc=True, format="ISO8601")
    cdf["cross_midnight"] = cdf["start_dt"].dt.strftime("%Y-%m-%d") != cdf["end_dt"].dt.strftime("%Y-%m-%d")
    cdf["cross_year"] = cdf["start_dt"].dt.year != cdf["end_dt"].dt.year

    # Determine needed years & cache annual manifests
    years_needed = sorted(set(cdf["start_dt"].dt.year.tolist() + cdf["end_dt"].dt.year.tolist()))
    manifests = {y: load_annual_manifest(y) for y in years_needed}

    # Map every case to explicit annual (year, array_index, pair_index, end_time)
    audit_rows = []
    avail_rows = []
    pilot_map = dict(PILOT_CASE_IDS)
    full_years: dict[str, dict[str, list]] = {}
    pilot_years: dict[str, dict[str, list]] = {}

    for _, r in cdf.iterrows():
        s_sec = (r["start_dt"] - pd.Timestamp("1970-01-01T00:00:00+00:00")).total_seconds()
        e_sec = (r["end_dt"] - pd.Timestamp("1970-01-01T00:00:00+00:00")).total_seconds()
        ys = sorted(set([int(r["start_dt"].year), int(r["end_dt"].year)]))
        n_matched = 0
        row_eq_pair = True
        local_reuse = (LOCAL_DEMO_RUNS / "colleague_20101212_verify/01_preprocessing/data/acquisition/preprocessed/north_up_RD_DNs_per_second.npy").is_file() and r["case_id"] == "HIST_20101212_B05"
        for y in ys:
            m = manifests[y]
            sub = m[(m["end_sec"] >= s_sec) & (m["end_sec"] <= e_sec)]
            if sub.empty:
                continue
            n_matched += len(sub)
            if not np.array_equal(sub["array_index"].to_numpy(), sub["pair_index"].to_numpy()):
                row_eq_pair = False
            ys_key = str(y)
            if r["in_primary_review_queue"]:
                full_years.setdefault(ys_key, {"array_indices": [], "pair_indices": [], "end_times": []})
                full_years[ys_key]["array_indices"].extend(sub["array_index"].astype(int).tolist())
                full_years[ys_key]["pair_indices"].extend(sub["pair_index"].astype(int).tolist())
                full_years[ys_key]["end_times"].extend(sub["end_time"].astype(str).tolist())
            if r["case_id"] in pilot_map:
                pilot_years.setdefault(ys_key, {"array_indices": [], "pair_indices": [], "end_times": []})
                pilot_years[ys_key]["array_indices"].extend(sub["array_index"].astype(int).tolist())
                pilot_years[ys_key]["pair_indices"].extend(sub["pair_index"].astype(int).tolist())
                pilot_years[ys_key]["end_times"].extend(sub["end_time"].astype(str).tolist())
            for _, fr in sub.iterrows():
                audit_rows.append({
                    "case_id": r["case_id"],
                    "year": y,
                    "array_index": int(fr["array_index"]),
                    "pair_index": int(fr["pair_index"]),
                    "array_idx_equals_pair_idx": int(fr["array_index"]) == int(fr["pair_index"]),
                    "end_time": str(fr["end_time"]),
                    "in_primary_queue": bool(r["in_primary_review_queue"]),
                    "is_pilot": r["case_id"] in pilot_map,
                })
        avail_rows.append({
            "case_id": r["case_id"],
            "suite": r["suite"],
            "category": r["category"],
            "in_primary_review_queue": bool(r["in_primary_review_queue"]),
            "is_pilot": r["case_id"] in pilot_map,
            "pilot_role": pilot_map.get(r["case_id"], ""),
            "years": ";".join(str(y) for y in ys),
            "cross_midnight": bool(r["cross_midnight"]),
            "cross_year": bool(r["cross_year"]),
            "n_rd_frames_mapped": n_matched,
            "row_index_equals_pair_index_all": row_eq_pair,
            "local_demo_rd_available": bool(local_reuse),
            "e12_family_mask_local": all(
                (E12_RUNS / f"e12_{y}_identity_002/stage_runs/07_segmentation/07_segmentation/data/arrays/family_pixel_masks.npz").is_file()
                for y in ys
            ),
            "status": "READY_FOR_PILOT" if r["case_id"] in pilot_map else ("READY_FOR_FULL" if r["in_primary_review_queue"] else "SUPERSEDED_EXCLUDED"),
        })

    # Deduplicate request JSONs per year
    def finalize_req(tag: str, ymap: dict) -> dict:
        clean = {}
        total = 0
        for y in sorted(ymap.keys()):
            d = {}
            for ai, pi, ts in zip(ymap[y]["array_indices"], ymap[y]["pair_indices"], ymap[y]["end_times"]):
                if ai not in d:
                    d[ai] = (pi, ts)
            keys = sorted(d.keys())
            clean[y] = {
                "array_indices": keys,
                "pair_indices": [d[k][0] for k in keys],
                "end_times": [d[k][1] for k in keys],
            }
            total += len(keys)
        return {"tag": tag, "total_unique_frames": total, "years": clean}

    pilot_req = finalize_req("l7h_pilot_5_cases", pilot_years)
    full_req = finalize_req("l7h_full_primary_queue", full_years)

    (out / "extraction_manifests" / "pilot_request.json").write_text(json.dumps(pilot_req, indent=2), encoding="utf-8")
    (out / "extraction_manifests" / "full_request.json").write_text(json.dumps(full_req, indent=2), encoding="utf-8")

    # Save audit CSVs
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(out / "frame_extraction_audit.csv", index=False)
    avail_df = pd.DataFrame(avail_rows)
    avail_df.to_csv(out / "case_image_availability.csv", index=False)

    # Save primary visual review queue (excludes superseded v2 flagged S1/S10)
    queue_df = avail_df[avail_df["in_primary_review_queue"]].copy()
    queue_df.to_csv(out / "case_visual_review_queue.csv", index=False)

    # Save structured human review sheet (blank judgment fields!)
    review_df = pd.DataFrame({
        "case_id": queue_df["case_id"],
        "suite": queue_df["suite"],
        "category": queue_df["category"],
        "is_pilot": queue_df["is_pilot"],
        "n_rd_frames": queue_df["n_rd_frames_mapped"],
        "rd_only_review_status": "PENDING_HUMAN_REVIEW",
        "rd_only_visible_cme": "",
        "rd_only_morphology_note": "",
        "seg_review_status": "PENDING_HUMAN_REVIEW",
        "seg_quality_rating": "",
        "seg_fragmentation_or_merging": "",
        "external_agreement_status": "PENDING_HUMAN_REVIEW",
        "external_agreement_note": "",
        "reviewer_initials": "",
        "review_date_utc": "",
    })
    review_df.to_csv(out / "review" / "human_review_sheet.csv", index=False)

    summary = {
        "n_total_case_entries": int(len(cdf)),
        "n_superseded_excluded_from_queue": int(len(superseded_ids)),
        "n_primary_queue_cases": int(len(queue_df)),
        "n_cross_midnight_cases": int(cdf["cross_midnight"].sum()),
        "n_cross_year_cases": int(cdf["cross_year"].sum()),
        "n_rows_where_array_idx_ne_pair_idx": int((~audit_df["array_idx_equals_pair_idx"]).sum()),
        "pilot_unique_frames": int(pilot_req["total_unique_frames"]),
        "pilot_years": sorted(pilot_req["years"].keys()),
        "full_unique_frames": int(full_req["total_unique_frames"]),
        "full_years": sorted(full_req["years"].keys()),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out / "extraction_manifests" / "plan_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
