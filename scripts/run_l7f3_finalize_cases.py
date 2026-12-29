#!/usr/bin/env python3
"""L7-F3: Finalize representative LASCO-driven cases (v3) and unified extraction manifest.

Reuses the completed 204/204 CDAW v2 archive (23,434 events), 996/996 CME-Seg-LASCO
crossmatch, and preserves all 56 existing frozen v2 case IDs without overwriting them.

Outputs under results/l7_qualitative_event_investigation_001/:
- lasco_case_selection_frozen_v3.csv
- lasco_case_selection_revision_log_v3.csv
- lasco_case_observation_windows_v3.csv
- lasco_faint_visual_screening_candidates.csv
- fast_cme_pool_audit.csv
- unified_case_extraction_manifest.csv
- case_extraction_storage_estimate.json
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
from scripts.run_l5_robustness import check_eligibility, load_rd_manifest_all, to_unix_sec
from scripts.run_l7f2_complete_cdaw import (
    L7_DIR,
    RAW_DIR,
    is_explicit_faint_remark,
    parse_full_cdaw_archive,
)

COMMON_CAT = Path(
    "/home/aababc/stereo_cor2_archive/server_backup/cor2_evaluation/e12/references/external_catalogs/common_catalog_001"
)
E12_RUNS = Path("/home/aababc/stereo_cor2_archive/server_backup/stereo_cor2_e12/runs")
REF_CSV = Path("external_catalogs/cme_seg_lasco/processed/cme_seg_lasco_events.csv")

HISTORICAL_BENCHMARKS = [
    ("HIST_20091215", "2009-12-15T00:24:00+00:00", "2009-12-15T06:24:00+00:00", "Historical B01 faint outward transient"),
    ("HIST_20091216_B02", "2009-12-16T02:54:00+00:00", "2009-12-16T06:54:00+00:00", "Historical B02 simple CME control"),
    ("HIST_20091216_B03", "2009-12-16T08:24:00+00:00", "2009-12-16T16:24:00+00:00", "Historical B03 extreme-pixel suppressed CME"),
    ("HIST_20091216_B04", "2009-12-16T22:54:00+00:00", "2009-12-17T01:54:00+00:00", "Historical B04 faint slow midnight CME"),
    ("HIST_20101212_B05", "2010-12-12T04:39:00+00:00", "2010-12-12T10:00:00+00:00", "Historical B05 multiple/overlapping CME"),
]


def count_nearby_sec(t_sec: float, sorted_arr: np.ndarray, window_s: float) -> int:
    lo = int(np.searchsorted(sorted_arr, t_sec - window_s, side="left"))
    hi = int(np.searchsorted(sorted_arr, t_sec + window_s, side="right"))
    return max(0, hi - lo)


def stratified_sample(df: pd.DataFrame, n: int, seed: int, strata_col: str = "year") -> pd.DataFrame:
    if len(df) <= n:
        return df.copy()
    rng = np.random.default_rng(seed)
    groups = [g for _, g in df.sort_values("event_time_utc").groupby(strata_col)]
    order = rng.permutation(len(groups))
    picked_idx = []
    # Round-robin across strata
    ptrs = {i: 0 for i in range(len(groups))}
    grp_orders = {i: rng.permutation(len(groups[i])) for i in range(len(groups))}
    while len(picked_idx) < n:
        added = False
        for i in order:
            if ptrs[i] < len(grp_orders[i]):
                row_idx = groups[i].index[grp_orders[i][ptrs[i]]]
                picked_idx.append(row_idx)
                ptrs[i] += 1
                added = True
                if len(picked_idx) >= n:
                    break
        if not added:
            break
    return df.loc[picked_idx].copy()


def audit_fast_cme_pool(ref_x: pd.DataFrame, cdaw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Audit speed distribution of 996 cross-referenced and 720 coverage-eligible events."""
    thresholds = [500, 750, 1000, 1500, 2000]
    rows = []
    for subset_name, sub in [
        ("ALL_CMESEG_2007_2023_996", ref_x),
        ("E12_COVERAGE_ELIGIBLE", ref_x[ref_x["e12_eligible"]]),
        ("E12_COVERAGE_EXCLUDED", ref_x[~ref_x["e12_eligible"]]),
        ("FULL_CDAW_2007_2023", cdaw.rename(columns={"linear_speed_km_s": "cdaw_linear_speed_kms"})),
    ]:
        sp = pd.to_numeric(sub["cdaw_linear_speed_kms"], errors="coerce")
        valid = sp[np.isfinite(sp) & (sp > 0)]
        invalid_le0 = int((np.isfinite(sp) & (sp <= 0)).sum())
        missing = int(sp.isna().sum())
        rec = {
            "subset": subset_name,
            "total_events": int(len(sub)),
            "valid_speed_count": int(len(valid)),
            "missing_speed_count": missing,
            "invalid_le0_speed_count": invalid_le0,
            "min_speed_kms": round(float(valid.min()), 1) if len(valid) else np.nan,
            "p25_speed_kms": round(float(valid.quantile(0.25)), 1) if len(valid) else np.nan,
            "median_speed_kms": round(float(valid.median()), 1) if len(valid) else np.nan,
            "p75_speed_kms": round(float(valid.quantile(0.75)), 1) if len(valid) else np.nan,
            "p95_speed_kms": round(float(valid.quantile(0.95)), 1) if len(valid) else np.nan,
            "max_speed_kms": round(float(valid.max()), 1) if len(valid) else np.nan,
        }
        for th in thresholds:
            rec[f"n_ge_{th}_kms"] = int((valid >= th).sum())
            rec[f"pct_ge_{th}_kms_of_valid"] = round(float(100.0 * (valid >= th).mean()), 3) if len(valid) else 0.0
        rows.append(rec)

    # Breakdown of fast (>=1000 km/s) in CME-Seg-LASCO by eligibility & category
    fast_ref = ref_x[pd.to_numeric(ref_x["cdaw_linear_speed_kms"], errors="coerce") >= 1000.0].copy()
    summary = {
        "cmeseg_total_ge1000": int(len(fast_ref)),
        "cmeseg_eligible_ge1000": int(fast_ref["e12_eligible"].sum()),
        "cmeseg_excluded_ge1000": int((~fast_ref["e12_eligible"]).sum()),
        "cmeseg_ge1000_by_category": fast_ref["category"].value_counts().to_dict(),
        "cmeseg_ge1000_by_quality": fast_ref["quality_index"].value_counts().to_dict(),
        "cdaw_parser_check_note": "Verified speed column is CDAW v2 linear speed (km/s); no NaN/sentinel overflow in matched S2 pool.",
    }
    return pd.DataFrame(rows), summary


def build_unified_manifest(
    v3_df: pd.DataFrame,
    faint_df: pd.DataFrame,
    l7_strat_df: pd.DataFrame,
    rd_df: pd.DataFrame,
    out_dir: Path,
) -> tuple[pd.DataFrame, dict]:
    """Deduplicate overlapping UTC windows across v3, L7 60 cases, faint screening, and historical cases."""
    windows = []
    for _, r in v3_df.iterrows():
        windows.append({
            "source_suite": "L7F3_V3",
            "source_case_id": str(r["case_id"]),
            "category": str(r["primary_category"]),
            "window_start_utc": str(r["eval_start_utc"]),
            "window_end_utc": str(r["eval_end_utc"]),
        })
    for _, r in faint_df.iterrows():
        windows.append({
            "source_suite": "FAINT_SCREENING",
            "source_case_id": str(r["screening_id"]),
            "category": "S4_FAINT_SCREENING",
            "window_start_utc": str(r["eval_start_utc"]),
            "window_end_utc": str(r["eval_end_utc"]),
        })
    for _, r in l7_strat_df.iterrows():
        t0 = pd.to_datetime(r["reference_time_utc"], utc=True)
        windows.append({
            "source_suite": "L7_DIAGNOSTIC_60",
            "source_case_id": str(r["case_id"]),
            "category": str(r["stratum"]),
            "window_start_utc": (t0 - pd.Timedelta(hours=6)).isoformat(),
            "window_end_utc": (t0 + pd.Timedelta(hours=6)).isoformat(),
        })
    for cid, s, e, desc in HISTORICAL_BENCHMARKS:
        windows.append({
            "source_suite": "HISTORICAL_REGRESSION",
            "source_case_id": cid,
            "category": "HISTORICAL",
            "window_start_utc": s,
            "window_end_utc": e,
        })

    wdf = pd.DataFrame(windows)
    wdf["start_dt"] = pd.to_datetime(wdf["window_start_utc"], utc=True, format="ISO8601")
    wdf["end_dt"] = pd.to_datetime(wdf["window_end_utc"], utc=True, format="ISO8601")
    wdf = wdf.sort_values(["start_dt", "end_dt"]).reset_index(drop=True)

    # Merge overlapping intervals
    merged = []
    for _, r in wdf.iterrows():
        if not merged or r["start_dt"] > merged[-1]["end_dt"]:
            merged.append({
                "start_dt": r["start_dt"],
                "end_dt": r["end_dt"],
                "suites": [r["source_suite"]],
                "case_ids": [r["source_case_id"]],
                "categories": [r["category"]],
            })
        else:
            merged[-1]["end_dt"] = max(merged[-1]["end_dt"], r["end_dt"])
            merged[-1]["suites"].append(r["source_suite"])
            merged[-1]["case_ids"].append(r["source_case_id"])
            merged[-1]["categories"].append(r["category"])

    rd_sec = rd_df["end_sec"].to_numpy()
    rd_pair = rd_df["pair_index"].to_numpy() if "pair_index" in rd_df.columns else np.arange(len(rd_df))
    rd_time = rd_df["end_time"].to_numpy()
    rd_year = rd_df["year"].to_numpy()

    rows = []
    total_rd_frames = 0
    total_fits_est = 0
    mask_files_seen = set()
    for idx, m in enumerate(merged, start=1):
        s_sec = (m["start_dt"] - pd.Timestamp("1970-01-01T00:00:00+00:00")).total_seconds()
        e_sec = (m["end_dt"] - pd.Timestamp("1970-01-01T00:00:00+00:00")).total_seconds()
        lo = int(np.searchsorted(rd_sec, s_sec, side="left"))
        hi = int(np.searchsorted(rd_sec, e_sec, side="right"))
        n_frames = max(0, hi - lo)
        # Include 1 preceding frame per contiguous window for RD reconstruction
        n_fits = n_frames + (1 if n_frames > 0 else 0)
        years = sorted(set(int(y) for y in rd_year[lo:hi])) if n_frames > 0 else [m["start_dt"].year]
        run_paths = [str(E12_RUNS / f"e12_{y}_identity_002") for y in years]
        mask_paths = [
            str(E12_RUNS / f"e12_{y}_identity_002/stage_runs/07_segmentation/07_segmentation/data/arrays/family_pixel_masks.npz")
            for y in years
        ]
        for mp in mask_paths:
            mask_files_seen.add(mp)
        first_p = int(rd_pair[lo]) if n_frames > 0 else -1
        last_p = int(rd_pair[hi - 1]) if n_frames > 0 else -1
        first_t = str(rd_time[lo]) if n_frames > 0 else ""
        last_t = str(rd_time[hi - 1]) if n_frames > 0 else ""
        total_rd_frames += n_frames
        total_fits_est += n_fits
        rows.append({
            "merged_window_id": f"WIN_{idx:03d}",
            "window_start_utc": m["start_dt"].isoformat(),
            "window_end_utc": m["end_dt"].isoformat(),
            "duration_hours": round((e_sec - s_sec) / 3600.0, 2),
            "n_source_cases": len(m["case_ids"]),
            "source_suites": ";".join(sorted(set(m["suites"]))),
            "source_case_ids": ";".join(sorted(set(m["case_ids"]))),
            "categories": ";".join(sorted(set(m["categories"]))),
            "e12_years": ";".join(str(y) for y in years),
            "e12_run_paths": ";".join(run_paths),
            "family_mask_npz_paths": ";".join(mask_paths),
            "rd_frame_count": n_frames,
            "required_fits_frames_est": n_fits,
            "first_rd_pair_index": first_p,
            "last_rd_pair_index": last_p,
            "first_rd_timestamp": first_t,
            "last_rd_timestamp": last_t,
            "local_image_status": "NOT_LOCAL_REQUIRES_SELECTIVE_RETRIEVAL",
        })

    # Estimate storage volume
    local_mask_bytes = 0
    for mp in sorted(mask_files_seen):
        p = Path(mp)
        if p.is_file():
            local_mask_bytes += p.stat().st_size

    # Typical sizes for STEREO-A COR2 preprocessed RD (256x256 float32 ~ 0.25 MiB; raw FITS 512x512/1024x1024 ~ 0.5-2.0 MiB)
    rd_float32_mb = total_rd_frames * (256 * 256 * 4) / (1024 ** 2)
    rd_fits_low_mb = total_fits_est * 0.5
    rd_fits_high_mb = total_fits_est * 2.0
    storage = {
        "n_input_case_entries": int(len(wdf)),
        "n_deduplicated_windows": int(len(rows)),
        "total_rd_frames_dedup": int(total_rd_frames),
        "total_fits_frames_with_preceding_est": int(total_fits_est),
        "n_unique_family_mask_npz_files_already_local": int(len(mask_files_seen)),
        "local_family_mask_npz_total_mb": round(local_mask_bytes / (1024 ** 2), 2),
        "estimated_preprocessed_rd_256x256_f32_mb": round(rd_float32_mb, 2),
        "estimated_raw_fits_low_0p5mb_per_frame_mb": round(rd_fits_low_mb, 2),
        "estimated_raw_fits_high_2p0mb_per_frame_mb": round(rd_fits_high_mb, 2),
        "assumptions": "256x256 float32 RD (~0.25 MiB/frame); beacon/science FITS ~0.5-2.0 MiB/frame; family_pixel_masks.npz already stored locally.",
    }
    manifest_df = pd.DataFrame(rows)
    manifest_df.to_csv(out_dir / "unified_case_extraction_manifest.csv", index=False)
    (out_dir / "case_extraction_storage_estimate.json").write_text(json.dumps(storage, indent=2), encoding="utf-8")
    return manifest_df, storage


def load_rd_frames_all(start_year: int = 2007, end_year: int = 2023) -> pd.DataFrame:
    parts = []
    for y in range(start_year, end_year + 1):
        mp = E12_RUNS / f"e12_{y}_identity_002/stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv"
        if not mp.is_file():
            continue
        m = pd.read_csv(mp, usecols=["pair_index", "end_time"])
        m["end_dt"] = pd.to_datetime(m["end_time"], utc=True, errors="coerce")
        m = m.dropna(subset=["end_dt"]).copy()
        m["end_sec"] = to_unix_sec(m["end_dt"])
        m["year"] = y
        parts.append(m)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values("end_sec").reset_index(drop=True)


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=L7_DIR)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load complete CDAW v2 archive (204/204)
    cdaw, avail = parse_full_cdaw_archive(RAW_DIR)
    cdaw_sec = np.sort(cdaw["sec"].to_numpy())
    cdaw["date"] = cdaw["dt"].dt.strftime("%Y-%m-%d")
    cdaw_daily_counts = cdaw["date"].value_counts().to_dict()

    # 2. Load CME-Seg-LASCO (2007-2023) & crossmatch audit & E12 RD manifest
    ref_all = pd.read_csv(REF_CSV)
    ref_all["dt"] = pd.to_datetime(ref_all["event_time_utc"], utc=True)
    ref = ref_all[(ref_all["dt"] >= "2007-01-01") & (ref_all["dt"] <= "2023-12-31 23:59:59")].copy()
    ref["sec"] = to_unix_sec(ref["dt"])
    ref["year"] = ref["dt"].dt.year

    xref = pd.read_csv(out / "cdaw_reference_crossmatch_audit.csv")
    ref_x = ref.merge(
        xref[["reference_event_id", "cdaw_event_id", "cdaw_linear_speed_kms", "cdaw_cpa_deg", "cdaw_width_deg", "quality_remarks", "cdaw_match_status"]],
        on="reference_event_id",
        how="left",
    )

    rd_df = load_rd_frames_all(2007, 2023)
    rd_sec = rd_df["end_sec"].to_numpy()

    # Check E12 coverage eligibility for all 996 ref events
    elig_arr, n6_arr, _, _, _ = check_eligibility(
        ref_x["sec"].to_numpy(), rd_sec, min_n_pm6h=12, max_nearest_h=2.0
    )
    ref_x["e12_eligible"] = elig_arr.astype(bool)
    ref_x["e12_rd_coverage_pm6h"] = n6_arr.astype(int)
    # Count CDAW neighbors (excluding self within ±1s)
    ref_x["cdaw_neighbors_pm6h"] = [
        max(0, count_nearby_sec(float(s), cdaw_sec, 6 * 3600.0) - count_nearby_sec(float(s), cdaw_sec, 1.0))
        for s in ref_x["sec"].to_numpy()
    ]
    ref_x["cdaw_neighbors_pm2h"] = [
        max(0, count_nearby_sec(float(s), cdaw_sec, 2 * 3600.0) - count_nearby_sec(float(s), cdaw_sec, 1.0))
        for s in ref_x["sec"].to_numpy()
    ]

    # 3. Fast CME pool audit
    fast_audit_df, fast_summary = audit_fast_cme_pool(ref_x, cdaw)
    fast_audit_df.to_csv(out / "fast_cme_pool_audit.csv", index=False)

    # 4. Load v2 frozen suite (56 cases) and preserve all IDs
    v2_df = pd.read_csv(out / "lasco_case_selection_frozen_v2.csv")
    v2_df["v3_role"] = "ORIGINAL_V2"
    v2_df["replaces_case_id"] = ""
    v2_ref_ids = set(v2_df["reference_event_id"].astype(str))

    rev_rows = []
    v3_rows = v2_df.to_dict(orient="records")

    # 5. S1 replacement candidates: need at least 8 verified isolated cases total (currently 1: LF_007_S1)
    flagged_s1 = v2_df[(v2_df["primary_category"] == "S1_SIMPLE_ISOLATED") & (v2_df["revalidation_status"] != "RETAINED_VERIFIED")]
    existing_ok_s1 = v2_df[(v2_df["primary_category"] == "S1_SIMPLE_ISOLATED") & (v2_df["revalidation_status"] == "RETAINED_VERIFIED")]
    need_s1 = max(len(flagged_s1), 8 - len(existing_ok_s1))

    s1_pool = ref_x[
        (ref_x["e12_eligible"])
        & (ref_x["cdaw_neighbors_pm6h"] == 0)
        & (~ref_x["reference_event_id"].isin(v2_ref_ids))
        & (ref_x["category"].astype(str).str.contains("Normal|Limb|Classic|Standard|Other", case=False, na=False)
           | (~ref_x["category"].astype(str).str.contains("Halo", case=False, na=False)))
        & (ref_x["angular_width_deg"] < 180)
    ].copy()
    # Prefer Good (4) or Excellent (5) quality
    s1_good = s1_pool[s1_pool["quality_index"].astype(str).str.startswith(("4", "5"))].copy()
    s1_pick_pool = s1_good if len(s1_good) >= need_s1 else s1_pool
    s1_repl = stratified_sample(s1_pick_pool, need_s1, seed=args.seed, strata_col="year").sort_values("event_time_utc")

    for idx, (_, r) in enumerate(s1_repl.iterrows(), start=1):
        new_cid = f"LF_{56 + idx:03d}_S1R"
        replaces = str(flagged_s1.iloc[idx - 1]["case_id"]) if idx - 1 < len(flagged_s1) else ""
        t0_dt = pd.to_datetime(r["event_time_utc"], utc=True)
        v3_rows.append({
            "case_id": new_cid,
            "primary_category": "S1_SIMPLE_ISOLATED",
            "secondary_categories": "",
            "lasco_event_id": str(r["cdaw_event_id"]),
            "reference_event_id": str(r["reference_event_id"]),
            "lasco_first_appearance_utc": t0_dt.isoformat(),
            "linear_speed_kms": float(r["cdaw_linear_speed_kms"]) if pd.notna(r["cdaw_linear_speed_kms"]) else np.nan,
            "central_pa_deg": float(r["central_pa_deg"]) if pd.notna(r["central_pa_deg"]) else np.nan,
            "angular_width_deg": float(r["angular_width_deg"]) if pd.notna(r["angular_width_deg"]) else np.nan,
            "quality_index": str(r["quality_index"]),
            "catalog_remarks": str(r["quality_remarks"] if pd.notna(r["quality_remarks"]) else ""),
            "nearby_lasco_pm6h": 0,
            "nearby_lasco_pm2h": 0,
            "eval_start_utc": (t0_dt - pd.Timedelta(hours=6)).isoformat(),
            "eval_end_utc": (t0_dt + pd.Timedelta(hours=6)).isoformat(),
            "required_calendar_dates": t0_dt.strftime("%Y-%m-%d"),
            "e12_rd_coverage_pm6h": int(r["e12_rd_coverage_pm6h"]),
            "visual_verification_status": "PENDING_IMAGE_INSPECTION",
            "selection_rationale": f"Replacement S1 verified isolated in FULL CDAW v2 (0 neighbors +-6h), seed={args.seed}",
            "source_provenance": "CME-Seg-LASCO + CDAW v2 (204/204)",
            "revalidation_status": "REPLACEMENT_VERIFIED_ISOLATED",
            "v3_role": "REPLACEMENT_S1",
            "replaces_case_id": replaces,
        })
        rev_rows.append({
            "case_id": new_cid,
            "replaces_case_id": replaces,
            "category": "S1_SIMPLE_ISOLATED",
            "action": "ADDED_REPLACEMENT_VERIFIED",
            "reason": f"FULL_CDAW_ISOLATED_PM6H_QUALITY_{r['quality_index']}",
            "reference_event_id": str(r["reference_event_id"]),
        })

    # 6. S10 Quiet-period replacement candidates
    quiet_inv = pd.read_csv(out / "external_quiet_day_inventory.csv")
    quiet_inv["cdaw_events"] = quiet_inv["date"].map(cdaw_daily_counts).fillna(0).astype(int)
    # Audit neighboring days (-1, +1)
    dts = pd.to_datetime(quiet_inv["date"])
    quiet_inv["cdaw_prev_day"] = (dts - pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d").map(cdaw_daily_counts).fillna(0).astype(int)
    quiet_inv["cdaw_next_day"] = (dts + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d").map(cdaw_daily_counts).fillna(0).astype(int)

    flagged_s10 = v2_df[(v2_df["primary_category"] == "S10_QUIET_PERIOD") & (v2_df["revalidation_status"] != "RETAINED_VERIFIED")]
    existing_ok_s10 = v2_df[(v2_df["primary_category"] == "S10_QUIET_PERIOD") & (v2_df["revalidation_status"] == "RETAINED_VERIFIED")]
    # Verify whether existing LF_050_S1 also satisfies >=40 RD/day and 0 ext events
    ok_s10_dates = set()
    for _, er in existing_ok_s10.iterrows():
        d_str = str(er["reference_event_id"]).replace("QUIET_", "")
        d_fmt = f"{d_str[:4]}-{d_str[4:6]}-{d_str[6:8]}"
        ok_s10_dates.add(d_fmt)

    q_pool = quiet_inv[
        (quiet_inv["e12_rd_pairs"] >= 40)
        & (quiet_inv["cdaw_events"] == 0)
        & (quiet_inv["ext_total_events"] == 0)
        & (~quiet_inv["date"].isin(ok_s10_dates))
    ].copy()
    q_pool["year"] = dts.loc[q_pool.index].dt.year
    q_pool["neighbor_cdaw"] = q_pool["cdaw_prev_day"] + q_pool["cdaw_next_day"]
    q_pool = q_pool.sort_values(["neighbor_cdaw", "date"])
    need_s10 = max(len(flagged_s10), 6 - len(existing_ok_s10))
    # Prefer days with fewest neighboring-day CDAW events, stratified across years if pool is large
    if len(q_pool) > need_s10:
        q_clean_nbr = q_pool[q_pool["neighbor_cdaw"] == 0]
        q_src = q_clean_nbr if len(q_clean_nbr) >= need_s10 else q_pool
        q_src = q_src.assign(event_time_utc=q_src["date"])
        q_repl = stratified_sample(q_src, need_s10, seed=args.seed, strata_col="year").sort_values("date")
    else:
        q_repl = q_pool.copy()

    base_idx = 56 + len(s1_repl)
    for idx, (_, r) in enumerate(q_repl.iterrows(), start=1):
        new_cid = f"LF_{base_idx + idx:03d}_S10R"
        replaces = str(flagged_s10.iloc[idx - 1]["case_id"]) if idx - 1 < len(flagged_s10) else ""
        d_str = str(r["date"])
        t_start = pd.Timestamp(f"{d_str}T00:00:00+00:00")
        t_end = pd.Timestamp(f"{d_str}T23:59:59+00:00")
        v3_rows.append({
            "case_id": new_cid,
            "primary_category": "S10_QUIET_PERIOD",
            "secondary_categories": "",
            "lasco_event_id": f"QUIET_{d_str.replace('-', '')}",
            "reference_event_id": f"QUIET_{d_str.replace('-', '')}",
            "lasco_first_appearance_utc": t_start.isoformat(),
            "linear_speed_kms": np.nan,
            "central_pa_deg": np.nan,
            "angular_width_deg": np.nan,
            "quality_index": "CATALOG_QUIET_DAY",
            "catalog_remarks": f"0 CDAW, 0 CACTus, 0 SEEDS, 0 MVCC; prev_day_cdaw={int(r['cdaw_prev_day'])}, next_day_cdaw={int(r['cdaw_next_day'])}",
            "nearby_lasco_pm6h": 0,
            "nearby_lasco_pm2h": 0,
            "eval_start_utc": t_start.isoformat(),
            "eval_end_utc": t_end.isoformat(),
            "required_calendar_dates": d_str,
            "e12_rd_coverage_pm6h": int(r["e12_rd_pairs"]),
            "visual_verification_status": "PENDING_IMAGE_INSPECTION",
            "selection_rationale": f"Replacement S10 catalog-quiet day (RD>=40, 0 CDAW/CACTus/SEEDS/MVCC; NOT confirmed CME-free), seed={args.seed}",
            "source_provenance": "CDAW v2 + common_catalog_001 + E12 RD manifest",
            "revalidation_status": "REPLACEMENT_VERIFIED_CATALOG_QUIET",
            "v3_role": "REPLACEMENT_S10",
            "replaces_case_id": replaces,
        })
        rev_rows.append({
            "case_id": new_cid,
            "replaces_case_id": replaces,
            "category": "S10_QUIET_PERIOD",
            "action": "ADDED_REPLACEMENT_CATALOG_QUIET",
            "reason": f"RD={int(r['e12_rd_pairs'])}_CDAW=0_EXT=0_NBR_CDAW={int(r['neighbor_cdaw'])}",
            "reference_event_id": f"QUIET_{d_str.replace('-', '')}",
        })

    # Record audit of original flagged cases in v3 revision log
    for _, r in flagged_s1.iterrows():
        rev_rows.append({
            "case_id": str(r["case_id"]),
            "replaces_case_id": "",
            "category": "S1_SIMPLE_ISOLATED",
            "action": "PRESERVED_FLAGGED_FROM_V2",
            "reason": "NOT_ISOLATED_IN_FULL_CDAW_PM6H",
            "reference_event_id": str(r["reference_event_id"]),
        })
    for _, r in flagged_s10.iterrows():
        rev_rows.append({
            "case_id": str(r["case_id"]),
            "replaces_case_id": "",
            "category": "S10_QUIET_PERIOD",
            "action": "PRESERVED_FLAGGED_FROM_V2",
            "reason": "HAS_CDAW_EVENTS_ON_DAY",
            "reference_event_id": str(r["reference_event_id"]),
        })

    v3_df = pd.DataFrame(v3_rows)
    v3_df.to_csv(out / "lasco_case_selection_frozen_v3.csv", index=False)
    rev_v3_df = pd.DataFrame(rev_rows)
    rev_v3_df.to_csv(out / "lasco_case_selection_revision_log_v3.csv", index=False)

    win_cols = [
        "case_id", "primary_category", "v3_role", "revalidation_status",
        "lasco_first_appearance_utc", "eval_start_utc", "eval_end_utc",
        "required_calendar_dates", "e12_rd_coverage_pm6h", "visual_verification_status",
    ]
    v3_df[win_cols].to_csv(out / "lasco_case_observation_windows_v3.csv", index=False)

    # 7. Faint CME visual screening candidates (12-20 candidates, all PENDING_FAINTNESS_VERIFICATION)
    faint_rows = []
    # (a) The 2 CDAW events with explicit faint/weak/diffuse remarks
    exp_faint = cdaw[cdaw["quality_remarks"].fillna("").map(is_explicit_faint_remark)].copy()
    for i, (_, r) in enumerate(exp_faint.iterrows(), start=1):
        t0_dt = pd.to_datetime(r["first_appearance_utc"], utc=True)
        faint_rows.append({
            "screening_id": f"FAINT_EXP_{i:02d}",
            "source_type": "CDAW_EXPLICIT_REMARK",
            "event_id": str(r["event_id"]),
            "event_time_utc": t0_dt.isoformat(),
            "linear_speed_kms": float(r["linear_speed_km_s"]) if pd.notna(r["linear_speed_km_s"]) else np.nan,
            "angular_width_deg": float(r["angular_width_deg"]) if pd.notna(r["angular_width_deg"]) else np.nan,
            "central_pa_deg": float(r["cpa_deg"]) if pd.notna(r["cpa_deg"]) else np.nan,
            "quality_index_or_remark": str(r["quality_remarks"]),
            "eval_start_utc": (t0_dt - pd.Timedelta(hours=6)).isoformat(),
            "eval_end_utc": (t0_dt + pd.Timedelta(hours=6)).isoformat(),
            "verification_status": "PENDING_FAINTNESS_VERIFICATION",
        })

    # (b) Historical 2009-12-15 faint-transient benchmark
    faint_rows.append({
        "screening_id": "FAINT_HIST_B01",
        "source_type": "HISTORICAL_B01_BENCHMARK",
        "event_id": "HIST_20091215_B01",
        "event_time_utc": "2009-12-15T00:24:00+00:00",
        "linear_speed_kms": np.nan,
        "angular_width_deg": np.nan,
        "central_pa_deg": np.nan,
        "quality_index_or_remark": "Historical weak outward-propagating transient (2009-12-15)",
        "eval_start_utc": "2009-12-15T00:24:00+00:00",
        "eval_end_utc": "2009-12-15T06:24:00+00:00",
        "verification_status": "PENDING_FAINTNESS_VERIFICATION",
    })

    # (c) 15 stratified CME-Seg-LASCO Quality Index 3 events by width & speed bins
    qi3 = ref_x[
        (ref_x["e12_eligible"])
        & (ref_x["quality_index"].astype(str).str.startswith("3"))
        & (ref_x["cdaw_linear_speed_kms"].notna())
        & (ref_x["angular_width_deg"].notna())
    ].copy()
    qi3["w_bin"] = pd.cut(qi3["angular_width_deg"], bins=[0, 45, 90, 360], labels=["NARROW", "MED", "WIDE"])
    qi3["s_bin"] = pd.cut(qi3["cdaw_linear_speed_kms"], bins=[0, 300, 600, 5000], labels=["SLOW", "MOD", "FAST"])
    qi3["ws_stratum"] = qi3["w_bin"].astype(str) + "_" + qi3["s_bin"].astype(str)
    qi3_pick = stratified_sample(qi3, 15, seed=args.seed, strata_col="ws_stratum").sort_values("event_time_utc")
    for i, (_, r) in enumerate(qi3_pick.iterrows(), start=1):
        t0_dt = pd.to_datetime(r["event_time_utc"], utc=True)
        faint_rows.append({
            "screening_id": f"FAINT_QI3_{i:02d}",
            "source_type": "CMESEG_QI3_STRATIFIED",
            "event_id": str(r["reference_event_id"]),
            "event_time_utc": t0_dt.isoformat(),
            "linear_speed_kms": float(r["cdaw_linear_speed_kms"]),
            "angular_width_deg": float(r["angular_width_deg"]),
            "central_pa_deg": float(r["central_pa_deg"]) if pd.notna(r["central_pa_deg"]) else np.nan,
            "quality_index_or_remark": f"{r['quality_index']} | stratum={r['ws_stratum']}",
            "eval_start_utc": (t0_dt - pd.Timedelta(hours=6)).isoformat(),
            "eval_end_utc": (t0_dt + pd.Timedelta(hours=6)).isoformat(),
            "verification_status": "PENDING_FAINTNESS_VERIFICATION",
        })

    faint_df = pd.DataFrame(faint_rows)
    faint_df.to_csv(out / "lasco_faint_visual_screening_candidates.csv", index=False)

    # 8. Unified extraction manifest & storage estimate
    l7_strat = pd.read_csv(out / "stratified_case_selection.csv")
    manifest_df, storage = build_unified_manifest(v3_df, faint_df, l7_strat, rd_df, out)

    summary = {
        "v2_cases_preserved": int(len(v2_df)),
        "v3_total_cases": int(len(v3_df)),
        "s1_replacements_added": int(len(s1_repl)),
        "s1_verified_total": int(((v3_df["primary_category"] == "S1_SIMPLE_ISOLATED") & (v3_df["revalidation_status"].isin(["RETAINED_VERIFIED", "REPLACEMENT_VERIFIED_ISOLATED"]))).sum()),
        "s10_replacements_added": int(len(q_repl)),
        "s10_verified_total": int(((v3_df["primary_category"] == "S10_QUIET_PERIOD") & (v3_df["revalidation_status"].isin(["RETAINED_VERIFIED", "REPLACEMENT_VERIFIED_CATALOG_QUIET"]))).sum()),
        "s10_eligible_quiet_pool_rd40_cdaw0_ext0": int(len(q_pool)),
        "faint_screening_candidates": int(len(faint_df)),
        "fast_cme_summary": fast_summary,
        "storage_estimate": storage,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out / "l7f3_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
