"""L7-F: Independent LASCO-Driven Representative CME Case Selection (S1-S10).

Strictly freezes the candidate list from CME-Seg-LASCO + CDAW v2 metadata
BEFORE inspecting E12 detection outputs, then performs a post-freeze cross-check
against E12 Identity, E12 R1, CACTus, SEEDS, MVCC, and historical benchmarks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_l5_robustness import (
    ARCHIVE, fast_match_flags, load_rd_manifest_all, check_eligibility, to_unix_sec,
)

COMMON_CAT = Path("/home/aababc/stereo_cor2_archive/server_backup/cor2_evaluation/e12/references/external_catalogs/common_catalog_001")
L7_DIR = Path("results/l7_qualitative_event_investigation_001")
HISTORICAL_DATES = ["2009-12-15", "2009-12-16", "2009-12-17", "2010-12-12", "2010-12-21", "2024-05-10"]


def assign_physical_categories(row: pd.Series, nearby_pm6h: int, nearby_pm2h: int) -> list[str]:
    """Assign ALL applicable metadata-derived physical categories (no E12 info used!)."""
    cats = []
    cat_str = str(row.get("category", ""))
    qi = str(row.get("quality_index", ""))
    w = row.get("angular_width_deg", np.nan)
    spd = row.get("cdaw_linear_speed_kms", np.nan)
    rem = str(row.get("quality_remarks", "")).lower()

    if cat_str == "Limb CME" and ("4 (" in qi or "5 (" in qi) and nearby_pm6h == 0:
        cats.append("S1_SIMPLE_ISOLATED")
    if np.isfinite(spd) and spd >= 1000.0:
        cats.append("S2_FAST_GE1000")
    if np.isfinite(spd) and spd <= 300.0:
        cats.append("S3_SLOW_LE300")
    if ("faint" in rem or "weak" in rem or "diffuse" in rem):
        cats.append("S4_FAINT_EXPLICIT_REMARK")
    if cat_str == "Full Halo CME" or (np.isfinite(w) and w >= 360.0):
        cats.append("S5_FULL_HALO")
    if cat_str == "Partial Halo CME":
        cats.append("S6_PARTIAL_HALO")
    if cat_str == "Narrow CME" or (np.isfinite(w) and w <= 30.0):
        cats.append("S7_NARROW_LE30")
    if nearby_pm2h >= 1:
        cats.append("S8_MULTIPLE_WITHIN_2H")
    if (nearby_pm2h >= 1 and np.isfinite(w) and w >= 120.0) or ("complex" in rem or "interact" in rem or "multiple" in rem):
        cats.append("S9_COMPLEX_CANDIDATE")
    return cats


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--ref-csv", type=Path, default=Path("external_catalogs/cme_seg_lasco/processed/cme_seg_lasco_events.csv"))
    p.add_argument("--cdaw-csv", type=Path, default=Path("external_catalogs/lasco_cdaw/processed/lasco_cdaw_benchmark_months.csv"))
    p.add_argument("--xref-csv", type=Path, default=Path("results/l3_human_refined_event_validation_001/cdaw_cross_reference.csv"))
    p.add_argument("--out-dir", type=Path, default=L7_DIR)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1. Load reference metadata (NO E12 pipeline event outputs loaded yet!)
    ref = pd.read_csv(args.ref_csv)
    ref["event_dt"] = pd.to_datetime(ref["event_time_utc"], utc=True)
    ref = ref[(ref["event_year"] >= 2007) & (ref["event_year"] <= 2023)].reset_index(drop=True)
    ref["event_sec"] = to_unix_sec(ref["event_dt"])

    if args.xref_csv.is_file():
        xr = pd.read_csv(args.xref_csv)
        ref = ref.merge(xr[["reference_event_id", "cdaw_event_id", "cdaw_linear_speed_kms", "cdaw_quality_flags", "cdaw_match_status"]], on="reference_event_id", how="left")
    else:
        ref["cdaw_event_id"] = ""; ref["cdaw_linear_speed_kms"] = np.nan; ref["cdaw_quality_flags"] = ""; ref["cdaw_match_status"] = ""

    # Merge remarks from CDAW monthly CSVs when available
    cdaw_all = pd.read_csv(args.cdaw_csv) if args.cdaw_csv.is_file() else pd.DataFrame()
    if not cdaw_all.empty:
        cdaw_all["dt"] = pd.to_datetime(cdaw_all["first_appearance_utc"], utc=True)
        cdaw_all["sec"] = to_unix_sec(cdaw_all["dt"])
        rem_map = dict(zip(cdaw_all["event_id"], cdaw_all["quality_remarks"].fillna("")))
        ref["quality_remarks"] = ref["cdaw_event_id"].map(rem_map).fillna("")
        cdaw_sec_sorted = np.sort(cdaw_all["sec"].to_numpy())
    else:
        ref["quality_remarks"] = ""
        cdaw_sec_sorted = np.array([], dtype=np.float64)

    # RD observation coverage only (not detection outcomes!)
    rd_sec, _ = load_rd_manifest_all(2007, 2023)
    elig, n_pm6_rd, near_h_rd, _, _ = check_eligibility(ref["event_sec"].to_numpy(), rd_sec, 12, 2.0)
    ref["e12_rd_eligible"] = elig
    ref["n_rd_pm6h"] = n_pm6_rd
    ref["nearest_rd_h"] = np.round(near_h_rd, 2)

    # Neighbor counts among CME-Seg-LASCO + CDAW events (strictly LASCO-side)
    ref_sec_sorted = np.sort(ref["event_sec"].to_numpy())
    nb_pool = np.sort(np.unique(np.concatenate([ref_sec_sorted, cdaw_sec_sorted]))) if len(cdaw_sec_sorted) else ref_sec_sorted

    inv_rows = []
    for _, r in ref.iterrows():
        ts = float(r["event_sec"])
        n6 = max(0, int(np.searchsorted(nb_pool, ts + 6*3600, "right") - np.searchsorted(nb_pool, ts - 6*3600, "left") - 1))
        n2 = max(0, int(np.searchsorted(nb_pool, ts + 2*3600, "right") - np.searchsorted(nb_pool, ts - 2*3600, "left") - 1))
        cats = assign_physical_categories(r, n6, n2)
        if not cats:
            cats = ["UNCLASSIFIED_ORDINARY"]
        inv_rows.append({
            "reference_event_id": r["reference_event_id"],
            "event_time_utc": r["event_time_utc"],
            "event_year": int(r["event_year"]),
            "category": r["category"],
            "quality_index": r["quality_index"],
            "central_pa_deg": r["central_pa_deg"],
            "angular_width_deg": r["angular_width_deg"],
            "cdaw_event_id": r.get("cdaw_event_id", ""),
            "cdaw_linear_speed_kms": r.get("cdaw_linear_speed_kms", np.nan),
            "quality_remarks": r["quality_remarks"],
            "nearby_lasco_pm6h": n6,
            "nearby_lasco_pm2h": n2,
            "e12_rd_eligible": bool(r["e12_rd_eligible"]),
            "n_rd_pm6h": int(r["n_rd_pm6h"]),
            "physical_categories": ";".join(cats),
            "primary_category": cats[0],
        })
    inv_df = pd.DataFrame(inv_rows)
    inv_df.to_csv(out / "lasco_physical_case_inventory.csv", index=False)

    # Multiple CME candidates table (S8)
    inv_df[inv_df["nearby_lasco_pm2h"] >= 1].sort_values("event_time_utc").to_csv(out / "lasco_multiple_cme_candidates.csv", index=False)

    # 2. FREEZE independent LASCO-driven sample (S1-S9 from eligible events, S10 quiet days from availability)
    elig_inv = inv_df[inv_df["e12_rd_eligible"]].copy()
    target_cats = [
        ("S1_SIMPLE_ISOLATED", 8, 6, 6),
        ("S2_FAST_GE1000", 6, 6, 6),
        ("S3_SLOW_LE300", 6, 6, 12),
        ("S4_FAINT_EXPLICIT_REMARK", 6, 6, 12),
        ("S5_FULL_HALO", 6, 6, 6),
        ("S6_PARTIAL_HALO", 6, 6, 6),
        ("S7_NARROW_LE30", 6, 6, 6),
        ("S8_MULTIPLE_WITHIN_2H", 6, 6, 12),
        ("S9_COMPLEX_CANDIDATE", 6, 6, 12),
    ]
    selected = []
    used_ids = set()
    case_num = 1
    for cname, quota, pad_pre_h, pad_post_h in target_cats:
        pool = elig_inv[elig_inv["physical_categories"].str.contains(cname, regex=False)].copy()
        pool = pool[~pool["reference_event_id"].isin(used_ids)]
        if pool.empty:
            continue
        # Stratify deterministically across years
        take = min(quota, len(pool))
        chosen = pool.sample(n=take, random_state=int(rng.integers(0, 1_000_000))).sort_values("event_time_utc")
        for _, r in chosen.iterrows():
            used_ids.add(r["reference_event_id"])
            dt0 = pd.to_datetime(r["event_time_utc"], utc=True)
            ws = dt0 - pd.Timedelta(hours=pad_pre_h)
            we = dt0 + pd.Timedelta(hours=pad_post_h)
            dates = pd.date_range(ws.normalize(), we.normalize(), freq="D").strftime("%Y-%m-%d").tolist()
            sec_cats = ";".join([c for c in r["physical_categories"].split(";") if c != cname])
            selected.append({
                "case_id": f"LF_{case_num:03d}_{cname[:2]}",
                "primary_category": cname,
                "secondary_categories": sec_cats,
                "lasco_event_id": r["cdaw_event_id"] if pd.notna(r["cdaw_event_id"]) and str(r["cdaw_event_id"]) else r["reference_event_id"],
                "reference_event_id": r["reference_event_id"],
                "lasco_first_appearance_utc": r["event_time_utc"],
                "linear_speed_kms": r["cdaw_linear_speed_kms"],
                "central_pa_deg": r["central_pa_deg"],
                "angular_width_deg": r["angular_width_deg"],
                "quality_index": r["quality_index"],
                "catalog_remarks": r["quality_remarks"],
                "nearby_lasco_pm6h": int(r["nearby_lasco_pm6h"]),
                "nearby_lasco_pm2h": int(r["nearby_lasco_pm2h"]),
                "eval_start_utc": ws.isoformat(),
                "eval_end_utc": we.isoformat(),
                "required_calendar_dates": ",".join(dates),
                "e12_rd_coverage_pm6h": int(r["n_rd_pm6h"]),
                "visual_verification_status": "PENDING_IMAGE_INSPECTION",
                "selection_rationale": f"Independent LASCO-driven sample for {cname} (seed={args.seed}, frozen pre-pipeline)",
                "source_provenance": "CME-Seg-LASCO + CDAW v2",
            })
            case_num += 1

    # Add S10 quiet observation periods (verified RD >= 40 pairs/day, 0 external catalog events, 0 CME-Seg-LASCO)
    av = pd.read_csv(COMMON_CAT / "daily_availability.csv")
    av = av[(av["date"] >= "2007-01-01") & (av["date"] <= "2023-12-31") & (av["e12_rd_pairs"] >= 40) &
            (av["cactus_monthly_status"] == "PARSED") & (av["seeds_monthly_status"] == "PARSED") & (av["mvcc_monthly_status"] == "PARSED")].copy()
    ev_ext = pd.read_csv(COMMON_CAT / "common_events_primary.csv", usecols=["catalog", "reference_day"])
    ext_days = set(ev_ext[ev_ext["catalog"].isin(["CACTus", "SEEDS", "MVCC"])]["reference_day"].dropna())
    ref_days = set(pd.to_datetime(ref["event_time_utc"], utc=True).dt.strftime("%Y-%m-%d"))
    q_days = av[~av["date"].isin(ext_days) & ~av["date"].isin(ref_days)].copy()
    if not q_days.empty:
        q_pick = q_days.sample(n=min(6, len(q_days)), random_state=int(rng.integers(0, 1_000_000))).sort_values("date")
        for _, qr in q_pick.iterrows():
            d_s = qr["date"]
            ws = pd.Timestamp(f"{d_s}T00:00:00Z")
            we = pd.Timestamp(f"{d_s}T23:59:59Z")
            selected.append({
                "case_id": f"LF_{case_num:03d}_S1",
                "primary_category": "S10_QUIET_PERIOD",
                "secondary_categories": "",
                "lasco_event_id": f"QUIET_{d_s.replace('-','')}",
                "reference_event_id": f"QUIET_{d_s.replace('-','')}",
                "lasco_first_appearance_utc": ws.isoformat(),
                "linear_speed_kms": np.nan, "central_pa_deg": np.nan, "angular_width_deg": np.nan,
                "quality_index": "N/A", "catalog_remarks": "Externally quiet day (NOT confirmed CME-free)",
                "nearby_lasco_pm6h": 0, "nearby_lasco_pm2h": 0,
                "eval_start_utc": ws.isoformat(), "eval_end_utc": we.isoformat(),
                "required_calendar_dates": d_s,
                "e12_rd_coverage_pm6h": int(qr["e12_rd_pairs"]),
                "visual_verification_status": "PENDING_IMAGE_INSPECTION",
                "selection_rationale": f"Verified RD>=40, 0 external/CME-Seg-LASCO catalog events (seed={args.seed})",
                "source_provenance": "daily_availability.csv + common_events_primary.csv",
            })
            case_num += 1

    frozen = pd.DataFrame(selected)
    frozen.to_csv(out / "lasco_case_selection_frozen.csv", index=False)
    frozen[["case_id", "primary_category", "lasco_first_appearance_utc", "eval_start_utc", "eval_end_utc", "required_calendar_dates", "e12_rd_coverage_pm6h"]].to_csv(out / "lasco_case_observation_windows.csv", index=False)
    frozen[["case_id", "primary_category", "lasco_event_id", "lasco_first_appearance_utc", "visual_verification_status"]].assign(notes="Requires selective RD frame inspection").to_csv(out / "lasco_case_visual_review_queue.csv", index=False)

    # 3. Historical benchmark cross-reference
    sel_dates = set(frozen["lasco_first_appearance_utc"].str.slice(0, 10))
    bm_rows = []
    for hd in HISTORICAL_DATES:
        bm_rows.append({
            "historical_date": hd,
            "in_cme_seg_lasco_period": hd < "2024-01-01",
            "overlaps_new_l7f_sample": hd in sel_dates,
            "note": "CDAW-based historical case outside 2002-2023 CME-Seg-LASCO" if hd == "2024-05-10" else "Historical regression benchmark",
        })
    pd.DataFrame(bm_rows).to_csv(out / "lasco_case_benchmark_crossreference.csv", index=False)

    # 4. POST-FREEZE pipeline cross-check (NOW we load E12 Identity, R1, CACTus, SEEDS, MVCC!)
    ev_all = pd.read_csv(COMMON_CAT / "common_events_primary.csv", usecols=["catalog", "reference_time_utc"], low_memory=False)
    ev_all["sec"] = to_unix_sec(pd.to_datetime(ev_all["reference_time_utc"], utc=True, errors="coerce"))
    ev_all = ev_all.dropna(subset=["sec"])
    cat_secs = {c: np.sort(ev_all[ev_all["catalog"] == c]["sec"].to_numpy()) for c in ("E12_IDENTITY", "E12_R1", "CACTus", "SEEDS", "MVCC")}

    cc_rows = []
    f_sec = to_unix_sec(pd.to_datetime(frozen["lasco_first_appearance_utc"], utc=True))
    for i, r in frozen.iterrows():
        t_q = np.array([f_sec[i]])
        row = {"case_id": r["case_id"], "primary_category": r["primary_category"], "lasco_first_appearance_utc": r["lasco_first_appearance_utc"]}
        for cname, csec in cat_secs.items():
            row[f"{cname}_pm2h"] = bool(fast_match_flags(t_q, csec, 7200.0)[0])
            row[f"{cname}_pm6h"] = bool(fast_match_flags(t_q, csec, 21600.0)[0])
        cc_rows.append(row)
    cc_df = pd.DataFrame(cc_rows)
    cc_df.to_csv(out / "lasco_case_pipeline_crosscheck.csv", index=False)

    summary = {
        "n_inventory_2007_2023": int(len(inv_df)),
        "n_eligible_inventory": int(len(elig_inv)),
        "n_frozen_selected_cases": int(len(frozen)),
        "selected_counts_by_category": frozen["primary_category"].value_counts().to_dict(),
        "available_pool_by_category": {cname: int(elig_inv["physical_categories"].str.contains(cname, regex=False).sum()) for cname, _, _, _ in target_cats},
        "s10_quiet_pool_days": int(len(q_days)),
        "e12_identity_match_pm6h_by_cat": {k: f"{int(g['E12_IDENTITY_pm6h'].sum())}/{len(g)}" for k, g in cc_df.groupby("primary_category")},
        "visual_verification_status": "PENDING_IMAGE_INSPECTION",
    }
    (out / "lasco_case_selection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] L7-F completed in {time.time() - t0:.1f}s | {len(frozen)} frozen cases -> {out}", flush=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
