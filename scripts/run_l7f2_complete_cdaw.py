"""L7-F2: Complete 2007-2023 CDAW v2 cross-match, S2/S4 selection, and v2 revalidation.

Reuses existing raw CDAW v2 monthly files (external_catalogs/lasco_cdaw/raw/)
and existing L7-F frozen selection (preserving all 50 original identifiers!).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.fetch_and_parse_lasco_cdaw import BASE_URL, parse_cdaw_text
from scripts.run_l5_robustness import load_rd_manifest_all, check_eligibility, to_unix_sec

RAW_DIR = Path("external_catalogs/lasco_cdaw/raw")
L7_DIR = Path("results/l7_qualitative_event_investigation_001")
FAINT_TERMS = ("faint", "weak", "diffuse")


def is_explicit_faint_remark(text: str) -> bool:
    t = str(text or "").lower()
    return any(term in t for term in FAINT_TERMS)


def parse_full_cdaw_archive(raw_dir: Path = RAW_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse all available 2007-2023 CDAW v2 monthly text files and audit availability."""
    avail_rows = []
    dfs = []
    for y in range(2007, 2024):
        for m in range(1, 13):
            ym = f"{y}_{m:02d}"
            fp = raw_dir / f"univ{ym}.txt"
            url = f"{BASE_URL}/univ{ym}.txt"
            if not fp.is_file() or fp.stat().st_size < 200:
                avail_rows.append({
                    "month": ym, "status": "MISSING_OR_FAILED", "bytes": 0,
                    "sha256": "", "parsed_events": 0, "url": url,
                })
                continue
            raw_b = fp.read_bytes()
            sha = hashlib.sha256(raw_b).hexdigest()
            df_m = parse_cdaw_text(raw_b.decode("latin-1", errors="replace"), source_file=fp.name, source_url=url)
            avail_rows.append({
                "month": ym, "status": "PARSED_OK" if len(df_m) > 0 else "VALID_ZERO_EVENTS",
                "bytes": len(raw_b), "sha256": sha[:16], "parsed_events": int(len(df_m)), "url": url,
            })
            if not df_m.empty:
                dfs.append(df_m)
    cdaw = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    if not cdaw.empty:
        cdaw["dt"] = pd.to_datetime(cdaw["first_appearance_utc"], utc=True)
        cdaw["sec"] = to_unix_sec(cdaw["dt"])
    return cdaw, pd.DataFrame(avail_rows)


def crossmatch_ref_to_cdaw(ref: pd.DataFrame, cdaw: pd.DataFrame, avail_months: set[str]) -> pd.DataFrame:
    rows = []
    for _, r in ref.iterrows():
        dt0 = pd.to_datetime(r["event_time_utc"], utc=True)
        ym = dt0.strftime("%Y_%m")
        if ym not in avail_months:
            rows.append({
                "reference_event_id": r["reference_event_id"], "event_time_utc": r["event_time_utc"],
                "cdaw_month_available": False, "cdaw_event_id": "", "cdaw_linear_speed_kms": np.nan,
                "cdaw_cpa_deg": np.nan, "cdaw_width_deg": np.nan, "quality_remarks": "",
                "cdaw_match_status": "CDAW_MONTH_MISSING",
            })
            continue
        exact = cdaw[cdaw["dt"] == dt0]
        if len(exact) == 1:
            c = exact.iloc[0]; st = "EXACT_MATCH"
        elif len(exact) > 1:
            cpa_r = r.get("central_pa_deg", np.nan)
            if np.isfinite(cpa_r) and exact["cpa_deg"].notna().any():
                dists = ((exact["cpa_deg"] - cpa_r + 180) % 360 - 180).abs()
                c = exact.loc[dists.idxmin()]
                st = "EXACT_TIME_MULTI_CPA_RESOLVED" if dists.min() <= 30 else "AMBIGUOUS_EXACT_TIME"
            else:
                c = exact.iloc[0]; st = "AMBIGUOUS_EXACT_TIME"
        else:
            diffs = (cdaw["dt"] - dt0).abs().dt.total_seconds()
            near = cdaw[diffs <= 1800.0]
            if len(near) >= 1:
                c = near.loc[diffs.loc[near.index].idxmin()]; st = "NEAR_MATCH_LE_30M"
            else:
                c = None; st = "UNMATCHED_IN_CDAW_MONTH"
        if c is None:
            rows.append({
                "reference_event_id": r["reference_event_id"], "event_time_utc": r["event_time_utc"],
                "cdaw_month_available": True, "cdaw_event_id": "", "cdaw_linear_speed_kms": np.nan,
                "cdaw_cpa_deg": np.nan, "cdaw_width_deg": np.nan, "quality_remarks": "",
                "cdaw_match_status": st,
            })
        else:
            rows.append({
                "reference_event_id": r["reference_event_id"], "event_time_utc": r["event_time_utc"],
                "cdaw_month_available": True, "cdaw_event_id": str(c["event_id"]),
                "cdaw_linear_speed_kms": float(c["linear_speed_km_s"]) if pd.notna(c["linear_speed_km_s"]) else np.nan,
                "cdaw_cpa_deg": float(c["cpa_deg"]) if pd.notna(c["cpa_deg"]) else np.nan,
                "cdaw_width_deg": float(c["angular_width_deg"]) if pd.notna(c["angular_width_deg"]) else np.nan,
                "quality_remarks": str(c["quality_remarks"] if pd.notna(c["quality_remarks"]) else ""),
                "cdaw_match_status": st,
            })
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--ref-csv", type=Path, default=Path("external_catalogs/cme_seg_lasco/processed/cme_seg_lasco_events.csv"))
    p.add_argument("--v1-frozen", type=Path, default=L7_DIR / "lasco_case_selection_frozen.csv")
    p.add_argument("--out-dir", type=Path, default=L7_DIR)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    # 1. Parse full 2007-2023 CDAW v2 archive
    cdaw, avail = parse_full_cdaw_archive(RAW_DIR)
    avail.to_csv(out / "cdaw_full_archive_availability.csv", index=False)
    avail_months = set(avail[avail["status"].isin(["PARSED_OK", "VALID_ZERO_EVENTS"])]["month"])
    print(f"[CDAW] Months available: {len(avail_months)}/204 | Total parsed events: {len(cdaw)}", flush=True)

    # 2. Cross-match CME-Seg-LASCO (2007-2023)
    ref = pd.read_csv(args.ref_csv)
    ref["event_dt"] = pd.to_datetime(ref["event_time_utc"], utc=True)
    ref = ref[(ref["event_year"] >= 2007) & (ref["event_year"] <= 2023)].reset_index(drop=True)
    ref["event_sec"] = to_unix_sec(ref["event_dt"])
    xref = crossmatch_ref_to_cdaw(ref, cdaw, avail_months)
    xref.to_csv(out / "cdaw_reference_crossmatch_audit.csv", index=False)
    print(f"[XREF] Status counts: {xref['cdaw_match_status'].value_counts().to_dict()}", flush=True)

    ref_m = ref.merge(xref.drop(columns=["event_time_utc"]), on="reference_event_id", how="left")
    rd_sec, _ = load_rd_manifest_all(2007, 2023)
    elig, n_pm6_rd, _, _, _ = check_eligibility(ref_m["event_sec"].to_numpy(), rd_sec, 12, 2.0)
    ref_m["e12_rd_eligible"] = elig
    ref_m["n_rd_pm6h"] = n_pm6_rd

    cdaw_sec_sorted = np.sort(cdaw["sec"].to_numpy()) if not cdaw.empty else np.array([], dtype=np.float64)

    # Neighbor counts strictly from full CDAW v2 archive
    n6_arr, n2_arr = [], []
    for ts in ref_m["event_sec"].to_numpy():
        n6_arr.append(max(0, int(np.searchsorted(cdaw_sec_sorted, ts + 6*3600, "right") - np.searchsorted(cdaw_sec_sorted, ts - 6*3600, "left") - 1)))
        n2_arr.append(max(0, int(np.searchsorted(cdaw_sec_sorted, ts + 2*3600, "right") - np.searchsorted(cdaw_sec_sorted, ts - 2*3600, "left") - 1)))
    ref_m["cdaw_nearby_pm6h"] = n6_arr
    ref_m["cdaw_nearby_pm2h"] = n2_arr

    # 3. S2 (Fast >=1000 km/s) & S4 (Explicit faint/weak/diffuse remarks)
    elig_ref = ref_m[ref_m["e12_rd_eligible"]].copy()
    fast_pool = elig_ref[elig_ref["cdaw_linear_speed_kms"] >= 1000.0].copy()
    fast_pool.sort_values("cdaw_linear_speed_kms", ascending=False).to_csv(out / "lasco_fast_cme_candidates.csv", index=False)

    faint_pool = elig_ref[elig_ref["quality_remarks"].map(is_explicit_faint_remark)].copy()
    faint_pool.to_csv(out / "lasco_faint_cme_candidates.csv", index=False)
    print(f"[S2/S4] Eligible S2 Fast (>=1000 km/s) pool: {len(fast_pool)} | Eligible S4 Faint (explicit remark) pool: {len(faint_pool)}", flush=True)

    # Also check ALL CDAW (even outside CME-Seg-LASCO) for explicit faint remarks to document terminology!
    cdaw_faint_all = int(cdaw["quality_remarks"].map(is_explicit_faint_remark).sum()) if not cdaw.empty else 0

    # 4. Revalidate original 50 frozen cases (PRESERVE all original IDs!)
    v1 = pd.read_csv(args.v1_frozen)
    ref_lookup = ref_m.set_index("reference_event_id")
    reval_rows = []
    rev_log = []
    for _, vr in v1.iterrows():
        rid = str(vr["reference_event_id"])
        cat = str(vr["primary_category"])
        status = "RETAINED_VERIFIED"
        reason = "STILL_MEETS_CRITERIA"
        new_spd = vr["linear_speed_kms"]
        new_n6 = int(vr["nearby_lasco_pm6h"])
        new_n2 = int(vr["nearby_lasco_pm2h"])
        if cat == "S10_QUIET_PERIOD":
            d0 = pd.Timestamp(vr["eval_start_utc"])
            d1 = pd.Timestamp(vr["eval_end_utc"])
            ym = d0.strftime("%Y_%m")
            if ym not in avail_months:
                status = "UNVERIFIED_CDAW_MONTH_MISSING"; reason = f"CDAW_{ym}_MISSING"
            else:
                hits = int(((cdaw["dt"] >= d0) & (cdaw["dt"] <= d1)).sum())
                new_n6 = hits
                if hits > 0:
                    status = "FLAGGED_HAS_CDAW_EVENTS"; reason = f"{hits}_CDAW_EVENTS_ON_DAY"
                    rev_log.append({"case_id": vr["case_id"], "category": cat, "action": status, "reason": reason})
        elif rid in ref_lookup.index:
            rr = ref_lookup.loc[rid]
            new_spd = rr["cdaw_linear_speed_kms"]
            new_n6 = int(rr["cdaw_nearby_pm6h"])
            new_n2 = int(rr["cdaw_nearby_pm2h"])
            if cat == "S1_SIMPLE_ISOLATED" and new_n6 > 0:
                status = "FLAGGED_NOT_ISOLATED_IN_FULL_CDAW"; reason = f"{new_n6}_CDAW_NEIGHBORS_PM6H"
                rev_log.append({"case_id": vr["case_id"], "category": cat, "action": status, "reason": reason})
            elif cat == "S3_SLOW_LE300" and (pd.isna(new_spd) or new_spd > 300.0):
                status = "FLAGGED_SPEED_CHECK"; reason = f"speed={new_spd}"
                rev_log.append({"case_id": vr["case_id"], "category": cat, "action": status, "reason": reason})
            elif cat == "S8_MULTIPLE_WITHIN_2H" and new_n2 < 1:
                status = "FLAGGED_NO_CDAW_NEIGHBOR_PM2H"; reason = "no_neighbor_pm2h"
                rev_log.append({"case_id": vr["case_id"], "category": cat, "action": status, "reason": reason})
        reval_rows.append({
            "case_id": vr["case_id"], "primary_category": cat, "reference_event_id": rid,
            "v1_speed_kms": vr["linear_speed_kms"], "v2_cdaw_speed_kms": new_spd,
            "v1_nearby_pm6h": vr["nearby_lasco_pm6h"], "v2_cdaw_nearby_pm6h": new_n6,
            "v2_cdaw_nearby_pm2h": new_n2, "revalidation_status": status, "revalidation_reason": reason,
        })
    reval_df = pd.DataFrame(reval_rows)
    reval_df.to_csv(out / "lasco_case_revalidation.csv", index=False)
    pd.DataFrame(rev_log).to_csv(out / "lasco_case_selection_revision_log.csv", index=False)

    # 5. Build frozen v2 suite (all 50 original v1 cases preserved + up to 6 S2 + up to 6 S4)
    v2_rows = []
    for i, vr in v1.iterrows():
        rr_v = reval_df.iloc[i]
        d = vr.to_dict()
        d["linear_speed_kms"] = rr_v["v2_cdaw_speed_kms"]
        d["nearby_lasco_pm6h"] = rr_v["v2_cdaw_nearby_pm6h"]
        d["nearby_lasco_pm2h"] = rr_v["v2_cdaw_nearby_pm2h"]
        d["revalidation_status"] = rr_v["revalidation_status"]
        v2_rows.append(d)

    next_idx = len(v1) + 1
    used_rids = set(v1["reference_event_id"].astype(str))

    # Pick 6 stratified S2 Fast CMEs (include fastest + random spread)
    fp_u = fast_pool[~fast_pool["reference_event_id"].isin(used_rids)].sort_values("cdaw_linear_speed_kms", ascending=False)
    s2_pick = pd.DataFrame()
    if len(fp_u) >= 6:
        # Take top-2 extreme + 4 random from remaining
        s2_pick = pd.concat([fp_u.head(2), fp_u.iloc[2:].sample(n=4, random_state=int(rng.integers(0, 1_000_000)))])
    elif not fp_u.empty:
        s2_pick = fp_u
    for _, r in s2_pick.sort_values("event_time_utc").iterrows():
        dt0 = pd.to_datetime(r["event_time_utc"], utc=True)
        ws, we = dt0 - pd.Timedelta(hours=6), dt0 + pd.Timedelta(hours=6)
        v2_rows.append({
            "case_id": f"LF_{next_idx:03d}_S2", "primary_category": "S2_FAST_GE1000", "secondary_categories": str(r["category"]),
            "lasco_event_id": r["cdaw_event_id"], "reference_event_id": r["reference_event_id"],
            "lasco_first_appearance_utc": r["event_time_utc"], "linear_speed_kms": r["cdaw_linear_speed_kms"],
            "central_pa_deg": r["central_pa_deg"], "angular_width_deg": r["angular_width_deg"],
            "quality_index": r["quality_index"], "catalog_remarks": r["quality_remarks"],
            "nearby_lasco_pm6h": int(r["cdaw_nearby_pm6h"]), "nearby_lasco_pm2h": int(r["cdaw_nearby_pm2h"]),
            "eval_start_utc": ws.isoformat(), "eval_end_utc": we.isoformat(),
            "required_calendar_dates": ",".join(pd.date_range(ws.normalize(), we.normalize(), freq="D").strftime("%Y-%m-%d")),
            "e12_rd_coverage_pm6h": int(r["n_rd_pm6h"]), "visual_verification_status": "PENDING_IMAGE_INSPECTION",
            "selection_rationale": f"L7-F2 S2 Fast CME (v={r['cdaw_linear_speed_kms']:.0f} km/s, seed={args.seed})",
            "source_provenance": "CME-Seg-LASCO + CDAW v2 (2007-2023)", "revalidation_status": "NEW_L7F2_VERIFIED",
        })
        used_rids.add(r["reference_event_id"]); next_idx += 1

    # Pick up to 6 S4 Faint CMEs (explicit remark only!)
    fa_u = faint_pool[~faint_pool["reference_event_id"].isin(used_rids)]
    s4_pick = fa_u.sample(n=min(6, len(fa_u)), random_state=int(rng.integers(0, 1_000_000))) if not fa_u.empty else pd.DataFrame()
    for _, r in (s4_pick.sort_values("event_time_utc") if not s4_pick.empty else s4_pick).iterrows():
        dt0 = pd.to_datetime(r["event_time_utc"], utc=True)
        ws, we = dt0 - pd.Timedelta(hours=6), dt0 + pd.Timedelta(hours=12)
        v2_rows.append({
            "case_id": f"LF_{next_idx:03d}_S4", "primary_category": "S4_FAINT_EXPLICIT_REMARK", "secondary_categories": str(r["category"]),
            "lasco_event_id": r["cdaw_event_id"], "reference_event_id": r["reference_event_id"],
            "lasco_first_appearance_utc": r["event_time_utc"], "linear_speed_kms": r["cdaw_linear_speed_kms"],
            "central_pa_deg": r["central_pa_deg"], "angular_width_deg": r["angular_width_deg"],
            "quality_index": r["quality_index"], "catalog_remarks": r["quality_remarks"],
            "nearby_lasco_pm6h": int(r["cdaw_nearby_pm6h"]), "nearby_lasco_pm2h": int(r["cdaw_nearby_pm2h"]),
            "eval_start_utc": ws.isoformat(), "eval_end_utc": we.isoformat(),
            "required_calendar_dates": ",".join(pd.date_range(ws.normalize(), we.normalize(), freq="D").strftime("%Y-%m-%d")),
            "e12_rd_coverage_pm6h": int(r["n_rd_pm6h"]), "visual_verification_status": "PENDING_IMAGE_INSPECTION",
            "selection_rationale": f"L7-F2 S4 explicit faint/weak/diffuse remark (seed={args.seed})",
            "source_provenance": "CME-Seg-LASCO + CDAW v2 (2007-2023)", "revalidation_status": "NEW_L7F2_PENDING_VISUAL",
        })
        next_idx += 1

    v2 = pd.DataFrame(v2_rows)
    v2.to_csv(out / "lasco_case_selection_frozen_v2.csv", index=False)
    v2[["case_id", "primary_category", "lasco_first_appearance_utc", "eval_start_utc", "eval_end_utc", "required_calendar_dates", "e12_rd_coverage_pm6h", "revalidation_status"]].to_csv(out / "lasco_case_observation_windows_v2.csv", index=False)

    summary = {
        "cdaw_months_available": len(avail_months), "cdaw_months_total": 204,
        "cdaw_total_events_parsed": int(len(cdaw)),
        "cdaw_all_explicit_faint_remarks": cdaw_faint_all,
        "xref_status_counts": xref["cdaw_match_status"].value_counts().to_dict(),
        "s2_fast_eligible_pool": int(len(fast_pool)),
        "s4_faint_eligible_pool": int(len(faint_pool)),
        "v2_total_cases": int(len(v2)),
        "v2_counts_by_category": v2["primary_category"].value_counts().to_dict(),
        "revalidation_status_counts": reval_df["revalidation_status"].value_counts().to_dict(),
    }
    (out / "l7f2_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE] L7-F2 completed in {time.time() - t0:.1f}s -> {out}", flush=True)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
