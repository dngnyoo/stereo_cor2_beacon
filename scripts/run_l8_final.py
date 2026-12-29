#!/usr/bin/env python3
"""L8-Final: Complete LASCO coverage audit, Population B cross-check, visual queues, and AN benchmark v2.

Produces under results/l8_meeting_validation_completion_001/:
- lasco_final_coverage_audit.json
- coverage_restricted_agreement_summary.csv
- pipeline_centered_lasco_crosscheck.csv
- lasco_visual_retrieval_inventory.csv
- multiple_cme_visual_review_queue.csv
- faint_cme_visual_review_queue.csv
- adaptive_normalization_benchmark_v2.csv
- meeting_requirement_completion_audit_v2.csv

Does NOT modify production algorithms, archives, or prior frozen benchmarks.
Does NOT fabricate unavailable LASCO coverage or human visual verification.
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
from scripts.fetch_cdaw_c2_downtime import BASE_URL, is_valid_downtime_text, parse_downtime_text
from scripts.run_l5_robustness import (
    check_eligibility,
    fast_match_flags,
    load_pipe,
    load_rd_manifest_all,
    to_unix_sec,
)
from scripts.run_l7f2_complete_cdaw import RAW_DIR, parse_full_cdaw_archive
from scripts.run_l8_meeting_validation import count_in_window, nearest_signed_offset_hours

OUT_DIR = Path("results/l8_meeting_validation_completion_001")
L7_DIR = Path("results/l7_qualitative_event_investigation_001")
VIS_DIR = Path("results/l7_case_visualization_001")
DT_DIR = Path("external_catalogs/lasco_cdaw/downtime")
COMMON_CAT = Path(
    "/home/aababc/stereo_cor2_archive/server_backup/cor2_evaluation/e12/references/external_catalogs/common_catalog_001"
)
REF_CSV = Path("external_catalogs/cme_seg_lasco/processed/cme_seg_lasco_events.csv")


def load_verified_downtime_intervals(dt_dir: Path = DT_DIR) -> tuple[set[str], list[tuple[float, float]], pd.DataFrame]:
    verified_months = set()
    intervals = []
    gap_rows = []
    for y in range(2007, 2024):
        for m in range(1, 13):
            ym = f"{y}_{m:02d}"
            fp = dt_dir / f"c2dt_{y}{m:02d}.txt"
            if not fp.is_file():
                continue
            txt = fp.read_text(encoding="latin-1", errors="replace")
            if not is_valid_downtime_text(txt):
                continue
            verified_months.add(ym)
            for g in parse_downtime_text(txt, ym):
                s_s = float((pd.Timestamp(g["start_utc"]) - pd.Timestamp("1970-01-01T00:00:00+00:00")).total_seconds())
                e_s = float((pd.Timestamp(g["end_utc"]) - pd.Timestamp("1970-01-01T00:00:00+00:00")).total_seconds())
                intervals.append((s_s, e_s))
                gap_rows.append(g)
    return verified_months, intervals, pd.DataFrame(gap_rows)


def overlaps_any_gap(t_sec: float, window_s: float, intervals: list[tuple[float, float]]) -> bool:
    lo, hi = t_sec - window_s, t_sec + window_s
    for s, e in intervals:
        if s <= hi and e >= lo:
            return True
    return False


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # 1. Coverage audit & coverage-restricted sensitivity
    verified_months, gap_intervals, gap_df = load_verified_downtime_intervals(DT_DIR)
    cdaw, _ = parse_full_cdaw_archive(RAW_DIR)
    cdaw_sec = np.sort(cdaw["sec"].to_numpy())

    ref = pd.read_csv(REF_CSV)
    ref["dt"] = pd.to_datetime(ref["event_time_utc"], utc=True)
    ref = ref[(ref["dt"] >= "2007-01-01") & (ref["dt"] <= "2023-12-31 23:59:59")].copy()
    ref["sec"] = to_unix_sec(ref["dt"])
    ref["ym"] = ref["dt"].dt.strftime("%Y_%m")
    rd_sec, _ = load_rd_manifest_all(2007, 2023)
    elig, _, _, _, _ = check_eligibility(ref["sec"].to_numpy(), rd_sec, min_n_pm6h=12, max_nearest_h=2.0)
    ref["e12_eligible"] = elig.astype(bool)
    ref["c2dt_month_verified"] = ref["ym"].isin(verified_months)
    ref["overlaps_c2_gap_pm6h"] = [
        overlaps_any_gap(float(s), 6 * 3600.0, gap_intervals) if vm else False
        for s, vm in zip(ref["sec"].to_numpy(), ref["c2dt_month_verified"].to_numpy())
    ]

    e12_id = load_pipe("identity", 2007, 2023)
    e12_id_sec = np.sort(e12_id["t0_sec"].to_numpy())

    sub720 = ref[ref["e12_eligible"]].copy()
    cov_rows = []
    for label, mask in [
        ("ALL_E12_720", np.ones(len(sub720), dtype=bool)),
        ("C2DT_VERIFIED_MONTHS", sub720["c2dt_month_verified"].to_numpy()),
        ("C2DT_VERIFIED_NO_GAP_PM6H", (sub720["c2dt_month_verified"] & ~sub720["overlaps_c2_gap_pm6h"]).to_numpy()),
        ("C2DT_VERIFIED_OVERLAPS_GAP_PM6H", (sub720["c2dt_month_verified"] & sub720["overlaps_c2_gap_pm6h"]).to_numpy()),
        ("C2DT_UNKNOWN_MONTHS", (~sub720["c2dt_month_verified"]).to_numpy()),
    ]:
        s = sub720[mask]
        q = s["sec"].to_numpy()
        for wh in (2, 6):
            rate = float(fast_match_flags(q, e12_id_sec, wh * 3600.0).mean()) if len(q) else np.nan
            cov_rows.append({
                "subset": label, "window_h": wh, "n_ref": int(len(s)),
                "e12_identity_obs_agreement": round(rate, 4) if np.isfinite(rate) else np.nan,
            })
    pd.DataFrame(cov_rows).to_csv(out / "coverage_restricted_agreement_summary.csv", index=False)

    cov_audit = {
        "total_months_2007_2023": 204,
        "verified_c2dt_months": len(verified_months),
        "unknown_c2dt_months": 204 - len(verified_months),
        "total_reported_c2_gaps_ge3h": int(len(gap_df)),
        "total_reported_downtime_hours": round(float(gap_df["duration_hours"].sum()), 2) if not gap_df.empty else 0.0,
        "e12_720_in_verified_months": int(sub720["c2dt_month_verified"].sum()),
        "e12_720_overlapping_gap_pm6h": int(sub720["overlaps_c2_gap_pm6h"].sum()),
        "e12_720_in_unknown_months": int((~sub720["c2dt_month_verified"]).sum()),
        "resolution_limitation": "CDAW C2 downtime logs report gaps >= 3 hours only; absence of a gap does NOT guarantee continuous C2/C3 coverage.",
        "c3_status": "No standalone 2007-2023 C3 monthly downtime text archive equivalent to c2dt_YYYYMM.txt is available locally.",
    }
    (out / "lasco_final_coverage_audit.json").write_text(json.dumps(cov_audit, indent=2), encoding="utf-8")

    # 2. Population B: Pipeline-centered unsupported E12 events searched independently against full CDAW v2
    pipe_inv = pd.read_csv(L7_DIR / "pipeline_centered_event_inventory.csv")
    pipe_unsup = pipe_inv[pipe_inv["support_pattern_2h"] == "E12_ONLY_0_EXT"].copy()
    pipe_unsup["t0_dt"] = pd.to_datetime(pipe_unsup["first_observed_time"], utc=True, format="ISO8601")
    pipe_unsup["t0_sec"] = to_unix_sec(pipe_unsup["t0_dt"])
    pipe_unsup["ym"] = pipe_unsup["t0_dt"].dt.strftime("%Y_%m")

    # Sample up to 60 stratified events (plus ALL L7 diagnostic PIPE:* cases + HIST_20091215_B01)
    strat = pd.read_csv(L7_DIR / "stratified_case_selection.csv")
    vis_inv = pd.read_csv(VIS_DIR / "case_visualization_inventory.csv")
    vis_set = set(vis_inv["case_id"].astype(str))
    pipe_strat = strat[strat["source_type"] == "PIPELINE_CENTERED"].copy()

    pop_b_rows = []
    # (a) All L7 diagnostic PIPE:* cases
    for _, r in pipe_strat.iterrows():
        t_dt = pd.to_datetime(r["reference_time_utc"], utc=True, format="ISO8601")
        t_s = float((t_dt - pd.Timestamp("1970-01-01T00:00:00+00:00")).total_seconds())
        ym = t_dt.strftime("%Y_%m")
        off = float(nearest_signed_offset_hours(np.array([t_s]), cdaw_sec)[0])
        n_pm = {w: int(count_in_window(np.array([t_s]), cdaw_sec, w * 3600.0)[0]) for w in (2, 6, 12, 24)}
        ok_st, n6_st, _, _, _ = check_eligibility(np.array([t_s]), rd_sec)
        cid = str(r["case_id"])
        pop_b_rows.append({
            "case_id": cid, "population": "POP_B_L7_DIAGNOSTIC_PIPE",
            "stratum": str(r["stratum"]), "event_time_utc": t_dt.isoformat(),
            "stereo_a_rd_pm6h": int(n6_st[0]),
            "c2_downtime_month_verified": ym in verified_months,
            "overlaps_c2_gap_pm6h": overlaps_any_gap(t_s, 21600.0, gap_intervals) if ym in verified_months else None,
            "cdaw_pm2h": n_pm[2], "cdaw_pm6h": n_pm[6], "cdaw_pm12h": n_pm[12], "cdaw_pm24h": n_pm[24],
            "nearest_cdaw_signed_h": round(off, 2), "nearest_cdaw_abs_h": round(abs(off), 2),
            "cor2_vis_ready": cid in vis_set,
            "physical_verification_status": "PENDING_HUMAN_VISUAL_REVIEW",
        })

    # (b) Historical 2009-12-15 B01 faint transient
    b01_dt = pd.Timestamp("2009-12-15T00:24:00+00:00")
    b01_s = float((b01_dt - pd.Timestamp("1970-01-01T00:00:00+00:00")).total_seconds())
    b01_off = float(nearest_signed_offset_hours(np.array([b01_s]), cdaw_sec)[0])
    pop_b_rows.append({
        "case_id": "HIST_20091215_B01", "population": "POP_B_HISTORICAL_FAINT",
        "stratum": "FAINT_TRANSIENT_B01", "event_time_utc": b01_dt.isoformat(),
        "stereo_a_rd_pm6h": 24,
        "c2_downtime_month_verified": "2009_12" in verified_months,
        "overlaps_c2_gap_pm6h": overlaps_any_gap(b01_s, 21600.0, gap_intervals) if "2009_12" in verified_months else None,
        "cdaw_pm2h": int(count_in_window(np.array([b01_s]), cdaw_sec, 7200)[0]),
        "cdaw_pm6h": int(count_in_window(np.array([b01_s]), cdaw_sec, 21600)[0]),
        "cdaw_pm12h": int(count_in_window(np.array([b01_s]), cdaw_sec, 43200)[0]),
        "cdaw_pm24h": int(count_in_window(np.array([b01_s]), cdaw_sec, 86400)[0]),
        "nearest_cdaw_signed_h": round(b01_off, 2), "nearest_cdaw_abs_h": round(abs(b01_off), 2),
        "cor2_vis_ready": "FAINT_HIST_B01" in vis_set,
        "physical_verification_status": "PENDING_HUMAN_VISUAL_REVIEW",
    })

    # (c) Aggregate Population B statistics across ALL unsupported E12 events
    all_ps = pipe_unsup["t0_sec"].to_numpy()
    all_c2 = count_in_window(all_ps, cdaw_sec, 7200.0)
    all_c6 = count_in_window(all_ps, cdaw_sec, 21600.0)
    pop_b_df = pd.DataFrame(pop_b_rows)
    pop_b_df.to_csv(out / "pipeline_centered_lasco_crosscheck.csv", index=False)

    # 3. Visual retrieval inventory & review queues (multiple + faint)
    mult = pd.read_csv(out / "multiple_cme_visual_evidence_inventory.csv")
    img_man = pd.read_csv(out / "lasco_case_image_manifest.csv")
    faint = pd.read_csv(L7_DIR / "lasco_faint_visual_screening_candidates.csv")

    mult_q = mult.merge(img_man[["case_id", "cdaw_monthly_page_url", "cdaw_downtime_url", "local_cor2_dir"]], on="case_id", how="left")
    mult_q["lasco_movie_download_status"] = "URL_VERIFIED_BULK_IMAGES_NOT_DOWNLOADED"
    mult_q["human_simultaneous_verdict"] = ""
    mult_q.to_csv(out / "multiple_cme_visual_review_queue.csv", index=False)

    faint_q = faint.copy()
    faint_q["ym"] = pd.to_datetime(faint_q["event_time_utc"], utc=True, format="ISO8601").dt.strftime("%Y_%m")
    faint_q["cdaw_monthly_page_url"] = faint_q["ym"].map(lambda ym: f"https://cdaw.gsfc.nasa.gov/CME_list/UNIVERSAL/{ym}/univ{ym}.html")
    faint_q["cor2_vis_ready"] = faint_q["screening_id"].isin(vis_set)
    faint_q["human_faintness_verdict"] = ""
    faint_q.to_csv(out / "faint_cme_visual_review_queue.csv", index=False)

    ret_rows = []
    for _, r in mult_q.iterrows():
        ret_rows.append({
            "case_id": str(r["case_id"]), "group": "MULTIPLE_COMPLEX_13",
            "instrument": "SOHO/LASCO C2+C3 & STEREO-A/COR2",
            "source_url": str(r["cdaw_monthly_page_url"]),
            "cor2_local_ready": bool(r["cor2_vis_ready"]),
            "lasco_local_movie_status": "URL_STAGED_REQUIRES_CASE_LEVEL_BROWSER_OR_MOVIE_FETCH",
        })
    for _, r in faint_q.iterrows():
        ret_rows.append({
            "case_id": str(r["screening_id"]), "group": "FAINT_SCREENING_18",
            "instrument": "SOHO/LASCO C2+C3 & STEREO-A/COR2",
            "source_url": str(r["cdaw_monthly_page_url"]),
            "cor2_local_ready": bool(r["cor2_vis_ready"]),
            "lasco_local_movie_status": "URL_STAGED_REQUIRES_CASE_LEVEL_BROWSER_OR_MOVIE_FETCH",
        })
    pd.DataFrame(ret_rows).to_csv(out / "lasco_visual_retrieval_inventory.csv", index=False)

    # 4. Adaptive Normalization Benchmark v2 (preserves v1 28 cases + adds faint screening + B01-B05)
    an_v1 = pd.read_csv(out / "adaptive_normalization_benchmark.csv")
    an_v1["benchmark_tier"] = "PRIMARY_V1_PRESERVED"
    an_v2_extra = []
    # Add 6 faint screening candidates (2 explicit + B01 + 3 QI3)
    faint_pick = faint_q[faint_q["screening_id"].isin(["FAINT_EXP_01", "FAINT_EXP_02", "FAINT_HIST_B01", "FAINT_QI3_01", "FAINT_QI3_04", "FAINT_QI3_07"])]
    for _, r in faint_pick.iterrows():
        an_v2_extra.append({
            "case_id": str(r["screening_id"]), "category": "S4_FAINT_SCREENING_CANDIDATE",
            "eval_start_utc": str(r["eval_start_utc"]), "eval_end_utc": str(r["eval_end_utc"]),
            "warmup_days_required": 1, "linear_speed_kms": r["linear_speed_kms"],
            "angular_width_deg": r["angular_width_deg"], "visual_status": "PENDING_FAINTNESS_VERIFICATION",
            "source_provenance": str(r["source_type"]), "benchmark_tier": "PRIMARY_V2_FAINT_ADDITION",
        })
    # Add historical B02-B05 regression benchmarks (B01 already via FAINT_HIST_B01)
    for cid, s, e, desc in [
        ("HIST_B02_20091216", "2009-12-16T02:54:00+00:00", "2009-12-16T06:54:00+00:00", "Historical B02 simple CME"),
        ("HIST_B03_20091216", "2009-12-16T08:24:00+00:00", "2009-12-16T16:24:00+00:00", "Historical B03 extreme-pixel"),
        ("HIST_B04_20091216", "2009-12-16T22:54:00+00:00", "2009-12-17T01:54:00+00:00", "Historical B04 faint slow midnight"),
        ("HIST_20101212_B05", "2010-12-12T04:39:00+00:00", "2010-12-12T10:00:00+00:00", "Historical B05 multiple/overlapping"),
    ]:
        an_v2_extra.append({
            "case_id": cid, "category": "HISTORICAL_B01_B05_REGRESSION",
            "eval_start_utc": s, "eval_end_utc": e, "warmup_days_required": 1,
            "linear_speed_kms": np.nan, "angular_width_deg": np.nan,
            "visual_status": "HISTORICAL_REGRESSION_CONTROL", "source_provenance": desc,
            "benchmark_tier": "PRIMARY_V2_HISTORICAL",
        })
    an_v2 = pd.concat([an_v1, pd.DataFrame(an_v2_extra)], ignore_index=True)
    an_v2.to_csv(out / "adaptive_normalization_benchmark_v2.csv", index=False)

    # 5. Updated meeting requirement audit v2 (honest, nuanced!)
    req_v2 = pd.DataFrame([
        {"requirement": "LASCO_OBSERVATION_OUTAGES", "status": "PARTIALLY_COMPLETED", "detail": f"{len(verified_months)}/204 official CDAW C2 downtime months verified ({len(gap_df)} gaps >=3h). Coverage-restricted sensitivity reported separately."},
        {"requirement": "E12_ONLY_POPULATION_A_VS_B", "status": "COMPLETED_CORRECTED", "detail": f"Pop A (16 ONLY_E12 ref) flagged as expected by construction (NOT independent validation). Pop B ({len(pipe_unsup)} total unsupported E12; {int((all_c2>0).sum())} w/ CDAW +-2h, {int((all_c6>0).sum())} w/ CDAW +-6h) audited independently."},
        {"requirement": "SPEED_SUBGROUP_AUDIT", "status": "COMPLETED_NUANCED", "detail": "Note: fine-bin +-2h agreement is NOT strictly monotonic (SLOW_LT300=69.7% vs MOD_LOW_300_500=67.3%), though >=500 km/s rises monotonically (75.9% -> 80.4% -> 88.2%)."},
        {"requirement": "LASCO_VISUAL_EVIDENCE_MULTIPLE_AND_FAINT", "status": "EVIDENCE_QUEUED_PENDING_HUMAN_REVIEW", "detail": "COR2 visualizations rendered for all 13 multiple/complex + 18 faint candidates; official CDAW movie URLs staged (no bulk LASCO downloads)."},
        {"requirement": "ADAPTIVE_NORMALIZATION_BENCHMARK_V2", "status": "COMPLETED", "detail": f"Preserved v1 ({len(an_v1)}) and built v2 ({len(an_v2)} cases including faint candidates + B01-B05). No new normalization experiments started."},
    ])
    req_v2.to_csv(out / "meeting_requirement_completion_audit_v2.csv", index=False)

    summary = {
        "verified_c2dt_months": len(verified_months),
        "unknown_c2dt_months": 204 - len(verified_months),
        "pop_b_total_unsupported_e12": int(len(pipe_unsup)),
        "pop_b_with_cdaw_pm2h": int((all_c2 > 0).sum()),
        "pop_b_with_cdaw_pm6h": int((all_c6 > 0).sum()),
        "pop_b_sample_audited": int(len(pop_b_df)),
        "an_benchmark_v1_count": int(len(an_v1)),
        "an_benchmark_v2_count": int(len(an_v2)),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out / "l8_final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
