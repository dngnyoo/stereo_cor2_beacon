#!/usr/bin/env python3
"""LASCO Validation Closeout:
1. Population B (2,739 unsupported E12 events) pipeline-centered C1 chance agreement
   at +-2h, +-6h, +-12h, +-24h with 1,000 realizations + C2-gap-excluded sensitivity.
2. Frozen 38-case Adaptive Normalization Benchmark v2 reproducible handoff manifest
   (explicitly auditing that visualization-only RD slices lack causal T24 warmup).
3. Final closeout meeting-requirement audit table.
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
from scripts.run_l5_robustness import check_eligibility, fast_match_flags, load_rd_manifest_all, to_unix_sec
from scripts.run_l7f2_complete_cdaw import RAW_DIR, parse_full_cdaw_archive
from scripts.run_l8_final import DT_DIR, load_verified_downtime_intervals, overlaps_any_gap

OUT_DIR = Path("results/l8_meeting_validation_completion_001")
L7_DIR = Path("results/l7_qualitative_event_investigation_001")
E12_RUNS = Path("/home/aababc/stereo_cor2_archive/server_backup/stereo_cor2_e12/runs")


def sample_pop_b_null(
    pop_b_df: pd.DataFrame,
    rd_sec_by_year: dict[int, np.ndarray],
    n_perm: int = 1000,
    seed: int = 42,
) -> np.ndarray:
    """Annual-stratified coverage-aware C1 null timestamps for Population B."""
    rng = np.random.default_rng(seed)
    n_ev = len(pop_b_df)
    null_sec = np.empty((n_perm, n_ev), dtype=np.float64)
    years = pop_b_df["year"].to_numpy()
    orig_sec = pop_b_df["t0_sec"].to_numpy()

    for y in sorted(set(years.tolist())):
        idx = np.flatnonzero(years == y)
        rd_y = rd_sec_by_year.get(int(y), np.array([]))
        if len(rd_y) == 0:
            null_sec[:, idx] = orig_sec[idx][None, :]
            continue
        t_min, t_max = float(rd_y[0]), float(rd_y[-1])
        needed = n_perm * len(idx)
        collected = []
        while sum(len(a) for a in collected) < needed:
            batch = rng.uniform(t_min, t_max, size=max(needed, 4000))
            ok, _, _, _, _ = check_eligibility(batch, rd_y, min_n_pm6h=12, max_nearest_h=2.0)
            good = batch[ok]
            if len(good):
                collected.append(good)
        null_sec[:, idx] = np.concatenate(collected)[:needed].reshape(n_perm, len(idx))
    return null_sec


def bootstrap_ci(flags: np.ndarray, n_boot: int = 500, seed: int = 42) -> tuple[float, float]:
    n = len(flags)
    if n < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = np.mean(flags[rng.integers(0, n, size=(n_boot, n))], axis=1)
    return (round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4))


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)

    # 1. Load CDAW v2, downtime intervals, STEREO-A RD manifest
    cdaw, _ = parse_full_cdaw_archive(RAW_DIR)
    cdaw_sec = np.sort(cdaw["sec"].to_numpy())
    verified_months, gap_intervals, gap_df = load_verified_downtime_intervals(DT_DIR)

    # Verify downtime interval sanity (end >= start, check cross-month / overlaps)
    n_invalid_dur = int((gap_df["duration_hours"] < 0).sum()) if not gap_df.empty else 0
    s_ts = pd.to_datetime(gap_df["start_utc"], utc=True) if not gap_df.empty else pd.Series([], dtype="datetime64[ns, UTC]")
    e_ts = pd.to_datetime(gap_df["end_utc"], utc=True) if not gap_df.empty else pd.Series([], dtype="datetime64[ns, UTC]")
    n_cross_month = int((s_ts.dt.strftime("%Y_%m") != e_ts.dt.strftime("%Y_%m")).sum()) if not gap_df.empty else 0

    rd_sec, _ = load_rd_manifest_all(2007, 2023)
    rd_dt = pd.to_datetime(rd_sec, unit="s", utc=True)
    rd_sec_by_year = {int(y): rd_sec[rd_dt.year == y] for y in range(2007, 2024)}

    # 2. Population B: 2,739 unsupported E12 events
    pipe_inv = pd.read_csv(L7_DIR / "pipeline_centered_event_inventory.csv")
    pop_b = pipe_inv[pipe_inv["support_pattern_2h"] == "E12_ONLY_0_EXT"].copy().reset_index(drop=True)
    pop_b["t0_dt"] = pd.to_datetime(pop_b["first_observed_time"], utc=True, format="ISO8601")
    pop_b["t0_sec"] = to_unix_sec(pop_b["t0_dt"])
    pop_b["year"] = pop_b["t0_dt"].dt.year
    pop_b["ym"] = pop_b["t0_dt"].dt.strftime("%Y_%m")
    pop_b["c2dt_verified"] = pop_b["ym"].isin(verified_months)
    pop_b["overlaps_c2_gap_pm6h"] = [
        overlaps_any_gap(float(s), 21600.0, gap_intervals) if vm else False
        for s, vm in zip(pop_b["t0_sec"].to_numpy(), pop_b["c2dt_verified"].to_numpy())
    ]

    null_sec = sample_pop_b_null(pop_b, rd_sec_by_year, n_perm=args.n_perm, seed=args.seed)

    subsets = [
        ("POP_B_ALL_2739", np.ones(len(pop_b), dtype=bool)),
        ("POP_B_C2_VERIFIED_NO_GAP_PM6H", (pop_b["c2dt_verified"] & ~pop_b["overlaps_c2_gap_pm6h"]).to_numpy()),
    ]
    rows = []
    q_all = pop_b["t0_sec"].to_numpy()
    for sname, mask in subsets:
        idx = np.flatnonzero(mask)
        q = q_all[idx]
        for wh in (2, 6, 12, 24):
            w_s = wh * 3600.0
            obs_flags = fast_match_flags(q, cdaw_sec, w_s).astype(float)
            obs_rate = float(obs_flags.mean())
            ci_lo, ci_hi = bootstrap_ci(obs_flags, n_boot=500, seed=args.seed)
            ch_rates = np.array([fast_match_flags(null_sec[p, idx], cdaw_sec, w_s).mean() for p in range(args.n_perm)])
            ch_mean = float(ch_rates.mean())
            ch_sd = float(ch_rates.std(ddof=1))
            excess = obs_rate - ch_mean
            adj = excess / (1.0 - ch_mean) if (1.0 - ch_mean) > 1e-9 else np.nan
            rows.append({
                "subset": sname,
                "window_h": wh,
                "n_events": int(len(idx)),
                "obs_agreement": round(obs_rate, 4),
                "obs_ci95_lo": ci_lo,
                "obs_ci95_hi": ci_hi,
                "chance_agreement_c1": round(ch_mean, 4),
                "chance_mc_sd": round(ch_sd, 4),
                "excess_agreement": round(excess, 4),
                "chance_adjusted_agreement": round(float(adj), 4) if np.isfinite(adj) else np.nan,
                "n_perm": args.n_perm,
            })
    pd.DataFrame(rows).to_csv(out / "population_b_chance_agreement.csv", index=False)

    # 3. Adaptive Normalization v2 handoff manifest (frozen 38 cases)
    an_v2 = pd.read_csv(out / "adaptive_normalization_benchmark_v2.csv")
    handoff_rows = []
    for _, r in an_v2.iterrows():
        t_s = pd.to_datetime(r["eval_start_utc"], utc=True, format="ISO8601")
        y = int(t_s.year)
        run_p = E12_RUNS / f"e12_{y}_identity_002"
        mask_p = run_p / "stage_runs/07_segmentation/07_segmentation/data/arrays/family_pixel_masks.npz"
        handoff_rows.append({
            "case_id": str(r["case_id"]),
            "category": str(r["category"]),
            "benchmark_tier": str(r["benchmark_tier"]),
            "eval_start_utc": str(r["eval_start_utc"]),
            "eval_end_utc": str(r["eval_end_utc"]),
            "warmup_start_utc": (t_s - pd.Timedelta(days=1)).isoformat(),
            "e12_year": y,
            "e12_baseline_run": str(run_p),
            "baseline_family_masks_local": mask_p.is_file(),
            "required_rerun_input": "FULL_UPSTREAM_RD_WITH_CAUSAL_T24_WARMUP (NOT visualization-only slice)",
            "visual_status": str(r["visual_status"]),
            "source_provenance": str(r["source_provenance"]),
        })
    handoff_df = pd.DataFrame(handoff_rows)
    handoff_df.to_csv(out / "adaptive_normalization_handoff_manifest.csv", index=False)

    handoff_audit = {
        "benchmark_version": "v2_frozen",
        "n_cases": int(len(handoff_df)),
        "all_baseline_family_masks_local": bool(handoff_df["baseline_family_masks_local"].all()),
        "baseline_e12_source_revision": "a705fb81c9d9fc73cd912a41e2986162417bdfa1",
        "visualization_only_rd_sufficient_for_rerun": False,
        "rerun_requirement": "Adaptive normalization reruns require full causal T24 warmup history (>=24h preceding RD frames) and full upstream tracking context.",
        "c2_downtime_verified_months": len(verified_months),
        "c2_downtime_invalid_negative_intervals": n_invalid_dur,
        "c2_downtime_cross_month_intervals": n_cross_month,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out / "adaptive_normalization_handoff_audit.json").write_text(json.dumps(handoff_audit, indent=2), encoding="utf-8")

    # 4. Final meeting requirement completion audit v3
    audit_v3 = pd.DataFrame([
        {"category": "QUANTITATIVE_VALIDATION", "item": "L4-L6b Full-Archive & External Catalog Validation", "status": "COMPLETED"},
        {"category": "QUANTITATIVE_VALIDATION", "item": "L8-A CDAW C2 Downtime Coverage Audit (>=3h gaps)", "status": f"COMPLETED_WITH_MINOR_GAP ({len(verified_months)}/204 months)"},
        {"category": "QUANTITATIVE_VALIDATION", "item": "L8-B CDAW Speed Subgroup Analysis (C1 n=1,000)", "status": "COMPLETED_NUANCED"},
        {"category": "QUANTITATIVE_VALIDATION", "item": "Closeout Population B C1 Null (2,739 E12 events, n=1,000)", "status": "COMPLETED"},
        {"category": "PREPARED_QUALITATIVE_EVIDENCE", "item": "L7-H2 135 COR2 Cases + Blinded HTML Review UI", "status": "COMPLETED_LOCAL"},
        {"category": "PREPARED_QUALITATIVE_EVIDENCE", "item": "AN Benchmark v2 Frozen Handoff (38 cases)", "status": "COMPLETED_FROZEN"},
        {"category": "PENDING_HUMAN_ASSESSMENT", "item": "135-case COR2 Blinded Review & 13 Multiple / 18 Faint LASCO Checks", "status": "PENDING_HUMAN_REVIEW"},
        {"category": "OBSERVATIONAL_LIMITATIONS", "item": "C2 >=3h gap resolution; no standalone C3 monthly downtime text; remote movie URLs staged (not bulk downloaded)", "status": "DOCUMENTED"},
    ])
    audit_v3.to_csv(out / "meeting_requirement_completion_audit_v3.csv", index=False)

    print(json.dumps(handoff_audit, indent=2))
    print("\n=== POPULATION B PIPELINE-CENTERED CHANCE AGREEMENT ===")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
