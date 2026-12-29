"""Phase L7: Qualitative CME Event Investigation and Quiet-Period Detection Audit.

Performs strictly diagnostic metadata- and mask-inventory-level investigation
across the L6b Cohort C (n=416 reference events, 2,699 verified common days,
8,159 E12 Identity events) without modifying archives, rerunning the annual
pipeline, downloading bulk arrays, or claiming unperformed human visual review.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_l5_robustness import (
    ARCHIVE, EPOCH_UTC, fast_match_flags, to_unix_sec,
)

COMMON_CAT = Path("/home/aababc/stereo_cor2_archive/server_backup/cor2_evaluation/e12/references/external_catalogs/common_catalog_001")
L6B_DIR = Path("results/l6b_extended_external_catalog_comparison_001")


def nearest_offset_hours(query_sec: np.ndarray, target_sec_sorted: np.ndarray) -> np.ndarray:
    """Return signed nearest offset (target - query) in hours."""
    if len(target_sec_sorted) == 0:
        return np.full(len(query_sec), np.nan)
    pos = np.searchsorted(target_sec_sorted, query_sec)
    res = np.empty(len(query_sec), dtype=np.float64)
    for i, q in enumerate(query_sec):
        p = int(pos[i])
        dl = (target_sec_sorted[p - 1] - q) if p > 0 else np.nan
        dr = (target_sec_sorted[p] - q) if p < len(target_sec_sorted) else np.nan
        if np.isfinite(dl) and np.isfinite(dr):
            res[i] = dl if abs(dl) <= abs(dr) else dr
        elif np.isfinite(dl):
            res[i] = dl
        else:
            res[i] = dr
    return res / 3600.0


def load_e12_catalog_with_metrics(start_year: int = 2007, end_year: int = 2023) -> pd.DataFrame:
    dfs = []
    for y in range(start_year, end_year + 1):
        p = ARCHIVE / f"e12_{y}_identity_002/stage_runs/08_catalog/08_catalog/data/tables/evaluation_event_catalog.csv"
        if not p.is_file():
            continue
        d = pd.read_csv(p)
        if d.empty:
            continue
        d["year"] = y
        d["t0"] = pd.to_datetime(d["first_observed_time"], utc=True, errors="coerce")
        d = d.dropna(subset=["t0"]).copy()
        d["t0_sec"] = to_unix_sec(d["t0"])
        d["ref_day"] = d["t0"].dt.strftime("%Y-%m-%d")
        d["family_mask_npz"] = str(ARCHIVE / f"e12_{y}_identity_002/stage_runs/07_segmentation/07_segmentation/data/arrays/family_pixel_masks.npz")
        dfs.append(d)
    out = pd.concat(dfs, ignore_index=True)
    out["t0_sec_int"] = np.round(out["t0_sec"]).astype(np.int64)
    return out.sort_values("t0_sec").drop_duplicates(subset=["family_id", "t0_sec_int"]).reset_index(drop=True)


def classify_quiet_day(ext_total: int) -> str:
    if ext_total == 0:
        return "EXTERNALLY_QUIET_0"
    if ext_total <= 2:
        return "LOW_ACTIVITY_1_2"
    if ext_total <= 4:
        return "MODERATE_ACTIVITY_3_4"
    return "HIGH_ACTIVITY_GE5"


def stratified_sample_cases(ref_dis: pd.DataFrame, pipe_inv: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Deterministic stratified sampling of ~60 unique cases across disagreement & quiet/active strata."""
    rng = np.random.default_rng(seed)
    quotas = [
        ("ONLY_E12", 8),
        ("EXT_ONLY_MISSED_BY_E12", 12),
        ("NONE_MATCHED", 6),
        ("MIXED_PARTIAL", 8),
        ("ALL_CATALOGS_MATCHED", 6),
    ]
    rows = []
    used = set()
    for grp, q in quotas:
        sub = ref_dis[ref_dis["l7_group"] == grp]
        take = min(q, len(sub))
        if take == 0:
            continue
        chosen = sub.sample(n=take, random_state=int(rng.integers(0, 1_000_000)))
        for _, r in chosen.iterrows():
            cid = f"REF:{r['reference_event_id']}"
            if cid in used:
                continue
            used.add(cid)
            rows.append({
                "case_id": cid, "source_type": "REFERENCE_CENTERED", "stratum": grp,
                "reference_time_utc": r["event_time_utc"], "year": int(r["event_year"]),
                "selection_reason": f"Stratified random sample from {grp} (seed={seed})",
                "category_or_regime": str(r["category"]),
                "quality_or_speed": str(r["quality_index"]),
                "e12_nearest_offset_h": r["nearest_e12_h"],
                "blinded_review_required": True,
            })

    # Add 15 externally quiet-day E12 events & 5 active-day E12 controls
    for day_grp, q in (("EXTERNALLY_QUIET_0", 15), ("HIGH_ACTIVITY_GE5", 5)):
        sub = pipe_inv[pipe_inv["external_activity_regime"] == day_grp]
        take = min(q, len(sub))
        if take == 0:
            continue
        chosen = sub.sample(n=take, random_state=int(rng.integers(0, 1_000_000)))
        for _, r in chosen.iterrows():
            cid = f"PIPE:{r['year']}:{r['event_id']}"
            if cid in used:
                continue
            used.add(cid)
            rows.append({
                "case_id": cid, "source_type": "PIPELINE_CENTERED", "stratum": day_grp,
                "reference_time_utc": r["first_observed_time"], "year": int(r["year"]),
                "selection_reason": f"Stratified random sample from E12 events on {day_grp} days (seed={seed})",
                "category_or_regime": day_grp,
                "quality_or_speed": str(r.get("speed_quality", "")),
                "e12_nearest_offset_h": 0.0,
                "blinded_review_required": True,
            })
    return pd.DataFrame(rows)


def make_figures(fig_dir: Path, ref_dis: pd.DataFrame, pipe_inv: pd.DataFrame, qva_df: pd.DataFrame, day_inv: pd.DataFrame):
    plt.rcParams["font.size"] = 9.2

    # Fig 1: Timing recovery of the 98 EXT_ONLY_MISSED_BY_E12 (±2h) events at wider windows
    miss = ref_dis[ref_dis["l7_group"] == "EXT_ONLY_MISSED_BY_E12"]
    if not miss.empty:
        fig, ax = plt.subplots(figsize=(8.0, 4.4))
        ws = ["±3h", "±6h", "±12h", "±24h", ">24h"]
        cols = ["e12_match_3h", "e12_match_6h", "e12_match_12h", "e12_match_24h"]
        vals = [int(miss[c].sum()) for c in cols] + [int((~miss["e12_match_24h"]).sum())]
        bars = ax.bar(ws, [v / len(miss) * 100 for v in vals], color=["#3b82f6", "#0d9488", "#f59e0b", "#6366f1", "#ef4444"], alpha=0.88)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.8, f"{v}/{len(miss)}\n({v/len(miss)*100:.1f}%)", ha="center", fontsize=8.2)
        ax.set_ylim(0, 112); ax.set_ylabel("Fraction of ±2h E12 misses (%)")
        ax.set_xlabel("Wider temporal matching window")
        ax.set_title(f"L7 Fig 1: Cumulative Timing Recovery of ±2h EXT_ONLY_MISSED_BY_E12 Events (n={len(miss)})")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout(); fig.savefig(fig_dir / "fig1_l7a_missed_timing_recovery.png", dpi=150); plt.close(fig)

    # Fig 2: Pipeline-centered external support breakdown (±2h & ±6h)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), sharey=True)
    for ax, col, title in ((axes[0], "support_pattern_2h", "±2h Window"), (axes[1], "support_pattern_6h", "±6h Window")):
        vc = pipe_inv[col].value_counts()
        bars = ax.bar(vc.index, vc.values / len(pipe_inv) * 100, color="#2563eb", alpha=0.85)
        for b, v in zip(bars, vc.values):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.2, f"{v}", ha="center", fontsize=8.0)
        ax.set_title(f"L7-B Pipeline Support ({title})")
        ax.tick_params(axis="x", rotation=20); ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel(f"Share of E12 Identity events (%, n={len(pipe_inv)})")
    fig.suptitle("L7 Fig 2: Pipeline-Centered External Catalog Support Patterns (Cohort C)", fontweight="bold")
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_l7b_pipeline_external_support.png", dpi=150); plt.close(fig)

    # Fig 3: Quiet vs Active E12 event characteristics (2x2 box/bar comparison)
    regimes = ["EXTERNALLY_QUIET_0", "LOW_ACTIVITY_1_2", "MODERATE_ACTIVITY_3_4", "HIGH_ACTIVITY_GE5"]
    short_r = ["Quiet\n(0 ext)", "Low\n(1–2)", "Mod\n(3–4)", "High\n(≥5)"]
    metrics = [
        ("duration_min", "Median Duration (min)"),
        ("total_mask_pixels", "Median Total Mask Pixels"),
        ("angular_width_deg", "Median Angular Width (deg)"),
        ("speed_fit_r2", "Median Speed Fit R²"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    for ax, (mcol, title) in zip(axes.flat, metrics):
        meds = [float(pipe_inv.loc[pipe_inv["external_activity_regime"] == r, mcol].median()) for r in regimes]
        cnts = [int((pipe_inv["external_activity_regime"] == r).sum()) for r in regimes]
        bars = ax.bar(short_r, meds, color=["#ef4444", "#f59e0b", "#0ea5e9", "#0d9488"], alpha=0.88)
        for b, v, c in zip(bars, meds, cnts):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() * 1.02, f"{v:.2f}\n(n={c})" if mcol == "speed_fit_r2" else f"{v:.0f}\n(n={c})", ha="center", fontsize=7.9)
        ax.set_title(title); ax.set_ylim(0, max(meds) * 1.28 if meds else 1); ax.grid(axis="y", alpha=0.3)
    fig.suptitle("L7 Fig 3: E12 Identity Event Characteristics — Externally Quiet vs Active Days (Cohort C)", fontweight="bold")
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_l7c_quiet_vs_active_characteristics.png", dpi=150); plt.close(fig)

    # Fig 4: Daily E12 event count on externally quiet days vs active days
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for reg, col, lbl in (
        ("EXTERNALLY_QUIET_0", "#ef4444", "Externally quiet days (0 ext)"),
        ("HIGH_ACTIVITY_GE5", "#0d9488", "High-activity days (≥5 ext)"),
    ):
        vals = day_inv.loc[day_inv["external_activity_regime"] == reg, "e12_events"].to_numpy()
        ax.hist(vals, bins=range(0, 15), density=True, alpha=0.55, color=col, edgecolor="white", label=f"{lbl} (mean={vals.mean():.2f}, n={len(vals)}d)")
    ax.set_xlabel("E12 Identity events per day")
    ax.set_ylabel("Density")
    ax.set_title("L7 Fig 4: E12 Daily Event Production on Externally Quiet vs High-Activity Days")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8.6)
    fig.tight_layout(); fig.savefig(fig_dir / "fig4_l7c_quiet_day_e12_counts.png", dpi=150); plt.close(fig)


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=Path("results/l7_qualitative_event_investigation_001"))
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    out = args.out_dir
    fig_dir = out / "figures"
    case_dir = out / "cases"
    fig_dir.mkdir(parents=True, exist_ok=True)
    case_dir.mkdir(parents=True, exist_ok=True)

    # Load common catalog, daily availability, L6b Cohort C candidates, and full E12 metrics
    av = pd.read_csv(COMMON_CAT / "daily_availability.csv")
    av = av[(av["date"] >= "2007-01-01") & (av["date"] <= "2023-12-31")].copy()
    av_c_dates = set(av[(av["cactus_monthly_status"] == "PARSED") & (av["seeds_monthly_status"] == "PARSED") & (av["mvcc_monthly_status"] == "PARSED") & (av["e12_rd_pairs"] > 0)]["date"])
    l6b_dis = pd.read_csv(L6B_DIR / "l7_disagreement_case_candidates.csv")
    l6b_dis["event_dt"] = pd.to_datetime(l6b_dis["event_time_utc"], utc=True)
    l6b_dis["event_sec"] = to_unix_sec(l6b_dis["event_dt"])

    ev = pd.read_csv(COMMON_CAT / "common_events_primary.csv", low_memory=False)
    ev["t0_dt"] = pd.to_datetime(ev["reference_time_utc"], utc=True, errors="coerce")
    ev = ev.dropna(subset=["t0_dt"]).copy()
    ev["t0_sec"] = to_unix_sec(ev["t0_dt"])
    ev["ref_day"] = ev["t0_dt"].dt.strftime("%Y-%m-%d")

    ev_c = ev[ev["ref_day"].isin(av_c_dates)].copy()
    cac_sec = np.sort(ev_c[ev_c["catalog"] == "CACTus"]["t0_sec"].to_numpy())
    see_sec = np.sort(ev_c[ev_c["catalog"] == "SEEDS"]["t0_sec"].to_numpy())
    mvc_sec = np.sort(ev_c[ev_c["catalog"] == "MVCC"]["t0_sec"].to_numpy())
    e12_full = load_e12_catalog_with_metrics(2007, 2023)
    e12_c = e12_full[e12_full["ref_day"].isin(av_c_dates)].reset_index(drop=True)
    e12_sec = np.sort(e12_c["t0_sec"].to_numpy())
    ref_sec = np.sort(l6b_dis["event_sec"].to_numpy())

    # Preliminary L6b verification audit
    ver_audit = {
        "daily_availability_note": "cactus/seeds/mvcc_monthly_status reflect successful catalog parser acquisition (PARSED), NOT independent spacecraft uptime logs. e12_rd_pairs reflects actual processed STEREO-A COR2 RD pairs.",
        "cohort_c_days": int(len(av_c_dates)),
        "cohort_c_ref_events": int(len(l6b_dis)),
        "cohort_c_e12_events": int(len(e12_c)),
        "primary_catalog_event_types": ev["event_type"].value_counts().to_dict(),
        "l6b_flow_contamination_check": "common_events_primary.csv contains only event_type=='CME' (0 Flow rows).",
    }
    (out / "l6b_verification_audit.json").write_text(json.dumps(ver_audit, indent=2), encoding="utf-8")

    # --- L7-A: Reference-centered disagreement investigation (n=416) ---
    ref_dis = l6b_dis.copy()
    q = ref_dis["event_sec"].to_numpy()
    ref_dis["nearest_e12_h"] = np.round(nearest_offset_hours(q, e12_sec), 2)
    ref_dis["nearest_cactus_h"] = np.round(nearest_offset_hours(q, cac_sec), 2)
    ref_dis["nearest_seeds_h"] = np.round(nearest_offset_hours(q, see_sec), 2)
    ref_dis["nearest_mvcc_h"] = np.round(nearest_offset_hours(q, mvc_sec), 2)
    for wh in (3, 6, 12, 24):
        ref_dis[f"e12_match_{wh}h"] = fast_match_flags(q, e12_sec, wh * 3600.0)
    # Candidate multiplicity at ±2h
    e12_cands_2h = np.array([int(np.searchsorted(e12_sec, t + 7200, "right") - np.searchsorted(e12_sec, t - 7200, "left")) for t in q])
    ref_dis["e12_candidates_pm2h"] = e12_cands_2h
    ref_dis.drop(columns=["event_dt", "event_sec"]).to_csv(out / "reference_disagreement_audit.csv", index=False)

    # --- L7-B: Pipeline-centered event inventory (8,159 E12 events in Cohort C) ---
    pipe_inv = e12_c[["year", "event_id", "family_id", "ref_day", "first_observed_time", "last_observed_time",
                      "duration_min", "n_observed_frames", "total_mask_pixels", "peak_mask_pixels",
                      "cpa_deg", "angular_width_deg", "max_front_rsun", "plane_of_sky_speed_km_s",
                      "speed_fit_r2", "speed_quality", "t0_sec", "family_mask_npz"]].copy()
    ps = pipe_inv["t0_sec"].to_numpy()
    for wh in (2, 6):
        fc = fast_match_flags(ps, cac_sec, wh * 3600.0)
        fs = fast_match_flags(ps, see_sec, wh * 3600.0)
        fm = fast_match_flags(ps, mvc_sec, wh * 3600.0)
        fl = fast_match_flags(ps, ref_sec, wh * 3600.0)
        n_ext = fc.astype(int) + fs.astype(int) + fm.astype(int)
        pipe_inv[f"match_cactus_{wh}h"] = fc
        pipe_inv[f"match_seeds_{wh}h"] = fs
        pipe_inv[f"match_mvcc_{wh}h"] = fm
        pipe_inv[f"match_cmeseg_{wh}h"] = fl
        pipe_inv[f"n_ext_support_{wh}h"] = n_ext
        pipe_inv[f"support_pattern_{wh}h"] = np.where(n_ext == 0, "E12_ONLY_0_EXT",
                                             np.where(n_ext == 1, "ONE_EXTERNAL",
                                             np.where(n_ext == 2, "TWO_EXTERNAL", "ALL_3_EXTERNAL")))

    # --- L7-C: Quiet-period detection audit ---
    cnt_e12 = e12_c["ref_day"].value_counts()
    cnt_cac = ev_c[ev_c["catalog"] == "CACTus"]["ref_day"].value_counts()
    cnt_see = ev_c[ev_c["catalog"] == "SEEDS"]["ref_day"].value_counts()
    cnt_mvc = ev_c[ev_c["catalog"] == "MVCC"]["ref_day"].value_counts()
    av_c = av[av["date"].isin(av_c_dates)].copy()
    av_c["e12_events"] = av_c["date"].map(cnt_e12).fillna(0).astype(int)
    av_c["cactus_events"] = av_c["date"].map(cnt_cac).fillna(0).astype(int)
    av_c["seeds_events"] = av_c["date"].map(cnt_see).fillna(0).astype(int)
    av_c["mvcc_events"] = av_c["date"].map(cnt_mvc).fillna(0).astype(int)
    av_c["ext_total_events"] = av_c["cactus_events"] + av_c["seeds_events"] + av_c["mvcc_events"]
    av_c["external_activity_regime"] = av_c["ext_total_events"].map(classify_quiet_day)
    av_c["adequate_stereo_rd_ge36"] = av_c["e12_rd_pairs"] >= 36
    av_c.to_csv(out / "external_quiet_day_inventory.csv", index=False)

    day_regime_map = dict(zip(av_c["date"], av_c["external_activity_regime"]))
    pipe_inv["external_activity_regime"] = pipe_inv["ref_day"].map(day_regime_map)
    pipe_inv.drop(columns=["t0_sec"]).to_csv(out / "pipeline_centered_event_inventory.csv", index=False)

    qva_rows = []
    for reg, g in pipe_inv.groupby("external_activity_regime"):
        qva_rows.append({
            "external_activity_regime": reg,
            "n_e12_events": int(len(g)),
            "n_days": int((av_c["external_activity_regime"] == reg).sum()),
            "median_duration_min": round(float(g["duration_min"].median()), 1),
            "median_obs_frames": round(float(g["n_observed_frames"].median()), 1),
            "median_total_pixels": round(float(g["total_mask_pixels"].median()), 0),
            "median_peak_pixels": round(float(g["peak_mask_pixels"].median()), 0),
            "median_angular_width_deg": round(float(g["angular_width_deg"].median()), 1),
            "median_max_front_rsun": round(float(g["max_front_rsun"].median()), 2),
            "median_speed_km_s": round(float(g["plane_of_sky_speed_km_s"].median()), 1),
            "median_speed_fit_r2": round(float(g["speed_fit_r2"].median()), 3),
            "frac_high_conf_speed": round(float((g["speed_quality"] == "HIGH_CONFIDENCE").mean()), 4),
        })
    qva_df = pd.DataFrame(qva_rows)
    qva_df.to_csv(out / "quiet_vs_active_event_characteristics.csv", index=False)

    # --- Stratified case selection (~60 unique cases) ---
    cases_df = stratified_sample_cases(ref_dis, pipe_inv, seed=args.seed)
    cases_df.to_csv(out / "stratified_case_selection.csv", index=False)

    # Family mask inventory & selective RD retrieval manifest
    mask_rows, frame_rows, ret_rows = [], [], []
    for y in sorted(e12_c["year"].unique()):
        mp = ARCHIVE / f"e12_{y}_identity_002/stage_runs/07_segmentation/07_segmentation/data/arrays/family_pixel_masks.npz"
        mask_rows.append({"year": int(y), "family_mask_npz": str(mp), "exists": mp.is_file(),
                          "size_mb": round(mp.stat().st_size / 1e6, 2) if mp.is_file() else 0.0})
    pd.DataFrame(mask_rows).to_csv(out / "family_mask_inventory.csv", index=False)
    for _, cr in cases_df.iterrows():
        frame_rows.append({"case_id": cr["case_id"], "year": cr["year"], "reference_time_utc": cr["reference_time_utc"],
                           "local_rd_image_status": "NOT_IN_LOCAL_ANNUAL_BACKUP_REQUIRES_SELECTIVE_RETRIEVAL"})
        ret_rows.append({"case_id": cr["case_id"], "year": cr["year"], "window_start_utc": cr["reference_time_utc"],
                         "server_source": f"/data/STEREO_COR/STEREO-A/ (cor2 {cr['year']})",
                         "retrieval_action": "EXTRACT_SELECTED_FRAMES_ONLY_DO_NOT_DOWNLOAD_FULL_YEAR"})
    pd.DataFrame(frame_rows).to_csv(out / "case_frame_manifest.csv", index=False)
    pd.DataFrame(ret_rows).to_csv(out / "selective_rd_retrieval_manifest.csv", index=False)

    # --- L7-D: Fragmentation & merging candidates ---
    frag = ref_dis[ref_dis["e12_candidates_pm2h"] > 1][["reference_event_id", "event_time_utc", "event_year", "category", "e12_candidates_pm2h", "nearest_e12_h"]].copy()
    frag["candidate_type"] = "POSSIBLE_1_TO_MANY_FRAGMENTATION"
    frag.to_csv(out / "fragmentation_merging_candidates.csv", index=False)

    # --- L7-E: Qualitative review rubric & blinded review sheet ---
    rubric = """# Phase L7 Qualitative Review Rubric (Provisional Labels)

Multiple labels allowed per case. Automated diagnostics must NOT be treated as verified physical CME labels.

- `CME_LIKE_COHERENT_OUTFLOW`
- `FAINT_OUTWARD_TRANSIENT`
- `STREAMER_ASSOCIATED_STRUCTURE`
- `BACKGROUND_OR_NOISE_LIKE`
- `POSSIBLE_FRAGMENTATION`
- `POSSIBLE_MERGING`
- `POSSIBLE_TIMING_DISAGREEMENT`
- `COVERAGE_LIMITED`
- `VIEWPOINT_DEPENDENT_AMBIGUITY`
- `INSUFFICIENT_EVIDENCE`

## Blinding Rule
External catalog agreement columns are intentionally hidden in `case_review_sheet.csv` during initial human visual inspection to reduce confirmation bias.
"""
    (out / "qualitative_review_rubric.md").write_text(rubric, encoding="utf-8")
    cases_df[["case_id", "year", "reference_time_utc"]].assign(
        provisional_label="", confidence="", supporting_notes="", contradictory_notes="", human_review_status="PENDING_HUMAN_VISUAL_REVIEW"
    ).to_csv(out / "case_review_sheet.csv", index=False)

    # Algorithmic failure hypotheses summary
    pd.DataFrame([
        {"hypothesis_id": "H1", "stage": "Normalization/Detection", "description": "Global Z-score suppresses faint CMEs near extreme pixels (B03) while generating quasi-uniform quiet-day activity (VMR=1.48)."},
        {"hypothesis_id": "H2", "stage": "Timing/Onset", "description": "Cross-spacecraft FOV & viewpoint shift onset times beyond ±2h; most ±2h misses match at ±3–±12h."},
        {"hypothesis_id": "H3", "stage": "Tracking/Association", "description": "Multiple E12 families overlap single reference events (1:N candidate multiplicity) during active periods."},
        {"hypothesis_id": "H4", "stage": "Recovery/Segmentation", "description": "R1 recovery ablation adds only +0.19% events; persistent quiet-day count originates upstream of Recovery."},
    ]).to_csv(out / "algorithmic_failure_hypotheses.csv", index=False)

    # Summary JSON
    miss_2h = ref_dis[ref_dis["l7_group"] == "EXT_ONLY_MISSED_BY_E12"]
    summary = {
        "n_cohort_c_ref_events": int(len(ref_dis)),
        "n_cohort_c_e12_events": int(len(e12_c)),
        "n_externally_quiet_days": int((av_c["external_activity_regime"] == "EXTERNALLY_QUIET_0").sum()),
        "n_e12_events_on_quiet_days": int((pipe_inv["external_activity_regime"] == "EXTERNALLY_QUIET_0").sum()),
        "n_selected_cases": int(len(cases_df)),
        "miss_98_recovered_at_6h": int(miss_2h["e12_match_6h"].sum()),
        "miss_98_recovered_at_12h": int(miss_2h["e12_match_12h"].sum()),
        "miss_98_recovered_at_24h": int(miss_2h["e12_match_24h"].sum()),
        "human_visual_review_completed": False,
    }
    (out / "case_investigation_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    make_figures(fig_dir, ref_dis, pipe_inv, qva_df, av_c)
    print(f"[DONE] Phase L7 completed in {time.time() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
