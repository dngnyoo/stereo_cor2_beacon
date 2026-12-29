"""Phase L6b: Extended External Catalog Comparison Using DMLab Archives.

Uses the verified deduplicated E12 external reference catalog:
  ~/stereo_cor2_archive/server_backup/cor2_evaluation/e12/references/external_catalogs/common_catalog_001/
without modifying any archived artifacts or rerunning the annual pipeline.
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
    EPOCH_UTC, WINDOWS_MIN, WIN_LABELS,
    build_eligible_pools_by_year, chance_adjusted, check_eligibility,
    fast_match_flags, load_rd_manifest_all, to_unix_sec,
)
from scripts.run_l6_external_catalog_comparison import (
    exact_assignment_and_ambiguity, paired_bootstrap,
)

COMMON_CAT = Path("/home/aababc/stereo_cor2_archive/server_backup/cor2_evaluation/e12/references/external_catalogs/common_catalog_001")
L6_DIR = Path("results/l6_external_catalog_full_overlap_001")


def compute_clustering_diagnostics(cat_sec: np.ndarray, obs_dates: set[str], cat_name: str, cohort_label: str) -> dict:
    """Compute exact temporal clustering diagnostics across verified observed days."""
    if len(cat_sec) == 0 or len(obs_dates) == 0:
        return {}
    dt = pd.to_datetime(cat_sec, unit="s", utc=True)
    day_str = dt.strftime("%Y-%m-%d")
    counts_s = pd.Series(day_str).value_counts()
    daily = np.array([int(counts_s.get(d, 0)) for d in sorted(obs_dates)], dtype=float)
    mean_d = float(daily.mean())
    var_d = float(daily.var(ddof=1)) if len(daily) > 1 else 0.0
    vmr = var_d / mean_d if mean_d > 0 else np.nan
    zero_frac = float((daily == 0).mean())
    tot_ev = float(daily.sum())
    hi5_frac = float(daily[daily >= 5].sum() / tot_ev) if tot_ev > 0 else 0.0
    hi10_frac = float(daily[daily >= 10].sum() / tot_ev) if tot_ev > 0 else 0.0

    # Inter-event times (hours)
    s_sorted = np.sort(cat_sec)
    iet_h = np.diff(s_sorted) / 3600.0 if len(s_sorted) > 1 else np.array([], dtype=float)
    iet_med = float(np.median(iet_h)) if len(iet_h) else np.nan
    iet_iqr = float(np.percentile(iet_h, 75) - np.percentile(iet_h, 25)) if len(iet_h) else np.nan
    iet_p10 = float(np.percentile(iet_h, 10)) if len(iet_h) else np.nan
    iet_p90 = float(np.percentile(iet_h, 90)) if len(iet_h) else np.nan
    frac_burst_2h = float((iet_h <= 2.0).mean()) if len(iet_h) else np.nan

    return {
        "cohort": cohort_label,
        "method": cat_name,
        "observed_days": int(len(obs_dates)),
        "total_events": int(tot_ev),
        "daily_mean": round(mean_d, 3),
        "daily_median": round(float(np.median(daily)), 2),
        "daily_sd": round(float(np.sqrt(var_d)), 3),
        "daily_max": int(daily.max()),
        "variance_to_mean_ratio": round(vmr, 3),
        "zero_event_day_fraction": round(zero_frac, 4),
        "frac_events_on_days_ge5": round(hi5_frac, 4),
        "frac_events_on_days_ge10": round(hi10_frac, 4),
        "iet_median_h": round(iet_med, 2),
        "iet_iqr_h": round(iet_iqr, 2),
        "iet_p10_h": round(iet_p10, 2),
        "iet_p90_h": round(iet_p90, 2),
        "frac_iet_le_2h": round(frac_burst_2h, 4),
    }


def evaluate_cohort(
    cohort_name: str,
    ref_df: pd.DataFrame,
    methods_sec: dict[str, np.ndarray],
    shared_null: np.ndarray,
    obs_days: int,
    n_boot: int = 1000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    ref_sec = to_unix_sec(ref_df["event_dt"])
    n_perm = shared_null.shape[0]
    sens_rows, audit_rows, amb_rows = [], [], []
    flags_store, ch_store = {}, {}

    for mname, psec in methods_sec.items():
        ps = np.sort(psec)
        for w in WINDOWS_MIN:
            met, aud = exact_assignment_and_ambiguity(ref_sec, ps, w)
            fl = fast_match_flags(ref_sec, ps, w * 60.0)
            c_rates = np.array([fast_match_flags(shared_null[k], ps, w * 60.0).mean() for k in range(n_perm)])
            ch_m = float(c_rates.mean())
            ex = met["a_obs_inclusive"] - ch_m
            adj = chance_adjusted(met["a_obs_inclusive"], ch_m)
            flags_store[(mname, w)] = fl
            ch_store[(mname, w)] = ch_m
            sens_rows.append({
                "cohort": cohort_name, "method": mname, "window_min": w, "window_label": WIN_LABELS[w],
                "obs_days": obs_days, "events_per_obs_day": round(len(psec) / max(1, obs_days), 3),
                **met,
                "a_chance_c1": round(ch_m, 4), "chance_sd": round(float(c_rates.std()), 4),
                "chance_p025": round(float(np.percentile(c_rates, 2.5)), 4),
                "chance_p975": round(float(np.percentile(c_rates, 97.5)), 4),
                "a_excess_c1": round(ex, 4),
                "a_adjusted_c1": round(adj, 4) if np.isfinite(adj) else np.nan,
            })
            audit_rows.append({"cohort": cohort_name, "method": mname, **aud})
            amb_rows.append({
                "cohort": cohort_name, "method": mname, "window_min": w,
                "cand_per_ref": met["cand_per_ref"],
                "groups_1_to_1": met["groups_1_to_1"], "groups_1_to_many": met["groups_1_to_many"],
                "groups_many_to_1": met["groups_many_to_1"], "groups_many_to_many": met["groups_many_to_many"],
            })

    # Paired comparisons vs E12_IDENTITY at ±2h and ±6h
    paired_rows, ann_rows, sub_rows = [], [], []
    blocks = ref_df["year_month"].to_numpy()
    for w in (120, 360):
        fi = flags_store[("E12_IDENTITY", w)]
        ci = ch_store[("E12_IDENTITY", w)]
        ai = chance_adjusted(float(fi.mean()), ci)
        for ext in [k for k in methods_sec.keys() if k != "E12_IDENTITY"]:
            fe = flags_store[(ext, w)]
            ce = ch_store[(ext, w)]
            ae = chance_adjusted(float(fe.mean()), ce)
            bi = paired_bootstrap(fi, fe, ci, ce, blocks, n_boot=n_boot, seed=42 + w)
            paired_rows.append({
                "cohort": cohort_name, "window_min": w, "external_catalog": ext, "n_eligible": len(ref_df),
                "both_matched": int((fi & fe).sum()), "only_e12_identity": int((fi & ~fe).sum()),
                "only_external": int((~fi & fe).sum()), "neither_matched": int((~fi & ~fe).sum()),
                "diff_obs": round(float(fi.mean() - fe.mean()), 4),
                "diff_excess": round(float((fi.mean() - ci) - (fe.mean() - ce)), 4),
                "diff_adj": round(ai - ae, 4) if (np.isfinite(ai) and np.isfinite(ae)) else np.nan,
                **bi,
            })
        for mname in methods_sec.keys():
            fl = flags_store[(mname, w)]
            for y, g in ref_df.groupby("event_year"):
                gi = g.index.to_numpy()
                ann_rows.append({"cohort": cohort_name, "method": mname, "window_min": w, "year": int(y),
                                 "n": len(gi), "matched": int(fl[gi].sum()), "a_obs": round(float(fl[gi].mean()), 4)})
            for stype in ("category", "quality_index"):
                for val, g in ref_df.groupby(stype, observed=True):
                    gi = g.index.to_numpy()
                    sub_rows.append({"cohort": cohort_name, "method": mname, "window_min": w, "subgroup_type": stype,
                                     "subgroup_value": str(val), "n": len(gi), "matched": int(fl[gi].sum()),
                                     "a_obs": round(float(fl[gi].mean()), 4)})

    return (
        pd.DataFrame(sens_rows), pd.DataFrame(audit_rows), pd.DataFrame(paired_rows),
        pd.DataFrame(ann_rows), pd.DataFrame(sub_rows), flags_store,
    )


def make_figures(fig_dir: Path, sens_c: pd.DataFrame, sens_b: pd.DataFrame, paired_c: pd.DataFrame, clust_b: pd.DataFrame, sub_c: pd.DataFrame, ann_b: pd.DataFrame, n_c: int, n_b: int):
    plt.rcParams["font.size"] = 9.2
    x = np.arange(len(WINDOWS_MIN))
    xl = [WIN_LABELS[w] for w in WINDOWS_MIN]
    cmap = {"E12_IDENTITY": "#2563eb", "E12_R1": "#d97706", "CACTus": "#0891b2", "SEEDS": "#ca8a04", "MVCC": "#be185d"}

    # Fig 1: Cohort C (all 5 catalogs) Observed vs C1 Chance
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for m in ("E12_IDENTITY", "SEEDS", "CACTus", "MVCC"):
        s = sens_c[sens_c["method"] == m].sort_values("window_min")
        ax.plot(x, s["a_obs_inclusive"] * 100, "o-", color=cmap[m], lw=2.1, label=f"{m} obs")
        ax.plot(x, s["a_chance_c1"] * 100, ":", color=cmap[m], lw=1.35, alpha=0.8)
    ax.set_xticks(x); ax.set_xticklabels(xl); ax.set_ylim(0, 105)
    ax.set_ylabel("Agreement (%) — solid: obs, dotted: C1 chance")
    ax.set_xlabel("Symmetric matching window")
    ax.set_title(f"L6b Fig 1: All-Catalog Cohort C — Observed vs C1 Chance (n={n_c} eligible)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8.3, ncol=2)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_cohort_c_obs_vs_chance.png", dpi=150); plt.close(fig)

    # Fig 2: Cohort C Chance-Adjusted Agreement
    fig, ax = plt.subplots(figsize=(9.0, 4.9))
    for m in ("E12_IDENTITY", "E12_R1", "SEEDS", "CACTus", "MVCC"):
        s = sens_c[sens_c["method"] == m].sort_values("window_min")
        ax.plot(x, s["a_adjusted_c1"] * 100, marker="s", ls="--" if m == "E12_R1" else "-", color=cmap[m], lw=2.0, label=m)
    ax.axhline(0, color="#0f172a", ls=":", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(xl)
    ax.set_ylabel("Chance-adjusted agreement (%) — C1 null")
    ax.set_xlabel("Symmetric matching window")
    ax.set_title(f"L6b Fig 2: All-Catalog Cohort C — Chance-Adjusted Agreement (n={n_c})")
    ax.grid(alpha=0.3); ax.legend(fontsize=8.4)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_cohort_c_chance_adjusted.png", dpi=150); plt.close(fig)

    # Fig 3: Cohort B (E12 + CACTus + SEEDS, ~15.6 yr!) Chance-Adjusted Agreement
    fig, ax = plt.subplots(figsize=(9.0, 4.9))
    for m in ("E12_IDENTITY", "E12_R1", "SEEDS", "CACTus"):
        s = sens_b[sens_b["method"] == m].sort_values("window_min")
        ax.plot(x, s["a_adjusted_c1"] * 100, marker="o", ls="--" if m == "E12_R1" else "-", color=cmap[m], lw=2.1, label=m)
    ax.axhline(0, color="#0f172a", ls=":", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(xl)
    ax.set_ylabel("Chance-adjusted agreement (%) — C1 null")
    ax.set_xlabel("Symmetric matching window")
    ax.set_title(f"L6b Fig 3: Multi-Year Cohort B (E12+CACTus+SEEDS, n={n_b} eligible)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8.5)
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_cohort_b_chance_adjusted.png", dpi=150); plt.close(fig)

    # Fig 4: Paired differences (Cohort C, ±2h & ±6h)
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), sharey=True)
    for ax, wm, title in ((axes[0], 120, "±2h Primary Exploratory"), (axes[1], 360, "±6h Continuity")):
        sub = paired_c[paired_c["window_min"] == wm]
        yp = np.arange(len(sub))
        d = sub["diff_adj"].to_numpy() * 100
        lo = np.maximum(d - sub["diff_adj_lo"].to_numpy() * 100, 0)
        hi = np.maximum(sub["diff_adj_hi"].to_numpy() * 100 - d, 0)
        ax.errorbar(d, yp, xerr=[lo, hi], fmt="o", capsize=5, color="#2563eb", lw=2)
        ax.axvline(0, color="#dc2626", ls="--", lw=1.2)
        ax.set_yticks(yp); ax.set_yticklabels(sub["external_catalog"])
        ax.set_xlabel("ΔA_adjusted (E12_IDENTITY − External, pct pts)")
        ax.set_title(title); ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"L6b Fig 4: Paired Chance-Adjusted Differences with 95% Month-Bootstrap CI (Cohort C, n={n_c})", fontweight="bold")
    fig.tight_layout(); fig.savefig(fig_dir / "fig4_paired_differences_cohort_c.png", dpi=150); plt.close(fig)

    # Fig 5: Clustering Diagnostics (VMR & Zero-event-day fraction & Burst <=2h)
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 4.2))
    cb = clust_b[clust_b["method"].isin(["E12_IDENTITY", "CACTus", "SEEDS", "MVCC"])]
    ms = cb["method"].tolist()
    cols = [cmap[m] for m in ms]
    for ax, col, title, yl in (
        (axes[0], "variance_to_mean_ratio", "Daily Count VMR (Var/Mean)", "VMR (>1 = clustered)"),
        (axes[1], "zero_event_day_fraction", "Zero-Event Day Fraction", "Fraction of obs. days"),
        (axes[2], "frac_iet_le_2h", "Burst Fraction (IET ≤ 2h)", "Fraction of inter-event times"),
    ):
        vals = cb[col].to_numpy() * (100 if "frac" in col else 1)
        bars = ax.bar(ms, vals, color=cols, alpha=0.88)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() * 1.02 + 0.2, f"{v:.1f}" + ("%" if "frac" in col else ""), ha="center", fontsize=8.0)
        ax.set_title(title); ax.set_ylabel(yl); ax.tick_params(axis="x", rotation=18); ax.grid(axis="y", alpha=0.3)
    fig.suptitle("L6b Fig 5: Quantitative Temporal Clustering Diagnostics (Cohort B, 2007–2023)", fontweight="bold")
    fig.tight_layout(); fig.savefig(fig_dir / "fig5_clustering_diagnostics.png", dpi=150); plt.close(fig)

    # Fig 6: Annual agreement in Cohort B (±2h)
    a2 = ann_b[ann_b["window_min"] == 120]
    fig, ax = plt.subplots(figsize=(11.0, 4.8))
    for m in ("E12_IDENTITY", "SEEDS", "CACTus"):
        s = a2[a2["method"] == m].sort_values("year")
        ax.plot(s["year"], s["a_obs"] * 100, "o-", color=cmap[m], lw=1.9, label=m)
    ax.set_ylim(0, 108); ax.set_ylabel("Observed agreement (%) at ±2h")
    ax.set_xlabel("Year (Cohort B: verified E12+CACTus+SEEDS coverage)")
    ax.set_title(f"L6b Fig 6: Annual Temporal Agreement Across 2007–2023 (±2h, n={n_b})")
    ax.grid(alpha=0.3); ax.legend(fontsize=8.6)
    fig.tight_layout(); fig.savefig(fig_dir / "fig6_annual_agreement_cohort_b.png", dpi=150); plt.close(fig)

    # Fig 7: Category agreement in Cohort C (±2h)
    sc = sub_c[(sub_c["subgroup_type"] == "category") & (sub_c["window_min"] == 120)]
    cats = sorted(sc["subgroup_value"].unique())
    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    xc = np.arange(len(cats)); w = 0.19
    for i, m in enumerate(("E12_IDENTITY", "SEEDS", "CACTus", "MVCC")):
        vals = [float(sc[(sc["method"] == m) & (sc["subgroup_value"] == c)]["a_obs"].iloc[0]) * 100 if len(sc[(sc["method"] == m) & (sc["subgroup_value"] == c)]) else 0 for c in cats]
        ax.bar(xc + (i - 1.5) * w, vals, w, label=m, color=cmap[m], alpha=0.88)
    ax.set_xticks(xc); ax.set_xticklabels(cats); ax.set_ylim(0, 110)
    ax.set_ylabel("Observed agreement (%) at ±2h")
    ax.set_title(f"L6b Fig 7: Agreement by CME Category (Cohort C, n={n_c}, ±2h)")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8.4)
    fig.tight_layout(); fig.savefig(fig_dir / "fig7_category_agreement_cohort_c.png", dpi=150); plt.close(fig)


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--ref-csv", type=Path, default=Path("external_catalogs/cme_seg_lasco/processed/cme_seg_lasco_events.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/l6b_extended_external_catalog_comparison_001"))
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()

    out = args.out_dir
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # Load reference & DMLab verified common catalog
    ref = pd.read_csv(args.ref_csv)
    ref["event_dt"] = pd.to_datetime(ref["event_time_utc"], utc=True)
    ref["event_date"] = ref["event_dt"].dt.strftime("%Y-%m-%d")
    ref["year_month"] = ref["event_dt"].dt.strftime("%Y-%m")
    ref_07_23 = ref[(ref["event_year"] >= 2007) & (ref["event_year"] <= 2023)].reset_index(drop=True)

    ev = pd.read_csv(COMMON_CAT / "common_events_primary.csv", low_memory=False)
    ev["t0_dt"] = pd.to_datetime(ev["reference_time_utc"], utc=True, errors="coerce")
    ev = ev.dropna(subset=["t0_dt"]).copy()
    ev["t0_sec"] = to_unix_sec(ev["t0_dt"])
    ev["ref_day"] = ev["t0_dt"].dt.strftime("%Y-%m-%d")

    av = pd.read_csv(COMMON_CAT / "daily_availability.csv")
    av = av[(av["date"] >= "2007-01-01") & (av["date"] <= "2023-12-31")].copy()
    av_b_dates = set(av[(av["cactus_monthly_status"] == "PARSED") & (av["seeds_monthly_status"] == "PARSED") & (av["e12_rd_pairs"] > 0)]["date"])
    av_c_dates = set(av[(av["cactus_monthly_status"] == "PARSED") & (av["seeds_monthly_status"] == "PARSED") & (av["mvcc_monthly_status"] == "PARSED") & (av["e12_rd_pairs"] > 0)]["date"])

    # Inventory & dedup audit
    ev.groupby("catalog").agg(
        total_primary=("event_id", "count"),
        unique_ids=("event_id", "nunique"),
        min_utc=("reference_time_utc", "min"),
        max_utc=("reference_time_utc", "max"),
    ).reset_index().to_csv(out / "expanded_catalog_inventory.csv", index=False)

    rd_sec, _ = load_rd_manifest_all(2007, 2023)
    r_sec = to_unix_sec(ref_07_23["event_dt"])
    e12_elig, _, _, _, _ = check_eligibility(r_sec, rd_sec, 12, 2.0)
    in_b = e12_elig & ref_07_23["event_date"].isin(av_b_dates).to_numpy()
    in_c = e12_elig & ref_07_23["event_date"].isin(av_c_dates).to_numpy()

    pd.DataFrame({
        "reference_event_id": ref_07_23["reference_event_id"],
        "event_time_utc": ref_07_23["event_time_utc"],
        "event_year": ref_07_23["event_year"],
        "e12_eligible": e12_elig,
        "in_cohort_b_e12_cactus_seeds": in_b,
        "in_cohort_c_all_5_catalogs": in_c,
    }).to_csv(out / "expanded_common_cohort_eligibility.csv", index=False)

    ref_b = ref_07_23.loc[in_b].reset_index(drop=True)
    ref_c = ref_07_23.loc[in_c].reset_index(drop=True)
    print(f"[COHORTS] Cohort B (E12+CACTus+SEEDS): n={len(ref_b)} ({len(av_b_dates)} days) | Cohort C (All 5): n={len(ref_c)} ({len(av_c_dates)} days)", flush=True)

    # Filter event streams strictly to verified observed dates of each cohort
    def _filter_dates(cat_name: str, dates_set: set[str]) -> np.ndarray:
        sub = ev[(ev["catalog"] == cat_name) & (ev["ref_day"].isin(dates_set))]
        return sub["t0_sec"].to_numpy()

    methods_b = {m: _filter_dates(m, av_b_dates) for m in ("E12_IDENTITY", "E12_R1", "CACTus", "SEEDS")}
    methods_c = {m: _filter_dates(m, av_c_dates) for m in ("E12_IDENTITY", "E12_R1", "CACTus", "SEEDS", "MVCC")}

    # Precompute shared C1 null pools restricted strictly to verified dates
    pools_yr = build_eligible_pools_by_year(rd_sec, 2007, 2023, step_sec=3600.0)
    def _make_shared_null(ref_df: pd.DataFrame, valid_dates: set[str], seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        ry = ref_df["event_year"].to_numpy(dtype=int)
        uy = sorted(np.unique(ry).tolist())
        pool_map = {}
        for y in uy:
            py = pools_yr[y]
            d_str = pd.to_datetime(py, unit="s", utc=True).strftime("%Y-%m-%d")
            keep = np.isin(d_str, list(valid_dates))
            pool_map[y] = py[keep] if keep.any() else py
        arr = np.empty((args.n_perm, len(ref_df)), dtype=np.float64)
        for k in range(args.n_perm):
            ptr = 0
            for y in uy:
                cnt = int((ry == y).sum())
                arr[k, ptr:ptr + cnt] = rng.choice(pool_map[y], size=cnt, replace=True) + rng.uniform(-1800.0, 1800.0, size=cnt)
                ptr += cnt
        return arr

    null_b = _make_shared_null(ref_b, av_b_dates, 42)
    null_c = _make_shared_null(ref_c, av_c_dates, 42)

    print("[EVAL] Evaluating Cohort C (All 5 catalogs)...", flush=True)
    sens_c, aud_c, paired_c, ann_c, sub_c, fl_c = evaluate_cohort("COHORT_C_ALL_5", ref_c, methods_c, null_c, len(av_c_dates), args.n_boot)
    print("[EVAL] Evaluating Cohort B (E12+CACTus+SEEDS)...", flush=True)
    sens_b, aud_b, paired_b, ann_b, sub_b, fl_b = evaluate_cohort("COHORT_B_E12_CAC_SEEDS", ref_b, methods_b, null_b, len(av_b_dates), args.n_boot)

    pd.concat([sens_c, sens_b], ignore_index=True).to_csv(out / "expanded_agreement_summary.csv", index=False)
    pd.concat([aud_c, aud_b], ignore_index=True).to_csv(out / "assignment_exactness_audit.csv", index=False)
    pd.concat([paired_c, paired_b], ignore_index=True).to_csv(out / "paired_bootstrap_comparison.csv", index=False)
    pd.concat([ann_c, ann_b], ignore_index=True).to_csv(out / "annual_catalog_comparison.csv", index=False)
    pd.concat([sub_c, sub_b], ignore_index=True).to_csv(out / "subgroup_catalog_comparison.csv", index=False)

    # Quantitative temporal clustering diagnostics (directly tests SEEDS vs E12 hypothesis!)
    clust_rows = []
    for m, sec in methods_c.items():
        clust_rows.append(compute_clustering_diagnostics(sec, av_c_dates, m, "COHORT_C_ALL_5"))
    for m, sec in methods_b.items():
        clust_rows.append(compute_clustering_diagnostics(sec, av_b_dates, m, "COHORT_B_E12_CAC_SEEDS"))
    # Include MVCC in Cohort B figure helper using Cohort C stats
    clust_df = pd.DataFrame(clust_rows)
    clust_df.to_csv(out / "event_clustering_diagnostics.csv", index=False)

    # Updated L7 disagreement case candidates (Cohort C, ±2h)
    f_id, f_ca, f_se, f_mv = fl_c[("E12_IDENTITY", 120)], fl_c[("CACTus", 120)], fl_c[("SEEDS", 120)], fl_c[("MVCC", 120)]
    dis = ref_c[["reference_event_id", "event_time_utc", "event_year", "category", "quality_index", "angular_width_deg"]].copy()
    dis["match_e12_id"] = f_id; dis["match_cactus"] = f_ca; dis["match_seeds"] = f_se; dis["match_mvcc"] = f_mv
    dis["l7_group"] = np.where(f_id & ~f_ca & ~f_se & ~f_mv, "ONLY_E12",
                      np.where(~f_id & (f_ca | f_se | f_mv), "EXT_ONLY_MISSED_BY_E12",
                      np.where(f_id & f_ca & f_se & f_mv, "ALL_CATALOGS_MATCHED",
                      np.where(~f_id & ~f_ca & ~f_se & ~f_mv, "NONE_MATCHED", "MIXED_PARTIAL"))))
    dis.to_csv(out / "l7_disagreement_case_candidates.csv", index=False)

    # Save L6 vs L6b cohort scale comparison
    l6b_comp = {
        "l6_cohort_c_days": 401, "l6_cohort_c_n_ref": 62,
        "l6b_cohort_c_days": int(len(av_c_dates)), "l6b_cohort_c_n_ref": int(len(ref_c)),
        "l6b_cohort_b_days": int(len(av_b_dates)), "l6b_cohort_b_n_ref": int(len(ref_b)),
        "expansion_factor_c_ref": round(len(ref_c) / 62.0, 2),
        "expansion_factor_b_ref": round(len(ref_b) / 62.0, 2),
    }
    (out / "l6_vs_l6b_comparison.json").write_text(json.dumps(l6b_comp, indent=2), encoding="utf-8")

    # Figures
    clust_for_fig = pd.concat([
        clust_df[(clust_df["cohort"] == "COHORT_B_E12_CAC_SEEDS") & (clust_df["method"] != "E12_R1")],
        clust_df[(clust_df["cohort"] == "COHORT_C_ALL_5") & (clust_df["method"] == "MVCC")],
    ], ignore_index=True)
    make_figures(fig_dir, sens_c, sens_b, paired_c, clust_for_fig, sub_c, ann_b, len(ref_c), len(ref_b))
    print(f"[DONE] Phase L6b completed in {time.time() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
