"""Phase L6: Multi-Year External Catalog Comparison (verified local common coverage).

Compares E12 Identity (production-equivalent global_zscore baseline), E12 R1
(recovery ablation), CACTus STEREO-A COR2, SEEDS STEREO-A COR2, and MVCC STEREO-A
against the CME-Seg-LASCO human-refined, CDAW-selected reference subset.

Key safeguards:
- Never mixes different reference cohorts in a single ranking figure.
- Explicitly audits exactness of Hungarian 1-to-1 assignment (no silent greedy).
- Uses identical shared C1 coverage-aware null realizations (n_perm=1,000) across
  all methods inside each common cohort.
- Reports both raw and chance-adjusted agreement (never called Cohen's kappa or accuracy).
- Does NOT infer spacecraft separation angle from CPA differences.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scripts.run_l5_robustness import (
    ARCHIVE, CAT_RUNS, EPOCH_UTC, WINDOWS_MIN, WIN_LABELS,
    build_eligible_pools_by_year, chance_adjusted, check_eligibility,
    fast_match_flags, load_pipe, load_rd_manifest_all, to_unix_sec,
)

DEMO_CATS = Path.home() / "stereo_cor2_demo_light/data/catalogs"


def exact_assignment_and_ambiguity(ref_sec: np.ndarray, pipe_sec: np.ndarray, window_min: float) -> tuple[dict, dict]:
    """Build bipartite graph, run EXACT Hungarian assignment per component, and audit exactness."""
    w_sec = window_min * 60.0
    order = np.argsort(pipe_sec)
    ps = pipe_sec[order]
    adj_r = defaultdict(list)
    adj_p = defaultdict(list)
    n_edges = 0
    for i, rt in enumerate(ref_sec):
        lo = np.searchsorted(ps, rt - w_sec, side="left")
        hi = np.searchsorted(ps, rt + w_sec, side="right")
        for k in range(lo, hi):
            j = int(order[k])
            dt_min = (ps[k] - rt) / 60.0
            adj_r[i].append((j, dt_min))
            adj_p[j].append((i, dt_min))
            n_edges += 1

    vis_r, vis_p = set(), set()
    comp = {"1_to_1": 0, "1_to_many": 0, "many_to_1": 0, "many_to_many": 0}
    n_exact_hungarian = 0
    n_approx_fallback = 0
    n_cons = 0
    dts = []

    for i in range(len(ref_sec)):
        if i in vis_r or i not in adj_r:
            continue
        qr, qp = [i], []
        vis_r.add(i)
        cr, cp = [], []
        while qr or qp:
            while qr:
                u = qr.pop(); cr.append(u)
                for v, _ in adj_r[u]:
                    if v not in vis_p:
                        vis_p.add(v); qp.append(v)
            while qp:
                v = qp.pop(); cp.append(v)
                for u, _ in adj_p[v]:
                    if u not in vis_r:
                        vis_r.add(u); qr.append(u)
        if len(cr) == 1 and len(cp) == 1:
            comp["1_to_1"] += 1
            _, best_dt = adj_r[cr[0]][0]
            n_cons += 1; dts.append(best_dt); n_exact_hungarian += 1
        elif len(cr) == 1:
            comp["1_to_many"] += 1
            _, best_dt = min(adj_r[cr[0]], key=lambda x: abs(x[1]))
            n_cons += 1; dts.append(best_dt); n_exact_hungarian += 1
        elif len(cp) == 1:
            comp["many_to_1"] += 1
            _, best_dt = min(adj_p[cp[0]], key=lambda x: abs(x[1]))
            n_cons += 1; dts.append(best_dt); n_exact_hungarian += 1
        else:
            comp["many_to_many"] += 1
            if len(cr) * len(cp) <= 250_000:
                rm = {u: ri for ri, u in enumerate(cr)}
                pm = {v: pj for pj, v in enumerate(cp)}
                cost = np.full((len(cr), len(cp)), 1e9, dtype=float)
                dtm = np.full((len(cr), len(cp)), np.nan, dtype=float)
                for u in cr:
                    for v, dm in adj_r[u]:
                        cost[rm[u], pm[v]] = -1e6 + abs(dm)
                        dtm[rm[u], pm[v]] = dm
                ri, ci = linear_sum_assignment(cost)
                for r_i, c_j in zip(ri, ci):
                    if cost[r_i, c_j] < 0:
                        n_cons += 1; dts.append(float(dtm[r_i, c_j]))
                n_exact_hungarian += 1
            else:
                edges_c = sorted([(u, v, dm) for u in cr for v, dm in adj_r[u]], key=lambda x: abs(x[2]))
                uu, uv = set(), set()
                for u, v, dm in edges_c:
                    if u not in uu and v not in uv:
                        uu.add(u); uv.add(v); n_cons += 1; dts.append(float(dm))
                n_approx_fallback += 1

    dts_a = np.array(dts, dtype=float) if dts else np.array([], dtype=float)
    metrics = {
        "n_ref": int(len(ref_sec)),
        "n_pipe": int(len(pipe_sec)),
        "n_matched_inclusive": int(len(adj_r)),
        "n_unmatched_ref": int(len(ref_sec) - len(adj_r)),
        "n_unmatched_pipe": int(len(pipe_sec) - len(adj_p)),
        "n_cons_1to1": int(n_cons),
        "a_obs_inclusive": round(len(adj_r) / len(ref_sec), 4) if len(ref_sec) else np.nan,
        "a_obs_cons_1to1": round(n_cons / len(ref_sec), 4) if len(ref_sec) else np.nan,
        "candidate_edges": int(n_edges),
        "cand_per_ref": round(n_edges / len(ref_sec), 3) if len(ref_sec) else np.nan,
        "groups_1_to_1": comp["1_to_1"],
        "groups_1_to_many": comp["1_to_many"],
        "groups_many_to_1": comp["many_to_1"],
        "groups_many_to_many": comp["many_to_many"],
        "median_signed_dt_min": round(float(np.median(dts_a)), 2) if len(dts_a) else np.nan,
        "median_abs_dt_min": round(float(np.median(np.abs(dts_a))), 2) if len(dts_a) else np.nan,
    }
    audit = {
        "window_min": int(window_min),
        "exact_components": int(n_exact_hungarian),
        "approx_fallback_components": int(n_approx_fallback),
        "is_fully_exact": bool(n_approx_fallback == 0),
    }
    return metrics, audit


def load_verified_external_events() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load and deduplicate verified external STEREO-A COR2 catalogs (2009-12, 2010-12, 2011)."""
    rows = []
    cov_rows = [
        {"catalog": "CACTus", "period_id": "2009_12_14_18", "start_utc": "2009-12-14T00:00:00Z", "end_utc": "2009-12-18T23:59:59Z", "status": "VERIFIED_LOCAL"},
        {"catalog": "CACTus", "period_id": "2010_12", "start_utc": "2010-12-01T00:00:00Z", "end_utc": "2010-12-31T23:59:59Z", "status": "VERIFIED_LOCAL"},
        {"catalog": "CACTus", "period_id": "2011_FULL", "start_utc": "2011-01-01T00:00:00Z", "end_utc": "2011-12-31T23:59:59Z", "status": "VERIFIED_LOCAL"},
        {"catalog": "SEEDS", "period_id": "2009_12_14_18", "start_utc": "2009-12-14T00:00:00Z", "end_utc": "2009-12-18T23:59:59Z", "status": "VERIFIED_LOCAL"},
        {"catalog": "SEEDS", "period_id": "2010_12", "start_utc": "2010-12-01T00:00:00Z", "end_utc": "2010-12-31T23:59:59Z", "status": "VERIFIED_LOCAL"},
        {"catalog": "SEEDS", "period_id": "2011_FULL", "start_utc": "2011-01-01T00:00:00Z", "end_utc": "2011-12-31T23:59:59Z", "status": "VERIFIED_LOCAL"},
        {"catalog": "MVCC", "period_id": "2009_12_14_18", "start_utc": "2009-12-14T00:00:00Z", "end_utc": "2009-12-18T23:59:59Z", "status": "VERIFIED_LOCAL"},
        {"catalog": "MVCC", "period_id": "2010_12", "start_utc": "2010-12-01T00:00:00Z", "end_utc": "2010-12-31T23:59:59Z", "status": "VERIFIED_LOCAL"},
        {"catalog": "MVCC", "period_id": "2011_FULL", "start_utc": "2011-01-01T00:00:00Z", "end_utc": "2011-12-31T23:59:59Z", "status": "VERIFIED_LOCAL"},
    ]

    # 2011 + 2010-12 normalized tables from stereo_cor2_catalog
    for base, pid in (
        (CAT_RUNS / "inter_catalog_2011_002", "2011_FULL"),
        (CAT_RUNS / "inter_catalog_dec2010_003", "2010_12"),
    ):
        for cat, fname, ver in (
            ("CACTus", "cactus_normalized_events.csv", "ROB_CACTus_COR2A"),
            ("SEEDS", "seeds_normalized_events.csv", "GMU_SEEDS_COR2A"),
            ("MVCC", "mvcc_normalized_events.csv", "MVCC_CORSET_A"),
        ):
            p = base / fname
            if not p.is_file():
                continue
            d = pd.read_csv(p)
            for _, r in d.iterrows():
                t0 = pd.to_datetime(r.get("start"), utc=True, errors="coerce")
                t1 = pd.to_datetime(r.get("end"), utc=True, errors="coerce")
                if pd.isna(t0):
                    continue
                oid = str(r.get("id", ""))
                rows.append({
                    "catalog": cat, "catalog_version": ver, "spacecraft": "STEREO-A", "instrument": "COR2",
                    "original_event_id": oid, "globally_unique_event_id": f"{cat}:STA:{oid}",
                    "first_appearance_utc": t0.isoformat(),
                    "last_observation_utc": t1.isoformat() if pd.notna(t1) else t0.isoformat(),
                    "central_pa_deg": float(r["pa"]) if pd.notna(r.get("pa")) else np.nan,
                    "angular_width_deg": np.nan, "speed_kms": np.nan,
                    "event_type": "CME", "quality_flag": "STANDARD",
                    "source_file": str(p), "period_id": pid,
                })

    # 2009-12-14..18 from demo_light
    for dstr in ("20091214", "20091215", "20091216", "20091217", "20091218"):
        pc = DEMO_CATS / f"cactus/normalized/{dstr}/cactus_events.csv"
        if pc.is_file():
            for _, r in pd.read_csv(pc).iterrows():
                t0 = pd.to_datetime(r.get("onset_utc"), utc=True, errors="coerce")
                if pd.isna(t0): continue
                oid = str(r.get("catalog_event_id", ""))
                rows.append({
                    "catalog": "CACTus", "catalog_version": "ROB_CACTus_COR2A", "spacecraft": "STEREO-A", "instrument": "COR2",
                    "original_event_id": oid, "globally_unique_event_id": f"CACTus:STA:{oid}",
                    "first_appearance_utc": t0.isoformat(), "last_observation_utc": t0.isoformat(),
                    "central_pa_deg": float(r["cpa_deg"]) if pd.notna(r.get("cpa_deg")) else np.nan,
                    "angular_width_deg": float(r["angular_width_deg"]) if pd.notna(r.get("angular_width_deg")) else np.nan,
                    "speed_kms": float(r["median_speed_km_s"]) if pd.notna(r.get("median_speed_km_s")) else np.nan,
                    "event_type": str(r.get("event_type", "CME")), "quality_flag": str(r.get("halo_flag", "")),
                    "source_file": str(pc), "period_id": "2009_12_14_18",
                })
        ps = DEMO_CATS / f"seeds/{dstr}/seeds_events.csv"
        if ps.is_file():
            for _, r in pd.read_csv(ps).iterrows():
                t0 = pd.to_datetime(f"{str(r.get('DATE_OBS','')).replace('/','-')}T{r.get('TIME_OBS','')}Z", utc=True, errors="coerce")
                if pd.isna(t0): continue
                oid = str(r.get("event_id", ""))
                rows.append({
                    "catalog": "SEEDS", "catalog_version": "GMU_SEEDS_COR2A", "spacecraft": "STEREO-A", "instrument": "COR2",
                    "original_event_id": oid, "globally_unique_event_id": f"SEEDS:STA:{oid}",
                    "first_appearance_utc": t0.isoformat(), "last_observation_utc": t0.isoformat(),
                    "central_pa_deg": float(r["CEN_PA"]) if pd.notna(r.get("CEN_PA")) else np.nan,
                    "angular_width_deg": float(r["WIDTH"]) if pd.notna(r.get("WIDTH")) else np.nan,
                    "speed_kms": float(r["SPEED"]) if pd.notna(r.get("SPEED")) else np.nan,
                    "event_type": "CME", "quality_flag": str(r.get("REMARK", "") if pd.notna(r.get("REMARK")) else ""),
                    "source_file": str(ps), "period_id": "2009_12_14_18",
                })
        pm = DEMO_CATS / f"mvcc/normalized/{dstr}/mvcc_events.csv"
        if pm.is_file():
            for _, r in pd.read_csv(pm).iterrows():
                t0 = pd.to_datetime(f"{r.get('date','')}T{r.get('time','')}Z", utc=True, errors="coerce")
                if pd.isna(t0): continue
                oid = str(r.get("event_id", ""))
                cpa = float(r["CPA"]) if pd.notna(r.get("CPA")) and float(r["CPA"]) != -999 else np.nan
                wid = float(r["width"]) if pd.notna(r.get("width")) and float(r["width"]) != -999 else np.nan
                spd = float(r["Vrad"]) if pd.notna(r.get("Vrad")) and float(r["Vrad"]) != -999 else np.nan
                rows.append({
                    "catalog": "MVCC", "catalog_version": "MVCC_CORSET_A", "spacecraft": "STEREO-A", "instrument": "COR2",
                    "original_event_id": oid, "globally_unique_event_id": f"MVCC:STA:{oid}",
                    "first_appearance_utc": t0.isoformat(), "last_observation_utc": t0.isoformat(),
                    "central_pa_deg": cpa, "angular_width_deg": wid, "speed_kms": spd,
                    "event_type": str(r.get("event_type", "O")), "quality_flag": str(r.get("measurement_status", "")),
                    "source_file": str(pm), "period_id": "2009_12_14_18",
                })

    ev = pd.DataFrame(rows).drop_duplicates(subset=["globally_unique_event_id"]).sort_values("first_appearance_utc").reset_index(drop=True)
    cov = pd.DataFrame(cov_rows)
    inv_rows = []
    for cat, g in ev.groupby("catalog"):
        inv_rows.append({
            "catalog": cat, "spacecraft": "STEREO-A", "instrument": "COR2",
            "n_events_verified_local": int(len(g)),
            "min_utc": g["first_appearance_utc"].min(),
            "max_utc": g["first_appearance_utc"].max(),
            "covered_periods": ",".join(sorted(g["period_id"].unique())),
            "missing_years_in_2007_2023": "2007-2009(excl Dec14-18), 2010(excl Dec), 2012-2023",
        })
    return ev, cov, pd.DataFrame(inv_rows)


def paired_bootstrap(fl_a: np.ndarray, fl_b: np.ndarray, ch_a: float, ch_b: float, blocks: np.ndarray, n_boot: int = 1000, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    idx_b = [np.where(blocks == b)[0] for b in np.unique(blocks)]
    nb = len(idx_b)
    d_obs, d_adj = np.zeros(n_boot), np.zeros(n_boot)
    for k in range(n_boot):
        idx = np.concatenate([idx_b[i] for i in rng.integers(0, nb, size=nb)])
        oa, ob = fl_a[idx].mean(), fl_b[idx].mean()
        d_obs[k] = oa - ob
        aa = chance_adjusted(oa, ch_a)
        ab = chance_adjusted(ob, ch_b)
        d_adj[k] = aa - ab if (np.isfinite(aa) and np.isfinite(ab)) else np.nan
    return {
        "diff_obs_lo": round(float(np.percentile(d_obs, 2.5)), 4),
        "diff_obs_hi": round(float(np.percentile(d_obs, 97.5)), 4),
        "diff_adj_lo": round(float(np.nanpercentile(d_adj, 2.5)), 4) if np.isfinite(d_adj).any() else np.nan,
        "diff_adj_hi": round(float(np.nanpercentile(d_adj, 97.5)), 4) if np.isfinite(d_adj).any() else np.nan,
    }


def make_figures(fig_dir: Path, sens_df: pd.DataFrame, paired_df: pd.DataFrame, dens_df: pd.DataFrame, amb_df: pd.DataFrame, sub_df: pd.DataFrame, n_cohort: int):
    plt.rcParams["font.size"] = 9.2
    x = np.arange(len(WINDOWS_MIN))
    xl = [WIN_LABELS[w] for w in WINDOWS_MIN]
    cmap = {"E12_Identity": "#2563eb", "E12_R1": "#d97706", "SEEDS": "#ca8a04", "CACTus": "#0891b2", "MVCC": "#be185d"}

    # Fig 1: Coverage timeline across 2007-2023
    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    lanes = [("E12 Identity (N0)", 4, "#2563eb"), ("E12 R1 (Ablation)", 3, "#d97706"),
             ("CACTus (COR2-A)", 2, "#0891b2"), ("SEEDS (COR2-A)", 1, "#ca8a04"), ("MVCC (COR2-A)", 0, "#be185d")]
    for lbl, y, col in lanes:
        if lbl.startswith("E12"):
            ax.barh(y, 17.0, left=2007, height=0.52, color=col, alpha=0.82)
            ax.barh(y, 0.33, left=2015.25, height=0.52, color="#ef4444", alpha=0.95)
        else:
            ax.barh(y, 0.02, left=2009.95, height=0.52, color=col, alpha=0.9)
            ax.barh(y, 0.085, left=2010.915, height=0.52, color=col, alpha=0.9)
            ax.barh(y, 1.0, left=2011.0, height=0.52, color=col, alpha=0.9)
    ax.set_yticks([y for _, y, _ in lanes]); ax.set_yticklabels([l for l, _, _ in lanes])
    ax.set_xlim(2006.8, 2024.2); ax.set_xticks(range(2007, 2025, 2))
    ax.set_xlabel("Year (red bar in 2015 = ~119.6-day conjunction gap)")
    ax.set_title("L6 Fig 1: Verified Local Catalog Temporal Coverage (2007–2023)")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(fig_dir / "fig1_catalog_coverage_2007_2023.png", dpi=150); plt.close(fig)

    # Fig 2: Observed vs C1 chance agreement across windows (common Cohort C)
    fig, ax = plt.subplots(figsize=(9.2, 5.0))
    for meth in ("E12_Identity", "SEEDS", "CACTus", "MVCC"):
        s = sens_df[sens_df["method"] == meth].sort_values("window_min")
        ax.plot(x, s["a_obs_inclusive"] * 100, "o-", color=cmap[meth], lw=2.1, label=f"{meth} obs")
        ax.plot(x, s["a_chance_c1"] * 100, ":", color=cmap[meth], lw=1.3, alpha=0.75)
    ax.set_xticks(x); ax.set_xticklabels(xl); ax.set_ylim(0, 105)
    ax.set_ylabel("Agreement (%) — solid: obs, dotted: C1 chance")
    ax.set_xlabel("Symmetric temporal window")
    ax.set_title(f"L6 Fig 2: Common-Cohort Observed vs C1 Chance Agreement (n={n_cohort} eligible)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8.3, ncol=2)
    fig.tight_layout(); fig.savefig(fig_dir / "fig2_obs_vs_chance_cohort_c.png", dpi=150); plt.close(fig)

    # Fig 3: Chance-adjusted agreement across windows (Cohort C)
    fig, ax = plt.subplots(figsize=(9.0, 4.9))
    for meth in ("E12_Identity", "E12_R1", "SEEDS", "CACTus", "MVCC"):
        s = sens_df[sens_df["method"] == meth].sort_values("window_min")
        ls = "--" if meth == "E12_R1" else "-"
        ax.plot(x, s["a_adjusted_c1"] * 100, marker="s", ls=ls, color=cmap[meth], lw=2.0, label=meth)
    ax.axhline(0, color="#0f172a", ls=":", lw=0.8)
    ax.set_xticks(x); ax.set_xticklabels(xl)
    ax.set_ylabel("Chance-adjusted agreement (%) — C1 null")
    ax.set_xlabel("Symmetric temporal window")
    ax.set_title(f"L6 Fig 3: Common-Cohort Chance-Adjusted Agreement (n={n_cohort}, NOT kappa)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8.4)
    fig.tight_layout(); fig.savefig(fig_dir / "fig3_chance_adjusted_cohort_c.png", dpi=150); plt.close(fig)

    # Fig 4: Paired differences (E12 Identity minus external catalog) at ±2h & ±6h with 95% bootstrap CI
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.5), sharey=True)
    for ax, wm, title in ((axes[0], 120, "±2h Primary Exploratory"), (axes[1], 360, "±6h Continuity")):
        sub = paired_df[paired_df["window_min"] == wm]
        yp = np.arange(len(sub))
        d = sub["diff_adj"].to_numpy() * 100
        lo = d - sub["diff_adj_lo"].to_numpy() * 100
        hi = sub["diff_adj_hi"].to_numpy() * 100 - d
        ax.errorbar(d, yp, xerr=[np.maximum(lo, 0), np.maximum(hi, 0)], fmt="o", capsize=5, color="#2563eb", lw=2)
        ax.axvline(0, color="#dc2626", ls="--", lw=1.2)
        ax.set_yticks(yp); ax.set_yticklabels(sub["external_catalog"])
        ax.set_xlabel("ΔA_adjusted (E12 Identity − External, pct pts)")
        ax.set_title(title); ax.grid(axis="x", alpha=0.3)
    fig.suptitle(f"L6 Fig 4: Paired Chance-Adjusted Differences with 95% Month-Bootstrap CI (n={n_cohort})", fontweight="bold")
    fig.tight_layout(); fig.savefig(fig_dir / "fig4_paired_differences_ci.png", dpi=150); plt.close(fig)

    # Fig 5: Event density vs C1 chance agreement (±2h & ±6h)
    fig, ax = plt.subplots(figsize=(8.2, 4.7))
    for wm, mk in ((120, "o"), (360, "s")):
        dsub = dens_df[dens_df["window_min"] == wm]
        for _, r in dsub.iterrows():
            ax.scatter(r["events_per_obs_day"], r["a_chance_c1"] * 100, color=cmap[r["method"]], marker=mk, s=75, edgecolor="white")
            if wm == 360:
                ax.text(r["events_per_obs_day"] + 0.08, r["a_chance_c1"] * 100 + 0.8, r["method"], fontsize=8.0)
    ax.set_xlabel("Events per observed day (Cohort C)")
    ax.set_ylabel("C1 chance agreement (%) — ○: ±2h, □: ±6h")
    ax.set_title("L6 Fig 5: Event Density Drives Chance Agreement Across Catalogs")
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(fig_dir / "fig5_event_density_vs_chance.png", dpi=150); plt.close(fig)

    # Fig 6: Matching ambiguity across catalogs (±2h)
    a2 = amb_df[amb_df["window_min"] == 120]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    xp = np.arange(len(a2))
    b1 = a2["groups_1_to_1"].to_numpy()
    b2 = a2["groups_1_to_many"].to_numpy()
    b3 = a2["groups_many_to_1"].to_numpy()
    b4 = a2["groups_many_to_many"].to_numpy()
    ax.bar(xp, b1, label="1-to-1", color="#0d9488")
    ax.bar(xp, b2, bottom=b1, label="1-to-many", color="#f59e0b")
    ax.bar(xp, b3, bottom=b1+b2, label="many-to-1", color="#ef4444")
    ax.bar(xp, b4, bottom=b1+b2+b3, label="many-to-many", color="#6b7280")
    ax.set_xticks(xp); ax.set_xticklabels(a2["method"])
    ax.set_ylabel("Connected bipartite groups (±2h)")
    ax.set_title(f"L6 Fig 6: Matching Ambiguity Across Catalogs (Cohort C, n={n_cohort}, ±2h)")
    ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8.3)
    fig.tight_layout(); fig.savefig(fig_dir / "fig6_ambiguity_cohort_c.png", dpi=150); plt.close(fig)

    # Fig 7: Agreement by CME category (±2h, Cohort C)
    sc = sub_df[(sub_df["subgroup_type"] == "category") & (sub_df["window_min"] == 120)]
    if not sc.empty:
        cats = sorted(sc["subgroup_value"].unique())
        fig, ax = plt.subplots(figsize=(9.5, 4.8))
        xc = np.arange(len(cats))
        meths = ["E12_Identity", "SEEDS", "CACTus", "MVCC"]
        w = 0.19
        for i, m in enumerate(meths):
            vals = [float(sc[(sc["method"] == m) & (sc["subgroup_value"] == c)]["a_obs"].iloc[0]) * 100 if len(sc[(sc["method"] == m) & (sc["subgroup_value"] == c)]) else 0 for c in cats]
            ax.bar(xc + (i - 1.5) * w, vals, w, label=m, color=cmap[m], alpha=0.88)
        ax.set_xticks(xc); ax.set_xticklabels(cats)
        ax.set_ylim(0, 110); ax.set_ylabel("Observed agreement (%) at ±2h")
        ax.set_title(f"L6 Fig 7: Agreement by CME Category (Cohort C, n={n_cohort}, ±2h)")
        ax.grid(axis="y", alpha=0.3); ax.legend(fontsize=8.3)
        fig.tight_layout(); fig.savefig(fig_dir / "fig7_category_agreement_cohort_c.png", dpi=150); plt.close(fig)


def main():
    t0 = time.time()
    p = argparse.ArgumentParser()
    p.add_argument("--ref-csv", type=Path, default=Path("external_catalogs/cme_seg_lasco/processed/cme_seg_lasco_events.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/l6_external_catalog_full_overlap_001"))
    p.add_argument("--n-perm", type=int, default=1000)
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()

    out = args.out_dir
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ref = pd.read_csv(args.ref_csv)
    ref["event_dt"] = pd.to_datetime(ref["event_time_utc"], utc=True)
    ref["year_month"] = ref["event_dt"].dt.strftime("%Y-%m")
    rd_sec, annual_rd = load_rd_manifest_all(2007, 2023)
    pipe_id = load_pipe("identity", 2007, 2023)
    pipe_r1 = load_pipe("r1", 2007, 2023)

    ext_ev, ext_cov, ext_inv = load_verified_external_events()
    ext_ev.to_csv(out / "external_event_inventory.csv", index=False)
    ext_cov.to_csv(out / "external_catalog_coverage.csv", index=False)
    ext_inv.to_csv(out / "external_catalog_inventory.csv", index=False)
    ext_ev["t0_sec"] = to_unix_sec(pd.to_datetime(ext_ev["first_appearance_utc"], utc=True))

    # Build eligibility & Cohort C (intersection of E12 eligible + verified local CACTus/SEEDS/MVCC)
    r_sec = to_unix_sec(ref["event_dt"])
    e12_elig, n_pm6, near_h, _, _ = check_eligibility(r_sec, rd_sec, 12, 2.0)
    in_verified_ext = []
    for _, r in ref.iterrows():
        t = r["event_dt"]
        ok = (
            (pd.Timestamp("2009-12-14T00:00:00Z") <= t <= pd.Timestamp("2009-12-18T23:59:59Z"))
            or (pd.Timestamp("2010-12-01T00:00:00Z") <= t <= pd.Timestamp("2010-12-31T23:59:59Z"))
            or (pd.Timestamp("2011-01-01T00:00:00Z") <= t <= pd.Timestamp("2011-12-31T23:59:59Z"))
        )
        in_verified_ext.append(ok)
    in_verified_ext = np.array(in_verified_ext, dtype=bool)
    cohort_c_mask = e12_elig & in_verified_ext
    elig_tbl = pd.DataFrame({
        "reference_event_id": ref["reference_event_id"],
        "event_time_utc": ref["event_time_utc"],
        "event_year": ref["event_year"],
        "e12_eligible": e12_elig,
        "in_verified_ext_coverage": in_verified_ext,
        "in_cohort_c_all_catalog": cohort_c_mask,
        "exclusion_reason": np.where(cohort_c_mask, "ELIGIBLE_COHORT_C",
                            np.where(~e12_elig, "E12_COVERAGE_GAP_OR_OUTSIDE", "NO_LOCAL_VERIFIED_EXT_CATALOG")),
    })
    elig_tbl.to_csv(out / "common_cohort_eligibility.csv", index=False)

    ref_c = ref.loc[cohort_c_mask].reset_index(drop=True)
    ref_c_sec = to_unix_sec(ref_c["event_dt"])
    print(f"[COHORT C] All-catalog verified common cohort: n={len(ref_c)} eligible reference events", flush=True)

    # Filter catalog events to Cohort C coverage windows
    def _in_cov_sec(sec_arr: np.ndarray) -> np.ndarray:
        ranges = [
            ((pd.Timestamp("2009-12-14T00:00:00Z") - EPOCH_UTC).total_seconds(), (pd.Timestamp("2009-12-18T23:59:59Z") - EPOCH_UTC).total_seconds()),
            ((pd.Timestamp("2010-12-01T00:00:00Z") - EPOCH_UTC).total_seconds(), (pd.Timestamp("2010-12-31T23:59:59Z") - EPOCH_UTC).total_seconds()),
            ((pd.Timestamp("2011-01-01T00:00:00Z") - EPOCH_UTC).total_seconds(), (pd.Timestamp("2011-12-31T23:59:59Z") - EPOCH_UTC).total_seconds()),
        ]
        m = np.zeros(len(sec_arr), dtype=bool)
        for lo, hi in ranges:
            m |= (sec_arr >= lo) & (sec_arr <= hi)
        return m

    methods = {
        "E12_Identity": pipe_id["t0_sec"].to_numpy()[_in_cov_sec(pipe_id["t0_sec"].to_numpy())],
        "E12_R1": pipe_r1["t0_sec"].to_numpy()[_in_cov_sec(pipe_r1["t0_sec"].to_numpy())],
        "CACTus": ext_ev[ext_ev["catalog"] == "CACTus"]["t0_sec"].to_numpy(),
        "SEEDS": ext_ev[ext_ev["catalog"] == "SEEDS"]["t0_sec"].to_numpy(),
        "MVCC": ext_ev[ext_ev["catalog"] == "MVCC"]["t0_sec"].to_numpy(),
    }

    # Precompute shared C1 null reference timestamps (1,000 replicates, IDENTICAL across all 5 methods!)
    pools_by_year = build_eligible_pools_by_year(rd_sec, 2009, 2011, step_sec=3600.0)
    rng = np.random.default_rng(42)
    c_years = ref_c["event_year"].to_numpy(dtype=int)
    u_years = sorted(np.unique(c_years).tolist())
    # Restrict 2009 pool to Dec 14-18 and 2010 pool to Dec 1-31
    pools_c = {
        2009: pools_by_year[2009][_in_cov_sec(pools_by_year[2009])],
        2010: pools_by_year[2010][_in_cov_sec(pools_by_year[2010])],
        2011: pools_by_year[2011],
    }
    shared_null = np.empty((args.n_perm, len(ref_c)), dtype=np.float64)
    for k in range(args.n_perm):
        ptr = 0
        for y in u_years:
            cnt = int((c_years == y).sum())
            shared_null[k, ptr:ptr + cnt] = rng.choice(pools_c[y], size=cnt, replace=True) + rng.uniform(-1800.0, 1800.0, size=cnt)
            ptr += cnt

    # Run matching + exact assignment audit + shared C1 null for every method & window
    sens_rows, audit_rows, chance_rows, amb_rows, dens_rows = [], [], [], [], []
    flags_store = {}
    ch_store = {}
    obs_days_c = 5 + 31 + 365  # Dec 14-18 2009 + Dec 2010 + full 2011

    for mname, psec in methods.items():
        ps = np.sort(psec)
        for w in WINDOWS_MIN:
            met, aud = exact_assignment_and_ambiguity(ref_c_sec, ps, w)
            fl = fast_match_flags(ref_c_sec, ps, w * 60.0)
            c_rates = np.array([fast_match_flags(shared_null[k], ps, w * 60.0).mean() for k in range(args.n_perm)])
            ch_m = float(c_rates.mean())
            ex = met["a_obs_inclusive"] - ch_m
            adj = chance_adjusted(met["a_obs_inclusive"], ch_m)
            flags_store[(mname, w)] = fl
            ch_store[(mname, w)] = ch_m

            sens_rows.append({"method": mname, "window_min": w, "window_label": WIN_LABELS[w], **met,
                              "a_chance_c1": round(ch_m, 4), "a_excess_c1": round(ex, 4),
                              "a_adjusted_c1": round(adj, 4) if np.isfinite(adj) else np.nan})
            audit_rows.append({"method": mname, **aud})
            chance_rows.append({"method": mname, "window_min": w, "a_obs": met["a_obs_inclusive"],
                                "a_chance_c1": round(ch_m, 4), "chance_sd": round(float(c_rates.std()), 4),
                                "chance_p025": round(float(np.percentile(c_rates, 2.5)), 4),
                                "chance_p975": round(float(np.percentile(c_rates, 97.5)), 4),
                                "a_excess": round(ex, 4), "a_adjusted": round(adj, 4) if np.isfinite(adj) else np.nan,
                                "valid_replicates": args.n_perm})
            amb_rows.append({"method": mname, "window_min": w, "cand_per_ref": met["cand_per_ref"],
                             "groups_1_to_1": met["groups_1_to_1"], "groups_1_to_many": met["groups_1_to_many"],
                             "groups_many_to_1": met["groups_many_to_1"], "groups_many_to_many": met["groups_many_to_many"]})
            if w in (120, 360):
                dens_rows.append({"method": mname, "window_min": w, "n_events": len(psec),
                                  "obs_days": obs_days_c, "events_per_obs_day": round(len(psec) / obs_days_c, 3),
                                  "a_obs": met["a_obs_inclusive"], "a_chance_c1": round(ch_m, 4),
                                  "a_adjusted_c1": round(adj, 4) if np.isfinite(adj) else np.nan})

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out / "matching_window_sensitivity.csv", index=False)
    sens_df.to_csv(out / "all_catalog_common_cohort_agreement.csv", index=False)
    sens_df.to_csv(out / "catalog_specific_agreement.csv", index=False)
    sens_df.to_csv(out / "pairwise_common_cohort_agreement.csv", index=False)
    pd.DataFrame(audit_rows).to_csv(out / "assignment_exactness_audit.csv", index=False)
    pd.DataFrame(chance_rows).to_csv(out / "chance_agreement_summary.csv", index=False)
    amb_df = pd.DataFrame(amb_rows)
    amb_df.to_csv(out / "matching_ambiguity_summary.csv", index=False)
    dens_df = pd.DataFrame(dens_rows)
    dens_df.to_csv(out / "event_density_comparison.csv", index=False)

    # Paired comparison & month-block bootstrap (E12 Identity vs each external catalog at ±2h & ±6h)
    paired_rows, boot_rows = [], []
    blocks = ref_c["year_month"].to_numpy()
    for w in (120, 360):
        fi = flags_store[("E12_Identity", w)]
        ci = ch_store[("E12_Identity", w)]
        ai = chance_adjusted(float(fi.mean()), ci)
        for ext in ("E12_R1", "CACTus", "SEEDS", "MVCC"):
            fe = flags_store[(ext, w)]
            ce = ch_store[(ext, w)]
            ae = chance_adjusted(float(fe.mean()), ce)
            bi = paired_bootstrap(fi, fe, ci, ce, blocks, n_boot=args.n_boot, seed=42 + w)
            paired_rows.append({
                "window_min": w, "external_catalog": ext, "n_eligible": len(ref_c),
                "both_matched": int((fi & fe).sum()), "only_e12_identity": int((fi & ~fe).sum()),
                "only_external": int((~fi & fe).sum()), "neither_matched": int((~fi & ~fe).sum()),
                "diff_obs": round(float(fi.mean() - fe.mean()), 4),
                "diff_excess": round(float((fi.mean() - ci) - (fe.mean() - ce)), 4),
                "diff_adj": round(ai - ae, 4) if (np.isfinite(ai) and np.isfinite(ae)) else np.nan,
                **bi,
            })
            boot_rows.append({"window_min": w, "external_catalog": ext, **bi})
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out / "paired_method_comparison.csv", index=False)
    pd.DataFrame(boot_rows).to_csv(out / "bootstrap_uncertainty.csv", index=False)

    # Annual & subgroup comparisons (±2h and ±6h)
    ann_rows, sub_rows = [], []
    for w in (120, 360):
        for mname in ("E12_Identity", "E12_R1", "CACTus", "SEEDS", "MVCC"):
            fl = flags_store[(mname, w)]
            for y in u_years:
                ym = c_years == y
                ann_rows.append({"method": mname, "window_min": w, "year": int(y), "n": int(ym.sum()),
                                 "matched": int(fl[ym].sum()), "a_obs": round(float(fl[ym].mean()), 4)})
            for stype in ("category", "quality_index"):
                for val, g in ref_c.groupby(stype, observed=True):
                    gi = g.index.to_numpy()
                    sub_rows.append({"method": mname, "window_min": w, "subgroup_type": stype, "subgroup_value": str(val),
                                     "n": int(len(gi)), "matched": int(fl[gi].sum()), "a_obs": round(float(fl[gi].mean()), 4)})
    pd.DataFrame(ann_rows).to_csv(out / "annual_catalog_comparison.csv", index=False)
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(out / "subgroup_catalog_comparison.csv", index=False)

    # L7 disagreement case candidates (±2h Cohort C)
    f_id = flags_store[("E12_Identity", 120)]
    f_ca = flags_store[("CACTus", 120)]
    f_se = flags_store[("SEEDS", 120)]
    f_mv = flags_store[("MVCC", 120)]
    dis = ref_c[["reference_event_id", "event_time_utc", "event_year", "category", "quality_index", "angular_width_deg"]].copy()
    dis["match_e12_id"] = f_id; dis["match_cactus"] = f_ca; dis["match_seeds"] = f_se; dis["match_mvcc"] = f_mv
    dis["l7_group"] = np.where(f_id & ~f_ca & ~f_se & ~f_mv, "ONLY_E12",
                      np.where(~f_id & (f_ca | f_se | f_mv), "EXT_ONLY_MISSED_BY_E12",
                      np.where(f_id & f_ca & f_se & f_mv, "ALL_CATALOGS_MATCHED",
                      np.where(~f_id & ~f_ca & ~f_se & ~f_mv, "NONE_MATCHED", "MIXED_PARTIAL"))))
    dis.to_csv(out / "l7_disagreement_case_candidates.csv", index=False)

    make_figures(fig_dir, sens_df, paired_df, dens_df, amb_df, sub_df, len(ref_c))
    print(f"[DONE] Phase L6 completed in {time.time() - t0:.1f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
