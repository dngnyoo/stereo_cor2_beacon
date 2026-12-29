"""Phase L4: Full-Archive (2007-2023) CME-Seg-LASCO Event-Level Validation.

Evaluates the complete E12 annual STEREO-A COR2 archive (Identity = production
global_zscore baseline; R1 = separate recovery ablation, NOT Median/MAD) against
the human-refined CME-Seg-LASCO event subset across 2007-2023.

Includes:
- Coverage-aware eligibility filtering using actual 2007-2023 RD manifests
- Onset & interval bipartite matching + conservative 1-to-1 Hungarian assignment
- Year-stratified circular-shift chance agreement controls (preserving clustering)
- Wilson 95% confidence intervals & excess agreement over chance
- Identity vs R1 paired comparison on identical eligible denominators
- Full-year 2011 external catalog comparison (CACTus, SEEDS, MVCC) on common denom
- Annual & subgroup breakdowns + unmatched reference event audit
- 6 publication-quality figures
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment


ARCHIVE = Path("/home/aababc/stereo_cor2_archive/server_backup/stereo_cor2_e12/runs")
CAT_RUNS = Path.home() / "stereo_cor2_catalog/runs"
WINDOWS_MIN = [30, 60, 120, 180, 360, 720, 1440]
WIN_LABELS = {30: "±30m", 60: "±1h", 120: "±2h", 180: "±3h", 360: "±6h", 720: "±12h", 1440: "±24h"}


def wilson_ci(k: int, n: int, z: float = 1.95996) -> tuple[float, float]:
    if n <= 0:
        return (np.nan, np.nan)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def solar_period(year: int) -> str:
    if year <= 2009:
        return "2007-2009 (SC23/24 Min)"
    if year <= 2014:
        return "2010-2014 (SC24 Rise/Max)"
    if year <= 2019:
        return "2015-2019 (SC24 Decl/Min)"
    return "2020-2023 (SC25 Rise)"


EPOCH_UTC = pd.Timestamp("1970-01-01T00:00:00Z")


def _to_unix_sec(series: pd.Series) -> np.ndarray:
    """Convert a UTC datetime Series to float64 Unix seconds (pandas 1/2/3 safe)."""
    return (series - EPOCH_UTC).dt.total_seconds().to_numpy(dtype=np.float64)


def load_annual_catalogs(mode: str, start_year: int = 2007, end_year: int = 2023) -> pd.DataFrame:
    dfs = []
    for y in range(start_year, end_year + 1):
        p = ARCHIVE / f"e12_{y}_{mode}_002/stage_runs/08_catalog/08_catalog/data/tables/evaluation_event_catalog.csv"
        if not p.is_file():
            continue
        d = pd.read_csv(p)
        if d.empty:
            continue
        d["year"] = y
        d["mode"] = mode
        d["t0"] = pd.to_datetime(d["first_observed_time"], utc=True, errors="coerce")
        d["t1"] = pd.to_datetime(d["last_observed_time"], utc=True, errors="coerce")
        d = d.dropna(subset=["t0"]).copy()
        d["t1"] = d["t1"].fillna(d["t0"])
        d["global_event_id"] = f"{mode}:{y}:" + d["event_id"].astype(str)
        dfs.append(d)
    if not dfs:
        return pd.DataFrame()
    out = pd.concat(dfs, ignore_index=True)
    # Deduplicate exact timestamp + CPA/family boundary duplicates if any
    out["t0_sec"] = np.round(_to_unix_sec(out["t0"])).astype(np.int64)
    out = out.sort_values("t0").drop_duplicates(subset=["family_id", "t0_sec"]).reset_index(drop=True)
    return out


def compute_rd_coverage_eligibility(ref_df: pd.DataFrame, start_year: int = 2007, end_year: int = 2023) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Check actual RD pair coverage inside ±6h around each reference event."""
    year_times = {}
    cov_rows = []
    for y in range(start_year, end_year + 1):
        mp = ARCHIVE / f"e12_{y}_identity_002/stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv"
        if not mp.is_file():
            continue
        m = pd.read_csv(mp, usecols=["end_time"])
        sec = np.sort(_to_unix_sec(pd.to_datetime(m["end_time"], utc=True, errors="coerce").dropna()))
        year_times[y] = sec
        cov_rows.append({
            "year": y,
            "n_rd_pairs": int(len(sec)),
            "start_utc": pd.to_datetime(float(sec[0]), unit="s", utc=True).isoformat() if len(sec) else "",
            "end_utc": pd.to_datetime(float(sec[-1]), unit="s", utc=True).isoformat() if len(sec) else "",
            "max_gap_hours": round(float(np.max(np.diff(sec))) / 3600.0, 2) if len(sec) > 1 else 0.0,
        })
    all_sec = np.sort(np.concatenate(list(year_times.values()))) if year_times else np.array([], dtype=np.float64)

    ref_sec = _to_unix_sec(ref_df["event_dt"])
    rows = []
    for idx, r in ref_df.iterrows():
        y = int(r["event_year"])
        ts = int(ref_sec[idx])
        if y < start_year or y > end_year:
            rows.append({
                "reference_event_id": r["reference_event_id"],
                "event_time_utc": r["event_time_utc"],
                "event_year": y,
                "n_pairs_pm6h": 0,
                "nearest_rd_abs_h": np.nan,
                "eligible": False,
                "eligibility_status": "EXCLUDED_OUTSIDE_2007_2023",
                "exclusion_reason": "BEFORE_STEREO_A_ARCHIVE_2007",
            })
            continue
        lo = np.searchsorted(all_sec, ts - 6 * 3600, side="left")
        hi = np.searchsorted(all_sec, ts + 6 * 3600, side="right")
        n_pm6 = int(hi - lo)
        pos = np.searchsorted(all_sec, ts)
        d_left = abs(ts - all_sec[pos - 1]) if pos > 0 else np.inf
        d_right = abs(all_sec[pos] - ts) if pos < len(all_sec) else np.inf
        nearest_h = min(d_left, d_right) / 3600.0
        elig = (n_pm6 >= 12) and (nearest_h <= 2.0)
        rows.append({
            "reference_event_id": r["reference_event_id"],
            "event_time_utc": r["event_time_utc"],
            "event_year": y,
            "n_pairs_pm6h": n_pm6,
            "nearest_rd_abs_h": round(float(nearest_h), 2),
            "eligible": bool(elig),
            "eligibility_status": "ELIGIBLE_ADEQUATE" if elig else "EXCLUDED_MAJOR_GAP",
            "exclusion_reason": "NONE" if elig else f"INSUFFICIENT_RD_PM6H(n={n_pm6},nearest={nearest_h:.1f}h)",
        })
    return pd.DataFrame(rows), pd.DataFrame(cov_rows)


def fast_inclusive_match_flags(ref_sec: np.ndarray, pipe_sec: np.ndarray, window_sec: float) -> np.ndarray:
    """Return boolean array indicating whether each reference timestamp has >=1 pipe event within ±window_sec."""
    if len(pipe_sec) == 0:
        return np.zeros(len(ref_sec), dtype=bool)
    p = np.sort(pipe_sec)
    pos = np.searchsorted(p, ref_sec)
    ok = np.zeros(len(ref_sec), dtype=bool)
    left = pos > 0
    ok[left] |= (ref_sec[left] - p[pos[left] - 1]) <= window_sec
    right = pos < len(p)
    ok[right] |= (p[pos[right]] - ref_sec[right]) <= window_sec
    return ok


def year_stratified_circular_shift_chance(
    ref_df: pd.DataFrame,
    pipe_df: pd.DataFrame,
    window_min: float,
    n_perm: int = 100,
    seed: int = 42,
) -> dict:
    """Estimate chance agreement by circularly shifting pipeline event times within each year.

    Preserves exact annual event count and intra-year CME clustering.
    """
    rng = np.random.default_rng(seed)
    w_sec = window_min * 60.0
    years = sorted(ref_df["event_year"].unique())
    ref_by_y = {int(y): _to_unix_sec(ref_df.loc[ref_df["event_year"] == y, "event_dt"]) for y in years}
    pipe_by_y = {}
    span_by_y = {}
    for y in years:
        y = int(y)
        ys = (pd.Timestamp(f"{y}-01-01T00:00:00Z") - EPOCH_UTC).total_seconds()
        ye = (pd.Timestamp(f"{y+1}-01-01T00:00:00Z") - EPOCH_UTC).total_seconds()
        span_by_y[y] = (ys, ye - ys)
        sub = pipe_df[(pipe_df["t0"] >= pd.Timestamp(f"{y}-01-01T00:00:00Z")) & (pipe_df["t0"] < pd.Timestamp(f"{y+1}-01-01T00:00:00Z"))]
        pipe_by_y[y] = _to_unix_sec(sub["t0"])

    n_total = len(ref_df)
    rates = np.zeros(n_perm, dtype=float)
    min_shift = 86400  # at least ±24h away from true alignment
    for k in range(n_perm):
        hits = 0
        for y in years:
            y = int(y)
            ys, dur = span_by_y[y]
            ps = pipe_by_y[y]
            rs = ref_by_y[y]
            if len(ps) == 0 or len(rs) == 0:
                continue
            shift = int(rng.integers(min_shift, max(min_shift + 1, dur - min_shift)))
            ps_shifted = ys + ((ps - ys + shift) % dur)
            hits += int(fast_inclusive_match_flags(rs, ps_shifted, w_sec).sum())
        rates[k] = hits / n_total if n_total else np.nan

    return {
        "chance_mean": round(float(np.mean(rates)), 4),
        "chance_sd": round(float(np.std(rates)), 4),
        "chance_p05": round(float(np.percentile(rates, 5)), 4),
        "chance_p95": round(float(np.percentile(rates, 95)), 4),
    }


def bipartite_match_fast(
    ref_df: pd.DataFrame,
    pipe_df: pd.DataFrame,
    window_min: float,
    use_interval: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Fast sorted-window bipartite graph + connected-component conservative 1-to-1 Hungarian matching."""
    ref_ids = list(ref_df["reference_event_id"])
    pipe_ids = list(pipe_df["global_event_id"])
    rt0 = _to_unix_sec(ref_df["event_dt"])
    rt1 = _to_unix_sec(ref_df["last_obs_dt"].fillna(ref_df["event_dt"]))
    pt0 = _to_unix_sec(pipe_df["t0"])
    pt1 = _to_unix_sec(pipe_df["t1"].fillna(pipe_df["t0"]))

    order_p = np.argsort(pt0)
    pt0_s = pt0[order_p]
    pt1_s = pt1[order_p]
    w_sec = window_min * 60.0

    # Max pipe duration for safe interval search bound
    max_pdur = float(np.max(pt1_s - pt0_s)) if len(pt0_s) else 0.0

    edges = []
    adj_r = defaultdict(list)
    adj_p = defaultdict(list)

    for i in range(len(ref_ids)):
        lo_t = (rt0[i] - w_sec - max_pdur) if use_interval else (rt0[i] - w_sec)
        hi_t = (rt1[i] + w_sec) if use_interval else (rt0[i] + w_sec)
        lo = np.searchsorted(pt0_s, lo_t, side="left")
        hi = np.searchsorted(pt0_s, hi_t, side="right")
        for k in range(lo, hi):
            j = int(order_p[k])
            if use_interval:
                if not (pt0[j] <= rt1[i] + w_sec and pt1[j] >= rt0[i] - w_sec):
                    continue
            dt_min = (pt0[j] - rt0[i]) / 60.0
            edges.append((i, j, dt_min))
            adj_r[i].append((j, dt_min))
            adj_p[j].append((i, dt_min))

    # Connected components for ambiguity + per-component Hungarian assignment (super fast!)
    vis_r, vis_p = set(), set()
    comp_counts = {"1_to_1": 0, "1_to_many": 0, "many_to_1": 0, "many_to_many": 0}
    ref_group_type = {}
    assign_rows = []

    for i in range(len(ref_ids)):
        if i in vis_r or i not in adj_r:
            continue
        q_r, q_p = [i], []
        vis_r.add(i)
        cr, cp = [], []
        while q_r or q_p:
            while q_r:
                u = q_r.pop()
                cr.append(u)
                for v, _ in adj_r[u]:
                    if v not in vis_p:
                        vis_p.add(v)
                        q_p.append(v)
            while q_p:
                v = q_p.pop()
                cp.append(v)
                for u, _ in adj_p[v]:
                    if u not in vis_r:
                        vis_r.add(u)
                        q_r.append(u)
        if len(cr) == 1 and len(cp) == 1:
            gt = "1_to_1"
        elif len(cr) == 1 and len(cp) > 1:
            gt = "1_to_many"
        elif len(cr) > 1 and len(cp) == 1:
            gt = "many_to_1"
        else:
            gt = "many_to_many"
        comp_counts[gt] += 1
        for u in cr:
            ref_group_type[u] = gt

        if len(cr) == 1:
            u = cr[0]
            best_v, best_dt = min(adj_r[u], key=lambda x: abs(x[1]))
            assign_rows.append((u, best_v, best_dt, gt))
        elif len(cp) == 1:
            v = cp[0]
            best_u, best_dt = min(adj_p[v], key=lambda x: abs(x[1]))
            assign_rows.append((best_u, v, best_dt, gt))
        elif len(cr) * len(cp) <= 10_000:
            r_map = {u: ri for ri, u in enumerate(cr)}
            p_map = {v: pj for pj, v in enumerate(cp)}
            cost = np.full((len(cr), len(cp)), 1e9, dtype=float)
            dt_mat = np.full((len(cr), len(cp)), np.nan, dtype=float)
            for u in cr:
                for v, dt_min in adj_r[u]:
                    cost[r_map[u], p_map[v]] = -1e6 + abs(dt_min)
                    dt_mat[r_map[u], p_map[v]] = dt_min
            row_ind, col_ind = linear_sum_assignment(cost)
            for ri, pj in zip(row_ind, col_ind):
                if cost[ri, pj] < 0:
                    assign_rows.append((cr[ri], cp[pj], float(dt_mat[ri, pj]), gt))
        else:
            # Very large chained component (e.g., ±24h interval): fast min-|dt| greedy 1-to-1
            comp_edges = [(u, v, dt_min) for u in cr for v, dt_min in adj_r[u]]
            comp_edges.sort(key=lambda x: abs(x[2]))
            used_u, used_v = set(), set()
            for u, v, dt_min in comp_edges:
                if u not in used_u and v not in used_v:
                    used_u.add(u)
                    used_v.add(v)
                    assign_rows.append((u, v, float(dt_min), gt))

    assign_df = pd.DataFrame([
        {
            "reference_event_id": ref_ids[u],
            "global_event_id": pipe_ids[v],
            "delta_t_min": round(float(dt_m), 2),
            "delta_t_hours": round(float(dt_m) / 60.0, 3),
            "abs_delta_t_min": round(abs(float(dt_m)), 2),
            "group_type": gt,
        }
        for u, v, dt_m, gt in assign_rows
    ])

    n_ref = len(ref_ids)
    n_pipe = len(pipe_ids)
    n_inc = len(adj_r)
    n_cons = len(assign_df)
    dts = assign_df["delta_t_min"].to_numpy() if n_cons else np.array([], dtype=float)
    lo_ci, hi_ci = wilson_ci(n_inc, n_ref)

    stats = {
        "eligible_ref_events": n_ref,
        "pipeline_events": n_pipe,
        "matched_ref_inclusive": n_inc,
        "unmatched_ref": n_ref - n_inc,
        "ref_agreement_inclusive": round(n_inc / n_ref, 4) if n_ref else np.nan,
        "ci95_lo": round(lo_ci, 4),
        "ci95_hi": round(hi_ci, 4),
        "matched_ref_conservative_1to1": n_cons,
        "ref_agreement_conservative_1to1": round(n_cons / n_ref, 4) if n_ref else np.nan,
        "matched_pipe_inclusive": len(adj_p),
        "unmatched_pipe": n_pipe - len(adj_p),
        "candidate_edges": len(edges),
        "groups_1_to_1": comp_counts["1_to_1"],
        "groups_1_to_many": comp_counts["1_to_many"],
        "groups_many_to_1": comp_counts["many_to_1"],
        "groups_many_to_many": comp_counts["many_to_many"],
        "ambiguous_groups": comp_counts["1_to_many"] + comp_counts["many_to_1"] + comp_counts["many_to_many"],
        "median_signed_dt_min": round(float(np.median(dts)), 2) if n_cons else np.nan,
        "median_abs_dt_min": round(float(np.median(np.abs(dts))), 2) if n_cons else np.nan,
        "iqr_dt_min": round(float(np.percentile(dts, 75) - np.percentile(dts, 25)), 2) if n_cons else np.nan,
        "p10_dt_min": round(float(np.percentile(dts, 10)), 2) if n_cons else np.nan,
        "p90_dt_min": round(float(np.percentile(dts, 90)), 2) if n_cons else np.nan,
    }
    matched_ref_set = {ref_ids[u] for u in adj_r.keys()}
    return assign_df, pd.DataFrame({"reference_event_id": list(matched_ref_set)}), stats


def load_ext_2011(csv_path: Path, name: str) -> pd.DataFrame:
    d = pd.read_csv(csv_path)
    d["t0"] = pd.to_datetime(d["start"], utc=True, errors="coerce")
    d["t1"] = pd.to_datetime(d["end"], utc=True, errors="coerce").fillna(d["t0"])
    d["global_event_id"] = f"{name}:" + d["id"].astype(str)
    return d.dropna(subset=["t0"]).reset_index(drop=True)


def make_figures(fig_dir: Path, sens_id: pd.DataFrame, sens_r1: pd.DataFrame, sub_df: pd.DataFrame, assign_id_6h: pd.DataFrame, ext_df: pd.DataFrame):
    plt.rcParams["font.size"] = 9.5
    x = np.arange(len(WINDOWS_MIN))
    xl = [WIN_LABELS[w] for w in WINDOWS_MIN]

    # Fig 1: Observed vs Chance agreement
    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    obs = sens_id["ref_agreement_inclusive"].to_numpy() * 100
    lo = sens_id["ci95_lo"].to_numpy() * 100
    hi = sens_id["ci95_hi"].to_numpy() * 100
    ch = sens_id["chance_mean"].to_numpy() * 100
    c05 = sens_id["chance_p05"].to_numpy() * 100
    c95 = sens_id["chance_p95"].to_numpy() * 100
    cons = sens_id["ref_agreement_conservative_1to1"].to_numpy() * 100

    ax.fill_between(x, lo, hi, color="#2563eb", alpha=0.16, label="Observed 95% Wilson CI")
    ax.plot(x, obs, "o-", color="#2563eb", lw=2.3, label="Observed Inclusive (Identity, N0)")
    ax.plot(x, cons, "s--", color="#1e40af", lw=1.7, label="Observed Conservative 1-to-1")
    ax.fill_between(x, c05, c95, color="#dc2626", alpha=0.16, label="Chance 5–95% (year-stratified shift)")
    ax.plot(x, ch, "^:", color="#dc2626", lw=2.0, label="Chance Mean (n_perm=100)")
    n_el = int(sens_id["eligible_ref_events"].iloc[0])
    ax.set_xticks(x)
    ax.set_xticklabels(xl)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Reference-event temporal agreement (%)")
    ax.set_xlabel("Symmetric window (|Δt| = |t_STEREO − t_LASCO|)")
    ax.set_title(f"Phase L4: Observed vs Chance Agreement Across 2007–2023 (n={n_el} eligible events)\n(Year-stratified circular shift preserves CME clustering; NOT ground-truth accuracy)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.2, loc="upper left")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_l4_observed_vs_chance.png", dpi=150)
    plt.close(fig)

    # Fig 2: Annual agreement (2007-2023, ±6h)
    ys = sub_df[(sub_df["subgroup_type"] == "year") & (sub_df["window_min"] == 360)].copy()
    ys["y_int"] = ys["subgroup_value"].astype(int)
    ys = ys.sort_values("y_int")
    fig, ax = plt.subplots(figsize=(11.2, 4.8))
    bars = ax.bar(ys["y_int"].astype(str), ys["agreement_rate"] * 100, color="#3b82f6", alpha=0.88, label="Observed (±6h)")
    for b, (_, r) in zip(bars, ys.iterrows()):
        ax.text(b.get_x() + b.get_width()/2, b.get_height() + 1.8, f"{int(r['matched'])}\n/{int(r['n'])}", ha="center", va="bottom", fontsize=7.2)
    ax.set_ylim(0, 118)
    ax.set_ylabel("Reference agreement rate (%) at ±6h")
    ax.set_xlabel("Year (2007–2023; 2015 conjunction gap excluded from eligible denominator)")
    ax.set_title("Phase L4: Annual Temporal Agreement — E12 Identity (N0, ±6h Onset)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_l4_annual_agreement_2007_2023.png", dpi=150)
    plt.close(fig)

    # Fig 3: Signed offset distribution (±6h conservative 1-to-1)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    vals = assign_id_6h["delta_t_hours"].dropna().to_numpy()
    if len(vals):
        ax.hist(vals, bins=36, color="#0d9488", edgecolor="white", alpha=0.85)
        med = float(np.median(vals))
        ax.axvline(med, color="#b91c1c", ls="--", lw=2, label=f"Median = {med:+.2f} h (n={len(vals)})")
        ax.axvline(0.0, color="#0f172a", ls=":", lw=1.2)
        ax.legend(fontsize=9)
    ax.set_xlabel("Signed temporal offset Δt = t_STEREO − t_LASCO (hours)")
    ax.set_ylabel("Matched event pairs (count)")
    ax.set_title("Phase L4: Signed Temporal Offset Distribution (Conservative 1-to-1, ±6h, 2007–2023)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_l4_offset_distribution.png", dpi=150)
    plt.close(fig)

    # Fig 4: 2x2 Subgroups (±6h)
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 8.2))
    panels = [
        (axes[0, 0], "category", "By CME Category (±6h)", "#6366f1"),
        (axes[0, 1], "quality_index", "By Quality Index (±6h)", "#10b981"),
        (axes[1, 0], "width_bin", "By LASCO Angular Width (deg, ±6h)", "#0ea5e9"),
        (axes[1, 1], "solar_period", "By Solar Activity Period (±6h)", "#f59e0b"),
    ]
    for ax, stype, title, col in panels:
        s = sub_df[(sub_df["subgroup_type"] == stype) & (sub_df["window_min"] == 360)]
        if s.empty:
            continue
        bars = ax.bar(s["subgroup_value"], s["agreement_rate"] * 100, color=col, alpha=0.88)
        for b, (_, r) in zip(bars, s.iterrows()):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2, f"{int(r['matched'])}/{int(r['n'])}", ha="center", fontsize=8.0)
        ax.set_ylim(0, 114)
        ax.set_ylabel("Agreement (%)")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=16)
        ax.grid(axis="y", alpha=0.3)
    fig.suptitle("Phase L4: Subgroup Temporal Agreement — E12 Identity (2007–2023, ±6h)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_l4_subgroups_pm6h.png", dpi=150)
    plt.close(fig)

    # Fig 5: Identity vs R1 recovery ablation
    fig, ax = plt.subplots(figsize=(8.6, 4.7))
    ax.plot(x, sens_id["ref_agreement_inclusive"] * 100, "o-", color="#2563eb", lw=2.2, label="Identity (recovery=identity)")
    ax.plot(x, sens_r1["ref_agreement_inclusive"] * 100, "x--", color="#d97706", lw=2.0, markersize=8, label="R1 (recovery ablation, NOT Median/MAD)")
    ax.set_xticks(x)
    ax.set_xticklabels(xl)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Reference-event temporal agreement (%)")
    ax.set_xlabel("Symmetric temporal window")
    ax.set_title(f"Phase L4: Identity vs R1 Recovery Ablation (Identical Denominator, n={n_el})")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_l4_identity_vs_r1.png", dpi=150)
    plt.close(fig)

    # Fig 6: 2011 common denominator external catalog comparison
    if not ext_df.empty:
        fig, ax = plt.subplots(figsize=(9.0, 5.0))
        styles = [
            ("E12_Identity_2011", "#2563eb", "o", "-"),
            ("E12_R1_2011", "#d97706", "x", "--"),
            ("SEEDS_2011", "#ca8a04", "^", "-"),
            ("CACTus_2011", "#0891b2", "s", "-"),
            ("MVCC_2011", "#be185d", "D", "-"),
        ]
        for cname, col, mk, ls in styles:
            es = ext_df[ext_df["method"] == cname].sort_values("window_min")
            if not es.empty:
                n_e = int(es["eligible_ref_events"].iloc[0])
                ax.plot(range(len(es)), es["ref_agreement_inclusive"] * 100, color=col, marker=mk, ls=ls, lw=2.0, label=f"{cname} (n={n_e})")
        ax.set_xticks(range(len(WINDOWS_MIN)))
        ax.set_xticklabels(xl)
        ax.set_ylim(0, 105)
        ax.set_ylabel("Reference-event temporal agreement (%)")
        ax.set_xlabel("Symmetric temporal window")
        ax.set_title("Phase L4: 2011 Full-Year Common-Denominator Comparison vs CME-Seg-LASCO")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig6_l4_external_catalogs_2011.png", dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref-csv", type=Path, default=Path("external_catalogs/cme_seg_lasco/processed/cme_seg_lasco_events.csv"))
    p.add_argument("--xref-csv", type=Path, default=Path("results/l3_human_refined_event_validation_001/cdaw_cross_reference.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/l4_full_archive_validation_001"))
    p.add_argument("--n-perm", type=int, default=100)
    args = p.parse_args()

    out = args.out_dir
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ref = pd.read_csv(args.ref_csv)
    ref["event_dt"] = pd.to_datetime(ref["event_time_utc"], utc=True)
    ref["last_obs_dt"] = pd.to_datetime(ref["last_annotated_time_utc"], utc=True)
    ref["solar_period"] = ref["event_year"].astype(int).map(solar_period)
    if args.xref_csv.is_file():
        xr = pd.read_csv(args.xref_csv)
        ref = ref.merge(xr[["reference_event_id", "cdaw_event_id", "cdaw_linear_speed_kms", "cdaw_match_status"]], on="reference_event_id", how="left")

    elig_df, cov_df = compute_rd_coverage_eligibility(ref, 2007, 2023)
    elig_df.to_csv(out / "reference_event_eligibility.csv", index=False)
    cov_df.to_csv(out / "annual_rd_coverage_2007_2023.csv", index=False)

    elig_ids = set(elig_df.loc[elig_df["eligible"], "reference_event_id"])
    ref_el = ref[ref["reference_event_id"].isin(elig_ids)].reset_index(drop=True)
    print(f"[ELIG] Total CME-Seg-LASCO={len(ref)} | Eligible (2007-2023, adequate RD)={len(ref_el)}")
    print("       Eligibility breakdown:", elig_df["eligibility_status"].value_counts().to_dict())

    pipe_id = load_annual_catalogs("identity", 2007, 2023)
    pipe_r1 = load_annual_catalogs("r1", 2007, 2023)
    print(f"[PIPE] Deduplicated 2007-2023 eval events: Identity={len(pipe_id)} | R1={len(pipe_r1)}")

    sens_rows = []
    assign_id_6h = pd.DataFrame()
    matched_id_6h = set()
    matched_id_by_win = {}
    matched_r1_by_win = {}

    for mode, pdf in (("identity", pipe_id), ("r1", pipe_r1)):
        for use_int in (False, True):
            mtype = "interval" if use_int else "onset"
            for wm in WINDOWS_MIN:
                adf, mdf, st = bipartite_match_fast(ref_el, pdf, wm, use_interval=use_int)
                row = {"mode": mode, "match_type": mtype, "window_min": wm, "window_label": WIN_LABELS[wm], **st}
                if mtype == "onset":
                    ch = year_stratified_circular_shift_chance(ref_el, pdf, wm, n_perm=args.n_perm, seed=42)
                    row.update(ch)
                    row["excess_agreement"] = round(row["ref_agreement_inclusive"] - ch["chance_mean"], 4)
                    mset = set(mdf["reference_event_id"]) if not mdf.empty else set()
                    if mode == "identity":
                        matched_id_by_win[wm] = mset
                        if wm == 360:
                            assign_id_6h = adf.copy()
                            matched_id_6h = mset
                            adf.to_csv(out / "conservative_assignment_identity_6h.csv", index=False)
                    else:
                        matched_r1_by_win[wm] = mset
                sens_rows.append(row)
                print(f"[STEP] {mode} {mtype} {wm}m: inc={st['matched_ref_inclusive']}/{st['eligible_ref_events']} ({st['ref_agreement_inclusive']:.3f}) edges={st['candidate_edges']}", flush=True)

    sens_df = pd.DataFrame(sens_rows)
    sens_df.to_csv(out / "matching_sensitivity_with_chance.csv", index=False)

    # Identity vs R1 paired comparison
    paired_rows = []
    all_ids = set(ref_el["reference_event_id"])
    for wm in WINDOWS_MIN:
        mi = matched_id_by_win[wm]
        mr = matched_r1_by_win[wm]
        paired_rows.append({
            "window_min": wm, "window_label": WIN_LABELS[wm],
            "eligible_ref_events": len(all_ids),
            "both_matched": len(mi & mr),
            "only_identity": len(mi - mr),
            "only_r1": len(mr - mi),
            "neither_matched": len(all_ids - (mi | mr)),
        })
    pd.DataFrame(paired_rows).to_csv(out / "identity_vs_r1_paired.csv", index=False)

    # Subgroups (Identity, onset ±3h and ±6h)
    sub_df_in = ref_el.copy()
    sub_df_in["width_bin"] = pd.cut(sub_df_in["angular_width_deg"], bins=[0, 30, 60, 120, 240, 400], labels=["<=30", "31-60", "61-120", "121-240", ">240"])
    sub_df_in["year"] = sub_df_in["event_year"].astype(int).astype(str)
    sub_rows = []
    for wm in (180, 360):
        mset = matched_id_by_win[wm]
        for col, stype in [
            ("category", "category"),
            ("quality_index", "quality_index"),
            ("width_bin", "width_bin"),
            ("year", "year"),
            ("solar_period", "solar_period"),
            ("is_halo", "is_halo"),
        ]:
            for val, g in sub_df_in.groupby(col, observed=True):
                n = len(g)
                m = int(g["reference_event_id"].isin(mset).sum())
                lo, hi = wilson_ci(m, n)
                sub_rows.append({
                    "window_min": wm, "subgroup_type": stype, "subgroup_value": str(val),
                    "n": n, "matched": m, "agreement_rate": round(m / n, 4) if n else np.nan,
                    "ci95_lo": round(lo, 4), "ci95_hi": round(hi, 4),
                })
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(out / "subgroup_summary.csv", index=False)

    # Unmatched reference events at ±6h (Identity)
    unm = ref_el[~ref_el["reference_event_id"].isin(matched_id_6h)].copy()
    unm = unm[["reference_event_id", "event_time_utc", "event_year", "category", "quality_index", "angular_width_deg", "annotated_frame_count", "annotated_duration_minutes"]]
    unm.to_csv(out / "unmatched_reference_events_id_6h.csv", index=False)
    print(f"[UNM] Unmatched Identity ±6h reference events: {len(unm)}/{len(ref_el)}")

    # Full 2011 common-denominator external catalog comparison
    ref_11 = ref_el[ref_el["event_year"] == 2011].reset_index(drop=True)
    ext_rows = []
    p_id_11 = pipe_id[pipe_id["year"] == 2011].reset_index(drop=True)
    p_r1_11 = pipe_r1[pipe_r1["year"] == 2011].reset_index(drop=True)
    ext_sources = [
        ("E12_Identity_2011", p_id_11),
        ("E12_R1_2011", p_r1_11),
        ("CACTus_2011", load_ext_2011(CAT_RUNS / "inter_catalog_2011_002/cactus_normalized_events.csv", "CACTus_2011")),
        ("SEEDS_2011", load_ext_2011(CAT_RUNS / "inter_catalog_2011_002/seeds_normalized_events.csv", "SEEDS_2011")),
        ("MVCC_2011", load_ext_2011(CAT_RUNS / "inter_catalog_2011_002/mvcc_normalized_events.csv", "MVCC_2011")),
    ]
    for name, df_cat in ext_sources:
        for wm in WINDOWS_MIN:
            _, _, st = bipartite_match_fast(ref_11, df_cat, wm, use_interval=False)
            ch = year_stratified_circular_shift_chance(ref_11, df_cat, wm, n_perm=args.n_perm, seed=42)
            ext_rows.append({"method": name, "window_min": wm, "window_label": WIN_LABELS[wm], **st, **ch,
                             "excess_agreement": round(st["ref_agreement_inclusive"] - ch["chance_mean"], 4)})
    ext_df = pd.DataFrame(ext_rows)
    ext_df.to_csv(out / "external_catalog_comparison_2011.csv", index=False)

    # Figures
    sens_id_on = sens_df[(sens_df["mode"] == "identity") & (sens_df["match_type"] == "onset")].sort_values("window_min")
    sens_r1_on = sens_df[(sens_df["mode"] == "r1") & (sens_df["match_type"] == "onset")].sort_values("window_min")
    make_figures(fig_dir, sens_id_on, sens_r1_on, sub_df, assign_id_6h, ext_df)
    print(f"[FIG] Saved 6 publication-quality figures under {fig_dir}")


if __name__ == "__main__":
    main()
