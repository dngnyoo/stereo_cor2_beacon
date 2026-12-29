"""Phase L3: Event-level temporal validation using CME-Seg-LASCO human-refined subset.

Evaluates STEREO-A COR2 pipeline event-level catalogs (Global Z-score N0 and
paired Global Median/MAD N1 where available) plus external STEREO-A catalogs
(CACTus, SEEDS, MVCC) against the human-refined CME-Seg-LASCO event subset.

Key scientific safeguards:
- Temporal proximity is NOT proof of physical event identity.
- CME-Seg-LASCO is a CDAW-selected, incomplete reference subset (NOT exhaustive ground truth).
- Do NOT compute precision, recall, F1, or pixel-mask IoU against CME-Seg-LASCO.
- Do NOT optimize matching tolerance; evaluate the full symmetric window curve.
- Exclude reference events outside verified STEREO-A processing coverage from denominators.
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


HOME = Path.home()
DEMO_RUNS = HOME / "stereo_cor2_demo_light/runs"
DEMO_CATS = HOME / "stereo_cor2_demo_light/data/catalogs"
NORM_RES = HOME / "stereo_cor2_normalization/results"
RET_RES = HOME / "stereo_cor2_ret/experiments/ret_tracking/results"
CAT_RUNS = HOME / "stereo_cor2_catalog/runs"

WINDOWS_MIN = [30, 60, 120, 180, 360, 720, 1440]
WIN_LABELS = {30: "±30m", 60: "±1h", 120: "±2h", 180: "±3h", 360: "±6h", 720: "±12h", 1440: "±24h"}


def _parse_utc(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series, utc=True, errors="coerce")


def _load_manifest_coverage(manifest_path: Path, run_id: str, period_group: str) -> dict | None:
    if not manifest_path.is_file():
        return None
    df = pd.read_csv(manifest_path)
    tcol = "end_time" if "end_time" in df.columns else ("end_time_utc" if "end_time_utc" in df.columns else None)
    if tcol is None or df.empty:
        return None
    dt = _parse_utc(df[tcol]).dropna().sort_values().reset_index(drop=True)
    if dt.empty:
        return None
    gaps = dt.diff().dt.total_seconds() / 60.0
    max_gap = float(gaps.max()) if len(gaps) > 1 else 0.0
    return {
        "run_id": run_id,
        "period_group": period_group,
        "start_utc": dt.iloc[0],
        "end_utc": dt.iloc[-1],
        "n_pairs": int(len(dt)),
        "max_gap_min": max_gap,
        "manifest_path": str(manifest_path),
        "times": dt,
    }


def _find_manifest_for_run(run_dir: Path) -> Path | None:
    candidates = [
        run_dir / "01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv",
        run_dir / "stage_runs/01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv",
        run_dir / "01_02_preprocessing_detection/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv",
    ]
    for c in candidates:
        if c.is_file():
            return c
    # One-level search fallback
    hits = list(run_dir.rglob("01_rd_manifest.csv"))
    return hits[0] if hits else None


def load_canonical_catalog(csv_path: Path, method: str, run_id: str, period_group: str) -> pd.DataFrame:
    if not csv_path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    if df.empty:
        return pd.DataFrame()
    rows = []
    for _, r in df.iterrows():
        t0 = pd.to_datetime(r.get("first_observed_time"), utc=True, errors="coerce")
        t1 = pd.to_datetime(r.get("last_observed_time"), utc=True, errors="coerce")
        if pd.isna(t0):
            continue
        fid = str(r.get("family_id", ""))
        eid = str(r.get("event_id", fid))
        rows.append({
            "method": method,
            "run_id": run_id,
            "period_group": period_group,
            "year": int(t0.year),
            "family_id": fid,
            "global_event_id": f"{method}:{run_id}:{eid}",
            "first_mask_utc": t0,
            "last_mask_utc": t1 if pd.notna(t1) else t0,
            "n_observed_frames": int(r.get("n_observed_frames", 0)) if pd.notna(r.get("n_observed_frames")) else 0,
            "total_mask_pixels": int(r.get("total_mask_pixels", 0)) if pd.notna(r.get("total_mask_pixels")) else 0,
            "cpa_deg": float(r["cpa_deg"]) if pd.notna(r.get("cpa_deg")) else np.nan,
            "angular_width_deg": float(r["angular_width_deg"]) if pd.notna(r.get("angular_width_deg")) else np.nan,
            "speed_km_s": float(r["plane_of_sky_speed_km_s"]) if pd.notna(r.get("plane_of_sky_speed_km_s")) else np.nan,
            "speed_quality": str(r.get("speed_quality", "")) if pd.notna(r.get("speed_quality")) else "",
            "source_file": str(csv_path),
        })
    return pd.DataFrame(rows)


def load_norm_family_catalog(run_dir: Path, manifest_path: Path, method: str, run_id: str, period_group: str) -> pd.DataFrame:
    fam_csv = run_dir / "05_filtering/tables/04_full_day_family_summary.csv"
    pix_csv = run_dir / "07_segmentation/tables/07_full_day_family_pixel_statistics.csv"
    if not fam_csv.is_file() or not manifest_path.is_file():
        return pd.DataFrame()
    fam = pd.read_csv(fam_csv)
    fam = fam[fam["status"] == "ADMITTED"].copy()
    if fam.empty:
        return pd.DataFrame()
    man = pd.read_csv(manifest_path)
    man["end_dt"] = _parse_utc(man["end_time"])
    idx_to_t = dict(zip(man["pair_index"].astype(int), man["end_dt"]))
    pix_map = {}
    if pix_csv.is_file():
        pix = pd.read_csv(pix_csv)
        pix_map = dict(zip(pix["family_id"], pix["total_segmented_pixels"]))

    rows = []
    for _, r in fam.iterrows():
        t0 = idx_to_t.get(int(r["first_pair_index"]), pd.NaT)
        t1 = idx_to_t.get(int(r["last_pair_index"]), pd.NaT)
        if pd.isna(t0):
            continue
        fid = str(r["family_id"])
        rows.append({
            "method": method,
            "run_id": run_id,
            "period_group": period_group,
            "year": int(t0.year),
            "family_id": fid,
            "global_event_id": f"{method}:{run_id}:{fid}",
            "first_mask_utc": t0,
            "last_mask_utc": t1 if pd.notna(t1) else t0,
            "n_observed_frames": int(r.get("n_active_pairs", 0)),
            "total_mask_pixels": int(pix_map.get(fid, 0)),
            "cpa_deg": np.nan,
            "angular_width_deg": np.nan,
            "speed_km_s": np.nan,
            "speed_quality": "",
            "source_file": str(fam_csv),
        })
    return pd.DataFrame(rows)


def load_external_event_catalog(csv_path: Path, catalog_name: str, period_group: str) -> pd.DataFrame:
    if not csv_path.is_file():
        return pd.DataFrame()
    df = pd.read_csv(csv_path)
    if df.empty:
        return pd.DataFrame()
    t0_col = "start" if "start" in df.columns else ("onset_utc" if "onset_utc" in df.columns else None)
    t1_col = "end" if "end" in df.columns else t0_col
    id_col = "id" if "id" in df.columns else ("catalog_event_id" if "catalog_event_id" in df.columns else "event_id")
    rows = []
    for _, r in df.iterrows():
        t0 = pd.to_datetime(r.get(t0_col), utc=True, errors="coerce") if t0_col else pd.NaT
        t1 = pd.to_datetime(r.get(t1_col), utc=True, errors="coerce") if t1_col else t0
        if pd.isna(t0):
            continue
        eid = str(r.get(id_col, ""))
        pa = r.get("pa", r.get("cpa_deg", np.nan))
        rows.append({
            "method": catalog_name,
            "run_id": f"{catalog_name}_{period_group}",
            "period_group": period_group,
            "year": int(t0.year),
            "family_id": eid,
            "global_event_id": f"{catalog_name}:{eid}",
            "first_mask_utc": t0,
            "last_mask_utc": t1 if pd.notna(t1) else t0,
            "n_observed_frames": int(r["frames"]) if "frames" in df.columns and pd.notna(r.get("frames")) else 0,
            "total_mask_pixels": 0,
            "cpa_deg": float(pa) if pd.notna(pa) else np.nan,
            "angular_width_deg": np.nan,
            "speed_km_s": np.nan,
            "speed_quality": "",
            "source_file": str(csv_path),
        })
    return pd.DataFrame(rows)


def build_bipartite_matching(
    ref_df: pd.DataFrame,
    pipe_df: pd.DataFrame,
    window_min: float,
    use_interval: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Build bipartite temporal candidate graph and conservative 1-to-1 assignment.

    Maximizes cardinality of matched pairs, then minimizes sum of |delta_t_min|.
    """
    ref_ids = list(ref_df["reference_event_id"])
    pipe_ids = list(pipe_df["global_event_id"])
    ref_t0 = list(ref_df["event_dt"])
    ref_t1 = list(ref_df["last_obs_dt"])
    pipe_t0 = list(pipe_df["first_mask_utc"])
    pipe_t1 = list(pipe_df["last_mask_utc"])

    edges = []
    adj_r = defaultdict(list)
    adj_p = defaultdict(list)

    for i, rid in enumerate(ref_ids):
        rt0 = ref_t0[i]
        rt1 = ref_t1[i] if pd.notna(ref_t1[i]) else rt0
        for j, pid in enumerate(pipe_ids):
            pt0 = pipe_t0[j]
            pt1 = pipe_t1[j] if pd.notna(pipe_t1[j]) else pt0
            dt_min = (pt0 - rt0).total_seconds() / 60.0
            if use_interval:
                # Intervals overlap within ±window_min padding
                pad = pd.Timedelta(minutes=window_min)
                hit = (pt0 <= rt1 + pad) and (pt1 >= rt0 - pad)
            else:
                hit = abs(dt_min) <= window_min
            if hit:
                edges.append((i, j, rid, pid, dt_min))
                adj_r[i].append(j)
                adj_p[j].append(i)

    # Connected components for ambiguity classification
    vis_r, vis_p = set(), set()
    comp_counts = {"1_to_1": 0, "1_to_many": 0, "many_to_1": 0, "many_to_many": 0}
    ref_group_type = {}

    for i in range(len(ref_ids)):
        if i in vis_r or i not in adj_r:
            continue
        q_r, q_p = [i], []
        vis_r.add(i)
        cr, cp = set(), set()
        while q_r or q_p:
            while q_r:
                u = q_r.pop()
                cr.add(u)
                for v in adj_r[u]:
                    if v not in vis_p:
                        vis_p.add(v)
                        q_p.append(v)
            while q_p:
                v = q_p.pop()
                cp.add(v)
                for u in adj_p[v]:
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

    # Conservative max-cardinality min-cost 1-to-1 assignment (Hungarian algorithm)
    assigned_pairs = []
    if edges and len(ref_ids) > 0 and len(pipe_ids) > 0:
        # Only solve on active vertices for speed
        act_r = sorted(adj_r.keys())
        act_p = sorted(adj_p.keys())
        r_map = {orig: k for k, orig in enumerate(act_r)}
        p_map = {orig: k for k, orig in enumerate(act_p)}
        nr, np_ = len(act_r), len(act_p)
        BIG = 1e9
        EDGE_BONUS = 1e6
        cost = np.full((nr, np_), BIG, dtype=float)
        dt_mat = np.full((nr, np_), np.nan, dtype=float)
        for i, j, rid, pid, dt_min in edges:
            ri, pj = r_map[i], p_map[j]
            cost[ri, pj] = -EDGE_BONUS + abs(dt_min)
            dt_mat[ri, pj] = dt_min
        row_ind, col_ind = linear_sum_assignment(cost)
        for ri, pj in zip(row_ind, col_ind):
            if cost[ri, pj] < 0:
                oi, oj = act_r[ri], act_p[pj]
                assigned_pairs.append({
                    "reference_event_id": ref_ids[oi],
                    "global_event_id": pipe_ids[oj],
                    "delta_t_min": round(float(dt_mat[ri, pj]), 2),
                    "delta_t_hours": round(float(dt_mat[ri, pj]) / 60.0, 3),
                    "abs_delta_t_min": round(abs(float(dt_mat[ri, pj])), 2),
                    "group_type": ref_group_type.get(oi, "1_to_1"),
                })

    cand_df = pd.DataFrame([
        {
            "reference_event_id": rid,
            "global_event_id": pid,
            "delta_t_min": round(float(dt_min), 2),
            "delta_t_hours": round(float(dt_min) / 60.0, 3),
            "abs_delta_t_min": round(abs(float(dt_min)), 2),
            "group_type": ref_group_type.get(i, "1_to_1"),
        }
        for i, j, rid, pid, dt_min in edges
    ])
    assign_df = pd.DataFrame(assigned_pairs)

    n_ref = len(ref_ids)
    n_pipe = len(pipe_ids)
    n_ref_inc = len(adj_r)
    n_pipe_inc = len(adj_p)
    n_cons = len(assign_df)
    dts = assign_df["delta_t_min"].to_numpy() if n_cons else np.array([], dtype=float)

    stats = {
        "eligible_ref_events": n_ref,
        "pipeline_events": n_pipe,
        "matched_ref_inclusive": n_ref_inc,
        "unmatched_ref": n_ref - n_ref_inc,
        "ref_agreement_inclusive": round(n_ref_inc / n_ref, 4) if n_ref else np.nan,
        "matched_ref_conservative_1to1": n_cons,
        "ref_agreement_conservative_1to1": round(n_cons / n_ref, 4) if n_ref else np.nan,
        "matched_pipe_inclusive": n_pipe_inc,
        "unmatched_pipe": n_pipe - n_pipe_inc,
        "candidate_edges": len(edges),
        "ambiguous_groups": comp_counts["1_to_many"] + comp_counts["many_to_1"] + comp_counts["many_to_many"],
        "groups_1_to_1": comp_counts["1_to_1"],
        "groups_1_to_many": comp_counts["1_to_many"],
        "groups_many_to_1": comp_counts["many_to_1"],
        "groups_many_to_many": comp_counts["many_to_many"],
        "median_signed_dt_min": round(float(np.median(dts)), 2) if n_cons else np.nan,
        "median_abs_dt_min": round(float(np.median(np.abs(dts))), 2) if n_cons else np.nan,
        "iqr_dt_min": round(float(np.percentile(dts, 75) - np.percentile(dts, 25)), 2) if n_cons else np.nan,
        "p10_dt_min": round(float(np.percentile(dts, 10)), 2) if n_cons else np.nan,
        "p90_dt_min": round(float(np.percentile(dts, 90)), 2) if n_cons else np.nan,
    }
    return cand_df, assign_df, stats


def collect_inventory() -> tuple[list[dict], pd.DataFrame]:
    """Discover and load all verified STEREO-A pipeline outputs and coverages."""
    coverages = []
    catalogs = []

    # 1. Paired N0/N1 benchmark runs (2009-12 & 2010-12; skip 2024 as outside 2002-2023)
    paired_defs = [
        ("colleague_20091216_verify", DEMO_RUNS / "colleague_20091216_verify",
         NORM_RES / "p3_p4_full_pipeline_001/E0/colleague_20091216_verify",
         NORM_RES / "p3_p4_full_pipeline_001/E2/colleague_20091216_verify"),
        ("colleague_20091216_17_verify", DEMO_RUNS / "colleague_20091216_17_verify",
         NORM_RES / "p3_p4_full_pipeline_001/E0/colleague_20091216_17_verify",
         NORM_RES / "p3_p4_full_pipeline_001/E2/colleague_20091216_17_verify"),
        ("colleague_20101212_verify", DEMO_RUNS / "colleague_20101212_verify",
         NORM_RES / "p3_p4_full_pipeline_001/E0/colleague_20101212_verify",
         NORM_RES / "p3_p4_full_pipeline_001/E2/colleague_20101212_verify"),
        ("cor2_20101221", DEMO_RUNS / "cor2_20101221",
         NORM_RES / "p6_independent_validation_001/V0/B07",
         NORM_RES / "p6_independent_validation_001/V1/B07"),
    ]
    for rid, src_dir, z_dir, m_dir in paired_defs:
        mp = src_dir / "01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv"
        cov = _load_manifest_coverage(mp, rid, "PAIRED_N0_N1")
        if cov:
            coverages.append(cov)
        cz = load_norm_family_catalog(z_dir, mp, "N0_ZSCORE_PAIRED", rid, "PAIRED_N0_N1")
        cm = load_norm_family_catalog(m_dir, mp, "N1_MEDMAD_PAIRED", rid, "PAIRED_N0_N1")
        if not cz.empty:
            catalogs.append(cz)
        if not cm.empty:
            catalogs.append(cm)

    # 2. ret_v01b_a5b_catalog_comparison (2010-2011 Global Z-score baseline runs)
    v01b_root = RET_RES / "ret_v01b_a5b_catalog_comparison/v01/a5b_baseline/runs"
    if v01b_root.is_dir():
        for rdir in sorted(v01b_root.iterdir()):
            if not rdir.is_dir() or rdir.name.startswith("2024"):
                continue
            mp = _find_manifest_for_run(rdir)
            cat_csv = rdir / "stage_runs/08_catalog/08_catalog/data/tables/cme_event_catalog.csv"
            if mp:
                cov = _load_manifest_coverage(mp, rdir.name, "ZSCORE_2010_2011_RUNS")
                if cov:
                    coverages.append(cov)
            c = load_canonical_catalog(cat_csv, "N0_ZSCORE_BASELINE", rdir.name, "ZSCORE_2010_2011_RUNS")
            if not c.empty:
                catalogs.append(c)

    # 3. ret_v02_july2012_heldout_validation (full July 2012 Global Z-score)
    july_dir = RET_RES / "ret_v02_july2012_heldout_validation/v01/B0_A5b/run_month"
    if july_dir.is_dir():
        mp = _find_manifest_for_run(july_dir)
        cat_csv = july_dir / "stage_runs/08_catalog/08_catalog/data/tables/cme_event_catalog.csv"
        if mp:
            cov = _load_manifest_coverage(mp, "july2012_full_month", "ZSCORE_JULY2012")
            if cov:
                coverages.append(cov)
        c = load_canonical_catalog(cat_csv, "N0_ZSCORE_BASELINE", "july2012_full_month", "ZSCORE_JULY2012")
        if not c.empty:
            catalogs.append(c)

    inv_df = pd.concat(catalogs, ignore_index=True) if catalogs else pd.DataFrame()
    return coverages, inv_df


def make_figures(
    fig_dir: Path,
    sens_df: pd.DataFrame,
    assign_z3h: pd.DataFrame,
    paired_df: pd.DataFrame,
    sub_df: pd.DataFrame,
    ext_df: pd.DataFrame,
    amb_df: pd.DataFrame,
):
    plt.rcParams["font.size"] = 9.5

    # Fig 1: Reference-event temporal agreement vs matching window
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    xs = WINDOWS_MIN
    lbls = [WIN_LABELS[w] for w in xs]
    for meth, col, mk, label in [
        ("N0_ZSCORE_ALL", "#2563eb", "o", "N0 Global Z-score (inclusive, all cov)"),
        ("N0_ZSCORE_ALL_1TO1", "#1d4ed8", "s", "N0 Global Z-score (conservative 1-to-1)"),
    ]:
        sub = sens_df[(sens_df["scope"] == "ZSCORE_ALL_ELIGIBLE") & (sens_df["match_type"] == "onset")].sort_values("window_min")
        if meth.endswith("1TO1"):
            ax.plot(range(len(sub)), sub["ref_agreement_conservative_1to1"] * 100, color=col, ls="--", marker=mk, lw=2, label=label)
        else:
            ax.plot(range(len(sub)), sub["ref_agreement_inclusive"] * 100, color=col, ls="-", marker=mk, lw=2.2, label=label)
    ax.set_xticks(range(len(lbls)))
    ax.set_xticklabels(lbls)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Reference-event temporal agreement (%)")
    ax.set_xlabel("Symmetric temporal window (|Δt| = |t_STEREO − t_LASCO|)")
    n_el = int(sens_df.loc[sens_df["scope"] == "ZSCORE_ALL_ELIGIBLE", "eligible_ref_events"].iloc[0]) if not sens_df.empty else 0
    ax.set_title(f"CME-Seg-LASCO Reference Agreement vs Temporal Window (n={n_el} eligible events)\n(Reference subset is NOT exhaustive ground truth)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_agreement_vs_window.png", dpi=150)
    plt.close(fig)

    # Fig 2: Paired N0 vs N1 agreement
    if not paired_df.empty:
        fig, ax = plt.subplots(figsize=(8.2, 4.6))
        p_on = paired_df[paired_df["match_type"] == "onset"].sort_values("window_min")
        x = np.arange(len(p_on))
        w = 0.28
        ax.bar(x - w, p_on["both_matched"], w, label="Both N0 & N1", color="#0d9488")
        ax.bar(x, p_on["only_zscore"], w, label="N0 Z-score only", color="#2563eb")
        ax.bar(x + w, p_on["only_median_mad"], w, label="N1 Median/MAD only", color="#f59e0b")
        ax.set_xticks(x)
        ax.set_xticklabels([WIN_LABELS[int(m)] for m in p_on["window_min"]])
        ax.set_ylabel("Eligible reference events (count)")
        n_p = int(p_on["eligible_ref_events"].iloc[0]) if len(p_on) else 0
        ax.set_title(f"Paired Normalization Comparison: N0 vs N1 on Common Coverage (n={n_p} events)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig2_paired_n0_vs_n1.png", dpi=150)
        plt.close(fig)

    # Fig 3: Signed temporal offset distribution (±3h conservative 1-to-1, fallback ±12h if small)
    fig, ax = plt.subplots(figsize=(8.2, 4.5))
    if not assign_z3h.empty:
        vals = assign_z3h["delta_t_hours"].dropna().to_numpy()
        ax.hist(vals, bins=18, color="#3b82f6", edgecolor="white", alpha=0.85)
        med = float(np.median(vals))
        ax.axvline(med, color="#b91c1c", ls="--", lw=2, label=f"Median = {med:+.2f} h (n={len(vals)})")
        ax.axvline(0.0, color="#0f172a", ls=":", lw=1.2)
        ax.legend(fontsize=9)
    ax.set_xlabel("Signed temporal offset Δt = t_STEREO − t_LASCO (hours)")
    ax.set_ylabel("Matched event pairs (count)")
    ax.set_title("Signed Temporal Offset Distribution (Conservative 1-to-1, ±12h Window)")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_offset_distribution.png", dpi=150)
    plt.close(fig)

    # Fig 4: Agreement by CME category (±3h and ±6h)
    cat_sub = sub_df[(sub_df["subgroup_type"] == "category") & (sub_df["window_min"] == 360)]
    if not cat_sub.empty:
        fig, ax = plt.subplots(figsize=(8.2, 4.5))
        bars = ax.bar(cat_sub["subgroup_value"], cat_sub["agreement_rate"] * 100, color="#6366f1", alpha=0.88)
        for b, (_, r) in zip(bars, cat_sub.iterrows()):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2, f"{r['matched']}/{r['n']}", ha="center", fontsize=8.5)
        ax.set_ylim(0, 112)
        ax.set_ylabel("Reference agreement rate (%) at ±6h")
        ax.set_title("N0 Global Z-score Agreement by CME-Seg-LASCO Category (±6h)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig4_agreement_by_category.png", dpi=150)
        plt.close(fig)

    # Fig 5: Agreement by angular width bin & quality index (±6h)
    w_sub = sub_df[(sub_df["subgroup_type"] == "width_bin") & (sub_df["window_min"] == 360)]
    q_sub = sub_df[(sub_df["subgroup_type"] == "quality_index") & (sub_df["window_min"] == 360)]
    if not w_sub.empty or not q_sub.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
        if not w_sub.empty:
            bars = axes[0].bar(w_sub["subgroup_value"], w_sub["agreement_rate"] * 100, color="#0ea5e9", alpha=0.88)
            for b, (_, r) in zip(bars, w_sub.iterrows()):
                axes[0].text(b.get_x() + b.get_width()/2, b.get_height() + 2, f"{r['matched']}/{r['n']}", ha="center", fontsize=8.2)
            axes[0].set_ylim(0, 112)
            axes[0].set_title("By LASCO Angular Width (±6h)")
            axes[0].set_ylabel("Agreement rate (%)")
            axes[0].tick_params(axis="x", rotation=18)
            axes[0].grid(axis="y", alpha=0.3)
        if not q_sub.empty:
            bars = axes[1].bar(q_sub["subgroup_value"], q_sub["agreement_rate"] * 100, color="#10b981", alpha=0.88)
            for b, (_, r) in zip(bars, q_sub.iterrows()):
                axes[1].text(b.get_x() + b.get_width()/2, b.get_height() + 2, f"{r['matched']}/{r['n']}", ha="center", fontsize=8.2)
            axes[1].set_ylim(0, 112)
            axes[1].set_title("By CME-Seg-LASCO Quality Index (±6h)")
            axes[1].tick_params(axis="x", rotation=15)
            axes[1].grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig5_agreement_width_quality.png", dpi=150)
        plt.close(fig)

    # Fig 6: Annual agreement with eligible counts (±6h)
    y_sub = sub_df[(sub_df["subgroup_type"] == "year") & (sub_df["window_min"] == 360)].sort_values("subgroup_value")
    if not y_sub.empty:
        fig, ax = plt.subplots(figsize=(7.6, 4.4))
        bars = ax.bar(y_sub["subgroup_value"].astype(str), y_sub["agreement_rate"] * 100, color="#8b5cf6", alpha=0.88)
        for b, (_, r) in zip(bars, y_sub.iterrows()):
            ax.text(b.get_x() + b.get_width()/2, b.get_height() + 2, f"{r['matched']}/{r['n']}", ha="center", fontsize=9)
        ax.set_ylim(0, 112)
        ax.set_xlabel("Observation year")
        ax.set_ylabel("Reference agreement rate (%) at ±6h")
        ax.set_title("N0 Global Z-score Agreement by Observation Year (±6h)")
        ax.grid(axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig6_annual_agreement.png", dpi=150)
        plt.close(fig)

    # Fig 7: Ambiguity / bipartite group counts
    a_sub = amb_df[(amb_df["scope"] == "ZSCORE_ALL_ELIGIBLE") & (amb_df["match_type"] == "onset")].sort_values("window_min")
    if not a_sub.empty:
        fig, ax = plt.subplots(figsize=(8.6, 4.6))
        x = np.arange(len(a_sub))
        b1 = a_sub["groups_1_to_1"].to_numpy()
        b2 = a_sub["groups_1_to_many"].to_numpy()
        b3 = a_sub["groups_many_to_1"].to_numpy()
        b4 = a_sub["groups_many_to_many"].to_numpy()
        ax.bar(x, b1, label="1-to-1", color="#0d9488")
        ax.bar(x, b2, bottom=b1, label="1-to-many (frag. cand.)", color="#f59e0b")
        ax.bar(x, b3, bottom=b1+b2, label="many-to-1 (merge cand.)", color="#ef4444")
        ax.bar(x, b4, bottom=b1+b2+b3, label="many-to-many", color="#6b7280")
        ax.set_xticks(x)
        ax.set_xticklabels([WIN_LABELS[int(m)] for m in a_sub["window_min"]])
        ax.set_ylabel("Connected bipartite groups (count)")
        ax.set_title("Bipartite Correspondence Structure vs Temporal Window (N0 Z-score)")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8.5)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig7_ambiguity_structure.png", dpi=150)
        plt.close(fig)

    # Fig 8: External catalog comparison (2011 common coverage)
    if not ext_df.empty:
        fig, ax = plt.subplots(figsize=(8.6, 4.6))
        for meth, col, mk in [
            ("CACTus_2011", "#0891b2", "s"),
            ("SEEDS_2011", "#ca8a04", "^"),
            ("MVCC_2011", "#be185d", "o"),
        ]:
            es = ext_df[(ext_df["catalog"] == meth) & (ext_df["match_type"] == "onset")].sort_values("window_min")
            if not es.empty:
                ax.plot(range(len(es)), es["ref_agreement_inclusive"] * 100, color=col, marker=mk, lw=2.1, label=f"{meth} (n={int(es['eligible_ref_events'].iloc[0])})")
        ax.set_xticks(range(len(WINDOWS_MIN)))
        ax.set_xticklabels([WIN_LABELS[w] for w in WINDOWS_MIN])
        ax.set_ylim(0, 105)
        ax.set_ylabel("Reference-event temporal agreement (%)")
        ax.set_xlabel("Symmetric temporal window")
        ax.set_title("2011 Full-Year External STEREO-A Catalog Comparison vs CME-Seg-LASCO")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
        fig.tight_layout()
        fig.savefig(fig_dir / "fig8_external_catalog_comparison_2011.png", dpi=150)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ref-csv", type=Path, default=Path("external_catalogs/cme_seg_lasco/processed/cme_seg_lasco_events.csv"))
    p.add_argument("--xref-csv", type=Path, default=Path("results/l3_human_refined_event_validation_001/cdaw_cross_reference.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/l3_human_refined_event_validation_001"))
    args = p.parse_args()

    out = args.out_dir
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    ref = pd.read_csv(args.ref_csv)
    ref["event_dt"] = _parse_utc(ref["event_time_utc"])
    ref["first_obs_dt"] = _parse_utc(ref["first_annotated_time_utc"])
    ref["last_obs_dt"] = _parse_utc(ref["last_annotated_time_utc"])

    if args.xref_csv.is_file():
        xref = pd.read_csv(args.xref_csv)
        ref = ref.merge(xref[["reference_event_id", "cdaw_event_id", "cdaw_linear_speed_kms", "cdaw_quality_flags", "cdaw_match_status"]], on="reference_event_id", how="left")

    coverages, inv_df = collect_inventory()
    inv_export = inv_df.copy()
    if not inv_export.empty:
        inv_export["first_mask_utc"] = inv_export["first_mask_utc"].astype(str)
        inv_export["last_mask_utc"] = inv_export["last_mask_utc"].astype(str)
    inv_export.to_csv(out / "pipeline_event_inventory.csv", index=False)
    print(f"[INV] {len(coverages)} verified coverage windows, {len(inv_df)} pipeline event rows")

    # Determine eligibility of every CME-Seg-LASCO reference event
    paired_covs = [c for c in coverages if c["period_group"] == "PAIRED_N0_N1"]
    all_z_covs = coverages

    elig_rows = []
    for _, r in ref.iterrows():
        t = r["event_dt"]
        matched_z = [c for c in all_z_covs if c["start_utc"] <= t <= c["end_utc"]]
        matched_p = [c for c in paired_covs if c["start_utc"] <= t <= c["end_utc"]]
        if matched_z:
            # Prefer full month or lowest gap
            best = min(matched_z, key=lambda c: c["max_gap_min"])
            status = "ELIGIBLE_ADEQUATE" if best["max_gap_min"] <= 180 else "ELIGIBLE_WITH_GAP"
            reason = "NONE" if best["max_gap_min"] <= 180 else f"MAX_GAP_{int(best['max_gap_min'])}M"
            cov_run = best["run_id"]
        else:
            status = "EXCLUDED_NO_STEREO_PIPELINE_OUTPUT"
            reason = "OUTSIDE_LOCAL_PROCESSED_COVERAGE"
            cov_run = ""
        elig_rows.append({
            "reference_event_id": r["reference_event_id"],
            "event_time_utc": r["event_time_utc"],
            "event_year": r["event_year"],
            "zscore_eligible": bool(len(matched_z) > 0),
            "paired_n0_n1_eligible": bool(len(matched_p) > 0),
            "eligibility_status": status,
            "exclusion_reason": reason,
            "matched_run_id": cov_run,
        })
    elig_df = pd.DataFrame(elig_rows)
    elig_df.to_csv(out / "reference_event_eligibility.csv", index=False)

    z_ids = set(elig_df.loc[elig_df["zscore_eligible"], "reference_event_id"])
    p_ids = set(elig_df.loc[elig_df["paired_n0_n1_eligible"], "reference_event_id"])
    ref_z = ref[ref["reference_event_id"].isin(z_ids)].reset_index(drop=True)
    ref_p = ref[ref["reference_event_id"].isin(p_ids)].reset_index(drop=True)
    print(f"[ELIG] Total ref={len(ref)} | Z-score eligible={len(ref_z)} | Paired N0/N1 eligible={len(ref_p)}")

    # Deduplicate overlapping benchmark runs by global_event_id (use distinct events for each scope)
    pipe_z_all = inv_df[inv_df["method"].isin(["N0_ZSCORE_BASELINE", "N0_ZSCORE_PAIRED"])].copy()
    pipe_z_all = pipe_z_all.drop_duplicates(subset=["first_mask_utc", "family_id", "run_id"]).reset_index(drop=True)
    pipe_z_p = inv_df[inv_df["method"] == "N0_ZSCORE_PAIRED"].reset_index(drop=True)
    pipe_m_p = inv_df[inv_df["method"] == "N1_MEDMAD_PAIRED"].reset_index(drop=True)

    # Matching sensitivity & ambiguity
    sens_rows = []
    amb_rows = []
    all_cand = []
    all_assign = []

    scopes = [
        ("ZSCORE_ALL_ELIGIBLE", ref_z, pipe_z_all),
        ("PAIRED_N0_ZSCORE", ref_p, pipe_z_p),
        ("PAIRED_N1_MEDMAD", ref_p, pipe_m_p),
    ]
    for scope_name, rdf, pdf in scopes:
        for use_int in (False, True):
            mtype = "interval" if use_int else "onset"
            for wm in WINDOWS_MIN:
                cdf, adf, st = build_bipartite_matching(rdf, pdf, wm, use_interval=use_int)
                row = {"scope": scope_name, "match_type": mtype, "window_min": wm, "window_label": WIN_LABELS[wm], **st}
                sens_rows.append(row)
                amb_rows.append({
                    "scope": scope_name, "match_type": mtype, "window_min": wm, "window_label": WIN_LABELS[wm],
                    "groups_1_to_1": st["groups_1_to_1"], "groups_1_to_many": st["groups_1_to_many"],
                    "groups_many_to_1": st["groups_many_to_1"], "groups_many_to_many": st["groups_many_to_many"],
                    "ambiguous_groups": st["ambiguous_groups"], "candidate_edges": st["candidate_edges"],
                })
                if scope_name == "ZSCORE_ALL_ELIGIBLE" and mtype == "onset" and wm in (180, 360, 720):
                    if not cdf.empty:
                        cdf = cdf.copy()
                        cdf["scope"] = scope_name
                        cdf["window_min"] = wm
                        all_cand.append(cdf)
                    if not adf.empty:
                        adf = adf.copy()
                        adf["scope"] = scope_name
                        adf["window_min"] = wm
                        all_assign.append(adf)

    sens_df = pd.DataFrame(sens_rows)
    amb_df = pd.DataFrame(amb_rows)
    sens_df.to_csv(out / "matching_sensitivity.csv", index=False)
    amb_df.to_csv(out / "ambiguity_summary.csv", index=False)
    cand_out = pd.concat(all_cand, ignore_index=True) if all_cand else pd.DataFrame()
    assign_out = pd.concat(all_assign, ignore_index=True) if all_assign else pd.DataFrame()
    cand_out.to_csv(out / "temporal_candidate_pairs.csv", index=False)
    assign_out.to_csv(out / "conservative_assignment.csv", index=False)

    # Paired N0 vs N1 classification on ref_p
    paired_rows = []
    for use_int in (False, True):
        mtype = "interval" if use_int else "onset"
        for wm in WINDOWS_MIN:
            cz, _, _ = build_bipartite_matching(ref_p, pipe_z_p, wm, use_interval=use_int)
            cm, _, _ = build_bipartite_matching(ref_p, pipe_m_p, wm, use_interval=use_int)
            mz = set(cz["reference_event_id"]) if not cz.empty else set()
            mm = set(cm["reference_event_id"]) if not cm.empty else set()
            all_r = set(ref_p["reference_event_id"])
            paired_rows.append({
                "match_type": mtype, "window_min": wm, "window_label": WIN_LABELS[wm],
                "eligible_ref_events": len(all_r),
                "both_matched": len(mz & mm),
                "only_zscore": len(mz - mm),
                "only_median_mad": len(mm - mz),
                "neither_matched": len(all_r - (mz | mm)),
            })
    paired_df = pd.DataFrame(paired_rows)
    paired_df.to_csv(out / "normalization_paired_comparison.csv", index=False)

    # Subgroup analysis on ZSCORE_ALL_ELIGIBLE (onset ±3h and ±6h)
    sub_rows = []
    ref_z_sub = ref_z.copy()
    ref_z_sub["width_bin"] = pd.cut(ref_z_sub["angular_width_deg"], bins=[0, 30, 60, 120, 240, 400], labels=["<=30", "31-60", "61-120", "121-240", ">240"])
    if "cdaw_linear_speed_kms" in ref_z_sub.columns:
        ref_z_sub["speed_bin"] = pd.cut(ref_z_sub["cdaw_linear_speed_kms"], bins=[0, 300, 500, 800, 5000], labels=["<=300", "301-500", "501-800", ">800"])
    ref_z_sub["year"] = ref_z_sub["event_year"].astype(int).astype(str)

    for wm in (180, 360):
        cdf, _, _ = build_bipartite_matching(ref_z_sub, pipe_z_all, wm, use_interval=False)
        matched_ids = set(cdf["reference_event_id"]) if not cdf.empty else set()
        for col, stype in [
            ("category", "category"),
            ("quality_index", "quality_index"),
            ("width_bin", "width_bin"),
            ("year", "year"),
            ("is_halo", "is_halo"),
        ]:
            if col not in ref_z_sub.columns:
                continue
            for val, g in ref_z_sub.groupby(col, observed=True):
                n = len(g)
                m = int(g["reference_event_id"].isin(matched_ids).sum())
                sub_rows.append({
                    "scope": "ZSCORE_ALL_ELIGIBLE", "window_min": wm,
                    "subgroup_type": stype, "subgroup_value": str(val),
                    "n": n, "matched": m, "agreement_rate": round(m / n, 4) if n else np.nan,
                })
    sub_df = pd.DataFrame(sub_rows)
    sub_df.to_csv(out / "subgroup_summary.csv", index=False)

    # External catalog comparison on FULL 2011 (all 67 CME-Seg-LASCO events in 2011)
    ref_2011 = ref[ref["event_year"] == 2011].reset_index(drop=True)
    ext_rows = []
    ext_defs = [
        ("CACTus_2011", CAT_RUNS / "inter_catalog_2011_002/cactus_normalized_events.csv"),
        ("SEEDS_2011", CAT_RUNS / "inter_catalog_2011_002/seeds_normalized_events.csv"),
        ("MVCC_2011", CAT_RUNS / "inter_catalog_2011_002/mvcc_normalized_events.csv"),
    ]
    for cname, cpath in ext_defs:
        cdf_cat = load_external_event_catalog(cpath, cname, "YEAR_2011")
        for wm in WINDOWS_MIN:
            _, _, st = build_bipartite_matching(ref_2011, cdf_cat, wm, use_interval=False)
            ext_rows.append({"catalog": cname, "match_type": "onset", "window_min": wm, "window_label": WIN_LABELS[wm], **st})
    ext_df = pd.DataFrame(ext_rows)
    ext_df.to_csv(out / "external_catalog_comparison.csv", index=False)

    # Benchmark B01-B07 cross-check against CME-Seg-LASCO (±24h)
    b_defs = [
        ("B01", "2009-12-15T00:24:00Z", "2009-12-15T06:24:00Z"),
        ("B02", "2009-12-16T02:54:00Z", "2009-12-16T06:54:00Z"),
        ("B03", "2009-12-16T08:24:00Z", "2009-12-16T16:24:00Z"),
        ("B04", "2009-12-16T22:54:00Z", "2009-12-17T01:54:00Z"),
        ("B05", "2010-12-12T04:39:00Z", "2010-12-12T10:00:00Z"),
        ("B06", "2024-05-10T00:00:00Z", "2024-05-10T23:59:59Z"),
        ("B07", "2010-12-21T00:00:00Z", "2010-12-21T23:59:59Z"),
    ]
    b_rows = []
    for bid, ws_s, we_s in b_defs:
        ws = pd.to_datetime(ws_s, utc=True)
        we = pd.to_datetime(we_s, utc=True)
        near = ref[(ref["event_dt"] >= ws - pd.Timedelta(hours=24)) & (ref["event_dt"] <= we + pd.Timedelta(hours=24))]
        if near.empty:
            note = "OUTSIDE_2002_2023_DATASET" if bid == "B06" else "NO_CMESEG_EVENT_WITHIN_±24H"
            b_rows.append({"benchmark": bid, "window_start_utc": ws_s, "window_end_utc": we_s,
                           "reference_event_id": "NONE", "event_time_utc": "", "category": "", "quality_index": "",
                           "angular_width_deg": np.nan, "inside_window": False, "note": note})
        else:
            for _, nr in near.iterrows():
                b_rows.append({
                    "benchmark": bid, "window_start_utc": ws_s, "window_end_utc": we_s,
                    "reference_event_id": nr["reference_event_id"], "event_time_utc": nr["event_time_utc"],
                    "category": nr["category"], "quality_index": nr["quality_index"],
                    "angular_width_deg": nr["angular_width_deg"],
                    "inside_window": bool(ws <= nr["event_dt"] <= we),
                    "note": "IN_CMESEG_NEARBY",
                })
    pd.DataFrame(b_rows).to_csv(out / "benchmark_crosscheck.csv", index=False)

    # Figures
    assign_z12h = assign_out[assign_out["window_min"] == 720] if not assign_out.empty else pd.DataFrame()
    make_figures(fig_dir, sens_df, assign_z12h, paired_df, sub_df, ext_df, amb_df)
    print(f"[FIG] Saved 8 figures under {fig_dir}")


if __name__ == "__main__":
    main()
