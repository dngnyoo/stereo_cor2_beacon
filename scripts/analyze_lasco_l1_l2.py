"""Phase L1 & L2 exploratory analysis: observation coverage & B01-B07 cross-check.

Compares existing STEREO-A COR2 pipeline outputs (Global Z-score vs Global Median/MAD),
cached same-spacecraft catalogs (CACTus, SEEDS, MVCC), and official SOHO/LASCO CDAW v2
monthly catalogs using broad exploratory UTC windows.

Scientific constraints:
- LASCO is an independent reference catalog, NOT definitive ground truth.
- Do NOT compute precision, recall, F1, or pixel-mask IoU against LASCO.
- Do NOT select a final matching tolerance or classify candidate matches as confirmed.
- Do NOT infer LASCO outages solely from missing catalog entries.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


HOME = Path.home()
DEMO_RUNS = HOME / "stereo_cor2_demo_light/runs"
DEMO_CATS = HOME / "stereo_cor2_demo_light/data/catalogs"
CLEAN_RUNS = HOME / "stereo_cor2_clean/runs"
CAT_REF_20240510 = HOME / "stereo_cor2_catalog/runs/batch_validation_001/references/20240510"
NORM_RES = HOME / "stereo_cor2_normalization/results"


@dataclass(frozen=True)
class BenchmarkDef:
    bid: str
    label: str
    win_start: str
    win_end: str
    plot_start: str
    plot_end: str
    manifest_path: Path
    z_run_dir: Path
    mad_run_dir: Path
    z_label: str
    mad_label: str
    description: str


BENCHMARKS = [
    BenchmarkDef(
        "B01", "B01 (Uncatalogued transient)",
        "2009-12-15T00:24:00Z", "2009-12-15T06:24:00Z",
        "2009-12-14T12:00:00Z", "2009-12-17T12:00:00Z",
        DEMO_RUNS / "colleague_20091216_verify/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv",
        NORM_RES / "p3_p4_full_pipeline_001/E0/colleague_20091216_verify",
        NORM_RES / "p3_p4_full_pipeline_001/E2/colleague_20091216_verify",
        "E0 (Z-score)", "E2 (Median/MAD)",
        "Uncatalogued outward-propagating transient",
    ),
    BenchmarkDef(
        "B02", "B02 (Simple CME control)",
        "2009-12-16T02:54:00Z", "2009-12-16T06:54:00Z",
        "2009-12-14T12:00:00Z", "2009-12-17T12:00:00Z",
        DEMO_RUNS / "colleague_20091216_verify/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv",
        NORM_RES / "p3_p4_full_pipeline_001/E0/colleague_20091216_verify",
        NORM_RES / "p3_p4_full_pipeline_001/E2/colleague_20091216_verify",
        "E0 (Z-score)", "E2 (Median/MAD)",
        "Successful simple-CME control",
    ),
    BenchmarkDef(
        "B03", "B03 (Extreme-pixel suppression)",
        "2009-12-16T08:24:00Z", "2009-12-16T16:24:00Z",
        "2009-12-14T12:00:00Z", "2009-12-17T12:00:00Z",
        DEMO_RUNS / "colleague_20091216_verify/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv",
        NORM_RES / "p3_p4_full_pipeline_001/E0/colleague_20091216_verify",
        NORM_RES / "p3_p4_full_pipeline_001/E2/colleague_20091216_verify",
        "E0 (Z-score)", "E2 (Median/MAD)",
        "Extreme-pixel-induced signal suppression",
    ),
    BenchmarkDef(
        "B04", "B04 (Faint slow CME)",
        "2009-12-16T22:54:00Z", "2009-12-17T01:54:00Z",
        "2009-12-14T12:00:00Z", "2009-12-17T12:00:00Z",
        DEMO_RUNS / "colleague_20091216_17_verify/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv",
        NORM_RES / "p3_p4_full_pipeline_001/E0/colleague_20091216_17_verify",
        NORM_RES / "p3_p4_full_pipeline_001/E2/colleague_20091216_17_verify",
        "E0 (Z-score)", "E2 (Median/MAD)",
        "Faint, slow CME across midnight (extended run)",
    ),
    BenchmarkDef(
        "B05", "B05 (Multiple overlapping CMEs)",
        "2010-12-12T04:39:00Z", "2010-12-12T10:00:00Z",
        "2010-12-11T12:00:00Z", "2010-12-13T00:00:00Z",
        DEMO_RUNS / "colleague_20101212_verify/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv",
        NORM_RES / "p3_p4_full_pipeline_001/E0/colleague_20101212_verify",
        NORM_RES / "p3_p4_full_pipeline_001/E2/colleague_20101212_verify",
        "E0 (Z-score)", "E2 (Median/MAD)",
        "Multiple/overlapping CME separation",
    ),
    BenchmarkDef(
        "B06", "B06 (Active period 2024-05-10)",
        "2024-05-10T00:00:00Z", "2024-05-10T23:59:59Z",
        "2024-05-09T12:00:00Z", "2024-05-11T12:00:00Z",
        CLEAN_RUNS / "may20240510_c3_test/preprocessed/01_rd_manifest.csv",
        NORM_RES / "p6_independent_validation_001/V0/B06",
        NORM_RES / "p6_independent_validation_001/V1/B06",
        "V0 (Z-score)", "V1 (Median/MAD)",
        "Independent active solar-maximum validation period",
    ),
    BenchmarkDef(
        "B07", "B07 (Low-activity control 2010-12-21)",
        "2010-12-21T00:00:00Z", "2010-12-21T23:59:59Z",
        "2010-12-20T12:00:00Z", "2010-12-22T12:00:00Z",
        DEMO_RUNS / "cor2_20101221/01_preprocessing/data/acquisition/preprocessed/01_rd_manifest.csv",
        NORM_RES / "p6_independent_validation_001/V0/B07",
        NORM_RES / "p6_independent_validation_001/V1/B07",
        "V0 (Z-score)", "V1 (Median/MAD)",
        "Independent low-activity control period",
    ),
]


def _ts(s: str) -> pd.Timestamp:
    t = pd.to_datetime(s, utc=True, errors="coerce")
    return t


def analyze_stereo_coverage(gap_threshold_min: float = 60.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    seen = {}
    cov_rows = []
    gap_rows = []
    for b in BENCHMARKS:
        key = str(b.manifest_path)
        if key in seen:
            seen[key].append(b.bid)
            continue
        seen[key] = [b.bid]

    for mpath_str, bids in seen.items():
        mpath = Path(mpath_str)
        df = pd.read_csv(mpath)
        df["end_dt"] = pd.to_datetime(df["end_time"], utc=True)
        df["start_dt"] = pd.to_datetime(df["start_time"], utc=True)
        df = df.sort_values("end_dt").reset_index(drop=True)
        dt_end = df["end_dt"].diff().dt.total_seconds() / 60.0
        gaps = df.loc[dt_end > gap_threshold_min].copy()
        for idx in gaps.index:
            gap_rows.append({
                "benchmarks": ",".join(bids),
                "source_manifest": mpath_str,
                "gap_start_utc": df.loc[idx - 1, "end_dt"].isoformat(),
                "gap_end_utc": df.loc[idx, "end_dt"].isoformat(),
                "gap_minutes": round(float(dt_end.loc[idx]), 2),
                "gap_hours": round(float(dt_end.loc[idx]) / 60.0, 2),
            })
        cov_rows.append({
            "benchmarks": ",".join(bids),
            "source_manifest": mpath_str,
            "n_rd_pairs": int(len(df)),
            "first_pair_end_utc": df["end_dt"].iloc[0].isoformat(),
            "last_pair_end_utc": df["end_dt"].iloc[-1].isoformat(),
            "median_pair_dt_min": round(float(df["delta_t_min"].median()), 2),
            "median_cadence_min": round(float(dt_end.dropna().median()), 2),
            "max_cadence_gap_min": round(float(dt_end.dropna().max()), 2),
            "n_gaps_gt_60min": int(len(gaps)),
            "n_gaps_gt_180min": int((dt_end.dropna() > 180.0).sum()),
        })
    return pd.DataFrame(cov_rows), pd.DataFrame(gap_rows)


def load_stereo_families(run_dir: Path, manifest_path: Path, method_label: str, bid: str) -> pd.DataFrame:
    fam_csv = run_dir / "05_filtering/tables/04_full_day_family_summary.csv"
    pix_csv = run_dir / "07_segmentation/tables/07_full_day_family_pixel_statistics.csv"
    if not fam_csv.is_file():
        return pd.DataFrame()
    fam = pd.read_csv(fam_csv)
    fam = fam[fam["status"] == "ADMITTED"].copy()
    if fam.empty:
        return pd.DataFrame()
    man = pd.read_csv(manifest_path)
    man["end_dt"] = pd.to_datetime(man["end_time"], utc=True)
    idx_to_time = dict(zip(man["pair_index"].astype(int), man["end_dt"]))
    pix_map = {}
    max_pix_map = {}
    if pix_csv.is_file():
        pix = pd.read_csv(pix_csv)
        pix_map = dict(zip(pix["family_id"], pix["total_segmented_pixels"]))
        max_pix_map = dict(zip(pix["family_id"], pix["max_segmented_pixels"]))

    rows = []
    for _, r in fam.iterrows():
        fp = int(r["first_pair_index"])
        lp = int(r["last_pair_index"])
        t0 = idx_to_time.get(fp, pd.NaT)
        t1 = idx_to_time.get(lp, pd.NaT)
        fid = str(r["family_id"])
        rows.append({
            "benchmark": bid,
            "method": method_label,
            "family_id": fid,
            "first_pair_index": fp,
            "last_pair_index": lp,
            "first_appearance_utc": t0.isoformat() if pd.notna(t0) else "",
            "last_appearance_utc": t1.isoformat() if pd.notna(t1) else "",
            "n_active_pairs": int(r["n_active_pairs"]),
            "longest_consecutive_sq": int(r["longest_consecutive_size_qualified"]),
            "total_segmented_pixels": int(pix_map.get(fid, 0)),
            "max_segmented_pixels": int(max_pix_map.get(fid, 0)),
        })
    return pd.DataFrame(rows)


def load_same_spacecraft_catalogs() -> pd.DataFrame:
    rows = []
    # 2009-12-14 .. 2009-12-18 (covers B01-B04)
    for d in ("20091214", "20091215", "20091216", "20091217", "20091218"):
        # CACTus
        p = DEMO_CATS / f"cactus/normalized/{d}/cactus_events.csv"
        if p.is_file():
            df = pd.read_csv(p)
            for _, r in df.iterrows():
                rows.append({
                    "catalog": "CACTus",
                    "event_id": str(r.get("catalog_event_id", "")),
                    "first_appearance_utc": _ts(r.get("onset_utc", "")).isoformat() if pd.notna(_ts(r.get("onset_utc", ""))) else "",
                    "cpa_deg": r.get("cpa_deg", np.nan),
                    "width_deg": r.get("angular_width_deg", np.nan),
                    "speed_km_s": r.get("median_speed_km_s", np.nan),
                    "notes": f"halo={r.get('halo_flag', '')}",
                    "source": str(p),
                })
        # SEEDS
        p = DEMO_CATS / f"seeds/{d}/seeds_events.csv"
        if p.is_file():
            df = pd.read_csv(p)
            for _, r in df.iterrows():
                dt_raw = f"{str(r.get('DATE_OBS', '')).replace('/', '-')}T{r.get('TIME_OBS', '')}Z"
                t = _ts(dt_raw)
                rows.append({
                    "catalog": "SEEDS",
                    "event_id": str(r.get("event_id", "")),
                    "first_appearance_utc": t.isoformat() if pd.notna(t) else "",
                    "cpa_deg": r.get("CEN_PA", np.nan),
                    "width_deg": r.get("WIDTH", np.nan),
                    "speed_km_s": r.get("SPEED", np.nan),
                    "notes": str(r.get("REMARK", "") if pd.notna(r.get("REMARK", "")) else ""),
                    "source": str(p),
                })
        # MVCC
        p = DEMO_CATS / f"mvcc/normalized/{d}/mvcc_events.csv"
        if p.is_file():
            df = pd.read_csv(p)
            for _, r in df.iterrows():
                dt_raw = f"{r.get('date', '')}T{r.get('time', '')}Z"
                t = _ts(dt_raw)
                cpa = float(r["CPA"]) if pd.notna(r.get("CPA")) and float(r["CPA"]) != -999 else np.nan
                wid = float(r["width"]) if pd.notna(r.get("width")) and float(r["width"]) != -999 else np.nan
                vrad = float(r["Vrad"]) if pd.notna(r.get("Vrad")) and float(r["Vrad"]) != -999 else np.nan
                rows.append({
                    "catalog": "MVCC",
                    "event_id": str(r.get("event_id", "")),
                    "first_appearance_utc": t.isoformat() if pd.notna(t) else "",
                    "cpa_deg": cpa,
                    "width_deg": wid,
                    "speed_km_s": vrad,
                    "notes": f"status={r.get('measurement_status', '')};notes={r.get('notes', '')}",
                    "source": str(p),
                })
    # 2024-05-10 (B06)
    p_cac24 = CAT_REF_20240510 / "cactus/cactus_events_csv.csv"
    if p_cac24.is_file():
        df = pd.read_csv(p_cac24)
        for _, r in df.iterrows():
            t = _ts(r.get("onset_utc", ""))
            rows.append({
                "catalog": "CACTus",
                "event_id": str(r.get("catalog_event_id", "")),
                "first_appearance_utc": t.isoformat() if pd.notna(t) else "",
                "cpa_deg": r.get("cpa_deg", np.nan),
                "width_deg": r.get("angular_width_deg", np.nan),
                "speed_km_s": r.get("median_speed_km_s", np.nan),
                "notes": f"halo={r.get('halo_flag', '')}",
                "source": str(p_cac24),
            })
    p_seeds24 = CAT_REF_20240510 / "seeds/seeds_frames_csv.csv"
    if p_seeds24.is_file():
        df = pd.read_csv(p_seeds24)
        df["dt"] = pd.to_datetime(df["DATE"].str.replace("/", "-") + "T" + df["TIME"] + "Z", utc=True)
        for eid, grp in df.groupby("parent_event_id"):
            grp = grp.sort_values("dt")
            first = grp.iloc[0]
            rows.append({
                "catalog": "SEEDS",
                "event_id": str(eid),
                "first_appearance_utc": first["dt"].isoformat(),
                "cpa_deg": first.get("BPA", np.nan),
                "width_deg": float(first["PAEND"] - first["PASTART"]) if pd.notna(first.get("PAEND")) and pd.notna(first.get("PASTART")) else np.nan,
                "speed_km_s": np.nan,
                "notes": f"frames={len(grp)};derived_from_frames_csv",
                "source": str(p_seeds24),
            })
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.drop_duplicates(subset=["catalog", "event_id"]).sort_values("first_appearance_utc").reset_index(drop=True)
    return out


def plot_timeline(
    title: str,
    out_path: Path,
    t_start: pd.Timestamp,
    t_end: pd.Timestamp,
    windows: list[BenchmarkDef],
    stereo_df: pd.DataFrame,
    lasco_df: pd.DataFrame,
    same_df: pd.DataFrame,
    gaps_df: pd.DataFrame,
):
    fig, ax = plt.subplots(figsize=(13.5, 5.4))

    # Shaded benchmark windows
    win_colors = ["#dbeafe", "#dcfce7", "#fef3c7", "#fce7f3"]
    for i, w in enumerate(windows):
        ws, we = _ts(w.win_start), _ts(w.win_end)
        ax.axvspan(ws, we, color=win_colors[i % len(win_colors)], alpha=0.55, zorder=0)
        mid = ws + (we - ws) / 2
        ax.text(mid, 5.55, w.bid, ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e293b")

    # STEREO-A observation gaps (>60 min)
    if not gaps_df.empty:
        used_bids = {w.bid for w in windows}
        for _, g in gaps_df.iterrows():
            gbids = set(str(g["benchmarks"]).split(","))
            if not (gbids & used_bids):
                continue
            gs, ge = _ts(g["gap_start_utc"]), _ts(g["gap_end_utc"])
            if ge < t_start or gs > t_end:
                continue
            ax.axvspan(gs, ge, color="#ef4444", alpha=0.22, hatch="//", zorder=1)

    lanes = [
        (5.0, "Global Z-score\n(E0 / V0)"),
        (4.0, "Global Median/MAD\n(E2 / V1)"),
        (3.0, "LASCO CDAW v2\n(SOHO)"),
        (2.0, "CACTus\n(COR2-A)"),
        (1.0, "SEEDS\n(COR2-A)"),
        (0.0, "MVCC\n(COR2-A)"),
    ]

    # Plot STEREO-A families (horizontal bars from first to last appearance + marker at first)
    if not stereo_df.empty:
        sub_s = stereo_df.copy()
        sub_s["t0"] = pd.to_datetime(sub_s["first_appearance_utc"], utc=True)
        sub_s["t1"] = pd.to_datetime(sub_s["last_appearance_utc"], utc=True)
        sub_s = sub_s[(sub_s["t1"] >= t_start) & (sub_s["t0"] <= t_end)]
        # Deduplicate families across shared source runs (e.g. B01-B03 share colleague_20091216_verify)
        sub_s = sub_s.drop_duplicates(subset=["method", "family_id", "first_appearance_utc"])
        for _, r in sub_s.iterrows():
            is_z = "Z-score" in str(r["method"])
            y = 5.0 if is_z else 4.0
            color = "#2563eb" if is_z else "#059669"
            ax.plot([r["t0"], r["t1"]], [y, y], color=color, lw=4.0, alpha=0.65, solid_capstyle="round", zorder=3)
            ax.scatter([r["t0"]], [y], color=color, s=55, edgecolor="white", linewidth=0.7, zorder=4)
            ax.text(r["t0"], y + 0.16, r["family_id"].replace("FAM_", ""), fontsize=6.8,
                    ha="center", va="bottom", color=color, fontweight="bold", rotation=25)

    # Plot LASCO CDAW v2
    if not lasco_df.empty:
        sub_l = lasco_df[(lasco_df["dt"] >= t_start) & (lasco_df["dt"] <= t_end)]
        for _, r in sub_l.iterrows():
            if r["is_halo"]:
                c, m, sz = "#b91c1c", "*", 140
            elif r["is_very_poor_event"] or r["is_poor_event"]:
                c, m, sz = "#f97316", "v", 48
            else:
                c, m, sz = "#7c3aed", "D", 55
            ax.scatter([r["dt"]], [3.0], color=c, marker=m, s=sz, edgecolor="white", linewidth=0.6, zorder=4)
            spd = f"{int(r['linear_speed_km_s'])}km/s" if np.isfinite(r["linear_speed_km_s"]) else ""
            tag = "H" if r["is_halo"] else (f"P{int(r['cpa_deg'])}" if np.isfinite(r["cpa_deg"]) else "")
            if tag or spd:
                ax.text(r["dt"], 3.16, f"{tag} {spd}".strip(), fontsize=6.2,
                        ha="center", va="bottom", color=c, rotation=28)

    # Plot same-spacecraft catalogs
    cat_cfg = {
        "CACTus": (2.0, "#0891b2", "s"),
        "SEEDS": (1.0, "#ca8a04", "^"),
        "MVCC": (0.0, "#be185d", "o"),
    }
    if not same_df.empty:
        sub_c = same_df[(same_df["dt"] >= t_start) & (same_df["dt"] <= t_end)]
        for _, r in sub_c.iterrows():
            y, c, m = cat_cfg[r["catalog"]]
            ax.scatter([r["dt"]], [y], color=c, marker=m, s=55, edgecolor="white", linewidth=0.6, zorder=4)
            pa = f"P{int(r['cpa_deg'])}" if pd.notna(r["cpa_deg"]) and np.isfinite(float(r["cpa_deg"])) else ""
            if pa:
                ax.text(r["dt"], y + 0.14, pa, fontsize=6.2, ha="center", va="bottom", color=c, rotation=25)

    for y, _ in lanes:
        ax.axhline(y, color="#cbd5e1", lw=0.7, ls="--", zorder=1)

    ax.set_yticks([y for y, _ in lanes])
    ax.set_yticklabels([lbl for _, lbl in lanes], fontsize=9)
    ax.set_ylim(-0.55, 5.9)
    ax.set_xlim(t_start, t_end)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%m-%d\n%H:%M"))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=6 if (t_end - t_start).total_seconds() <= 2.2 * 86400 else 12))
    ax.set_xlabel("UTC (first appearance; horizontal bars show STEREO-A family duration)", fontsize=9.5)
    ax.set_title(title + "\n(LASCO CDAW is an independent reference catalog, NOT ground truth; red hatch = STEREO-A gap > 60 min)",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cdaw-csv", type=Path, default=Path("external_catalogs/lasco_cdaw/processed/lasco_cdaw_benchmark_months.csv"))
    p.add_argument("--out-dir", type=Path, default=Path("results/l0_l2_catalog_investigation_001"))
    p.add_argument("--search-pad-hours", type=float, default=24.0)
    args = p.parse_args()

    out = args.out_dir
    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    # L1: STEREO-A coverage & gaps
    cov_df, gaps_df = analyze_stereo_coverage(gap_threshold_min=60.0)
    cov_df.to_csv(out / "stereo_coverage.csv", index=False)
    gaps_df.to_csv(out / "stereo_gaps.csv", index=False)
    print(f"[L1] STEREO-A coverage: {len(cov_df)} source runs, {len(gaps_df)} gaps > 60 min")

    # Load LASCO CDAW
    lasco_df = pd.read_csv(args.cdaw_csv)
    lasco_df["dt"] = pd.to_datetime(lasco_df["first_appearance_utc"], utc=True)
    print(f"[L0/L2] Loaded {len(lasco_df)} LASCO CDAW events from {args.cdaw_csv}")

    # Load same-spacecraft catalogs
    same_df = load_same_spacecraft_catalogs()
    if not same_df.empty:
        same_df["dt"] = pd.to_datetime(same_df["first_appearance_utc"], utc=True)
    same_df.to_csv(out / "same_spacecraft_catalog_events.csv", index=False)
    print(f"[L2] Loaded {len(same_df)} cached same-spacecraft catalog events (CACTus/SEEDS/MVCC)")

    # Load STEREO-A families (E0/V0 and E2/V1)
    fam_dfs = []
    for b in BENCHMARKS:
        for run_dir, lbl in ((b.z_run_dir, b.z_label), (b.mad_run_dir, b.mad_label)):
            fdf = load_stereo_families(run_dir, b.manifest_path, lbl, b.bid)
            if not fdf.empty:
                fam_dfs.append(fdf)
    stereo_df = pd.concat(fam_dfs, ignore_index=True) if fam_dfs else pd.DataFrame()
    stereo_df.to_csv(out / "stereo_family_events.csv", index=False)

    # Extract nearby LASCO events (±search_pad_hours around each benchmark window)
    pad = pd.Timedelta(hours=args.search_pad_hours)
    nearby_rows = []
    comp_rows = []

    for b in BENCHMARKS:
        ws, we = _ts(b.win_start), _ts(b.win_end)
        sub_l = lasco_df[(lasco_df["dt"] >= ws - pad) & (lasco_df["dt"] <= we + pad)].copy()
        for _, lr in sub_l.iterrows():
            rel_start_h = (lr["dt"] - ws).total_seconds() / 3600.0
            in_win = ws <= lr["dt"] <= we
            nearby_rows.append({
                "benchmark": b.bid,
                "window_start_utc": b.win_start,
                "window_end_utc": b.win_end,
                "lasco_event_id": lr["event_id"],
                "lasco_first_appearance_utc": lr["first_appearance_utc"],
                "delta_from_win_start_h": round(rel_start_h, 2),
                "inside_benchmark_window": bool(in_win),
                "cpa_deg": lr["cpa_deg"],
                "angular_width_deg": lr["angular_width_deg"],
                "is_halo": bool(lr["is_halo"]),
                "linear_speed_km_s": lr["linear_speed_km_s"],
                "is_poor_event": bool(lr["is_poor_event"]),
                "is_very_poor_event": bool(lr["is_very_poor_event"]),
                "is_only_c2": bool(lr["is_only_c2"]),
                "quality_remarks": lr["quality_remarks"],
            })

        # Same-spacecraft evidence in ±6h of benchmark window
        sc_win = same_df[(same_df["dt"] >= ws - pd.Timedelta(hours=6)) & (same_df["dt"] <= we + pd.Timedelta(hours=6))] if not same_df.empty else pd.DataFrame()
        sc_summary = "; ".join(f"{r['catalog']}:{r['event_id']}@{r['first_appearance_utc']}" for _, r in sc_win.iterrows()) if not sc_win.empty else "NONE_IN_CACHE_±6H"

        # Match STEREO-A families overlapping [ws, we] against nearby LASCO events (±12h exploratory display)
        b_fam = stereo_df[stereo_df["benchmark"] == b.bid].copy() if not stereo_df.empty else pd.DataFrame()
        if not b_fam.empty:
            b_fam["t0"] = pd.to_datetime(b_fam["first_appearance_utc"], utc=True)
            b_fam["t1"] = pd.to_datetime(b_fam["last_appearance_utc"], utc=True)
            b_fam = b_fam[(b_fam["t1"] >= ws) & (b_fam["t0"] <= we)]

        if b_fam.empty:
            comp_rows.append({
                "benchmark": b.bid,
                "method": "NO_ADMITTED_STEREO_FAMILY",
                "stereo_family_id": "NONE",
                "stereo_first_appearance_utc": "",
                "stereo_seg_pixels": 0,
                "lasco_candidate_id": "SEE_NEARBY_TABLE",
                "lasco_first_appearance_utc": "",
                "signed_dt_lasco_minus_stereo_h": np.nan,
                "lasco_quality_flag": "",
                "lasco_obs_availability": "UNKNOWN_INDEX_UNAVAILABLE",
                "same_spacecraft_evidence": sc_summary,
                "candidate_status": "UNMATCHED_NO_STEREO_FAMILY",
            })
        else:
            for _, sr in b_fam.iterrows():
                t0 = sr["t0"]
                cands = lasco_df[(lasco_df["dt"] >= t0 - pd.Timedelta(hours=12)) & (lasco_df["dt"] <= t0 + pd.Timedelta(hours=12))]
                if cands.empty:
                    comp_rows.append({
                        "benchmark": b.bid,
                        "method": sr["method"],
                        "stereo_family_id": sr["family_id"],
                        "stereo_first_appearance_utc": sr["first_appearance_utc"],
                        "stereo_seg_pixels": int(sr["total_segmented_pixels"]),
                        "lasco_candidate_id": "NONE_WITHIN_±12H",
                        "lasco_first_appearance_utc": "",
                        "signed_dt_lasco_minus_stereo_h": np.nan,
                        "lasco_quality_flag": "",
                        "lasco_obs_availability": "UNKNOWN_INDEX_UNAVAILABLE",
                        "same_spacecraft_evidence": sc_summary,
                        "candidate_status": "EXPLORATORY_NO_LASCO_±12H",
                    })
                else:
                    for _, lr in cands.iterrows():
                        dt_h = (lr["dt"] - t0).total_seconds() / 3600.0
                        qflag = "VERY_POOR" if lr["is_very_poor_event"] else ("POOR" if lr["is_poor_event"] else ("HALO" if lr["is_halo"] else "STANDARD"))
                        comp_rows.append({
                            "benchmark": b.bid,
                            "method": sr["method"],
                            "stereo_family_id": sr["family_id"],
                            "stereo_first_appearance_utc": sr["first_appearance_utc"],
                            "stereo_seg_pixels": int(sr["total_segmented_pixels"]),
                            "lasco_candidate_id": lr["event_id"],
                            "lasco_first_appearance_utc": lr["first_appearance_utc"],
                            "signed_dt_lasco_minus_stereo_h": round(dt_h, 2),
                            "lasco_quality_flag": qflag,
                            "lasco_obs_availability": "EVENT_PRESENT_INDEX_UNAVAILABLE",
                            "same_spacecraft_evidence": sc_summary,
                            "candidate_status": "EXPLORATORY_CANDIDATE_NOT_CONFIRMED",
                        })

    pd.DataFrame(nearby_rows).to_csv(out / "lasco_nearby_events.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(out / "l2_benchmark_comparison.csv", index=False)
    print(f"[L2] Saved {len(nearby_rows)} nearby LASCO rows and {len(comp_rows)} exploratory comparison rows")

    # Generate UTC timeline PNGs
    plot_groups = [
        ("B01-B04 (2009-12-14 to 2009-12-17 UTC)", fig_dir / "timeline_B01_B04.png",
         BENCHMARKS[0:4], "2009-12-14T12:00:00Z", "2009-12-17T12:00:00Z"),
        ("B05 (2010-12-11 to 2010-12-13 UTC)", fig_dir / "timeline_B05.png",
         [BENCHMARKS[4]], "2010-12-11T12:00:00Z", "2010-12-13T00:00:00Z"),
        ("B06 (2024-05-09 to 2024-05-11 UTC)", fig_dir / "timeline_B06.png",
         [BENCHMARKS[5]], "2024-05-09T12:00:00Z", "2024-05-11T12:00:00Z"),
        ("B07 (2010-12-20 to 2010-12-22 UTC)", fig_dir / "timeline_B07.png",
         [BENCHMARKS[6]], "2010-12-20T12:00:00Z", "2010-12-22T12:00:00Z"),
    ]
    for title, fpath, wins, ps, pe in plot_groups:
        plot_timeline(title, fpath, _ts(ps), _ts(pe), wins, stereo_df, lasco_df, same_df, gaps_df)
        print(f"[FIG] Wrote {fpath}")

    # Save concise JSON summary
    summary = {
        "n_lasco_events_loaded": int(len(lasco_df)),
        "n_same_spacecraft_events": int(len(same_df)),
        "n_stereo_admitted_families_all_runs": int(len(stereo_df)),
        "n_nearby_lasco_rows": int(len(nearby_rows)),
        "n_comparison_rows": int(len(comp_rows)),
        "n_stereo_gaps_gt_60min": int(len(gaps_df)),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
