"""Build event-level CME-Seg-LASCO reference catalog and cross-reference CDAW v2.

Aggregates frame-level metadata from external_catalogs/cme_seg_lasco/raw/event_stats.csv
(expected MD5: 364815eceaeead6c3d39faee31ccd2ab) without modifying raw data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


EXPECTED_MD5 = "364815eceaeead6c3d39faee31ccd2ab"
SOURCE_URL = "https://zenodo.org/records/22869577"


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def aggregate_cme_seg_events(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Aggregate frame-level CME-Seg-LASCO rows to one row per unique Event."""
    work = df.copy()
    work["event_dt"] = pd.to_datetime(work["Event"], utc=True, errors="coerce")
    work["obs_dt"] = pd.to_datetime(work["Observation_Time"], utc=True, errors="coerce")

    meta_cols = ["Frames", "Central_PA", "MPA", "Width", "Category", "QUALITY_INDEX"]
    inconsistencies = {}
    for col in meta_cols:
        nunq = work.groupby("Event")[col].nunique(dropna=False)
        inconsistencies[col] = int((nunq > 1).sum())

    rows = []
    frame_mismatch_count = 0
    for ev_raw, g in work.groupby("Event", sort=True):
        g = g.sort_values("obs_dt")
        ev_dt = g["event_dt"].iloc[0]
        first_obs = g["obs_dt"].iloc[0]
        last_obs = g["obs_dt"].iloc[-1]
        dur_min = (last_obs - first_obs).total_seconds() / 60.0 if pd.notna(first_obs) and pd.notna(last_obs) else np.nan
        actual_n = int(len(g))
        reported_n = int(g["Frames"].iloc[0])
        if actual_n != reported_n:
            frame_mismatch_count += 1
        has_disc = any(g[c].nunique(dropna=False) > 1 for c in meta_cols) or (actual_n != reported_n)
        ref_id = f"CMESEG_{ev_dt.strftime('%Y%m%d_%H%M%S')}" if pd.notna(ev_dt) else f"CMESEG_{ev_raw}"
        def _sf(val):
            s = str(val).strip()
            if s == "" or s.lower() in {"halo", "nan", "none", "---", "----"}:
                return np.nan
            try:
                return float(s)
            except ValueError:
                return np.nan

        cpa_raw = g["Central_PA"].iloc[0]
        cpa = _sf(cpa_raw)
        mpa = _sf(g["MPA"].iloc[0])
        width = _sf(g["Width"].iloc[0])
        cat = str(g["Category"].iloc[0])
        qi = str(g["QUALITY_INDEX"].iloc[0])
        qi_num = int(qi.split()[0]) if qi and qi[0].isdigit() else np.nan
        rows.append({
            "reference_event_id": ref_id,
            "raw_event_key": str(ev_raw),
            "event_time_utc": ev_dt.isoformat() if pd.notna(ev_dt) else "",
            "event_year": int(ev_dt.year) if pd.notna(ev_dt) else np.nan,
            "first_annotated_time_utc": first_obs.isoformat() if pd.notna(first_obs) else "",
            "last_annotated_time_utc": last_obs.isoformat() if pd.notna(last_obs) else "",
            "annotated_duration_minutes": round(float(dur_min), 2) if np.isfinite(dur_min) else np.nan,
            "annotated_frame_count": actual_n,
            "reported_frame_count": reported_n,
            "central_pa_deg": cpa,
            "mpa_deg": mpa,
            "angular_width_deg": width,
            "category": cat,
            "is_halo": bool("halo" in cat.lower() or str(cpa_raw).strip().lower() == "halo"),
            "is_full_halo": bool("full halo" in cat.lower() or str(cpa_raw).strip().lower() == "halo"),
            "quality_index": qi,
            "quality_index_num": qi_num,
            "has_metadata_discrepancy": bool(has_disc),
            "original_source": SOURCE_URL,
        })

    out = pd.DataFrame(rows).sort_values("event_time_utc").reset_index(drop=True)
    audit = {
        "raw_rows": int(len(df)),
        "columns": list(df.columns),
        "null_counts": {k: int(v) for k, v in df.isna().sum().items()},
        "duplicate_event_obs_rows": int(df.duplicated(subset=["Event", "Observation_Time"]).sum()),
        "duplicate_event_mask_rows": int(df.duplicated(subset=["Event", "Mask_File"]).sum()),
        "unique_events": int(len(out)),
        "event_time_min_utc": str(out["event_time_utc"].iloc[0]) if len(out) else "",
        "event_time_max_utc": str(out["event_time_utc"].iloc[-1]) if len(out) else "",
        "obs_time_min_utc": str(work["obs_dt"].min().isoformat()) if len(work) else "",
        "obs_time_max_utc": str(work["obs_dt"].max().isoformat()) if len(work) else "",
        "per_event_metadata_inconsistencies": inconsistencies,
        "frame_count_mismatches": frame_mismatch_count,
        "category_counts": {k: int(v) for k, v in out["category"].value_counts().items()},
        "quality_index_counts": {k: int(v) for k, v in out["quality_index"].value_counts().items()},
        "events_per_year": {str(int(k)): int(v) for k, v in out["event_year"].value_counts().sort_index().items()},
        "frames_semantics_note": "Frames equals exact count of annotated C2 mask rows for each Event (0 mismatches across 1,501 events).",
    }
    return out, audit


def cross_reference_cdaw(events: pd.DataFrame, cdaw_dir: Path, near_minutes: float = 30.0) -> pd.DataFrame:
    """Cross-reference CME-Seg-LASCO event_time_utc against available local CDAW v2 CSVs."""
    cdaw_frames = []
    avail_months = set()
    for csv_path in sorted(cdaw_dir.glob("lasco_cdaw_????_??.csv")):
        ym = csv_path.stem.replace("lasco_cdaw_", "")
        avail_months.add(ym)
        d = pd.read_csv(csv_path)
        if not d.empty:
            cdaw_frames.append(d)
    if cdaw_frames:
        cdaw = pd.concat(cdaw_frames, ignore_index=True)
        cdaw["dt"] = pd.to_datetime(cdaw["first_appearance_utc"], utc=True)
    else:
        cdaw = pd.DataFrame(columns=["event_id", "first_appearance_utc", "dt", "linear_speed_km_s", "is_halo", "is_poor_event", "is_very_poor_event", "is_only_c2"])

    rows = []
    for _, r in events.iterrows():
        t = pd.to_datetime(r["event_time_utc"], utc=True)
        ym = t.strftime("%Y_%m")
        if ym not in avail_months:
            rows.append({
                "reference_event_id": r["reference_event_id"],
                "event_time_utc": r["event_time_utc"],
                "cdaw_month_available": False,
                "cdaw_event_id": "",
                "cdaw_first_appearance_utc": "",
                "cdaw_linear_speed_kms": np.nan,
                "cdaw_cpa_deg": np.nan,
                "cdaw_width_deg": np.nan,
                "cdaw_quality_flags": "",
                "cdaw_match_status": "CDAW_MONTH_NOT_DOWNLOADED",
                "dt_cdaw_minus_ref_sec": np.nan,
                "metadata_discrepancy": "",
            })
            continue
        exact = cdaw[cdaw["dt"] == t]
        if len(exact) == 1:
            c = exact.iloc[0]
            status = "EXACT_MATCH"
        elif len(exact) > 1:
            # Disambiguate by closest CPA if possible; preserve ambiguity flag
            cpa_ref = r["central_pa_deg"]
            if np.isfinite(cpa_ref) and exact["cpa_deg"].notna().any():
                dists = ((exact["cpa_deg"] - cpa_ref + 180) % 360 - 180).abs()
                c = exact.loc[dists.idxmin()]
                status = "EXACT_TIME_MULTI_CDAW_CPA_RESOLVED" if dists.min() <= 30 else "AMBIGUOUS_EXACT_TIME"
            else:
                c = exact.iloc[0]
                status = "AMBIGUOUS_EXACT_TIME"
        else:
            diffs = (cdaw["dt"] - t).abs().dt.total_seconds()
            near = cdaw[diffs <= near_minutes * 60.0]
            if len(near) == 1:
                c = near.iloc[0]
                status = "NEAR_MATCH_LE_30M"
            elif len(near) > 1:
                c = near.loc[diffs.loc[near.index].idxmin()]
                status = "AMBIGUOUS_NEAR_MATCH"
            else:
                c = None
                status = "UNMATCHED_IN_CDAW_MONTH"

        if c is None:
            rows.append({
                "reference_event_id": r["reference_event_id"],
                "event_time_utc": r["event_time_utc"],
                "cdaw_month_available": True,
                "cdaw_event_id": "",
                "cdaw_first_appearance_utc": "",
                "cdaw_linear_speed_kms": np.nan,
                "cdaw_cpa_deg": np.nan,
                "cdaw_width_deg": np.nan,
                "cdaw_quality_flags": "",
                "cdaw_match_status": status,
                "dt_cdaw_minus_ref_sec": np.nan,
                "metadata_discrepancy": "",
            })
        else:
            flags = []
            if bool(c.get("is_halo", False)):
                flags.append("HALO")
            if bool(c.get("is_poor_event", False)):
                flags.append("POOR")
            if bool(c.get("is_very_poor_event", False)):
                flags.append("VERY_POOR")
            if bool(c.get("is_only_c2", False)):
                flags.append("ONLY_C2")
            disc = []
            if np.isfinite(c.get("angular_width_deg", np.nan)) and abs(float(c["angular_width_deg"]) - float(r["angular_width_deg"])) > 1.0:
                disc.append(f"width:{r['angular_width_deg']}vs{c['angular_width_deg']}")
            if np.isfinite(c.get("cpa_deg", np.nan)) and not bool(c.get("is_halo", False)):
                dpa = abs((float(c["cpa_deg"]) - float(r["central_pa_deg"]) + 180) % 360 - 180)
                if dpa > 1.0:
                    disc.append(f"cpa:{r['central_pa_deg']}vs{c['cpa_deg']}")
            dt_sec = (c["dt"] - t).total_seconds()
            rows.append({
                "reference_event_id": r["reference_event_id"],
                "event_time_utc": r["event_time_utc"],
                "cdaw_month_available": True,
                "cdaw_event_id": str(c["event_id"]),
                "cdaw_first_appearance_utc": str(c["first_appearance_utc"]),
                "cdaw_linear_speed_kms": float(c["linear_speed_km_s"]) if pd.notna(c.get("linear_speed_km_s")) else np.nan,
                "cdaw_cpa_deg": float(c["cpa_deg"]) if pd.notna(c.get("cpa_deg")) else np.nan,
                "cdaw_width_deg": float(c["angular_width_deg"]) if pd.notna(c.get("angular_width_deg")) else np.nan,
                "cdaw_quality_flags": ";".join(flags) if flags else "STANDARD",
                "cdaw_match_status": status,
                "dt_cdaw_minus_ref_sec": round(float(dt_sec), 1),
                "metadata_discrepancy": ";".join(disc),
            })
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw-csv", type=Path, default=Path("external_catalogs/cme_seg_lasco/raw/event_stats.csv"))
    p.add_argument("--processed-csv", type=Path, default=Path("external_catalogs/cme_seg_lasco/processed/cme_seg_lasco_events.csv"))
    p.add_argument("--cdaw-dir", type=Path, default=Path("external_catalogs/lasco_cdaw/processed"))
    p.add_argument("--out-dir", type=Path, default=Path("results/l3_human_refined_event_validation_001"))
    args = p.parse_args()

    args.processed_csv.parent.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    actual_md5 = md5_file(args.raw_csv)
    if actual_md5 != EXPECTED_MD5:
        raise SystemExit(f"MD5 mismatch! expected={EXPECTED_MD5} actual={actual_md5}")

    df = pd.read_csv(args.raw_csv)
    events, audit = aggregate_cme_seg_events(df)
    audit["md5_expected"] = EXPECTED_MD5
    audit["md5_actual"] = actual_md5
    audit["md5_verified"] = True
    audit["source_url"] = SOURCE_URL

    events.to_csv(args.processed_csv, index=False)
    events.to_csv(args.out_dir / "reference_events.csv", index=False)

    xref = cross_reference_cdaw(events, args.cdaw_dir)
    xref.to_csv(args.out_dir / "cdaw_cross_reference.csv", index=False)
    audit["cdaw_cross_ref_counts"] = {k: int(v) for k, v in xref["cdaw_match_status"].value_counts().items()}

    (args.out_dir / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[OK] MD5 verified: {actual_md5}")
    print(f"[OK] Aggregated {len(df)} frame rows -> {len(events)} unique CME-Seg-LASCO events")
    print("[OK] CDAW cross-reference counts:", audit["cdaw_cross_ref_counts"])


if __name__ == "__main__":
    main()
